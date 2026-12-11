"""Immediate signals per window and delayed quality on closed label cohorts.

Run: python -m src.monitor --profile full   (after python -m src.replay)
Writes reports/<profile>/monitor/{windows.csv,alerts.csv,cohorts.csv,incident.json}.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from src.bundle import load_bundle
from src.common import artifacts_dir, load_config, reports_dir, write_json
from src.dataset import Dataset, load_dataset, queries_between, rank_frame
from src.features import FeatureSnapshot
from src.release import p95
from src.replay import ReplayStream, payload, serve
from src.service import FeatureClient, Ranker


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    """Population stability index over aligned counts, 0.5 added to every cell."""
    r = (ref + 0.5) / (ref + 0.5).sum()
    c = (cur + 0.5) / (cur + 0.5).sum()
    return float(np.sum((c - r) * np.log(c / r)))


def freq_bucket(ds: Dataset, text_ids: np.ndarray) -> np.ndarray:
    q = ds.queries
    counts = q.loc[q["event_ts"] < ds.bounds.valid_start, "query_text_id"].value_counts()
    n = pd.Series(text_ids).map(counts).fillna(0).to_numpy()
    rare = ds.train_cfg["slices"]["rare_query_max_train_count"]
    return np.select([n == 0, n <= rare, n < 10], ["unseen", "rare", "torso"], "head")


BUCKETS = ["head", "torso", "rare", "unseen"]


def reference(ds: Dataset, bundle_dir, n_score_queries: int = 600) -> dict[str, Any]:
    """Test-period distributions: query mix and the served top-1 score."""
    b = ds.bounds
    q = ds.queries[(ds.queries["event_ts"] >= b.test_start) & (ds.queries["event_ts"] < b.replay_start)]
    cats = np.arange(ds.data_cfg["catalog"]["extra_category"] + 1)
    cat_counts = q["query_category"].value_counts().reindex(cats, fill_value=0).to_numpy()
    fb = pd.Series(freq_bucket(ds, q["query_text_id"].to_numpy())).value_counts().reindex(BUCKETS, fill_value=0).to_numpy()
    scorer = load_bundle(bundle_dir).scorer
    qids = queries_between(ds, b.test_start, b.replay_start)[:n_score_queries]
    raw = rank_frame(ds, qids, ds.train_cfg["protocol"]["fixed_position"])
    top1 = scorer.predict_click(raw).reshape(len(qids), ds.n_candidates).max(axis=1)
    edges = np.quantile(top1, np.linspace(0, 1, 11)[1:-1])
    return {"cats": cats, "cat_counts": cat_counts, "bucket_counts": fb, "score_edges": edges,
            "score_counts": np.bincount(np.searchsorted(edges, top1), minlength=10)}


def window_signals(req: pd.DataFrame, ref: dict[str, Any], start: int, window_s: int) -> pd.DataFrame:
    rows = []
    req = req.assign(window=(req["ts"] - start) // window_s)
    for w, g in req.groupby("window"):
        ok = g[g["status"] == 200]
        cat = g["query_category"].value_counts().reindex(ref["cats"], fill_value=0).to_numpy()
        fb = g["bucket"].value_counts().reindex(BUCKETS, fill_value=0).to_numpy()
        sc = np.bincount(np.searchsorted(ref["score_edges"], ok["top1_score"].to_numpy(float)), minlength=10)
        by_client = g[g["status"] != 200]["client"].value_counts().to_dict()
        rows.append({
            "window": int(w), "from_min": int(w * window_s // 60), "requests": len(g),
            "status_422": int((g["status"] == 422).sum()), "status_5xx": int((g["status"] >= 500).sum()),
            "error_rate": float((g["status"] != 200).mean()), "errors_by_client": by_client,
            "degraded_rate": float(ok["degraded"].mean()) if len(ok) else np.nan,
            "unknown_category_rate": float(ok["unknown_category"].mean()) if len(ok) else np.nan,
            "unknown_items_per_request": float(ok["unknown_items"].mean()) if len(ok) else np.nan,
            "p95_ms": p95(ok["latency_ms"].to_numpy()),
            "rare_or_unseen_share": float(g["bucket"].isin(["rare", "unseen"]).mean()),
            "psi_category": psi(ref["cat_counts"], cat), "psi_query_freq": psi(ref["bucket_counts"], fb),
            "psi_top1_score": psi(ref["score_counts"], sc),
        })
    return pd.DataFrame(rows)


def alerts_from(windows: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    out, streak = [], 0
    for r in windows.itertuples(index=False):
        if r.requests < cfg["min_window_requests"]:
            out.append({"window": r.window, "signal": "insufficient_data", "value": r.requests})
            continue
        if r.error_rate > cfg["max_error_rate"]:
            out.append({"window": r.window, "signal": "error_rate", "value": r.error_rate,
                        "detail": f"422={r.status_422} 5xx={r.status_5xx} by_client={r.errors_by_client}"})
        if r.degraded_rate > cfg["max_degraded_rate"]:
            out.append({"window": r.window, "signal": "degraded_rate", "value": r.degraded_rate})
        if r.p95_ms > cfg["max_p95_ms"]:
            out.append({"window": r.window, "signal": "latency_p95", "value": r.p95_ms})
        drift = {k: getattr(r, k) for k in ("psi_category", "psi_query_freq", "psi_top1_score") if getattr(r, k) > cfg["psi_alert"]}
        streak = streak + 1 if drift else 0
        if drift:
            signal = "drift_confirmed" if streak >= cfg["psi_windows"] else "drift_candidate"
            out.append({"window": r.window, "signal": signal, "value": max(drift.values()), "detail": str({k: round(v, 3) for k, v in drift.items()})})
    return out


def cohorts(req: pd.DataFrame, clk: pd.DataFrame, start: int, window_s: int, close_s: int, now: int) -> pd.DataFrame:
    """Quality per prediction-time cohort. A cohort counts only after its label window closed."""
    ok = req[req["status"] == 200].assign(cohort=lambda d: (d["ts"] - start) // window_s)
    arrived = clk[clk["arrival_ts"] <= now]
    top10 = arrived[arrived["position"] <= 10].groupby("query_id").size()
    ok = ok.assign(clicks10=ok["query_id"].map(top10).fillna(0))
    rows = []
    for c, g in ok.groupby("cohort"):
        end = start + (c + 1) * window_s
        ready = end + close_s <= now
        row = {"cohort": int(c), "from_min": int(c * window_s // 60), "requests": len(g), "ready": bool(ready),
               "naive_clicks10": float(g["clicks10"].mean()), "clicks10": float(g["clicks10"].mean()) if ready else np.nan,
               "hidden_ndcg10": float(g["hidden_ndcg10"].mean())}
        for b in BUCKETS:
            m = g["bucket"] == b
            row[f"n_{b}"] = int(m.sum())
            row[f"clicks10_{b}"] = float(g.loc[m, "clicks10"].mean()) if ready and m.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _unknown_category_quality(req: pd.DataFrame, clk: pd.DataFrame, t_from: int, t_ready: int) -> dict[str, Any]:
    """Closed requests after the change, split by whether the model knows the query category."""
    ok = req[(req["status"] == 200) & (req["ts"] >= t_from) & (req["ts"] < t_ready)]
    c10 = clk[clk["position"] <= 10].groupby("query_id").size()
    ok = ok.assign(clicks10=ok["query_id"].map(c10).fillna(0))
    out = {}
    for flag, g in ok.groupby("unknown_category"):
        out["unknown" if flag else "known"] = {"n": len(g), "clicks10": float(g["clicks10"].mean()),
                                               "hidden_ndcg10": float(g["hidden_ndcg10"].mean())}
    return out


def run(profile: str) -> dict[str, Any]:
    ds = load_dataset(profile)
    cfg_all = load_config("monitor")
    cfg, inc = cfg_all["monitor"], cfg_all["incident"]["contract"]
    rdir = reports_dir(profile) / "replay"
    req = pd.read_parquet(rdir / "requests.parquet")
    clk = pd.read_parquet(rdir / "clicks.parquet")
    start = ds.bounds.replay_start
    art = artifacts_dir(profile)
    req["bucket"] = freq_bucket(ds, req["query_text_id"].to_numpy())

    ref = reference(ds, art / "bundles" / cfg["bundle"])
    windows = window_signals(req, ref, start, cfg["window_s"])
    alerts = alerts_from(windows, cfg)

    # Contract incident: are the rejected payloads specific to the served model?
    failed = req[req["status"] == 422]
    stable = load_bundle(art / "bundles" / load_config("release")["release"]["stable"])
    features = FeatureClient(FeatureSnapshot.load(art / "features" / "snapshot_replay_start.npz"))
    stream = {it.query_id: it for it in ReplayStream.load(ds) if it.query_id in set(failed["query_id"])}
    stable_status = [serve(Ranker(stable), payload(stream[q], inc["text_sim_scale"]), features)[0] for q in failed["query_id"]]
    inc_from = start + inc["start_minute"] * 60
    first_err = next((a for a in alerts if a["signal"] == "error_rate"), None)
    contract = None
    if first_err is not None:
        w_end = start + (first_err["window"] + 1) * cfg["window_s"]
        seen = req[(req["ts"] >= inc_from) & (req["ts"] < w_end)]
        contract = {
            "signal": "error_rate", "window": first_err["window"], "detail": first_err["detail"],
            "requests_since_break_until_signal": int(len(seen)),
            "broken_requests_until_signal": int(seen["contract_break_injected"].sum()),
            "rejected_total": int(len(failed)), "clients": failed["client"].value_counts().to_dict(),
            "stable_rejects_same_payloads": f"{sum(s == 422 for s in stable_status)}/{len(stable_status)}",
            "action": "no model rollback: stable version rejects the same payloads; 422 to the client, "
                      "client keeps text_sim order; ticket to the ios client owner",
            "error_rate_after": windows.loc[windows["window"] > first_err["window"] + 1, "error_rate"].max(),
        }

    drift_alert = next((a for a in alerts if a["signal"] == "drift_confirmed"), None)
    end_ts = int(req["ts"].max()) + 1
    coh_now = cohorts(req, clk, start, cfg["window_s"], cfg["label_close_s"], end_ts)
    coh_late = cohorts(req, clk, start, cfg["window_s"], cfg["label_close_s"], end_ts + cfg["evaluate_at_extra_s"])
    coh = coh_now.merge(coh_late[["cohort", "ready", "clicks10"] + [f"clicks10_{b}" for b in BUCKETS]],
                        on="cohort", suffixes=("_at_replay_end", "_after_close"))
    drift = None
    if drift_alert is not None:
        w = drift_alert["window"]
        win = windows.set_index("window")
        drift_from = load_config("data")["replay"]["drift_start_minute"] * 60
        before = coh_late[coh_late["from_min"] * 60 < drift_from]
        after = coh_late[coh_late["from_min"] * 60 >= drift_from]
        def mean_of(df: pd.DataFrame, col: str) -> float:
            n = df[f"n_{col}"] if col in BUCKETS else df["requests"]
            v = df[f"clicks10_{col}"] if col in BUCKETS else df["clicks10"]
            m = v.notna()
            return float((v[m] * n[m]).sum() / n[m].sum()) if n[m].sum() else float("nan")
        drift = {
            "signal": "drift_confirmed", "window": w, "detail": drift_alert["detail"],
            "requests_since_change_until_signal": int(((req["ts"] >= start + drift_from) & (req["ts"] < start + (w + 1) * cfg["window_s"])).sum()),
            "data_checks_in_window": {"error_rate": float(win.loc[w, "error_rate"]), "degraded_rate": float(win.loc[w, "degraded_rate"]),
                                      "unknown_items_per_request": float(win.loc[w, "unknown_items_per_request"]),
                                      "unknown_category_rate": float(win.loc[w, "unknown_category_rate"])},
            "quality_mature_before": {c: mean_of(before, c) for c in ["all"] + BUCKETS},
            "quality_mature_after": {c: mean_of(after, c) for c in ["all"] + BUCKETS},
            "unknown_category_after": _unknown_category_quality(req, clk, start + drift_from, end_ts + cfg["evaluate_at_extra_s"] - cfg["label_close_s"]),
            "action": "no rollback, no retrain on drift alone: contracts clean; wait for closed cohorts and compare by slice",
        }
    out_dir = reports_dir(profile) / "monitor"
    out_dir.mkdir(parents=True, exist_ok=True)
    windows.to_csv(out_dir / "windows.csv", index=False)
    pd.DataFrame(alerts).to_csv(out_dir / "alerts.csv", index=False)
    coh.to_csv(out_dir / "cohorts.csv", index=False)
    result = {"contract_incident": contract, "composition_change": drift,
              "replay_end_s": end_ts - start, "cohorts_ready_at_end": int(coh_now["ready"].sum()),
              "cohorts_total": len(coh_now)}
    write_json(out_dir / "incident.json", result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    res = run(ap.parse_args().profile)
    pd.set_option("display.width", 220)
    w = pd.read_csv(reports_dir(ap.parse_args().profile) / "monitor" / "windows.csv")
    print(w.drop(columns=["errors_by_client"]).round(3).to_string(index=False))
    print(pd.read_csv(reports_dir(ap.parse_args().profile) / "monitor" / "alerts.csv").to_string(index=False))
    import json
    print(json.dumps(res, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
