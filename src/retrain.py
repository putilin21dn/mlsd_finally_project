"""One local update cycle: retrain on mature labels, gate against the serving model, keep or hand to shadow.

Run: python -m src.retrain --profile full
Writes artifacts/<profile>/bundles/v3 and reports/<profile>/retrain.json. A candidate that passes
is registered for shadow, never promoted directly; on failure the current bundle keeps serving.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from src.bundle import Bundle, Registry, load_bundle, save_bundle
from src.common import artifacts_dir, load_config, reports_dir, write_json
from src.dataset import DAY, click_frame, load_dataset, load_relevance, mature_impressions, rank_frame
from src.evaluate import per_query_ndcg
from src.features import FeatureSnapshot
from src.metrics import bootstrap_diff, calibration_summary
from src.models import PlattCalibrator, fit_scorer, fold_linear
from src.monitor import freq_bucket
from src.replay import ReplayStream, payload, serve
from src.service import FeatureClient, Ranker
from src.train import data_version, model_call_latency


def gate(report: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Names of failed checks; empty means the candidate may enter shadow."""
    failed = []
    if report["ndcg"]["all"]["ci_low"] < cfg["min_ndcg_ci_low"]:
        failed.append("ndcg_non_inferiority")
    if any(v["diff"] < cfg["min_slice_diff"] for v in report["ndcg"].values()):
        failed.append("slice_drop")
    if report["calibration"]["ece"] > cfg["max_ece"]:
        failed.append("calibration")
    if report["model_call"]["p95_ms"] > cfg["model_call_budget_ms"]:
        failed.append("model_call_latency")
    if report["replay_p95_ms"] > cfg["max_replay_p95_ms"]:
        failed.append("service_latency")
    return failed


def run(profile: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_config("retrain")["retrain"]
    ds = load_dataset(profile)
    tcfg = ds.train_cfg
    art = artifacts_dir(profile)
    seed = ds.data_cfg["seed"]
    T = ds.bounds.replay_start
    calib_start, check_start = T - (cfg["calib_days"] + cfg["check_days"]) * DAY, T - cfg["check_days"] * DAY

    tr, tr_imm = mature_impressions(ds, 0, calib_start)
    ca, ca_imm = mature_impressions(ds, calib_start, check_start)
    ch, ch_imm = mature_impressions(ds, check_start, T)
    raw_tr, y_tr = click_frame(ds, tr)
    raw_ca, y_ca = click_frame(ds, ca)
    raw_ch, y_ch = click_frame(ds, ch)
    current = load_bundle(art / "bundles" / cfg["current"])
    if current.scorer.name != "logistic_folded":
        raise RuntimeError("retrain repeats the serving family: logistic with the folded runtime")
    cand = fit_scorer("logistic", dict(tcfg["models"]["logistic"]), raw_tr, y_tr, tcfg["features"]["ctr_smoothing"], seed)
    cand.calibrator = PlattCalibrator().fit(cand.predict_click(raw_ca, calibrated=False), y_ca)
    cand = fold_linear(cand)

    stream = ReplayStream.load(ds)
    qids = stream.queries["query_id"].to_numpy()
    rel = load_relevance(ds, qids)
    raw = rank_frame(ds, qids, tcfg["protocol"]["fixed_position"])
    nd_new = per_query_ndcg(cand, ds, qids, rel, raw)
    nd_cur = per_query_ndcg(current.scorer, ds, qids, rel, raw)
    buckets = freq_bucket(ds, stream.queries["query_text_id"].to_numpy())
    extra = ds.data_cfg["catalog"]["extra_category"]
    slices = {"all": np.ones(len(qids), bool), "rare_or_unseen": np.isin(buckets, ["rare", "unseen"]),
              "head": buckets == "head", "new_category": stream.queries["query_category"].to_numpy() == extra}
    ndcg = {}
    for name, m in slices.items():
        if m.sum() == 0:
            continue
        d = bootstrap_diff(nd_new[m], nd_cur[m], tcfg["protocol"]["bootstrap_reps"], seed)
        ndcg[name] = {**d, "candidate": float(nd_new[m].mean()), "current": float(nd_cur[m].mean())}

    snapshot = FeatureSnapshot.load(art / "features" / "snapshot_replay_start.npz")
    features = FeatureClient(snapshot)
    probe = Bundle(cand, {"version": cfg["candidate"], "features_version": cand.transformer.version(),
                          "data_version": data_version(ds), "snapshot_schema": list(snapshot.schema)})
    lat = [serve(Ranker(probe), payload(it), features)[2] for _, it in zip(range(cfg["replay_check_requests"]), stream)]
    report = {
        "windows": {"train": [0, calib_start], "calib": [calib_start, check_start], "check": [check_start, T]},
        "rows": {"train": len(tr), "train_clicks": int(y_tr.sum()), "calib": len(ca), "check": len(ch), "check_clicks": int(y_ch.sum()),
                 "immature_excluded": {"train": tr_imm, "calib": ca_imm, "check": ch_imm}},
        "evaluated_on": f"replay queries {len(qids)} x {ds.n_candidates}, hidden relevance (simulation only)",
        "ndcg": ndcg,
        "calibration": calibration_summary(cand.predict_click(raw_ch), y_ch, tcfg["protocol"]["calibration_bins"]),
        "model_call": model_call_latency(cand, ds, int(qids[0])),
        "replay_p95_ms": float(np.quantile(lat, 0.95)),
        "knows_new_category": cand.transformer.is_known_category(extra),
    }
    failed = gate(report, cfg)
    reg = Registry(art, reports_dir(profile) / "retrain_registry.json")
    reg.path.unlink(missing_ok=True)
    reg.set_active(cfg["current"], "serving before retrain")
    if failed:
        decision = f"keep {cfg['current']}: failed {failed}"
    else:
        save_bundle(cand, cfg["candidate"], art, data_version(ds), {"retrained_until_ts": T})
        reg.start_candidate(cfg["candidate"], "passed offline and service gates -> shadow")
        decision = f"{cfg['candidate']} goes to shadow; {cfg['current']} keeps serving until canary completes"
    report |= {"failed_checks": failed, "decision": decision, "registry": reg.state(), "seconds": time.perf_counter() - t0}
    write_json(reports_dir(profile) / "retrain.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    r = run(ap.parse_args().profile)
    for k, v in r["ndcg"].items():
        print(f"{k:15s} new={v['candidate']:.4f} cur={v['current']:.4f} diff={v['diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] n={v['n_queries']}")
    print("ece", round(r["calibration"]["ece"], 4), "call p95", round(r["model_call"]["p95_ms"], 3), "replay p95", round(r["replay_p95_ms"], 3))
    print(r["decision"])


if __name__ == "__main__":
    main()
