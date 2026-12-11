"""Baseline ladder on one protocol, selection on valid, calibrator on a separate valid part.

Run: python -m src.train --profile full
Writes bundles to artifacts/<profile>/bundles and reports/<profile>/{ladder.csv,selection.json,train_manifest.json}.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import sklearn

from src.bundle import save_bundle
from src.common import artifacts_dir, code_version, git_head, read_json, reports_dir, write_json
from src.dataset import Dataset, click_frame, load_dataset, load_relevance, mature_impressions, queries_between, rank_frame
from src.evaluate import per_query_ndcg
from src.features import FeatureSnapshot
from src.metrics import calibration_summary
from src.models import PlattCalibrator, Scorer, fit_scorer, fold_linear
from src.timing import measure_calls, summarize_ms


def data_version(ds: Dataset) -> str:
    m = read_json(ds.root / "manifest.json")
    joined = "".join(f"{k}:{v['content_sha256']}" for k, v in sorted(m["files"].items()))
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def model_call_latency(scorer: Scorer, ds: Dataset, qid: int, warmup: int = 20, reps: int = 200) -> dict[str, float]:
    """One 500-candidate call of the transformer and model, the share of the request the model owns."""
    raw = rank_frame(ds, np.array([qid]), ds.train_cfg["protocol"]["fixed_position"])
    return summarize_ms(measure_calls(lambda: scorer.rank_scores(raw), warmup, reps))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train(profile: str) -> dict:
    t_start = time.perf_counter()
    ds = load_dataset(profile)
    tcfg, b = ds.train_cfg, ds.bounds
    seed = ds.data_cfg["seed"]
    smoothing = tcfg["features"]["ctr_smoothing"]
    art, rep = artifacts_dir(profile), reports_dir(profile)
    rep.mkdir(parents=True, exist_ok=True)
    dv = data_version(ds)

    train_imps, train_immature = mature_impressions(ds, 0, b.valid_start)
    sel_imps, sel_immature = mature_impressions(ds, b.valid_start, b.calib_start)
    cal_imps, cal_immature = mature_impressions(ds, b.calib_start, b.test_start)
    raw_tr, y_tr = click_frame(ds, train_imps)
    raw_sel, y_sel = click_frame(ds, sel_imps)
    raw_cal, y_cal = click_frame(ds, cal_imps)
    sel_q = queries_between(ds, b.valid_start, b.calib_start)
    sel_rel = load_relevance(ds, sel_q)
    sel_rank_raw = rank_frame(ds, sel_q, tcfg["protocol"]["fixed_position"])
    bench_qid = int(sel_q[0])

    hgb_constraints = {k: v for k, v in tcfg["models"]["hgb"].items() if k != "grid"}
    ladder = [("constant", {}), ("rule", {}), ("logistic", dict(tcfg["models"]["logistic"]))]
    ladder += [(f"hgb_{i}", dict(p)) for i, p in enumerate(tcfg["models"]["hgb"]["grid"])]
    rows, scorers = [], {}
    for name, params in ladder:
        t0 = time.perf_counter()
        s = fit_scorer(name, params, raw_tr, y_tr, smoothing, seed, hgb_constraints)
        fit_s = time.perf_counter() - t0
        scorers[name] = s
        ndcg = per_query_ndcg(s, ds, sel_q, sel_rel, sel_rank_raw)
        lat = model_call_latency(s, ds, bench_qid)
        ll = log_loss(s.predict_click(raw_sel, calibrated=False), y_sel) if name != "rule" else None
        rows.append({"model": name, "complexity": s.complexity, "params": str(params), "valid_ndcg10": float(ndcg.mean()),
                     "valid_click_log_loss": ll, "fit_s": fit_s, "call_median_ms": lat["median_ms"], "call_p95_ms": lat["p95_ms"]})
        print(f"{name:10s} ndcg={ndcg.mean():.4f} logloss={ll} fit={fit_s:.1f}s p95={lat['p95_ms']:.2f}ms", flush=True)
    ladder_df = pd.DataFrame(rows)

    # Selection on valid_select only: best NDCG, then the simplest rung within tolerance and budget.
    proto = tcfg["protocol"]
    best = ladder_df["valid_ndcg10"].max()
    eligible = ladder_df[(ladder_df["valid_ndcg10"] >= best - proto["tie_tolerance"]) & (ladder_df["call_p95_ms"] <= proto["model_call_budget_ms"])]
    if eligible.empty:
        raise RuntimeError("no model within tolerance and latency budget; budget is not lowered")
    chosen_name = eligible.sort_values(["complexity", "valid_ndcg10"], ascending=[True, False]).iloc[0]["model"]
    ladder_df["chosen"] = ladder_df["model"] == chosen_name
    ladder_df.to_csv(rep / "ladder.csv", index=False)

    chosen = scorers[chosen_name]
    hgb_df = ladder_df[ladder_df["model"].str.startswith("hgb")]
    best_hgb = scorers[hgb_df.sort_values("valid_ndcg10", ascending=False).iloc[0]["model"]]
    calib_report = {}
    for s in {id(x): x for x in (chosen, best_hgb)}.values():
        s.calibrator = PlattCalibrator().fit(s.predict_click(raw_cal, calibrated=False), y_cal)
        calib_report[s.name] = {
            "valid_select_raw": calibration_summary(s.predict_click(raw_sel, calibrated=False), y_sel, proto["calibration_bins"]),
            "valid_select_platt": calibration_summary(s.predict_click(raw_sel), y_sel, proto["calibration_bins"]),
        }

    # Optimization: fold scaler+coefficients for logistic. Other winners keep the same scores as v2f
    # so release/monitor/service always load a fixed serving name.
    bundles = {"v1": scorers["rule"], "v2": chosen, "hgb": best_hgb, "constant": scorers["constant"]}
    if chosen.name == "logistic":
        folded = fold_linear(chosen)
        X_sel = chosen.transformer.transform(sel_rank_raw)
        max_diff = float(np.max(np.abs(chosen.estimator.pipe.decision_function(np.where(np.isnan(X_sel), -1.0, X_sel))
                                       - folded.estimator.decision_function(X_sel))))
        limit = tcfg["optimize"]["max_abs_logit_diff"]
        if max_diff > limit:
            raise RuntimeError(f"folded logits differ by {max_diff}, limit {limit}")
        bundles["v2f"] = folded
        optimize = {"method": "folded_linear", "before": "v2", "after": "v2f",
                    "max_abs_logit_diff": max_diff, "limit": limit, "quality_ok": True}
    else:
        bundles["v2f"] = chosen
        optimize = {"method": "identity_alias", "before": "v2", "after": "v2f",
                    "max_abs_logit_diff": 0.0, "limit": tcfg["optimize"]["max_abs_logit_diff"],
                    "quality_ok": True, "note": "fold applies only to logistic; serving alias keeps the chosen model"}

    ndcg_of = dict(zip(ladder_df["model"], ladder_df["valid_ndcg10"]))
    for v, s in bundles.items():
        save_bundle(s, v, art, dv, {"valid_ndcg10": float(ndcg_of.get(s.name, ndcg_of[chosen.name]))})

    feat_dir = art / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    for tag, ts in (("test_start", b.test_start), ("replay_start", b.replay_start)):
        FeatureSnapshot.build(ds.items, ds.history, ts).save(feat_dir / f"snapshot_{tag}.npz")

    compare_on_test = {"rule": "v1", chosen_name: "v2"}
    if best_hgb.name != chosen_name:
        compare_on_test[best_hgb.name] = "hgb"
    calib_names = [chosen_name] + ([best_hgb.name] if best_hgb.name != chosen_name else [])
    selection = {
        "chosen_name": chosen_name,
        "chosen_version": "v2",
        "serving_version": "v2f",
        "production_version": "v1",
        "rule": "max valid NDCG@10, then lowest complexity within tie_tolerance and model_call_budget_ms",
        "best_valid_ndcg10": float(best),
        "compare_on_test": compare_on_test,
        "calibration_models": calib_names,
        "optimize": optimize,
    }
    write_json(rep / "selection.json", selection)

    def split_info(imps: pd.DataFrame, immature: int, start: int, end: int) -> dict:
        return {"start_ts": start, "end_ts": end, "impressions": len(imps), "clicks": int(imps["clicked"].sum()),
                "queries": int(imps["query_id"].nunique()), "immature_excluded": immature}

    manifest = {
        "profile": profile,
        "seed": seed,
        "data_version": dv,
        "code_version": code_version(),
        "git_head": git_head(),
        "python": sys.version.split()[0],
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "bounds": b.__dict__,
        "splits": {
            "train": split_info(train_imps, train_immature, 0, b.valid_start),
            "valid_select": {**split_info(sel_imps, sel_immature, b.valid_start, b.calib_start), "ndcg_queries": int(len(sel_q))},
            "valid_calib": split_info(cal_imps, cal_immature, b.calib_start, b.test_start),
        },
        "transformer": {"categories": len(chosen.transformer.categories), "ctr_prior": chosen.transformer.ctr_prior,
                        "popularity_fill": chosen.transformer.popularity_fill},
        "calibration_valid": calib_report,
        "total_train_s": time.perf_counter() - t_start,
    }
    write_json(rep / "train_manifest.json", manifest)
    print(ladder_df[["model", "valid_ndcg10", "valid_click_log_loss", "fit_s", "call_p95_ms", "chosen"]].round(4).to_string(index=False))
    print(f"chosen={chosen_name} optimize={optimize['method']} total={manifest['total_train_s']:.0f}s")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    train(ap.parse_args().profile)


if __name__ == "__main__":
    main()
