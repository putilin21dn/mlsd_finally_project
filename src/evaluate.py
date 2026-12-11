"""Offline evaluation. `main` opens the test period once, after selection.json exists.

Run: python -m src.evaluate --profile full
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from src.bundle import load_bundle
from src.common import artifacts_dir, read_json, reports_dir, write_json
from src.dataset import Dataset, click_frame, load_dataset, load_relevance, mature_impressions, queries_between, rank_frame
from src.metrics import bootstrap_diff, calibration_summary, calibration_table, ndcg_at_k
from src.models import Scorer


def per_query_ndcg(scorer: Scorer, ds: Dataset, qids: np.ndarray, rel: np.ndarray, raw: dict | None = None) -> np.ndarray:
    k = ds.n_candidates
    cfg = ds.train_cfg["protocol"]
    raw = raw if raw is not None else rank_frame(ds, qids, cfg["fixed_position"])
    scores = scorer.rank_scores(raw).reshape(len(qids), k)
    items = ds.candidates["item_id"].to_numpy()[(qids[:, None] * k + np.arange(k)).ravel()].reshape(len(qids), k)
    return ndcg_at_k(scores, rel, items, cfg["ndcg_k"])


def query_slices(ds: Dataset, qids: np.ndarray) -> dict[str, np.ndarray]:
    """Slices fixed in configs/train.toml; frequencies come from the train period only."""
    s_cfg = ds.train_cfg["slices"]
    q = ds.queries
    train_counts = q.loc[q["event_ts"] < ds.bounds.valid_start, "query_text_id"].value_counts()
    counts = q.loc[qids, "query_text_id"].map(train_counts).fillna(0).to_numpy()
    k = ds.n_candidates
    match_share = ds.candidates["cat_match"].to_numpy()[(qids[:, None] * k + np.arange(k)).ravel()].reshape(len(qids), k).mean(axis=1)
    rare = counts <= s_cfg["rare_query_max_train_count"]
    return {
        "all": np.ones(len(qids), dtype=bool),
        "rare_query": rare,
        "head_query": ~rare,
        "low_match": match_share <= s_cfg["low_match_max_share"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    art, rep = artifacts_dir(args.profile), reports_dir(args.profile)
    selection = read_json(rep / "selection.json")
    ds = load_dataset(args.profile)
    b = ds.bounds
    cfg = ds.train_cfg["protocol"]
    seed = ds.data_cfg["seed"]

    test_q = queries_between(ds, b.test_start, b.replay_start)
    rel = load_relevance(ds, test_q)
    raw = rank_frame(ds, test_q, cfg["fixed_position"])
    compared = {name: load_bundle(art / "bundles" / v).scorer for name, v in selection["compare_on_test"].items()}
    ndcg = {name: per_query_ndcg(s, ds, test_q, rel, raw) for name, s in compared.items()}
    slices = query_slices(ds, test_q)
    chosen = selection["chosen_name"]

    rows = []
    for sname, mask in slices.items():
        for name, v in ndcg.items():
            rows.append({"slice": sname, "model": name, "n_queries": int(mask.sum()), "ndcg10": float(v[mask].mean())})
    pd.DataFrame(rows).to_csv(rep / "test_ndcg.csv", index=False)

    diffs = []
    for base in [n for n in ndcg if n != chosen]:
        for sname, mask in slices.items():
            d = bootstrap_diff(ndcg[chosen][mask], ndcg[base][mask], cfg["bootstrap_reps"], seed)
            diffs.append({"slice": sname, "model": chosen, "baseline": base, **d})
    pd.DataFrame(diffs).to_csv(rep / "test_diff_ci.csv", index=False)

    test_imps, immature = mature_impressions(ds, b.test_start, b.replay_start)
    craw, y = click_frame(ds, test_imps)
    calib = {}
    tables = []
    for name in selection["calibration_models"]:
        s = compared[name]
        for calibrated in (False, True):
            p = s.predict_click(craw, calibrated=calibrated)
            key = f"{name}_{'platt' if calibrated else 'raw'}"
            calib[key] = calibration_summary(p, y, cfg["calibration_bins"])
            tables += [{"model": key, "bin": i, **r} for i, r in enumerate(calibration_table(p, y, cfg["calibration_bins"]))]
    pd.DataFrame(tables).to_csv(rep / "test_calibration_bins.csv", index=False)

    write_json(rep / "test.json", {
        "opened_after": "selection.json",
        "test_queries": int(len(test_q)),
        "test_candidates": int(len(test_q) * ds.n_candidates),
        "relevant_candidates_rel_ge_0_5": int((rel >= 0.5).sum()),
        "test_impressions_mature": int(len(test_imps)),
        "test_impressions_immature_excluded": immature,
        "test_clicks": int(y.sum()),
        "slice_sizes": {k: int(v.sum()) for k, v in slices.items()},
        "calibration": calib,
    })
    print(pd.DataFrame(rows).pivot(index="slice", columns="model", values="ndcg10").round(4))
    print(pd.DataFrame(diffs)[["slice", "baseline", "diff", "ci_low", "ci_high"]].round(4))
    print({k: {m: round(v, 4) for m, v in d.items() if m in ("brier", "ece", "log_loss")} for k, d in calib.items()})


if __name__ == "__main__":
    main()
