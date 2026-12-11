"""NDCG on hidden relevance, query-level bootstrap and click calibration."""

from __future__ import annotations

import numpy as np


def _tiebreak(item_ids: np.ndarray) -> np.ndarray:
    """Deterministic pseudo-random order for equal scores, independent of candidate slot."""
    return (np.asarray(item_ids, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)


def rank_order(scores: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
    """Per-row candidate order, best first. Both arrays are (n_queries, n_candidates)."""
    return np.lexsort((_tiebreak(item_ids), -scores), axis=-1)


def ndcg_at_k(scores: np.ndarray, relevance: np.ndarray, item_ids: np.ndarray, k: int) -> np.ndarray:
    """Per-query NDCG@k with linear gain = relevance."""
    order = rank_order(scores, item_ids)[:, :k]
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (np.take_along_axis(relevance, order, axis=1) * discount).sum(axis=1)
    ideal = (-np.sort(-relevance, axis=1)[:, :k] * discount).sum(axis=1)
    return dcg / ideal


def bootstrap_diff(a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> dict[str, float]:
    """CI of mean(a) - mean(b) resampling whole queries; a and b are paired per query."""
    rng = np.random.default_rng(seed)
    n = len(a)
    d = np.asarray(a) - np.asarray(b)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(reps)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_queries": n, "reps": reps}


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int) -> list[dict[str, float]]:
    """Equal-frequency bins of predicted probability against the observed click rate."""
    order = np.argsort(p, kind="stable")
    rows = []
    for chunk in np.array_split(order, bins):
        rows.append({"n": int(len(chunk)), "mean_pred": float(p[chunk].mean()), "click_rate": float(y[chunk].mean())})
    return rows


def calibration_summary(p: np.ndarray, y: np.ndarray, bins: int) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    table = calibration_table(p, y, bins)
    ece = sum(r["n"] * abs(r["mean_pred"] - r["click_rate"]) for r in table) / len(p)
    return {
        "n": int(len(p)),
        "clicks": int(y.sum()),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "ece": float(ece),
        "mean_pred": float(p.mean()),
        "click_rate": float(y.mean()),
    }
