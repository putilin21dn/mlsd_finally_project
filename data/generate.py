"""Synthetic search stream: catalog, queries with 500 candidates, logged impressions, clicks.

Run: python -m data.generate --profile full
Hidden generator variables (relevance, item quality, category bias, query noise, views)
are written to `hidden/` and must never reach the feature builder.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common import code_version, data_dir, frame_hash, load_config, sha256_file, write_json

DAY = 86_400


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def relevance_logit(
    cat_match: np.ndarray,
    text_sim: np.ndarray,
    popularity: np.ndarray,
    category_bias: np.ndarray,
    item_quality: np.ndarray,
    rel_cfg: dict[str, float],
) -> np.ndarray:
    """Noise-free logit of hidden relevance."""
    return (
        rel_cfg["intercept"]
        + category_bias
        + rel_cfg["w_cat"] * cat_match
        + rel_cfg["w_text"] * text_sim
        + rel_cfg["w_cat_text"] * cat_match * text_sim
        + rel_cfg["w_pop"] * popularity
        + item_quality
    )


def view_probability(position: np.ndarray, click_cfg: dict[str, float]) -> np.ndarray:
    return click_cfg["view_scale"] * np.asarray(position, dtype=float) ** (-click_cfg["view_power"])


def simulate_clicks(
    relevance: np.ndarray,
    position: np.ndarray,
    shown_ts: np.ndarray,
    rng: np.random.Generator,
    click_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Position-based click model. Returns (clicked, viewed, click_ts, arrival_ts) for clicked rows."""
    viewed = rng.random(len(relevance)) < view_probability(position, click_cfg)
    clicked = viewed & (rng.random(len(relevance)) < relevance)
    n = int(clicked.sum())
    delay = np.minimum(rng.exponential(click_cfg["click_delay_mean_s"], n), click_cfg["click_window_s"] - 1)
    click_ts = shown_ts[clicked] + delay.astype(np.int64)
    arrival_ts = click_ts + rng.integers(0, click_cfg["arrival_delay_max_s"] + 1, n)
    return clicked, viewed, click_ts, arrival_ts


def _query_times(rng: np.random.Generator, sizes: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    periods = [("train", sizes["train_days"]), ("valid", sizes["valid_days"]), ("test", sizes["test_days"])]
    ts, labels, day = [], [], 0
    for name, n_days in periods:
        for _ in range(n_days):
            t = np.sort(rng.integers(day * DAY, (day + 1) * DAY, sizes["queries_per_day"]))
            ts.append(t)
            labels.append(np.full(len(t), name))
            day += 1
    start = day * DAY
    n_replay = int(sizes["replay_minutes"] * 60 * sizes["replay_rps"])
    ts.append(np.sort(rng.integers(start, start + sizes["replay_minutes"] * 60, n_replay)))
    labels.append(np.full(n_replay, "replay"))
    return np.concatenate(ts).astype(np.int64), np.concatenate(labels)


def generate(profile: str, out: Path | None = None) -> dict[str, Any]:
    cfg = load_config("data")
    sizes = cfg["sizes"][profile]
    cat_cfg, q_cfg, rel_cfg = cfg["catalog"], cfg["queries"], cfg["relevance"]
    pol_cfg, click_cfg, rep_cfg = cfg["logging_policy"], cfg["clicks"], cfg["replay"]
    out = out or data_dir(profile)
    (out / "hidden").mkdir(parents=True, exist_ok=True)
    rng_catalog, rng_queries, rng_cand, rng_rel, rng_log = (
        np.random.default_rng(s) for s in np.random.SeedSequence(cfg["seed"]).spawn(5)
    )

    # Catalog. Category `extra_category` exists in the catalog but is queried only after drift.
    n_items, n_cat = sizes["n_items"], sizes["n_categories"]
    extra = cat_cfg["extra_category"]
    item_category = rng_catalog.integers(0, extra + 1, n_items).astype(np.int16)
    popularity = rng_catalog.beta(*cat_cfg["popularity_beta"], n_items).astype(np.float32)
    item_quality = rng_catalog.normal(0, cat_cfg["item_quality_sd"], n_items).astype(np.float32)
    category_bias = rng_catalog.normal(0, cat_cfg["category_bias_sd"], extra + 1).astype(np.float32)

    # Query texts with Zipf popularity; rank 0 is the most frequent one.
    n_texts = sizes["n_query_texts"]
    text_category = rng_queries.integers(0, n_cat, n_texts).astype(np.int16)
    zipf_p = 1.0 / np.arange(1, n_texts + 1) ** q_cfg["zipf_a"]
    zipf_p /= zipf_p.sum()
    text_noise = rel_cfg["noise_sd_head"] + (rel_cfg["noise_sd_tail"] - rel_cfg["noise_sd_head"]) * (
        np.arange(n_texts) / max(n_texts - 1, 1)
    )

    event_ts, period = _query_times(rng_queries, sizes)
    n_q = len(event_ts)
    query_text = rng_queries.choice(n_texts, n_q, p=zipf_p)
    query_category = text_category[query_text].copy()
    noise_sd = text_noise[query_text].copy()

    replay_start = event_ts[period == "replay"].min() if (period == "replay").any() else np.inf
    drift = (period == "replay") & (event_ts >= replay_start + rep_cfg["drift_start_minute"] * 60)
    tail_min = min(rep_cfg["rare_text_min_rank"], n_texts // 4)
    tail_p = zipf_p[tail_min:] / zipf_p[tail_min:].sum()
    to_tail = drift & (rng_queries.random(n_q) < rep_cfg["rare_text_share_after"])
    query_text[to_tail] = tail_min + rng_queries.choice(n_texts - tail_min, int(to_tail.sum()), p=tail_p)
    query_category[to_tail] = text_category[query_text[to_tail]]
    noise_sd[to_tail] = text_noise[query_text[to_tail]]
    to_new = drift & ~to_tail & (rng_queries.random(n_q) < rep_cfg["new_category_share_after"])
    query_text[to_new] = n_texts + rng_queries.integers(0, 50, int(to_new.sum()))
    query_category[to_new] = extra
    noise_sd[to_new] = rel_cfg["noise_sd_tail"]

    queries = pd.DataFrame(
        {
            "query_id": np.arange(n_q, dtype=np.int32),
            "event_ts": event_ts,
            "period": period,
            "user_id": rng_queries.integers(0, sizes["n_users"], n_q).astype(np.int32),
            "client": rng_queries.choice(q_cfg["clients"], n_q, p=q_cfg["client_p"]),
            "query_text_id": query_text.astype(np.int32),
            "query_category": query_category.astype(np.int16),
        }
    )

    # 500 unique candidates per query: a Beta share from the query category, the rest elsewhere.
    k = q_cfg["n_candidates"]
    order = np.argsort(item_category, kind="stable")
    bounds = np.searchsorted(item_category[order], np.arange(extra + 2))
    cand_item = np.empty((n_q, k), dtype=np.int32)
    match_share = rng_cand.beta(*q_cfg["match_share_beta"], n_q)
    for i in range(n_q):
        c = query_category[i]
        pool = order[bounds[c] : bounds[c + 1]]
        n_match = min(rng_cand.binomial(k, match_share[i]), len(pool))
        same = rng_cand.choice(pool, n_match, replace=False)
        other = rng_cand.choice(n_items, k + k // 2, replace=False)
        other = other[item_category[other] != c][: k - n_match]
        cand_item[i] = np.concatenate([same, other])
    cat_match = (item_category[cand_item] == query_category[:, None]).astype(np.int8)
    text_sim = np.where(
        cat_match == 1,
        rng_cand.beta(*q_cfg["text_sim_match_beta"], (n_q, k)),
        rng_cand.beta(*q_cfg["text_sim_other_beta"], (n_q, k)),
    ).astype(np.float32)

    logit = relevance_logit(
        cat_match, text_sim, popularity[cand_item], category_bias[query_category][:, None], item_quality[cand_item], rel_cfg
    )
    relevance = _sigmoid(logit + rng_rel.normal(0, 1, (n_q, k)) * noise_sd[:, None]).astype(np.float32)

    query_rep = np.repeat(np.arange(n_q, dtype=np.int32), k)
    candidates = pd.DataFrame(
        {"query_id": query_rep, "item_id": cand_item.ravel(), "cat_match": cat_match.ravel(), "text_sim": text_sim.ravel()}
    )
    hidden_rel = pd.DataFrame({"query_id": query_rep, "item_id": cand_item.ravel(), "relevance": relevance.ravel()})

    # Logged impressions: top-20 of the production ranker on train/valid/test queries only.
    logged = np.flatnonzero(period != "replay")
    pol_score = pol_cfg["w_text"] * text_sim[logged] + pol_cfg["w_cat"] * cat_match[logged]
    pol_score = pol_score + rng_log.normal(0, pol_cfg["noise_sd"], pol_score.shape)
    explore = rng_log.random(len(logged)) < pol_cfg["explore_share"]
    pol_score[explore] = rng_log.random((int(explore.sum()), k))
    shown_n = pol_cfg["shown"]
    top = np.argpartition(-pol_score, shown_n, axis=1)[:, :shown_n]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(pol_score, top, axis=1), axis=1), axis=1)
    imp_q = np.repeat(logged, shown_n)
    imp_slot = top.ravel()
    imp_pos = np.tile(np.arange(1, shown_n + 1), len(logged))
    shown_ts = event_ts[imp_q]
    imp_rel = relevance[imp_q, imp_slot]
    clicked, viewed, click_ts, arrival_ts = simulate_clicks(imp_rel, imp_pos, shown_ts, rng_log, click_cfg)
    impressions = pd.DataFrame(
        {
            "query_id": imp_q.astype(np.int32),
            "item_id": cand_item[imp_q, imp_slot],
            "position": imp_pos.astype(np.int16),
            "explore": np.repeat(explore, shown_n),
            "shown_ts": shown_ts,
            "label_ready_ts": shown_ts + click_cfg["label_ready_s"],
        }
    )
    clicks = pd.DataFrame(
        {
            "query_id": imp_q[clicked].astype(np.int32),
            "item_id": cand_item[imp_q[clicked], imp_slot[clicked]],
            "click_ts": click_ts,
            "arrival_ts": arrival_ts,
        }
    ).sort_values("arrival_ts", kind="stable", ignore_index=True)

    tables = {
        "items.parquet": pd.DataFrame({"item_id": np.arange(n_items, dtype=np.int32), "category": item_category, "popularity": popularity}),
        "queries.parquet": queries,
        "candidates.parquet": candidates,
        "impressions.parquet": impressions,
        "clicks.parquet": clicks,
        "hidden/relevance.parquet": hidden_rel,
        "hidden/items.parquet": pd.DataFrame({"item_id": np.arange(n_items, dtype=np.int32), "item_quality": item_quality}),
        "hidden/categories.parquet": pd.DataFrame({"category": np.arange(extra + 1, dtype=np.int16), "category_bias": category_bias}),
        "hidden/queries.parquet": pd.DataFrame({"query_id": queries["query_id"], "noise_sd": noise_sd.astype(np.float32)}),
        "hidden/views.parquet": impressions[["query_id", "item_id"]].assign(viewed=viewed, clicked=clicked),
    }
    files = {}
    for name, df in tables.items():
        path = out / name
        df.to_parquet(path, index=False, compression="zstd")
        files[name] = {"rows": len(df), "content_sha256": frame_hash(df), "file_sha256": sha256_file(path)}

    bounds_ts = {p: [int(event_ts[period == p].min()), int(event_ts[period == p].max())] for p in np.unique(period)}
    manifest = {
        "profile": profile,
        "seed": cfg["seed"],
        "origin": cfg["origin"],
        "code_version": code_version(),
        "period_event_ts": bounds_ts,
        "replay_drift_start_ts": int(replay_start + rep_cfg["drift_start_minute"] * 60) if np.isfinite(replay_start) else None,
        "files": files,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full", choices=["full", "smoke"])
    args = ap.parse_args()
    t0 = time.perf_counter()
    m = generate(args.profile)
    rows = {k: v["rows"] for k, v in m["files"].items()}
    print(f"generated {args.profile} in {time.perf_counter() - t0:.1f}s: {rows}")


if __name__ == "__main__":
    main()
