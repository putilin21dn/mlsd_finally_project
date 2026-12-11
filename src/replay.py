"""Reproducible replay of the stream through the serving code, with incidents and simulated clicks.

Run: python -m src.replay --profile full
Serves the replay period with the monitored bundle, injects the contract break from
configs/monitor.toml, simulates views and clicks on the served top-20 and writes
reports/<profile>/replay/{requests,clicks}.parquet for src.monitor.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from pydantic import ValidationError

from data.generate import simulate_clicks
from src.bundle import load_bundle
from src.common import artifacts_dir, load_config, reports_dir
from src.dataset import Dataset, load_dataset, load_relevance
from src.features import FeatureSnapshot
from src.service import FeatureClient, FeatureUnavailable, Ranker, RankRequest

SHOWN = 20


@dataclass
class StreamItem:
    query_id: int
    ts: int
    user_id: int
    client: str
    query_category: int
    query_text_id: int
    item_ids: np.ndarray
    text_sim: np.ndarray
    row: int                           # index into the replay relevance matrix


@dataclass
class ReplayStream:
    ds: Dataset
    queries: pd.DataFrame
    start_ts: int
    relevance: np.ndarray = field(repr=False)

    @classmethod
    def load(cls, ds: Dataset, end_minute: float | None = None) -> "ReplayStream":
        q = ds.queries[ds.queries["period"] == "replay"].reset_index(drop=True)
        start = ds.bounds.replay_start
        if end_minute is not None:
            q = q[q["event_ts"] < start + end_minute * 60].reset_index(drop=True)
        return cls(ds, q, start, load_relevance(ds, q["query_id"].to_numpy()))

    def __iter__(self) -> Iterator[StreamItem]:
        k = self.ds.n_candidates
        items = self.ds.candidates["item_id"].to_numpy()
        sims = self.ds.candidates["text_sim"].to_numpy()
        for row, r in enumerate(self.queries.itertuples(index=False)):
            sl = slice(r.query_id * k, (r.query_id + 1) * k)
            yield StreamItem(int(r.query_id), int(r.event_ts), int(r.user_id), str(r.client), int(r.query_category),
                             int(r.query_text_id), items[sl], sims[sl], row)


def payload(item: StreamItem, text_sim_scale: float = 1.0) -> dict[str, Any]:
    return {
        "request_id": f"q{item.query_id:07d}",
        "user_id": item.user_id,
        "query_category": item.query_category,
        "request_ts": item.ts,
        "client": item.client,
        "candidates": [{"item_id": int(i), "text_sim": float(s) * text_sim_scale} for i, s in zip(item.item_ids, item.text_sim)],
    }


def serve(ranker: Ranker, body: dict[str, Any], features: FeatureClient,
          fault: Callable[[], bool] | None = None) -> tuple[int, dict[str, Any] | None, float]:
    """Same steps as the HTTP handler without the socket: validate, fetch, rank, serialize."""
    t0 = time.perf_counter_ns()
    try:
        req = RankRequest.model_validate(body)
    except ValidationError:
        return 422, None, (time.perf_counter_ns() - t0) / 1e6
    try:
        if fault is not None and fault():
            raise RuntimeError("injected replica failure")
        ids = np.fromiter((c.item_id for c in req.candidates), dtype=np.int64, count=len(req.candidates))
        try:
            feats, reason = features.lookup(ids), None
        except FeatureUnavailable:
            feats, reason = None, "feature_unavailable"
        out = ranker.rank(req, feats, reason)
        json.dumps(out)
    except Exception:
        return 500, None, (time.perf_counter_ns() - t0) / 1e6
    return 200, out, (time.perf_counter_ns() - t0) / 1e6


def simulate_feedback(item: StreamItem, ranking: list[int], relevance_row: np.ndarray, rng: np.random.Generator,
                      click_cfg: dict[str, Any]) -> tuple[pd.DataFrame, float]:
    """Views and clicks on the served top-20; returns click events and the hidden NDCG reference."""
    top = np.asarray(ranking[:SHOWN])
    sorter = np.argsort(item.item_ids)
    slots = sorter[np.searchsorted(item.item_ids[sorter], top)]
    rel = relevance_row[slots].astype(np.float64)
    pos = np.arange(1, len(top) + 1)
    clicked, _, click_ts, arrival_ts = simulate_clicks(rel, pos, np.full(len(top), item.ts), rng, click_cfg)
    events = pd.DataFrame({"query_id": item.query_id, "item_id": top[clicked], "position": pos[clicked],
                           "click_ts": click_ts, "arrival_ts": arrival_ts})
    disc = 1.0 / np.log2(np.arange(2, 12))
    ideal = (-np.sort(-relevance_row)[:10] * disc).sum()
    return events, float((rel[:10] * disc[: min(10, len(rel))]).sum() / ideal)


def record(item: StreamItem, version: str, status: int, out: dict[str, Any] | None, latency_ms: float,
           ndcg: float | None, role: str = "serve") -> dict[str, Any]:
    return {
        "query_id": item.query_id, "ts": item.ts, "user_id": item.user_id, "client": item.client,
        "query_category": item.query_category, "query_text_id": item.query_text_id, "version": version, "role": role,
        "status": status, "latency_ms": latency_ms,
        "source": None if out is None else out["source"],
        "degraded": None if out is None else out["degraded"],
        "unknown_category": None if out is None else out["unknown_category"],
        "unknown_items": None if out is None else out["unknown_items"],
        "top1_score": None if out is None else out["scores"][0],
        "top10": None if out is None else out["ranking"][:10],
        "hidden_ndcg10": ndcg,
    }


def run_monitor_replay(profile: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = load_dataset(profile)
    mcfg = load_config("monitor")
    inc = mcfg["incident"]["contract"]
    bundle = load_bundle(artifacts_dir(profile) / "bundles" / mcfg["monitor"]["bundle"])
    snapshot = FeatureSnapshot.load(artifacts_dir(profile) / "features" / "snapshot_replay_start.npz")
    bundle.check_snapshot(snapshot)
    ranker, features = Ranker(bundle), FeatureClient(snapshot)
    stream = ReplayStream.load(ds)
    rng = np.random.default_rng(np.random.SeedSequence([ds.data_cfg["seed"], 7]))
    t_lo, t_hi = stream.start_ts + inc["start_minute"] * 60, stream.start_ts + inc["end_minute"] * 60
    rows, clicks = [], []
    for item in stream:
        broken = item.client == inc["client"] and t_lo <= item.ts < t_hi
        status, out, ms = serve(ranker, payload(item, inc["text_sim_scale"] if broken else 1.0), features)
        ndcg = None
        if out is not None:
            ev, ndcg = simulate_feedback(item, out["ranking"], stream.relevance[item.row], rng, ds.data_cfg["clicks"])
            clicks.append(ev)
        rows.append(record(item, bundle.version, status, out, ms, ndcg) | {"contract_break_injected": broken})
    req = pd.DataFrame(rows)
    clk = pd.concat(clicks, ignore_index=True) if clicks else pd.DataFrame()
    out_dir = reports_dir(profile) / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    req.drop(columns=["top10"]).to_parquet(out_dir / "requests.parquet", index=False)
    clk.to_parquet(out_dir / "clicks.parquet", index=False)
    return req, clk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    args = ap.parse_args()
    t0 = time.perf_counter()
    req, clk = run_monitor_replay(args.profile)
    print(f"replay: {len(req)} requests, {len(clk)} clicks, statuses {req['status'].value_counts().to_dict()}, "
          f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
