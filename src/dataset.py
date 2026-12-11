"""Loading generated data, time boundaries and point-in-time frames for training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import data_dir, load_config
from src.features import ItemHistory, label_events, offline_item_features, raw_from_store

DAY = 86_400


@dataclass(frozen=True)
class Bounds:
    valid_start: int
    calib_start: int
    test_start: int
    replay_start: int


def bounds_for(profile: str) -> Bounds:
    s = load_config("data")["sizes"][profile]
    tr, va, te = s["train_days"], s["valid_days"], s["test_days"]
    return Bounds(tr * DAY, (tr + va // 2) * DAY, (tr + va) * DAY, (tr + va + te) * DAY)


@dataclass
class Dataset:
    """Observable tables only. Hidden relevance is read separately by evaluation code."""

    profile: str
    root: Path
    items: pd.DataFrame
    queries: pd.DataFrame
    candidates: pd.DataFrame
    impressions: pd.DataFrame
    clicks: pd.DataFrame
    data_cfg: dict
    train_cfg: dict

    @cached_property
    def labeled(self) -> pd.DataFrame:
        c = self.data_cfg["clicks"]
        return label_events(self.impressions, self.clicks, c["click_window_s"], c["label_ready_s"])

    @cached_property
    def history(self) -> ItemHistory:
        f = self.train_cfg["features"]
        return ItemHistory(self.labeled, f["history_window_s"], self.data_cfg["clicks"]["label_ready_s"], f["snapshot_period_s"])

    @property
    def bounds(self) -> Bounds:
        return bounds_for(self.profile)

    @property
    def n_candidates(self) -> int:
        return self.data_cfg["queries"]["n_candidates"]


def load_dataset(profile: str, root: Path | None = None) -> Dataset:
    root = root or data_dir(profile)
    ds = Dataset(
        profile,
        root,
        pd.read_parquet(root / "items.parquet"),
        pd.read_parquet(root / "queries.parquet"),
        pd.read_parquet(root / "candidates.parquet"),
        pd.read_parquet(root / "impressions.parquet"),
        pd.read_parquet(root / "clicks.parquet"),
        load_config("data"),
        load_config("train"),
    )
    k = ds.n_candidates
    assert np.array_equal(ds.queries["query_id"].to_numpy(), np.arange(len(ds.queries)))
    assert len(ds.candidates) == len(ds.queries) * k
    return ds


def load_relevance(ds: Dataset, query_ids: np.ndarray) -> np.ndarray:
    """Hidden synthetic relevance as an (n_queries, 500) matrix, for quality checks only."""
    rel = pd.read_parquet(ds.root / "hidden" / "relevance.parquet", columns=["relevance"])["relevance"].to_numpy()
    k = ds.n_candidates
    idx = (np.asarray(query_ids)[:, None] * k + np.arange(k)).ravel()
    return rel[idx].reshape(len(query_ids), k)


def mature_impressions(ds: Dataset, start: int, cutoff: int) -> tuple[pd.DataFrame, int]:
    """Impressions shown in [start, cutoff) whose label is ready by `cutoff`; also the immature count."""
    imp = ds.labeled
    in_range = (imp["shown_ts"] >= start) & (imp["shown_ts"] < cutoff)
    ready = imp["label_ready_ts"] <= cutoff
    return imp.loc[in_range & ready].reset_index(drop=True), int((in_range & ~ready).sum())


def click_frame(ds: Dataset, imps: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Raw features as of each impression time, at the logged position, and the click label."""
    cand = ds.candidates
    block = cand[cand["query_id"].isin(np.unique(imps["query_id"].to_numpy()))]
    merged = imps.merge(block[["query_id", "item_id", "text_sim"]], on=["query_id", "item_id"], how="left", validate="1:1")
    assert merged["text_sim"].notna().all()
    qinfo = ds.queries.set_index("query_id").loc[merged["query_id"]]
    as_of = qinfo["event_ts"].to_numpy()
    item_ids = merged["item_id"].to_numpy()
    feats = offline_item_features(ds.items, ds.history, item_ids, as_of)
    raw = raw_from_store(qinfo["query_category"].to_numpy(), item_ids, merged["text_sim"].to_numpy(), merged["position"].to_numpy(), feats)
    return raw, merged["clicked"].to_numpy()


def rank_frame(ds: Dataset, query_ids: np.ndarray, position: int) -> dict[str, np.ndarray]:
    """All 500 candidates of each query at one fixed position, features as of the query time."""
    k = ds.n_candidates
    query_ids = np.asarray(query_ids)
    idx = (query_ids[:, None] * k + np.arange(k)).ravel()
    cand = ds.candidates.iloc[idx]
    qinfo = ds.queries.iloc[query_ids]
    as_of = np.repeat(qinfo["event_ts"].to_numpy(), k)
    item_ids = cand["item_id"].to_numpy()
    feats = offline_item_features(ds.items, ds.history, item_ids, as_of)
    qcat = np.repeat(qinfo["query_category"].to_numpy(), k)
    return raw_from_store(qcat, item_ids, cand["text_sim"].to_numpy(), position, feats)


def queries_between(ds: Dataset, start: int, end: int) -> np.ndarray:
    t = ds.queries["event_ts"].to_numpy()
    return ds.queries["query_id"].to_numpy()[(t >= start) & (t < end)]
