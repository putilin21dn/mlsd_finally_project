"""Point-in-time item features and the transformations shared by training and the service.

Feature store semantics: a snapshot is published at every full hour H. It counts impressions
whose click window is closed by H (shown_ts <= H - label_ready_s) within the last 7 days and
the clicks on them. A click counts only inside the 30-minute window and only if it arrived
within 45 minutes of the impression, so every counted event happened and arrived before H.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

RAW_COLUMNS = ("query_category", "item_category", "text_sim", "popularity", "item_imps_7d", "item_clicks_7d", "position")
FEATURES = (
    "cat_match",
    "text_sim",
    "popularity",
    "item_ctr_7d",
    "item_log_imps_7d",
    "log_position",
    "query_category_code",
)
CATEGORICAL = ("query_category_code",)
_KEY_SHIFT = np.int64(1) << 34


def snapshot_ts(as_of_ts: np.ndarray | int, period_s: int) -> np.ndarray:
    return (np.asarray(as_of_ts, dtype=np.int64) // period_s) * period_s


def label_events(impressions: pd.DataFrame, clicks: pd.DataFrame, click_window_s: int, label_ready_s: int) -> pd.DataFrame:
    """Impressions with a `clicked` label built only from clicks valid for the label window."""
    c = clicks.merge(impressions[["query_id", "item_id", "shown_ts"]], on=["query_id", "item_id"], how="inner")
    ok = (
        (c["click_ts"] >= c["shown_ts"])
        & (c["click_ts"] - c["shown_ts"] < click_window_s)
        & (c["arrival_ts"] >= c["click_ts"])
        & (c["arrival_ts"] - c["shown_ts"] <= label_ready_s)
    )
    valid = c.loc[ok, ["query_id", "item_id"]].drop_duplicates().assign(clicked=1)
    out = impressions.merge(valid, on=["query_id", "item_id"], how="left")
    out["clicked"] = out["clicked"].fillna(0).astype(np.int8)
    return out


class ItemHistory:
    """As-of counters for any (item, time) pair, computed from the logs with searchsorted."""

    def __init__(self, labeled_impressions: pd.DataFrame, window_s: int, label_ready_s: int, period_s: int):
        df = labeled_impressions.sort_values(["item_id", "shown_ts"], kind="stable")
        self._key = df["item_id"].to_numpy(np.int64) * _KEY_SHIFT + df["shown_ts"].to_numpy(np.int64)
        self._cum_clicks = np.concatenate([[0], np.cumsum(df["clicked"].to_numpy(np.int64))])
        self.window_s, self.label_ready_s, self.period_s = window_s, label_ready_s, period_s

    def counts(self, item_ids: np.ndarray, as_of_ts: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
        item = np.asarray(item_ids, dtype=np.int64)
        h = snapshot_ts(np.broadcast_to(as_of_ts, item.shape), self.period_s)
        hi = np.searchsorted(self._key, item * _KEY_SHIFT + (h - self.label_ready_s), side="right")
        lo = np.searchsorted(self._key, item * _KEY_SHIFT + (h - self.window_s), side="left")
        return (hi - lo).astype(np.float64), (self._cum_clicks[hi] - self._cum_clicks[lo]).astype(np.float64)


@dataclass
class FeatureSnapshot:
    """What the service reads: catalog attributes and item counters at one snapshot time."""

    snapshot_ts: int
    category: np.ndarray
    popularity: np.ndarray
    imps_7d: np.ndarray
    clicks_7d: np.ndarray
    schema: tuple[str, ...] = ("category", "popularity", "imps_7d", "clicks_7d")

    @classmethod
    def build(cls, items: pd.DataFrame, history: ItemHistory, as_of_ts: int) -> "FeatureSnapshot":
        ids = items["item_id"].to_numpy()
        assert np.array_equal(ids, np.arange(len(ids))), "catalog must be indexed by item_id"
        h = int(snapshot_ts(as_of_ts, history.period_s))
        imps, clicks = history.counts(ids, h)
        return cls(h, items["category"].to_numpy(np.int64), items["popularity"].to_numpy(np.float64), imps, clicks)

    def lookup(self, item_ids: np.ndarray) -> dict[str, np.ndarray]:
        """Unknown items get category -1 and missing popularity; the transformer fills them."""
        ids = np.asarray(item_ids, dtype=np.int64)
        known = (ids >= 0) & (ids < len(self.category))
        safe = np.where(known, ids, 0)
        return {
            "item_category": np.where(known, self.category[safe], -1),
            "popularity": np.where(known, self.popularity[safe], np.nan),
            "item_imps_7d": np.where(known, self.imps_7d[safe], 0.0),
            "item_clicks_7d": np.where(known, self.clicks_7d[safe], 0.0),
            "known_item": known,
        }

    def save(self, path) -> None:
        np.savez(path, snapshot_ts=self.snapshot_ts, category=self.category, popularity=self.popularity,
                 imps_7d=self.imps_7d, clicks_7d=self.clicks_7d, schema=np.array(self.schema))

    @classmethod
    def load(cls, path) -> "FeatureSnapshot":
        z = np.load(path)
        return cls(int(z["snapshot_ts"]), z["category"], z["popularity"], z["imps_7d"], z["clicks_7d"], tuple(z["schema"].tolist()))


class FeatureContractError(ValueError):
    pass


def check_item_features(raw: Mapping[str, np.ndarray]) -> None:
    """Contract of the feature store payload; a violation makes the request fall back."""
    imps, clicks, pop = raw["item_imps_7d"], raw["item_clicks_7d"], raw["popularity"]
    if np.any(imps < 0) or np.any(clicks < 0) or np.any(clicks > imps):
        raise FeatureContractError("item counters out of range")
    if np.any((pop < 0) | (pop > 1)):
        raise FeatureContractError("popularity out of [0, 1]")


@dataclass
class FeatureTransformer:
    """Fitted on the training part only: category vocabulary, CTR prior, popularity fill."""

    ctr_smoothing: float
    categories: list[int] = field(default_factory=list)
    ctr_prior: float = float("nan")
    popularity_fill: float = float("nan")
    feature_names: tuple[str, ...] = FEATURES

    def fit(self, raw: Mapping[str, np.ndarray], clicked: np.ndarray) -> "FeatureTransformer":
        self.categories = sorted(int(c) for c in np.unique(raw["query_category"]))
        self.ctr_prior = float(np.mean(clicked))
        self.popularity_fill = float(np.nanmedian(raw["popularity"]))
        return self

    def transform(self, raw: Mapping[str, np.ndarray]) -> np.ndarray:
        """Columns are taken by name, so the order of incoming fields does not matter."""
        missing = [c for c in RAW_COLUMNS if c not in raw]
        if missing:
            raise KeyError(f"missing raw features: {missing}")
        n = len(np.asarray(raw["text_sim"]))
        col = {c: np.broadcast_to(np.asarray(raw[c], dtype=np.float64), (n,)) for c in RAW_COLUMNS}
        lookup = {c: i for i, c in enumerate(self.categories)}
        qcat = col["query_category"]
        code = np.array([lookup.get(int(v), np.nan) for v in np.unique(qcat)])
        code = code[np.searchsorted(np.unique(qcat), qcat)]
        pop = np.where(np.isnan(col["popularity"]), self.popularity_fill, col["popularity"])
        imps, clicks = col["item_imps_7d"], col["item_clicks_7d"]
        out = {
            "cat_match": (col["item_category"] == qcat).astype(np.float64),
            "text_sim": col["text_sim"],
            "popularity": pop,
            "item_ctr_7d": (clicks + self.ctr_smoothing * self.ctr_prior) / (imps + self.ctr_smoothing),
            "item_log_imps_7d": np.log1p(imps),
            "log_position": np.log(col["position"]),
            "query_category_code": code,
        }
        return np.column_stack([out[f] for f in self.feature_names])

    def is_known_category(self, category: int) -> bool:
        return int(category) in set(self.categories)

    def version(self) -> str:
        state = {"features": self.feature_names, "categories": self.categories, "ctr_prior": round(self.ctr_prior, 12),
                 "popularity_fill": round(self.popularity_fill, 12), "ctr_smoothing": self.ctr_smoothing}
        return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:12]


def raw_from_store(
    query_category: np.ndarray | int,
    item_ids: np.ndarray,
    text_sim: np.ndarray,
    position: np.ndarray | int,
    item_features: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """One assembly path for offline frames and online requests."""
    n = len(item_ids)
    return {
        "query_category": np.broadcast_to(np.asarray(query_category, dtype=np.int64), (n,)),
        "item_category": item_features["item_category"],
        "text_sim": np.asarray(text_sim, dtype=np.float64),
        "popularity": item_features["popularity"],
        "item_imps_7d": item_features["item_imps_7d"],
        "item_clicks_7d": item_features["item_clicks_7d"],
        "position": np.broadcast_to(np.asarray(position, dtype=np.int64), (n,)),
    }


def offline_item_features(items: pd.DataFrame, history: ItemHistory, item_ids: np.ndarray, as_of_ts: np.ndarray) -> dict[str, np.ndarray]:
    """Same columns as FeatureSnapshot.lookup, with a separate snapshot per row."""
    imps, clicks = history.counts(item_ids, as_of_ts)
    ids = np.asarray(item_ids, dtype=np.int64)
    return {
        "item_category": items["category"].to_numpy(np.int64)[ids],
        "popularity": items["popularity"].to_numpy(np.float64)[ids],
        "item_imps_7d": imps,
        "item_clicks_7d": clicks,
        "known_item": np.ones(len(ids), dtype=bool),
    }
