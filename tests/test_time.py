"""Generator, point-in-time features, label maturity and train-only transformations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.generate import generate, relevance_logit
from src.common import load_config, read_json
from src.dataset import load_relevance, mature_impressions, queries_between
from src.features import FEATURES, RAW_COLUMNS, FeatureSnapshot, ItemHistory, label_events, offline_item_features, raw_from_store
from src.bundle import load_bundle

HIDDEN = {"relevance", "item_quality", "category_bias", "noise_sd", "viewed", "clicked_hidden"}


def test_generator_is_reproducible(tmp_path):
    a = generate("smoke", tmp_path / "a")
    b = generate("smoke", tmp_path / "b")
    assert {k: v["content_sha256"] for k, v in a["files"].items()} == {k: v["content_sha256"] for k, v in b["files"].items()}


def test_relevance_formula_matches_config():
    rel = load_config("data")["relevance"]
    logit = relevance_logit(np.array([1.0]), np.array([0.8]), np.array([0.3]), np.array([0.0]), np.array([0.0]), rel)
    assert logit[0] == pytest.approx(-4.0 + 1.2 + 3.0 * 0.8 + 1.5 * 0.8 + 1.2 * 0.3)


def test_click_and_arrival_delays_respect_windows(smoke):
    c = smoke.clicks.merge(smoke.impressions, on=["query_id", "item_id"])
    cfg = smoke.data_cfg["clicks"]
    assert (c["click_ts"] >= c["shown_ts"]).all()
    assert (c["click_ts"] - c["shown_ts"] < cfg["click_window_s"]).all()
    assert ((c["arrival_ts"] - c["click_ts"]).between(0, cfg["arrival_delay_max_s"])).all()
    assert (smoke.impressions["label_ready_ts"] - smoke.impressions["shown_ts"] == cfg["label_ready_s"]).all()


def test_hidden_variables_never_reach_features(smoke):
    assert not HIDDEN & (set(FEATURES) | set(RAW_COLUMNS))
    for t in (smoke.items, smoke.queries, smoke.candidates, smoke.impressions, smoke.clicks):
        assert not HIDDEN & set(t.columns)


def _query_prediction(ds, scorer, history, qid):
    k = ds.n_candidates
    cand = ds.candidates.iloc[qid * k:(qid + 1) * k]
    q = ds.queries.iloc[qid]
    feats = offline_item_features(ds.items, history, cand["item_id"].to_numpy(), np.full(k, q["event_ts"]))
    raw = raw_from_store(q["query_category"], cand["item_id"].to_numpy(), cand["text_sim"].to_numpy(), 1, feats)
    return scorer.predict_click(raw), feats


def _history(ds, impressions, clicks):
    c, f = ds.data_cfg["clicks"], ds.train_cfg["features"]
    lab = label_events(impressions, clicks, c["click_window_s"], c["label_ready_s"])
    return ItemHistory(lab, f["history_window_s"], c["label_ready_s"], f["snapshot_period_s"])


def _query_with_unclicked_mature_impression(ds):
    """A test query and one of its candidates that has an old unclicked impression in the logs."""
    lab = ds.labeled
    k = ds.n_candidates
    for qid in queries_between(ds, ds.bounds.test_start, ds.bounds.replay_start):
        t = int(ds.queries.iloc[qid]["event_ts"])
        h = (t // 3600) * 3600
        items = ds.candidates.iloc[qid * k:(qid + 1) * k]["item_id"]
        old = lab[lab["item_id"].isin(items) & (lab["clicked"] == 0)
                  & (lab["shown_ts"] <= h - 3 * 3600) & (lab["shown_ts"] >= h - 6 * 86400)]
        if len(old):
            return int(qid), t, h, old.iloc[0]
    raise AssertionError("no suitable query in the smoke set")


def test_late_event_does_not_change_historical_prediction(smoke, art):
    ds = smoke
    scorer = load_bundle(art / "bundles" / "v2").scorer
    qid, t, h, old = _query_with_unclicked_mature_impression(ds)
    item = int(old["item_id"])
    base, base_feats = _query_prediction(ds, scorer, _history(ds, ds.impressions, ds.clicks), qid)

    # (a) shown 10 min before the snapshot: its window is open at decision time;
    # (b) shown after the decision;
    extra_imps = pd.DataFrame({
        "query_id": [10**7, 10**7 + 1], "item_id": [item, item], "position": [1, 1], "explore": [False, False],
        "shown_ts": [h - 600, t + 60], "label_ready_ts": [h - 600 + 2700, t + 60 + 2700],
    })
    # (c) a click on the old mature impression that happened in time but arrived an hour later.
    extra_clicks = pd.DataFrame({
        "query_id": [10**7, 10**7 + 1, int(old["query_id"])], "item_id": [item] * 3,
        "click_ts": [h - 590, t + 70, int(old["shown_ts"]) + 60],
        "arrival_ts": [h - 580, t + 80, int(old["shown_ts"]) + 60 + 3600],
    })
    imps = pd.concat([ds.impressions, extra_imps], ignore_index=True)
    clicks = pd.concat([ds.clicks, extra_clicks], ignore_index=True)
    after, _ = _query_prediction(ds, scorer, _history(ds, imps, clicks), qid)
    np.testing.assert_array_equal(base, after)

    # Control: the same click arriving within the label window does reach the feature.
    on_time = extra_clicks.iloc[[2]].assign(arrival_ts=int(old["shown_ts"]) + 60 + 300)
    ctrl, ctrl_feats = _query_prediction(ds, scorer, _history(ds, ds.impressions, pd.concat([ds.clicks, on_time])), qid)
    slot = int(np.flatnonzero(ds.candidates.iloc[qid * ds.n_candidates:(qid + 1) * ds.n_candidates]["item_id"].to_numpy() == item)[0])
    assert ctrl_feats["item_clicks_7d"][slot] == base_feats["item_clicks_7d"][slot] + 1
    assert not np.array_equal(base, ctrl)


def test_snapshot_counts_only_closed_label_windows(smoke):
    ds = smoke
    lab = ds.labeled
    h = ds.bounds.test_start
    snap = FeatureSnapshot.build(ds.items, ds.history, h + 1234)
    assert snap.snapshot_ts == h
    window = ds.train_cfg["features"]["history_window_s"]
    ready = lab[(lab["shown_ts"] <= h - 2700) & (lab["shown_ts"] >= h - window)]
    expected = ready.groupby("item_id").size().reindex(ds.items["item_id"], fill_value=0).to_numpy()
    np.testing.assert_array_equal(snap.imps_7d, expected)
    assert (snap.clicks_7d <= snap.imps_7d).all()


def test_immature_rows_are_excluded_and_counted(smoke):
    ds = smoke
    cut = ds.bounds.valid_start
    rows, immature = mature_impressions(ds, 0, cut)
    assert (rows["label_ready_ts"] <= cut).all()
    imp = ds.impressions
    assert immature == int(((imp["shown_ts"] < cut) & (imp["shown_ts"] > cut - 2700)).sum())
    assert immature > 0


def test_splits_are_time_ordered_and_logged(smoke):
    b = smoke.bounds
    assert 0 < b.valid_start < b.calib_start < b.test_start < b.replay_start
    m = read_json(smoke.root.parents[2] / "reports" / "smoke" / "train_manifest.json")
    for name in ("train", "valid_select", "valid_calib"):
        assert m["splits"][name]["immature_excluded"] >= 0
    assert m["splits"]["train"]["end_ts"] == b.valid_start


def test_transformer_is_fitted_on_train_only(smoke, art):
    tr = load_bundle(art / "bundles" / "v2").scorer.transformer
    rows, _ = mature_impressions(smoke, 0, smoke.bounds.valid_start)
    train_q = smoke.queries.set_index("query_id").loc[rows["query_id"].unique()]
    assert set(tr.categories) == set(train_q["query_category"].astype(int))
    assert tr.ctr_prior == pytest.approx(rows["clicked"].mean())


def test_relevance_is_read_only_by_evaluation(smoke):
    rel = load_relevance(smoke, np.array([0, 1]))
    assert rel.shape == (2, smoke.n_candidates)
