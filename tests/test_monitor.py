"""Label maturity in monitoring, PSI, drift confirmation and the retrain gate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import load_config
from src.monitor import alerts_from, cohorts, psi
from src.retrain import gate


def _requests(n_per_cohort=4, cohorts_n=3, start=0, window=600):
    rows = []
    for c in range(cohorts_n):
        for j in range(n_per_cohort):
            rows.append({"query_id": c * 100 + j, "ts": start + c * window + j, "status": 200,
                         "bucket": "head", "hidden_ndcg10": 0.9})
    return pd.DataFrame(rows)


def test_unknown_outcome_is_not_a_missing_click():
    req = _requests()
    clk = pd.DataFrame({"query_id": [0, 100, 200, 200], "position": [1, 1, 1, 2],
                        "click_ts": [10, 610, 1210, 1211], "arrival_ts": [20, 620, 2000, 3500]})
    now = 600 + 2700 + 1  # only cohort 0 has a closed window
    c = cohorts(req, clk, 0, 600, 2700, now)
    assert c["ready"].tolist() == [True, False, False]
    assert c.loc[0, "clicks10"] == 0.25
    assert c[~c["ready"]]["clicks10"].isna().all()
    late = cohorts(req, clk, 0, 600, 2700, 10_000)
    assert late["ready"].all() and late.loc[2, "clicks10"] == 0.5
    assert c.loc[2, "naive_clicks10"] < late.loc[2, "clicks10"]


def test_psi_zero_on_same_mix_and_grows_with_shift():
    ref = np.array([100, 100, 100, 100])
    assert psi(ref, ref) == 0
    assert psi(ref, np.array([100, 100, 100, 400])) > psi(ref, np.array([100, 100, 100, 150])) > 0


def test_drift_needs_consecutive_windows_and_enough_requests():
    cfg = load_config("monitor")["monitor"]
    base = {"requests": 1200, "error_rate": 0.0, "status_422": 0, "status_5xx": 0, "errors_by_client": {},
            "degraded_rate": 0.0, "p95_ms": 1.0, "psi_category": 0.0, "psi_query_freq": 0.0, "psi_top1_score": 0.0}
    w = pd.DataFrame([base | {"window": 0}, base | {"window": 1, "psi_query_freq": 0.5},
                      base | {"window": 2, "psi_query_freq": 0.5}, base | {"window": 3, "requests": 10, "error_rate": 0.9}])
    signals = [(a["window"], a["signal"]) for a in alerts_from(w, cfg)]
    assert signals == [(1, "drift_candidate"), (2, "drift_confirmed"), (3, "insufficient_data")]


def _report(ci_low=0.0, slice_diff=0.0, ece=0.01, call=0.1, p95=1.0):
    return {"ndcg": {"all": {"ci_low": ci_low, "diff": 0.0}, "rare": {"ci_low": 0.0, "diff": slice_diff}},
            "calibration": {"ece": ece}, "model_call": {"p95_ms": call}, "replay_p95_ms": p95}


def test_retrain_gate_keeps_current_model_on_failure():
    cfg = load_config("retrain")["retrain"]
    assert gate(_report(), cfg) == []
    assert gate(_report(ci_low=-0.01), cfg) == ["ndcg_non_inferiority"]
    assert gate(_report(slice_diff=-0.05), cfg) == ["slice_drop"]
    assert gate(_report(ece=0.1, p95=80), cfg) == ["calibration", "service_latency"]
