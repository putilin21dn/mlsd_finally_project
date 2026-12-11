"""Rollout controller rules and the rollback to a complete, verified bundle."""

from __future__ import annotations

import shutil

import pytest

from src.bundle import BundleError, Registry
from src.common import load_config
from src.release import Controller, bucket

CFG = load_config("release")["release"]


def stats(n=300, err=0.0, p95=1.0):
    return {"n": n, "errors_5xx": int(err * n), "fallback": 0, "error_rate": err, "p95_ms": p95}


def canary(share=0.25) -> Controller:
    return Controller(CFG, state="canary", share=share)


def test_two_bad_windows_roll_back():
    c = canary()
    assert c.decide(1200, stats(err=0.02), stats(900))[0] == "hold"
    action, reasons = c.decide(1200, stats(err=0.02), stats(900))
    assert action == "rollback" and reasons == ["error_rate"] and c.state == "rolled_back" and c.share == 0


def test_bad_then_clean_does_not_roll_back():
    c = canary()
    c.decide(1200, stats(err=0.02), stats(900))
    assert c.decide(1200, stats(), stats(900))[0] == "hold"
    assert c.decide(1200, stats(err=0.02), stats(900))[0] == "hold"
    assert c.state == "canary"


def test_threshold_is_inclusive():
    c = canary()
    for _ in range(3):
        assert c.decide(1200, stats(err=CFG["max_error_rate"], p95=CFG["max_p95_ms"]), stats(900))[0] != "rollback"


def test_latency_budget_rule():
    c = canary()
    c.decide(1200, stats(p95=80.0), stats(900))
    action, reasons = c.decide(1200, stats(p95=80.0), stats(900))
    assert action == "rollback" and reasons == ["latency_p95"]


def test_insufficient_data_is_not_success():
    c = canary()
    for _ in range(10):
        action, reasons = c.decide(1200, stats(n=CFG["min_version_requests"] - 1), stats(900))
        assert (action, reasons) == ("hold", ["insufficient_data"])
    assert c.share == 0.25 and c.clean == 0
    for _ in range(10):
        assert c.decide(CFG["min_window_requests"] - 1, stats(), stats(900))[1] == ["insufficient_data"]


def test_full_path_shadow_to_promote():
    c = Controller(CFG)
    actions = [c.decide(1200, stats(n=1200 if c.state == "shadow" else 300), stats(900))[0] for _ in range(6)]
    assert actions == ["start_canary", "hold", "increase_share", "hold", "increase_share", "promote"]
    assert c.state == "complete"


def test_recovery_needs_enough_clean_windows():
    c = canary()
    c.decide(1200, stats(err=0.5), stats(900))
    c.decide(1200, stats(err=0.5), stats(900))
    assert c.decide(500, None, stats(500))[1] == ["insufficient_data"]
    assert c.decide(1200, None, stats(1200))[0] == "hold"
    assert c.decide(1200, None, stats(1200))[0] == "recovered"


def test_assignment_is_sticky_and_monotone():
    users = range(5000)
    s25 = {u for u in users if bucket(u, CFG["assignment_salt"]) < 0.25}
    s50 = {u for u in users if bucket(u, CFG["assignment_salt"]) < 0.5}
    assert s25 < s50
    assert 0.2 < len(s25) / 5000 < 0.3


def test_rollback_restores_complete_compatible_bundle(art, tmp_path):
    reg = Registry(art, tmp_path / "registry.json")
    reg.set_active("v1", "prod")
    reg.start_candidate("v2f", "canary")
    restored = reg.rollback("error_rate")
    assert restored.version == "v1"
    assert restored.scorer.transformer.version() == restored.manifest["features_version"]
    assert reg.state()["active"] == "v1" and reg.state()["candidate"] is None

    reg.start_candidate("v2f", "canary again")
    reg.promote_candidate("clean")
    restored = reg.rollback("post-release incident")
    assert restored.version == "v1" and reg.state()["active"] == "v1" and reg.state()["previous"] == "v2f"


def test_rollback_to_broken_bundle_changes_nothing(art, tmp_path):
    root = tmp_path / "art"
    shutil.copytree(art / "bundles", root / "bundles")
    reg = Registry(root)
    reg.set_active("v1", "prod")
    reg.set_active("v2f", "release")
    with open(root / "bundles" / "v1" / "model.pkl", "ab") as f:
        f.write(b"corrupt")
    before = reg.state()
    with pytest.raises(BundleError):
        reg.rollback("incident")
    assert reg.state() == before
