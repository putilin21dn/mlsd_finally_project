"""Service contract: validation, unknown values, field order, dependency failures, load shedding, parity."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.bundle import BundleError, load_bundle
from src.common import read_json, write_json
from src.dataset import queries_between, rank_frame
from src.features import FeatureSnapshot
from src.service import FeatureClient, create_app

CFG = {"feature_timeout_ms": 15, "max_in_flight": 4, "max_candidates": 500, "latency_budget_ms": 50}


@pytest.fixture(scope="module")
def parts(smoke, art):
    return load_bundle(art / "bundles" / "v2f"), FeatureSnapshot.load(art / "features" / "snapshot_test_start.npz")


def client_for(parts, **fault) -> TestClient:
    bundle, snap = parts
    return TestClient(create_app(bundle, FeatureClient(snap, **fault), CFG))


def body_for(ds, qid: int, n: int = 500) -> dict:
    k = ds.n_candidates
    q = ds.queries.iloc[qid]
    c = ds.candidates.iloc[qid * k:qid * k + n]
    return {"request_id": f"q{qid}", "user_id": int(q["user_id"]), "query_category": int(q["query_category"]),
            "request_ts": int(q["event_ts"]), "client": str(q["client"]),
            "candidates": [{"item_id": int(i), "text_sim": float(s)} for i, s in zip(c["item_id"], c["text_sim"])]}


@pytest.fixture(scope="module")
def first_test_query(smoke):
    b = smoke.bounds
    return int(queries_between(smoke, b.test_start, b.test_start + 3600)[0])


def test_rank_returns_permutation_with_versions(smoke, parts, first_test_query):
    body = body_for(smoke, first_test_query)
    r = client_for(parts).post("/rank", json=body)
    assert r.status_code == 200
    out = r.json()
    assert sorted(out["ranking"]) == sorted(c["item_id"] for c in body["candidates"])
    assert out["source"] == "model" and not out["degraded"]
    assert out["model_version"] == "v2f" and out["features_version"] == parts[0].manifest["features_version"]
    assert out["scores"] == sorted(out["scores"], reverse=True)


@pytest.mark.parametrize("mutate", [
    lambda b: b.pop("query_category"),
    lambda b: b["candidates"][0].pop("text_sim"),
    lambda b: b.update(candidates=[]),
    lambda b: b["candidates"][3].update(text_sim=57.0),
    lambda b: b["candidates"][1].update(item_id=b["candidates"][0]["item_id"]),
    lambda b: b.update(surprise_field=1),
    lambda b: b.update(candidates=b["candidates"] * 2),
])
def test_contract_violations_are_rejected(smoke, parts, first_test_query, mutate):
    body = body_for(smoke, first_test_query)
    mutate(body)
    r = client_for(parts).post("/rank", json=body)
    assert r.status_code == 422
    assert r.json()["error"] == "contract_violation"


def test_unknown_category_and_item_get_defined_answer(smoke, parts, first_test_query):
    body = body_for(smoke, first_test_query, n=50)
    body["query_category"] = 999
    body["candidates"][0]["item_id"] = 10**8
    out = client_for(parts).post("/rank", json=body).json()
    assert out["unknown_category"] is True
    assert out["unknown_items"] == 1
    assert out["source"] == "model"
    assert np.isfinite(out["scores"]).all()


def test_field_order_does_not_change_scores(smoke, parts, first_test_query):
    body = body_for(smoke, first_test_query)
    reordered = {k: body[k] for k in reversed(list(body))}
    reordered["candidates"] = [{"text_sim": c["text_sim"], "item_id": c["item_id"]} for c in body["candidates"]]
    c = client_for(parts)
    a = c.post("/rank", content=json.dumps(body)).json()
    b = c.post("/rank", content=json.dumps(reordered)).json()
    assert a["ranking"] == b["ranking"] and a["scores"] == b["scores"]


def test_transformer_takes_columns_by_name(smoke, parts):
    tr = parts[0].scorer.transformer
    raw = rank_frame(smoke, np.array([0]), 1)
    shuffled = {k: raw[k] for k in reversed(list(raw))}
    np.testing.assert_array_equal(tr.transform(raw), tr.transform(shuffled))


def test_bundle_with_swapped_feature_order_is_refused(art, tmp_path):
    src = art / "bundles" / "v2f"
    dst = tmp_path / "v2f"
    shutil.copytree(src, dst)
    m = read_json(dst / "manifest.json")
    m["feature_names"][0], m["feature_names"][1] = m["feature_names"][1], m["feature_names"][0]
    write_json(dst / "manifest.json", m)
    with pytest.raises(BundleError, match="feature order"):
        load_bundle(dst)


def test_tampered_model_file_is_refused(art, tmp_path):
    dst = tmp_path / "v2f"
    shutil.copytree(art / "bundles" / "v2f", dst)
    with open(dst / "model.pkl", "ab") as f:
        f.write(b"x")
    with pytest.raises(BundleError, match="checksum"):
        load_bundle(dst)


def test_feature_timeout_falls_back_to_text_sim(smoke, parts, first_test_query):
    body = body_for(smoke, first_test_query)
    out = client_for(parts, delay_s=0.05).post("/rank", json=body).json()
    assert out["degraded"] is True and out["reason"] == "feature_timeout" and out["source"] == "fallback_text_sim"
    by_sim = sorted(body["candidates"], key=lambda c: -c["text_sim"])
    assert out["scores"] == [round(c["text_sim"], 6) for c in by_sim]


def test_feature_store_down_falls_back(smoke, parts, first_test_query):
    out = client_for(parts, unavailable=True).post("/rank", json=body_for(smoke, first_test_query)).json()
    assert out["degraded"] is True and out["reason"] == "feature_unavailable"


def test_broken_feature_payload_falls_back(smoke, parts, first_test_query):
    bundle, snap = parts
    bad = FeatureSnapshot(snap.snapshot_ts, snap.category, snap.popularity, snap.imps_7d, snap.imps_7d + 1)
    c = TestClient(create_app(bundle, FeatureClient(bad), CFG))
    out = c.post("/rank", json=body_for(smoke, first_test_query)).json()
    assert out["degraded"] is True and out["reason"] == "feature_contract"


def test_full_queue_sheds_load(smoke, parts, first_test_query):
    bundle, snap = parts
    app = create_app(bundle, FeatureClient(snap), CFG)
    with TestClient(app) as c:
        app.state.service.in_flight = CFG["max_in_flight"]
        r = c.post("/rank", json=body_for(smoke, first_test_query))
        assert r.status_code == 503 and r.json()["error"] == "overloaded" and r.headers["retry-after"] == "1"
        app.state.service.in_flight = 0
        assert c.post("/rank", json=body_for(smoke, first_test_query)).status_code == 200


def test_service_matches_offline_features(smoke, parts, first_test_query):
    """Training/serving parity: same snapshot hour -> same scores as the offline frame."""
    bundle, snap = parts
    qid = first_test_query
    assert snap.snapshot_ts == (int(smoke.queries.iloc[qid]["event_ts"]) // 3600) * 3600
    offline = bundle.scorer.predict_click(rank_frame(smoke, np.array([qid]), 1))
    body = body_for(smoke, qid)
    out = client_for(parts).post("/rank", json=body).json()
    ids = [c["item_id"] for c in body["candidates"]]
    online = dict(zip(out["ranking"], out["scores"]))
    np.testing.assert_allclose([online[i] for i in ids], np.round(offline, 6), atol=1e-12)
