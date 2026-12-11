"""Ranking service: request contract, feature lookup with timeout, fallback, load shedding.

Run: BUNDLE_DIR=artifacts/full/bundles/v2f SNAPSHOT=artifacts/full/features/snapshot_test_start.npz \
     uvicorn src.service:app_from_env --factory --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.bundle import Bundle, load_bundle
from src.common import load_config
from src.features import FeatureContractError, FeatureSnapshot, check_item_features, raw_from_store
from src.metrics import rank_order

log = logging.getLogger("ranker")
FIXED_POSITION = 1


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: int = Field(ge=0)
    text_sim: float = Field(ge=0.0, le=1.0)


class RankRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=64)
    user_id: int = Field(ge=0)
    query_category: int = Field(ge=0)
    request_ts: int = Field(ge=0)
    client: str = Field(default="web", max_length=32)
    candidates: list[Candidate] = Field(min_length=1, max_length=500)

    @field_validator("candidates")
    @classmethod
    def unique_items(cls, v: list[Candidate]) -> list[Candidate]:
        if len({c.item_id for c in v}) != len(v):
            raise ValueError("duplicate item_id")
        return v


class FeatureUnavailable(RuntimeError):
    pass


@dataclass
class FeatureClient:
    """In-memory feature store with fault injection for tests and the replay."""

    snapshot: FeatureSnapshot
    delay_s: float = 0.0
    unavailable: bool = False

    def lookup(self, item_ids: np.ndarray) -> dict[str, np.ndarray]:
        if self.unavailable:
            raise FeatureUnavailable("feature store unavailable")
        return self.snapshot.lookup(item_ids)

    async def fetch(self, item_ids: np.ndarray) -> dict[str, np.ndarray]:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return self.lookup(item_ids)


@dataclass
class Ranker:
    """CPU part of a request. The fallback order is text_sim, the production rule."""

    bundle: Bundle

    def rank(self, req: RankRequest, item_feats: dict[str, np.ndarray] | None, reason: str | None = None) -> dict[str, Any]:
        ids = np.fromiter((c.item_id for c in req.candidates), dtype=np.int64, count=len(req.candidates))
        sim = np.fromiter((c.text_sim for c in req.candidates), dtype=np.float64, count=len(req.candidates))
        if item_feats is not None:
            try:
                check_item_features(item_feats)
            except FeatureContractError:
                item_feats, reason = None, "feature_contract"
        scorer = self.bundle.scorer
        if item_feats is None:
            scores, source = sim, "fallback_text_sim"
        else:
            raw = raw_from_store(req.query_category, ids, sim, FIXED_POSITION, item_feats)
            scores, source = scorer.predict_click(raw), "model"
        order = rank_order(scores[None, :], ids[None, :])[0]
        m = self.bundle.manifest
        return {
            "request_id": req.request_id,
            "model_version": m["version"],
            "features_version": m["features_version"],
            "data_version": m["data_version"],
            "source": source,
            "degraded": item_feats is None,
            "reason": reason,
            "unknown_category": not scorer.transformer.is_known_category(req.query_category),
            "unknown_items": 0 if item_feats is None else int((~item_feats["known_item"]).sum()),
            "ranking": ids[order].tolist(),
            "scores": np.round(scores[order], 6).tolist(),
        }


@dataclass
class ServiceState:
    ranker: Ranker
    features: FeatureClient
    timeout_s: float
    max_in_flight: int
    in_flight: int = 0
    counters: dict[str, int] = field(default_factory=lambda: {"ok": 0, "degraded": 0, "contract": 0, "overloaded": 0, "error": 0})


def create_app(bundle: Bundle, features: FeatureClient, cfg: dict[str, Any] | None = None) -> FastAPI:
    cfg = cfg or load_config("serve")["service"]
    bundle.check_snapshot(features.snapshot)
    state = ServiceState(Ranker(bundle), features, cfg["feature_timeout_ms"] / 1000, cfg["max_in_flight"])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = state
        yield

    app = FastAPI(lifespan=lifespan)
    app.state.service = state

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "model_version": bundle.version, "snapshot_ts": features.snapshot.snapshot_ts,
                "in_flight": state.in_flight, "counters": state.counters}

    @app.post("/rank")
    async def rank(request: Request) -> Response:
        t0 = time.perf_counter_ns()
        if state.in_flight >= state.max_in_flight:
            state.counters["overloaded"] += 1
            return JSONResponse({"error": "overloaded", "fallback": "client keeps text_sim order"}, status_code=503,
                                headers={"Retry-After": "1"})
        state.in_flight += 1
        try:
            try:
                req = RankRequest.model_validate_json(await request.body())
            except ValidationError as e:
                state.counters["contract"] += 1
                detail = [{"loc": list(err["loc"]), "type": err["type"], "msg": err["msg"]} for err in e.errors()[:10]]
                return JSONResponse({"error": "contract_violation", "detail": detail}, status_code=422)
            ids = np.fromiter((c.item_id for c in req.candidates), dtype=np.int64, count=len(req.candidates))
            reason = None
            try:
                feats = await asyncio.wait_for(state.features.fetch(ids), state.timeout_s)
            except TimeoutError:
                feats, reason = None, "feature_timeout"
            except FeatureUnavailable:
                feats, reason = None, "feature_unavailable"
            out = state.ranker.rank(req, feats, reason)
            state.counters["degraded" if out["degraded"] else "ok"] += 1
            server_ms = (time.perf_counter_ns() - t0) / 1e6
            out["server_ms"] = round(server_ms, 3)
            return Response(json.dumps(out), media_type="application/json", headers={"X-Server-Ms": f"{server_ms:.3f}"})
        except Exception:
            state.counters["error"] += 1
            log.exception("rank failed")
            return JSONResponse({"error": "internal"}, status_code=500)
        finally:
            state.in_flight -= 1

    return app


def app_from_env() -> FastAPI:
    bundle = load_bundle(Path(os.environ["BUNDLE_DIR"]))
    snapshot = FeatureSnapshot.load(os.environ["SNAPSHOT"])
    return create_app(bundle, FeatureClient(snapshot))
