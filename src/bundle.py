"""Versioned artifact bundles (transformer + model + calibrator) and the active/previous registry."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common import code_version, read_json, sha256_file, write_json
from src.features import FeatureSnapshot
from src.models import Scorer

SNAPSHOT_SCHEMA = ("category", "popularity", "imps_7d", "clicks_7d")


class BundleError(RuntimeError):
    pass


@dataclass
class Bundle:
    scorer: Scorer
    manifest: dict[str, Any]

    @property
    def version(self) -> str:
        return self.manifest["version"]

    def check_snapshot(self, snapshot: FeatureSnapshot) -> None:
        if tuple(snapshot.schema) != tuple(self.manifest["snapshot_schema"]):
            raise BundleError(f"snapshot schema {snapshot.schema} != bundle {self.manifest['snapshot_schema']}")


def save_bundle(scorer: Scorer, version: str, root: Path, data_version: str, extra: dict[str, Any] | None = None) -> Path:
    d = root / "bundles" / version
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "model.pkl", "wb") as f:
        pickle.dump(scorer, f, protocol=5)
    manifest = {
        "version": version,
        "model_name": scorer.name,
        "params": scorer.params,
        "features_version": scorer.transformer.version(),
        "feature_names": list(scorer.feature_names),
        "snapshot_schema": list(SNAPSHOT_SCHEMA),
        "data_version": data_version,
        "code_version": code_version(),
        "calibrator": None if scorer.calibrator is None else {"a": scorer.calibrator.a, "b": scorer.calibrator.b},
        "files": {"model.pkl": sha256_file(d / "model.pkl")},
        **(extra or {}),
    }
    write_json(d / "manifest.json", manifest)
    return d


def load_bundle(path: Path) -> Bundle:
    manifest = read_json(path / "manifest.json")
    for name, digest in manifest["files"].items():
        if sha256_file(path / name) != digest:
            raise BundleError(f"{path.name}/{name}: checksum mismatch")
    with open(path / "model.pkl", "rb") as f:
        scorer: Scorer = pickle.load(f)
    if scorer.transformer.version() != manifest["features_version"]:
        raise BundleError(f"{path.name}: transformer {scorer.transformer.version()} != manifest {manifest['features_version']}")
    if list(scorer.feature_names) != list(scorer.transformer.feature_names) or list(scorer.feature_names) != manifest["feature_names"]:
        raise BundleError(f"{path.name}: feature order differs between model, transformer and manifest")
    return Bundle(scorer, manifest)


class Registry:
    """registry.json: serving bundle, bundle under canary and the one a rollback returns to.

    `at` is the stream clock (seconds), so the history lines up with the replay journal.
    """

    def __init__(self, root: Path, path: Path | None = None):
        self.root = root
        self.path = path or root / "registry.json"

    def state(self) -> dict[str, Any]:
        if self.path.exists():
            return read_json(self.path)
        return {"active": None, "previous": None, "candidate": None, "history": []}

    def _write(self, state: dict[str, Any]) -> None:
        write_json(self.path, state)

    def _load(self, version: str) -> Bundle:
        return load_bundle(self.root / "bundles" / version)

    def _log(self, s: dict[str, Any], action: str, version: str | None, reason: str, at: float | None) -> None:
        s["history"].append({"at": at, "action": action, "version": version, "reason": reason})

    def set_active(self, version: str, reason: str, at: float | None = None) -> Bundle:
        bundle = self._load(version)
        s = self.state()
        if s["active"] != version:
            s["previous"], s["active"] = s["active"], version
        s["candidate"] = None
        self._log(s, "set_active", version, reason, at)
        self._write(s)
        return bundle

    def start_candidate(self, version: str, reason: str, at: float | None = None) -> Bundle:
        bundle = self._load(version)
        s = self.state()
        s["candidate"] = version
        self._log(s, "start_candidate", version, reason, at)
        self._write(s)
        return bundle

    def promote_candidate(self, reason: str, at: float | None = None) -> Bundle:
        s = self.state()
        if s["candidate"] is None:
            raise BundleError("no candidate to promote")
        return self.set_active(s["candidate"], reason, at)

    def active(self) -> Bundle:
        s = self.state()
        if s["active"] is None:
            raise BundleError("no active bundle")
        return self._load(s["active"])

    def rollback(self, reason: str, at: float | None = None) -> Bundle:
        """Return to a verified complete bundle: drop the candidate, or swap back after a promotion."""
        s = self.state()
        if s["candidate"] is not None:
            target = s["active"]
            bundle = self._load(target)
            s["candidate"] = None
        elif s["previous"] is not None:
            target = s["previous"]
            bundle = self._load(target)
            s["active"], s["previous"] = s["previous"], s["active"]
        else:
            raise BundleError("nothing to roll back to")
        self._log(s, "rollback", target, reason, at)
        self._write(s)
        return bundle
