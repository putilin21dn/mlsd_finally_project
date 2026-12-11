"""Paths, configs, hashing and version identifiers shared by every stage."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
CODE_PATHS = ("src", "data/generate.py", "configs", "pyproject.toml", "requirements.txt")


def load_config(name: str) -> dict[str, Any]:
    with open(CONFIGS / f"{name}.toml", "rb") as f:
        return tomllib.load(f)


def data_dir(profile: str) -> Path:
    return ROOT / "data" / "generated" / profile


def artifacts_dir(profile: str) -> Path:
    return ROOT / "artifacts" / profile


def reports_dir(profile: str) -> Path:
    return ROOT / "reports" / profile


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_hash(df: pd.DataFrame) -> str:
    """Content hash independent of parquet writer metadata."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    h = hashlib.sha256(",".join(df.columns).encode())
    h.update(np.ascontiguousarray(row_hashes).tobytes())
    return h.hexdigest()


def code_version() -> str:
    """sha256 over source files: stays valid before and after a commit."""
    h = hashlib.sha256()
    for rel in CODE_PATHS:
        p = ROOT / rel
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in files:
            if f.is_file() and f.suffix in {".py", ".toml", ".txt"} and "__pycache__" not in f.parts:
                h.update(str(f.relative_to(ROOT)).encode())
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_clean(obj), indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _json_clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float):
        return None if o != o or o in (float("inf"), float("-inf")) else o
    if isinstance(o, np.ndarray):
        return _json_clean(o.tolist())
    return o
