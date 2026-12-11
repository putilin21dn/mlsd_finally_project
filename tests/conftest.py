from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest

from data.generate import generate
from src.common import artifacts_dir
from src.dataset import Dataset, load_dataset
from src.train import train

PROFILE = "smoke"


@pytest.fixture(scope="session")
def smoke() -> Dataset:
    """Small control set: generated and trained once per session (~10 s)."""
    generate(PROFILE)
    train(PROFILE)
    return load_dataset(PROFILE)


@pytest.fixture(scope="session")
def art(smoke):
    return artifacts_dir(PROFILE)
