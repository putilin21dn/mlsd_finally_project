"""Timer for in-process calls: warm-up outside the timer, raw nanoseconds kept."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np


def measure_calls(fn: Callable[[], object], warmup: int, reps: int) -> np.ndarray:
    for _ in range(warmup):
        fn()
    out = np.empty(reps, dtype=np.int64)
    for i in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out[i] = time.perf_counter_ns() - t0
    return out


def summarize_ms(ns: np.ndarray) -> dict[str, float]:
    ms = np.asarray(ns) / 1e6
    return {"n": int(len(ms)), "median_ms": float(np.median(ms)), "p95_ms": float(np.quantile(ms, 0.95)),
            "max_ms": float(ms.max())}
