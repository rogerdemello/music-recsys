"""Latency / throughput micro-benchmark utilities.

Backs the "production-scale" claim with real percentiles. Uses
``time.perf_counter`` after a warmup, reports p50/p95/p99 and single-thread
throughput. Kept dependency-free (numpy only).
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np


def benchmark(fn: Callable[[], object], n: int = 500, warmup: int = 50) -> dict[str, float]:
    """Time ``fn`` ``n`` times (after ``warmup`` untimed calls)."""
    for _ in range(warmup):
        fn()
    samples = np.empty(n, dtype=np.float64)
    for i in range(n):
        t0 = perf_counter()
        fn()
        samples[i] = (perf_counter() - t0) * 1000.0  # ms
    return {
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "mean_ms": float(samples.mean()),
        "throughput_qps": float(1000.0 / samples.mean()) if samples.mean() > 0 else 0.0,
        "n": n,
    }
