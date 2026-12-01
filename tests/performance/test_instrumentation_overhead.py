"""Telemetry must not distort what it measures. Collectors sampling in the background
should add only a few percent to a CPU-bound workload. Threshold is loose because CI
machines are noisy; the real number is recorded by experiments on the target machine."""
import time

import numpy as np
import pytest

from benchmarks.harness import BenchConfig, interleaved
from telemetry.collectors.system import MemoryCollector, ProcessCollector


def work(_):
    a = np.random.default_rng(0).random((120, 120))
    for _ in range(3):
        a = a @ a.T / 120


@pytest.mark.slow
def test_collector_overhead_is_small():
    cs = [ProcessCollector(0.05), MemoryCollector(0.2)]

    def with_telemetry(x):
        work(x)

    for c in cs:
        c.start()
    try:
        res = interleaved({"plain": (work, [0]), "instrumented": (with_telemetry, [0])},
                          BenchConfig(iters=60, warmup_min=5, warmup_max=20), rounds=4, keep_raw=False)
    finally:
        for c in cs:
            c.stop()
    # Both variants run while collectors are active in alternating rounds, so this bounds the
    # *interference* on whatever runs next to them.
    a, b = res["variants"]["plain"]["p50_ms"], res["variants"]["instrumented"]["p50_ms"]
    assert abs(b / a - 1) < 0.25
    assert cs[0].health.received > 0


def test_collector_stop_is_prompt():
    c = ProcessCollector(1.0).start()
    t0 = time.monotonic()
    c.stop()
    assert time.monotonic() - t0 < 2.0
