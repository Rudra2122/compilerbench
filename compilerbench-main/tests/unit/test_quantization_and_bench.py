import math
import time

import numpy as np
import pytest

from benchmarks import statistics as st
from benchmarks.harness import BenchConfig, Boundary, boundaries, interleaved, measure
from quantization.calibration import entropy_reference as E


# ----------------------------------------------------------------------------- entropy reference
def _hist(x, bins=2048, mode="abs"):
    h = E.StreamingHistogram(bins, mode)
    h.observe_range(x)
    h.accumulate(x)
    return h


def test_entropy_abs_clips_outliers_not_uniform():
    rng = np.random.default_rng(0)
    g = np.abs(rng.normal(size=200_000))
    g[:20] = 40.0                                         # rare huge outliers
    t = _hist(g).threshold(128)
    assert t["threshold"] < 10 and t["clipped_fraction"] < 1e-3
    u = rng.uniform(0, 1, 200_000)
    tu = _hist(u).threshold(128)
    assert tu["threshold"] > 0.9                          # nothing to clip in a uniform distribution


def test_entropy_threshold_monotone_in_outlier_mass():
    rng = np.random.default_rng(1)
    base = np.abs(rng.normal(size=100_000))
    th = []
    for frac in (0.0, 0.001, 0.05):
        x = base.copy()
        k = int(frac * len(x))
        x[:k] = rng.uniform(5, 8, k)
        x[-1] = 8.0
        th.append(_hist(x).threshold(128)["threshold"])
    assert th[0] <= th[1] <= th[2]


def test_centered_mode_returns_ordered_range():
    rng = np.random.default_rng(2)
    x = rng.normal(size=50_000)
    t = _hist(x, mode="centered").threshold(128)
    assert t["low"] < 0 < t["high"]


def test_kl_search_needs_enough_bins():
    with pytest.raises(ValueError):
        E.threshold_abs(np.ones(64), np.linspace(0, 1, 65), 128)


# ----------------------------------------------------------------------------- statistics / harness
def test_p99_withheld_until_enough_samples():
    s = st.summarize(np.random.default_rng(0).exponential(size=200) + 1)
    assert s["p99_ms"] is None and "1000" in s["unavailable"]["p99_ms"]
    assert s["p95_ms"] is not None and s["p50_ms"] is not None
    s = st.summarize(np.random.default_rng(0).exponential(size=1000) + 1)
    assert s["p99_ms"] is not None


def test_summary_rejects_bad_samples():
    with pytest.raises(ValueError):
        st.summarize([1.0, float("nan")])
    with pytest.raises(ValueError):
        st.summarize([])


def test_drift_detects_degradation():
    x = np.concatenate([np.full(500, 1.0), np.linspace(1, 2, 500)])
    d = st.drift(x)
    assert d["last_over_first"] > 1.8 and d["slope_per_unit"] > 0


def test_relative_change_ci_contains_truth():
    rng = np.random.default_rng(0)
    b = rng.normal(10, 0.5, 2000)
    c = rng.normal(11, 0.5, 2000)
    r = st.relative_change_ci(b, c)
    assert r["ci95"][0] < 0.1 < r["ci95"][1]


def test_measure_keeps_order_and_sessions():
    calls = []

    def fn(x):
        calls.append(x)

    out = measure(fn, [1, 2, 3], BenchConfig(iters=30, sessions=2, warmup_min=0, warmup_max=20, input_mode="pool"))
    assert out["iters"] == 60 and len(out["raw"]["latency_ms"]) == 60
    assert out["raw"]["t_s"] == sorted(out["raw"]["t_s"])
    assert out["between_sessions"]["sessions"] == 2
    assert {1, 2, 3} <= set(calls)


def test_warmup_stabilization_recorded():
    state = {"n": 0}

    def fn(_):
        state["n"] += 1
        time.sleep(0.002 if state["n"] < 15 else 0.0005)

    out = measure(fn, [0], BenchConfig(iters=20, sessions=1, warmup_min=10, warmup_max=200, stabilize_window=5,
                                       stabilize_rel_tol=0.3))
    assert out["warmup"]["stabilized"] and out["warmup"]["iterations"] >= 15


def test_interleaved_randomizes_order():
    seen = []
    out = interleaved({n: ((lambda n: (lambda x: seen.append(n)))(n), [0]) for n in "abc"},
                      BenchConfig(iters=3, warmup_min=0, warmup_max=2, seed=3), rounds=6)
    assert len({tuple(o) for o in out["orders"]}) > 1
    assert all(v["iters"] == 18 for v in out["variants"].values())


def test_config_validation():
    for bad in (dict(iters=0), dict(sessions=0), dict(warmup_min=5, warmup_max=2), dict(input_mode="x")):
        with pytest.raises(ValueError):
            BenchConfig(**bad).validate()


def test_boundaries_sum_close_to_end_to_end():
    stages = [Boundary("pre", lambda x: (time.sleep(0.001), x)[1]), Boundary("run", lambda x: (time.sleep(0.002), x)[1])]
    out = boundaries(stages, [0], iters=20, warmup_iters=2)
    assert out["order"] == ["pre", "run"]
    total = out["pre"]["p50_ms"] + out["run"]["p50_ms"]
    assert math.isclose(total, out["end_to_end"]["p50_ms"], rel_tol=0.2)


def test_throughput_is_not_reciprocal_latency():
    from benchmarks.load import open_loop
    r = open_loop(lambda x: time.sleep(0.004), [0], rate_rps=400, workers=1, duration_s=0.5)
    assert r["saturated"]
    assert r["completed_throughput_rps"] < 300            # offered 400/s, server can do ~250/s
    assert r["queue"]["p50_ms"] > r["service"]["p50_ms"]
