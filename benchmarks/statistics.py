"""Latency statistics computed from raw, time-ordered samples.

Rules this module enforces:
* A quantile is only reported when there are enough samples to estimate it
  (n >= 10 / (1 - q), so p99 needs >= 1000 samples). Otherwise it is None with a
  reason, instead of a number that is really the max of 100 samples.
* Summary statistics are computed *after* recording, from samples kept in
  execution order, so drift over time is visible (first vs last decile, slope).
"""
from __future__ import annotations

import math

import numpy as np

QUANTILES = (50, 90, 95, 99)


def min_samples_for_quantile(q: float) -> int:
    """The median is always defined; tail quantiles need about 10 samples beyond them (p99 -> 1000)."""
    if q <= 50:
        return 1
    return int(math.ceil(10 / (1 - q / 100)))


def quantile_or_none(x: np.ndarray, q: float):
    need = min_samples_for_quantile(q)
    if len(x) < need:
        return None, f"needs >= {need} samples, have {len(x)}"
    return float(np.quantile(x, q / 100, method="linear")), None


def bootstrap_quantile_ci(x: np.ndarray, q=50, n_boot=1000, alpha=0.05, seed=0, block=None):
    """CI of a quantile. With `block`, a moving-block bootstrap preserves autocorrelation
    in time-ordered latency samples (iid resampling understates the CI when consecutive
    samples are correlated, which they usually are on a laptop)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 20:
        return None
    rng = np.random.default_rng(seed)
    if block is None:
        block = max(1, int(round(n ** (1 / 3))))
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    stats = np.quantile(x[idx], q / 100, axis=1)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


def drift(x: np.ndarray, t: np.ndarray | None = None) -> dict:
    """Is latency changing over the run? Compares first and last deciles and fits a slope."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 20:
        return {"available": False, "reason": "fewer than 20 samples"}
    k = max(2, n // 10)
    first, last = float(np.median(x[:k])), float(np.median(x[-k:]))
    tt = np.arange(n, dtype=float) if t is None else np.asarray(t, dtype=float)
    slope = float(np.polyfit(tt - tt[0], x, 1)[0])
    return {"available": True, "first_decile_median": first, "last_decile_median": last,
            "last_over_first": last / first if first > 0 else None, "slope_per_unit": slope,
            "slope_unit": "ms per sample" if t is None else "ms per second"}


def summarize(samples_ms, timestamps_s=None) -> dict:
    x = np.asarray(samples_ms, dtype=float)
    if len(x) == 0:
        raise ValueError("no samples")
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("latency samples must be finite and non-negative")
    out = {"n": int(len(x)), "mean_ms": float(x.mean()), "std_ms": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
           "min_ms": float(x.min()), "max_ms": float(x.max())}
    out["cv"] = out["std_ms"] / out["mean_ms"] if out["mean_ms"] > 0 else None
    unavailable = {}
    for q in QUANTILES:
        v, why = quantile_or_none(x, q)
        out[f"p{q}_ms"] = v
        if why:
            unavailable[f"p{q}_ms"] = why
    out["unavailable"] = unavailable
    out["p50_ci95_ms"] = bootstrap_quantile_ci(x, 50)
    out["drift"] = drift(x, timestamps_s)
    return out


def relative_change_ci(base, cand, q=50, n_boot=2000, alpha=0.05, seed=0):
    """Bootstrap CI of (quantile(cand) / quantile(base) - 1). Independent resampling of each side."""
    b, c = np.asarray(base, float), np.asarray(cand, float)
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, len(b), size=(n_boot, len(b)))
    ci_ = rng.integers(0, len(c), size=(n_boot, len(c)))
    rb = np.quantile(b[bi], q / 100, axis=1)
    rc = np.quantile(c[ci_], q / 100, axis=1)
    rel = rc / rb - 1
    lo, hi = np.quantile(rel, [alpha / 2, 1 - alpha / 2])
    point = float(np.quantile(c, q / 100) / np.quantile(b, q / 100) - 1)
    return {"point": point, "ci95": [float(lo), float(hi)]}


def pooled_sessions(sessions: list[dict]) -> dict:
    """Between-session variability: the spread of per-session medians."""
    meds = np.array([s["p50_ms"] for s in sessions if s.get("p50_ms") is not None], dtype=float)
    if len(meds) == 0:
        return {"sessions": 0}
    return {"sessions": int(len(meds)), "median_of_session_medians_ms": float(np.median(meds)),
            "session_median_min_ms": float(meds.min()), "session_median_max_ms": float(meds.max()),
            "between_session_cv": float(meds.std(ddof=1) / meds.mean()) if len(meds) > 1 else None}
