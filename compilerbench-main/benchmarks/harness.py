"""Latency harness (replaces V2's common.bench).

V2: fixed 20 warmups, 100 timed calls on one repeated input, samples sorted
immediately, p50/p90 only, one session, default threads.

Now:
* Warmup runs until the rolling median stabilizes (or a cap is hit), and the
  harness records whether it actually stabilized.
* Raw samples are kept in execution order with monotonic timestamps; statistics
  are computed afterwards (benchmarks/statistics.py), including p95/p99 only when
  there are enough samples, a bootstrap CI for p50, and drift over time.
* Several independent sessions; between-session spread is reported.
* Inputs can be repeated (V2 behaviour) or cycled from a pool of real images.
* `interleaved` runs several variants in randomized order per round, so thermal
  state and background load are spread across variants instead of penalizing
  whichever ran last.
* `boundaries` times each stage of an inference request separately
  (preprocess / quantize / run / dequantize / postprocess) plus end-to-end.
"""
from __future__ import annotations

import gc
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

import numpy as np

from benchmarks import statistics as st


@dataclass
class BenchConfig:
    iters: int = 300
    sessions: int = 3
    warmup_min: int = 10
    warmup_max: int = 500
    stabilize_window: int = 10
    stabilize_rel_tol: float = 0.02
    input_mode: str = "repeated"          # "repeated" | "pool"
    disable_gc: bool = True
    session_pause_s: float = 0.0
    seed: int = 0

    def validate(self):
        for k in ("iters", "sessions", "warmup_max", "stabilize_window"):
            if getattr(self, k) < 1:
                raise ValueError(f"BenchConfig.{k} must be >= 1")
        if self.warmup_min < 0 or self.warmup_min > self.warmup_max:
            raise ValueError("need 0 <= warmup_min <= warmup_max")
        if self.input_mode not in ("repeated", "pool"):
            raise ValueError(self.input_mode)
        return self


def _input_iter(inputs: Sequence, mode: str):
    if mode == "repeated":
        x = inputs[0]
        while True:
            yield x
    i = 0
    while True:
        yield inputs[i % len(inputs)]
        i += 1


def warmup(fn: Callable, inputs: Sequence, cfg: BenchConfig) -> dict:
    it = _input_iter(inputs, cfg.input_mode)
    times, prev_med, stable_at = [], None, None
    w = cfg.stabilize_window
    for i in range(cfg.warmup_max):
        x = next(it)
        t0 = time.perf_counter_ns()
        fn(x)
        times.append((time.perf_counter_ns() - t0) / 1e6)
        if i + 1 >= max(cfg.warmup_min, 2 * w) and (i + 1) % w == 0:
            med = float(np.median(times[-w:]))
            if prev_med is not None and abs(med - prev_med) / max(prev_med, 1e-9) <= cfg.stabilize_rel_tol:
                stable_at = i + 1
                break
            prev_med = med
    return {"iterations": len(times), "stabilized": stable_at is not None, "first_call_ms": times[0] if times else None,
            "last_window_median_ms": float(np.median(times[-w:])) if times else None}


def _timed_session(fn, inputs, cfg: BenchConfig):
    it = _input_iter(inputs, cfg.input_mode)
    lat = np.empty(cfg.iters)
    ts = np.empty(cfg.iters)
    gc_was = gc.isenabled()
    if cfg.disable_gc:
        gc.disable()
    try:
        for i in range(cfg.iters):
            x = next(it)
            t0 = time.perf_counter_ns()
            fn(x)
            t1 = time.perf_counter_ns()
            lat[i] = (t1 - t0) / 1e6
            ts[i] = t0 / 1e9
    finally:
        if cfg.disable_gc and gc_was:
            gc.enable()
    return lat, ts


def measure(fn: Callable, inputs, cfg: BenchConfig | None = None, keep_raw=True) -> dict:
    cfg = (cfg or BenchConfig()).validate()
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]
    if len(inputs) == 0:
        raise ValueError("no inputs")
    wu = warmup(fn, inputs, cfg)
    sessions, all_lat, all_ts = [], [], []
    for s in range(cfg.sessions):
        if s and cfg.session_pause_s:
            time.sleep(cfg.session_pause_s)
        lat, ts = _timed_session(fn, inputs, cfg)
        summ = st.summarize(lat, ts)
        sessions.append({k: summ[k] for k in ("n", "p50_ms", "p90_ms", "mean_ms", "min_ms", "cv")})
        all_lat.append(lat)
        all_ts.append(ts)
    lat = np.concatenate(all_lat)
    ts = np.concatenate(all_ts)
    summary = st.summarize(lat, ts)
    out = {
        # V2-compatible keys first, so old readers keep working
        "p50_ms": summary["p50_ms"], "p90_ms": summary["p90_ms"], "mean_ms": summary["mean_ms"],
        "min_ms": summary["min_ms"], "iters": int(len(lat)),
        "summary": summary, "sessions": sessions, "between_sessions": st.pooled_sessions(sessions),
        "warmup": wu, "config": asdict(cfg),
        "boundary": "fn(x) wall clock, Python call included",
    }
    if keep_raw:
        out["raw"] = {"latency_ms": lat.round(6).tolist(), "t_s": (ts - ts[0]).round(6).tolist()}
    return out


def interleaved(variants: dict[str, tuple[Callable, Sequence]], cfg: BenchConfig | None = None,
                rounds: int = 5, keep_raw=True) -> dict:
    """Run variants in a randomized order each round; pool each variant's samples across rounds."""
    cfg = (cfg or BenchConfig()).validate()
    rng = random.Random(cfg.seed)
    names = list(variants)
    per = {n: ([], []) for n in names}
    orders = []
    for n in names:
        fn, inputs = variants[n]
        warmup(fn, inputs if isinstance(inputs, (list, tuple)) else [inputs], cfg)
    one = BenchConfig(**{**asdict(cfg), "sessions": 1})
    for _ in range(rounds):
        order = names[:]
        rng.shuffle(order)
        orders.append(order)
        for n in order:
            fn, inputs = variants[n]
            lat, ts = _timed_session(fn, inputs if isinstance(inputs, (list, tuple)) else [inputs], one)
            per[n][0].append(lat)
            per[n][1].append(ts)
    out = {"rounds": rounds, "orders": orders, "variants": {}}
    for n, (ls, tss) in per.items():
        lat, ts = np.concatenate(ls), np.concatenate(tss)
        summ = st.summarize(lat, ts)
        sess = [st.summarize(l) for l in ls]
        out["variants"][n] = {"p50_ms": summ["p50_ms"], "p90_ms": summ["p90_ms"], "mean_ms": summ["mean_ms"],
                              "min_ms": summ["min_ms"], "iters": int(len(lat)), "summary": summ,
                              "between_rounds": st.pooled_sessions(sess),
                              **({"raw": {"latency_ms": lat.round(6).tolist()}} if keep_raw else {})}
    return out


@dataclass
class Boundary:
    name: str
    fn: Callable          # takes the previous stage's output, returns this stage's output


def boundaries(stages: list[Boundary], inputs: Sequence, iters=200, warmup_iters=20) -> dict:
    """Time each request stage separately plus end-to-end, on the same request."""
    names = [s.name for s in stages]
    rec = {n: np.empty(iters) for n in names}
    e2e = np.empty(iters)
    for i in range(warmup_iters + iters):
        x = inputs[i % len(inputs)]
        t_start = time.perf_counter_ns()
        for s in stages:
            t0 = time.perf_counter_ns()
            x = s.fn(x)
            if i >= warmup_iters:
                rec[s.name][i - warmup_iters] = (time.perf_counter_ns() - t0) / 1e6
        if i >= warmup_iters:
            e2e[i - warmup_iters] = (time.perf_counter_ns() - t_start) / 1e6
    out = {n: {k: v for k, v in st.summarize(rec[n]).items() if k in ("n", "p50_ms", "p90_ms", "mean_ms")}
           for n in names}
    out["end_to_end"] = {k: v for k, v in st.summarize(e2e).items() if k in ("n", "p50_ms", "p90_ms", "p99_ms", "mean_ms")}
    out["order"] = names
    return out
