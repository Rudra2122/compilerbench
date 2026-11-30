"""Throughput, concurrency, cold start and sustained-load experiments.

Definitions used everywhere in this module:
  service time    time a request spends executing
  queue time      time between arrival and start of execution
  latency         queue time + service time
  throughput      completed requests / wall-clock elapsed  (NOT 1 / median latency)
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Callable, Sequence

import numpy as np

from benchmarks import statistics as st


def batch_scaling(make_fn: Callable[[int], Callable], make_input: Callable[[int], object],
                  batch_sizes=(1, 2, 4, 8, 16), iters=100, warmup_iters=10) -> dict:
    """For each batch size: per-call latency and samples/s. make_fn(bs) may raise to mark unsupported."""
    out = {}
    for bs in batch_sizes:
        try:
            fn, x = make_fn(bs), make_input(bs)
        except Exception as e:  # unsupported combination: record it, don't hide it
            out[bs] = {"supported": False, "reason": f"{type(e).__name__}: {e}"}
            continue
        for _ in range(warmup_iters):
            fn(x)
        lat = []
        t_begin = time.perf_counter()
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(x)
            lat.append((time.perf_counter() - t0) * 1000)
        elapsed = time.perf_counter() - t_begin
        s = st.summarize(lat)
        out[bs] = {"supported": True, "p50_ms": s["p50_ms"], "p90_ms": s["p90_ms"],
                   "throughput_samples_per_s": bs * iters / elapsed,
                   "per_sample_p50_ms": s["p50_ms"] / bs}
    return out


def closed_loop(fn: Callable, inputs: Sequence, workers: int, duration_s: float) -> dict:
    """K clients, each issuing the next request as soon as the previous completes."""
    stop = time.perf_counter() + duration_s
    lat = [[] for _ in range(workers)]
    errors = []

    def client(k):
        i = k
        while time.perf_counter() < stop:
            t0 = time.perf_counter()
            try:
                fn(inputs[i % len(inputs)])
            except Exception as e:  # pragma: no cover
                errors.append(repr(e))
                return
            lat[k].append((time.perf_counter() - t0) * 1000)
            i += workers

    t0 = time.perf_counter()
    th = [threading.Thread(target=client, args=(k,)) for k in range(workers)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    elapsed = time.perf_counter() - t0
    all_lat = np.concatenate([np.array(l) for l in lat if l]) if any(lat) else np.array([])
    out = {"mode": "closed_loop", "workers": workers, "elapsed_s": elapsed, "completed": int(len(all_lat)),
           "throughput_rps": len(all_lat) / elapsed, "errors": errors[:5]}
    if len(all_lat):
        out["service"] = {k: v for k, v in st.summarize(all_lat).items()
                          if k in ("n", "p50_ms", "p90_ms", "p95_ms", "p99_ms", "unavailable")}
    return out


def open_loop(fn: Callable, inputs: Sequence, rate_rps: float, workers: int, duration_s: float, seed=0) -> dict:
    """Poisson arrivals at `rate_rps` into a FIFO served by `workers` threads.
    Separates queue time from service time; reports completed throughput and backlog."""
    rng = np.random.default_rng(seed)
    q: queue.Queue = queue.Queue()
    records = []
    lock = threading.Lock()
    done = threading.Event()

    def worker():
        while True:
            item = q.get()
            if item is None:
                return
            i, t_arr = item
            t_start = time.perf_counter()
            fn(inputs[i % len(inputs)])
            t_end = time.perf_counter()
            with lock:
                records.append((t_arr, t_start, t_end))

    th = [threading.Thread(target=worker) for _ in range(workers)]
    for t in th:
        t.start()
    t0 = time.perf_counter()
    i, next_t = 0, t0
    while next_t < t0 + duration_s:
        now = time.perf_counter()
        if now < next_t:
            time.sleep(min(next_t - now, 0.001))
            continue
        q.put((i, next_t))
        i += 1
        next_t += rng.exponential(1 / rate_rps)
    issued = i
    t_issue_end = time.perf_counter()
    for _ in th:
        q.put(None)
    for t in th:
        t.join()
    done.set()
    t_end = time.perf_counter()
    r = np.array(records)
    qt = (r[:, 1] - r[:, 0]) * 1000
    sv = (r[:, 2] - r[:, 1]) * 1000
    lat = (r[:, 2] - r[:, 0]) * 1000
    pick = ("n", "p50_ms", "p90_ms", "p95_ms", "p99_ms", "unavailable")
    return {"mode": "open_loop", "offered_rps": rate_rps, "workers": workers, "issued": issued,
            "completed": int(len(r)),
            "completed_throughput_rps": len(r) / (t_end - t0),
            "drain_time_s": t_end - t_issue_end,
            "queue": {k: v for k, v in st.summarize(qt).items() if k in pick},
            "service": {k: v for k, v in st.summarize(sv).items() if k in pick},
            "latency": {k: v for k, v in st.summarize(lat).items() if k in pick},
            "saturated": bool(np.median(qt) > np.median(sv))}


COLD_START_CHILD = r"""
import json, os, sys, time, resource
t0 = time.perf_counter()
spec = json.loads(sys.argv[1])
import importlib
mod = importlib.import_module(spec["module"])
t_import = time.perf_counter()
runner = getattr(mod, spec["factory"])(**spec.get("kwargs", {}))
t_load = time.perf_counter()
rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
runner()
t_first = time.perf_counter()
for _ in range(spec.get("warm_iters", 20)):
    runner()
t_w0 = time.perf_counter(); runner(); t_w1 = time.perf_counter()
scale = 1 if sys.platform == "darwin" else 1024   # ru_maxrss: bytes on macOS, KiB on Linux
print(json.dumps({"import_s": t_import - t0, "load_s": t_load - t_import, "first_inference_s": t_first - t_load,
                  "warm_inference_s": t_w1 - t_w0, "peak_rss_after_load_bytes": rss_after_load * scale,
                  "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale}))
"""


def cold_start(module: str, factory: str, kwargs=None, repeats=5, cwd=None) -> dict:
    """Fresh process per repeat: import, model load, first inference, warm inference, peak RSS.
    `module.factory(**kwargs)` must return a zero-arg callable that runs one inference."""
    runs = []
    for _ in range(repeats):
        spec = json.dumps({"module": module, "factory": factory, "kwargs": kwargs or {}})
        p = subprocess.run([sys.executable, "-c", COLD_START_CHILD, spec], capture_output=True, text=True,
                           cwd=cwd, env={**os.environ, "PYTHONPATH": cwd or os.getcwd()})
        if p.returncode != 0:
            return {"ok": False, "stderr": p.stderr[-2000:]}
        runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    keys = runs[0].keys()
    return {"ok": True, "repeats": repeats, "runs": runs,
            "median": {k: float(np.median([r[k] for r in runs])) for k in keys}}


def repeated_load_leak_check(load: Callable[[], object], run: Callable[[object], None], cycles=20) -> dict:
    """Load/run/drop a model repeatedly in one process and watch RSS. Growth that keeps
    rising across cycles suggests a leak; one-time growth after the first cycle is caching."""
    import gc
    try:
        import psutil
        proc = psutil.Process()
        rss = lambda: proc.memory_info().rss
    except ImportError:  # pragma: no cover
        return {"available": False, "reason": "psutil not installed"}
    samples = []
    for _ in range(cycles):
        m = load()
        run(m)
        del m
        gc.collect()
        samples.append(rss())
    s = np.array(samples, dtype=float)
    tail = s[len(s) // 2:]
    slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) > 2 else 0.0
    return {"available": True, "rss_bytes": samples, "second_half_slope_bytes_per_cycle": slope,
            "suspected_leak": bool(slope > 256 * 1024)}


def sustained(fn: Callable, inputs: Sequence, duration_s: float, window_s: float = 5.0,
              on_window: Callable[[dict], None] | None = None) -> dict:
    """Run back-to-back for `duration_s`; per window report completed/s and latency quantiles.
    Pair with a telemetry collector to see power/thermal/frequency on the same clock."""
    t0 = time.perf_counter()
    windows, cur, wstart, i = [], [], t0, 0
    while True:
        now = time.perf_counter()
        if now - t0 >= duration_s:
            break
        a = time.perf_counter()
        fn(inputs[i % len(inputs)])
        b = time.perf_counter()
        cur.append((b - a) * 1000)
        i += 1
        if b - wstart >= window_s:
            w = {"t_start_s": wstart - t0, "t_end_s": b - t0, "completed": len(cur),
                 "throughput_rps": len(cur) / (b - wstart), "p50_ms": float(np.median(cur)),
                 "p90_ms": float(np.quantile(cur, 0.9))}
            windows.append(w)
            if on_window:
                on_window(w)
            cur, wstart = [], b
    if not windows:
        return {"windows": [], "note": "duration shorter than one window"}
    thr = np.array([w["throughput_rps"] for w in windows])
    base = float(np.median(thr[: max(1, len(thr) // 10)]))
    tail = float(np.median(thr[-max(1, len(thr) // 10):]))
    degraded = np.where(thr < 0.95 * base)[0]
    return {"windows": windows, "initial_throughput_rps": base, "final_throughput_rps": tail,
            "degradation_pct": (1 - tail / base) * 100 if base > 0 else None,
            "time_to_5pct_degradation_s": windows[int(degraded[0])]["t_start_s"] if len(degraded) else None}
