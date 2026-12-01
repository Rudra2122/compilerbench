"""Energy integration and telemetry sessions.

    E          = integral over [t0, t1] of P(t) dt
    E_per_inf  = E / N_completed
    E_incr     = integral of (P(t) - P_idle) dt        (reported separately, never instead of E)

powermetrics reports *average* power over each sample interval, so P(t) is
piecewise constant: sample i covers (t_i - dt_i, t_i]. Energy in a window is
the sum of P_i times the overlap of each interval with the window. Parts of the
window not covered by any interval are reported as `coverage < 1` and the
energy is NOT extrapolated over them; the caller decides whether coverage is
good enough (policy default: >= 0.95).

These counters are SoC-level. "Energy per inference" is therefore "SoC energy
while the benchmark ran, divided by inferences", which includes everything else
the machine did. The incremental number subtracts an idle baseline measured in a
separate window; it is an estimate whose error is the drift of the idle level.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from telemetry.base import Collector, Sample


def integrate_interval_power(samples: list[Sample], t0: float, t1: float, metric: str) -> dict:
    if t1 <= t0:
        raise ValueError("empty window")
    s = sorted((x for x in samples if x.metric == metric), key=lambda x: x.t)
    if not s:
        return {"metric": metric, "available": False, "reason": "no samples"}
    energy, covered, used = 0.0, 0.0, 0
    for x in s:
        if x.interval_s is None:
            raise ValueError(f"{metric}: sample without interval; use integrate_trapezoid")
        a, b = x.t - x.interval_s, x.t
        ov = max(0.0, min(b, t1) - max(a, t0))
        if ov > 0:
            energy += x.value * ov
            covered += ov
            used += 1
    dur = t1 - t0
    return {"metric": metric, "available": True, "energy_j": energy, "window_s": dur, "covered_s": covered,
            "coverage": min(1.0, covered / dur), "samples_used": used,
            "mean_power_w": energy / covered if covered > 0 else None}


def integrate_trapezoid(t: np.ndarray, p: np.ndarray) -> float:
    """For instantaneous power samples. Kept for collectors that report point values."""
    t, p = np.asarray(t, float), np.asarray(p, float)
    if len(t) < 2:
        return 0.0
    return float(np.sum((p[1:] + p[:-1]) / 2 * np.diff(t)))


def energy_report(samples, t0, t1, n_completed: int, idle_power_w: dict | None = None,
                  metrics=("power.combined_w", "power.cpu_w", "power.gpu_w", "power.ane_w"), min_coverage=0.95) -> dict:
    out = {"window_s": t1 - t0, "n_completed": n_completed, "metrics": {}}
    for m in metrics:
        r = integrate_interval_power(samples, t0, t1, m)
        if not r.get("available"):
            out["metrics"][m] = r
            continue
        r["coverage_ok"] = r["coverage"] >= min_coverage
        if n_completed > 0:
            r["gross_mj_per_inference"] = r["energy_j"] / n_completed * 1000
            r["inferences_per_s_per_w"] = (n_completed / r["window_s"]) / r["mean_power_w"] if r["mean_power_w"] else None
        if idle_power_w and m in idle_power_w and r["covered_s"] > 0:
            inc = r["energy_j"] - idle_power_w[m] * r["covered_s"]
            r["incremental_energy_j"] = inc
            r["idle_power_w"] = idle_power_w[m]
            if n_completed > 0:
                r["incremental_mj_per_inference"] = inc / n_completed * 1000
        out["metrics"][m] = r
    return out


@dataclass
class Window:
    t0: float
    t1: float


class TelemetrySession:
    """Run collectors around a workload.

        with TelemetrySession.default() as ts:
            idle = ts.measure_idle(10)
            with ts.window() as w:
                n = run_benchmark()
            report = ts.report(w, n, idle)
    """

    def __init__(self, collectors: list[Collector]):
        self.collectors = collectors

    @classmethod
    def default(cls, interval_s=0.2):
        from telemetry.collectors.macos_powermetrics import PowermetricsCollector
        from telemetry.collectors.system import MemoryCollector, ProcessCollector, ThermalCollector
        return cls([PowermetricsCollector(interval_s), ProcessCollector(interval_s), MemoryCollector(1.0),
                    ThermalCollector(2.0)])

    def __enter__(self):
        self.wall_mono_start = (time.time(), time.monotonic())
        for c in self.collectors:
            c.start()
        return self

    def __exit__(self, *exc):
        for c in self.collectors:
            c.stop()
        self.wall_mono_end = (time.time(), time.monotonic())
        return False

    def window(self):
        session = self

        class _W:
            def __enter__(self):
                self.w = Window(time.monotonic(), float("nan"))
                return self.w

            def __exit__(self, *exc):
                self.w.t1 = time.monotonic()
                # let the in-flight sampling interval finish so the window's tail is covered
                time.sleep(max((c.interval_s for c in session.collectors if c.health.available), default=0))
                return False
        return _W()

    def samples(self) -> list[Sample]:
        return [s for c in self.collectors for s in c.samples]

    def measure_idle(self, seconds: float, metrics=("power.combined_w", "power.cpu_w", "power.gpu_w", "power.ane_w")):
        t0 = time.monotonic()
        time.sleep(seconds)
        t1 = time.monotonic()
        time.sleep(max((c.interval_s for c in self.collectors), default=0))
        out = {}
        for m in metrics:
            r = integrate_interval_power(self.samples(), t0, t1, m)
            if r.get("available") and r["covered_s"] > 0:
                out[m] = r["mean_power_w"]
        return out

    def report(self, w: Window, n_completed: int, idle: dict | None = None) -> dict:
        samples = self.samples()
        series = {}
        for s in samples:
            if w.t0 - 1 <= s.t <= w.t1 + 1:
                series.setdefault(s.metric, []).append([round(s.t - w.t0, 4), s.value])
        return {
            "clock": {"wall_at_start": self.wall_mono_start[0], "mono_at_start": self.wall_mono_start[1],
                      "note": "all t values are time.monotonic(); wall = wall_at_start + (t - mono_at_start)"},
            "energy": energy_report(samples, w.t0, w.t1, n_completed, idle),
            "collectors": {c.name: c.health.summary((w.t0, w.t1)) for c in self.collectors},
            "series": series,
        }
