"""Telemetry primitives: samples on one monotonic clock, background collectors, health accounting.

Every sample carries the monotonic time it was *received* and, for counters that
report an average over an interval (powermetrics does), the interval length. The
energy integrator uses the interval, not the receipt time, so a 200 ms power
average is attributed to the 200 ms it covers.

A collector that cannot run (wrong OS, no privileges, tool missing) reports
`available: False` with a reason. It never substitutes values.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field


@dataclass
class Sample:
    t: float                 # time.monotonic() at receipt (end of interval for interval averages)
    metric: str
    value: float
    unit: str
    source: str
    interval_s: float | None = None   # set for averages over an interval ending at t
    scope: str = "system"             # "system" | "process" | "device"


@dataclass
class Health:
    available: bool = True
    reason: str | None = None
    expected_interval_s: float | None = None
    received: int = 0
    parse_errors: int = 0
    max_gap_s: float = 0.0
    first_t: float | None = None
    last_t: float | None = None
    overhead_cpu_pct: float | None = None
    notes: list[str] = field(default_factory=list)

    def observe(self, t: float):
        if self.last_t is not None:
            self.max_gap_s = max(self.max_gap_s, t - self.last_t)
        self.first_t = t if self.first_t is None else self.first_t
        self.last_t = t
        self.received += 1

    def summary(self, window: tuple[float, float] | None = None) -> dict:
        d = asdict(self)
        if self.expected_interval_s and window:
            exp = (window[1] - window[0]) / self.expected_interval_s
            d["expected_samples"] = exp
            d["completeness"] = min(1.0, self.received / exp) if exp > 0 else None
        return d


class Collector:
    name = "collector"

    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self.samples: list[Sample] = []
        self.health = Health(expected_interval_s=interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # subclasses implement
    def probe(self) -> tuple[bool, str | None]:
        return True, None

    def poll(self) -> list[Sample]:
        return []

    def run_loop(self):
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                for s in self.poll():
                    self.add(s)
            except Exception as e:  # a broken poll is recorded, not hidden
                self.health.parse_errors += 1
                if len(self.health.notes) < 5:
                    self.health.notes.append(f"{type(e).__name__}: {e}")
            self._stop.wait(max(0.0, self.interval_s - (time.monotonic() - t0)))

    def add(self, s: Sample):
        with self._lock:
            self.samples.append(s)
            self.health.observe(s.t)

    def start(self):
        ok, why = self.probe()
        self.health.available, self.health.reason = ok, why
        if not ok:
            return self
        self._thread = threading.Thread(target=self.run_loop, name=f"telemetry-{self.name}", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self
