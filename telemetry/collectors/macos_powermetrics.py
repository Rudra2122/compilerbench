"""Apple Silicon power, frequency and thermal pressure from `powermetrics`.

    sudo powermetrics --samplers cpu_power,gpu_power,thermal -i 200 -f plist

powermetrics needs root. This collector runs it via `sudo -n` (non-interactive),
so it works when the benchmark is started with sudo or when a sudoers rule allows
powermetrics without a password; otherwise it reports unavailable with the
reason. It never prompts and never invents values.

Output format: one plist document per sample, separated by NUL bytes. Every
value powermetrics reports for a sample is an average over that sample's
interval (`elapsed_ns`), so each Sample carries interval_s.

Keys read (defensively; which ones exist depends on chip and macOS version, and
the collector records what it actually found in `keys_seen`):
  processor.cpu_power / gpu_power / ane_power / combined_power   mW  -> W
  processor.clusters[].name, .freq_hz                            Hz
  gpu.freq_hz, gpu.idle_ratio
  thermal_pressure                                               string -> level
These are SoC/cluster-level counters: they are system-wide, not per-process.
"""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import threading
import time

from telemetry.base import Collector, Sample

THERMAL_LEVELS = {"Nominal": 0, "Moderate": 1, "Heavy": 2, "Trapping": 3, "Sleeping": 4}
POWER_KEYS = ("cpu_power", "gpu_power", "ane_power", "combined_power", "package_power")


def parse_sample(doc: dict, t_recv: float, source="powermetrics") -> tuple[list[Sample], set[str]]:
    """Turn one powermetrics plist dict into Samples. Pure function (tested with fixtures)."""
    out, seen = [], set()
    elapsed = doc.get("elapsed_ns")
    iv = float(elapsed) / 1e9 if isinstance(elapsed, (int, float)) and elapsed > 0 else None
    proc = doc.get("processor") or {}
    for k in POWER_KEYS:
        v = proc.get(k, doc.get(k))
        if isinstance(v, (int, float)):
            out.append(Sample(t_recv, f"power.{k.replace('_power', '')}_w", float(v) / 1000.0, "W", source, iv))
            seen.add(f"processor.{k}")
    for cl in proc.get("clusters", []) or []:
        name = str(cl.get("name", "cluster")).replace(" ", "_")
        if isinstance(cl.get("freq_hz"), (int, float)):
            out.append(Sample(t_recv, f"freq.{name}_mhz", cl["freq_hz"] / 1e6, "MHz", source, iv))
            seen.add("processor.clusters.freq_hz")
        if isinstance(cl.get("idle_ratio"), (int, float)):
            out.append(Sample(t_recv, f"util.{name}", 1.0 - float(cl["idle_ratio"]), "fraction", source, iv))
            seen.add("processor.clusters.idle_ratio")
    gpu = doc.get("gpu") or {}
    if isinstance(gpu.get("freq_hz"), (int, float)):
        out.append(Sample(t_recv, "freq.gpu_mhz", gpu["freq_hz"] / 1e6, "MHz", source, iv))
        seen.add("gpu.freq_hz")
    if isinstance(gpu.get("idle_ratio"), (int, float)):
        out.append(Sample(t_recv, "util.gpu", 1.0 - float(gpu["idle_ratio"]), "fraction", source, iv))
        seen.add("gpu.idle_ratio")
    tp = doc.get("thermal_pressure")
    if isinstance(tp, str):
        out.append(Sample(t_recv, "thermal.pressure_level", float(THERMAL_LEVELS.get(tp, -1)), "level", source, iv))
        seen.add("thermal_pressure")
    return out, seen


def split_stream(buf: bytes) -> tuple[list[bytes], bytes]:
    """Split a powermetrics plist stream on NUL separators; return (complete docs, remainder)."""
    parts = buf.split(b"\x00")
    return [p for p in parts[:-1] if p.strip()], parts[-1]


class PowermetricsCollector(Collector):
    name = "powermetrics"

    def __init__(self, interval_s=0.2, samplers=("cpu_power", "gpu_power", "thermal"), use_sudo=True):
        super().__init__(interval_s)
        self.samplers = samplers
        self.use_sudo = use_sudo
        self.proc = None
        self.keys_seen: set[str] = set()

    def cmd(self):
        c = ["powermetrics", "--samplers", ",".join(self.samplers), "-i", str(int(self.interval_s * 1000)), "-f", "plist"]
        if self.use_sudo and os.geteuid() != 0:
            c = ["sudo", "-n"] + c
        return c

    def probe(self):
        if sys.platform != "darwin":
            return False, "powermetrics is macOS-only"
        if not shutil.which("powermetrics"):
            return False, "powermetrics not found"
        if os.geteuid() != 0:
            r = subprocess.run(["sudo", "-n", "true"], capture_output=True)
            if r.returncode != 0:
                return False, ("needs root: run the benchmark with sudo, or add a sudoers rule for "
                               "/usr/bin/powermetrics (see docs/BENCHMARK_METHODOLOGY.md#power)")
        return True, None

    def start(self):
        ok, why = self.probe()
        self.health.available, self.health.reason = ok, why
        if not ok:
            return self
        self.proc = subprocess.Popen(self.cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return self

    def _reader(self):
        buf = b""
        while not self._stop.is_set():
            chunk = self.proc.stdout.read1(65536) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            docs, buf = split_stream(buf)
            for d in docs:
                t = time.monotonic()
                try:
                    samples, seen = parse_sample(plistlib.loads(d.strip()), t)
                except Exception as e:
                    self.health.parse_errors += 1
                    if len(self.health.notes) < 5:
                        self.health.notes.append(f"plist parse: {e}")
                    continue
                self.keys_seen |= seen
                for s in samples:
                    with self._lock:
                        self.samples.append(s)
                self.health.observe(t)

    def stop(self):
        self._stop.set()
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            err = self.proc.stderr.read().decode(errors="replace")[-500:] if self.proc.stderr else ""
            if err.strip():
                self.health.notes.append(f"stderr: {err.strip()}")
        if self._thread:
            self._thread.join(timeout=5)
        self.health.notes.append(f"keys_seen={sorted(self.keys_seen)}")
        return self
