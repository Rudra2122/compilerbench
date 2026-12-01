"""Process, memory and thermal collectors that need no privileges.

process   psutil: CPU % of the benchmark process, RSS, threads            scope=process
memory    psutil system memory + macOS kern.memorystatus_vm_pressure_level scope=system
thermal   macOS `pmset -g therm` (CPU_Speed_Limit, thermal warning level);
          Linux /sys/class/thermal zones (degrees C)                      scope=system
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import time

from telemetry.base import Collector, Sample


class ProcessCollector(Collector):
    name = "process"

    def __init__(self, interval_s=0.2, pid=None):
        super().__init__(interval_s)
        self.pid = pid or os.getpid()

    def probe(self):
        try:
            import psutil
            self.p = psutil.Process(self.pid)
            self.p.cpu_percent(None)
            return True, None
        except Exception as e:
            return False, f"psutil unavailable: {e}"

    def poll(self):
        t = time.monotonic()
        with self.p.oneshot():
            return [Sample(t, "process.cpu_pct", self.p.cpu_percent(None), "%", "psutil", self.interval_s, "process"),
                    Sample(t, "process.rss_mb", self.p.memory_info().rss / 2**20, "MB", "psutil", None, "process"),
                    Sample(t, "process.threads", float(self.p.num_threads()), "count", "psutil", None, "process")]


class MemoryCollector(Collector):
    name = "memory"

    def probe(self):
        try:
            import psutil  # noqa: F401
            return True, None
        except ImportError:
            return False, "psutil unavailable"

    def poll(self):
        import psutil
        t = time.monotonic()
        vm = psutil.virtual_memory()
        out = [Sample(t, "memory.used_pct", vm.percent, "%", "psutil"),
               Sample(t, "memory.available_mb", vm.available / 2**20, "MB", "psutil")]
        if sys.platform == "darwin":
            try:
                lvl = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True).strip()
                out.append(Sample(t, "memory.pressure_level", float(lvl), "level(1=normal,2=warn,4=critical)", "sysctl"))
            except Exception:
                pass
        return out


def parse_pmset_therm(text: str) -> dict:
    out = {}
    for key in ("CPU_Speed_Limit", "CPU_Scheduler_Limit", "CPU_Available_CPUs"):
        m = re.search(rf"{key}\s*=\s*(\d+)", text)
        if m:
            out[key] = int(m.group(1))
    m = re.search(r"thermal warning level", text, re.I)
    if m:
        out["thermal_warning_recorded"] = "No thermal warning level has been recorded" not in text
    return out


class ThermalCollector(Collector):
    name = "thermal"

    def probe(self):
        if sys.platform == "darwin":
            return True, None
        if glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            return True, None
        return False, "no thermal interface on this platform"

    def poll(self):
        t = time.monotonic()
        out = []
        if sys.platform == "darwin":
            info = parse_pmset_therm(subprocess.check_output(["pmset", "-g", "therm"], text=True))
            for k, v in info.items():
                out.append(Sample(t, f"thermal.{k}", float(v), "value", "pmset"))
        else:
            for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp")):
                try:
                    out.append(Sample(t, f"thermal.{z.split('/')[-2]}_c", int(open(z).read()) / 1000, "C", "sysfs"))
                except (OSError, ValueError):
                    pass
        return out
