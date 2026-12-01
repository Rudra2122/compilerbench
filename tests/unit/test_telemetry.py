"""Telemetry parsing and energy math. The powermetrics document below is a hand-built fixture
using the key names powermetrics documents for Apple Silicon; it is not captured output.
tests/hardware/test_apple_silicon.py checks the real tool on a Mac."""
import plistlib
import sys

import numpy as np
import pytest

from telemetry.base import Sample
from telemetry.collectors.macos_powermetrics import PowermetricsCollector, parse_sample, split_stream
from telemetry.collectors.system import parse_pmset_therm
from telemetry.energy import energy_report, integrate_interval_power, integrate_trapezoid

FIXTURE = {
    "elapsed_ns": 200_000_000,
    "thermal_pressure": "Moderate",
    "processor": {"cpu_power": 4200.0, "gpu_power": 150.0, "ane_power": 0.0, "combined_power": 4350.0,
                  "clusters": [{"name": "E-Cluster", "freq_hz": 2.064e9, "idle_ratio": 0.4},
                               {"name": "P-Cluster", "freq_hz": 4.056e9, "idle_ratio": 0.1}]},
    "gpu": {"freq_hz": 3.38e8, "idle_ratio": 0.95},
}


def test_parse_sample_units_and_keys():
    samples, seen = parse_sample(FIXTURE, t_recv=10.0)
    by = {s.metric: s for s in samples}
    assert by["power.combined_w"].value == pytest.approx(4.35)
    assert by["power.cpu_w"].interval_s == pytest.approx(0.2)
    assert by["freq.P-Cluster_mhz"].value == pytest.approx(4056)
    assert by["util.P-Cluster"].value == pytest.approx(0.9)
    assert by["thermal.pressure_level"].value == 1
    assert "processor.combined_power" in seen and "gpu.freq_hz" in seen


def test_parse_missing_keys_yields_nothing_not_zeros():
    samples, seen = parse_sample({"elapsed_ns": 1e8, "processor": {}}, 1.0)
    assert samples == [] and seen == set()


def test_split_stream_handles_partial_documents():
    a = plistlib.dumps(FIXTURE)
    buf = a + b"\x00" + a[:50]
    docs, rest = split_stream(buf)
    assert len(docs) == 1 and rest == a[:50]
    assert plistlib.loads(docs[0])["processor"]["cpu_power"] == 4200.0


def test_constant_power_energy_exact():
    s = [Sample(t, "power.combined_w", 5.0, "W", "x", 0.2) for t in np.arange(0.2, 10.01, 0.2)]
    r = integrate_interval_power(s, 1.0, 9.0, "power.combined_w")
    assert r["energy_j"] == pytest.approx(40.0) and r["coverage"] == pytest.approx(1.0)


def test_partial_overlap_and_gaps_reduce_coverage():
    s = [Sample(t, "p", 2.0, "W", "x", 1.0) for t in (1, 2, 3, 6, 7)]      # covers (0,3] and (5,7]
    r = integrate_interval_power(s, 0.5, 6.5, "p")
    assert r["covered_s"] == pytest.approx(2.5 + 1.5)
    assert r["energy_j"] == pytest.approx(8.0)
    assert r["coverage"] == pytest.approx(4 / 6)                          # no extrapolation over the gap


def test_energy_report_gross_vs_incremental():
    s = [Sample(t, "power.combined_w", 8.0, "W", "x", 0.5) for t in np.arange(0.5, 60.01, 0.5)]
    r = energy_report(s, 0.0, 60.0, n_completed=30_000, idle_power_w={"power.combined_w": 2.0},
                      metrics=("power.combined_w",))["metrics"]["power.combined_w"]
    assert r["energy_j"] == pytest.approx(480.0)
    assert r["gross_mj_per_inference"] == pytest.approx(16.0)
    assert r["incremental_mj_per_inference"] == pytest.approx(12.0)
    assert r["inferences_per_s_per_w"] == pytest.approx(62.5)


def test_unavailable_metric_is_reported_not_zero():
    r = energy_report([], 0, 1, 10, metrics=("power.ane_w",))
    assert r["metrics"]["power.ane_w"] == {"metric": "power.ane_w", "available": False, "reason": "no samples"}


def test_interval_required_for_interval_integration():
    with pytest.raises(ValueError):
        integrate_interval_power([Sample(1, "p", 1, "W", "x")], 0, 2, "p")


def test_trapezoid():
    assert integrate_trapezoid([0, 1, 2], [0, 2, 2]) == pytest.approx(3.0)


@pytest.mark.skipif(sys.platform == "darwin", reason="checks the non-mac path")
def test_powermetrics_unavailable_off_macos():
    c = PowermetricsCollector().start()
    c.stop()
    assert c.health.available is False and "macOS" in c.health.reason
    assert c.samples == []


def test_pmset_parse():
    txt = "Note: No thermal warning level has been recorded\n CPU_Scheduler_Limit \t= 100\n CPU_Available_CPUs \t= 8\n CPU_Speed_Limit \t= 72\n"
    assert parse_pmset_therm(txt) == {"CPU_Speed_Limit": 72, "CPU_Scheduler_Limit": 100, "CPU_Available_CPUs": 8,
                                      "thermal_warning_recorded": False}


def test_process_collector_runs():
    import time
    from telemetry.collectors.system import ProcessCollector
    c = ProcessCollector(0.05).start()
    time.sleep(0.3)
    c.stop()
    assert c.health.available and c.health.received >= 3
    assert any(s.metric == "process.rss_mb" and s.value > 0 for s in c.samples)
