"""Real-hardware checks for the Apple M3. Skipped unless CB_HARDWARE=1 on macOS arm64.

    CB_HARDWARE=1 sudo -E python -m pytest tests/hardware/test_apple_silicon.py -m hardware

Passing the mocked/unit tests says nothing about these: they talk to the real
powermetrics, Core ML and XNNPACK on this machine.
"""
import os
import platform
import sys
import time

import numpy as np
import pytest

pytestmark = [pytest.mark.hardware,
              pytest.mark.skipif(not (sys.platform == "darwin" and platform.machine() == "arm64"
                                      and os.environ.get("CB_HARDWARE") == "1"),
                                 reason="needs Apple Silicon and CB_HARDWARE=1")]


def test_powermetrics_reports_power_with_intervals():
    from telemetry.collectors.macos_powermetrics import PowermetricsCollector
    c = PowermetricsCollector(0.2).start()
    if not c.health.available:
        pytest.skip(c.health.reason)
    t_end = time.monotonic() + 2.0
    x = 0.0
    while time.monotonic() < t_end:        # some load so power is non-trivial
        x += float(np.sum(np.random.rand(200_000)))
    c.stop()
    names = {s.metric for s in c.samples}
    assert "power.cpu_w" in names, f"keys seen: {c.keys_seen}"
    assert all(s.interval_s and 0.05 < s.interval_s < 1.0 for s in c.samples if s.metric == "power.cpu_w")
    assert c.health.received >= 5 and c.health.parse_errors == 0


def test_kernels_neon_available_and_correct():
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    b = os.path.join(root, "kernels", "build")
    subprocess.check_call(["cmake", "-S", os.path.join(root, "kernels"), "-B", b, "-DCMAKE_BUILD_TYPE=Release"])
    subprocess.check_call(["cmake", "--build", b, "-j"])
    out = subprocess.check_output([os.path.join(b, "cb_kernel_test")], text=True)
    assert "neon=1" in out and "failures=0" in out


def test_coreml_predicts_and_reports_placement(tmp_path):
    ct = pytest.importorskip("coremltools")
    torch = pytest.importorskip("torch")
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.ReLU()).eval()
    traced = torch.jit.trace(m, torch.randn(1, 3, 32, 32))
    ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=(1, 3, 32, 32))], convert_to="mlprogram")
    p = str(tmp_path / "m.mlpackage")
    ml.save(p)
    from stage6_apple import placement
    pl = placement(p, "ALL")
    assert pl["status"] == "ok", pl
    y = ct.models.MLModel(p).predict({"x": np.random.rand(1, 3, 32, 32).astype(np.float32)})
    assert next(iter(y.values())).shape == (1, 8, 30, 30)


def test_xnnpack_probes_pass_on_this_machine():
    pytest.importorskip("executorch")
    from validation import xnnpack_probe
    res = xnnpack_probe.main([])
    assert res["all_passed"], {k: v for k, v in res["scenarios"].items() if not v.get("passed")}
