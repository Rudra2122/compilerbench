"""Real Qualcomm AI Hub checks. Skipped unless CB_HARDWARE=1 and an AI Hub token is configured.

These spend AI Hub quota. They check the two assumptions the quantized-I/O path
relies on, on a tiny model, before stage 5 runs MobileNetV2:
  1. with --quantize_io the compiled model returns 8-bit outputs of the expected dtype
  2. dequantizing them with the QDQ graph's output parameters reproduces the float-I/O
     model's outputs to within one output step
"""
import os

import numpy as np
import pytest

pytestmark = [pytest.mark.hardware, pytest.mark.skipif(os.environ.get("CB_HARDWARE") != "1",
                                                       reason="needs CB_HARDWARE=1 and AI Hub access")]


def test_quantize_io_contract_on_tiny_model(tmp_path):
    hub = pytest.importorskip("qai_hub")
    torch = pytest.importorskip("torch")
    from orchestration.aihub import (Ledger, download_onnx, interpret_qio_output, Orchestrator, QaiHubClient, dequantize_outputs, qio_params_from_onnx,
                                     quantize_inputs, select_output, stack_outputs)
    device = hub.Device(os.environ.get("CB_AIHUB_DEVICE", "Samsung Galaxy S24 (Family)"))
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                            torch.nn.Flatten(), torch.nn.Linear(4, 1000)).eval()
    traced = torch.jit.trace(m, torch.randn(1, 3, 32, 32))
    o = Orchestrator(QaiHubClient(), Ledger(tmp_path / "jobs.json"))
    onnx_m = o.step("t", "compile_onnx", model=traced, device=device, input_specs={"image": (1, 3, 32, 32)},
                    options="--target_runtime onnx")
    xs = [np.random.default_rng(i).normal(size=(1, 3, 32, 32)).astype(np.float32) for i in range(8)]
    q = o.step("t", "quantize", model=onnx_m, calibration_data={"image": xs},
               weights_dtype=hub.QuantizeDtype.INT8, activations_dtype=hub.QuantizeDtype.INT8)
    p = qio_params_from_onnx(download_onnx(q, tmp_path / "q.onnx"))
    f = o.step("float", "compile", model=q, device=device, options="--target_runtime qnn_dlc")
    qi = o.step("qio", "compile", model=q, device=device, options="--target_runtime qnn_dlc --quantize_io")
    of = stack_outputs(select_output(o.step("float", "inference", model=f, device=device, inputs={"image": xs}), None)[1], 8)
    oq = select_output(o.step("qio", "inference", model=qi, device=device,
                              inputs={"image": quantize_inputs(xs, p["input"])}), None)[1]
    deq, form = interpret_qio_output(oq, 8, p["output"])
    print("qio output form:", form)
    assert np.abs(deq - of).max() <= 1.01 * p["output"]["scale"]
