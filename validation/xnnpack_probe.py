"""Operator-level probes for the XNNPACK INT8 lowering (roadmap §3 test table).

The delegated XNNPACK subgraph is opaque, so instead of capturing its internals
each operator pattern MobileNetV2 uses is lowered *alone* through the same
PT2E -> XNNPACKQuantizer -> to_edge_transform_and_lower path, and two outputs
are compared on the same inputs:

  et      ExecuTorch program with the XNNPACK delegate (what ships)
  pt2e    the PT2E-converted module (simulated quantization: dq -> fp32 op -> q)

The output quantization parameters are read from the converted graph
(activation_capture.fx_qparams), not re-derived, and the error is reported in
output quantization steps (LSBs). A correct single-op lowering should be within
1 LSB (the simulated path rounds a float product, the integer kernel rounds a
requantization multiply). More than that is a bug or an undocumented semantic
difference and fails the scenario. The independent integer reference
(quantization/reference/int8.py) is checked against ORT's integer kernels in
tests/unit/test_integer_conv.py; wiring it to XNNPACK's per-op int8 weights is
listed in docs/REMAINING_LIMITATIONS.md.

    python -m validation.xnnpack_probe --out runs/.../profiles/xnnpack_probe.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

SCENARIOS = ("conv3x3", "pointwise", "depthwise", "residual_add", "relu6", "conv_relu6", "extreme_input",
             "linear")


def _modules():
    import torch
    from torch import nn

    class Add(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv2d(16, 16, 1)
            self.b = nn.Conv2d(16, 16, 1)

        def forward(self, x):
            return self.a(x) + self.b(x)

    class Lin(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(64, 32)

        def forward(self, x):
            return self.fc(x.mean((2, 3)))

    torch.manual_seed(0)
    return {
        "conv3x3": (nn.Conv2d(16, 24, 3, padding=1), (1, 16, 14, 14), 1.0),
        "pointwise": (nn.Conv2d(32, 64, 1), (1, 32, 14, 14), 1.0),
        "depthwise": (nn.Conv2d(32, 32, 3, padding=1, groups=32), (1, 32, 14, 14), 1.0),
        "residual_add": (Add(), (1, 16, 14, 14), 1.0),
        "relu6": (nn.Sequential(nn.Conv2d(16, 16, 1), nn.ReLU6()), (1, 16, 14, 14), 3.0),
        "conv_relu6": (nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32).eval(), nn.ReLU6()),
                       (1, 16, 14, 14), 1.0),
        "extreme_input": (nn.Conv2d(16, 16, 3, padding=1), (1, 16, 14, 14), 50.0),
        "linear": (Lin(), (1, 64, 7, 7), 1.0),
    }


def _calib(shape, scale, n=16, seed=0):
    import torch
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=g) * scale for _ in range(n)]


def probe(name: str) -> dict:
    import torch
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (XNNPACKQuantizer,
                                                                         get_symmetric_quantization_config)
    from executorch.exir import to_edge_transform_and_lower
    from executorch.extension.pybindings import portable_lib as et_rt
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from validation.activation_capture import fx_qparams

    mod, shape, scale = _modules()[name]
    mod = mod.eval()
    calib = _calib(shape, scale)
    test = _calib(shape, scale * (3.0 if name == "extreme_input" else 1.0), n=8, seed=1)
    ep = torch.export.export(mod, (calib[0],))
    q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    m = prepare_pt2e(ep.module(), q)
    with torch.no_grad():
        for c in calib:
            m(c)
    m = convert_pt2e(m)
    qp = fx_qparams(m)
    out_q = [r for r in qp if r["kind"] == "quantize" and not r["per_channel"]]
    if not out_q:
        return {"passed": False, "error": "no output quantize node found in converted graph"}
    o_scale, o_zp = float(out_q[-1]["args"][1]), int(out_q[-1]["args"][2])
    edge = to_edge_transform_and_lower(torch.export.export(m, (calib[0],)), partitioner=[XnnpackPartitioner()])
    prog = edge.to_executorch()
    program_bytes = bytes(prog.buffer)   # must outlive `et`: the loader does not copy it
    et = et_rt._load_for_executorch_from_buffer(program_bytes)
    from executorch.devtools.backend_debug import get_delegation_info
    info = get_delegation_info(edge.exported_program().graph_module)
    errs, lsb, frac_off = [], [], []
    with torch.no_grad():
        for x in test:
            ref = m(x).numpy()
            got = et.forward((x,))[0].numpy()
            d = np.abs(np.rint(got / o_scale) - np.rint(ref / o_scale))
            errs.append(np.abs(got - ref).max())
            lsb.append(d.max())
            frac_off.append(float((d > 0).mean()))
    max_lsb = float(max(lsb))
    delegated = int(info.num_delegated_subgraphs) > 0
    return {"passed": bool(max_lsb <= 1.0 and delegated), "max_abs_err": float(max(errs)),
            "max_lsb_vs_pt2e": max_lsb, "frac_elements_off_by_1lsb": float(np.mean(frac_off)),
            "output_scale": o_scale, "output_zero_point": o_zp, "n_inputs": len(test),
            "qparam_nodes": len(qp), "delegated_subgraphs": int(info.num_delegated_subgraphs),
            "non_delegated_ops": int(info.num_non_delegated_nodes)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = {"scenarios": {}}
    for s in args.scenarios:
        try:
            res["scenarios"][s] = probe(s)
        except Exception as e:
            res["scenarios"][s] = {"passed": False, "error": f"{type(e).__name__}: {e}"}
        print(f"[probe] {s:14s} {json.dumps(res['scenarios'][s])}")
    res["all_passed"] = all(v.get("passed") for v in res["scenarios"].values())
    if args.out:
        from orchestration.atomic import atomic_write_json
        atomic_write_json(args.out, res)
    return res


if __name__ == "__main__":
    main()
