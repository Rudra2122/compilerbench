"""Why is dynamic INT8 slower than FP32 on MobileNetV2? Attribute it by measurement (roadmap §11).

For representative MobileNetV2 conv shapes, single-operator ONNX graphs are timed
in ONNX Runtime with the same SessionConfig, so differences are kernel cost:

  fp32_conv            Conv (float)                                  optimized fp32 baseline
  dql_only             DynamicQuantizeLinear on the fp32 activation  runtime range estimation + quantization
  convinteger_preq     ConvInteger on an already-quantized input     integer kernel cost alone
  dynamic_full         DQL -> ConvInteger -> Cast -> Mul -> Mul      what quantize_dynamic emits per conv
  qlinearconv_static   QLinearConv on a quantized input              static int8 kernel (scales fixed offline)

Each shape is run single-thread and with all threads. The dynamic overhead is then
decomposed as  dynamic_full = dql_only + convinteger_preq + rescale_residual,
and the integer-kernel gap as  convinteger_preq - qlinearconv_static.

    python -m experiments.dynamic_int8_breakdown --out runs/.../profiles/dynamic_breakdown.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from backends.ort_session import SessionConfig, make_session
from benchmarks.harness import BenchConfig, interleaved

SHAPES = {   # name: (N,C,H,W), Cout, k, stride, group
    "stem_3x3_s2": ((1, 3, 224, 224), 32, 3, 2, 1),
    "expand_pw_24to144_56": ((1, 24, 56, 56), 144, 1, 1, 1),
    "depthwise_144_56": ((1, 144, 56, 56), 144, 3, 1, 144),
    "project_pw_144to32_28": ((1, 144, 28, 28), 32, 1, 1, 1),
    "late_pw_960to160_7": ((1, 960, 7, 7), 160, 1, 1, 1),
}


def _model(nodes, inputs, outputs, inits, ms=False):
    from onnx import helper
    ops = [helper.make_opsetid("", 17)] + ([helper.make_opsetid("com.microsoft", 1)] if ms else [])
    m = helper.make_model(helper.make_graph(nodes, "g", inputs, outputs, inits), opset_imports=ops)
    m.ir_version = 9
    return m


def build(shape, cout, k, stride, group):
    from onnx import TensorProto as T, helper, numpy_helper as nh
    rng = np.random.default_rng(0)
    n, c, h, w = shape
    pad = k // 2
    attrs = dict(kernel_shape=[k, k], strides=[stride, stride], pads=[pad] * 4, group=group)
    wf = rng.normal(0, 0.1, (cout, c // group, k, k)).astype(np.float32)
    wq = np.clip(np.rint(wf / (np.abs(wf).max() / 127)), -127, 127).astype(np.int8)
    xf_info = helper.make_tensor_value_info("x", T.FLOAT, list(shape))
    xq_info = helper.make_tensor_value_info("xq", T.UINT8, list(shape))
    yf = helper.make_tensor_value_info("y", T.FLOAT, None)
    yi = helper.make_tensor_value_info("y", T.INT32, None)
    yq = helper.make_tensor_value_info("y", T.UINT8, None)
    wf_i, wq_i = nh.from_array(wf, "W"), nh.from_array(wq, "Wq")
    wz = nh.from_array(np.array(0, np.int8), "wz")
    xs, xz = nh.from_array(np.array(0.02, np.float32), "xs"), nh.from_array(np.array(128, np.uint8), "xz")
    ws = nh.from_array(np.array(0.003, np.float32), "ws")
    ys, yz = nh.from_array(np.array(0.05, np.float32), "ys"), nh.from_array(np.array(0, np.uint8), "yz")
    mult = nh.from_array(np.array(0.003, np.float32), "wscale")
    models = {
        "fp32_conv": _model([helper.make_node("Conv", ["x", "W"], ["y"], **attrs)], [xf_info], [yf], [wf_i]),
        "dql_only": _model([helper.make_node("DynamicQuantizeLinear", ["x"], ["y", "s", "z"])], [xf_info],
                           [yq], []),
        "convinteger_preq": _model([helper.make_node("ConvInteger", ["xq", "Wq", "xz", "wz"], ["y"], **attrs)],
                                   [xq_info], [yi], [wq_i, xz, wz]),
        "dynamic_full": _model([
            helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
            helper.make_node("ConvInteger", ["q", "Wq", "z", "wz"], ["acc"], **attrs),
            helper.make_node("Cast", ["acc"], ["accf"], to=T.FLOAT),
            helper.make_node("Mul", ["s", "wscale"], ["scale"]),
            helper.make_node("Mul", ["accf", "scale"], ["y"])], [xf_info], [yf], [wq_i, wz, mult]),
        "qlinearconv_static": _model([helper.make_node("QLinearConv", ["xq", "xs", "xz", "Wq", "ws", "wz", "ys", "yz"],
                                                       ["y"], **attrs)], [xq_info], [yq], [wq_i, xs, xz, ws, wz, ys, yz]),
    }
    feeds = {"x": rng.normal(1, 1, shape).astype(np.float32), "xq": rng.integers(0, 256, shape, dtype=np.uint8)}
    return models, feeds


def run(threads_list=(1, 0), iters=200, rounds=3, shapes=None):
    out = {}
    for sname, spec in (shapes or SHAPES).items():
        models, feeds = build(*spec)
        out[sname] = {}
        for t in threads_list:
            cfg = SessionConfig(opt_level="all", intra_op_threads=t or None)
            fns, unsupported = {}, {}
            for vname, m in models.items():
                try:
                    s = make_session(m.SerializeToString(), cfg)
                    inp = s.get_inputs()[0].name
                    x = feeds[inp]
                    s.run(None, {inp: x})
                    fns[vname] = ((lambda s, inp: (lambda x: s.run(None, {inp: x})))(s, inp), [x])
                except Exception as e:
                    unsupported[vname] = f"{type(e).__name__}: {str(e)[:200]}"
            lat = interleaved(fns, BenchConfig(iters=iters, warmup_min=10, input_mode="repeated"), rounds=rounds,
                              keep_raw=False)["variants"]
            p50 = {k: v["p50_ms"] for k, v in lat.items()}
            rec = {"p50_ms": p50, "unsupported": unsupported, "session_config": cfg.describe()}
            if all(k in p50 for k in ("dynamic_full", "dql_only", "convinteger_preq")):
                rec["decomposition_ms"] = {
                    "range_estimation_and_quantize": p50["dql_only"],
                    "integer_conv": p50["convinteger_preq"],
                    "rescale_and_glue_residual": p50["dynamic_full"] - p50["dql_only"] - p50["convinteger_preq"],
                }
            if "qlinearconv_static" in p50 and "convinteger_preq" in p50:
                rec["convinteger_vs_qlinearconv"] = p50["convinteger_preq"] / p50["qlinearconv_static"]
            if "fp32_conv" in p50 and "dynamic_full" in p50:
                rec["dynamic_over_fp32"] = p50["dynamic_full"] / p50["fp32_conv"]
            out[sname][f"{t or 'default'}T"] = rec
            print(f"[{sname} {t or 'default'}T] " + "  ".join(f"{k} {v:.3f}" for k, v in p50.items())
                  + (f"  unsupported {list(unsupported)}" if unsupported else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", nargs="*", type=int, default=[1, 0])
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    res = run(args.threads, args.iters, args.rounds)
    if args.out:
        from orchestration.atomic import atomic_write_json
        from orchestration.runs import hardware_info, runtime_versions
        atomic_write_json(args.out, {"shapes": res, "hardware": hardware_info(), "versions": runtime_versions()})
    return res


if __name__ == "__main__":
    main()
