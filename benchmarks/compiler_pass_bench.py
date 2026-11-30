"""Measure what our own compiler passes buy, with ONNX Runtime's optimizer turned OFF.

With ORT_ENABLE_ALL, ORT would fold BN and fuse Conv+Clip itself, hiding the
effect of our passes. With ORT_DISABLE_ALL, the only graph-level rewriting is
ours, so before/after isolates it.

    python -m benchmarks.compiler_pass_bench [--onnx model_with_bn.onnx] [--threads 1]

Without --onnx, exports torchvision MobileNetV2 (BN preserved) with random but
non-trivial BN statistics. Reports: node counts, intermediate tensor bytes (from
shape inference), numerical check, and interleaved latency for
  original (ORT off) | ours (ORT off) | original (ORT ALL)  <- the runtime's own optimizer, for reference
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.harness import BenchConfig, interleaved
from compiler.graph_ir import from_onnx, intermediate_bytes, to_onnx
from compiler.pass_manager import numeric_check, run_passes


def export_mnv2_with_bn(path: Path):
    import torch
    import torchvision
    torch.manual_seed(0)
    m = torchvision.models.mobilenet_v2(weights=None).eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.5)
            mod.running_var.uniform_(0.2, 2.0)
            mod.weight.data.normal_(1, 0.3)
            mod.bias.data.normal_(0, 0.3)
    torch.onnx.export(m, (torch.randn(1, 3, 224, 224),), str(path), dynamo=False, opset_version=17,
                      training=torch.onnx.TrainingMode.PRESERVE, do_constant_folding=False,
                      input_names=["image"], output_names=["logits"])


def main(argv=None):
    import onnx
    import onnxruntime as ort
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    tmp = Path(tempfile.mkdtemp())
    src = args.onnx or tmp / "mnv2_bn.onnx"
    if not args.onnx:
        export_mnv2_with_bn(src)
    orig = onnx.load(str(src))
    g, results = run_passes(from_onnx(orig), dump_dir=tmp / "ir")
    new = to_onnx(g)
    rng = np.random.default_rng(0)
    xs = [rng.normal(size=(1, 3, 224, 224)).astype(np.float32) for _ in range(8)]
    name = orig.graph.input[0].name
    chk = numeric_check(orig, new, [{name: x} for x in xs[:3]], atol=1e-3, rtol=1e-3)

    def sess(m, level):
        so = ort.SessionOptions()
        so.graph_optimization_level = level
        so.intra_op_num_threads = args.threads
        s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
        return lambda x: s.run(None, {name: x})

    L = ort.GraphOptimizationLevel
    lat = interleaved({"original_ort_off": (sess(orig, L.ORT_DISABLE_ALL), xs),
                       "ours_ort_off": (sess(new, L.ORT_DISABLE_ALL), xs),
                       "original_ort_all": (sess(orig, L.ORT_ENABLE_ALL), xs)},
                      BenchConfig(iters=args.iters, input_mode="pool"), rounds=args.rounds, keep_raw=False)
    res = {
        "passes": [{"name": r.name, "changed": r.changed, "stats": r.stats, "ms": r.seconds * 1000} for r in results],
        "ops_before": dict(Counter(n.op_type for n in orig.graph.node)),
        "ops_after": dict(Counter(n.op for n in g.nodes)),
        "intermediate_before": intermediate_bytes(from_onnx(orig)), "intermediate_after": intermediate_bytes(g),
        "numeric_check": chk, "threads": args.threads,
        "latency_p50_ms": {k: v["p50_ms"] for k, v in lat["variants"].items()},
        "latency_p50_ci95_ms": {k: v["summary"]["p50_ci95_ms"] for k, v in lat["variants"].items()},
        "ir_dumps": str(tmp / "ir"),
    }
    print(json.dumps(res, indent=2, default=str))
    if args.out:
        from orchestration.atomic import atomic_write_json
        from orchestration.runs import hardware_info, runtime_versions
        atomic_write_json(args.out, {**res, "hardware": hardware_info(), "versions": runtime_versions()})
    return res


if __name__ == "__main__":
    main()
