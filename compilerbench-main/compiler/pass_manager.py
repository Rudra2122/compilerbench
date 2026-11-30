"""Runs passes in order, verifying the graph after each and recording what changed.

    python -m compiler.pass_manager in.onnx out.onnx [--passes conv_bn_fold constant_fold dce fuse_conv_act]
                                    [--dump-dir ir/] [--check]

`--check` runs the original and transformed models in ONNX Runtime with ALL of
ORT's own graph optimizations disabled (so ORT cannot do the same rewrite behind
our back) and fails if outputs differ beyond tolerance.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from compiler.graph_ir import Graph, from_onnx, intermediate_bytes, to_onnx
from compiler.verifier import verify


@dataclass
class PassResult:
    name: str
    changed: int
    stats: dict = field(default_factory=dict)
    seconds: float = 0.0


def registry() -> dict[str, Callable[[Graph], tuple[Graph, dict]]]:
    from compiler.passes import (conv_bn_fold, constant_fold, cross_layer_equalization, dead_code_elimination,
                                 operator_fusion)
    return {"conv_bn_fold": conv_bn_fold.run, "constant_fold": constant_fold.run,
            "cross_layer_equalization": cross_layer_equalization.run,
            "dce": dead_code_elimination.run, "fuse_conv_act": operator_fusion.run,
            "identity_elim": dead_code_elimination.eliminate_identity}


DEFAULT = ["constant_fold", "identity_elim", "conv_bn_fold", "fuse_conv_act", "dce"]


def run_passes(g: Graph, passes=DEFAULT, dump_dir: Path | None = None, check_onnx=True):
    reg = registry()
    verify(g, check_onnx)
    results = []
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)
        (dump_dir / "00_input.ir").write_text(g.dump())
    for i, name in enumerate(passes, 1):
        t0 = time.perf_counter()
        g, stats = reg[name](g)
        g.toposort()
        verify(g, check_onnx)
        r = PassResult(name, int(stats.get("changed", 0)), stats, time.perf_counter() - t0)
        results.append(r)
        if dump_dir:
            (dump_dir / f"{i:02d}_{name}.ir").write_text(g.dump())
    return g, results


def numeric_check(orig_model, new_model, feeds: list[dict], atol=1e-4, rtol=1e-4) -> dict:
    import onnxruntime as ort

    def sess(m):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])

    a, b = sess(orig_model), sess(new_model)
    worst = 0.0
    for f in feeds:
        for x, y in zip(a.run(None, f), b.run(None, f)):
            if x.shape != y.shape:
                return {"ok": False, "reason": f"shape {x.shape} vs {y.shape}"}
            if not np.isfinite(y).all():
                return {"ok": False, "reason": "non-finite output"}
            d = np.abs(x.astype(np.float64) - y)
            worst = max(worst, float((d / (atol + rtol * np.abs(x))).max()))
            if not np.allclose(x, y, atol=atol, rtol=rtol):
                return {"ok": False, "max_abs": float(d.max()), "reason": "outputs differ"}
    return {"ok": True, "worst_tolerance_ratio": worst, "n_feeds": len(feeds)}


def main(argv=None):
    import onnx
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--passes", nargs="*", default=DEFAULT)
    ap.add_argument("--dump-dir", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    orig = onnx.load(args.inp)
    g, results = run_passes(from_onnx(orig), args.passes, args.dump_dir)
    new = to_onnx(g)
    onnx.save(new, args.out)
    for r in results:
        print(f"[{r.name}] changed {r.changed} in {r.seconds * 1000:.1f} ms  {r.stats}")
    print(f"[ir] before {intermediate_bytes(from_onnx(orig))}\n[ir] after  {intermediate_bytes(g)}")
    if args.check:
        rng = np.random.default_rng(0)
        feeds = []
        for vi in orig.graph.input:
            if vi.name in {i.name for i in orig.graph.initializer}:
                continue
            shape = [d.dim_value or 1 for d in vi.type.tensor_type.shape.dim]
            feeds.append({vi.name: rng.normal(size=shape).astype(np.float32)})
        print("[check]", numeric_check(orig, new, [{k: v for f in feeds for k, v in f.items()}]))


if __name__ == "__main__":
    main()
