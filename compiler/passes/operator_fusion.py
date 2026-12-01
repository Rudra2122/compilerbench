"""Conv + activation fusion into com.microsoft.FusedConv.

Patterns: Conv -> Relu, Conv -> Clip(min, max) with constant bounds (MobileNetV2's
ReLU6), Conv -> Sigmoid / Tanh / LeakyRelu.

Legality: the Conv output must have exactly one consumer (the activation) and must
not be a graph output; Clip bounds must be constants (or absent).

What this does and does not prove: it removes the intermediate tensor between
conv and activation *from the graph*. Whether the runtime then executes one kernel
that applies the activation in the conv's epilogue (rather than a second pass
over memory) is a runtime property. ORT's CPU FusedConv applies the activation
inside its conv implementation; benchmarks/compiler_pass_bench.py measures the
effect with ORT's own optimizer disabled, and the ORT profiler trace shows one
FusedConv node per fused pair. Neither is a claim about the machine code.
"""
from __future__ import annotations

import numpy as np

from compiler.graph_ir import Graph, Node

ACT = {"Relu": "Relu", "Clip": "Clip", "Sigmoid": "Sigmoid", "Tanh": "Tanh", "LeakyRelu": "LeakyRelu"}


def run(g: Graph) -> tuple[Graph, dict]:
    g = g.copy()
    prod, cons = g.producers(), g.consumers()
    outs = set(g.output_names)
    stats = {"changed": 0, "skipped": {}, "by_activation": {}}
    remove = set()
    for act in list(g.nodes):
        if act.op not in ACT or act.domain not in ("", "ai.onnx"):
            continue
        conv = prod.get(act.inputs[0])
        if conv is None or conv.op != "Conv" or conv.domain not in ("", "ai.onnx"):
            continue
        y = conv.outputs[0]
        if len(cons.get(y, [])) != 1 or y in outs:
            stats["skipped"]["conv_output_shared"] = stats["skipped"].get("conv_output_shared", 0) + 1
            continue
        params = []
        if act.op == "Clip":
            lo = act.inputs[1] if len(act.inputs) > 1 and act.inputs[1] else None
            hi = act.inputs[2] if len(act.inputs) > 2 and act.inputs[2] else None
            if (lo and not g.is_const(lo)) or (hi and not g.is_const(hi)):
                stats["skipped"]["clip_bounds_dynamic"] = stats["skipped"].get("clip_bounds_dynamic", 0) + 1
                continue
            lo_v = float(np.asarray(g.consts[lo]).reshape(())) if lo else float(act.attrs.get("min", -3.4e38))
            hi_v = float(np.asarray(g.consts[hi]).reshape(())) if hi else float(act.attrs.get("max", 3.4e38))
            params = [lo_v, hi_v]
        elif act.op == "LeakyRelu":
            params = [float(act.attrs.get("alpha", 0.01))]
        fused = Node("FusedConv", list(conv.inputs), [act.outputs[0]],
                     {**conv.attrs, "activation": ACT[act.op], **({"activation_params": params} if params else {})},
                     name=(conv.name or "conv") + "_fused_" + act.op.lower(), domain="com.microsoft")
        idx = g.nodes.index(conv)
        g.nodes[idx] = fused
        remove.add(id(act))
        stats["changed"] += 1
        stats["by_activation"][act.op] = stats["by_activation"].get(act.op, 0) + 1
    g.nodes = [n for n in g.nodes if id(n) not in remove]
    if stats["changed"]:
        g.opsets.setdefault("com.microsoft", 1)
    return g, stats
