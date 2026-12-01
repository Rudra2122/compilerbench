"""Cross-layer equalization (Nagel et al., "Data-Free Quantization", ICCV 2019).

For a pair  y = conv2(act(conv1(x)))  where channel i of conv1's output feeds only
input channel i of conv2, scaling conv1's output channel i by 1/s_i and conv2's
input channel i by s_i leaves the function unchanged if act is positively
homogeneous. Choosing

    s_i = sqrt(r1_i / r2_i)      r1_i = max|W1[i, ...]|,  r2_i = max|W2[:, i, ...]|  (or W2[i] for depthwise)

makes both ranges equal to sqrt(r1_i * r2_i), which is what lets a single
per-tensor scale represent every channel reasonably. Pairs are equalized
repeatedly until the scales converge, because a depthwise conv is the second
layer of one pair and the first layer of the next.

MobileNetV2 uses ReLU6, which is NOT positively homogeneous: clip(x/s, 0, 6) !=
clip(x, 0, 6)/s. The paper replaces ReLU6 by ReLU, which changes the model. Here
the function is kept exactly: the scaled activation is clip(x', 0, 6/s_i), written
as Relu followed by Min with a per-channel constant (6/s_i). The cost of that is
measured, not assumed: ORT may run Min in float between DQ/Q nodes.

Legality: conv1 output has a single consumer (the activation), the activation has
a single consumer (conv2), neither tensor is a graph output, all weights are
constants, the activation is Relu or Clip with lower bound 0 and a constant upper
bound, and conv2 is a regular conv (group 1) or depthwise (group == channels).
"""
from __future__ import annotations

import numpy as np

from compiler.graph_ir import Graph, Node


def _const_scalar(g, name):
    if not name:
        return None
    if not g.is_const(name):
        return False
    return float(np.asarray(g.consts[name]).reshape(()))


def find_pairs(g: Graph):
    prod, cons = g.producers(), g.consumers()
    outs = set(g.output_names)
    pairs, skipped = [], {}

    def skip(k):
        skipped[k] = skipped.get(k, 0) + 1

    for c1 in g.nodes:
        if c1.op != "Conv" or c1.domain not in ("", "ai.onnx"):
            continue
        y1 = c1.outputs[0]
        if y1 in outs or len(cons.get(y1, [])) != 1:
            continue
        act = cons[y1][0]
        if act.op == "Relu":
            hi = None
        elif act.op == "Clip":
            lo = _const_scalar(g, act.inputs[1] if len(act.inputs) > 1 else "")
            hi = _const_scalar(g, act.inputs[2] if len(act.inputs) > 2 else "")
            if lo is False or hi is False or lo not in (0.0,):
                skip("clip_not_relu_like")
                continue
        else:
            continue
        a_out = act.outputs[0]
        if a_out in outs or len(cons.get(a_out, [])) != 1:
            skip("activation_shared")
            continue
        c2 = cons[a_out][0]
        if c2.op != "Conv" or c2.inputs[0] != a_out:
            continue
        if not (g.is_const(c1.inputs[1]) and g.is_const(c2.inputs[1])):
            skip("weights_not_constant")
            continue
        W1, W2 = g.consts[c1.inputs[1]], g.consts[c2.inputs[1]]
        C = W1.shape[0]
        grp2 = int(c2.attrs.get("group", 1))
        if grp2 == 1 and W2.shape[1] == C:
            kind = "dense"
        elif grp2 == C and W2.shape[0] == C and W2.shape[1] == 1:
            kind = "depthwise"
        else:
            skip("conv2_grouping_unsupported")
            continue
        pairs.append({"c1": c1, "act": act, "c2": c2, "hi": hi, "kind": kind, "C": C})
    return pairs, skipped


def run(g: Graph, max_iters: int = 20, tol: float = 1e-4, eps: float = 1e-12, relu6: str = "exact") -> tuple[Graph, dict]:
    """relu6="exact": keep the function (Relu + per-channel Min). relu6="relu": the paper's choice,
    replace equalized ReLU6 by ReLU, which CHANGES the model; measure its fp32 accuracy separately."""
    if relu6 not in ("exact", "relu"):
        raise ValueError(relu6)
    g = g.copy()
    pairs, skipped = find_pairs(g)
    if not pairs:
        return g, {"changed": 0, "skipped": skipped}
    # private copies of weights/biases so shared initializers are never modified in place
    for p in pairs:
        for conv in (p["c1"], p["c2"]):
            for k in (1, 2):
                if len(conv.inputs) > k and conv.inputs[k] and not conv.inputs[k].endswith("__cle"):
                    new = g.fresh(conv.inputs[k] + "__cle")
                    g.consts[new] = g.consts[conv.inputs[k]].astype(np.float64).copy()
                    conv.inputs[k] = new
    total = [np.ones(p["C"]) for p in pairs]
    it = 0
    for it in range(1, max_iters + 1):
        worst = 0.0
        for p, S in zip(pairs, total):
            W1, W2 = g.consts[p["c1"].inputs[1]], g.consts[p["c2"].inputs[1]]
            r1 = np.abs(W1.reshape(p["C"], -1)).max(1)
            r2 = (np.abs(W2).max(axis=(0, 2, 3)) if p["kind"] == "dense" else np.abs(W2.reshape(p["C"], -1)).max(1))
            ok = (r1 > eps) & (r2 > eps)
            s = np.ones(p["C"])
            s[ok] = np.sqrt(r1[ok] / r2[ok])
            W1 /= s.reshape(-1, 1, 1, 1)
            if len(p["c1"].inputs) > 2 and p["c1"].inputs[2]:
                g.consts[p["c1"].inputs[2]] /= s
            if p["kind"] == "dense":
                W2 *= s.reshape(1, -1, 1, 1)
            else:
                W2 *= s.reshape(-1, 1, 1, 1)
            S *= s
            worst = max(worst, float(np.abs(np.log(s)).max()))
        if worst < tol:
            break
    # cast back, rewrite activations whose bound must follow the scale
    for name in list(g.consts):
        if "__cle" in name and g.consts[name].dtype == np.float64:
            g.consts[name] = g.consts[name].astype(np.float32)
    rewritten = 0
    for p, S in zip(pairs, total):
        if p["hi"] is None:
            continue                        # plain ReLU is positively homogeneous: nothing to change
        act = p["act"]
        if relu6 == "relu":
            act.op, act.inputs, act.attrs = "Relu", [act.inputs[0]], {}
            rewritten += 1
            continue
        mid = g.fresh(act.outputs[0] + "__relu")
        bound = g.fresh(act.outputs[0] + "__cle_bound")
        g.consts[bound] = (p["hi"] / S).astype(np.float32).reshape(1, -1, 1, 1)
        relu = Node("Relu", [act.inputs[0]], [mid], {}, (act.name or "act") + "_cle_relu")
        mn = Node("Min", [mid, bound], [act.outputs[0]], {}, (act.name or "act") + "_cle_min")
        idx = g.nodes.index(act)
        g.nodes[idx:idx + 1] = [relu, mn]
        rewritten += 1
    used = {i for n in g.nodes for i in n.inputs} | set(g.output_names)
    for k in [k for k in g.consts if k not in used]:
        del g.consts[k]                     # pre-equalization copies are dead now
    ratio = []
    for p in pairs:
        W1, W2 = g.consts[p["c1"].inputs[1]], g.consts[p["c2"].inputs[1]]
        r1 = np.abs(W1.reshape(p["C"], -1)).max(1)
        ratio.append(float(r1.max() / max(r1[r1 > 0].min(), eps)))
    return g, {"changed": len(pairs), "iterations": it, "activations_rewritten": rewritten, "relu6_mode": relu6,
               "pairs_dense": sum(p["kind"] == "dense" for p in pairs),
               "pairs_depthwise": sum(p["kind"] == "depthwise" for p in pairs),
               "median_c1_range_ratio_after": float(np.median(ratio)), "skipped": skipped}
