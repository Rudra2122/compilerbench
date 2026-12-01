"""Fold inference-mode BatchNormalization into the preceding Conv.

    alpha_c = gamma_c / sqrt(var_c + eps)
    W'_c    = alpha_c * W_c                 (every weight of output channel c, any group layout)
    b'_c    = alpha_c * (b_c - mu_c) + beta_c   (b_c = 0 if the conv has no bias)

Legality (every condition is checked; a pattern that fails one is left alone and
the reason is counted in the stats):
  * BN input is produced by a Conv whose output has exactly one consumer (the BN)
    and is not a graph output (otherwise the pre-BN value is observable).
  * BN is in inference mode: training_mode absent or 0, and exactly one output
    (the optional running-stat outputs only exist in training mode).
  * Conv weight, Conv bias (if any) and all four BN parameters are constants.
  * BN parameters are per-channel vectors whose length equals the Conv's output channels.
  * var + eps > 0 and every derived value is finite.
  * Data types are floating point.
Arithmetic is done in float64 and cast back to the weight dtype once.
"""
from __future__ import annotations

import numpy as np

from compiler.graph_ir import Graph


def run(g: Graph) -> tuple[Graph, dict]:
    g = g.copy()
    prod, cons = g.producers(), g.consumers()
    outputs = set(g.output_names)
    stats = {"changed": 0, "skipped": {}}

    def skip(why):
        stats["skipped"][why] = stats["skipped"].get(why, 0) + 1

    remove = set()
    for bn in list(g.nodes):
        if bn.op != "BatchNormalization" or bn.domain not in ("", "ai.onnx"):
            continue
        conv = prod.get(bn.inputs[0])
        if conv is None or conv.op != "Conv" or conv.domain not in ("", "ai.onnx"):
            skip("producer_not_conv")
            continue
        y = conv.outputs[0]
        if len(cons.get(y, [])) != 1 or y in outputs:
            skip("conv_output_shared_or_observable")
            continue
        if bn.attrs.get("training_mode", 0) != 0 or len([o for o in bn.outputs if o]) != 1:
            skip("training_mode")
            continue
        names = bn.inputs[1:5]
        if len(names) != 4 or not all(g.is_const(n) for n in names):
            skip("bn_params_not_constant")
            continue
        if not g.is_const(conv.inputs[1]) or (len(conv.inputs) > 2 and conv.inputs[2] and not g.is_const(conv.inputs[2])):
            skip("conv_params_not_constant")
            continue
        W = g.consts[conv.inputs[1]]
        if W.dtype.kind != "f":
            skip("non_float")
            continue
        gamma, beta, mu, var = (g.consts[n].astype(np.float64) for n in names)
        cout = W.shape[0]
        if any(p.shape != (cout,) for p in (gamma, beta, mu, var)):
            skip("param_shape_mismatch")
            continue
        eps = float(bn.attrs.get("epsilon", 1e-5))
        denom = var + eps
        if np.any(denom <= 0):
            skip("non_positive_variance")
            continue
        alpha = gamma / np.sqrt(denom)
        has_bias = len(conv.inputs) > 2 and bool(conv.inputs[2])
        b = g.consts[conv.inputs[2]].astype(np.float64) if has_bias else np.zeros(cout)
        W2 = W.astype(np.float64) * alpha.reshape(-1, *([1] * (W.ndim - 1)))
        b2 = alpha * (b - mu) + beta
        if not (np.isfinite(W2).all() and np.isfinite(b2).all()):
            skip("non_finite_result")
            continue
        # fresh names: the original weight may be shared with another conv
        wn, bname = g.fresh(conv.inputs[1] + "_bnfold"), g.fresh((conv.name or "conv") + "_bias_bnfold")
        g.consts[wn] = W2.astype(W.dtype)
        g.consts[bname] = b2.astype(W.dtype)
        conv.inputs = [conv.inputs[0], wn, bname]
        conv.outputs = [bn.outputs[0]]          # conv now produces what BN produced
        remove.add(id(bn))
        stats["changed"] += 1
    g.nodes = [n for n in g.nodes if id(n) not in remove]
    used = {i for n in g.nodes for i in n.inputs}
    for k in [k for k in g.consts if k not in used and k not in g.output_names]:
        del g.consts[k]
    return g, stats
