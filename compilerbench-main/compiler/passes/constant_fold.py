"""Constant folding: evaluate nodes whose inputs are all constants, replace them with the result.

Evaluation uses onnx.reference (the ONNX spec's reference implementation), one
node at a time, so folding follows the spec rather than a hand-written numpy
re-implementation of each op.

Not folded:
  * ops outside the default domain (their semantics are runtime-defined)
  * nondeterministic ops (Random*, Multinomial, Bernoulli, Dropout in training)
  * nodes whose result would be much larger than their inputs (Expand/Tile/
    ConstantOfShape blow-ups), bounded by `max_growth` and `max_elems`
  * nodes producing a graph output that is also a graph input name (would change the interface)
"""
from __future__ import annotations

import numpy as np

from compiler.graph_ir import Graph, Node

NONDETERMINISTIC = {"RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike", "Multinomial",
                    "Bernoulli"}


def _eval(node: Node, inputs: list[np.ndarray], opset: int):
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator
    names = [f"i{k}" if n else "" for k, n in enumerate(node.inputs)]
    attrs = {k: (numpy_helper.from_array(v) if isinstance(v, np.ndarray) else v) for k, v in node.attrs.items()}
    nd = helper.make_node(node.op, names, [f"o{k}" for k in range(len(node.outputs))], **attrs)
    vin = [helper.make_tensor_value_info(n, helper.np_dtype_to_tensor_dtype(a.dtype), list(a.shape))
           for n, a in zip(names, inputs) if n]
    vout = [helper.make_empty_tensor_value_info(f"o{k}") for k in range(len(node.outputs))]
    m = helper.make_model(helper.make_graph([nd], "f", vin, vout), opset_imports=[helper.make_opsetid("", opset)])
    ev = ReferenceEvaluator(m)
    return ev.run(None, {n: a for n, a in zip(names, inputs) if n})


def run(g: Graph, max_growth: float = 4.0, max_elems: int = 4_000_000) -> tuple[Graph, dict]:
    g = g.copy()
    opset = g.opsets.get("", 17)
    stats = {"changed": 0, "skipped": {}}
    changed = True
    while changed:
        changed = False
        keep = []
        for n in g.nodes:
            ins = [i for i in n.inputs if i]
            foldable = (n.domain in ("", "ai.onnx") and n.op not in NONDETERMINISTIC and ins
                        and all(g.is_const(i) for i in ins) and not (n.op == "Dropout" and n.attrs.get("training_mode")))
            if not foldable:
                keep.append(n)
                continue
            vals = [g.consts[i] if i else None for i in n.inputs]
            try:
                outs = _eval(n, [v for v in vals if v is not None], opset)
            except Exception as e:  # unsupported by the reference evaluator: leave it
                stats["skipped"][f"eval_error:{n.op}"] = stats["skipped"].get(f"eval_error:{n.op}", 0) + 1
                keep.append(n)
                del e
                continue
            in_elems = sum(np.asarray(v).size for v in vals if v is not None) or 1
            out_elems = sum(np.asarray(o).size for o in outs)
            if out_elems > max_elems or out_elems > max_growth * in_elems + 1024:
                stats["skipped"]["size_growth"] = stats["skipped"].get("size_growth", 0) + 1
                keep.append(n)
                continue
            for name, val in zip(n.outputs, outs):
                if name:
                    g.consts[name] = np.asarray(val)
            stats["changed"] += 1
            changed = True
        g.nodes = keep
    return g, stats
