"""Dead-code elimination and Identity removal.

DCE keeps exactly the nodes on some path to a graph output. ONNX ops are pure
(no side effects in the default domain), so an unreachable node cannot be
observed; nodes in non-default domains are kept conservatively because their
side effects are unknown. Unused constants are dropped.

Identity elimination rewires consumers of `y = Identity(x)` to read `x`. If `y` is
a graph output and `x` is also a graph output or a graph input, the Identity is
kept: removing it would merge two interface names.
"""
from __future__ import annotations

from compiler.graph_ir import Graph


def run(g: Graph) -> tuple[Graph, dict]:
    g = g.copy()
    prod = g.producers()
    live, stack = set(), list(g.output_names)
    keep_ids = set()
    for n in g.nodes:
        if n.domain not in ("", "ai.onnx", "com.microsoft"):
            keep_ids.add(id(n))
            stack += n.inputs
    while stack:
        t = stack.pop()
        if not t or t in live:
            continue
        live.add(t)
        p = prod.get(t)
        if p is not None and id(p) not in keep_ids:
            keep_ids.add(id(p))
            stack += p.inputs
        elif p is not None:
            stack += p.inputs
    before = len(g.nodes)
    g.nodes = [n for n in g.nodes if id(n) in keep_ids]
    used = {i for n in g.nodes for i in n.inputs} | set(g.output_names)
    dropped_consts = [k for k in g.consts if k not in used]
    for k in dropped_consts:
        del g.consts[k]
    return g, {"changed": before - len(g.nodes), "consts_removed": len(dropped_consts)}


def eliminate_identity(g: Graph) -> tuple[Graph, dict]:
    g = g.copy()
    outputs, inputs = set(g.output_names), set(g.input_names)
    removed = 0
    for n in list(g.nodes):
        if n.op != "Identity" or n.domain not in ("", "ai.onnx"):
            continue
        x, y = n.inputs[0], n.outputs[0]
        if y in outputs and (x in outputs or x in inputs or x in g.consts):
            continue
        g.nodes.remove(n)
        if y in outputs:
            # keep the output name: make the producer of x write y instead
            prod = g.producers().get(x)
            if prod is None:
                g.nodes.append(n)
                continue
            if any(x in c.inputs for c in g.nodes):
                g.rename_tensor(x, y)
            prod.outputs = [y if o == x else o for o in prod.outputs]
        else:
            g.rename_tensor(y, x)
        removed += 1
    return g, {"changed": removed}
