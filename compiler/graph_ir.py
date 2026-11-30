"""A small SSA graph IR with ONNX import/export, used by the passes in compiler/passes/.

Deliberately minimal: a graph is an ordered list of nodes; every tensor has
exactly one producer (a graph input, a constant, or a node output); constants
are numpy arrays. That is enough to write and verify real transformations
(BN folding, constant folding, DCE, fusion) and to check them numerically
against ONNX Runtime, without depending on any framework's pass infrastructure.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    op: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict = field(default_factory=dict)
    name: str = ""
    domain: str = ""

    def __repr__(self):
        a = ", ".join(f"{k}={_short(v)}" for k, v in sorted(self.attrs.items()))
        d = f"{self.domain}." if self.domain else ""
        return f"{', '.join(self.outputs)} = {d}{self.op}({', '.join(self.inputs)}){'  {' + a + '}' if a else ''}"


def _short(v):
    if isinstance(v, np.ndarray):
        return f"array{list(v.shape)}"
    if isinstance(v, (list, tuple)) and len(v) > 6:
        return f"[{len(v)} items]"
    return repr(v)


@dataclass
class Graph:
    nodes: list[Node]
    inputs: list = field(default_factory=list)        # onnx ValueInfoProto (kept for round-trip)
    outputs: list = field(default_factory=list)       # onnx ValueInfoProto
    consts: dict[str, np.ndarray] = field(default_factory=dict)
    opsets: dict[str, int] = field(default_factory=lambda: {"": 17})
    name: str = "graph"
    _counter: int = 0

    # -- naming
    def fresh(self, base: str) -> str:
        used = self.all_tensor_names()
        while True:
            self._counter += 1
            n = f"{base}__cb{self._counter}"
            if n not in used:
                return n

    @property
    def input_names(self):
        return [v.name for v in self.inputs]

    @property
    def output_names(self):
        return [v.name for v in self.outputs]

    def all_tensor_names(self):
        s = set(self.consts) | set(self.input_names)
        for n in self.nodes:
            s.update(n.inputs)
            s.update(n.outputs)
        s.discard("")
        return s

    # -- structure queries
    def producers(self) -> dict[str, Node]:
        return {o: n for n in self.nodes for o in n.outputs if o}

    def consumers(self) -> dict[str, list[Node]]:
        c = defaultdict(list)
        for n in self.nodes:
            for i in n.inputs:
                if i:
                    c[i].append(n)
        return c

    def is_const(self, name: str) -> bool:
        return name in self.consts

    def rename_tensor(self, old: str, new: str):
        """Point every consumer (and graph output) of `old` at `new`."""
        for n in self.nodes:
            n.inputs = [new if i == old else i for i in n.inputs]
        for v in self.outputs:
            if v.name == old:
                v.name = new

    def toposort(self):
        prod = self.producers()
        avail = set(self.consts) | set(self.input_names) | {""}
        done, order = set(), []
        pending = list(self.nodes)
        while pending:
            progressed = False
            rest = []
            for n in pending:
                if all(i in avail for i in n.inputs):
                    order.append(n)
                    avail.update(n.outputs)
                    progressed = True
                else:
                    rest.append(n)
            if not progressed:
                missing = {i for n in rest for i in n.inputs if i not in avail and i not in prod}
                raise ValueError(f"graph has a cycle or undefined tensors: {sorted(missing)[:5]}")
            pending = rest
        del done
        self.nodes = order

    def copy(self) -> "Graph":
        return copy.deepcopy(self)

    def dump(self) -> str:
        lines = [f"graph {self.name}({', '.join(self.input_names)}) -> ({', '.join(self.output_names)})",
                 f"  consts: {len(self.consts)} ({sum(a.nbytes for a in self.consts.values()) / 1e6:.2f} MB)"]
        lines += [f"  {n!r}" for n in self.nodes]
        return "\n".join(lines)


# ----------------------------------------------------------------------------- ONNX bridge
def from_onnx(model) -> Graph:
    import onnx
    from onnx import helper, numpy_helper
    if isinstance(model, (str, bytes)) or hasattr(model, "__fspath__"):
        model = onnx.load(model)
    g = model.graph
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    nodes = []
    for n in g.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type == "Constant" and n.domain in ("", "ai.onnx") and "value" in attrs:
            consts[n.output[0]] = numpy_helper.to_array(attrs["value"])
            continue
        for k, v in list(attrs.items()):
            if isinstance(v, bytes):
                attrs[k] = v.decode()
            elif isinstance(v, list) and v and isinstance(v[0], bytes):
                attrs[k] = [x.decode() for x in v]
            elif hasattr(v, "dims") and hasattr(v, "data_type"):
                attrs[k] = numpy_helper.to_array(v)
        nodes.append(Node(n.op_type, list(n.input), list(n.output), attrs, n.name, n.domain))
    inputs = [copy.deepcopy(v) for v in g.input if v.name not in consts]
    outputs = [copy.deepcopy(v) for v in g.output]
    opsets = {o.domain: o.version for o in model.opset_import}
    return Graph(nodes, inputs, outputs, consts, opsets, g.name or "graph")


def to_onnx(graph: Graph, ir_version: int | None = None):
    import onnx
    from onnx import helper, numpy_helper
    used = {i for n in graph.nodes for i in n.inputs} | set(graph.output_names)
    inits = [numpy_helper.from_array(np.asarray(a), name) for name, a in graph.consts.items() if name in used]
    nodes = []
    for n in graph.nodes:
        attrs = {}
        for k, v in n.attrs.items():
            attrs[k] = numpy_helper.from_array(v) if isinstance(v, np.ndarray) else v
        nodes.append(helper.make_node(n.op, n.inputs, n.outputs, name=n.name or None, domain=n.domain or None, **attrs))
    g = helper.make_graph(nodes, graph.name, graph.inputs, graph.outputs, inits)
    opsets = dict(graph.opsets)
    for n in graph.nodes:
        if n.domain and n.domain not in opsets:
            opsets[n.domain] = 1
    m = helper.make_model(g, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets.items()])
    m.ir_version = ir_version or min(m.ir_version, 9)
    return m


def intermediate_bytes(graph: Graph) -> dict:
    """Bytes of every non-constant, non-input tensor (a proxy for activation memory traffic:
    each is written once and read by each consumer). Uses ONNX shape inference."""
    import onnx
    from onnx import shape_inference
    # ONNX shape inference has no schema for com.microsoft.FusedConv; its output shape is
    # exactly the Conv's, so infer on a copy where FusedConv is spelled as Conv.
    shadow = graph.copy()
    for n in shadow.nodes:
        if n.op == "FusedConv" and n.domain == "com.microsoft":
            n.op, n.domain = "Conv", ""
            n.attrs = {k: v for k, v in n.attrs.items() if k not in ("activation", "activation_params")}
    m = shape_inference.infer_shapes(to_onnx(shadow))
    sizes = {}
    elem = {1: 4, 10: 2, 11: 8, 6: 4, 7: 8, 2: 1, 3: 1, 9: 1}
    for vi in list(m.graph.value_info) + list(m.graph.output):
        t = vi.type.tensor_type
        dims = [d.dim_value for d in t.shape.dim]
        if dims and all(d > 0 for d in dims):
            sizes[vi.name] = int(np.prod(dims)) * elem.get(t.elem_type, 4)
    cons = graph.consumers()
    inter = [o for n in graph.nodes for o in n.outputs if o and o not in graph.output_names]
    written = sum(sizes.get(o, 0) for o in inter)
    read = sum(sizes.get(o, 0) * len(cons.get(o, [])) for o in inter)
    return {"intermediate_tensors": len(inter), "bytes_written": written, "bytes_read": read,
            "unknown_size": sum(1 for o in inter if o not in sizes)}
