"""Layer-by-layer comparison between execution levels of the same model.

Execution boundaries (roadmap §3), and what is observable at each:

  PyTorch FP32            every module output (forward hooks)          activation_capture.capture_torch
  PT2E prepared/converted every FX node output (Interpreter)           activation_capture.capture_fx
  ORT QDQ (simulated)     every tensor, ORT optimizer disabled         capture_onnx(opt="disable")
  ORT fused integer       graph outputs only (fused QLinearConv)       final logits
  ExecuTorch / XNNPACK    delegate is opaque: outputs only; internals  validation/xnnpack_probe.py
                          are probed by lowering single ops/subgraphs

Caveat that matters for interpretation: exposing an intermediate tensor as a
graph output prevents ORT from fusing the node that produces it, so a captured
QDQ model executes *simulated* quantization (fp32 conv on dequantized values),
not the fused integer kernels. That is the quantized reference. The gap between
it and the fused integer execution is measured separately on the final output
by `simulated_vs_fused`, and is the ORT analogue of the XNNPACK 92% question.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from quantization.reference.int8 import compare


def _expose_all(model, names=None):
    import onnx
    from onnx import shape_inference
    m = shape_inference.infer_shapes(model)
    types = {vi.name: vi for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input)}
    existing = {o.name for o in m.graph.output}
    want = []
    for n in m.graph.node:
        for o in n.output:
            if o and (names is None or o in names):
                want.append(o)
    for o in want:
        if o in existing:
            continue
        if o in types:
            m.graph.output.append(types[o])
        else:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(o))
    return m, want


class Capturer:
    """Build the exposed-outputs session once, then capture many inputs."""

    def __init__(self, path, names=None, opt="disable"):
        import onnx
        import onnxruntime as ort
        from backends.ort_session import LEVELS
        m, self.order = _expose_all(onnx.load(str(path)), names)
        so = ort.SessionOptions()
        so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, LEVELS[opt])
        self.sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
        self.outs = [o.name for o in self.sess.get_outputs()]

    def __call__(self, feed: dict) -> "OrderedDict[str, np.ndarray]":
        got = dict(zip(self.outs, self.sess.run(self.outs, feed)))
        return OrderedDict((n, got[n]) for n in self.order if n in got)


def capture_onnx(path, feed: dict, names=None, opt="disable") -> "OrderedDict[str, np.ndarray]":
    """Run an ONNX model with every node output exposed. Returns tensors in topological order."""
    return Capturer(path, names, opt)(feed)


def _quant_meta(model):
    """tensor name -> (dtype) for QuantizeLinear outputs, so saturation can be computed."""
    out = {}
    inits = {i.name: i for i in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == "QuantizeLinear" and len(n.input) >= 3 and n.input[2] in inits:
            from onnx import numpy_helper
            out[n.output[0]] = numpy_helper.to_array(inits[n.input[2]]).dtype
    return out


def compare_onnx_models(fp32_path, quant_path, feed: dict) -> list[dict]:
    """Per-tensor error of the QDQ model vs the fp32 model, for every tensor name they share.

    In ORT QDQ models the float tensor that feeds QuantizeLinear keeps its original
    name, and `<name>_DequantizeLinear_Output` (when present) is what consumers see,
    so both are compared. Rows are in fp32 topological order.
    """
    import onnx
    from quantization.reference.int8 import saturation_fraction
    f = capture_onnx(fp32_path, feed)
    q = capture_onnx(quant_path, feed)
    qmeta = _quant_meta(onnx.load(str(quant_path)))
    q_by_input = {}
    qm = onnx.load(str(quant_path))
    for n in qm.graph.node:
        if n.op_type == "QuantizeLinear":
            q_by_input[n.input[0]] = n.output[0]
    rows = []
    for i, (name, ref) in enumerate(f.items()):
        cand_name = f"{name}_DequantizeLinear_Output" if f"{name}_DequantizeLinear_Output" in q else name
        if cand_name not in q:
            continue
        cand = q[cand_name]
        if np.shape(cand) != np.shape(ref) or not np.issubdtype(np.asarray(ref).dtype, np.floating):
            continue
        row = {"index": i, "tensor": name, "compared_as": cand_name, "shape": list(np.shape(ref)),
               **compare(cand, ref)}
        qn = q_by_input.get(name)
        if qn and qn in q:
            row["saturation"] = saturation_fraction(q[qn], qmeta.get(qn, np.uint8))
        rows.append(row)
    return rows


def first_divergence(rows: list[dict], cosine_floor=0.99, growth=3.0) -> dict | None:
    """First tensor whose cosine similarity drops below `cosine_floor`, or whose relative
    error jumps by more than `growth`x over the previous compared tensor."""
    prev = None
    for r in rows:
        cos = r.get("cosine")
        if cos is not None and cos < cosine_floor:
            return {**r, "reason": f"cosine {cos:.4f} < {cosine_floor}"}
        if prev is not None and prev["rel_l2"] > 0 and r["rel_l2"] / prev["rel_l2"] > growth:
            return {**r, "reason": f"rel_l2 grew {r['rel_l2'] / prev['rel_l2']:.1f}x vs {prev['tensor']}"}
        prev = r
    return None


def simulated_vs_fused(quant_path, inputs: list[np.ndarray], input_name: str) -> dict:
    """Same QDQ model, ORT optimizer disabled (simulated quantization) vs ALL (fused integer kernels)."""
    from backends.ort_session import SessionConfig, make_session
    sim = make_session(quant_path, SessionConfig(opt_level="disable", intra_op_threads=1))
    fused = make_session(quant_path, SessionConfig(opt_level="all", intra_op_threads=1))
    a = np.concatenate([sim.run(None, {input_name: x})[0] for x in inputs])
    b = np.concatenate([fused.run(None, {input_name: x})[0] for x in inputs])
    return {"n": len(inputs), **compare(b, a), "top1_agreement_pct": float((a.argmax(1) == b.argmax(1)).mean() * 100),
            "logits_simulated": a, "logits_fused": b}
