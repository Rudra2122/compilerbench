"""Structural verifier run before and after every pass."""
from __future__ import annotations

from compiler.graph_ir import Graph


class VerificationError(AssertionError):
    pass


def verify(g: Graph, check_onnx=True) -> None:
    errors = []
    defined = set(g.consts) | set(g.input_names) | {""}
    seen_outputs = set()
    for n in g.nodes:
        for i in n.inputs:
            if i not in defined:
                errors.append(f"{n.op} {n.name!r}: input {i!r} used before definition")
        for o in n.outputs:
            if not o:
                continue
            if o in seen_outputs or o in g.consts or o in g.input_names:
                errors.append(f"{n.op} {n.name!r}: tensor {o!r} defined twice (SSA violation)")
            seen_outputs.add(o)
            defined.add(o)
    for o in g.output_names:
        if o not in defined:
            errors.append(f"graph output {o!r} is never produced")
    names = [n.name for n in g.nodes if n.name]
    if len(names) != len(set(names)):
        errors.append("duplicate node names")
    if errors:
        raise VerificationError("; ".join(errors[:10]))
    if check_onnx:
        import onnx
        from compiler.graph_ir import to_onnx
        try:
            onnx.checker.check_model(to_onnx(g), full_check=False)
        except onnx.checker.ValidationError as e:
            raise VerificationError(f"onnx checker: {e}") from e
