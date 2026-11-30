"""Capture intermediate activations from PyTorch eager modules and FX/PT2E graph modules."""
from __future__ import annotations

from collections import OrderedDict

import numpy as np


def capture_torch(model, x, leaf_only=True) -> "OrderedDict[str, np.ndarray]":
    """Forward hooks on every (leaf) module; returns outputs in execution order."""
    import torch
    out = OrderedDict()
    hooks = []
    for name, mod in model.named_modules():
        if leaf_only and any(True for _ in mod.children()):
            continue
        if not name:
            continue

        def hook(m, i, o, name=name):
            if isinstance(o, torch.Tensor):
                out[name] = o.detach().cpu().numpy().copy()
        hooks.append(mod.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(torch.as_tensor(x))
    finally:
        for h in hooks:
            h.remove()
    return out


def capture_fx(gm, x) -> "OrderedDict[str, np.ndarray]":
    """Every node output of an FX GraphModule (e.g. a PT2E prepared/converted model)."""
    import torch
    from torch.fx import Interpreter

    out = OrderedDict()

    class Rec(Interpreter):
        def run_node(self, n):
            r = super().run_node(n)
            if isinstance(r, torch.Tensor) and n.op != "placeholder":
                out[n.name] = r.detach().cpu().numpy().copy()
            return r

    with torch.no_grad():
        Rec(gm).run(torch.as_tensor(x))
    return out


def fx_qparams(gm) -> list[dict]:
    """Quantize/dequantize nodes in a PT2E-converted graph with their parameters, in graph order.

    Used to drive the integer reference with the *exact* qparams the converter chose
    instead of re-deriving (guessing) them."""
    rows = []
    attrs = dict(gm.named_buffers()) | dict(gm.named_parameters())

    def val(a):
        import torch
        if hasattr(a, "op") and a.op == "get_attr":
            obj = gm
            for p in a.target.split("."):
                obj = getattr(obj, p)
            return obj.detach().cpu().numpy() if isinstance(obj, torch.Tensor) else obj
        if isinstance(a, torch.Tensor):
            return a.detach().cpu().numpy()
        return a

    for n in gm.graph.nodes:
        t = str(n.target)
        if "quantize_per_tensor" in t or "quantize_per_channel" in t:
            args = [val(a) for a in n.args]
            rows.append({"node": n.name, "target": t, "kind": "dequantize" if "dequantize" in t else "quantize",
                         "per_channel": "per_channel" in t, "args": args,
                         "input": n.args[0].name if hasattr(n.args[0], "name") else None,
                         "users": [u.name for u in n.users]})
    del attrs
    return rows
