"""AdaRound (Nagel et al., ICML 2020): learn whether each weight rounds up or down.

Round-to-nearest minimizes each weight's own error, not the layer's output error.
AdaRound keeps the per-channel symmetric int8 grid fixed (s_c = max|W_c| / 127) and
learns, per weight, h in [0, 1] in

    W_q = s * clamp(floor(W / s) + h(V), -127, 127)

minimizing  || conv(x, W_q) - conv(x, W) ||^2  +  lambda * sum(1 - |2h - 1|^beta)
on calibration inputs (squared error summed over output channels), with beta annealed from 20 to 2 so h is pushed to exactly 0 or 1.
h(V) is the rectified sigmoid clamp(sigmoid(V) * 1.2 - 0.1, 0, 1).

Implementation choices (stated, not hidden):
  * Weights only. Activation quantization is left to the same ORT static per-channel
    PTQ pipeline as stage 3, so the comparison with plain PTQ isolates weight rounding.
  * Layer-wise reconstruction, one conv/linear at a time, in network order.
    Inputs: "fp32" (from the float model) or "quant" (from the model whose earlier
    layers already have rounded weights, the paper's asymmetric variant).
  * The weight with |W/s| == 127 in each channel is frozen, so the per-channel max,
    and therefore the scale ORT will recompute, cannot change. `verify_onnx_weights`
    checks after ORT quantization that every int8 weight equals the learned integer.
  * BatchNorm is folded first (same formula as compiler/passes/conv_bn_fold.py).

    python -m quantization.adaround --iters 1000 --n-images 64       # saves stage record quant_adaround
"""
from __future__ import annotations

import argparse
import copy
import os
import tempfile

import numpy as np

ZETA, GAMMA = 1.1, -0.1


def fold_bn_torch(model):
    """Fold every Conv2d directly followed by BatchNorm2d inside a Sequential; BN becomes Identity."""
    import torch
    from torch import nn
    model = copy.deepcopy(model).eval()

    def walk(mod):
        names = list(mod._modules)
        for i, n in enumerate(names):
            child = mod._modules[n]
            if isinstance(child, nn.Sequential) or len(child._modules):
                walk(child)
            if i + 1 < len(names) and isinstance(child, nn.Conv2d) and isinstance(mod._modules[names[i + 1]], nn.BatchNorm2d):
                bn = mod._modules[names[i + 1]]
                a = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
                w = child.weight.detach() * a.reshape(-1, 1, 1, 1)
                b = child.bias.detach() if child.bias is not None else torch.zeros_like(bn.running_mean)
                child.weight = nn.Parameter(w)
                child.bias = nn.Parameter(a * (b - bn.running_mean) + bn.bias.detach())
                mod._modules[names[i + 1]] = nn.Identity()
    walk(model)
    return model


def quant_layers(model):
    from torch import nn
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def _h(V):
    import torch
    return torch.clamp(torch.sigmoid(V) * (ZETA - GAMMA) + GAMMA, 0, 1)


def _scale(W):
    import torch
    s = W.detach().abs().reshape(W.shape[0], -1).amax(1) / 127
    return torch.where(s > 0, s, torch.ones_like(s)).reshape(-1, *([1] * (W.dim() - 1)))


def adaround_layer(layer, X, Y, iters=1000, batch=32, lam=0.01, warmup=0.2, beta=(20.0, 2.0), lr=1e-2, seed=0):
    """Learn rounding for one layer. X: inputs (N,...), Y: fp32 outputs (N,...). Returns stats."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    W = layer.weight.detach().clone()
    s = _scale(W)
    w_s = W / s
    w_floor = torch.floor(w_s)
    rest = (w_s - w_floor).clamp(1e-6, 1 - 1e-6)
    V = torch.nn.Parameter(-torch.log((ZETA - GAMMA) / (rest - GAMMA) - 1))
    frozen = (w_s.abs() >= 127 - 1e-4)                       # channel extremes: keep the scale fixed
    exact = torch.round(w_s)
    opt = torch.optim.Adam([V], lr=lr)
    is_conv = isinstance(layer, torch.nn.Conv2d)

    def forward(x, Wq):
        if is_conv:
            return F.conv2d(x, Wq, layer.bias, layer.stride, layer.padding, layer.dilation, layer.groups)
        return F.linear(x, Wq, layer.bias)

    def soft_w():
        q = torch.where(frozen, exact, w_floor + _h(V))
        return s * torch.clamp(q, -127, 127)

    n = X.shape[0]
    with torch.no_grad():
        nearest = s * torch.clamp(torch.round(w_s), -127, 127)
        mse_nearest = float(F.mse_loss(forward(X[:min(n, 64)], nearest), Y[:min(n, 64)]))
    for t in range(iters):
        idx = torch.randint(0, n, (min(batch, n),))
        out = forward(X[idx], soft_w())
        # squared error summed over channels, averaged over batch and positions (as in the reference
        # AdaRound/BRECQ code); an element-wise mean makes it vanish next to the rounding regularizer
        rec = (out - Y[idx]).pow(2).sum(1).mean()
        frac = t / max(iters - 1, 1)
        if frac < warmup:
            reg = torch.zeros(())
        else:
            b = beta[0] + (beta[1] - beta[0]) * (frac - warmup) / (1 - warmup)
            reg = lam * (1 - (2 * _h(V) - 1).abs().pow(b)).sum()
        opt.zero_grad()
        (rec + reg).backward()
        opt.step()
    with torch.no_grad():
        q = torch.where(frozen, exact, w_floor + (_h(V) >= 0.5).float())
        q = torch.clamp(q, -127, 127)
        Wq = s * q
        mse_ada = float(F.mse_loss(forward(X[:min(n, 64)], Wq), Y[:min(n, 64)]))
        flipped = float((q != torch.clamp(torch.round(w_s), -127, 127)).float().mean())
        layer.weight.copy_(Wq)
    return {"mse_nearest": mse_nearest, "mse_adaround": mse_ada, "frac_rounded_differently": flipped,
            "int_weights": q.to(torch.int8).numpy(), "scale": s.reshape(-1).numpy()}


def capture(model, layer, xs):
    import torch
    store = {}

    def hook(m, i, o):
        store.setdefault("x", []).append(i[0].detach())
        store.setdefault("y", []).append(o.detach())
    h = layer.register_forward_hook(hook)
    with torch.no_grad():
        for x in xs:
            model(x)
    h.remove()
    return torch.cat(store["x"]), torch.cat(store["y"])


def run_adaround(model, calib, iters=1000, inputs="fp32", log=print, lr=1e-2):
    """Returns (adarounded model, per-layer stats). `calib`: list of (1,3,224,224) tensors."""
    import torch
    fp32 = fold_bn_torch(model)
    q = copy.deepcopy(fp32)
    stats = []
    fl, ql = dict(quant_layers(fp32)), quant_layers(q)
    for i, (name, layer) in enumerate(ql):
        src_model, src_layer = (fp32, fl[name]) if inputs == "fp32" else (q, layer)
        X, _ = capture(src_model, src_layer, calib)
        _, Y = capture(fp32, fl[name], calib)            # target is always the float layer output
        if inputs == "quant":
            # reconstruct the float layer's output from the quantized model's input
            with torch.no_grad():
                Y = (torch.nn.functional.conv2d(X, fl[name].weight, fl[name].bias, layer.stride, layer.padding,
                                                layer.dilation, layer.groups)
                     if isinstance(layer, torch.nn.Conv2d) else torch.nn.functional.linear(X, fl[name].weight, fl[name].bias))
        st = adaround_layer(layer, X, Y, iters=iters, seed=i, lr=lr)
        stats.append({"layer": name, **{k: v for k, v in st.items() if k not in ("int_weights", "scale")},
                      "_int": st["int_weights"], "_scale": st["scale"]})
        log(f"  [{i + 1}/{len(ql)}] {name}: output MSE nearest {st['mse_nearest']:.3e} -> adaround "
            f"{st['mse_adaround']:.3e}, {st['frac_rounded_differently'] * 100:.1f}% rounded differently")
    return fp32, q, stats


def verify_onnx_weights(qdq_path, stats, onnx_float_path) -> dict:
    """After ORT static per-channel quantization: are the int8 weights exactly the learned integers?
    Layers are matched by name: the exported initializer for module `features.3.conv.0.0` is
    `features.3.conv.0.0.weight`, and ORT names its int8 copy `<that>_quantized`."""
    import onnx
    from onnx import numpy_helper
    qm = onnx.load(qdq_path)
    inits = {i.name: numpy_helper.to_array(i) for i in qm.graph.initializer}
    matched = exact = 0
    mismatched = []
    for st in stats:
        w = inits.get(f"{st['layer']}.weight_quantized")
        if w is None or w.dtype != np.int8 or w.shape != st["_int"].shape:
            continue
        matched += 1
        if np.array_equal(st["_int"], w):
            exact += 1
        else:
            mismatched.append({"layer": st["layer"], "elements_differing": int((st["_int"] != w).sum())})
    return {"layers": len(stats), "layers_compared": matched, "layers_exact": exact, "mismatched": mismatched[:10]}


def main(argv=None):
    import torch

    import common
    from quantization.analysis import calibration_cache, qstatic, score
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--n-images", type=int, default=64)
    ap.add_argument("--n-calib", type=int, default=common.N_CALIB_DEFAULT)
    ap.add_argument("--inputs", choices=["fp32", "quant"], default="fp32")
    ap.add_argument("--lr", type=float, default=1e-2,
                    help="Adam lr for the rounding variables; the paper's 1e-3 assumes 10-20k iterations per layer")
    ap.add_argument("--eval-limit", type=int, default=None)
    args = ap.parse_args(argv)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    run = common.run()
    model = common.get_model()
    common.verify_model(model)
    calib = [torch.from_numpy(x) for x, _ in common.iter_batches("calib", 1, args.n_images)]
    fp32, ada, stats = run_adaround(model, calib, args.iters, args.inputs, lr=args.lr)
    tmp = tempfile.mkdtemp()
    x0 = torch.from_numpy(common.example_input())
    res = {}
    for tag, m in (("nearest_ptq", fp32), ("adaround_ptq", ada)):
        f = os.path.join(tmp, f"{tag}.onnx")
        torch.onnx.export(m, (x0,), f, input_names=[common.INPUT_NAME], output_names=[common.OUTPUT_NAME],
                          dynamo=True, external_data=False)
        pre = os.path.join(tmp, f"{tag}_pre.onnx")
        quant_pre_process(f, pre)
        q = qstatic(pre, os.path.join(tmp, f"{tag}_q.onnx"), calibration_cache(pre, args.n_calib))
        res[tag] = score(q, args.eval_limit)
        if tag == "adaround_ptq":
            res["weight_check"] = verify_onnx_weights(q, stats, f)
        print(f"[{tag}] top1 {res[tag]['top1']:.2f}% delta {res[tag]['delta_pp']:+.2f} pp {res[tag]['delta_ci95_pp']}")
    common.save_result("quant_adaround", {
        "iters": args.iters, "lr": args.lr, "n_images": args.n_images, "inputs": args.inputs, **res,
        "layers": [{k: v for k, v in s.items() if not k.startswith("_")} for s in stats],
        "note": "weights-only AdaRound; activations quantized by the same ORT static per-channel PTQ as the baseline"})


if __name__ == "__main__":
    main()
