"""Quantization analysis experiments on the ORT path (roadmap §12-§14).

    python -m quantization.analysis weights                      # per-layer weight SQNR, per-tensor vs per-channel
    python -m quantization.analysis sensitivity --eval-limit 1000 # one-layer-fp32 and one-layer-int8 sweeps
    python -m quantization.analysis groups                       # depthwise-only / pointwise-only quantization
    python -m quantization.analysis mixed --max-drop-pp 0.3      # greedy mixed precision with latency at each step
    python -m quantization.analysis entropy-check                # ORT entropy ranges vs independent KL search
    python -m quantization.analysis calib-sweep                  # images x bins x seeds x estimator
    python -m quantization.analysis bias-correction              # empirical bias correction, then static PTQ

All of them operate on the current run's BN-folded fp32 ONNX (stage 2a/3 output),
evaluate on the dev split against the run's fp32 reference, and save their result
as a stage record `quant_<command>` in the run.

Cost: `sensitivity` quantizes the model 2 x 52 + 1 times. Calibration ranges are
computed once (MinMax) and reused via ORT's calibration cache, so each variant
costs one quantize_static pass plus one evaluation.
"""
from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np

import common
from backends.ort_session import SessionConfig, make_session
from benchmarks.harness import BenchConfig, interleaved
from orchestration.dataset import validate_count
from quantization.reference.int8 import compare, quantize, dequantize


def _paths():
    run = common.run()
    pre = run.art("mobilenet_v2_pre.onnx")
    if not os.path.exists(pre):
        raise SystemExit("run stage3_quantize.py first (needs models/mobilenet_v2_pre.onnx)")
    return run, pre


def conv_nodes(path):
    import onnx
    from onnx import numpy_helper
    g = onnx.load(path)
    inits = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer}
    out = []
    for n in g.graph.node:
        if n.op_type == "Conv" and n.input[1] in inits:
            w = inits[n.input[1]]
            grp = next((a.i for a in n.attribute if a.name == "group"), 1)
            out.append({"name": n.name, "weight": n.input[1], "w": w, "input": n.input[0],
                        "bias": n.input[2] if len(n.input) > 2 else None,
                        "kind": "depthwise" if grp > 1 and grp == w.shape[0] else ("pointwise" if w.shape[2:] == (1, 1) else "conv")})
    return out


# ----------------------------------------------------------------------------- weights
def weight_sqnr(path) -> list[dict]:
    rows = []
    for c in conv_nodes(path):
        w = c["w"].astype(np.float64)
        s_t = np.abs(w).max() / 127 or 1.0
        s_c = np.abs(w.reshape(w.shape[0], -1)).max(1) / 127
        s_c[s_c == 0] = 1.0
        wq_t = dequantize(quantize(w, s_t, 0, np.int8), s_t, 0)
        wq_c = dequantize(quantize(w, s_c, np.zeros(len(s_c), int), np.int8, axis=0), s_c, 0, axis=0)
        rows.append({"node": c["name"], "kind": c["kind"], "channels": int(w.shape[0]),
                     "sqnr_db_per_tensor": compare(wq_t, w)["sqnr_db"], "sqnr_db_per_channel": compare(wq_c, w)["sqnr_db"],
                     "channels_all_zero_per_tensor": int((np.abs(wq_t.reshape(w.shape[0], -1)).max(1) == 0).sum())})
    return rows


# ----------------------------------------------------------------------------- quantize helpers
class _Reader:
    def __init__(self, n, ids=None):
        self.n, self.ids = n, ids
        self.rewind()

    def rewind(self):
        if self.ids is None:
            self.it = common.iter_batches("calib", 1, self.n)
        else:
            s = common.load_split("calib")
            self.it = ((common.normalize(np.asarray(s.x[i:i + 1])), None) for i in self.ids)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {common.INPUT_NAME: x[0]}


def reader(n, ids=None):
    from onnxruntime.quantization import CalibrationDataReader

    class R(_Reader, CalibrationDataReader):
        pass
    return R(n, ids)


def calibration_cache(pre, n_calib, method="MinMax", extra=None, ids=None) -> str:
    from onnxruntime.quantization.calibrate import CalibrationMethod, create_calibrator
    from onnxruntime.quantization.quantize import save_tensors_data
    tmp = tempfile.mkdtemp()
    cal = create_calibrator(pre, None, augmented_model_path=os.path.join(tmp, "aug.onnx"),
                            calibrate_method=getattr(CalibrationMethod, method), extra_options=extra or {})
    cal.collect_data(reader(n_calib, ids))
    ranges = cal.compute_data()
    path = os.path.join(tmp, "ranges.json")
    save_tensors_data(ranges, path)
    return path


def read_ranges(cache_path) -> dict:
    """{tensor: (lowest, highest)} from an ORT calibration cache (format: TensorsData JSON)."""
    import json
    doc = json.load(open(cache_path))
    data = doc.get("data", doc)
    out = {}
    for k, v in data.items():
        if not isinstance(v, dict) or "lowest" not in v:
            continue
        lo, hi = v["lowest"], v["highest"]
        lo = lo["data"] if isinstance(lo, dict) else lo
        hi = hi["data"] if isinstance(hi, dict) else hi
        out[k] = (np.asarray(lo, np.float64), np.asarray(hi, np.float64))
    if not out:
        raise ValueError(f"no ranges found in {cache_path}; ORT cache format changed?")
    return out


def qstatic(pre, out, cache, per_channel=True, include=None, exclude=None):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.quantize import load_tensors_data
    # ORT checks that calibrate_method matches the method recorded in the cache; the ranges are
    # already computed, so pass whatever method produced them (Percentile/Entropy in calib-sweep).
    method = getattr(load_tensors_data(cache), "calibration_method", None) or CalibrationMethod.MinMax
    quantize_static(pre, out, None, calibration_cache_path=cache, quant_format=QuantFormat.QDQ,
                    per_channel=per_channel, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method, nodes_to_quantize=include or [],
                    nodes_to_exclude=exclude or [],
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False})
    return out


def score(path, limit):
    s = make_session(path, SessionConfig(opt_level="all", intra_op_threads=1))
    res, logits, ids = common.evaluate(lambda x: s.run(None, {common.INPUT_NAME: x})[0], limit=limit)
    v = res["vs_fp32"]
    return {"top1": res["top1"], "delta_pp": v["delta_pp"], "delta_ci95_pp": v["delta_ci95_pp"],
            "agreement_pct": v["prediction_agreement_pct"], "logit_mean_abs_diff": res["logit_mean_abs_diff"],
            "n": res["n"]}


# ----------------------------------------------------------------------------- experiments
def sensitivity(pre, n_calib, limit, mode="both"):
    cache = calibration_cache(pre, n_calib)
    convs = [c["name"] for c in conv_nodes(pre)]
    tmp = tempfile.mkdtemp()
    full = score(qstatic(pre, os.path.join(tmp, "all.onnx"), cache), limit)
    rows = []
    for i, name in enumerate(convs):
        row = {"node": name, "kind": next(c["kind"] for c in conv_nodes(pre) if c["name"] == name)}
        if mode in ("both", "restore"):
            r = score(qstatic(pre, os.path.join(tmp, f"x{i}.onnx"), cache, exclude=[name]), limit)
            row["restore_fp32"] = r
            row["recovery_pp"] = r["delta_pp"] - full["delta_pp"]
        if mode in ("both", "only"):
            row["only_int8"] = score(qstatic(pre, os.path.join(tmp, f"o{i}.onnx"), cache, include=[name]), limit)
        rows.append(row)
        print(f"  [{i + 1}/{len(convs)}] {name}: recovery {row.get('recovery_pp', float('nan')):+.2f} pp, "
              f"only-int8 delta {row.get('only_int8', {}).get('delta_pp', float('nan')):+.2f} pp")
    rows.sort(key=lambda r: -r.get("recovery_pp", 0))
    return {"all_int8": full, "layers": rows, "n_calib": n_calib}


def groups(pre, n_calib, limit):
    cache = calibration_cache(pre, n_calib)
    convs = conv_nodes(pre)
    tmp = tempfile.mkdtemp()
    out = {}
    for kind in ("depthwise", "pointwise"):
        names = [c["name"] for c in convs if c["kind"] == kind]
        out[f"{kind}_only"] = score(qstatic(pre, os.path.join(tmp, f"{kind}.onnx"), cache, include=names), limit)
        out[f"all_but_{kind}"] = score(qstatic(pre, os.path.join(tmp, f"no_{kind}.onnx"), cache, exclude=names), limit)
    for pc in (False, True):
        out[f"all_per_{'channel' if pc else 'tensor'}"] = score(qstatic(pre, os.path.join(tmp, f"pc{pc}.onnx"), cache,
                                                                         per_channel=pc), limit)
    return out


def mixed(pre, n_calib, limit, max_drop_pp, ranking, max_steps=12, iters=100):
    """Greedy: restore the most sensitive layers to fp32 one at a time until the accuracy target holds.
    Latency is re-measured at every step, because each restored layer adds Q/DQ boundaries."""
    import onnx
    cache = calibration_cache(pre, n_calib)
    tmp = tempfile.mkdtemp()
    pool = common.bench_inputs(16)
    fp32 = common.run().art("mobilenet_v2.onnx")
    steps, excluded = [], []
    for k in range(max_steps + 1):
        p = qstatic(pre, os.path.join(tmp, f"m{k}.onnx"), cache, exclude=list(excluded))
        acc = score(p, limit)
        sess = {"candidate": make_session(p, SessionConfig(intra_op_threads=1)),
                "fp32": make_session(fp32, SessionConfig(intra_op_threads=1))}
        lat = interleaved({n: ((lambda s: lambda x: s.run(None, {common.INPUT_NAME: x}))(s), pool) for n, s in sess.items()},
                          BenchConfig(iters=iters, input_mode="pool"), rounds=2, keep_raw=False)["variants"]
        ops = [n.op_type for n in onnx.load(p).graph.node]
        steps.append({"excluded": list(excluded), "accuracy": acc, "p50_ms": lat["candidate"]["p50_ms"],
                      "fp32_p50_ms": lat["fp32"]["p50_ms"], "q_dq_nodes": ops.count("QuantizeLinear") + ops.count("DequantizeLinear"),
                      "size_bytes": os.path.getsize(p)})
        print(f"  step {k}: excluded {len(excluded)}, delta {acc['delta_pp']:+.2f} pp, p50 {steps[-1]['p50_ms']:.3f} ms")
        if -acc["delta_pp"] <= max_drop_pp or k == max_steps or k >= len(ranking):
            break
        excluded.append(ranking[k])
    return {"target_max_drop_pp": max_drop_pp, "steps": steps, "met": -steps[-1]["accuracy"]["delta_pp"] <= max_drop_pp}


def entropy_check(pre, n_calib, num_bins=2048, nq=128, n_images=64):
    from quantization.calibration.entropy_reference import collect, compare_with_ort
    from validation.layerwise_compare import Capturer
    import json
    cache = calibration_cache(pre, n_calib, "Entropy", {"num_bins": num_bins, "num_quantized_bins": nq})
    ort_ranges = read_ranges(cache)
    tensors = [t for t in ort_ranges]
    cap = Capturer(pre, names=set(tensors))
    feeds = [{common.INPUT_NAME: x} for x, _ in common.iter_batches("calib", 1, min(n_calib, n_images))]
    out = {}
    for mode in ("abs", "centered"):
        rows = compare_with_ort(ort_ranges, collect(cap, feeds, tensors, num_bins, mode), nq)
        d = np.array([abs(r["high_rel_diff"]) for r in rows if r["high_rel_diff"] is not None])
        out[mode] = {"tensors": len(rows), "median_abs_rel_diff_high": float(np.median(d)) if len(d) else None,
                     "n_within_5pct": int((d < 0.05).sum()), "rows": rows}
    out["note"] = (f"independent thresholds from {len(feeds)} calibration images; ORT ranges from {n_calib}. "
                   "Differences can come from the image count, from the window shape (abs vs centered), "
                   "or from an estimator bug; the 'centered' mode isolates the last one.")
    return out


def calib_sweep(pre, limit, images=(32, 64, 128, 256), bins=(512, 2048), seeds=(0, 1, 2), methods=("MinMax", "Percentile", "Entropy")):
    s = common.load_split("calib")
    tmp = tempfile.mkdtemp()
    rows = []
    for method in methods:
        for n in images:
            if n > s.n_available:
                rows.append({"method": method, "n_calib": n, "skipped": f"cache has {s.n_available}"})
                continue
            for b in (bins if method == "Entropy" else (None,)):
                for seed in seeds:
                    ids = np.random.default_rng(seed).choice(s.n_available, size=n, replace=False).tolist()
                    extra = {"num_bins": b, "num_quantized_bins": 128} if method == "Entropy" else {}
                    cache = calibration_cache(pre, n, method, extra, ids=ids)
                    r = score(qstatic(pre, os.path.join(tmp, f"{method}{n}{b}{seed}.onnx"), cache), limit)
                    rows.append({"method": method, "n_calib": n, "num_bins": b, "seed": seed, **r})
                    print(f"  {method:10s} n={n:4d} bins={b} seed={seed}: delta {r['delta_pp']:+.2f} pp")
    return {"rows": rows}


def bias_correction(pre, n_calib, limit, n_stats=64):
    """Empirical bias correction (Nagel et al. 2019, section 4.2) on the fp32 graph, then static per-channel PTQ.

    For each conv: E[y_q - y] ~= (W_q - W) * E[x] per output channel, with E[x] the per-input-channel mean
    of the conv input over calibration images (spatially averaged; padding edges ignored). The bias is
    reduced by that amount so the expected output of the quantized conv matches fp32."""
    import onnx
    from onnx import numpy_helper
    from validation.layerwise_compare import Capturer
    convs = conv_nodes(pre)
    cap = Capturer(pre, names={c["input"] for c in convs})
    means = {c["input"]: [] for c in convs}
    for x, _ in common.iter_batches("calib", 1, min(n_calib, n_stats)):
        out = cap({common.INPUT_NAME: x})
        for t in means:
            if t in out:
                means[t].append(out[t].mean(axis=(0, 2, 3)))
    m = onnx.load(pre)
    inits = {i.name: i for i in m.graph.initializer}
    changed = 0
    for c in convs:
        if not c["bias"] or c["bias"] not in inits or not means[c["input"]]:
            continue
        w = c["w"].astype(np.float64)
        s = np.abs(w.reshape(w.shape[0], -1)).max(1) / 127
        s[s == 0] = 1
        dw = dequantize(quantize(w, s, np.zeros(len(s), int), np.int8, axis=0), s, 0, axis=0) - w
        ex = np.mean(means[c["input"]], axis=0)
        if c["kind"] == "depthwise":
            corr = dw.sum(axis=(1, 2, 3)) * ex
        else:
            corr = np.einsum("oikl,i->o", dw, ex[: w.shape[1]])
        b = numpy_helper.to_array(inits[c["bias"]]).astype(np.float64) - corr
        inits[c["bias"]].CopyFrom(numpy_helper.from_array(b.astype(np.float32), c["bias"]))
        changed += 1
    tmp = tempfile.mkdtemp()
    corrected = os.path.join(tmp, "biascorr_fp32.onnx")
    onnx.save(m, corrected)
    cache = calibration_cache(pre, n_calib)
    base = score(qstatic(pre, os.path.join(tmp, "base.onnx"), cache), limit)
    cache2 = calibration_cache(corrected, n_calib)
    corr = score(qstatic(corrected, os.path.join(tmp, "corr.onnx"), cache2), limit)
    return {"convs_corrected": changed, "stats_images": min(n_calib, n_stats), "baseline": base, "bias_corrected": corr,
            "caveat": "expectation over spatially-averaged inputs; padded borders and ReLU6 clipping are not modelled"}


def cle(pre, n_calib, limit, iters=100):
    """Cross-layer equalization (compiler/passes/cross_layer_equalization.py), then the same static PTQ.
    Per-tensor quantization is where CLE should matter; per-channel is reported too."""
    import onnx
    from collections import Counter
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from compiler.graph_ir import from_onnx, to_onnx
    from compiler.pass_manager import numeric_check
    from compiler.passes import cross_layer_equalization
    from compiler.verifier import verify
    tmp = tempfile.mkdtemp()
    orig = onnx.load(pre)
    feeds = [{common.INPUT_NAME: x} for x, _ in common.iter_batches("calib", 1, 4)]
    out, srcs = {}, {"baseline": pre}
    for mode in ("exact", "relu"):
        g, st = cross_layer_equalization.run(from_onnx(orig), relu6=mode)
        g.toposort()
        verify(g)
        path = os.path.join(tmp, f"cle_{mode}.onnx")
        onnx.save(to_onnx(g), path)
        equiv = numeric_check(orig, onnx.load(path), feeds, atol=1e-3, rtol=1e-3)
        if mode == "exact" and not equiv["ok"]:
            raise RuntimeError(f"exact CLE changed the fp32 function: {equiv}")
        p2 = os.path.join(tmp, f"cle_{mode}_pre.onnx")
        quant_pre_process(path, p2)
        srcs[f"cle_{mode}"] = p2
        out[f"cle_{mode}_pass"] = {"stats": st, "fp32_equivalence": equiv,
                                   "fp32_accuracy": score(p2, limit) if mode == "relu" else "identical by construction"}
    out["weight_sqnr_db_per_tensor_median"] = {k: float(np.median([r["sqnr_db_per_tensor"] for r in weight_sqnr(v)]))
                                               for k, v in srcs.items()}
    pool = common.bench_inputs(16)
    sessions = {}
    for gran in (False, True):
        tag = "per_channel" if gran else "per_tensor"
        for name, src in srcs.items():
            q = qstatic(src, os.path.join(tmp, f"{name}_{tag}.onnx"), calibration_cache(src, n_calib), per_channel=gran)
            ops = Counter(n.op_type for n in onnx.load(q).graph.node)
            out[f"{name}_{tag}"] = {**score(q, limit), "float_min_nodes": ops.get("Min", 0),
                                    "q_dq_nodes": ops.get("QuantizeLinear", 0) + ops.get("DequantizeLinear", 0)}
            sessions[f"{name}_{tag}"] = make_session(q, SessionConfig(intra_op_threads=1))
        print(f"  {tag}: " + ", ".join(f"{n} {out[n + '_' + tag]['delta_pp']:+.2f} pp" for n in srcs))
    lat = interleaved({k: ((lambda s: lambda x: s.run(None, {common.INPUT_NAME: x}))(s), pool) for k, s in sessions.items()},
                      BenchConfig(iters=iters, input_mode="pool"), rounds=3, keep_raw=False)["variants"]
    for k in sessions:
        out[k]["p50_ms_1T"] = lat[k]["p50_ms"]
    out["note"] = ("cle_exact keeps ReLU6 exactly (Relu + per-channel Min(6/s)); float_min_nodes counts Min ops ORT "
                   "runs outside the int8 path. cle_relu is the paper's variant: ReLU6 -> ReLU, which changes the fp32 "
                   "model (see cle_relu_pass.fp32_accuracy).")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["weights", "sensitivity", "groups", "mixed", "entropy-check", "calib-sweep",
                                    "bias-correction", "cle"])
    ap.add_argument("--n-calib", type=int, default=common.N_CALIB_DEFAULT)
    ap.add_argument("--eval-limit", type=int, default=1000)
    ap.add_argument("--max-drop-pp", type=float, default=0.3)
    ap.add_argument("--mode", default="both", choices=["both", "restore", "only"])
    args = ap.parse_args(argv)
    validate_count("--n-calib", args.n_calib, allow_none=False)
    validate_count("--eval-limit", args.eval_limit)
    run, pre = _paths()
    common.load_split("calib", args.n_calib)
    if args.cmd == "weights":
        res = {"layers": weight_sqnr(pre)}
    elif args.cmd == "sensitivity":
        res = sensitivity(pre, args.n_calib, args.eval_limit, args.mode)
    elif args.cmd == "groups":
        res = groups(pre, args.n_calib, args.eval_limit)
    elif args.cmd == "mixed":
        sens = run.load_stage_result("quant_sensitivity")
        ranking = [r["node"] for r in sens["layers"] if r.get("recovery_pp", 0) > 0]
        res = mixed(pre, args.n_calib, args.eval_limit, args.max_drop_pp, ranking)
    elif args.cmd == "entropy-check":
        res = entropy_check(pre, args.n_calib)
    elif args.cmd == "calib-sweep":
        res = calib_sweep(pre, args.eval_limit)
    elif args.cmd == "cle":
        res = cle(pre, args.n_calib, args.eval_limit)
    else:
        res = bias_correction(pre, args.n_calib, args.eval_limit)
    common.save_result(f"quant_{args.cmd.replace('-', '_')}", res)


if __name__ == "__main__":
    main()
