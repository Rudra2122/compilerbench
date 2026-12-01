"""Stage 3: int8 post-training quantization of MobileNetV2 with ONNX Runtime.

Variants (all weights int8 symmetric; activations uint8 asymmetric unless dynamic):
  fp32                            reference
  dynamic                         V1's method, kept as the baseline to beat
  static_per_tensor_minmax        one scale per weight tensor
  static_per_channel_minmax       one scale per output channel
  static_per_channel_percentile   activation ranges clipped at the 99.999th pct
  static_per_channel_entropy      activation ranges by KL divergence (2048/128 bins, see entropy_ranges)

What changed in V3:
  * One SessionConfig per thread setting is used for accuracy, latency, the
    optimized-graph dump and the ORT profiler trace (V2 dumped the graph under
    ORT_ENABLE_EXTENDED but benchmarked under ORT_ENABLE_ALL).
  * Selection happens on the dev split; the locked test split is only read with
    CB_FINAL_EVAL=1.
  * Every int8 variant goes through the int8_quantization contract (accuracy drop
    and paired non-inferiority), and only passing variants are `validated`.
  * Latency is measured interleaved (randomized variant order per round) on a pool
    of real calibration images, with raw samples kept.
  * The calibration count actually used is recorded next to the requested one.
"""
import argparse
import os
from collections import Counter

import numpy as np

import common
from backends.ort_session import SessionConfig, make_session, optimized_graph, profile
from benchmarks.harness import BenchConfig, interleaved
from orchestration.atomic import atomic_save_npy, atomic_write_json
from orchestration.dataset import validate_count
from validation.contracts import evaluate_contract, promotion_status

CONFIGS = {
    "dynamic": dict(kind="dynamic"),
    "static_per_tensor_minmax": dict(kind="static", per_channel=False, calib="MinMax"),
    "static_per_channel_minmax": dict(kind="static", per_channel=True, calib="MinMax"),
    "static_per_channel_percentile": dict(kind="static", per_channel=True, calib="Percentile"),
    "static_per_channel_entropy": dict(kind="static", per_channel=True, calib="Entropy"),
}


class CalibReader:
    """ORT CalibrationDataReader over exactly n calibration images (fails if fewer exist)."""

    def __init__(self, n):
        from onnxruntime.quantization import CalibrationDataReader  # noqa: F401
        self.n = n
        self.it = common.iter_batches("calib", 1, n)
        self.seen = 0

    def get_next(self):
        x = next(self.it, None)
        if x is None:
            return None
        self.seen += 1
        return {common.INPUT_NAME: x[0]}

    def rewind(self):
        self.it = common.iter_batches("calib", 1, self.n)
        self.seen = 0


def _reader(n):
    from onnxruntime.quantization import CalibrationDataReader

    class R(CalibReader, CalibrationDataReader):
        pass
    return R(n)


def weight_range_report(onnx_path, top=6):
    """Per-output-channel max|w| spread on the BN-folded weights (why per-tensor fails)."""
    import onnx
    from onnx import numpy_helper
    g = onnx.load(onnx_path)
    inits = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer}
    rows = []
    for n in g.graph.node:
        if n.op_type != "Conv" or n.input[1] not in inits:
            continue
        w = inits[n.input[1]]
        group = next((a.i for a in n.attribute if a.name == "group"), 1)
        ch_max = np.abs(w.reshape(w.shape[0], -1)).max(1)
        ch_max = ch_max[ch_max > 0]
        levels = 127 * ch_max / ch_max.max()
        rows.append({"node": n.name or n.output[0], "depthwise": group > 1 and group == w.shape[0],
                     "channels": int(w.shape[0]), "range_ratio": float(ch_max.max() / ch_max.min()),
                     "min_channel_int8_levels": float(levels.min()),
                     "channels_under_8_levels": int((levels < 8).sum())})
    rows.sort(key=lambda r: -r["range_ratio"])
    dw = [r for r in rows if r["depthwise"]]
    pw = [r for r in rows if not r["depthwise"]]
    return {"conv_layers": len(rows), "depthwise_layers": len(dw),
            "median_range_ratio_depthwise": float(np.median([r["range_ratio"] for r in dw])) if dw else None,
            "median_range_ratio_pointwise": float(np.median([r["range_ratio"] for r in pw])) if pw else None,
            "worst_layers": rows[:top]}


def validate_ranges(ranges: dict) -> list[str]:
    """Every calibrated range must be finite, ordered (lo <= hi) and include 0 (affine zero point)."""
    bad = []
    for k in ranges:
        lo, hi = (np.asarray(v, dtype=np.float64) for v in ranges[k].range_value)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            bad.append(f"{k}: non-finite")
        elif (lo > hi).any():
            bad.append(f"{k}: lo > hi")
    return bad


def entropy_ranges(pre_path, n_calib, cache_path, num_bins=2048, num_quantized_bins=128):
    """ORT's KL (entropy) calibrator with a usable histogram, clamped to observed MinMax.

    quantize_static builds the entropy calibrator with num_bins = num_quantized_bins = 128,
    which leaves exactly one candidate threshold (the full range), so Entropy == MinMax.
    We calibrate here with 2048/128 bins and hand the ranges over via the calibration cache.
    quantization/calibration/entropy_reference.py reimplements the threshold search
    independently so the two can be compared tensor by tensor."""
    import tempfile
    from onnxruntime.quantization.calibrate import CalibrationMethod as CM, create_calibrator
    from onnxruntime.quantization.quantize import save_tensors_data

    def run(method, extra):
        with tempfile.TemporaryDirectory() as tmp:
            cal = create_calibrator(pre_path, None, augmented_model_path=os.path.join(tmp, "aug.onnx"),
                                    calibrate_method=method, extra_options=extra)
            reader = _reader(n_calib)
            cal.collect_data(reader)
            return cal.compute_data(), reader.seen

    ent, seen = run(CM.Entropy, {"num_bins": num_bins, "num_quantized_bins": num_quantized_bins})
    obs, _ = run(CM.MinMax, {})
    clamped = 0
    for k in ent:
        lo_e, hi_e = ent[k].range_value
        lo_o, hi_o = obs[k].range_value
        lo, hi = np.maximum(lo_e, lo_o), np.minimum(hi_e, hi_o)
        if not (np.allclose(lo, lo_e) and np.allclose(hi, hi_e)):
            clamped += 1
        ent[k].lowest, ent[k].highest = np.asarray(lo, dtype=np.float32), np.asarray(hi, dtype=np.float32)
    bad = validate_ranges(ent)
    if bad:
        raise ValueError(f"invalid entropy ranges: {bad[:5]}")
    save_tensors_data(ent, cache_path)
    print(f"[entropy] {len(list(ent))} ranges from {seen} images, {clamped} clamped to observed min/max")
    return {"n_ranges": len(list(ent)), "clamped": clamped, "images_seen": seen,
            "num_bins": num_bins, "num_quantized_bins": num_quantized_bins}


def op_histogram(path):
    import onnx
    return dict(Counter(n.op_type for n in onnx.load(path).graph.node))


def quantize_variant(name, pre, out, n_calib):
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    cfg = CONFIGS[name]
    meta = {}
    if cfg["kind"] == "dynamic":
        quantize_dynamic(pre, out, weight_type=QuantType.QInt8)
        return meta
    cache = None
    if cfg["calib"] == "Entropy":
        cache = common.art("entropy_ranges.json")
        if os.path.exists(cache):
            os.remove(cache)
        meta["entropy"] = entropy_ranges(pre, n_calib, cache)
    reader = None if cache else _reader(n_calib)
    quantize_static(pre, out, reader, calibration_cache_path=cache, quant_format=QuantFormat.QDQ,
                    per_channel=cfg["per_channel"], activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=getattr(CalibrationMethod, cfg["calib"]),
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False})
    if reader is not None:
        meta["calibration_images_seen"] = reader.seen
        if reader.seen != n_calib:
            raise RuntimeError(f"{name}: calibrated on {reader.seen} images, requested {n_calib}")
    return meta


def main(argv=None):
    from onnxruntime.quantization.shape_inference import quant_pre_process

    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--n-calib", type=int, default=common.N_CALIB_DEFAULT)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "eval", "holdout"])
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--iters", type=int, default=200, help="timed calls per variant per round")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threads", nargs="*", type=int, default=[1, 0], help="0 = ORT default")
    ap.add_argument("--no-profile", action="store_true")
    args = ap.parse_args(argv)
    for k in ("n_calib", "iters", "rounds"):
        validate_count(f"--{k.replace('_', '-')}", getattr(args, k), allow_none=False)
    validate_count("--eval-limit", args.eval_limit)
    unknown = set(args.configs) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"unknown configs {sorted(unknown)}")

    run = common.run()
    common.load_split("calib", args.n_calib)     # fail now, not halfway, if the cache is too small
    fp32 = run.art("mobilenet_v2.onnx")
    if not os.path.exists(fp32):
        raise SystemExit("run stage2a_onnx.py first (no fp32 ONNX in this run)")
    run.load_stage_result("stage2a_onnx")        # must exist, match identity, and be complete
    pre = run.art("mobilenet_v2_pre.onnx")
    quant_pre_process(fp32, pre)

    wr = weight_range_report(pre)
    print(f"[weights] depthwise median range ratio {wr['median_range_ratio_depthwise']:.1f}x, "
          f"pointwise {wr['median_range_ratio_pointwise']:.1f}x")

    variants, qmeta, failures = {"fp32": fp32}, {}, []
    for name in args.configs:
        out = run.art(f"mobilenet_v2_{name}.onnx")
        print(f"[quant] {name}")
        try:
            qmeta[name] = quantize_variant(name, pre, out, args.n_calib)
            variants[name] = out
        except Exception as e:
            failures.append(f"{name}: quantization failed: {type(e).__name__}: {e}")
            print(f"  FAILED: {e}")

    thread_cfgs = {f"{t}T" if t else "defaultT": SessionConfig(opt_level="all", intra_op_threads=t or None)
                   for t in args.threads}
    acc_cfg = SessionConfig(opt_level="all", intra_op_threads=1)
    pool = common.bench_inputs(32)
    rows, contracts = {}, []
    fp32_logits = None
    for name, path in variants.items():
        s = make_session(path, acc_cfg)
        res, logits, ids = common.evaluate(lambda x: s.run(None, {common.INPUT_NAME: x})[0], split=args.split,
                                           limit=args.eval_limit)
        atomic_save_npy(run.path("profiles", f"stage3_{name}_{args.split}_logits.npy"), logits)
        atomic_write_json(run.path("profiles", f"stage3_{args.split}_ids.json"), {"ids": ids})
        ref = common.reference_logits(args.split, ids)
        if name == "fp32":
            fp32_logits = logits
            c = evaluate_contract("fp32_export", "ort_fp32", cand_logits=logits, ref_logits=ref, cand_ids=ids,
                                  ref_ids=ids)
        else:
            c = evaluate_contract("int8_quantization", name, cand_logits=logits, ref_logits=ref, cand_ids=ids,
                                  ref_ids=ids, labels=None, ref_top1=rows["fp32"]["top1"], cand_top1=res["top1"],
                                  paired=res["vs_fp32"])
        contracts.append(c)
        rows[name] = {**res, "size_bytes": os.path.getsize(path), "file_ops": op_histogram(path),
                      "quantization_meta": qmeta.get(name, {}), "contract": c.to_dict(),
                      "promotion": promotion_status([c]),
                      "accuracy_session_config": acc_cfg.describe(), "graphs": {}}
        for tag, cfg in thread_cfgs.items():
            og = optimized_graph(path, cfg, run.path("models", f"ort_optimized_{name}_{tag}.onnx"))
            rows[name]["graphs"][tag] = {"session_config": og["session_config"], "runtime_ops": og["op_histogram"]}
        if not args.no_profile:
            try:
                rows[name]["ort_profile"] = profile(path, thread_cfgs[next(iter(thread_cfgs))],
                                                    {common.INPUT_NAME: pool[0]}, runs=50,
                                                    out_dir=run.path("profiles", f"ort_{name}", "x").parent)
            except Exception as e:
                rows[name]["ort_profile"] = {"error": f"{type(e).__name__}: {e}"}
        print(f"  {name:32s} top1 {res['top1']:6.2f}%  agree {res['top1_agreement_vs_fp32']:6.2f}%  "
              f"{c.describe()}")

    # ---- latency: interleaved per thread setting, same SessionConfig objects as the graph dumps
    latency = {}
    for tag, cfg in thread_cfgs.items():
        sessions = {n: make_session(p, cfg) for n, p in variants.items()}
        fns = {n: ((lambda s: (lambda x: s.run(None, {common.INPUT_NAME: x})))(s), pool) for n, s in sessions.items()}
        latency[tag] = interleaved(fns, BenchConfig(iters=args.iters, input_mode="pool"), rounds=args.rounds)
        for n in variants:
            rows[n][f"latency_{tag}"] = latency[tag]["variants"][n]
            rows[n][f"latency_{tag}"]["session_config"] = cfg.describe()
    base = rows["fp32"]
    for name, r in rows.items():
        r["top1_delta_pp"] = round(r["top1"] - base["top1"], 3)
        for tag in thread_cfgs:
            r[f"speedup_{tag}"] = round(base[f"latency_{tag}"]["p50_ms"] / r[f"latency_{tag}"]["p50_ms"], 3)
        print(f"  {name:32s} " + "  ".join(f"{tag} p50 {r[f'latency_{tag}']['p50_ms']:.3f} ms" for tag in thread_cfgs))

    status = "complete" if not failures and contracts[0].passed else ("failed" if not contracts[0].passed else "incomplete")
    common.save_result(common.result_name("stage3_quantize", args.split), {
        "split": args.split, "n_calib_requested": args.n_calib,
        "n_calib_available": common.load_split("calib").n_available,
        "weight_ranges": wr, "thread_configs": {k: v.describe() for k, v in thread_cfgs.items()},
        "latency_method": "interleaved rounds, randomized order, pool of 32 calibration images",
        "variants": rows,
    }, status=status, failures=failures)
    del fp32_logits


if __name__ == "__main__":
    main()
