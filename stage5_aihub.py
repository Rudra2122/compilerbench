"""Stage 5: MobileNetV2 on real Snapdragon hardware through Qualcomm AI Hub.

Variants (same device):
  tflite_fp32    TorchScript -> TFLite, AI Hub picks the delegate
  qnn_fp32       TorchScript -> QNN DLC. Source weights are fp32; the NPU's execution
                 precision is recorded as UNKNOWN unless a compiler/runtime artifact states it.
  qnn_int8       TorchScript -> ONNX -> AI Hub quantize (w8a8, OUR calibration images) -> QNN DLC, float I/O
  qnn_int8_qio   same quantized model compiled with --quantize_io (8-bit in/out). V2 only profiled it.
                 V3 runs inference too:
                   1. read input/output scale + zero point + signedness from the quantized ONNX
                      graph that was compiled (orchestration.aihub.qio_params_from_onnx); never guessed
                   2. quantize the same eval images on the host (round half to even, saturating)
                   3. run on-device, check the returned dtype matches the expected 8-bit type
                   4. dequantize, then compare against qnn_int8 (float I/O, same weights: should
                      agree to within output rounding), the local fp32 reference and the labels
                   5. time host-side quantize/dequantize separately; report the on-device
                      latency + host conversion as an explicitly labelled component sum

Accuracy: every variant runs on the same stratified sample of the dev split (or test with
CB_FINAL_EVAL=1), predictions are saved per sample ID, and each int8 variant gets a paired
comparison with a 95% CI and a non-inferiority verdict against the policy margin.

Reliability: see orchestration/aihub.py. Rerunning the stage reattaches to jobs already
recorded in runs/<mode>/<run>/profiles/aihub_jobs.json.

    qai-hub configure --api_token <TOKEN>
    python stage5_aihub.py --list-devices
    python stage5_aihub.py --device "Samsung Galaxy S24 (Family)" --n-eval 500
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common
from orchestration.aihub import (download_onnx, interpret_qio_output, FailureKind, Ledger, Orchestrator, Policy, QaiHubClient, StepFailure,
                                 dequantize_outputs, qio_params_from_onnx, quantize_inputs, select_output,
                                 stack_outputs)
from orchestration.atomic import atomic_save_npy, atomic_write_json
from orchestration.dataset import validate_count
from validation.accuracy_stats import paired_compare, required_n_for_ci_halfwidth
from validation.contracts import load_policy

DEFAULT_DEVICE = "Samsung Galaxy S24 (Family)"
VARIANTS = ["tflite_fp32", "qnn_fp32", "qnn_int8", "qnn_int8_qio"]
DEPENDS = {"qnn_int8": "quantize", "qnn_int8_qio": "quantize"}


def profile_summary(prof: dict):
    from collections import Counter
    s = prof.get("execution_summary", {})
    layers = prof.get("execution_detail", [])
    units = Counter(l.get("compute_unit", "?") for l in layers)
    t = s.get("estimated_inference_time")
    times = s.get("all_inference_times") or []
    off = [{"name": l.get("name"), "type": l.get("type"), "unit": l.get("compute_unit"),
            "execution_time_us": l.get("execution_time")} for l in layers if l.get("compute_unit") != "NPU"]
    layer_time = {u: sum((l.get("execution_time") or 0) for l in layers if l.get("compute_unit") == u) for u in units}
    total_layer_time = sum(layer_time.values())
    return {
        "inference_ms": round(t / 1000, 3) if isinstance(t, (int, float)) else None,
        "inference_ms_p50_all": float(np.median(times) / 1000) if times else None,
        "inference_ms_p90_all": float(np.quantile(times, 0.9) / 1000) if times else None,
        "n_profile_runs": len(times),
        "peak_memory_range_bytes": s.get("inference_memory_peak_range"),
        "first_load_ms": (s["first_load_time"] / 1000) if isinstance(s.get("first_load_time"), (int, float)) else None,
        "warm_load_ms": (s["warm_load_time"] / 1000) if isinstance(s.get("warm_load_time"), (int, float)) else None,
        "compute_unit_layers": dict(units),
        "compute_unit_time_share": ({u: v / total_layer_time for u, v in layer_time.items()}
                                    if total_layer_time else "per-layer times not reported"),
        "layers_off_npu": off[:50],
        "all_inference_times_us": times,
    }


def precision_record(name: str) -> dict:
    """What is known about precision, and what is not. Unknown stays unknown."""
    known_src = "float32" if name in ("tflite_fp32", "qnn_fp32") else "int8 (AI Hub quantize job, w8a8)"
    return {"source_weights": known_src,
            "compiled_weights": "unknown",
            "input_dtype": "8-bit (see qio_params)" if name == "qnn_int8_qio" else "float32",
            "output_dtype": "8-bit (see qio_params)" if name == "qnn_int8_qio" else "float32",
            "execution_precision": "unknown",
            "accumulation_precision": "unknown",
            "note": "Replace 'unknown' only with evidence from compiler logs or runtime metadata. "
                    "V2's comment that the NPU runs fp32 graphs in fp16 is plausible but unverified here."}


def stratified_eval(split: str, n: int):
    """First n samples of the split, in the split's fixed random order, but balanced per class."""
    s = common.load_split(split)
    if n > s.n_available:
        raise SystemExit(f"--n-eval {n} > {s.n_available} available in {split}")
    classes = sorted(set(s.y.tolist()))
    per = {c: n // len(classes) + (1 if i < n % len(classes) else 0) for i, c in enumerate(classes)}
    picked = []
    for i, c in enumerate(s.y.tolist()):
        if per[c] > 0:
            picked.append(i)
            per[c] -= 1
        if len(picked) == n:
            break
    xs = [common.normalize(np.asarray(s.x[i:i + 1])) for i in picked]
    return xs, s.y[picked], [s.ids[i] for i in picked]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--n-calib", type=int, default=common.N_CALIB_DEFAULT)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "holdout"])
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--output-name", default=None, help="expected logits output name (required if >1 output)")
    ap.add_argument("--timeout-min", type=float, default=60)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args(argv)
    validate_count("--n-calib", args.n_calib, allow_none=False)
    validate_count("--n-eval", args.n_eval, allow_none=False)
    bad = set(args.variants) - set(VARIANTS)
    if bad:
        raise SystemExit(f"unknown variants {sorted(bad)}")

    if args.list_devices:
        import qai_hub as hub
        for d in hub.get_devices():
            chip = next((a for a in d.attributes if a.startswith("chipset:")), "")
            print(f"{d.name:45s} {d.os:8s} {chip}")
        return

    policy = load_policy()
    margin_pp = policy["contracts"]["int8_quantization"]["non_inferiority_margin_pp"]
    if args.dry_run:
        print(json.dumps({"device": args.device, "variants": args.variants, "n_calib": args.n_calib,
                          "n_eval": args.n_eval, "split": args.split,
                          "n_for_+-1.8pp_CI_at_78pct": required_n_for_ci_halfwidth(0.78, 1.8)}, indent=2))
        return

    import qai_hub as hub
    import torch

    run = common.run()
    run.load_stage_result("stage2a_onnx")
    common.load_split("calib", args.n_calib)
    model = common.get_model()
    common.verify_model(model)
    x = torch.from_numpy(common.example_input())
    traced = torch.jit.trace(model, x)
    specs = {common.INPUT_NAME: tuple(common.INPUT_SHAPE)}
    device = hub.Device(args.device)

    ledger = Ledger(run.path("profiles", "aihub_jobs.json"))
    pol = Policy(timeout_s={k: args.timeout_min * 60 for k in ("compile", "compile_onnx", "quantize", "profile",
                                                                "inference")})
    orch = Orchestrator(QaiHubClient(), ledger, pol)
    eval_x, eval_y, eval_ids = stratified_eval(args.split, args.n_eval)
    ref = common.reference_logits(args.split, eval_ids)
    atomic_write_json(run.path("profiles", "stage5_eval_ids.json"), {"ids": eval_ids})

    out = {"device_requested": args.device, "split": args.split, "n_eval": len(eval_ids),
           "variants": {}, "jobs": {}, "failures": []}
    quant_model, qio = None, None
    if any(v.startswith("qnn_int8") for v in args.variants):
        try:
            onnx_model = orch.step("qnn_int8", "compile_onnx", model=traced, device=device, input_specs=specs,
                                   options="--target_runtime onnx", name="cb_mnv2_to_onnx")
            calib = {common.INPUT_NAME: [xb for xb, _ in common.iter_batches("calib", 1, args.n_calib)]}
            if len(calib[common.INPUT_NAME]) != args.n_calib:
                raise StepFailure(FailureKind.CONFIG, "quantize", "calibration count mismatch")
            quant_model = orch.step("qnn_int8", "quantize", model=onnx_model, calibration_data=calib,
                                    weights_dtype=hub.QuantizeDtype.INT8, activations_dtype=hub.QuantizeDtype.INT8,
                                    name="cb_mnv2_quantize_w8a8")
            qpath = download_onnx(quant_model, run.path("models", "aihub_quantized.onnx"))
            if "qnn_int8_qio" in args.variants:
                try:
                    qio = qio_params_from_onnx(qpath)
                except StepFailure as f:
                    out["failures"].append(f.to_dict())
                    qio = None
                    out["qio_metadata_error"] = f.to_dict()
        except StepFailure as f:
            out["failures"].append(f.to_dict())
            quant_model = None

    plan = {"tflite_fp32": (traced, "--target_runtime tflite", True),
            "qnn_fp32": (traced, "--target_runtime qnn_dlc", True),
            "qnn_int8": (quant_model, "--target_runtime qnn_dlc", False),
            "qnn_int8_qio": (quant_model, "--target_runtime qnn_dlc --quantize_io", False)}
    logits_by = {}
    for name in args.variants:
        src, opts, needs_specs = plan[name]
        row = {"precision": precision_record(name)}
        if src is None:
            reason = "quantize step failed" if name in DEPENDS else "no source model"
            row["status"] = "skipped"
            row["failure"] = {"kind": FailureKind.DEPENDENCY.value, "message": reason}
            ledger.set_variant_status(name, "skipped", row["failure"])
            out["variants"][name] = row
            continue
        if name == "qnn_int8_qio" and qio is None:
            row["status"] = "skipped"
            row["failure"] = out.get("qio_metadata_error", {"kind": FailureKind.QIO_METADATA.value})
            out["variants"][name] = row
            continue
        try:
            target = orch.step(name, "compile", model=src, device=device, options=opts, name=f"cb_mnv2_{name}",
                               **({"input_specs": specs} if needs_specs else {}))
            prof = orch.step(name, "profile", model=target, device=device, name=f"cb_mnv2_{name}_profile")
            atomic_write_json(run.path("profiles", f"aihub_{name}_profile_raw.json"), prof)
            row.update(profile_summary(prof))

            if name == "qnn_int8_qio":
                t0 = time.perf_counter()
                qin = quantize_inputs(eval_x, qio["input"])
                t_q = (time.perf_counter() - t0) / len(qin) * 1000
                inputs = {common.INPUT_NAME: qin}
            else:
                inputs = {common.INPUT_NAME: eval_x}
            outputs = orch.step(name, "inference", model=target, device=device, inputs=inputs,
                                name=f"cb_mnv2_{name}_infer")
            oname, vals = select_output(outputs, args.output_name)
            if name == "qnn_int8_qio":
                t0 = time.perf_counter()
                logits, form = interpret_qio_output(vals, len(eval_ids), qio["output"])
                t_dq = (time.perf_counter() - t0) / len(logits) * 1000
                print(f"     qio output form: {form}")
                row["qio_output_form"] = form
                q = np.round(logits / qio["output"]["scale"] + qio["output"]["zero_point"])
                row["qio_params"] = qio
                row["host_conversion_ms_per_image"] = {"quantize_input": t_q, "dequantize_output": t_dq}
                if row.get("inference_ms") is not None:
                    row["component_sum_ms"] = {
                        "value": row["inference_ms"] + t_q + t_dq,
                        "boundary": "AI Hub on-device inference estimate + host-side (M3) quantize/dequantize per "
                                    "image. Not a measured on-device end-to-end latency; phone-side conversion "
                                    "cost will differ."}
                row["output_saturation_pct"] = float(np.isin(q, [q.min(), q.max()]).mean() * 100) \
                    if q.size else None
            else:
                logits = stack_outputs(vals, len(eval_ids))
            row["output_name"] = oname
            atomic_save_npy(run.path("profiles", f"aihub_{name}_logits.npy"), logits.astype(np.float32))
            logits_by[name] = logits
            row["accuracy"] = paired_compare(ref, logits, eval_y, non_inferiority_margin_pp=margin_pp)
            row["per_sample_predictions"] = {i: int(p) for i, p in zip(eval_ids, logits.argmax(1))}
            row["status"] = "complete"
            ledger.set_variant_status(name, "complete")
            a = row["accuracy"]
            print(f"  -> {name}: {row.get('inference_ms')} ms, top1 {a['cand_top1']:.2f}% "
                  f"(fp32 {a['base_top1']:.2f}%), delta CI {a['delta_ci95_pp']}, agree {a['prediction_agreement_pct']:.1f}%")
        except StepFailure as f:
            row["status"] = "failed"
            row["failure"] = f.to_dict()
            out["failures"].append(f.to_dict())
            ledger.set_variant_status(name, "failed", f.to_dict())
            print(f"  -> {name} FAILED: {f}")
        out["variants"][name] = row

    if "qnn_int8" in logits_by and "qnn_int8_qio" in logits_by:
        a, b = logits_by["qnn_int8"], logits_by["qnn_int8_qio"]
        step = qio["output"]["scale"]
        out["qio_vs_float_io"] = {
            "top1_agreement_pct": float((a.argmax(1) == b.argmax(1)).mean() * 100),
            "max_abs_diff": float(np.abs(a - b).max()),
            "max_diff_in_output_steps": float(np.abs(a - b).max() / step),
            "interpretation": "same quantized weights; differences should be within ~1 output step "
                              "(float output vs 8-bit output rounding). Larger gaps mean the I/O "
                              "parameters or layout differ from what was assumed."}

    out["jobs"] = {v: {k: r.get("url") for k, r in steps.items() if not k.startswith("_")}
                   for v, steps in ledger.data["variants"].items()}
    done = [v for v in args.variants if out["variants"].get(v, {}).get("status") == "complete"]
    status = "complete" if len(done) == len(args.variants) else ("failed" if not done else "incomplete")
    common.save_result(common.result_name("stage5_aihub", args.split), out, status=status, failures=out["failures"])


if __name__ == "__main__":
    main()
