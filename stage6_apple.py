"""Stage 6: Apple Silicon deployment with Core ML, plus power/energy telemetry.

Variants (same MobileNetV2, same dev images as every other stage):
  coreml_fp32_cpu   compute_precision FLOAT32, compute_units CPU_ONLY
  coreml_fp16_cpu   FLOAT16, CPU_ONLY
  coreml_fp16_gpu   FLOAT16, CPU_AND_GPU
  coreml_fp16_ane   FLOAT16, CPU_AND_NE
  coreml_fp16_all   FLOAT16, ALL
  coreml_w8_all     FLOAT16 activations, int8 linear-quantized weights, ALL

What is and is not claimed:
  * `compute_units` is a *request*. Core ML may run any op elsewhere. Placement is
    taken from MLComputePlan (coremltools >= 8, macOS >= 14.4): per-op *preferred*
    device and estimated cost share. That is Core ML's plan, not a hardware trace;
    a hardware trace needs Instruments (Core ML template), which is documented in
    docs/BENCHMARK_METHODOLOGY.md but not automated here.
  * Energy uses powermetrics (needs root). Without it the energy fields say
    unavailable; nothing is estimated.
  * Accuracy is checked with the fp32_backend_lowering (fp32) or fp16_execution
    (fp16/w8) contract against the run's fp32 reference, by sample ID.

    python stage6_apple.py                        # all variants, latency + accuracy
    sudo -E python stage6_apple.py --energy-s 30  # + 30 s sustained window per variant with powermetrics
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import common
from benchmarks.harness import BenchConfig, measure
from orchestration.dataset import validate_count
from validation.contracts import evaluate_contract, promotion_status

VARIANTS = {
    "coreml_fp32_cpu": ("FLOAT32", "CPU_ONLY", None),
    "coreml_fp16_cpu": ("FLOAT16", "CPU_ONLY", None),
    "coreml_fp16_gpu": ("FLOAT16", "CPU_AND_GPU", None),
    "coreml_fp16_ane": ("FLOAT16", "CPU_AND_NE", None),
    "coreml_fp16_all": ("FLOAT16", "ALL", None),
    "coreml_w8_all": ("FLOAT16", "ALL", "int8_weights"),
}


def convert(model, precision: str, weights: str | None, path: str):
    import coremltools as ct
    import torch
    x = torch.from_numpy(common.example_input())
    traced = torch.jit.trace(model, x)
    ml = ct.convert(traced, inputs=[ct.TensorType(name=common.INPUT_NAME, shape=common.INPUT_SHAPE)],
                    outputs=[ct.TensorType(name=common.OUTPUT_NAME)], convert_to="mlprogram",
                    compute_precision=getattr(ct.precision, precision), minimum_deployment_target=ct.target.macOS14)
    if weights == "int8_weights":
        from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights
        ml = linear_quantize_weights(ml, OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric")))
    ml.save(path)
    return path


def placement(path: str, units: str) -> dict:
    """Per-op preferred compute device and estimated cost share from MLComputePlan."""
    try:
        import coremltools as ct
        from coremltools.models.compute_plan import MLComputePlan
        m = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, units))
        plan = MLComputePlan.load_from_path(path=m.get_compiled_model_path(), compute_units=getattr(ct.ComputeUnit, units))
        prog = plan.model_structure.program
        if prog is None:
            return {"status": "unavailable", "reason": "not an ML program"}
        counts, cost = {}, {}
        for fn in prog.functions.values():
            for op in fn.block.operations:
                use = plan.get_compute_device_usage_for_mlprogram_operation(op)
                dev = type(use.preferred_compute_device).__name__ if use else "unknown"
                c = plan.get_estimated_cost_for_mlprogram_operation(op)
                counts[dev] = counts.get(dev, 0) + 1
                cost[dev] = cost.get(dev, 0.0) + (c.weight if c else 0.0)
        total = sum(cost.values()) or 1.0
        share = {k: v / total for k, v in cost.items()}
        return {"status": "ok", "source": "MLComputePlan (preferred device, Core ML's plan, not a hardware trace)",
                "op_count_by_device": counts, "estimated_cost_share": share,
                "summary": ", ".join(f"{k.replace('ML', '').replace('ComputeDevice', '')} {v:.0%}" for k, v in share.items())}
    except Exception as e:
        return {"status": "unavailable", "reason": f"{type(e).__name__}: {e}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--split", default="dev", choices=["dev", "test", "eval", "holdout"])
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--energy-s", type=float, default=0, help="sustained window per variant with power telemetry")
    ap.add_argument("--idle-s", type=float, default=10)
    ap.add_argument("--convert-only", action="store_true", help="conversion + placement only (works off macOS)")
    args = ap.parse_args(argv)
    validate_count("--eval-limit", args.eval_limit)
    bad = set(args.variants) - set(VARIANTS)
    if bad:
        raise SystemExit(f"unknown variants {sorted(bad)}")

    run = common.run()
    run.load_stage_result("stage2a_onnx")
    model = common.get_model()
    common.verify_model(model)
    can_predict = sys.platform == "darwin" and not args.convert_only
    pool = common.bench_inputs(32)
    rows, failures = {}, []

    ts = None
    if args.energy_s and can_predict:
        from telemetry.energy import TelemetrySession
        ts = TelemetrySession.default().__enter__()
        idle = ts.measure_idle(args.idle_s)
    # the fp16 contract compares accelerator drift with fp16-on-CPU drift: evaluate that variant first
    fp16_names = [n for n in args.variants if VARIANTS[n][0] == "FLOAT16" and not VARIANTS[n][2]]
    if fp16_names and "coreml_fp16_cpu" not in args.variants:
        args.variants = ["coreml_fp16_cpu"] + list(args.variants)
    if "coreml_fp16_cpu" in args.variants:
        args.variants = ["coreml_fp16_cpu"] + [n for n in args.variants if n != "coreml_fp16_cpu"]
    fp16_envelope = None
    for name in args.variants:
        prec, units, weights = VARIANTS[name]
        row = {"compute_precision": prec, "compute_units": units, "weights": weights or "float"}
        try:
            path = convert(model, prec, weights, run.art(f"{name}.mlpackage"))
            row["placement"] = placement(path, units) if sys.platform == "darwin" else \
                {"status": "unavailable", "reason": "MLComputePlan needs macOS"}
            if not can_predict:
                row["status"] = "converted_only"
                rows[name] = row
                continue
            import coremltools as ct
            m = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, units))
            fn = lambda x: m.predict({common.INPUT_NAME: x})[common.OUTPUT_NAME]
            res, logits, ids = common.evaluate(fn, split=args.split, limit=args.eval_limit)
            ref = common.reference_logits(args.split, ids)
            contract = ("fp32_backend_lowering" if prec == "FLOAT32" and not weights
                        else "weight_quantization" if weights else "fp16_execution")
            c = evaluate_contract(contract, name, cand_logits=logits, ref_logits=ref, cand_ids=ids, ref_ids=ids,
                                  labels=None, ref_top1=res["vs_fp32"]["base_top1"], cand_top1=res["vs_fp32"]["cand_top1"],
                                  paired=res["vs_fp32"], fp16_envelope=fp16_envelope,
                                  defines_envelope=(name == "coreml_fp16_cpu"))
            if name == "coreml_fp16_cpu":
                fp16_envelope = res["logit_max_abs_diff"]
                row["fp16_envelope_logit_drift"] = fp16_envelope
            t_load0 = time.perf_counter()
            ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, units))
            row["load_s"] = time.perf_counter() - t_load0
            lat = measure(fn, pool, BenchConfig(iters=args.iters, sessions=args.sessions, input_mode="pool"))
            row.update({**res, "contract": c.to_dict(), "promotion": promotion_status([c]), "latency": lat,
                        "status": "complete"})
            if ts is not None:
                with ts.window() as w:
                    t_end = time.monotonic() + args.energy_s
                    n = 0
                    while time.monotonic() < t_end:
                        fn(pool[n % len(pool)])
                        n += 1
                row["energy"] = ts.report(w, n, idle)
            print(f"  {name:16s} top1 {res['top1']:.2f}% agree {res['top1_agreement_vs_fp32']:.2f}% "
                  f"p50 {lat['p50_ms']:.3f} ms  {c.describe()}  placement: {row['placement'].get('summary', row['placement'].get('reason'))}")
        except Exception as e:
            row["status"] = "failed"
            row["error"] = f"{type(e).__name__}: {e}"
            failures.append(f"{name}: {row['error']}")
            print(f"  {name} FAILED: {row['error']}")
        rows[name] = row
    if ts is not None:
        ts.__exit__(None, None, None)
    done = [n for n, r in rows.items() if r.get("status") == "complete"]
    status = "complete" if len(done) == len(rows) else ("incomplete" if done else "failed")
    if not can_predict:
        status = "incomplete"
        failures.append("prediction not run (not macOS or --convert-only)")
    common.save_result(common.result_name("stage6_apple", args.split), {"split": args.split, "variants": rows,
                                        "energy_window_s": args.energy_s or None}, status=status, failures=failures)


if __name__ == "__main__":
    main()
