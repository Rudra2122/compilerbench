"""Deployment behaviour on Apple Silicon beyond warm batch-1 latency (roadmap §20, §23).

    python -m experiments.deployment                 # everything, ~15-20 min on an M3
    python -m experiments.deployment --parts cold batch

Backends (same MobileNetV2 weights, same images):
  torch_cpu         PyTorch eager, fp32, CPU                       reference execution
  torch_mps_fp32    PyTorch eager on Metal (MPS), fp32             Metal-backed GPU execution
  torch_mps_fp16    PyTorch eager on Metal (MPS), fp16 weights+activations
  ort_fp32          ONNX Runtime CPU, fp32                         optimized portable baseline
  ort_int8          ONNX Runtime CPU, static per-channel INT8      the PTQ result from stage 3
  coreml_fp16_ane   Core ML, fp16, CPU_AND_NE                      Apple-native deployment

Parts:
  accuracy  top-1 and paired comparison vs the fp32 reference on --eval-limit dev images, max |Δlogit|
  warm      steady-state batch-1 latency (benchmarks.harness: stabilizing warmup, sessions, CIs)
  cold      fresh process per repeat: import, model load, first inference, warm inference, peak RSS
  batch     batch 1..16 for the backends that take a dynamic batch (PyTorch; ORT via a dynamic-batch
            re-export of the same weights). Per-sample latency and samples/s; throughput is completed
            samples / wall time, never 1 / median latency.
  conc      closed loop with 1/2/4/8 client threads (one shared model), then open-loop Poisson
            arrivals at 25-110% of the 1-worker capacity, separating queue time from service time
  leak      load / run / drop the model 20 times in one process and fit the RSS trend of the second half

MPS timing: every call ends with a device->host copy of the logits, which synchronizes the queue,
so the measured time includes the transfer. That is what an app pays, and it is stated in the result.

Not covered (stated, not hidden): memory-pressure behaviour (needs controlled pressure on an 8-16 GB
laptop and risks swapping the whole machine) and very large inputs (MobileNetV2 is fixed at 224x224).
"""
from __future__ import annotations

import argparse
import gc
import os
import platform
import time

import numpy as np

import common
from benchmarks.harness import BenchConfig, measure
from benchmarks.load import batch_scaling, closed_loop, cold_start, open_loop, repeated_load_leak_check

BACKENDS = ["torch_cpu", "torch_mps_fp32", "torch_mps_fp16", "ort_fp32", "ort_int8", "coreml_fp16_ane"]
DYNAMIC_BATCH = ["torch_cpu", "torch_mps_fp32", "torch_mps_fp16", "ort_fp32_dynamic"]
CONCURRENCY = ["ort_int8", "coreml_fp16_ane", "torch_mps_fp16"]
LEAK = ["ort_int8", "coreml_fp16_ane", "torch_mps_fp16"]


def available(backend: str) -> tuple[bool, str]:
    if backend.startswith("torch_mps"):
        import torch
        if not torch.backends.mps.is_available():
            return False, "torch.backends.mps.is_available() is False"
    if backend.startswith("coreml") and platform.system() != "Darwin":
        return False, "Core ML needs macOS"
    return True, ""


def _ort_dynamic_path() -> str:
    """Same weights as stage 2a's model, re-exported with a dynamic batch axis (stage 2a fixes batch=1)."""
    import torch
    path = common.run().art("mobilenet_v2_dynamic_batch.onnx")
    if not os.path.exists(path):
        m = common.get_model()
        torch.onnx.export(m, torch.zeros(1, 3, 224, 224), path, input_names=[common.INPUT_NAME],
                          output_names=[common.OUTPUT_NAME], opset_version=17, dynamo=False,
                          dynamic_axes={common.INPUT_NAME: {0: "n"}, common.OUTPUT_NAME: {0: "n"}})
    return path


def load(backend: str):
    """Return (model handle, fn(x: np.ndarray[N,3,224,224]) -> np.ndarray[N,1000])."""
    if backend.startswith("torch_"):
        import torch
        m = common.get_model()
        if backend == "torch_cpu":
            dev, dt = "cpu", torch.float32
        else:
            dev, dt = "mps", (torch.float16 if backend.endswith("fp16") else torch.float32)
        m = m.to(dev, dt).eval()

        def fn(x, m=m):
            with torch.inference_mode():
                return m(torch.from_numpy(x).to(dev, dt)).float().cpu().numpy()   # .cpu() synchronizes
        return m, fn
    if backend.startswith("ort_"):
        from backends.ort_session import SessionConfig, make_session
        run = common.run()
        path = {"ort_fp32": run.art("mobilenet_v2.onnx"),
                "ort_int8": run.art("mobilenet_v2_static_per_channel_minmax.onnx"),
                "ort_fp32_dynamic": _ort_dynamic_path()}[backend]
        s = make_session(path, SessionConfig(intra_op_threads=None))
        return s, (lambda x, s=s: s.run(None, {common.INPUT_NAME: x})[0])
    if backend == "coreml_fp16_ane":
        import coremltools as ct
        m = ct.models.MLModel(common.run().art("coreml_fp16_ane.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_NE)
        return m, (lambda x, m=m: m.predict({common.INPUT_NAME: x})[common.OUTPUT_NAME])
    raise ValueError(backend)


def cold_factory(backend: str):
    """Entry point for benchmarks.load.cold_start (runs in a fresh process)."""
    _, fn = load(backend)
    x = common.example_input()
    return lambda: fn(x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["accuracy", "warm", "cold", "batch", "conc", "leak"])
    ap.add_argument("--backends", nargs="+", default=BACKENDS)
    ap.add_argument("--eval-limit", type=int, default=500)
    ap.add_argument("--cold-repeats", type=int, default=5)
    ap.add_argument("--conc-seconds", type=float, default=8.0)
    ap.add_argument("--leak-cycles", type=int, default=20)
    args = ap.parse_args(argv)

    run = common.run()
    run.load_stage_result("stage2a_onnx")
    pool = common.bench_inputs(32)
    out = {"config": vars(args), "backends": {}, "notes": [
        "MPS calls end with a device->host copy of the logits (synchronizes); latency includes it",
        "throughput = completed / wall time; closed loop shares one model object across client threads",
        "not covered: memory-pressure behaviour and large inputs (see module docstring)"]}
    failures = []
    for b in args.backends:
        ok, why = available(b)
        row = out["backends"].setdefault(b, {})
        if not ok:
            row["status"] = "unavailable"; row["reason"] = why
            print(f"[deploy] {b}: unavailable ({why})")
            continue
        try:
            _, fn = load(b)
            if "accuracy" in args.parts:
                res, _, _ = common.evaluate(fn, limit=args.eval_limit)
                row["accuracy"] = {k: res[k] for k in ("top1", "top1_agreement_vs_fp32", "logit_max_abs_diff",
                                                       "logit_mean_abs_diff", "vs_fp32") if k in res}
            if "warm" in args.parts:
                lat = measure(fn, pool, BenchConfig(iters=200, sessions=2, input_mode="pool"), keep_raw=False)
                row["warm"] = {k: lat.get(k) for k in ("p50_ms", "p90_ms", "p99_ms", "p50_ci95_ms", "n", "warmup")}
            if "cold" in args.parts:
                row["cold"] = cold_start("experiments.deployment", "cold_factory", {"backend": b},
                                         repeats=args.cold_repeats, cwd=str(common.ROOT))
            a = row.get("accuracy", {})
            print(f"[deploy] {b:16s} top1 {a.get('top1', float('nan')):.2f}% agree {a.get('top1_agreement_vs_fp32', float('nan')):.1f}% "
                  f"max|dlogit| {a.get('logit_max_abs_diff', float('nan')):.3g}  warm p50 {row.get('warm', {}).get('p50_ms') or float('nan'):.3f} ms  "
                  f"cold first-inference {((row.get('cold') or {}).get('median') or {}).get('first_inference_s', float('nan')) * 1000:.0f} ms")
            row["status"] = "complete"
            del fn
            gc.collect()
        except Exception as e:
            row["status"] = "failed"; row["error"] = f"{type(e).__name__}: {e}"
            failures.append(f"{b}: {row['error']}")
            print(f"[deploy] {b} FAILED: {row['error']}")

    if "batch" in args.parts:
        out["batch_scaling"] = {}
        rng = np.random.default_rng(0)
        for b in DYNAMIC_BATCH:
            ok, why = available(b)
            if not ok:
                out["batch_scaling"][b] = {"supported": False, "reason": why}
                continue
            try:
                _, fn = load(b)
                r = batch_scaling(lambda bs, fn=fn: fn,
                                  lambda bs: rng.standard_normal((bs, 3, 224, 224)).astype(np.float32),
                                  batch_sizes=(1, 2, 4, 8, 16), iters=60, warmup_iters=10)
                out["batch_scaling"][b] = r
                print(f"[deploy] batch {b:18s} " + "  ".join(
                    f"bs{k}: {v['throughput_samples_per_s']:.0f}/s" for k, v in r.items() if v.get("supported")))
            except Exception as e:
                out["batch_scaling"][b] = {"error": f"{type(e).__name__}: {e}"}
                failures.append(f"batch {b}: {e}")

    if "conc" in args.parts:
        out["concurrency"] = {}
        for b in CONCURRENCY:
            ok, why = available(b)
            if not ok or b not in args.backends:
                continue
            try:
                _, fn = load(b)
                closed = {w: closed_loop(fn, pool, workers=w, duration_s=args.conc_seconds) for w in (1, 2, 4, 8)}
                cap = closed[1]["throughput_rps"]
                opened = {f"{int(f * 100)}pct": open_loop(fn, pool, rate_rps=f * cap, workers=1,
                                                          duration_s=args.conc_seconds)
                          for f in (0.25, 0.5, 0.75, 0.9, 1.1)}
                out["concurrency"][b] = {"closed_loop": closed, "open_loop": opened, "capacity_1worker_rps": cap}
                print(f"[deploy] conc  {b:16s} closed " + "  ".join(
                    f"{w}w {r['throughput_rps']:.0f}/s p50 {r.get('service', {}).get('p50_ms') or 0:.2f}ms"
                    for w, r in closed.items()))
                print(f"[deploy] conc  {b:16s} open   " + "  ".join(
                    f"{k}: queue p50 {r['queue'].get('p50_ms') or 0:.2f}ms" for k, r in opened.items()))
            except Exception as e:
                out["concurrency"][b] = {"error": f"{type(e).__name__}: {e}"}
                failures.append(f"conc {b}: {e}")

    if "leak" in args.parts:
        out["leak"] = {}
        x = common.example_input()
        for b in LEAK:
            ok, why = available(b)
            if not ok or b not in args.backends:
                continue
            try:
                r = repeated_load_leak_check(lambda b=b: load(b), lambda m, x=x: m[1](x), cycles=args.leak_cycles)
                out["leak"][b] = r
                if r.get("available"):
                    print(f"[deploy] leak  {b:16s} RSS {r['rss_bytes'][0] / 2**20:.0f} -> {r['rss_bytes'][-1] / 2**20:.0f} MiB, "
                          f"second-half slope {r['second_half_slope_bytes_per_cycle'] / 2**10:.0f} KiB/cycle, "
                          f"suspected leak {r['suspected_leak']}")
            except Exception as e:
                out["leak"][b] = {"error": f"{type(e).__name__}: {e}"}
                failures.append(f"leak {b}: {e}")

    done = [b for b, r in out["backends"].items() if r.get("status") == "complete"]
    status = "complete" if not failures and done else ("incomplete" if done else "failed")
    common.save_result("deployment", out, status=status, failures=failures)


if __name__ == "__main__":
    main()
