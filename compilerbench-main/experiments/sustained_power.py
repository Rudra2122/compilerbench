"""Sustained-load power, thermal and throughput experiment (roadmap §21-§22).

    sudo -E python -m experiments.sustained_power --variant ort_static_per_channel_minmax --minutes 1 10 30

For each duration: measure an idle baseline, then run back-to-back batch-1
inference while powermetrics, process, memory and thermal collectors run on the
same monotonic clock. Per 5 s window: throughput and p50/p90 latency. Overall:
gross and baseline-adjusted energy per inference, throughput per watt, time to 5%
throughput degradation, and whether thermal pressure / cluster frequency changed
when throughput dropped (correlation is reported; it is not called "throttling"
unless frequency or the OS speed limit actually fell).

Record the conditions the result depends on: power source, ambient, and the
initial thermal state; the script records what it can query (AC power, thermal
pressure at start) and takes the rest as CLI notes.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import common
from backends.ort_session import SessionConfig, make_session
from benchmarks.load import sustained
from telemetry.energy import TelemetrySession


def load_variant(name: str):
    run = common.run()
    if name.startswith("ort_"):
        path = run.art(f"mobilenet_v2_{name[4:]}.onnx" if name != "ort_fp32" else "mobilenet_v2.onnx")
        s = make_session(path, SessionConfig(intra_op_threads=None))
        return lambda x: s.run(None, {common.INPUT_NAME: x})
    if name.startswith("et_"):
        import torch
        from executorch.extension.pybindings import portable_lib as et_rt
        buf = open(run.art(f"mobilenet_v2_{name[3:]}.pte"), "rb").read()
        m = et_rt._load_for_executorch_from_buffer(buf)
        load_variant._keep = buf      # keep program bytes alive for the module's lifetime
        return lambda x: m.forward((torch.from_numpy(x),))
    if name.startswith("coreml_"):
        import coremltools as ct
        from stage6_apple import VARIANTS
        units = VARIANTS[name][1]
        m = ct.models.MLModel(run.art(f"{name}.mlpackage"), compute_units=getattr(ct.ComputeUnit, units))
        return lambda x: m.predict({common.INPUT_NAME: x})
    raise SystemExit(f"unknown variant {name}")


def correlate(windows, series):
    """Did throughput drops coincide with thermal pressure / frequency changes?"""
    if not windows:
        return {}
    out = {}
    thr = np.array([w["throughput_rps"] for w in windows])
    mids = np.array([(w["t_start_s"] + w["t_end_s"]) / 2 for w in windows])
    for metric in [m for m in series if m.startswith(("thermal.", "freq.", "power."))]:
        pts = np.array(series[metric])
        if len(pts) < 3:
            continue
        vals = np.interp(mids, pts[:, 0], pts[:, 1])
        if np.std(vals) > 0 and np.std(thr) > 0:
            out[metric] = float(np.corrcoef(thr, vals)[0, 1])
    return {"pearson_r_throughput_vs": out,
            "note": "correlation only; throttling is claimed only if freq.* or thermal.CPU_Speed_Limit fell"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--minutes", nargs="*", type=float, default=[1])
    ap.add_argument("--idle-s", type=float, default=30)
    ap.add_argument("--window-s", type=float, default=5)
    ap.add_argument("--ambient-c", type=float, default=None, help="measured room temperature, if you have it")
    ap.add_argument("--notes", default="")
    args = ap.parse_args(argv)
    fn = load_variant(args.variant)
    pool = common.bench_inputs(32)
    for _ in range(50):
        fn(pool[0])
    runs = []
    with TelemetrySession.default() as ts:
        for minutes in args.minutes:
            idle = ts.measure_idle(args.idle_s)
            with ts.window() as w:
                res = sustained(fn, pool, minutes * 60, args.window_s)
            n = sum(x["completed"] for x in res["windows"])
            rep = ts.report(w, n, idle)
            res.update({"minutes": minutes, "completed": n, "telemetry": rep,
                        "correlation": correlate(res["windows"], rep["series"])})
            e = rep["energy"]["metrics"].get("power.combined_w", {})
            print(f"[{minutes} min] {n} inferences, degradation {res['degradation_pct']}, "
                  f"energy {e.get('gross_mj_per_inference', 'unavailable')} mJ/inf "
                  f"(coverage {e.get('coverage', 0):.2f})" if e.get("available") else
                  f"[{minutes} min] {n} inferences; power telemetry unavailable: "
                  f"{rep['collectors']['powermetrics'].get('reason')}")
            runs.append(res)
            time.sleep(5)
    hw = common.run().manifest.get("hardware", {})
    common.save_result(f"sustained_{args.variant}", {
        "variant": args.variant, "conditions": {"on_ac_power": hw.get("on_ac_power"), "ambient_c": args.ambient_c,
                                                "notes": args.notes},
        "runs": runs})


if __name__ == "__main__":
    main()
