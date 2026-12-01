"""Why did bf16 and Llama decode 2-3x slower in the energy runs? (open question from the first M3 run)

    python -m experiments.llm_conditions --tag user          # as your user
    sudo -E python -m experiments.llm_conditions --tag root  # same thing as root (what the energy step did)

Observation: in the --energy runs (python under sudo, powermetrics sampling every 200 ms, all five
models resident at once) qwen05_mlx_bf16 decoded at 36-43 tok/s and llama32_1b_mlx_4bit at 38-47,
against 84 and 113-119 in the normal benchmark runs; the two smaller models were unaffected.
Candidate causes, each switched on and off here with everything else fixed:

  identity     process runs as root vs as the user (run the script both ways; --tag records which)
  powermetrics the powermetrics sampler (200 ms, cpu/gpu/thermal) running during decode
  co-resident  every model in configs/llm_models.json loaded at once (the bench keeps all resident)
               vs only the model under test

For each model x condition: --reps decodes of --gen-tokens after a 128-token WikiText-2 prompt, with
conditions interleaved (A B C A B C ...) so drift and heat affect all conditions alike. Reported:
median decode tok/s per condition and the ratio to the "plain" condition. A cause is called
supported only if its ratio is below 0.8 in every rep block; anything else is reported as such.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import gc

from orchestration.atomic import atomic_write_json
from workloads.llm.bench import load_text, make_backend, prompt_for

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["qwen05_mlx_bf16", "llama32_1b_mlx_4bit", "qwen05_mlx_4bit"]   # two affected + one control


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="user | root (recorded; run the script both ways)")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "llm_models.json")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen-tokens", type=int, default=256)
    args = ap.parse_args(argv)

    cfg = {m["id"]: m for m in json.loads(args.config.read_text())["models"]}
    text = load_text(ROOT / "data" / "llm")
    from telemetry.collectors.macos_powermetrics import PowermetricsCollector
    pm_ok, pm_why = PowermetricsCollector().probe()
    out = {"tag": args.tag, "euid": os.geteuid(), "powermetrics_available": pm_ok, "powermetrics_reason": pm_why,
           "config": {k: str(v) for k, v in vars(args).items()}, "models": {}}
    print(f"[cond] tag={args.tag} euid={os.geteuid()} powermetrics available={pm_ok} {pm_why or ''}")

    for mid in args.models:
        spec = cfg[mid]
        if spec["backend"] != "mlx":
            continue
        b = make_backend("mlx")
        b.load(spec["model"])
        prompt = prompt_for(b, text, 128, offset=55_000)
        b.generate(prompt, 32)                          # warm-up: kernels compiled, weights touched
        conds = ["plain", "powermetrics", "co_resident"] if pm_ok else ["plain", "co_resident"]
        res = {c: [] for c in conds}
        for rep in range(args.reps):
            for c in conds:
                others = []
                if c == "co_resident":       # load every other MLX model for this rep only
                    for oid, o in cfg.items():
                        if o["backend"] == "mlx" and oid != mid:
                            ob = make_backend("mlx")
                            ob.load(o["model"])
                            others.append(ob)
                pm = None
                if c == "powermetrics":
                    pm = PowermetricsCollector(0.2).start()
                    time.sleep(1.0)
                g = b.generate(prompt, args.gen_tokens)
                if pm is not None:
                    pm.stop()
                res[c].append(g.decode_tps)
                if others:                   # release them so the next plain rep is clean
                    others.clear()
                    gc.collect()
                    try:
                        import mlx.core as mx
                        mx.clear_cache()
                    except Exception:
                        pass
            print(f"[cond] {mid} rep {rep}: " + "  ".join(f"{c} {res[c][-1]:.1f}" for c in conds))
        plain = np.array(res["plain"])
        row = {"decode_tps": res, "median_tps": {c: float(np.median(v)) for c, v in res.items()}}
        row["ratio_to_plain"] = {c: float(np.median(np.array(v) / plain)) for c, v in res.items() if c != "plain"}
        row["supported_causes"] = [c for c, v in res.items()
                                   if c != "plain" and all(x / p < 0.8 for x, p in zip(v, plain))]
        out["models"][mid] = row
        print(f"[cond] {mid}: median " + ", ".join(f"{c} {v:.1f}" for c, v in row["median_tps"].items())
              + f"  -> slows decode (<0.8x in every rep): {row['supported_causes'] or 'none'}")
        del b
    dest = ROOT / "build" / f"llm_conditions_{args.tag}.json"
    atomic_write_json(dest, out)
    print(f"[cond] wrote {dest}")
    print("Compare build/llm_conditions_user.json and build/llm_conditions_root.json: if only the root run "
          "is slow, the cause is running the model as root; if both are slow under 'powermetrics', it is the sampler.")


if __name__ == "__main__":
    main()
