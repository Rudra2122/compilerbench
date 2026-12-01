"""On-device LLM performance, quality and energy on Apple Silicon.

    python -m workloads.llm.bench                                  # configs/llm_models.json, MLX + Ollama
    sudo -E python -m workloads.llm.bench --energy                 # + powermetrics energy per token
    python -m workloads.llm.bench --models qwen05_mlx_bf16 qwen05_mlx_4bit --prompt-lens 128 1024

For each model:
  * load time and resident weight bytes
  * for each prompt length: TTFT, prefill tokens/s, decode tokens/s, inter-token latency
    p50/p90 (MLX), repeated --reps times with models interleaved per round
  * decode memory-bandwidth utilization: every decode step reads all weights (plus the KV
    cache), so  achieved GB/s = (weight_bytes + kv_bytes_per_token) * decode_tps.  Reported
    against the MEASURED GPU read bandwidth (MLX reduction over 1 GiB; decode runs on the GPU),
    the CPU-thread peak from kernels/cb_bandwidth_peak (--bandwidth-json), and the 102.4 GB/s
    datasheet figure. The first M3 run compared GPU decode with the CPU-thread peak and got
    102-123%: the reference was wrong, not the decode.
  * quality (MLX): perplexity on a fixed WikiText-2 test slice, and greedy-token agreement
    with the bf16 model on fixed prompts, so a quantized model's speed is never quoted
    without its quality cost
  * energy (with --energy and root): SoC energy per generated token, gross and idle-adjusted

Results go to runs/llm/<run_id>/ with a manifest (hardware, versions, model ids,
revision info), written atomically.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "llm_models.json"
WIKITEXT_URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
                "wikitext-2-raw-v1/test-00000-of-00001.parquet")
THEORETICAL_M3_GBS = 102.4   # LPDDR5-6400, 128-bit bus


def kv_bytes_per_token(cfg: dict, context: int) -> int | None:
    """Bytes of KV cache read per decode step at a given context length (fp16 cache)."""
    try:
        L, kvh, hd = cfg["num_hidden_layers"], cfg.get("num_key_value_heads", cfg["num_attention_heads"]), \
            cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    except (KeyError, TypeError):
        return None
    return int(2 * L * kvh * hd * context * 2)


def measure_gpu_read_peak(gib: float = 1.0, reps: int = 10) -> dict | None:
    """Sustained GPU read bandwidth, measured with MLX: best of `reps` full reductions of a
    `gib` GiB float32 array (much larger than the SLC). MLX and Ollama both decode on the GPU
    (Metal), and the GPU reaches a higher read bandwidth than CPU threads on the same SoC,
    so decode GB/s is compared with this number, not with the CPU-thread peak from
    kernels/cb_bandwidth_peak. Returns None without MLX."""
    try:
        import mlx.core as mx
    except Exception:
        return None
    n = int(gib * (1 << 30) // 4)
    a = mx.random.uniform(shape=(n,), dtype=mx.float32)
    mx.eval(a)
    for _ in range(2):
        mx.eval(mx.sum(a))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(mx.sum(a))
        ts.append(time.perf_counter() - t0)
    del a
    return {"gbs": n * 4 / min(ts) / 1e9, "gbs_median": n * 4 / float(np.median(ts)) / 1e9,
            "bytes": n * 4, "reps": reps, "method": "mlx.sum over a float32 array, best of reps"}


def bandwidth_utilization(weight_bytes, kv_bytes, decode_tps, measured_peak_gbs=None, theoretical_gbs=THEORETICAL_M3_GBS,
                          cpu_peak_gbs=None):
    """measured_peak_gbs: the peak of the agent that runs decode (GPU for MLX/Ollama)."""
    if not weight_bytes or not decode_tps:
        return None
    per_tok = weight_bytes + (kv_bytes or 0)
    gbs = per_tok * decode_tps / 1e9
    return {"bytes_per_token": per_tok, "achieved_gbs": gbs,
            "pct_of_measured_peak": 100 * gbs / measured_peak_gbs if measured_peak_gbs else None,
            "pct_of_cpu_thread_peak": 100 * gbs / cpu_peak_gbs if cpu_peak_gbs else None,
            "pct_of_theoretical": 100 * gbs / theoretical_gbs if theoretical_gbs else None,
            "note": "lower bound on traffic: activations, embedding gathers and cache effects are not counted"}


def token_agreement(a: list[int], b: list[int]) -> dict:
    n = min(len(a), len(b))
    first_div = next((i for i in range(n) if a[i] != b[i]), n)
    return {"compared": n, "match_frac": sum(x == y for x, y in zip(a, b)) / n if n else None,
            "identical_prefix_tokens": first_div}


def load_text(cache_dir: Path) -> str:
    """WikiText-2 raw test split (CC BY-SA), downloaded at runtime and pinned by sha256 (trust on first use)."""
    from orchestration.atomic import atomic_write_json, sha256_file
    p = cache_dir / "wikitext2_test.parquet"
    lock_path = ROOT / "configs" / "dataset_lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    if not p.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        with urllib_open(WIKITEXT_URL) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(p)
    sha = sha256_file(p)
    rec = lock.get("wikitext2_test.parquet", {})
    if rec.get("sha256") and rec["sha256"] != sha:
        raise RuntimeError(f"{p}: sha256 {sha} != pinned {rec['sha256']}")
    if not rec.get("sha256"):
        lock["wikitext2_test.parquet"] = {"url": WIKITEXT_URL, "sha256": sha, "note": "trust-on-first-use"}
        atomic_write_json(lock_path, lock)
    import pandas as pd
    return "".join(pd.read_parquet(p)["text"].tolist())


def urllib_open(url, timeout=120):
    import urllib.request
    return urllib.request.urlopen(url, timeout=timeout)


def make_backend(kind):
    if kind == "mlx":
        from workloads.llm.backends import MLXBackend
        return MLXBackend()
    if kind == "ollama":
        from workloads.llm.backends import OllamaBackend
        return OllamaBackend()
    raise ValueError(kind)


def prompt_for(backend, text: str, n_tokens: int, offset: int):
    """A prompt of exactly n_tokens (MLX) or approximately n_tokens words (Ollama) from the text."""
    if backend.name == "mlx":
        ids = backend.tokenize(text[offset:offset + n_tokens * 12])
        if len(ids) < n_tokens:
            raise RuntimeError("text too short for prompt")
        return ids[:n_tokens]
    words = text[offset:].split()
    return " ".join(words[: int(n_tokens * 0.75)])   # ~1.33 tokens/word; actual count comes back from the server


def main(argv=None):
    from orchestration.atomic import atomic_write_json
    from orchestration.runs import git_state, hardware_info, runtime_versions

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="ids from configs/llm_models.json (default: all enabled)")
    ap.add_argument("--prompt-lens", nargs="*", type=int, default=[128, 1024])
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ppl-tokens", type=int, default=8192)
    ap.add_argument("--bandwidth-json", type=Path, default=ROOT / "build" / "bandwidth_peak.json")
    ap.add_argument("--energy", action="store_true")
    ap.add_argument("--energy-tokens", type=int, default=512)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--text-file", type=Path, default=None, help="use this text instead of downloading WikiText-2")
    args = ap.parse_args(argv)

    cfg = json.loads(args.config.read_text())
    models = [m for m in cfg["models"] if (m["id"] in args.models if args.models else m.get("enabled", True))]
    if not models:
        raise SystemExit("no models selected")
    cpu_peak = None
    if args.bandwidth_json.exists():
        cpu_peak = json.loads(args.bandwidth_json.read_text())["measured_peak_gbs"]["read"]
    gpu = measure_gpu_read_peak()
    peak = gpu["gbs"] if gpu else None
    print(f"[llm] measured read peak: GPU {peak or 0:.1f} GB/s (MLX), CPU threads {cpu_peak or 0:.1f} GB/s, "
          f"datasheet {THEORETICAL_M3_GBS} GB/s")
    if peak is None:
        print("[llm] MLX unavailable: % of measured peak omitted (the CPU-thread peak is not the right reference)")
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out_dir = ROOT / "runs" / "llm" / run_id
    out_dir.mkdir(parents=True)
    commit, dirty = git_state(ROOT)
    manifest = {"run_id": run_id, "git_commit": commit, "git_dirty": dirty, "hardware": hardware_info(),
                "runtime_versions": runtime_versions(), "args": {k: str(v) for k, v in vars(args).items()},
                "models": models, "measured_read_peak_gbs": peak, "gpu_read_peak": gpu,
                "cpu_thread_read_peak_gbs": cpu_peak}
    for pkg in ("mlx", "mlx-lm", "pandas"):
        try:
            from importlib.metadata import version
            manifest["runtime_versions"][pkg] = version(pkg)
        except Exception:
            pass
    atomic_write_json(out_dir / "manifest.json", manifest)

    text = args.text_file.read_text() if args.text_file else load_text(ROOT / "data" / "llm")
    manifest["text_source"] = str(args.text_file) if args.text_file else WIKITEXT_URL
    atomic_write_json(out_dir / "manifest.json", manifest)
    results = {m["id"]: {"spec": m, "runs": {}, "errors": []} for m in models}
    backends = {}
    for m in models:
        try:
            b = make_backend(m["backend"])
            info = b.load(m["model"])
            backends[m["id"]] = b
            results[m["id"]]["load"] = vars(info)
            print(f"[llm] loaded {m['id']} in {info.load_s:.1f}s, {info.weight_bytes / 1e9 if info.weight_bytes else 0:.2f} GB")
        except Exception as e:
            results[m["id"]]["errors"].append(f"load: {type(e).__name__}: {e}")
            print(f"[llm] {m['id']} unavailable: {e}")

    # Warm-up: one short generation per model before anything is timed. The first call compiles and
    # caches GPU kernels for that model's shapes and dtypes. Without it, a --reps 1 run (the energy
    # runs) times the cold call: on the first M3 run bf16 and Llama-1B decoded 2-3x slower there,
    # and llm_conditions ruled out root, the powermetrics sampler and co-resident models as the cause.
    for mid, b in backends.items():
        try:
            g = b.generate(prompt_for(b, text, 32, offset=500), 32)
            results[mid]["cold_first_call"] = {"decode_tps": g.decode_tps, "ttft_s": g.ttft_s}
        except Exception as e:
            results[mid]["errors"].append(f"warm-up: {type(e).__name__}: {e}")
    print("[llm] cold first-call decode (excluded from results): " + ", ".join(
        f"{mid} {(results[mid].get('cold_first_call') or {}).get('decode_tps') or 0:.1f} tok/s" for mid in backends))

    rng = random.Random(0)
    for L in args.prompt_lens:
        for rep in range(args.reps):
            order = list(backends)
            rng.shuffle(order)                   # interleave models within each round
            for mid in order:
                b = backends[mid]
                try:
                    g = b.generate(prompt_for(b, text, L, offset=1000 * rep), args.gen_tokens)
                except Exception as e:
                    results[mid]["errors"].append(f"generate L={L}: {type(e).__name__}: {e}")
                    continue
                rec = results[mid]["runs"].setdefault(str(L), [])
                itl = np.diff(g.token_times_s).tolist() if len(g.token_times_s) > 1 else []
                rec.append({"prompt_tokens": g.prompt_tokens, "generated": g.generated_tokens, "ttft_s": g.ttft_s,
                            "prefill_tps": g.prefill_tps, "decode_tps": g.decode_tps,
                            "itl_p50_ms": float(np.median(itl) * 1000) if itl else None,
                            "itl_p90_ms": float(np.quantile(itl, 0.9) * 1000) if itl else None,
                            "peak_memory_bytes": g.peak_memory_bytes, "boundary": g.boundary,
                            "token_ids": g.token_ids[:64] if g.token_ids else None})
        print(f"[llm] prompt {L}: " + ", ".join(
            f"{mid} {np.median([r['decode_tps'] for r in results[mid]['runs'].get(str(L), []) if r['decode_tps']] or [0]):.1f} tok/s"
            for mid in backends))

    # summaries + bandwidth
    for mid, r in results.items():
        spec = r["spec"]
        weight_bytes = (r.get("load") or {}).get("weight_bytes")
        r["summary"] = {}
        for L, runs in r["runs"].items():
            dec = [x["decode_tps"] for x in runs if x["decode_tps"]]
            pre = [x["prefill_tps"] for x in runs if x["prefill_tps"]]
            ttft = [x["ttft_s"] for x in runs]
            med_dec = float(np.median(dec)) if dec else None
            kv = kv_bytes_per_token(spec.get("arch", {}), int(L) + args.gen_tokens // 2)
            r["summary"][L] = {"n": len(runs), "decode_tps_p50": med_dec,
                               "decode_tps_range": [float(min(dec)), float(max(dec))] if dec else None,
                               "prefill_tps_p50": float(np.median(pre)) if pre else None,
                               "ttft_ms_p50": float(np.median(ttft) * 1000) if ttft else None,
                               "bandwidth": bandwidth_utilization(weight_bytes, kv, med_dec, peak,
                                                                  cpu_peak_gbs=cpu_peak)}

    # quality: perplexity and agreement with the reference model of the same family
    for mid, b in backends.items():
        spec = results[mid]["spec"]
        if b.name == "mlx":
            try:
                ids = b.tokenize(text[:args.ppl_tokens * 6])[:args.ppl_tokens]
                results[mid]["perplexity"] = {"value": b.perplexity(ids), "tokens": len(ids), "window": 512,
                                              "text": "WikiText-2 raw test, first tokens"}
            except Exception as e:
                results[mid]["errors"].append(f"perplexity: {e}")
    for mid in backends:
        ref = results[mid]["spec"].get("reference")
        if ref and ref in results and ref != mid:
            pairs = []
            for L in results[mid]["runs"]:
                for a, c in zip(results[ref]["runs"].get(L, []), results[mid]["runs"][L]):
                    if a.get("token_ids") and c.get("token_ids"):
                        pairs.append(token_agreement(a["token_ids"], c["token_ids"]))
            if pairs:
                results[mid]["agreement_vs_reference"] = {
                    "reference": ref, "pairs": len(pairs),
                    "mean_match_frac": float(np.mean([p["match_frac"] for p in pairs])),
                    "median_identical_prefix": float(np.median([p["identical_prefix_tokens"] for p in pairs]))}

    # energy per token (SoC-level)
    if args.energy:
        from telemetry.energy import TelemetrySession
        with TelemetrySession.default() as ts:
            idle = ts.measure_idle(15)
            for mid, b in backends.items():
                with ts.window() as w:
                    g = b.generate(prompt_for(b, text, 128, offset=99_000), args.energy_tokens)
                rep = ts.report(w, g.generated_tokens, idle)
                e = rep["energy"]["metrics"].get("power.combined_w", {})
                results[mid]["energy"] = {"tokens": g.generated_tokens, "report": rep["energy"],
                                          "collectors": rep["collectors"],
                                          "gross_mj_per_token": e.get("gross_mj_per_inference"),
                                          "incremental_mj_per_token": e.get("incremental_mj_per_inference"),
                                          "coverage": e.get("coverage")}
                time.sleep(5)

    for r in results.values():
        for runs in r["runs"].values():
            for x in runs:
                x.pop("token_ids", None)
    status = "complete" if all(not r["errors"] for r in results.values()) else "incomplete"
    atomic_write_json(out_dir / "results.json", {"status": status, "results": results})
    print(f"[llm] {status}: {out_dir / 'results.json'}")
    for mid, r in results.items():
        s = r.get("summary", {}).get(str(args.prompt_lens[0]), {})
        bw = s.get("bandwidth") or {}
        print(f"  {mid:24s} decode {s.get('decode_tps_p50') or 0:7.1f} tok/s  "
              f"BW {bw.get('achieved_gbs') or 0:5.1f} GB/s ({bw.get('pct_of_measured_peak') or 0:4.0f}% of GPU peak, {bw.get('pct_of_theoretical') or 0:3.0f}% of datasheet)  "
              f"ppl {((r.get('perplexity') or {}).get('value') or float('nan')):.2f}  "
              f"energy {(r.get('energy') or {}).get('gross_mj_per_token') or '-'} mJ/tok")
    return out_dir


if __name__ == "__main__":
    main()
