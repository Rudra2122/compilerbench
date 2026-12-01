# Runbook: producing the V3 results on the M3

Everything in V3 was built and tested in a Linux x86_64 container (170 tests, 51/53
failure scenarios). The real numbers have to come from the MacBook Air M3 and from
AI Hub. All of that is one resumable command:

```bash
cd compilerbench
./scripts/run_m3.sh            # or: make m3
```

It asks for your password once (powermetrics needs root for the energy steps; use
`ENERGY=0` to skip them). Each step checkpoints into `build/m3/done/`, so if it stops
(lid closed, network drop, a failed step), fix the cause and rerun the same command: it
continues where it stopped. Logs are in `build/m3/logs/<step>.log`.

Before starting: plug into AC power, quit other apps, and have ~8 GB free disk.
Expect 3 to 5 hours.

## What it runs, in order

| Step | What | Time (rough) | Output |
|---|---|---|---|
| setup | venv + requirements (dev, analytics, apple: coremltools, mlx, mlx-lm) | 5 min | .venv/ |
| tests, kernels, hw_tests | test suite, C++ kernels (NEON on the M3), XNNPACK probes + Core ML placement on ARM64 | 10 min | build/ |
| data | Imagenette (330 MB) + ImageNetV2 holdout (streams ~3.8 GB, keeps ~300 images) + 2,000 QAT images | 20 min | data/cache/production |
| run_init → stage6 | the core pipeline on the dev split: export, ORT PTQ, ExecuTorch, Core ML | 30 min | runs/production/&lt;id&gt;/ |
| dyn_breakdown … q_cle | mechanism experiments and quantization analysis (sensitivity is ~105 quantizations) | 60–90 min | stage records `quant_*` |
| adaround | AdaRound, 52 layers × 1000 iterations | 20–40 min | `quant_adaround` |
| qat | QAT on CPU, 1500 steps × 32 images | 40–60 min | `quant_qat`, .pte |
| passes, bandwidth, kernels_bench | own compiler passes; measured bandwidth peak and the int8 GEMV vs it | 10 min | build/bandwidth_peak.json |
| llm_setup, llm | Ollama pull, MLX models (bf16 / 8-bit / 4-bit Qwen2.5-0.5B, Llama-3.2-1B 4-bit) | 20 min | runs/llm/&lt;id&gt;/ |
| energy_* , sustained_* | Core ML and LLM energy, 1/10/30-minute sustained runs (root) | 60 min | stage6, `sustained_*` |
| aihub_check, aihub | only if `~/.qai_hub/client.ini` exists: tiny-model quantized-I/O check, then stage 5 (500 images) | 30–60 min | `stage5_aihub` |
| final_eval | **once**: test + ImageNetV2 holdout references, then the chosen configs on both locked splits | 20 min | `*@holdout`, `*@test` |
| report, ingest, failure_matrix, evidence | publish README results, fill the metrics store, regenerate the failure matrix, draft resume lines | 2 min | docs/M3_RESULTS.md, docs/RESUME_LINES.md |

Options: `SKIP="qat aihub"`, `ONLY="llm"`, `FORCE=1` (redo everything), `QAT_DEVICE=cuda` (via `make qat` on the Colab A100).

## After it finishes

1. Read `docs/M3_RESULTS.md`. If `xnnpack_int8` shows `failed_validation`, that is a result, not a bug to hide: its `explanation` and the listed sample IDs say what is unexplained.
2. Read `docs/RESUME_LINES.md`. Every bullet there is built from a result file and cites it. Replace the CompilerBench lines on your resume with these (edit wording, never numbers). Anything listed under "Not drafted" has no evidence yet and must not be on the resume.
3. Update the M3 column in `docs/CLAIM_EVIDENCE.md`.
4. `git add -A && git commit -m "V3 results on M3" && git push`.
5. `make dashboard` → http://localhost:8765.

Do not copy numbers from `docs/evidence/*linux_x86_64*.json`; those came from a shared dev VM.

## Doing steps by hand

The same steps as Make targets: `make data`, `make run-init export quant executorch apple`,
`make analysis adaround qat cle`, `make bandwidth-peak kernels-bench`, `make llm`,
`make apple-energy llm-energy`, `make aihub`, `make final-eval`, `make report ingest`.
The locked splits are only readable with `CB_FINAL_EVAL=1`, and every read is logged in
the run's `test_access.log`.

## Noise calibration (for regression gating)

Run the core pipeline three times without changes, ingest each, then:

```bash
python -m regression.detector calibrate --db analytics/storage/metrics.sqlite --runs A1 A2 A3 --out ~/.compilerbench/noise.json
```
