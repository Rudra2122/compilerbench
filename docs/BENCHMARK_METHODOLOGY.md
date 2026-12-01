# Benchmark methodology

## Runs and identity

A run (`runs/<mode>/<run_id>/manifest.json`) fixes: git commit and dirty flag, model
sha256 (every parameter and buffer), dataset sha256 (cache generation manifest),
preprocessing sha256 (spec + source + Pillow version), hardware (chip, P/E cores,
memory, AC power) and runtime versions. Every stage verifies the identity before
using an artifact; references are aligned by sample ID; results are stamped with
the identity hash and their own sha256 is recorded in the manifest.

## Data splits

| Split | Source | Size | Used for |
|---|---|---|---|
| calib | Imagenette train, class-balanced | `--n-calib` (256 default) | activation ranges only |
| dev | half of Imagenette val, by hash of sample ID | ~1,962 | every selection decision |
| test | other half of val | ~1,963 | once, final, with `CB_FINAL_EVAL=1`; every access logged |
| holdout | ImageNetV2 (all three variants, 10 classes, exact duplicates removed) | ~300 | the independent final evaluation, same lock and log |
| qat_train | Imagenette train minus calibration images | 200/class | QAT fine-tuning only |

Calibration sampling and eval ordering use independent RNG streams; dev/test
membership depends only on the sample ID. The test split was seen by V2's
selection process, which the manifest records.

## Latency

* Harness: `benchmarks/harness.py`. Warmup until the rolling median stabilizes (recorded), raw samples kept in order with monotonic timestamps, 3 sessions by default, inputs cycled from 32 real calibration images.
* Variants are timed **interleaved**: each round runs every variant in a fresh random order, so thermal drift and background load are spread over all variants.
* Reported: p50 with a moving-block bootstrap 95% CI, p90, p95; **p99 only with ≥ 1,000 samples**; drift (first vs last decile, slope); between-session spread.
* Boundary: Python call to the runtime, batch 1. `benchmarks.harness.boundaries` times preprocess / quantize / run / dequantize / postprocess separately when the end-to-end number matters (quantized I/O).
* Threads: ORT at 1 thread and ORT default; ExecuTorch's threadpool size is recorded. Cross-runtime comparisons are labelled with their thread counts; there is no "equal threads" claim unless both were set to the same number.
* Throughput is completed requests / wall time (`benchmarks/load.py`), never 1 / median latency. Concurrency separates queue time from service time.

## Speedups

Every speedup names its baseline and mechanism. ExecuTorch: delegation (portable fp32 → XNNPACK fp32), precision (XNNPACK fp32 → int8, same backend), and combined (labelled as mixing both). An int8 speedup is marked as not validated if the int8 lowering contract failed.

## Correctness contracts

`configs/validation_policy.json`, applied by `validation/contracts.py`. Failed contract → stage `failed` or variant `failed_validation`; such variants are shown but not promoted.

| Contract | Threshold | Why this value |
|---|---|---|
| fp32_export, fp32_backend_lowering | max \|Δlogit\| ≤ 1e-3, 100% argmax agreement | V2 measured 5.5e-5 (ORT) and 6e-5 (ExecuTorch); float reassociation over 52 layers stays ~1e-5 relative to logits of magnitude ~10. 1e-3 is ~20x headroom and still catches a wrong op. |
| fp16_execution | max \|Δlogit\| ≤ 0.1, ≥ 99% agreement | fp16 has ~3 decimal digits; 0.1 on logits of ~10–20 is ~1% relative. To be tightened after the first M3 Core ML run. |
| int8_quantization | top-1 drop ≤ 1.0 pp and lower 95% CI bound of the paired delta > −1.0 pp | 1 pp is the usual PTQ acceptance bar for classification; the CI condition stops "equal point accuracy at n=200" from passing. |
| int8_backend_lowering | ≥ 99% agreement with its own reference, or every disagreement explained (operator probes pass and all disagreements are near-ties within measured rounding noise) | Lowering should not add model-level change beyond rounding; unexplained flips block promotion. |

## Statistics

Paired comparisons (same sample IDs): bootstrap CI of the accuracy delta, exact McNemar test, correct→incorrect / incorrect→correct counts, margin distributions. `validation/accuracy_stats.required_n_for_ci_halfwidth` sizes on-device evaluation (≈2,100 images for ±1.8 pp at 78%).

## Power and energy

* Source: `powermetrics --samplers cpu_power,gpu_power,thermal -f plist`, 200 ms. Needs root: run with `sudo -E`, or add `/etc/sudoers.d/powermetrics` with `<user> ALL=(root) NOPASSWD: /usr/bin/powermetrics`. Without it, energy fields read "unavailable" with the reason.
* Each sample is an average over its interval; energy is Σ P_i × overlap(interval_i, window). Uncovered time is reported as coverage < 1, never extrapolated. Results with coverage < 0.95 are not ingested.
* Gross energy and baseline-adjusted (idle-subtracted) energy are reported separately. Both are SoC-level, not per-process.
* Sustained runs record AC power, initial thermal pressure and user-supplied ambient temperature. A throughput drop is only called throttling if cluster frequency or `CPU_Speed_Limit` fell in the same windows.

## On-device LLM

* Backends: MLX (in-process; timed around each streamed token) and Ollama (server-side ns durations). Boundaries are recorded per result and never mixed in one ratio.
* Per model and prompt length: TTFT, prefill tok/s, decode tok/s, inter-token latency p50/p90, 5 repetitions with models interleaved per round.
* Quality: perplexity on a fixed WikiText-2 test slice (sha256-pinned), greedy-token agreement with the bf16 model on the same prompts. A quantized model's speed is never quoted without its quality cost.
* Bandwidth: decode reads all weights per token, so achieved GB/s = (resident weight bytes + KV bytes) × decode tok/s, reported against the measured sustained read peak from `cb_bandwidth_peak` and separately against the 102.4 GB/s datasheet. It is a lower bound on real traffic.
* Energy: powermetrics around a fixed generation, gross and idle-adjusted mJ per token.

## Placement

ExecuTorch: delegated vs non-delegated op counts (counts, not time share). AI Hub: per-layer compute unit and, where the profile reports per-layer time, time share by unit. Core ML: MLComputePlan preferred device and estimated cost share per op. None of these is a hardware trace; Instruments (Core ML template) is the way to confirm ANE execution and is not automated.

## Regression detection

`regression/detector.py` with `configs/regression_policy.json`: baseline and candidate must match on hardware, model, dataset and mode; runtime-version changes are reported as context. Latency verdicts use the bootstrap CI of the relative change of the quantile; a regression requires the whole CI beyond the threshold. Thresholds are raised to `noise_k × A/A noise` measured from repeated unchanged runs. Shared CI runners are used for correctness only; performance gating runs on a dedicated machine.
