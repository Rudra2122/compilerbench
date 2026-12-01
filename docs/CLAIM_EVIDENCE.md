# Claim → evidence map

Every quantitative statement about CompilerBench (README, resume, interview) must
map to a row here: the code that produces it, the command, the raw artifact, the
hardware, and its limits. A claim with no row is not supported by this repository.

Status values: **V2 measured** (from `v2_baseline/results/`, M3 + AI Hub, before
V3 validation existed); **V3 measured (dev VM)** (produced by V3 code in the
Linux x86_64 development container: method evidence, not M3 results);
**V3 measured (M3)** (run `20261130-151005-81cb89`, see docs/M3_RESULTS.md); **not supported**.

## A. Resume claims and how V3 backs them

The review found the resume describes CompilerBench as an on-device **LLM** power and
performance project with a custom memory-bandwidth kernel at ~92% of M3 peak, while the
V2 repo was a CNN quantization project. V3 adds the missing pieces as real code; the
numbers come from running them on the M3:

| Resume claim (as described in the review) | V3 implementation | Status after the M3 run |
|---|---|---|
| On-device LLM inference and power on Apple Silicon | `workloads/llm/`: MLX (bf16/8-bit/4-bit) and Ollama; TTFT, decode tok/s, perplexity on WikiText-2, decode GB/s vs a measured GPU read peak, SoC energy per token | **measured**: 8-bit 1.7x and 4-bit 2.9x faster than bf16 (10 reps over 2 runs), +23.9% perplexity at 4-bit; energy only for 8-bit vs 4-bit (47 vs 41.5 mJ/token, reproduced). bf16/Llama energy rejected (ran 2-3x slow in the energy window) |
| Custom memory-bandwidth kernel at ~92% of M3 peak | `kernels/`: NEON int8 GEMV (4096x11008) + `cb_bandwidth_peak` | **measured: 63%, not 92%.** 42.8 GB/s with 4 threads vs a measured 67.6 GB/s CPU read peak (42% of the 102.4 GB/s datasheet). The 92% line is not supported and comes off the resume |
| Power measurements | powermetrics collector, interval-aware energy, Core ML / LLM / sustained-load experiments | **measured**: Core ML FP16 on the Neural Engine 2.48 vs 20.21 mJ per inference for FP32 on the CPU; sustained throughput loss ~6% (ANE, 30 min) vs ~23% (ORT CPU, 10 min) |

`./scripts/run_m3.sh` ends with `tools/collect_evidence.py`, which writes `docs/RESUME_LINES.md`:
resume bullets built only from measured results, each citing its source file, with anything
unmeasured listed as "not drafted". Corrections the run forced (QAT prior artifact, CPU-vs-GPU
bandwidth reference, single-rep speeds, energy sign) are in `docs/M3_FINDINGS.md`.

## B. Repository claims

| # | Claim | Status | Source | Command | Artifact | Hardware | Limits |
|---|---|---|---|---|---|---|---|
| 1 | FP32 top-1 79.03% (Imagenette val, 1000-way head) | V2 measured | stage2a_onnx.py | `make export` | v2_baseline/results/stage2a_onnx.json | M3 | V2 preprocessing differed from torchvision (RCA §3); V3 reports dev split with CI |
| 2 | ORT static per-channel int8: 2.68x all-thread speedup, −0.41 pp | V2 measured | stage3_quantize.py | `make quant` | v2_baseline/results/stage3_quantize.json | M3 | V2 graph dump used a different ORT config (RCA §4); single session, 200 iters |
| 3 | XNNPACK int8 1.17 ms | V2 measured | stage4a_executorch.py | `make executorch` | v2_baseline/…/stage4a | M3, 4 threads | lowering agreement 92% unexplained in V2 |
| 4 | "356x speedup" | **withdrawn as a headline** | stage4a | | | | mixes delegation (165x) and quantization (2.15x); V3 reports them separately |
| 5 | QNN int8 quantized-I/O 0.184 ms | V2 measured (latency only) | stage5_aihub.py | `make aihub` | v2_baseline/…/stage5 | Galaxy S24 via AI Hub | accuracy never measured in V2; V3 path implemented, pending AI Hub run |
| 6 | QNN int8 77.5% = fp32 77.5% | V2 measured | stage5 | | | S24 | n=200, 96% agreement; equal accuracy ≠ equivalence (V3 adds paired CI + non-inferiority) |
| 7 | Single XNNPACK int8 ops match PT2E within 1 LSB | V3 measured (dev VM) | validation/xnnpack_probe.py | `make probe` | docs/evidence/xnnpack_probe_linux_x86_64.json | x86_64 | must be re-run on ARM64 |
| 8 | Dynamic int8 slowdown is ConvInteger (87–96%), not range estimation (1–10%) | V3 measured (dev VM) | experiments/dynamic_int8_breakdown.py | see RUNBOOK §3 | docs/evidence/dynamic_int8_breakdown_linux_x86_64.json | x86_64, ORT 1.29 | M3 pending |
| 9 | Own passes: BN fold ×52, Conv+ReLU6 fusion ×35, numerically equivalent | V3 measured (dev VM) | compiler/ | `make passes` | docs/evidence/compiler_passes_linux_x86_64.json | x86_64 | −65% activation bytes, −8% latency with ORT optimizer off |
| 10 | Preprocessing equals torchvision | V3 measured | orchestration/dataset.py | `pytest tests/unit/test_preprocessing.py` | test | any | — |
| 11 | Int8 conv reference matches ORT QLinearConv/QLinearAdd | V3 measured | quantization/reference/int8.py | `pytest tests/unit/test_integer_conv.py` | test | any | ≤1 LSB on exact ties |
| 12 | Per-channel weight range spread 32.9x (dw) vs 5.1x (pw) | V2 measured | stage3 weight_range_report | | v2_baseline/…/stage3 | — | mechanism, not accuracy attribution; `quantization.analysis sensitivity` does that (pending M3) |
| 13 | 51/53 failure scenarios validated by tests | V3 measured | tests/, tools/failure_matrix.py | `make failure-matrix` | docs/FAILURE_VALIDATION.md | any | 2 remaining need the real devices |
| 14 | Energy per inference, sustained thermal behaviour | V3 pending M3 | telemetry/, stage6_apple.py, experiments/sustained_power.py | RUNBOOK §4 | — | M3 | SoC-level counters, not per-process |
| 15 | Core ML placement on ANE/GPU | V3 pending M3 | stage6_apple.placement | `make apple` | — | M3 | MLComputePlan is Core ML's plan, not a hardware trace |
| 16 | Accuracy on an independent holdout | V3 pending M3 | ImageNetV2 split (data_prep `--holdout imagenetv2`) | `make final-eval` | `*@holdout` stage records | M3 | ~300 images for 10 classes: CI about ±5 pp on absolute accuracy, tighter on the paired Δ |
| 17 | CLE keeps MobileNetV2 exact | V3 measured (dev VM) | compiler/passes/cross_layer_equalization.py | `pytest tests/compiler` | test | any | exact variant adds 34 float Min ops; latency cost measured by `make cle` |
| 18 | AdaRound int8 weights survive ORT quantization bit-exactly | V3 measured (dev VM, smoke) | quantization/adaround.py | `make adaround` | `quant_adaround.weight_check` | any | 53/53 layers exact in smoke; accuracy effect pending M3 |
| 19 | QAT vs PTQ on XNNPACK | V3 pending M3 | quantization/qat.py | `make qat` | `quant_qat` | M3 CPU or Colab A100 | fine-tunes on Imagenette train (seen by the pretrained weights) |
| 20 | LLM decode tok/s, bandwidth %, energy/token, perplexity | V3 pending M3 | workloads/llm/bench.py | `make llm llm-energy` | runs/llm/&lt;id&gt;/results.json | M3 | bandwidth % is a lower bound (weights + KV only) |
| 21 | Int8 GEMV at X% of measured bandwidth | V3 pending M3 | kernels/bandwidth_peak.cpp | `make bandwidth-peak` | build/bandwidth_peak.json | M3 | x86 VM (no NEON): 16–19%, int8→float conversion bound |

## C. How to add a row

1. The number must come from a file under `runs/production/<id>/` or `results/v3/`, whose manifest names the git commit, model, dataset and hardware.
2. Copy the command that produced it.
3. State the measurement boundary (what the timer includes) and the sample size.
4. State what it does not show.
