# CompilerBench: A PyTorch Model Through Every Compilation Path, Down to a Snapdragon NPU

## Overview

CompilerBench pushes a PyTorch model through the main compilation and deployment paths and checks every stage against a reference, instead of trusting the tool that produced it.

- **V3 (current): validated performance engineering.** I went back over every V2 number and asked what I could actually defend. V3 adds immutable experiment runs, correctness contracts that can fail a run, an independent ImageNetV2 holdout, an independent INT8 reference, my own compiler passes (including cross-layer equalization), AdaRound and QAT next to PTQ, NEON kernels measured against a measured bandwidth peak, an on-device LLM benchmark (MLX and Ollama: speed, perplexity, bandwidth, energy per token), Apple Silicon (Core ML) with power telemetry, regression detection, a React/TypeScript dashboard and an evidence-grounded investigator.
- **V2: MobileNetV2, quantized and deployed.** Static INT8 PTQ with calibration experiments, ExecuTorch portable vs XNNPACK, and on-device runs on a Snapdragon Hexagon NPU through Qualcomm AI Hub.
- **V1: TinyCNN through every compiler entry point.** `torch.export`, `torch.compile`, ONNX, TVM Relax, ExecuTorch, LiteRT. Kept in [`v1_tinycnn/`](v1_tinycnn/).

> **Where V3 stands.** V3 has run end to end on my MacBook Air M3 and on a Snapdragon phone through Qualcomm AI Hub (run `20261130-151005-81cb89`). The measured numbers, each with its source file, are in [docs/M3_RESULTS.md](docs/M3_RESULTS.md), and the resume lines generated only from them are in [docs/RESUME_LINES.md](docs/RESUME_LINES.md). The run also proved several of my own conclusions wrong, which I wrote up in [docs/M3_FINDINGS.md](docs/M3_FINDINGS.md). The V2 numbers further down are kept as history.

## What the M3 run taught me

Short version of [docs/M3_FINDINGS.md](docs/M3_FINDINGS.md):

- **QAT didn't beat FP32 by 19.9 pp.** Fine-tuning a 1000-way head on 10 classes teaches the model that the other 990 never occur. Against an FP32 control trained the same way, the quantization effect is +0.15 pp (95% CI −0.21 to +0.52), not significant.
- **My LLM bandwidth numbers were over 100% of peak** because I divided GPU traffic by a CPU-thread peak. Measured against a GPU read peak, decode runs at 54–86%.
- **My kernel isn't at 92% of peak.** The NEON int8 GEMV reaches 42.8 GB/s, 63% of the 67.6 GB/s CPU read bandwidth I measured.
- **AdaRound made accuracy worse** (−2.17 pp vs +0.21 pp for plain per-channel PTQ), because per-channel PTQ was already lossless here.
- **FP16 on the Neural Engine is 7.1x faster and uses 8.1x less energy than FP32 on the CPU**, and lost about 6% throughput over 30 minutes on the fanless Air, vs about 23% in 10 minutes for ONNX Runtime INT8 on the CPU.
- **Seven things only broke on real hardware**, from Apple's disassembly syntax to AI Hub returning 8-bit outputs already dequantized. The table is in the findings doc.

## What V3 found in my own V2 work

These came out of building the checks, not out of the roadmap. Details and evidence: [docs/ROOT_CAUSE_ANALYSIS.md](docs/ROOT_CAUSE_ANALYSIS.md).

| Finding | How I found it | Where measured |
|---|---|---|
| My V2 explanation for the dynamic-INT8 slowdown named the wrong main cost. `DynamicQuantizeLinear` is only 1–10% of the dynamic conv chain; `ConvInteger` is 87–96%, and 4–20x slower than `QLinearConv` on the same quantized input. | timed each operator alone (`experiments/dynamic_int8_breakdown.py`) | dev VM (x86, ORT 1.29) and M3 (dynamic 10.76 ms vs FP32 3.21 ms) |
| My "torchvision eval transform" was not torchvision's: I rounded where torchvision truncates. It differs on 456 of 760 plausible Imagenette aspect ratios. | pixel-exact test against `torchvision.transforms` | any machine |
| The graph I used to explain ORT speed (`ENABLE_EXTENDED`) was not the graph I benchmarked (`ENABLE_ALL`). On x86 the real fp32 graph is an NCHWc layout, not `FusedConv`. | one session factory for dump, profile and timing | dev VM |
| Every single XNNPACK INT8 op, lowered alone, matches the PT2E reference within 1 LSB. That supports "rounding, not a lowering bug" for the 92% agreement, but only at operator level. | `validation/xnnpack_probe.py` | M3: probes pass; model-level agreement 90.66%, all 181 disagreements near-ties within rounding noise |
| A latent segfault: ExecuTorch does not own the program buffer I passed it. | crashed when I reordered stage 4a | fixed |
| Cross-layer equalization is not free on MobileNetV2: ReLU6 is not scale-invariant, so keeping the model exact needs per-channel `Min` ops that ORT runs in float (the paper swaps ReLU6 for ReLU, which changes the model). I implemented and measure both. | building CLE as a compiler pass with an equivalence check | M3: per-tensor −1.80 → +0.00 pp (exact, 5.44 ms) or −1.00 pp (ReLU, 3.12 ms) |
| My report could publish an incomplete stage as complete if a payload still carried `"status": "complete"`. | a failure-injection test | fixed |

## What changed from V2 to V3

| V2 | Problem | V3 |
|---|---|---|
| Reference logits loaded by filename, compared by position | a changed model, dataset or eval order silently invalidates every comparison | every run is a directory with a manifest (model, dataset and preprocessing sha256); references are matched by sample ID; stale artifacts are rejected |
| Same images for selecting configs and reporting them | the eval set became part of development | calibration / dev / locked test split, every test-split read is logged |
| Discrepancies printed, run still "succeeds" | 92% lowering agreement looked like a pass | correctness contracts with justified thresholds; failing variants are shown as `failed_validation` and are not promoted |
| 100 timed calls, sorted, one session, p50/p90 | no CI, no tail, no drift, order effects | stabilizing warmup, raw ordered samples, 3 sessions, interleaved variants, bootstrap CIs, p99 only with ≥1,000 samples |
| 356x headline | mixes delegation and quantization against a reference-kernel baseline | speedups reported per mechanism; combined number labelled as such |
| Fastest QNN variant: latency only | accuracy never checked | quantized I/O implemented end to end with parameters read from the graph |
| Framework passes only | "what did you implement?" | my own IR, verifier, BN folding, constant folding, DCE, Conv+activation fusion, INT8 reference, C++/NEON kernels |
| Latency only | no energy or thermal data | powermetrics / process / memory / thermal telemetry and energy per inference (M3) |
| Static Markdown | no history, no regression detection | SQLite metrics store, CI-based regression detector, React/TypeScript dashboard, investigator |
| PTQ only | no evidence alternatives were considered | CLE, AdaRound, mixed precision, bias correction and PT2E QAT on the same pipeline, compared with paired statistics |
| Imagenette val only | the reported accuracy was measured on images I had tuned on | an independent ImageNetV2 holdout for the 10 classes, locked until the final evaluation |
| Resume described an LLM power project | not in the repo | on-device LLM benchmark (MLX, Ollama) and an int8 GEMV kernel judged against a measured bandwidth peak; resume lines generated only from measured results |

Full table with status per item: [docs/ENGINEERING_EVOLUTION.md](docs/ENGINEERING_EVOLUTION.md). What each number is allowed to claim: [docs/CLAIM_EVIDENCE.md](docs/CLAIM_EVIDENCE.md).

![dashboard on demo data](docs/evidence/dashboard_demo.png)
*The React dashboard on synthetic demo runs (not benchmark results): regression check with CI, latency distributions, and an investigation that flags lost INT8 kernels as a hypothesis.*

## V3 results

Generated by `report.py` from one verified run. Nothing in this section is hand-typed, and it is only written when every required stage of a production run is `complete`.

<!-- RESULTS:START -->
_Run `20261130-151005-81cb89` (production), git `e6cfe27791`, model sha `eda7b2188fde`, dataset sha `f8a38de776e7`. Test-split note: previously_inspected: V2 selected configurations on all of val._

### fp32 reference (MobileNetV2, Imagenette dev split, 1000-way head)

_Apple M3, 8 cores, Darwin 27.2.0; torch 2.14.0, onnxruntime 1.30.0, executorch 1.5.1_

| Path | Top-1 [95% CI] | Top-5 | Images | Max \|Δlogit\| vs PyTorch | Contract |
|---|---|---|---|---|---|
| PyTorch eager | 78.78% [77.0, 80.5] | 95.92% | 1937 | – | – |
| ONNX Runtime | 78.78% [77.0, 80.5] | 95.92% | 1937 | 3.6e-05 | passed |

### Stage 3: int8 PTQ with ONNX Runtime (CPU)

_Apple M3, 8 cores, Darwin 27.2.0; torch 2.14.0, onnxruntime 1.30.0, executorch 1.5.1_

Calibration: 256 requested / 1024 cached train images. Eval split: `dev`. Latency: interleaved rounds, randomized order, pool of 32 calibration images; p50 with 95% block-bootstrap CI.

| Variant | Top-1 | Δ vs fp32 [95% CI] | Agrees w/ fp32 | Status | p50 1T | p50 defaultT | Size | Kernels ORT runs (1T) |
|---|---|---|---|---|---|---|---|---|
| `fp32` | 78.78% | +0.00 pp [0.0, 0.0] | 100.00% | validated | 9.231 ms [9.212, 9.249], p99 9.958 (1.00x) | 3.211 ms [3.182, 3.244], p99 4.814 (1.00x) | 14.2 MB | 45 FusedConv, 7 Conv |
| `dynamic` | 77.54% | -1.24 pp [-2.5, 0.1] | 88.44% | failed_validation | 12.302 ms [12.281, 12.348], p99 12.821 (0.75x) | 10.763 ms [10.672, 10.800], p99 12.941 (0.30x) | 3.7 MB | 52 ConvInteger, 52 DynamicQuantizeLinear, 1 DynamicQuantizeMatMul |
| `static_per_tensor_minmax` | 77.59% | -1.19 pp [-2.4, 0.1] | 87.35% | failed_validation | 3.118 ms [3.117, 3.119], p99 3.211 (2.96x) | 1.180 ms [1.160, 1.186], p99 2.221 (2.72x) | 3.8 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |
| `static_per_channel_minmax` | 78.99% | +0.21 pp [-0.7, 1.1] | 92.72% | validated | 3.137 ms [3.135, 3.140], p99 3.445 (2.94x) | 1.188 ms [1.164, 1.196], p99 2.217 (2.70x) | 4.0 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |
| `static_per_channel_percentile` | 77.65% | -1.14 pp [-2.1, -0.2] | 92.00% | failed_validation | 3.128 ms [3.126, 3.131], p99 3.188 (2.95x) | 1.189 ms [1.155, 1.198], p99 2.224 (2.70x) | 4.0 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |
| `static_per_channel_entropy` | 75.01% | -3.77 pp [-5.0, -2.6] | 89.57% | failed_validation | 3.132 ms [3.130, 3.133], p99 3.359 (2.95x) | 1.171 ms [1.163, 1.185], p99 2.167 (2.74x) | 4.0 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |

Per-channel weight range spread (BN-folded): median 32.9x depthwise vs 5.1x pointwise; worst `node_Conv_811` 2207x (0.06 of 127 levels for its smallest channel under one per-tensor scale).

### Stage 4a: ExecuTorch, portable vs XNNPACK (CPU)

_Apple M3, 8 cores, Darwin 27.2.0; torch 2.14.0, onnxruntime 1.30.0, executorch 1.5.1_

Threadpool: 4 threads.

| Program | Delegated / fallback ops | Top-1 (n) | vs own ref: agree, disagreements beyond rounding noise | Lowering status | p50 | .pte |
|---|---|---|---|---|---|---|
| `portable_fp32` | 0 / 205 | 82.00% (100) | 100.00%, 0/0 (–) | validated | 417.110 ms [416.649, 417.540] | 14.2 MB |
| `xnnpack_fp32` | 204 / 1 | 78.78% (1937) | 100.00%, 0/0 (–) | validated | 2.541 ms [2.533, 2.552] | 14.0 MB |
| `xnnpack_int8` | 365 / 1 | 78.06% (1937) | 90.66%, 0/181 (explained) | failed_validation | 1.171 ms [1.167, 1.176] | 3.8 MB |

Speedups by mechanism (p50 ratios): delegation (portable → XNNPACK fp32) 164.1x; precision (XNNPACK fp32 → int8, same backend) 2.17x **(int8 lowering not validated)**; combined 356x (mixes both, not a headline).

Common-subset accuracy (same 100 images for every program): `portable_fp32` 82.0%, `xnnpack_fp32` 82.0%, `xnnpack_int8` 76.0%

### Stage 5: on-device, Qualcomm AI Hub (Samsung Galaxy S24 (Family)), 500 `dev` images

| Variant | Status | On-device p50 | Units (layers) | Top-1 vs local fp32 (same images) | Δ [95% CI] | Agree | Non-inferior | Jobs |
|---|---|---|---|---|---|---|---|---|
| `tflite_fp32` | complete | 0.379 ms | NPU 70 | 79.00% vs 79.00% | +0.00 [0.0, 0.0] | 99.8% | True | [compile](https://workbench.aihub.qualcomm.com/jobs/jp8dko0k5/) [profile](https://workbench.aihub.qualcomm.com/jobs/jgkwkz7wg/) [inference](https://workbench.aihub.qualcomm.com/jobs/jgj68x2vp/) |
| `qnn_fp32` | complete | 0.372 ms | NPU 102 | 79.00% vs 79.00% | +0.00 [0.0, 0.0] | 99.8% | True | [compile](https://workbench.aihub.qualcomm.com/jobs/jprm7k20g/) [profile](https://workbench.aihub.qualcomm.com/jobs/jp8dkomk5/) [inference](https://workbench.aihub.qualcomm.com/jobs/jpvyn31rp/) |
| `qnn_int8` | complete | 0.235 ms | NPU 104 | 79.80% vs 79.00% | +0.80 [-1.0, 2.6] | 92.6% | False | [compile_onnx](https://workbench.aihub.qualcomm.com/jobs/jgndw2lkp/) [quantize](https://workbench.aihub.qualcomm.com/jobs/jp2qz80rp/) [compile](https://workbench.aihub.qualcomm.com/jobs/jgndw29qp/) [profile](https://workbench.aihub.qualcomm.com/jobs/jp2qz87qp/) [inference](https://workbench.aihub.qualcomm.com/jobs/jpe0n94vg/) |
| `qnn_int8_qio` | complete | 0.191 ms | NPU 102 | 79.80% vs 79.00% | +0.80 [-1.0, 2.6] | 93.4% | False | [compile](https://workbench.aihub.qualcomm.com/jobs/jpx8zvm85/) [profile](https://workbench.aihub.qualcomm.com/jobs/jpykyen0g/) [inference](https://workbench.aihub.qualcomm.com/jobs/jp3lrkxmp/) |

Quantized I/O vs float I/O (same weights): argmax agreement 96.00%, max difference 9.00 output steps.


### Stage 6: Apple Silicon (Core ML)

_Apple M3, 8 cores, Darwin 27.2.0; torch 2.14.0, onnxruntime 1.30.0, executorch 1.5.1_

| Variant | Requested units | Status | Top-1 | Agree w/ fp32 | p50 | Placement evidence |
|---|---|---|---|---|---|---|
| `coreml_fp16_cpu` | CPU_ONLY | validated | 78.78% | 99.17% | 2.098 ms [2.094, 2.101] | unknown 0%, CPU 100% |
| `coreml_fp32_cpu` | CPU_ONLY | validated | 78.78% | 100.00% | 3.461 ms [3.453, 3.472] | unknown 0%, CPU 100% |
| `coreml_fp16_gpu` | CPU_AND_GPU | validated | 78.73% | 99.79% | 1.335 ms [1.334, 1.337] | unknown 0%, GPU 100% |
| `coreml_fp16_ane` | CPU_AND_NE | validated | 78.73% | 99.85% | 0.488 ms [0.483, 0.491] | unknown 0%, NeuralEngine 100% |
| `coreml_fp16_all` | ALL | validated | 78.73% | 99.85% | 0.489 ms [0.476, 0.490] | unknown 0%, NeuralEngine 100% |
| `coreml_w8_all` | ALL | validated | 78.83% | 98.35% | 0.415 ms [0.414, 0.417] | unknown 0%, NeuralEngine 100% |

### Final evaluation on locked splits

Run once, after every configuration choice was made on the dev split. `holdout` is ImageNetV2 (independent of the pretrained weights and of every decision here); `test` is the other half of Imagenette val, which V2 had already looked at.

| Stage | Split | Variant | n | Top-1 | Δ vs fp32 [95% CI] | Agrees w/ fp32 | Non-inferior |
|---|---|---|---|---|---|---|---|
| stage3_quantize | holdout | `fp32` | 208 | 53.37% | +0.00 [0.0, 0.0] | 100.0% | True |
| stage3_quantize | holdout | `static_per_channel_minmax` | 208 | 53.85% | +0.48 [-1.9, 2.9] | 83.7% | False |
| stage3_quantize | holdout | `static_per_tensor_minmax` | 208 | 52.40% | -0.96 [-4.3, 2.4] | 82.7% | False |
| stage3_quantize | test | `fp32` | 1988 | 78.82% | +0.00 [0.0, 0.0] | 100.0% | True |
| stage3_quantize | test | `static_per_channel_minmax` | 1988 | 78.62% | -0.20 [-1.3, 0.8] | 91.3% | False |
| stage3_quantize | test | `static_per_tensor_minmax` | 1988 | 77.57% | -1.26 [-2.5, 0.0] | 87.8% | False |
| stage4a_executorch | holdout | `xnnpack_fp32` | 208 | 53.37% | +0.00 [0.0, 0.0] | 100.0% | True |
| stage4a_executorch | holdout | `xnnpack_int8` | 208 | 53.37% | +0.00 [-2.9, 2.9] | 84.6% | False |
| stage4a_executorch | test | `xnnpack_fp32` | 1988 | 78.82% | +0.00 [0.0, 0.0] | 100.0% | True |
| stage4a_executorch | test | `xnnpack_int8` | 1988 | 78.17% | -0.65 [-1.8, 0.5] | 89.0% | False |
| stage6_apple | holdout | `coreml_fp16_ane` | 208 | 53.37% | +0.00 [0.0, 0.0] | 99.5% | True |
| stage6_apple | holdout | `coreml_w8_all` | 208 | 52.40% | -0.96 [-2.4, 0.0] | 96.2% | False |
| stage6_apple | test | `coreml_fp16_ane` | 1988 | 78.87% | +0.05 [0.0, 0.2] | 99.9% | True |
| stage6_apple | test | `coreml_w8_all` | 1988 | 78.52% | -0.30 [-0.8, 0.2] | 98.4% | True |

<!-- RESULTS:END -->

## V2 results (historical, recorded before V3 validation)

These are the V2 numbers as they were generated. Known issues, found by V3: the preprocessing was not exactly torchvision's; the ORT kernel column comes from a different optimization level than the timing; XNNPACK INT8's 8% disagreement with its own reference was unexplained; the 356.5x mixes two mechanisms; portable FP32 accuracy is on 100 images vs 3,925 for the others; `qnn_int8_qio` has no accuracy. Raw files: [`v2_baseline/results/`](v2_baseline/results/).

### fp32 reference (MobileNetV2, Imagenette val, 1000-way head)

_Apple M3, 8 cores, Darwin 27.0.0; torch 2.14.0, onnxruntime 1.30.0, executorch 1.5.1_

| Path | Top-1 | Images | Max \|Δlogit\| vs PyTorch |
|---|---|---|---|
| PyTorch eager | 79.03% | 3925 | – |
| ONNX Runtime | 79.03% | 3925 | 5.5e-05 |

### Stage 3: int8 PTQ with ONNX Runtime (CPU)

_Apple M3, 8 cores, Darwin 27.0.0; torch 2.14.0, onnxruntime 1.30.0, executorch 1.5.1_

Calibration: 256 Imagenette-train images. Weights int8 symmetric, activations uint8 asymmetric, QDQ format. Latency is batch 1, p50 of 200 runs.

| Variant | Top-1 | Δ vs fp32 | Agrees w/ fp32 | p50 1 thread | Speedup | p50 all threads | Speedup | Size | Kernels ORT actually runs |
|---|---|---|---|---|---|---|---|---|---|
| `fp32` | 79.03% | +0.00 pp | 100.00% | 9.18 ms | 1.00x | 2.94 ms | 1.00x | 14.2 MB | 35 FusedConv, 17 Conv |
| `dynamic` | 77.50% | -1.53 pp | 89.71% | 12.30 ms | 0.75x | 10.19 ms | 0.29x | 3.7 MB | 52 ConvInteger, 52 DynamicQuantizeLinear, 1 DynamicQuantizeMatMul |
| `static_per_tensor_minmax` | 78.11% | -0.92 pp | 88.28% | 3.12 ms | 2.94x | 1.08 ms | 2.73x | 3.8 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |
| `static_per_channel_minmax` | 78.62% | -0.41 pp | 92.28% | 3.14 ms | 2.93x | 1.10 ms | 2.68x | 4.0 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |
| `static_per_channel_percentile` | 78.17% | -0.87 pp | 92.43% | 3.12 ms | 2.94x | 1.09 ms | 2.69x | 4.0 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |
| `static_per_channel_entropy` | 75.36% | -3.67 pp | 88.87% | 3.12 ms | 2.94x | 1.09 ms | 2.69x | 4.0 MB | 52 QLinearConv, 10 QLinearAdd, 1 QGemm, 2 QuantizeLinear, 2 DequantizeLinear |

**Why per-tensor hurts MobileNetV2 (measured on the BN-folded weights):** the median ratio between the largest and smallest per-output-channel max|w| is 32.9x in depthwise convs vs 5.1x in pointwise convs. Worst layer (`node_Conv_811`, depthwise): 2207x, so under one per-tensor scale its smallest channel gets 0.1 of 127 int8 levels, and 9 channels get fewer than 8.

### Stage 4a: ExecuTorch, portable kernels vs XNNPACK delegate (CPU)

_Apple M3, 8 cores, Darwin 27.0.0; torch 2.14.0, onnxruntime 1.30.0, executorch 1.5.1_

XNNPACK threadpool: 4 threads. Batch 1.

| Program | Delegated / fallback ops | Top-1 (n) | Agrees w/ fp32 | p50 | vs portable | .pte size | vs own PyTorch ref: max / mean \|Δlogit\|, argmax agree |
|---|---|---|---|---|---|---|---|
| `portable_fp32` | 0 / 205 (_native_batch_norm_legit_no_training×52, add_tensor×10, addmm×1, convolution×52, hardtanh×35, mean_dim×1, permute_copy×1, view_copy×1) | 75.00% (100) | 100.00% | 416.37 ms | 1.0x | 14.2 MB | 6.1e-05 / 2.7e-06, 100.0% |
| `xnnpack_fp32` | 204 / 1 (none) | 79.03% (3925) | 100.00% | 2.52 ms | 165.4x | 14.0 MB | 4.3e-05 / 4.0e-06, 100.0% |
| `xnnpack_int8` | 365 / 1 (none) | 78.85% (3925) | 90.34% | 1.17 ms | 356.5x | 3.8 MB | 4.2e+00 / 5.3e-01, 92.0% |

### Stage 5: on-device, Qualcomm AI Hub (Samsung Galaxy S24 (Family))

| Variant | Inference (on-device) | Layers by compute unit | On-device top-1 (n) | fp32 top-1, same images | Agrees w/ local fp32 | Jobs |
|---|---|---|---|---|---|---|
| `tflite_fp32` | 0.368 ms | NPU 70 | 77.50% (200) | 77.50% | 100.00% | [compile](https://workbench.aihub.qualcomm.com/jobs/jglyd4l25/) [profile](https://workbench.aihub.qualcomm.com/jobs/j568x2wng/) [inference](https://workbench.aihub.qualcomm.com/jobs/jp4y7neqp/) |
| `qnn_fp32` | 0.370 ms | NPU 103 | 77.50% (200) | 77.50% | 100.00% | [compile](https://workbench.aihub.qualcomm.com/jobs/jgnz40qvg/) [profile](https://workbench.aihub.qualcomm.com/jobs/jprlr6dvp/) [inference](https://workbench.aihub.qualcomm.com/jobs/jp2r1xqmg/) |
| `qnn_int8` | 0.214 ms | NPU 105 | 77.50% (200) | 77.50% | 96.00% | [compile_onnx](https://workbench.aihub.qualcomm.com/jobs/jgk21v8vg/) [quantize](https://workbench.aihub.qualcomm.com/jobs/j5qln0vep/) [compile](https://workbench.aihub.qualcomm.com/jobs/jg9zr07vp/) [profile](https://workbench.aihub.qualcomm.com/jobs/jp1n92klg/) [inference](https://workbench.aihub.qualcomm.com/jobs/jpvl8q8m5/) |
| `qnn_int8_qio` | 0.184 ms | NPU 103 | – | – | – | [compile](https://workbench.aihub.qualcomm.com/jobs/jgnz40jmg/) [profile](https://workbench.aihub.qualcomm.com/jobs/jprlr6zep/) |

## What changed from V1 to V2, and why

| v1 | Problem | v2 |
|---|---|---|
| Toy CNN, 0.05 ms per inference | At the level of per-call overhead, so latency ratios measured Python overhead, not kernels | MobileNetV2 (3.5M params, ~300 MFLOPs), a real mobile model |
| `quantize_dynamic` | Dynamic quantization is aimed at Linear/LSTM models. On a CNN, ORT turns every Conv into `DynamicQuantizeLinear` + `ConvInteger`, which was the 6.8x slowdown | Static QDQ PTQ with calibration: per-tensor vs **per-channel**, MinMax / Percentile / Entropy |
| Output drift only | Logit drift is not task accuracy | Top-1 on 3,925 held-out images, Δ vs fp32, prediction agreement with fp32 |
| ExecuTorch `to_edge()` with no partitioner | Ran entirely on portable reference kernels, which was never stated | Portable vs **XNNPACK fp32** vs **XNNPACK int8**, with a delegation table |
| CPU only | No target hardware | **Qualcomm AI Hub**: compile, quantize, profile and run inference on a Snapdragon phone, with per-layer NPU/CPU placement |

Design rationale for every quantization choice (static vs dynamic, symmetric vs asymmetric, granularity, calibration, PTQ vs QAT) is in **[docs/QUANTIZATION.md](docs/QUANTIZATION.md)**.

Design rationale for every quantization choice is in **[docs/QUANTIZATION.md](docs/QUANTIZATION.md)**.

## Pipeline

**Data** (`data_prep.py`): [Imagenette](https://github.com/fastai/imagenette), 10 ImageNet classes. Each class maps to its ImageNet index, so the pretrained **1000-class** head is scored unchanged: a hit requires the 1000-way argmax to be correct. Calibration uses 256 class-balanced *train* images. In V2, evaluation used all 3,925 *val* images; in V3, val is split by a hash of each sample ID into a **dev** half (every selection decision) and a locked **test** half (final evaluation only, every read logged). Images are preprocessed once with torchvision's exact eval transform and published as a hashed cache generation, so every stage sees identical pixels and can prove it.

**Stage 2a: fp32 reference + ONNX** (`stage2a_onnx.py`). Produces the PyTorch fp32 logits every later stage is compared against, then exports to ONNX with the `torch.export`-based exporter, which folds all 52 BatchNorms into their Convs. The export is checked by the `fp32_export` contract on the dev split, and the reference is saved with its sample IDs into the run.

**Stage 3: int8 PTQ, ONNX Runtime** (`stage3_quantize.py`). Six variants: fp32, dynamic (the v1 method, kept as the baseline), static per-tensor MinMax, and static per-channel with MinMax, Percentile and Entropy calibration. For each variant the stage records top-1, Δ vs fp32, agreement with fp32, latency (interleaved, with CIs, 1 thread and default threads), model size, an ORT profiler trace, and **the op types ORT actually executes under the same session config that was timed**. That last one shows *why* each variant is fast or slow instead of asserting it. The stage also measures per-channel weight-range spread on the BN-folded weights, which is the mechanism behind per-tensor's accuracy loss on MobileNetV2.

**Stage 4a: ExecuTorch** (`stage4a_executorch.py`). Builds three `.pte` programs: portable kernels (what v1 did), XNNPACK fp32, and XNNPACK int8 (PT2E `XNNPACKQuantizer`, per-channel, same calibration set). For each: which ops were delegated and which fell back, latency, accuracy, and a lowering check against the program's *own* PyTorch reference, so lowering bugs and quantization error are measured separately. V3 adds operator-level XNNPACK probes and a margin analysis, and the INT8 lowering only counts as validated if every disagreement is explained.

**Stage 5: on-device, Snapdragon via Qualcomm AI Hub** (`stage5_aihub.py`). Compiles the same model for a hosted Snapdragon phone as TFLite fp32, QNN fp32 and QNN int8. The int8 model comes from AI Hub's quantize job fed *this repo's* calibration images. It is profiled on-device (latency, memory, per-layer compute unit: NPU / GPU / CPU) and run on eval images **on the phone** for on-target top-1 (V2: 200 images; V3: a stratified sample, default 500, with paired CIs and a non-inferiority check). V3 also runs the quantized-I/O variant for accuracy. Jobs are recorded in a resumable ledger and every number links to the AI Hub job that produced it.

**Stage 6: Apple Silicon** (`stage6_apple.py`, new in V3). Core ML at FP32 and FP16 on CPU, GPU, Neural Engine and ALL, plus int8-weight Core ML. Accuracy goes through the same contracts. Placement comes from Core ML's compute plan (what Core ML plans, not a hardware trace). With powermetrics it adds energy per inference for a sustained window.

## Reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-analytics.txt

make m3            # everything that needs the M3 + AI Hub, resumable (docs/RUNBOOK.md)
make test           # 170 tests, no hardware needed
make all            # data -> new run -> stages 2a, 3, 4a -> report
make apple          # Core ML on the Mac; `make apple-energy` adds powermetrics (sudo)
make aihub          # Snapdragon via Qualcomm AI Hub (token required)
make analysis       # sensitivity, mixed precision, calibration checks, bias correction
make kernels-bench  # C++ kernels vs matched bandwidth; `tools/inspect_asm.sh` shows the vector instructions
make llm            # on-device LLM benchmark (MLX + Ollama); `make llm-energy` adds powermetrics
make adaround qat cle   # the quantization methods beyond PTQ
make final-eval     # once: the locked ImageNetV2 holdout
make dashboard      # ingest the run and open http://localhost:8765 (React build is committed; `make frontend` rebuilds it)
make smoke          # whole pipeline on random weights/images in an isolated smoke run (plumbing only)
```

Full order of operations, including the one-time locked test-split evaluation: [docs/RUNBOOK.md](docs/RUNBOOK.md). ExecuTorch releases are built against one torch version; `requirements.txt` pins a matching pair (torch 2.14.0 / executorch 1.5.1).

## Repository structure

```
compilerbench/
├── common.py, data_prep.py, stage2a_onnx.py, stage3_quantize.py, stage4a_executorch.py,
│   stage5_aihub.py, stage6_apple.py, report.py     # the pipeline (V2 stages, V3 underneath)
├── orchestration/   runs + manifests, verified dataset cache, AI Hub job orchestration, atomic writes
├── validation/      contracts, accuracy statistics, layerwise compare, error localization, XNNPACK probes
├── quantization/    INT8 reference, entropy reference, sensitivity / mixed precision / bias correction / CLE, AdaRound, QAT
├── compiler/        SSA IR, verifier, pass manager, BN fold, constant fold, DCE, Conv+act fusion, cross-layer equalization
├── kernels/         scalar / autovec / NEON / tiled / threaded C++ kernels, int8 GEMV, bandwidth peak, tests, benchmark
├── backends/        the single ONNX Runtime session factory
├── benchmarks/      latency harness, statistics, load/concurrency/cold start, compiler-pass benchmark
├── telemetry/       powermetrics, process, memory, thermal collectors; energy integration
├── experiments/     dynamic INT8 breakdown, sustained power/thermal
├── workloads/llm/   on-device LLM benchmark: MLX and Ollama backends, perplexity, bandwidth, energy per token
├── scripts/         run_m3.sh: every M3 + AI Hub step, resumable
├── tools/           failure matrix, evidence collector (M3_RESULTS.md, RESUME_LINES.md), asm inspection
├── regression/      regression detector
├── analytics/       metrics store, ingestion, FastAPI service, React/TypeScript dashboard (dashboard-react/ -> dashboard/dist/)
├── analytics_agent/ investigator, tools, evidence validator, labelled scenarios
├── tests/           unit, failure, compiler, integration, analytics, performance, hardware
├── configs/         validation and regression policies, dataset lock
├── docs/            runbook, root-cause analyses, claim evidence, methodology, limitations, evidence/
├── v2_baseline/     V2 results as generated
└── v1_tinycnn/      original TinyCNN pipeline
```

## Tech stack

| Layer | Technology |
|---|---|
| Model / export | PyTorch 2.14, torch.export, torchvision MobileNetV2 |
| Interchange / CPU runtime | ONNX, ONNX Runtime 1.30 |
| Quantization | ORT static QDQ PTQ, PT2E + XNNPACKQuantizer, AI Hub quantize job, Core ML weight quantization |
| Compiler | my passes on an SSA IR (V3), TVM Relax (V1) |
| Runtimes | ExecuTorch 1.5 (portable, XNNPACK), Core ML, QNN on Snapdragon via AI Hub, LiteRT (V1) |
| Kernels | C++17, ARM NEON intrinsics, CMake |
| LLM | MLX / mlx-lm, Ollama (llama.cpp, Metal) |
| Telemetry / analytics | powermetrics, psutil, SQLite, FastAPI, React + TypeScript (Vite) |

## Limitations

The list that matters is [docs/REMAINING_LIMITATIONS.md](docs/REMAINING_LIMITATIONS.md). The top one: the V3 measurements come from `run_m3.sh`, which has not run yet.

---

# v1: TinyCNN through every compilation path

The original project, unchanged apart from paths. Run its scripts from inside `v1_tinycnn/` with `v1_tinycnn/requirements-v1.txt`. Its int8 result was superseded by v2 stage 3.

### v1 pipeline

**Stage 1: torch.export and torch.compile.** The model is exported with `torch.export`, producing an `ExportedProgram` whose FX graph and ATen ops are dumped directly. The same model is separately run through `torch.compile` with a custom backend that intercepts the captured FX graph before returning it unmodified, so the ops seen by both compilation entry points can be compared directly.

**Stage 2a: ONNX export.** The model is exported to ONNX and run through ONNXRuntime, with output diffed against the original PyTorch model for correctness.

**Stage 2b: TVM Relax.** The ONNX graph is imported into TVM's current IR (Relax, the successor to the older Relay IR, which is not present in current TVM releases). `LegalizeOps`, `AnnotateTIROpPattern`, `FuseOps`, and `FuseTIR` are run in sequence, with the IR dumped before and after to confirm the fusion and shape-inference passes actually changed the graph rather than assuming they did.

**Stage 3: int8 quantization.** The ONNX model is quantized to int8 with ONNX Runtime's dynamic quantization tool, then benchmarked against the fp32 version for latency and output drift.

**Stage 4a: ExecuTorch.** The exported program is lowered through ExecuTorch's edge dialect and compiled to a `.pte` artifact, then loaded back into ExecuTorch's own runtime and checked against the PyTorch output.

**Stage 4b: LiteRT.** The ONNX model is converted to TFLite/LiteRT format via `onnx2tf`, verified independently against PyTorch output rather than relying only on the converter's own internal check.

### v1 results

| Stage | Metric | Value |
|---|---|---|
| torch.export | ATen ops | 14 |
| torch.compile (custom backend) | Ops intercepted | 12 (reconciled below) |
| ONNX + ONNXRuntime | Max abs diff vs PyTorch | ~1e-7 |
| TVM Relax | IR size before / after fusion passes | 30 lines / 224 lines |
| TVM Relax | Fusion evidence | `conv2d + add + relu` fused into a single `fused_conv2d1_add1_relu1` TIR function |
| int8 quantization | fp32 latency | 0.050 ms |
| int8 quantization | int8 latency | 0.341 ms (slower; diagnosed and fixed in v2 stage 3) |
| ExecuTorch | Artifact | `tinycnn.pte`, 556,088 bytes |
| ExecuTorch | Max abs diff vs PyTorch | 1.19e-07 |
| LiteRT | Artifact | `tinycnn_float32.tflite`, 550,448 bytes |
| LiteRT | Max abs diff vs PyTorch (independent check) | 8.94e-08 |

The TVM result is the strongest evidence in this project. Operator fusion is not stated as a claim, it is shown directly by diffing the IR before and after the pass runs, and the fused kernel is visible by name in the output.

### Op Count Reconciliation

`torch.export` (14 ops) and `torch.compile` (12 ops) do not report the same count for the same model, and the difference is fully explained rather than left as noise. Both traces agree exactly on conv2d, batch_norm, relu, max_pool2d, and linear. The 2-op gap is two `getitem` calls present only on the export side: `torch.export`'s decomposition lowers BatchNorm to `aten._native_batch_norm_legit_no_training`, which returns a 3-tuple, requiring a `getitem` to extract the output tensor. `torch.compile`'s trace keeps `batch_norm` as a single higher-level call and never produces that tuple, so no `getitem` is needed. Same computation, different internal bookkeeping at the two entry points.

### v1 engineering notes

Four version-dependent issues were found and resolved during this project. Each is documented with the actual error, its root cause, and the fix applied, rather than summarized as "some issues came up."

#### 1. Cross-stage comparisons were silently invalid due to unseeded weights

**Symptom:** PyTorch vs. LiteRT output comparison showed a large, unexplained divergence (max abs diff of 0.386), suggesting a broken conversion.

**Cause:** The model was instantiated fresh in every stage script with no fixed seed. Since each stage runs as a separate process, every script was creating a *different* randomly initialized model. The divergence was two unrelated random models being diffed against each other, not a conversion bug.

**Fix:** Seed with `torch.manual_seed(42)` and persist weights to a shared checkpoint file (`tinycnn_weights.pt`) that every stage loads, guaranteeing all comparisons run against the same model.

#### 2. torch.compile's custom backend reported 1 op instead of ~12

**Symptom:** A backend hook counting `call_function` nodes reported only 1 intercepted op, versus 14 ATen ops from `torch.export` on the same model.

**Cause:** On torch 2.4.1, `torch.compile`'s default trace leaves each `nn.Module` call (`self.conv1(x)`, `self.bn1(x)`, etc.) as an opaque `call_module` node rather than inlining it into ATen-level `call_function` ops. A hook that only checks for `call_function` misses nearly the entire graph.

**Fix:** Set `torch._dynamo.config.inline_inbuilt_nn_modules = True` before calling `torch.compile`, forcing the same ATen-level inlining that `torch.export` already performs by default. Op count went from 1 to 12, correctly reconciled against the export side (see Op Count Reconciliation below).

#### 3. ONNX export failed with "Unsupported FX nodes"

**Symptom:**
```
torch.onnx.OnnxExporterError: Failed to export the model to ONNX.
Unsupported FX nodes: {'call_function': ['aten.convolution.default',
'aten.max_pool2d_with_indices.default', ...]}
```

**Cause:** `torch.onnx.export(..., dynamo=True)` on torch 2.4.1 routes through `torch.onnx.dynamo_export`, an early-stage prototype exporter at that version that does not yet support ordinary ops like convolution and max pooling.

**Fix:** Use `dynamo=False`, the mature, long-standing TorchScript-based exporter. Exported the same model without modification and matched PyTorch output to ~1e-7.

**Update (v2):** on torch 2.14 the `dynamo=True` exporter handles MobileNetV2 without issue and constant-folds all 52 BatchNorms into their Convs. v2 uses it.

#### 4. ExecuTorch import chain failed across three separate, stacked causes

**Symptom (first):**
```
ImportError: cannot import name '_common_getitem_elimination_pass'
from 'torch.export.exported_program'
```

**Cause:** The current ExecuTorch release on PyPI requires `torch>=2.9.0`; the installed torch was `2.4.1`.

**Fix:** Installed `executorch==0.3.0`, the release pinned to `torch==2.4.0`, using `pip install --no-deps` to avoid a forced torch downgrade.

**Symptom (second):**
```
ImportError: cannot import name 'to_edge_transform_and_lower' from 'executorch.exir'
```

**Cause:** `executorch==0.3.0` predates the `to_edge_transform_and_lower` convenience API.

**Fix:** Used the lower-level `to_edge()` call available in that version instead.

**Symptom (third):**
```
ImportError: numpy.core.multiarray failed to import
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.6
```

**Cause:** ExecuTorch imports `pandas` internally, which imports `pyarrow`. Both were installed as binaries compiled against NumPy 1.x, while the environment had NumPy 2.2.6 installed, an ABI break unrelated to ExecuTorch's own code.

**Fix:** `pip install --force-reinstall --no-deps pandas pyarrow`, rebuilding both against the installed NumPy version.

## Author

**Rudra Brahmbhatt**
MS Computer Science, Texas State University, May 2026
ML Infrastructure / Compiler Systems
