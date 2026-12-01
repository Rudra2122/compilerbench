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
| `coreml_fp32_cpu` | CPU_ONLY | validated | 78.78% | 100.00% | 3.458 ms [3.425, 3.619] | unknown 0%, CPU 100% |
| `coreml_fp16_cpu` | CPU_ONLY | failed_validation | 78.78% | 99.17% | 2.403 ms [2.328, 2.417] | unknown 0%, CPU 100% |
| `coreml_fp16_gpu` | CPU_AND_GPU | failed_validation | 78.73% | 99.79% | 1.461 ms [1.426, 1.483] | unknown 0%, GPU 100% |
| `coreml_fp16_ane` | CPU_AND_NE | failed_validation | 78.73% | 99.85% | 0.489 ms [0.485, 0.491] | unknown 0%, NeuralEngine 100% |
| `coreml_fp16_all` | ALL | failed_validation | 78.73% | 99.85% | 0.488 ms [0.484, 0.491] | unknown 0%, NeuralEngine 100% |
| `coreml_w8_all` | ALL | failed_validation | 78.83% | 98.35% | 0.411 ms [0.410, 0.413] | unknown 0%, NeuralEngine 100% |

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

