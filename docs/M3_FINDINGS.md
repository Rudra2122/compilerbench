# What the first M3 run taught me

Run `20261130-151005-81cb89`, MacBook Air M3 (fanless, 4P+4E), AC power, plus Qualcomm AI Hub
(Samsung Galaxy S24 family). Every number here is in `docs/M3_RESULTS.md` with its source file.
I wrote this down because most of what I learned came from things that broke or looked too good,
not from the numbers I expected.

## Results I was wrong about until I measured them

**QAT "beat" FP32 by 19.9 pp. It didn't.** QAT reached 98.66% top-1 against 78.78% for the
pretrained model. That's not quantization. I fine-tuned a 1000-way head on images from only 10
classes, so the model learned that 990 classes never occur. I added an FP32 control (same recipe,
same images, no fake-quant): QAT INT8 vs that control is **+0.15 pp, 95% CI [−0.21, +0.52],
McNemar p = 0.58**. Restricted to the 10 Imagenette logits, plain PTQ is already at 99.23% vs
99.17% for FP32, so on this task QAT has nothing to recover. Lesson: a fine-tuned model needs a
fine-tuned baseline.

**AdaRound made accuracy worse.** −2.17 pp vs +0.21 pp for round-to-nearest per-channel PTQ, even
though the learned weights survive ORT quantization bit-exactly (53/53 layers). My budget is far
below the paper's (1,000 iterations at lr 1e-2 on 64 images vs 10-20k at 1e-3), and per-channel
PTQ was already lossless here, so there was no headroom. It's a negative result and I report it.

**LLM decode at 102-123% of peak bandwidth.** Impossible, and it was my reference that was wrong:
I divided GPU decode traffic by a peak measured with CPU threads (67.6 GB/s). The GPU reads memory
faster than CPU threads on the same SoC. The bench now measures a GPU read peak with MLX and
compares against that; decode lands at 54-86% of it.

**"4-bit is 5.6x faster than bf16 and uses 28% less energy."** Both wrong. The speeds came from the
single-rep energy run, where bf16 was decoding at 36-43 tok/s instead of 84. Pooled over the
10 benchmark reps: 8-bit is 1.7x faster than bf16 with no perplexity change (22.04 → 22.01), 4-bit
is 2.9x faster at +23.9% perplexity. The energy sentence had its sign backwards in my generator.
Only the 8-bit and 4-bit energy numbers are trustworthy (they ran at benchmark speed and reproduced
within 2% across two runs): 47 vs 41.5 mJ per token.

**The kernel was "58.6x over scalar".** That compared 4 NEON threads against 1 scalar thread, so it
mixed threading with SIMD. The honest number is the bandwidth one: 42.8 GB/s, 63% of the measured
67.6 GB/s CPU read peak. Not the 92% my old resume said.

## Things that only broke on real hardware

| What broke | Why | Fix |
|---|---|---|
| `inspect_asm.sh` printed nothing on macOS | Apple's disassembler writes `fmax.4s v0, v1, v2` (not `fmax v0.4s, ...`) and labels the first function in each Mach-O section `ltmp0` | take symbols from `nm`, match both syntaxes |
| ImageNetV2 download "not a gzip file" | the Hugging Face `.tar.gz` files are plain tar | open with `r\|*` (auto-detect) |
| Calibration sweep crashed | ORT 1.30 checks that the calibration method matches the one recorded in the cache | pass the cache's method |
| Later steps got "permission denied" | energy steps ran Python under `sudo`; `mkstemp` files are 0600, so the manifest became root-only | normal file mode, chown back to the user, ownership repair in `run_m3.sh` |
| AI Hub check couldn't find the model | asking for `q.onnx` produced `q.onnx.onnx.zip` | unzip safely and find the `.onnx` |
| 8-bit I/O "output dtype float32, expected uint8" | AI Hub returns `--quantize_io` outputs already dequantized | decide the form from the data: values sit on the output grid within 6e-6 of a step, so they are dequantized, and the I/O parameters I read from the graph match what AI Hub compiled |
| Evidence generator wouldn't load | nested same-quote f-strings need Python 3.12; the venv is 3.11 | rewrote them; every file now compiles under 3.11 |

## Results that held up

* **ONNX Runtime static per-channel INT8:** 2.70x faster than FP32 (3.21 → 1.19 ms p50), −0.20 pp on
  the locked 1,988-image test split (CI −1.26 to +0.80) and +0.48 pp on the independent ImageNetV2
  holdout (n = 208, so CI ±2.4 pp).
* **XNNPACK INT8 lowering:** agrees with its own PT2E reference on 90.66% of predictions, and all 181
  disagreements are near-ties within the measured rounding noise. Single-op probes pass on the M3.
* **Core ML:** FP16 on the Neural Engine runs at 0.489 ms and 2.48 mJ per inference vs 3.458 ms and
  20.21 mJ for FP32 on the CPU, with ANE placement from MLComputePlan. FP16 failed my first contract
  (max |Δlogit| ≤ 0.1) on every engine including the CPU, which told me the limit measured fp16
  arithmetic, not the backend. Contract v2: accuracy equivalence plus accelerator drift within 2x
  of fp16-on-CPU drift (`configs/validation_policy.json`).
* **Sustained load on a fanless laptop:** Core ML on the Neural Engine lost about 6% throughput over
  30 minutes at 1.87 mJ per inference; ONNX Runtime INT8 on the CPU lost about 23% over 10 minutes at
  10.7 mJ.
* **Snapdragon (AI Hub):** INT8 with 8-bit I/O at 0.186 ms vs 0.366 ms for FP32 QNN, +0.80 pp top-1
  (CI −1.0 to +2.6, n = 500). It changes about 1 in 15 individual predictions (93.4% agreement), so
  I don't call it identical to FP32, and with n = 500 I can't claim non-inferiority at 1 pp.

## Deployment behaviour (experiments/deployment.py)

* **Cold start:** Core ML on the Neural Engine takes about 3.9 s to load in a fresh process vs about
  0.87 s for ONNX Runtime, then its first inference is 2 ms. PyTorch MPS loads in about 1.4 s but its
  first inference takes about 160 ms (Metal kernel setup) vs 4 ms for ONNX Runtime.
* **Batch 1 is the wrong place for the GPU:** PyTorch MPS takes about 7 ms per image at batch 1, slower
  than ONNX Runtime on the CPU (3.0 ms) and 14x slower than the Neural Engine (0.5 ms). It only pays off
  with batching: FP16 goes from 137 to 603 images/s between batch 1 and 16. ONNX Runtime on the CPU
  doesn't gain from batching.
* **Concurrency:** the Neural Engine saturates at about 2,240 images/s with a single client; more
  clients only add waiting. ONNX Runtime INT8 gains about 29% going from 1 to 4 clients, then flattens.
  PyTorch MPS doesn't scale at all: its latency doubles with each doubling of clients.
* **Queueing knee:** with random arrivals into one ONNX Runtime INT8 worker, median queue time is
  0.17 ms at 25% load, 30 ms at 90%, and the queue grows without bound at 110% (1.6 s median).
* **No leaks** over 20 load/unload cycles for ONNX Runtime, Core ML or PyTorch MPS.
* **Not quoted:** Core ML open-loop queue times at low load (2-3 ms) are probably my Python load
  generator falling behind at 500+ requests/s, and PyTorch CPU's drop at batch 16 (32 images/s) is a
  single unexplained measurement.

## Regression noise (A/A)

Three nominally identical runs on the M3 differ by up to 1.8% in p50 latency, 4.4% in p90 and 14.5%
in p99. Those are now the detector's noise floors (`configs/regression_noise_m3.json`), and the two
A/A comparisons raised 0 false regressions.

## Energy-run slowdown: ruled out, not explained

In the first two energy runs (Nov 30, 20:53 and 22:28) bf16 and Llama-1B decoded at 36-47 tok/s
against 82-85 and 113-119 in the benchmark runs; 4-bit and 8-bit Qwen were unaffected. I tested
every cause I could think of, and none of them reproduces it:

* **Running as root, the powermetrics sampler, all models resident** (`experiments/llm_conditions.py`,
  user and root, interleaved): bf16 ran at 80-83 tok/s in every condition. Root cost about 12% for
  Llama and 4-bit Qwen, which is real but small.
* **Cold first call:** I added a warm-up generation and recorded the cold call separately. Cold
  first calls ran at normal speed (bf16 80.5 and 83.7 tok/s), so that wasn't it either.

The third energy run (Dec 1, 10:33, same command, same order) ran at benchmark speed: bf16 84.9,
Llama 118.4 tok/s. So the slowdown is real in the first two runs, gone in the third, and
unexplained. Both slow runs came late in a long session after hours of sustained load, so system
state (heat, memory) is the leading suspect, but I haven't shown it. The slow runs' energy numbers
stay rejected by the speed check.

What the clean energy runs do show: SoC energy per token barely falls with quantization even though
speed triples. 8-bit and 4-bit Qwen reproduce across three runs (46.8-47.9 and 41.4-41.6 mJ/token);
bf16 has one clean run at 49.5 mJ/token. Power rises with decode speed, so a 2.9x faster model is
only about 16% cheaper per token.

## Still open


* The cause of the energy-run slowdown in the first two runs (see above).
* Core ML energy per inference moved between two runs (FP32 CPU 20.2 vs 27.9 mJ, Neural Engine 2.5 vs
  2.8 mJ), so I quote the Neural Engine advantage as 8-10x, not a single number.
* 4-bit Qwen decode varied between runs (246 vs 208 tok/s). The slower run started right after
  8 minutes of GPU training, so heat is the likely cause, but that's one run each.
