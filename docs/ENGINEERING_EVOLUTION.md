# Engineering evolution: V1 → V2 → V3

V1 and V2 history (unseeded weights, wrong op counting, ONNX export failures,
ExecuTorch import problems, TinyCNN → MobileNetV2) is in the README's V1 section and
docs/QUANTIZATION.md and is kept as is.

V3 is about making every V2 number defensible: what was measured, under exactly
which configuration, whether it is numerically correct, and what is still unknown.

## Master table

Legend: ✅ implemented and tested in the dev container · 🟡 implemented, result needs the M3 / AI Hub · ⬜ not implemented

| # | Initial limitation (V2) | V3 solution | Validation evidence | Status |
|---|---|---|---|---|
| 1 | Resume describes an LLM power project and a 92%-of-peak kernel the repo does not contain | LLM workload (MLX + Ollama: speed, perplexity, bandwidth, energy per token), NEON int8 GEMV vs a measured bandwidth peak, and `tools/collect_evidence.py`, which drafts resume lines only from measured results | MLX path tested on a tiny local model; 1,992 kernel cases | 🟡 numbers from `run_m3.sh` |
| 2 | XNNPACK int8 92% agreement with its own reference, unexplained | operator probes + margin analysis + explanation-gated contract | xnnpack probes 8/8 within 1 LSB (x86) | 🟡 model level on M3 |
| 3 | Fastest QNN variant (quantized I/O) never evaluated for accuracy | qparams read from the QDQ graph, host quant/dequant, dtype checks, qio vs float-I/O agreement, paired accuracy | 3 mock tests + hardware test | 🟡 AI Hub |
| 4 | ORT graph dump at EXTENDED, benchmark at ALL | single SessionConfig for dump, profile, timing; hash stored | integration test; x86 shows NCHWc vs FusedConv | ✅ |
| 5 | Numerical discrepancies printed, never failed a run | contracts with justified thresholds, promotion gate | 9 tests | ✅ |
| 6 | Reference logits reused by filename, compared by position | immutable runs, identity hashes, ID-aligned references | 13 failure-injection tests | ✅ |
| 7 | Smoke/production share logical names | separate cache, run root and mode check | test | ✅ |
| 8 | One RNG for calibration and eval order; silent short reads; `if limit:` | independent RNG streams, hashed dev/test membership, strict count validation | 23 data tests | ✅ |
| 9 | Cache files not tied together; download integrity by length only | generation manifest + sha256, atomic publish, archive sha256 lock, safe extraction, retries/timeouts | tests incl. unsafe tar, interrupted build | ✅ |
| 10 | Selection and evaluation on the same 3,925 images | dev / locked test split, plus an independent locked **ImageNetV2 holdout** (unseen by the weights and by every decision), streamed and hash-pinned | 3 tests (extraction, missing class, split independence + dedup) | ✅ code, 🟡 numbers |
| 11 | n=200 on-device, equal accuracy treated as equal | stratified sample, per-sample predictions, paired CI, McNemar, non-inferiority | unit tests reproduce the 77.5 vs 77.5 / 96% case | 🟡 AI Hub |
| 12 | Dynamic int8 slowdown explained by naming ops | per-component single-op timing | ConvInteger 87–96% of the chain (x86) | 🟡 M3 |
| 13 | Per-channel benefit shown by weight ranges only | weight SQNR, one-layer sensitivity (both directions), depthwise/pointwise groups | smoke-run plumbing | 🟡 M3 |
| 14 | Entropy calibration −3.67 pp, cause unknown | independent KL threshold search (abs and centered windows), calibration sweep | unit tests on synthetic distributions | 🟡 M3 |
| 15 | PTQ only, no alternatives | mixed precision, bias correction, **CLE** (exact and ReLU variants, as a compiler pass), **AdaRound** (int8 weights verified bit-exact after ORT quantization), **PT2E QAT** on the XNNPACK path | 5 tests; 53/53 AdaRound layers exact in smoke | ✅ code, 🟡 accuracy on M3 |
| 16 | No transformation implemented by me | IR, verifier, BN fold, const fold, DCE, Conv+act fusion | 18 tests incl. full MobileNetV2; −65% activation bytes | ✅ |
| 17 | No independent int8 reference | integer conv/add with explicit rounding modes and overflow detection | matches ORT QLinearConv/QLinearAdd | ✅ |
| 18 | No kernel I control | scalar / autovec / unrolled / NEON / tiled / threaded, matched-bandwidth benchmark, asm inspection | 1,581 correctness cases | ✅ x86; 🟡 NEON on M3 |
| 19 | 100 iterations, sorted, p50/p90, one session | stabilizing warmup, raw ordered samples, sessions, interleaving, p99 only when estimable, drift, CIs | 10 tests | ✅ |
| 20 | 356x headline mixes two mechanisms; unequal sample sizes | per-mechanism speedups, common-subset accuracy | stage 4a output | ✅ |
| 21 | Warm sequential batch-1 only | cold start, repeated-load leak check, batch scaling, open/closed-loop concurrency, sustained runs | tests for queueing/throughput | 🟡 M3 |
| 22 | No energy, no thermal | powermetrics/process/memory/thermal collectors, interval-aware energy integration, sustained experiment | 12 tests (fixtures) | 🟡 M3 |
| 23 | No Apple-native backend | Core ML stage with precision/compute-unit matrix, MLComputePlan placement, contracts | conversion tested on Linux | 🟡 M3 |
| 24 | No regression detection | SQLite store with metric contracts, CI-based detector, A/A noise calibration | 9 tests | ✅ |
| 25 | Static Markdown only | FastAPI + **React/TypeScript** dashboard (trade-off explorer, distributions, operator drill-down, history, LLM panel, regressions, investigation, freshness, CSV) | API tests, strict tsc, vitest, headless-browser render | ✅ |
| 26 | No automated investigation | rule-based, evidence-grounded investigator, numeric-claim validator, untrusted-text handling, optional LLM rewrite | 9/9 labelled scenarios | ✅ |
| 27 | AI Hub: broad except, unbounded waits, first output, partial results look complete | typed failures, timeouts, bounded retries, resumable ledger, named outputs, explicit status | 13 mock tests | ✅ logic, 🟡 device |
| 28 | qnn_fp32 named as if fp32 executes | precision record with explicit unknowns; op counts vs time share separated | — | ✅ |
| 29 | Report combines fixed filenames | identity-checked, checksum-checked, atomic publish; failed runs never overwrite | 4 tests (found and fixed a status-override bug) | ✅ |
| 30 | No test suite | 170 Python tests + 5 frontend tests + kernel tests + hardware-gated suites + failure matrix (51/53) | docs/FAILURE_VALIDATION.md | ✅ |
| 31 | No CI | 7 workflows (unit, integration, smoke, numerical, frontend, macOS hardware, self-hosted perf) | — | ✅ written; unit/kernel/frontend jobs verified locally in a clean Python 3.11 env; run on push |
| 32 | Real-device work was manual and partial | `scripts/run_m3.sh`: every M3 + AI Hub step, resumable, logged | — | ✅ ran end to end on the M3 (run 20261130-151005-81cb89) |

## Bugs V3 found (not in the roadmap)

* Preprocessing was not torchvision's (456/760 aspect ratios differ). RCA §3.
* ExecuTorch program buffer lifetime (latent segfault). RCA §5.
* ORT dynamic-quantization explanation named the wrong dominant cost. RCA §1.
* AdaRound with an element-wise-mean reconstruction loss never changed a rounding decision (the regularizer dominated); fixed by summing over channels as the reference implementations do, caught by a unit test.
* `save_stage_result` let a payload override its own status; caught by a report test.

## Bugs and wrong conclusions the M3 run found

Details and numbers in docs/M3_FINDINGS.md.

* QAT "beat" FP32 by 19.9 pp: the 10-class prior learned by fine-tuning, not quantization. Added an FP32 control and 10-way metrics; the quantization effect is +0.15 pp (n.s.).
* LLM decode at 102-123% of peak: GPU traffic divided by a CPU-thread peak. Now measured against a GPU read peak.
* LLM speed and energy taken from a single-rep energy run in which bf16/Llama ran 2-3x slow; energy sentence had its sign backwards. Now pooled from benchmark runs, energy kept only at benchmark speed and when reproduced.
* Kernel "58.6x over scalar" compared 4 threads with 1. Dropped; bandwidth % kept.
* FP16 contract (max |Δlogit| ≤ 0.1) failed fp16 on every engine, CPU included: it measured fp16 arithmetic. Contract v2 judges accelerator drift against fp16-on-CPU drift plus accuracy equivalence.
* macOS-only tool and environment bugs: Apple NEON disassembly syntax and Mach-O `ltmp0` labels, plain-tar ".tar.gz" archives, ORT 1.30 calibration-method check, root-owned 0600 files from sudo steps, AI Hub zipped ONNX downloads, AI Hub's already-dequantized 8-bit outputs, Python 3.12-only f-strings in a 3.11 venv.
* First GitHub CI run: the integer reference disagreed with ORT's QLinearConv by up to 103 LSB on GitHub's runner but matched exactly on the dev VM and the M3. GitHub's x86 runner has no VNNI, so ORT's u8s8 kernel (vpmaddubsw) saturates int16 pair sums with full-range weights; VNNI and ARM accumulate in int32. Depthwise (different kernel) was unaffected. The exactness test now uses 7-bit weights (cannot saturate); the full-range test runs only where the hardware is exact. Consequence: ORT INT8 numbers from x86 machines without VNNI are not comparable to the M3's unless weights are quantized with reduce_range.
