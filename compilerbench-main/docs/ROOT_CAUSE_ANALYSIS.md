# Root-cause analyses (V3)

Each entry follows the engineering case-study template. Status is explicit:
**measured here** means it was run in the Linux x86_64 development container
(evidence file linked); **pending M3** means the code exists and is tested, but the
result that matters must come from the MacBook Air M3. No M3 number in this file
was produced by V3 code yet.

---

## 1. Dynamic INT8 is slower than FP32

**Initial implementation.** V1 used `quantize_dynamic` on TinyCNN (6.8x slowdown). V2 kept it as a baseline on MobileNetV2: 10.19 ms vs 2.94 ms FP32 on the M3 (all threads).

**Initial explanation (V2).** "Every Conv becomes DynamicQuantizeLinear (an extra min/max pass) + ConvInteger, whose CPU kernel is less optimized than QLinearConv." Two causes, neither quantified; an op histogram was the only evidence.

**Root-cause method.** `experiments/dynamic_int8_breakdown.py` builds single-operator ONNX graphs for five MobileNetV2 conv shapes and times each component under one SessionConfig, interleaved:
FP32 Conv | DynamicQuantizeLinear alone | ConvInteger on a pre-quantized input | the full dynamic chain | QLinearConv (static).

**Result (measured here, ORT 1.29, x86_64, 1 thread; [evidence](evidence/dynamic_int8_breakdown_linux_x86_64.json)).**

| Shape | dynamic / fp32 | DQL share of dynamic | ConvInteger / QLinearConv |
|---|---|---|---|
| stem 3x3 s2 | 7.0x | 1.6% | 3.8x |
| expand pw 24→144 @56 | 4.6x | 1.3% | 14.5x |
| depthwise 144 @56 | 12.3x | 2.6% | 20.4x |
| project pw 144→32 @28 | 4.4x | 9.9% | 10.1x |
| late pw 960→160 @7 | 5.1x | 3.6% | 14.5x |

**Conclusion.** The range-estimation pass the V2 docs emphasised is a small share (1–10%); ConvInteger is 87–96% of the dynamic chain. The slowdown is the ConvInteger kernel itself, 4–20x slower than QLinearConv on the *same* quantized input, worst on depthwise. V2's explanation named the right operator but the wrong dominant mechanism. docs/QUANTIZATION.md §1 now carries this correction.

**Remaining.** Pending M3: MLAS on ARM64 has different int8 kernels; the ratio could differ. Multi-thread breakdown not yet run.

---

## 2. XNNPACK INT8 agrees with its own PT2E reference on only 92% of predictions

**Initial limitation.** V2 separated quantization error from lowering error (each `.pte` vs its own PyTorch reference) but did not explain 8% disagreement with max |Δlogit| 4.2.

**Challenge.** "How do you know this is rounding and not a compiler bug?"

**Method.** Two independent pieces of evidence, both required before the `int8_backend_lowering` contract passes (`validation/error_localization.py`):

1. *Operator level* (`validation/xnnpack_probe.py`): every op pattern MobileNetV2 uses (3x3 conv, pointwise, depthwise, residual add, ReLU6, conv+BN+ReLU6, extreme inputs, linear) is lowered alone through the same PT2E → XNNPACK path and compared with the PT2E reference in output LSBs, with delegation verified.
2. *Model level*: for each disagreement, is the reference's top-1/top-2 margin smaller than the rounding noise on that margin, measured on the samples where both agree? Disagreements beyond that bound are listed by sample ID as unexplained.

**Result so far (measured here, x86_64 XNNPACK, ExecuTorch 1.5.1; [evidence](evidence/xnnpack_probe_linux_x86_64.json)).** All 8 single-op probes are delegated and within 1 LSB of PT2E; 0.02–0.09% of output elements differ by exactly 1 LSB, none by more. That supports "rounding, not a semantic bug" at operator level.

**Pending M3.** The model-level margin analysis on the full dev split, and the probes on ARM64 XNNPACK microkernels. If any disagreement lies beyond the noise bound, the contract fails and those samples are the next thing to investigate (layer-by-layer with `validation/activation_capture.py` on the PT2E side). The test was not weakened to force a pass.

---

## 3. "torchvision's standard eval transform" was not exactly torchvision's

**Found by.** `tests/unit/test_preprocessing.py`, which compares our cached preprocessing against `torchvision.transforms` pixel for pixel.

**Root cause.** V2 resized the long side with `round()` and center-cropped with floor division. torchvision uses `int()` truncation and `int(round((d - 224) / 2))`. On images with short side 320 (Imagenette 320 px), the two differ on **456 of 760** plausible aspect ratios (one-pixel shift of the resize or the crop).

**Fix.** `orchestration/dataset.preprocess_pil` now matches torchvision exactly (test passes on 9 aspect ratios, max abs diff < 1e-5 after normalization). The preprocessing spec is versioned and hashed into every run manifest, so V2 and V3 caches cannot be mixed.

**Consequence.** V2's 79.03% was measured with slightly different crops. The effect on accuracy is unknown until the M3 rerun; expect a small change in either direction.

---

## 4. The graph used to explain ORT performance was not the graph that was benchmarked

**V2.** `runtime_ops()` dumped the optimized graph at `ORT_ENABLE_EXTENDED`; benchmarks ran at `ORT_ENABLE_ALL`.

**Evidence it matters (measured here, x86_64).** Under ALL, the fp32 graph that actually runs is `52 Conv (NCHWc) + ReorderOutput`, i.e. a layout transformation, while EXTENDED shows `35 FusedConv + 17 Conv`. On ARM64 the NCHWc transformer is not used, so the M3 difference may be smaller, but "may" is the point: it has to be the same config.

**Fix.** `backends/ort_session.py` is the only way to create a session; the graph dump, the profiler trace and the timed session use the same `SessionConfig`, whose sha256 is stored with each result. `tests/integration/test_ort_session_and_report.py` checks that every node in the profiler trace exists in the dumped graph.

---

## 5. ExecuTorch segfault when benchmarking programs after loading all of them

**Symptom.** Rewriting stage 4a to evaluate all programs first and benchmark them afterwards (needed for interleaved timing) segfaulted in `forward()`.

**Root cause.** `_load_for_executorch_from_buffer(buf)` does not copy or own the program bytes. V2 kept only the last loop iteration's buffer alive; it worked by accident because each program was benchmarked immediately after loading. The same latent bug existed in the probe script.

**Fix.** Buffers are held in a dict for the lifetime of their modules (stage 4a, probe, sustained-power loader), with a comment at each site.

---

## 6. A re-saved stage result could silently flip its status to complete

**Found by.** `test_report_refuses_incomplete_stage`.

**Root cause.** `save_stage_result` built the document as `{control fields, **payload}`, so a payload that still contained `"status": "complete"` overrode the `incomplete` status passed by the caller, and the report would have published it.

**Fix.** Control fields are applied last; payloads from another run or stage are rejected; regression test added.

---

## 7. Our compiler passes vs ONNX Runtime's optimizer

**Question.** "Which transformation did you implement yourself?"

**Implementation.** `compiler/`: SSA IR with ONNX import/export, verifier, pass manager; Conv–BN folding, constant folding (ONNX reference evaluator), DCE + Identity elimination, Conv+activation fusion into `com.microsoft.FusedConv`. Legality conditions are enforced and counted when a pattern is skipped.

**Validation.** Numerical equivalence against ORT with ORT's own optimizer disabled, on unit patterns (grouped/depthwise/no-bias/zero-variance/shared weights) and on a BN-preserving MobileNetV2 export with randomized BN statistics: 52 BN folded, 35 Conv+ReLU6 fused, outputs within 1e-3.

**Performance (measured here, 1 thread; [evidence](evidence/compiler_passes_linux_x86_64.json)).** Intermediate tensors 151 → 64; activation bytes written 78.7 MB → 27.6 MB (−65%); p50 13.9 → 12.8 ms (−8%) with ORT's optimizer off. ORT's full optimizer reaches 6.0 ms. So graph-level fusion removed most of the activation traffic but bought little time; the rest of ORT's speedup comes from layout (NCHWc on x86) and kernel selection, which these passes do not do. FusedConv in the graph is not a claim that one machine kernel ran.

---

## 8. Kernel efficiency was first reported against the wrong bandwidth baseline

**First attempt.** Compared each kernel with a single-threaded, -O2 triad of fixed size: several results came out above 100% of "measured bandwidth", which is impossible and meant the baseline, not the kernel, was wrong.

**Fix.** `kernels/benchmark.cpp` compares each kernel with a probe of the same working-set size, stream pattern, thread count and compiler flags, measured before and after the kernel, and reports the spread between the two probes.

**Result (measured here).** The VM's bandwidth is unstable (probe spread up to 45%), so these numbers only demonstrate the method ([evidence](evidence/kernels_linux_x86_64.json)). Two findings are robust to the noise and are confirmed by the disassembly (`tools/inspect_asm.sh`): the scalar baseline has zero packed instructions; `sgemv_autovec` is no faster than scalar because without `-ffast-math` the compiler cannot reorder the float reduction (1 packed op), while the hand-blocked `sgemv_tiled` is 2–5x faster than scalar (classifier shape vs 8192x8192). NEON variants run only on the M3.
