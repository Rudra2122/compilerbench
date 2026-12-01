# Remaining limitations (V3, after the first M3 run)

Ordered by how much they matter for what can be claimed.

1. **One main M3 run.** The headline numbers come from run `20261130-151005-81cb89`. A/A runs
   (`tools/aa_calibrate.py`) measure run-to-run noise for the stage 3 metrics; other stages have one
   run each.
2. **Thermal state is not controlled.** The Air is fanless. 4-bit Qwen decode varied 246 vs 208 tok/s
   between runs, the slower one right after 8 minutes of GPU training. Sustained results record AC
   power and thermal pressure at start, not ambient temperature.
3. **Energy-run slowdown.** bf16 and Llama-1B decoded 2-3x slower inside the energy runs, so their
   energy numbers are rejected. `experiments/llm_conditions.py` tests root vs user, the powermetrics
   sampler, and co-resident models; if none explains it, it stays open.
4. **Small holdout.** ImageNetV2 gives n = 208 for our 10 classes: CI about ±2.4 pp on the paired
   delta. AI Hub accuracy uses n = 500 (CI about ±1.8 pp), too wide to claim 1 pp non-inferiority.
5. **XNNPACK INT8 contract stays failed.** All 181 model-level disagreements with the PT2E reference
   are near-ties within rounding noise, but agreement (90.66%) is under the 99% gate. I report both.
6. **FP16 contract v2 is relative.** Accelerator drift is judged against fp16-on-CPU drift in the
   same run (2x margin), not against an independent IEEE fp16 reference.
7. **QAT and AdaRound budgets are small.** QAT: 1,500 steps, 2,000 images, flip augmentation only.
   AdaRound: 1,000 iterations at lr 1e-2 on 64 images (the paper uses 10-20k at 1e-3). AdaRound's
   regression may be partly budget.
8. **QAT's 1000-way accuracy is not comparable to the pretrained model's.** Fine-tuning on 10 classes
   teaches a class prior. Only QAT vs its FP32 control, or 10-way top-1, is a quantization result.
9. **CLE trade-off.** Exact ReLU6 costs float `Min` ops (5.44 vs 3.12 ms per-tensor); the ReLU swap
   changes the model. Bias absorption is not implemented.
10. **Placement is planned, not traced.** MLComputePlan, AI Hub per-layer units, ExecuTorch op counts.
    No Instruments automation.
11. **Energy is SoC-level** (powermetrics). No per-process attribution.
12. **Bandwidth figures are lower bounds**: weights + KV cache bytes per token for LLMs, streaming
    reads for the kernel peak; caches and activations are not counted.
13. **Deployment experiment does not cover memory pressure or large inputs** (MobileNetV2 is fixed
    at 224x224; controlled memory pressure on an 8-16 GB laptop risks swapping the whole machine).
14. **Compiler passes are graph-level only** (no layout transformation, scheduling or codegen).
15. **Investigator is rule-based**; "confirmed" needs an ablation run in the store.
16. **ORT INT8 on x86 without VNNI saturates** int16 pair sums with full-range int8 weights (found by the first GitHub CI run). All M3 results are on ARM, which is exact; x86 comparisons need VNNI or reduce_range.
17. **CI on GitHub** runs the lightweight set (torch-dependent tests skip); the full suite and the
    hardware tests run on the M3 through `run_m3.sh`.
