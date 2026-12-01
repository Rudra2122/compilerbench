# Remaining limitations (V3)

Ordered by how much they matter for what can be claimed.

1. **No V3 result exists on the M3 or AI Hub until `./scripts/run_m3.sh` runs.** Everything was built and tested in a Linux x86_64 container (and, for the LLM path, on a tiny local MLX model). Evidence files named `*_linux_x86_64.json` show methods, not M3 performance.
2. **Resume lines are only as good as the M3 run.** `docs/RESUME_LINES.md` is generated from results; until it exists, the old "LLM power project" and "92% of peak" lines are unsupported. The bandwidth percentage will be whatever the M3 measures.
3. **XNNPACK int8 lowering is not yet explained at model level.** Operator probes pass on x86; the margin analysis on the full dev split and the ARM64 probes run in `run_m3.sh`. If disagreements beyond the noise bound remain, the contract stays failed and those samples need layer-by-layer localization.
4. **Holdout size.** ImageNetV2 gives about 10 images per class per variant: ~300 images for our 10 classes after de-duplication. That is independent data, but the CI on absolute accuracy is about ±5 pp; the paired Δ vs fp32 (same images) is much tighter and is the number to quote. Larger independent data for these classes would need ImageNet val access or new labelled images.
5. **Distribution shift on the holdout.** ImageNetV2 is known to be harder than ImageNet val (Recht et al. report a 11–14 pp drop for typical models). Expect lower absolute top-1 there; the comparison that matters is quantized vs fp32 on the same images.
6. **QAT recipe is simple.** Cosine LR, BN switched to running statistics at 50% of training (by moving the exported model to eval mode, not a per-module freeze), observers frozen at 75%, flip augmentation only, 2,000 training images. It fine-tunes on Imagenette train, which is part of the data the pretrained weights saw.
7. **AdaRound is weights-only, layer-wise, with lr 1e-2 and 1,000 iterations** to fit a laptop budget (the paper: lr 1e-3, 10–20k iterations). Activations are quantized afterwards by the same ORT PTQ as the baseline.
8. **CLE trade-off.** The exact variant keeps ReLU6 by inserting per-channel `Min` ops that ORT runs in float (on the dev VM in smoke mode: ~2.5x slower per-tensor model). The paper's variant (ReLU6 → ReLU) keeps speed but changes the fp32 model; both are measured, neither is free. Bias absorption is not implemented.
9. **The independent int8 reference is checked against ORT kernels, not wired to XNNPACK's per-op weights.** The XNNPACK probe compares against PT2E in output LSBs.
10. **Quantized-I/O on Snapdragon** reads the I/O parameters from the QDQ graph and verifies them empirically (dtype check, agreement with float-I/O within one output step); no AI Hub API states them directly.
11. **Execution precision on QNN and Core ML is recorded as unknown** unless compiler/runtime artifacts state it.
12. **Placement is planned, not traced** (MLComputePlan, AI Hub per-layer units, ExecuTorch op counts). No Instruments automation.
13. **Energy is SoC-level** (powermetrics). Per-process attribution is not possible; incremental energy depends on a stable idle baseline.
14. **LLM bandwidth utilization is a lower bound**: weights + KV cache bytes per token, not activations or cache effects. Ollama and MLX timings have different boundaries (server-side ns vs in-process wall clock) and are labelled, not mixed.
15. **Compiler passes are graph-level only** (no layout transformation, scheduling or codegen).
16. **Kernel bandwidth probe can be beaten** by a well-blocked kernel on some shapes; the bandwidth-peak benchmark sweeps threads and ops on 2 GiB buffers to reduce this, but it is still "best simple streaming code", not a hardware maximum.
17. **Investigator is rule-based**; "confirmed" needs an ablation run recorded in the store; the optional LLM rewrite is rejected if it adds numbers not in the evidence.
18. **Thresholds** in validation_policy.json and regression_policy.json are justified starting points; recalibrate with M3 A/A noise.
19. **Dev-container versions differ** (onnxruntime 1.29 there, 1.30 pinned for the M3).
