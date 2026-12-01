# The questions, and what I can actually point to

Numbers are from the M3 run `20261130-151005-81cb89` (see `docs/M3_RESULTS.md` for sources) unless
marked otherwise. `docs/M3_FINDINGS.md` has the longer story behind the corrections.

1. **Why did dynamic INT8 slow down inference?** On the M3 it is 10.76 ms vs 3.21 ms for FP32 with
   default threads. Measured per component, ConvInteger dominates the dynamic chain; the dynamic
   range pass (DynamicQuantizeLinear) is a small share. My V2 explanation blamed the range pass and
   was wrong.
2. **Why per-channel for MobileNetV2?** Depthwise channel ranges spread 32.9x (median) vs 5.1x
   pointwise, worst layer 2,207x, so one scale per tensor leaves small channels with a fraction of
   an int8 step. Result: per-tensor −1.19 pp, per-channel +0.21 pp (dev, n = 1,937).
3. **Why did entropy calibration lose accuracy?** −3.77 pp on the M3. ORT's default entropy setup
   collapses to very few candidate thresholds; I built an independent KL search and a sweep over
   images x bins x seeds to separate estimator behaviour from calibration-set noise.
4. **How do you know XNNPACK lowering is correct?** Single-op probes match PT2E within 1 LSB on the
   M3. At model level the INT8 lowering agrees with its own PT2E reference on 90.66% of predictions,
   and all 181 disagreements are near-ties within measured rounding noise. The contract still says
   "failed_validation" because agreement is under 99%; I report both.
5. **Did you evaluate the fastest QNN model?** Yes now: INT8 with 8-bit I/O, 0.186 ms, +0.80 pp
   (CI −1.0 to +2.6, n = 500), 93.4% agreement. I found AI Hub returns those outputs already
   dequantized (on the output grid within 6e-6 of a step), which also confirmed the I/O parameters
   I read from the graph.
6. **Is 356x meaningful?** No. It's delegation (164x, against a reference-kernel baseline) times
   INT8 (2.17x on the same backend). I quote them separately.
7. **What did you implement yourself?** Compiler IR and passes, the integer reference, AdaRound, the
   NEON kernels, the LLM benchmark, the deployment/load experiments, and the run, contract,
   statistics, telemetry, regression and investigator infrastructure. Frameworks do export, PTQ
   calibration, QAT fake-quant and lowering.
8. **How do you know it ran on the Neural Engine?** MLComputePlan: 100% of ops planned on the Neural
   Engine for the FP16 ANE variant. That's Core ML's plan, not a hardware trace; Instruments would be
   the trace.
9. **Compute- or memory-bound?** LLM decode reads every weight per token, so it's bandwidth-bound:
   54-86% of a measured GPU read peak. My first version divided by a CPU-thread peak and got 123%,
   which is how I learned to measure the peak on the same engine that does the work. The int8 GEMV
   kernel reaches 42.8 GB/s, 63% of the measured 67.6 GB/s CPU read peak.
10. **How do you measure energy?** powermetrics interval averages integrated over the exact window,
    coverage reported, gross and idle-subtracted separately, SoC-level. I only keep an energy
    number if the model ran at benchmark speed during the energy window and it reproduces.
11. **What happens after 30 minutes?** On the fanless Air, Core ML on the Neural Engine lost about
    6% throughput over 30 minutes; ONNX Runtime INT8 on the CPU lost about 23% over 10 minutes.
12. **Reproducibility?** Run manifests with model/dataset/preprocessing hashes, ID-aligned
    references, atomic publication, a dataset sha256 lock, failure-injection tests, and A/A runs to
    measure how much identical runs differ on this machine.
13. **What if the compiler produces wrong output?** Contracts fail the stage or block promotion,
    the report shows it, and regression detection treats any correctness failure as a regression.
14. **How do you detect regressions?** CI of the relative change of a quantile from raw samples,
    with thresholds raised to the A/A noise measured on the M3 (`configs/regression_noise_m3.json`).
15. **How does the investigator find a root cause?** It mostly doesn't claim one: it reports
    differences, hypotheses and missing evidence; "confirmed" requires an ablation run.
16. **Biggest mistake you caught?** QAT "beating" FP32 by 19.9 pp. It was the 10-class prior the
    fine-tune learned. Against an FP32 control with the same recipe, the quantization effect is
    +0.15 pp, not significant.
17. **Is your test set really held out?** The Imagenette test half is held out from tuning (I tuned
    on dev only) but comes from the same distribution. The ImageNetV2 holdout is independent: read
    once with `CB_FINAL_EVAL=1`, every access logged, n = 208, so I quote the paired delta vs FP32.
18. **QAT, AdaRound, CLE?** All three on one pipeline with paired statistics. Per-channel PTQ was
    already lossless (+0.21 pp), AdaRound regressed (−2.17 pp), QAT matched its FP32 control. CLE's
    exact ReLU6 variant recovers per-tensor accuracy (−1.80 → +0.00 pp) but costs float `Min` ops
    (5.44 vs 3.12 ms); the paper's ReLU swap is fast but changes the model (−1.00 pp).
19. **What happens at first launch and under load?** `experiments/deployment.py`: cold start
    (import, load, first inference, peak RSS) in a fresh process, batch scaling, closed- and
    open-loop concurrency with queue time separated from service time, and a repeated-load leak
    check, across PyTorch CPU/MPS, ONNX Runtime and Core ML. Numbers in `docs/M3_RESULTS.md`.
20. **Remaining limitations?** `docs/REMAINING_LIMITATIONS.md`.
