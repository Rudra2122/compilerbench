"""Failure-injection checklist -> test results. Generates docs/FAILURE_VALIDATION.md.

    python -m pytest tests --junitxml=build/junit.xml
    python tools/failure_matrix.py build/junit.xml

A scenario is marked done ONLY if every test mapped to it ran and passed in the
given junit file. Skipped (e.g. hardware) counts as not done. Scenarios with no
mapped test are listed as not implemented.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

F = "tests/failure/test_data_integrity.py::"
A = "tests/failure/test_corrupted_artifacts.py::"
I = "tests/unit/test_integer_conv.py::"
V = "tests/unit/test_validation.py::"
C = "tests/compiler/test_passes.py::"
H = "tests/integration/test_aihub_mock.py::"
R = "tests/integration/test_ort_session_and_report.py::"
G = "tests/analytics/test_regression_and_api.py::"
Q = "tests/unit/test_quantization_and_bench.py::"
T = "tests/unit/test_telemetry.py::"
P = "tests/unit/test_preprocessing.py::"
HW = "tests/hardware/"
AD = "tests/unit/test_adaround.py::"
LL = "tests/integration/test_llm_workload.py::"

MATRIX = {
    "Numerical correctness": [
        ("NaN and infinity outputs", [V + "test_contract_fails_on_nan_and_shape", A + "test_reference_rejects_nan", H + "test_stack_outputs_contract"]),
        ("Incorrect tensor shape", [V + "test_contract_fails_on_nan_and_shape", H + "test_stack_outputs_contract"]),
        ("Incorrect tensor dtype", [H + "test_stack_outputs_contract", H + "test_qio_round_trip_and_dtype_check", P + "test_normalize_rejects_wrong_input"]),
        ("Wrong quantization zero point", [I + "test_zero_point_out_of_range_rejected"]),
        ("Invalid quantization scale", [I + "test_invalid_scale_rejected"]),
        ("Integer accumulator overflow", [I + "test_accumulator_overflow_detected"]),
        ("INT8 saturation boundaries", [I + "test_extreme_activations_saturate_not_wrap", I + "test_saturation_behaves_like_relu6_clip"]),
        ("Near-tied prediction logits", [V + "test_margin_analysis_separates_near_ties_from_real_flips"]),
        ("Depthwise convolution mismatch", [I + "test_qlinearconv_matches_ort", C + "test_bn_fold_equivalent"]),
        ("Unexpected operator fallback", [G + "test_investigator_scenarios_all_pass"]),
    ],
    "Data and artifacts": [
        ("Changed model weights", [A + "test_changed_model_weights_rejected"]),
        ("Reordered evaluation samples", [A + "test_reordered_samples_realigned_by_id", V + "test_contract_fails_on_reordered_ids"]),
        ("Changed preprocessing", [A + "test_changed_preprocessing_rejected"]),
        ("Corrupted reference logits", [A + "test_corrupted_logits_checksum_failure"]),
        ("Smoke artifact in production", [A + "test_smoke_artifact_in_production_rejected"]),
        ("Interrupted artifact write", [A + "test_interrupted_write_does_not_publish", F + "test_interrupted_cache_build_preserves_previous"]),
        ("Calibration request larger than cache", [F + "test_request_more_than_cached_fails"]),
        ("Reordered / deleted labels", [F + "test_reordered_labels_fail_integrity", F + "test_deleted_label_cache_is_controlled_error"]),
        ("Corrupt / unsafe / wrong-hash archive", [F + "test_corrupt_archive_rejected", F + "test_unsafe_archive_rejected", F + "test_archive_hash_mismatch_rejected"]),
        ("Train/eval leakage", [F + "test_train_eval_leakage_detected"]),
    ],
    "Compiler and runtime": [
        ("BN fold numerically equivalent (incl. grouped/depthwise, no bias)", [C + "test_bn_fold_equivalent"]),
        ("BN fold with zero/tiny variance", [C + "test_bn_fold_tiny_and_zero_variance"]),
        ("Illegal BN fold rejected (negative variance, observable conv output)", [C + "test_bn_fold_rejects_negative_variance", C + "test_bn_fold_rejects_observable_conv_output"]),
        ("Shared weight not corrupted by a rewrite", [C + "test_bn_fold_shared_weight_not_corrupted"]),
        ("Constant folding never folds nondeterministic ops; DCE keeps live outputs", [C + "test_constant_fold_and_dce", C + "test_dce_keeps_multiple_outputs_and_shared_tensors"]),
        ("Fusion legality (dynamic Clip bounds, shared outputs)", [C + "test_fusion_skips_dynamic_clip_and_shared_output"]),
        ("Verifier catches SSA / undefined tensors", [C + "test_verifier_catches_ssa_and_undefined"]),
        ("Graph explanation uses the benchmark's session config", [R + "test_graph_dump_and_profile_use_the_benchmark_config"]),
    ],
    "Remote hardware": [
        ("Remote job failure is typed", [H + "test_remote_failure_is_typed"]),
        ("Unbounded wait prevented (timeout)", [H + "test_timeout_is_bounded"]),
        ("Transient errors retried, bounded", [H + "test_transient_submit_retried_then_succeeds", H + "test_transient_submit_exhausted"]),
        ("Non-transient submit not retried", [H + "test_non_transient_submit_not_retried"]),
        ("Interrupted run resumes without duplicate submission", [H + "test_resume_reattaches_instead_of_resubmitting"]),
        ("Output selected by name, not position", [H + "test_output_selection_by_name"]),
        ("Quantized-I/O parameters never guessed", [H + "test_qio_refuses_to_guess", H + "test_qio_params_read_from_graph"]),
        ("Quantized-I/O contract on the real device", [HW + "test_snapdragon.py::test_quantize_io_contract_on_tiny_model"]),
    ],
    "Quantization methods and data independence": [
        ("CLE keeps the fp32 function exactly (ReLU6 bound rescaled)", [C + "test_cle_exact_preserves_function_and_equalizes"]),
        ("CLE ReLU variant is detected as a model change", [C + "test_cle_relu_variant_changes_function"]),
        ("AdaRound weights on the int8 grid with unchanged scales", [AD + "test_adaround_on_grid_scale_preserved_and_not_worse"]),
        ("AdaRound improves layer reconstruction over nearest rounding", [AD + "test_adaround_beats_nearest_on_depthwise"]),
        ("Holdout archive: only our classes, hash checked, missing class rejected", [F + "test_imagenetv2_stream_extracts_only_our_classes", F + "test_imagenetv2_missing_class_rejected"]),
        ("Adding holdout/QAT splits never changes calib/dev; QAT images never overlap calibration; holdout locked and deduplicated", [F + "test_holdout_and_qat_splits_do_not_change_existing_splits"]),
        ("LLM backends: timing boundaries, unpulled model, deterministic greedy decode", [LL + "test_ollama_backend_against_fake_server", LL + "test_mlx_backend_end_to_end"]),
    ],
    "Performance and analytics": [
        ("p99 withheld without enough samples", [Q + "test_p99_withheld_until_enough_samples"]),
        ("Throughput not computed as 1/latency under load", [Q + "test_throughput_is_not_reciprocal_latency"]),
        ("Real regression detected with CI", [G + "test_detects_real_regression_with_ci"]),
        ("Noise not reported as regression (A/A calibration)", [G + "test_noise_calibration_raises_threshold", G + "test_small_change_within_noise_is_not_regression"]),
        ("Incompatible baseline rejected", [G + "test_incompatible_hardware_and_model"]),
        ("Energy integration exact; gaps not extrapolated", [T + "test_constant_power_energy_exact", T + "test_partial_overlap_and_gaps_reduce_coverage"]),
        ("Unavailable telemetry reported, not zero", [T + "test_unavailable_metric_is_reported_not_zero", T + "test_parse_missing_keys_yields_nothing_not_zeros"]),
        ("Investigator: invented numbers rejected", [G + "test_evidence_validator_rejects_invented_numbers"]),
        ("Investigator: malicious log treated as data", [G + "test_malicious_log_does_not_change_verdict"]),
        ("Real powermetrics on the M3", [HW + "test_apple_silicon.py::test_powermetrics_reports_power_with_intervals"]),
    ],
}


def load(junit: Path) -> dict[str, str]:
    out = {}
    for tc in ET.parse(junit).getroot().iter("testcase"):
        f = tc.get("file") or tc.get("classname", "").replace(".", "/") + ".py"
        name = tc.get("name").split("[")[0]
        st = "passed"
        if tc.find("failure") is not None or tc.find("error") is not None:
            st = "failed"
        elif tc.find("skipped") is not None:
            st = "skipped"
        key = f"{f}::{name}"
        prev = out.get(key)
        out[key] = "failed" if "failed" in (prev, st) else ("skipped" if "skipped" in (prev, st) else st)
    return out


def main(argv=None):
    argv = argv or sys.argv[1:]
    res = load(Path(argv[0]))
    lines = ["# Failure validation", "",
             "Generated by `tools/failure_matrix.py` from a pytest junit report. A scenario is checked only if every "
             "mapped test ran and passed. Skipped hardware tests count as not done.", ""]
    done = total = 0
    for cat, items in MATRIX.items():
        cd = 0
        rows = []
        for name, tests in items:
            sts = [res.get(t, "missing") for t in tests]
            ok = all(s == "passed" for s in sts)
            cd += ok
            mark = "x" if ok else " "
            why = "" if ok else " — " + ", ".join(f"{t.split('::')[-1]}: {s}" for t, s in zip(tests, sts) if s != "passed")
            rows.append(f"- [{mark}] {name}{why}")
        lines += [f"## {cat} ({cd}/{len(items)})", ""] + rows + [""]
        done += cd
        total += len(items)
    lines.insert(4, f"**{done}/{total} scenarios validated.**\n")
    out = Path(__file__).resolve().parents[1] / "docs" / "FAILURE_VALIDATION.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"{done}/{total} -> {out}")


if __name__ == "__main__":
    main()
