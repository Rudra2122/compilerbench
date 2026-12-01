import numpy as np

from validation.contracts import evaluate_contract, load_policy

rng = np.random.default_rng(0)
REF = rng.standard_normal((400, 1000)) * 5
REF[np.arange(400), rng.integers(0, 1000, 400)] += 30   # clear top-1, like a trained classifier
IDS = [str(i) for i in range(400)]
EQ = {"delta_ci95_pp": [-0.2, 0.1]}


def run(drift, envelope=None, defines=False, paired=EQ):
    cand = REF + rng.uniform(-drift, drift, REF.shape)
    return evaluate_contract("fp16_execution", "x", cand_logits=cand, ref_logits=REF, cand_ids=IDS, ref_ids=IDS,
                             paired=paired, fp16_envelope=envelope, defines_envelope=defines)


def test_policy_has_v2_fp16_and_weight_contracts():
    c = load_policy()["contracts"]
    assert "max_abs_logit_diff" not in c["fp16_execution"]
    assert c["weight_quantization"]["non_inferiority_margin_pp"] == 1.0


def test_envelope_variant_held_to_accuracy_only():
    assert run(0.5, defines=True).passed


def test_accelerator_within_envelope_passes_and_beyond_fails():
    assert run(0.5, envelope=0.5).passed
    r = run(1.5, envelope=0.5)
    assert not r.passed and any(c.name == "logit_drift_within_fp16_envelope" and not c.passed for c in r.checks)


def test_missing_envelope_fails_loudly():
    assert not run(0.1).passed


def test_equivalence_margin():
    assert not run(0.1, envelope=1.0, paired={"delta_ci95_pp": [-0.7, 0.2]}).passed
