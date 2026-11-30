import numpy as np
import pytest

from validation import accuracy_stats as A
from validation import contracts as C
from validation import error_localization as E


def _logits(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 1000)).astype(np.float32), rng.choice(A.CLASSES, size=n)


def test_mcnemar_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    for b, c in [(0, 0), (3, 9), (10, 10), (1, 25), (40, 55)]:
        expect = 1.0 if b + c == 0 else min(1.0, 2 * scipy_stats.binom.cdf(min(b, c), b + c, 0.5))
        assert A.mcnemar_exact(b, c) == pytest.approx(expect, rel=1e-9)


def test_paired_compare_counts_transitions():
    base, y = _logits()
    base[np.arange(len(y)), y] += 10            # base: all correct
    cand = base.copy()
    flip = np.arange(8)
    cand[flip, y[flip]] -= 20                    # 8 correct -> incorrect
    r = A.paired_compare(base, cand, y, non_inferiority_margin_pp=1.0)
    assert r["correct_to_incorrect"] == 8 and r["incorrect_to_correct"] == 0
    assert r["delta_pp"] == pytest.approx(-2.0)
    assert r["prediction_agreement_pct"] == pytest.approx(98.0)
    assert r["delta_ci95_pp"][0] < -1.0 and r["non_inferior"] is False


def test_equal_accuracy_is_not_automatically_equivalent():
    """The Snapdragon 77.5% vs 77.5% situation: same accuracy, different predictions."""
    base, y = _logits(200, 1)
    base[np.arange(155), y[:155]] += 10          # 77.5%
    cand = base.copy()
    cand[np.arange(4), y[:4]] -= 20                      # lose 4
    cand[np.arange(160, 164), y[160:164]] += 20              # gain 4
    r = A.paired_compare(base, cand, y, non_inferiority_margin_pp=1.0)
    assert r["base_top1"] == r["cand_top1"] == 77.5
    assert r["prediction_agreement_pct"] == 96.0
    assert r["non_inferior"] is False             # CI at n=200 is too wide to claim <1pp loss


def test_topk_and_per_class():
    logits, y = _logits(50)
    logits[np.arange(50), y] += 100
    s = A.summarize(logits, y)
    assert s["top1"] == 100 and s["top5"] == 100
    assert sum(v["n"] for v in s["per_class"].values()) == 50


def test_contract_fails_on_nan_and_shape():
    ref = np.zeros((4, 1000), np.float32)
    bad = ref.copy()
    bad[0, 0] = np.nan
    r = C.evaluate_contract("fp32_export", "x", cand_logits=bad, ref_logits=ref, cand_ids=list("abcd"),
                            ref_ids=list("abcd"))
    assert not r.passed and "candidate.finite" in r.describe()
    r = C.evaluate_contract("fp32_export", "x", cand_logits=ref[:, :10], ref_logits=ref, cand_ids=list("abcd"),
                            ref_ids=list("abcd"))
    assert not r.passed


def test_contract_fails_on_reordered_ids():
    ref = np.zeros((3, 1000), np.float32)
    r = C.evaluate_contract("fp32_export", "x", cand_logits=ref, ref_logits=ref, cand_ids=["a", "b", "c"],
                            ref_ids=["c", "b", "a"])
    assert not r.passed and "different order" in r.describe()


def test_int8_lowering_requires_explanation():
    ref, y = _logits(300, 2)
    cand = ref.copy()
    cand[:5] = np.roll(cand[:5], 1, axis=1)
    ids = [str(i) for i in range(300)]
    r = C.evaluate_contract("int8_backend_lowering", "xnnpack_int8", cand_logits=cand, ref_logits=ref,
                            cand_ids=ids, ref_ids=ids)
    assert not r.passed
    names = [c.name for c in r.checks if not c.passed]
    assert "discrepancies_explained" in names
    assert C.promotion_status([r]) == "failed_validation"


def test_margin_analysis_separates_near_ties_from_real_flips():
    rng = np.random.default_rng(0)
    n = 1000
    ref = rng.normal(size=(n, 1000))
    ref[:, 0] += 8
    ref[:20, 1] = ref[:20, 0] - 0.01                      # 20 near-ties
    cand = ref + rng.normal(scale=0.02, size=ref.shape)  # rounding-like noise
    cand[:20, 1] = cand[:20, 0] + 0.02                    # near-ties flip
    cand[500, 2] = cand[500, 0] + 10                      # a real (large-margin) flip
    m = E.margin_analysis(ref, cand)
    assert m["n_disagree"] == 21
    beyond = [d["id"] for d in m["disagreements_beyond_noise"]]
    assert beyond == ["500"]
    ex = E.explain(m, {"scenarios": {"conv": {"passed": True}}})
    assert ex["status"] == "partially_explained"
    cand[500] = ref[500]
    ex = E.explain(E.margin_analysis(ref, cand), {"scenarios": {"conv": {"passed": True}}})
    assert ex["status"] == "explained"
    ex = E.explain(E.margin_analysis(ref, cand), None)
    assert ex["status"] == "partially_explained"


def test_required_n():
    assert 2000 < A.required_n_for_ci_halfwidth(0.78, 1.8) < 2200
