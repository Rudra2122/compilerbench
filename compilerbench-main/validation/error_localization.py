"""Explain (or fail to explain) prediction disagreements between a backend and its own reference.

The claim to test for XNNPACK INT8 (92% agreement with the PT2E reference) is:
"disagreements are rounding differences that flip near-tied predictions, not a
lowering bug". That claim has two testable parts, and the explanation status is
only `explained` if both hold:

  1. Operator level: each operator type the model uses, lowered alone through the
     backend, matches an independent integer reference within the rounding bound
     (validation/xnnpack_probe.py, quantization/reference/int8.py).
  2. Model level: every disagreement is a near-tie. A disagreement on sample i is
     consistent with rounding noise if the reference top-1/top-2 margin is smaller
     than the noise in the *margin itself*, estimated from samples where the two
     programs agree (99.9th percentile of |Δmargin| on agreeing samples).
     Disagreements with a margin above that bound are listed as unexplained.

Anything else is `partially_explained` or `unexplained`, with the offending
sample IDs. This module never edits the reference or loosens a threshold.
"""
from __future__ import annotations

import numpy as np

from validation.accuracy_stats import margins


def margin_analysis(ref_logits: np.ndarray, cand_logits: np.ndarray, ids=None,
                    bins=(0, 0.25, 0.5, 1, 2, 4, np.inf), noise_quantile=0.999) -> dict:
    ref = np.asarray(ref_logits, np.float64)
    cand = np.asarray(cand_logits, np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {cand.shape}")
    n = len(ref)
    ids = list(ids) if ids is not None else [str(i) for i in range(n)]
    rp, cp = ref.argmax(1), cand.argmax(1)
    agree = rp == cp
    m = margins(ref)
    # noise on the reference's own top-1 vs top-2 gap, measured where predictions agree
    second = np.argsort(-ref, axis=1)[:, 1]
    idx = np.arange(n)
    ref_gap = ref[idx, rp] - ref[idx, second]
    cand_gap = cand[idx, rp] - cand[idx, second]
    dgap = np.abs(cand_gap - ref_gap)
    noise = float(np.quantile(dgap[agree], noise_quantile)) if agree.sum() >= 50 else None

    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (m >= lo) & (m < hi)
        table.append({"margin_lo": lo, "margin_hi": None if np.isinf(hi) else hi, "n": int(sel.sum()),
                      "disagree": int((~agree & sel).sum()),
                      "disagree_rate_pct": float((~agree[sel]).mean() * 100) if sel.any() else None})
    dis = np.where(~agree)[0]
    unexplained = [] if noise is None else [
        {"id": ids[i], "ref_margin": float(m[i]), "ref_pred": int(rp[i]), "cand_pred": int(cp[i])}
        for i in dis if m[i] > noise]
    return {
        "n": n, "n_disagree": int(len(dis)), "agreement_pct": float(agree.mean() * 100),
        "margin_median_agree": float(np.median(m[agree])) if agree.any() else None,
        "margin_median_disagree": float(np.median(m[dis])) if len(dis) else None,
        "margin_noise_bound": noise,
        "noise_estimate": f"q{noise_quantile} of |delta(top1-top2 gap)| on agreeing samples" if noise else
                          "unavailable: < 50 agreeing samples",
        "by_margin_bin": table,
        "disagreements_beyond_noise": unexplained,
        "disagree_ids": [ids[i] for i in dis],
    }


def explain(margin: dict, operator_probes: dict | None) -> dict:
    """Combine model-level margin evidence with operator-level probe evidence into a status."""
    reasons = []
    ops_ok = None
    if operator_probes is None:
        reasons.append("no operator-level probe results; run validation/xnnpack_probe.py")
    else:
        failed = [k for k, v in operator_probes.get("scenarios", {}).items() if not v.get("passed")]
        ops_ok = not failed and bool(operator_probes.get("scenarios"))
        if failed:
            reasons.append(f"operator probes failed: {failed}")
    if margin["margin_noise_bound"] is None:
        reasons.append("margin noise bound unavailable")
        margin_ok = False
    else:
        margin_ok = len(margin["disagreements_beyond_noise"]) == 0
        if not margin_ok:
            reasons.append(f"{len(margin['disagreements_beyond_noise'])} disagreements have a reference margin "
                           f"above the rounding-noise bound {margin['margin_noise_bound']:.3f}")
    if margin["n_disagree"] == 0:
        status = "explained"
        reasons = ["no disagreements"]
    elif ops_ok and margin_ok:
        status = "explained"
        reasons.append("all disagreements are near-ties within measured rounding noise, and every operator "
                       "probe matches the integer reference")
    elif ops_ok or margin_ok:
        status = "partially_explained"
    else:
        status = "unexplained"
    return {"status": status, "reasons": reasons, "operator_probes_passed": ops_ok, "margin_consistent": margin_ok}
