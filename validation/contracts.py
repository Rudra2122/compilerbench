"""Correctness contracts: tensor-level checks, model-level tolerance policies and the promotion gate.

V2 printed numerical discrepancies but a run with 92% lowering agreement still
"succeeded". Here a failed contract produces an explicit `failed` status and the
variant is not promoted to `validated`, so report.py will not quote its speedup
as a validated optimization.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "validation_policy.json"


class ContractViolation(AssertionError):
    def __init__(self, result: "ContractResult"):
        self.result = result
        super().__init__(result.describe())


@dataclass
class Check:
    name: str
    passed: bool
    value: object = None
    threshold: object = None
    detail: str = ""


@dataclass
class ContractResult:
    contract: str
    subject: str
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def status(self) -> str:
        return "passed" if self.passed else "failed"

    def add(self, name, passed, value=None, threshold=None, detail=""):
        self.checks.append(Check(name, bool(passed), _plain(value), _plain(threshold), detail))
        return self

    def describe(self) -> str:
        bad = [c for c in self.checks if not c.passed]
        if not bad:
            return f"{self.contract}[{self.subject}]: passed ({len(self.checks)} checks)"
        return f"{self.contract}[{self.subject}]: FAILED " + "; ".join(
            f"{c.name} (value={c.value}, threshold={c.threshold}{', ' + c.detail if c.detail else ''})" for c in bad)

    def to_dict(self) -> dict:
        return {"contract": self.contract, "subject": self.subject, "status": self.status,
                "checks": [asdict(c) for c in self.checks]}


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def load_policy(path: Path | None = None) -> dict:
    return json.loads((path or POLICY_PATH).read_text())


# ----------------------------------------------------------------------------- tensor contracts
def check_tensor(result: ContractResult, arr, name: str, *, shape=None, shape_tail=None, dtype=None,
                 finite=True) -> ContractResult:
    a = np.asarray(arr)
    if dtype is not None:
        result.add(f"{name}.dtype", a.dtype == np.dtype(dtype), str(a.dtype), str(np.dtype(dtype)))
    if shape is not None:
        result.add(f"{name}.shape", tuple(a.shape) == tuple(shape), list(a.shape), list(shape))
    if shape_tail is not None:
        tail = tuple(a.shape[-len(shape_tail):]) if a.ndim >= len(shape_tail) else tuple(a.shape)
        result.add(f"{name}.shape_tail", tail == tuple(shape_tail), list(a.shape), list(shape_tail))
    if finite and a.dtype.kind == "f":
        n_bad = int((~np.isfinite(a)).sum())
        result.add(f"{name}.finite", n_bad == 0, n_bad, 0, "count of NaN/Inf")
    return result


def check_sample_ids(result: ContractResult, got_ids, expected_ids, name="sample_ids"):
    same = list(got_ids) == list(expected_ids)
    detail = ""
    if not same:
        if sorted(got_ids) == sorted(expected_ids):
            detail = "same samples, different order"
        else:
            detail = f"{len(set(got_ids) ^ set(expected_ids))} ids differ"
    return result.add(name, same, len(got_ids), len(expected_ids), detail)


# ----------------------------------------------------------------------------- model contracts
def evaluate_contract(contract: str, subject: str, *, cand_logits, ref_logits, cand_ids=None, ref_ids=None,
                      labels=None, ref_top1=None, cand_top1=None, paired=None, explanation=None,
                      fp16_envelope: float | None = None, defines_envelope: bool = False,
                      policy: dict | None = None) -> ContractResult:
    """Apply one named contract from the policy to a candidate vs its reference."""
    policy = policy or load_policy()
    spec = policy["contracts"][contract]
    r = ContractResult(contract, subject)
    tail = tuple(policy.get("expected_output_shape_tail") or ())
    if policy.get("require_finite_outputs", True):
        check_tensor(r, cand_logits, "candidate", shape_tail=tail or None)
    if policy.get("require_matching_output_shapes", True):
        r.add("output_shape_matches_reference", np.shape(cand_logits) == np.shape(ref_logits),
              list(np.shape(cand_logits)), list(np.shape(ref_logits)))
    if policy.get("require_matching_sample_ids", True):
        if cand_ids is None or ref_ids is None:
            r.add("sample_ids_present", False, None, "ids for candidate and reference")
        else:
            check_sample_ids(r, cand_ids, ref_ids)
    if not r.passed:
        return r   # numeric checks on misaligned/invalid data are meaningless

    c, ref = np.asarray(cand_logits, dtype=np.float64), np.asarray(ref_logits, dtype=np.float64)
    if "max_abs_logit_diff" in spec:
        d = float(np.abs(c - ref).max())
        r.add("max_abs_logit_diff", d <= spec["max_abs_logit_diff"], d, spec["max_abs_logit_diff"])
    if "min_top1_agreement_pct" in spec:
        agree = float((c.argmax(1) == ref.argmax(1)).mean() * 100)
        r.add("top1_agreement_pct", agree >= spec["min_top1_agreement_pct"], agree, spec["min_top1_agreement_pct"])
    if "max_accuracy_drop_pp" in spec:
        if ref_top1 is None or cand_top1 is None:
            if labels is None:
                r.add("accuracy_available", False, None, "labels or top1 values")
            else:
                ref_top1 = float((ref.argmax(1) == labels).mean() * 100)
                cand_top1 = float((c.argmax(1) == labels).mean() * 100)
        if ref_top1 is not None:
            drop = ref_top1 - cand_top1
            r.add("accuracy_drop_pp", drop <= spec["max_accuracy_drop_pp"], drop, spec["max_accuracy_drop_pp"])
    if "non_inferiority_margin_pp" in spec and paired is not None:
        lo = paired["delta_ci95_pp"][0]
        r.add("non_inferiority_ci_lower_pp", lo > -spec["non_inferiority_margin_pp"], lo,
              -spec["non_inferiority_margin_pp"], "lower 95% CI bound of accuracy delta")
    if "equivalence_margin_pp" in spec:
        m = spec["equivalence_margin_pp"]
        if paired is None:
            r.add("equivalence_ci_available", False, None, "paired comparison")
        else:
            lo, hi = paired["delta_ci95_pp"]
            r.add("equivalence_ci_within_margin_pp", lo > -m and hi < m, [lo, hi], [-m, m],
                  "paired 95% CI of the accuracy delta vs fp32")
    if "max_logit_drift_vs_fp16_envelope" in spec:
        d = float(np.abs(c - ref).max())
        k = spec["max_logit_drift_vs_fp16_envelope"]
        if defines_envelope:
            r.add("defines_fp16_envelope", True, d, None, "this variant's drift is the fp16 envelope for the others")
        elif fp16_envelope is None:
            r.add("fp16_envelope_available", False, None, "drift of the fp16 CPU variant in the same run")
        else:
            r.add("logit_drift_within_fp16_envelope", d <= k * fp16_envelope, d, k * fp16_envelope,
                  f"max |logit - fp32| vs {k}x the fp16-on-CPU drift ({fp16_envelope:.3g})")
    if spec.get("require_explained_discrepancies"):
        agree_all = bool((c.argmax(1) == ref.argmax(1)).all())
        explained = bool(explanation and explanation.get("status") == "explained")
        r.add("discrepancies_explained", agree_all or explained,
              (explanation or {}).get("status", "none"), "explained",
              "see validation/error_localization.py; unexplained disagreements block promotion")
    return r


def promotion_status(results: list[ContractResult]) -> str:
    if not results:
        return "not_validated"
    return "validated" if all(r.passed for r in results) else "failed_validation"
