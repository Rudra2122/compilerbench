"""Paired accuracy statistics.

Aggregate top-1 hides the thing that matters for a quantized model: *which*
predictions changed. Two models at 77.5% can disagree on 4% of images. Every
comparison here is paired (same images, matched by sample ID).

Everything is numpy-only and deterministic (fixed bootstrap seed).
"""
from __future__ import annotations

import math

import numpy as np

from orchestration.dataset import IMAGENETTE_TO_IMAGENET

CLASSES = sorted(IMAGENETTE_TO_IMAGENET.values())


def topk_correct(logits: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    k = min(k, logits.shape[1])
    top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return (top == labels[:, None]).any(1)


def margins(logits: np.ndarray) -> np.ndarray:
    """top-1 logit minus top-2 logit, per sample."""
    part = np.partition(logits, -2, axis=1)
    return part[:, -1] - part[:, -2]


def per_class(preds: np.ndarray, labels: np.ndarray) -> dict:
    out = {}
    for c in CLASSES:
        m = labels == c
        if m.any():
            out[int(c)] = {"n": int(m.sum()), "top1": float((preds[m] == c).mean() * 100)}
    return out


def confusion(preds: np.ndarray, labels: np.ndarray) -> dict:
    """Rows = true Imagenette class, cols = predicted Imagenette class or 'other' (any of the 990)."""
    cols = [int(c) for c in CLASSES] + ["other"]
    mat = {int(t): {str(c): 0 for c in cols} for t in CLASSES}
    known = set(int(c) for c in CLASSES)
    for p, t in zip(preds.tolist(), labels.tolist()):
        mat[int(t)][str(p) if p in known else "other"] += 1
    return {"columns": [str(c) for c in cols], "rows": mat}


def summarize(logits: np.ndarray, labels: np.ndarray) -> dict:
    preds = logits.argmax(1)
    m = margins(logits)
    return {
        "n": int(len(labels)),
        "top1": float((preds == labels).mean() * 100),
        "top5": float(topk_correct(logits, labels, 5).mean() * 100),
        "top1_ci95": bootstrap_ci((preds == labels).astype(float)),
        "per_class": per_class(preds, labels),
        "confusion": confusion(preds, labels),
        "margin_quantiles": {q: float(np.quantile(m, q / 100)) for q in (5, 25, 50, 75, 95)},
    }


def bootstrap_ci(x: np.ndarray, n_boot=2000, alpha=0.05, seed=0, scale=100.0) -> list[float]:
    """Percentile bootstrap CI of the mean of x (e.g. 0/1 correctness), in percent."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return [float(lo * scale), float(hi * scale)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = base right/cand wrong, c = base wrong/cand right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X ~ Binom(n, 0.5), doubled, capped at 1. Computed in log space for large n.
    logp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    mx = max(logp)
    p = math.exp(mx) * sum(math.exp(v - mx) for v in logp)
    return float(min(1.0, 2 * p))


def paired_compare(base_logits: np.ndarray, cand_logits: np.ndarray, labels: np.ndarray,
                   non_inferiority_margin_pp: float | None = None, n_boot=2000, seed=0) -> dict:
    """Candidate vs base on the same images.

    Non-inferiority: the candidate passes if the lower bound of the 95% CI of
    (cand_acc - base_acc) is above -margin. Equal point accuracy is NOT a pass by
    itself; with n=200 the CI is several pp wide.
    """
    if base_logits.shape != cand_logits.shape or len(labels) != len(base_logits):
        raise ValueError(f"paired_compare: shapes {base_logits.shape} vs {cand_logits.shape} vs {labels.shape}")
    bp, cp = base_logits.argmax(1), cand_logits.argmax(1)
    br, cr = bp == labels, cp == labels
    diff = cr.astype(float) - br.astype(float)
    b = int((br & ~cr).sum())
    c = int((~br & cr).sum())
    ci = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    bm = margins(base_logits)
    dis = bp != cp
    out = {
        "n": int(len(labels)),
        "base_top1": float(br.mean() * 100),
        "cand_top1": float(cr.mean() * 100),
        "delta_pp": float(diff.mean() * 100),
        "delta_ci95_pp": ci,
        "prediction_agreement_pct": float((~dis).mean() * 100),
        "n_disagree": int(dis.sum()),
        "correct_to_incorrect": b,
        "incorrect_to_correct": c,
        "both_wrong_different_class": int((~br & ~cr & dis).sum()),
        "mcnemar_p": mcnemar_exact(b, c),
        "base_margin_disagree_median": float(np.median(bm[dis])) if dis.any() else None,
        "base_margin_agree_median": float(np.median(bm[~dis])) if (~dis).any() else None,
    }
    if non_inferiority_margin_pp is not None:
        out["non_inferiority_margin_pp"] = float(non_inferiority_margin_pp)
        out["non_inferior"] = bool(ci[0] > -non_inferiority_margin_pp)
    return out


def required_n_for_ci_halfwidth(p: float, halfwidth_pp: float, z=1.96) -> int:
    """Rough sample size so a single-accuracy CI has the given half-width (normal approx)."""
    h = halfwidth_pp / 100
    return int(math.ceil(z * z * p * (1 - p) / (h * h)))
