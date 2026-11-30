"""Independent KL-divergence (entropy) threshold search, to cross-check ORT's entropy calibrator.

Two variants, both written from the method description rather than from ORT's code:

  "abs"        TensorRT 8-bit calibration (Migacz, GTC 2017): histogram of |x| over
               [0, max|x|] with `num_bins` bins; for each candidate i >= num_quantized_bins,
               P = hist[:i] with the clipped mass added to the last bin, Q = P merged
               into `num_quantized_bins` groups and spread back uniformly over the
               non-empty bins of each group; choose i minimising KL(P || Q).
               threshold = edge[i].
  "centered"   same KL criterion on a histogram over [min, max], growing a window
               symmetric around the histogram's centre bin. This is the window shape
               ORT's HistogramCollector uses for Entropy, so thresholds can be compared
               like for like.

For post-ReLU6 activations (non-negative), the "centered" window on [0, max] grows
around max/2, which is a structural difference from "abs" and worth knowing about
when reading ORT entropy ranges for MobileNetV2.
"""
from __future__ import annotations

import numpy as np


def _kl(p: np.ndarray, q: np.ndarray, eps=1e-10) -> float:
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q
    mask = p > 0
    return float(np.sum(p[mask] * np.log((p[mask] + eps) / (q[mask] + eps))))


def _expand(p_slice: np.ndarray, nq: int) -> np.ndarray:
    """Merge p_slice into nq groups, then spread each group's mass evenly over its non-zero bins."""
    n = len(p_slice)
    q = np.zeros(n)
    edges = np.linspace(0, n, nq + 1)
    for j in range(nq):
        a, b = int(np.floor(edges[j])), int(np.floor(edges[j + 1])) if j < nq - 1 else n
        if b <= a:
            continue
        seg = p_slice[a:b]
        nz = seg > 0
        if nz.any():
            q[a:b][nz] = seg.sum() / nz.sum()
    return q


def threshold_abs(hist: np.ndarray, edges: np.ndarray, num_quantized_bins=128) -> dict:
    n = len(hist)
    if n < num_quantized_bins:
        raise ValueError("histogram has fewer bins than num_quantized_bins")
    best_i, best_kl = n, np.inf
    for i in range(num_quantized_bins, n + 1):
        p = hist[:i].astype(np.float64).copy()
        p[-1] += hist[i:].sum()
        q = _expand(hist[:i].astype(np.float64), num_quantized_bins)
        kl = _kl(p, q)
        if kl < best_kl:
            best_kl, best_i = kl, i
    clipped = float(hist[best_i:].sum() / max(hist.sum(), 1))
    return {"threshold": float(edges[best_i]), "kl": best_kl, "bin": best_i, "clipped_fraction": clipped}


def threshold_centered(hist: np.ndarray, edges: np.ndarray, num_quantized_bins=128) -> dict:
    n = len(hist)
    zero = n // 2
    half_q = num_quantized_bins // 2
    best = (np.inf, None)
    for i in range(half_q, zero + 1):
        lo, hi = zero - i, min(zero + i + 1, n)
        p = hist[lo:hi].astype(np.float64).copy()
        p[0] += hist[:lo].sum()
        p[-1] += hist[hi:].sum()
        q = _expand(hist[lo:hi].astype(np.float64), num_quantized_bins)
        kl = _kl(p, q)
        if kl < best[0]:
            best = (kl, (lo, hi))
    lo, hi = best[1]
    clipped = float((hist[:lo].sum() + hist[hi:].sum()) / max(hist.sum(), 1))
    return {"low": float(edges[lo]), "high": float(edges[hi]), "kl": best[0], "clipped_fraction": clipped}


class StreamingHistogram:
    """Two-pass histogram over many batches: first pass for range, second for counts."""

    def __init__(self, num_bins=2048, mode="abs"):
        self.num_bins, self.mode = num_bins, mode
        self.lo, self.hi = np.inf, -np.inf
        self.hist = None
        self.edges = None
        self.n = 0

    def observe_range(self, x):
        x = np.asarray(x, np.float64)
        if self.mode == "abs":
            self.hi = max(self.hi, float(np.abs(x).max()))
            self.lo = 0.0
        else:
            self.lo, self.hi = min(self.lo, float(x.min())), max(self.hi, float(x.max()))

    def accumulate(self, x):
        if self.edges is None:
            hi = self.hi if self.hi > self.lo else self.lo + 1e-12
            self.edges = np.linspace(self.lo, hi, self.num_bins + 1)
            self.hist = np.zeros(self.num_bins, np.int64)
        x = np.abs(np.asarray(x)) if self.mode == "abs" else np.asarray(x)
        self.hist += np.histogram(x, bins=self.edges)[0]
        self.n += x.size

    def threshold(self, num_quantized_bins=128) -> dict:
        if self.mode == "abs":
            return threshold_abs(self.hist, self.edges, num_quantized_bins)
        return threshold_centered(self.hist, self.edges, num_quantized_bins)


def collect(capture, feeds, tensors, num_bins=2048, mode="abs") -> dict[str, StreamingHistogram]:
    """Histograms for `tensors` over `feeds` (re-iterable), using a layerwise_compare.Capturer."""
    hs = {t: StreamingHistogram(num_bins, mode) for t in tensors}
    feeds = list(feeds)
    for f in feeds:
        out = capture(f)
        for t in tensors:
            if t in out:
                hs[t].observe_range(out[t])
    for f in feeds:
        out = capture(f)
        for t in tensors:
            if t in out:
                hs[t].accumulate(out[t])
    return hs


def compare_with_ort(ort_ranges: dict, hists: dict[str, StreamingHistogram], num_quantized_bins=128) -> list[dict]:
    """Row per tensor: ORT's (lo, hi) vs independent abs and centered thresholds."""
    rows = []
    for t, h in hists.items():
        if h.hist is None or t not in ort_ranges:
            continue
        lo, hi = (float(np.asarray(v).reshape(-1)[0]) for v in ort_ranges[t])
        ind = h.threshold(num_quantized_bins)
        row = {"tensor": t, "ort_low": lo, "ort_high": hi, "observed_max": h.hi, **{f"ref_{k}": v for k, v in ind.items()}}
        ref_hi = ind.get("threshold", ind.get("high"))
        row["high_rel_diff"] = (hi - ref_hi) / ref_hi if ref_hi else None
        rows.append(row)
    return rows
