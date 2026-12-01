"""Every number in an investigation narrative must be traceable to the evidence set.

Numbers are extracted from the text (integers, decimals, percentages, signed).
A number is supported if it equals, at the precision it was written with, some
numeric value in the evidence (including relative changes and CI bounds
expressed as percentages). Unsupported numbers make the narrative invalid.
"""
from __future__ import annotations

import math
import re

NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?", re.I)


def _values(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _values(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _values(v, out)
    elif isinstance(obj, str):
        for m in NUM.finditer(obj):
            try:
                out.append(float(m.group().rstrip("%")))
            except ValueError:
                pass


def _decimals(s: str) -> int:
    s = s.rstrip("%").lower().split("e")[0]
    return len(s.split(".")[1]) if "." in s else 0


def validate(text: str, evidence: dict, extra_allowed=None, ignore_small_ints=True) -> dict:
    pool = []
    _values(evidence, pool)
    for v in list(pool):
        pool.append(v * 100)            # fractions written as percentages
    for x in extra_allowed or []:
        _values(x, pool)
    unsupported = []
    # methodology constants are not measurements
    text = re.sub(r"\b95% CI\b|\b95% confidence\b", "CI", text, flags=re.I)
    for m in NUM.finditer(text):
        tok = m.group()
        try:
            v = float(tok.rstrip("%"))
        except ValueError:
            continue
        if ignore_small_ints and "." not in tok and not tok.endswith("%") and abs(v) <= 10:
            continue  # list markers, counts like "3 operators", small integers in identifiers
        d = _decimals(tok)
        tol = 0.5 * 10 ** (-d) + 1e-9
        if not any(abs(abs(p) - abs(v)) <= tol or (abs(v) >= 1000 and abs(p - v) / abs(v) < 5e-4) for p in pool):
            unsupported.append(tok)
    return {"ok": not unsupported, "unsupported_numbers": unsupported}
