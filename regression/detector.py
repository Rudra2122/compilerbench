"""Regression detection between a baseline run and a candidate run.

Verdicts per (stage, variant, config, metric):
  regression      the whole 95% CI of the change is beyond the threshold in the bad direction
  improvement     the whole CI is beyond the threshold in the good direction
  no_change       the CI lies within +-threshold
  inconclusive    the CI straddles the threshold, or there are too few samples
  suspected       point estimate beyond threshold but no raw samples to compute a CI
  incompatible    baseline and candidate differ in hardware/model/dataset/mode

The effective threshold is max(policy threshold, noise_k * noise), where noise is
the run-to-run spread measured by `calibrate` on repeated baseline runs (A/A).
That is how normal hardware variability is kept from being reported as a regression.

    python -m regression.detector compare --db analytics/storage/metrics.sqlite --base RUN_A --cand RUN_B
    python -m regression.detector calibrate --db ... --runs RUN_A1 RUN_A2 RUN_A3
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from analytics.storage.store import REGISTRY, Store
from benchmarks.statistics import relative_change_ci

POLICY = Path(__file__).resolve().parents[1] / "configs" / "regression_policy.json"


def load_policy(path=None):
    return json.loads(Path(path or POLICY).read_text())


def compatibility(store: Store, base: str, cand: str, policy) -> dict:
    a, b = store.run(base), store.run(cand)
    if a is None or b is None:
        return {"compatible": False, "differences": {"run": f"missing run {base if a is None else cand}"}}
    diffs = {k: [a.get(k), b.get(k)] for k in policy["require_same"] if a.get(k) != b.get(k)}
    va, vb = json.loads(a["versions_json"] or "{}"), json.loads(b["versions_json"] or "{}")
    ver = {k: [va.get(k), vb.get(k)] for k in set(va) | set(vb) if va.get(k) != vb.get(k)}
    return {"compatible": not diffs, "differences": diffs, "runtime_version_changes": ver,
            "git": [a.get("git_commit"), b.get("git_commit")]}


def _threshold(metric, policy, noise):
    spec = policy["metrics"].get(metric.split(":")[0])
    if spec is None:
        return None
    t = spec.get("threshold", 0.0)
    if noise is not None and spec["kind"] == "relative":
        t = max(t, policy.get("noise_k", 3.0) * noise)
    return {**spec, "threshold": t}


def judge(metric, base_row, cand_row, policy, noise=None) -> dict:
    spec = _threshold(metric, policy, noise)
    direction = REGISTRY.get(metric.split(":")[0], (None, +1))[1]
    bv, cv = base_row["value"], cand_row["value"]
    out = {"metric": metric, "base": bv, "cand": cv, "direction_worse": "higher" if direction > 0 else "lower"}
    if spec is None:
        return {**out, "verdict": "untracked"}
    if spec["kind"] == "any_failure":
        bad = cv < bv
        return {**out, "verdict": "regression" if bad else ("improvement" if cv > bv else "no_change"),
                "threshold": None}
    if spec["kind"] == "absolute":
        d = (cv - bv) * direction
        t = spec["threshold"]
        v = "regression" if d > t else ("improvement" if d < -t else "no_change")
        return {**out, "change_abs": cv - bv, "threshold": t, "verdict": v, "ci": None}
    # relative, with CI from raw samples when available
    t = spec["threshold"]
    point = cv / bv - 1 if bv else float("inf")
    bs, cs = base_row.get("samples"), cand_row.get("samples")
    out.update({"change_rel": point, "threshold": t, "noise": noise})
    if not bs or not cs:
        bad = point * direction > t
        return {**out, "verdict": "suspected" if bad else ("no_change" if abs(point) <= t else "suspected_improvement"),
                "ci": None, "reason": "no raw samples"}
    if min(len(bs), len(cs)) < policy.get("min_samples", 100):
        return {**out, "verdict": "inconclusive", "ci": None, "reason": f"fewer than {policy['min_samples']} samples"}
    q = 99 if metric.endswith("p99_ms") else (90 if metric.endswith("p90_ms") else 50)
    r = relative_change_ci(bs, cs, q=q)
    lo, hi = sorted([r["ci95"][0] * direction, r["ci95"][1] * direction])
    if lo > t:
        v = "regression"
    elif hi < -t:
        v = "improvement"
    elif -t <= lo and hi <= t:
        v = "no_change"
    else:
        v = "inconclusive"
    return {**out, "ci": r["ci95"], "verdict": v}


def compare(store: Store, base: str, cand: str, policy=None, noise: dict | None = None) -> dict:
    policy = policy or load_policy()
    comp = compatibility(store, base, cand, policy)
    if not comp["compatible"]:
        return {"base": base, "cand": cand, "compatibility": comp, "verdict": "incompatible", "rows": []}
    bm = {(r["stage"], r["variant"], r["config_key"], r["metric"]): r for r in store.metrics(base, with_samples=True)}
    cm = {(r["stage"], r["variant"], r["config_key"], r["metric"]): r for r in store.metrics(cand, with_samples=True)}
    rows = []
    for k in sorted(set(bm) & set(cm)):
        j = judge(k[3], bm[k], cm[k], policy, (noise or {}).get(k[3]))
        rows.append({"stage": k[0], "variant": k[1], "config": bm[k]["config"], **j})
    missing = {"only_in_base": [list(k) for k in sorted(set(bm) - set(cm))][:50],
               "only_in_cand": [list(k) for k in sorted(set(cm) - set(bm))][:50]}
    worst = "regression" if any(r["verdict"] == "regression" for r in rows) else \
        ("inconclusive" if any(r["verdict"] in ("inconclusive", "suspected") for r in rows) else
         ("incomplete" if missing["only_in_base"] or missing["only_in_cand"] else "pass"))
    return {"base": base, "cand": cand, "compatibility": comp, "verdict": worst, "rows": rows, "missing": missing,
            "regressions": [r for r in rows if r["verdict"] == "regression"]}


def calibrate(store: Store, runs: list[str]) -> dict:
    """A/A noise: for each relative metric, the max |relative change| of the point value between any
    two of the given (nominally identical) runs."""
    if len(runs) < 2:
        raise ValueError("need >= 2 repeated runs")
    noise = {}
    for a, b in combinations(runs, 2):
        am = {(r["stage"], r["variant"], r["config_key"], r["metric"]): r["value"] for r in store.metrics(a)}
        bm = {(r["stage"], r["variant"], r["config_key"], r["metric"]): r["value"] for r in store.metrics(b)}
        for k in set(am) & set(bm):
            if am[k]:
                noise[k[3]] = max(noise.get(k[3], 0.0), abs(bm[k] / am[k] - 1))
    return noise


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare"); c.add_argument("--db", required=True); c.add_argument("--base", required=True)
    c.add_argument("--cand", required=True); c.add_argument("--noise", help="JSON from calibrate")
    k = sub.add_parser("calibrate"); k.add_argument("--db", required=True); k.add_argument("--runs", nargs="+")
    k.add_argument("--out")
    args = ap.parse_args(argv)
    store = Store(args.db)
    if args.cmd == "compare":
        default_noise = Path(__file__).resolve().parents[1] / "configs" / "regression_noise_m3.plain.json"
        if args.noise:
            noise = json.loads(Path(args.noise).read_text())
        elif default_noise.exists():      # measured A/A noise from tools/aa_calibrate.py
            noise = json.loads(default_noise.read_text())
            print(f"[detector] using A/A noise from {default_noise.name}")
        else:
            noise = None
        res = compare(store, args.base, args.cand, noise=noise)
        for r in res["rows"]:
            if r["verdict"] not in ("no_change", "untracked"):
                print(f"{r['verdict']:13s} {r['stage']}/{r['variant']} {r['metric']}: {r['base']:.4g} -> {r['cand']:.4g} "
                      f"ci={r.get('ci')}")
        print(f"verdict: {res['verdict']}")
        return 1 if res["verdict"] == "regression" else 0
    noise = calibrate(store, args.runs)
    print(json.dumps(noise, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(noise, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
