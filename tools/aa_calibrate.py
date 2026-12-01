"""A/A noise calibration of the regression detector on this machine (roadmap §24).

    python tools/aa_calibrate.py --repeats 2

The regression thresholds in configs/regression_policy.json were starting guesses. This measures how
much nominally identical runs differ on the M3: it creates --repeats new production runs of the same
commit, model and data, runs stage 2a and a stage 3 subset in each, ingests them together with the
main run, and records the largest run-to-run relative change per metric (regression.detector.calibrate)
in configs/regression_noise_m3.json. It then compares the main run with each new run using that noise:
the expected verdict for an A/A pair is "no_change", so any "regression" here is a false positive and
the script exits non-zero.

The main run stays CURRENT: the pointer is restored at the end (and on failure), so the report and
evidence keep pointing at it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402
from orchestration.atomic import atomic_write_text  # noqa: E402

PY = sys.executable
CURRENT = ROOT / "runs" / common.MODE / "CURRENT"
DB = ROOT / "analytics" / "storage" / "metrics.sqlite"


def sh(*args):
    print("[aa] $", " ".join(map(str, args)))
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--stage3-extra", nargs="*", default=[], help="extra stage 3 args (e.g. --n-calib 32 in smoke)")
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "regression_noise_m3.json")
    args = ap.parse_args(argv)

    base = CURRENT.read_text().strip()
    new = []
    try:
        for _ in range(args.repeats):
            sh(PY, "-m", "orchestration.cli", "init")
            rid = CURRENT.read_text().strip()
            new.append(rid)
            sh(PY, "stage2a_onnx.py")
            sh(PY, "stage3_quantize.py", "--configs", "static_per_channel_minmax", "static_per_tensor_minmax",
               *args.stage3_extra)
            sh(PY, "-m", "analytics.ingest", "--run-id", rid, "--label", "aa")
    finally:
        atomic_write_text(CURRENT, base + "\n")
        print(f"[aa] CURRENT restored to {base}")
    sh(PY, "-m", "analytics.ingest", "--run-id", base)
    sh(PY, "-m", "regression.detector", "calibrate", "--db", DB, "--runs", base, *new, "--out", args.out)
    noise = json.loads(args.out.read_text())
    noise_doc = {"machine": "this run's hardware (see the runs' manifests)", "runs": [base, *new],
                 "max_relative_change_by_metric": noise}
    args.out.write_text(json.dumps(noise_doc, indent=2) + "\n")
    # the detector's --noise flag takes the plain metric->noise map
    plain = args.out.with_suffix(".plain.json")
    plain.write_text(json.dumps(noise, indent=2) + "\n")
    false_pos = 0
    for rid in new:
        r = subprocess.run([PY, "-m", "regression.detector", "compare", "--db", str(DB), "--base", base,
                            "--cand", rid, "--noise", str(plain)], cwd=ROOT, capture_output=True, text=True)
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:])
        false_pos += r.returncode != 0
    print(f"[aa] noise per metric -> {args.out}; A/A false-positive regressions: {false_pos}/{len(new)}")
    return 1 if false_pos else 0


if __name__ == "__main__":
    raise SystemExit(main())
