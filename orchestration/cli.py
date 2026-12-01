"""Run management.

    python -m orchestration.cli init [--run-id ID]   # new run for the current mode (CB_SMOKE=1 -> smoke)
    python -m orchestration.cli status [--run-id ID]
    python -m orchestration.cli list
"""
from __future__ import annotations

import argparse
import json
import sys

import common
from orchestration import dataset as ds
from orchestration import runs as rr


def cmd_init(args):
    if common.SMOKE and common.CACHE.current_generation() is None:
        ds.build_smoke_cache(common.CACHE)
    gen = common.CACHE.current_generation()
    if gen is None:
        raise SystemExit("no dataset cache yet: run `python data_prep.py` first")
    man = ds.verify_generation(gen, full=True)
    if man["preprocessing_sha256"] != ds.preprocessing_sha256():
        raise SystemExit("dataset cache was built with different preprocessing code; rerun data_prep.py")
    model = common.get_model()
    r = rr.init_run(common.ROOT, common.MODE, dataset_manifest=man, model_id=common.MODEL_ID,
                    model_sha256=common.model_sha256(model), run_id=args.run_id,
                    config={"n_calib_cached": man["splits"]["calib"]["n"]})
    print(r.run_id)


def cmd_status(args):
    r = rr.open_run(common.ROOT, common.MODE, args.run_id)
    m = r.manifest
    print(json.dumps({"run_id": r.run_id, "mode": r.mode, "git": [m.get("git_commit"), m.get("git_dirty")],
                      "references": {k: v["n"] for k, v in m.get("references", {}).items()},
                      "stages": m.get("stages", {})}, indent=2))


def cmd_list(_):
    root = rr.runs_root(common.ROOT, common.MODE)
    if not root.exists():
        return
    cur = (root / "CURRENT").read_text().strip() if (root / "CURRENT").exists() else None
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            m = json.loads((d / "manifest.json").read_text())
        except Exception:
            print(f"  {d.name}  (no/invalid manifest)")
            continue
        st = ",".join(f"{k}:{v['status']}" for k, v in m.get("stages", {}).items())
        print(f"{'*' if d.name == cur else ' '} {d.name}  {st}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--run-id"); p.set_defaults(fn=cmd_init)
    p = sub.add_parser("status"); p.add_argument("--run-id"); p.set_defaults(fn=cmd_status)
    p = sub.add_parser("list"); p.set_defaults(fn=cmd_list)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
