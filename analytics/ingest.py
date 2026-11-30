"""Ingest verified runs into the metrics store.

    python -m analytics.ingest                       # current run of the current mode
    python -m analytics.ingest --run-id ID --label "ort-1.31 upgrade"
    python -m analytics.ingest --all                 # every run of the current mode
"""
from __future__ import annotations

import argparse
from pathlib import Path

import common
from analytics.storage.store import Store, ingest_run
from orchestration import runs as rr

DEFAULT_DB = common.ROOT / "analytics" / "storage" / "metrics.sqlite"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--run-id")
    ap.add_argument("--label")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--llm-run", type=Path, help="runs/llm/<id> directory from workloads/llm/bench.py")
    args = ap.parse_args(argv)
    store = Store(args.db)
    if args.llm_run:
        from analytics.storage.store import ingest_llm_run
        print(f"[ingest] llm {args.llm_run.name}: {ingest_llm_run(store, args.llm_run, args.label)} rows")
        return
    if args.all:
        root = rr.runs_root(common.ROOT, common.MODE)
        ids = sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists()) if root.exists() else []
    else:
        ids = [args.run_id or rr.open_run(common.ROOT, common.MODE).run_id]
    for rid in ids:
        counts = ingest_run(store, rr.open_run(common.ROOT, common.MODE, rid), args.label)
        print(f"[ingest] {rid}: {counts}")


if __name__ == "__main__":
    main()
