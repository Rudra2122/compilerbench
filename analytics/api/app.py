"""Read-only analytics API + dashboard.

    pip install -r requirements-analytics.txt
    uvicorn analytics.api.app:app --port 8765          # then open http://localhost:8765
    CB_METRICS_DB=/path/metrics.sqlite uvicorn ...

The API never writes to the store; ingestion is a separate CLI (analytics/ingest.py)
so the web process cannot be used to modify benchmark history.
"""
from __future__ import annotations

import csv
import io
import json
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from analytics.storage.store import REGISTRY, Store

ROOT = Path(__file__).resolve().parents[2]
DB = os.environ.get("CB_METRICS_DB", str(ROOT / "analytics" / "storage" / "metrics.sqlite"))
EXPECTED = {"stage3_quantize": ["latency_p50_ms", "top1_pct", "correctness_passed"],
            "stage4a_executorch": ["latency_p50_ms", "top1_pct", "non_delegated_ops"],
            "stage5_aihub": ["latency_p50_ms", "top1_pct", "layers_off_npu"],
            "stage6_apple": ["latency_p50_ms", "top1_pct", "energy_mj_per_inference"]}


def create_app(db_path: str = DB) -> FastAPI:
    app = FastAPI(title="CompilerBench analytics", version="3.0")
    store = Store(db_path)
    app.state.store = store

    dist = ROOT / "analytics" / "dashboard" / "dist"
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/", response_class=HTMLResponse)
    def index():
        page = dist / "index.html"
        if not page.exists():
            raise HTTPException(503, "dashboard not built: cd analytics/dashboard-react && npm ci && npm run build")
        return page.read_text()

    @app.get("/api/runs")
    def runs(mode: str | None = None, hardware: str | None = None):
        rs = store.runs(mode, hardware)
        for r in rs:
            r["hardware"] = json.loads(r.pop("hardware_json") or "{}")
            r["versions"] = json.loads(r.pop("versions_json") or "{}")
        return rs

    @app.get("/api/health")
    def health():
        rs = store.runs()
        latest = max((r["ingested_unix"] or 0 for r in rs), default=None)
        missing = {}
        for r in rs:
            have = {(m["stage"], m["metric"]) for m in store.metrics(r["run_id"])}
            stages = {s for s, _ in have}
            miss = [f"{s}:{m}" for s in stages if s in EXPECTED for m in EXPECTED[s] if (s, m) not in have]
            if miss:
                missing[r["run_id"]] = miss
        return {"runs": len(rs), "latest_ingest_unix": latest,
                "latest_ingest_age_h": (time.time() - latest) / 3600 if latest else None,
                "missing_metrics": missing, "registry": {k: v[0] for k, v in REGISTRY.items()}}

    @app.get("/api/metrics")
    def metrics(run_id: str, stage: str | None = None, variant: str | None = None, metric: str | None = None):
        return store.metrics(run_id, stage, variant, metric)

    @app.get("/api/samples")
    def samples(run_id: str, stage: str, variant: str, metric: str = "latency_p50_ms"):
        rows = [r for r in store.metrics(run_id, stage, variant, metric, with_samples=True) if r.get("samples")]
        if not rows:
            raise HTTPException(404, "no raw samples stored for this metric")
        return {"config": rows[0]["config"], "samples": rows[0]["samples"]}

    @app.get("/api/series")
    def series(stage: str, variant: str, metric: str, hardware: str | None = None):
        out = []
        for r in store.runs(hardware=hardware):
            for m in store.metrics(r["run_id"], stage, variant, metric):
                out.append({"run_id": r["run_id"], "created_unix": r["created_unix"], "label": r["label"],
                            "config": m["config"], "value": m["value"]})
        return out

    @app.get("/api/tradeoff")
    def tradeoff(run_id: str, max_drop_pp: float = Query(1.0, ge=0), max_latency_ms: float = Query(1e9, gt=0)):
        """Variants of one run meeting an accuracy-drop and latency constraint. Accuracy drop is vs the
        run's fp32 variant of the same stage; cross-stage rows are listed with their own stage."""
        rows = store.metrics(run_id)
        by = {}
        for m in rows:
            by.setdefault((m["stage"], m["variant"]), {}).setdefault(m["metric"], []).append(m)
        out = []
        for (stage, variant), ms in by.items():
            if "top1_pct" not in ms or "latency_p50_ms" not in ms:
                continue
            ref = by.get((stage, "fp32"), {}).get("top1_pct") or by.get((stage, "xnnpack_fp32"), {}).get("top1_pct")
            ref_top1 = ref[0]["value"] if ref else None
            for lat in ms["latency_p50_ms"]:
                drop = (ref_top1 - ms["top1_pct"][0]["value"]) if ref_top1 is not None else None
                ok = (drop is None or drop <= max_drop_pp) and lat["value"] <= max_latency_ms
                out.append({"stage": stage, "variant": variant, "config": lat["config"], "latency_ms": lat["value"],
                            "top1": ms["top1_pct"][0]["value"], "drop_pp": drop,
                            "validated": bool(ms.get("correctness_passed", [{"value": 0}])[0]["value"]),
                            "meets_constraints": ok})
        return sorted(out, key=lambda r: r["latency_ms"])

    @app.get("/api/compare")
    def compare(base: str, cand: str):
        from regression.detector import compare as cmp
        r = cmp(store, base, cand)
        for row in r["rows"]:
            row.pop("samples", None)
        return r

    @app.get("/api/investigate")
    def investigate(base: str, cand: str, q: str = ""):
        from analytics_agent.investigator import investigate as inv
        return inv(store, base, cand, q)

    @app.get("/api/export.csv", response_class=PlainTextResponse)
    def export(run_id: str):
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["run_id", "stage", "variant", "config", "metric", "value", "unit", "n"])
        for m in store.metrics(run_id):
            w.writerow([m["run_id"], m["stage"], m["variant"], json.dumps(m["config"], sort_keys=True), m["metric"],
                        m["value"], m["unit"], m["n"]])
        return buf.getvalue()

    return app


app = create_app() if os.environ.get("CB_NO_APP") != "1" else None
