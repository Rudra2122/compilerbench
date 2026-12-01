"""Historical metrics store (SQLite) and ingestion of verified runs.

Every row is a (run, stage, variant, config, metric) value, optionally with the
raw latency samples it was computed from, so regression detection can use
distributions rather than single numbers. Ingestion goes through
Run.load_stage_result, so a tampered or mismatched stage result cannot enter
the store, and each metric is checked against the registry (name, unit, finite).
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

from orchestration.atomic import sha256_json

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, mode TEXT, created_unix REAL, ingested_unix REAL, git_commit TEXT, git_dirty INTEGER,
  hardware_id TEXT, hardware_json TEXT, versions_json TEXT, model_sha256 TEXT, dataset_sha256 TEXT,
  identity_sha256 TEXT, label TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
  run_id TEXT, stage TEXT, variant TEXT, config_key TEXT, config_json TEXT, metric TEXT, value REAL, unit TEXT,
  n INTEGER, samples_json TEXT,
  PRIMARY KEY (run_id, stage, variant, config_key, metric)
);
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT, stage TEXT, variant TEXT, kind TEXT, detail_json TEXT
);
CREATE INDEX IF NOT EXISTS metrics_by_key ON metrics(stage, variant, config_key, metric);
"""

# metric name -> (unit, direction where "worse" = higher(+1) or lower(-1))
REGISTRY = {
    "latency_p50_ms": ("ms", +1), "latency_p90_ms": ("ms", +1), "latency_p99_ms": ("ms", +1),
    "top1_pct": ("%", -1), "agreement_vs_fp32_pct": ("%", -1), "size_bytes": ("B", +1),
    "correctness_passed": ("bool", -1), "non_delegated_ops": ("count", +1), "layers_off_npu": ("count", +1),
    "energy_mj_per_inference": ("mJ", +1), "energy_incremental_mj_per_inference": ("mJ", +1),
    "peak_memory_bytes": ("B", +1), "rss_peak_mb": ("MB", +1), "thermal_pressure_max": ("level", +1),
    "throughput_degradation_pct": ("%", +1), "op_time_us": ("us", +1), "power_mean_w": ("W", +1),
    # LLM workload
    "decode_tokens_per_s": ("tok/s", -1), "prefill_tokens_per_s": ("tok/s", -1), "ttft_ms": ("ms", +1),
    "perplexity": ("ppl", +1), "energy_mj_per_token": ("mJ", +1), "decode_bandwidth_pct_of_peak": ("%", -1),
    "decode_bandwidth_gbs": ("GB/s", -1), "token_agreement_vs_reference": ("fraction", -1),
}


class MetricContractError(ValueError):
    pass


def hardware_id(hw: dict) -> str:
    return sha256_json({k: hw.get(k) for k in ("chip", "processor", "machine", "cpu_count", "p_cores", "e_cores",
                                                "mem_bytes")})[:16]


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ------------------------------------------------------------------ writes
    def add_run(self, manifest: dict, label: str | None = None, identity_sha256: str | None = None):
        hw = manifest.get("hardware", {})
        self.db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            manifest["run_id"], manifest.get("mode"), manifest.get("created_unix"), time.time(),
            manifest.get("git_commit"), int(bool(manifest.get("git_dirty"))), hardware_id(hw), json.dumps(hw),
            json.dumps(manifest.get("runtime_versions", {})), manifest.get("model_sha256"),
            manifest.get("dataset_sha256"), identity_sha256, label))
        self.db.commit()

    def add_metric(self, run_id, stage, variant, config: dict, metric, value, n=None, samples=None, unit=None):
        if metric not in REGISTRY and not metric.startswith("op_time_us:"):
            raise MetricContractError(f"unknown metric {metric!r}; add it to REGISTRY with unit and direction")
        if value is None or isinstance(value, bool) is False and not isinstance(value, (int, float)):
            raise MetricContractError(f"{metric}: value {value!r} is not numeric")
        value = float(value)
        if not math.isfinite(value):
            raise MetricContractError(f"{metric}: non-finite value")
        base = metric.split(":")[0]
        unit = unit or REGISTRY[base][0]
        if unit != REGISTRY[base][0]:
            raise MetricContractError(f"{metric}: unit {unit} != registered {REGISTRY[base][0]}")
        key = sha256_json(config)[:16]
        self.db.execute("INSERT OR REPLACE INTO metrics VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (run_id, stage, variant, key, json.dumps(config, sort_keys=True), metric, value, unit, n,
                         json.dumps(samples) if samples is not None else None))

    def add_event(self, run_id, stage, variant, kind, detail):
        self.db.execute("INSERT INTO events VALUES (?,?,?,?,?)", (run_id, stage, variant, kind, json.dumps(detail)))

    def commit(self):
        self.db.commit()

    # ------------------------------------------------------------------ reads
    def runs(self, mode=None, hardware=None):
        q, a = "SELECT * FROM runs WHERE 1=1", []
        if mode:
            q += " AND mode=?"
            a.append(mode)
        if hardware:
            q += " AND hardware_id=?"
            a.append(hardware)
        return [dict(r) for r in self.db.execute(q + " ORDER BY created_unix", a)]

    def run(self, run_id):
        r = self.db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(r) if r else None

    def metrics(self, run_id=None, stage=None, variant=None, metric=None, with_samples=False):
        cols = "*" if with_samples else "run_id,stage,variant,config_key,config_json,metric,value,unit,n"
        q, a = f"SELECT {cols} FROM metrics WHERE 1=1", []
        for col, v in (("run_id", run_id), ("stage", stage), ("variant", variant), ("metric", metric)):
            if v is not None:
                q += f" AND {col}=?"
                a.append(v)
        rows = [dict(r) for r in self.db.execute(q, a)]
        for r in rows:
            r["config"] = json.loads(r.pop("config_json"))
            if with_samples and r.get("samples_json"):
                r["samples"] = json.loads(r.pop("samples_json"))
            else:
                r.pop("samples_json", None)
        return rows

    def events(self, run_id):
        return [dict(r) for r in self.db.execute("SELECT * FROM events WHERE run_id=?", (run_id,))]


# ----------------------------------------------------------------------------- ingestion
def ingest_llm_run(store: Store, run_dir, label=None) -> int:
    """Ingest runs/llm/<id>/ (workloads/llm/bench.py). Only `complete` or per-model error-free results."""
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    res = json.loads((run_dir / "results.json").read_text())
    store.add_run({**man, "mode": "llm", "created_unix": None, "model_sha256": None, "dataset_sha256": None},
                  label, None)
    n = 0
    for mid, r in res["results"].items():
        if r.get("errors"):
            store.add_event(man["run_id"], "llm", mid, "failed", {"errors": r["errors"]})
            continue
        spec = r["spec"]
        for L, s in r.get("summary", {}).items():
            cfg = {"backend": spec["backend"], "precision": spec["precision"], "prompt_tokens": int(L)}
            runs = r["runs"].get(L, [])
            if s.get("decode_tps_p50"):
                store.add_metric(man["run_id"], "llm", mid, cfg, "decode_tokens_per_s", s["decode_tps_p50"], n=s["n"],
                                 samples=[x["decode_tps"] for x in runs if x.get("decode_tps")])
            if s.get("prefill_tps_p50"):
                store.add_metric(man["run_id"], "llm", mid, cfg, "prefill_tokens_per_s", s["prefill_tps_p50"], n=s["n"])
            if s.get("ttft_ms_p50"):
                store.add_metric(man["run_id"], "llm", mid, cfg, "ttft_ms", s["ttft_ms_p50"], n=s["n"])
            bw = s.get("bandwidth") or {}
            if bw.get("achieved_gbs"):
                store.add_metric(man["run_id"], "llm", mid, cfg, "decode_bandwidth_gbs", bw["achieved_gbs"])
            if bw.get("pct_of_measured_peak") is not None:
                store.add_metric(man["run_id"], "llm", mid, cfg, "decode_bandwidth_pct_of_peak", bw["pct_of_measured_peak"])
            n += 1
        qcfg = {"backend": spec["backend"], "precision": spec["precision"]}
        if (r.get("perplexity") or {}).get("value"):
            store.add_metric(man["run_id"], "llm", mid, qcfg, "perplexity", r["perplexity"]["value"])
        if r.get("agreement_vs_reference"):
            store.add_metric(man["run_id"], "llm", mid, qcfg, "token_agreement_vs_reference",
                             r["agreement_vs_reference"]["mean_match_frac"])
        e = r.get("energy") or {}
        if e.get("gross_mj_per_token") and (e.get("coverage") or 0) >= 0.95:
            store.add_metric(man["run_id"], "llm", mid, qcfg, "energy_mj_per_token", e["gross_mj_per_token"])
    store.commit()
    return n

def _lat(store, rid, stage, variant, cfg, lat):
    if not lat:
        return
    raw = (lat.get("raw") or {}).get("latency_ms")
    s = lat.get("summary", {})
    store.add_metric(rid, stage, variant, cfg, "latency_p50_ms", lat["p50_ms"], n=lat.get("iters"), samples=raw)
    if lat.get("p90_ms") is not None:
        store.add_metric(rid, stage, variant, cfg, "latency_p90_ms", lat["p90_ms"], n=lat.get("iters"))
    if s.get("p99_ms") is not None:
        store.add_metric(rid, stage, variant, cfg, "latency_p99_ms", s["p99_ms"], n=lat.get("iters"))


def ingest_run(store: Store, run, label=None) -> dict:
    """Ingest every complete stage of a verified run. Returns counts."""
    m = run.manifest
    store.add_run(m, label, run.identity_sha256)
    rid, versions = run.run_id, m.get("runtime_versions", {})
    counts = {}
    for stage in m.get("stages", {}):
        try:
            doc = run.load_stage_result(stage, require_complete=False)
        except Exception as e:
            store.add_event(rid, stage, None, "rejected", {"error": str(e)})
            continue
        n0 = store.db.total_changes
        if stage == "stage3_quantize":
            for v, r in doc["variants"].items():
                for tag in doc["thread_configs"]:
                    cfg = {"backend": "onnxruntime", "threads": tag, "ort": versions.get("onnxruntime"),
                           "precision": "fp32" if v == "fp32" else "int8"}
                    _lat(store, rid, stage, v, {k: cfg[k] for k in ("backend", "threads", "precision")}, r.get(f"latency_{tag}"))
                acfg = {"backend": "onnxruntime", "precision": "fp32" if v == "fp32" else "int8"}
                store.add_metric(rid, stage, v, acfg, "top1_pct", r["top1"], n=r["n"])
                store.add_metric(rid, stage, v, acfg, "agreement_vs_fp32_pct", r["top1_agreement_vs_fp32"], n=r["n"])
                store.add_metric(rid, stage, v, acfg, "size_bytes", r["size_bytes"])
                store.add_metric(rid, stage, v, acfg, "correctness_passed", 1.0 if r["promotion"] == "validated" else 0.0)
                prof = r.get("ort_profile") or {}
                for op, us in (prof.get("per_op_type_mean_us") or {}).items():
                    store.add_metric(rid, stage, v, {**acfg, "threads": next(iter(doc["thread_configs"]))},
                                     f"op_time_us:{op}", us, unit="us")
                for tag, g in r.get("graphs", {}).items():
                    store.add_event(rid, stage, v, "runtime_ops", {"threads": tag, "ops": g["runtime_ops"]})
        elif stage == "stage4a_executorch":
            for v, r in doc["variants"].items():
                cfg = {"backend": "executorch", "delegate": "xnnpack" if "xnnpack" in v else "portable",
                       "precision": "int8" if "int8" in v else "fp32", "threads": doc.get("threadpool_threads")}
                _lat(store, rid, stage, v, cfg, r.get("latency"))
                store.add_metric(rid, stage, v, cfg, "top1_pct", r["top1"], n=r["n"])
                store.add_metric(rid, stage, v, cfg, "non_delegated_ops", r["delegation"]["non_delegated_ops"])
                store.add_metric(rid, stage, v, cfg, "correctness_passed", 1.0 if r["promotion"] == "validated" else 0.0)
                store.add_event(rid, stage, v, "delegation", r["delegation"])
        elif stage == "stage5_aihub":
            for v, r in doc["variants"].items():
                cfg = {"backend": "qnn" if v.startswith("qnn") else "tflite", "device": doc.get("device_requested")}
                if r.get("status") != "complete":
                    store.add_event(rid, stage, v, "failed", r.get("failure", {}))
                    continue
                if r.get("inference_ms") is not None:
                    store.add_metric(rid, stage, v, cfg, "latency_p50_ms", r.get("inference_ms_p50_all") or r["inference_ms"],
                                     n=r.get("n_profile_runs"),
                                     samples=[t / 1000 for t in r.get("all_inference_times_us") or []] or None)
                store.add_metric(rid, stage, v, cfg, "top1_pct", r["accuracy"]["cand_top1"], n=r["accuracy"]["n"])
                store.add_metric(rid, stage, v, cfg, "layers_off_npu", len(r.get("layers_off_npu", [])))
        elif stage == "stage6_apple":
            for v, r in doc["variants"].items():
                if r.get("status") != "complete":
                    continue
                cfg = {"backend": "coreml", "units": r["compute_units"], "precision": r["compute_precision"]}
                _lat(store, rid, stage, v, cfg, r.get("latency"))
                store.add_metric(rid, stage, v, cfg, "top1_pct", r["top1"], n=r["n"])
                e = ((r.get("energy") or {}).get("energy") or {}).get("metrics", {}).get("power.combined_w", {})
                if e.get("available") and e.get("coverage_ok"):
                    store.add_metric(rid, stage, v, cfg, "energy_mj_per_inference", e["gross_mj_per_inference"])
                    if "incremental_mj_per_inference" in e:
                        store.add_metric(rid, stage, v, cfg, "energy_incremental_mj_per_inference",
                                         e["incremental_mj_per_inference"])
        counts[stage] = store.db.total_changes - n0
    store.commit()
    return counts
