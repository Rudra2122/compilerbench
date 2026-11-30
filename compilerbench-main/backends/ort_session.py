"""One ONNX Runtime session factory for benchmarking, profiling, graph dumps and accuracy.

V2 explained performance with a graph dumped under ORT_ENABLE_EXTENDED while the
benchmark ran under ORT_ENABLE_ALL. ALL adds layout transforms (e.g. NCHWc on
x86) and more fusions, so the "graph that explains the number" was not the
graph that produced it. Every ORT session in this repo now comes from
`make_session(path, cfg)`, and the optimized-graph dump and the profiler trace
are produced by sessions built from the *same* SessionConfig object, whose hash
is stored next to every result.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from orchestration.atomic import sha256_json

LEVELS = {"disable": "ORT_DISABLE_ALL", "basic": "ORT_ENABLE_BASIC",
          "extended": "ORT_ENABLE_EXTENDED", "all": "ORT_ENABLE_ALL"}


@dataclass(frozen=True)
class SessionConfig:
    opt_level: str = "all"
    intra_op_threads: int | None = None      # None = ORT default (physical cores)
    inter_op_threads: int = 1
    sequential: bool = True
    providers: tuple = ("CPUExecutionProvider",)
    allow_spinning: bool | None = None        # None = ORT default

    def validate(self):
        if self.opt_level not in LEVELS:
            raise ValueError(f"opt_level must be one of {list(LEVELS)}")
        if self.intra_op_threads is not None and self.intra_op_threads < 1:
            raise ValueError("intra_op_threads must be >= 1 or None")
        return self

    @property
    def sha256(self) -> str:
        return sha256_json(asdict(self))

    def describe(self) -> dict:
        return {**asdict(self), "sha256": self.sha256}


def _options(cfg: SessionConfig, *, optimized_path=None, profile_prefix=None):
    import onnxruntime as ort
    cfg.validate()
    so = ort.SessionOptions()
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, LEVELS[cfg.opt_level])
    if cfg.intra_op_threads is not None:
        so.intra_op_num_threads = cfg.intra_op_threads
    so.inter_op_num_threads = cfg.inter_op_threads
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL if cfg.sequential else ort.ExecutionMode.ORT_PARALLEL
    if cfg.allow_spinning is not None:
        so.add_session_config_entry("session.intra_op.allow_spinning", "1" if cfg.allow_spinning else "0")
    if optimized_path:
        so.optimized_model_filepath = str(optimized_path)
        so.log_severity_level = 3   # the NCHWc "hardware specific" warning is expected: that IS the graph we run
    if profile_prefix:
        so.enable_profiling = True
        so.profile_file_prefix = str(profile_prefix)
    return so


def make_session(path, cfg: SessionConfig):
    """`path` may be a file path or serialized model bytes."""
    import onnxruntime as ort
    src = path if isinstance(path, (bytes, bytearray)) else str(path)
    return ort.InferenceSession(src, _options(cfg), providers=list(cfg.providers))


def optimized_graph(path, cfg: SessionConfig, out_path) -> dict:
    """Dump the graph ORT actually runs under `cfg` and return its op histogram."""
    import onnx
    import onnxruntime as ort
    ort.InferenceSession(str(path), _options(cfg, optimized_path=out_path), providers=list(cfg.providers))
    g = onnx.load(str(out_path), load_external_data=False)
    return {"session_config": cfg.describe(), "path": str(out_path),
            "op_histogram": dict(Counter(n.op_type for n in g.graph.node)),
            "node_names": [n.name for n in g.graph.node]}


def profile(path, cfg: SessionConfig, feed: dict, runs: int = 50, warmup: int = 10, out_dir=None) -> dict:
    """Run with ORT's profiler and aggregate kernel time per node and per op type.

    Correlates profiler events with the optimized graph of the same config, so
    every node in the trace can be found in the dumped graph. Note: this is ORT's
    per-node kernel wall time. It is not proof of which machine instructions ran
    (an MLAS kernel name is not visible here); say "ORT executed QLinearConv for
    node X for Y us", not "the int8 GEMM microkernel ran".
    """
    import onnxruntime as ort
    out_dir = Path(out_dir or tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = optimized_graph(path, cfg, out_dir / "optimized.onnx")
    sess = ort.InferenceSession(str(path), _options(cfg, profile_prefix=out_dir / "ort_profile"),
                                providers=list(cfg.providers))
    for _ in range(warmup):
        sess.run(None, feed)
    for _ in range(runs):
        sess.run(None, feed)
    trace_path = sess.end_profiling()
    events = json.loads(Path(trace_path).read_text())
    per_node = defaultdict(lambda: {"op_type": None, "provider": None, "total_us": 0.0, "calls": 0})
    model_run_us = []
    for e in events:
        if e.get("cat") == "Session" and e.get("name") == "model_run":
            model_run_us.append(e.get("dur", 0))
        if e.get("cat") != "Node" or not str(e.get("name", "")).endswith("_kernel_time"):
            continue
        name = e["name"][: -len("_kernel_time")]
        a = e.get("args", {})
        rec = per_node[name]
        rec["op_type"] = a.get("op_name")
        rec["provider"] = a.get("provider")
        rec["total_us"] += e.get("dur", 0)
        rec["calls"] += 1
    known = set(opt["node_names"])
    nodes = []
    for name, r in per_node.items():
        nodes.append({"node": name, **r, "mean_us": r["total_us"] / max(r["calls"], 1),
                      "in_optimized_graph": name in known})
    nodes.sort(key=lambda r: -r["total_us"])
    by_op = defaultdict(float)
    for r in nodes:
        by_op[r["op_type"]] += r["mean_us"]
    total_kernel = sum(by_op.values())
    mean_run = (sum(model_run_us[-runs:]) / max(len(model_run_us[-runs:]), 1)) if model_run_us else None
    return {
        "session_config": cfg.describe(), "trace_path": str(trace_path), "runs": runs,
        "optimized_graph_ops": opt["op_histogram"],
        "per_op_type_mean_us": dict(sorted(by_op.items(), key=lambda kv: -kv[1])),
        "kernel_sum_mean_us": total_kernel,
        "model_run_mean_us": mean_run,
        "framework_overhead_mean_us": (mean_run - total_kernel) if mean_run is not None else None,
        "unmatched_trace_nodes": [r["node"] for r in nodes if not r["in_optimized_graph"]],
        "top_nodes": nodes[:25],
    }
