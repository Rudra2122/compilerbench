"""Qualcomm AI Hub job orchestration: typed failures, timeouts, retries, resumable jobs.

V2 wrapped each variant in `except Exception: traceback.print_exc()`, waited on
remote jobs without a bound, picked `next(iter(outputs.values()))` as the logits,
and wrote a results file even when variants had failed.

Here:
  * Every remote step goes through `Orchestrator.step`, which records the job in a
    durable ledger (runs/.../profiles/aihub_jobs.json, rewritten atomically after
    every change). Rerunning the stage reattaches to recorded job IDs instead of
    submitting duplicates.
  * Submissions retry a bounded number of times on transient errors; waits have
    an explicit timeout; every failure is a StepFailure with a FailureKind.
  * A variant whose dependency failed is recorded as `skipped` with the cause.
  * Model outputs are selected by name (or must be unique), and checked for shape,
    dtype and finiteness before any accuracy is computed.
  * The SDK is reached only through `HubClient`, so all of this is testable with a
    fake client (tests/integration/test_aihub_mock.py).
"""
from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from orchestration.atomic import atomic_write_json


class FailureKind(str, enum.Enum):
    COMPILE = "compile_failed"
    QUANTIZE = "quantize_failed"
    PROFILE = "profile_failed"
    INFERENCE = "inference_failed"
    TIMEOUT = "timeout"
    TRANSIENT = "transient_exhausted"
    DEPENDENCY = "dependency_failed"
    OUTPUT_CONTRACT = "output_contract_violation"
    QIO_METADATA = "qio_metadata_unavailable"
    CONFIG = "configuration_error"


STEP_KIND = {"compile": FailureKind.COMPILE, "compile_onnx": FailureKind.COMPILE, "quantize": FailureKind.QUANTIZE,
             "profile": FailureKind.PROFILE, "inference": FailureKind.INFERENCE}


class StepFailure(RuntimeError):
    def __init__(self, kind: FailureKind, step: str, message: str, url: str | None = None):
        self.kind, self.step, self.url = kind, step, url
        super().__init__(f"[{kind.value}] {step}: {message}" + (f" ({url})" if url else ""))

    def to_dict(self):
        return {"kind": self.kind.value, "step": self.step, "message": str(self), "url": self.url}


TRANSIENT_NAMES = ("Timeout", "Connection", "HTTP", "Temporar", "Unavailable", "RemoteDisconnected")


def is_transient(e: BaseException) -> bool:
    return isinstance(e, (ConnectionError, TimeoutError)) or any(t in type(e).__name__ for t in TRANSIENT_NAMES)


# ----------------------------------------------------------------------------- client interface
class Job(Protocol):
    job_id: str
    url: str

    def get_status(self) -> Any: ...


class HubClient(Protocol):
    def submit(self, step: str, **kwargs) -> Job: ...
    def get_job(self, job_id: str) -> Job: ...
    def result(self, step: str, job: Job) -> Any: ...


class QaiHubClient:
    """Thin adapter over the qai_hub SDK. Everything SDK-specific lives here."""

    def __init__(self):
        import qai_hub as hub
        self.hub = hub

    def submit(self, step, **kw):
        h = self.hub
        if step in ("compile", "compile_onnx"):
            return h.submit_compile_job(**kw)
        if step == "quantize":
            return h.submit_quantize_job(**kw)
        if step == "profile":
            return h.submit_profile_job(**kw)
        if step == "inference":
            return h.submit_inference_job(**kw)
        raise ValueError(step)

    def get_job(self, job_id):
        return self.hub.get_job(job_id)

    def result(self, step, job):
        if step in ("compile", "compile_onnx", "quantize"):
            m = job.get_target_model()
            if m is None:
                raise StepFailure(STEP_KIND[step], step, "job produced no target model", job.url)
            return m
        if step == "profile":
            return job.download_profile()
        if step == "inference":
            return job.download_output_data()
        raise ValueError(step)


def _status(job) -> tuple[bool, bool, str]:
    """(finished, success, message) from a qai_hub JobStatus-like object."""
    s = job.get_status()
    finished = bool(getattr(s, "finished", False))
    success = bool(getattr(s, "success", False))
    msg = getattr(s, "message", None) or getattr(s, "code", None) or str(s)
    return finished, success, str(msg)


# ----------------------------------------------------------------------------- ledger + orchestrator
@dataclass
class Policy:
    timeout_s: dict = field(default_factory=lambda: {"compile": 3600, "compile_onnx": 3600, "quantize": 3600,
                                                     "profile": 3600, "inference": 5400})
    poll_s: float = 15.0
    submit_retries: int = 3
    status_retries: int = 5
    backoff_s: float = 5.0


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        import json
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"variants": {}}

    def get(self, variant, step) -> dict | None:
        return self.data["variants"].get(variant, {}).get(step)

    def put(self, variant, step, rec: dict):
        self.data["variants"].setdefault(variant, {})[step] = rec
        atomic_write_json(self.path, self.data)

    def set_variant_status(self, variant, status, failure=None):
        v = self.data["variants"].setdefault(variant, {})
        v["_status"] = {"status": status, "failure": failure, "t": time.time()}
        atomic_write_json(self.path, self.data)


class Orchestrator:
    def __init__(self, client: HubClient, ledger: Ledger, policy: Policy | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.client, self.ledger, self.policy = client, ledger, policy or Policy()
        self.sleep, self.clock = sleep, clock

    def _submit(self, variant, step, kw):
        last = None
        for attempt in range(1, self.policy.submit_retries + 1):
            try:
                return self.client.submit(step, **kw)
            except StepFailure:
                raise
            except Exception as e:
                if not is_transient(e):
                    raise StepFailure(STEP_KIND.get(step, FailureKind.CONFIG), step,
                                      f"submission rejected: {type(e).__name__}: {e}") from e
                last = e
                self.sleep(self.policy.backoff_s * attempt)
        raise StepFailure(FailureKind.TRANSIENT, step, f"submission failed {self.policy.submit_retries}x: {last}")

    def _wait(self, step, job):
        deadline = self.clock() + self.policy.timeout_s.get(step, 3600)
        errors = 0
        while True:
            try:
                finished, success, msg = _status(job)
                errors = 0
            except Exception as e:
                if not is_transient(e) or errors >= self.policy.status_retries:
                    raise StepFailure(FailureKind.TRANSIENT, step, f"status polling failed: {e}", job.url) from e
                errors += 1
                finished, success, msg = False, False, ""
            if finished:
                if not success:
                    raise StepFailure(STEP_KIND.get(step, FailureKind.CONFIG), step, msg, job.url)
                return
            if self.clock() >= deadline:
                raise StepFailure(FailureKind.TIMEOUT, step,
                                  f"not finished after {self.policy.timeout_s.get(step)} s; job left running, "
                                  "rerun the stage to reattach", job.url)
            self.sleep(self.policy.poll_s)

    def step(self, variant: str, step: str, **kw):
        """Submit (or reattach to) one remote job, wait for it, and return its result."""
        rec = self.ledger.get(variant, step)
        job = None
        if rec and rec.get("job_id") and rec.get("status") in ("submitted", "succeeded"):
            try:
                job = self.client.get_job(rec["job_id"])
                print(f"  [{variant}] {step}: reattached to {rec['job_id']}")
            except Exception as e:
                print(f"  [{variant}] {step}: could not reattach to {rec['job_id']} ({e}); resubmitting")
                job = None
        if job is None:
            job = self._submit(variant, step, kw)
            self.ledger.put(variant, step, {"job_id": job.job_id, "url": job.url, "status": "submitted",
                                            "submitted_unix": time.time()})
            print(f"  [{variant}] {step}: {job.url}")
        try:
            self._wait(step, job)
            result = self.client.result(step, job)
        except StepFailure as f:
            status = "timeout" if f.kind == FailureKind.TIMEOUT else "failed"
            self.ledger.put(variant, step, {**(self.ledger.get(variant, step) or {}), "status": status,
                                            "failure": f.to_dict(), "finished_unix": time.time()})
            raise
        dev = getattr(job, "device", None)   # the device AI Hub actually used (family requests resolve to one)
        self.ledger.put(variant, step, {**(self.ledger.get(variant, step) or {}), "status": "succeeded",
                                        "finished_unix": time.time(),
                                        "device_actual": (getattr(dev, "name", None) or str(dev)) if dev else None,
                                        "device_attributes": list(getattr(dev, "attributes", []) or [])})
        return result

    def url(self, variant, step):
        r = self.ledger.get(variant, step)
        return r and r.get("url")


# ----------------------------------------------------------------------------- outputs
def select_output(outputs: dict, expected_name: str | None, step="inference") -> tuple[str, list]:
    if not isinstance(outputs, dict) or not outputs:
        raise StepFailure(FailureKind.OUTPUT_CONTRACT, step, f"no outputs returned ({type(outputs).__name__})")
    if expected_name is not None:
        if expected_name not in outputs:
            raise StepFailure(FailureKind.OUTPUT_CONTRACT, step,
                              f"expected output {expected_name!r}, got {sorted(outputs)}")
        return expected_name, outputs[expected_name]
    if len(outputs) != 1:
        raise StepFailure(FailureKind.OUTPUT_CONTRACT, step,
                          f"model has {len(outputs)} outputs {sorted(outputs)}; pass --output-name")
    name = next(iter(outputs))
    return name, outputs[name]


def stack_outputs(values: list, n_expected: int, classes=1000, dtype=None, step="inference") -> np.ndarray:
    if len(values) != n_expected:
        raise StepFailure(FailureKind.OUTPUT_CONTRACT, step, f"{len(values)} outputs for {n_expected} inputs")
    arrs = []
    for i, v in enumerate(values):
        a = np.asarray(v)
        if a.size != classes:
            raise StepFailure(FailureKind.OUTPUT_CONTRACT, step, f"output {i} has {a.size} values, expected {classes}")
        if dtype is not None and a.dtype != np.dtype(dtype):
            raise StepFailure(FailureKind.OUTPUT_CONTRACT, step, f"output {i} dtype {a.dtype}, expected {np.dtype(dtype)}")
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise StepFailure(FailureKind.OUTPUT_CONTRACT, step, f"output {i} has NaN/Inf")
        arrs.append(a.reshape(1, classes))
    return np.concatenate(arrs)


# ----------------------------------------------------------------------------- quantized I/O metadata
def _const(model, name):
    from onnx import numpy_helper
    for i in model.graph.initializer:
        if i.name == name:
            return numpy_helper.to_array(i)
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output[0] == name:
            for a in n.attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t)
    return None


def qio_params_from_onnx(onnx_path, input_name: str | None = None) -> dict:
    """Input/output quantization parameters of a QDQ ONNX model, read from the graph itself.

    Input:  the QuantizeLinear that consumes the graph input.
    Output: the DequantizeLinear that produces the graph output.
    Signedness comes from the zero-point dtype (uint8 vs int8). If the graph does
    not have exactly this structure, a StepFailure(QIO_METADATA) is raised: the
    parameters are never guessed.
    """
    import onnx
    m = onnx.load(str(onnx_path), load_external_data=False)
    gin = [i.name for i in m.graph.input if _const(m, i.name) is None]
    gout = [o.name for o in m.graph.output]
    if input_name is None:
        if len(gin) != 1:
            raise StepFailure(FailureKind.QIO_METADATA, "qio", f"expected one graph input, found {gin}")
        input_name = gin[0]
    if len(gout) != 1:
        raise StepFailure(FailureKind.QIO_METADATA, "qio", f"expected one graph output, found {gout}")

    def params(node, role):
        if len(node.input) < 3:
            raise StepFailure(FailureKind.QIO_METADATA, "qio", f"{role} {node.op_type} has no zero point input")
        s, z = _const(m, node.input[1]), _const(m, node.input[2])
        if s is None or z is None:
            raise StepFailure(FailureKind.QIO_METADATA, "qio", f"{role} scale/zero point are not constants")
        if s.size != 1 or z.size != 1:
            raise StepFailure(FailureKind.QIO_METADATA, "qio", f"{role} is not per-tensor (scale shape {s.shape})")
        if z.dtype not in (np.uint8, np.int8):
            raise StepFailure(FailureKind.QIO_METADATA, "qio", f"{role} zero-point dtype {z.dtype} is not 8-bit")
        return {"scale": float(s.reshape(())), "zero_point": int(z.reshape(())), "dtype": str(z.dtype),
                "signed": z.dtype == np.int8, "node": node.name}

    q_in = [n for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[0] == input_name]
    dq_out = [n for n in m.graph.node if n.op_type == "DequantizeLinear" and n.output[0] == gout[0]]
    if len(q_in) != 1:
        raise StepFailure(FailureKind.QIO_METADATA, "qio",
                          f"{len(q_in)} QuantizeLinear nodes consume input {input_name!r} (need exactly 1)")
    if len(dq_out) != 1:
        producer = [n.op_type for n in m.graph.node if gout[0] in n.output]
        raise StepFailure(FailureKind.QIO_METADATA, "qio",
                          f"graph output {gout[0]!r} is produced by {producer}, not a DequantizeLinear")
    return {"input_name": input_name, "output_name": gout[0], "input": params(q_in[0], "input"),
            "output": params(dq_out[0], "output"), "source": str(onnx_path)}


def quantize_inputs(xs: list[np.ndarray], p: dict) -> list[np.ndarray]:
    from quantization.reference.int8 import quantize
    return [quantize(x, p["scale"], p["zero_point"], np.dtype(p["dtype"])) for x in xs]


def dequantize_outputs(q: np.ndarray, p: dict) -> np.ndarray:
    from quantization.reference.int8 import dequantize
    if q.dtype != np.dtype(p["dtype"]):
        raise StepFailure(FailureKind.OUTPUT_CONTRACT, "qio",
                          f"quantized output dtype {q.dtype} != expected {p['dtype']}; refusing to dequantize")
    return dequantize(q, p["scale"], p["zero_point"])


def download_onnx(model, dest) -> "Path":
    """Download an AI Hub ONNX model and return the path of the .onnx file.

    AI Hub may append its own extension and ship the model as a zip (model.onnx plus
    external-data files): asking for "q.onnx" can produce "q.onnx.onnx.zip". The zip is
    extracted next to `dest` (member names checked: no absolute paths, no "..") and the
    single .onnx inside is returned, with its external data alongside it.
    """
    import zipfile
    from pathlib import Path
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    got = model.download(str(dest))
    cands = [Path(got)] if got else []
    cands += [dest] + sorted(dest.parent.glob(dest.name + "*"))
    path = next((p for p in cands if p.is_file()), None)
    if path is None:
        raise StepFailure(FailureKind.CONFIG, "download", f"AI Hub download produced no file near {dest}")
    if not zipfile.is_zipfile(path):
        return path
    out = dest.parent / (dest.stem + "_unzipped")
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.startswith("/") or ".." in Path(n).parts:
                raise StepFailure(FailureKind.CONFIG, "download", f"unsafe member in {path.name}: {n}")
        z.extractall(out)
    onnx_files = sorted(p for p in out.rglob("*.onnx") if p.is_file())
    if len(onnx_files) != 1:
        raise StepFailure(FailureKind.CONFIG, "download",
                          f"expected one .onnx in {path.name}, found {[p.name for p in onnx_files]}")
    return onnx_files[0]


def interpret_qio_output(values: list, n_expected: int, p: dict, classes=1000, step="qio") -> tuple[np.ndarray, dict]:
    """Logits from a --quantize_io model's outputs. AI Hub returned float32 on the M3 run, which is either
    raw 8-bit codes stored as float ("codes": dequantize) or values already dequantized ("dequantized":
    use as is). Decided from the data and recorded; anything else is "float_off_grid" with the error."""
    from quantization.reference.int8 import dequantize
    raw = stack_outputs(values, n_expected, classes=classes, step=step)
    dt = np.dtype(p["dtype"]); info = np.iinfo(dt)
    scale, zp = float(p["scale"]), float(p["zero_point"])
    if raw.dtype == dt:
        return dequantize(raw, scale, zp), {"form": "native_8bit", "returned_dtype": str(raw.dtype)}
    if raw.dtype.kind not in "fiu":
        raise StepFailure(FailureKind.OUTPUT_CONTRACT, step, f"unexpected output dtype {raw.dtype}")
    r = raw.astype(np.float64)
    if np.abs(r - np.round(r)).max() < 1e-6 and r.min() >= info.min and r.max() <= info.max:
        return dequantize(np.round(r).astype(dt), scale, zp), {"form": "codes", "returned_dtype": str(raw.dtype)}
    g = r / scale + zp
    err = float(np.abs(g - np.round(g)).max())
    meta = {"returned_dtype": str(raw.dtype), "grid_error_steps": err, "grid_range": [float(g.min()), float(g.max())]}
    if err < 1e-2 and g.min() >= info.min - 0.5 and g.max() <= info.max + 0.5:
        return r.astype(np.float32), {"form": "dequantized", **meta}
    return r.astype(np.float32), {"form": "float_off_grid", **meta,
                                  "warning": "outputs not on the graph's output grid: AI Hub's output scale/zero-point differ"}
