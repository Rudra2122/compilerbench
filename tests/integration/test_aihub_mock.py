"""AI Hub orchestration against a fake client. Passing these says the *orchestration* is
correct; it says nothing about the device. Real-device runs are separate (tests/hardware)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from orchestration import aihub as A


class FakeJob:
    def __init__(self, jid, script):
        self.job_id, self.url = jid, f"https://hub/{jid}"
        self.script = list(script)        # sequence of statuses: "running" | "ok" | "fail" | Exception
        self.device = SimpleNamespace(name="Samsung Galaxy S24", attributes=["chipset:qualcomm-snapdragon-8gen3"])

    def get_status(self):
        s = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(s, Exception):
            raise s
        return SimpleNamespace(finished=s in ("ok", "fail"), success=s == "ok", message=f"status {s}")


class FakeClient:
    def __init__(self, scripts=None, submit_errors=None, results=None):
        self.scripts = scripts or {}
        self.submit_errors = list(submit_errors or [])
        self.results = results or {}
        self.submitted, self.jobs, self.n = [], {}, 0

    def submit(self, step, **kw):
        if self.submit_errors:
            e = self.submit_errors.pop(0)
            if e:
                raise e
        self.n += 1
        j = FakeJob(f"j{self.n}", self.scripts.get(step, ["ok"]))
        self.jobs[j.job_id] = j
        self.submitted.append(step)
        return j

    def get_job(self, jid):
        return self.jobs[jid]

    def result(self, step, job):
        return self.results.get(step, f"result-of-{job.job_id}")


def orch(tmp_path, client, **pol):
    p = A.Policy(poll_s=1, backoff_s=0, **pol)
    clock = {"t": 0.0}

    def sleep(s):
        clock["t"] += s
    return A.Orchestrator(client, A.Ledger(tmp_path / "jobs.json"), p, sleep=sleep, clock=lambda: clock["t"])


def test_success_records_ledger_and_device(tmp_path):
    c = FakeClient(scripts={"compile": ["running", "running", "ok"]})
    o = orch(tmp_path, c)
    assert o.step("v", "compile", model="m") == "result-of-j1"
    rec = json.loads((tmp_path / "jobs.json").read_text())["variants"]["v"]["compile"]
    assert rec["status"] == "succeeded" and rec["device_actual"] == "Samsung Galaxy S24"


def test_remote_failure_is_typed(tmp_path):
    o = orch(tmp_path, FakeClient(scripts={"compile": ["running", "fail"]}))
    with pytest.raises(A.StepFailure) as e:
        o.step("v", "compile")
    assert e.value.kind == A.FailureKind.COMPILE
    assert o.ledger.get("v", "compile")["status"] == "failed"


def test_timeout_is_bounded(tmp_path):
    o = orch(tmp_path, FakeClient(scripts={"profile": ["running"]}), timeout_s={"profile": 30})
    with pytest.raises(A.StepFailure) as e:
        o.step("v", "profile")
    assert e.value.kind == A.FailureKind.TIMEOUT
    assert o.ledger.get("v", "profile")["status"] == "timeout"


def test_transient_submit_retried_then_succeeds(tmp_path):
    c = FakeClient(submit_errors=[ConnectionError("reset"), TimeoutError("slow"), None])
    assert orch(tmp_path, c, submit_retries=3).step("v", "inference") == "result-of-j1"


def test_transient_submit_exhausted(tmp_path):
    c = FakeClient(submit_errors=[ConnectionError("x")] * 5)
    with pytest.raises(A.StepFailure) as e:
        orch(tmp_path, c, submit_retries=3).step("v", "inference")
    assert e.value.kind == A.FailureKind.TRANSIENT


def test_non_transient_submit_not_retried(tmp_path):
    c = FakeClient(submit_errors=[ValueError("bad option --foo")])
    with pytest.raises(A.StepFailure) as e:
        orch(tmp_path, c).step("v", "compile")
    assert e.value.kind == A.FailureKind.COMPILE and c.submitted == []


def test_flaky_status_polling_tolerated(tmp_path):
    c = FakeClient(scripts={"compile": [ConnectionError("blip"), "running", "ok"]})
    assert orch(tmp_path, c).step("v", "compile") == "result-of-j1"


def test_resume_reattaches_instead_of_resubmitting(tmp_path):
    c = FakeClient(scripts={"profile": ["running"]})
    o = orch(tmp_path, c, timeout_s={"profile": 5})
    with pytest.raises(A.StepFailure):
        o.step("v", "profile")
    # interrupted/timeout: job still running remotely. Mark as submitted (as an interrupted process would leave it).
    rec = o.ledger.get("v", "profile")
    o.ledger.put("v", "profile", {**rec, "status": "submitted"})
    c.jobs[rec["job_id"]].script = ["ok"]
    o2 = orch(tmp_path, c)
    assert o2.step("v", "profile") == f"result-of-{rec['job_id']}"
    assert c.submitted.count("profile") == 1


def test_output_selection_by_name():
    assert A.select_output({"logits": [1]}, "logits") == ("logits", [1])
    assert A.select_output({"output_0": [1]}, None) == ("output_0", [1])
    with pytest.raises(A.StepFailure, match="2 outputs"):
        A.select_output({"a": [], "b": []}, None)
    with pytest.raises(A.StepFailure, match="expected output"):
        A.select_output({"a": []}, "logits")
    with pytest.raises(A.StepFailure):
        A.select_output({}, None)


def test_stack_outputs_contract():
    good = [np.zeros((1, 1000), np.float32)] * 3
    assert A.stack_outputs(good, 3).shape == (3, 1000)
    with pytest.raises(A.StepFailure, match="outputs for"):
        A.stack_outputs(good, 4)
    with pytest.raises(A.StepFailure, match="values"):
        A.stack_outputs([np.zeros(10)], 1)
    bad = [np.full((1, 1000), np.nan, np.float32)]
    with pytest.raises(A.StepFailure, match="NaN"):
        A.stack_outputs(bad, 1)
    with pytest.raises(A.StepFailure, match="dtype"):
        A.stack_outputs([np.zeros(1000, np.float32)], 1, dtype=np.uint8)


# ----------------------------------------------------------------------------- quantized I/O
onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def _qdq_model(path, in_dtype=np.uint8, out_dq=True, per_channel=False):
    zp_t = numpy_helper.from_array(np.array(3, in_dtype), "zp_in")
    s_in = numpy_helper.from_array(np.array(0.02 if not per_channel else [0.02, 0.03], np.float32), "s_in")
    s_out = numpy_helper.from_array(np.array(0.1, np.float32), "s_out")
    zp_out = numpy_helper.from_array(np.array(-5, np.int8), "zp_out")
    nodes = [helper.make_node("QuantizeLinear", ["image", "s_in", "zp_in"], ["q"]),
             helper.make_node("DequantizeLinear", ["q", "s_in", "zp_in"], ["dq"]),
             helper.make_node("QuantizeLinear", ["dq", "s_out", "zp_out"], ["q2"])]
    if out_dq:
        nodes.append(helper.make_node("DequantizeLinear", ["q2", "s_out", "zp_out"], ["logits"]))
    else:
        nodes.append(helper.make_node("DequantizeLinear", ["q2", "s_out", "zp_out"], ["dq2"]))
        nodes.append(helper.make_node("Identity", ["dq2"], ["logits"]))
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 4])],
                          [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
                          [zp_t, s_in, s_out, zp_out])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]), path)
    return path


def test_qio_params_read_from_graph(tmp_path):
    p = A.qio_params_from_onnx(_qdq_model(tmp_path / "m.onnx"))
    assert p["input"] == {**p["input"], "scale": pytest.approx(0.02), "zero_point": 3, "dtype": "uint8", "signed": False}
    assert p["output"]["dtype"] == "int8" and p["output"]["signed"] and p["output"]["zero_point"] == -5


def test_qio_refuses_to_guess(tmp_path):
    with pytest.raises(A.StepFailure) as e:
        A.qio_params_from_onnx(_qdq_model(tmp_path / "m.onnx", out_dq=False))
    assert e.value.kind == A.FailureKind.QIO_METADATA
    with pytest.raises(A.StepFailure, match="per-tensor"):
        A.qio_params_from_onnx(_qdq_model(tmp_path / "m2.onnx", per_channel=True))


def test_qio_round_trip_and_dtype_check():
    p = {"scale": 0.1, "zero_point": -5, "dtype": "int8"}
    x = [np.array([[-20.0, -0.04, 0.05, 0.15, 99.0]], np.float32)]
    q = A.quantize_inputs(x, p)[0]
    assert q.dtype == np.int8
    assert q.tolist() == [[-128, -5, -4, -3, 127]]    # saturates at both ends of int8
    with pytest.raises(A.StepFailure, match="refusing"):
        A.dequantize_outputs(q.astype(np.uint8), p)
    assert np.allclose(A.dequantize_outputs(q, p), [[-12.3, 0.0, 0.1, 0.2, 13.2]], atol=1e-6)
