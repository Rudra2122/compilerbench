import json

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from backends.ort_session import SessionConfig, make_session, optimized_graph, profile  # noqa: E402


@pytest.fixture
def conv_relu_model(tmp_path):
    rng = np.random.default_rng(0)
    W = numpy_helper.from_array(rng.normal(size=(8, 4, 3, 3)).astype(np.float32), "W")
    g = helper.make_graph([helper.make_node("Conv", ["x", "W"], ["c"], pads=[1, 1, 1, 1], name="conv"),
                           helper.make_node("Relu", ["c"], ["y"], name="relu")], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 16, 16])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 16, 16])], [W])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    p = tmp_path / "m.onnx"
    onnx.save(m, p)
    return p


def test_graph_dump_and_profile_use_the_benchmark_config(conv_relu_model, tmp_path):
    cfg = SessionConfig(opt_level="all", intra_op_threads=1)
    g = optimized_graph(conv_relu_model, cfg, tmp_path / "opt.onnx")
    assert g["session_config"]["sha256"] == cfg.sha256
    assert "Relu" not in g["op_histogram"]               # fused by ORT under this config
    x = np.ones((1, 4, 16, 16), np.float32)
    p = profile(conv_relu_model, cfg, {"x": x}, runs=5, warmup=1, out_dir=tmp_path / "prof")
    assert p["session_config"]["sha256"] == cfg.sha256
    assert p["unmatched_trace_nodes"] == []              # every traced node exists in the dumped graph
    assert p["optimized_graph_ops"] == g["op_histogram"]


def test_different_levels_give_different_graphs(conv_relu_model, tmp_path):
    a = optimized_graph(conv_relu_model, SessionConfig(opt_level="disable"), tmp_path / "a.onnx")
    b = optimized_graph(conv_relu_model, SessionConfig(opt_level="all"), tmp_path / "b.onnx")
    assert a["op_histogram"] != b["op_histogram"]
    assert a["session_config"]["sha256"] != b["session_config"]["sha256"]


def test_session_config_validation():
    with pytest.raises(ValueError):
        SessionConfig(opt_level="max").validate()
    with pytest.raises(ValueError):
        SessionConfig(intra_op_threads=0).validate()


def test_make_session_accepts_bytes(conv_relu_model):
    s = make_session(conv_relu_model.read_bytes(), SessionConfig())
    assert s.run(None, {"x": np.ones((1, 4, 16, 16), np.float32)})[0].shape == (1, 8, 16, 16)


# ----------------------------------------------------------------------------- report
def _stage2(run):
    t = {"top1": 79.0, "top1_ci95": [77.2, 80.8], "top5": 95.0, "n": 1962}
    run.save_stage_result("stage2a_onnx", {"torch_fp32": {"dev": t}, "onnx_fp32": {**t, "logit_max_abs_diff": 5e-5},
                                           "contracts": [{"status": "passed"}]})


@pytest.fixture
def prod_run(tmp_path, smoke_loc, monkeypatch):
    import common
    import report
    from orchestration import dataset as ds
    from orchestration import runs as rr
    man = {**ds.verify_generation(smoke_loc.current_generation()), "mode": "production"}
    run = rr.init_run(tmp_path, "production", dataset_manifest=man, model_id="m", model_sha256="a" * 64)
    (tmp_path / "README.md").write_text("intro\n<!-- RESULTS:START -->\nOLD RESULTS\n<!-- RESULTS:END -->\n")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "MODE", "production")
    monkeypatch.setattr(report, "REQUIRED", ("stage2a_onnx",))
    monkeypatch.setattr(report, "OPTIONAL", ())
    return run, report, tmp_path


def test_report_refuses_missing_stage_and_keeps_readme(prod_run):
    run, report, root = prod_run
    assert report.main(["--run-id", run.run_id]) == 2
    assert "OLD RESULTS" in (root / "README.md").read_text()


def test_report_refuses_tampered_result(prod_run):
    run, report, root = prod_run
    _stage2(run)
    p = run.dir / "results" / "stage2a_onnx.json"
    d = json.loads(p.read_text())
    d["onnx_fp32"]["top1"] = 99.9
    p.write_text(json.dumps(d))
    assert report.main(["--run-id", run.run_id]) == 2
    assert "OLD RESULTS" in (root / "README.md").read_text()


def test_report_refuses_incomplete_stage(prod_run):
    run, report, root = prod_run
    _stage2(run)
    run.save_stage_result("stage2a_onnx", run.load_stage_result("stage2a_onnx"), status="incomplete")
    assert report.main(["--run-id", run.run_id]) == 2
    assert report.main(["--run-id", run.run_id, "--allow-incomplete"]) == 0
    assert "OLD RESULTS" in (root / "README.md").read_text()


def test_report_publishes_complete_run_atomically(prod_run):
    run, report, root = prod_run
    _stage2(run)
    assert report.main(["--run-id", run.run_id]) == 0
    text = (root / "README.md").read_text()
    assert "OLD RESULTS" not in text and run.run_id in text and text.startswith("intro")
    assert json.loads((root / "results" / "v3" / "manifest.json").read_text())["run_id"] == run.run_id
    assert not list((root / "results").glob(".v3-*"))
