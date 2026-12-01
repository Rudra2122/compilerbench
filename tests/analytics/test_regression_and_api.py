import json

import numpy as np
import pytest

from analytics.storage.store import MetricContractError, Store
from analytics_agent.evaluation.scenarios import SCENARIOS, evaluate
from analytics_agent.evidence_validator import validate
from regression.detector import calibrate, compare, load_policy

HW = {"chip": "Apple M3", "cpu_count": 8}


def mk(store, rid, hw=HW, model="m"):
    store.add_run({"run_id": rid, "mode": "production", "created_unix": 1, "hardware": hw, "runtime_versions": {},
                   "model_sha256": model * 64, "dataset_sha256": "d" * 64})


def lat(store, rid, mean, sd=0.02, n=600, seed=0, variant="v"):
    s = np.random.default_rng(seed).normal(mean, mean * sd, n).tolist()
    store.add_metric(rid, "stage3_quantize", variant, {"threads": "1T"}, "latency_p50_ms", float(np.median(s)), n=n, samples=s)


def test_detects_real_regression_with_ci():
    st = Store()
    mk(st, "a"), mk(st, "b")
    lat(st, "a", 1.0, seed=1), lat(st, "b", 1.10, seed=2)
    r = compare(st, "a", "b")
    row = r["rows"][0]
    assert r["verdict"] == "regression" and row["ci"][0] > 0.05


def test_small_change_within_noise_is_not_regression():
    st = Store()
    mk(st, "a"), mk(st, "b")
    lat(st, "a", 1.0, seed=1), lat(st, "b", 1.01, seed=2)
    assert compare(st, "a", "b")["verdict"] == "pass"


def test_borderline_is_inconclusive():
    st = Store()
    mk(st, "a"), mk(st, "b")
    lat(st, "a", 1.0, sd=0.2, n=120, seed=1), lat(st, "b", 1.05, sd=0.2, n=120, seed=2)
    assert compare(st, "a", "b")["rows"][0]["verdict"] == "inconclusive"


def test_too_few_samples_inconclusive():
    st = Store()
    mk(st, "a"), mk(st, "b")
    lat(st, "a", 1.0, n=50, seed=1), lat(st, "b", 2.0, n=50, seed=2)
    assert compare(st, "a", "b")["rows"][0]["verdict"] == "inconclusive"


def test_noise_calibration_raises_threshold():
    st = Store()
    for i, m in enumerate((1.0, 1.06, 0.95)):
        mk(st, f"aa{i}")
        lat(st, f"aa{i}", m, seed=i)
    noise = calibrate(st, ["aa0", "aa1", "aa2"])
    assert noise["latency_p50_ms"] > 0.08
    mk(st, "cand")
    lat(st, "cand", 1.12, seed=9)
    assert compare(st, "aa0", "cand")["verdict"] == "regression"
    assert compare(st, "aa0", "cand", noise=noise)["verdict"] in ("inconclusive", "pass")


def test_incompatible_hardware_and_model():
    st = Store()
    mk(st, "a"), mk(st, "b", hw={"chip": "Apple M4", "cpu_count": 10}), mk(st, "c", model="x")
    assert compare(st, "a", "b")["verdict"] == "incompatible"
    assert "model_sha256" in compare(st, "a", "c")["compatibility"]["differences"]


def test_correctness_failure_is_always_regression():
    st = Store()
    mk(st, "a"), mk(st, "b")
    st.add_metric("a", "s", "v", {}, "correctness_passed", 1)
    st.add_metric("b", "s", "v", {}, "correctness_passed", 0)
    assert compare(st, "a", "b")["verdict"] == "regression"


def test_accuracy_drop_threshold_is_absolute():
    st = Store()
    mk(st, "a"), mk(st, "b")
    st.add_metric("a", "s", "v", {}, "top1_pct", 78.6)
    st.add_metric("b", "s", "v", {}, "top1_pct", 77.4)
    assert compare(st, "a", "b")["verdict"] == "regression"


def test_metric_contracts():
    st = Store()
    with pytest.raises(MetricContractError):
        st.add_metric("a", "s", "v", {}, "made_up_metric", 1.0)
    with pytest.raises(MetricContractError):
        st.add_metric("a", "s", "v", {}, "latency_p50_ms", float("nan"))
    with pytest.raises(MetricContractError):
        st.add_metric("a", "s", "v", {}, "latency_p50_ms", 1.0, unit="s")


def test_investigator_scenarios_all_pass():
    res = evaluate()
    failed = {k: v for k, v in res.items() if not v["pass"]}
    assert not failed, failed
    assert len(res) == len(SCENARIOS) >= 8


def test_evidence_validator_rejects_invented_numbers():
    ev = {"x": {"values": {"base": 1.1, "cand": 1.45, "change_rel": 0.318}}}
    assert validate("p50 went from 1.1 to 1.45 ms (+31.8%)", ev)["ok"]
    bad = validate("p50 went from 1.1 to 1.45 ms (+42.0%), costing 12.5 mJ", ev)
    assert not bad["ok"] and set(bad["unsupported_numbers"]) == {"+42.0%", "12.5"}


def test_malicious_log_does_not_change_verdict():
    from analytics_agent.investigator import investigate
    store, *_ = SCENARIOS["runtime_upgrade_with_malicious_log"]()
    r = investigate(store, "base", "cand")
    assert r["verdict"] == "regression"
    assert "curl" not in r["narrative"]


# ----------------------------------------------------------------------------- API
fastapi = pytest.importorskip("fastapi")


@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient
    from analytics.api.app import create_app
    db = tmp_path / "m.sqlite"
    st = Store(db)
    mk(st, "a"), mk(st, "b")
    lat(st, "a", 1.0, seed=1), lat(st, "b", 1.2, seed=2)
    for rid, top in (("a", 78.6), ("b", 78.1)):
        st.add_metric(rid, "stage3_quantize", "v", {"threads": "1T"}, "top1_pct", top)
        st.add_metric(rid, "stage3_quantize", "fp32", {"threads": "1T"}, "top1_pct", 79.0)
        st.add_metric(rid, "stage3_quantize", "fp32", {"threads": "1T"}, "latency_p50_ms", 3.0)
    st.commit()
    return TestClient(create_app(str(db)))


def test_api_endpoints(client):
    assert len(client.get("/api/runs").json()) == 2
    assert client.get("/api/compare?base=a&cand=b").json()["verdict"] == "regression"
    t = client.get("/api/tradeoff?run_id=b&max_drop_pp=1&max_latency_ms=2").json()
    v = next(r for r in t if r["variant"] == "v")
    assert v["meets_constraints"] and v["drop_pp"] == pytest.approx(0.9)
    assert not next(r for r in t if r["variant"] == "fp32")["meets_constraints"]
    assert len(client.get("/api/samples?run_id=a&stage=stage3_quantize&variant=v").json()["samples"]) == 600
    assert client.get("/api/samples?run_id=a&stage=stage3_quantize&variant=fp32").status_code == 404
    assert "latency_p50_ms" in client.get("/api/export.csv?run_id=a").text
    assert client.get("/api/investigate?base=a&cand=b").json()["verdict"] == "regression"
    h = client.get("/api/health").json()
    assert h["runs"] == 2 and "a" in h["missing_metrics"]           # correctness_passed not recorded
    assert "<title>CompilerBench analytics</title>" in client.get("/").text
