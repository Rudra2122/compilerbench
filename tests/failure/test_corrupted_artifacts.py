"""Roadmap §7: a stale or incompatible artifact cannot silently produce a successful benchmark."""
import json
import os
import shutil

import numpy as np
import pytest

from orchestration import dataset as ds
from orchestration import runs as rr
from orchestration.atomic import atomic_write_json


@pytest.fixture
def run_pair(tmp_path, smoke_loc):
    man = ds.verify_generation(smoke_loc.current_generation())
    run = rr.init_run(tmp_path, "smoke", dataset_manifest=man, model_id="m", model_sha256="a" * 64)
    split = ds.load_split(smoke_loc, "dev")
    logits = np.random.default_rng(0).normal(size=(len(split), 1000)).astype(np.float32)
    run.save_reference("dev", logits, split.ids)
    return run, split, logits, man


def test_changed_model_weights_rejected(run_pair):
    run, *_ = run_pair
    with pytest.raises(rr.ArtifactMismatchError, match="model_sha256"):
        run.verify_identity(model_sha256="b" * 64)


def test_changed_preprocessing_rejected(run_pair):
    run, *_ = run_pair
    with pytest.raises(rr.ArtifactMismatchError, match="preprocessing"):
        run.verify_identity(preprocessing_sha256="c" * 64)


def test_reordered_samples_realigned_by_id(run_pair):
    run, split, logits, _ = run_pair
    ids = list(reversed(split.ids))
    got = run.load_reference("dev", ids)
    assert np.array_equal(got, logits[::-1])


def test_unknown_sample_rejected(run_pair):
    run, split, *_ = run_pair
    with pytest.raises(rr.ArtifactMismatchError, match="no reference"):
        run.load_reference("dev", split.ids[:3] + ["smoke/dev/99999"])


def test_corrupted_logits_checksum_failure(run_pair):
    run, *_ = run_pair
    p = run.dir / "reference" / "fp32_dev_logits.npy"
    a = np.load(p)
    a[0, 0] += 1
    np.save(p, a)
    with pytest.raises(rr.ArtifactMismatchError, match="checksum"):
        run.load_reference("dev")


def test_smoke_artifact_in_production_rejected(run_pair, tmp_path):
    run, split, logits, man = run_pair
    prod_man = {**man, "mode": "production", "dataset_sha256": "d" * 64}
    prod = rr.init_run(tmp_path, "production", dataset_manifest=prod_man, model_id="m", model_sha256="a" * 64)
    # copy the smoke reference files and its manifest record into the production run
    shutil.copytree(run.dir / "reference", prod.dir / "reference")
    prod.update_manifest(lambda m: m.setdefault("references", {}).__setitem__("dev", run.manifest["references"]["dev"]))
    with pytest.raises(rr.ArtifactMismatchError, match="different model/dataset/mode"):
        prod.load_reference("dev")
    with pytest.raises(rr.RunNotInitializedError):
        rr.open_run(tmp_path, "production", run.run_id)  # smoke run id does not exist under production
    # a smoke run directory moved under production is still recognised as smoke
    shutil.copytree(run.dir, tmp_path / "runs" / "production" / run.run_id)
    with pytest.raises(rr.ArtifactMismatchError, match="smoke run"):
        rr.open_run(tmp_path, "production", run.run_id)


def test_dataset_cache_mode_mismatch(smoke_loc, tmp_path):
    man = ds.verify_generation(smoke_loc.current_generation())
    with pytest.raises(rr.ArtifactMismatchError, match="mode"):
        rr.init_run(tmp_path, "production", dataset_manifest=man, model_id="m", model_sha256="a" * 64)


def test_identity_is_immutable(run_pair):
    run, *_ = run_pair
    with pytest.raises(rr.ArtifactMismatchError, match="immutable"):
        run.update_manifest(lambda m: m.__setitem__("model_sha256", "z" * 64))
    assert json.loads((run.dir / "manifest.json").read_text())["model_sha256"] == "a" * 64


def test_interrupted_write_does_not_publish(tmp_path, monkeypatch):
    target = tmp_path / "result.json"
    atomic_write_json(target, {"v": 1})

    def crash(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError):
        atomic_write_json(target, {"v": 2})
    monkeypatch.undo()
    assert json.loads(target.read_text()) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["result.json"]


def test_stage_result_tamper_and_status(run_pair):
    run, *_ = run_pair
    run.save_stage_result("stageX", {"value": 1}, status="incomplete", failures=["boom"])
    with pytest.raises(rr.ArtifactMismatchError, match="status"):
        run.load_stage_result("stageX")
    assert run.load_stage_result("stageX", require_complete=False)["value"] == 1
    run.save_stage_result("stageY", {"value": 1})
    p = run.dir / "results" / "stageY.json"
    d = json.loads(p.read_text())
    d["value"] = 2
    p.write_text(json.dumps(d))
    with pytest.raises(rr.ArtifactMismatchError, match="checksum"):
        run.load_stage_result("stageY")


def test_reference_rejects_nan(run_pair):
    run, split, *_ = run_pair
    bad = np.zeros((len(split), 1000), np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run.save_reference("dev", bad, split.ids)


def test_missing_run_is_clear_error(tmp_path):
    with pytest.raises(rr.RunNotInitializedError):
        rr.open_run(tmp_path, "production")


def test_payload_cannot_override_status(run_pair):
    run, *_ = run_pair
    run.save_stage_result("s", {"x": 1})
    doc = run.load_stage_result("s")
    run.save_stage_result("s", doc, status="incomplete")          # doc still says "complete"
    assert run.load_stage_result("s", require_complete=False)["status"] == "incomplete"
    with pytest.raises(ValueError, match="different run"):
        run.save_stage_result("other", doc)
