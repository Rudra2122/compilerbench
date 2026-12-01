"""Immutable experiment runs.

V2 wrote `artifacts/fp32_ref_logits.npy` and every later stage loaded it by
name and compared positionally. If the model, the data cache, the preprocessing
or the eval order changed in between, the comparison was silently wrong.

A run is now a directory

    runs/<mode>/<run_id>/
        manifest.json      identity (fixed at init) + per-stage records (append-only)
        reference/         fp32 reference logits per split, with sample IDs
        models/            exported / quantized / lowered models
        profiles/          ORT traces, AI Hub profiles, telemetry
        results/           one JSON per stage, each stamped with the identity hash
        test_access.log    every read of the locked test split

and every consumer checks the identity before using anything:
model sha256, dataset sha256 (cache generation), preprocessing sha256, mode, and
for reference logits also their own sha256 and the exact sample-ID list.
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from orchestration.atomic import (atomic_save_npy, atomic_write_json, atomic_write_text, sha256_array,
                                  sha256_file, sha256_json, sha256_strings)

IDENTITY_KEYS = ("run_id", "mode", "git_commit", "git_dirty", "model_id", "model_sha256",
                 "dataset_sha256", "cache_generation", "preprocessing_sha256")


class ArtifactMismatchError(RuntimeError):
    """An artifact belongs to a different model / dataset / preprocessing / mode than this run."""


class RunNotInitializedError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- environment
def git_state(root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
                                              "--untracked-files=no"], text=True,
                                             stderr=subprocess.DEVNULL).strip())
        return commit, dirty
    except Exception:
        return None, None


def runtime_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "torch", "torchvision", "torchao", "onnx", "onnxruntime", "executorch",
                "qai-hub", "coremltools", "pillow"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def hardware_info() -> dict:
    info = {"machine": platform.machine(), "system": f"{platform.system()} {platform.release()}",
            "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    if platform.system() == "Darwin":
        for key, name in (("machdep.cpu.brand_string", "chip"), ("hw.perflevel0.physicalcpu", "p_cores"),
                          ("hw.perflevel1.physicalcpu", "e_cores"), ("hw.memsize", "mem_bytes")):
            try:
                info[name] = subprocess.check_output(["sysctl", "-n", key], text=True,
                                                     stderr=subprocess.DEVNULL).strip()
            except Exception:
                pass
        try:
            info["on_ac_power"] = "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True)
        except Exception:
            pass
    return info


@contextlib.contextmanager
def _locked(path: Path):
    """Advisory lock so two stages updating the same manifest cannot interleave."""
    lock = path.with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - Windows
            pass
        yield


# ----------------------------------------------------------------------------- run
@dataclass
class Run:
    dir: Path
    manifest: dict

    # -- paths
    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]

    @property
    def mode(self) -> str:
        return self.manifest["mode"]

    def path(self, *parts) -> Path:
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def art(self, name: str) -> str:
        return str(self.path("models", name))

    @property
    def identity(self) -> dict:
        return {k: self.manifest.get(k) for k in IDENTITY_KEYS}

    @property
    def identity_sha256(self) -> str:
        return sha256_json(self.identity)

    # -- manifest updates (append-only for identity)
    def update_manifest(self, fn: Callable[[dict], None]):
        mpath = self.dir / "manifest.json"
        with _locked(mpath):
            man = json.loads(mpath.read_text())
            before = {k: man.get(k) for k in IDENTITY_KEYS}
            fn(man)
            after = {k: man.get(k) for k in IDENTITY_KEYS}
            if before != after:
                raise ArtifactMismatchError("run identity is immutable; start a new run instead")
            atomic_write_json(mpath, man)
            self.manifest = man

    # -- identity verification
    def verify_identity(self, *, dataset_sha256: str | None = None, model_sha256: str | None = None,
                        preprocessing_sha256: str | None = None, mode: str | None = None):
        checks = {"dataset_sha256": dataset_sha256, "model_sha256": model_sha256,
                  "preprocessing_sha256": preprocessing_sha256, "mode": mode}
        bad = [f"{k}: run={self.manifest.get(k)} current={v}" for k, v in checks.items()
               if v is not None and self.manifest.get(k) != v]
        if bad:
            raise ArtifactMismatchError(f"run {self.run_id} was created for a different setup:\n  "
                                        + "\n  ".join(bad) + "\nStart a new run (`make run-init`).")

    # -- reference logits
    def save_reference(self, split: str, logits: np.ndarray, ids: list[str]):
        if logits.ndim != 2 or len(logits) != len(ids):
            raise ValueError(f"reference logits {logits.shape} do not match {len(ids)} ids")
        if not np.isfinite(logits).all():
            raise ValueError("reference logits contain NaN/Inf")
        lp = self.path("reference", f"fp32_{split}_logits.npy")
        ip = self.path("reference", f"fp32_{split}_ids.json")
        atomic_save_npy(lp, logits.astype(np.float32))
        atomic_write_json(ip, {"ids": ids})
        rec = {"logits_sha256": sha256_file(lp), "array_sha256": sha256_array(logits.astype(np.float32)),
               "ids_sha256": sha256_strings(ids), "n": len(ids), "shape": list(logits.shape),
               "model_sha256": self.manifest["model_sha256"], "dataset_sha256": self.manifest["dataset_sha256"],
               "mode": self.mode, "created_unix": time.time()}
        self.update_manifest(lambda m: m.setdefault("references", {}).__setitem__(split, rec))
        return rec

    def load_reference(self, split: str, ids: list[str] | None = None) -> np.ndarray:
        """Reference logits for `split`, aligned to `ids` (by ID, not by position)."""
        rec = self.manifest.get("references", {}).get(split)
        if rec is None:
            raise ArtifactMismatchError(f"run {self.run_id} has no {split!r} reference. Run stage2a_onnx.py.")
        lp = self.dir / "reference" / f"fp32_{split}_logits.npy"
        ip = self.dir / "reference" / f"fp32_{split}_ids.json"
        if not lp.exists() or not ip.exists():
            raise ArtifactMismatchError(f"{lp} or its id file is missing")
        if sha256_file(lp) != rec["logits_sha256"]:
            raise ArtifactMismatchError(f"{lp}: checksum does not match the run manifest (corrupt or replaced)")
        if rec.get("mode") != self.mode or rec.get("model_sha256") != self.manifest["model_sha256"] \
                or rec.get("dataset_sha256") != self.manifest["dataset_sha256"]:
            raise ArtifactMismatchError(f"{lp}: produced for a different model/dataset/mode")
        ref_ids = json.loads(ip.read_text())["ids"]
        if sha256_strings(ref_ids) != rec["ids_sha256"]:
            raise ArtifactMismatchError(f"{ip}: sample IDs do not match the manifest")
        logits = np.load(lp)
        if logits.shape[0] != len(ref_ids):
            raise ArtifactMismatchError(f"{lp}: {logits.shape[0]} rows for {len(ref_ids)} ids")
        if ids is None:
            return logits
        pos = {s: i for i, s in enumerate(ref_ids)}
        missing = [s for s in ids if s not in pos]
        if missing:
            raise ArtifactMismatchError(f"{len(missing)} requested samples have no reference logits, "
                                        f"e.g. {missing[:3]}")
        return logits[[pos[s] for s in ids]]

    # -- stage results
    def save_stage_result(self, stage: str, payload: dict, status: str = "complete",
                          failures: list | None = None) -> Path:
        if status not in ("complete", "incomplete", "failed"):
            raise ValueError(status)
        control = {"stage": stage, "status": status, "failures": failures or [],
                   "run_id": self.run_id, "identity": self.identity, "identity_sha256": self.identity_sha256,
                   "hardware": self.manifest.get("hardware"), "runtime_versions": runtime_versions(),
                   "finished_unix": time.time()}
        # A payload must never override the control fields (a re-saved document still carrying
        # "status": "complete" would otherwise mark an incomplete stage complete). Control keys in
        # the payload are dropped; a payload from another run or stage is a caller bug.
        if payload.get("run_id", self.run_id) != self.run_id or payload.get("stage", stage) != stage:
            raise ValueError("payload belongs to a different run or stage")
        doc = {**{k: v for k, v in payload.items() if k not in control}, **control}
        p = self.path("results", f"{stage}.json")
        atomic_write_json(p, doc)
        self.update_manifest(lambda m: m.setdefault("stages", {}).__setitem__(
            stage, {"status": status, "result_sha256": sha256_file(p), "finished_unix": doc["finished_unix"]}))
        print(f"[results] {status}: {p}")
        return p

    def load_stage_result(self, stage: str, require_complete=True) -> dict:
        p = self.dir / "results" / f"{stage}.json"
        rec = self.manifest.get("stages", {}).get(stage)
        if rec is None or not p.exists():
            raise ArtifactMismatchError(f"stage {stage} has no result in run {self.run_id}")
        if sha256_file(p) != rec["result_sha256"]:
            raise ArtifactMismatchError(f"{p}: checksum does not match the run manifest")
        doc = json.loads(p.read_text())
        if doc.get("identity_sha256") != self.identity_sha256:
            raise ArtifactMismatchError(f"{p}: produced under a different run identity")
        if require_complete and doc.get("status") != "complete":
            raise ArtifactMismatchError(f"{p}: stage status is {doc.get('status')!r}")
        return doc


# ----------------------------------------------------------------------------- creation / lookup
def runs_root(repo_root: Path, mode: str) -> Path:
    if mode not in ("smoke", "production", "test"):
        raise ValueError(mode)
    return repo_root / "runs" / mode


def init_run(repo_root: Path, mode: str, *, dataset_manifest: dict, model_id: str, model_sha256: str,
             config: dict | None = None, run_id: str | None = None, set_current=True) -> Run:
    if dataset_manifest.get("mode") != mode:
        raise ArtifactMismatchError(f"dataset cache mode {dataset_manifest.get('mode')!r} != run mode {mode!r}")
    commit, dirty = git_state(repo_root)
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    d = runs_root(repo_root, mode) / run_id
    if d.exists():
        raise FileExistsError(d)
    d.mkdir(parents=True)
    man = {"run_id": run_id, "mode": mode, "created_unix": time.time(), "git_commit": commit, "git_dirty": dirty,
           "model_id": model_id, "model_sha256": model_sha256,
           "dataset_sha256": dataset_manifest["dataset_sha256"],
           "cache_generation": dataset_manifest["generation"],
           "preprocessing_sha256": dataset_manifest["preprocessing_sha256"],
           "dataset_splits": {k: {"n": v["n"], "ids_sha256": v["ids_sha256"]}
                              for k, v in dataset_manifest["splits"].items()},
           "test_independence": dataset_manifest.get("test_independence"),
           "hardware": hardware_info(), "runtime_versions": runtime_versions(),
           "benchmark_config": config or {}, "references": {}, "stages": {}}
    atomic_write_json(d / "manifest.json", man)
    if set_current:
        atomic_write_text(runs_root(repo_root, mode) / "CURRENT", run_id + "\n")
    return Run(d, man)


def open_run(repo_root: Path, mode: str, run_id: str | None = None) -> Run:
    root = runs_root(repo_root, mode)
    run_id = run_id or os.environ.get("CB_RUN_ID")
    if not run_id:
        ptr = root / "CURRENT"
        if not ptr.exists():
            raise RunNotInitializedError(f"no current {mode} run. Run `make run-init` "
                                         f"({'CB_SMOKE=1 ' if mode == 'smoke' else ''}python -m orchestration.cli init).")
        run_id = ptr.read_text().strip()
    d = root / run_id
    mpath = d / "manifest.json"
    if not mpath.exists():
        raise RunNotInitializedError(f"{d} has no manifest.json")
    man = json.loads(mpath.read_text())
    if man.get("mode") != mode:
        raise ArtifactMismatchError(f"run {run_id} is a {man.get('mode')} run, not {mode}")
    return Run(d, man)
