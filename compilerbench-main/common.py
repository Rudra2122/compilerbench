"""Shared pieces for the MobileNetV2 pipeline (V2 stages, V3 infrastructure underneath).

The public helpers keep their V2 names (get_model, load_split, iter_batches,
evaluate, bench, save_result, art) so the stage scripts read the same, but each
now goes through the V3 machinery:

  data      orchestration/dataset.py  versioned cache, sample IDs, dev/test split, locked test
  runs      orchestration/runs.py     every artifact lives in runs/<mode>/<run_id>/ with a manifest
  timing    benchmarks/harness.py     raw ordered samples, sessions, p99 only when estimable
  contracts validation/contracts.py   failed correctness = failed status, not a printed number

Mode: CB_SMOKE=1 -> runs/smoke + data/cache/smoke (random weights, random images).
Smoke and production never share a directory, a cache, or a run.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np

from benchmarks.harness import BenchConfig, measure
from orchestration import dataset as ds
from orchestration import runs as rr
from orchestration.atomic import sha256_bytes

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"

SMOKE = os.environ.get("CB_SMOKE") == "1"
MODE = "smoke" if SMOKE else "production"
SEED = ds.SEED
INPUT_SHAPE = (1, 3, 224, 224)
INPUT_NAME = "image"
OUTPUT_NAME = "logits"
MODEL_ID = "torchvision.mobilenet_v2" + (":random_seed42" if SMOKE else ":IMAGENET1K_V1")
IMAGENETTE_TO_IMAGENET = ds.IMAGENETTE_TO_IMAGENET
N_CALIB_DEFAULT = 256
DEFAULT_EVAL_SPLIT = "dev"
CACHE = ds.CacheLocation(DATA_DIR / "cache" / MODE)
normalize = ds.normalize
MEAN, STD = ds.MEAN, ds.STD


# --------------------------------------------------------------------------- model
def get_model():
    import torch
    import torchvision
    torch.manual_seed(SEED)
    if SMOKE:
        model = torchvision.models.mobilenet_v2(weights=None)
    else:
        model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    return model.eval()


def model_sha256(model) -> str:
    """Hash of every parameter and buffer (name, dtype, shape, bytes) in sorted order."""
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        a = v.detach().cpu().contiguous().numpy()
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- run
@functools.lru_cache(maxsize=1)
def run() -> rr.Run:
    """The current run, verified against the dataset cache and preprocessing on disk.
    The model hash is verified by `verify_model` (needs torch)."""
    r = rr.open_run(ROOT, MODE)
    gen = CACHE.current_generation()
    if gen is None:
        raise ds.DataIntegrityError(f"no dataset cache for mode {MODE}")
    man = ds.verify_generation(gen, full=True)
    r.verify_identity(dataset_sha256=man["dataset_sha256"], preprocessing_sha256=ds.preprocessing_sha256(),
                      mode=MODE)
    return r


def verify_model(model) -> str:
    sha = model_sha256(model)
    run().verify_identity(model_sha256=sha)
    return sha


def art(name: str) -> str:
    return run().art(name)


# --------------------------------------------------------------------------- data
def load_split(split: str = DEFAULT_EVAL_SPLIT, limit: int | None = None) -> ds.Split:
    if SMOKE and CACHE.current_generation() is None:
        ds.build_smoke_cache(CACHE)
    log = None
    try:
        log = run().dir / "test_access.log"
    except rr.RunNotInitializedError:
        pass
    import inspect
    caller = Path(inspect.stack()[1].filename).name
    return ds.load_split(CACHE, split, limit, access_log=log, accessor=caller)


def cache_splits() -> list[str]:
    gen = CACHE.current_generation()
    return list(ds.verify_generation(gen)["splits"]) if gen else []


def result_name(stage: str, split: str) -> str:
    """Dev-split results keep the stage name; final evaluations on test/holdout get their own record."""
    return stage if split == "dev" else f"{stage}@{split}"


def iter_batches(split: str = DEFAULT_EVAL_SPLIT, batch_size: int = 1, limit: int | None = None, with_ids=False):
    ds.validate_count("batch_size", batch_size, allow_none=False)
    s = load_split(split, limit)
    for i in range(0, len(s), batch_size):
        xb = normalize(np.asarray(s.x[i:i + batch_size]))
        if with_ids:
            yield xb, s.y[i:i + batch_size], s.ids[i:i + batch_size]
        else:
            yield xb, s.y[i:i + batch_size]


def example_input(split: str = "calib") -> np.ndarray:
    """One real image for export/tracing. Taken from calib so it never touches eval data."""
    s = load_split(split, 1)
    return normalize(np.asarray(s.x[:1]))


def bench_inputs(n: int = 32, split: str = "calib") -> list[np.ndarray]:
    s = load_split(split, min(n, load_split(split).n_available))
    return [normalize(np.asarray(s.x[i:i + 1])) for i in range(len(s))]


# --------------------------------------------------------------------------- evaluation
def evaluate(run_fn, split=DEFAULT_EVAL_SPLIT, limit=None, batch_size=1, reference=True):
    """Top-1/top-5 + paired comparison against the fp32 reference, matched by sample ID.

    Returns (metrics, logits, ids). Output contracts (shape, dtype, finiteness)
    are checked on every batch; a violation raises instead of producing a number.
    """
    from validation import accuracy_stats as acc
    from validation.contracts import ContractResult, ContractViolation, check_tensor

    logits_all, labels, ids = [], [], []
    for xb, yb, ib in iter_batches(split, batch_size, limit, with_ids=True):
        out = np.asarray(run_fn(xb))
        c = check_tensor(ContractResult("output", "batch"), out, "logits", shape=(len(xb), 1000))
        if not c.passed:
            raise ContractViolation(c)
        logits_all.append(out.astype(np.float32, copy=False))
        labels.append(yb)
        ids += list(ib)
    logits, labels = np.concatenate(logits_all), np.concatenate(labels)
    res = acc.summarize(logits, labels)
    res["split"] = split
    res["sample_ids_sha256"] = sha256_bytes("\0".join(ids).encode())
    if reference:
        ref = reference_logits(split, ids)
        from validation.contracts import load_policy
        margin = load_policy()["contracts"]["int8_quantization"]["non_inferiority_margin_pp"]
        res["vs_fp32"] = acc.paired_compare(ref, logits, labels, non_inferiority_margin_pp=margin)
        d = np.abs(logits.astype(np.float64) - ref)
        res["top1_agreement_vs_fp32"] = res["vs_fp32"]["prediction_agreement_pct"]
        res["logit_max_abs_diff"] = float(d.max())
        res["logit_mean_abs_diff"] = float(d.mean())
    return res, logits, ids


def reference_logits(split: str, ids: list[str]) -> np.ndarray:
    """fp32 reference rows for `ids`. 'eval' (= dev + test) is assembled from both references."""
    r = run()
    parts = ds.ALIASES.get(split, (split,))
    if len(parts) == 1:
        return r.load_reference(parts[0], ids)
    want = set(ids)
    rows = {}
    for p in parts:
        import json
        pids = json.loads((r.dir / "reference" / f"fp32_{p}_ids.json").read_text())["ids"]
        sub = [i for i in pids if i in want]
        if sub:
            for i, row in zip(sub, r.load_reference(p, sub)):
                rows[i] = row
    missing = [i for i in ids if i not in rows]
    if missing:
        raise rr.ArtifactMismatchError(f"{len(missing)} samples have no reference logits")
    return np.stack([rows[i] for i in ids])


# --------------------------------------------------------------------------- timing
def bench(fn, x, warmup=None, iters=300, sessions=3, inputs=None, keep_raw=True):
    """Latency of fn(x). `inputs` (a list) switches to cycling real images instead of one repeated input."""
    cfg = BenchConfig(iters=iters, sessions=sessions, input_mode="pool" if inputs else "repeated")
    if warmup is not None:
        cfg.warmup_min = min(warmup, cfg.warmup_max)
    return measure(fn, inputs or [x], cfg, keep_raw=keep_raw)


# --------------------------------------------------------------------------- results
def save_result(name: str, payload: dict, status: str = "complete", failures=None):
    return run().save_stage_result(name, payload, status=status, failures=failures)


def env_info():
    return {**rr.hardware_info(), **rr.runtime_versions(), "smoke": SMOKE}
