"""Versioned, integrity-checked dataset cache.

What V2 did: one RNG drew both the calibration sample and the eval shuffle, so
changing --n-calib silently changed which images were in "the first 200 eval
images". Images and labels were two loose .npy files with no link between them,
and `load_split(limit=512)` on a 256-image cache returned 256 without complaint.

What this module guarantees instead:

* Every sample has a stable ID (its path relative to the dataset root) and a
  content hash of the source file. IDs travel with logits so comparisons are by
  ID, not by position.
* Calibration sampling and evaluation ordering use independent RNG streams
  (numpy SeedSequence children), and dev/test membership is decided by hashing
  the sample ID. Changing n_calib cannot change any eval split.
* Splits: calib (from train), dev (half of val, used for every selection
  decision), test (other half of val, locked; reading it is logged).
  Caveat recorded in the manifest: V2 already looked at all of val, so "test" is
  not truly independent of the V2 decisions.
* A cache generation is built in a temp directory, hashed, and published by
  atomically swapping a CURRENT pointer. An interrupted build leaves the previous
  generation in place and usable.
* Loading verifies the generation manifest (file sizes + sha256, label/image/ID
  counts) before handing out a single array.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orchestration.atomic import (atomic_save_npy, atomic_write_json, atomic_write_text,
                                  sha256_bytes, sha256_file, sha256_json, sha256_strings)

SEED = 42
CACHE_FORMAT = 3
SPLITS = ("calib", "dev", "test", "qat_train", "holdout")
# test: half of Imagenette val (V2 tuned on it, so not independent).
# holdout: ImageNetV2 images for the same 10 classes, collected after ImageNet; never seen by the
# pretrained weights or by any tuning decision here. Both are locked behind CB_FINAL_EVAL=1.
LOCKED_SPLITS = ("test", "holdout")
# "eval" = all of val (dev + test), kept so full-val numbers stay comparable with V2.
# It contains the locked test split, so it is locked too.
ALIASES = {"eval": ("dev", "test")}

IMAGENETTE_TO_IMAGENET = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}
IMG_EXT = {".jpg", ".jpeg", ".png"}


class DataIntegrityError(RuntimeError):
    """The cache on disk is not what its manifest says it is."""


class LockedSplitError(PermissionError):
    """Tried to read the locked test split without CB_FINAL_EVAL=1."""


# ----------------------------------------------------------------------------- preprocessing
PREPROCESS_SPEC = {
    "version": "v3-torchvision-exact",
    "resize": {"short_side": 256, "long_side_rule": "int(256 * long / short)", "interp": "PIL.BILINEAR"},
    "center_crop": {"size": 224, "offset_rule": "int(round((dim - 224) / 2.0))"},
    "to_float": "x / 255",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "layout": "NCHW",
    "dtype_cached": "uint8",
}
MEAN = np.array(PREPROCESS_SPEC["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array(PREPROCESS_SPEC["std"], dtype=np.float32).reshape(1, 3, 1, 1)


def preprocess_pil(img) -> np.ndarray:
    """torchvision's ImageNet eval transform (Resize(256) + CenterCrop(224)), minus normalization.

    Matches torchvision.transforms.functional exactly:
      * resize: the short side becomes 256, the long side int(256 * long / short) (truncation)
      * center crop offset: int(round((dim - 224) / 2.0)) (Python round = half-to-even)
    V2 used round() for the long side and floor division for the crop offset, which
    differs from torchvision by one pixel on many Imagenette aspect ratios. That is
    why the spec version changed; tests/unit/test_preprocessing.py checks equality
    against torchvision when it is installed.
    """
    from PIL import Image

    img = img.convert("RGB")
    w, h = img.size
    if w <= h:
        nw, nh = 256, int(256 * h / w)
    else:
        nw, nh = int(256 * w / h), 256
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.BILINEAR)
    w, h = img.size
    top = int(round((h - 224) / 2.0))
    left = int(round((w - 224) / 2.0))
    if w < 224 or h < 224:
        raise ValueError(f"image smaller than crop after resize: {w}x{h}")
    img = img.crop((left, top, left + 224, top + 224))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()


def normalize(x_u8: np.ndarray) -> np.ndarray:
    if x_u8.dtype != np.uint8:
        raise TypeError(f"normalize expects uint8 NCHW, got {x_u8.dtype}")
    if x_u8.ndim != 4 or x_u8.shape[1:] != (3, 224, 224):
        raise ValueError(f"normalize expects (N,3,224,224), got {x_u8.shape}")
    return ((x_u8.astype(np.float32) / 255.0) - MEAN) / STD


def preprocessing_sha256() -> str:
    import inspect
    try:
        import PIL
        pil_version = PIL.__version__
    except Exception:  # pragma: no cover
        pil_version = None
    return sha256_json({"spec": PREPROCESS_SPEC, "pillow": pil_version,
                        "src": inspect.getsource(preprocess_pil) + inspect.getsource(normalize)})


# ----------------------------------------------------------------------------- validation helpers
def validate_count(name: str, value, *, allow_none=True, minimum=1) -> int | None:
    """CLI-facing integer validation. 0 and negatives are rejected, not silently ignored."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} is required")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


# ----------------------------------------------------------------------------- source listing
def list_images(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("._"))


def find_split_dir(root: Path, split: str) -> Path:
    wnid = next(iter(IMAGENETTE_TO_IMAGENET))
    for cand in [root / split, *sorted(root.rglob(split))]:
        if (cand / wnid).is_dir():
            return cand
    raise DataIntegrityError(f"no '{split}/{wnid}/' folder under {root}")


def _rng(stream: str) -> np.random.Generator:
    """Independent, named RNG streams. Adding a stream never shifts another."""
    key = int(sha256_bytes(stream.encode())[:15], 16)
    return np.random.default_rng(np.random.SeedSequence([SEED, key]))


def _id_bucket(sample_id: str) -> float:
    """Deterministic uniform [0,1) from the sample ID alone."""
    return int(sha256_bytes(sample_id.encode())[:12], 16) / float(16**12)


def list_holdout(holdout_root: Path):
    """ImageNetV2 layout after data_prep extraction: <holdout_root>/<variant>/<imagenet_index>/<file>.
    Only the 10 Imagenette classes are kept. Returns [(path, label, sample_id)]."""
    want = set(IMAGENETTE_TO_IMAGENET.values())
    out = []
    variants = sorted(d for d in holdout_root.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not variants:
        raise DataIntegrityError(f"{holdout_root}: no ImageNetV2 variant folders")
    for v in variants:
        for idx in sorted(want):
            d = v / str(idx)
            files = list_images(d) if d.is_dir() else []
            if not files:
                raise DataIntegrityError(f"{d}: no images for ImageNet class {idx}")
            out += [(f, idx, f"v2/{v.name}/{idx}/{f.name}") for f in files]
    return out


def plan_splits(root: Path, n_calib: int, dev_fraction: float = 0.5, n_qat_per_class: int = 0,
                holdout_root: Path | None = None):
    """Decide membership and order of every split. Pure function of (files on disk, arguments).
    Each split has its own RNG stream, so adding qat_train or holdout never changes calib/dev/test."""
    validate_count("n_calib", n_calib, allow_none=False)
    if n_qat_per_class:
        validate_count("n_qat_per_class", n_qat_per_class)
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be in (0, 1)")
    train_dir, val_dir = find_split_dir(root, "train"), find_split_dir(root, "val")
    rng_calib = _rng("calibration-sample")
    n_cls = len(IMAGENETTE_TO_IMAGENET)
    per_class = [n_calib // n_cls + (1 if i < n_calib % n_cls else 0) for i in range(n_cls)]

    calib = []
    for (wnid, idx), k in zip(sorted(IMAGENETTE_TO_IMAGENET.items()), per_class):
        files = list_images(train_dir / wnid)
        if len(files) < k:
            raise DataIntegrityError(f"{train_dir / wnid}: {len(files)} images, need {k}")
        pick = rng_calib.choice(len(files), size=k, replace=False) if k else []
        calib += [(files[i], idx) for i in sorted(pick)]
    calib = [calib[i] for i in _rng("calibration-order").permutation(len(calib))]

    dev, test = [], []
    for wnid, idx in sorted(IMAGENETTE_TO_IMAGENET.items()):
        files = list_images(val_dir / wnid)
        if not files:
            raise DataIntegrityError(f"{val_dir / wnid} has no images")
        for f in files:
            sid = f"val/{wnid}/{f.name}"
            (dev if _id_bucket(sid) < dev_fraction else test).append((f, idx))
    dev = [dev[i] for i in _rng("dev-order").permutation(len(dev))]
    test = [test[i] for i in _rng("test-order").permutation(len(test))]

    def ids(items, split_root, prefix):
        return [f"{prefix}/{p.parent.name}/{p.name}" for p, _ in items]

    plan = {
        "calib": (calib, ids(calib, train_dir, "train")),
        "dev": (dev, ids(dev, val_dir, "val")),
        "test": (test, ids(test, val_dir, "val")),
    }
    if n_qat_per_class:
        # QAT fine-tuning images: Imagenette train minus the calibration images.
        used = {p for p, _ in calib}
        rng_q = _rng("qat-train-sample")
        qat = []
        for wnid, idx in sorted(IMAGENETTE_TO_IMAGENET.items()):
            files = [f for f in list_images(train_dir / wnid) if f not in used]
            if len(files) < n_qat_per_class:
                raise DataIntegrityError(f"{train_dir / wnid}: {len(files)} unused images, need {n_qat_per_class}")
            pick = rng_q.choice(len(files), size=n_qat_per_class, replace=False)
            qat += [(files[i], idx) for i in sorted(pick)]
        qat = [qat[i] for i in _rng("qat-train-order").permutation(len(qat))]
        plan["qat_train"] = (qat, ids(qat, train_dir, "train"))
    if holdout_root is not None:
        h = list_holdout(holdout_root)
        h = [h[i] for i in _rng("holdout-order").permutation(len(h))]
        plan["holdout"] = ([(p, y) for p, y, _ in h], [sid for _, _, sid in h])
    return plan


# ----------------------------------------------------------------------------- cache
@dataclass
class CacheLocation:
    base: Path          # data/cache/<mode>

    @property
    def pointer(self) -> Path:
        return self.base / "CURRENT"

    def current_generation(self) -> Path | None:
        if not self.pointer.exists():
            return None
        gen = self.base / self.pointer.read_text().strip()
        return gen if gen.is_dir() else None


def _publish_generation(loc: CacheLocation, build_fn, meta: dict) -> Path:
    loc.base.mkdir(parents=True, exist_ok=True)
    gen_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    tmp = loc.base / f".building-{gen_id}"
    tmp.mkdir()
    try:
        split_meta = build_fn(tmp)
        files = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                 for p in sorted(tmp.iterdir()) if p.is_file()}
        manifest = {"format": CACHE_FORMAT, "generation": gen_id, "created_unix": time.time(),
                    **meta, "splits": split_meta, "files": files}
        manifest["dataset_sha256"] = sha256_json({k: v for k, v in manifest.items()
                                                  if k not in ("created_unix", "generation")})
        atomic_write_json(tmp / "manifest.json", manifest)
        final = loc.base / gen_id
        os.replace(tmp, final)
        atomic_write_text(loc.pointer, gen_id + "\n")   # the publication point
        return final
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _write_split(d: Path, split: str, xs: np.ndarray, ys: np.ndarray, ids: list[str], file_hashes: list[str]):
    if not (len(xs) == len(ys) == len(ids) == len(file_hashes)):
        raise DataIntegrityError(f"{split}: length mismatch")
    atomic_save_npy(d / f"{split}_x.npy", xs)
    atomic_save_npy(d / f"{split}_y.npy", ys.astype(np.int64))
    atomic_write_json(d / f"{split}_ids.json", {"ids": ids, "source_sha256": file_hashes})
    return {"n": int(len(ids)), "ids_sha256": sha256_strings(ids),
            "class_counts": {int(k): int(v) for k, v in zip(*np.unique(ys, return_counts=True))}}


def check_leakage(split_meta_ids: dict[str, tuple[list[str], list[str]]]):
    """No sample ID and no source-file content may appear in two splits."""
    problems = []
    names = list(split_meta_ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ia, ha = split_meta_ids[a]
            ib, hb = split_meta_ids[b]
            if set(ia) & set(ib):
                problems.append(f"{a}/{b}: {len(set(ia) & set(ib))} shared sample IDs")
            if set(ha) & set(hb):
                problems.append(f"{a}/{b}: {len(set(ha) & set(hb))} identical source files")
    if problems:
        raise DataIntegrityError("train/eval leakage: " + "; ".join(problems))


def build_cache(root: Path, loc: CacheLocation, n_calib: int, archive_sha256: str | None = None,
                progress=print, n_qat_per_class: int = 0, holdout_root: Path | None = None,
                holdout_archives: dict | None = None) -> Path:
    from PIL import Image

    plan = plan_splits(root, n_calib, n_qat_per_class=n_qat_per_class, holdout_root=holdout_root)

    def build(tmp: Path):
        out, idhash = {}, {}
        for split, (items, ids) in plan.items():
            xs = np.empty((len(items), 3, 224, 224), dtype=np.uint8)
            hashes = []
            for i, (path, _) in enumerate(items):
                hashes.append(sha256_file(path))
                with Image.open(path) as im:
                    xs[i] = preprocess_pil(im)
            if split == "holdout":
                # the three ImageNetV2 variants share a candidate pool: drop exact duplicates by content
                keep, seen = [], set()
                for i, h in enumerate(hashes):
                    if h not in seen:
                        seen.add(h)
                        keep.append(i)
                if len(keep) < len(hashes):
                    progress(f"[data] holdout: dropped {len(hashes) - len(keep)} duplicate images across variants")
                xs, hashes = xs[keep], [hashes[i] for i in keep]
                items, ids = [items[i] for i in keep], [ids[i] for i in keep]
            ys = np.array([y for _, y in items], dtype=np.int64)
            idhash[split] = (ids, hashes)
            out[split] = _write_split(tmp, split, xs, ys, ids, hashes)
            progress(f"[data] {split}: {len(ids)} images")
        check_leakage(idhash)
        return out

    meta = {"mode": "production", "source_root": str(root), "archive_sha256": archive_sha256,
            "n_calib_requested": int(n_calib), "preprocessing_sha256": preprocessing_sha256(),
            "preprocessing": PREPROCESS_SPEC, "seed": SEED,
            "test_independence": "previously_inspected: V2 selected configurations on all of val",
            "n_qat_per_class": int(n_qat_per_class),
            "holdout": ({"source": "ImageNetV2 (Recht et al. 2019), 10 Imagenette classes", "archives": holdout_archives,
                         "independence": "collected after ImageNet; unseen by the pretrained weights and by every "
                                         "selection decision in this repo"} if holdout_root else None)}
    return _publish_generation(loc, build, meta)


def build_smoke_cache(loc: CacheLocation, sizes=None) -> Path:
    sizes = sizes or {"calib": 32, "dev": 48, "test": 16, "qat_train": 32, "holdout": 16}
    labels = np.array(list(IMAGENETTE_TO_IMAGENET.values()))

    def build(tmp: Path):
        out, idhash = {}, {}
        for split, n in sizes.items():
            rng = _rng(f"smoke-{split}")
            xs = rng.integers(0, 256, size=(n, 3, 224, 224), dtype=np.uint8)
            ys = rng.choice(labels, size=n)
            ids = [f"smoke/{split}/{i:05d}" for i in range(n)]
            hashes = [sha256_bytes(x.tobytes()) for x in xs]
            idhash[split] = (ids, hashes)
            out[split] = _write_split(tmp, split, xs, ys, ids, hashes)
        check_leakage(idhash)
        return out

    meta = {"mode": "smoke", "source_root": None, "archive_sha256": None,
            "n_calib_requested": sizes["calib"], "preprocessing_sha256": preprocessing_sha256(),
            "preprocessing": PREPROCESS_SPEC, "seed": SEED, "test_independence": "synthetic"}
    return _publish_generation(loc, build, meta)


# ----------------------------------------------------------------------------- loading
_VERIFIED: dict[str, dict] = {}


def verify_generation(gen: Path, full: bool = True) -> dict:
    key = f"{gen}:{full}"
    if key in _VERIFIED:
        return _VERIFIED[key]
    mpath = gen / "manifest.json"
    if not mpath.exists():
        raise DataIntegrityError(f"{gen}: manifest.json missing (incomplete cache generation)")
    try:
        man = json.loads(mpath.read_text())
    except json.JSONDecodeError as e:
        raise DataIntegrityError(f"{mpath}: unreadable ({e})") from e
    if man.get("format") != CACHE_FORMAT:
        raise DataIntegrityError(f"{gen}: cache format {man.get('format')} != {CACHE_FORMAT}; rebuild with data_prep.py")
    for name, info in man["files"].items():
        p = gen / name
        if not p.exists():
            raise DataIntegrityError(f"{p} missing")
        if p.stat().st_size != info["bytes"]:
            raise DataIntegrityError(f"{p}: size {p.stat().st_size} != manifest {info['bytes']}")
        if full and sha256_file(p) != info["sha256"]:
            raise DataIntegrityError(f"{p}: sha256 does not match the cache manifest (modified or corrupt)")
    _VERIFIED[key] = man
    return man


@dataclass
class Split:
    name: str
    x: np.ndarray            # uint8 NCHW (memory-mapped)
    y: np.ndarray            # int64
    ids: list[str]
    n_available: int
    n_requested: int | None
    dataset_sha256: str

    def __len__(self):
        return len(self.ids)


def test_access_allowed() -> bool:
    return os.environ.get("CB_FINAL_EVAL") == "1"


def load_split(loc: CacheLocation, split: str, limit: int | None = None, full_verify=True,
               access_log: Path | None = None, accessor: str = "") -> Split:
    limit = validate_count("limit", limit)
    parts = ALIASES.get(split, (split,))
    for p in parts:
        if p not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS + tuple(ALIASES)}")
        if p in LOCKED_SPLITS and not test_access_allowed():
            raise LockedSplitError(f"split {split!r} is locked (final evaluation only). Set CB_FINAL_EVAL=1 "
                                   "only for the final evaluation of an already-selected configuration.")
    gen = loc.current_generation()
    if gen is None:
        raise DataIntegrityError(f"no published cache under {loc.base}. Run `python data_prep.py` "
                                 "(or `make smoke`) first.")
    man = verify_generation(gen, full=full_verify)
    missing = [p for p in parts if p not in man["splits"]]
    if missing:
        hint = {"qat_train": "--n-qat-per-class N", "holdout": "--holdout imagenetv2"}
        raise DataIntegrityError(f"this cache generation has no {missing} split; rebuild with data_prep.py "
                                 + " ".join(hint.get(m, "") for m in missing))
    xs, ys, idl = [], [], []
    for p in parts:
        x = np.load(gen / f"{p}_x.npy", mmap_mode="r")
        y = np.load(gen / f"{p}_y.npy")
        meta = json.loads((gen / f"{p}_ids.json").read_text())
        ids = meta["ids"]
        if not (len(x) == len(y) == len(ids) == man["splits"][p]["n"]):
            raise DataIntegrityError(f"{gen}/{p}: images/labels/ids counts disagree with manifest")
        if sha256_strings(ids) != man["splits"][p]["ids_sha256"]:
            raise DataIntegrityError(f"{gen}/{p}: sample ID list does not match the manifest")
        xs.append(x)
        ys.append(y)
        idl += ids
    x = xs[0] if len(xs) == 1 else np.concatenate([np.asarray(a) for a in xs])
    y = np.concatenate(ys)
    n_avail = len(idl)
    if limit is not None:
        if limit > n_avail:
            raise DataIntegrityError(f"requested {limit} {split} samples but the cache has {n_avail}. "
                                     f"Rebuild the cache (e.g. data_prep.py --n-calib {limit}) or lower the limit.")
        x, y, idl = x[:limit], y[:limit], idl[:limit]
    if access_log is not None and any(p in LOCKED_SPLITS for p in parts):
        access_log.parent.mkdir(parents=True, exist_ok=True)
        with open(access_log, "a") as f:
            f.write(json.dumps({"t": time.time(), "split": split, "n": len(idl), "accessor": accessor}) + "\n")
    return Split(split, x, y, idl, n_avail, limit, man["dataset_sha256"])
