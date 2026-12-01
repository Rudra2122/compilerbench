"""Download Imagenette + MobileNetV2 weights, then publish a verified calib/dev/test cache.

    python data_prep.py                       # 256 calibration images
    python data_prep.py --n-calib 512
    python data_prep.py --force               # re-download and re-extract
    python data_prep.py --expected-sha256 <h> # pin the archive hash explicitly

Integrity, in order:
  download  timeout + bounded retries with backoff, .part file, Content-Length check,
            then sha256 against configs/dataset_lock.json. If the lock has no hash yet
            (first ever download), the hash is recorded and you are told to commit the
            lock file; every later download must match it (trust on first use).
  extract   every tar member is checked before anything is written: no absolute paths,
            no '..', no links, no devices; size cap. Extraction goes to a temp dir and
            is renamed into place only when complete.
  cache     orchestration/dataset.py builds a new cache generation in a temp dir and
            switches the CURRENT pointer only after it is complete and hashed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import common
from orchestration import dataset as ds
from orchestration.atomic import atomic_write_json, atomic_write_text, sha256_file

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
ARCHIVE = "imagenette2-320.tgz"
LOCK = common.ROOT / "configs" / "dataset_lock.json"
MARKER = ".extracted_ok"
MAX_UNPACKED_BYTES = 4 * 1024**3


class DownloadError(RuntimeError):
    pass


class UnsafeArchiveError(RuntimeError):
    pass


def read_lock() -> dict:
    return json.loads(LOCK.read_text()) if LOCK.exists() else {}


def download(url: str, dest: Path, *, timeout=60, retries=4, backoff=2.0, opener=urllib.request.urlopen) -> int:
    part = dest.with_name(dest.name + ".part")
    last = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[data] downloading {url} (attempt {attempt}/{retries})")
            with opener(url, timeout=timeout) as r, open(part, "wb") as f:
                expected = int(r.headers.get("Content-Length", 0) or 0)
                shutil.copyfileobj(r, f, length=1 << 20)
            got = part.stat().st_size
            if expected and got != expected:
                raise DownloadError(f"truncated: {got} of {expected} bytes")
            part.replace(dest)
            return got
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, DownloadError) as e:
            last = e
            part.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(backoff ** attempt)
    raise DownloadError(f"download failed after {retries} attempts: {last}")


def verify_archive(path: Path, expected: str | None) -> str:
    got = sha256_file(path)
    if expected and got != expected:
        path.unlink(missing_ok=True)
        raise DownloadError(f"{path.name}: sha256 {got} != expected {expected}. Deleted it.")
    return got


def check_members(members, max_bytes=MAX_UNPACKED_BYTES):
    total = 0
    for m in members:
        name = m.name
        p = Path(name)
        if p.is_absolute() or name.startswith(("/", "\\")) or ".." in p.parts:
            raise UnsafeArchiveError(f"unsafe path in archive: {name!r}")
        if m.issym() or m.islnk():
            raise UnsafeArchiveError(f"link in archive: {name!r}")
        if not (m.isfile() or m.isdir()):
            raise UnsafeArchiveError(f"special file in archive: {name!r}")
        total += m.size
        if total > max_bytes:
            raise UnsafeArchiveError(f"archive expands past {max_bytes} bytes")


def safe_extract(tgz: Path, root: Path) -> Path:
    tmp = root / f".extract-{int(time.time())}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with tarfile.open(tgz) as t:
            members = t.getmembers()           # reads the whole index: fails fast on corruption
            check_members(members)
            kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            t.extractall(tmp, members=members, **kw)
    except (tarfile.TarError, EOFError, OSError) as e:
        shutil.rmtree(tmp, ignore_errors=True)
        tgz.unlink(missing_ok=True)
        raise DownloadError(f"archive is corrupt ({e}); deleted it. Rerun to re-download.") from e
    except UnsafeArchiveError:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tops = {Path(m.name).parts[0] for m in members if Path(m.name).parts}
    if len(tops) != 1:
        shutil.rmtree(tmp, ignore_errors=True)
        raise UnsafeArchiveError(f"expected one top-level folder, got {sorted(tops)[:5]}")
    top = tops.pop()
    final = root / top
    shutil.rmtree(final, ignore_errors=True)
    (tmp / top).replace(final)
    shutil.rmtree(tmp, ignore_errors=True)
    atomic_write_text(final / MARKER, "ok")
    return final


IMAGENETV2_URL = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-{}.tar.gz"
IMAGENETV2_VARIANTS = ("matched-frequency", "threshold0.7", "top-images")


class _HashingReader:
    """File-like wrapper that sha256-hashes everything read through it (for streamed archives)."""

    def __init__(self, raw):
        import hashlib
        self.raw, self.h, self.n = raw, hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.h.update(b)
        self.n += len(b)
        return b


def extract_imagenetv2_variant(variant: str, dest: Path, *, expected_sha256=None, timeout=60, retries=4,
                               opener=urllib.request.urlopen, url=None) -> dict:
    """Stream one ImageNetV2 archive and keep only the 10 Imagenette classes.

    The ~1.25 GB archive is never stored. Members are matched by their parent folder being one of our
    ImageNet class indices; names are sanitized (basename only) and written under dest/<variant>/<idx>/.
    The archive sha256 is computed over the full stream and checked (or recorded, trust on first use).
    Output goes to a temp folder that is renamed into place only after the hash and counts check out.
    """
    want = {str(i) for i in ds.IMAGENETTE_TO_IMAGENET.values()}
    url = url or IMAGENETV2_URL.format(variant)
    final = dest / variant
    last = None
    for attempt in range(1, retries + 1):
        tmp = dest / f".{variant}.part"
        shutil.rmtree(tmp, ignore_errors=True)
        counts = {k: 0 for k in want}
        try:
            print(f"[holdout] streaming {url} (attempt {attempt}/{retries})")
            with opener(url, timeout=timeout) as r:
                hr = _HashingReader(r)
                with tarfile.open(fileobj=hr, mode="r|gz") as t:
                    for m in t:
                        parts = Path(m.name).parts
                        if not m.isfile() or len(parts) < 2 or parts[-2] not in want:
                            continue
                        if Path(parts[-1]).suffix.lower() not in ds.IMG_EXT or ".." in parts or m.name.startswith("/"):
                            continue
                        out = tmp / parts[-2] / Path(parts[-1]).name
                        out.parent.mkdir(parents=True, exist_ok=True)
                        f = t.extractfile(m)
                        out.write_bytes(f.read())
                        counts[parts[-2]] += 1
                while hr.read(1 << 20):          # hash the remainder of the stream
                    pass
            sha = hr.h.hexdigest()
            if expected_sha256 and sha != expected_sha256:
                raise DownloadError(f"imagenetv2-{variant}: sha256 {sha} != expected {expected_sha256}")
            empty = [k for k, v in counts.items() if v == 0]
            if empty:
                raise DownloadError(f"imagenetv2-{variant}: no images for classes {empty}; archive layout changed?")
            shutil.rmtree(final, ignore_errors=True)
            tmp.replace(final)
            return {"variant": variant, "url": url, "sha256": sha, "bytes": hr.n, "images_per_class": counts}
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, tarfile.TarError, EOFError) as e:
            last = e
            shutil.rmtree(tmp, ignore_errors=True)
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise DownloadError(f"imagenetv2-{variant}: failed after {retries} attempts: {last}")


def check_complete(src: Path):
    problems = []
    for split, min_n in (("train", 500), ("val", 200)):
        for wnid in ds.IMAGENETTE_TO_IMAGENET:
            d = src / split / wnid
            n = len(ds.list_images(d)) if d.is_dir() else 0
            if n < min_n:
                problems.append(f"{split}/{wnid}: {n} images")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-calib", type=int, default=common.N_CALIB_DEFAULT)
    ap.add_argument("--root", type=Path, default=common.DATA_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--n-qat-per-class", type=int, default=0,
                    help="cache N unused train images per class for QAT fine-tuning (e.g. 200)")
    ap.add_argument("--holdout", choices=["none", "imagenetv2"], default="none",
                    help="add an independent locked holdout split (ImageNetV2, 10 classes)")
    ap.add_argument("--holdout-variants", nargs="*", default=list(IMAGENETV2_VARIANTS))
    args = ap.parse_args(argv)
    if args.n_qat_per_class:
        ds.validate_count("--n-qat-per-class", args.n_qat_per_class)
    ds.validate_count("--n-calib", args.n_calib, allow_none=False)
    ds.validate_count("--retries", args.retries, allow_none=False)
    if common.SMOKE:
        raise SystemExit("data_prep.py builds the production cache; smoke caches are built by `make smoke`.")

    args.root.mkdir(parents=True, exist_ok=True)
    tgz, src = args.root / ARCHIVE, args.root / "imagenette2-320"
    if args.force:
        shutil.rmtree(src, ignore_errors=True)
        tgz.unlink(missing_ok=True)

    lock = read_lock()
    expected = args.expected_sha256 or lock.get(ARCHIVE, {}).get("sha256")
    if not (src / MARKER).exists():
        shutil.rmtree(src, ignore_errors=True)
        if not tgz.exists():
            download(URL, tgz, timeout=args.timeout, retries=args.retries)
        archive_sha = verify_archive(tgz, expected)
        src = safe_extract(tgz, args.root)
    else:
        archive_sha = verify_archive(tgz, expected) if tgz.exists() else lock.get(ARCHIVE, {}).get("sha256")
    if not expected and archive_sha:
        lock[ARCHIVE] = {"url": URL, "sha256": archive_sha, "recorded_unix": time.time(),
                         "note": "trust-on-first-use; commit this file so later downloads must match"}
        atomic_write_json(LOCK, lock)
        print(f"[data] recorded archive sha256 {archive_sha} in {LOCK.relative_to(common.ROOT)} -- commit it.",
              file=sys.stderr)

    problems = check_complete(src)
    if problems:
        raise SystemExit("[data] dataset incomplete:\n  " + "\n  ".join(problems)
                         + "\nIf folders exist but are empty, run: python data_prep.py --force")

    holdout_root, holdout_info = None, None
    if args.holdout == "imagenetv2":
        holdout_root = args.root / "imagenetv2"
        holdout_root.mkdir(parents=True, exist_ok=True)
        holdout_info = {}
        for v in args.holdout_variants:
            if v not in IMAGENETV2_VARIANTS:
                raise SystemExit(f"unknown ImageNetV2 variant {v}")
            key = f"imagenetv2-{v}.tar.gz"
            marker = holdout_root / v / ".extracted.json"
            if marker.exists():
                holdout_info[v] = json.loads(marker.read_text())
                continue
            info = extract_imagenetv2_variant(v, holdout_root, expected_sha256=lock.get(key, {}).get("sha256"),
                                              timeout=args.timeout, retries=args.retries)
            atomic_write_json(marker, info)
            if not lock.get(key, {}).get("sha256"):
                lock[key] = {"url": info["url"], "sha256": info["sha256"], "recorded_unix": time.time(),
                             "note": "trust-on-first-use; commit this file"}
                atomic_write_json(LOCK, lock)
                print(f"[holdout] recorded {key} sha256 in {LOCK.relative_to(common.ROOT)} -- commit it.", file=sys.stderr)
            holdout_info[v] = info

    gen = ds.build_cache(src, common.CACHE, n_calib=args.n_calib, archive_sha256=archive_sha,
                         n_qat_per_class=args.n_qat_per_class, holdout_root=holdout_root,
                         holdout_archives=holdout_info)
    print(f"[data] published cache generation {gen.name}")
    common.get_model()
    print("[data] MobileNetV2 weights cached")


if __name__ == "__main__":
    main()
