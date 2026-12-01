"""Roadmap §8 acceptance tests: dataset sampling, cache integrity, archive safety."""
import io
import json
import shutil
import tarfile

import numpy as np
import pytest

import data_prep
from orchestration import dataset as ds


def _build(root, loc, n_calib):
    return ds.build_cache(root, loc, n_calib=n_calib, progress=lambda *_: None)


def test_calibration_size_does_not_change_eval_ids(fake_imagenette, cache_loc, tmp_path):
    _build(fake_imagenette, cache_loc, 10)
    a = ds.load_split(cache_loc, "dev")
    other = ds.CacheLocation(tmp_path / "c2")
    _build(fake_imagenette, other, 30)
    b = ds.load_split(other, "dev")
    assert a.ids == b.ids
    assert np.array_equal(a.y, b.y)
    assert len(ds.load_split(cache_loc, "calib")) == 10
    assert len(ds.load_split(other, "calib")) == 30


def test_request_more_than_cached_fails(fake_imagenette, cache_loc):
    _build(fake_imagenette, cache_loc, 20)
    with pytest.raises(ds.DataIntegrityError, match="requested 40"):
        ds.load_split(cache_loc, "calib", 40)


@pytest.mark.parametrize("bad", [0, -1, -256, 1.5, True, "10"])
def test_invalid_limits_rejected(smoke_loc, bad):
    with pytest.raises((ValueError, TypeError)):
        ds.load_split(smoke_loc, "dev", bad)


def test_reordered_labels_fail_integrity(smoke_loc):
    gen = smoke_loc.current_generation()
    y = np.load(gen / "dev_y.npy")
    np.save(gen / "dev_y.npy", y[::-1].copy())
    ds._VERIFIED.clear()
    with pytest.raises(ds.DataIntegrityError, match="sha256"):
        ds.load_split(smoke_loc, "dev")


def test_deleted_label_cache_is_controlled_error(smoke_loc):
    (smoke_loc.current_generation() / "dev_y.npy").unlink()
    ds._VERIFIED.clear()
    with pytest.raises(ds.DataIntegrityError, match="missing"):
        ds.load_split(smoke_loc, "dev")


def test_interrupted_cache_build_preserves_previous(smoke_loc):
    before = smoke_loc.current_generation()

    def boom(tmp):
        (tmp / "calib_x.npy").write_bytes(b"partial")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ds._publish_generation(smoke_loc, boom, {"mode": "smoke"})
    assert smoke_loc.current_generation() == before
    assert not any(p.name.startswith(".building") for p in smoke_loc.base.iterdir())
    ds._VERIFIED.clear()
    assert len(ds.load_split(smoke_loc, "dev")) > 0


def test_train_eval_leakage_detected(fake_imagenette, cache_loc):
    wnid = next(iter(ds.IMAGENETTE_TO_IMAGENET))
    val_file = sorted((fake_imagenette / "val" / wnid).iterdir())[0]
    for f in (fake_imagenette / "train" / wnid).iterdir():   # make every train image of this class a val image
        shutil.copy(val_file, f)
    with pytest.raises(ds.DataIntegrityError, match="leakage"):
        _build(fake_imagenette, cache_loc, 30)


def test_locked_test_split(smoke_loc, monkeypatch, tmp_path):
    monkeypatch.delenv("CB_FINAL_EVAL", raising=False)
    for split in ("test", "eval"):
        with pytest.raises(ds.LockedSplitError):
            ds.load_split(smoke_loc, split)
    monkeypatch.setenv("CB_FINAL_EVAL", "1")
    log = tmp_path / "access.log"
    s = ds.load_split(smoke_loc, "test", access_log=log, accessor="pytest")
    assert len(s) == 16
    assert json.loads(log.read_text().splitlines()[0])["accessor"] == "pytest"


def test_dev_test_disjoint_and_cover_val(fake_imagenette, cache_loc, monkeypatch):
    _build(fake_imagenette, cache_loc, 10)
    monkeypatch.setenv("CB_FINAL_EVAL", "1")
    dev, test, ev = (ds.load_split(cache_loc, s) for s in ("dev", "test", "eval"))
    assert not set(dev.ids) & set(test.ids)
    assert len(ev) == len(dev) + len(test) == 50


def test_unknown_split_rejected(smoke_loc):
    with pytest.raises(ValueError):
        ds.load_split(smoke_loc, "train")


# ----------------------------------------------------------------------------- archive / download
def _tar(members: dict, symlink=None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink[0])
            info.type = tarfile.SYMTYPE
            info.linkname = symlink[1]
            t.addfile(info)
    return buf.getvalue()


@pytest.mark.parametrize("members,symlink", [
    ({"../evil.txt": b"x"}, None),
    ({"/abs/evil.txt": b"x"}, None),
    ({"top/ok.txt": b"x"}, ("top/link", "/etc/passwd")),
])
def test_unsafe_archive_rejected(tmp_path, members, symlink):
    tgz = tmp_path / "a.tgz"
    tgz.write_bytes(_tar(members, symlink))
    with pytest.raises(data_prep.UnsafeArchiveError):
        data_prep.safe_extract(tgz, tmp_path)
    assert not (tmp_path.parent / "evil.txt").exists()


def test_corrupt_archive_rejected(tmp_path):
    tgz = tmp_path / "a.tgz"
    tgz.write_bytes(_tar({"top/a.txt": b"hello" * 100})[:40])
    with pytest.raises(data_prep.DownloadError, match="corrupt"):
        data_prep.safe_extract(tgz, tmp_path)
    assert not tgz.exists()


def test_archive_hash_mismatch_rejected(tmp_path):
    tgz = tmp_path / "a.tgz"
    tgz.write_bytes(b"not the dataset")
    with pytest.raises(data_prep.DownloadError, match="sha256"):
        data_prep.verify_archive(tgz, "0" * 64)
    assert not tgz.exists()


def test_safe_extract_ok(tmp_path):
    tgz = tmp_path / "a.tgz"
    tgz.write_bytes(_tar({"top/x/a.txt": b"1", "top/b.txt": b"2"}))
    out = data_prep.safe_extract(tgz, tmp_path)
    assert (out / "x" / "a.txt").read_text() == "1"
    assert (out / data_prep.MARKER).exists()


class _Resp(io.BytesIO):
    def __init__(self, data, length):
        super().__init__(data)
        self.headers = {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_retries_then_succeeds(tmp_path):
    calls = []

    def opener(url, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            raise TimeoutError("slow network")
        return _Resp(b"abc", 3)

    n = data_prep.download("http://x", tmp_path / "f.tgz", retries=4, backoff=0, opener=opener)
    assert n == 3 and len(calls) == 3 and all(t == 60 for t in calls)


def test_download_truncation_detected_and_bounded(tmp_path):
    opener = lambda url, timeout: _Resp(b"ab", 10)
    with pytest.raises(data_prep.DownloadError, match="after 2 attempts"):
        data_prep.download("http://x", tmp_path / "f.tgz", retries=2, backoff=0, opener=opener)
    assert not (tmp_path / "f.tgz").exists()
    assert not (tmp_path / "f.tgz.part").exists()


# ----------------------------------------------------------------------------- independent holdout + QAT split
def _fake_v2_archive(classes, per_class=3, dup_from=None):
    from PIL import Image
    rng = np.random.default_rng(len(classes))
    files = {}
    for c in classes:
        for i in range(per_class):
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)).save(buf, "JPEG")
            files[f"imagenetv2-matched-frequency-format-val/{c}/{i:04d}.jpeg"] = buf.getvalue()
    files["imagenetv2-matched-frequency-format-val/1/ignored.jpeg"] = b"not one of our classes"
    if dup_from:
        files.update(dup_from)
    return _tar(files), files


class _Stream(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_imagenetv2_stream_extracts_only_our_classes(tmp_path):
    ours = list(ds.IMAGENETTE_TO_IMAGENET.values())
    data, _ = _fake_v2_archive(ours)
    info = data_prep.extract_imagenetv2_variant("matched-frequency", tmp_path, opener=lambda u, timeout: _Stream(data),
                                                url="http://x")
    assert set(info["images_per_class"]) == {str(c) for c in ours} and all(v == 3 for v in info["images_per_class"].values())
    assert not (tmp_path / "matched-frequency" / "1").exists()
    assert len(info["sha256"]) == 64
    with pytest.raises(data_prep.DownloadError, match="sha256"):
        data_prep.extract_imagenetv2_variant("matched-frequency", tmp_path, expected_sha256="0" * 64, retries=1,
                                             opener=lambda u, timeout: _Stream(data), url="http://x")


def test_imagenetv2_missing_class_rejected(tmp_path):
    data, _ = _fake_v2_archive(list(ds.IMAGENETTE_TO_IMAGENET.values())[:9])
    with pytest.raises(data_prep.DownloadError, match="no images for classes"):
        data_prep.extract_imagenetv2_variant("x", tmp_path, retries=1, opener=lambda u, timeout: _Stream(data), url="http://x")
    assert not (tmp_path / "x").exists()


def test_holdout_and_qat_splits_do_not_change_existing_splits(fake_imagenette, cache_loc, tmp_path, monkeypatch):
    ours = list(ds.IMAGENETTE_TO_IMAGENET.values())
    data, _ = _fake_v2_archive(ours, per_class=2)
    hroot = tmp_path / "v2"
    for v in ("matched-frequency", "threshold0.7"):          # two variants with identical images -> dedup
        data_prep.extract_imagenetv2_variant(v, hroot, opener=lambda u, timeout: _Stream(data), url="http://x")
    _build(fake_imagenette, cache_loc, 10)
    plain = {s: ds.load_split(cache_loc, s).ids for s in ("calib", "dev")}
    other = ds.CacheLocation(tmp_path / "c2")
    ds.build_cache(fake_imagenette, other, n_calib=10, progress=lambda *_: None, n_qat_per_class=2, holdout_root=hroot)
    for s in ("calib", "dev"):
        assert ds.load_split(other, s).ids == plain[s]
    q = ds.load_split(other, "qat_train")
    assert len(q) == 20 and not set(q.ids) & set(plain["calib"])        # QAT images never overlap calibration
    with pytest.raises(ds.LockedSplitError):
        ds.load_split(other, "holdout")
    monkeypatch.setenv("CB_FINAL_EVAL", "1")
    h = ds.load_split(other, "holdout")
    assert len(h) == 20                                                  # 2 variants x 20 images, duplicates dropped
    assert all(i.startswith("v2/") for i in h.ids) and set(h.y.tolist()) == set(ours)
    with pytest.raises(ds.DataIntegrityError, match="no \\['holdout'\\] split"):
        ds.load_split(cache_loc, "holdout")
