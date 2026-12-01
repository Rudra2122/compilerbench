import zipfile
from pathlib import Path

import pytest

from orchestration.aihub import StepFailure, download_onnx


class Fake:
    def __init__(self, kind):
        self.kind = kind

    def download(self, filename):
        p = Path(filename)
        if self.kind == "plain":
            p.write_bytes(b"onnx")
            return str(p)
        z = Path(filename + ".onnx.zip")          # what AI Hub did on the M3 run
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("q.onnx/model.onnx", b"onnx")
            f.writestr("q.onnx/model.data", b"w")
            if self.kind == "evil":
                f.writestr("../escape.onnx", b"x")
        return str(z)


def test_plain(tmp_path):
    assert download_onnx(Fake("plain"), tmp_path / "q.onnx") == tmp_path / "q.onnx"


def test_zip_with_appended_extension(tmp_path):
    p = download_onnx(Fake("zip"), tmp_path / "q.onnx")
    assert p.name == "model.onnx" and (p.parent / "model.data").exists()


def test_zip_slip_rejected(tmp_path):
    with pytest.raises(StepFailure):
        download_onnx(Fake("evil"), tmp_path / "q.onnx")
    assert not (tmp_path.parent / "escape.onnx").exists()
