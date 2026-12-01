"""Our cached preprocessing must equal torchvision's official ImageNet eval transform, pixel for pixel."""
import numpy as np
import pytest

from orchestration import dataset as ds

torch = pytest.importorskip("torch")
T = pytest.importorskip("torchvision.transforms")
from PIL import Image  # noqa: E402

SIZES = [(320, 426), (426, 320), (320, 480), (333, 500), (320, 320), (500, 375), (257, 900), (321, 427), (224, 224)]


def tv_eval(img):
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                      T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])(img).numpy()


@pytest.mark.parametrize("w,h", SIZES)
def test_matches_torchvision_exactly(w, h):
    rng = np.random.default_rng(w * h)
    img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    ours = ds.normalize(ds.preprocess_pil(img)[None])[0]
    ref = tv_eval(img)
    assert ours.shape == ref.shape == (3, 224, 224)
    assert np.abs(ours - ref).max() < 1e-5


def test_v2_preprocessing_differed_from_torchvision():
    """Documents the V2 discrepancy: round() for the long side and floor for the crop offset."""
    def v2(img):
        img = img.convert("RGB")
        w, h = img.size
        s = 256 / min(w, h)
        img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
        w, h = img.size
        l, t = (w - 224) // 2, (h - 224) // 2
        return np.asarray(img.crop((l, t, l + 224, t + 224)), dtype=np.uint8).transpose(2, 0, 1)

    rng = np.random.default_rng(0)
    differs = 0
    for w, h in SIZES:
        img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        differs += int(np.abs(ds.normalize(v2(img)[None])[0] - tv_eval(img)).max() > 1e-5)
    assert differs > 0


def test_grayscale_and_rgba_converted():
    for mode in ("L", "RGBA", "P"):
        img = Image.new(mode, (300, 400))
        assert ds.preprocess_pil(img).shape == (3, 224, 224)


def test_normalize_rejects_wrong_input():
    with pytest.raises(TypeError):
        ds.normalize(np.zeros((1, 3, 224, 224), np.float32))
    with pytest.raises(ValueError):
        ds.normalize(np.zeros((1, 224, 224, 3), np.uint8))
