import numpy as np
import pytest

from orchestration import dataset as ds


@pytest.fixture
def fake_imagenette(tmp_path):
    """A tiny Imagenette-shaped tree with real JPEGs of mixed aspect ratios."""
    from PIL import Image

    rng = np.random.default_rng(0)
    root = tmp_path / "imagenette2-320"
    sizes = [(320, 426), (426, 320), (320, 480), (333, 500), (320, 320)]
    for split, n in (("train", 6), ("val", 5)):
        for k, wnid in enumerate(ds.IMAGENETTE_TO_IMAGENET):
            d = root / split / wnid
            d.mkdir(parents=True)
            for i in range(n):
                w, h = sizes[(i + k) % len(sizes)]
                arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{split}_{wnid}_{i}.JPEG", quality=90)
    return root


@pytest.fixture
def cache_loc(tmp_path):
    return ds.CacheLocation(tmp_path / "cache" / "production")


@pytest.fixture
def smoke_loc(tmp_path):
    loc = ds.CacheLocation(tmp_path / "cache" / "smoke")
    ds.build_smoke_cache(loc)
    return loc
