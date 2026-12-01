import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from quantization.adaround import adaround_layer, fold_bn_torch, quant_layers, run_adaround  # noqa: E402


def _net():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU6(),
                      nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.BatchNorm2d(16), nn.ReLU6(),
                      nn.Flatten(), nn.Linear(16 * 8 * 8, 10)).eval()
    for b in (m[1], m[4]):
        b.running_mean.normal_(0, .5)
        b.running_var.uniform_(.3, 2)
        b.weight.data.normal_(1, .3)
    return m


def test_bn_fold_matches():
    m = _net()
    x = torch.randn(4, 3, 8, 8)
    assert torch.allclose(fold_bn_torch(m)(x), m(x), atol=1e-5)


def test_adaround_on_grid_scale_preserved_and_not_worse():
    m = _net()
    calib = [torch.randn(1, 3, 8, 8) for _ in range(32)]
    fp32, q, stats = run_adaround(m, calib, iters=200, log=lambda *a: None)
    for (_, layer), st in zip(quant_layers(q), stats):
        W = layer.weight.detach()
        s = W.abs().reshape(W.shape[0], -1).amax(1) / 127
        k = W / s.reshape(-1, *([1] * (W.dim() - 1)))
        assert torch.allclose(k, torch.round(k), atol=1e-3)                  # exactly on the int8 grid
        assert float(k.abs().max()) == pytest.approx(127, abs=1e-3)          # channel max kept -> same scale
        assert np.array_equal(st["_int"], torch.round(k).to(torch.int8).numpy())
        assert st["mse_adaround"] <= st["mse_nearest"] * 1.05                # reconstruction not worse than nearest


def test_adaround_beats_nearest_on_depthwise():
    torch.manual_seed(1)
    layer = nn.Conv2d(32, 32, 3, padding=1, groups=32)
    X = torch.randn(64, 32, 8, 8)
    with torch.no_grad():
        Y = layer(X)
    st = adaround_layer(layer, X, Y, iters=500)
    assert st["mse_adaround"] < st["mse_nearest"] and st["frac_rounded_differently"] > 0
