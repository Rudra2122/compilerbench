"""Independent INT8 reference vs ONNX Runtime's QLinearConv / QLinearAdd on isolated operators.

These cover the scenario table in the roadmap (§3, §16): single conv, depthwise
(per-channel scales), residual add, ReLU6-style clipping via saturation, extreme
activations, accumulator overflow, invalid qparams.
"""
import numpy as np
import pytest

from quantization.reference import int8 as R

ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402


def _qlinearconv_model(w_q, w_scale, w_zp, x_scale, x_zp, y_scale, y_zp, bias_q, x_shape, stride, pads, groups,
                       dilation=(1, 1), x_dtype=TensorProto.UINT8, y_dtype=TensorProto.UINT8):
    inits = [
        numpy_helper.from_array(np.array(x_scale, np.float32), "xs"),
        numpy_helper.from_array(np.array(x_zp, np.uint8 if x_dtype == TensorProto.UINT8 else np.int8), "xz"),
        numpy_helper.from_array(w_q, "w"),
        numpy_helper.from_array(np.asarray(w_scale, np.float32), "ws"),
        numpy_helper.from_array(np.asarray(w_zp, np.int8), "wz"),
        numpy_helper.from_array(np.array(y_scale, np.float32), "ys"),
        numpy_helper.from_array(np.array(y_zp, np.uint8 if y_dtype == TensorProto.UINT8 else np.int8), "yz"),
    ]
    ins = ["x", "xs", "xz", "w", "ws", "wz", "ys", "yz"]
    if bias_q is not None:
        inits.append(numpy_helper.from_array(bias_q.astype(np.int32), "b"))
        ins.append("b")
    node = helper.make_node("QLinearConv", ins, ["y"], strides=list(stride), pads=[pads[0], pads[1], pads[2], pads[3]],
                            group=groups, dilations=list(dilation))
    g = helper.make_graph([node], "g", [helper.make_tensor_value_info("x", x_dtype, x_shape)],
                          [helper.make_tensor_value_info("y", y_dtype, None)], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])


def _onnx_pads(p):  # our (t, l, b, r) -> onnx (t, l, b, r) order is [x1_begin, x2_begin, x1_end, x2_end]
    t, l, b, r = p
    return (t, l, b, r)


CASES = [
    # name, cin, cout, k, stride, pad, groups, per_channel
    ("pointwise", 16, 24, 1, 1, 0, 1, True),
    ("conv3x3", 8, 12, 3, 1, 1, 1, True),
    ("conv3x3_stride2", 8, 12, 3, 2, 1, 1, True),
    ("depthwise", 16, 16, 3, 1, 1, 16, True),
    ("depthwise_stride2", 16, 16, 3, 2, 1, 16, True),
    ("per_tensor", 8, 8, 3, 1, 1, 1, False),
]


def _x86_without_vnni() -> bool:
    """ORT's u8s8 GEMM on x86 AVX2/AVX-512 without VNNI uses vpmaddubsw, which adds adjacent u8*s8
    products into int16 with saturation. With full-range weights a pair can reach 255*127*2 = 64,770
    and clips at 32,767, so ORT's output is wrong by tens of LSBs (ORT documents this and recommends
    reduce_range / 7-bit weights on such CPUs). VNNI (vpdpbusd) and ARM (NEON dot product, the M3)
    accumulate in int32 and are exact. Found when GitHub's runner (no VNNI) disagreed with the dev
    VM and the M3 by up to 103 LSB on the same test."""
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        flags = open("/proc/cpuinfo").read()
    except OSError:
        return True   # unknown x86 (macOS Intel): assume the conservative case
    return not any(f in flags for f in ("avx512_vnni", "avx_vnni"))


def _conv_case(name, cin, cout, k, stride, pad, groups, per_channel, w_max):
    rng = np.random.default_rng(abs(hash((name, w_max))) % 2**32)
    x_shape = (1, cin, 9, 11)
    qx = rng.integers(0, 256, size=x_shape, dtype=np.uint8)
    w_q = rng.integers(-w_max, w_max + 1, size=(cout, cin // groups, k, k), dtype=np.int8)
    w_scale = (rng.uniform(0.001, 0.05, size=cout) if per_channel else np.full(1, 0.02)).astype(np.float32)
    x_scale, x_zp = np.float32(0.03), 7
    y_scale, y_zp = np.float32(0.4), 113
    bias_q = rng.integers(-5000, 5000, size=cout).astype(np.int32)
    pads = (pad, pad, pad, pad)
    sess = _qlinearconv_model(w_q, w_scale, np.zeros_like(w_scale, dtype=np.int8), x_scale, x_zp, y_scale, y_zp,
                              bias_q, x_shape, (stride, stride), _onnx_pads(pads), groups)
    got = sess.run(None, {"x": qx})[0]
    ref = R.qlinear_conv(qx, x_scale, x_zp, w_q, w_scale, 0, y_scale, y_zp, bias_q, y_dtype=np.uint8,
                         stride=(stride, stride), pads=pads, groups=groups, rounding="rne_f32")
    diff = np.abs(got.astype(int) - ref.y.astype(int))
    # Exact agreement expected; tolerate 1 LSB on exact .5 ties where float32 multiply order differs.
    assert diff.max() <= 1, f"{name}: max LSB diff {diff.max()}"
    assert (diff == 0).mean() > 0.995, f"{name}: only {(diff == 0).mean():.4f} exact"


@pytest.mark.parametrize("name,cin,cout,k,stride,pad,groups,per_channel", CASES)
def test_qlinearconv_matches_ort(name, cin, cout, k, stride, pad, groups, per_channel):
    """7-bit weights (|w| <= 63): a u8*s8 pair sum stays <= 32,130, so every ORT kernel is exact."""
    _conv_case(name, cin, cout, k, stride, pad, groups, per_channel, w_max=63)


@pytest.mark.parametrize("name,cin,cout,k,stride,pad,groups,per_channel", CASES)
def test_qlinearconv_full_range_weights(name, cin, cout, k, stride, pad, groups, per_channel):
    """Full-range int8 weights: exact on ARM and VNNI x86; ORT saturates int16 pair sums elsewhere."""
    if _x86_without_vnni():
        pytest.skip("x86 without VNNI: ORT u8s8 saturates int16 pair sums (see _x86_without_vnni)")
    _conv_case(name, cin, cout, k, stride, pad, groups, per_channel, w_max=127)


def test_saturation_behaves_like_relu6_clip():
    # A conv whose real output spans [-3, 9] requantized to y in [0, 6] (scale 6/255, zp 0):
    # negatives saturate to 0 and > 6 saturate to 255, i.e. ReLU6 implemented by saturation.
    qx = np.full((1, 1, 1, 3), 1, np.uint8)
    w = np.array([[[[1]]]], np.int8)
    acc_vals = np.array([-3.0, 3.0, 9.0])
    res = R.requantize(np.rint(acc_vals / 0.01).astype(np.int64).reshape(1, 1, 1, 3), [0.01 / (6 / 255)], 0, np.uint8)
    assert res.ravel().tolist() == [0, 128, 255]
    assert R.saturation_fraction(res, np.uint8) == pytest.approx(2 / 3)
    del qx, w


def test_extreme_activations_saturate_not_wrap():
    q = R.quantize(np.array([-1e9, -1.0, 0.0, 1.0, 1e9]), 0.01, 0, np.int8)
    assert q.tolist() == [-128, -100, 0, 100, 127]


def test_accumulator_overflow_detected():
    qx = np.full((1, 4096, 1, 1), 255, np.uint8)
    w = np.full((1, 4096, 1, 1), 127, np.int8)
    acc = R.conv_accumulate(qx, 0, w, 0, check_int32=False)
    assert acc.max() == 255 * 127 * 4096  # exact in int64
    big_x = np.full((1, 70000, 1, 1), 255, np.uint8)
    big_w = np.full((1, 70000, 1, 1), 127, np.int8)
    with pytest.raises(R.AccumulatorOverflow):
        R.conv_accumulate(big_x, 0, big_w, 0)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf])
def test_invalid_scale_rejected(scale):
    with pytest.raises(ValueError):
        R.quantize(np.ones(3), scale, 0, np.uint8)


def test_zero_point_out_of_range_rejected():
    with pytest.raises(ValueError):
        R.quantize(np.ones(3), 0.1, 300, np.uint8)
    with pytest.raises(ValueError):
        R.quantize(np.ones(3), 0.1, 200, np.int8)


def test_signed_vs_unsigned_round_trip():
    x = np.linspace(-1, 1, 101)
    for dt, zp in ((np.int8, 0), (np.uint8, 128)):
        q = R.quantize(x, 1 / 127, zp, dt)
        assert q.dtype == dt
        assert np.abs(R.dequantize(q, 1 / 127, zp) - x).max() <= 0.5 / 127 + 1e-6


def test_rounding_modes_differ_only_on_ties():
    acc = np.array([[[[5, 15, 25, -5, -15]]]], dtype=np.int64)
    rne = R.requantize(acc, [0.1], 0, np.int8, "rne_f64")
    away = R.requantize(acc, [0.1], 0, np.int8, "half_away")
    assert rne.ravel().tolist() == [0, 2, 2, 0, -2]
    assert away.ravel().tolist() == [1, 2, 3, -1, -2]


def test_fixedpoint_close_to_float():
    rng = np.random.default_rng(0)
    acc = rng.integers(-2**20, 2**20, size=(1, 4, 5, 5)).astype(np.int64)
    m = rng.uniform(1e-5, 0.9, size=4)
    a = R.requantize(acc, m, 3, np.int8, "fixedpoint").astype(int)
    b = R.requantize(acc, m, 3, np.int8, "rne_f64").astype(int)
    assert np.abs(a - b).max() <= 1


def test_qlinear_add_matches_ort():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (1, 8, 4, 4), dtype=np.uint8)
    b = rng.integers(0, 256, (1, 8, 4, 4), dtype=np.uint8)
    params = dict(a_scale=0.05, a_zp=10, b_scale=0.07, b_zp=120, y_scale=0.11, y_zp=60)
    inits = [numpy_helper.from_array(np.array(v, np.float32 if "scale" in k else np.uint8), k)
             for k, v in params.items()]
    node = helper.make_node("QLinearAdd", ["a", "a_scale", "a_zp", "b", "b_scale", "b_zp", "y_scale", "y_zp"], ["y"],
                            domain="com.microsoft")
    g = helper.make_graph([node], "g", [helper.make_tensor_value_info("a", TensorProto.UINT8, a.shape),
                                        helper.make_tensor_value_info("b", TensorProto.UINT8, b.shape)],
                          [helper.make_tensor_value_info("y", TensorProto.UINT8, None)], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13), helper.make_opsetid("com.microsoft", 1)])
    m.ir_version = 8
    got = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"a": a, "b": b})[0]
    ref = R.qlinear_add(a, params["a_scale"], params["a_zp"], b, params["b_scale"], params["b_zp"],
                        params["y_scale"], params["y_zp"])
    d = np.abs(got.astype(int) - ref.astype(int))
    assert d.max() <= 1 and (d == 0).mean() > 0.97


def test_quantized_conv_error_vs_float_bounded():
    """End-to-end sanity: dequantized int8 conv stays close to float64 conv of dequantized inputs."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 6, (1, 8, 8, 8))
    w = rng.normal(0, 0.1, (8, 8, 3, 3))
    xs, xz = 6 / 255, 0
    ws = np.abs(w).reshape(8, -1).max(1) / 127
    qx = R.quantize(x, xs, xz, np.uint8)
    qw = R.quantize(w, ws, np.zeros(8, int), np.int8, axis=0)
    yf = R.float_conv(R.dequantize(qx, xs, xz), R.dequantize(qw, ws, 0, axis=0), pads=(1, 1, 1, 1))
    ys = float(np.abs(yf).max() * 2 / 255)
    yz = 128
    r = R.qlinear_conv(qx, xs, xz, qw, ws, 0, ys, yz, pads=(1, 1, 1, 1))
    err = np.abs(R.dequantize(r.y, ys, yz) - yf).max()
    assert err <= 0.5 * ys + 1e-6       # pure requantization error: at most half an output step
