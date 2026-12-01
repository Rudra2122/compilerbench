"""Independent integer reference for affine quantization and INT8 convolution.

Written from the definitions, not from any runtime's source, so it can be used to
check ORT QLinearConv, PT2E reference ops and XNNPACK on isolated operators.

    q      = clip(round(x / s) + z, qmin, qmax)
    x_hat  = s * (q - z)

    acc_c  = sum_i (q_x,i - z_x)(q_w,c,i - z_w,c) + b_q,c        (exact, int64)
    q_y,c  = clip(round(M_c * acc_c) + z_y, qmin, qmax),  M_c = s_x * s_w,c / s_y

Rounding of M_c * acc_c is a parameter because runtimes differ:
  "rne_f32"    float32 multiply, round half to even   (ORT/MLAS, XNNPACK fp32 requant)
  "rne_f64"    same in float64                         (closest to the exact real result)
  "half_away"  round half away from zero
  "fixedpoint" gemmlowp-style Q31 multiplier + rounding right shift
Accumulation is done in int64 and checked against the int32 range, so overflow is
detected instead of wrapping.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INT8 = (-128, 127)
UINT8 = (0, 255)
INT8_SYM = (-127, 127)
INT32 = (-(2**31), 2**31 - 1)


class AccumulatorOverflow(OverflowError):
    pass


def qrange(dtype) -> tuple[int, int]:
    dt = np.dtype(dtype)
    if dt == np.int8:
        return INT8
    if dt == np.uint8:
        return UINT8
    raise ValueError(f"unsupported quantized dtype {dt}")


def round_half_even(x):
    return np.rint(x)


def round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize(x, scale, zero_point, dtype=np.uint8, axis=None, rounding="rne"):
    x = np.asarray(x, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    zp = np.asarray(zero_point, dtype=np.int64)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError(f"invalid quantization scale {scale}")
    qmin, qmax = qrange(dtype)
    if np.any((zp < qmin) | (zp > qmax)):
        raise ValueError(f"zero point {zp} outside {dtype} range")
    if axis is not None and scale.ndim == 1:
        shape = [1] * x.ndim
        shape[axis] = -1
        scale, zp = scale.reshape(shape), zp.reshape(shape)
    r = round_half_even(x / scale) if rounding == "rne" else round_half_away(x / scale)
    return np.clip(r + zp, qmin, qmax).astype(dtype)


def dequantize(q, scale, zero_point, axis=None):
    q = np.asarray(q).astype(np.int64)
    scale = np.asarray(scale, dtype=np.float64)
    zp = np.asarray(zero_point, dtype=np.int64)
    if axis is not None and scale.ndim == 1:
        shape = [1] * q.ndim
        shape[axis] = -1
        scale, zp = scale.reshape(shape), zp.reshape(shape)
    return ((q - zp) * scale).astype(np.float32)


def saturation_fraction(q, dtype) -> float:
    qmin, qmax = qrange(dtype)
    q = np.asarray(q)
    return float(((q == qmin) | (q == qmax)).mean()) if q.size else 0.0


# ----------------------------------------------------------------------------- conv
def _pad(x, pads, value):
    t, l, b, r = pads
    return np.pad(x, ((0, 0), (0, 0), (t, b), (l, r)), constant_values=value)


def _im2col(x, kh, kw, stride, dilation):
    n, c, h, w = x.shape
    sh, sw = stride
    dh, dw = dilation
    oh = (h - dh * (kh - 1) - 1) // sh + 1
    ow = (w - dw * (kw - 1) - 1) // sw + 1
    if oh <= 0 or ow <= 0:
        raise ValueError("kernel larger than padded input")
    cols = np.empty((n, c, kh, kw, oh, ow), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = x[:, :, i * dh: i * dh + sh * (oh - 1) + 1: sh, j * dw: j * dw + sw * (ow - 1) + 1: sw]
    return cols, oh, ow


def conv_accumulate(qx, x_zp, qw, w_zp, bias_q=None, stride=(1, 1), pads=(0, 0, 0, 0), dilation=(1, 1),
                    groups=1, check_int32=True):
    """Exact integer accumulator acc[n, c, oh, ow] in int64.

    Padding is applied with the input zero point, i.e. padded positions contribute
    (z_x - z_x) = 0, which is what "zero padding in the real domain" means.
    """
    qx = np.asarray(qx).astype(np.int64)
    qw = np.asarray(qw).astype(np.int64)
    n, cin, _, _ = qx.shape
    cout, cin_g, kh, kw = qw.shape
    if cin % groups or cout % groups or cin // groups != cin_g:
        raise ValueError(f"bad groups: cin={cin} cout={cout} groups={groups} w={qw.shape}")
    w_zp = np.broadcast_to(np.asarray(w_zp, dtype=np.int64), (cout,))
    xs = _pad(qx - int(x_zp), pads, 0)
    cols, oh, ow = _im2col(xs, kh, kw, stride, dilation)
    ws = qw - w_zp.reshape(-1, 1, 1, 1)
    cout_g = cout // groups
    acc = np.empty((n, cout, oh, ow), dtype=np.int64)
    for g in range(groups):
        cg = cols[:, g * cin_g:(g + 1) * cin_g].reshape(n, cin_g * kh * kw, oh * ow)
        wg = ws[g * cout_g:(g + 1) * cout_g].reshape(cout_g, cin_g * kh * kw)
        acc[:, g * cout_g:(g + 1) * cout_g] = np.einsum("ok,nkp->nop", wg, cg).reshape(n, cout_g, oh, ow)
    if bias_q is not None:
        acc += np.asarray(bias_q, dtype=np.int64).reshape(1, -1, 1, 1)
    if check_int32:
        lo, hi = int(acc.min()), int(acc.max())
        if lo < INT32[0] or hi > INT32[1]:
            raise AccumulatorOverflow(f"accumulator range [{lo}, {hi}] exceeds int32")
    return acc


def _fixedpoint_multiplier(m: np.ndarray):
    """Decompose each real multiplier 0 < m < 1 into (Q31 int, right shift) like gemmlowp."""
    m = np.asarray(m, dtype=np.float64)
    if np.any(m <= 0):
        raise ValueError("multiplier must be > 0")
    mant, exp = np.frexp(m)               # m = mant * 2**exp, mant in [0.5, 1)
    q = np.round(mant * (1 << 31)).astype(np.int64)
    over = q == (1 << 31)
    q[over] //= 2
    exp = exp + over
    return q, -exp                         # right shift


def requantize(acc, multiplier, y_zp, dtype, rounding="rne_f32"):
    acc = np.asarray(acc, dtype=np.int64)
    m = np.asarray(multiplier, dtype=np.float64).reshape(1, -1, *([1] * (acc.ndim - 2)))
    qmin, qmax = qrange(dtype)
    if rounding == "rne_f32":
        y = np.rint(acc.astype(np.float32) * m.astype(np.float32)).astype(np.int64)
    elif rounding == "rne_f64":
        y = np.rint(acc.astype(np.float64) * m).astype(np.int64)
    elif rounding == "half_away":
        y = round_half_away(acc.astype(np.float64) * m).astype(np.int64)
    elif rounding == "fixedpoint":
        q, shift = _fixedpoint_multiplier(m.reshape(-1))
        q = q.reshape(m.shape)
        shift = shift.reshape(m.shape)
        prod = acc * q                                   # int64; |acc| < 2^31, q < 2^31 -> fits
        total = 31 + shift
        nudge = np.where(prod >= 0, 1, -1) * (np.left_shift(np.int64(1), total - 1))
        y = np.where(prod >= 0, (prod + nudge) >> total, -((-prod - nudge) >> total))
    else:
        raise ValueError(rounding)
    return np.clip(y + int(y_zp), qmin, qmax).astype(dtype)


@dataclass
class QConvResult:
    y: np.ndarray
    acc: np.ndarray
    acc_range: tuple[int, int]
    saturation: float


def qlinear_conv(qx, x_scale, x_zp, qw, w_scale, w_zp, y_scale, y_zp, bias_q=None, *, y_dtype=np.uint8,
                 stride=(1, 1), pads=(0, 0, 0, 0), dilation=(1, 1), groups=1, rounding="rne_f32") -> QConvResult:
    """ONNX QLinearConv semantics. w_scale/w_zp may be per-output-channel. bias is int32 at scale x_scale*w_scale."""
    acc = conv_accumulate(qx, x_zp, qw, w_zp, bias_q, stride, pads, dilation, groups)
    cout = np.asarray(qw).shape[0]
    w_scale = np.broadcast_to(np.asarray(w_scale, dtype=np.float64), (cout,))
    mult = float(x_scale) * w_scale / float(y_scale)
    y = requantize(acc, mult, y_zp, y_dtype, rounding)
    return QConvResult(y, acc, (int(acc.min()), int(acc.max())), saturation_fraction(y, y_dtype))


def quantize_bias(bias, x_scale, w_scale):
    """int32 bias at the accumulator scale s_x * s_w,c (what QLinearConv / XNNPACK expect)."""
    s = float(x_scale) * np.asarray(w_scale, dtype=np.float64)
    b = np.rint(np.asarray(bias, dtype=np.float64) / s)
    if np.any(b < INT32[0]) or np.any(b > INT32[1]):
        raise AccumulatorOverflow("bias does not fit int32 at accumulator scale")
    return b.astype(np.int32)


def float_conv(x, w, b=None, stride=(1, 1), pads=(0, 0, 0, 0), dilation=(1, 1), groups=1):
    """Float64 reference convolution used to compare quantized results against real arithmetic."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    xs = _pad(x, pads, 0.0)
    cout, cin_g, kh, kw = w.shape
    n = x.shape[0]
    cols, oh, ow = _im2col(xs, kh, kw, stride, dilation)
    cout_g = cout // groups
    y = np.empty((n, cout, oh, ow))
    for g in range(groups):
        cg = cols[:, g * cin_g:(g + 1) * cin_g].reshape(n, cin_g * kh * kw, oh * ow)
        wg = w[g * cout_g:(g + 1) * cout_g].reshape(cout_g, -1)
        y[:, g * cout_g:(g + 1) * cout_g] = np.einsum("ok,nkp->nop", wg, cg).reshape(n, cout_g, oh, ow)
    if b is not None:
        y += np.asarray(b, dtype=np.float64).reshape(1, -1, 1, 1)
    return y


def qlinear_add(qa, a_scale, a_zp, qb, b_scale, b_zp, y_scale, y_zp, dtype=np.uint8):
    """Residual add in the real domain, requantized once (QLinearAdd semantics)."""
    real = (np.asarray(qa, np.float64) - a_zp) * a_scale + (np.asarray(qb, np.float64) - b_zp) * b_scale
    qmin, qmax = qrange(dtype)
    return np.clip(np.rint(real / y_scale) + y_zp, qmin, qmax).astype(dtype)


def compare(a, b) -> dict:
    """Error metrics between two real-valued tensors."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    d = np.abs(a - b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return {"max_abs": float(d.max()) if d.size else 0.0, "mean_abs": float(d.mean()) if d.size else 0.0,
            "rel_l2": float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a - b)),
            "cosine": float(a @ b / (na * nb)) if na > 0 and nb > 0 else None,
            "sqnr_db": float(10 * np.log10((b @ b) / max(((a - b) @ (a - b)), 1e-300))) if nb > 0 else None}
