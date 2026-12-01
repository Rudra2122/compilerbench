// Explicit ARM NEON (AArch64) versions. On non-ARM builds the functions return false
// and the benchmark records "unavailable" instead of silently timing something else.
#include "kernels.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define CB_HAVE_NEON 1
#else
#define CB_HAVE_NEON 0
#endif

namespace cb {

bool have_neon() { return CB_HAVE_NEON; }

#if CB_HAVE_NEON
// NaN-propagating clamp. vmaxq_f32/vminq_f32 return NaN if either operand is NaN on
// AArch64 (FMAX/FMIN), so NaN propagates; vmaxnmq would *drop* NaN. Tested in correctness_test.
static inline float32x4_t relu6_q(float32x4_t v, float32x4_t zero, float32x4_t six) {
    return vminq_f32(vmaxq_f32(v, zero), six);
}

bool bias_relu6_neon(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw) {
    const float32x4_t zero = vdupq_n_f32(0.0f), six = vdupq_n_f32(6.0f);
    for (std::size_t c = 0; c < channels; ++c) {
        const float32x4_t b = vdupq_n_f32(bias[c]);
        const float* xc = x + c * hw;
        float* yc = y + c * hw;
        std::size_t i = 0;
        for (; i + 16 <= hw; i += 16) {          // 4 vectors in flight: hides load latency
            float32x4_t v0 = vaddq_f32(vld1q_f32(xc + i), b);
            float32x4_t v1 = vaddq_f32(vld1q_f32(xc + i + 4), b);
            float32x4_t v2 = vaddq_f32(vld1q_f32(xc + i + 8), b);
            float32x4_t v3 = vaddq_f32(vld1q_f32(xc + i + 12), b);
            vst1q_f32(yc + i, relu6_q(v0, zero, six));
            vst1q_f32(yc + i + 4, relu6_q(v1, zero, six));
            vst1q_f32(yc + i + 8, relu6_q(v2, zero, six));
            vst1q_f32(yc + i + 12, relu6_q(v3, zero, six));
        }
        for (; i + 4 <= hw; i += 4) vst1q_f32(yc + i, relu6_q(vaddq_f32(vld1q_f32(xc + i), b), zero, six));
        for (; i < hw; ++i) {                     // scalar tail, same NaN semantics
            float v = xc[i] + bias[c];
            yc[i] = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
        }
    }
    return true;
}

bool sgemv_neon(const float* A, const float* x, float* y, std::size_t m, std::size_t n) {
    std::size_t r = 0;
    for (; r + 4 <= m; r += 4) {
        const float *a0 = A + r * n, *a1 = a0 + n, *a2 = a1 + n, *a3 = a2 + n;
        float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
        std::size_t k = 0;
        for (; k + 4 <= n; k += 4) {
            float32x4_t xv = vld1q_f32(x + k);
            s0 = vfmaq_f32(s0, vld1q_f32(a0 + k), xv);
            s1 = vfmaq_f32(s1, vld1q_f32(a1 + k), xv);
            s2 = vfmaq_f32(s2, vld1q_f32(a2 + k), xv);
            s3 = vfmaq_f32(s3, vld1q_f32(a3 + k), xv);
        }
        float t0 = vaddvq_f32(s0), t1 = vaddvq_f32(s1), t2 = vaddvq_f32(s2), t3 = vaddvq_f32(s3);
        for (; k < n; ++k) { t0 += a0[k] * x[k]; t1 += a1[k] * x[k]; t2 += a2[k] * x[k]; t3 += a3[k] * x[k]; }
        y[r] = t0; y[r + 1] = t1; y[r + 2] = t2; y[r + 3] = t3;
    }
    for (; r < m; ++r) {
        const float* a = A + r * n;
        float32x4_t s = vdupq_n_f32(0);
        std::size_t k = 0;
        for (; k + 4 <= n; k += 4) s = vfmaq_f32(s, vld1q_f32(a + k), vld1q_f32(x + k));
        float t = vaddvq_f32(s);
        for (; k < n; ++k) t += a[k] * x[k];
        y[r] = t;
    }
    return true;
}

// 16 int8 weights per iteration: widen s8 -> s16 -> s32 -> f32, 4 FMAs into 4 accumulators.
bool gemv_q8_neon(const signed char* W, const float* scale, const float* x, float* y, std::size_t m, std::size_t n) {
    for (std::size_t r = 0; r < m; ++r) {
        const int8_t* w = reinterpret_cast<const int8_t*>(W + r * n);
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        std::size_t k = 0;
        for (; k + 16 <= n; k += 16) {
            int8x16_t q = vld1q_s8(w + k);
            int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(x + k));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + k + 4));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(x + k + 8));
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + k + 12));
        }
        float acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; k < n; ++k) acc += static_cast<float>(w[k]) * x[k];
        y[r] = acc * scale[r];
    }
    return true;
}
#else
bool bias_relu6_neon(const float*, const float*, float*, std::size_t, std::size_t) { return false; }
bool sgemv_neon(const float*, const float*, float*, std::size_t, std::size_t) { return false; }
bool gemv_q8_neon(const signed char*, const float*, const float*, float*, std::size_t, std::size_t) { return false; }
#endif

}  // namespace cb
