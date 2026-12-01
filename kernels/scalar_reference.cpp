// Scalar baseline. CMake compiles this file with auto-vectorization disabled
// (-fno-tree-vectorize -fno-slp-vectorize on GCC, -fno-vectorize -fno-slp-vectorize on Clang),
// so "scalar" really means one float per instruction. Verify with tools/inspect_asm.sh.
#include "kernels.h"

namespace cb {

static inline float relu6(float v) {
    // NaN-propagating clamp: comparisons with NaN are false, so NaN falls through unchanged.
    if (v < 0.0f) return 0.0f;
    if (v > 6.0f) return 6.0f;
    return v;
}

void bias_relu6_scalar(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw) {
    for (std::size_t c = 0; c < channels; ++c) {
        const float b = bias[c];
        const float* xc = x + c * hw;
        float* yc = y + c * hw;
        for (std::size_t i = 0; i < hw; ++i) yc[i] = relu6(xc[i] + b);
    }
}

void bias_relu6_unrolled(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw) {
    for (std::size_t c = 0; c < channels; ++c) {
        const float b = bias[c];
        const float* xc = x + c * hw;
        float* yc = y + c * hw;
        std::size_t i = 0;
        for (; i + 4 <= hw; i += 4) {
            float v0 = xc[i] + b, v1 = xc[i + 1] + b, v2 = xc[i + 2] + b, v3 = xc[i + 3] + b;
            yc[i] = relu6(v0); yc[i + 1] = relu6(v1); yc[i + 2] = relu6(v2); yc[i + 3] = relu6(v3);
        }
        for (; i < hw; ++i) yc[i] = relu6(xc[i] + b);   // tail: hw not a multiple of 4
    }
}

void sgemv_scalar(const float* A, const float* x, float* y, std::size_t m, std::size_t n) {
    for (std::size_t r = 0; r < m; ++r) {
        float acc = 0.0f;
        const float* a = A + r * n;
        for (std::size_t k = 0; k < n; ++k) acc += a[k] * x[k];
        y[r] = acc;
    }
}

void gemv_q8_scalar(const signed char* W, const float* scale, const float* x, float* y, std::size_t m,
                    std::size_t n) {
    for (std::size_t r = 0; r < m; ++r) {
        float acc = 0.0f;
        const signed char* w = W + r * n;
        for (std::size_t k = 0; k < n; ++k) acc += static_cast<float>(w[k]) * x[k];
        y[r] = acc * scale[r];
    }
}

}  // namespace cb
