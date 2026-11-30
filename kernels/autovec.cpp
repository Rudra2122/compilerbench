// Same loops as scalar_reference.cpp, compiled with -O3 and vectorization allowed.
// For sgemv the reduction is only vectorized if the compiler may reassociate float
// adds; CMake passes -ffp-contract=fast but NOT -ffast-math, so whether the
// reduction vectorizes is a property to check in the assembly, not to assume.
#include <algorithm>
#include <thread>
#include <vector>

#include "kernels.h"

namespace cb {

void bias_relu6_autovec(const float* __restrict x, const float* __restrict bias, float* __restrict y,
                        std::size_t channels, std::size_t hw) {
    for (std::size_t c = 0; c < channels; ++c) {
        const float b = bias[c];
        const float* __restrict xc = x + c * hw;
        float* __restrict yc = y + c * hw;
        for (std::size_t i = 0; i < hw; ++i) {
            float v = xc[i] + b;
            v = v < 0.0f ? 0.0f : v;
            v = v > 6.0f ? 6.0f : v;
            yc[i] = v;
        }
    }
}

void sgemv_autovec(const float* __restrict A, const float* __restrict x, float* __restrict y, std::size_t m,
                   std::size_t n) {
    for (std::size_t r = 0; r < m; ++r) {
        float acc = 0.0f;
        const float* __restrict a = A + r * n;
        for (std::size_t k = 0; k < n; ++k) acc += a[k] * x[k];
        y[r] = acc;
    }
}

// Register blocking: 4 output rows per pass, so each x[k] load feeds 4 FMAs.
// Arithmetic intensity per x element goes from 2 flop / (4+4 B) to 8 flop / (16+4 B).
void sgemv_tiled(const float* __restrict A, const float* __restrict x, float* __restrict y, std::size_t m,
                 std::size_t n) {
    std::size_t r = 0;
    for (; r + 4 <= m; r += 4) {
        const float *a0 = A + r * n, *a1 = a0 + n, *a2 = a1 + n, *a3 = a2 + n;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const float xv = x[k];
            s0 += a0[k] * xv; s1 += a1[k] * xv; s2 += a2[k] * xv; s3 += a3[k] * xv;
        }
        y[r] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < m; ++r) {
        float s = 0;
        const float* a = A + r * n;
        for (std::size_t k = 0; k < n; ++k) s += a[k] * x[k];
        y[r] = s;
    }
}

template <class F>
static void parallel_for(std::size_t total, int threads, F f) {
    threads = std::max(1, threads);
    if (threads == 1 || total < static_cast<std::size_t>(threads)) { f(0, total); return; }
    std::vector<std::thread> pool;
    std::size_t chunk = (total + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        std::size_t lo = t * chunk, hi = std::min(total, lo + chunk);
        if (lo >= hi) break;
        pool.emplace_back(f, lo, hi);
    }
    for (auto& th : pool) th.join();
}

void bias_relu6_mt(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw, int threads) {
    parallel_for(channels, threads, [&](std::size_t lo, std::size_t hi) {
        bias_relu6_autovec(x + lo * hw, bias + lo, y + lo * hw, hi - lo, hw);
    });
}

void sgemv_mt(const float* A, const float* x, float* y, std::size_t m, std::size_t n, int threads) {
    parallel_for(m, threads, [&](std::size_t lo, std::size_t hi) { sgemv_tiled(A + lo * n, x, y + lo, hi - lo, n); });
}

void gemv_q8_autovec(const signed char* __restrict W, const float* __restrict scale, const float* __restrict x,
                     float* __restrict y, std::size_t m, std::size_t n) {
    // 8 partial sums per row so the reduction can vectorize without -ffast-math
    for (std::size_t r = 0; r < m; ++r) {
        const signed char* __restrict w = W + r * n;
        float s[8] = {0};
        std::size_t k = 0;
        for (; k + 8 <= n; k += 8)
            for (int j = 0; j < 8; ++j) s[j] += static_cast<float>(w[k + j]) * x[k + j];
        float acc = 0;
        for (int j = 0; j < 8; ++j) acc += s[j];
        for (; k < n; ++k) acc += static_cast<float>(w[k]) * x[k];
        y[r] = acc * scale[r];
    }
}

void gemv_q8_mt(const signed char* W, const float* scale, const float* x, float* y, std::size_t m, std::size_t n,
                int threads, bool use_neon) {
    parallel_for(m, threads, [&](std::size_t lo, std::size_t hi) {
        if (!(use_neon && gemv_q8_neon(W + lo * n, scale + lo, x, y + lo, hi - lo, n)))
            gemv_q8_autovec(W + lo * n, scale + lo, x, y + lo, hi - lo, n);
    });
}

float bw_scale(const float* a, float* c, std::size_t n, int threads) {
    parallel_for(n, threads, [&](std::size_t lo, std::size_t hi) {
        const float* __restrict aa = a + lo;
        float* __restrict cc = c + lo;
        for (std::size_t i = 0; i < hi - lo; ++i) cc[i] = 3.0f * aa[i];
    });
    return n ? c[n / 2] : 0.0f;
}

float bw_read(const float* a, std::size_t n, int threads) {
    std::vector<float> part(std::max(1, threads), 0.0f);
    std::size_t chunk = (n + part.size() - 1) / part.size();
    parallel_for(part.size(), threads, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t t = lo; t < hi; ++t) {
            std::size_t b = t * chunk, e = std::min(n, b + chunk);
            float s[16] = {0};                      // 16 independent partial sums: vectorizable without -ffast-math
            std::size_t i = b;
            for (; i + 16 <= e; i += 16)
                for (int k = 0; k < 16; ++k) s[k] += a[i + k];
            float tot = 0;
            for (int k = 0; k < 16; ++k) tot += s[k];
            for (; i < e; ++i) tot += a[i];
            part[t] = tot;
        }
    });
    float tot = 0;
    for (float v : part) tot += v;
    return tot;
}

}  // namespace cb
