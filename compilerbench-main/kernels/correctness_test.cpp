// Correctness of every kernel variant against the scalar reference.
// Cases: empty, size 1, odd sizes and non-multiples of the vector width (1..37), large buffers,
// unaligned pointers (offset by one float), boundary values (exactly 0, exactly 6, -0, +-inf, NaN),
// many threads on few channels.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include "kernels.h"

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static bool same(float a, float b, float tol) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    if (std::isinf(a) || std::isinf(b)) return a == b;
    return std::fabs(a - b) <= tol * (1.0f + std::fabs(b));
}

using Relu = std::function<void(const float*, const float*, float*, size_t, size_t)>;
using Gemv = std::function<void(const float*, const float*, float*, size_t, size_t)>;

static void test_relu(const char* name, Relu f, size_t C, size_t HW, size_t offset, bool special) {
    std::mt19937 rng(static_cast<unsigned>(C * 131 + HW));
    std::normal_distribution<float> nd(2.0f, 4.0f);
    std::vector<float> xb(C * HW + offset + 1), bias(C + 1), yr(C * HW + 1), yb(C * HW + offset + 1, -999.f);
    float* x = xb.data() + offset;
    float* y = yb.data() + offset;
    for (size_t i = 0; i < C * HW; ++i) x[i] = nd(rng);
    for (size_t c = 0; c < C; ++c) bias[c] = nd(rng) * 0.1f;
    if (special && C * HW >= 8) {
        const float inf = std::numeric_limits<float>::infinity();
        float vals[] = {0.0f, 6.0f, -0.0f, inf, -inf, std::nanf(""), 5.9999995f, -1e-30f};
        for (size_t c = 0; c < C; ++c) bias[c] = 0.0f;
        for (int k = 0; k < 8; ++k) x[k] = vals[k];
    }
    cb::bias_relu6_scalar(x, bias.data(), yr.data(), C, HW);
    f(x, bias.data(), y, C, HW);
    for (size_t i = 0; i < C * HW; ++i)
        if (!same(y[i], yr[i], 0.0f)) { CHECK(false, "%s C=%zu HW=%zu off=%zu i=%zu got=%g want=%g", name, C, HW, offset, i, y[i], yr[i]); return; }
    CHECK(yb[offset + C * HW] == -999.f, "%s wrote past the end", name);
    for (size_t i = 0; i < C * HW; ++i) if (!std::isnan(yr[i])) CHECK(yr[i] >= 0.f && yr[i] <= 6.f, "range");
}

static void test_gemv(const char* name, Gemv f, size_t M, size_t N, size_t offset) {
    std::mt19937 rng(static_cast<unsigned>(M * 7 + N));
    std::uniform_real_distribution<float> ud(-1, 1);
    std::vector<float> Ab(M * N + offset + 1), xb(N + offset + 1), yr(M + 1), yb(M + offset + 1, -999.f);
    float *A = Ab.data() + offset, *x = xb.data() + offset, *y = yb.data() + offset;
    for (size_t i = 0; i < M * N; ++i) A[i] = ud(rng);
    for (size_t i = 0; i < N; ++i) x[i] = ud(rng);
    // double-precision reference, so the tolerance reflects float reassociation, not a biased baseline
    for (size_t r = 0; r < M; ++r) { double s = 0; for (size_t k = 0; k < N; ++k) s += double(A[r * N + k]) * x[k]; yr[r] = float(s); }
    f(A, x, y, M, N);
    const float tol = 1e-5f * std::sqrt(float(N) + 1);
    for (size_t r = 0; r < M; ++r)
        if (!same(y[r], yr[r], tol)) { CHECK(false, "%s M=%zu N=%zu off=%zu r=%zu got=%g want=%g", name, M, N, offset, r, y[r], yr[r]); return; }
    CHECK(yb[offset + M] == -999.f, "%s wrote past the end", name);
}

static void test_gemv_q8(const char* name, int variant, size_t M, size_t N, size_t offset) {
    std::mt19937 rng(static_cast<unsigned>(M * 13 + N));
    std::uniform_int_distribution<int> qd(-128, 127);
    std::uniform_real_distribution<float> ud(-1, 1);
    std::vector<signed char> Wb(M * N + offset + 1);
    std::vector<float> sb(M + 1), xb(N + offset + 1), yb(M + offset + 1, -999.f);
    signed char* W = Wb.data() + offset;
    float *x = xb.data() + offset, *y = yb.data() + offset;
    for (size_t i = 0; i < M * N; ++i) W[i] = static_cast<signed char>(qd(rng));
    for (size_t i = 0; i < N; ++i) x[i] = ud(rng);
    for (size_t r = 0; r < M; ++r) sb[r] = 0.001f * (1 + r % 7);
    if (variant == 0) cb::gemv_q8_autovec(W, sb.data(), x, y, M, N);
    else if (variant == 1) cb::gemv_q8_neon(W, sb.data(), x, y, M, N);
    else cb::gemv_q8_mt(W, sb.data(), x, y, M, N, variant, true);
    for (size_t r = 0; r < M; ++r) {
        double s = 0;
        for (size_t k = 0; k < N; ++k) s += double(W[r * N + k]) * x[k];
        float want = float(s * sb[r]);
        if (!same(y[r], want, 1e-5f * std::sqrt(float(N) + 1) * 128)) {
            CHECK(false, "%s M=%zu N=%zu off=%zu r=%zu got=%g want=%g", name, M, N, offset, r, y[r], want);
            return;
        }
    }
    CHECK(yb[offset + M] == -999.f, "%s wrote past the end", name);
}

int main() {
    std::vector<std::pair<const char*, Relu>> relus = {
        {"relu_autovec", cb::bias_relu6_autovec},
        {"relu_unrolled", cb::bias_relu6_unrolled},
        {"relu_mt1", [](auto x, auto b, auto y, auto c, auto h) { cb::bias_relu6_mt(x, b, y, c, h, 1); }},
        {"relu_mt8", [](auto x, auto b, auto y, auto c, auto h) { cb::bias_relu6_mt(x, b, y, c, h, 8); }},
    };
    std::vector<std::pair<const char*, Gemv>> gemvs = {
        {"gemv_scalar", cb::sgemv_scalar}, {"gemv_autovec", cb::sgemv_autovec}, {"gemv_tiled", cb::sgemv_tiled},
        {"gemv_mt1", [](auto A, auto x, auto y, auto m, auto n) { cb::sgemv_mt(A, x, y, m, n, 1); }},
        {"gemv_mt8", [](auto A, auto x, auto y, auto m, auto n) { cb::sgemv_mt(A, x, y, m, n, 8); }},
    };
    if (cb::have_neon()) {
        relus.push_back({"relu_neon", [](auto x, auto b, auto y, auto c, auto h) { cb::bias_relu6_neon(x, b, y, c, h); }});
        gemvs.push_back({"gemv_neon", [](auto A, auto x, auto y, auto m, auto n) { cb::sgemv_neon(A, x, y, m, n); }});
    }
    size_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 33, 37, 49, 196, 3136};
    int cases = 0;
    for (auto& [name, f] : relus) {
        for (size_t hw : sizes)
            for (size_t c : {size_t(0), size_t(1), size_t(3), size_t(32)})
                for (size_t off : {size_t(0), size_t(1)}) { test_relu(name, f, c, hw, off, false); ++cases; }
        test_relu(name, f, 1, 64, 0, true); test_relu(name, f, 2, 9, 1, true);
        test_relu(name, f, 96, 112 * 112, 0, false);      // MobileNetV2 stage-1 activation, ~4.8 MB
        cases += 3;
    }
    for (auto& [name, f] : gemvs) {
        for (size_t m : {size_t(0), size_t(1), size_t(3), size_t(4), size_t(5), size_t(17)})
            for (size_t n : sizes)
                for (size_t off : {size_t(0), size_t(1)}) { test_gemv(name, f, m, n, off); ++cases; }
        test_gemv(name, f, 1000, 1280, 0); ++cases;            // MobileNetV2 classifier
    }
    std::vector<std::pair<const char*, int>> q8 = {{"q8_autovec", 0}, {"q8_mt3", 3}, {"q8_mt8", 8}};
    if (cb::have_neon()) q8.push_back({"q8_neon", 1});
    for (auto& [name, v] : q8) {
        for (size_t m : {size_t(0), size_t(1), size_t(5), size_t(17)})
            for (size_t n : sizes)
                for (size_t off : {size_t(0), size_t(1)}) { test_gemv_q8(name, v, m, n, off); ++cases; }
        test_gemv_q8(name, v, 64, 4096, 0); ++cases;
    }
    std::printf("neon=%d variants relu=%zu gemv=%zu cases=%d failures=%d\n", cb::have_neon(), relus.size(), gemvs.size(),
                cases, failures);
    return failures ? 1 : 0;
}
