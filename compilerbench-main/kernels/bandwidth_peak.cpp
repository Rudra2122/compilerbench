// Measured sustained memory bandwidth, and the LLM-decode GEMV against it. Prints JSON.
//
//   ./cb_bandwidth_peak [--mib 1024] [--reps 10] [--theoretical-gbs 102.4]
//
// "Peak" here is the best sustained bandwidth simple streaming code reaches on this
// machine: read (16 independent partial sums), copy, and scale (1 read + 1 write
// stream), each swept over 1..N threads on buffers far larger than the last-level
// cache, best median over repetitions. The datasheet number (LPDDR5-6400 on a
// 128-bit bus is 102.4 GB/s for the M3) is printed separately as "theoretical" when
// given; it is never used as the denominator of a claim without saying so.
//
// The GEMV (int8 weights, fp32 activations, per-row scale) mimics one LLM decode
// step: every weight byte is read once per token. Its % of measured read peak is
// the kernel's efficiency. Shapes: a 4096x4096 projection, a 4096x11008 MLP, and a
// 32000x4096 vocabulary head.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "kernels.h"

using clk = std::chrono::steady_clock;
static volatile float g_sink = 0;

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static double time_ns(const std::function<void()>& f, int reps) {
    f();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        auto a = clk::now(); f(); auto b = clk::now();
        t.push_back(std::chrono::duration<double, std::nano>(b - a).count());
    }
    return median(t);
}

int main(int argc, char** argv) {
    size_t mib = 1024;
    int reps = 10;
    double theoretical = 0;
    int max_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--mib")) mib = std::strtoull(argv[i + 1], nullptr, 10);
        if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
        if (!std::strcmp(argv[i], "--theoretical-gbs")) theoretical = std::atof(argv[i + 1]);
        if (!std::strcmp(argv[i], "--max-threads")) max_threads = std::atoi(argv[i + 1]);
    }
    const size_t n = mib * 1024 * 1024 / sizeof(float) / 2;   // two arrays of mib/2 each
    std::vector<float> a(n, 1.0f), c(n, 0.0f);
    std::printf("{\n  \"buffer_mib\": %zu,\n  \"reps\": %d,\n  \"neon_available\": %s,\n  \"sweep\": [\n", mib, reps,
                cb::have_neon() ? "true" : "false");
    double best_read = 0, best_copy = 0, best_scale = 0;
    int best_read_t = 0;
    bool first = true;
    for (int t = 1; t <= max_threads; ++t) {
        double r = n * sizeof(float) / time_ns([&] { g_sink = g_sink + cb::bw_read(a.data(), n, t); }, reps);
        double s = 2.0 * n * sizeof(float) / time_ns([&] { g_sink = g_sink + cb::bw_scale(a.data(), c.data(), n, t); }, reps);
        double cp = 2.0 * n * sizeof(float) / time_ns([&] {
            std::vector<std::thread> th;
            size_t chunk = (n + t - 1) / t;
            for (int k = 0; k < t; ++k) {
                size_t lo = k * chunk, hi = std::min(n, lo + chunk);
                if (lo < hi) th.emplace_back([&, lo, hi] { std::memcpy(c.data() + lo, a.data() + lo, (hi - lo) * sizeof(float)); });
            }
            for (auto& x : th) x.join();
            g_sink = g_sink + c[n / 2];
        }, reps);
        if (r > best_read) { best_read = r; best_read_t = t; }
        best_copy = std::max(best_copy, cp);
        best_scale = std::max(best_scale, s);
        std::printf("%s    {\"threads\": %d, \"read_gbs\": %.2f, \"copy_gbs\": %.2f, \"scale_gbs\": %.2f}",
                    first ? "" : ",\n", t, r, cp, s);
        first = false;
    }
    std::printf("\n  ],\n  \"measured_peak_gbs\": {\"read\": %.2f, \"read_threads\": %d, \"copy\": %.2f, \"scale\": %.2f},\n",
                best_read, best_read_t, best_copy, best_scale);
    if (theoretical > 0)
        std::printf("  \"theoretical_gbs\": %.2f,\n  \"measured_read_pct_of_theoretical\": %.1f,\n", theoretical,
                    100 * best_read / theoretical);

    struct G { const char* name; size_t m, k; };
    G gs[] = {{"proj_4096x4096", 4096, 4096}, {"mlp_4096x11008", 11008, 4096}, {"vocab_32000x4096", 32000, 4096}};
    std::printf("  \"gemv_q8\": [\n");
    for (size_t g = 0; g < 3; ++g) {
        auto sh = gs[g];
        std::vector<signed char> W(sh.m * sh.k);
        for (size_t i = 0; i < W.size(); ++i) W[i] = static_cast<signed char>((i * 2654435761u) >> 24);
        std::vector<float> scale(sh.m, 0.01f), x(sh.k, 0.5f), y(sh.m);
        double bytes = double(sh.m) * sh.k + 4.0 * sh.k + 8.0 * sh.m;
        struct V { const char* name; int threads; std::function<void()> f; };
        std::vector<V> vs = {
            {"scalar", 1, [&] { cb::gemv_q8_scalar(W.data(), scale.data(), x.data(), y.data(), sh.m, sh.k); }},
            {"autovec", 1, [&] { cb::gemv_q8_autovec(W.data(), scale.data(), x.data(), y.data(), sh.m, sh.k); }},
        };
        if (cb::have_neon())
            vs.push_back({"neon", 1, [&] { cb::gemv_q8_neon(W.data(), scale.data(), x.data(), y.data(), sh.m, sh.k); }});
        for (int t = 2; t <= max_threads; t *= 2)
            vs.push_back({cb::have_neon() ? "neon_mt" : "autovec_mt", t,
                          [&, t] { cb::gemv_q8_mt(W.data(), scale.data(), x.data(), y.data(), sh.m, sh.k, t, true); }});
        if ((max_threads & (max_threads - 1)) != 0)
            vs.push_back({cb::have_neon() ? "neon_mt" : "autovec_mt", max_threads,
                          [&] { cb::gemv_q8_mt(W.data(), scale.data(), x.data(), y.data(), sh.m, sh.k, max_threads, true); }});
        for (size_t i = 0; i < vs.size(); ++i) {
            double ns = time_ns(vs[i].f, reps);
            double gbs = bytes / ns;
            std::printf("    {\"shape\": \"%s\", \"variant\": \"%s\", \"threads\": %d, \"mib\": %.1f, \"us\": %.1f, "
                        "\"gbs\": %.2f, \"pct_of_measured_read_peak\": %.1f, \"pct_of_theoretical\": %s}%s\n",
                        sh.name, vs[i].name, vs[i].threads, bytes / 1048576.0, ns / 1e3, gbs, 100 * gbs / best_read,
                        theoretical > 0 ? std::to_string(100 * gbs / theoretical).c_str() : "null",
                        (g == 2 && i + 1 == vs.size()) ? "" : ",");
        }
    }
    std::printf("  ]\n}\n");
    return 0;
}
