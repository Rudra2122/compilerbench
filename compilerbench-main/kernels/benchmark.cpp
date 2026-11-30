// Kernel benchmark with a matched bandwidth baseline. Prints one JSON object.
//
//   ./cb_kernel_bench [--threads N] [--reps R]
//
// Baseline rule: every kernel result is compared with a bandwidth probe that has
//   * the same working-set size in bytes (so cache residency is the same),
//   * the same number and direction of memory streams (read+write for bias_relu6 ->
//     bw_scale; read-only for sgemv's matrix -> bw_read),
//   * the same thread count,
//   * the same compiler flags (both live in the -O3 library).
// "pct_of_matched_bw" is therefore "fraction of what simple streaming achieves for
// this exact footprint on this machine", not a fraction of a datasheet peak.
// Earlier versions of this file compared against a single-threaded -O2 triad at a
// fixed size and reported >100% numbers; that baseline was wrong, not the kernels fast.
//
// Roofline: attainable = min(peak_compute, bandwidth * I). Arithmetic intensity I is
// printed per kernel; both are far below 1 flop/byte, so they are bandwidth-bound and
// the matched-bandwidth percentage is the meaningful efficiency.
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "kernels.h"

using clk = std::chrono::steady_clock;

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static double time_ns(const std::function<void()>& f, int reps) {
    for (int i = 0; i < 3; ++i) f();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        auto a = clk::now(); f(); auto b = clk::now();
        t.push_back(std::chrono::duration<double, std::nano>(b - a).count());
    }
    return median(t);
}

static volatile float g_sink = 0;

static double scale_gbs(size_t bytes, int threads, int reps) {     // bytes = read + write
    size_t n = std::max<size_t>(1, bytes / (2 * sizeof(float)));
    std::vector<float> a(n, 1.0f), c(n);
    double ns = time_ns([&] { g_sink = g_sink + cb::bw_scale(a.data(), c.data(), n, threads); }, reps);
    return 2.0 * n * sizeof(float) / ns;
}

static double read_gbs(size_t bytes, int threads, int reps) {
    size_t n = std::max<size_t>(1, bytes / sizeof(float));
    std::vector<float> a(n, 1.0f);
    double ns = time_ns([&] { g_sink = g_sink + cb::bw_read(a.data(), n, threads); }, reps);
    return n * sizeof(float) / ns;
}

int main(int argc, char** argv) {
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int reps = 50;
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
    }
    std::printf("{\n  \"neon_available\": %s,\n  \"threads\": %d,\n  \"reps\": %d,\n", cb::have_neon() ? "true" : "false",
                threads, reps);
    std::printf("  \"baseline\": \"matched working set, streams and threads (bw_scale / bw_read)\",\n");

    struct Shape { const char* name; size_t c, hw; };
    Shape shapes[] = {{"mnv2_576x14x14", 576, 14 * 14}, {"mnv2_96x112x112", 96, 112 * 112}, {"large_64MB", 256, 65536}};
    std::printf("  \"bias_relu6\": [\n");
    for (size_t s = 0; s < 3; ++s) {
        auto sh = shapes[s];
        size_t n = sh.c * sh.hw;
        std::vector<float> x(n), y(n), bias(sh.c, 0.1f);
        for (size_t i = 0; i < n; ++i) x[i] = float(i % 13) - 3.0f;
        double bytes = 2.0 * n * sizeof(float);
        double bw1 = scale_gbs(size_t(bytes), 1, reps), bwN = scale_gbs(size_t(bytes), threads, reps);
        auto run = [&](const char* v, int thr, std::function<bool()> f, bool last) {
            bool ok = true;
            double ns = time_ns([&] { ok = f(); }, reps);
            double post = scale_gbs(size_t(bytes), thr, reps);            // probe again after the kernel
            double pre = thr == 1 ? bw1 : bwN;
            double base = std::max(pre, post);                              // best sustainable for this footprint
            double probe_spread = std::abs(pre - post) / base;
            std::printf("    {\"shape\": \"%s\", \"bytes\": %.0f, \"variant\": \"%s\", \"threads\": %d, \"available\": %s, "
                        "\"us\": %.2f, \"gbs\": %.2f, \"matched_bw_gbs\": %.2f, \"pct_of_matched_bw\": %.1f, "
                        "\"flop_per_byte\": %.3f, \"probe_spread\": %.3f}%s\n", sh.name, bytes, v, thr, ok ? "true" : "false", ns / 1e3,
                        ok ? bytes / ns : 0.0, base, ok ? 100 * (bytes / ns) / base : 0.0, 2.0 * n / bytes,
                        probe_spread, last && s == 2 ? "" : ",");
        };
        run("scalar", 1, [&] { cb::bias_relu6_scalar(x.data(), bias.data(), y.data(), sh.c, sh.hw); return true; }, false);
        run("autovec", 1, [&] { cb::bias_relu6_autovec(x.data(), bias.data(), y.data(), sh.c, sh.hw); return true; }, false);
        run("unrolled", 1, [&] { cb::bias_relu6_unrolled(x.data(), bias.data(), y.data(), sh.c, sh.hw); return true; }, false);
        run("neon", 1, [&] { return cb::bias_relu6_neon(x.data(), bias.data(), y.data(), sh.c, sh.hw); }, false);
        run("mt", threads, [&] { cb::bias_relu6_mt(x.data(), bias.data(), y.data(), sh.c, sh.hw, threads); return true; }, true);
    }
    std::printf("  ],\n  \"sgemv\": [\n");
    struct G { const char* name; size_t m, n; };
    G gs[] = {{"mnv2_classifier_1000x1280", 1000, 1280}, {"large_8192x8192", 8192, 8192}};
    for (size_t s = 0; s < 2; ++s) {
        auto g = gs[s];
        std::vector<float> A(g.m * g.n, 0.5f), x(g.n, 0.25f), y(g.m);
        double bytes = (double(g.m) * g.n + g.n + g.m) * sizeof(float);
        double bw1 = read_gbs(size_t(bytes), 1, reps), bwN = read_gbs(size_t(bytes), threads, reps);
        auto run = [&](const char* v, int thr, std::function<bool()> f, bool last) {
            bool ok = true;
            double ns = time_ns([&] { ok = f(); }, reps);
            double post = read_gbs(size_t(bytes), thr, reps);            // probe again after the kernel
            double pre = thr == 1 ? bw1 : bwN;
            double base = std::max(pre, post);                              // best sustainable for this footprint
            double probe_spread = std::abs(pre - post) / base;
            std::printf("    {\"shape\": \"%s\", \"bytes\": %.0f, \"variant\": \"%s\", \"threads\": %d, \"available\": %s, "
                        "\"us\": %.2f, \"gbs\": %.2f, \"gflops\": %.2f, \"matched_bw_gbs\": %.2f, "
                        "\"pct_of_matched_bw\": %.1f, \"flop_per_byte\": %.3f, \"probe_spread\": %.3f}%s\n", g.name, bytes, v, thr,
                        ok ? "true" : "false", ns / 1e3, ok ? bytes / ns : 0.0, ok ? 2.0 * g.m * g.n / ns : 0.0, base,
                        ok ? 100 * (bytes / ns) / base : 0.0, 2.0 * g.m * g.n / bytes, probe_spread, last && s == 1 ? "" : ",");
        };
        run("scalar", 1, [&] { cb::sgemv_scalar(A.data(), x.data(), y.data(), g.m, g.n); return true; }, false);
        run("autovec", 1, [&] { cb::sgemv_autovec(A.data(), x.data(), y.data(), g.m, g.n); return true; }, false);
        run("tiled", 1, [&] { cb::sgemv_tiled(A.data(), x.data(), y.data(), g.m, g.n); return true; }, false);
        run("neon", 1, [&] { return cb::sgemv_neon(A.data(), x.data(), y.data(), g.m, g.n); }, false);
        run("mt", threads, [&] { cb::sgemv_mt(A.data(), x.data(), y.data(), g.m, g.n, threads); return true; }, true);
    }
    std::printf("  ]\n}\n");
    return 0;
}
