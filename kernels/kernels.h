// CompilerBench hand-written kernels.
//
// Two memory-bound kernels whose every optimization decision is ours:
//   bias_relu6 : y[i] = clamp(x[i] + b[c(i)], 0, 6)       (fused bias + ReLU6 epilogue, NCHW, per-channel bias)
//   sgemv      : y = A x,  A row-major M x N, fp32         (classifier head / matrix-vector)
//
// Variants (same signature, same results up to float reassociation in sgemv):
//   *_scalar    plain loops, compiled with auto-vectorization disabled (the baseline)
//   *_autovec   identical source, compiler free to vectorize (-O3)
//   *_neon      explicit ARM NEON intrinsics (compiled only when __ARM_NEON is defined)
//   *_unrolled  4x unrolled scalar
//   sgemv_tiled register-blocked: 4 rows at a time share each load of x
//   *_mt        std::thread split over channels / rows
//
// NaN semantics (tested): bias_relu6 propagates NaN on every variant. std::min/max
// and vminq/vmaxq differ on NaN, so the code uses explicit comparisons that keep NaN.
#pragma once
#include <cstddef>

namespace cb {

void bias_relu6_scalar(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw);
void bias_relu6_autovec(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw);
void bias_relu6_unrolled(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw);
void bias_relu6_mt(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw, int threads);
bool bias_relu6_neon(const float* x, const float* bias, float* y, std::size_t channels, std::size_t hw);  // false if unavailable

void sgemv_scalar(const float* A, const float* x, float* y, std::size_t m, std::size_t n);
void sgemv_autovec(const float* A, const float* x, float* y, std::size_t m, std::size_t n);
void sgemv_tiled(const float* A, const float* x, float* y, std::size_t m, std::size_t n);
void sgemv_mt(const float* A, const float* x, float* y, std::size_t m, std::size_t n, int threads);
bool sgemv_neon(const float* A, const float* x, float* y, std::size_t m, std::size_t n);

bool have_neon();

// LLM-decode-style weight-only int8 GEMV: y[r] = scale[r] * sum_k W[r,k] * x[k]
// (int8 weights, fp32 activations, per-row scale). Decode reads every weight once per
// token, so this kernel is bound by memory bandwidth; its GB/s against the measured
// sustained peak is the number that says how good it is.
void gemv_q8_scalar(const signed char* W, const float* scale, const float* x, float* y, std::size_t m, std::size_t n);
void gemv_q8_autovec(const signed char* W, const float* scale, const float* x, float* y, std::size_t m, std::size_t n);
bool gemv_q8_neon(const signed char* W, const float* scale, const float* x, float* y, std::size_t m, std::size_t n);
void gemv_q8_mt(const signed char* W, const float* scale, const float* x, float* y, std::size_t m, std::size_t n,
                int threads, bool use_neon);

// Bandwidth probes, compiled with the same flags as the fast kernels. Each returns a value
// derived from the data so the compiler cannot delete the loop.
//   bw_scale : c[i] = 3 * a[i]        (1 read stream + 1 write stream, same as bias_relu6)
//   bw_read  : sum(a)                 (1 read stream, same as the A matrix in sgemv)
float bw_scale(const float* a, float* c, std::size_t n, int threads);
float bw_read(const float* a, std::size_t n, int threads);

}  // namespace cb
