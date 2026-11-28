#pragma once

#include <cstddef>

// Custom floating-point GEMM used for descriptor matching.
//
// For two descriptor matrices A (M x K) and B (N x K) the matcher needs
//     S = A * B^T
// and then squared Euclidean distances
//     D2(i,j) = ||A_i||^2 + ||B_j||^2 - 2*S(i,j).
//
// B is first transposed ONCE into Bt (K x N, row-major), outside the GEMM and
// timed separately. Every kernel then computes S = A * Bt with the SAME data
// layout, so the four versions differ in exactly one technique each:
//
//   V0  i-j-k scalar          inner k loop reads Bt[k*N + j]  -> stride N (cache-hostile baseline)
//   V1  i-k-j scalar          inner j loop reads Bt[k*N + j]  -> stride 1 (loop reordering only)
//   V2  i-k-j + AVX2/FMA      V1 with the j loop vectorized 8-wide (SIMD only)
//   V3  i-k-j + AVX2/FMA + OpenMP over output rows i, schedule(static) (threads only)
//
// V0/V1 are compiled with -fno-tree-vectorize so the compiler does not add
// SIMD on its own; only the V2/V3 translation units get -mavx2 -mfma.

namespace gemm {

enum class Version { V0 = 0, V1 = 1, V2 = 2, V3 = 3 };

const char* version_name(Version v);

// Runtime CPU feature check. V2/V3 require AVX2 + FMA; gemm() falls back to
// the V1 kernel when they are unavailable (the result is still correct, but
// V2/V3 timings are then meaningless -- callers should report it).
// Returns false if the CPU lacks AVX2/FMA OR UAV_DISABLE_AVX2=1 is set.
bool cpu_supports_avx2();
bool cpu_has_avx2_fma();        // hardware only (ignores the env override)
bool avx2_disabled_by_env();    // UAV_DISABLE_AVX2 set to a non-"0" value

// Bt = B^T.  B: N x K row-major  ->  Bt: K x N row-major (caller allocates K*N).
void transpose(const float* B, float* Bt, std::size_t N, std::size_t K);

// S = A * Bt
//   A  : row-major, M x K
//   Bt : row-major, K x N   (already transposed)
//   S  : row-major, M x N   (caller allocates M*N floats)
void gemm(const float* A, const float* Bt, float* S,
          std::size_t M, std::size_t N, std::size_t K, Version v);

// Individual kernels (same contract as gemm(); exposed for benchmarks/tests).
// gemm_v2/gemm_v3 must only be called when cpu_supports_avx2() is true.
void gemm_v0(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K);
void gemm_v1(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K);
void gemm_v2(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K);
void gemm_v3(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K);

// Convenience: S = A * B^T with B in its natural N x K layout. Allocates a
// temporary Bt, transposes, and calls gemm().
void gemm_nt(const float* A, const float* B, float* S,
             std::size_t M, std::size_t N, std::size_t K, Version v);

// Per-stage timing of squared_l2_distance() (milliseconds).
struct DistanceTiming {
    double transpose_ms = 0.0;  // B -> Bt
    double gemm_ms      = 0.0;  // S = A * Bt  (the optimized kernel)
    double epilogue_ms  = 0.0;  // row norms + D2 = |a|^2 + |b|^2 - 2S (scalar, same for all versions)
};

// D2(i,j) = ||A_i||^2 + ||B_j||^2 - 2*S(i,j) using the selected GEMM version.
// A: M x K, B: N x K (natural layout). If `timing` is non-null it is filled.
void squared_l2_distance(const float* A, const float* B, float* D2,
                         std::size_t M, std::size_t N, std::size_t K, Version v,
                         DistanceTiming* timing = nullptr);

// Set the OpenMP thread count used by V3 (n <= 0 -> OpenMP default).
void set_num_threads(int n);
// Thread count V3 will use for its next parallel region.
int  max_threads();

} // namespace gemm
