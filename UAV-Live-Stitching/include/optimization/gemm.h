#pragma once

#include <cstddef>

// Custom floating-point GEMM used for descriptor matching.
//
// For two descriptor matrices A (M x K) and B (N x K) the matcher needs
//     S = A * B^T
// and then squared Euclidean distances
//     D2(i,j) = ||A_i||^2 + ||B_j||^2 - 2*S(i,j).
//
// Optimization versions (identical mathematics, different implementation):
//   V0  i-j-k scalar        (baseline)
//   V1  i-k-j scalar        (loop reordering for cache locality)
//   V2  AVX2 SIMD           (8-wide FMA over the reduction dimension)
//   V3  AVX2 SIMD + OpenMP  (static scheduling over output rows)

namespace gemm {

enum class Version { V0 = 0, V1 = 1, V2 = 2, V3 = 3 };

const char* version_name(Version v);

// Runtime CPU feature check. V2/V3 require AVX2; gemm_nt() falls back to a
// scalar kernel when AVX2 is unavailable.
bool cpu_supports_avx2();

// S = A * B^T
//   A : row-major, M x K
//   B : row-major, N x K
//   S : row-major, M x N   (caller allocates M*N floats)
void gemm_nt(const float* A, const float* B, float* S,
             std::size_t M, std::size_t N, std::size_t K, Version v);

// Individual kernels (exposed for precise benchmarking and tests).
void gemm_nt_v0(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K);
void gemm_nt_v1(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K);
void gemm_nt_v2(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K);
void gemm_nt_v3(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K);

// D2(i,j) = ||A_i||^2 + ||B_j||^2 - 2*S(i,j) using the selected GEMM version.
void squared_l2_distance(const float* A, const float* B, float* D2,
                         std::size_t M, std::size_t N, std::size_t K, Version v);

// Set the OpenMP thread count used by V3 (n <= 0 -> OpenMP default).
void set_num_threads(int n);

} // namespace gemm
