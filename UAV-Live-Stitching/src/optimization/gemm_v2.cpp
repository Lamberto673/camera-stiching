#include "optimization/gemm.h"

#include <immintrin.h>

namespace gemm {

void gemm_v2(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K) {
    // V2: V1 (i-k-j) + AVX2 SIMD. Only change vs V1: the stride-1 inner j loop
    // is processed 8 floats at a time with fused multiply-add:
    //     S[i, j:j+8] += A[i,k] * Bt[k, j:j+8]
    // This file is compiled with -mavx2 -mfma; gemm() only calls it after the
    // runtime cpu_supports_avx2() check.
    const std::size_t nvec = N - (N % 8);

    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        float* s = S + i * N;
        for (std::size_t j = 0; j < N; ++j) s[j] = 0.0f;
        for (std::size_t k = 0; k < K; ++k) {
            const __m256 av = _mm256_set1_ps(a[k]);
            const float* b = Bt + k * N;
            std::size_t j = 0;
            for (; j < nvec; j += 8) {
                const __m256 sv = _mm256_loadu_ps(s + j);
                const __m256 bv = _mm256_loadu_ps(b + j);
                _mm256_storeu_ps(s + j, _mm256_fmadd_ps(av, bv, sv));
            }
            for (; j < N; ++j) {          // scalar tail (N not a multiple of 8)
                s[j] += a[k] * b[j];
            }
        }
    }
}

} // namespace gemm
