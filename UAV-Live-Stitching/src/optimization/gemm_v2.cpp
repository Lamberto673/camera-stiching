#include "optimization/gemm.h"

#include <immintrin.h>

namespace gemm {

namespace {

// Horizontal sum of an 8-lane __m256.
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

} // namespace

void gemm_nt_v2(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K) {
    // V2: AVX2 SIMD. Vectorizes the reduction over k (the only dimension that
    // is contiguous for both A and B) using 8-wide fused multiply-add.
    const std::size_t kvec = K / 8;

    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        for (std::size_t j = 0; j < N; ++j) {
            const float* b = B + j * K;
            __m256 acc = _mm256_setzero_ps();
            for (std::size_t k = 0; k < kvec; ++k) {
                const __m256 av = _mm256_loadu_ps(a + k * 8);
                const __m256 bv = _mm256_loadu_ps(b + k * 8);
                acc = _mm256_fmadd_ps(av, bv, acc);
            }
            float sum = hsum256(acc);
            for (std::size_t k = kvec * 8; k < K; ++k) {
                sum += a[k] * b[k];
            }
            S[i * N + j] = sum;
        }
    }
}

} // namespace gemm
