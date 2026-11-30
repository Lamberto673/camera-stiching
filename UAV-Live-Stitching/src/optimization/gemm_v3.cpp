#include "optimization/gemm.h"

#include <cstddef>
#include <immintrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gemm {

namespace {

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

} // namespace

void set_num_threads(int n) {
#ifdef _OPENMP
    if (n > 0) {
        omp_set_num_threads(n);
    }
#else
    (void)n;
#endif
}

void gemm_nt_v3(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K) {
    // V3: V2 (AVX2) + OpenMP. Parallelize independent output rows with static
    // scheduling (uniform GEMM workload). Avoid nested parallelism.
    const std::size_t kvec = K / 8;

    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(M); ++i) {
        const float* a = A + static_cast<std::size_t>(i) * K;
        for (std::size_t j = 0; j < N; ++j) {
            const float* b = B + j * K;
            __m256 acc = _mm256_setzero_ps();
            for (std::size_t k = 0; k < kvec; ++k) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k * 8),
                                      _mm256_loadu_ps(b + k * 8), acc);
            }
            float sum = hsum256(acc);
            for (std::size_t k = kvec * 8; k < K; ++k) {
                sum += a[k] * b[k];
            }
            S[static_cast<std::size_t>(i) * N + j] = sum;
        }
    }
}

} // namespace gemm
