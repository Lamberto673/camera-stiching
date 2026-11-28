#include "optimization/gemm.h"

#include <cstddef>
#include <immintrin.h>

namespace gemm {

void gemm_v3(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K) {
    // V3: V2 (i-k-j + AVX2/FMA) + OpenMP. Only change vs V2: output rows i are
    // independent, so they are split across threads with static scheduling
    // (uniform work per row). No nested parallelism: if this is called from
    // inside another parallel region it runs with one thread.
    // This file is compiled with -mavx2 -mfma -fopenmp.
    const std::size_t nvec = N - (N % 8);

    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(M); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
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
            for (; j < N; ++j) {
                s[j] += a[k] * b[j];
            }
        }
    }
}

} // namespace gemm
