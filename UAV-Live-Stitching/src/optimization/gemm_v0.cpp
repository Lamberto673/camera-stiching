#include "optimization/gemm.h"

namespace gemm {

void gemm_v0(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K) {
    // V0 baseline: conventional i-j-k triple loop on Bt (K x N).
    //     S(i,j) = sum_k A(i,k) * Bt(k,j)
    // The inner k loop walks down a COLUMN of Bt: Bt[k*N + j] has stride N,
    // so every iteration touches a new cache line (cache-hostile).
    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        for (std::size_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                acc += a[k] * Bt[k * N + j];
            }
            S[i * N + j] = acc;
        }
    }
}

} // namespace gemm
