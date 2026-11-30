#include "optimization/gemm.h"

namespace gemm {

void gemm_nt_v0(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K) {
    // V0 baseline: conventional i-j-k triple loop.
    // S(i,j) = sum_k A(i,k) * B(j,k)
    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        for (std::size_t j = 0; j < N; ++j) {
            const float* b = B + j * K;
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                acc += a[k] * b[k];
            }
            S[i * N + j] = acc;
        }
    }
}

} // namespace gemm
