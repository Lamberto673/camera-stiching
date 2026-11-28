#include "optimization/gemm.h"

namespace gemm {

void gemm_v1(const float* A, const float* Bt, float* S,
             std::size_t M, std::size_t N, std::size_t K) {
    // V1: loop reordering i-j-k -> i-k-j. Only change vs V0.
    // For each output row i, accumulate scaled rows of Bt:
    //     S[i,:] = sum_k A[i,k] * Bt[k,:]
    // The inner j loop reads Bt[k*N + j] and writes S[i*N + j] with stride 1,
    // so each cache line loaded is fully used.
    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        float* s = S + i * N;
        for (std::size_t j = 0; j < N; ++j) s[j] = 0.0f;
        for (std::size_t k = 0; k < K; ++k) {
            const float av = a[k];
            const float* b = Bt + k * N;     // row k of Bt (contiguous)
            for (std::size_t j = 0; j < N; ++j) {
                s[j] += av * b[j];
            }
        }
    }
}

} // namespace gemm
