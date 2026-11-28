#include "optimization/gemm.h"

#include <cstring>

namespace gemm {

void gemm_nt_v1(const float* A, const float* B, float* S,
                std::size_t M, std::size_t N, std::size_t K) {
    // V1: loop reordering i-j-k -> i-k-j.
    // For each output row i, accumulate the outer products over k:
    //     S[i,:] = sum_k A[i,k] * B[:,k]
    // The inner j loop writes S[i,:] contiguously.
    std::memset(S, 0, M * N * sizeof(float));

    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        float* s = S + i * N;
        for (std::size_t k = 0; k < K; ++k) {
            const float av = a[k];
            const float* b = B + k;          // column k of B (stride K)
            for (std::size_t j = 0; j < N; ++j) {
                s[j] += av * b[j * K];
            }
        }
    }
}

} // namespace gemm
