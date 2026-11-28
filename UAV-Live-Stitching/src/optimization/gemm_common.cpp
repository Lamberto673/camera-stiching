#include "optimization/gemm.h"

#include <vector>

namespace gemm {

const char* version_name(Version v) {
    switch (v) {
        case Version::V0: return "V0";
        case Version::V1: return "V1";
        case Version::V2: return "V2";
        case Version::V3: return "V3";
    }
    return "?";
}

bool cpu_supports_avx2() {
#if defined(__GNUC__) || defined(__clang__)
    // The V2/V3 kernels use AVX2 + FMA intrinsics, so both must be present.
    return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
#else
    return false;
#endif
}

void gemm_nt(const float* A, const float* B, float* S,
             std::size_t M, std::size_t N, std::size_t K, Version v) {
    switch (v) {
        case Version::V0:
            gemm_nt_v0(A, B, S, M, N, K);
            return;
        case Version::V1:
            gemm_nt_v1(A, B, S, M, N, K);
            return;
        case Version::V2:
            if (cpu_supports_avx2()) gemm_nt_v2(A, B, S, M, N, K);
            else gemm_nt_v1(A, B, S, M, N, K);   // safe fallback
            return;
        case Version::V3:
            if (cpu_supports_avx2()) gemm_nt_v3(A, B, S, M, N, K);
            else gemm_nt_v1(A, B, S, M, N, K);   // safe fallback
            return;
    }
    gemm_nt_v0(A, B, S, M, N, K);
}

void squared_l2_distance(const float* A, const float* B, float* D2,
                         std::size_t M, std::size_t N, std::size_t K, Version v) {
    // 1) D2 := S = A * B^T (scratch)
    gemm_nt(A, B, D2, M, N, K, v);

    // 2) Squared row norms ||A_i||^2
    std::vector<float> normA(M, 0.0f);
    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        float s = 0.0f;
        for (std::size_t k = 0; k < K; ++k) s += a[k] * a[k];
        normA[i] = s;
    }

    // 3) Squared row norms ||B_j||^2
    std::vector<float> normB(N, 0.0f);
    for (std::size_t j = 0; j < N; ++j) {
        const float* b = B + j * K;
        float s = 0.0f;
        for (std::size_t k = 0; k < K; ++k) s += b[k] * b[k];
        normB[j] = s;
    }

    // 4) D2(i,j) = ||A_i||^2 + ||B_j||^2 - 2*S(i,j)
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float d = normA[i] + normB[j] - 2.0f * D2[i * N + j];
            if (d < 0.0f) d = 0.0f;
            D2[i * N + j] = d;
        }
    }
}

} // namespace gemm
