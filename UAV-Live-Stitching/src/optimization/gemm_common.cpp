// Version dispatch, runtime CPU check, transpose, and the distance epilogue.
// Compiled for baseline x86-64 (no -mavx2): nothing here may execute AVX2
// instructions, so the runtime fallback in gemm() is safe on any x86-64 CPU.

#include "optimization/gemm.h"

#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gemm {

namespace {
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
} // namespace

const char* version_name(Version v) {
    switch (v) {
        case Version::V0: return "V0";
        case Version::V1: return "V1";
        case Version::V2: return "V2";
        case Version::V3: return "V3";
    }
    return "?";
}

bool cpu_has_avx2_fma() {
#if defined(__GNUC__) || defined(__clang__)
    // The V2/V3 kernels use AVX2 + FMA intrinsics, so both must be present.
    static const bool ok = __builtin_cpu_supports("avx2") != 0 &&
                           __builtin_cpu_supports("fma") != 0;
    return ok;
#else
    return false;
#endif
}

bool avx2_disabled_by_env() {
    // UAV_DISABLE_AVX2=1 simulates a CPU without AVX2/FMA, so the fallback
    // path can be tested on any machine (ctest: gemm_test_no_avx2).
    static const bool off = [] {
        const char* e = std::getenv("UAV_DISABLE_AVX2");
        return e != nullptr && *e != '\0' && std::string(e) != "0";
    }();
    return off;
}

bool cpu_supports_avx2() {
    return cpu_has_avx2_fma() && !avx2_disabled_by_env();
}

void transpose(const float* B, float* Bt, std::size_t N, std::size_t K) {
    for (std::size_t j = 0; j < N; ++j) {
        const float* b = B + j * K;
        for (std::size_t k = 0; k < K; ++k) {
            Bt[k * N + j] = b[k];
        }
    }
}

void gemm(const float* A, const float* Bt, float* S,
          std::size_t M, std::size_t N, std::size_t K, Version v) {
    switch (v) {
        case Version::V0:
            gemm_v0(A, Bt, S, M, N, K);
            return;
        case Version::V1:
            gemm_v1(A, Bt, S, M, N, K);
            return;
        case Version::V2:
            if (cpu_supports_avx2()) gemm_v2(A, Bt, S, M, N, K);
            else gemm_v1(A, Bt, S, M, N, K);   // safe fallback
            return;
        case Version::V3:
            if (cpu_supports_avx2()) gemm_v3(A, Bt, S, M, N, K);
            else gemm_v1(A, Bt, S, M, N, K);   // safe fallback
            return;
    }
    gemm_v0(A, Bt, S, M, N, K);
}

void gemm_nt(const float* A, const float* B, float* S,
             std::size_t M, std::size_t N, std::size_t K, Version v) {
    std::vector<float> Bt(K * N);
    transpose(B, Bt.data(), N, K);
    gemm(A, Bt.data(), S, M, N, K, v);
}

void squared_l2_distance(const float* A, const float* B, float* D2,
                         std::size_t M, std::size_t N, std::size_t K, Version v,
                         DistanceTiming* timing) {
    DistanceTiming t;

    // 1) Bt = B^T (once per descriptor set, outside the kernel)
    auto t0 = Clock::now();
    std::vector<float> Bt(K * N);
    transpose(B, Bt.data(), N, K);
    t.transpose_ms = msSince(t0);

    // 2) D2 := S = A * Bt  (the optimized kernel)
    t0 = Clock::now();
    gemm(A, Bt.data(), D2, M, N, K, v);
    t.gemm_ms = msSince(t0);

    // 3) Epilogue: row norms and D2(i,j) = ||A_i||^2 + ||B_j||^2 - 2*S(i,j).
    //    Identical scalar code for every version; O(M*N), vs O(M*N*K) for GEMM.
    t0 = Clock::now();
    std::vector<float> normA(M, 0.0f);
    for (std::size_t i = 0; i < M; ++i) {
        const float* a = A + i * K;
        float s = 0.0f;
        for (std::size_t k = 0; k < K; ++k) s += a[k] * a[k];
        normA[i] = s;
    }
    std::vector<float> normB(N, 0.0f);
    for (std::size_t j = 0; j < N; ++j) {
        const float* b = B + j * K;
        float s = 0.0f;
        for (std::size_t k = 0; k < K; ++k) s += b[k] * b[k];
        normB[j] = s;
    }
    for (std::size_t i = 0; i < M; ++i) {
        float* row = D2 + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            float d = normA[i] + normB[j] - 2.0f * row[j];
            if (d < 0.0f) d = 0.0f;
            row[j] = d;
        }
    }
    t.epilogue_ms = msSince(t0);

    if (timing) *timing = t;
}

void set_num_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

} // namespace gemm
