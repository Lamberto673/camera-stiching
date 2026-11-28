#include "optimization/gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

void fillRandom(std::vector<float>& v, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : v) x = dist(rng);
}

double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, double(std::fabs(a[i] - b[i])));
    }
    return m;
}

void referenceGemm(const std::vector<float>& A, const std::vector<float>& B,
                   std::size_t M, std::size_t N, std::size_t K,
                   std::vector<float>& Sref) {
    Sref.assign(M * N, 0.0f);
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            double acc = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                acc += double(A[i * K + k]) * double(B[j * K + k]);
            }
            Sref[i * N + j] = float(acc);
        }
    }
}

bool testGemmVersion(gemm::Version v, std::size_t M, std::size_t N, std::size_t K,
                     const std::vector<float>& A, const std::vector<float>& B,
                     const std::vector<float>& Sref) {
    std::vector<float> S(M * N);
    gemm::gemm_nt(A.data(), B.data(), S.data(), M, N, K, v);
    const double err = maxAbsDiff(S, Sref);
    const double tol = 1e-3;
    const bool ok = err <= tol;
    std::printf("  %s gemm      M=%4zu N=%4zu K=%4zu  max_abs_err=%.3e  %s\n",
                gemm::version_name(v), M, N, K, err, ok ? "PASS" : "FAIL");
    return ok;
}

bool testDistanceVersion(gemm::Version v, std::size_t M, std::size_t N, std::size_t K,
                         const std::vector<float>& A, const std::vector<float>& B) {
    std::vector<float> D2(M * N);
    gemm::squared_l2_distance(A.data(), B.data(), D2.data(), M, N, K, v);

    double maxErr = 0.0;
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            double d = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                const double diff = double(A[i * K + k]) - double(B[j * K + k]);
                d += diff * diff;
            }
            maxErr = std::max(maxErr, std::fabs(double(D2[i * N + j]) - d));
        }
    }
    const double tol = 5e-3;
    const bool ok = maxErr <= tol;
    std::printf("  %s squared_l2 M=%4zu N=%4zu K=%4zu  max_abs_err=%.3e  %s\n",
                gemm::version_name(v), M, N, K, maxErr, ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    std::printf("gemm_test (Checkpoint 2, V0-V3)\n");
    std::printf("AVX2 supported: %s\n", gemm::cpu_supports_avx2() ? "yes" : "no");

    bool ok = true;
    const std::size_t sizes[][2] = {{64, 64}, {128, 128}, {256, 256}, {500, 500}};

    // 1) S = A * B^T, all versions, against double-precision reference.
    for (const auto& s : sizes) {
        const std::size_t M = s[0], N = s[1], K = 128;
        std::vector<float> A(M * K), B(N * K), Sref;
        fillRandom(A, 1u);
        fillRandom(B, 2u);
        referenceGemm(A, B, M, N, K, Sref);
        ok &= testGemmVersion(gemm::Version::V0, M, N, K, A, B, Sref);
        ok &= testGemmVersion(gemm::Version::V1, M, N, K, A, B, Sref);
        ok &= testGemmVersion(gemm::Version::V2, M, N, K, A, B, Sref);
        ok &= testGemmVersion(gemm::Version::V3, M, N, K, A, B, Sref);
    }

    // 2) squared_l2_distance, all versions.
    for (const auto& s : sizes) {
        const std::size_t M = s[0], N = s[1], K = 128;
        std::vector<float> A(M * K), B(N * K);
        fillRandom(A, 3u);
        fillRandom(B, 4u);
        ok &= testDistanceVersion(gemm::Version::V0, M, N, K, A, B);
        ok &= testDistanceVersion(gemm::Version::V1, M, N, K, A, B);
        ok &= testDistanceVersion(gemm::Version::V2, M, N, K, A, B);
        ok &= testDistanceVersion(gemm::Version::V3, M, N, K, A, B);
    }

    std::printf("%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
