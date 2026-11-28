#include "optimization/gemm.h"
#include "evaluation/sysinfo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Numerical equivalence of V0-V3 against a double-precision reference.
// Tolerance: |S - S_ref| <= 1e-3 for inputs in [-1, 1] with K <= 128
// (float accumulation of 128 products; FMA in V2/V3 rounds once per step
// instead of twice, so V2/V3 differ from V0/V1 in the last bits).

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

bool testTranspose() {
    const std::size_t N = 37, K = 128;
    std::vector<float> B(N * K), Bt(K * N);
    fillRandom(B, 7u);
    gemm::transpose(B.data(), Bt.data(), N, K);
    bool ok = true;
    for (std::size_t j = 0; j < N && ok; ++j)
        for (std::size_t k = 0; k < K && ok; ++k)
            ok = (Bt[k * N + j] == B[j * K + k]);
    std::printf("  transpose N=%zu K=%zu  %s\n", N, K, ok ? "PASS" : "FAIL");
    return ok;
}

bool testGemmVersion(gemm::Version v, std::size_t M, std::size_t N, std::size_t K,
                     const std::vector<float>& A, const std::vector<float>& B,
                     const std::vector<float>& Sref, int threads) {
    std::vector<float> S(M * N, -12345.0f);   // garbage: kernels must overwrite
    gemm::gemm_nt(A.data(), B.data(), S.data(), M, N, K, v);
    const double err = maxAbsDiff(S, Sref);
    const double tol = 1e-3;
    const bool ok = err <= tol;
    std::printf("  %s gemm       M=%4zu N=%4zu K=%3zu thr=%2d  max_abs_err=%.3e  %s\n",
                gemm::version_name(v), M, N, K, threads, err, ok ? "PASS" : "FAIL");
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
    std::printf("  %s squared_l2 M=%4zu N=%4zu K=%3zu         max_abs_err=%.3e  %s\n",
                gemm::version_name(v), M, N, K, maxErr, ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    std::printf("gemm_test (V0-V3 on transposed B)\n%s", evaluation::summary().c_str());

    const gemm::Version versions[] = {gemm::Version::V0, gemm::Version::V1,
                                      gemm::Version::V2, gemm::Version::V3};
    bool ok = testTranspose();

    // Runtime dispatch: with UAV_DISABLE_AVX2=1 (ctest gemm_test_no_avx2) the
    // dispatcher must report "no AVX2", and the V2/V3 results below then come
    // from the scalar fallback and must still be correct.
    if (gemm::avx2_disabled_by_env()) {
        const bool d = !gemm::cpu_supports_avx2();
        std::printf("  dispatch: UAV_DISABLE_AVX2 set -> cpu_supports_avx2()=%s  %s\n",
                    d ? "false" : "true", d ? "PASS" : "FAIL");
        ok &= d;
    } else {
        std::printf("  dispatch: hardware AVX2+FMA=%s -> V2/V3 use %s kernels\n",
                    gemm::cpu_has_avx2_fma() ? "yes" : "no",
                    gemm::cpu_supports_avx2() ? "AVX2" : "fallback (V1)");
    }

    // {M, N, K}: square sizes from the benchmark, plus N not a multiple of 8
    // (exercises the SIMD tail), M != N, and K != 128.
    const std::size_t shapes[][3] = {{64, 64, 128},  {128, 128, 128}, {256, 256, 128},
                                     {500, 500, 128}, {37, 1001, 128}, {1000, 13, 128},
                                     {50, 77, 100},   {1, 1, 128}};

    const int phys = evaluation::physical_core_count();

    // 1) S = A * B^T, all versions (V3 at 1, 2 and all physical cores).
    for (const auto& s : shapes) {
        const std::size_t M = s[0], N = s[1], K = s[2];
        std::vector<float> A(M * K), B(N * K), Sref;
        fillRandom(A, 1u);
        fillRandom(B, 2u);
        referenceGemm(A, B, M, N, K, Sref);
        for (gemm::Version v : versions) {
            if (v == gemm::Version::V3) {
                for (int t : {1, 2, phys}) {
                    gemm::set_num_threads(t);
                    ok &= testGemmVersion(v, M, N, K, A, B, Sref, t);
                }
            } else {
                ok &= testGemmVersion(v, M, N, K, A, B, Sref, 1);
            }
        }
    }
    gemm::set_num_threads(phys);

    // 2) squared_l2_distance, all versions.
    for (const auto& s : shapes) {
        const std::size_t M = s[0], N = s[1], K = s[2];
        std::vector<float> A(M * K), B(N * K);
        fillRandom(A, 3u);
        fillRandom(B, 4u);
        for (gemm::Version v : versions) ok &= testDistanceVersion(v, M, N, K, A, B);
    }

    std::printf("%s\n", ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
