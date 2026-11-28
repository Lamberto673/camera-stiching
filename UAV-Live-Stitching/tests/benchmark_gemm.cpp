#include "optimization/gemm.h"
#include "evaluation/benchmark.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

void fillRandom(std::vector<float>& v, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : v) x = dist(rng);
}

double gflops(std::size_t M, std::size_t N, std::size_t K, double median_ms) {
    if (median_ms <= 0.0) return 0.0;
    // 2*M*N*K flops; median_ms -> seconds, then /1e9.
    return 2.0 * double(M) * double(N) * double(K) / median_ms / 1e6;
}

struct Row {
    std::string version;
    int M = 0, N = 0, K = 0, threads = 0;
    double median_ms = 0.0, gflops = 0.0, speedup = 0.0, efficiency = 0.0;
};

} // namespace

int main() {
    const bool avx2 = gemm::cpu_supports_avx2();
    std::printf("benchmark_gemm (Checkpoint 2)\n");
    std::printf("AVX2 supported: %s\n", avx2 ? "yes" : "no");

    const std::size_t sizes[] = {64, 128, 256, 500};
    const std::size_t K = 128;
    const int warmup = 3;
    const int reps = 20;

    std::vector<Row> rows;
    rows.reserve(64);

    auto bench = [&](const std::function<void()>& fn) {
        return evaluation::run_benchmark(fn, warmup, reps);
    };

    for (std::size_t s : sizes) {
        const std::size_t M = s, N = s;
        std::vector<float> A(M * K), B(N * K), S(M * N);
        fillRandom(A, 1234u);
        fillRandom(B, 5678u);

        // V0 (baseline, single thread)
        const double v0 = bench([&]{ gemm::gemm_nt_v0(A.data(), B.data(), S.data(), M, N, K); }).median_ms;
        rows.push_back({"V0", (int)M, (int)N, (int)K, 1, v0, gflops(M, N, K, v0), 1.0, 0.0});

        // V1
        {
            const double t = bench([&]{ gemm::gemm_nt_v1(A.data(), B.data(), S.data(), M, N, K); }).median_ms;
            rows.push_back({"V1", (int)M, (int)N, (int)K, 1, t, gflops(M, N, K, t), v0 / t, 0.0});
        }

        if (avx2) {
            // V2
            const double t2 = bench([&]{ gemm::gemm_nt_v2(A.data(), B.data(), S.data(), M, N, K); }).median_ms;
            rows.push_back({"V2", (int)M, (int)N, (int)K, 1, t2, gflops(M, N, K, t2), v0 / t2, 0.0});

            // V3 with thread scaling 1, 2, 4, 8.
            for (int t : {1, 2, 4, 8}) {
                gemm::set_num_threads(t);
                const double t3 = bench([&]{ gemm::gemm_nt_v3(A.data(), B.data(), S.data(), M, N, K); }).median_ms;
                const double speedup = v0 / t3;
                rows.push_back({"V3", (int)M, (int)N, (int)K, t, t3,
                                gflops(M, N, K, t3), speedup, speedup / double(t) * 100.0});
            }
        }
    }

    // Console table.
    std::printf("\n%-4s %5s %5s %5s %6s %10s %10s %8s %9s\n",
                "ver", "M", "N", "K", "thr", "median_ms", "gflops", "speedup", "eff_pct");
    for (const auto& r : rows) {
        std::printf("%-4s %5d %5d %5d %6d %10.4f %10.2f %7.2fx %9.1f\n",
                    r.version.c_str(), r.M, r.N, r.K, r.threads,
                    r.median_ms, r.gflops, r.speedup, r.efficiency);
    }

    // CSV output.
    std::filesystem::create_directories("results");
    std::ofstream csv("results/benchmark.csv");
    if (csv) {
        csv << "version,M,N,K,threads,median_ms,gflops,speedup,efficiency_pct\n";
        for (const auto& r : rows) {
            csv << r.version << ',' << r.M << ',' << r.N << ',' << r.K << ','
                << r.threads << ',' << r.median_ms << ',' << r.gflops << ','
                << r.speedup << ',' << r.efficiency << '\n';
        }
        csv.close();
        std::printf("\nCSV written to results/benchmark.csv\n");
    } else {
        std::printf("\nWARNING: could not write results/benchmark.csv\n");
    }

    return 0;
}
