#include "optimization/gemm.h"
#include "evaluation/benchmark.h"
#include "evaluation/sysinfo.h"
#include "config/config.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// GEMM kernel benchmark, V0-V3 (CLAUDE.md A5/A6 rules):
//   - identical inputs for every version; allocation + transpose outside the
//     timed region (transpose reported as its own row)
//   - warm-up runs, >= 20 repetitions, median reported
//   - V3 thread sweep 1, 2, 4, ... up to the PHYSICAL core count
//   - speedup_vs_v0   = T(V0) / T(Vx)
//   - thread_speedup  = T(V3, 1 thread) / T(V3, P threads)
//   - efficiency_pct  = thread_speedup / P * 100
//   - GFLOP/s         = 2*M*N*K / (t * 1e9)
//
// Usage: benchmark_gemm [--sizes 64,128,...] [--threads 1,2,4,6] [--reps 20]
//                       [--warmup 3] [--out results/benchmark.csv]

namespace {

void fillRandom(std::vector<float>& v, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : v) x = dist(rng);
}

double gflops(std::size_t M, std::size_t N, std::size_t K, double median_ms) {
    if (median_ms <= 0.0) return 0.0;
    return 2.0 * double(M) * double(N) * double(K) / (median_ms * 1e-3) / 1e9;
}

double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, double(std::fabs(a[i] - b[i])));
    return m;
}

std::vector<int> parseList(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) v.push_back(std::stoi(item));
    return v;
}

struct Row {
    std::string version;
    int M = 0, N = 0, K = 0, threads = 1;
    evaluation::BenchmarkResult r;
    double gflops = 0.0, speedup_vs_v0 = 0.0, thread_speedup = 0.0, efficiency = 0.0;
    double max_abs_diff = 0.0;

    Row(std::string v, std::size_t m, std::size_t n, std::size_t k, int t)
        : version(std::move(v)), M(int(m)), N(int(n)), K(int(k)), threads(t) {}
};

} // namespace

int main(int argc, char** argv) {
    std::vector<int> sizes = {64, 128, 256, 500, 1000, 2000};
    std::vector<int> threads;
    int reps = config::BENCH_REPETITIONS;
    int warmup = config::BENCH_WARMUP;
    std::string out = "results/benchmark.csv";

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--sizes") sizes = parseList(next());
        else if (a == "--threads") threads = parseList(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--out") out = next();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }

    const int phys = evaluation::physical_core_count();
    if (threads.empty()) {
        for (int t = 1; t < phys; t *= 2) threads.push_back(t);
        threads.push_back(phys);
    }
    std::sort(threads.begin(), threads.end());   // 1-thread V3 first (baseline for thread_speedup)
    threads.erase(std::unique(threads.begin(), threads.end()), threads.end());
    for (int t : threads) {
        if (t > phys) {
            std::printf("WARNING: %d threads > %d physical cores (oversubscription; "
                        "CLAUDE.md asks for <= physical cores)\n", t, phys);
        }
    }

    const bool avx2 = gemm::cpu_supports_avx2();
    std::printf("benchmark_gemm (V0-V3 on transposed B, K=128)\n%s", evaluation::summary().c_str());
    std::printf("warmup=%d reps=%d (median reported)\n", warmup, reps);
    if (!avx2) std::printf("NOTE: no AVX2/FMA -> V2/V3 rows skipped\n");

    const std::size_t K = 128;
    std::vector<Row> rows;
    auto bench = [&](const std::function<void()>& fn) {
        return evaluation::run_benchmark(fn, warmup, reps);
    };

    for (int s : sizes) {
        const std::size_t M = s, N = s;
        std::vector<float> A(M * K), B(N * K), Bt(K * N), S(M * N), Sref(M * N);
        fillRandom(A, 1234u);
        fillRandom(B, 5678u);

        // Transpose (once per descriptor set in the matcher; not part of GEMM).
        Row tr("transpose", M, N, K, 1);
        tr.r = bench([&] { gemm::transpose(B.data(), Bt.data(), N, K); });
        rows.push_back(tr);

        auto add = [&](const char* name, int thr, const std::function<void()>& fn,
                       double t_v0, double t_v3_1t) {
            std::fill(S.begin(), S.end(), 0.0f);
            Row row(name, M, N, K, thr);
            row.r = bench(fn);
            const double t = row.r.median_ms;
            row.gflops = gflops(M, N, K, t);
            row.speedup_vs_v0 = t_v0 > 0 ? t_v0 / t : 1.0;
            if (t_v3_1t > 0) {
                row.thread_speedup = t_v3_1t / t;
                row.efficiency = row.thread_speedup / thr * 100.0;
            }
            row.max_abs_diff = maxAbsDiff(S, Sref);
            rows.push_back(row);
            std::printf("  %-4s M=N=%-5d thr=%-2d median=%10.4f ms  %7.2f GFLOP/s  %6.2fx vs V0\n",
                        name, s, thr, t, row.gflops, row.speedup_vs_v0);
            return t;
        };

        // V0 defines the reference output for this size.
        gemm::gemm_v0(A.data(), Bt.data(), Sref.data(), M, N, K);
        const double t0 = add("V0", 1, [&] { gemm::gemm_v0(A.data(), Bt.data(), S.data(), M, N, K); }, 0.0, 0.0);
        add("V1", 1, [&] { gemm::gemm_v1(A.data(), Bt.data(), S.data(), M, N, K); }, t0, 0.0);
        if (avx2) {
            add("V2", 1, [&] { gemm::gemm_v2(A.data(), Bt.data(), S.data(), M, N, K); }, t0, 0.0);
            double t3_1 = 0.0;
            for (int t : threads) {
                gemm::set_num_threads(t);
                // thread_speedup is relative to V3 @ 1 thread; for the 1-thread
                // row itself pass a sentinel and fix it up below.
                const double tt = add("V3", t, [&] { gemm::gemm_v3(A.data(), Bt.data(), S.data(), M, N, K); },
                                      t0, t3_1 > 0 ? t3_1 : -1.0);
                if (t == 1) {
                    t3_1 = tt;
                    rows.back().thread_speedup = 1.0;
                    rows.back().efficiency = 100.0;
                }
            }
            if (t3_1 <= 0.0) {
                std::printf("  (no 1-thread V3 run: thread_speedup/efficiency left empty)\n");
                for (auto& r : rows) if (r.version == "V3" && r.M == s) { r.thread_speedup = 0; r.efficiency = 0; }
            }
        }
    }
    gemm::set_num_threads(phys);

    // Console summary: contribution of each step.
    std::printf("\n%-9s %5s %4s %11s %9s %9s %9s %8s %10s\n",
                "ver", "M=N", "thr", "median_ms", "gflops", "vs_V0", "thr_spd", "eff_%", "maxdiff");
    for (const auto& r : rows) {
        std::printf("%-9s %5d %4d %11.4f %9.2f %8.2fx %8.2fx %8.1f %10.2e\n",
                    r.version.c_str(), r.M, r.threads, r.r.median_ms, r.gflops,
                    r.speedup_vs_v0, r.thread_speedup, r.efficiency, r.max_abs_diff);
    }

    // CSV + environment record.
    std::filesystem::path outPath(out);
    if (outPath.has_parent_path()) std::filesystem::create_directories(outPath.parent_path());
    std::ofstream csv(out);
    if (!csv) {
        std::printf("\nWARNING: could not write %s\n", out.c_str());
        return 1;
    }
    csv << "version,M,N,K,threads,median_ms,min_ms,max_ms,gflops,speedup_vs_v0,"
           "thread_speedup,efficiency_pct,max_abs_diff_vs_v0\n";
    for (const auto& r : rows) {
        const bool kernel = r.version != "transpose";
        csv << r.version << ',' << r.M << ',' << r.N << ',' << r.K << ',' << r.threads << ','
            << r.r.median_ms << ',' << r.r.min_ms << ',' << r.r.max_ms << ',';
        if (kernel) csv << r.gflops << ',' << r.speedup_vs_v0 << ',';
        else csv << ",,";
        if (r.version == "V3" && r.thread_speedup > 0) csv << r.thread_speedup << ',' << r.efficiency << ',';
        else csv << ",,";
        if (kernel) csv << r.max_abs_diff;
        csv << '\n';
    }
    csv.close();

    const std::string envPath = (outPath.parent_path() / (outPath.stem().string() + "_env.txt")).string();
    std::ofstream env(envPath);
    const std::time_t now = std::time(nullptr);
    char when[64];
    std::strftime(when, sizeof(when), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    env << "date=" << when << '\n' << evaluation::summary()
        << "warmup=" << warmup << "\nreps=" << reps << "\nK=" << K << '\n';
    std::printf("\nCSV written to %s, environment to %s\n", out.c_str(), envPath.c_str());
    return 0;
}
