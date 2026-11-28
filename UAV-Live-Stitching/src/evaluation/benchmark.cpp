#include "evaluation/benchmark.h"

#include <algorithm>
#include <chrono>

namespace evaluation {

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

BenchmarkResult run_benchmark(const std::function<void()>& fn,
                              std::size_t warmup,
                              std::size_t repetitions) {
    using Clock = std::chrono::steady_clock;

    BenchmarkResult r;
    r.repetitions = repetitions;

    // Warm-up runs are discarded.
    for (std::size_t i = 0; i < warmup; ++i) fn();

    std::vector<double> ms;
    ms.reserve(repetitions);
    for (std::size_t i = 0; i < repetitions; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    if (ms.empty()) return r;
    r.min_ms = *std::min_element(ms.begin(), ms.end());
    r.max_ms = *std::max_element(ms.begin(), ms.end());
    double sum = 0.0;
    for (double d : ms) sum += d;
    r.mean_ms = sum / static_cast<double>(ms.size());
    r.median_ms = median(ms);
    return r;
}

} // namespace evaluation
