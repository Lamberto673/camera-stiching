#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace evaluation {

struct BenchmarkResult {
    std::size_t repetitions = 0;
    double median_ms = 0.0;
    double mean_ms   = 0.0;
    double min_ms    = 0.0;
    double max_ms    = 0.0;
};

// Run `fn` for `warmup` untimed iterations followed by `repetitions` timed
// iterations. Returns per-iteration statistics in milliseconds.
//
// Fair-comparison rules (from the project spec):
//   - allocation/initialization is kept OUTSIDE fn(),
//   - warm-up runs are discarded,
//   - the median of multiple repetitions is reported.
BenchmarkResult run_benchmark(const std::function<void()>& fn,
                              std::size_t warmup = 3,
                              std::size_t repetitions = 20);

// Median of a vector of durations (sorts a copy; input order preserved).
double median(std::vector<double> values);

} // namespace evaluation
