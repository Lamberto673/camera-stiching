#include "vision/feature_matcher.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace vision {

namespace {
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
} // namespace

std::vector<cv::DMatch> FeatureMatcher::ratioTest(
    const std::vector<std::vector<cv::DMatch>>& knn_matches,
    float ratio_threshold) {
    std::vector<cv::DMatch> good;
    good.reserve(knn_matches.size());
    for (const auto& m : knn_matches) {
        if (m.size() < 2) continue;
        if (m[0].distance < ratio_threshold * m[1].distance) {
            good.push_back(m[0]);
        }
    }
    return good;
}

std::vector<cv::DMatch> FeatureMatcher::match(const cv::Mat& descA,
                                              const cv::Mat& descB,
                                              const MatchOptions& opt,
                                              MatchTiming* timing) const {
    const auto t0 = Clock::now();
    std::vector<cv::DMatch> good;
    if (descA.empty() || descB.empty()) return good;
    if (descA.cols != descB.cols) return good;
    if (descA.type() != CV_32F || descB.type() != CV_32F) return good;

    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(descA, descB, knn, opt.knn);

    good = ratioTest(knn, opt.ratio_threshold);
    if (timing) {
        *timing = MatchTiming{};
        timing->total_ms = msSince(t0);
    }
    return good;
}

std::vector<cv::DMatch> FeatureMatcher::matchGemm(const cv::Mat& descA,
                                                  const cv::Mat& descB,
                                                  gemm::Version version,
                                                  const MatchOptions& opt,
                                                  MatchTiming* timing) const {
    const auto tStart = Clock::now();
    std::vector<cv::DMatch> good;
    if (descA.empty() || descB.empty()) return good;
    if (descA.cols != descB.cols) return good;
    if (descA.type() != CV_32F || descB.type() != CV_32F) return good;

    const int M = descA.rows;
    const int N = descB.rows;
    const int K = descA.cols;

    // Ensure contiguous float data.
    const cv::Mat a = descA.isContinuous() ? descA : descA.clone();
    const cv::Mat b = descB.isContinuous() ? descB : descB.clone();
    const float* A = a.ptr<float>(0);
    const float* B = b.ptr<float>(0);

    // D2(i,j) = ||A_i||^2 + ||B_j||^2 - 2*(A*B^T)(i,j)
    const std::size_t need = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
    double alloc_ms = 0.0;
    if (d2Capacity_ < need) {
        const auto tA = Clock::now();
        d2_.reset();                                  // free first: no copy, lower peak
        d2_.reset(new float[need]);
        std::memset(d2_.get(), 0, need * sizeof(float));  // fault pages in here, not in GEMM
        d2Capacity_ = need;
        alloc_ms = msSince(tA);
    }
    float* D2 = d2_.get();
    gemm::DistanceTiming dt;
    gemm::squared_l2_distance(A, B, D2,
                              static_cast<std::size_t>(M),
                              static_cast<std::size_t>(N),
                              static_cast<std::size_t>(K), version, &dt);

    // Nearest neighbour (min D2) + ratio test. Comparing squared distances with
    // a squared threshold is equivalent to the L2 ratio test.
    const auto tNn = Clock::now();
    const float ratio2 = opt.ratio_threshold * opt.ratio_threshold;
    good.reserve(static_cast<std::size_t>(M));
    for (int i = 0; i < M; ++i) {
        const float* row = &D2[static_cast<std::size_t>(i) * N];
        int best = -1;
        int second = -1;
        float bestD = std::numeric_limits<float>::max();
        float secondD = std::numeric_limits<float>::max();
        for (int j = 0; j < N; ++j) {
            const float d = row[j];
            if (d < bestD) {
                secondD = bestD;
                second = best;
                bestD = d;
                best = j;
            } else if (d < secondD) {
                secondD = d;
                second = j;
            }
        }
        if (best < 0 || second < 0) continue;
        if (bestD < ratio2 * secondD) {
            good.emplace_back(i, best, std::sqrt(bestD));
        }
    }

    if (timing) {
        timing->alloc_ms     = alloc_ms;
        timing->transpose_ms = dt.transpose_ms;
        timing->gemm_ms      = dt.gemm_ms;
        timing->epilogue_ms  = dt.epilogue_ms;
        timing->nn_ms        = msSince(tNn);
        timing->total_ms     = msSince(tStart);
    }
    return good;
}

} // namespace vision
