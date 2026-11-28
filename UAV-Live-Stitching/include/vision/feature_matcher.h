#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <cstddef>
#include <memory>
#include <vector>

#include "optimization/gemm.h"

namespace vision {

struct MatchOptions {
    float ratio_threshold = 0.75f; // Lowe's ratio test threshold
    int   knn             = 2;     // neighbours per query for the ratio test
};

// Which matching implementation to use.
enum class MatcherMode {
    Baseline, // OpenCV brute-force L2 (reference implementation)
    Gemm      // custom GEMM-based distance matrix
};

// Per-stage matcher timing in milliseconds. For the baseline matcher only
// `total_ms` is filled.
struct MatchTiming {
    double alloc_ms     = 0.0;  // growing the reused D2 buffer (0 when it fits)
    double transpose_ms = 0.0;  // B -> Bt
    double gemm_ms      = 0.0;  // S = A * Bt (optimized kernel)
    double epilogue_ms  = 0.0;  // norms + D2
    double nn_ms        = 0.0;  // best/second-best search + ratio test
    double total_ms     = 0.0;
};

// Descriptor matcher.
//
// Baseline: OpenCV BFMatcher (NORM_L2) + ratio test (Checkpoint 1 reference).
// Gemm:      S = A*B^T via the selected GEMM version -> D2(i,j) -> nearest
//            neighbour selection + ratio test (Checkpoint 2, the optimized
//            component).
// Returned matches have queryIdx into descA and trainIdx into descB.
class FeatureMatcher {
public:
    // Baseline matcher (reference). Returns good matches after the ratio test.
    std::vector<cv::DMatch> match(const cv::Mat& descA,
                                  const cv::Mat& descB,
                                  const MatchOptions& opt = {},
                                  MatchTiming* timing = nullptr) const;

    // Custom GEMM matcher. Computes S = A*B^T and the squared-distance matrix
    // with the given GEMM version, then applies NN selection + ratio test.
    // The ratio test operates on squared distances with a squared threshold,
    // which is mathematically equivalent to the L2 ratio test.
    std::vector<cv::DMatch> matchGemm(const cv::Mat& descA,
                                      const cv::Mat& descB,
                                      gemm::Version version,
                                      const MatchOptions& opt = {},
                                      MatchTiming* timing = nullptr) const;

    // Apply the ratio test to raw k-NN matches (k == 2) and keep good ones.
    static std::vector<cv::DMatch> ratioTest(
        const std::vector<std::vector<cv::DMatch>>& knn_matches,
        float ratio_threshold);

private:
    // Reused M x N distance buffer. At ~8000 x 8000 descriptors this is
    // ~250 MB; allocating it per call cost as much as the V3 GEMM itself.
    // Grows only (no copy of old contents); the growth, including touching
    // the new pages, is reported as MatchTiming::alloc_ms so it never shows
    // up inside gemm_ms. Makes matchGemm() not thread-safe on one instance.
    mutable std::unique_ptr<float[]> d2_;
    mutable std::size_t d2Capacity_ = 0;
};

} // namespace vision
