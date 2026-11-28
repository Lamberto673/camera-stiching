#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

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

// Descriptor matcher.
//
// Baseline: OpenCV BFMatcher (NORM_L2) + ratio test (Checkpoint 1 reference).
// Gemm:      S = A*B^T via the selected GEMM version -> D2(i,j) -> nearest
//            neighbour selection + ratio test (Checkpoint 2, the optimized
//            component).
class FeatureMatcher {
public:
    // Baseline matcher (reference). Returns good matches after the ratio test.
    std::vector<cv::DMatch> match(const cv::Mat& descA,
                                  const cv::Mat& descB,
                                  const MatchOptions& opt = {}) const;

    // Custom GEMM matcher. Computes S = A*B^T and the squared-distance matrix
    // with the given GEMM version, then applies NN selection + ratio test.
    // The ratio test operates on squared distances with a squared threshold,
    // which is mathematically equivalent to the L2 ratio test.
    std::vector<cv::DMatch> matchGemm(const cv::Mat& descA,
                                      const cv::Mat& descB,
                                      gemm::Version version,
                                      const MatchOptions& opt = {}) const;

    // Apply the ratio test to raw k-NN matches (k == 2) and keep good ones.
    static std::vector<cv::DMatch> ratioTest(
        const std::vector<std::vector<cv::DMatch>>& knn_matches,
        float ratio_threshold);
};

} // namespace vision
