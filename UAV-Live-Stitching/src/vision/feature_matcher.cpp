#include "vision/feature_matcher.h"

#include <cmath>
#include <limits>

namespace vision {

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
                                              const MatchOptions& opt) const {
    std::vector<cv::DMatch> good;
    if (descA.empty() || descB.empty()) return good;
    if (descA.cols != descB.cols) return good;
    if (descA.type() != CV_32F || descB.type() != CV_32F) return good;

    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(descA, descB, knn, opt.knn);

    return ratioTest(knn, opt.ratio_threshold);
}

std::vector<cv::DMatch> FeatureMatcher::matchGemm(const cv::Mat& descA,
                                                  const cv::Mat& descB,
                                                  gemm::Version version,
                                                  const MatchOptions& opt) const {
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
    std::vector<float> D2(static_cast<std::size_t>(M) * static_cast<std::size_t>(N));
    gemm::squared_l2_distance(A, B, D2.data(),
                              static_cast<std::size_t>(M),
                              static_cast<std::size_t>(N),
                              static_cast<std::size_t>(K), version);

    // Nearest neighbour (min D2) + ratio test. Comparing squared distances with
    // a squared threshold is equivalent to the L2 ratio test.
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
    return good;
}

} // namespace vision
