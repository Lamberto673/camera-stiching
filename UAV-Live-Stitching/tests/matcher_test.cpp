#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <set>
#include <utility>
#include <vector>

#include "config/config.h"
#include "vision/feature_matcher.h"
#include "vision/sift_extractor.h"

using namespace vision;

namespace {

// Deterministic synthetic scene with abundant corners/blobs for SIFT.
cv::Mat makeTexture(int w, int h) {
    cv::RNG rng(12345);
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(235, 235, 235));
    for (int i = 0; i < 500; ++i) {
        const cv::Scalar color(rng.uniform(0, 256), rng.uniform(0, 256),
                               rng.uniform(0, 256));
        const int t = rng.uniform(0, 3);
        if (t == 0) {
            cv::rectangle(img, cv::Rect(rng.uniform(0, w - 60),
                                        rng.uniform(0, h - 60),
                                        rng.uniform(6, 60), rng.uniform(6, 60)),
                          color, -1);
        } else if (t == 1) {
            cv::circle(img, cv::Point(rng.uniform(0, w), rng.uniform(0, h)),
                       rng.uniform(4, 26), color, -1);
        } else {
            cv::line(img, cv::Point(rng.uniform(0, w), rng.uniform(0, h)),
                     cv::Point(rng.uniform(0, w), rng.uniform(0, h)), color,
                     rng.uniform(1, 3));
        }
    }
    return img;
}

std::set<std::pair<int, int>> matchPairs(const std::vector<cv::DMatch>& m) {
    std::set<std::pair<int, int>> s;
    for (const auto& d : m) s.insert({d.queryIdx, d.trainIdx});
    return s;
}

} // namespace

int main() {
    std::printf("matcher_test (Checkpoint 2, custom GEMM vs BFMatcher)\n");
    std::printf("AVX2 supported: %s\n", gemm::cpu_supports_avx2() ? "yes" : "no");

    cv::Mat tex = makeTexture(1000, 700);
    cv::Mat imgA = tex(cv::Rect(0, 0, 700, 700)).clone();
    cv::Mat imgB = tex(cv::Rect(300, 0, 700, 700)).clone();

    cv::Mat gA, gB;
    cv::cvtColor(imgA, gA, cv::COLOR_BGR2GRAY);
    cv::cvtColor(imgB, gB, cv::COLOR_BGR2GRAY);

    SiftExtractor sift(config::SIFT_MAX_FEATURES);
    std::vector<cv::KeyPoint> kpA, kpB;
    cv::Mat dA, dB;
    sift.extract(gA, kpA, dA);
    sift.extract(gB, kpB, dB);

    FeatureMatcher matcher;
    MatchOptions mo;
    mo.ratio_threshold = config::RATIO_THRESHOLD;

    // Reference: OpenCV BFMatcher (NORM_L2) + ratio test.
    const auto ref = matcher.match(dA, dB, mo);
    const auto refSet = matchPairs(ref);
    std::printf("reference (BFMatcher) matches = %zu\n", ref.size());

    bool ok = true;
    const gemm::Version versions[] = {gemm::Version::V0, gemm::Version::V1,
                                      gemm::Version::V2, gemm::Version::V3};
    if (ref.size() < 100) {
        std::printf("FAIL: too few reference matches to compare\n");
        ok = false;
    }
    for (gemm::Version v : versions) {
        const auto custom = matcher.matchGemm(dA, dB, v, mo);
        const auto customSet = matchPairs(custom);
        std::size_t inter = 0;
        for (const auto& p : customSet) {
            if (refSet.count(p)) ++inter;
        }
        // recall: share of reference matches we reproduce;
        // precision: share of our matches that the reference also has.
        const double recall = refSet.empty() ? 0.0 : 100.0 * double(inter) / double(refSet.size());
        const double precision = customSet.empty() ? 0.0 : 100.0 * double(inter) / double(customSet.size());
        std::printf("  %s: matches=%zu  recall=%.2f%% (%zu/%zu)  precision=%.2f%%\n",
                    gemm::version_name(v), custom.size(), recall, inter, refSet.size(), precision);
        if (recall < 98.0 || precision < 98.0) ok = false;
    }

    std::printf("%s\n", ok ? "MATCHER TEST PASSED" : "MATCHER TEST FAILED");
    return ok ? 0 : 1;
}
