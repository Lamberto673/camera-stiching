#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <filesystem>
#include <vector>

#include "config/config.h"
#include "vision/feature_matcher.h"
#include "vision/homography.h"
#include "vision/panorama.h"
#include "vision/sift_extractor.h"

using namespace vision;

namespace {

// Deterministic synthetic scene with abundant corners/blobs so SIFT has plenty
// of texture to key on. Avoids depending on external sample images.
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

} // namespace

int main() {
    std::printf("stitch_test (Checkpoint 1, static image stitching)\n");

    // Two overlapping crops of one scene simulate two cameras with ~57% overlap.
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
    const auto matches = matcher.match(dA, dB, mo);

    std::vector<cv::Point2f> src, dst;
    for (const auto& m : matches) {
        src.push_back(kpA[m.queryIdx].pt);
        dst.push_back(kpB[m.trainIdx].pt);
    }

    HomographyEstimator he;
    std::vector<uchar> inlierMask;
    cv::Mat H = he.estimate(src, dst, inlierMask, config::RANSAC_REPROJ_THRESHOLD);
    const int inliers = HomographyEstimator::countInliers(inlierMask);

    std::printf("featuresA=%d featuresB=%d matches=%d inliers=%d\n",
                static_cast<int>(dA.rows), static_cast<int>(dB.rows),
                static_cast<int>(matches.size()), inliers);

    bool ok = true;
    if (H.empty()) {
        std::printf("FAIL: homography estimation failed\n");
        ok = false;
    }
    if (inliers < 10) {
        std::printf("FAIL: too few RANSAC inliers (%d)\n", inliers);
        ok = false;
    }

    if (!H.empty()) {
        PanoramaStitcher stitcher;
        cv::Mat pano = stitcher.stitch(imgA, imgB, H);
        std::printf("panorama size = %d x %d (expected ~1000 x 700)\n",
                    pano.cols, pano.rows);
        if (pano.empty()) {
            std::printf("FAIL: empty panorama\n");
            ok = false;
        } else if (pano.cols < 600 || pano.cols > 1100) {
            std::printf("FAIL: unexpected panorama width %d\n", pano.cols);
            ok = false;
        } else {
            // Best-effort artifact export (does not affect pass/fail).
            std::filesystem::create_directories("results");
            cv::imwrite("results/stitch_test_pano.jpg", pano);
            cv::imwrite("results/stitch_test_a.jpg", imgA);
            cv::imwrite("results/stitch_test_b.jpg", imgB);
        }
    }

    std::printf("%s\n", ok ? "STITCH TEST PASSED" : "STITCH TEST FAILED");
    return ok ? 0 : 1;
}
