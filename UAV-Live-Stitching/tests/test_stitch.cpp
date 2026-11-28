#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "vision/stitch_pipeline.h"

using namespace vision;

// Static pair stitching, end to end (SIFT -> match -> RANSAC -> warp+blend),
// checked against GROUND TRUTH: A and B are two crops of one known scene, so
// the panorama must reproduce that scene pixel for pixel (up to interpolation).
// A width-only check is not enough: a homography applied in the wrong
// direction gives the same width but a ghosted, misplaced image.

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

// Mean absolute difference (all channels) between pano and truth over their
// common area.
double meanAbsDiff(const cv::Mat& pano, const cv::Mat& truth) {
    const cv::Rect r(0, 0, std::min(pano.cols, truth.cols), std::min(pano.rows, truth.rows));
    cv::Mat diff;
    cv::absdiff(pano(r), truth(r), diff);
    const cv::Scalar m = cv::mean(diff);
    return (m[0] + m[1] + m[2]) / 3.0;
}

bool runCase(const char* name, PipelineOptions opt, const cv::Mat& tex,
             const cv::Mat& imgA, const cv::Mat& imgB, bool save) {
    StitchPipeline pipe(opt);
    PairResult r;
    cv::Mat pano = pipe.stitchPair(imgA, imgB, r);
    std::printf("[%s] featuresA=%d featuresB=%d matches=%d inliers=%d reprojErr=%.3fpx\n",
                name, r.featuresA, r.featuresB, r.align.matches, r.align.inliers,
                r.align.reprojErr);

    bool ok = true;
    if (!r.ok || pano.empty()) {
        std::printf("  FAIL: stitching failed (%s)\n", r.align.reason.c_str());
        return false;
    }
    if (r.align.inliers < 10) {
        std::printf("  FAIL: too few RANSAC inliers (%d)\n", r.align.inliers);
        ok = false;
    }

    // H maps B -> A. B is the crop starting at x=300, so H ~ translate(+300, 0).
    const cv::Mat& H = r.align.H;
    const double tx = H.at<double>(0, 2) / H.at<double>(2, 2);
    const double ty = H.at<double>(1, 2) / H.at<double>(2, 2);
    std::printf("  H translation = (%.2f, %.2f)  expected (300, 0)\n", tx, ty);
    if (std::fabs(tx - 300.0) > 1.0 || std::fabs(ty) > 1.0) {
        std::printf("  FAIL: homography maps B to the wrong place\n");
        ok = false;
    }

    std::printf("  panorama size = %d x %d (expected 1000 x 700, +-1)\n", pano.cols, pano.rows);
    if (std::abs(pano.cols - tex.cols) > 1 || std::abs(pano.rows - tex.rows) > 1) {
        std::printf("  FAIL: unexpected panorama size\n");
        ok = false;
    }

    const double mad = meanAbsDiff(pano, tex);
    std::printf("  mean |pano - ground truth| = %.2f gray levels (limit 3.0)\n", mad);
    if (mad > 3.0) {
        std::printf("  FAIL: panorama does not reproduce the scene\n");
        ok = false;
    }

    if (save) {
        std::filesystem::create_directories("results");
        cv::imwrite("results/stitch_test_pano.jpg", pano);
    }
    return ok;
}

} // namespace

int main() {
    std::printf("stitch_test (static pair vs ground truth)\n");

    // Two overlapping crops of one scene: ~57% overlap, B shifted +300 px.
    cv::Mat tex = makeTexture(1000, 700);
    cv::Mat imgA = tex(cv::Rect(0, 0, 700, 700)).clone();
    cv::Mat imgB = tex(cv::Rect(300, 0, 700, 700)).clone();

    bool ok = true;

    PipelineOptions base;
    base.matcher = MatcherMode::Baseline;
    ok &= runCase("BFMatcher", base, tex, imgA, imgB, false);

    PipelineOptions v3;
    v3.matcher = MatcherMode::Gemm;
    v3.version = gemm::Version::V3;
    ok &= runCase("GEMM V3", v3, tex, imgA, imgB, true);

    std::printf("%s\n", ok ? "STITCH TEST PASSED" : "STITCH TEST FAILED");
    return ok ? 0 : 1;
}
