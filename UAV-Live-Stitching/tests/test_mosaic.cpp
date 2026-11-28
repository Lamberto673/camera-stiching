#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "vision/stitch_pipeline.h"

using namespace vision;

// Multi-photo mosaic against ground truth.
//
// Four 800x600 "photos" are rendered from one known 2000x800 scene, each with
// its own homography G_i (view pixel -> scene) that includes a small rotation
// and perspective. MosaicBuilder must recover every chained homography
// H_i->ref ~= G_0^-1 * G_i, and the mosaic must reproduce the scene.
//
// Usage: mosaic_test [dir]   (if dir is given, the 4 views are also written
//                             there, e.g. to smoke-test `uav_stitch --mode photos`)

namespace {

cv::Mat makeTexture(int w, int h, int shapes) {
    cv::RNG rng(4242);
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(235, 235, 235));
    for (int i = 0; i < shapes; ++i) {
        const cv::Scalar color(rng.uniform(20, 256), rng.uniform(20, 256), rng.uniform(20, 256));
        const int t = rng.uniform(0, 3);
        if (t == 0) {
            cv::rectangle(img, cv::Rect(rng.uniform(0, w - 60), rng.uniform(0, h - 60),
                                        rng.uniform(6, 60), rng.uniform(6, 60)), color, -1);
        } else if (t == 1) {
            cv::circle(img, cv::Point(rng.uniform(0, w), rng.uniform(0, h)),
                       rng.uniform(4, 26), color, -1);
        } else {
            cv::line(img, cv::Point(rng.uniform(0, w), rng.uniform(0, h)),
                     cv::Point(rng.uniform(0, w), rng.uniform(0, h)), color, rng.uniform(1, 3));
        }
    }
    return img;
}

cv::Mat translate(double tx, double ty) {
    cv::Mat T = cv::Mat::eye(3, 3, CV_64F);
    T.at<double>(0, 2) = tx;
    T.at<double>(1, 2) = ty;
    return T;
}

// View -> scene: rotate by `deg` about the view centre, mild perspective,
// then place the view at (x, y) in the scene.
cv::Mat viewToScene(double x, double y, double deg, double persp, cv::Size view) {
    const double cx = view.width / 2.0, cy = view.height / 2.0;
    const double a = deg * CV_PI / 180.0;
    cv::Mat R = (cv::Mat_<double>(3, 3) << std::cos(a), -std::sin(a), 0,
                                            std::sin(a),  std::cos(a), 0,
                                            persp,        0,           1);
    return translate(x + cx, y + cy) * R * translate(-cx, -cy);
}

double maxCornerError(const cv::Mat& Hest, const cv::Mat& Htrue, cv::Size s) {
    const std::vector<cv::Point2f> c = {{0, 0}, {float(s.width), 0},
                                        {float(s.width), float(s.height)}, {0, float(s.height)}};
    std::vector<cv::Point2f> a, b;
    cv::perspectiveTransform(c, a, Hest);
    cv::perspectiveTransform(c, b, Htrue);
    double m = 0.0;
    for (std::size_t i = 0; i < c.size(); ++i) m = std::max(m, double(cv::norm(a[i] - b[i])));
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::printf("mosaic_test (4 photos with rotation + perspective vs ground truth)\n");

    const cv::Mat scene = makeTexture(2000, 800, 1500);
    const cv::Size vs(800, 600);
    const std::vector<cv::Mat> G = {
        viewToScene(30, 100, 0.0, 0.0, vs),
        viewToScene(420, 80, 2.0, 2e-5, vs),
        viewToScene(800, 110, -1.5, -2e-5, vs),
        viewToScene(1170, 95, 1.0, 1e-5, vs),
    };

    std::vector<cv::Mat> views;
    for (const auto& g : G) {
        cv::Mat v;
        cv::warpPerspective(scene, v, g, vs, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                            cv::BORDER_CONSTANT, cv::Scalar(235, 235, 235));
        views.push_back(v);
    }
    if (argc > 1) {
        std::filesystem::create_directories(argv[1]);
        for (std::size_t i = 0; i < views.size(); ++i) {
            const std::string p = std::string(argv[1]) + "/view_" + std::to_string(i) + ".png";
            cv::imwrite(p, views[i]);
        }
        std::printf("views written to %s\n", argv[1]);
    }

    PipelineOptions opt;
    opt.matcher = MatcherMode::Gemm;
    opt.version = gemm::Version::V3;
    StitchPipeline pipe(opt);
    MosaicBuilder builder(pipe);

    bool ok = true;
    const cv::Mat G0inv = G[0].inv();
    for (std::size_t i = 0; i < views.size(); ++i) {
        const MosaicStep s = builder.add(views[i]);
        std::printf("  photo %zu: %-10s feat=%d match=%d inl=%d err=%.3fpx",
                    i, s.status.c_str(), s.features, s.align.matches, s.align.inliers,
                    s.align.reprojErr);
        if (!s.accepted) {
            std::printf("  FAIL: not accepted\n");
            ok = false;
            continue;
        }
        const double ce = maxCornerError(s.H_toRef, G0inv * G[i], vs);
        std::printf("  corner_err=%.2fpx%s\n", ce, ce > 2.0 ? "  FAIL (limit 2 px)" : "");
        if (ce > 2.0) ok = false;
    }

    // Compare the mosaic with the scene seen through the reference frame.
    // Rotated views are resampled twice (scene -> photo -> mosaic), which blurs
    // thin lines even with perfect homographies. So the limit is relative to an
    // ORACLE mosaic built from the true homographies: registration may add at
    // most 0.5 gray levels of error on top of that resampling floor.
    const cv::Mat& mos = builder.mosaic().image();
    if (mos.empty()) {
        std::printf("FAIL: empty mosaic\n");
        return 1;
    }
    auto madVsTruth = [&](const Mosaic& m, double* coverage) {
        const cv::Mat& img = m.image();
        const cv::Point o = m.origin();
        cv::Mat truth;   // canvas pixel -> reference frame -> scene
        cv::warpPerspective(scene, truth, G[0] * translate(-o.x, -o.y), img.size(),
                            cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT,
                            cv::Scalar(0, 0, 0));
        cv::Mat gray, diff;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
        const cv::Mat covered = gray > 0;
        cv::absdiff(img, truth, diff);
        const cv::Scalar s = cv::mean(diff, covered);
        if (coverage) *coverage = 100.0 * cv::countNonZero(covered) / double(img.total());
        return (s[0] + s[1] + s[2]) / 3.0;
    };

    Mosaic oracle;
    for (std::size_t i = 0; i < views.size(); ++i) oracle.add(views[i], G0inv * G[i]);

    double coverage = 0.0;
    const double mad = madVsTruth(builder.mosaic(), &coverage);
    const double madOracle = madVsTruth(oracle, nullptr);
    std::printf("  mosaic %dx%d (oracle %dx%d), covered %.1f%%\n", mos.cols, mos.rows,
                oracle.image().cols, oracle.image().rows, coverage);
    std::printf("  mean |mosaic - truth| = %.2f, oracle = %.2f (limit oracle + 0.5)\n",
                mad, madOracle);
    if (mad > madOracle + 0.5) {
        std::printf("  FAIL: registration error visible in the mosaic\n");
        ok = false;
    }
    if (std::abs(mos.cols - oracle.image().cols) > 2 || std::abs(mos.rows - oracle.image().rows) > 2) {
        std::printf("  FAIL: mosaic size differs from oracle\n");
        ok = false;
    }

    std::filesystem::create_directories("results");
    cv::imwrite("results/mosaic_test.jpg", mos);

    std::printf("%s\n", ok ? "MOSAIC TEST PASSED" : "MOSAIC TEST FAILED");
    return ok ? 0 : 1;
}
