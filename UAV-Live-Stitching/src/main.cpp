#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "camera/video_stream.h"
#include "config/config.h"
#include "optimization/gemm.h"
#include "vision/feature_matcher.h"
#include "vision/homography.h"
#include "vision/panorama.h"
#include "vision/sift_extractor.h"

using namespace camera;
using namespace vision;

namespace {

struct StitchStats {
    int featuresA = 0;
    int featuresB = 0;
    int matches   = 0;
    int inliers   = 0;
    double reprojErr = -1.0; // mean reprojection error (pixels)
    bool ok       = false;
};

gemm::Version parseVersion(const std::string& s) {
    if (s == "V0" || s == "v0" || s == "0") return gemm::Version::V0;
    if (s == "V1" || s == "v1" || s == "1") return gemm::Version::V1;
    if (s == "V2" || s == "v2" || s == "2") return gemm::Version::V2;
    if (s == "V3" || s == "v3" || s == "3") return gemm::Version::V3;
    return gemm::Version::V0;
}

cv::Mat stitchPair(const cv::Mat& imgA, const cv::Mat& imgB, StitchStats& stats,
                   MatcherMode mode, gemm::Version version) {
    stats = StitchStats{};
    if (imgA.empty() || imgB.empty()) return cv::Mat();

    cv::Mat gA, gB;
    cv::cvtColor(imgA, gA, cv::COLOR_BGR2GRAY);
    cv::cvtColor(imgB, gB, cv::COLOR_BGR2GRAY);

    SiftExtractor sift(config::SIFT_MAX_FEATURES);
    std::vector<cv::KeyPoint> kpA, kpB;
    cv::Mat dA, dB;
    sift.extract(gA, kpA, dA);
    sift.extract(gB, kpB, dB);
    stats.featuresA = static_cast<int>(SiftExtractor::count(dA));
    stats.featuresB = static_cast<int>(SiftExtractor::count(dB));
    if (stats.featuresA == 0 || stats.featuresB == 0) return cv::Mat();

    FeatureMatcher matcher;
    MatchOptions mo;
    mo.ratio_threshold = config::RATIO_THRESHOLD;
    mo.knn = config::KNN;

    std::vector<cv::DMatch> matches;
    if (mode == MatcherMode::Gemm) {
        matches = matcher.matchGemm(dA, dB, version, mo);
    } else {
        matches = matcher.match(dA, dB, mo);
    }
    stats.matches = static_cast<int>(matches.size());
    if (stats.matches < 4) return cv::Mat();

    std::vector<cv::Point2f> src, dst;
    src.reserve(matches.size());
    dst.reserve(matches.size());
    for (const auto& m : matches) {
        src.push_back(kpA[m.queryIdx].pt);
        dst.push_back(kpB[m.trainIdx].pt);
    }

    HomographyEstimator he;
    std::vector<uchar> inlierMask;
    cv::Mat H = he.estimate(src, dst, inlierMask, config::RANSAC_REPROJ_THRESHOLD);
    stats.inliers = HomographyEstimator::countInliers(inlierMask);
    if (H.empty()) return cv::Mat();
    stats.reprojErr = HomographyEstimator::reprojectionError(src, dst, H, inlierMask);

    PanoramaStitcher stitcher;
    cv::Mat pano = stitcher.stitch(imgA, imgB, H);
    stats.ok = !pano.empty();
    return pano;
}

void printUsage(const char* argv0) {
    std::printf(
        "UAV Live Stitching (Checkpoint 2)\n"
        "Usage: %s [options]\n"
        "  --mode static       Stitch two static images.\n"
        "                      Requires --img1 <path> --img2 <path> [--out <path>]\n"
        "  --mode live         Live dual-stream stitching (default).\n"
        "  --cam1/--cam2 <spec>  source spec: webcam index, file:<path>, or http(s):// URL\n"
        "  --version V0|V1|V2|V3  GEMM optimization version (default V0)\n"
        "  --matcher gemm|baseline  matching implementation (default gemm)\n"
        "  --threads <N>       OpenMP threads for V3 (default = OpenMP default)\n"
        "  --out <path>        Static output panorama (default results/pano.jpg)\n"
        "  --frames <N>        Live mode: process N frame pairs then exit (0 = infinite)\n"
        "  --no-display        Do not open windows (headless)\n"
        "  --help              Show this help\n",
        argv0);
}

std::string statusText(const StitchStats& st, double fps, double lat_ms,
                       const VideoStream& s1, const VideoStream& s2,
                       gemm::Version v, MatcherMode mode) {
    char buf[512];
    const char* modeStr = (mode == MatcherMode::Gemm) ? "gemm" : "baseline";
    std::snprintf(buf, sizeof(buf),
                  "fps=%.1f lat=%.1fms %s/%s feat=%d/%d match=%d inl=%d err=%.2f | %s rx=%llu | %s rx=%llu",
                  fps, lat_ms, modeStr, gemm::version_name(v),
                  st.featuresA, st.featuresB, st.matches, st.inliers, st.reprojErr,
                  s1.name().c_str(), (unsigned long long)s1.frames_received(),
                  s2.name().c_str(), (unsigned long long)s2.frames_received());
    return std::string(buf);
}

void drawStatus(cv::Mat& img, const std::string& text) {
    cv::rectangle(img, cv::Point(6, 2),
                  cv::Point(8 + static_cast<int>(text.size()) * 9 + 8, 28),
                  cv::Scalar(0, 0, 0), -1);
    cv::putText(img, text, cv::Point(12, 22), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
}

int runStatic(const std::string& img1, const std::string& img2,
              const std::string& out, bool display,
              MatcherMode mode, gemm::Version version) {
    cv::Mat A = cv::imread(img1);
    cv::Mat B = cv::imread(img2);
    if (A.empty() || B.empty()) {
        std::cerr << "Failed to load images: " << img1 << ", " << img2 << "\n";
        return 1;
    }

    StitchStats st;
    cv::Mat pano = stitchPair(A, B, st, mode, version);
    if (pano.empty()) {
        std::cerr << "Stitching failed "
                  << "(featuresA=" << st.featuresA << " featuresB=" << st.featuresB
                  << " matches=" << st.matches << " inliers=" << st.inliers << ")\n";
        return 1;
    }

    cv::imwrite(out, pano);
    std::printf("version=%s matcher=%s featuresA=%d featuresB=%d matches=%d inliers=%d reprojErr=%.3fpx out=%s (%dx%d)\n",
                gemm::version_name(version),
                (mode == MatcherMode::Gemm) ? "gemm" : "baseline",
                st.featuresA, st.featuresB, st.matches, st.inliers, st.reprojErr,
                out.c_str(), pano.cols, pano.rows);

    if (display) {
        cv::imshow("panorama", pano);
        cv::waitKey(0);
    }
    return 0;
}

int runLive(const std::string& cam1, const std::string& cam2,
            std::uint64_t frameLimit, bool display,
            MatcherMode mode, gemm::Version version) {
    VideoStream s1("cam1", VideoSource::parse(cam1));
    VideoStream s2("cam2", VideoSource::parse(cam2));

    if (VideoSource::parse(cam1).type == VideoSource::Type::None ||
        VideoSource::parse(cam2).type == VideoSource::Type::None) {
        std::cerr << "Invalid camera source spec\n";
        return 1;
    }

    if (!s1.start() || !s2.start()) {
        std::cerr << "Failed to start video sources (cam1=" << cam1
                  << " cam2=" << cam2 << ")\n";
        return 1;
    }

    std::printf("Live mode: cam1=%s cam2=%s version=%s matcher=%s (press q to quit)\n",
                s1.name().c_str(), s2.name().c_str(),
                gemm::version_name(version),
                (mode == MatcherMode::Gemm) ? "gemm" : "baseline");

    std::uint64_t panos = 0;
    std::uint64_t windowPanos = 0;
    std::uint64_t prevRx1 = 0, prevRx2 = 0;
    StitchStats lastStats;
    auto windowStart = std::chrono::steady_clock::now();
    double fps = 0.0;
    double emaMs = 0.0;
    bool haveEma = false;

    while (true) {
        cv::Mat f1, f2;
        const bool g1 = s1.grab_latest(f1);
        const bool g2 = s2.grab_latest(f2);

        if (g1 && g2 && !f1.empty() && !f2.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            StitchStats st;
            cv::Mat pano = stitchPair(f1, f2, st, mode, version);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();

            if (!pano.empty()) {
                ++panos;
                ++windowPanos;
                lastStats = st;
                emaMs = haveEma ? 0.9 * emaMs + 0.1 * ms : ms;
                haveEma = true;

                if (display) {
                    cv::Mat view = pano;
                    if (view.cols > config::DISPLAY_WIDTH) {
                        const double scale = double(config::DISPLAY_WIDTH) / view.cols;
                        cv::resize(view, view, cv::Size(), scale, scale);
                    }
                    drawStatus(view, statusText(st, fps, emaMs, s1, s2, version, mode));
                    cv::imshow("panorama", view);
                    const int key = cv::waitKey(1);
                    if (key == 'q' || key == 27) break;
                }
            }
        } else if (display) {
            cv::waitKey(1);
        }

        const auto now = std::chrono::steady_clock::now();
        if (now - windowStart >= std::chrono::seconds(1)) {
            const double elapsed = std::chrono::duration<double>(now - windowStart).count();
            fps = windowPanos / elapsed;
            const std::uint64_t rx1 = s1.frames_received();
            const std::uint64_t rx2 = s2.frames_received();
            const double inFps1 = double(rx1 - prevRx1) / elapsed;
            const double inFps2 = double(rx2 - prevRx2) / elapsed;
            prevRx1 = rx1;
            prevRx2 = rx2;
            std::printf("[live] outFps=%.1f lat=%.1fms inFps=%.0f/%.0f drop=%llu/%llu err=%.2fpx\n",
                        fps, emaMs, inFps1, inFps2,
                        (unsigned long long)s1.frames_dropped(),
                        (unsigned long long)s2.frames_dropped(),
                        lastStats.reprojErr);
            windowPanos = 0;
            windowStart = now;
        }

        if (frameLimit > 0 && panos >= frameLimit) break;
    }

    s1.stop();
    s2.stop();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "live";
    std::string img1, img2, out = "results/pano.jpg";
    std::string cam1 = "0", cam2 = "0";
    std::uint64_t frameLimit = 0;
    bool display = config::DEFAULT_DISPLAY;
    gemm::Version version = gemm::Version::V0;
    MatcherMode matcherMode = MatcherMode::Gemm;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--mode") mode = next();
        else if (a == "--img1") img1 = next();
        else if (a == "--img2") img2 = next();
        else if (a == "--out") out = next();
        else if (a == "--cam1") cam1 = next();
        else if (a == "--cam2") cam2 = next();
        else if (a == "--version") version = parseVersion(next());
        else if (a == "--matcher") {
            const std::string m = next();
            matcherMode = (m == "baseline") ? MatcherMode::Baseline : MatcherMode::Gemm;
        }
        else if (a == "--threads") gemm::set_num_threads(std::stoi(next()));
        else if (a == "--frames") frameLimit = static_cast<std::uint64_t>(std::stoull(next()));
        else if (a == "--no-display") display = false;
        else if (a == "--help" || a == "-h") { printUsage(argv[0]); return 0; }
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    if (mode == "static") {
        if (img1.empty() || img2.empty()) {
            std::cerr << "--img1 and --img2 are required in static mode\n";
            return 1;
        }
        return runStatic(img1, img2, out, display, matcherMode, version);
    }

    if (mode == "live") {
        return runLive(cam1, cam2, frameLimit, display, matcherMode, version);
    }

    std::cerr << "Unknown mode: " << mode << " (expected static or live)\n";
    return 1;
}
