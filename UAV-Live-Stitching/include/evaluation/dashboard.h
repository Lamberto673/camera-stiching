#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

#include "camera/photo_source.h"

// GCS view for the live photo demo (CLAUDE.md A4 output layer):
//   top    - current mosaic (scaled to fit)
//   bottom - latest photo of each phone with its status (received, last
//            arrival, OK / STALE / waiting, queue, drops), and metric lines
//            (version, throughput, latency, features/matches/inliers, backlog).
namespace evaluation {

struct DashboardInfo {
    camera::PhoneStatus phones[2];
    std::string headline;               // e.g. "V3 gemm 6 threads"
    std::vector<std::string> lines;     // metric lines, drawn top to bottom
    std::string help;                   // key help (bottom line)
};

cv::Mat renderDashboard(const cv::Mat& mosaic, const DashboardInfo& info,
                        int width = 1280, int mosaicHeight = 520);

} // namespace evaluation
