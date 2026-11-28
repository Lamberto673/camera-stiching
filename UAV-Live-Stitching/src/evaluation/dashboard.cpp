#include "evaluation/dashboard.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>

namespace evaluation {

namespace {

const cv::Scalar kBg(28, 28, 28), kText(230, 230, 230), kDim(150, 150, 150),
                 kOk(90, 200, 90), kWarn(60, 170, 250), kBad(80, 80, 230);

void text(cv::Mat& img, const std::string& s, cv::Point p, const cv::Scalar& c,
          double scale = 0.5, int thick = 1) {
    cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, c, thick, cv::LINE_AA);
}

// Fit `src` inside `box` (keeping aspect ratio), centred, on dst.
void blitFit(cv::Mat& dst, const cv::Mat& src, const cv::Rect& box) {
    if (src.empty() || box.width <= 0 || box.height <= 0) return;
    const double s = std::min(double(box.width) / src.cols, double(box.height) / src.rows);
    const int w = std::max(1, int(src.cols * s)), h = std::max(1, int(src.rows * s));
    cv::Mat r;
    cv::resize(src, r, cv::Size(w, h), 0, 0, s < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
    if (r.channels() == 1) cv::cvtColor(r, r, cv::COLOR_GRAY2BGR);
    r.copyTo(dst(cv::Rect(box.x + (box.width - w) / 2, box.y + (box.height - h) / 2, w, h)));
}

} // namespace

cv::Mat renderDashboard(const cv::Mat& mosaic, const DashboardInfo& info, int width,
                        int mosaicHeight) {
    const int panelH = 230;
    cv::Mat view(mosaicHeight + panelH, width, CV_8UC3, kBg);

    // Mosaic
    const cv::Rect mbox(8, 8, width - 16, mosaicHeight - 16);
    if (mosaic.empty()) {
        text(view, "waiting for the first photo...", cv::Point(mbox.x + 20, mbox.y + 40), kDim, 0.8);
    } else {
        blitFit(view, mosaic, mbox);
    }
    cv::line(view, cv::Point(0, mosaicHeight), cv::Point(width, mosaicHeight), cv::Scalar(70, 70, 70));

    // Phones
    const int y0 = mosaicHeight + 8;
    for (int i = 0; i < 2; ++i) {
        const camera::PhoneStatus& p = info.phones[i];
        const int x0 = 8 + i * 250;
        const cv::Rect tb(x0, y0 + 22, 240, 135);
        cv::rectangle(view, tb, cv::Scalar(60, 60, 60), 1);
        blitFit(view, p.thumbnail, tb);

        std::string state = "waiting";
        cv::Scalar sc = kDim;
        if (p.everReceived) {
            state = p.stale ? "STALE" : "OK";
            sc = p.stale ? kBad : kOk;
        }
        text(view, p.label, cv::Point(x0, y0 + 15), kText, 0.55, 1);
        text(view, state, cv::Point(x0 + 75, y0 + 15), sc, 0.55, 2);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "rx %llu  last %.1fs  q %zu",
                      (unsigned long long)p.received, p.lastAgeSec, p.queued);
        text(view, p.everReceived ? buf : "no photo yet", cv::Point(x0, y0 + 175), kText, 0.45);
        std::snprintf(buf, sizeof(buf), "drop %llu  dup %llu  bad %llu",
                      (unsigned long long)p.droppedQueueFull, (unsigned long long)p.duplicate,
                      (unsigned long long)p.corrupt);
        const bool problem = p.droppedQueueFull || p.corrupt;
        text(view, buf, cv::Point(x0, y0 + 195), problem ? kWarn : kDim, 0.45);
        std::string cam = p.camera.empty() ? "-" : p.camera;
        if (cam.size() > 30) cam = cam.substr(0, 30);
        text(view, cam, cv::Point(x0, y0 + 215), kDim, 0.42);
    }

    // Metrics
    const int mx = 8 + 2 * 250 + 12;
    text(view, info.headline, cv::Point(mx, y0 + 18), kOk, 0.65, 2);
    int y = y0 + 44;
    for (const auto& l : info.lines) {
        text(view, l, cv::Point(mx, y), kText, 0.5);
        y += 22;
        if (y > y0 + panelH - 30) break;
    }
    text(view, info.help, cv::Point(mx, y0 + panelH - 14), kDim, 0.42);
    return view;
}

} // namespace evaluation
