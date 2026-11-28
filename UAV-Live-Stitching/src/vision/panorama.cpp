#include "vision/panorama.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace vision {

Mosaic::Mosaic(int maxCanvasDim) : maxDim_(maxCanvasDim) {}

void Mosaic::reset() {
    canvas_.release();
    count_.release();
    origin_ = cv::Point(0, 0);
}

bool Mosaic::add(const cv::Mat& imgIn, const cv::Mat& H_toRef) {
    if (imgIn.empty() || H_toRef.empty() || H_toRef.rows != 3 || H_toRef.cols != 3)
        return false;

    cv::Mat img;
    if (imgIn.channels() == 1) cv::cvtColor(imgIn, img, cv::COLOR_GRAY2BGR);
    else if (imgIn.channels() == 4) cv::cvtColor(imgIn, img, cv::COLOR_BGRA2BGR);
    else img = imgIn;
    if (img.type() != CV_8UC3) return false;

    cv::Mat H;
    H_toRef.convertTo(H, CV_64F);
    if (H.at<double>(2, 2) < 0) H = -H;

    // Warp the image corners into the reference frame. All corners must stay
    // in front of the projection (w > 0), otherwise H folds the image.
    const double cx[4] = {0.0, double(img.cols), double(img.cols), 0.0};
    const double cy[4] = {0.0, 0.0, double(img.rows), double(img.rows)};
    double minx = 1e300, miny = 1e300, maxx = -1e300, maxy = -1e300;
    for (int c = 0; c < 4; ++c) {
        const double w = H.at<double>(2, 0) * cx[c] + H.at<double>(2, 1) * cy[c] + H.at<double>(2, 2);
        if (!(w > 1e-8)) return false;
        const double u = (H.at<double>(0, 0) * cx[c] + H.at<double>(0, 1) * cy[c] + H.at<double>(0, 2)) / w;
        const double v = (H.at<double>(1, 0) * cx[c] + H.at<double>(1, 1) * cy[c] + H.at<double>(1, 2)) / w;
        if (!std::isfinite(u) || !std::isfinite(v)) return false;
        minx = std::min(minx, u); maxx = std::max(maxx, u);
        miny = std::min(miny, v); maxy = std::max(maxy, v);
    }
    if (maxx - minx > maxDim_ || maxy - miny > maxDim_) return false;

    const int fx0 = static_cast<int>(std::floor(minx));
    const int fy0 = static_cast<int>(std::floor(miny));
    const int fx1 = static_cast<int>(std::ceil(maxx));
    const int fy1 = static_cast<int>(std::ceil(maxy));

    // Create or grow the canvas so the new footprint fits.
    if (canvas_.empty()) {
        const int w = fx1 - fx0, h = fy1 - fy0;
        if (w <= 0 || h <= 0) return false;
        origin_ = cv::Point(-fx0, -fy0);
        canvas_ = cv::Mat::zeros(h, w, CV_8UC3);
        count_  = cv::Mat::zeros(h, w, CV_8UC1);
    } else {
        const int left   = std::max(0, -(fx0 + origin_.x));
        const int top    = std::max(0, -(fy0 + origin_.y));
        const int right  = std::max(0, fx1 + origin_.x - canvas_.cols);
        const int bottom = std::max(0, fy1 + origin_.y - canvas_.rows);
        if (canvas_.cols + left + right > maxDim_ || canvas_.rows + top + bottom > maxDim_)
            return false;
        if (left || top || right || bottom) {
            cv::copyMakeBorder(canvas_, canvas_, top, bottom, left, right,
                               cv::BORDER_CONSTANT, cv::Scalar::all(0));
            cv::copyMakeBorder(count_, count_, top, bottom, left, right,
                               cv::BORDER_CONSTANT, cv::Scalar::all(0));
            origin_ += cv::Point(left, top);
        }
    }

    // Region of the canvas covered by the new image.
    const int x0 = std::max(0, fx0 + origin_.x);
    const int y0 = std::max(0, fy0 + origin_.y);
    const int x1 = std::min(canvas_.cols, fx1 + origin_.x);
    const int y1 = std::min(canvas_.rows, fy1 + origin_.y);
    if (x1 <= x0 || y1 <= y0) return false;
    const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);

    // image -> (H) reference frame -> (T) ROI pixels
    cv::Mat T = cv::Mat::eye(3, 3, CV_64F);
    T.at<double>(0, 2) = origin_.x - x0;
    T.at<double>(1, 2) = origin_.y - y0;
    const cv::Mat Hroi = T * H;

    cv::Mat warped, mask;
    // BORDER_REPLICATE avoids dark fringes from interpolating with black;
    // coverage is decided by the (nearest-neighbour) mask instead.
    cv::warpPerspective(img, warped, Hroi, roi.size(), cv::INTER_LINEAR,
                        cv::BORDER_REPLICATE);
    cv::warpPerspective(cv::Mat(img.size(), CV_8UC1, cv::Scalar(255)), mask, Hroi,
                        roi.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT,
                        cv::Scalar(0));

    // Running average over all images covering each pixel. Rows are
    // independent, so they are blended in parallel (OpenCV's thread pool,
    // same pool that warpPerspective uses; output is identical to serial).
    cv::Mat canvasRoi = canvas_(roi);
    cv::Mat countRoi = count_(roi);
    cv::parallel_for_(cv::Range(0, roi.height), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const cv::Vec3b* w = warped.ptr<cv::Vec3b>(y);
            const uchar* m = mask.ptr<uchar>(y);
            cv::Vec3b* c = canvasRoi.ptr<cv::Vec3b>(y);
            uchar* n = countRoi.ptr<uchar>(y);
            for (int x = 0; x < roi.width; ++x) {
                if (!m[x]) continue;
                const int k = n[x];
                if (k == 0) {
                    c[x] = w[x];
                } else {
                    const float inv = 1.0f / static_cast<float>(k + 1);
                    for (int ch = 0; ch < 3; ++ch) {
                        c[x][ch] = cv::saturate_cast<uchar>(
                            (static_cast<float>(c[x][ch]) * k + w[x][ch]) * inv);
                    }
                }
                if (k < 255) n[x] = static_cast<uchar>(k + 1);
            }
        }
    });
    return true;
}

cv::Mat PanoramaStitcher::stitch(const cv::Mat& imgA, const cv::Mat& imgB,
                                 const cv::Mat& H) const {
    if (imgA.empty() || imgB.empty() || H.empty()) return cv::Mat();

    // A defines the reference frame; B is warped into it with H (B -> A).
    Mosaic mosaic;
    if (!mosaic.add(imgA, cv::Mat::eye(3, 3, CV_64F))) return cv::Mat();
    if (!mosaic.add(imgB, H)) return cv::Mat();
    return mosaic.image();
}

} // namespace vision
