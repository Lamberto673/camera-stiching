#include "vision/homography.h"

#include <opencv2/calib3d.hpp>

#include <cmath>

#include "config/config.h"

namespace vision {

cv::Mat HomographyEstimator::estimate(const std::vector<cv::Point2f>& src,
                                      const std::vector<cv::Point2f>& dst,
                                      std::vector<uchar>& inlierMask,
                                      double ransacReprojThreshold) const {
    inlierMask.clear();
    if (src.size() < 4 || src.size() != dst.size()) return cv::Mat();

    // RANSAC outlier rejection + homography estimation (OpenCV).
    return cv::findHomography(src, dst, cv::RANSAC, ransacReprojThreshold,
                              inlierMask, config::RANSAC_MAX_ITERS,
                              config::RANSAC_CONFIDENCE);
}

int HomographyEstimator::countInliers(const std::vector<uchar>& mask) {
    int n = 0;
    for (uchar v : mask) {
        if (v) ++n;
    }
    return n;
}

double HomographyEstimator::reprojectionError(
    const std::vector<cv::Point2f>& src,
    const std::vector<cv::Point2f>& dst,
    const cv::Mat& H,
    const std::vector<uchar>& inlierMask) {
    if (H.empty() || src.size() != dst.size()) return -1.0;

    double sum = 0.0;
    int n = 0;
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (!inlierMask[i]) continue;
        const double x = src[i].x;
        const double y = src[i].y;
        const double w = H.at<double>(2, 0) * x + H.at<double>(2, 1) * y + H.at<double>(2, 2);
        if (std::fabs(w) < 1e-12) continue;
        const double u = (H.at<double>(0, 0) * x + H.at<double>(0, 1) * y + H.at<double>(0, 2)) / w;
        const double v = (H.at<double>(1, 0) * x + H.at<double>(1, 1) * y + H.at<double>(1, 2)) / w;
        const double dx = u - dst[i].x;
        const double dy = v - dst[i].y;
        sum += std::sqrt(dx * dx + dy * dy);
        ++n;
    }
    return n > 0 ? sum / static_cast<double>(n) : -1.0;
}

} // namespace vision
