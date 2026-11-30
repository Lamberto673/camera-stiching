#include "vision/panorama.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace vision {

cv::Mat PanoramaStitcher::stitch(const cv::Mat& imgA, const cv::Mat& imgB,
                                 const cv::Mat& H) const {
    if (imgA.empty() || imgB.empty() || H.empty()) return cv::Mat();

    // Work in 3-channel colour space for blending.
    cv::Mat A, B;
    if (imgA.channels() == 1) cv::cvtColor(imgA, A, cv::COLOR_GRAY2BGR);
    else A = imgA;
    if (imgB.channels() == 1) cv::cvtColor(imgB, B, cv::COLOR_GRAY2BGR);
    else B = imgB;

    // Corners of B mapped into A's coordinate frame by H.
    const std::vector<cv::Point2f> cornersB = {
        {0.0f, 0.0f},
        {static_cast<float>(B.cols), 0.0f},
        {static_cast<float>(B.cols), static_cast<float>(B.rows)},
        {0.0f, static_cast<float>(B.rows)}};
    std::vector<cv::Point2f> cornersBw;
    cv::perspectiveTransform(cornersB, cornersBw, H);

    // Combined bounding box of A and the warped B.
    double xmin = 0.0, ymin = 0.0;
    double xmax = static_cast<double>(A.cols);
    double ymax = static_cast<double>(A.rows);
    for (const auto& p : cornersBw) {
        xmin = std::min(xmin, static_cast<double>(p.x));
        ymin = std::min(ymin, static_cast<double>(p.y));
        xmax = std::max(xmax, static_cast<double>(p.x));
        ymax = std::max(ymax, static_cast<double>(p.y));
    }

    // Translation that brings everything into non-negative coordinates.
    const double dx = -xmin;
    const double dy = -ymin;
    const int w = static_cast<int>(std::ceil(xmax - xmin));
    const int h = static_cast<int>(std::ceil(ymax - ymin));

    cv::Mat T = cv::Mat::eye(3, 3, CV_64F);
    T.at<double>(0, 2) = dx;
    T.at<double>(1, 2) = dy;
    const cv::Mat Hw = T * H;   // map B -> (H) A-frame -> (T) canvas

    // Warp B and its coverage mask into the panorama canvas.
    cv::Mat warpedB;
    cv::warpPerspective(B, warpedB, Hw, cv::Size(w, h), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    cv::Mat maskB;
    cv::warpPerspective(cv::Mat(B.size(), CV_8UC1, cv::Scalar(255)), maskB, Hw,
                        cv::Size(w, h), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(0));

    // Place A on the canvas (translated), with its own coverage mask.
    const int ox = static_cast<int>(std::round(dx));
    const int oy = static_cast<int>(std::round(dy));
    cv::Mat canvas(h, w, CV_8UC3, cv::Scalar(0, 0, 0));
    A.copyTo(canvas(cv::Rect(ox, oy, A.cols, A.rows)));
    cv::Mat maskA(h, w, CV_8UC1, cv::Scalar(0));
    maskA(cv::Rect(ox, oy, A.cols, A.rows)).setTo(255);

    // Compose:
    //   A-only  -> A
    //   B-only  -> B
    //   overlap -> linear 0.5*A + 0.5*B
    cv::Mat result = canvas.clone();

    cv::Mat notMaskA;
    cv::bitwise_not(maskA, notMaskA);
    cv::Mat bOnly;
    cv::bitwise_and(maskB, notMaskA, bOnly);
    warpedB.copyTo(result, bOnly);

    cv::Mat overlap;
    cv::bitwise_and(maskA, maskB, overlap);
    cv::Mat blended;
    cv::addWeighted(canvas, 0.5, warpedB, 0.5, 0.0, blended);
    blended.copyTo(result, overlap);

    return result;
}

} // namespace vision
