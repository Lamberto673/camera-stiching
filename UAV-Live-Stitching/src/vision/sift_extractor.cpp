#include "vision/sift_extractor.h"

#include <opencv2/imgproc.hpp>

namespace vision {

SiftExtractor::SiftExtractor(int nfeatures) {
    sift_ = cv::SIFT::create(nfeatures);
}

void SiftExtractor::extract(const cv::Mat& gray,
                            std::vector<cv::KeyPoint>& keypoints,
                            cv::Mat& descriptors) const {
    keypoints.clear();
    descriptors.release();
    if (gray.empty()) return;

    cv::Mat g;
    if (gray.channels() == 3 || gray.channels() == 4) {
        cv::cvtColor(gray, g, cv::COLOR_BGR2GRAY);
    } else {
        g = gray;
    }

    sift_->detectAndCompute(g, cv::noArray(), keypoints, descriptors);
    // OpenCV SIFT returns CV_32F descriptors with 128 columns by default,
    // matching the project specification (128-dim float descriptors).
}

std::size_t SiftExtractor::count(const cv::Mat& descriptors) {
    return descriptors.empty() ? 0 : static_cast<std::size_t>(descriptors.rows);
}

} // namespace vision
