#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <vector>

namespace vision {

// SIFT feature extraction wrapper.
//
// Produces keypoints and 128-dimensional float32 descriptors (as required by
// the project specification). SIFT itself is provided by OpenCV; it is *not*
// the optimized component (the custom GEMM matcher is).
class SiftExtractor {
public:
    explicit SiftExtractor(int nfeatures = 0);

    // Extract keypoints and descriptors from a grayscale (CV_8U) image.
    void extract(const cv::Mat& gray,
                 std::vector<cv::KeyPoint>& keypoints,
                 cv::Mat& descriptors) const;

    // Number of keypoints found in the last call (convenience).
    static std::size_t count(const cv::Mat& descriptors);

private:
    cv::Ptr<cv::SIFT> sift_;
};

} // namespace vision
