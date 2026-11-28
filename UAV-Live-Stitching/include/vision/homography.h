#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace vision {

// Homography estimation with RANSAC outlier rejection (Checkpoint 1 uses
// OpenCV's findHomography; the input matches are the output of the matcher).
class HomographyEstimator {
public:
    // Estimate a 3x3 homography mapping `src` points onto `dst` points.
    // `inlierMask` marks which correspondences are RANSAC inliers.
    // Returns an empty matrix if estimation fails (too few points / no model).
    cv::Mat estimate(const std::vector<cv::Point2f>& src,
                     const std::vector<cv::Point2f>& dst,
                     std::vector<uchar>& inlierMask,
                     double ransacReprojThreshold = 3.0) const;

    // Number of inliers in a mask.
    static int countInliers(const std::vector<uchar>& mask);

    // Mean reprojection error (pixels) of the inlier correspondences under H.
    // Returns -1.0 when there are no inliers or H is invalid.
    static double reprojectionError(const std::vector<cv::Point2f>& src,
                                    const std::vector<cv::Point2f>& dst,
                                    const cv::Mat& H,
                                    const std::vector<uchar>& inlierMask);
};

} // namespace vision
