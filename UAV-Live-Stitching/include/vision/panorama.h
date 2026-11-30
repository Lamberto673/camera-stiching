#pragma once

#include <opencv2/core.hpp>

namespace vision {

// Panorama composition: warp + blend two images into a single horizontal
// panorama given the homography that maps image B into image A's frame.
class PanoramaStitcher {
public:
    // Stitch imgA and imgB. `H` maps points in B to points in A.
    // Returns the composed panorama (BGR). Returns an empty matrix on failure.
    cv::Mat stitch(const cv::Mat& imgA, const cv::Mat& imgB,
                   const cv::Mat& H) const;
};

} // namespace vision
