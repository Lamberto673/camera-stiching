#pragma once

#include <opencv2/core.hpp>

namespace vision {

// Incremental mosaic in the coordinate frame of a reference image (normally
// the first photo). Each add() warps one image into the canvas with a
// homography that maps the image's pixels to reference-frame coordinates; the
// canvas grows as needed. Overlapping pixels are averaged over all images
// that cover them (for two images this is the linear 0.5*A + 0.5*B blend).
// Only the region covered by the new image is touched, so an update costs
// O(image size), not O(canvas size).
class Mosaic {
public:
    // Maximum canvas width/height in pixels. add() refuses an image whose
    // warped footprint would exceed it (protects against degenerate H).
    explicit Mosaic(int maxCanvasDim = 16000);

    void reset();
    bool empty() const { return canvas_.empty(); }

    // H_toRef maps points of `img` to reference-frame points (3x3, CV_64F).
    // Returns false (and leaves the mosaic unchanged) if the warped image is
    // degenerate or the canvas would exceed maxCanvasDim.
    bool add(const cv::Mat& img, const cv::Mat& H_toRef);

    // Current mosaic (BGR, CV_8UC3). Shares data with the internal canvas.
    const cv::Mat& image() const { return canvas_; }

    // Translation from reference-frame coordinates to canvas pixels.
    cv::Point origin() const { return origin_; }

private:
    int maxDim_;
    cv::Mat canvas_;   // CV_8UC3
    cv::Mat count_;    // CV_8UC1: how many images cover each pixel
    cv::Point origin_{0, 0};
};

// Panorama composition of a single pair: warp + blend imgB into imgA's frame.
class PanoramaStitcher {
public:
    // Stitch imgA and imgB. `H` maps points in B to points in A
    // (i.e. findHomography(ptsB, ptsA)). Returns the composed panorama (BGR),
    // or an empty matrix on failure.
    cv::Mat stitch(const cv::Mat& imgA, const cv::Mat& imgB,
                   const cv::Mat& H) const;
};

} // namespace vision
