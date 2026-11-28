#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

#include "config/config.h"
#include "optimization/gemm.h"
#include "vision/feature_matcher.h"
#include "vision/homography.h"
#include "vision/panorama.h"
#include "vision/sift_extractor.h"

namespace vision {

struct PipelineOptions {
    MatcherMode   matcher       = MatcherMode::Gemm;
    gemm::Version version       = gemm::Version::V0;
    int           sift_features = config::SIFT_MAX_FEATURES;  // 0 = unlimited
    float         ratio         = config::RATIO_THRESHOLD;
    double        ransac_thresh = config::RANSAC_REPROJ_THRESHOLD;
    int           min_inliers   = config::MIN_INLIERS;
};

// Keypoints + 128-d float descriptors of one image, with extraction timing.
struct Features {
    std::vector<cv::KeyPoint> kp;
    cv::Mat desc;               // CV_32F, kp.size() x 128
    double gray_ms = 0.0;
    double sift_ms = 0.0;
    int count() const { return desc.rows; }
};

// Result of registering image B against image A.
struct AlignResult {
    bool ok = false;
    std::string reason;         // why it failed (empty if ok)
    int matches = 0;            // after ratio test
    int inliers = 0;            // after RANSAC
    double reprojErr = -1.0;    // mean inlier reprojection error (px)
    cv::Mat H;                  // 3x3 CV_64F, maps B pixels -> A pixels
    MatchTiming match;          // matcher stage timings
    double ransac_ms = 0.0;
};

// Result of stitching one image pair (detect both + align + compose).
struct PairResult {
    bool ok = false;
    int featuresA = 0, featuresB = 0;
    AlignResult align;
    double gray_ms = 0.0;       // both images
    double sift_ms = 0.0;       // both images
    double compose_ms = 0.0;    // warp + blend
    double total_ms = 0.0;
};

// grayscale -> SIFT -> matcher (GEMM or BFMatcher) -> ratio test -> RANSAC
// homography -> warp + blend. The SIFT detector is created once per pipeline.
class StitchPipeline {
public:
    explicit StitchPipeline(const PipelineOptions& opt = {});

    const PipelineOptions& options() const { return opt_; }
    void setVersion(gemm::Version v) { opt_.version = v; }
    void setMatcher(MatcherMode m) { opt_.matcher = m; }

    // Grayscale + SIFT on one BGR (or gray) image.
    Features detect(const cv::Mat& img) const;

    // Match B against A and estimate H mapping B into A's frame.
    AlignResult align(const Features& A, const Features& B) const;

    // Full pair: detect A and B, align, compose. Returns the panorama in A's
    // frame (empty on failure; see r.align.reason).
    cv::Mat stitchPair(const cv::Mat& imgA, const cv::Mat& imgB, PairResult& r) const;

private:
    PipelineOptions opt_;
    SiftExtractor sift_;
    FeatureMatcher matcher_;
    HomographyEstimator homography_;
    PanoramaStitcher stitcher_;
};

// One add() of MosaicBuilder.
struct MosaicStep {
    std::string status;         // "reference", "added", or why it was skipped
    bool accepted = false;
    int index = -1;             // accepted-photo index (0 = reference), -1 if skipped
    int matchedWith = -1;       // accepted-photo index it was registered against
    int attempts = 0;           // registrations tried (each = one full GEMM match)
    int features = 0;
    double gray_ms = 0.0;
    double sift_ms = 0.0;
    AlignResult align;          // the successful (or last failed) registration
    double match_all_ms = 0.0;  // matcher time summed over all attempts
    double ransac_all_ms = 0.0;
    double compose_ms = 0.0;
    cv::Mat H_toRef;            // photo -> reference frame (if accepted)
};

// Builds a mosaic from a sequence of photos. The first accepted photo is the
// reference frame. Each new photo is registered against an already accepted
// photo (SIFT once per photo, fresh GEMM matching every time) and its
// homography is chained into the reference frame:
//     H_new->ref = H_cand->ref * H_new->cand
// Candidates, in order (at most maxAttempts): the last accepted photo from the
// SAME phone, the last accepted photo overall, then older accepted photos,
// newest first. With two phones, consecutive photos often come from different
// phones that do not overlap, so trying only "the previous photo" would fail.
// A photo that cannot be aligned to any candidate is skipped.
class MosaicBuilder {
public:
    explicit MosaicBuilder(const StitchPipeline& pipe, int maxCanvasDim = 16000,
                           int maxAttempts = 3, int keepRecent = 8);

    // `source` identifies the camera/phone (0, 1, ...).
    MosaicStep add(const cv::Mat& img, int source = 0);
    const Mosaic& mosaic() const { return mosaic_; }
    int accepted() const { return nextIndex_; }
    void reset();

private:
    struct Entry {
        Features f;
        cv::Mat H;              // photo -> reference
        int source = 0;
        int index = 0;
    };
    const StitchPipeline& pipe_;
    Mosaic mosaic_;
    std::vector<Entry> recent_;  // newest last, at most keepRecent_
    int maxAttempts_;
    int keepRecent_;
    int nextIndex_ = 0;
};

} // namespace vision
