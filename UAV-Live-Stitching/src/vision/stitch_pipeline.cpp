#include "vision/stitch_pipeline.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>

namespace vision {

namespace {
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
} // namespace

StitchPipeline::StitchPipeline(const PipelineOptions& opt)
    : opt_(opt), sift_(opt.sift_features) {}

Features StitchPipeline::detect(const cv::Mat& img) const {
    Features f;
    if (img.empty()) return f;

    auto t0 = Clock::now();
    cv::Mat gray;
    if (img.channels() == 3) cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    else if (img.channels() == 4) cv::cvtColor(img, gray, cv::COLOR_BGRA2GRAY);
    else gray = img;
    f.gray_ms = msSince(t0);

    t0 = Clock::now();
    sift_.extract(gray, f.kp, f.desc);
    f.sift_ms = msSince(t0);
    return f;
}

AlignResult StitchPipeline::align(const Features& A, const Features& B) const {
    AlignResult r;
    if (A.count() == 0 || B.count() == 0) {
        r.reason = "no features";
        return r;
    }

    // Queries = A's descriptors (M rows), train = B's (N rows).
    MatchOptions mo;
    mo.ratio_threshold = opt_.ratio;
    mo.knn = config::KNN;
    const std::vector<cv::DMatch> matches =
        (opt_.matcher == MatcherMode::Gemm)
            ? matcher_.matchGemm(A.desc, B.desc, opt_.version, mo, &r.match)
            : matcher_.match(A.desc, B.desc, mo, &r.match);
    r.matches = static_cast<int>(matches.size());
    if (r.matches < 4) {
        r.reason = "too few matches";
        return r;
    }

    // H must map B -> A (PanoramaStitcher / Mosaic contract), so the source
    // points come from B (trainIdx) and the destination points from A (queryIdx).
    std::vector<cv::Point2f> ptsB, ptsA;
    ptsB.reserve(matches.size());
    ptsA.reserve(matches.size());
    for (const auto& m : matches) {
        ptsB.push_back(B.kp[m.trainIdx].pt);
        ptsA.push_back(A.kp[m.queryIdx].pt);
    }

    const auto t0 = Clock::now();
    std::vector<uchar> inlierMask;
    r.H = homography_.estimate(ptsB, ptsA, inlierMask, opt_.ransac_thresh);
    r.ransac_ms = msSince(t0);
    r.inliers = HomographyEstimator::countInliers(inlierMask);
    if (r.H.empty()) {
        r.reason = "homography failed";
        return r;
    }
    r.reprojErr = HomographyEstimator::reprojectionError(ptsB, ptsA, r.H, inlierMask);
    if (r.inliers < opt_.min_inliers) {
        r.reason = "too few inliers";
        return r;
    }
    r.ok = true;
    return r;
}

cv::Mat StitchPipeline::stitchPair(const cv::Mat& imgA, const cv::Mat& imgB,
                                   PairResult& r) const {
    r = PairResult{};
    const auto tStart = Clock::now();
    if (imgA.empty() || imgB.empty()) {
        r.align.reason = "empty image";
        return cv::Mat();
    }

    const Features fA = detect(imgA);
    const Features fB = detect(imgB);
    r.featuresA = fA.count();
    r.featuresB = fB.count();
    r.gray_ms = fA.gray_ms + fB.gray_ms;
    r.sift_ms = fA.sift_ms + fB.sift_ms;

    r.align = align(fA, fB);
    if (!r.align.ok) {
        r.total_ms = msSince(tStart);
        return cv::Mat();
    }

    const auto t0 = Clock::now();
    cv::Mat pano = stitcher_.stitch(imgA, imgB, r.align.H);
    r.compose_ms = msSince(t0);
    r.total_ms = msSince(tStart);
    r.ok = !pano.empty();
    if (!r.ok) r.align.reason = "compose failed";
    return pano;
}

// --------------------------------------------------------------------------

MosaicBuilder::MosaicBuilder(const StitchPipeline& pipe, int maxCanvasDim,
                             int maxAttempts, int keepRecent)
    : pipe_(pipe), mosaic_(maxCanvasDim),
      maxAttempts_(std::max(1, maxAttempts)), keepRecent_(std::max(1, keepRecent)) {}

void MosaicBuilder::reset() {
    mosaic_.reset();
    recent_.clear();
    nextIndex_ = 0;
}

MosaicStep MosaicBuilder::add(const cv::Mat& img, int source) {
    MosaicStep s;
    if (img.empty()) {
        s.status = "empty_image";
        return s;
    }
    Features F = pipe_.detect(img);
    s.features = F.count();
    s.gray_ms = F.gray_ms;
    s.sift_ms = F.sift_ms;

    cv::Mat H;
    if (recent_.empty()) {
        H = cv::Mat::eye(3, 3, CV_64F);
    } else {
        // Candidate order: same phone's last, overall last, then newest first.
        std::vector<int> order;
        auto push = [&](int i) {
            if (i >= 0 && std::find(order.begin(), order.end(), i) == order.end()) order.push_back(i);
        };
        for (int i = int(recent_.size()) - 1; i >= 0; --i)
            if (recent_[i].source == source) { push(i); break; }
        for (int i = int(recent_.size()) - 1; i >= 0; --i) push(i);

        for (int i : order) {
            if (s.attempts >= maxAttempts_) break;
            ++s.attempts;
            AlignResult a = pipe_.align(recent_[i].f, F);   // maps new photo -> candidate
            s.match_all_ms += a.match.total_ms;
            s.ransac_all_ms += a.ransac_ms;
            const bool ok = a.ok;
            s.align = std::move(a);
            if (ok) {
                H = recent_[i].H * s.align.H;
                s.matchedWith = recent_[i].index;
                break;
            }
        }
        if (H.empty()) {
            s.status = s.align.reason;
            for (char& c : s.status) if (c == ' ') c = '_';
            return s;
        }
    }

    const auto t0 = Clock::now();
    const bool added = mosaic_.add(img, H);
    s.compose_ms = msSince(t0);
    if (!added) {
        s.status = "compose_rejected";
        return s;
    }

    s.status = recent_.empty() ? "reference" : "added";
    s.accepted = true;
    s.index = nextIndex_++;
    s.H_toRef = H;
    recent_.push_back(Entry{std::move(F), H, source, s.index});
    if (int(recent_.size()) > keepRecent_) recent_.erase(recent_.begin());
    return s;
}

} // namespace vision
