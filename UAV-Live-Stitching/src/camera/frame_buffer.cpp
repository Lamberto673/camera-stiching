#include "camera/frame_buffer.h"

namespace camera {

void FrameBuffer::set(cv::Mat frame, TimePoint ts) {
    std::lock_guard<std::mutex> lk(mutex_);
    frame.copyTo(frame_);
    ts_ = ts;
    has_frame_ = true;
    ++sequence_;
}

std::optional<cv::Mat> FrameBuffer::latest(TimePoint* ts) const {
    return latest(ts, nullptr);
}

std::optional<cv::Mat> FrameBuffer::latest(TimePoint* ts,
                                           std::uint64_t* seq) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!has_frame_) return std::nullopt;
    if (ts) *ts = ts_;
    if (seq) *seq = sequence_;
    return frame_.clone();
}

bool FrameBuffer::peek(TimePoint* ts, std::uint64_t* seq) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!has_frame_) return false;
    if (ts) *ts = ts_;
    if (seq) *seq = sequence_;
    return true;
}

bool FrameBuffer::has_new(TimePoint since) const {
    std::lock_guard<std::mutex> lk(mutex_);
    return has_frame_ && ts_ > since;
}

std::uint64_t FrameBuffer::sequence() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return sequence_;
}

void FrameBuffer::clear() {
    std::lock_guard<std::mutex> lk(mutex_);
    frame_.release();
    has_frame_ = false;
    sequence_ = 0;
}

} // namespace camera
