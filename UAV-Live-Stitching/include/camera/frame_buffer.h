#pragma once

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>

namespace camera {

// Thread-safe "latest frame" buffer.
//
// The acquisition thread writes frames as fast as they arrive; the consumer
// reads only the most recent frame. This keeps latency bounded and avoids an
// ever-growing backlog (excess frames are dropped by design).
class FrameBuffer {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    // Producer: store a new frame, replacing any older one.
    void set(cv::Mat frame, TimePoint ts);

    // Consumer: retrieve the latest frame (copy), if any. Returns nullopt when
    // no frame has arrived yet. Optionally returns timestamp and sequence.
    std::optional<cv::Mat> latest(TimePoint* ts = nullptr) const;
    std::optional<cv::Mat> latest(TimePoint* ts, std::uint64_t* seq) const;

    // Timestamp + sequence of the latest frame without copying it.
    bool peek(TimePoint* ts, std::uint64_t* seq) const;

    // True if a frame newer than `since` is available.
    bool has_new(TimePoint since) const;

    // Frame sequence number of the most recently stored frame (0 if none).
    std::uint64_t sequence() const;

    void clear();

private:
    mutable std::mutex mutex_;
    cv::Mat frame_;
    TimePoint ts_{};
    std::uint64_t sequence_ = 0;
    bool has_frame_ = false;
};

} // namespace camera
