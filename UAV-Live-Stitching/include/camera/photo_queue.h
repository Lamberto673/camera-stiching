#pragma once

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

namespace camera {

// One photo that has been fully received and decoded.
struct PhotoItem {
    using Steady = std::chrono::steady_clock;
    using Wall   = std::chrono::system_clock;

    int phone = 0;                  // 0 = phone 1, 1 = phone 2
    std::uint64_t seq = 0;          // per-source arrival counter (1, 2, ...)
    std::string path;
    std::string camera;             // EXIF make + model (may be empty)

    cv::Mat image;                  // BGR, downscaled
    cv::Size original;              // decoded size before downscaling

    // Timeline (CLAUDE.md A6 pipeline metrics):
    //   captured (EXIF, phone clock) -> detected (file first seen) ->
    //   ready (fully written + decoded, queued) -> processing start/end
    Steady::time_point detected;    // file first seen by the watcher / playback tick
    Steady::time_point ready;       // stable on disk and decoded
    Wall::time_point detectedWall;  // same instant as `detected`, wall clock
    bool hasCapture = false;
    Wall::time_point captured;      // EXIF DateTimeOriginal (+ SubSec)

    // Ordering key across the two phones: capture time when available and
    // enabled, otherwise arrival (detected) time.
    Wall::time_point orderKey;

    double decode_ms = 0.0;
    double resize_ms = 0.0;
};

// Bounded FIFO for one phone. When full, the OLDEST photo is dropped (the
// mosaic should reflect the newest view of the area) and counted, so the
// backlog can never grow without limit.
class PhotoQueue {
public:
    explicit PhotoQueue(std::size_t capacity = 8) : capacity_(capacity ? capacity : 1) {}

    // Returns false if an older photo had to be dropped to make room.
    bool push(PhotoItem item);

    bool pop(PhotoItem& out);
    // Ordering key of the oldest queued photo; false if empty.
    bool headKey(PhotoItem::Wall::time_point& key) const;

    std::size_t size() const;
    std::size_t capacity() const { return capacity_; }
    std::uint64_t dropped() const;

private:
    mutable std::mutex m_;
    std::deque<PhotoItem> q_;
    std::size_t capacity_;
    std::uint64_t dropped_ = 0;
};

} // namespace camera
