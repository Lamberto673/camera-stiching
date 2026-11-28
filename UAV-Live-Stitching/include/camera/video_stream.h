#pragma once

#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>

#include "camera/frame_buffer.h"

namespace camera {

// A single video source specification. Supports:
//   - webcam by device index  (e.g. "0")
//   - local video file        (e.g. "file:C:/videos/a.mp4")
//   - HTTP/RTSP network URL   (e.g. "http://192.168.1.10:8080/video")
// The two smartphones are simulated by two such sources.
struct VideoSource {
    enum class Type { None, Webcam, File, Url };

    Type        type         = Type::None;
    int         device_index = -1;
    std::string path;        // file path or URL

    // Parse a source string into a VideoSource. Returns Type::None on error.
    static VideoSource parse(const std::string& spec);
    std::string describe() const;
};

// Independent video acquisition for one stream. Spawns a dedicated thread that
// decodes frames and stores the latest one in a FrameBuffer.
class VideoStream {
public:
    VideoStream(std::string name, VideoSource source);
    ~VideoStream();

    VideoStream(const VideoStream&) = delete;
    VideoStream& operator=(const VideoStream&) = delete;

    bool start();            // open source + spawn acquisition thread
    void stop();             // stop thread + release source
    bool is_open() const;
    bool running() const;
    const std::string& name() const;

    // Consumer API ----------------------------------------------------------
    bool grab_latest(cv::Mat& out,
                     FrameBuffer::TimePoint* ts = nullptr) const;
    bool has_new(FrameBuffer::TimePoint since) const;
    // True if a frame not yet consumed is waiting; gives its capture timestamp
    // without copying it (used to pair the two cameras by time).
    bool peek_new(FrameBuffer::TimePoint* ts) const;

    // Stats -----------------------------------------------------------------
    std::uint64_t frames_received() const;
    // Frames decoded but replaced by a newer one before the pipeline read them
    // (latest-frame buffer: by design, bounds latency). Rate = superseded/received.
    std::uint64_t frames_superseded() const;
    std::uint64_t frames_dropped() const { return frames_superseded(); }
    double source_fps() const { return fps_; }  // file: native FPS used for pacing
    bool stale() const;                     // no frame received recently

private:
    void acquisitionLoop();

    std::string name_;
    VideoSource source_;
    cv::VideoCapture cap_;
    double fps_ = 0.0;
    FrameBuffer buffer_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<std::uint64_t> frames_received_{0};
    std::atomic<std::uint64_t> frames_written_{0};
    mutable std::atomic<std::uint64_t> frames_consumed_{0};
    mutable std::atomic<std::uint64_t> last_consumed_seq_{0};
};

} // namespace camera
