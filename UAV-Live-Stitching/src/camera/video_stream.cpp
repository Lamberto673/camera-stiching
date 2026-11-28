#include "camera/video_stream.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <thread>
#include <utility>

namespace camera {

namespace {
constexpr auto kReconnectDelay = std::chrono::milliseconds(500);
constexpr auto kStaleThreshold = std::chrono::seconds(2);
} // namespace

// ---------------------------------------------------------------------------
// VideoSource
// ---------------------------------------------------------------------------

VideoSource VideoSource::parse(const std::string& spec) {
    VideoSource src;
    std::string s = spec;

    // Trim leading/trailing whitespace.
    auto is_space = [](char c) { return std::isspace(static_cast<unsigned char>(c)); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [&](char c) { return !is_space(c); }));
    s.erase(std::find_if(s.rbegin(), s.rend(), [&](char c) { return !is_space(c); }).base(), s.end());

    if (s.empty()) return src;

    if (s.rfind("http://", 0) == 0 || s.rfind("https://", 0) == 0 ||
        s.rfind("rtsp://", 0) == 0) {
        src.type = Type::Url;
        src.path = s;
        return src;
    }
    if (s.rfind("file:", 0) == 0) {
        src.type = Type::File;
        src.path = s.substr(5);
        return src;
    }
    // All-digits -> webcam device index.
    bool all_digits = !s.empty() &&
        std::all_of(s.begin(), s.end(),
                    [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
    if (all_digits) {
        src.type = Type::Webcam;
        src.device_index = std::stoi(s);
        return src;
    }
    // Otherwise treat as a local file path.
    src.type = Type::File;
    src.path = s;
    return src;
}

std::string VideoSource::describe() const {
    switch (type) {
        case Type::Webcam: return "webcam:" + std::to_string(device_index);
        case Type::File:   return "file:" + path;
        case Type::Url:    return "url:" + path;
        default:           return "none";
    }
}

// ---------------------------------------------------------------------------
// VideoStream
// ---------------------------------------------------------------------------

VideoStream::VideoStream(std::string name, VideoSource source)
    : name_(std::move(name)), source_(std::move(source)) {}

VideoStream::~VideoStream() {
    stop();
}

bool VideoStream::start() {
    if (running_) return true;

    bool ok = false;
    switch (source_.type) {
        case VideoSource::Type::Webcam:
            ok = cap_.open(source_.device_index);
            break;
        case VideoSource::Type::File:
            ok = cap_.open(source_.path);
            break;
        case VideoSource::Type::Url:
            ok = cap_.open(source_.path, cv::CAP_FFMPEG);
            break;
        default:
            return false;
    }
    if (!ok) return false;

    // Files are paced at their native frame rate (they used to be decoded as
    // fast as possible, ~300 fps, which made input-FPS and drop numbers meaningless).
    if (source_.type == VideoSource::Type::File) {
        fps_ = cap_.get(cv::CAP_PROP_FPS);
        if (!(fps_ > 0.0 && fps_ < 240.0)) fps_ = 15.0;
    }
    running_ = true;
    thread_ = std::thread(&VideoStream::acquisitionLoop, this);
    return true;
}

void VideoStream::stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
    cap_.release();
}

bool VideoStream::is_open() const { return cap_.isOpened(); }
bool VideoStream::running() const { return running_; }
const std::string& VideoStream::name() const { return name_; }

void VideoStream::acquisitionLoop() {
    using Clock = FrameBuffer::Clock;
    const bool paced = source_.type == VideoSource::Type::File && fps_ > 0.0;
    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(paced ? 1.0 / fps_ : 0.0));
    auto nextFrame = Clock::now();
    while (running_) {
        if (paced) {
            std::this_thread::sleep_until(nextFrame);
            nextFrame += period;
            if (Clock::now() - nextFrame > std::chrono::seconds(1)) nextFrame = Clock::now();
        }
        cv::Mat frame;
        if (cap_.read(frame) && !frame.empty()) {
            frames_received_.fetch_add(1, std::memory_order_relaxed);
            buffer_.set(frame, FrameBuffer::Clock::now());
            frames_written_.fetch_add(1, std::memory_order_relaxed);
        } else if (source_.type == VideoSource::Type::File) {
            // Loop local files so offline testing can run continuously.
            cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap_.grab()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        } else {
            // Reconnect network/webcam sources after a short delay.
            cap_.release();
            std::this_thread::sleep_for(kReconnectDelay);
            switch (source_.type) {
                case VideoSource::Type::Webcam: cap_.open(source_.device_index); break;
                case VideoSource::Type::Url:    cap_.open(source_.path, cv::CAP_FFMPEG); break;
                default: break;
            }
        }
    }
}

bool VideoStream::grab_latest(cv::Mat& out, FrameBuffer::TimePoint* ts) const {
    std::uint64_t seq = 0;
    auto f = buffer_.latest(ts, &seq);
    if (!f) return false;
    if (seq == last_consumed_seq_.load(std::memory_order_relaxed)) return false;

    out = std::move(*f);
    last_consumed_seq_.store(seq, std::memory_order_relaxed);
    frames_consumed_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool VideoStream::has_new(FrameBuffer::TimePoint since) const {
    return buffer_.has_new(since);
}

bool VideoStream::peek_new(FrameBuffer::TimePoint* ts) const {
    std::uint64_t seq = 0;
    if (!buffer_.peek(ts, &seq)) return false;
    return seq != last_consumed_seq_.load(std::memory_order_relaxed);
}

std::uint64_t VideoStream::frames_received() const {
    return frames_received_.load(std::memory_order_relaxed);
}

std::uint64_t VideoStream::frames_superseded() const {
    const std::uint64_t written = frames_written_.load(std::memory_order_relaxed);
    const std::uint64_t consumed = frames_consumed_.load(std::memory_order_relaxed);
    return written > consumed ? written - consumed : 0;
}

bool VideoStream::stale() const {
    FrameBuffer::TimePoint ts;
    auto f = buffer_.latest(&ts);
    if (!f) return true;
    return (FrameBuffer::Clock::now() - ts) > kStaleThreshold;
}

} // namespace camera
