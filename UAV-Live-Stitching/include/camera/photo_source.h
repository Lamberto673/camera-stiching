#pragma once

#include <opencv2/core.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "camera/photo_queue.h"

// Still-photo input (phones simulate UAV cameras by taking photos).
//
//   loadPhoto / listPhotos   one-shot helpers (static + photos modes)
//   PhotoSource              continuous input for the live demo:
//     Watch    - polls data/incoming/phone1 and phone2 (one thread per phone),
//                or ONE shared folder (e.g. LocalSend's destination) and tells
//                the phones apart by EXIF camera model
//     Playback - replays data/sets/<name>/phone{1,2}/ at a fixed interval
//   Each phone has its own bounded PhotoQueue; the consumer takes photos in
//   capture-time order (EXIF) across both phones.
namespace camera {

struct Photo {
    std::string path;
    cv::Mat image;              // BGR, after downscaling
    cv::Size original;          // size as decoded (after EXIF rotation)
    double decode_ms = 0.0;     // cv::imread
    double resize_ms = 0.0;     // downscale
};

// Decode `path` with cv::imread (which applies EXIF orientation by default)
// and downscale so the width is at most `maxWidth` (0 = keep full size).
// Returns false if the file is missing or cannot be decoded.
bool loadPhoto(const std::string& path, int maxWidth, Photo& out);

// Downscale `img` so its width is <= maxWidth (INTER_AREA). No-op if already
// small enough or maxWidth <= 0.
cv::Mat downscaleToWidth(const cv::Mat& img, int maxWidth);

// Image files (jpg/jpeg/png/bmp/tif/tiff/webp, case-insensitive) directly in
// `dir`, sorted by file name. Hidden files (".x") are skipped. Empty if the
// directory does not exist.
std::vector<std::string> listPhotos(const std::string& dir);

// ---------------------------------------------------------------------------

struct PhotoSourceConfig {
    enum class Mode { Watch, Playback };
    Mode mode = Mode::Watch;

    // Watch: one folder per phone ...
    std::string dir[2];
    // ... OR one shared folder; phones are told apart by EXIF camera model.
    // routeModel[i] (optional) = substring of phone i's "make model"; if empty,
    // the first camera seen becomes phone 1 and the second becomes phone 2.
    std::string sharedDir;
    std::string routeModel[2];

    int maxWidth = 1600;
    int pollMs = 200;                 // folder polling interval
    std::size_t queueCapacity = 8;    // per phone; oldest dropped when full
    double staleSec = 10.0;           // phone is STALE after this long without a photo
    bool includeExisting = false;     // watch: also process files present at start
    bool orderByCapture = true;       // order by EXIF capture time (else arrival)

    // Playback: phone i sends its k-th photo at start + offsetSec[i] + k*intervalSec.
    double intervalSec = 2.0;
    double offsetSec[2] = {0.0, 0.0};
};

struct PhoneStatus {
    std::string label;                // "phone1" / "phone2"
    std::string camera;               // EXIF make + model of the last photo
    std::string source;               // folder being watched / replayed
    std::uint64_t received = 0;       // complete files picked up (incl. duplicates/corrupt)
    std::uint64_t decoded = 0;        // queued for processing
    std::uint64_t corrupt = 0;        // could not be decoded (or HEIC)
    std::uint64_t duplicate = 0;      // same bytes as an earlier photo
    std::uint64_t droppedQueueFull = 0;
    std::size_t queued = 0;
    bool everReceived = false;
    double lastAgeSec = 0.0;          // seconds since the last photo arrived
    bool stale = false;
    cv::Mat thumbnail;                // last photo, small (for the dashboard)
};

class PhotoSource {
public:
    explicit PhotoSource(const PhotoSourceConfig& cfg);
    ~PhotoSource();
    PhotoSource(const PhotoSource&) = delete;
    PhotoSource& operator=(const PhotoSource&) = delete;

    bool start(std::string& error);
    void stop();

    // Non-blocking. Takes the queued photo with the earliest ordering key
    // across both phones. False if both queues are empty.
    bool popNext(PhotoItem& out);

    // Playback: every photo has been delivered AND both queues are empty.
    // Watch: never.
    bool finished() const;

    std::size_t backlog() const;      // photos waiting in both queues
    PhoneStatus status(int phone) const;
    const PhotoSourceConfig& config() const { return cfg_; }

private:
    struct PhoneState;
    void watchLoop(int phone);        // phone = -1 -> shared folder with routing
    void playbackLoop(int phone);
    void ingest(const std::string& path, int phone,
                std::chrono::steady_clock::time_point detected,
                std::chrono::system_clock::time_point detectedWall);
    int route(const std::string& camera);
    bool sleepFor(std::chrono::milliseconds ms);   // false if stopping
    bool sleepUntil(std::chrono::steady_clock::time_point t);

    PhotoSourceConfig cfg_;
    std::unique_ptr<PhoneState> phones_[2];
    std::vector<std::thread> threads_;
    std::atomic<bool> running_{false};
    std::atomic<int> playbackDone_{0};
    int playbackThreads_ = 0;
    std::mutex sleepM_;
    std::condition_variable sleepCv_;

    std::mutex hashM_;
    std::set<std::uint64_t> seenHashes_;   // duplicate detection across both phones
    std::mutex routeM_;
    std::string routedCamera_[2];          // cameras assigned to phone 1 / 2 (shared folder)
    std::chrono::steady_clock::time_point start_;
};

} // namespace camera
