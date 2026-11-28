#include "camera/photo_source.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <system_error>

#include "camera/exif.h"

namespace camera {

namespace fs = std::filesystem;
using Steady = std::chrono::steady_clock;
using Wall = std::chrono::system_clock;

namespace {

double msSince(Steady::time_point t0) {
    return std::chrono::duration<double, std::milli>(Steady::now() - t0).count();
}

std::string lowerExt(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

bool isImageExt(const std::string& ext) {
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" ||
           ext == ".tif" || ext == ".tiff" || ext == ".webp" ||
           ext == ".heic" || ext == ".heif";   // listed so we can warn: OpenCV cannot decode HEIC
}

bool isHeic(const std::string& ext) { return ext == ".heic" || ext == ".heif"; }

std::uint64_t fnv1a(const std::vector<std::uint8_t>& b) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::uint8_t c : b) { h ^= c; h *= 1099511628211ull; }
    return h ^ b.size();
}

bool readBytes(const std::string& path, std::vector<std::uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !out.empty();
}

} // namespace

cv::Mat downscaleToWidth(const cv::Mat& img, int maxWidth) {
    if (img.empty() || maxWidth <= 0 || img.cols <= maxWidth) return img;
    const double scale = static_cast<double>(maxWidth) / img.cols;
    const int h = std::max(1, static_cast<int>(std::lround(img.rows * scale)));
    cv::Mat out;
    cv::resize(img, out, cv::Size(maxWidth, h), 0, 0, cv::INTER_AREA);
    return out;
}

bool loadPhoto(const std::string& path, int maxWidth, Photo& out) {
    out = Photo{};
    out.path = path;

    auto t0 = Steady::now();
    // IMREAD_COLOR (default) applies the EXIF orientation tag.
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    out.decode_ms = msSince(t0);
    if (img.empty()) return false;
    out.original = img.size();

    t0 = Steady::now();
    out.image = downscaleToWidth(img, maxWidth);
    out.resize_ms = msSince(t0);
    return true;
}

std::vector<std::string> listPhotos(const std::string& dir) {
    std::vector<std::string> files;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return files;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        const std::string name = e.path().filename().string();
        if (name.empty() || name[0] == '.' || name[0] == '~') continue;   // hidden / temp
        if (isImageExt(lowerExt(e.path()))) files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

// ---------------------------------------------------------------------------
// PhotoSource
// ---------------------------------------------------------------------------

struct PhotoSource::PhoneState {
    explicit PhoneState(std::size_t cap) : queue(cap) {}
    PhotoQueue queue;
    mutable std::mutex m;
    std::string label, camera, source;
    std::uint64_t received = 0, decoded = 0, corrupt = 0, duplicate = 0, seq = 0;
    bool everReceived = false;
    Steady::time_point lastArrival;
    cv::Mat thumb;
};

PhotoSource::PhotoSource(const PhotoSourceConfig& cfg) : cfg_(cfg) {
    for (int i = 0; i < 2; ++i) {
        phones_[i] = std::make_unique<PhoneState>(cfg_.queueCapacity);
        phones_[i]->label = "phone" + std::to_string(i + 1);
        phones_[i]->source = cfg_.sharedDir.empty() ? cfg_.dir[i] : cfg_.sharedDir;
    }
}

PhotoSource::~PhotoSource() { stop(); }

bool PhotoSource::start(std::string& error) {
    if (running_) return true;
    std::error_code ec;
    start_ = Steady::now();
    running_ = true;

    if (cfg_.mode == PhotoSourceConfig::Mode::Watch) {
        if (!cfg_.sharedDir.empty()) {
            fs::create_directories(cfg_.sharedDir, ec);
            if (!fs::is_directory(cfg_.sharedDir, ec)) {
                error = "cannot use folder " + cfg_.sharedDir;
                running_ = false;
                return false;
            }
            threads_.emplace_back(&PhotoSource::watchLoop, this, -1);
        } else {
            for (int i = 0; i < 2; ++i) {
                fs::create_directories(cfg_.dir[i], ec);
                if (!fs::is_directory(cfg_.dir[i], ec)) {
                    error = "cannot use folder " + cfg_.dir[i];
                    stop();
                    return false;
                }
            }
            for (int i = 0; i < 2; ++i) threads_.emplace_back(&PhotoSource::watchLoop, this, i);
        }
    } else {
        for (int i = 0; i < 2; ++i) {
            if (cfg_.dir[i].empty()) continue;
            if (!fs::is_directory(cfg_.dir[i], ec)) {
                error = "playback folder not found: " + cfg_.dir[i];
                stop();
                return false;
            }
            ++playbackThreads_;
        }
        if (playbackThreads_ == 0) {
            error = "no playback folders";
            running_ = false;
            return false;
        }
        for (int i = 0; i < 2; ++i)
            if (!cfg_.dir[i].empty()) threads_.emplace_back(&PhotoSource::playbackLoop, this, i);
    }
    return true;
}

void PhotoSource::stop() {
    running_ = false;
    sleepCv_.notify_all();
    for (auto& t : threads_) if (t.joinable()) t.join();
    threads_.clear();
}

bool PhotoSource::sleepFor(std::chrono::milliseconds ms) {
    std::unique_lock<std::mutex> lk(sleepM_);
    sleepCv_.wait_for(lk, ms, [&] { return !running_.load(); });
    return running_;
}

bool PhotoSource::sleepUntil(Steady::time_point t) {
    std::unique_lock<std::mutex> lk(sleepM_);
    sleepCv_.wait_until(lk, t, [&] { return !running_.load(); });
    return running_;
}

int PhotoSource::route(const std::string& cam) {
    std::lock_guard<std::mutex> lk(routeM_);
    bool anyRule = false;
    for (int i = 0; i < 2; ++i) {
        if (cfg_.routeModel[i].empty()) continue;
        anyRule = true;
        if (!cam.empty() && cam.find(cfg_.routeModel[i]) != std::string::npos) return i;
    }
    if (anyRule || cam.empty()) return 0;              // unmatched / no EXIF -> phone 1
    for (int i = 0; i < 2; ++i) if (routedCamera_[i] == cam) return i;
    for (int i = 0; i < 2; ++i) {
        if (routedCamera_[i].empty()) {
            routedCamera_[i] = cam;
            std::fprintf(stderr, "[source] camera \"%s\" -> phone%d\n", cam.c_str(), i + 1);
            return i;
        }
    }
    return 0;                                          // a third camera
}

void PhotoSource::watchLoop(int phone) {
    const std::string dir = phone < 0 ? cfg_.sharedDir : cfg_.dir[phone];
    struct Pending {
        std::uintmax_t size = 0;
        fs::file_time_type mtime{};
        Steady::time_point detected, lastChange;
        Wall::time_point detectedWall;
    };
    std::map<std::string, Pending> pending;
    std::set<std::string> done;

    if (!cfg_.includeExisting)
        for (const auto& f : listPhotos(dir)) done.insert(f);

    while (running_) {
        const auto files = listPhotos(dir);
        for (const auto& f : files) {
            if (done.count(f)) continue;
            std::error_code ec;
            const auto size = fs::file_size(f, ec);
            if (ec) continue;
            const auto mtime = fs::last_write_time(f, ec);
            if (ec) continue;
            const auto now = Steady::now();

            auto it = pending.find(f);
            if (it == pending.end()) {                 // first sighting: may still be written
                Pending p;
                p.size = size; p.mtime = mtime;
                p.detected = p.lastChange = now;
                p.detectedWall = Wall::now();
                pending.emplace(f, p);
                continue;
            }
            Pending& p = it->second;
            if (size == 0 || size != p.size || mtime != p.mtime) {   // still growing
                p.size = size; p.mtime = mtime; p.lastChange = now;
                continue;
            }
            // Unchanged for a full poll interval. A JPEG is only complete once it
            // ends with the EOI marker (FF D9): a transfer that stalls longer than
            // the poll interval leaves a truncated file that cv::imread would
            // still "decode" (grey bottom). Files with data after EOI (e.g.
            // motion photos) are accepted once unchanged for 2 s.
            const int phoneIdx = phone;
            const std::string ext = lowerExt(f);
            const double quietSec = std::chrono::duration<double>(now - p.lastChange).count();
            std::vector<std::uint8_t> bytes;
            if (!isHeic(ext) && !readBytes(f, bytes)) continue;
            const bool isJpeg = ext == ".jpg" || ext == ".jpeg";
            const bool endsWithEoi = bytes.size() >= 2 && bytes[bytes.size() - 2] == 0xFF &&
                                     bytes.back() == 0xD9;
            if (isJpeg && !endsWithEoi && quietSec < 2.0) continue;
            // PNG: complete when the last chunk is IEND (+ 4-byte CRC).
            const bool pngDone = bytes.size() >= 12 &&
                                 std::memcmp(&bytes[bytes.size() - 8], "IEND", 4) == 0;
            if (ext == ".png" && !pngDone && quietSec < 2.0) continue;
            Photo ph;
            const bool decoded = !isHeic(ext) && loadPhoto(f, cfg_.maxWidth, ph);
            if (!decoded && !isHeic(ext) && quietSec < 2.0) {
                continue;   // maybe a stalled transfer: retry until unchanged for 2 s
            }
            done.insert(f);
            const Pending info = p;
            pending.erase(it);

            const ExifInfo ex = parseExif(bytes);
            const int idx = phoneIdx >= 0 ? phoneIdx : route(ex.camera());
            PhoneState& st = *phones_[idx];
            {
                std::lock_guard<std::mutex> lk(st.m);
                ++st.received;
                st.everReceived = true;
                st.lastArrival = info.detected;
                if (!ex.camera().empty()) st.camera = ex.camera();
            }
            const std::string name = fs::path(f).filename().string();
            if (!decoded) {
                std::lock_guard<std::mutex> lk(st.m);
                ++st.corrupt;
                std::fprintf(stderr, "[%s] cannot decode %s%s\n", st.label.c_str(), name.c_str(),
                             isHeic(ext) ? " (HEIC: set the iPhone camera to 'Most Compatible' / JPEG)" : "");
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(hashM_);
                if (!seenHashes_.insert(fnv1a(bytes)).second) {
                    std::lock_guard<std::mutex> lk2(st.m);
                    ++st.duplicate;
                    std::fprintf(stderr, "[%s] duplicate ignored: %s\n", st.label.c_str(), name.c_str());
                    continue;
                }
            }

            PhotoItem item;
            item.phone = idx;
            item.path = f;
            item.camera = ex.camera();
            item.image = ph.image;
            item.original = ph.original;
            item.decode_ms = ph.decode_ms;
            item.resize_ms = ph.resize_ms;
            item.detected = info.detected;
            item.detectedWall = info.detectedWall;
            item.hasCapture = ex.hasCaptureTime;
            item.captured = ex.captureTime;
            item.orderKey = (cfg_.orderByCapture && ex.hasCaptureTime) ? ex.captureTime
                                                                        : info.detectedWall;
            item.ready = Steady::now();
            {
                std::lock_guard<std::mutex> lk(st.m);
                item.seq = ++st.seq;
                ++st.decoded;
                st.thumb = downscaleToWidth(ph.image, 240);
            }
            st.queue.push(std::move(item));
        }
        // Forget files that disappeared before completing.
        for (auto it = pending.begin(); it != pending.end();) {
            std::error_code ec;
            if (!fs::exists(it->first, ec)) it = pending.erase(it);
            else ++it;
        }
        if (!sleepFor(std::chrono::milliseconds(cfg_.pollMs))) break;
    }
}

void PhotoSource::playbackLoop(int phone) {
    const auto files = listPhotos(cfg_.dir[phone]);
    PhoneState& st = *phones_[phone];
    for (std::size_t k = 0; k < files.size() && running_; ++k) {
        const auto target = start_ +
            std::chrono::duration_cast<Steady::duration>(std::chrono::duration<double>(
                cfg_.offsetSec[phone] + double(k) * cfg_.intervalSec));
        if (!sleepUntil(target)) break;
        const auto detected = Steady::now();
        const auto detectedWall = Wall::now();

        std::vector<std::uint8_t> bytes;
        readBytes(files[k], bytes);
        const ExifInfo ex = parseExif(bytes);
        Photo ph;
        const bool ok = loadPhoto(files[k], cfg_.maxWidth, ph);
        {
            std::lock_guard<std::mutex> lk(st.m);
            ++st.received;
            st.everReceived = true;
            st.lastArrival = detected;
            if (!ex.camera().empty()) st.camera = ex.camera();
            if (!ok) {
                ++st.corrupt;
                std::fprintf(stderr, "[%s] cannot decode %s\n", st.label.c_str(), files[k].c_str());
                continue;
            }
        }
        PhotoItem item;
        item.phone = phone;
        item.path = files[k];
        item.camera = ex.camera();
        item.image = ph.image;
        item.original = ph.original;
        item.decode_ms = ph.decode_ms;
        item.resize_ms = ph.resize_ms;
        item.detected = detected;
        item.detectedWall = detectedWall;
        item.hasCapture = false;          // recorded set: EXIF time is in the past
        item.orderKey = detectedWall;     // playback order = schedule
        item.ready = Steady::now();
        {
            std::lock_guard<std::mutex> lk(st.m);
            item.seq = ++st.seq;
            ++st.decoded;
            st.thumb = downscaleToWidth(ph.image, 240);
        }
        st.queue.push(std::move(item));
    }
    ++playbackDone_;
}

bool PhotoSource::popNext(PhotoItem& out) {
    PhotoItem::Wall::time_point k0, k1;
    const bool h0 = phones_[0]->queue.headKey(k0);
    const bool h1 = phones_[1]->queue.headKey(k1);
    if (!h0 && !h1) return false;
    const int i = (!h1 || (h0 && k0 <= k1)) ? 0 : 1;
    return phones_[i]->queue.pop(out);
}

bool PhotoSource::finished() const {
    return cfg_.mode == PhotoSourceConfig::Mode::Playback &&
           playbackDone_.load() >= playbackThreads_ && backlog() == 0;
}

std::size_t PhotoSource::backlog() const {
    return phones_[0]->queue.size() + phones_[1]->queue.size();
}

PhoneStatus PhotoSource::status(int phone) const {
    const PhoneState& st = *phones_[phone];
    PhoneStatus s;
    {
        std::lock_guard<std::mutex> lk(st.m);
        s.label = st.label;
        s.camera = st.camera;
        s.source = st.source;
        s.received = st.received;
        s.decoded = st.decoded;
        s.corrupt = st.corrupt;
        s.duplicate = st.duplicate;
        s.everReceived = st.everReceived;
        if (st.everReceived)
            s.lastAgeSec = std::chrono::duration<double>(Steady::now() - st.lastArrival).count();
        s.thumbnail = st.thumb;
    }
    s.queued = st.queue.size();
    s.droppedQueueFull = st.queue.dropped();
    s.stale = s.everReceived && s.lastAgeSec > cfg_.staleSec;
    return s;
}

} // namespace camera
