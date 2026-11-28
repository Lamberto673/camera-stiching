#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "camera/exif.h"
#include "camera/photo_queue.h"
#include "camera/photo_source.h"

// Photo input layer: bounded queue, EXIF parsing, folder watcher (partial
// writes, corrupt files, duplicates, pre-existing files, capture-time order),
// shared-folder routing by camera model, and fixed-interval playback.

using namespace camera;
namespace fs = std::filesystem;
using namespace std::chrono_literals;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-62s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

// ---- tiny EXIF writer (test only) ----
struct W {
    std::vector<std::uint8_t> b;
    bool be;
    void u16(std::uint16_t v) { if (be) { b.push_back(v >> 8); b.push_back(v & 255); } else { b.push_back(v & 255); b.push_back(v >> 8); } }
    void u32(std::uint32_t v) {
        if (be) for (int s = 24; s >= 0; s -= 8) b.push_back((v >> s) & 255);
        else for (int s = 0; s <= 24; s += 8) b.push_back((v >> s) & 255);
    }
    void put32(std::size_t at, std::uint32_t v) {
        for (int i = 0; i < 4; ++i) b[at + i] = be ? (v >> (24 - 8 * i)) & 255 : (v >> (8 * i)) & 255;
    }
};

struct Tag { std::uint16_t tag; std::string s; };

// Writes an IFD of ASCII tags (+ optional pointer tag), returns offset of the pointer value.
void writeIfd(W& w, const std::vector<Tag>& tags, std::uint16_t ptrTag, std::size_t* ptrValueAt) {
    const std::size_t start = w.b.size();
    const std::size_t n = tags.size() + (ptrTag ? 1 : 0);
    std::size_t data = start + 2 + n * 12 + 4;
    std::vector<std::pair<std::size_t, std::string>> blobs;
    w.u16(std::uint16_t(n));
    for (const auto& t : tags) {
        const std::uint32_t cnt = std::uint32_t(t.s.size() + 1);
        w.u16(t.tag); w.u16(2); w.u32(cnt);
        if (cnt <= 4) { std::string v = t.s; v.resize(4, '\0'); for (char c : v) w.b.push_back(std::uint8_t(c)); }
        else { w.u32(std::uint32_t(data)); blobs.push_back({data, t.s}); data += cnt; }
    }
    if (ptrTag) { w.u16(ptrTag); w.u16(4); w.u32(1); *ptrValueAt = w.b.size(); w.u32(0); }
    w.u32(0);   // next IFD
    for (const auto& bl : blobs) { for (char c : bl.second) w.b.push_back(std::uint8_t(c)); w.b.push_back(0); }
}

std::vector<std::uint8_t> exifApp1(const std::string& make, const std::string& model,
                                   const std::string& dto, const std::string& subsec,
                                   const std::string& offset, bool bigEndian) {
    W t{{}, bigEndian};
    t.b.push_back(bigEndian ? 'M' : 'I'); t.b.push_back(bigEndian ? 'M' : 'I');
    t.u16(42); t.u32(8);
    std::size_t ptrAt = 0;
    writeIfd(t, {{0x010F, make}, {0x0110, model}}, 0x8769, &ptrAt);
    t.put32(ptrAt, std::uint32_t(t.b.size()));
    std::size_t dummy = 0;
    std::vector<Tag> ex = {{0x9003, dto}};
    if (!subsec.empty()) ex.push_back({0x9291, subsec});
    if (!offset.empty()) ex.push_back({0x9011, offset});
    writeIfd(t, ex, 0, &dummy);

    std::vector<std::uint8_t> seg = {0xFF, 0xE1, 0, 0, 'E', 'x', 'i', 'f', 0, 0};
    seg.insert(seg.end(), t.b.begin(), t.b.end());
    const std::size_t len = seg.size() - 2;
    seg[2] = std::uint8_t(len >> 8); seg[3] = std::uint8_t(len & 255);
    return seg;
}

std::vector<std::uint8_t> jpeg(int seed, const std::vector<std::uint8_t>& app1 = {}) {
    cv::Mat img(240, 320, CV_8UC3);
    cv::RNG rng(seed);
    rng.fill(img, cv::RNG::UNIFORM, 0, 255);
    std::vector<std::uint8_t> b;
    cv::imencode(".jpg", img, b);
    if (!app1.empty()) b.insert(b.begin() + 2, app1.begin(), app1.end());   // right after SOI
    return b;
}

void writeFile(const fs::path& p, const std::vector<std::uint8_t>& b) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
}

bool waitFor(const std::function<bool()>& cond, std::chrono::milliseconds timeout) {
    const auto end = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < end) {
        if (cond()) return true;
        std::this_thread::sleep_for(20ms);
    }
    return cond();
}

long long utcSeconds(std::chrono::system_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count();
}

} // namespace

int main() {
    std::printf("photo_source_test\n");
    const fs::path tmp = fs::temp_directory_path() /
        ("uav_photo_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(tmp);

    // 1. Bounded queue drops the oldest.
    {
        PhotoQueue q(2);
        for (int i = 1; i <= 3; ++i) { PhotoItem it; it.seq = i; q.push(it); }
        PhotoItem a;
        q.pop(a);
        check(q.dropped() == 1 && a.seq == 2 && q.size() == 1, "queue: capacity 2, push 3 -> oldest (seq 1) dropped");
    }

    // 2. EXIF parsing (little and big endian, offset, sub-seconds).
    {
        auto b = jpeg(1, exifApp1("TestCo", "Phone A", "2026:11:28 10:00:00", "250", "+07:00", false));
        ExifInfo e = parseExif(b);
        // 2026-11-28 10:00:00.250 +07:00 = 03:00:00.250 UTC
        const long long expect = (20785LL * 86400 + 3 * 3600) * 1000 + 250;
        check(e.found && e.camera() == "TestCo Phone A", "exif LE: make + model");
        check(e.hasCaptureTime && utcSeconds(e.captureTime) == expect, "exif LE: capture time with offset + subsec");
        auto b2 = jpeg(2, exifApp1("Apple", "Apple iPhone 13", "2026:11:28 10:00:05", "", "", true));
        ExifInfo e2 = parseExif(b2);
        check(e2.found && e2.camera() == "Apple iPhone 13", "exif BE: model already contains make");
        check(e2.hasCaptureTime, "exif BE: capture time (local, no offset)");
        check(!parseExif(jpeg(3)).found, "exif: plain JPEG without EXIF -> not found");
        cv::Mat dec = cv::imdecode(b, cv::IMREAD_COLOR);
        check(!dec.empty(), "test JPEG with injected EXIF still decodes");
    }

    // 3. Watcher: separate folders.
    {
        const fs::path d1 = tmp / "w1", d2 = tmp / "w2";
        fs::create_directories(d1);
        fs::create_directories(d2);
        writeFile(d1 / "old.jpg", jpeg(10));                  // present before start -> ignored

        PhotoSourceConfig cfg;
        cfg.mode = PhotoSourceConfig::Mode::Watch;
        cfg.dir[0] = d1.string();
        cfg.dir[1] = d2.string();
        cfg.pollMs = 50;
        cfg.maxWidth = 160;
        PhotoSource src(cfg);
        std::string err;
        check(src.start(err), "watch: start");

        // phone1: written in two halves with a pause (transfer in progress).
        // Captured LATER than phone2's photo.
        auto p1 = jpeg(11, exifApp1("Brand", "Model One", "2026:11:28 10:00:09", "", "+00:00", false));
        {
            std::ofstream f(d1 / "IMG_1.jpg", std::ios::binary);
            f.write(reinterpret_cast<const char*>(p1.data()), std::streamsize(p1.size() / 2));
            f.flush();
            std::this_thread::sleep_for(400ms);
            f.write(reinterpret_cast<const char*>(p1.data() + p1.size() / 2),
                    std::streamsize(p1.size() - p1.size() / 2));
        }
        // phone2: captured EARLIER; plus a byte-identical duplicate and a corrupt file.
        auto p2 = jpeg(12, exifApp1("Brand", "Model Two", "2026:11:28 10:00:01", "", "+00:00", false));
        writeFile(d2 / "IMG_2.jpg", p2);
        check(waitFor([&] { return src.status(0).decoded == 1 && src.status(1).decoded == 1; }, 3000ms),
              "watch: both phones' photos picked up after writes complete");
        writeFile(d2 / "IMG_2 (1).jpg", p2);
        writeFile(d1 / "broken.jpg", std::vector<std::uint8_t>(5000, 0x42));
        check(waitFor([&] { return src.status(1).duplicate == 1; }, 2000ms), "watch: duplicate detected");
        check(waitFor([&] { return src.status(0).corrupt == 1; }, 4000ms), "watch: corrupt file counted (after 2 s grace)");

        const PhoneStatus s0 = src.status(0), s1 = src.status(1);
        check(s0.decoded == 1 && s0.received == 2, "watch: pre-existing file ignored, partial write not counted as corrupt");
        check(s1.camera == "Brand Model Two" && !s1.thumbnail.empty(), "watch: status has camera + thumbnail");

        PhotoItem a, b;
        const bool got = src.popNext(a) && src.popNext(b);
        check(got && a.phone == 1 && b.phone == 0, "watch: popped in capture-time order (phone2 first)");
        check(got && a.hasCapture && a.image.cols == 160, "watch: capture time read, image downscaled to max width");
        check(got && a.ready >= a.detected, "watch: timeline detected <= ready");
        PhotoItem c;
        check(!src.popNext(c), "watch: nothing else queued");
        src.stop();
    }

    // 4. Shared folder: phones told apart by EXIF model.
    {
        const fs::path ds = tmp / "shared";
        PhotoSourceConfig cfg;
        cfg.mode = PhotoSourceConfig::Mode::Watch;
        cfg.sharedDir = ds.string();
        cfg.pollMs = 50;
        cfg.maxWidth = 160;
        PhotoSource src(cfg);
        std::string err;
        check(src.start(err), "shared: start (creates the folder)");
        writeFile(ds / "a1.jpg", jpeg(21, exifApp1("X", "Alpha", "2026:11:28 10:00:00", "", "", false)));
        check(waitFor([&] { return src.status(0).decoded == 1; }, 2000ms), "shared: first camera -> phone1");
        writeFile(ds / "b1.jpg", jpeg(22, exifApp1("Y", "Beta", "2026:11:28 10:00:01", "", "", false)));
        writeFile(ds / "a2.jpg", jpeg(23, exifApp1("X", "Alpha", "2026:11:28 10:00:02", "", "", false)));
        check(waitFor([&] { return src.status(0).decoded == 2 && src.status(1).decoded == 1; }, 2000ms),
              "shared: second camera -> phone2, first camera stays phone1");
        src.stop();
    }

    // 5. Playback at a fixed interval.
    {
        const fs::path set = tmp / "set";
        fs::create_directories(set / "phone1");
        fs::create_directories(set / "phone2");
        writeFile(set / "phone1" / "001.jpg", jpeg(31));
        writeFile(set / "phone1" / "002.jpg", jpeg(32));
        writeFile(set / "phone2" / "001.jpg", jpeg(33));
        PhotoSourceConfig cfg;
        cfg.mode = PhotoSourceConfig::Mode::Playback;
        cfg.dir[0] = (set / "phone1").string();
        cfg.dir[1] = (set / "phone2").string();
        cfg.intervalSec = 0.3;
        cfg.offsetSec[1] = 0.1;
        PhotoSource src(cfg);
        std::string err;
        check(src.start(err), "playback: start");
        std::vector<int> order;
        std::vector<double> at;
        const auto t0 = std::chrono::steady_clock::now();
        waitFor([&] {
            PhotoItem it;
            while (src.popNext(it)) {
                order.push_back(it.phone);
                at.push_back(std::chrono::duration<double>(it.detected - t0).count());
            }
            return src.finished();
        }, 3000ms);
        check(src.finished() && order.size() == 3, "playback: 3 photos delivered, then finished");
        check(order.size() == 3 && order[0] == 0 && order[1] == 1 && order[2] == 0,
              "playback: schedule order p1@0.0, p2@0.1, p1@0.3");
        check(at.size() == 3 && at[2] > 0.25 && at[2] < 0.45, "playback: interval respected (~0.3 s)");
        src.stop();
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("%s\n", g_fail == 0 ? "PHOTO SOURCE TEST PASSED" : "PHOTO SOURCE TEST FAILED");
    return g_fail == 0 ? 0 : 1;
}
