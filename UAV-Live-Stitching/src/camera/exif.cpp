#include "camera/exif.h"

#include <cstdio>
#include <cstring>
#include <ctime>

namespace camera {

namespace {

struct Tiff {
    const std::uint8_t* p;
    std::size_t n;
    bool le;   // little endian ("II")

    bool ok(std::size_t off, std::size_t len) const { return off <= n && len <= n - off; }
    std::uint16_t u16(std::size_t off) const {
        return le ? std::uint16_t(p[off] | (p[off + 1] << 8))
                  : std::uint16_t((p[off] << 8) | p[off + 1]);
    }
    std::uint32_t u32(std::size_t off) const {
        return le ? std::uint32_t(p[off]) | (std::uint32_t(p[off + 1]) << 8) |
                        (std::uint32_t(p[off + 2]) << 16) | (std::uint32_t(p[off + 3]) << 24)
                  : (std::uint32_t(p[off]) << 24) | (std::uint32_t(p[off + 1]) << 16) |
                        (std::uint32_t(p[off + 2]) << 8) | std::uint32_t(p[off + 3]);
    }
    // ASCII value of a 12-byte IFD entry at `e`.
    std::string ascii(std::size_t e) const {
        const std::uint16_t type = u16(e + 2);
        const std::uint32_t count = u32(e + 4);
        if (type != 2 || count == 0 || count > 256) return {};
        const std::size_t off = count <= 4 ? e + 8 : u32(e + 8);
        if (!ok(off, count)) return {};
        std::string s(reinterpret_cast<const char*>(p + off), count);
        s = s.c_str();                               // stop at NUL
        while (!s.empty() && (s.back() == ' ' || s.back() == '\0')) s.pop_back();
        return s;
    }
};

// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm).
long long daysFromCivil(int y, unsigned m, unsigned d) {
    y -= m <= 2;
    const long long era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<long long>(doe) - 719468;
}

bool toTimePoint(ExifInfo& e) {
    int Y, M, D, h, m, s;
    if (std::sscanf(e.dateTimeOriginal.c_str(), "%d:%d:%d %d:%d:%d", &Y, &M, &D, &h, &m, &s) != 6)
        return false;
    if (Y < 1990 || M < 1 || M > 12 || D < 1 || D > 31) return false;

    std::chrono::system_clock::time_point tp;
    int oh = 0, om = 0;
    char sign = 0;
    if (!e.offsetTime.empty() &&
        std::sscanf(e.offsetTime.c_str(), "%c%d:%d", &sign, &oh, &om) == 3 &&
        (sign == '+' || sign == '-')) {
        // Absolute time: local wall time minus the camera's UTC offset.
        long long secs = daysFromCivil(Y, unsigned(M), unsigned(D)) * 86400LL + h * 3600 + m * 60 + s;
        const long long off = (oh * 3600LL + om * 60LL) * (sign == '-' ? -1 : 1);
        tp = std::chrono::system_clock::time_point(std::chrono::seconds(secs - off));
    } else {
        // No offset tag: assume the phone and the laptop share a time zone.
        std::tm t{};
        t.tm_year = Y - 1900; t.tm_mon = M - 1; t.tm_mday = D;
        t.tm_hour = h; t.tm_min = m; t.tm_sec = s; t.tm_isdst = -1;
        const std::time_t tt = std::mktime(&t);
        if (tt == static_cast<std::time_t>(-1)) return false;
        tp = std::chrono::system_clock::from_time_t(tt);
    }
    if (!e.subSec.empty()) {
        // "123" -> 0.123 s, "5" -> 0.5 s
        double frac = 0.0, scale = 0.1;
        for (char c : e.subSec) {
            if (c < '0' || c > '9') break;
            frac += (c - '0') * scale;
            scale *= 0.1;
        }
        tp += std::chrono::duration_cast<std::chrono::system_clock::duration>(
            std::chrono::duration<double>(frac));
    }
    e.captureTime = tp;
    e.hasCaptureTime = true;
    return true;
}

void parseIfd(const Tiff& t, std::size_t ifd, ExifInfo& out, bool isExifIfd, int depth) {
    if (depth > 2 || !t.ok(ifd, 2)) return;
    const std::uint16_t count = t.u16(ifd);
    if (count > 512 || !t.ok(ifd + 2, std::size_t(count) * 12)) return;
    std::size_t exifPtr = 0;
    for (std::uint16_t i = 0; i < count; ++i) {
        const std::size_t e = ifd + 2 + std::size_t(i) * 12;
        const std::uint16_t tag = t.u16(e);
        if (!isExifIfd) {
            if (tag == 0x010F) out.make = t.ascii(e);
            else if (tag == 0x0110) out.model = t.ascii(e);
            else if (tag == 0x8769) exifPtr = t.u32(e + 8);
        } else {
            if (tag == 0x9003) out.dateTimeOriginal = t.ascii(e);
            else if (tag == 0x9291) out.subSec = t.ascii(e);
            else if (tag == 0x9011) out.offsetTime = t.ascii(e);
        }
    }
    if (exifPtr) parseIfd(t, exifPtr, out, true, depth + 1);
}

} // namespace

std::string ExifInfo::camera() const {
    std::string s = make;
    if (!model.empty()) {
        // Many phones repeat the make in the model ("samsung" + "SM-A525F" vs "Apple" + "iPhone 13").
        if (!s.empty() && model.rfind(s, 0) != 0) s += ' ';
        else if (!s.empty()) s.clear();
        s += model;
    }
    return s;
}

ExifInfo parseExif(const std::uint8_t* d, std::size_t n) {
    ExifInfo out;
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return out;   // not a JPEG
    std::size_t pos = 2;
    while (pos + 4 <= n) {
        if (d[pos] != 0xFF) break;
        const std::uint8_t marker = d[pos + 1];
        if (marker == 0xFF) { ++pos; continue; }               // fill byte
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) { pos += 2; continue; }
        if (marker == 0xDA || marker == 0xD9) break;           // image data starts / end
        const std::size_t len = (std::size_t(d[pos + 2]) << 8) | d[pos + 3];
        if (len < 2 || pos + 2 + len > n) break;
        const std::uint8_t* seg = d + pos + 4;
        const std::size_t segLen = len - 2;
        if (marker == 0xE1 && segLen >= 14 && std::memcmp(seg, "Exif\0\0", 6) == 0) {
            Tiff t{seg + 6, segLen - 6, false};
            if (t.p[0] == 'I' && t.p[1] == 'I') t.le = true;
            else if (t.p[0] == 'M' && t.p[1] == 'M') t.le = false;
            else break;
            if (t.u16(2) != 42) break;
            out.found = true;
            parseIfd(t, t.u32(4), out, false, 0);
            toTimePoint(out);
            break;
        }
        pos += 2 + len;
    }
    return out;
}

std::string formatLocalTime(std::chrono::system_clock::time_point tp) {
    const std::time_t tt = std::chrono::system_clock::to_time_t(tp);
    std::tm lt{};
#if defined(_WIN32)
    localtime_s(&lt, &tt);
#else
    localtime_r(&tt, &lt);
#endif
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        tp.time_since_epoch()).count() % 1000;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                  lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday, lt.tm_hour, lt.tm_min,
                  lt.tm_sec, int(ms < 0 ? ms + 1000 : ms));
    return buf;
}

} // namespace camera
