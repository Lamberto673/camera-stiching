#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

// Minimal JPEG EXIF reader: camera make/model and capture time.
//
// Used to (a) order photos from two phones by when they were TAKEN rather
// than when they arrived, (b) measure capture -> mosaic latency, and (c) tell
// the two phones apart when both send into one shared folder (e.g. LocalSend).
// Only the tags below are read; everything is bounds-checked.
namespace camera {

struct ExifInfo {
    bool found = false;                 // an EXIF APP1 segment was parsed
    std::string make;                   // 0x010F
    std::string model;                  // 0x0110
    std::string dateTimeOriginal;       // 0x9003 "YYYY:MM:DD HH:MM:SS"
    std::string subSec;                 // 0x9291 fractional seconds digits
    std::string offsetTime;             // 0x9011 "+07:00" (optional)
    bool hasCaptureTime = false;
    std::chrono::system_clock::time_point captureTime;  // UTC if offset known, else laptop local time

    // "make model", trimmed; empty if neither is present.
    std::string camera() const;
};

// Parse EXIF from the bytes of a JPEG file (only the header part is needed).
ExifInfo parseExif(const std::uint8_t* data, std::size_t size);
inline ExifInfo parseExif(const std::vector<std::uint8_t>& b) { return parseExif(b.data(), b.size()); }

// Format a system_clock time point as local "YYYY-MM-DD HH:MM:SS.mmm".
std::string formatLocalTime(std::chrono::system_clock::time_point t);

} // namespace camera
