/*
    Pixel formats of raw camera frames and their conversion to BGR images.

    Kept free of Linux headers so it builds (and is tested) everywhere; the
    codes are the V4L2 FourCC values (V4L2_PIX_FMT_*).
*/

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace pixfmt {

constexpr uint32_t fourcc(char a, char b, char c, char d) {
    return static_cast<uint32_t>(static_cast<unsigned char>(a)) |
           (static_cast<uint32_t>(static_cast<unsigned char>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<unsigned char>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<unsigned char>(d)) << 24);
}

// Pick the best format the device offers (see preference()).
constexpr uint32_t AUTO   = 0;
// Compressed; what most USB (UVC) webcams deliver at higher resolutions.
constexpr uint32_t MJPEG  = fourcc('M', 'J', 'P', 'G');
// Packed 4:2:2 YUV, common on USB webcams.
constexpr uint32_t YUYV   = fourcc('Y', 'U', 'Y', 'V');
// Planar 4:2:0: Y plane, then interleaved UV (libcamera / Pi camera modules).
constexpr uint32_t NV12   = fourcc('N', 'V', '1', '2');
// Planar 4:2:0: Y, U, V planes (I420; libcamera / Pi camera modules).
constexpr uint32_t YUV420 = fourcc('Y', 'U', '1', '2');
// Packed 8-bit RGB / BGR (libcamera's RGB888 is V4L2 BGR24).
constexpr uint32_t RGB24  = fourcc('R', 'G', 'B', '3');
constexpr uint32_t BGR24  = fourcc('B', 'G', 'R', '3');

// "auto", "mjpeg", "yuyv", "nv12", "yuv420", "rgb24", "bgr24" (case-insensitive).
std::optional<uint32_t> from_name(const std::string& name);

// FourCC as text, e.g. "NV12".
std::string to_string(uint32_t format);

// Formats decode() supports, in the order AUTO picks them: MJPEG first (least
// USB bandwidth), then BGR24 (no conversion; the Pi's ISP already did it),
// then the YUV formats.
const std::vector<uint32_t>& preference();

bool is_supported(uint32_t format);

// Converts one raw frame into a BGR image that owns its pixels (the source
// buffer may be reused by the driver afterwards). bytes_per_line is the row
// stride of the (first) plane; 0 means unpadded rows. Returns an empty Mat if
// the data is too short or the format is not supported.
cv::Mat decode(const uint8_t* data, size_t bytes_used, uint32_t format,
               int width, int height, int bytes_per_line = 0);

}
