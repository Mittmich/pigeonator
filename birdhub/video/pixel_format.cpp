#include "pixel_format.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>

namespace pixfmt {

std::optional<uint32_t> from_name(const std::string& name) {
    static const std::map<std::string, uint32_t> names = {
        {"auto", AUTO}, {"mjpeg", MJPEG}, {"mjpg", MJPEG}, {"yuyv", YUYV},
        {"nv12", NV12}, {"yuv420", YUV420}, {"i420", YUV420},
        {"rgb24", RGB24}, {"bgr24", BGR24},
    };
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    auto it = names.find(lower);
    if (it == names.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::string to_string(uint32_t format) {
    if (format == AUTO) {
        return "auto";
    }
    std::string text(4, ' ');
    for (int i = 0; i < 4; ++i) {
        text[i] = static_cast<char>((format >> (8 * i)) & 0xFF);
    }
    return text;
}

const std::vector<uint32_t>& preference() {
    static const std::vector<uint32_t> order = {MJPEG, BGR24, YUYV, NV12, YUV420, RGB24};
    return order;
}

bool is_supported(uint32_t format) {
    const auto& order = preference();
    return std::find(order.begin(), order.end(), format) != order.end();
}

namespace {
// Copies `rows` rows of `row_bytes` bytes from a strided source into dst.
uint8_t* copy_rows(uint8_t* dst, const uint8_t* src, int rows, size_t row_bytes, size_t stride) {
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst, src + r * stride, row_bytes);
        dst += row_bytes;
    }
    return dst;
}
}

cv::Mat decode(const uint8_t* data, size_t bytes_used, uint32_t format,
               int width, int height, int bytes_per_line) {
    if (data == nullptr || width <= 0 || height <= 0) {
        return cv::Mat();
    }
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    cv::Mat bgr;

    switch (format) {
    case MJPEG: {
        if (bytes_used == 0) {
            return cv::Mat();
        }
        cv::Mat encoded(1, static_cast<int>(bytes_used), CV_8UC1, const_cast<uint8_t*>(data));
        return cv::imdecode(encoded, cv::IMREAD_COLOR); // owns its pixels
    }
    case YUYV:
    case BGR24:
    case RGB24: {
        const size_t pixel_bytes = (format == YUYV) ? 2 : 3;
        const size_t stride = bytes_per_line > 0 ? static_cast<size_t>(bytes_per_line) : w * pixel_bytes;
        if (stride < w * pixel_bytes || (bytes_used > 0 && bytes_used < stride * (h - 1) + w * pixel_bytes)) {
            return cv::Mat();
        }
        cv::Mat src(height, width, format == YUYV ? CV_8UC2 : CV_8UC3, const_cast<uint8_t*>(data), stride);
        if (format == YUYV) {
            cv::cvtColor(src, bgr, cv::COLOR_YUV2BGR_YUYV);
        } else if (format == RGB24) {
            cv::cvtColor(src, bgr, cv::COLOR_RGB2BGR);
        } else {
            bgr = src.clone();
        }
        return bgr;
    }
    case NV12:
    case YUV420: {
        // 4:2:0 needs even dimensions; chroma planes have half the rows.
        if (width % 2 != 0 || height % 2 != 0) {
            return cv::Mat();
        }
        const size_t stride = bytes_per_line > 0 ? static_cast<size_t>(bytes_per_line) : w;
        if (stride < w) {
            return cv::Mat();
        }
        // NV12: one UV plane with the luma stride. I420: U and V planes with
        // half the luma stride (the V4L2 single-plane layout).
        const size_t chroma_stride = (format == NV12) ? stride : stride / 2;
        const size_t chroma_row_bytes = (format == NV12) ? w : w / 2;
        const int chroma_planes = (format == NV12) ? 1 : 2;
        const size_t needed = stride * h + chroma_planes * chroma_stride * (h / 2);
        if (bytes_used > 0 && bytes_used < needed) {
            return cv::Mat();
        }
        // cvtColor wants the planes packed without padding.
        cv::Mat packed(height * 3 / 2, width, CV_8UC1);
        uint8_t* dst = packed.ptr<uint8_t>();
        const uint8_t* src = data;
        dst = copy_rows(dst, src, height, w, stride);
        src += stride * h;
        for (int plane = 0; plane < chroma_planes; ++plane) {
            dst = copy_rows(dst, src, height / 2, chroma_row_bytes, chroma_stride);
            src += chroma_stride * (h / 2);
        }
        cv::cvtColor(packed, bgr, format == NV12 ? cv::COLOR_YUV2BGR_NV12 : cv::COLOR_YUV2BGR_I420);
        return bgr;
    }
    default:
        return cv::Mat();
    }
}

}
