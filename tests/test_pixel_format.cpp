#include "doctest/doctest.h"
#include "pixel_format.hpp"
#include <opencv2/opencv.hpp>
#include <cstring>
#include <vector>

namespace {
// Smooth colour gradient: 4:2:0 / 4:2:2 subsampling loses little on it.
cv::Mat test_image(int width = 64, int height = 48) {
    cv::Mat img(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(
                static_cast<uchar>(40 + 3 * x), static_cast<uchar>(30 + 4 * y), static_cast<uchar>(200 - 2 * x));
        }
    }
    return img;
}

double mean_abs_diff(const cv::Mat& a, const cv::Mat& b) {
    REQUIRE(a.size() == b.size());
    REQUIRE(a.type() == b.type());
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    cv::Scalar m = cv::mean(diff);
    return (m[0] + m[1] + m[2]) / 3.0;
}

// I420 planes of an image, packed: Y (w*h), U (w/2*h/2), V (w/2*h/2).
std::vector<uint8_t> to_i420(const cv::Mat& bgr) {
    cv::Mat yuv;
    cv::cvtColor(bgr, yuv, cv::COLOR_BGR2YUV_I420);
    return std::vector<uint8_t>(yuv.datastart, yuv.dataend);
}

std::vector<uint8_t> i420_to_nv12(const std::vector<uint8_t>& i420, int w, int h) {
    std::vector<uint8_t> nv12(i420.begin(), i420.begin() + w * h);
    const uint8_t* u = i420.data() + w * h;
    const uint8_t* v = u + (w / 2) * (h / 2);
    for (int i = 0; i < (w / 2) * (h / 2); ++i) {
        nv12.push_back(u[i]);
        nv12.push_back(v[i]);
    }
    return nv12;
}

// Re-lays out `rows` rows of `row_bytes` with a larger stride (filler 0xAB).
std::vector<uint8_t> pad_rows(const uint8_t* src, int rows, size_t row_bytes, size_t stride) {
    std::vector<uint8_t> out(rows * stride, 0xAB);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(out.data() + r * stride, src + r * row_bytes, row_bytes);
    }
    return out;
}
}

TEST_CASE("pixfmt: names and FourCC text") {
    CHECK(pixfmt::from_name("NV12") == pixfmt::NV12);
    CHECK(pixfmt::from_name("mjpeg") == pixfmt::MJPEG);
    CHECK(pixfmt::from_name("auto") == pixfmt::AUTO);
    CHECK_FALSE(pixfmt::from_name("h264").has_value());
    CHECK(pixfmt::to_string(pixfmt::YUV420) == "YU12");
    CHECK(pixfmt::to_string(pixfmt::BGR24) == "BGR3");
    CHECK(pixfmt::preference().front() == pixfmt::MJPEG);
}

TEST_CASE("pixfmt: packed BGR24 and RGB24, with and without row padding") {
    cv::Mat img = test_image();
    const int w = img.cols, h = img.rows;
    std::vector<uint8_t> bgr(img.datastart, img.dataend);

    cv::Mat out = pixfmt::decode(bgr.data(), bgr.size(), pixfmt::BGR24, w, h);
    CHECK(mean_abs_diff(out, img) == 0.0);

    // decode must copy: the driver reuses the buffer
    std::fill(bgr.begin(), bgr.end(), 0);
    CHECK(mean_abs_diff(out, img) == 0.0);

    const size_t stride = w * 3 + 32;
    auto padded = pad_rows(img.data, h, w * 3, stride);
    CHECK(mean_abs_diff(pixfmt::decode(padded.data(), padded.size(), pixfmt::BGR24, w, h, stride), img) == 0.0);

    cv::Mat rgb_img;
    cv::cvtColor(img, rgb_img, cv::COLOR_BGR2RGB);
    std::vector<uint8_t> rgb(rgb_img.datastart, rgb_img.dataend);
    CHECK(mean_abs_diff(pixfmt::decode(rgb.data(), rgb.size(), pixfmt::RGB24, w, h), img) == 0.0);
}

TEST_CASE("pixfmt: YUV420 (I420), with and without row padding") {
    cv::Mat img = test_image();
    const int w = img.cols, h = img.rows;
    auto i420 = to_i420(img);

    cv::Mat out = pixfmt::decode(i420.data(), i420.size(), pixfmt::YUV420, w, h);
    CHECK(mean_abs_diff(out, img) < 3.0);

    // libcamera pads rows; chroma planes use half the luma stride
    const size_t stride = w + 64;
    std::vector<uint8_t> padded = pad_rows(i420.data(), h, w, stride);
    auto u = pad_rows(i420.data() + w * h, h / 2, w / 2, stride / 2);
    auto v = pad_rows(i420.data() + w * h + (w / 2) * (h / 2), h / 2, w / 2, stride / 2);
    padded.insert(padded.end(), u.begin(), u.end());
    padded.insert(padded.end(), v.begin(), v.end());
    cv::Mat out_padded = pixfmt::decode(padded.data(), padded.size(), pixfmt::YUV420, w, h, stride);
    CHECK(mean_abs_diff(out_padded, out) == 0.0);
}

TEST_CASE("pixfmt: NV12, with and without row padding") {
    cv::Mat img = test_image();
    const int w = img.cols, h = img.rows;
    auto i420 = to_i420(img);
    auto nv12 = i420_to_nv12(i420, w, h);

    cv::Mat expected = pixfmt::decode(i420.data(), i420.size(), pixfmt::YUV420, w, h);
    cv::Mat out = pixfmt::decode(nv12.data(), nv12.size(), pixfmt::NV12, w, h);
    CHECK(mean_abs_diff(out, expected) < 1.0);

    // UV plane shares the luma stride
    const size_t stride = w + 64;
    std::vector<uint8_t> padded = pad_rows(nv12.data(), h, w, stride);
    auto uv = pad_rows(nv12.data() + w * h, h / 2, w, stride);
    padded.insert(padded.end(), uv.begin(), uv.end());
    CHECK(mean_abs_diff(pixfmt::decode(padded.data(), padded.size(), pixfmt::NV12, w, h, stride), out) == 0.0);
}

TEST_CASE("pixfmt: YUYV") {
    cv::Mat img = test_image();
    const int w = img.cols, h = img.rows;
    // Built from the I420 planes (OpenCV's YUV2BGR_* conversions share
    // their coefficients): Y0 U Y1 V per pixel pair, chroma of row y/2.
    auto i420 = to_i420(img);
    const uint8_t* Y = i420.data();
    const uint8_t* U = Y + w * h;
    const uint8_t* V = U + (w / 2) * (h / 2);
    std::vector<uint8_t> yuyv;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; x += 2) {
            const int c = (y / 2) * (w / 2) + x / 2;
            yuyv.push_back(Y[y * w + x]);
            yuyv.push_back(U[c]);
            yuyv.push_back(Y[y * w + x + 1]);
            yuyv.push_back(V[c]);
        }
    }
    cv::Mat expected = pixfmt::decode(i420.data(), i420.size(), pixfmt::YUV420, w, h);
    cv::Mat out = pixfmt::decode(yuyv.data(), yuyv.size(), pixfmt::YUYV, w, h);
    CHECK(mean_abs_diff(out, expected) < 1.0);
    CHECK(mean_abs_diff(out, img) < 3.0);
}

TEST_CASE("pixfmt: MJPEG") {
    cv::Mat img = test_image();
    std::vector<uint8_t> jpeg;
    cv::imencode(".jpg", img, jpeg, {cv::IMWRITE_JPEG_QUALITY, 95});
    cv::Mat out = pixfmt::decode(jpeg.data(), jpeg.size(), pixfmt::MJPEG, img.cols, img.rows);
    CHECK(mean_abs_diff(out, img) < 3.0);
}

TEST_CASE("pixfmt: invalid input gives an empty frame") {
    cv::Mat img = test_image();
    auto i420 = to_i420(img);
    // truncated buffer
    CHECK(pixfmt::decode(i420.data(), i420.size() / 2, pixfmt::YUV420, img.cols, img.rows).empty());
    // 4:2:0 needs even dimensions
    CHECK(pixfmt::decode(i420.data(), i420.size(), pixfmt::NV12, 63, 48).empty());
    // stride smaller than a row
    CHECK(pixfmt::decode(i420.data(), i420.size(), pixfmt::NV12, img.cols, img.rows, 10).empty());
    // unknown format
    CHECK(pixfmt::decode(i420.data(), i420.size(), pixfmt::fourcc('H', '2', '6', '4'), img.cols, img.rows).empty());
    CHECK(pixfmt::decode(nullptr, 0, pixfmt::BGR24, 4, 4).empty());
}
