#include "doctest/doctest.h"
#include "video.hpp"
#include "events.hpp"
#include "timestamp_utils.hpp"
#include <ctime> 
#include <vector>
#include <opencv2/opencv.hpp>
#include "test_utils.hpp"
#include <unistd.h>

#ifdef __linux__
#include <linux/videodev2.h>
#else
// Mock V4L2 constants for non-Linux platforms
#define V4L2_PIX_FMT_YUYV 0x56595559
#endif


// Test Imagestore throws exception when size is negative

TEST_CASE("ImageStore throws exception when size is negative") {
    CHECK_THROWS_AS(ImageStore store(-1), std::invalid_argument);
}

// test Imagestore throws exception when size is too large

TEST_CASE("ImageStore throws exception when size is too large") {
    CHECK_THROWS_AS(ImageStore store(MAX_IMAGE_STORE_SIZE + 1), std::invalid_argument);
}

// test Imagestore throws exception when image is empty

TEST_CASE("ImageStore throws exception when image is empty") {
    auto store = std::make_shared<ImageStore>(1);
    cv::Mat img;
    CHECK_THROWS_AS(store->put(test_now(), img), std::invalid_argument);
}

// test Imagestore drops oldest frames when size is exceeded

TEST_CASE("ImageStore drops oldest frames when size is exceeded") {
    auto store = std::make_shared<ImageStore>(2);
    cv::Mat img1 = create_random_image(3, 3);
    cv::Mat img2 = create_random_image(3, 3);
    cv::Mat img3 = create_random_image(3, 3);
    Timestamp t1 = test_timestamp_offset_ms(-100);
    Timestamp t2 = test_timestamp_offset_ms(-50);
    Timestamp t3 = test_now();
    store->put(t1, img1);
    store->put(t2, img2);
    store->put(t3, img3);
    CHECK(store->get(t1).has_value() == false);
    CHECK(store->get(t2).has_value() == true);
    CHECK(store->get(t3).has_value() == true);
    cv::Mat img2_retrieved = store->get(t2).value();
    cv::Mat img3_retrieved = store->get(t3).value();
    CHECK(cv::countNonZero(img2_retrieved != img2) == 0);
    CHECK(cv::countNonZero(img3_retrieved != img3) == 0);
}


// Test single frame is enqued correctly by stream

TEST_CASE("Single frame is enqued correctly by stream") {
    auto store = std::make_shared<ImageStore>(1);
    MockCameraCapture cam_capture("test", 3, 3, V4L2_PIX_FMT_YUYV);
    cv::Mat img = create_random_image(3, 3);
    cam_capture.setMockFrames({img});
    Stream stream(store, &cam_capture);
    auto frame_queue = std::make_shared<FrameQueue>();
    stream.register_frame_queue(frame_queue);
    stream.start();
    // Wait for 500 ms to allow the stream to process the frame
    usleep(10 * 1000);
    // stop the stream
    stream.stop();
    CHECK(frame_queue->size() == 1);
    std::shared_ptr<FrameEvent> frame_event = frame_queue->front();
    cv::Mat image_retrieved = store->get(frame_event->get_timestamp()).value();
    CHECK(cv::countNonZero(image_retrieved != img) == 0);
}

TEST_CASE("fit_within scales large frames down, keeping the aspect ratio") {
    const cv::Size vga(640, 480);
    SUBCASE("16:9 frame fits the width") {
        cv::Mat out = fit_within(cv::Mat(720, 1280, CV_8UC3, cv::Scalar(10, 20, 30)), vga);
        CHECK(out.size() == cv::Size(640, 360));
        CHECK(out.at<cv::Vec3b>(100, 100) == cv::Vec3b(10, 20, 30));
    }
    SUBCASE("4:3 frame is scaled to exactly the limit") {
        CHECK(fit_within(cv::Mat(1944, 2592, CV_8UC3), vga).size() == vga);
    }
    SUBCASE("portrait frame fits the height") {
        CHECK(fit_within(cv::Mat(960, 480, CV_8UC3), vga).size() == cv::Size(240, 480));
    }
    SUBCASE("frames that fit are not touched") {
        cv::Mat small(240, 320, CV_8UC3);
        CHECK(fit_within(small, vga).data == small.data);
        CHECK(fit_within(cv::Mat(480, 640, CV_8UC3), vga).size() == vga);
    }
    SUBCASE("no limit, or no frame") {
        CHECK(fit_within(cv::Mat(720, 1280, CV_8UC3), cv::Size()).size() == cv::Size(1280, 720));
        CHECK(fit_within(cv::Mat(), vga).empty());
    }
}

TEST_CASE("Stream stores frames scaled down to its maximum frame size") {
    auto store = std::make_shared<ImageStore>(1);
    MockCameraCapture cam_capture("test", 1280, 720, V4L2_PIX_FMT_YUYV);
    cam_capture.setMockFrames({create_random_image(720, 1280)});
    Stream stream(store, &cam_capture);
    stream.set_max_frame_size(cv::Size(640, 480));
    auto frame_queue = std::make_shared<FrameQueue>();
    stream.register_frame_queue(frame_queue);
    stream.start();
    usleep(10 * 1000);
    stream.stop();
    REQUIRE(frame_queue->size() >= 1);
    cv::Mat stored = store->get(frame_queue->front()->get_timestamp()).value();
    CHECK(stored.size() == cv::Size(640, 360));
}

TEST_CASE("crop_fraction cuts a window given as fractions") {
    // Columns hold their own index, so the window's position can be read off.
    cv::Mat frame(100, 200, CV_8UC1);
    for (int x = 0; x < frame.cols; ++x) frame.col(x).setTo(x);
    SUBCASE("window to the right") {
        cv::Mat out = crop_fraction(frame, {0.25, 0.1, 0.5, 0.5});
        CHECK(out.size() == cv::Size(100, 50));
        CHECK(out.at<uchar>(0, 0) == 50);
        CHECK(out.at<uchar>(0, 99) == 149);
    }
    SUBCASE("clamped to the frame") {
        CHECK(crop_fraction(frame, {0.9, 0.0, 0.5, 1.0}).size() == cv::Size(20, 100));
    }
    SUBCASE("no window keeps the frame") {
        CHECK(crop_fraction(frame, cv::Rect2d()).data == frame.data);
        CHECK(crop_fraction(cv::Mat(), {0.1, 0.1, 0.5, 0.5}).empty());
    }
}

TEST_CASE("parse_crop reads x,y,w,h fractions") {
    auto window = parse_crop("0.21,0.222,0.741,0.556");
    REQUIRE(window.has_value());
    CHECK(window->x == doctest::Approx(0.21));
    CHECK(window->height == doctest::Approx(0.556));
    CHECK(parse_crop("0, 0, 1, 1").has_value());
    CHECK_FALSE(parse_crop("0.5,0,0.6,1").has_value());  // past the right edge
    CHECK_FALSE(parse_crop("0,0,1").has_value());
    CHECK_FALSE(parse_crop("0,0,1,1,1").has_value());
    CHECK_FALSE(parse_crop("a,0,1,1").has_value());
    CHECK_FALSE(parse_crop("0,0,0,1").has_value());
}

TEST_CASE("Stream crops, then scales the frames it stores") {
    auto store = std::make_shared<ImageStore>(1);
    MockCameraCapture cam_capture("test", 1296, 972, V4L2_PIX_FMT_YUYV);
    cv::Mat image(972, 1296, CV_8UC3, cv::Scalar(0, 0, 0));
    // A white block right of centre; the crop must keep it.
    image(cv::Rect(1000, 400, 100, 100)).setTo(cv::Scalar(255, 255, 255));
    cam_capture.setMockFrames({image});
    Stream stream(store, &cam_capture);
    stream.set_crop({0.21, 0.222, 0.741, 0.556});
    stream.set_max_frame_size(cv::Size(640, 360));
    auto frame_queue = std::make_shared<FrameQueue>();
    stream.register_frame_queue(frame_queue);
    stream.start();
    usleep(10 * 1000);
    stream.stop();
    REQUIRE(frame_queue->size() >= 1);
    cv::Mat stored = store->get(frame_queue->front()->get_timestamp()).value();
    CHECK(stored.size() == cv::Size(640, 360));
    CHECK(stored.isContinuous());
    // The block's centre (1050, 450) lands at ((1050 - 272) * 640/960, (450 - 216) * 360/540).
    CHECK(stored.at<cv::Vec3b>(156, 519)[0] > 200);
    CHECK(stored.at<cv::Vec3b>(20, 20)[0] < 50);
}

TEST_CASE("Stream copies a crop that needs no scaling") {
    auto store = std::make_shared<ImageStore>(1);
    MockCameraCapture cam_capture("test", 200, 100, V4L2_PIX_FMT_YUYV);
    cam_capture.setMockFrames({create_random_image(100, 200)});
    Stream stream(store, &cam_capture);
    stream.set_crop({0.5, 0.0, 0.5, 1.0});
    auto frame_queue = std::make_shared<FrameQueue>();
    stream.register_frame_queue(frame_queue);
    stream.start();
    usleep(10 * 1000);
    stream.stop();
    REQUIRE(frame_queue->size() >= 1);
    cv::Mat stored = store->get(frame_queue->front()->get_timestamp()).value();
    CHECK(stored.size() == cv::Size(100, 100));
    CHECK(stored.isContinuous());
}

// Test stream without frame queue cannot be started

TEST_CASE("Stream without frame queue cannot be started") {
    auto store = std::make_shared<ImageStore>(1);
    MockCameraCapture cam_capture("test", 3, 3, V4L2_PIX_FMT_YUYV);
    Stream stream(store, &cam_capture);
    CHECK_THROWS_AS(stream.start(), std::runtime_error);
}