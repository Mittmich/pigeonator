#include "test_utils.hpp"
#include "detection.hpp"
#include "onnx_info.hpp"
#include "timestamp_utils.hpp"
#include <doctest/doctest.h>

namespace {

// Frame `index` of a test video, or an empty Mat if it cannot be read.
cv::Mat video_frame(const std::string& path, int index) {
    cv::VideoCapture capture(path);
    cv::Mat frame;
    for (int i = 0; i <= index; ++i) {
        if (!capture.read(frame)) {
            return cv::Mat();
        }
    }
    return frame.clone();
}

// Detections of one frame, in the order the detector reports them.
std::vector<Detection> detect_frame(BirdDetectorYolov5& detector, std::shared_ptr<ImageStore> store,
                                    cv::Mat frame) {
    auto timestamp = test_now();
    store->put(timestamp, frame);
    auto result = detector.detect(std::make_shared<FrameEvent>(timestamp, std::nullopt));
    return result.has_value() ? result->get_detections() : std::vector<Detection>{};
}

}

TEST_CASE("onnx_input_size reads the input size an ONNX model declares") {
    SUBCASE("640x640 model") {
        auto size = onnx_input_size("weights/bh_v3.onnx");
        REQUIRE(size.has_value());
        CHECK(*size == cv::Size(640, 640));
    }
    SUBCASE("320x320 model") {
        auto size = onnx_input_size("weights/bh_v4_320.onnx");
        REQUIRE(size.has_value());
        CHECK(*size == cv::Size(320, 320));
    }
    SUBCASE("320x320 nano model") {
        auto size = onnx_input_size("weights/bh_v5_320n.onnx");
        REQUIRE(size.has_value());
        CHECK(*size == cv::Size(320, 320));
    }
    SUBCASE("256x256 nano model") {
        auto size = onnx_input_size("weights/bh_v5_256n.onnx");
        REQUIRE(size.has_value());
        CHECK(*size == cv::Size(256, 256));
    }
    SUBCASE("missing file") {
        CHECK_FALSE(onnx_input_size("weights/does_not_exist.onnx").has_value());
    }
    SUBCASE("a file that is not an ONNX model") {
        CHECK_FALSE(onnx_input_size("weights/bh_v4_320_classes.txt").has_value());
    }
}

TEST_CASE("BirdDetectorYolov5 takes its input size from the model") {
    auto store = std::make_shared<ImageStore>(10);
    SUBCASE("no size given") {
        BirdDetectorYolov5 detector(store, "weights/bh_v4_320.onnx");
        CHECK(detector.input_size() == cv::Size(320, 320));
    }
    SUBCASE("a different size given: the model's fixed size wins") {
        BirdDetectorYolov5 detector(store, "weights/bh_v4_320.onnx", cv::Size(640, 640));
        CHECK(detector.input_size() == cv::Size(320, 320));
    }
    SUBCASE("640 model") {
        BirdDetectorYolov5 detector(store, "weights/bh_v3.onnx");
        CHECK(detector.input_size() == cv::Size(640, 640));
    }
    SUBCASE("FP16 can be turned off") {
        BirdDetectorYolov5 detector(store, "weights/bh_v4_320.onnx", cv::Size(), 0.25f, 0.45f,
                                    std::chrono::seconds(10), 50, false);
        CHECK_FALSE(detector.fp16_requested());
    }
}

TEST_CASE("bh_v5_320n finds the pigeon in the sitting-bird video, in FP32 and FP16") {
    // Frame 20: bh_v3 (640), bh_v4_320 and bh_v5_320n all score the pigeon above 0.8.
    cv::Mat frame = video_frame("tests/test_videos/video_with_single_sitting_bird.mp4", 20);
    REQUIRE_FALSE(frame.empty());

    auto store = std::make_shared<ImageStore>(10);
    // the thresholds deter uses
    BirdDetectorYolov5 fp32(store, "weights/bh_v5_320n.onnx", cv::Size(), 0.6f, 0.45f,
                            std::chrono::seconds(5000), 50, false);
    BirdDetectorYolov5 fp16(store, "weights/bh_v5_320n.onnx", cv::Size(), 0.6f, 0.45f,
                            std::chrono::seconds(5000), 50, true);

    auto from_fp32 = detect_frame(fp32, store, frame);
    auto from_fp16 = detect_frame(fp16, store, frame);
    REQUIRE(from_fp32.size() == 1);
    REQUIRE(from_fp16.size() == 1);

    const auto labels = from_fp32[0].get_labels().value();
    const auto boxes = from_fp32[0].get_bounding_boxes().value();
    const auto confidences = from_fp32[0].get_confidences().value();
    REQUIRE(labels.size() == 1);
    CHECK(labels[0] == "Pigeon");
    CHECK(confidences[0] > 0.7f);

    // FP16 (where available) reports the same bird
    const auto boxes16 = from_fp16[0].get_bounding_boxes().value();
    REQUIRE(boxes16.size() == 1);
    CHECK(from_fp16[0].get_labels().value()[0] == "Pigeon");
    CHECK(from_fp16[0].get_confidences().value()[0] == doctest::Approx(confidences[0]).epsilon(0.02));
    const cv::Rect overlap = boxes[0] & boxes16[0];
    const double iou = static_cast<double>(overlap.area()) / (boxes[0] | boxes16[0]).area();
    CHECK(iou > 0.95);
}
