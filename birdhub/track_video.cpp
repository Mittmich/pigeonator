// Runs the bird detector and the tracker of `pgn deter` over a video file
// and prints the tracks: to tune the tracker on real recordings. The
// defaults are those of pgn deter.
//
//   track_video VIDEO [--model PATH] [--confidence F] [--track_confidence F]
//               [--track_gap_frames N] [--minimum_detections N] [--min_area N]
#include "detection.hpp"
#include "mm.hpp"
#include <CLI/CLI.hpp>
#include <iomanip>
#include <iostream>
#include <map>

int main(int argc, char** argv) {
    CLI::App app{"Print the bird tracks pgn deter finds in a video"};
    std::string video, model = "weights/bh_v5_320n.onnx";
    float confidence = 0.6f, track_confidence = 0.35f;
    int gap_frames = 20, minimum_detections = 5, min_area = 750;
    app.add_option("video", video)->required();
    app.add_option("--model", model);
    app.add_option("--confidence", confidence, "Confidence a detection needs to count towards consensus");
    app.add_option("--track_confidence", track_confidence, "Confidence a detection needs to be tracked");
    app.add_option("--track_gap_frames", gap_frames, "Frames a track survives without a detection");
    app.add_option("--minimum_detections", minimum_detections);
    app.add_option("--min_area", min_area, "Smallest box area in pixels");
    CLI11_PARSE(app, argc, argv);

    cv::VideoCapture capture(video);
    if (!capture.isOpened()) {
        std::cerr << "cannot open " << video << std::endl;
        return 1;
    }
    auto store = std::make_shared<ImageStore>(50);
    // Frames are read faster or slower than real time: never skip them as stale.
    auto bird = std::make_shared<BirdDetectorYolov5>(store, model, cv::Size(), track_confidence, 0.45f,
                                                     std::chrono::hours(24 * 365), min_area, false);
    SingleClassSequenceDetector sequence(bird, store, minimum_detections, 0.3f, gap_frames, 100.0f, confidence);

    struct Seen { int first = -1, last = -1, emitted = 0; std::string label; };
    std::map<std::string, Seen> tracks;
    int raw_frames = 0, frame_index = 0;
    const Timestamp start = std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now());
    cv::Mat frame;
    while (capture.read(frame)) {
        const Timestamp ts = start + std::chrono::milliseconds(100 * frame_index);
        store->put(ts, frame);
        auto result = sequence.detect(std::make_shared<FrameEvent>(ts, std::nullopt));
        if (!sequence.take_candidates().empty()) raw_frames++;
        if (result) {
            for (const auto& detection : result->get_detections()) {
                const auto uuids = detection.get_track_uuids().value_or(std::vector<std::string>{});
                const std::string uuid = uuids.empty() ? "?" : uuids.front().substr(0, 8);
                Seen& seen = tracks[uuid];
                if (seen.first < 0) seen.first = frame_index;
                seen.last = frame_index;
                seen.emitted++;
                seen.label = detection.get_labels()->front();
            }
        }
        frame_index++;
    }
    std::cout << frame_index << " frames, " << raw_frames << " with a detection >= " << track_confidence
              << ", " << tracks.size() << " confirmed track(s)\n";
    for (const auto& [uuid, seen] : tracks) {
        std::cout << "  " << uuid << " " << std::setw(7) << seen.label << "  frames " << seen.first << "-"
                  << seen.last << " (" << std::fixed << std::setprecision(1) << seen.first / 10.0 << "-"
                  << seen.last / 10.0 << " s), " << seen.emitted << " detections\n";
    }
    return 0;
}
