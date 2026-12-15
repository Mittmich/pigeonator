#include "video/video.hpp"
#include "orchestration/orchestration.hpp"
#include "detection/detection.hpp"
#include "memory_management/mm.hpp"
#include "recording/recorder.hpp"
#include "effectors/mock_effector.hpp"
#include "effectors/sound_effector.hpp"
#include "remote_events/remote_events.hpp"
#include "remote_events/health_reporter.hpp"
#include "remote_events/live_view.hpp"
#include "logging/logger.hpp"
#include <filesystem>
#include <unistd.h>
#include <CLI/CLI.hpp>
#include <iostream>
#include <vector>
#include <sstream>
#include <opencv2/opencv.hpp>

// Parse comma-separated target classes string to vector
static std::vector<std::string> parse_classes(const std::string& s) {
    std::vector<std::string> result;
    std::stringstream ss(s);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (!token.empty()) result.push_back(token);
    }
    return result;
}

struct CameraOptions {
    int width = 640;
    int height = 480;
    std::string pixel_format = "auto";
    // Window of the camera frame that is kept, as fractions; empty: all.
    cv::Rect2d crop;
    // Size frames are scaled down to; 0: width x height.
    int frame_width = 0;
    int frame_height = 0;
};

// Apply the crop and the frame size to a new stream.
static void configure_stream(Stream& stream, const CameraOptions& options) {
    stream.set_crop(options.crop);
    stream.set_max_frame_size({options.frame_width > 0 ? options.frame_width : options.width,
                               options.frame_height > 0 ? options.frame_height : options.height});
}

// Build a CameraCapture from a device string: a V4L2 device path (Linux), a
// camera index or a stream URL.
static std::unique_ptr<CameraCapture> make_camera(const std::string& device, const CameraOptions& options, int fps) {
#ifdef __linux__
    if (device.rfind("/dev/", 0) == 0) {
        // validated by the CLI option check
        uint32_t format = pixfmt::from_name(options.pixel_format).value();
        return std::make_unique<V4l2CameraCapture>(device, options.width, options.height, format, false, fps);
    }
#else
    (void)options;
    (void)fps;
#endif
    try {
        int idx = std::stoi(device);
        return std::make_unique<OpenCVCameraCapture>(idx);
    } catch (const std::invalid_argument&) {
        return std::make_unique<OpenCVCameraCapture>(device);
    }
}

// Frames kept in memory (same default as the Python version). Must cover the
// recorder look-back plus how far detectors and the recorder lag behind.
constexpr int kDefaultImageStoreFrames = 500;
// Frames written before the first detection of an event (Python: 20).
constexpr int kLookBackFrames = 20;

// The host name, for the server's health reports.
static std::string default_device_name() {
    char name[256] = {};
    if (gethostname(name, sizeof(name) - 1) != 0 || name[0] == '\0') {
        return "pigeonator";
    }
    return name;
}

#ifndef PGN_VERSION
#define PGN_VERSION "unknown"
#endif

int main(int argc, char** argv) {
    VideoEventManager::setup_signal_handlers();

    CLI::App app{"Pigeonator - bird detection and deterrence system"};
    app.require_subcommand(1);
    // let global options (camera, buffer) follow the subcommand, as in the readme
    app.fallthrough();
    int image_store_frames = kDefaultImageStoreFrames;
    app.add_option("--buffer_frames", image_store_frames,
                   "Number of frames kept in memory")->default_val(kDefaultImageStoreFrames);
    CameraOptions camera_options;
    app.add_option("--width", camera_options.width, "Frame width: requested from V4L2 devices; larger frames from any source are scaled down to fit")->default_val(640);
    app.add_option("--height", camera_options.height, "Frame height: requested from V4L2 devices; larger frames from any source are scaled down to fit")->default_val(480);
    app.add_option("--pixel_format", camera_options.pixel_format,
                   "V4L2 pixel format: auto, mjpeg, yuyv, nv12, yuv420, rgb24, bgr24. "
                   "For a Raspberry Pi camera module run under `libcamerify`.")
        ->default_val("auto")
        ->check([](const std::string& value) {
            return pixfmt::from_name(value).has_value() ? std::string() : "unknown pixel format: " + value;
        });
    std::string crop_text;
    app.add_option("--crop", crop_text,
                   "Keep only this window of the camera frame: x,y,w,h as fractions, "
                   "e.g. 0.21,0.22,0.74,0.56 (default: the whole frame)")
        ->check([](const std::string& value) {
            return parse_crop(value).has_value() ? std::string() : "expected x,y,w,h as fractions within 0..1: " + value;
        });
    app.add_option("--frame_width", camera_options.frame_width,
                   "Width frames are scaled down to after cropping (default: --width)");
    app.add_option("--frame_height", camera_options.frame_height,
                   "Height frames are scaled down to after cropping (default: --height)");
    bool fp32_inference = false;
    app.add_flag("--fp32", fp32_inference,
                 "Run bird detection in FP32 instead of FP16 on 64-bit ARM");

    // ─── record ────────────────────────────────────────────────────────────
    auto* rec = app.add_subcommand("record", "Recording commands");
    rec->require_subcommand(1);

    // record continuous
    std::string cont_device, cont_outdir;
    int cont_fps = 10;
    auto* cont_cmd = rec->add_subcommand("continuous", "Record all frames continuously");
    cont_cmd->add_option("device", cont_device, "Camera device index or path")->required();
    cont_cmd->add_option("outputdir", cont_outdir, "Output directory")->required();
    cont_cmd->add_option("--fps", cont_fps)->default_val(10);

    // record motion
    std::string mot_device, mot_outdir;
    int mot_fps = 10, mot_slack = 100;
    auto* mot_cmd = rec->add_subcommand("motion", "Record triggered by motion");
    mot_cmd->add_option("device", mot_device, "Camera device index or path")->required();
    mot_cmd->add_option("outputdir", mot_outdir, "Output directory")->required();
    mot_cmd->add_option("--fps", mot_fps)->default_val(10);
    mot_cmd->add_option("--slack", mot_slack, "Post-event slack frames")->default_val(100);

    // record birds
    std::string birds_device, birds_outdir, birds_model;
    int birds_fps = 10, birds_slack = 100, birds_min_detections = 20;
    auto* birds_cmd = rec->add_subcommand("birds", "Record triggered by bird detection");
    birds_cmd->add_option("device", birds_device, "Camera device index or path")->required();
    birds_cmd->add_option("outputdir", birds_outdir, "Output directory")->required();
    birds_cmd->add_option("--fps", birds_fps)->default_val(10);
    birds_cmd->add_option("--slack", birds_slack, "Post-event slack frames")->default_val(100);
    birds_cmd->add_option("--model", birds_model, "Path to ONNX model")->default_val("weights/bh_v5_320n.onnx");
    birds_cmd->add_option("--minimum_detections", birds_min_detections, "Min detections for consensus")->default_val(20);

    // ─── deter ─────────────────────────────────────────────────────────────
    std::string deter_device, deter_outdir;
    std::string deter_target_classes = "Pigeon,Crow";
    int deter_fps = 10, deter_slack = 100, deter_min_detections = 5;
    int deter_motion_th_area = 2000;
    float deter_confidence = 0.6f, deter_track_confidence = 0.35f;
    int deter_track_gap_frames = 20;
    int deter_sound_volume = 90;
    std::string deter_alsa_card = "2";
    std::string deter_model, deter_effector, deter_sound_path;
    bool deter_record = true;
    std::string deter_bh_server, deter_bh_user, deter_bh_password;
    bool deter_bh_verify_ssl = false;
    std::string deter_device_name = default_device_name();
    int deter_health_interval = 60;
    double deter_live_fps = 2.0;
    bool deter_review = false;
    int deter_review_max_seconds = 60;

    auto* deter_cmd = app.add_subcommand("deter", "Full deterrence pipeline");
    deter_cmd->add_option("device", deter_device, "Camera device index or path")->required();
    deter_cmd->add_option("outputdir", deter_outdir, "Output directory")->required();
    deter_cmd->add_option("--target_classes", deter_target_classes, "Comma-separated target classes")->default_val("Pigeon,Crow");
    deter_cmd->add_option("--fps", deter_fps)->default_val(10);
    deter_cmd->add_option("--slack", deter_slack, "Post-event slack frames")->default_val(100);
    deter_cmd->add_option("--model", deter_model, "Path to ONNX model")->default_val("weights/bh_v5_320n.onnx");
    deter_cmd->add_option("--effector", deter_effector, "Effector type: mock or sound")->default_val("mock");
    deter_cmd->add_option("--sound_path", deter_sound_path, "Sound file for SoundEffector")->default_val("sounds/crow_1.mp3");
    deter_cmd->add_option("--sound_volume", deter_sound_volume, "Speaker volume in percent (ALSA Master)")->default_val(90);
    deter_cmd->add_option("--alsa_card", deter_alsa_card, "ALSA card the sound plays on (number or name)")->default_val("2");
    deter_cmd->add_flag("--no-record{false}", deter_record, "Disable recording");
    deter_cmd->add_option("--minimum_detections", deter_min_detections,
                          "Detections at --confidence a track needs for consensus")->default_val(5);
    deter_cmd->add_option("--confidence", deter_confidence,
                          "Confidence a detection needs to count towards consensus")->default_val(0.6f);
    deter_cmd->add_option("--track_confidence", deter_track_confidence,
                          "Confidence a detection needs to keep a track going (bridges flickering detections)")
        ->default_val(0.35f);
    deter_cmd->add_option("--track_gap_frames", deter_track_gap_frames,
                          "Frames a track survives without a detection")->default_val(20);
    deter_cmd->add_option("--motion_th_area", deter_motion_th_area, "Motion threshold area in pixels")->default_val(2000);
    deter_cmd->add_option("--bh_server",   deter_bh_server,   "Remote birdhub server URL (e.g. http://host:8000)");
    deter_cmd->add_option("--bh_user",     deter_bh_user,     "HTTP Basic Auth username");
    deter_cmd->add_option("--bh_password", deter_bh_password, "HTTP Basic Auth password (or env PGN_BH_PASSWORD)")
        ->envname("PGN_BH_PASSWORD");
    deter_cmd->add_option("--bh_verify_ssl", deter_bh_verify_ssl, "Verify the server's TLS certificate")->default_val(false);
    deter_cmd->add_option("--device_name", deter_device_name, "Name of this device in the server's health reports")
        ->default_val(deter_device_name);
    deter_cmd->add_option("--health_interval", deter_health_interval,
                          "Seconds between health reports to the server (0: none)")->default_val(60);
    deter_cmd->add_option("--live_fps", deter_live_fps,
                          "Frames per second for the server's Live page while someone watches it (0: off)")
        ->default_val(2.0);
    deter_cmd->add_flag("--review", deter_review,
                        "Review mode: also record motion without a detection, and send a summary of "
                        "each video's prediction, so the server can count true/false positives/negatives");
    deter_cmd->add_option("--review_max_seconds", deter_review_max_seconds,
                          "Longest motion-only recording in review mode; motion is then ignored for half as long")
        ->default_val(60);

    CLI11_PARSE(app, argc, argv);
    if (!crop_text.empty()) {
        camera_options.crop = parse_crop(crop_text).value();
    }

    // ─── handle: record continuous ─────────────────────────────────────────
    if (*cont_cmd) {
        auto camera = make_camera(cont_device, camera_options, cont_fps);
        auto image_store = std::make_shared<ImageStore>(image_store_frames);
        auto stream = Stream(image_store, camera.get());
        configure_stream(stream, camera_options);
        auto recorder = std::make_shared<ContinuousRecorder>(
            std::set<EventType>({EventType::NEW_FRAME}),
            image_store, cont_outdir, cv::Size(), cont_fps
        );
        auto manager = VideoEventManager(stream);
        manager.add_subscriber(recorder);
        manager.run();
        return 0;
    }

    // ─── handle: record motion ─────────────────────────────────────────────
    if (*mot_cmd) {
        auto camera = make_camera(mot_device, camera_options, mot_fps);
        auto image_store = std::make_shared<ImageStore>(image_store_frames);
        auto stream = Stream(image_store, camera.get());
        configure_stream(stream, camera_options);
        auto motion_detector = std::make_shared<MotionDetector>(
            image_store, 20, 21, 5, 1000, 1, std::chrono::seconds(5)
        );
        auto recorder = std::make_shared<EventRecorder>(
            std::set<EventType>({EventType::NEW_FRAME, EventType::DETECTION}),
            image_store, mot_outdir, mot_slack, mot_fps, kLookBackFrames
        );
        auto manager = VideoEventManager(stream);
        manager.add_subscriber(motion_detector);
        manager.add_subscriber(recorder);
        manager.run();
        return 0;
    }

    // ─── handle: record birds ──────────────────────────────────────────────
    if (*birds_cmd) {
        auto camera = make_camera(birds_device, camera_options, birds_fps);
        auto image_store = std::make_shared<ImageStore>(image_store_frames);
        auto stream = Stream(image_store, camera.get());
        configure_stream(stream, camera_options);
        auto motion_detector = std::make_shared<MotionDetector>(
            image_store, 20, 21, 5, 1000, 1, std::chrono::seconds(2)
        );
        auto bird_detector = std::make_shared<BirdDetectorYolov5>(
            image_store, birds_model, cv::Size(), 0.25f, 0.45f,
            std::chrono::seconds(10), 50, !fp32_inference
        );
        auto sequence_detector = std::make_shared<SingleClassSequenceDetector>(
            bird_detector, image_store, birds_min_detections
        );
        auto combined = std::make_shared<MotionActivatedDetector>(
            motion_detector, sequence_detector, image_store, birds_slack
        );
        auto recorder = std::make_shared<EventRecorder>(
            std::set<EventType>({EventType::NEW_FRAME, EventType::DETECTION}),
            image_store, birds_outdir, birds_slack, birds_fps, kLookBackFrames
        );
        auto manager = VideoEventManager(stream);
        manager.add_subscriber(combined);
        manager.add_subscriber(recorder);
        manager.run();
        return 0;
    }

    // ─── handle: deter ─────────────────────────────────────────────────────
    if (*deter_cmd) {
        // Health reports go to the same server as the detections.
        std::shared_ptr<HealthReporter> health;
        if (!deter_bh_server.empty() && deter_health_interval > 0) {
            HealthReporterConfig health_config;
            health_config.server = {deter_bh_server, deter_bh_user, deter_bh_password, deter_bh_verify_ssl};
            health_config.device = deter_device_name;
            health_config.version = PGN_VERSION;
            health_config.interval = std::chrono::seconds(deter_health_interval);
            health_config.expected_fps = deter_fps;
            health_config.disk_path = deter_outdir;
            health_config.hello_details = {
                {"command", "deter"}, {"model", deter_model}, {"camera", deter_device},
                {"fps", deter_fps}, {"effector", deter_effector}, {"fp32", fp32_inference},
                {"review", deter_review},
            };
            health = std::make_shared<HealthReporter>(health_config);
        }
        try {
            auto target_classes = parse_classes(deter_target_classes);
            auto camera = make_camera(deter_device, camera_options, deter_fps);
            auto image_store = std::make_shared<ImageStore>(image_store_frames);
            auto stream = Stream(image_store, camera.get());
            configure_stream(stream, camera_options);

            auto motion_detector = std::make_shared<MotionDetector>(
                image_store, 20, 21, 5, deter_motion_th_area, 1, std::chrono::seconds(2)
            );
            auto bird_detector = std::make_shared<BirdDetectorYolov5>(
                image_store, deter_model, cv::Size(), std::min(deter_track_confidence, deter_confidence), 0.45f,
                std::chrono::seconds(2), deter_motion_th_area, !fp32_inference
            );
            // Same chain as the Python MotionActivatedSingleClassDetector: YOLO
            // only runs while there is motion (plus slack frames), and a class is
            // reported only after a track reaches minimum_detections.
            auto sequence_detector = std::make_shared<SingleClassSequenceDetector>(
                bird_detector, image_store, deter_min_detections, 0.3f, deter_track_gap_frames, 100.0f,
                deter_confidence
            );
            auto combined = std::make_shared<MotionActivatedDetector>(
                motion_detector, sequence_detector, image_store, deter_slack
            );

            std::shared_ptr<Effector> effector;
            if (deter_effector == "sound") {
                SoundEffectorConfig sound_config;
                sound_config.sound_file = deter_sound_path;
                sound_config.volume = deter_sound_volume;
                sound_config.alsa_card = deter_alsa_card;
                sound_config.set_hardware_volume = true;
                effector = std::make_shared<SoundEffector>(target_classes, sound_config);
            } else {
                effector = std::make_shared<MockEffector>(target_classes);
            }

            auto manager = VideoEventManager(stream);
            manager.add_subscriber(combined);
            manager.add_subscriber(effector);

            if (!deter_bh_server.empty()) {
                auto dispatcher = std::make_shared<EventDispatcher>(
                    deter_bh_server, deter_bh_user, deter_bh_password, deter_bh_verify_ssl
                );
                manager.add_subscriber(dispatcher);
            }

            if (deter_record) {
                auto recorder = std::make_shared<EventRecorder>(
                    std::set<EventType>({EventType::NEW_FRAME, EventType::DETECTION, EventType::EFFECTOR_ACTION}),
                    image_store, deter_outdir, deter_slack, deter_fps, kLookBackFrames
                );
                if (deter_review) {
                    ReviewOptions review;
                    review.max_motion_frames = deter_review_max_seconds * deter_fps;
                    review.cooldown_frames = review.max_motion_frames / 2;
                    review.target_classes = target_classes;
                    review.context = {
                        {"model", std::filesystem::path(deter_model).filename().string()},
                        {"version", PGN_VERSION},
                        {"device", deter_device_name},
                        {"minimum_detections", std::to_string(deter_min_detections)},
                    };
                    recorder->enable_review(review);
                    combined->set_report_motion(true);
                    log_event("INFO", "review_mode", "recording motion without detections too");
                }
                manager.add_subscriber(recorder);
            } else if (deter_review) {
                log_event("WARNING", "review_mode_ignored", "--review needs recording; --no-record given");
            }

            if (!deter_bh_server.empty() && deter_live_fps > 0) {
                LiveViewConfig live_config;
                live_config.server = {deter_bh_server, deter_bh_user, deter_bh_password, deter_bh_verify_ssl};
                live_config.device = deter_device_name;
                live_config.fps = deter_live_fps;
                manager.add_subscriber(std::make_shared<LiveView>(live_config, image_store));
            }

            if (health) {
                health->set_pipeline_probe([bird_detector, combined] {
                    const InferenceStats stats = bird_detector->take_stats();
                    PipelineSample sample;
                    sample.inferences = stats.inferences;
                    sample.inference_total_ms = stats.total_ms;
                    sample.inference_max_ms = stats.max_ms;
                    sample.skipped_stale = stats.skipped_stale;
                    sample.backlog = combined->backlog();
                    return sample;
                });
                manager.add_subscriber(health);
            }

            manager.run();
            return 0;
        } catch (const std::exception& e) {
            if (health) {
                health->report_error(std::string("pgn deter stopped: ") + e.what());
            }
            throw;
        }
    }

    return 0;
}
