#include "events.hpp"
#include <opencv2/opencv.hpp>
#include <set>
#include <thread>
#include "mm.hpp"
#include <chrono>
#include <map>
#include <vector>
#include <memory>
#include <deque>
#include <atomic>
#include <mutex>

#pragma once

// Work done by a YOLO detector since the last take_stats() call.
struct InferenceStats {
    uint64_t inferences = 0;
    double total_ms = 0.0;
    double max_ms = 0.0;
    // frames dropped because they were older than max_delay
    uint64_t skipped_stale = 0;
};

// add detector base class, inheriting from Subscriber

class Detector : public Subscriber {
public:
    Detector(
        std::set<EventType> listening_events,
        std::shared_ptr<ImageStore> image_store
    );
    ~Detector();
    std::set<EventType> listening_to() override;
    void start() override;
    void stop() override;
    void set_event_queue(std::shared_ptr<EventQueue> event_queue) override;
    void notify(std::shared_ptr<Event> event) override;
    virtual std::optional<DetectionEvent> detect(std::shared_ptr<FrameEvent> frame_event) = 0;
    // Detectors that follow tracks: "longest_track:<class>" -> detections in
    // the longest active track of that class. Empty for other detectors.
    virtual std::map<std::string, std::string> track_status() const { return {}; }
    // Detectors that follow tracks: the per-frame detections seen since the
    // last call, consensus or not (see EventType::CANDIDATE_DETECTION).
    // Empty for other detectors.
    virtual std::vector<Detection> take_candidates() { return {}; }
    // Frames waiting to be processed: grows when detection is slower than the camera.
    size_t backlog() const { return event_read_queue.size(); }

protected:
    std::shared_ptr<EventQueue> event_write_queue;
    std::set<EventType> listening_events;
    std::shared_ptr<ImageStore> image_store;
    void _start();
    std::thread queue_thread;
    std::atomic<bool> running{false};
    bool queue_registered = false;
    void poll_read_queue();
    FrameQueue event_read_queue;
};

// create subclass of Detector for motion detection

class MotionDetector : public Detector {
public:
    MotionDetector(
        std::shared_ptr<ImageStore> image_store,
        int threshold,
        int blur,
        int dilate,
        int threshold_area,
        int activation_frames,
        std::chrono::seconds max_delay
    );
    ~MotionDetector();
    std::optional<DetectionEvent> detect(std::shared_ptr<FrameEvent> frame_event) override;
private:
    int threshold;
    int blur;
    int dilate;
    int threshold_area;
    int activation_frames;
    std::chrono::seconds max_delay;
    std::optional<cv::Mat> previous_image;
    int motion_frames;
    std::vector<Detection> detections;
    cv::Mat preprocess_image(cv::Mat image);
};

// create subclass of Detector for bird detection using YOLOv5

class BirdDetectorYolov5 : public Detector {
public:
    // image_size: the model's input size. Empty (the default) takes it from
    // the ONNX file; a model with a fixed input size always uses its own.
    // prefer_fp16: on 64-bit ARM, run convolutions in FP16 (about 1.3x
    // faster on a Raspberry Pi 5, same detections). OpenCV falls back to
    // FP32 by itself if the CPU or the OpenCV build cannot do FP16.
    BirdDetectorYolov5(
        std::shared_ptr<ImageStore> image_store,
        const std::string& model_path,
        cv::Size image_size = cv::Size(),
        float confidence_threshold = 0.25f,
        float iou_threshold = 0.45f,
        std::chrono::seconds max_delay = std::chrono::seconds(10),
        int threshold_area = 50,
        bool prefer_fp16 = true
    );
    ~BirdDetectorYolov5();
    std::optional<DetectionEvent> detect(std::shared_ptr<FrameEvent> frame_event) override;

    // The input size frames are resized to.
    cv::Size input_size() const { return image_size; }
    // Whether FP16 inference was requested (OpenCV may still fall back).
    bool fp16_requested() const { return use_fp16; }
    // Returns the statistics gathered since the previous call and resets them.
    InferenceStats take_stats();

    static constexpr int kDefaultInputSize = 640;

private:
    std::string model_path;
    cv::dnn::Net net;
    cv::Size image_size;
    bool prefer_fp16;
    bool use_fp16 = false;
    std::mutex stats_mutex;
    InferenceStats stats;
    float confidence_threshold;
    float iou_threshold;
    std::chrono::seconds max_delay;
    int threshold_area;
    std::vector<std::string> class_names;
    bool model_loaded;
    
    void load_model();
    void load_class_names_from_model();
    std::vector<std::string> get_default_class_names();
    cv::Mat preprocess_image(const cv::Mat& image);
    std::vector<cv::Rect> extract_boxes(const std::vector<cv::Mat>& outputs, const cv::Size& original_size, 
                                       std::vector<float>& confidences, std::vector<int>& class_ids);
    cv::Rect convert_bbox_to_original_size(const cv::Rect& bbox, const cv::Size& original_size, const cv::Size& resized_size);
    void apply_nms(std::vector<cv::Rect>& boxes, std::vector<float>& confidences, std::vector<int>& class_ids);
};

// Forward declarations for object tracking
struct ClassStatistics;
struct Track;
class ObjectTracker;

// Class statistics for tracking class votes
struct ClassStatistics {
    float total_confidence;
    int detection_count;
    
    ClassStatistics();
    float get_average_confidence() const;
    float get_weighted_score() const;
};

// Track structure for object tracking
struct Track {
    int track_id;
    std::string track_uuid; // globally unique identifier for the track
    cv::Rect last_bbox;
    cv::Point2f last_center;
    std::map<std::string, ClassStatistics> class_votes;
    int frames_since_last_detection;
    int total_detections_in_track;
    // Detections at or above the tracker's confirm_confidence: only these
    // count towards consensus. Weaker ones keep the track alive.
    int confirmed_detections = 0;
    std::vector<cv::Point2f> trajectory;
    Timestamp last_detection_time;
    // Single-box detections of this track not yet emitted as consensus
    std::vector<Detection> detections_in_track;
    
    Track(int id, const cv::Rect& bbox, Timestamp timestamp);
    std::string get_most_likely_class() const;
    bool has_reached_consensus(int minimum_detections) const;
    float get_mean_confidence_for_consensus_class() const;
};

// Object tracker for managing multiple tracks
class ObjectTracker {
public:
    ObjectTracker(
        float iou_threshold = 0.3f, 
        int max_frames_without_detection = 5, 
        float max_path_length_threshold = 100.0f,
        float confirm_confidence = 0.0f
    );
    
    void update_tracks(const std::vector<Detection>& detections, Timestamp current_time);
    std::vector<Track> get_tracks_with_consensus(int minimum_detections) const;
    std::vector<Track> get_all_active_tracks() const;
    void remove_track(int track_id);
    void prune_tracks();
    // For each consensus track: a copy of the track and the detections it
    // has not emitted yet (which the live track then forgets).
    std::vector<std::pair<Track, std::vector<Detection>>> take_unemitted_consensus_detections(int minimum_detections);
    
private:
    std::vector<Track> active_tracks;
    int next_track_id;
    float iou_threshold;
    int max_frames_without_detection;
    float max_path_length_threshold;
    float confirm_confidence;
    
    float calculate_iou(const cv::Rect& box1, const cv::Rect& box2) const;
    float calculate_distance(const cv::Point2f& p1, const cv::Point2f& p2) const;
    void associate_detections_to_tracks(const std::vector<Detection>& detections, Timestamp current_time);
    void create_new_tracks(const std::vector<Detection>& unassociated_detections, Timestamp current_time);
    void increment_frames_without_detection();
};

// Single class sequence detector with object tracking
class SingleClassSequenceDetector : public Detector {
public:
    SingleClassSequenceDetector(
        std::shared_ptr<Detector> base_detector,
        std::shared_ptr<ImageStore> image_store,
        int minimum_number_detections = 5,
        float iou_threshold = 0.3f,
        int max_frames_without_detection = 5,
        float max_path_length_threshold = 100.0f,
        // Detections below this keep a track alive but do not count
        // towards minimum_number_detections (0: all count).
        float confirm_confidence = 0.0f
    );
    ~SingleClassSequenceDetector();
    
    std::optional<DetectionEvent> detect(std::shared_ptr<FrameEvent> frame_event) override;
    std::map<std::string, std::string> track_status() const override;
    std::vector<Detection> take_candidates() override;

private:
    std::shared_ptr<Detector> base_detector;
    // Base detections since the last take_candidates(); capped, so nothing
    // grows when no one takes them.
    std::vector<Detection> candidates;
    static constexpr size_t kMaxCandidates = 1000;
    int minimum_number_detections;
    std::unique_ptr<ObjectTracker> tracker;

    std::vector<Detection> rewrite_track_detections_to_consensus(
        const std::vector<Detection>& track_detections, 
        const Track& consensus_track,
        Timestamp timestamp
    );
    std::optional<std::map<std::string, std::string>> create_consensus_metadata(const Track& track) const;
};

// Motion activated detector - composition of motion detector and another detector
class MotionActivatedDetector : public Detector {
public:
    MotionActivatedDetector(
        std::shared_ptr<Detector> motion_detector,
        std::shared_ptr<Detector> secondary_detector,
        std::shared_ptr<ImageStore> image_store,
        int slack_frames = 5,
        int max_frame_history = 10
    );
    ~MotionActivatedDetector();
    
    std::optional<DetectionEvent> detect(std::shared_ptr<FrameEvent> frame_event) override;
    // Also publish an EventType::MOTION event for every frame with motion,
    // so a recorder can keep videos of motion the bird detector found nothing
    // in, and an EventType::TRACK_STATUS event with the secondary detector's
    // track_status() whenever it has tracks (review mode). Off by default.
    void set_report_motion(bool report) { report_motion = report; }

private:
    bool report_motion = false;
    std::shared_ptr<Detector> motion_detector;
    std::shared_ptr<Detector> secondary_detector;
    
    // Frame management for motion-triggered detection
    std::deque<std::shared_ptr<FrameEvent>> frame_history;
    int slack_frames_remaining;
    int slack_frames;
    int max_frame_history;
    bool motion_detected_recently;
    
    // Helper methods
    void update_frame_history(std::shared_ptr<FrameEvent> frame_event);
    // Publish the secondary detector's candidates (review mode).
    void report_candidates(Timestamp timestamp);
    std::vector<Detection> process_accumulated_frames(
        const std::map<std::string, std::string>& activation_meta);
    void reset_motion_state();
};