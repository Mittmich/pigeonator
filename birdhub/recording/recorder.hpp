#include "events.hpp"
#include <opencv2/opencv.hpp>
#include <thread>
#include <set>
#include <queue>
#include <deque>
#include <map>
#include <mutex>
#include <filesystem>
#include "mm.hpp"
#include <chrono>
#include <fstream>
#include <vector>
#include <string>
#include <atomic>

#ifndef BIRDHUB_RECORDING_HPP
#define BIRDHUB_RECORDING_HPP

class Recorder : public Subscriber {
public:
    Recorder(
        std::set<EventType> listening_events,
        std::shared_ptr<ImageStore> image_store,
    const std::string& output_directory = ".",
    cv::Size frame_size = cv::Size(),
    int fps = 10
    );
    ~Recorder();
    std::set<EventType> listening_to() override;
    void start() override;
    void stop() override;
    void set_event_queue(std::shared_ptr<EventQueue> event_queue) override;
    void notify(std::shared_ptr<Event> event) override;
protected:
    std::set<EventType> listening_events;
    // Size of the written video. An empty size means "use the size of the
    // first frame"; VideoWriter silently drops frames of any other size.
    cv::Size frame_size;
    int fps = 10;
    // Returns the frame in frame_size (fixing frame_size on first use).
    cv::Mat fit_to_frame_size(const cv::Mat& frame);
    // Unique (millisecond) suffix for output file names.
    static std::string file_stamp();
    std::string output_directory;
    std::shared_ptr<ImageStore> image_store;
    std::shared_ptr<EventQueue> event_queue;
    std::thread recording_thread;
    std::atomic<bool> running{false};
    bool queue_registered = false;
    void _start();
    // define pure virtual functions for handling events
    virtual void handle_new_frame(std::shared_ptr<FrameEvent> frame_event) = 0;
    virtual void handle_detection(std::shared_ptr<DetectionEvent> detection_event) = 0;
    virtual void handle_effector_action(std::shared_ptr<Event> effector_event) = 0;
    virtual void handle_motion(std::shared_ptr<Event> /*motion_event*/) {}
    virtual void handle_track_status(std::shared_ptr<Event> /*status_event*/) {}
    virtual void handle_candidates(std::shared_ptr<DetectionEvent> /*candidate_event*/) {}
    void poll_read_queue();
    // video writer for recording
    cv::VideoWriter video_writer;
    EventQueue event_read_queue;
};

// Add continuous recorder class that records video continuously, ignores all events except new_frame and adds it to the video
class ContinuousRecorder : public Recorder {
public:
    ContinuousRecorder(
        std::set<EventType> listening_events,
        std::shared_ptr<ImageStore> image_store,
    const std::string& output_directory = ".",
    cv::Size frame_size = cv::Size(),
    int fps = 10
    );
    ~ContinuousRecorder();
    void start() override;
protected:
    void handle_new_frame(std::shared_ptr<FrameEvent> frame_event);
    void handle_detection(std::shared_ptr<DetectionEvent> detection_event);
    void handle_effector_action(std::shared_ptr<Event> effector_event);
};

// Review mode: videos are also kept for motion the bird detector found no
// bird in, so they can be labelled on the birdhub server and true/false
// positives and negatives counted. Each video's RecordingStoppedEvent then
// carries a JSON summary of what the system decided in meta "review_meta".
struct ReviewOptions {
    // Motion-only recordings stop after this many frames (wind or shadows can
    // keep motion going for hours)...
    int max_motion_frames = 600;
    // ...and motion is then ignored for this many frames. Detections still
    // start recordings as usual.
    int cooldown_frames = 300;
    // Classes the system acts on: a video is a predicted positive when a
    // consensus track of one of them is in it (as for the effector).
    std::vector<std::string> target_classes;
    // Copied into every summary (model, version, device, ...).
    std::map<std::string, std::string> context;
};

class EventRecorder : public Recorder {
public:
    EventRecorder(
        std::set<EventType> listening_events,
        std::shared_ptr<ImageStore> image_store,
        const std::string& output_directory = ".",
        int slack = 100,
        int fps = 30,
    int look_back_frames = 3,
    cv::Size frame_size = cv::Size()
    );
    ~EventRecorder();
    void stop() override;
    void start() override;
    // Turn on review mode (see ReviewOptions). Call before the recorder is
    // added to the event manager: it adds MOTION to the events listened to.
    void enable_review(ReviewOptions options);
    // The summary of the recording in progress, as sent in "review_meta".
    std::string review_summary() const;
protected:
    void handle_motion(std::shared_ptr<Event> motion_event) override;
    void handle_track_status(std::shared_ptr<Event> status_event) override;
    void handle_candidates(std::shared_ptr<DetectionEvent> candidate_event) override;
    // A detection drawn into the video, consensus or candidate.
    struct DrawnBox {
        cv::Rect box;
        std::string label;
        float confidence = 0.0f;
    };
    // Candidates of the recording in progress, by frame timestamp. Drawn
    // thinner than consensus detections, and not where one covers them.
    std::multimap<Timestamp, DrawnBox> candidates;
    static constexpr size_t kMaxCandidates = 20000;
    void _start_recording(const std::string& trigger);
    void _note_detections(const DetectionEvent& detection_event);
    struct TrackSummary {
        std::string label;
        int detections = 0;
        float confidence = 0.0f;
    };
    bool review = false;
    ReviewOptions review_options;
    std::string trigger;             // what started the recording: motion or detection
    bool has_detection = false;      // a detection arrived during the recording
    bool truncated = false;          // a motion-only recording hit max_motion_frames
    int frames_recorded = 0;
    int effector_actions = 0;
    int cooldown_remaining = 0;
    std::map<std::string, TrackSummary> tracks;  // by track uuid (or label)
    // Longest track per class during the recording, consensus or not.
    std::map<std::string, int> longest_tracks;
    void handle_new_frame(std::shared_ptr<FrameEvent> frame_event) override;
    void handle_detection(std::shared_ptr<DetectionEvent> detection_event) override;
    void handle_effector_action(std::shared_ptr<Event> effector_event) override;
    void _update_buffers(std::shared_ptr<FrameEvent> frame_event);
    void _write_frame_to_filebuffer(std::shared_ptr<FrameEvent> frame_event);
    void _write_detections_to_filebuffer(std::shared_ptr<DetectionEvent> detection_event);
    void _write_effectorevent_to_filebuffer(std::shared_ptr<Event> effector_event);
    void _create_filebuffers();
    void _create_outputs_from_filebuffers();
    void _clear_buffers();
    // Additional parameters for event recording
    void _finish_recording();
    void _remove_filebuffers();
    int slack; // Number of frames wait until stop recording
    int look_back_frames; // number of frames to look back for event recording
    int _stop_recording_in = 0;
    bool recording = false; // Flag to indicate if recording is in progress
    // Video writer for recording
    cv::VideoWriter videobuffer_writer;
    std::filesystem::path video_buffer_full_path;
    std::filesystem::path video_timestamp_buffer_full_path;
    std::filesystem::path detection_buffer_full_path;
    std::filesystem::path effector_event_full_path;
    std::ofstream detection_buffer_file;
    std::ofstream video_timestamp_buffer_file;
    std::ofstream effector_buffer_file;
    // Buffer for video frames
    std::deque<std::shared_ptr<FrameEvent>> video_buffer;
    // recording start/end times
    std::chrono::time_point<std::chrono::steady_clock> recording_start_time;
    Timestamp recording_start_system; // system-clock timestamp when recording began
    std::filesystem::path detection_output_path; // path of the annotated output video
};


#endif