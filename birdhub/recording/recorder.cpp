#include "recorder.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include "logger.hpp"
#include <string>
#include <optional>
#include <iostream>
#include <ctime>
#include <fstream>
#include <sstream>
#include <vector>
#include <map>


// Opens writer for a finished video: H.264, which browsers play, where the
// OpenCV build can encode it (FFmpeg with libx264, or AVFoundation on macOS),
// otherwise MPEG-4 Part 2.
static bool open_output_writer(cv::VideoWriter& writer, const std::string& path, int fps, cv::Size size) {
    if (writer.open(path, cv::VideoWriter::fourcc('a', 'v', 'c', '1'), fps, size, true)) {
        return true;
    }
    log_event("WARNING", "h264_unavailable", "writing MPEG-4 Part 2, which browsers do not play: " + path);
    return writer.open(path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, size, true);
}

Recorder::Recorder(
    std::set<EventType> listening_events,
    std::shared_ptr<ImageStore> image_store,
    const std::string& output_directory,
    cv::Size frame_size,
    int fps
) : listening_events(listening_events), frame_size(frame_size), fps(fps),
    output_directory(output_directory), image_store(image_store) {
    // Create output directory if it doesn't exist
    std::filesystem::create_directories(output_directory);
};

cv::Mat Recorder::fit_to_frame_size(const cv::Mat& frame) {
    if (this->frame_size.empty()) {
        this->frame_size = frame.size();
    }
    if (frame.size() == this->frame_size) {
        return frame;
    }
    cv::Mat resized;
    cv::resize(frame, resized, this->frame_size);
    return resized;
}

std::string Recorder::file_stamp() {
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    return std::to_string(ms);
}

Recorder::~Recorder() {
    if (running) {
        stop();
    }
    if (recording_thread.joinable()) {
        recording_thread.join();
    }
}

std::set<EventType> Recorder::listening_to() {
    return listening_events;
}

void Recorder::set_event_queue(std::shared_ptr<EventQueue> event_queue) {
    this->event_queue = event_queue;
    this->queue_registered = true;
}

void Recorder::notify(std::shared_ptr<Event> event) {
    // check if event is in listening events
    if (listening_events.find(event->type) == listening_events.end()) {
        return;
    }
    this->event_read_queue.push(event);
}

void Recorder::start() {
    // check if event queue is registered
    if (!this->queue_registered) {
        throw std::runtime_error("Event queue not registered.");
    }
    // set running flag that is used to stop the thread
    this->running = true;
    // start thread
    this->recording_thread = std::thread(&Recorder::_start, this);
}

void Recorder::stop() {
    // set running flag to false to stop the thread
    this->running = false;
    // join the thread
    if (this->recording_thread.joinable()){
        this->recording_thread.join();
    }
    // release video writer
    if (video_writer.isOpened()) {
        video_writer.release();
    }
}

void Recorder::_start() {
    while (this->running) {
        poll_read_queue();
    }
}

void Recorder::poll_read_queue() {
    // Block briefly for the next event so the thread does not spin.
    std::optional<std::shared_ptr<Event>> event_opt =
        this->event_read_queue.wait_pop_for(std::chrono::milliseconds(50));

    // If no event was available, return early
    if (!event_opt.has_value()) {
        return;
    }
    
    std::shared_ptr<Event> event = event_opt.value();
    
    // Process event outside the lock with proper casting
    switch (event->type) {
        case EventType::NEW_FRAME: {
            std::shared_ptr<FrameEvent> frame_event = std::static_pointer_cast<FrameEvent>(event);
            handle_new_frame(frame_event);
            break;
        }
        case EventType::DETECTION: {
            std::shared_ptr<DetectionEvent> detection_event = std::static_pointer_cast<DetectionEvent>(event);
            handle_detection(detection_event);
            break;
        }
        case EventType::EFFECTOR_ACTION: {
            handle_effector_action(event);
            break;
        }
        case EventType::MOTION: {
            handle_motion(event);
            break;
        }
        case EventType::TRACK_STATUS: {
            handle_track_status(event);
            break;
        }
        case EventType::CANDIDATE_DETECTION: {
            handle_candidates(std::static_pointer_cast<DetectionEvent>(event));
            break;
        }
        default:
            // Unknown event type, do nothing
            break;
    }
}

// ContinuousRecorder class implementation
ContinuousRecorder::ContinuousRecorder(
    std::set<EventType> listening_events,
    std::shared_ptr<ImageStore> image_store,
    const std::string& output_directory,
    cv::Size frame_size,
    int fps
) : Recorder(listening_events, image_store, output_directory, frame_size, fps) {
}

void ContinuousRecorder::start() {
    Recorder::start();
}
ContinuousRecorder::~ContinuousRecorder() {
    if (running) {
        stop();
    }
}

void ContinuousRecorder::handle_new_frame(std::shared_ptr<FrameEvent> frame_event) {
    std::optional<cv::Mat> frame = image_store->get(frame_event->get_timestamp());
    if (!frame.has_value()) {
        return; // No image available for this timestamp
    }
    cv::Mat out = fit_to_frame_size(frame.value());
    // Open the writer on the first frame, once the frame size is known.
    if (!video_writer.isOpened()) {
        std::string filename = "recording_" + file_stamp() + ".mp4";
        std::filesystem::path full_path = std::filesystem::path(output_directory) / filename;
        if (!open_output_writer(video_writer, full_path.string(), this->fps, this->frame_size)) {
            throw std::runtime_error("Could not open video writer.");
        }
    }
    video_writer.write(out);
}
void ContinuousRecorder::handle_detection(std::shared_ptr<DetectionEvent> detection_event) {
    // For continuous recording, we ignore detection events
}
void ContinuousRecorder::handle_effector_action(std::shared_ptr<Event> effector_event) {
    // For continuous recording, we ignore effector action events
};

// EventRecorder class implementation

EventRecorder::EventRecorder(
    std::set<EventType> listening_events,
    std::shared_ptr<ImageStore> image_store,
    const std::string& output_directory,
    int slack,
    int fps,
    int look_back_frames,
    cv::Size frame_size
) : Recorder(listening_events, image_store, output_directory, frame_size, fps), slack(slack), look_back_frames(look_back_frames) {

}


// Override start to not open a video file

void EventRecorder::start() {
    // check if event queue is registered
    if (!this->queue_registered) {
        throw std::runtime_error("Event queue not registered.");
    }
    // set running flag that is used to stop the thread
    this->running = true;
    // start thread
    this->recording_thread = std::thread(&EventRecorder::_start, this);
}

EventRecorder::~EventRecorder() {
    if (running) {
        stop();
    }
};

void EventRecorder::_update_buffers(std::shared_ptr<FrameEvent> frame_event) {
    // Add the frame event to the video buffer
    video_buffer.push_back(frame_event);
    // Add the frame event to the detection buffer if it is a detection event
    if (video_buffer.size() > look_back_frames) {
        video_buffer.pop_front();
    }
}

void EventRecorder::_clear_buffers() {
    // Clear all buffers
    video_buffer.clear();
}



void EventRecorder::_write_frame_to_filebuffer(std::shared_ptr<FrameEvent> frame_event) {
    // The frame may have been evicted from the image store already; skip it
    // (and its timestamp, so frames and timestamps stay aligned).
    std::optional<cv::Mat> frame = image_store->get(frame_event->get_timestamp());
    if (!frame.has_value()) {
        return;
    }
    if (videobuffer_writer.isOpened()) {
        videobuffer_writer.write(fit_to_frame_size(frame.value()));
        frames_recorded++;
    }
    // update video timestamp buffer
    if (video_timestamp_buffer_file.is_open()) {
        video_timestamp_buffer_file << frame_event->get_timestamp().time_since_epoch().count() << std::endl;
    }
}

void EventRecorder::_write_detections_to_filebuffer(std::shared_ptr<DetectionEvent> detection_event) {
    // Write detections to the detection buffer file
    // get detections from detection_event
    if (detection_buffer_file.is_open()) {
        for (const auto& detection : detection_event->get_detections()) {
            // Iterate over all labels and bounding boxes and write them to the file with the same timestamp
            auto labels = detection.get_labels();
            auto boxes = detection.get_bounding_boxes();
            auto track_uuids = detection.get_track_uuids();
            if (boxes.has_value() && labels.has_value()) {
                auto boxes_vec = boxes.value();
                auto labels_vec = labels.value();
                std::vector<std::string> uuid_vec;
                if (track_uuids.has_value()) {
                    uuid_vec = track_uuids.value();
                }
                for (size_t i = 0; i < boxes_vec.size() && i < labels_vec.size(); ++i) {
                    const auto& box = boxes_vec[i];
                    const auto& label = labels_vec[i];
                    detection_buffer_file << detection.get_frame_event()->get_timestamp().time_since_epoch().count() << ","
                                          << box.x << "," << box.y << "," << box.width << "," << box.height << ","
                                          << label;
                    if (!uuid_vec.empty() && i < uuid_vec.size()) {
                        detection_buffer_file << "," << uuid_vec[i];
                    }
                    detection_buffer_file << std::endl;
                }
            }
        }
    }
}

void EventRecorder::_write_effectorevent_to_filebuffer(std::shared_ptr<Event> effector_event) {
    // Write effector action to the effector buffer file
    if (effector_buffer_file.is_open()) {
        // get effector type
        try {
            // copy value out of potentially temporary metadata map      avoid dangling reference
            std::string effector_type = effector_event->get_meta_data().at("type");
            effector_buffer_file << effector_event->get_timestamp().time_since_epoch().count() << ","
                                 << effector_type << std::endl;
        } catch (const std::out_of_range& e) {
            std::cerr << "Effector type not found: " << e.what() << std::endl;
        }
    }
}

namespace {
struct BufferedDetection {
    cv::Rect box;
    std::string label;
    std::string track_uuid; // empty if the detector does not track
};

Timestamp timestamp_from_ms(long long ms) {
    return Timestamp(std::chrono::milliseconds(ms));
}

// Detection buffer lines: timestamp_ms,x,y,w,h,label[,track_uuid]
std::multimap<Timestamp, BufferedDetection> read_detection_buffer(const std::filesystem::path& path) {
    std::multimap<Timestamp, BufferedDetection> detections;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string token;
        std::vector<std::string> tokens;
        while (std::getline(iss, token, ',')) {
            tokens.push_back(token);
        }
        if (tokens.size() != 6 && tokens.size() != 7) {
            log_event("WARNING", "invalid_detection_line", line);
            continue;
        }
        BufferedDetection detection{
            cv::Rect(std::stoi(tokens[1]), std::stoi(tokens[2]), std::stoi(tokens[3]), std::stoi(tokens[4])),
            tokens[5],
            tokens.size() == 7 ? tokens[6] : std::string()};
        detections.emplace(timestamp_from_ms(std::stoll(tokens[0])), detection);
    }
    return detections;
}

// Effector buffer lines: timestamp_ms,type
std::vector<std::pair<Timestamp, std::string>> read_effector_buffer(const std::filesystem::path& path) {
    std::vector<std::pair<Timestamp, std::string>> activations;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string tok_ts, tok_type;
        if (std::getline(iss, tok_ts, ',') && std::getline(iss, tok_type)) {
            activations.emplace_back(timestamp_from_ms(std::stoll(tok_ts)), tok_type);
        }
    }
    return activations;
}

// Stable colour per track so one bird keeps its colour through the video.
cv::Scalar color_for_uuid(const std::string& uuid) {
    if (uuid.empty()) {
        return cv::Scalar(0, 255, 0); // default green
    }
    size_t h = std::hash<std::string>{}(uuid);
    int hue = static_cast<int>(h % 180);
    int sat = 200 + static_cast<int>(h % 55);
    int val = 200 + static_cast<int>((h / 180) % 55);
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, sat, val));
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    cv::Vec3b pixel = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(pixel[0], pixel[1], pixel[2]);
}

void draw_activation(cv::Mat& frame, const std::string& text) {
    const int font = cv::FONT_HERSHEY_DUPLEX;
    const int thickness = 2;
    int baseline = 0;
    // as large as fits in 90% of the frame width, at most 7x
    const cv::Size unit_size = cv::getTextSize(text, font, 1.0, thickness, &baseline);
    const double scale = std::min(7.0, 0.9 * frame.cols / std::max(1, unit_size.width));
    cv::Size text_size = cv::getTextSize(text, font, scale, thickness, &baseline);
    cv::Point origin((frame.cols - text_size.width) / 2, (frame.rows + text_size.height) / 2);
    cv::putText(frame, text, origin, font, scale, cv::Scalar(0, 0, 255), thickness);
}
}

void EventRecorder::_create_outputs_from_filebuffers() {
    // Close all file buffers
    if (videobuffer_writer.isOpened()) {
        videobuffer_writer.release();
    }
    for (std::ofstream* file : {&video_timestamp_buffer_file, &detection_buffer_file, &effector_buffer_file}) {
        if (file->is_open()) {
            file->close();
        }
    }
    // Frames and timestamps are written together, so an empty timestamp
    // buffer means no frame was recorded (the .avi still has a header).
    if (!std::filesystem::exists(video_buffer_full_path) ||
        !std::filesystem::exists(video_timestamp_buffer_full_path) ||
        std::filesystem::file_size(video_timestamp_buffer_full_path) == 0) {
        log_event("WARNING", "recording_empty", "no frames recorded; skipping output");
        _remove_filebuffers();
        return;
    }
    cv::VideoCapture video_reader(video_buffer_full_path.string());
    if (!video_reader.isOpened()) {
        log_event("WARNING", "recording_unreadable", video_buffer_full_path.string());
        return;
    }
    std::ifstream timestamps_in(video_timestamp_buffer_full_path);
    if (!timestamps_in.is_open()) {
        log_event("WARNING", "recording_no_timestamps", video_timestamp_buffer_full_path.string());
        return;
    }
    const auto detections = read_detection_buffer(detection_buffer_full_path);
    const auto activations = read_effector_buffer(effector_event_full_path);

    cv::VideoWriter detection_writer;
    detection_output_path = std::filesystem::path(output_directory) / ("detections_" + file_stamp() + ".mp4");
    if (!open_output_writer(detection_writer, detection_output_path.string(), this->fps, this->frame_size)) {
        throw std::runtime_error("Could not open detection video writer.");
    }

    // Stream frame by frame: memory use does not grow with recording length.
    cv::Mat frame;
    std::string timestamp_line;
    size_t frames_written = 0;
    while (video_reader.read(frame) && std::getline(timestamps_in, timestamp_line)) {
        const Timestamp frame_timestamp = timestamp_from_ms(std::stoll(timestamp_line));
        auto [first, last] = detections.equal_range(frame_timestamp);
        for (auto it = first; it != last; ++it) {
            const BufferedDetection& detection = it->second;
            const cv::Scalar color = color_for_uuid(detection.track_uuid);
            std::string label = detection.label;
            if (!detection.track_uuid.empty()) {
                label += " [" + detection.track_uuid.substr(0, 8) + "]";
            }
            cv::rectangle(frame, detection.box, color, 2);
            cv::putText(frame, label, cv::Point(detection.box.x, std::max(0, detection.box.y - 5)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
        }
        // What the detector saw without (yet) reaching consensus: thin white
        // boxes with class and confidence, skipped under a consensus box.
        auto [cfirst, clast] = candidates.equal_range(frame_timestamp);
        for (auto it = cfirst; it != clast; ++it) {
            const DrawnBox& candidate = it->second;
            bool covered = false;
            for (auto d = first; d != last; ++d) {
                const cv::Rect overlap = d->second.box & candidate.box;
                if (overlap.area() > 0.5 * std::min(d->second.box.area(), candidate.box.area())) {
                    covered = true;
                    break;
                }
            }
            if (covered) {
                continue;
            }
            const std::string text = candidate.label + " " +
                std::to_string(static_cast<int>(std::lround(candidate.confidence * 100))) + "%";
            cv::rectangle(frame, candidate.box, cv::Scalar(255, 255, 255), 1);
            cv::putText(frame, text, cv::Point(candidate.box.x, std::max(10, candidate.box.y - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
        }
        // Show an effector activation for 2 seconds after it fired.
        for (const auto& [activation_time, type] : activations) {
            auto since = frame_timestamp - activation_time;
            if (since >= std::chrono::milliseconds(0) && since < std::chrono::milliseconds(2000)) {
                draw_activation(frame, type);
                break; // only one overlay at a time
            }
        }
        detection_writer.write(frame);
        frames_written++;
    }
    video_reader.release();
    detection_writer.release();
    log_event("INFO", "recording_written",
              detection_output_path.string() + " frames=" + std::to_string(frames_written));
    // The annotated video is the result; the intermediate buffers are not needed.
    _remove_filebuffers();

    // Emit RECORDING_STOPPED event so subscribers (e.g. EventDispatcher) can upload the file
    if (event_queue && std::filesystem::exists(detection_output_path)) {
        std::map<std::string, std::string> meta;
        if (review) {
            meta["review_meta"] = review_summary();
        }
        event_queue->push(std::make_shared<RecordingStoppedEvent>(
            recording_start_system,
            now(),
            detection_output_path.string(),
            meta
        ));
    }
}

void EventRecorder::_remove_filebuffers() {
    std::error_code ec;
    for (const auto& path : {video_buffer_full_path, video_timestamp_buffer_full_path,
                             detection_buffer_full_path, effector_event_full_path}) {
        if (!path.empty()) {
            std::filesystem::remove(path, ec);
        }
    }
}

void EventRecorder::_create_filebuffers() {
    const std::string stamp = file_stamp();
    // Fix the video size from the frames we are about to write.
    if (this->frame_size.empty()) {
        for (const auto& frame_event : video_buffer) {
            if (auto frame = image_store->get(frame_event->get_timestamp())) {
                this->frame_size = frame->size();
                break;
            }
        }
    }
    if (this->frame_size.empty()) {
        // no frame seen yet; fall back to the old default
        this->frame_size = cv::Size(1280, 720);
    }
    // create image buffer -> this will be a mp4 video
    // Intermediate buffer: near-lossless MJPEG (OpenCV's built-in encoder,
    // cheap on a Pi), so the final mp4 is the only lossy encode.
    std::string video_buffer_filename = "recording_" + stamp + ".avi";
    video_buffer_full_path = std::filesystem::path(output_directory) / video_buffer_filename;
    videobuffer_writer.open(video_buffer_full_path.string(), cv::CAP_OPENCV_MJPEG,
                            cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), this->fps, this->frame_size,
                            {cv::VIDEOWRITER_PROP_QUALITY, 95});
    if (!videobuffer_writer.isOpened()) {
        throw std::runtime_error("Could not open video writer.");
    }
    // create video timestamp buffer as a text file that stores alle timestamps of each frame in the video buffer
    std::string timestamp_filename = "videobuffer_timestamps_" + stamp + ".txt";
    video_timestamp_buffer_full_path = std::filesystem::path(output_directory) / timestamp_filename;
    video_timestamp_buffer_file.open(video_timestamp_buffer_full_path.string(), std::ios::out);
    if (!video_timestamp_buffer_file.is_open()) {
        throw std::runtime_error("Could not open video timestamp buffer file.");
    }
    // create detection buffer
    std::string detection_buffer_filename = "detection_buffer_" + stamp + ".txt";
    detection_buffer_full_path = std::filesystem::path(output_directory) / detection_buffer_filename;
    detection_buffer_file.open(detection_buffer_full_path.string(), std::ios::out);
    if (!detection_buffer_file.is_open()) {
        throw std::runtime_error("Could not open detection buffer file.");
    }
    // create effectorevent text file
    std::string effector_event_filename = "effectorevent_buffer_" + stamp + ".txt";
    effector_event_full_path = std::filesystem::path(output_directory) / effector_event_filename;
    effector_buffer_file.open(effector_event_full_path.string(), std::ios::out);
    if (!effector_buffer_file.is_open()) {
        throw std::runtime_error("Could not open effector buffer file.");
    }
}

void EventRecorder::handle_new_frame(std::shared_ptr<FrameEvent> frame_event) {
    if (!image_store->get(frame_event->get_timestamp()).has_value()) {
        log_event("WARNING", "missing_frame", "frame not in image store");
        return; // No image available for this timestamp
    }
    this->_update_buffers(frame_event);
    if (!this->recording && this->cooldown_remaining > 0) {
        this->cooldown_remaining--;
    }
    if (this->_stop_recording_in > 0) {
        this->_write_frame_to_filebuffer(frame_event);
        this->_stop_recording_in--;
        if (review && recording && !has_detection &&
            frames_recorded >= review_options.max_motion_frames) {
            log_event("INFO", "motion_recording_capped",
                      "frames=" + std::to_string(frames_recorded));
            truncated = true;
            cooldown_remaining = review_options.cooldown_frames;
            this->_stop_recording_in = 0;
        }
        // If countdown just reached zero, finalize outputs immediately
        if (this->_stop_recording_in <= 0 && this->videobuffer_writer.isOpened()) {
            this->_finish_recording();
        }
    } else if (this->videobuffer_writer.isOpened()) {
        this->_finish_recording();
    }
};

void EventRecorder::enable_review(ReviewOptions options) {
    review = true;
    review_options = std::move(options);
    listening_events.insert(EventType::MOTION);
    listening_events.insert(EventType::TRACK_STATUS);
    listening_events.insert(EventType::CANDIDATE_DETECTION);
}

void EventRecorder::handle_candidates(std::shared_ptr<DetectionEvent> candidate_event) {
    if (!review || !recording) {
        return;
    }
    for (const auto& detection : candidate_event->get_detections()) {
        const auto labels = detection.get_labels().value_or(std::vector<std::string>{});
        const auto boxes = detection.get_bounding_boxes().value_or(std::vector<cv::Rect>{});
        const auto confidences = detection.get_confidences().value_or(std::vector<float>{});
        const Timestamp frame_time = detection.get_frame_event()
            ? detection.get_frame_event()->get_timestamp()
            : detection.get_timestamp();
        for (size_t i = 0; i < boxes.size() && i < labels.size(); ++i) {
            if (candidates.size() >= kMaxCandidates) {
                return;
            }
            candidates.emplace(frame_time, DrawnBox{boxes[i], labels[i],
                                                    i < confidences.size() ? confidences[i] : 0.0f});
        }
    }
}

void EventRecorder::handle_track_status(std::shared_ptr<Event> status_event) {
    if (!review || !recording) {
        return;
    }
    const std::string prefix = "longest_track:";
    for (const auto& [key, value] : status_event->get_meta_data()) {
        if (key.rfind(prefix, 0) != 0) {
            continue;
        }
        try {
            int& longest = longest_tracks[key.substr(prefix.size())];
            longest = std::max(longest, std::stoi(value));
        } catch (const std::exception&) {}
    }
}

void EventRecorder::handle_motion(std::shared_ptr<Event> /*motion_event*/) {
    if (!review) {
        return;
    }
    if (recording) {
        // Motion keeps a motion-only recording going (up to its cap); a
        // recording with a detection ends as it always did.
        if (!has_detection && !truncated) {
            _stop_recording_in = slack;
        }
        return;
    }
    if (cooldown_remaining > 0) {
        return;
    }
    _start_recording("motion");
}

void EventRecorder::_note_detections(const DetectionEvent& detection_event) {
    has_detection = true;
    for (const auto& detection : detection_event.get_detections()) {
        const auto labels = detection.get_labels().value_or(std::vector<std::string>{});
        const auto confidences = detection.get_confidences().value_or(std::vector<float>{});
        const auto uuids = detection.get_track_uuids().value_or(std::vector<std::string>{});
        const auto meta = detection.get_meta_data().value_or(std::map<std::string, std::string>{});
        for (size_t i = 0; i < labels.size(); ++i) {
            TrackSummary seen;
            seen.label = labels[i];
            seen.confidence = i < confidences.size() ? confidences[i] : 0.0f;
            seen.detections = 1;
            // Consensus detections say how long their track is.
            if (auto it = meta.find("total_detections_in_track"); it != meta.end()) {
                try { seen.detections = std::stoi(it->second); } catch (const std::exception&) {}
            }
            if (auto it = meta.find("mean_confidence"); it != meta.end()) {
                try { seen.confidence = std::stof(it->second); } catch (const std::exception&) {}
            }
            const std::string key = i < uuids.size() && !uuids[i].empty() ? uuids[i] : "label:" + labels[i];
            TrackSummary& track = tracks[key];
            if (seen.detections >= track.detections) {
                track = seen;
            }
        }
    }
}

std::string EventRecorder::review_summary() const {
    nlohmann::json summary;
    for (const auto& [key, value] : review_options.context) {
        summary[key] = value;
    }
    summary["target_classes"] = review_options.target_classes;
    summary["trigger"] = trigger;
    summary["frames"] = frames_recorded;
    summary["truncated"] = truncated;
    summary["effector_actions"] = effector_actions;
    nlohmann::json track_list = nlohmann::json::array();
    const TrackSummary* best_target = nullptr;
    const TrackSummary* best_any = nullptr;
    for (const auto& [key, track] : tracks) {
        track_list.push_back({{"class", track.label},
                              {"detections", track.detections},
                              {"confidence", track.confidence}});
        const bool target = std::find(review_options.target_classes.begin(),
                                      review_options.target_classes.end(),
                                      track.label) != review_options.target_classes.end();
        if (target && (!best_target || track.detections > best_target->detections)) {
            best_target = &track;
        }
        if (!best_any || track.detections > best_any->detections) {
            best_any = &track;
        }
    }
    summary["tracks"] = track_list;
    summary["predicted_positive"] = best_target != nullptr;
    const TrackSummary* best = best_target ? best_target : best_any;
    summary["predicted_class"] = best ? nlohmann::json(best->label) : nlohmann::json(nullptr);
    summary["target_track_detections"] = best_target ? best_target->detections : 0;
    // All tracks, also those that never reached consensus: tells "never saw
    // the bird" from "saw it, but it did not stay long enough".
    std::map<std::string, int> longest = longest_tracks;
    for (const auto& [key, track] : tracks) {
        int& length = longest[track.label];
        length = std::max(length, track.detections);
    }
    int longest_target = 0;
    for (const auto& [cls, length] : longest) {
        if (std::find(review_options.target_classes.begin(), review_options.target_classes.end(), cls) !=
            review_options.target_classes.end()) {
            longest_target = std::max(longest_target, length);
        }
    }
    summary["longest_tracks"] = longest;
    summary["longest_target_track"] = longest_target;
    return summary.dump();
}

void EventRecorder::_finish_recording() {
    log_event("INFO", "recording_stopped", "event recording stopped");
    this->_create_outputs_from_filebuffers();
    this->_clear_buffers();
    this->candidates.clear();
    this->recording = false;
}

void EventRecorder::_start_recording(const std::string& started_by) {
    this->_stop_recording_in = this->slack;
    this->recording_start_time = std::chrono::steady_clock::now();
    this->recording_start_system = now();
    this->trigger = started_by;
    this->has_detection = false;
    this->truncated = false;
    this->frames_recorded = 0;
    this->effector_actions = 0;
    this->tracks.clear();
    this->longest_tracks.clear();
    this->candidates.clear();
    this->_create_filebuffers();
    // Write everything in the video buffer to the file
    for (const auto& frame_event : video_buffer) {
        this->_write_frame_to_filebuffer(frame_event);
    }
    video_buffer.clear();
    log_event("INFO", "recording_started", "event recording started by " + started_by);
    this->recording = true;
}

void EventRecorder::handle_detection(std::shared_ptr<DetectionEvent> detection_event) {
    if (!this->recording) {
        this->_start_recording("detection");
    }
    this->_stop_recording_in = this->slack;
    this->_note_detections(*detection_event);
    this->_write_detections_to_filebuffer(detection_event);
}

void EventRecorder::handle_effector_action(std::shared_ptr<Event> effector_event) {
    if (this->recording) {
        this->effector_actions++;
    }
    // Add the effector action event to the buffer for later processing
    this->_write_effectorevent_to_filebuffer(effector_event);
}

// Override stop method to ensure all resources are cleaned up
void EventRecorder::stop() {
    // Join the recording thread first: finalizing while it still writes to
    // the same buffers would race.
    this->running = false;
    if (recording_thread.joinable()) {
        recording_thread.join();
    }
    if (this->recording) {
        this->_finish_recording();
    }
    this->_clear_buffers();
}