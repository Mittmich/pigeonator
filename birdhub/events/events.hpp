/*
    Libarary for orchestrating events
*/

#include <set>
#include <map>
#include <queue>
#include <optional>
#include <chrono>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#ifndef BIRDHUB_EVENTS_EVENTS_HPP
#define BIRDHUB_EVENTS_EVENTS_HPP

#include <condition_variable>
#include <deque>
#include <mutex>

// Thread-safe FIFO used for every queue that is shared between threads
// (stream -> manager, subscribers -> manager, manager -> subscriber workers).
// It keeps the std::queue-style calls (push/empty/size/front/pop) so that
// single-threaded code and tests read naturally; concurrent consumers should
// use try_pop()/wait_pop_for(), which check and remove atomically.
template <typename T>
class ConcurrentQueue {
public:
    void push(T value) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            items_.push_back(std::move(value));
        }
        cv_.notify_one();
    }

    std::optional<T> try_pop() {
        std::lock_guard<std::mutex> lock(mutex_);
        return pop_locked();
    }

    // Blocks until an item is available or the timeout expires.
    template <typename Rep, typename Period>
    std::optional<T> wait_pop_for(std::chrono::duration<Rep, Period> timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait_for(lock, timeout, [this] { return !items_.empty(); });
        return pop_locked();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return items_.empty();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return items_.size();
    }

    // Returns a copy of the oldest item. Precondition: !empty().
    T front() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return items_.front();
    }

    void pop() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!items_.empty()) {
            items_.pop_front();
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        items_.clear();
    }

private:
    std::optional<T> pop_locked() {
        if (items_.empty()) {
            return std::nullopt;
        }
        T value = std::move(items_.front());
        items_.pop_front();
        return value;
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<T> items_;
};

// Define timestamp type with millisecond precision
using Timestamp = std::chrono::time_point<std::chrono::system_clock, std::chrono::milliseconds>;

// Helper function to get current timestamp
inline Timestamp now() {
    return std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now());
}

// create enum for event types

enum class EventType {
    NEW_FRAME,
    DETECTION,
    EFFECTOR_ACTION,
    RECORDING_STOPPED,
    // Motion seen while the bird detector looks for birds (see
    // MotionActivatedDetector::set_report_motion); one per frame with motion.
    MOTION,
    // Lengths of the tracks the bird detector follows, consensus or not
    // ("longest_track:<class>" -> detections), for review summaries.
    TRACK_STATUS,
    // Every detection of the bird detector, also those of tracks that never
    // reach consensus (a DetectionEvent of this type), so review recordings
    // can show what the detector saw. Only sent in review mode.
    CANDIDATE_DETECTION
};

// event class that holds metadata

class Event {
public:
    Event(EventType type,
         Timestamp event_timestamp,
         std::optional<std::map<std::string,
         std::string>> meta_data);
    ~Event();
    EventType type;
    Timestamp get_timestamp();
    std::map<std::string, std::string> get_meta_data();
protected:
    Timestamp event_timestamp;
    std::optional<std::map<std::string, std::string>> meta_data;  
};

// create a subclass of event for frame events

class FrameEvent : public Event {
public:
    FrameEvent(
         Timestamp event_timestamp,
         std::optional<std::map<std::string,
         std::string>> meta_data);
    ~FrameEvent();
};

using EventQueue = ConcurrentQueue<std::shared_ptr<Event>>;
using FrameQueue = ConcurrentQueue<std::shared_ptr<FrameEvent>>;

// create base class for subscribers

class Subscriber {
public:
    virtual ~Subscriber() = default;
    virtual std::set<EventType> listening_to() = 0;
    virtual void start() = 0;
    virtual void stop() = 0;
    virtual void set_event_queue(std::shared_ptr<EventQueue> event_queue) = 0;
    virtual void notify(std::shared_ptr<Event> event) = 0;
};


class Detection {
    public:
    Detection(
         Timestamp timestamp,
         std::shared_ptr<FrameEvent> frame_event,
         std::optional<std::vector<std::string>> labels = std::nullopt,
         std::optional<std::vector<float>> confidences = std::nullopt,
         std::optional<std::vector<cv::Rect>> bounding_boxes = std::nullopt,
         std::optional<std::vector<int>> detection_areas = std::nullopt,
        std::optional<std::map<std::string, std::string>> meta_data = std::nullopt,
        std::optional<std::vector<std::string>> track_uuids = std::nullopt);
    ~Detection();
    Timestamp get_timestamp() const;
    std::shared_ptr<FrameEvent> get_frame_event() const;
    std::optional<std::vector<std::string>> get_labels() const;
    std::optional<std::vector<float>> get_confidences() const;
    std::optional<std::vector<cv::Rect>> get_bounding_boxes() const;
    std::optional<std::vector<int>> get_detection_areas() const;
    std::optional<std::map<std::string, std::string>> get_meta_data() const;
    std::optional<std::vector<std::string>> get_track_uuids() const;
private:
    Timestamp timestamp;
    std::shared_ptr<FrameEvent> frame_event;
    std::optional<std::vector<std::string>> labels;
    std::optional<std::vector<float>> confidences;
    std::optional<std::vector<cv::Rect>> bounding_boxes;
    std::optional<std::vector<int>> detection_areas;
    std::optional<std::map<std::string, std::string>> meta_data;
    std::optional<std::vector<std::string>> track_uuids; // aligned with bounding boxes / labels when present
};

// create a subclass of event for detection events

class DetectionEvent : public Event {
public:
    DetectionEvent(
         Timestamp event_timestamp,
         std::vector<Detection> detections,
         std::optional<std::map<std::string, std::string>> meta_data = std::nullopt);
    ~DetectionEvent();
    std::vector<Detection> get_detections() const;
    Timestamp get_last_frame_timestamp() const;
private:
    std::vector<Detection> detections;
};

class EffectorActionEvent : public Event {
public:
    EffectorActionEvent(
        Timestamp event_timestamp,
        std::string action,
        std::optional<std::map<std::string, std::string>> meta_data = std::nullopt);
    ~EffectorActionEvent();
    std::string get_action() const;
private:
    std::string action;
};

class RecordingStoppedEvent : public Event {
public:
    RecordingStoppedEvent(
        Timestamp recording_start,
        Timestamp recording_end,
        std::string recording_file,
        std::optional<std::map<std::string, std::string>> meta_data = std::nullopt);
    ~RecordingStoppedEvent();
    Timestamp get_recording_start() const;
    Timestamp get_recording_end() const;
    std::string get_recording_file() const;
private:
    Timestamp recording_start;
    Timestamp recording_end;
    std::string recording_file;
};

#endif