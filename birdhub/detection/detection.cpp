#include "detection.hpp"
#include "logger.hpp"
#include "onnx_info.hpp"
#include <opencv2/core/cuda.hpp>
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <map>
#include <algorithm>
#include <cmath>
#include <memory>
#include <deque>
#include <random>
#include <sstream>

Detector::Detector(
    std::set<EventType> listening_events,
    std::shared_ptr<ImageStore> image_store
) : listening_events(listening_events),
    image_store(image_store) {};

Detector::~Detector() {
    if (running) {
        stop();
    }
    if (queue_thread.joinable()) {
        queue_thread.join();
    }
}

std::set<EventType> Detector::listening_to() {
    return listening_events;
}

void Detector::set_event_queue(std::shared_ptr<EventQueue> event_queue) {
    this->event_write_queue = event_queue;
    this->queue_registered = true;
}

void Detector::notify(std::shared_ptr<Event> event) {
    // check if event is of type FrameEvent
    if (event->type != EventType::NEW_FRAME) {
        return;
    }
    // add event to read queue
    this->event_read_queue.push(std::static_pointer_cast<FrameEvent>(event));
}

void Detector::start() {
    // check if event queue is registered
    if (!this->queue_registered) {
        throw std::runtime_error("Event queue not registered.");
    }
    // set running flag that is used to stop the thread
    this->running = true;
    // start thread
    this->queue_thread = std::thread(&Detector::_start, this);
}

void Detector::stop() {
    // set running flag to false to stop the thread
    this->running = false;
    // join the thread
    if (this->queue_thread.joinable()) {
        this->queue_thread.join();
    }
}

void Detector::_start() {
    while (this->running) {
        poll_read_queue();
    }
}

void Detector::poll_read_queue() {
    // Block briefly for the next frame so the thread neither spins nor
    // misses the stop signal for long.
    auto event = this->event_read_queue.wait_pop_for(std::chrono::milliseconds(50));
    if (!event.has_value()) {
        return;
    }
    std::optional<DetectionEvent> detections = detect(event.value());
    if (detections.has_value()) {
        this->event_write_queue->push(std::make_shared<DetectionEvent>(detections.value()));
    }
}

MotionDetector::MotionDetector(
    std::shared_ptr<ImageStore> image_store,
    int threshold=20,
    int blur=21,
    int dilate=5,
    int threshold_area=50,
    int activation_frames=5,
    std::chrono::seconds max_delay=std::chrono::seconds(5)
) : Detector({EventType::NEW_FRAME}, image_store),
    threshold(threshold),
    blur(blur),
    dilate(dilate),
    threshold_area(threshold_area),
    activation_frames(activation_frames),
    max_delay(max_delay),
    previous_image(std::nullopt),
    detections({}),
    motion_frames(0) {};

MotionDetector::~MotionDetector() = default;


cv::Mat MotionDetector::preprocess_image(cv::Mat image) {
    // convert image to grayscale
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    // apply gaussian blur
    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(blur, blur), 0);
    return blurred;
}

std::optional<DetectionEvent> MotionDetector::detect(std::shared_ptr<FrameEvent> frame_event) {
    // check if frame is delayed
    if (frame_event->get_timestamp() < std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now()) - max_delay) {
        return std::nullopt;
    }
    // single lookup: the frame may be evicted between two calls
    std::optional<cv::Mat> stored_image = image_store->get(frame_event->get_timestamp());
    if (!stored_image.has_value()) {
        return std::nullopt;
    }
    cv::Mat current_image = stored_image.value();
    // preprocess image
    cv::Mat processed_image = preprocess_image(current_image);
    // check if previous image is empty
    if (previous_image.has_value() == false) {
        previous_image = processed_image;
        return std::nullopt;
    }
    // calculate difference between current and previous image
    cv::Mat diff;
    cv::absdiff(previous_image.value(), processed_image, diff);
    // threshold the difference image
    cv::Mat thresholded;
    cv::threshold(diff, thresholded, threshold, 255, cv::THRESH_BINARY);
    // dilate the thresholded image
    cv::Mat dilated;
    cv::Mat kernel = cv::Mat::ones(dilate, dilate, CV_8U);
    cv::dilate(thresholded, dilated, kernel);
    // find contours in the dilated image
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(dilated, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    // check if any contours are found
    if (contours.empty()) {
        previous_image = processed_image;
        return std::nullopt;
    }
    // check if any contours are above the threshold area
    std::vector<cv::Rect> bounding_rects;
    for (std::vector<cv::Point> contour : contours) {
        double area = cv::contourArea(contour);
        if (area < threshold_area) {
            continue;
        }
        // get bounding rectangles
        cv::Rect bounding_rect = cv::boundingRect(contour);
        bounding_rects.push_back(bounding_rect);
    }
    // update detections vector if any bounding rectangles are found
    if (!bounding_rects.empty()) {
        //create labels as long as the number of bounding rectangles
        std::vector<std::string> labels(bounding_rects.size(), "motion");
        std::vector<float> confidences(bounding_rects.size(), 1.0);
        // calculate area of bounding rectangles
        std::vector<int> detection_areas;
        for (cv::Rect bounding_rect : bounding_rects) {
            detection_areas.push_back(bounding_rect.area());
        }
        // create metadata
        std::map<std::string, std::string> meta_data;
        meta_data["type"] = std::string("motion");
        Detection detection(
            now(),
            frame_event,
            labels,
            confidences,
            bounding_rects,
            detection_areas,
            meta_data
        );
        detections.push_back(detection);
        // check if motion is detected for activation frames
        if (motion_frames < activation_frames) {
            previous_image = processed_image;
            motion_frames++;
            return std::nullopt;
        }else{
            // added detections to event queue
            DetectionEvent detection_event(
                now(),
                detections
            );
            detections.clear();
            motion_frames = 0;
            previous_image = processed_image;
            return detection_event;
        }
    }else{
        motion_frames = 0;
        detections.clear();
        previous_image = processed_image;
        return std::nullopt;
    }
}

// BirdDetectorYolov5 implementation

BirdDetectorYolov5::BirdDetectorYolov5(
    std::shared_ptr<ImageStore> image_store,
    const std::string& model_path,
    cv::Size image_size,
    float confidence_threshold,
    float iou_threshold,
    std::chrono::seconds max_delay,
    int threshold_area,
    bool prefer_fp16
) : Detector({EventType::NEW_FRAME}, image_store),
    model_path(model_path),
    image_size(image_size),
    prefer_fp16(prefer_fp16),
    confidence_threshold(confidence_threshold),
    iou_threshold(iou_threshold),
    max_delay(max_delay),
    threshold_area(threshold_area),
    model_loaded(false) {
    
    load_model();
}

BirdDetectorYolov5::~BirdDetectorYolov5() = default;

void BirdDetectorYolov5::load_model() {
    try {
        net = cv::dnn::readNetFromONNX(model_path);
        if (net.empty()) {
            throw std::runtime_error("Failed to load ONNX model from: " + model_path);
        }
        
        // A model exported with a fixed input size only works at that size.
        const std::optional<cv::Size> model_size = onnx_input_size(model_path);
        if (model_size) {
            if (!image_size.empty() && image_size != *model_size) {
                std::cerr << "Model " << model_path << " expects " << model_size->width << "x"
                          << model_size->height << " input; ignoring requested " << image_size.width
                          << "x" << image_size.height << std::endl;
            }
            image_size = *model_size;
        } else if (image_size.empty()) {
            image_size = cv::Size(kDefaultInputSize, kDefaultInputSize);
        }

        // Use GPU only if OpenCV was built with CUDA and a device exists
        std::string target_name;
        if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
            net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
            net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
            target_name = "cuda";
        } else {
            net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
#if defined(__aarch64__) || defined(__arm64__)
            // FP16 convolutions need ARMv8.2 (Pi 5; not Pi 4) and an OpenCV
            // built with __arm64__ defined on Linux (conan/profiles/linux-armv8);
            // otherwise OpenCV logs a warning and stays on FP32.
            use_fp16 = prefer_fp16;
#endif
            net.setPreferableTarget(use_fp16 ? cv::dnn::DNN_TARGET_CPU_FP16 : cv::dnn::DNN_TARGET_CPU);
            target_name = use_fp16 ? "cpu_fp16" : "cpu";
        }

        model_loaded = true;
        std::cout << "YOLOv5 model loaded successfully from: " << model_path << std::endl;
        log_event("INFO", "detector_configured",
                  model_path + " input=" + std::to_string(image_size.width) + "x" +
                  std::to_string(image_size.height) + " target=" + target_name);
        
        // Try to load class names from model metadata
        load_class_names_from_model();
        
    } catch (const cv::Exception& e) {
        std::cerr << "Error loading YOLOv5 model: " << e.what() << std::endl;
        model_loaded = false;
    }
}

std::vector<std::string> BirdDetectorYolov5::get_default_class_names() {
    // Default class names for bird detection
    return {
        "bird", "pigeon", "crow", "sparrow", "robin", "eagle", "hawk", "seagull",
        "duck", "goose", "swan", "heron", "owl", "woodpecker", "cardinal", "bluejay"
    };
}

void BirdDetectorYolov5::load_class_names_from_model() {
    // First, set default class names as fallback
    class_names = get_default_class_names();
    
    try {
        // Try to load class names from a text file alongside the model
        std::string txt_path = model_path;
        
        // Replace .onnx extension with _classes.txt
        size_t dot_pos = txt_path.find_last_of('.');
        if (dot_pos != std::string::npos) {
            txt_path = txt_path.substr(0, dot_pos) + "_classes.txt";
        } else {
            txt_path += "_classes.txt";
        }
        
        std::ifstream txt_file(txt_path);
        if (!txt_file.is_open()) {
            std::cout << "No class names file found at: " << txt_path << std::endl;
            std::cout << "Using default class names." << std::endl;
            return;
        }
        
        // Read class names line by line
        std::vector<std::string> extracted_names;
        std::string line;
        
        while (std::getline(txt_file, line)) {
            // Remove trailing whitespace and carriage returns
            line.erase(line.find_last_not_of(" \t\n\r") + 1);
            
            if (!line.empty()) {
                extracted_names.push_back(line);
            }
        }
        
        txt_file.close();
        
        if (!extracted_names.empty()) {
            class_names = extracted_names;
            for (size_t i = 0; i < class_names.size(); ++i) {
                std::cout << "  " << i << ": " << class_names[i] << std::endl;
            }
            std::cout.flush(); // Ensure output is visible
        } else {
            std::cout << "Class names file is empty, using default class names." << std::endl;
            std::cout.flush();
        }
        
    } catch (const std::exception& e) {
        std::cout << "Error loading class names from text file: " << e.what() << std::endl;
        std::cout << "Using default class names." << std::endl;
    }
}

cv::Mat BirdDetectorYolov5::preprocess_image(const cv::Mat& image) {
    // Same as the Python version: stretch-resize to the model size, scale
    // to [0, 1] and convert BGR -> RGB exactly once (swapRB = true).
    cv::Mat blob;
    cv::dnn::blobFromImage(image, blob, 1.0/255.0, image_size, cv::Scalar(0,0,0), true, false, CV_32F);
    return blob;
}

std::vector<cv::Rect> BirdDetectorYolov5::extract_boxes(const std::vector<cv::Mat>& outputs, 
                                                        const cv::Size& original_size,
                                                        std::vector<float>& confidences, 
                                                        std::vector<int>& class_ids) {
    std::vector<cv::Rect> boxes;
    confidences.clear();
    class_ids.clear();
    
    for (size_t out_idx = 0; out_idx < outputs.size(); ++out_idx) {
        const auto& output = outputs[out_idx];
        
        const float* data = (float*)output.data;
        
        // Handle 3D tensor: [batch_size, num_detections, features]
        int batch_size = 1;
        int num_detections = output.size[1];
        int num_features = output.size[2]; 
        
        for (int i = 0; i < num_detections; ++i) {
            // Data layout: [x_center, y_center, width, height, objectness, class0, class1, class2, class3]
            int base_idx = i * num_features;
            
            float center_x = data[base_idx + 0];
            float center_y = data[base_idx + 1]; 
            float width = data[base_idx + 2];
            float height = data[base_idx + 3];
            float objectness = data[base_idx + 4];
            
            if (objectness >= confidence_threshold) {
                // Find the class with maximum confidence
                float max_class_score = 0.0f;
                int best_class_id = 0;
                for (int c = 0; c < num_features - 5; ++c) {  // Skip first 5 elements (bbox + objectness)
                    float class_score = data[base_idx + 5 + c];
                    if (class_score > max_class_score) {
                        max_class_score = class_score;
                        best_class_id = c;
                    }
                }
                
                // Final confidence is objectness * class_confidence
                float final_confidence = objectness * max_class_score;
                
                if (final_confidence >= confidence_threshold) {
                    // Convert from center coordinates to corner coordinates
                    // Note: YOLOv5 outputs are typically normalized to image size already
                    int left = static_cast<int>((center_x - width / 2) * original_size.width / image_size.width);
                    int top = static_cast<int>((center_y - height / 2) * original_size.height / image_size.height);
                    int w = static_cast<int>(width * original_size.width / image_size.width);
                    int h = static_cast<int>(height * original_size.height / image_size.height);
                    
                    cv::Rect box(left, top, w, h);
                    int area = box.area();
                    
                    if (area > threshold_area) {
                        boxes.push_back(box);
                        confidences.push_back(final_confidence);
                        class_ids.push_back(best_class_id);
                    }
                }
            }
        }
    }
    
    return boxes;
}

void BirdDetectorYolov5::apply_nms(std::vector<cv::Rect>& boxes, 
                                  std::vector<float>& confidences, 
                                  std::vector<int>& class_ids) {
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confidence_threshold, iou_threshold, indices);
    
    std::vector<cv::Rect> nms_boxes;
    std::vector<float> nms_confidences;
    std::vector<int> nms_class_ids;
    
    for (int idx : indices) {
        nms_boxes.push_back(boxes[idx]);
        nms_confidences.push_back(confidences[idx]);
        nms_class_ids.push_back(class_ids[idx]);
    }
    
    boxes = nms_boxes;
    confidences = nms_confidences;
    class_ids = nms_class_ids;
}

InferenceStats BirdDetectorYolov5::take_stats() {
    std::lock_guard<std::mutex> lock(stats_mutex);
    InferenceStats taken = stats;
    stats = InferenceStats{};
    return taken;
}

std::optional<DetectionEvent> BirdDetectorYolov5::detect(std::shared_ptr<FrameEvent> frame_event) {
    if (!model_loaded) {
        std::cerr << "YOLOv5 model not loaded" << std::endl;
        return std::nullopt;
    }
    
    // Check if frame is delayed
    if (frame_event->get_timestamp() < std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now()) - max_delay) {
        std::lock_guard<std::mutex> lock(stats_mutex);
        stats.skipped_stale++;
        return std::nullopt;
    }
    
    // single lookup: the frame may be evicted between two calls
    std::optional<cv::Mat> stored_image = image_store->get(frame_event->get_timestamp());
    if (!stored_image.has_value()) {
        return std::nullopt;
    }
    cv::Mat image = stored_image.value();
    cv::Size original_size = image.size();
    
    // Preprocess image
    cv::Mat blob = preprocess_image(image);
    
    // Set input to the network
    net.setInput(blob);
    
    // Run inference
    std::vector<cv::Mat> outputs;
    const auto inference_start = std::chrono::steady_clock::now();
    net.forward(outputs, net.getUnconnectedOutLayersNames());
    const double inference_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - inference_start).count();
    {
        std::lock_guard<std::mutex> lock(stats_mutex);
        stats.inferences++;
        stats.total_ms += inference_ms;
        stats.max_ms = std::max(stats.max_ms, inference_ms);
    }
    
    // Extract detections
    std::vector<float> confidences;
    std::vector<int> class_ids;
    std::vector<cv::Rect> boxes = extract_boxes(outputs, original_size, confidences, class_ids);
    
    if (boxes.empty()) {
        return std::nullopt;
    }
    
    // Apply Non-Maximum Suppression
    apply_nms(boxes, confidences, class_ids);
    
    if (boxes.empty()) {
        return std::nullopt;
    }
    
    // Create labels from class IDs
    std::vector<std::string> labels;
    for (int class_id : class_ids) {
        if (class_id < static_cast<int>(class_names.size())) {
            labels.push_back(class_names[class_id]);
        } else {
            labels.push_back("bird"); // fallback to generic "bird" label
        }
    }
    
    // Calculate detection areas
    std::vector<int> detection_areas;
    for (const cv::Rect& box : boxes) {
        detection_areas.push_back(box.area());
    }
    
    // Create metadata
    std::map<std::string, std::string> meta_data;
    meta_data["type"] = "bird_detected";
    
    // Create detection
    Detection detection(
        now(),
        frame_event,
        labels,
        confidences,
        boxes,
        detection_areas,
        meta_data
    );
    
    // Create detection event
    DetectionEvent detection_event(
        now(),
        {detection}
    );
    
    return detection_event;
}

// ClassStatistics implementation
ClassStatistics::ClassStatistics() : total_confidence(0.0f), detection_count(0) {}

float ClassStatistics::get_average_confidence() const {
    return detection_count > 0 ? total_confidence / detection_count : 0.0f;
}

float ClassStatistics::get_weighted_score() const {
    return total_confidence; // Sum of all confidences for this class
}

// Track implementation
namespace {
std::string generate_uuid_v4() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<uint64_t> dist(0, std::numeric_limits<uint64_t>::max());
    auto to_hex = [](uint64_t value, int width) {
        std::ostringstream oss;
        oss << std::hex;
        oss.width(width);
        oss.fill('0');
        oss << (value & ((1ULL << (width*4)) - 1));
        return oss.str();
    };
    // Compose 128 bits from two 64-bit draws
    uint64_t part1 = dist(rng);
    uint64_t part2 = dist(rng);
    // Set version (4) and variant (10xx)
    // version field: bits 12-15 of time_hi_and_version
    part2 &= 0xFFFFFFFFFFFF0FFFULL;
    part2 |= 0x0000000000004000ULL;
    // variant in clock_seq_hi_and_reserved (bits 6-7) -> 10
    part2 &= 0x3FFFFFFFFFFFFFFFULL;
    part2 |= 0x8000000000000000ULL;
    // Build string (8-4-4-4-12)
    // Use segments from parts; we map sequentially.
    std::ostringstream uuid;
    uuid << to_hex(part1 >> 32, 8) << "-"
         << to_hex((part1 >> 16) & 0xFFFF, 4) << "-"
         << to_hex(part1 & 0xFFFF, 4) << "-"
         << to_hex(part2 >> 48, 4) << "-"
         << to_hex(part2 & 0xFFFFFFFFFFFFULL, 12);
    std::string s = uuid.str();
    // ensure lowercase
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){ return std::tolower(c); });
    return s;
}
}

Track::Track(int id, const cv::Rect& bbox, Timestamp timestamp) 
    : track_id(id), track_uuid(generate_uuid_v4()), last_bbox(bbox), frames_since_last_detection(0), 
      total_detections_in_track(0), last_detection_time(timestamp) {
    last_center = cv::Point2f(bbox.x + bbox.width/2.0f, bbox.y + bbox.height/2.0f);
    trajectory.push_back(last_center);
}

std::string Track::get_most_likely_class() const {
    if (class_votes.empty()) return "unknown";
    
    std::string best_class;
    float best_score = -1.0f;
    for (const auto& [class_name, stats] : class_votes) {
        if (stats.get_weighted_score() > best_score) {
            best_score = stats.get_weighted_score();
            best_class = class_name;
        }
    }
    return best_class;
}

bool Track::has_reached_consensus(int minimum_detections) const {
    return confirmed_detections >= minimum_detections;
}

float Track::get_mean_confidence_for_consensus_class() const {
    std::string consensus_class = get_most_likely_class();
    auto it = class_votes.find(consensus_class);
    if (it != class_votes.end()) {
        return it->second.get_average_confidence();
    }
    return 0.0f;
}

// ObjectTracker implementation
ObjectTracker::ObjectTracker(
    float iou_threshold,
    int max_frames_without_detection,
    float max_path_length_threshold,
    float confirm_confidence
) : next_track_id(0),
    iou_threshold(iou_threshold),
    max_frames_without_detection(max_frames_without_detection),
    max_path_length_threshold(max_path_length_threshold),
    confirm_confidence(confirm_confidence) {}

void ObjectTracker::update_tracks(const std::vector<Detection>& detections, Timestamp current_time) {
    // Increment frame count for all tracks
    increment_frames_without_detection();
    
    // Associate detections with existing tracks
    associate_detections_to_tracks(detections, current_time);
    
    // Prune old or invalid tracks
    prune_tracks();
}

namespace {
// One box of a (possibly multi-box) Detection, as its own single-box Detection.
Detection single_box_detection(const Detection& detection, size_t i) {
    const auto boxes = detection.get_bounding_boxes().value();
    const auto labels = detection.get_labels().value();
    const auto confidences = detection.get_confidences().value();
    std::optional<std::vector<std::string>> uuids;
    if (auto all = detection.get_track_uuids(); all && i < all->size()) {
        uuids = std::vector<std::string>{(*all)[i]};
    }
    return Detection(
        detection.get_timestamp(),
        detection.get_frame_event(),
        std::vector<std::string>{i < labels.size() ? labels[i] : "unknown"},
        std::vector<float>{i < confidences.size() ? confidences[i] : 0.0f},
        std::vector<cv::Rect>{boxes[i]},
        std::vector<int>{boxes[i].area()},
        detection.get_meta_data(),
        uuids
    );
}

cv::Point2f box_center(const cv::Rect& box) {
    return cv::Point2f(box.x + box.width / 2.0f, box.y + box.height / 2.0f);
}

constexpr size_t kMaxTrajectoryPoints = 200;
}

void ObjectTracker::associate_detections_to_tracks(
    const std::vector<Detection>& detections, 
    Timestamp current_time
) {
    // Flatten to one entry per box; a detector reports all boxes of a frame
    // in one Detection, and each box may belong to a different object.
    std::vector<Detection> boxes;
    for (const auto& detection : detections) {
        auto bboxes = detection.get_bounding_boxes();
        if (!bboxes.has_value() || !detection.get_labels().has_value() ||
            !detection.get_confidences().has_value()) {
            continue;
        }
        for (size_t i = 0; i < bboxes->size(); ++i) {
            boxes.push_back(single_box_detection(detection, i));
        }
    }

    // Candidate (box, track) pairs: enough overlap and a plausible jump.
    struct Candidate { float iou; size_t box; size_t track; };
    std::vector<Candidate> candidates;
    for (size_t b = 0; b < boxes.size(); ++b) {
        const cv::Rect box = boxes[b].get_bounding_boxes()->front();
        for (size_t t = 0; t < active_tracks.size(); ++t) {
            float iou = calculate_iou(active_tracks[t].last_bbox, box);
            if (iou > iou_threshold &&
                calculate_distance(active_tracks[t].last_center, box_center(box)) <= max_path_length_threshold) {
                candidates.push_back({iou, b, t});
            }
        }
    }
    // Greedy one-to-one matching, best overlap first.
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& x, const Candidate& y) { return x.iou > y.iou; });
    std::vector<bool> box_used(boxes.size(), false);
    std::vector<bool> track_used(active_tracks.size(), false);
    for (const auto& c : candidates) {
        if (box_used[c.box] || track_used[c.track]) {
            continue;
        }
        box_used[c.box] = true;
        track_used[c.track] = true;

        Track& track = active_tracks[c.track];
        const Detection& det = boxes[c.box];
        const cv::Rect box = det.get_bounding_boxes()->front();
        track.last_bbox = box;
        track.last_center = box_center(box);
        track.trajectory.push_back(track.last_center);
        if (track.trajectory.size() > kMaxTrajectoryPoints) {
            track.trajectory.erase(track.trajectory.begin());
        }
        track.frames_since_last_detection = 0;
        track.total_detections_in_track++;
        if (det.get_confidences()->front() >= confirm_confidence) {
            track.confirmed_detections++;
        }
        track.last_detection_time = current_time;
        auto& stats = track.class_votes[det.get_labels()->front()];
        stats.total_confidence += det.get_confidences()->front();
        stats.detection_count++;
        track.detections_in_track.push_back(det);
    }

    std::vector<Detection> unassociated;
    for (size_t b = 0; b < boxes.size(); ++b) {
        if (!box_used[b]) {
            unassociated.push_back(boxes[b]);
        }
    }
    create_new_tracks(unassociated, current_time);
}

void ObjectTracker::create_new_tracks(
    const std::vector<Detection>& unassociated_detections,
    Timestamp current_time
) {
    // Each entry holds exactly one box (see associate_detections_to_tracks).
    for (const auto& detection : unassociated_detections) {
        Track new_track(next_track_id++, detection.get_bounding_boxes()->front(), current_time);
        new_track.total_detections_in_track = 1;
        new_track.confirmed_detections = detection.get_confidences()->front() >= confirm_confidence ? 1 : 0;
        auto& stats = new_track.class_votes[detection.get_labels()->front()];
        stats.total_confidence = detection.get_confidences()->front();
        stats.detection_count = 1;
        new_track.detections_in_track.push_back(detection);
        active_tracks.push_back(new_track);
    }
}

void ObjectTracker::increment_frames_without_detection() {
    for (auto& track : active_tracks) {
        track.frames_since_last_detection++;
    }
}

void ObjectTracker::prune_tracks() {
    active_tracks.erase(
        std::remove_if(active_tracks.begin(), active_tracks.end(),
            [this](const Track& track) {
                return track.frames_since_last_detection > max_frames_without_detection;
            }),
        active_tracks.end()
    );
}

std::vector<Track> ObjectTracker::get_tracks_with_consensus(int minimum_detections) const {
    std::vector<Track> consensus_tracks;
    for (const auto& track : active_tracks) {
        if (track.has_reached_consensus(minimum_detections)) {
            consensus_tracks.push_back(track);
        }
    }
    return consensus_tracks;
}

std::vector<Track> ObjectTracker::get_all_active_tracks() const {
    return active_tracks;
}

void ObjectTracker::remove_track(int track_id) {
    active_tracks.erase(
        std::remove_if(active_tracks.begin(), active_tracks.end(),
            [track_id](const Track& track) {
                return track.track_id == track_id;
            }),
        active_tracks.end()
    );
}

std::vector<std::pair<Track, std::vector<Detection>>>
ObjectTracker::take_unemitted_consensus_detections(int minimum_detections) {
    // Hand out each detection of a consensus track exactly once; the live
    // track keeps its statistics but drops the detections it has handed out.
    std::vector<std::pair<Track, std::vector<Detection>>> result;
    for (auto& track : active_tracks) {
        if (!track.has_reached_consensus(minimum_detections) || track.detections_in_track.empty()) {
            continue;
        }
        std::vector<Detection> pending = std::move(track.detections_in_track);
        track.detections_in_track.clear();
        result.emplace_back(track, std::move(pending));
    }
    return result;
}

float ObjectTracker::calculate_distance(const cv::Point2f& p1, const cv::Point2f& p2) const {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    return std::sqrt(dx*dx + dy*dy);
}

float ObjectTracker::calculate_iou(const cv::Rect& box1, const cv::Rect& box2) const {
    cv::Rect intersection = box1 & box2;
    float intersection_area = intersection.area();
    float union_area = box1.area() + box2.area() - intersection_area;
    
    return union_area > 0 ? intersection_area / union_area : 0.0f;
}

// SingleClassSequenceDetector implementation
SingleClassSequenceDetector::SingleClassSequenceDetector(
    std::shared_ptr<Detector> base_detector,
    std::shared_ptr<ImageStore> image_store,
    int minimum_number_detections,
    float iou_threshold,
    int max_frames_without_detection,
    float max_path_length_threshold,
    float confirm_confidence
) : Detector({EventType::NEW_FRAME}, image_store),
    base_detector(base_detector),
    minimum_number_detections(minimum_number_detections) {
    
    tracker = std::make_unique<ObjectTracker>(
        iou_threshold, 
        max_frames_without_detection, 
        max_path_length_threshold,
        confirm_confidence
    );
}

SingleClassSequenceDetector::~SingleClassSequenceDetector() = default;

std::optional<DetectionEvent> SingleClassSequenceDetector::detect(
    std::shared_ptr<FrameEvent> frame_event
) {
    std::optional<DetectionEvent> base_result = base_detector->detect(frame_event);
    if (base_result.has_value()) {
        for (const auto& detection : base_result->get_detections()) {
            if (candidates.size() < kMaxCandidates) {
                candidates.push_back(detection);
            }
        }
    }
    // Update even without detections, so tracks age and are pruned.
    tracker->update_tracks(
        base_result.has_value() ? base_result->get_detections() : std::vector<Detection>{},
        frame_event->get_timestamp());

    // Emit every detection of a consensus track once (incrementally).
    std::vector<Detection> consensus_detections;
    for (const auto& [track, pending] : tracker->take_unemitted_consensus_detections(minimum_number_detections)) {
        auto rewritten = rewrite_track_detections_to_consensus(pending, track, frame_event->get_timestamp());
        consensus_detections.insert(consensus_detections.end(), rewritten.begin(), rewritten.end());
    }
    if (consensus_detections.empty()) {
        return std::nullopt;
    }
    return DetectionEvent(frame_event->get_timestamp(), consensus_detections);
}

std::map<std::string, std::string> SingleClassSequenceDetector::track_status() const {
    std::map<std::string, int> longest;
    for (const auto& track : tracker->get_all_active_tracks()) {
        int& length = longest[track.get_most_likely_class()];
        length = std::max(length, track.total_detections_in_track);
    }
    std::map<std::string, std::string> status;
    for (const auto& [cls, length] : longest) {
        status["longest_track:" + cls] = std::to_string(length);
    }
    return status;
}

std::vector<Detection> SingleClassSequenceDetector::take_candidates() {
    std::vector<Detection> taken;
    taken.swap(candidates);
    return taken;
}

std::vector<Detection> SingleClassSequenceDetector::rewrite_track_detections_to_consensus(
    const std::vector<Detection>& track_detections,
    const Track& consensus_track,
    Timestamp
) {
    std::vector<Detection> rewritten;
    const std::string cls = consensus_track.get_most_likely_class();
    const float mean_conf = consensus_track.get_mean_confidence_for_consensus_class();
    auto meta_data = create_consensus_metadata(consensus_track);

    for (const auto& det : track_detections) {
        // Keep each frame's own box and timestamp; only the class and
        // confidence are replaced by the track's consensus.
        const cv::Rect box = det.get_bounding_boxes()->front();
        rewritten.emplace_back(
            det.get_timestamp(),
            det.get_frame_event(),
            std::vector<std::string>{cls},
            std::vector<float>{mean_conf},
            std::vector<cv::Rect>{box},
            std::vector<int>{box.area()},
            meta_data,
            std::vector<std::string>{consensus_track.track_uuid}
        );
    }
    return rewritten;
}

std::optional<std::map<std::string, std::string>> 
SingleClassSequenceDetector::create_consensus_metadata(const Track& track) const {
    std::map<std::string, std::string> meta;
    meta["detector_type"] = "SingleClassSequenceDetector";
    meta["track_id"] = std::to_string(track.track_id);
    meta["most_likely_object"] = track.get_most_likely_class();
    meta["mean_confidence"] = std::to_string(track.get_mean_confidence_for_consensus_class());
    meta["total_detections_in_track"] = std::to_string(track.total_detections_in_track);
    meta["detection_type"] = "track_consensus";
    
    // Add class distribution information
    for (const auto& [class_name, stats] : track.class_votes) {
        meta["class_" + class_name + "_count"] = std::to_string(stats.detection_count);
        meta["class_" + class_name + "_total_conf"] = std::to_string(stats.total_confidence);
    }
    
    return meta;
}

// MotionActivatedDetector implementation
MotionActivatedDetector::MotionActivatedDetector(
    std::shared_ptr<Detector> motion_detector,
    std::shared_ptr<Detector> secondary_detector,
    std::shared_ptr<ImageStore> image_store,
    int slack_frames,
    int max_frame_history
) : Detector({EventType::NEW_FRAME}, image_store),
    motion_detector(motion_detector),
    secondary_detector(secondary_detector),
    slack_frames_remaining(0),
    slack_frames(slack_frames),
    max_frame_history(max_frame_history),
    motion_detected_recently(false) {}

MotionActivatedDetector::~MotionActivatedDetector() = default;

namespace {
// Copy detections, adding activation metadata and keeping all other fields
// (including track UUIDs, which downstream recording relies on).
void append_with_activation_meta(
    std::vector<Detection>& out,
    const DetectionEvent& result,
    const std::map<std::string, std::string>& extra_meta
) {
    for (const auto& detection : result.get_detections()) {
        std::map<std::string, std::string> meta = detection.get_meta_data().value_or(
            std::map<std::string, std::string>{});
        for (const auto& [k, v] : extra_meta) {
            meta[k] = v;
        }
        out.emplace_back(
            detection.get_timestamp(),
            detection.get_frame_event(),
            detection.get_labels(),
            detection.get_confidences(),
            detection.get_bounding_boxes(),
            detection.get_detection_areas(),
            meta,
            detection.get_track_uuids()
        );
    }
}
}

std::optional<DetectionEvent> MotionActivatedDetector::detect(
    std::shared_ptr<FrameEvent> frame_event
) {
    std::optional<DetectionEvent> motion_result = motion_detector->detect(frame_event);
    std::vector<Detection> collected;
    std::map<std::string, std::string> activation_meta;

    if (motion_result.has_value()) {
        const bool motion_onset = !motion_detected_recently;
        if (report_motion && event_write_queue) {
            event_write_queue->push(std::make_shared<Event>(
                EventType::MOTION, frame_event->get_timestamp(),
                std::map<std::string, std::string>{{"type", "motion"},
                                                   {"onset", motion_onset ? "true" : "false"}}));
        }
        motion_detected_recently = true;
        slack_frames_remaining = slack_frames;
        activation_meta = {{"activation_type", "motion_triggered"},
                           {"motion_detector_triggered", "true"}};
        if (motion_onset) {
            // Give the secondary detector the frames just before the motion
            // started, once per motion event (not on every motion frame).
            collected = process_accumulated_frames(activation_meta);
        }
    } else if (motion_detected_recently && slack_frames_remaining > 0) {
        // No motion this frame, but we're still in the slack period
        slack_frames_remaining--;
        activation_meta = {{"activation_type", "motion_triggered_slack"},
                           {"slack_frames_remaining", std::to_string(slack_frames_remaining)}};
    } else {
        // Idle: only remember the frame for a later motion onset.
        update_frame_history(frame_event);
        return std::nullopt;
    }

    std::optional<DetectionEvent> secondary_result = secondary_detector->detect(frame_event);
    if (secondary_result.has_value()) {
        append_with_activation_meta(collected, secondary_result.value(), activation_meta);
    }
    if (report_motion && event_write_queue) {
        report_candidates(frame_event->get_timestamp());
        auto status = secondary_detector->track_status();
        if (!status.empty()) {
            event_write_queue->push(std::make_shared<Event>(
                EventType::TRACK_STATUS, frame_event->get_timestamp(), status));
        }
    }
    if (!motion_result.has_value() && slack_frames_remaining == 0) {
        reset_motion_state();
    }
    if (collected.empty()) {
        return std::nullopt;
    }
    return DetectionEvent(frame_event->get_timestamp(), collected);
}

void MotionActivatedDetector::report_candidates(Timestamp timestamp) {
    std::vector<Detection> candidates = secondary_detector->take_candidates();
    if (candidates.empty()) {
        return;
    }
    auto event = std::make_shared<DetectionEvent>(timestamp, std::move(candidates));
    event->type = EventType::CANDIDATE_DETECTION;
    event_write_queue->push(event);
}

void MotionActivatedDetector::update_frame_history(std::shared_ptr<FrameEvent> frame_event) {
    frame_history.push_back(frame_event);
    
    // Maintain maximum history size
    while (frame_history.size() > static_cast<size_t>(max_frame_history)) {
        frame_history.pop_front();
    }
}

std::vector<Detection> MotionActivatedDetector::process_accumulated_frames(
    const std::map<std::string, std::string>& activation_meta
) {
    // Run the frames buffered while idle through the secondary detector and
    // keep what it finds (a sequence detector may reach consensus here).
    std::vector<Detection> collected;
    for (const auto& historical_frame : frame_history) {
        auto result = secondary_detector->detect(historical_frame);
        if (result.has_value()) {
            append_with_activation_meta(collected, result.value(), activation_meta);
        }
    }
    frame_history.clear();
    return collected;
}

void MotionActivatedDetector::reset_motion_state() {
    motion_detected_recently = false;
    slack_frames_remaining = 0;
}