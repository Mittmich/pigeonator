#include "test_utils.hpp"
#include <iostream>

cv::Mat create_random_image(int rows, int cols) {
    cv::Mat img(rows, cols, CV_64FC1);
    double low = -500.0;
    double high = +500.0;
    cv::randu(img, cv::Scalar(low), cv::Scalar(high));
    return img;
}

cv::Mat create_test_image_with_bird_like_pattern(int rows, int cols) {
    cv::Mat img(rows, cols, CV_8UC3, cv::Scalar(100, 150, 100)); // Green background
    
    // Add a bird-like pattern in the center
    cv::Point center(cols/2, rows/2);
    cv::ellipse(img, center, cv::Size(30, 20), 0, 0, 360, cv::Scalar(80, 80, 120), -1);
    cv::circle(img, cv::Point(center.x - 10, center.y - 5), 3, cv::Scalar(50, 50, 80), -1); // Eye
    cv::circle(img, cv::Point(center.x + 15, center.y), 2, cv::Scalar(120, 100, 80), -1);   // Beak
    
    return img;
}

// ConstantMockCameraCapture class
ConstantMockCameraCapture::ConstantMockCameraCapture(const char* device, int width, int height, uint32_t pixel_format) {}
cv::Mat ConstantMockCameraCapture::getNextFrame() {
    return create_random_image(3, 3);
};
void ConstantMockCameraCapture::startStreaming() {};
void ConstantMockCameraCapture::stopStreaming() {};


// MockStream class
MockStream::MockStream(std::shared_ptr<ImageStore> image_store, CameraCapture* cam_capture) 
        : Stream(image_store, cam_capture) {};
void MockStream::register_frame_queue(std::shared_ptr<FrameQueue> frame_queue) {
        std::lock_guard<std::mutex> lock(queue_mutex);
        this->frame_queue = frame_queue;
        queue_registered = true;
    };
void MockStream::start() {
        running = true;
    };
void MockStream::stop() {
        running = false;
    };

void MockStream::simulate_frame(std::shared_ptr<FrameEvent> frame) {
        std::lock_guard<std::mutex> lock(queue_mutex);
        if (queue_registered && frame_queue) {
            frame_queue->push(frame);
        }
    };

bool MockStream::is_running() {
        return running;
    };

bool MockStream::has_queue() {
        std::lock_guard<std::mutex> lock(queue_mutex);
        return queue_registered;
    };

// MockSubscriber class

void MockSubscriber::set_event_queue(std::shared_ptr<EventQueue> event_queue) {
        this->event_queue = event_queue;
    };

void MockSubscriber::start() {
        is_running = true;
    };

void MockSubscriber::stop() {
        is_running = false;
    };

void MockSubscriber::notify(std::shared_ptr<Event> event) {
        std::lock_guard<std::mutex> lock(events_mutex);
        received.push_back(event);
    };

std::vector<std::shared_ptr<Event>> MockSubscriber::received_events() const {
        std::lock_guard<std::mutex> lock(events_mutex);
        return received;
    };

void MockSubscriber::simulate_event(std::shared_ptr<Event> event) {
        if (event_queue) {
            event_queue->push(event);
        }
    };

std::set<EventType> MockSubscriber::listening_to() {
        return event_types;
    };

// MockCameraCapture class

MockCameraCapture::MockCameraCapture(const char* device, int width, int height, uint32_t pixel_format) {};

cv::Mat MockCameraCapture::getNextFrame() {
        if (frames.empty()) {
            // Return random image if no frames are set
            return create_random_image(3, 3);
        }
        if (frame_index >= frames.size()) {
            return cv::Mat();
        }
        cv::Mat frame = frames.at(frame_index);
        frame_index++;
        return frame;
    };

void MockCameraCapture::startStreaming() {};

void MockCameraCapture::stopStreaming() {};

void MockCameraCapture::setMockFrames(std::vector<cv::Mat> frames) {
        this->frames = frames;
        this->frame_index = 0;
    };

time_t get_random_time() {
    return rand();
}