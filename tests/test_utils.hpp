#pragma once
#include "video.hpp"
#include <opencv2/opencv.hpp>
#include <atomic>
#include <mutex>

cv::Mat create_random_image(int rows, int cols);
cv::Mat create_test_image_with_bird_like_pattern(int rows, int cols);

class ConstantMockCameraCapture : public CameraCapture {
public:
    ConstantMockCameraCapture(const char* device, int width, int height, uint32_t pixel_format);
    cv::Mat getNextFrame() override;
    void startStreaming() override;
    void stopStreaming() override;
};

class MockStream : public Stream {
public:
    MockStream(std::shared_ptr<ImageStore> image_store, CameraCapture* cam_capture);

    void register_frame_queue(std::shared_ptr<FrameQueue> frame_queue) override;

    void start() override;

    void stop() override;

    // Test helper methods
    void simulate_frame(std::shared_ptr<FrameEvent> frame);

    bool is_running();
    bool has_queue();
private:
    // register_frame_queue() runs on the manager thread, simulate_frame() on the test thread
    std::mutex queue_mutex;
};


class MockSubscriber : public Subscriber {
public:
    std::set<EventType> event_types;
    // notify() runs on the manager thread while tests read: returns a copy
    std::vector<std::shared_ptr<Event>> received_events() const;
    std::atomic<bool> is_running{false};
    void set_event_queue(std::shared_ptr<EventQueue> queue) override;
    void start() override;
    void stop() override;
    void notify(std::shared_ptr<Event> event) override;
    std::set<EventType> listening_to() override;
    std::shared_ptr<EventQueue> event_queue;
    void simulate_event(std::shared_ptr<Event> event);
private:
    mutable std::mutex events_mutex;
    std::vector<std::shared_ptr<Event>> received;
};




class MockCameraCapture : public CameraCapture {
public:
    MockCameraCapture(const char* device, int width, int height, uint32_t pixel_format);
    cv::Mat getNextFrame() override;
    void startStreaming() override;
    void stopStreaming() override;
    void setMockFrames(std::vector<cv::Mat> frames);
private:
    std::vector<cv::Mat> frames;
    int frame_index;
};

time_t get_random_time();