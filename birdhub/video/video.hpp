/*
    Functionality for streaming from camera.
*/

#ifndef BIRDHUB_VIDEO_HPP
#define BIRDHUB_VIDEO_HPP

#include <ctime>
#include <deque>
#include <queue>
#include <string>
#include <map>
#include <opencv2/opencv.hpp>
#include <optional>
#include <vector>
#include <thread>
#include <atomic>
#include "events.hpp"
#include "mm.hpp"
#include "pixel_format.hpp"

#ifdef __linux__
#include <linux/videodev2.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <poll.h>
#endif

// Scales frame down, keeping its aspect ratio, so that it fits within
// max_size; frames that already fit (or an empty max_size) are returned as is.
cv::Mat fit_within(const cv::Mat& frame, const cv::Size& max_size);

// Cuts out a window given as fractions of the frame (x, y, width, height in
// 0..1), e.g. {0.21, 0.22, 0.74, 0.56}; it is clamped to the frame. An empty
// window returns the frame as is. The result shares the frame's pixels.
cv::Mat crop_fraction(const cv::Mat& frame, const cv::Rect2d& window);

// Parses "x,y,w,h" (fractions of the frame) for crop_fraction; nullopt if
// malformed or outside 0..1.
std::optional<cv::Rect2d> parse_crop(const std::string& text);

class CameraCapture {
public:
    // Destructor
    virtual ~CameraCapture() {}
    // method to start stream
    virtual void startStreaming() = 0;
    virtual void stopStreaming() = 0;
    // Method to get the next frame as an OpenCV Mat
    virtual cv::Mat getNextFrame()= 0;
};

#ifdef __linux__
// Capture from a V4L2 device (/dev/videoN): USB (UVC) webcams directly, and
// Raspberry Pi camera modules through libcamera's V4L2 compatibility layer
// (run the program under `libcamerify`).
class V4l2CameraCapture : public CameraCapture {
public:
    // pixel_format: a pixfmt:: code, or pixfmt::AUTO to pick from what the
    // device offers. fps <= 0 keeps the device's frame rate. The driver may
    // adjust width/height; frame_size() reports the actual size.
    V4l2CameraCapture(std::string device, int width, int height,
                      uint32_t pixel_format = pixfmt::AUTO,
                      bool non_blocking = false, int fps = 0);
    ~V4l2CameraCapture();
    void startStreaming() override;
    void stopStreaming() override;
    cv::Mat getNextFrame() override;
    cv::Size frame_size() const { return cv::Size(width_, height_); }
    uint32_t pixel_format() const { return pixel_format_; }

private:
    std::string device_;
    int width_;
    int height_;
    int bytes_per_line_ = 0;
    uint32_t pixel_format_;
    int fps_;
    int fd_;
    bool non_blocking_;
    std::vector<void*> buffers_;
    std::vector<size_t> buffer_lengths_;
    bool started = false;
    bool openDevice();
    bool initDevice();
    std::vector<uint32_t> offered_formats() const;
    void cleanup();
};
#endif

// Cross-platform OpenCV-based camera capture
class OpenCVCameraCapture : public CameraCapture {
public:
    OpenCVCameraCapture(int camera_id = 0);
    OpenCVCameraCapture(const std::string& url);
    ~OpenCVCameraCapture();
    void startStreaming() override;
    void stopStreaming() override;
    cv::Mat getNextFrame() override;

private:
    cv::VideoCapture cap;
    int camera_id_ = -1;
    std::string url_;
    bool use_url_ = false;
    bool started = false;
};




class Stream
/*
    Represents a stream. It reads frames from the camera
    and puts them in the shared image store and the frame queue.
*/
{
public:
    Stream(
        std::shared_ptr<ImageStore> image_store,
        CameraCapture *cam_capture,
        bool write_timestamps = true);
    // registering the frame queue needs to be separte from the constructor because
    // the evenemanager needs to attach it to the stream
    virtual void register_frame_queue(std::shared_ptr<FrameQueue> frame_queue);
    // Frames larger than this are scaled down (see fit_within) before they
    // are stored, so nothing downstream handles more pixels than it needs.
    void set_max_frame_size(cv::Size size) { max_frame_size = size; }
    // Part of each camera frame that is kept (see crop_fraction), cut out
    // before scaling. Lets the picture cover part of a wide-angle camera's
    // field at full detail.
    void set_crop(cv::Rect2d window) { crop = window; }
    virtual void start();
    virtual void stop();

protected:
    void enque_frame_token();
    std::shared_ptr<ImageStore> image_store;
    bool write_timestamps;
    CameraCapture *cam_capture;
    std::shared_ptr<FrameQueue> frame_queue;
    void _start();
    std::thread queue_thread;
    std::atomic<bool> running{false};
    bool queue_registered = false;
    cv::Size max_frame_size;
    cv::Rect2d crop;
};

#endif