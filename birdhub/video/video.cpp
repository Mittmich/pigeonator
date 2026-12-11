/*
    Implementation for video.hpp.
*/

#include "video.hpp"
#include <sstream>
#include "logger.hpp"
#include <cerrno>
#include <cstring>
#include <algorithm>
#include <cmath>

#ifdef __linux__
// pixfmt codes are the V4L2 FourCCs
static_assert(pixfmt::MJPEG == V4L2_PIX_FMT_MJPEG);
static_assert(pixfmt::YUYV == V4L2_PIX_FMT_YUYV);
static_assert(pixfmt::NV12 == V4L2_PIX_FMT_NV12);
static_assert(pixfmt::YUV420 == V4L2_PIX_FMT_YUV420);
static_assert(pixfmt::RGB24 == V4L2_PIX_FMT_RGB24);
static_assert(pixfmt::BGR24 == V4L2_PIX_FMT_BGR24);

V4l2CameraCapture::V4l2CameraCapture(std::string device, int width, int height, uint32_t pixel_format,
                                     bool non_blocking, int fps)
    : device_(std::move(device)), width_(width), height_(height), pixel_format_(pixel_format),
      fps_(fps), fd_(-1), non_blocking_(non_blocking) {}

void V4l2CameraCapture::startStreaming() {
    if (!openDevice()) {
        throw std::runtime_error("Failed to open camera device " + device_);
    }
    if (!initDevice()) {
        cleanup();
        throw std::runtime_error("Failed to initialize camera device " + device_);
    }
    started = true;
}

// Destructor
V4l2CameraCapture::~V4l2CameraCapture() {
    this->stopStreaming();
    this->cleanup();
}

cv::Mat V4l2CameraCapture::getNextFrame() {
    if (!started) {
        throw std::runtime_error("V4l2CameraCapture not started");
    }
    // Wait at most a second, so a stalled camera cannot block stop() forever.
    pollfd pfd{fd_, POLLIN, 0};
    int ready = poll(&pfd, 1, 1000);
    if (ready == 0 || (ready == -1 && errno == EINTR)) {
        return cv::Mat();
    }
    if (ready == -1) {
        throw std::runtime_error(std::string("Failed to wait for frame: ") + strerror(errno));
    }

    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd_, VIDIOC_DQBUF, &buf) == -1) {
        if (errno == EAGAIN) {
            return cv::Mat();  // no frame yet
        }
        throw std::runtime_error(std::string("Failed to dequeue buffer: ") + strerror(errno));
    }

    // decode() copies, so the buffer can be handed back right after
    cv::Mat frame = pixfmt::decode(static_cast<const uint8_t*>(buffers_[buf.index]), buf.bytesused,
                                   pixel_format_, width_, height_, bytes_per_line_);

    if (ioctl(fd_, VIDIOC_QBUF, &buf) == -1) {
        throw std::runtime_error(std::string("Failed to requeue buffer: ") + strerror(errno));
    }
    return frame;
}


bool V4l2CameraCapture::openDevice() {
    // Open the camera device with or without non-blocking mode
    fd_ = open(device_.c_str(), O_RDWR | (non_blocking_ ? O_NONBLOCK : 0));
    if (fd_ == -1) {
        std::cerr << "Failed to open " << device_ << ": " << strerror(errno) << std::endl;
        return false;
    }
    return true;
}

std::vector<uint32_t> V4l2CameraCapture::offered_formats() const {
    std::vector<uint32_t> formats;
    v4l2_fmtdesc desc{};
    desc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    while (ioctl(fd_, VIDIOC_ENUM_FMT, &desc) == 0) {
        formats.push_back(desc.pixelformat);
        desc.index++;
    }
    return formats;
}

bool V4l2CameraCapture::initDevice() {
    // Query capabilities
    v4l2_capability cap{};
    if (ioctl(fd_, VIDIOC_QUERYCAP, &cap) == -1) {
        std::cerr << "Failed to query capabilities" << std::endl;
        return false;
    }

    // Choose the pixel format: the requested one, or the best offered one.
    const std::vector<uint32_t> offered = offered_formats();
    std::string offered_text;
    for (uint32_t f : offered) {
        offered_text += (offered_text.empty() ? "" : ", ") + pixfmt::to_string(f);
    }
    uint32_t format = pixel_format_;
    if (format == pixfmt::AUTO) {
        for (uint32_t candidate : pixfmt::preference()) {
            if (std::find(offered.begin(), offered.end(), candidate) != offered.end()) {
                format = candidate;
                break;
            }
        }
        if (format == pixfmt::AUTO) {
            std::cerr << device_ << " offers no supported pixel format (offered: " << offered_text
                      << "). A Raspberry Pi camera module needs libcamera: run under `libcamerify`." << std::endl;
            return false;
        }
    } else if (!offered.empty() && std::find(offered.begin(), offered.end(), format) == offered.end()) {
        std::cerr << device_ << " does not offer " << pixfmt::to_string(format)
                  << " (offered: " << offered_text << ")" << std::endl;
        return false;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = width_;
    fmt.fmt.pix.height = height_;
    fmt.fmt.pix.pixelformat = format;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (ioctl(fd_, VIDIOC_S_FMT, &fmt) == -1) {
        std::cerr << "Failed to set format. Details: " << strerror(errno) << std::endl;
        return false;
    }
    // The driver may adjust size, stride and even the format: use what it set.
    if (!pixfmt::is_supported(fmt.fmt.pix.pixelformat)) {
        std::cerr << "Driver chose unsupported format " << pixfmt::to_string(fmt.fmt.pix.pixelformat) << std::endl;
        return false;
    }
    pixel_format_ = fmt.fmt.pix.pixelformat;
    width_ = static_cast<int>(fmt.fmt.pix.width);
    height_ = static_cast<int>(fmt.fmt.pix.height);
    bytes_per_line_ = static_cast<int>(fmt.fmt.pix.bytesperline);

    // Request a frame rate if asked; not all drivers support it.
    if (fps_ > 0) {
        v4l2_streamparm parm{};
        parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        parm.parm.capture.timeperframe.numerator = 1;
        parm.parm.capture.timeperframe.denominator = static_cast<uint32_t>(fps_);
        if (ioctl(fd_, VIDIOC_S_PARM, &parm) == -1) {
            std::cerr << "Could not set frame rate to " << fps_ << " fps: " << strerror(errno) << std::endl;
        }
    }
    log_event("INFO", "camera_configured",
              device_ + " " + pixfmt::to_string(pixel_format_) + " " +
              std::to_string(width_) + "x" + std::to_string(height_));

    // Request buffers
    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd_, VIDIOC_REQBUFS, &req) == -1) {
        std::cerr << "Failed to request buffers" << std::endl;
        return false;
    }

    // Map buffers
    buffers_.assign(req.count, MAP_FAILED);
    buffer_lengths_.assign(req.count, 0);
    for (unsigned int i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (ioctl(fd_, VIDIOC_QUERYBUF, &buf) == -1) {
            std::cerr << "Failed to query buffer" << std::endl;
            return false;
        }
        buffers_[i] = mmap(NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, buf.m.offset);
        if (buffers_[i] == MAP_FAILED) {
            std::cerr << "Failed to map buffer: " << strerror(errno) << std::endl;
            return false;
        }
        buffer_lengths_[i] = buf.length;
    }

    // Queue the buffers
    for (unsigned int i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (ioctl(fd_, VIDIOC_QBUF, &buf) == -1) {
            std::cerr << "Failed to queue buffer" << std::endl;
            return false;
        }
    }

    // Start streaming
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (ioctl(fd_, VIDIOC_STREAMON, &type) == -1) {
        std::cerr << "Failed to start streaming" << std::endl;
        return false;
    }

    return true;
}

void V4l2CameraCapture::stopStreaming() {
    if (!started || fd_ == -1) {
        return;
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (ioctl(fd_, VIDIOC_STREAMOFF, &type) == -1) {
        std::cerr << "Failed to stop streaming" << std::endl;
    }
    started = false;
}

void V4l2CameraCapture::cleanup() {
    // Unmap buffers
    for (size_t i = 0; i < buffers_.size(); ++i) {
        if (buffers_[i] != MAP_FAILED) {
            munmap(buffers_[i], buffer_lengths_[i]);
        }
    }
    buffers_.clear();
    buffer_lengths_.clear();
    if (fd_ != -1) {
        close(fd_);
        fd_ = -1;
    }
}
#endif // __linux__

// Cross-platform OpenCV-based camera capture implementation
OpenCVCameraCapture::OpenCVCameraCapture(int camera_id) : camera_id_(camera_id) {}

OpenCVCameraCapture::OpenCVCameraCapture(const std::string& url)
    : url_(url), use_url_(true) {}

OpenCVCameraCapture::~OpenCVCameraCapture() {
    stopStreaming();
}

void OpenCVCameraCapture::startStreaming() {
    if (!cap.isOpened()) {
        if (use_url_) {
            cap.open(url_, cv::CAP_FFMPEG);
        } else {
            cap.open(camera_id_);
        }
        if (!cap.isOpened()) {
            throw std::runtime_error("Failed to open camera");
        }
    }
    started = true;
}

void OpenCVCameraCapture::stopStreaming() {
    if (cap.isOpened()) {
        cap.release();
    }
    started = false;
}

cv::Mat OpenCVCameraCapture::getNextFrame() {
    if (!started) {
        throw std::runtime_error("Camera not started");
    }
    
    cv::Mat frame;
    if (!cap.read(frame)) {
        return cv::Mat(); // Return empty frame if capture fails
    }
    
    return frame;
}


Stream::Stream(std::shared_ptr<ImageStore> image_store, CameraCapture *cam_capture, bool write_timestamps)
    : image_store(image_store), cam_capture(cam_capture), write_timestamps(write_timestamps) {
}

void Stream::register_frame_queue(std::shared_ptr<FrameQueue> frame_queue) {
    this->frame_queue = frame_queue;
    this->queue_registered = true;
}

void Stream::start() {
    // start camera capture
    cam_capture->startStreaming();
    log_event("INFO", "stream_started", "");
    // check if frame queue is registered
    if (!this->queue_registered) {
        throw std::runtime_error("Frame queue not registered.");
    }
    // set running flag that is used to stop the thread
    this->running = true;
    // start thread
    this->queue_thread = std::thread(&Stream::_start, this);
}

void Stream::stop() {
    // set running flag to false to stop the thread
    this->running = false;
    // join the thread
    if (this->queue_thread.joinable()){
        this->queue_thread.join();
    }
}

void Stream::_start() {
    while (this->running) {
        enque_frame_token();
    }
}

cv::Mat fit_within(const cv::Mat& frame, const cv::Size& max_size) {
    if (max_size.empty() || (frame.cols <= max_size.width && frame.rows <= max_size.height)) {
        return frame;
    }
    const double scale = std::min(static_cast<double>(max_size.width) / frame.cols,
                                  static_cast<double>(max_size.height) / frame.rows);
    const cv::Size size(std::max(1, static_cast<int>(std::lround(frame.cols * scale))),
                        std::max(1, static_cast<int>(std::lround(frame.rows * scale))));
    cv::Mat resized;
    // INTER_AREA averages the pixels it drops: no aliasing when shrinking
    cv::resize(frame, resized, size, 0, 0, cv::INTER_AREA);
    return resized;
}

cv::Mat crop_fraction(const cv::Mat& frame, const cv::Rect2d& window) {
    if (frame.empty() || window.width <= 0 || window.height <= 0) {
        return frame;
    }
    const cv::Rect pixels(static_cast<int>(std::lround(window.x * frame.cols)),
                          static_cast<int>(std::lround(window.y * frame.rows)),
                          static_cast<int>(std::lround(window.width * frame.cols)),
                          static_cast<int>(std::lround(window.height * frame.rows)));
    const cv::Rect clamped = pixels & cv::Rect(0, 0, frame.cols, frame.rows);
    return clamped.empty() ? frame : frame(clamped);
}

std::optional<cv::Rect2d> parse_crop(const std::string& text) {
    std::stringstream in(text);
    double values[4];
    for (int i = 0; i < 4; ++i) {
        std::string part;
        if (!std::getline(in, part, ',')) return std::nullopt;
        try {
            size_t used = 0;
            values[i] = std::stod(part, &used);
            if (part.find_first_not_of(" ", used) != std::string::npos) return std::nullopt;
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }
    std::string rest;
    if (std::getline(in, rest)) return std::nullopt;
    const cv::Rect2d window(values[0], values[1], values[2], values[3]);
    if (window.x < 0 || window.y < 0 || window.width <= 0 || window.height <= 0 ||
        window.x + window.width > 1.0 + 1e-9 || window.y + window.height > 1.0 + 1e-9) {
        return std::nullopt;
    }
    return window;
}

void Stream::enque_frame_token() {
    cv::Mat captured = crop_fraction(cam_capture->getNextFrame(), crop);
    cv::Mat frame = fit_within(captured, max_frame_size);
    // A window that needed no scaling still points into the camera's frame,
    // and is not continuous in memory; store a copy of its own.
    if (frame.data == captured.data && !frame.isContinuous()) {
        frame = frame.clone();
    }
    if (frame.empty()) {
        return;
    }
    Timestamp timestamp = now();
    FrameEvent frame_event = FrameEvent(timestamp, std::nullopt);
    image_store->put(timestamp, frame);
    this->frame_queue->push(std::make_shared<FrameEvent>(frame_event));
}