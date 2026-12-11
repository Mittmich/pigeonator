#pragma once

#include "events.hpp"
#include "mm.hpp"
#include "remote_events.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace httplib { class Client; }

struct LiveViewConfig {
    ServerConnection server;
    std::string device = "pigeonator";
    // Frames per second sent while someone watches.
    double fps = 2.0;
    int jpeg_quality = 70;
    // How long the server may hold the "is anyone watching?" request.
    std::chrono::seconds wait_timeout{20};
    // Boxes of a confirmed bird stay on the picture this long after its last
    // detection (detection runs a little behind the camera).
    std::chrono::milliseconds box_hold{1500};
    // Longest pause between attempts while the server cannot be reached.
    std::chrono::seconds max_backoff{30};
};

// One confirmed bird on the picture.
struct LiveBox {
    std::string label;
    float confidence = 0.0f;
    cv::Rect box;
    Timestamp seen;
};

/**
 * LiveView - sends the camera picture to the birdhub server while someone
 * has its Live page open.
 *
 * While nobody watches it keeps one request waiting at the server:
 *   GET  {server}/live/wait?timeout=N   -> {"watching": bool}
 * The server answers as soon as a viewer opens the page (or after N seconds
 * with false, and LiveView asks again). While someone watches it uploads the
 * newest frame, at most `fps` times a second:
 *   POST {server}/live/frame            multipart: frame (JPEG), meta (JSON)
 *                                       -> {"watching": bool}
 * and goes back to waiting when the reply says nobody watches any more.
 *
 * meta holds the device, the frame time and size, and the boxes of the birds
 * the detector has confirmed, so the page can draw them over the picture.
 *
 * Everything runs on its own thread; frames are encoded only while someone
 * watches. A server that cannot be reached is retried with growing pauses.
 */
class LiveView : public Subscriber {
public:
    enum class Reply { watching, not_watching, failed };

    LiveView(LiveViewConfig config, std::shared_ptr<ImageStore> image_store);
    ~LiveView() override;

    std::set<EventType> listening_to() override;
    void start() override;
    void stop() override;
    void set_event_queue(std::shared_ptr<EventQueue> event_queue) override;
    void notify(std::shared_ptr<Event> event) override;

    // The meta JSON sent with a frame taken at `frame_time`; exposed for tests.
    nlohmann::json build_meta(Timestamp frame_time, cv::Size size);
    // Frames sent since start(); for tests.
    uint64_t frames_sent() const { return sent; }

private:
    void run();
    Reply wait_for_viewer();
    Reply send_frame();
    std::unique_ptr<httplib::Client> make_client(std::chrono::seconds read_timeout);
    Reply call(const std::function<Reply(httplib::Client&, const std::string&)>& request,
               std::chrono::seconds read_timeout);
    // Sleeps until `deadline` or stop(); returns false when stopping.
    bool sleep_until(std::chrono::steady_clock::time_point deadline);

    LiveViewConfig config;
    std::shared_ptr<ImageStore> image_store;
    std::shared_ptr<EventQueue> event_queue;

    std::mutex state_mutex;
    std::optional<Timestamp> newest_frame;
    std::optional<Timestamp> last_sent_frame;
    std::deque<LiveBox> boxes;

    std::thread worker;
    std::atomic<bool> running{false};
    std::atomic<uint64_t> sent{0};
    std::mutex wake_mutex;
    std::condition_variable wake;
    bool stopping = false;
    // The request in flight, so stop() can abort a waiting one.
    std::mutex client_mutex;
    httplib::Client* active_client = nullptr;
};
