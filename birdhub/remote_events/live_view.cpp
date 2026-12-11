#include "live_view.hpp"
#include "logger.hpp"

#include <httplib.h>

#include <algorithm>

using json = nlohmann::json;

LiveView::LiveView(LiveViewConfig config, std::shared_ptr<ImageStore> image_store)
    : config(std::move(config)), image_store(std::move(image_store)) {}

LiveView::~LiveView() {
    stop();
}

std::set<EventType> LiveView::listening_to() {
    return {EventType::NEW_FRAME, EventType::DETECTION};
}

void LiveView::set_event_queue(std::shared_ptr<EventQueue> queue) {
    event_queue = std::move(queue);
}

void LiveView::notify(std::shared_ptr<Event> event) {
    std::lock_guard<std::mutex> lock(state_mutex);
    if (event->type == EventType::NEW_FRAME) {
        newest_frame = event->get_timestamp();
        return;
    }
    if (event->type != EventType::DETECTION) return;
    auto detection_event = std::static_pointer_cast<DetectionEvent>(event);
    for (const auto& detection : detection_event->get_detections()) {
        const auto labels = detection.get_labels();
        const auto confidences = detection.get_confidences();
        const auto rects = detection.get_bounding_boxes();
        if (!labels || !rects) continue;
        for (size_t i = 0; i < rects->size() && i < labels->size(); ++i) {
            LiveBox box;
            box.label = (*labels)[i];
            box.confidence = confidences && i < confidences->size() ? (*confidences)[i] : 0.0f;
            box.box = (*rects)[i];
            box.seen = detection.get_timestamp();
            boxes.push_back(box);
        }
    }
    // A bird is detected on many frames; only a few seconds' worth is needed.
    while (boxes.size() > 200) boxes.pop_front();
}

json LiveView::build_meta(Timestamp frame_time, cv::Size size) {
    json meta = {
        {"device", config.device},
        {"timestamp", timestamp_to_iso8601(frame_time)},
        {"timestamp_ms", frame_time.time_since_epoch().count()},
        {"width", size.width},
        {"height", size.height},
        {"boxes", json::array()},
    };
    std::lock_guard<std::mutex> lock(state_mutex);
    const auto oldest = frame_time - config.box_hold;
    while (!boxes.empty() && boxes.front().seen < oldest) boxes.pop_front();
    // The newest box of each bird: boxes of the same label that overlap are
    // the same bird seen on successive frames.
    std::vector<LiveBox> shown;
    for (auto it = boxes.rbegin(); it != boxes.rend(); ++it) {
        if (it->seen > frame_time) continue;
        const bool same_bird = std::any_of(shown.begin(), shown.end(), [&](const LiveBox& other) {
            return other.label == it->label && (other.box & it->box).area() > 0;
        });
        if (!same_bird) shown.push_back(*it);
    }
    for (const auto& box : shown) {
        meta["boxes"].push_back({
            {"label", box.label},
            {"confidence", box.confidence},
            {"x", box.box.x}, {"y", box.box.y}, {"w", box.box.width}, {"h", box.box.height},
        });
    }
    return meta;
}

void LiveView::start() {
    if (running.exchange(true)) return;
    {
        std::lock_guard<std::mutex> lock(wake_mutex);
        stopping = false;
    }
    sent = 0;
    worker = std::thread(&LiveView::run, this);
}

void LiveView::stop() {
    if (!running.exchange(false)) return;
    {
        std::lock_guard<std::mutex> lock(wake_mutex);
        stopping = true;
    }
    wake.notify_all();
    {
        // Abort a request that is waiting at the server.
        std::lock_guard<std::mutex> lock(client_mutex);
        if (active_client) active_client->stop();
    }
    if (worker.joinable()) worker.join();
}

bool LiveView::sleep_until(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lock(wake_mutex);
    return !wake.wait_until(lock, deadline, [this] { return stopping; });
}

void LiveView::run() {
    bool watching = false;
    std::chrono::seconds backoff{1};
    const auto frame_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / std::max(config.fps, 0.1)));
    auto next_frame = std::chrono::steady_clock::now();

    while (running) {
        Reply reply;
        if (watching) {
            if (!sleep_until(next_frame)) break;
            next_frame = std::max(next_frame + frame_interval, std::chrono::steady_clock::now());
            reply = send_frame();
        } else {
            reply = wait_for_viewer();
        }
        if (!running) break;
        if (reply == Reply::failed) {
            watching = false;
            if (!sleep_until(std::chrono::steady_clock::now() + backoff)) break;
            backoff = std::min(backoff * 2, config.max_backoff);
            continue;
        }
        backoff = std::chrono::seconds{1};
        const bool now_watching = reply == Reply::watching;
        if (now_watching != watching) {
            log_event("INFO", "live_view", now_watching ? "someone is watching, sending frames" : "nobody watching");
            next_frame = std::chrono::steady_clock::now();
        }
        watching = now_watching;
    }
}

std::unique_ptr<httplib::Client> LiveView::make_client(std::chrono::seconds read_timeout) {
    const ServerAddress address = split_server_address(config.server.address);
    auto client = std::make_unique<httplib::Client>(address.scheme_host_port);
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    client->enable_server_certificate_verification(config.server.verify_ssl);
#endif
    if (!config.server.user.empty()) {
        client->set_basic_auth(config.server.user, config.server.password);
    }
    client->set_connection_timeout(5);
    client->set_read_timeout(read_timeout.count());
    client->set_write_timeout(10);
    return client;
}

LiveView::Reply LiveView::call(const std::function<Reply(httplib::Client&, const std::string&)>& request,
                               std::chrono::seconds read_timeout) {
    auto client = make_client(read_timeout);
    {
        std::lock_guard<std::mutex> lock(client_mutex);
        if (!running) return Reply::failed;
        active_client = client.get();
    }
    const Reply reply = request(*client, split_server_address(config.server.address).base_path);
    std::lock_guard<std::mutex> lock(client_mutex);
    active_client = nullptr;
    return reply;
}

static LiveView::Reply watching_from(const httplib::Result& res, const std::string& what) {
    if (!res || res->status >= 400) {
        if (res) {
            log_event("WARNING", "live_view", what + " failed: HTTP " + std::to_string(res->status));
        }
        return LiveView::Reply::failed;
    }
    try {
        return json::parse(res->body).value("watching", false) ? LiveView::Reply::watching
                                                               : LiveView::Reply::not_watching;
    } catch (const json::exception&) {
        log_event("WARNING", "live_view", what + ": the server's reply is not JSON");
        return LiveView::Reply::failed;
    }
}

LiveView::Reply LiveView::wait_for_viewer() {
    const auto timeout = config.wait_timeout;
    return call([&](httplib::Client& client, const std::string& base) {
        auto res = client.Get(base + "/live/wait?timeout=" + std::to_string(timeout.count()));
        return watching_from(res, "waiting for viewers");
    }, timeout + std::chrono::seconds(10));
}

LiveView::Reply LiveView::send_frame() {
    std::optional<Timestamp> frame_time;
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        if (newest_frame && newest_frame != last_sent_frame) frame_time = newest_frame;
    }
    std::optional<cv::Mat> frame = frame_time ? image_store->get(*frame_time) : std::nullopt;
    if (!frame || frame->empty()) {
        // No new frame yet (camera slower than the live view): ask whether
        // anyone is still watching without holding the request.
        return call([&](httplib::Client& client, const std::string& base) {
            auto res = client.Get(base + "/live/wait?timeout=0");
            return watching_from(res, "checking for viewers");
        }, std::chrono::seconds(10));
    }
    std::vector<uchar> jpeg;
    if (!cv::imencode(".jpg", *frame, jpeg, {cv::IMWRITE_JPEG_QUALITY, config.jpeg_quality})) {
        log_event("WARNING", "live_view", "could not encode a frame");
        return Reply::failed;
    }
    const std::string meta = build_meta(*frame_time, frame->size()).dump();
    httplib::MultipartFormDataItems items = {
        {"meta", meta, "", "application/json"},
        {"frame", std::string(jpeg.begin(), jpeg.end()), "frame.jpg", "image/jpeg"},
    };
    const Reply reply = call([&](httplib::Client& client, const std::string& base) {
        auto res = client.Post(base + "/live/frame", items);
        return watching_from(res, "sending a frame");
    }, std::chrono::seconds(10));
    if (reply != Reply::failed) {
        sent++;
        std::lock_guard<std::mutex> lock(state_mutex);
        last_sent_frame = frame_time;
    }
    return reply;
}
