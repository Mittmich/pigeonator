#include "remote_events.hpp"
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <ctime>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using json = nlohmann::json;

// ─── helpers ─────────────────────────────────────────────────────────────────

// Naive local time, like the Python client (datetime.now().strftime): the
// server stores timestamps without a time zone.
std::string timestamp_to_iso8601(const Timestamp& ts) {
    std::time_t t = std::chrono::system_clock::to_time_t(ts);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%dT%H:%M:%S");
    return oss.str();
}

ServerAddress split_server_address(const std::string& address) {
    // httplib::Client takes scheme://host[:port] and ignores any path, so a
    // server behind a prefix (https://example.org/api) needs the path put in
    // front of every request.
    const auto scheme_end = address.find("://");
    const auto host_start = scheme_end == std::string::npos ? 0 : scheme_end + 3;
    const auto path_start = address.find('/', host_start);
    if (path_start == std::string::npos) {
        return {address, ""};
    }
    std::string base_path = address.substr(path_start);
    while (!base_path.empty() && base_path.back() == '/') {
        base_path.pop_back();
    }
    return {address.substr(0, path_start), base_path};
}

// Execute fn(client, base_path); request paths go after base_path.
static bool with_client(const std::string& server_address,
                         const std::string& user,
                         const std::string& password,
                         bool verify_ssl,
                         std::function<bool(httplib::Client&, const std::string&)> fn)
{
    const ServerAddress address = split_server_address(server_address);
    httplib::Client cli(address.scheme_host_port);
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    cli.enable_server_certificate_verification(verify_ssl);
#else
    (void)verify_ssl;
#endif

    if (!user.empty()) {
        cli.set_basic_auth(user, password);
    }
    cli.set_connection_timeout(5);
    cli.set_read_timeout(10);

    return fn(cli, address.base_path);
}

bool post_json(const ServerConnection& server, const std::string& path, const std::string& body,
               const std::string& who) {
    return with_client(server.address, server.user, server.password, server.verify_ssl,
        [&](httplib::Client& cli, const std::string& base) {
            auto res = cli.Post(base + path, body, "application/json");
            if (!res || res->status >= 400) {
                std::cerr << "[" << who << "] POST " << base + path << " failed: "
                          << (res ? std::to_string(res->status) : "no response") << "\n";
                return false;
            }
            return true;
        });
}

// ─── EventDispatcher ─────────────────────────────────────────────────────────

EventDispatcher::EventDispatcher(
    std::string server_address,
    std::string user,
    std::string password,
    bool verify_ssl)
    : server_address(std::move(server_address)),
      user(std::move(user)),
      password(std::move(password)),
      verify_ssl(verify_ssl) {}

EventDispatcher::~EventDispatcher() {
    stop();
}

std::set<EventType> EventDispatcher::listening_to() {
    return {EventType::DETECTION, EventType::RECORDING_STOPPED, EventType::EFFECTOR_ACTION};
}

void EventDispatcher::set_event_queue(std::shared_ptr<EventQueue> eq) {
    event_queue = eq;
}

void EventDispatcher::start() {
    if (running.exchange(true)) return;
    worker = std::thread(&EventDispatcher::worker_loop, this);
}

void EventDispatcher::stop() {
    {
        // Under the lock the worker waits with: otherwise the flag can change
        // between the worker checking it and going to sleep, the notify is
        // lost and join() waits forever.
        std::lock_guard<std::mutex> lock(pending_mutex);
        if (!running.exchange(false)) return;
    }
    pending_cv.notify_all();
    if (worker.joinable()) worker.join();
}

void EventDispatcher::notify(std::shared_ptr<Event> event) {
    {
        std::lock_guard<std::mutex> lock(pending_mutex);
        pending.push(event);
    }
    pending_cv.notify_one();
}

void EventDispatcher::worker_loop() {
    while (running) {
        std::unique_lock<std::mutex> lock(pending_mutex);
        pending_cv.wait(lock, [this] { return !pending.empty() || !running; });

        while (!pending.empty()) {
            auto event = pending.front();
            pending.pop();
            lock.unlock();
            dispatch(event);
            lock.lock();
        }
    }
}

void EventDispatcher::dispatch(std::shared_ptr<Event> event) {
    switch (event->type) {
        case EventType::DETECTION:
            send_detection(std::static_pointer_cast<DetectionEvent>(event));
            break;
        case EventType::RECORDING_STOPPED:
            send_recording_stopped(std::static_pointer_cast<RecordingStoppedEvent>(event));
            break;
        case EventType::EFFECTOR_ACTION:
            send_effector_action(std::static_pointer_cast<EffectorActionEvent>(event));
            break;
        default:
            break;
    }
}

void EventDispatcher::send_detection(std::shared_ptr<DetectionEvent> event) {
    auto detections = event->get_detections();
    if (detections.empty()) return;

    // One row per track in the event: its latest detection (as the Python
    // version sent the event's last one), with the track's id, so the server
    // can count tracks (bird visits) rather than detections. Detections
    // without a track id share one row.
    std::vector<std::string> order;
    std::map<std::string, const Detection*> latest;
    for (const auto& detection : detections) {
        const auto uuids = detection.get_track_uuids();
        const std::string uuid = uuids && !uuids->empty() ? uuids->front() : std::string();
        if (!latest.count(uuid)) order.push_back(uuid);
        latest[uuid] = &detection;
    }

    json rows = json::array();
    for (const auto& uuid : order) {
        const Detection& detection = *latest.at(uuid);
        auto meta = detection.get_meta_data();
        std::string detected_class = "unknown";
        // the frame time, as in Python (the detection object is created later)
        std::string detection_ts = timestamp_to_iso8601(
            detection.get_frame_event() ? detection.get_frame_event()->get_timestamp() : detection.get_timestamp());
        float mean_confidence = 0.0f;
        if (meta.has_value()) {
            auto& m = meta.value();
            if (m.count("most_likely_object")) detected_class = m.at("most_likely_object");
            if (m.count("mean_confidence")) mean_confidence = std::stof(m.at("mean_confidence"));
        }
        json row = {
            {"detected_class", detected_class},
            {"detection_timestamp", detection_ts},
            {"confidence", mean_confidence},
        };
        if (!uuid.empty()) row["track_uuid"] = uuid;
        rows.push_back(row);
    }

    json body = {{"detections", rows}};
    post_json({server_address, user, password, verify_ssl}, "/detections/", body.dump(), "EventDispatcher");
}

void EventDispatcher::send_recording_stopped(std::shared_ptr<RecordingStoppedEvent> event) {
    // The recorder writes small H.264 videos that browsers play: upload as is.
    const std::string recording_file = event->get_recording_file();
    std::ifstream f(recording_file, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[EventDispatcher] Could not open recording: " << recording_file << "\n";
        return;
    }
    std::string file_bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    f.close();

    std::string filename = std::filesystem::path(recording_file).filename().string();

    httplib::MultipartFormDataItems items = {
        {"recording_timestamp",     timestamp_to_iso8601(event->get_recording_start()), "", ""},
        {"recording_end_timestamp", timestamp_to_iso8601(event->get_recording_end()),   "", ""},
        {"file", file_bytes, filename, "video/mp4"},
    };
    // Review mode: what the system decided about this video.
    const auto meta = event->get_meta_data();
    if (auto it = meta.find("review_meta"); it != meta.end()) {
        items.push_back({"review_meta", it->second, "", ""});
    }

    bool ok = with_client(server_address, user, password, verify_ssl,
                          [&](httplib::Client& cli, const std::string& base) {
        auto res = cli.Post(base + "/recordings/", items);
        if (!res || res->status >= 400) {
            std::cerr << "[EventDispatcher] POST " << base << "/recordings/ failed: "
                      << (res ? std::to_string(res->status) : "no response") << "\n";
            return false;
        }
        return true;
    });
    (void)ok;
}

void EventDispatcher::send_effector_action(std::shared_ptr<EffectorActionEvent> event) {
    auto meta = event->get_meta_data();
    Timestamp detection_time = event->get_timestamp();
    if (auto it = meta.find("detection_timestamp_ms"); it != meta.end()) {
        detection_time = Timestamp(std::chrono::milliseconds(std::stoll(it->second)));
    }
    json body = {
        {"action", event->get_action()},
        // the server's schema takes the metadata as a string
        {"action_metadata", json(meta).dump()},
        {"detection_timestamp", timestamp_to_iso8601(detection_time)},
        {"action_timestamp", timestamp_to_iso8601(event->get_timestamp())},
    };
    post_json({server_address, user, password, verify_ssl}, "/effectorAction/", body.dump(), "EventDispatcher");
}
