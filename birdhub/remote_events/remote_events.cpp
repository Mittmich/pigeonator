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
#include <spawn.h>
#include <sys/wait.h>

using json = nlohmann::json;

extern char** environ;

// Run a program with an argument list (no shell) and return its exit code,
// or -1 if it could not be started.
static int run_and_wait(const std::vector<std::string>& args) {
    std::vector<char*> argv;
    for (const auto& arg : args) {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    argv.push_back(nullptr);
    pid_t pid = 0;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0) {
        return -1;
    }
    int status = 0;
    if (waitpid(pid, &status, 0) == -1 || !WIFEXITED(status)) {
        return -1;
    }
    return WEXITSTATUS(status);
}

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

    // Use the last detection for the summary (mirrors Python behaviour)
    const auto& last = detections.back();
    auto meta = last.get_meta_data(); // returns std::optional<map>

    std::string detected_class = "unknown";
    // the frame time, as in Python (the detection object is created later)
    std::string detection_ts   = timestamp_to_iso8601(
        last.get_frame_event() ? last.get_frame_event()->get_timestamp() : last.get_timestamp());
    float       mean_confidence = 0.0f;

    if (meta.has_value()) {
        auto& m = meta.value();
        if (m.count("most_likely_object"))  detected_class  = m.at("most_likely_object");
        if (m.count("mean_confidence"))     mean_confidence = std::stof(m.at("mean_confidence"));
    }

    json body = {
        {"detections", json::array({
            {
                {"detected_class",       detected_class},
                {"detection_timestamp",  detection_ts},
                {"confidence",          mean_confidence},
            }
        })}
    };

    post_json({server_address, user, password, verify_ssl}, "/detections/", body.dump(), "EventDispatcher");
}

void EventDispatcher::send_recording_stopped(std::shared_ptr<RecordingStoppedEvent> event) {
    std::string original_file = event->get_recording_file();
    std::string small_file    = original_file + "_small.mp4";

    // Compress with ffmpeg (libx265, 640x320, CRF27), without a shell
    int ret = run_and_wait({"ffmpeg", "-y", "-loglevel", "error", "-i", original_file,
                            "-c:v", "libx265", "-s", "640x320", "-crf", "27", "-c:a", "copy", small_file});
    if (ret != 0) {
        std::cerr << "[EventDispatcher] ffmpeg compression failed for: " << original_file << "\n";
        return;
    }

    std::ifstream f(small_file, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "[EventDispatcher] Could not open compressed file: " << small_file << "\n";
        return;
    }
    std::string file_bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    f.close();

    std::string filename = std::filesystem::path(original_file).filename().string();

    httplib::MultipartFormDataItems items = {
        {"recording_timestamp",     timestamp_to_iso8601(event->get_recording_start()), "", ""},
        {"recording_end_timestamp", timestamp_to_iso8601(event->get_recording_end()),   "", ""},
        {"file", file_bytes, filename, "video/mp4"},
    };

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
    std::filesystem::remove(small_file);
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
