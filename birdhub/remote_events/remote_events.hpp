#pragma once

#include "events.hpp"
#include <string>
#include <set>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <vector>
#include <atomic>

// A birdhub server address split for httplib: "https://host/api" becomes
// {"https://host", "/api"}; without a path, base_path is empty.
struct ServerAddress {
    std::string scheme_host_port;
    std::string base_path;
};
ServerAddress split_server_address(const std::string& address);

struct ServerConnection {
    std::string address;
    std::string user;
    std::string password;
    bool verify_ssl = true;
};

// POST a JSON body to server.address + path. Failures are logged under `who`
// and returned as false; nothing throws.
bool post_json(const ServerConnection& server, const std::string& path, const std::string& body,
               const std::string& who);

// Naive local time ("2026-12-10T11:35:00"), the format the server expects.
std::string timestamp_to_iso8601(const Timestamp& ts);

/**
 * EventDispatcher - sends detection and recording events to a remote HTTP server.
 *
 * Implements Subscriber so it can be wired directly into VideoEventManager.
 * All HTTP calls happen in a dedicated background thread (non-blocking for callers).
 *
 * Endpoints:
 *   POST {server}/detections/   — on DETECTION
 *   POST {server}/recordings/   — on RECORDING_STOPPED
 *   POST {server}/effectorAction/ — on EFFECTOR_ACTION
 *
 * Optional HTTP Basic Auth and SSL verification control.
 */
class EventDispatcher : public Subscriber {
public:
    EventDispatcher(
        std::string server_address,
        std::string user     = "",
        std::string password = "",
        bool verify_ssl      = true
    );
    ~EventDispatcher() override;

    // Subscriber interface
    std::set<EventType> listening_to() override;
    void start() override;
    void stop() override;
    void set_event_queue(std::shared_ptr<EventQueue> event_queue) override;
    void notify(std::shared_ptr<Event> event) override;

private:
    void worker_loop();
    void dispatch(std::shared_ptr<Event> event);
    void send_detection(std::shared_ptr<DetectionEvent> event);
    void send_recording_stopped(std::shared_ptr<RecordingStoppedEvent> event);
    void send_effector_action(std::shared_ptr<EffectorActionEvent> event);

    std::string server_address;
    std::string user;
    std::string password;
    bool verify_ssl;

    // Dispatch queue fed by notify(), drained by the worker thread
    std::queue<std::shared_ptr<Event>> pending;
    std::mutex pending_mutex;
    std::condition_variable pending_cv;

    std::thread worker;
    std::atomic<bool> running{false};

    // Not used for dispatching, kept to satisfy Subscriber interface
    std::shared_ptr<EventQueue> event_queue;
};
