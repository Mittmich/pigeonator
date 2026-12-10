#pragma once

#include "events.hpp"
#include "remote_events.hpp"
#include "system_stats.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

// What the detection pipeline did since the previous sample.
struct PipelineSample {
    uint64_t inferences = 0;
    double inference_total_ms = 0.0;
    double inference_max_ms = 0.0;
    // frames the detector dropped because they were too old
    uint64_t skipped_stale = 0;
    // frames waiting for the detector
    size_t backlog = 0;
};

struct HealthReporterConfig {
    ServerConnection server;
    std::string device = "pigeonator";
    std::string version = "unknown";
    // Time between heartbeats.
    std::chrono::milliseconds interval = std::chrono::seconds(60);
    // The frame rate the camera was asked for; 0 skips the camera check.
    double expected_fps = 0.0;
    // A bottleneck of the same kind is reported at most this often.
    std::chrono::milliseconds bottleneck_repeat = std::chrono::minutes(10);
    // Disk usage is reported for the file system holding this path.
    std::string disk_path = ".";
    // Sent with hello, e.g. model and inference target.
    nlohmann::json hello_details = nlohmann::json::object();
    // Called once per heartbeat; may be empty.
    std::function<PipelineSample()> pipeline_probe;
    // Readers of the machine's state; replaceable in tests.
    std::function<std::optional<system_stats::CpuTimes>()> read_cpu_times = [] { return system_stats::read_cpu_times(); };
    std::function<std::optional<double>()> read_load_1m = [] { return system_stats::read_load_1m(); };
    std::function<std::optional<double>()> read_cpu_temp_c = [] { return system_stats::read_cpu_temp_c(); };
    std::function<std::optional<double>()> read_mem_used_percent = [] { return system_stats::read_mem_used_percent(); };
    std::function<std::optional<uint32_t>()> read_throttled = [] { return system_stats::read_throttled(); };
};

/**
 * HealthReporter - tells the birdhub server how pgn and the Pi are doing.
 *
 * POST {server}/diagnostics/ with event
 *   hello       when started, with version and hello_details
 *   heartbeat   every interval: CPU, load, temperature, memory, disk,
 *               throttling, camera fps, detection time, dropped frames
 *   bottleneck  when detection falls behind the camera, frames are dropped,
 *               the camera is slow or the CPU is throttled
 *   error       report_error()
 *   goodbye     on stop()
 *
 * It subscribes to NEW_FRAME only to count camera frames. Sending happens on
 * its own thread; a server that is down costs a logged line, nothing else.
 */
class HealthReporter : public Subscriber {
public:
    explicit HealthReporter(HealthReporterConfig config);
    ~HealthReporter() override;

    std::set<EventType> listening_to() override;
    void start() override;
    void stop() override;
    void set_event_queue(std::shared_ptr<EventQueue> event_queue) override;
    void notify(std::shared_ptr<Event> event) override;

    // Set before start(): the detectors exist only after the reporter.
    void set_pipeline_probe(std::function<PipelineSample()> probe) { config.pipeline_probe = std::move(probe); }

    // Sends an error message right away (from the calling thread).
    void report_error(const std::string& message);

    // Builds the heartbeat and the bottleneck messages due now; exposed for tests.
    nlohmann::json build_heartbeat(std::vector<nlohmann::json>& bottlenecks);

private:
    void run();
    nlohmann::json base_message(const std::string& event) const;
    void add_system_readings(nlohmann::json& message);
    void send(const nlohmann::json& message);
    void maybe_bottleneck(std::vector<nlohmann::json>& out, const std::string& kind, const std::string& text,
                          const nlohmann::json& readings);

    HealthReporterConfig config;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point last_sample;
    std::optional<system_stats::CpuTimes> last_cpu;
    std::map<std::string, std::chrono::steady_clock::time_point> last_bottleneck;
    std::atomic<uint64_t> frames{0};

    std::thread worker;
    std::mutex wake_mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::atomic<bool> running{false};
    std::shared_ptr<EventQueue> event_queue;
};
