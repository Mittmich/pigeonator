#include "health_reporter.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>

using json = nlohmann::json;

namespace {

template <typename T>
json or_null(const std::optional<T>& value) {
    return value.has_value() ? json(*value) : json(nullptr);
}

std::string throttled_text(uint32_t mask) {
    static const std::pair<uint32_t, const char*> bits[] = {
        {0x1, "under-voltage"},
        {0x2, "ARM frequency capped"},
        {0x4, "throttled"},
        {0x8, "soft temperature limit"},
    };
    std::string text;
    for (const auto& [bit, name] : bits) {
        if (mask & bit) {
            text += text.empty() ? name : std::string(", ") + name;
        }
    }
    return text;
}

std::string fixed(double value, int digits) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(digits) << value;
    return out.str();
}

}  // namespace

HealthReporter::HealthReporter(HealthReporterConfig config) : config(std::move(config)) {}

HealthReporter::~HealthReporter() {
    stop();
}

std::set<EventType> HealthReporter::listening_to() {
    return {EventType::NEW_FRAME};
}

void HealthReporter::set_event_queue(std::shared_ptr<EventQueue> queue) {
    event_queue = std::move(queue);
}

void HealthReporter::notify(std::shared_ptr<Event> event) {
    if (event->type == EventType::NEW_FRAME) {
        frames.fetch_add(1, std::memory_order_relaxed);
    }
}

void HealthReporter::start() {
    if (running.exchange(true)) return;
    started = last_sample = std::chrono::steady_clock::now();
    last_cpu = config.read_cpu_times();
    frames = 0;
    {
        std::lock_guard<std::mutex> lock(wake_mutex);
        stopping = false;
    }
    worker = std::thread(&HealthReporter::run, this);
}

void HealthReporter::stop() {
    if (!running.exchange(false)) return;
    {
        std::lock_guard<std::mutex> lock(wake_mutex);
        stopping = true;
    }
    wake.notify_all();
    if (worker.joinable()) worker.join();
    json goodbye = base_message("goodbye");
    goodbye["message"] = "pgn stopped";
    send(goodbye);
}

void HealthReporter::report_error(const std::string& message) {
    json error = base_message("error");
    error["message"] = message.substr(0, 2000);
    send(error);
}

void HealthReporter::run() {
    json hello = base_message("hello");
    hello["message"] = "pgn started";
    hello["details"] = config.hello_details;
    add_system_readings(hello);
    send(hello);

    std::unique_lock<std::mutex> lock(wake_mutex);
    while (!stopping) {
        if (wake.wait_for(lock, config.interval, [this] { return stopping; })) {
            break;
        }
        lock.unlock();
        std::vector<json> bottlenecks;
        json heartbeat = build_heartbeat(bottlenecks);
        send(heartbeat);
        for (const auto& bottleneck : bottlenecks) {
            send(bottleneck);
        }
        lock.lock();
    }
}

json HealthReporter::base_message(const std::string& event) const {
    json message = {
        {"device", config.device},
        {"event", event},
        {"timestamp", timestamp_to_iso8601(now())},
        {"version", config.version},
    };
    if (running || event == "goodbye") {
        message["uptime_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }
    return message;
}

void HealthReporter::add_system_readings(json& message) {
    const auto cpu = config.read_cpu_times();
    if (cpu && last_cpu) {
        message["cpu_percent"] = or_null(system_stats::cpu_percent(*last_cpu, *cpu));
    }
    if (cpu) last_cpu = cpu;
    message["load_1m"] = or_null(config.read_load_1m());
    message["cpu_temp_c"] = or_null(config.read_cpu_temp_c());
    message["mem_used_percent"] = or_null(config.read_mem_used_percent());
    message["disk_used_percent"] = or_null(system_stats::disk_used_percent(config.disk_path));
    message["throttled"] = or_null(config.read_throttled());
}

json HealthReporter::build_heartbeat(std::vector<json>& bottlenecks) {
    const auto sample_time = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(sample_time - last_sample).count();
    last_sample = sample_time;
    const uint64_t frame_count = frames.exchange(0);

    json heartbeat = base_message("heartbeat");
    add_system_readings(heartbeat);
    const double capture_fps = elapsed_s > 0 ? frame_count / elapsed_s : 0.0;
    heartbeat["capture_fps"] = capture_fps;

    PipelineSample pipeline;
    if (config.pipeline_probe) {
        pipeline = config.pipeline_probe();
    }
    heartbeat["inference_ms"] = pipeline.inferences > 0
        ? json(pipeline.inference_total_ms / pipeline.inferences) : json(nullptr);
    heartbeat["dropped_frames"] = pipeline.skipped_stale;
    heartbeat["details"] = {
        {"frames", frame_count},
        {"inferences", pipeline.inferences},
        {"inference_max_ms", pipeline.inference_max_ms},
        {"detector_backlog", pipeline.backlog},
    };

    // Bottlenecks, each with the readings that show it.
    const double fps = config.expected_fps;
    if (fps > 0 && pipeline.backlog > fps * 5) {
        maybe_bottleneck(bottlenecks, "backlog",
            "detection is " + fixed(pipeline.backlog / fps, 0) + " s behind the camera (" +
                std::to_string(pipeline.backlog) + " frames waiting)",
            {{"detector_backlog", pipeline.backlog}});
    }
    if (pipeline.skipped_stale > 0) {
        maybe_bottleneck(bottlenecks, "stale",
            std::to_string(pipeline.skipped_stale) + " frames dropped: detection fell too far behind",
            {{"dropped_frames", pipeline.skipped_stale}});
    }
    if (fps > 0 && capture_fps < fps * 0.5) {
        maybe_bottleneck(bottlenecks, "camera",
            "camera delivers " + fixed(capture_fps, 1) + " fps, " + fixed(fps, 0) + " fps requested",
            {{"capture_fps", capture_fps}});
    }
    if (heartbeat["throttled"].is_number() && system_stats::throttled_now(heartbeat["throttled"].get<uint32_t>())) {
        const auto mask = heartbeat["throttled"].get<uint32_t>();
        maybe_bottleneck(bottlenecks, "throttled", "CPU limited now: " + throttled_text(mask),
            {{"throttled", mask}, {"cpu_temp_c", heartbeat["cpu_temp_c"]}});
    }
    return heartbeat;
}

void HealthReporter::maybe_bottleneck(std::vector<json>& out, const std::string& kind, const std::string& text,
                                      const json& readings) {
    const auto now_steady = std::chrono::steady_clock::now();
    auto last = last_bottleneck.find(kind);
    if (last != last_bottleneck.end() && now_steady - last->second < config.bottleneck_repeat) {
        return;
    }
    last_bottleneck[kind] = now_steady;
    json message = base_message("bottleneck");
    message["message"] = text;
    message.update(readings);
    out.push_back(message);
}

void HealthReporter::send(const json& message) {
    post_json(config.server, "/diagnostics/", message.dump(), "HealthReporter");
}
