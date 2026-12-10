#include "doctest/doctest.h"
#include "health_reporter.hpp"
#include "remote_events.hpp"
#include "system_stats.hpp"
#include "timestamp_utils.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

using json = nlohmann::json;

namespace {

std::string write_fixture(const std::string& name, const std::string& content) {
    auto path = std::filesystem::temp_directory_path() / ("pgn_health_" + name);
    std::ofstream(path) << content;
    return path.string();
}

// Readings that do not depend on the machine running the tests.
HealthReporterConfig fixed_config() {
    HealthReporterConfig config;
    config.device = "test-pi";
    config.version = "test";
    config.expected_fps = 10.0;
    int cpu_calls = 0;
    config.read_cpu_times = [cpu_calls]() mutable -> std::optional<system_stats::CpuTimes> {
        // 25 % busy between consecutive samples
        cpu_calls++;
        return system_stats::CpuTimes{static_cast<uint64_t>(25 * cpu_calls), static_cast<uint64_t>(100 * cpu_calls)};
    };
    config.read_load_1m = [] { return std::optional<double>(1.5); };
    config.read_cpu_temp_c = [] { return std::optional<double>(61.2); };
    config.read_mem_used_percent = [] { return std::optional<double>(40.0); };
    config.read_throttled = [] { return std::optional<uint32_t>(0xE0000); };
    return config;
}

// A local server that collects the JSON bodies posted to `path`.
struct CollectingServer {
    httplib::Server server;
    std::mutex mutex;
    std::condition_variable received;
    std::vector<json> bodies;
    std::thread thread;
    int port = 0;

    explicit CollectingServer(const std::string& path) {
        server.Post(path, [this](const httplib::Request& req, httplib::Response& res) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                bodies.push_back(json::parse(req.body));
            }
            received.notify_all();
            res.set_content("{}", "application/json");
        });
        port = server.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { server.listen_after_bind(); });
    }
    ~CollectingServer() {
        server.stop();
        thread.join();
    }
    std::vector<json> wait_for(size_t count) {
        std::unique_lock<std::mutex> lock(mutex);
        received.wait_for(lock, std::chrono::seconds(5), [&] { return bodies.size() >= count; });
        return bodies;
    }
};

}  // namespace

TEST_CASE("split_server_address separates the path httplib would drop") {
    CHECK(split_server_address("https://birdhub.example.org/api").scheme_host_port == "https://birdhub.example.org");
    CHECK(split_server_address("https://birdhub.example.org/api").base_path == "/api");
    CHECK(split_server_address("https://birdhub.example.org/api/").base_path == "/api");
    CHECK(split_server_address("http://127.0.0.1:8000").scheme_host_port == "http://127.0.0.1:8000");
    CHECK(split_server_address("http://127.0.0.1:8000").base_path == "");
    CHECK(split_server_address("http://127.0.0.1:8000/").base_path == "");
}

TEST_CASE("system_stats reads the Linux files") {
    auto stat = write_fixture("stat", "cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\n");
    auto times = system_stats::read_cpu_times(stat);
    REQUIRE(times.has_value());
    CHECK(times->total == 1000);
    CHECK(times->busy == 150);  // idle and iowait do not count
    auto later = system_stats::CpuTimes{times->busy + 300, times->total + 400};
    CHECK(system_stats::cpu_percent(*times, later).value() == doctest::Approx(75.0));
    CHECK_FALSE(system_stats::cpu_percent(later, *times).has_value());

    CHECK(system_stats::read_load_1m(write_fixture("loadavg", "2.31 1.20 0.80 3/400 1234\n")).value() == doctest::Approx(2.31));
    CHECK(system_stats::read_cpu_temp_c(write_fixture("temp", "61234\n")).value() == doctest::Approx(61.234));
    CHECK(system_stats::read_mem_used_percent(write_fixture("meminfo",
        "MemTotal:        8000000 kB\nMemFree:  1000000 kB\nMemAvailable:    6000000 kB\n")).value() == doctest::Approx(25.0));
    CHECK_FALSE(system_stats::read_load_1m("/nonexistent/loadavg").has_value());
    auto disk = system_stats::disk_used_percent(std::filesystem::temp_directory_path().string());
    REQUIRE(disk.has_value());
    CHECK(*disk >= 0.0);
    CHECK(*disk <= 100.0);
}

TEST_CASE("system_stats parses vcgencmd get_throttled") {
    CHECK(system_stats::parse_throttled("throttled=0xe0008\n").value() == 0xE0008u);
    CHECK(system_stats::parse_throttled("throttled=0x0\n").value() == 0u);
    CHECK_FALSE(system_stats::parse_throttled("command not found").has_value());
    CHECK(system_stats::throttled_now(0xE0008));
    CHECK_FALSE(system_stats::throttled_now(0xE0000));
}

TEST_CASE("HealthReporter heartbeat carries the readings") {
    auto config = fixed_config();
    config.pipeline_probe = [] {
        PipelineSample sample;
        sample.inferences = 4;
        sample.inference_total_ms = 280.0;
        sample.inference_max_ms = 90.0;
        return sample;
    };
    config.expected_fps = 0.0;  // not started, so no meaningful frame rate
    // Not started: build_heartbeat is called directly, without the worker thread.
    HealthReporter reporter(config);
    for (int i = 0; i < 30; ++i) {
        reporter.notify(std::make_shared<FrameEvent>(test_now(), std::nullopt));
    }
    std::vector<json> bottlenecks;
    reporter.build_heartbeat(bottlenecks);  // first CPU sample
    for (int i = 0; i < 30; ++i) {
        reporter.notify(std::make_shared<FrameEvent>(test_now(), std::nullopt));
    }
    json heartbeat = reporter.build_heartbeat(bottlenecks);

    CHECK(heartbeat["event"] == "heartbeat");
    CHECK(heartbeat["device"] == "test-pi");
    CHECK(heartbeat["cpu_percent"].get<double>() == doctest::Approx(25.0));
    CHECK(heartbeat["cpu_temp_c"].get<double>() == doctest::Approx(61.2));
    CHECK(heartbeat["throttled"] == 0xE0000);
    CHECK(heartbeat["inference_ms"].get<double>() == doctest::Approx(70.0));
    CHECK(heartbeat["details"]["frames"] == 30);
    CHECK(heartbeat["details"]["inference_max_ms"].get<double>() == doctest::Approx(90.0));
    CHECK(heartbeat["capture_fps"].get<double>() > 0.0);
    // throttling only since boot, no backlog: nothing to report
    CHECK(bottlenecks.empty());
}

TEST_CASE("HealthReporter reports bottlenecks once per repeat period") {
    auto config = fixed_config();
    config.read_throttled = [] { return std::optional<uint32_t>(0x4); };  // throttled now
    config.pipeline_probe = [] {
        PipelineSample sample;
        sample.backlog = 120;       // 12 s at 10 fps
        sample.skipped_stale = 7;
        return sample;
    };
    HealthReporter reporter(config);
    std::vector<json> bottlenecks;
    reporter.build_heartbeat(bottlenecks);

    std::vector<std::string> messages;
    for (const auto& b : bottlenecks) {
        CHECK(b["event"] == "bottleneck");
        messages.push_back(b["message"]);
    }
    auto has = [&](const std::string& text) {
        return std::any_of(messages.begin(), messages.end(),
                           [&](const std::string& m) { return m.find(text) != std::string::npos; });
    };
    CHECK(has("detection is 12 s behind the camera (120 frames waiting)"));
    CHECK(has("7 frames dropped"));
    CHECK(has("CPU limited now: throttled"));
    CHECK(has("camera delivers 0.0 fps"));

    std::vector<json> again;
    reporter.build_heartbeat(again);
    CHECK(again.empty());
}

TEST_CASE("HealthReporter sends hello, heartbeats and goodbye under the server's base path") {
    CollectingServer server("/api/diagnostics/");
    auto config = fixed_config();
    config.server.address = "http://127.0.0.1:" + std::to_string(server.port) + "/api";
    config.interval = std::chrono::milliseconds(100);
    config.hello_details = {{"model", "bh_v4_320.onnx"}};
    HealthReporter reporter(config);
    reporter.start();
    server.wait_for(2);  // hello and at least one heartbeat
    reporter.report_error("camera lost");
    reporter.stop();
    auto bodies = server.wait_for(4);

    REQUIRE(bodies.size() >= 4);
    CHECK(bodies.front()["event"] == "hello");
    CHECK(bodies.front()["details"]["model"] == "bh_v4_320.onnx");
    CHECK(bodies[1]["event"] == "heartbeat");
    CHECK(std::any_of(bodies.begin(), bodies.end(), [](const json& b) {
        return b["event"] == "error" && b["message"] == "camera lost";
    }));
    CHECK(bodies.back()["event"] == "goodbye");
    for (const auto& body : bodies) {
        CHECK(body["device"] == "test-pi");
        // naive local time, as the server expects
        CHECK(body["timestamp"].get<std::string>().size() == 19);
    }
}

TEST_CASE("EventDispatcher posts under the server's base path") {
    CollectingServer server("/api/effectorAction/");
    EventDispatcher dispatcher("http://127.0.0.1:" + std::to_string(server.port) + "/api/");
    dispatcher.start();
    std::map<std::string, std::string> meta{{"triggered_class", "Pigeon"}};
    dispatcher.notify(std::make_shared<EffectorActionEvent>(test_now(), "effect_activated", meta));
    auto bodies = server.wait_for(1);
    dispatcher.stop();
    REQUIRE(bodies.size() == 1);
    CHECK(bodies[0]["action"] == "effect_activated");
}
