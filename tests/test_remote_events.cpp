#include "doctest/doctest.h"
#include "remote_events.hpp"
#include "events.hpp"
#include "timestamp_utils.hpp"
#include <memory>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <queue>
#include <fstream>
#include <filesystem>

// Helper: build a DetectionEvent with metadata
static std::shared_ptr<DetectionEvent> make_detection_with_meta(
    const std::string& label, float confidence)
{
    auto ts = test_now();
    auto frame_event  = std::make_shared<FrameEvent>(ts, std::nullopt);
    std::map<std::string, std::string> meta{
        {"most_likely_object", label},
        {"mean_confidence",    std::to_string(confidence)},
    };
    Detection det(ts, frame_event,
        std::vector<std::string>{label},
        std::vector<float>{confidence},
        std::nullopt, std::nullopt, meta);
    return std::make_shared<DetectionEvent>(ts, std::vector<Detection>{det});
}

// Helper: build an EffectorActionEvent
static std::shared_ptr<EffectorActionEvent> make_effector_event(const std::string& action) {
    std::map<std::string, std::string> meta{{"triggered_class", "Pigeon"}};
    return std::make_shared<EffectorActionEvent>(test_now(), action, meta);
}

TEST_CASE("EventDispatcher: listens to DETECTION, RECORDING_STOPPED and EFFECTOR_ACTION") {
    EventDispatcher dispatcher("http://localhost:1");
    auto listening = dispatcher.listening_to();
    CHECK(listening.count(EventType::DETECTION)         == 1);
    CHECK(listening.count(EventType::RECORDING_STOPPED) == 1);
    CHECK(listening.count(EventType::EFFECTOR_ACTION)   == 1);
    CHECK(listening.size() == 3);
}

TEST_CASE("EventDispatcher: start and stop without requests") {
    EventDispatcher dispatcher("http://localhost:1");
    dispatcher.start();
    dispatcher.stop();
    // No assertion — just must not deadlock or crash
}

TEST_CASE("EventDispatcher: notify enqueues events without blocking") {
    // unreachable server - HTTP errors are logged but must not throw or block
    EventDispatcher dispatcher("http://localhost:19999");
    dispatcher.start();

    auto det_event = make_detection_with_meta("Pigeon", 0.9f);

    // notify() must return immediately (event is queued, not sent inline)
    dispatcher.notify(det_event);

    dispatcher.stop();
}

TEST_CASE("EventDispatcher: ignores NEW_FRAME events") {
    EventDispatcher dispatcher("http://localhost:19999");
    dispatcher.start();

    auto ts    = test_now();
    auto frame = std::make_shared<FrameEvent>(ts, std::nullopt);
    // NEW_FRAME is not in listening_to(), so VideoEventManager won't call notify().
    // Verify listening_to() does not include NEW_FRAME.
    CHECK(dispatcher.listening_to().count(EventType::NEW_FRAME) == 0);

    dispatcher.stop();
}

TEST_CASE("EventDispatcher: set_event_queue does not throw") {
    EventDispatcher dispatcher("http://localhost:1");
    auto q = std::make_shared<EventQueue>();
    dispatcher.set_event_queue(q);
    // Nothing to assert — interface satisfied
}

TEST_CASE("EventDispatcher: posts effector actions in the server's format") {
    httplib::Server server;
    std::mutex mutex;
    std::condition_variable received_cv;
    std::string received_body;
    server.Post("/effectorAction/", [&](const httplib::Request& req, httplib::Response& res) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            received_body = req.body;
        }
        received_cv.notify_all();
        res.set_content("{}", "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread server_thread([&] { server.listen_after_bind(); });

    EventDispatcher dispatcher("http://127.0.0.1:" + std::to_string(port));
    dispatcher.start();
    // detection one second before the action, in epoch milliseconds
    Timestamp action_time = test_now();
    Timestamp detection_time = action_time - std::chrono::seconds(1);
    std::map<std::string, std::string> meta{
        {"triggered_class", "Pigeon"},
        {"detection_timestamp_ms", std::to_string(detection_time.time_since_epoch().count())}};
    dispatcher.notify(std::make_shared<EffectorActionEvent>(action_time, "effect_activated", meta));

    std::string body;
    {
        std::unique_lock<std::mutex> lock(mutex);
        received_cv.wait_for(lock, std::chrono::seconds(5), [&] { return !received_body.empty(); });
        body = received_body;
    }
    dispatcher.stop();
    server.stop();
    server_thread.join();

    REQUIRE(!body.empty());
    auto json = nlohmann::json::parse(body);
    CHECK(json["action"] == "effect_activated");
    // EffectorActionPost.action_metadata is a string on the server
    REQUIRE(json["action_metadata"].is_string());
    CHECK(nlohmann::json::parse(json["action_metadata"].get<std::string>())["triggered_class"] == "Pigeon");
    // naive timestamps without zone, detection before action
    std::string detection_ts = json["detection_timestamp"];
    std::string action_ts = json["action_timestamp"];
    CHECK(detection_ts.size() == 19);
    CHECK(detection_ts < action_ts);
}

TEST_CASE("EventDispatcher: posts one detection per track, with the track id") {
    httplib::Server server;
    std::mutex mutex;
    std::condition_variable received_cv;
    std::string received_body;
    server.Post("/detections/", [&](const httplib::Request& req, httplib::Response& res) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            received_body = req.body;
        }
        received_cv.notify_all();
        res.set_content("{}", "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread server_thread([&] { server.listen_after_bind(); });

    EventDispatcher dispatcher("http://127.0.0.1:" + std::to_string(port));
    dispatcher.start();
    auto detection = [](int ms, const std::string& label, float confidence, const std::string& uuid) {
        const Timestamp ts = test_timestamp_offset(ms);
        std::map<std::string, std::string> meta{{"most_likely_object", label},
                                                {"mean_confidence", std::to_string(confidence)}};
        return Detection(ts, std::make_shared<FrameEvent>(ts, std::nullopt), std::vector<std::string>{label},
                         std::vector<float>{confidence}, std::nullopt, std::nullopt, meta,
                         std::vector<std::string>{uuid});
    };
    // Three detections of a crow track, one of a pigeon track.
    dispatcher.notify(std::make_shared<DetectionEvent>(test_timestamp_offset(3), std::vector<Detection>{
        detection(0, "Crow", 0.7f, "track-a"), detection(1, "Pigeon", 0.6f, "track-b"),
        detection(2, "Crow", 0.75f, "track-a"), detection(3, "Crow", 0.8f, "track-a")}));

    std::string body;
    {
        std::unique_lock<std::mutex> lock(mutex);
        received_cv.wait_for(lock, std::chrono::seconds(5), [&] { return !received_body.empty(); });
        body = received_body;
    }
    dispatcher.stop();
    server.stop();
    server_thread.join();

    REQUIRE(!body.empty());
    auto rows = nlohmann::json::parse(body)["detections"];
    REQUIRE(rows.size() == 2);
    CHECK(rows[0]["track_uuid"] == "track-a");
    CHECK(rows[0]["detected_class"] == "Crow");
    CHECK(rows[0]["confidence"].get<double>() == doctest::Approx(0.8));  // the track's latest
    CHECK(rows[1]["track_uuid"] == "track-b");
    CHECK(rows[1]["detected_class"] == "Pigeon");
}

TEST_CASE("EventDispatcher: uploads a recording's review summary with it") {
    httplib::Server server;
    std::mutex mutex;
    std::condition_variable received_cv;
    bool received = false;
    std::string review_meta;
    bool has_file = false;
    server.Post("/recordings/", [&](const httplib::Request& req, httplib::Response& res) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            received = true;
            has_file = req.has_file("file");
            if (req.has_file("review_meta")) review_meta = req.get_file_value("review_meta").content;
        }
        received_cv.notify_all();
        res.set_content("{}", "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread server_thread([&] { server.listen_after_bind(); });

    auto file = std::filesystem::temp_directory_path() / ("review_upload_" + std::to_string(std::rand()) + ".mp4");
    { std::ofstream(file) << "not really a video"; }
    EventDispatcher dispatcher("http://127.0.0.1:" + std::to_string(port));
    dispatcher.start();
    const std::string summary = R"({"trigger":"motion","predicted_positive":false})";
    dispatcher.notify(std::make_shared<RecordingStoppedEvent>(test_now(), test_now(), file.string(),
        std::map<std::string, std::string>{{"review_meta", summary}}));
    {
        std::unique_lock<std::mutex> lock(mutex);
        received_cv.wait_for(lock, std::chrono::seconds(5), [&] { return received; });
    }
    dispatcher.stop();
    server.stop();
    server_thread.join();
    std::filesystem::remove(file);

    REQUIRE(received);
    CHECK(has_file);
    CHECK(review_meta == summary);
}
