#include "doctest/doctest.h"
#include "live_view.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

using json = nlohmann::json;
using namespace std::chrono_literals;

namespace {

// A stand-in for the birdhub server's live endpoints. `watching` is what it
// answers; /live/wait holds the request until someone watches or `hold` ends.
struct FakeLiveServer {
    httplib::Server server;
    std::mutex mutex;
    std::condition_variable changed;
    bool watching = false;
    std::chrono::milliseconds hold{200};
    int waits = 0;
    std::vector<json> metas;
    std::vector<std::string> frames;
    std::thread thread;
    int port = 0;

    FakeLiveServer() {
        server.Get("/api/live/wait", [this](const httplib::Request& req, httplib::Response& res) {
            std::unique_lock<std::mutex> lock(mutex);
            waits++;
            changed.notify_all();
            if (req.get_param_value("timeout") != "0") {
                changed.wait_for(lock, hold, [this] { return watching; });
            }
            res.set_content(json{{"watching", watching}}.dump(), "application/json");
        });
        server.Post("/api/live/frame", [this](const httplib::Request& req, httplib::Response& res) {
            std::lock_guard<std::mutex> lock(mutex);
            metas.push_back(json::parse(req.get_file_value("meta").content));
            frames.push_back(req.get_file_value("frame").content);
            changed.notify_all();
            res.set_content(json{{"watching", watching}}.dump(), "application/json");
        });
        port = server.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { server.listen_after_bind(); });
    }
    ~FakeLiveServer() {
        server.stop();
        thread.join();
    }
    void set_watching(bool value) {
        std::lock_guard<std::mutex> lock(mutex);
        watching = value;
        changed.notify_all();
    }
    template <typename Predicate>
    bool wait_until(Predicate done, std::chrono::milliseconds timeout = 5s) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, timeout, [&] { return done(*this); });
    }
    std::string address() const { return "http://127.0.0.1:" + std::to_string(port) + "/api"; }
};

LiveViewConfig config_for(const FakeLiveServer& server) {
    LiveViewConfig config;
    config.server.address = server.address();
    config.device = "test-pi";
    config.fps = 20.0;
    config.wait_timeout = 1s;
    config.max_backoff = 1s;
    return config;
}

Timestamp at_ms(long long ms) {
    return Timestamp(std::chrono::milliseconds(ms));
}

// Puts a frame in the store and tells the live view about it.
void new_frame(LiveView& live, ImageStore& store, Timestamp ts, cv::Size size = {64, 48}) {
    cv::Mat image(size, CV_8UC3, cv::Scalar(30, 120, 200));
    store.put(ts, image);
    live.notify(std::make_shared<FrameEvent>(ts, std::nullopt));
}

std::shared_ptr<DetectionEvent> bird_at(Timestamp ts, cv::Rect box, const std::string& label = "Pigeon") {
    auto frame = std::make_shared<FrameEvent>(ts, std::nullopt);
    Detection detection(ts, frame, std::vector<std::string>{label}, std::vector<float>{0.87f},
                        std::vector<cv::Rect>{box});
    return std::make_shared<DetectionEvent>(ts, std::vector<Detection>{detection});
}

}  // namespace

TEST_CASE("LiveView sends nothing while nobody watches") {
    FakeLiveServer server;
    auto store = std::make_shared<ImageStore>(10);
    LiveView live(config_for(server), store);
    live.start();
    new_frame(live, *store, at_ms(1000));
    CHECK(server.wait_until([](auto& s) { return s.waits >= 2; }));
    live.stop();
    CHECK(server.frames.empty());
    CHECK(live.frames_sent() == 0);
}

TEST_CASE("LiveView sends frames while someone watches, then stops") {
    FakeLiveServer server;
    server.hold = 5s;
    auto store = std::make_shared<ImageStore>(50);
    LiveView live(config_for(server), store);
    live.start();
    CHECK(server.wait_until([](auto& s) { return s.waits >= 1; }));

    // A viewer opens the page: the held request returns at once.
    long long t = 1000;
    new_frame(live, *store, at_ms(t), {64, 48});
    server.set_watching(true);
    std::thread camera([&] {
        for (int i = 0; i < 20; ++i) {
            std::this_thread::sleep_for(20ms);
            new_frame(live, *store, at_ms(t += 100), {64, 48});
        }
    });
    CHECK(server.wait_until([](auto& s) { return s.frames.size() >= 3; }, 3s));
    camera.join();

    {
        std::lock_guard<std::mutex> lock(server.mutex);
        const json& meta = server.metas.front();
        CHECK(meta["device"] == "test-pi");
        CHECK(meta["width"] == 64);
        CHECK(meta["height"] == 48);
        const cv::Mat decoded = cv::imdecode(
            std::vector<uchar>(server.frames.front().begin(), server.frames.front().end()), cv::IMREAD_COLOR);
        CHECK(decoded.cols == 64);
        CHECK(decoded.rows == 48);
        // Each frame is sent once.
        std::set<long long> times;
        for (const auto& m : server.metas) times.insert(m["timestamp_ms"].get<long long>());
        CHECK(times.size() == server.metas.size());
    }

    // The viewer leaves: the next frame's reply says so and sending stops.
    server.set_watching(false);
    new_frame(live, *store, at_ms(t += 100));
    CHECK(server.wait_until([](auto& s) { return s.waits >= 2; }));
    std::this_thread::sleep_for(150ms);
    const size_t sent = server.frames.size();
    new_frame(live, *store, at_ms(t += 100));
    std::this_thread::sleep_for(200ms);
    CHECK(server.frames.size() == sent);
    live.stop();
}

TEST_CASE("LiveView stops at once while the server holds its request") {
    FakeLiveServer server;
    server.hold = 20s;
    auto store = std::make_shared<ImageStore>(10);
    auto config = config_for(server);
    config.wait_timeout = 20s;
    LiveView live(config, store);
    live.start();
    CHECK(server.wait_until([](auto& s) { return s.waits >= 1; }));
    const auto before = std::chrono::steady_clock::now();
    live.stop();
    CHECK(std::chrono::steady_clock::now() - before < 2s);
    server.set_watching(true);  // release the handler so the server can stop
}

TEST_CASE("LiveView keeps trying when the server cannot be reached") {
    LiveViewConfig config;
    config.server.address = "http://127.0.0.1:9";  // nothing listens there
    config.max_backoff = 1s;
    auto store = std::make_shared<ImageStore>(10);
    LiveView live(config, store);
    live.start();
    std::this_thread::sleep_for(300ms);
    const auto before = std::chrono::steady_clock::now();
    live.stop();
    CHECK(std::chrono::steady_clock::now() - before < 2s);
    CHECK(live.frames_sent() == 0);
}

TEST_CASE("LiveView meta carries the confirmed birds near the frame") {
    LiveViewConfig config;
    config.box_hold = 1500ms;
    LiveView live(config, std::make_shared<ImageStore>(10));

    // The same pigeon on successive frames, a crow elsewhere, and an old bird.
    live.notify(bird_at(at_ms(5000), {10, 10, 20, 20}));
    live.notify(bird_at(at_ms(9200), {12, 11, 20, 20}));
    live.notify(bird_at(at_ms(9500), {14, 12, 20, 20}));
    live.notify(bird_at(at_ms(9400), {50, 30, 10, 10}, "Crow"));

    json meta = live.build_meta(at_ms(10000), {640, 480});
    CHECK(meta["width"] == 640);
    REQUIRE(meta["boxes"].size() == 2);
    json pigeon = meta["boxes"][0]["label"] == "Pigeon" ? meta["boxes"][0] : meta["boxes"][1];
    CHECK(pigeon["x"] == 14);  // the newest box of that bird
    CHECK(pigeon["confidence"].get<double>() == doctest::Approx(0.87));

    // Later, all of them are too old to show.
    CHECK(live.build_meta(at_ms(12000), {640, 480})["boxes"].empty());
}
