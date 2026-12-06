#include "orchestration.hpp"
#include "logger.hpp"
#include <iostream>
#include <signal.h>
#include <atomic>


// Global signal flag for graceful shutdown
std::atomic<bool> g_shutdown_requested{false};


void VideoEventManager::add_subscriber(std::shared_ptr<Subscriber> subscriber) {
    this->subscribers.push_back(subscriber);
    subscriber->set_event_queue(this->event_queue);
}

void VideoEventManager::dispatch(const std::shared_ptr<Event>& event) {
    for (auto &subscriber : this->subscribers) {
        auto listening = subscriber->listening_to();
        if (listening.count(event->type) > 0) {
            subscriber->notify(event);
        }
    }
}

void VideoEventManager::log_event_summary(const std::shared_ptr<Event>& event) {
    // structured logging (mirrors Python orchestration)
    if (event->type == EventType::DETECTION) {
        auto det = std::static_pointer_cast<DetectionEvent>(event);
        auto detections = det->get_detections();
        if (!detections.empty()) {
            auto& last = detections.back();
            std::string info;
            if (last.get_labels() && !last.get_labels().value().empty()) {
                info += "class=" + last.get_labels().value().front();
            }
            if (last.get_confidences() && !last.get_confidences().value().empty()) {
                info += " confidence=" + std::to_string(last.get_confidences().value().front());
            }
            log_event("INFO", "detection", info);
        }
    } else if (event->type == EventType::EFFECTOR_ACTION) {
        auto eff = std::static_pointer_cast<EffectorActionEvent>(event);
        std::string info = "action=" + eff->get_action();
        for (const auto& [k, v] : eff->get_meta_data()) {
            info += " " + k + "=" + v;
        }
        log_event("INFO", "effect_activated", info);
    }
}

void VideoEventManager::run() {
    this->run_active = true;
    this->running = true;
    this->stream.register_frame_queue(this->frame_queue);
    this->stream.start();
    for (auto &subscriber : this->subscribers) {
        subscriber->start();
    }

    while (this->running && !g_shutdown_requested) {
        // Events from subscribers are rare; handle all that are pending first.
        while (auto event = this->event_queue->try_pop()) {
            log_event_summary(event.value());
            dispatch(event.value());
        }
        // Then wait (briefly, so new events are not delayed) for the next frame.
        if (auto frame_event = this->frame_queue->wait_pop_for(std::chrono::milliseconds(5))) {
            dispatch(frame_event.value());
        }
    }

    shutdown();
    this->run_active = false;
}

void VideoEventManager::stop() {
    // Only request the stop; the thread inside run() performs the shutdown
    // so that subscribers are never notified from two threads at once.
    this->running = false;
    if (!this->run_active) {
        shutdown();
    }
}

void VideoEventManager::shutdown() {
    std::lock_guard<std::mutex> lock(this->shutdown_mutex);
    if (this->shut_down) {
        return;
    }
    this->shut_down = true;
    this->stream.stop();
    // Stop frame consumers (detectors, recorders) first: they may still emit
    // events while finishing, e.g. a RecordingStoppedEvent.
    for (auto &subscriber : this->subscribers) {
        if (subscriber->listening_to().count(EventType::NEW_FRAME) > 0) {
            subscriber->stop();
        }
    }
    // Hand those last events to the subscribers that are still running.
    while (auto event = this->event_queue->try_pop()) {
        log_event_summary(event.value());
        for (auto &subscriber : this->subscribers) {
            auto listening = subscriber->listening_to();
            if (listening.count(EventType::NEW_FRAME) == 0 && listening.count(event.value()->type) > 0) {
                subscriber->notify(event.value());
            }
        }
    }
    for (auto &subscriber : this->subscribers) {
        if (subscriber->listening_to().count(EventType::NEW_FRAME) == 0) {
            subscriber->stop();
        }
    }
}

VideoEventManager::VideoEventManager(Stream &stream) : stream(stream) {
    this->event_queue = std::make_shared<EventQueue>();
    this->frame_queue = std::make_shared<FrameQueue>();
}

VideoEventManager::~VideoEventManager() {
    this->stop();
}

// Signal handling methods
void VideoEventManager::setup_signal_handlers() {
    struct sigaction sa;
    sa.sa_handler = VideoEventManager::signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;

    // Register handler for SIGTERM and SIGINT
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
}

void VideoEventManager::signal_handler(int) {
    // Only async-signal-safe work here: set the flag that run() polls.
    g_shutdown_requested = true;
}
