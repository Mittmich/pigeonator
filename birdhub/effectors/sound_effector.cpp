#include "sound_effector.hpp"
#include <algorithm>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <iostream>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>

extern char** environ;

namespace {
// Start a program with an argument list (no shell, so file names are never
// interpreted) and reap it in the background. Returns false if it could not
// be started.
bool spawn_detached(const std::vector<std::string>& argv_strings) {
    std::vector<char*> argv;
    for (const auto& arg : argv_strings) {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    argv.push_back(nullptr);
    pid_t pid = 0;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0) {
        return false;
    }
    std::thread([pid]() {
        int status = 0;
        waitpid(pid, &status, 0);
    }).detach();
    return true;
}

// Run a program to completion, discarding its output.
void run_quietly(const std::vector<std::string>& argv_strings) {
    std::vector<char*> argv;
    for (const auto& arg : argv_strings) {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    pid_t pid = 0;
    if (posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ) == 0) {
        int status = 0;
        waitpid(pid, &status, 0);
    }
    posix_spawn_file_actions_destroy(&actions);
}
}

SoundEffector::SoundEffector(
    std::vector<std::string> target_classes,
    SoundEffectorConfig config,
    std::chrono::seconds cooldown)
    : Effector(std::move(target_classes), cooldown),
      config(std::move(config)) {
    if (this->config.alsa_volume_controls.empty()) {
        this->config.alsa_volume_controls = {{"Master", this->config.volume}, {"Channels", 100}};
    }
#ifndef __APPLE__
    // Process-wide, like the Python version; an explicit setting wins.
    setenv("SDL_AUDIODRIVER", this->config.audio_driver.c_str(), 0);
    if (this->config.set_hardware_volume) {
        apply_hardware_volume();
    }
#endif
}

SoundEffector::SoundEffector(
    std::vector<std::string> target_classes,
    std::string sound_file,
    std::chrono::seconds cooldown)
    : SoundEffector(std::move(target_classes),
                    SoundEffectorConfig{std::move(sound_file)},
                    cooldown) {}

void SoundEffector::apply_hardware_volume() const {
    for (const auto& [control, percent] : config.alsa_volume_controls) {
        const int clamped = std::clamp(percent, 0, 100);
        // Missing amixer (e.g. on a dev machine) is not an error.
        run_quietly({"amixer", "-c", config.alsa_card, "sset", control, std::to_string(clamped) + "%"});
    }
}

std::vector<std::string> SoundEffector::player_command() const {
#ifdef __APPLE__
    return {"afplay", config.sound_file};
#else
    // ffplay decodes mp3/wav/ogg; downmixing to mono sends the same signal
    // to every speaker (Python: pygame.mixer.init(channels=1)).
    // Played straight to the ALSA card: started from cron, pgn has no
    // session to reach PipeWire through, and SDL then opens no device at all
    // ("audio open failed"), silently. plughw converts the sample rate.
    const bool numeric = !config.alsa_card.empty() &&
        config.alsa_card.find_first_not_of("0123456789") == std::string::npos;
    const std::string device = numeric ? "plughw:" + config.alsa_card : "plughw:CARD=" + config.alsa_card;
    return {"env", "SDL_AUDIODRIVER=alsa", "AUDIODEV=" + device,
            "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
            "-af", "aformat=channel_layouts=mono", config.sound_file};
#endif
}

void SoundEffector::trigger(const Detection& detection) {
    auto labels_opt = detection.get_labels();
    std::string label = (labels_opt.has_value() && !labels_opt->empty())
                        ? labels_opt->front()
                        : "unknown";

#ifndef __APPLE__
    // Again before every sound, as the Python version did: something else
    // (another program, a PipeWire restart) may have changed the mixer since
    // start-up. amixer takes a few milliseconds.
    if (config.set_hardware_volume) {
        apply_hardware_volume();
    }
#endif
    // Started in the background so the event loop is never blocked.
    if (!spawn_detached(player_command())) {
        std::cerr << "[SoundEffector] could not start " << player_command().front() << std::endl;
    }

    // "type" is the text the event recorder draws over the recording.
    std::map<std::string, std::string> meta{
        {"type", "Audio Effector"}, {"triggered_class", label}, {"sound_file", config.sound_file}};
    emit_effector_action("effect_activated", meta);
}
