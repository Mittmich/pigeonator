#pragma once

#include "effector.hpp"
#include <map>
#include <string>
#include <vector>

struct SoundEffectorConfig {
    std::string sound_file;
    // Master volume in percent (Python: sound_volume).
    int volume = 90;
    // ALSA card (number or name) whose mixer controls are set on start-up
    // and before every sound (Python: alsa_card_id).
    std::string alsa_card = "2";
    // ALSA control -> percent. Empty means {"Master": volume, "Channels": 100}.
    std::map<std::string, int> alsa_volume_controls;
    // SDL audio driver for ffplay; pulseaudio routes through PipeWire's
    // PulseAudio layer instead of opening the ALSA device PipeWire holds.
    std::string audio_driver = "pulseaudio";
    // Set the ALSA mixer when the effector is created and before every sound
    // (Linux only). Off by
    // default so tests never touch the machine's volume; the CLI enables it.
    bool set_hardware_volume = false;
};

class SoundEffector : public Effector {
public:
    SoundEffector(
        std::vector<std::string> target_classes,
        SoundEffectorConfig config,
        std::chrono::seconds cooldown = std::chrono::seconds(10)
    );
    SoundEffector(
        std::vector<std::string> target_classes,
        std::string sound_file,
        std::chrono::seconds cooldown = std::chrono::seconds(10)
    );
    ~SoundEffector() override = default;

    void trigger(const Detection& detection) override;

    // Command used to play the sound file (exposed for tests).
    std::vector<std::string> player_command() const;

private:
    void apply_hardware_volume() const;
    SoundEffectorConfig config;
};
