#pragma once

#include <cstdint>
#include <optional>
#include <string>

// Readings of the machine pgn runs on, for the health reports. Every reader
// returns nullopt where the information is not available (e.g. on macOS, or a
// Pi without vcgencmd); the file paths are parameters so tests can use
// fixtures.
namespace system_stats {

struct CpuTimes {
    uint64_t busy = 0;
    uint64_t total = 0;
};

// Aggregate "cpu" line of /proc/stat.
std::optional<CpuTimes> read_cpu_times(const std::string& path = "/proc/stat");
// Share of time the CPUs were busy between two samples, in percent.
std::optional<double> cpu_percent(const CpuTimes& before, const CpuTimes& after);

std::optional<double> read_load_1m(const std::string& path = "/proc/loadavg");
// Millidegrees in the file, degrees Celsius returned.
std::optional<double> read_cpu_temp_c(const std::string& path = "/sys/class/thermal/thermal_zone0/temp");
// (MemTotal - MemAvailable) / MemTotal
std::optional<double> read_mem_used_percent(const std::string& path = "/proc/meminfo");
// File system that holds `path`.
std::optional<double> disk_used_percent(const std::string& path);

// "throttled=0xe0000" -> 0xe0000
std::optional<uint32_t> parse_throttled(const std::string& vcgencmd_output);
// Runs `vcgencmd get_throttled` (Raspberry Pi only).
std::optional<uint32_t> read_throttled();
// Bits 0-3 of the vcgencmd mask: under-voltage, frequency capped, throttled
// or soft temperature limit right now (the higher bits mean "since boot").
inline bool throttled_now(uint32_t mask) { return (mask & 0xF) != 0; }

}  // namespace system_stats
