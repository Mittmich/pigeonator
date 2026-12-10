#include "system_stats.hpp"

#include <array>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <sys/statvfs.h>

namespace system_stats {

std::optional<CpuTimes> read_cpu_times(const std::string& path) {
    std::ifstream file(path);
    std::string label;
    if (!(file >> label) || label != "cpu") {
        return std::nullopt;
    }
    // user nice system idle iowait irq softirq steal
    std::array<uint64_t, 8> fields{};
    for (auto& field : fields) {
        if (!(file >> field)) {
            return std::nullopt;
        }
    }
    const uint64_t idle = fields[3] + fields[4];
    CpuTimes times;
    for (auto field : fields) {
        times.total += field;
    }
    times.busy = times.total - idle;
    return times;
}

std::optional<double> cpu_percent(const CpuTimes& before, const CpuTimes& after) {
    if (after.total <= before.total || after.busy < before.busy) {
        return std::nullopt;
    }
    return 100.0 * static_cast<double>(after.busy - before.busy) /
           static_cast<double>(after.total - before.total);
}

std::optional<double> read_load_1m(const std::string& path) {
    std::ifstream file(path);
    double load = 0.0;
    if (!(file >> load)) {
        return std::nullopt;
    }
    return load;
}

std::optional<double> read_cpu_temp_c(const std::string& path) {
    std::ifstream file(path);
    long millidegrees = 0;
    if (!(file >> millidegrees)) {
        return std::nullopt;
    }
    return millidegrees / 1000.0;
}

std::optional<double> read_mem_used_percent(const std::string& path) {
    std::ifstream file(path);
    std::string line;
    std::optional<double> total, available;
    while (std::getline(file, line) && !(total && available)) {
        std::istringstream fields(line);
        std::string key;
        double kb = 0;
        if (!(fields >> key >> kb)) {
            continue;
        }
        if (key == "MemTotal:") total = kb;
        if (key == "MemAvailable:") available = kb;
    }
    if (!total || !available || *total <= 0) {
        return std::nullopt;
    }
    return 100.0 * (*total - *available) / *total;
}

std::optional<double> disk_used_percent(const std::string& path) {
    struct statvfs stats {};
    if (statvfs(path.c_str(), &stats) != 0 || stats.f_blocks == 0) {
        return std::nullopt;
    }
    // f_bavail: blocks available to unprivileged users, as df counts them
    const double used = static_cast<double>(stats.f_blocks - stats.f_bfree);
    const double usable = used + static_cast<double>(stats.f_bavail);
    return usable > 0 ? 100.0 * used / usable : std::optional<double>{};
}

std::optional<uint32_t> parse_throttled(const std::string& output) {
    const auto pos = output.find("throttled=");
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    try {
        return static_cast<uint32_t>(std::stoul(output.substr(pos + 10), nullptr, 0));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<uint32_t> read_throttled() {
#ifdef __linux__
    // Fixed command, no user input. stderr is dropped where vcgencmd is missing.
    FILE* pipe = popen("vcgencmd get_throttled 2>/dev/null", "r");
    if (pipe == nullptr) {
        return std::nullopt;
    }
    std::string output;
    std::array<char, 128> buffer{};
    while (fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
        output += buffer.data();
    }
    pclose(pipe);
    return parse_throttled(output);
#else
    return std::nullopt;
#endif
}

}  // namespace system_stats
