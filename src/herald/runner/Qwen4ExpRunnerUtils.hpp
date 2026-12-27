#pragma once

// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
#include "gguf/Quant.hpp"
#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <sys/mman.h>
#include <unordered_set>

namespace herald::runner {

using ApiVoid   = std::expected<void, herald::types::APIError>;
using ApiBuf    = std::expected<compute::BufferId, herald::types::APIError>;
using ApiSpan   = std::expected<std::span<const std::byte>, herald::types::APIError>;
using ApiConfig = std::expected<Qwen4ExpConfig, herald::types::APIError>;
using ApiRunner = std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError>;

/// @brief Parses a single integer key-value line from `/proc/meminfo` or `arcstats` (`REQ-019-02`).
/// @param[in] line Input line text.
/// @param[in] prefix Key prefix to match.
/// @param[out] outVal Parsed unsigned value.
/// @return `true` when matched and parsed successfully.
/// @throws None (noexcept).
/// @satisfies REQ-019-13
[[nodiscard]] inline bool parseLeadingUint(std::string_view line, std::string_view prefix, std::size_t& outVal) noexcept
{
    if (!line.starts_with(prefix)) {
        return false;
    }
    std::string_view rest = line.substr(prefix.size());
    while (!rest.empty() && ((rest.front() == ' ') || (rest.front() == '\t'))) {
        rest.remove_prefix(1U);
    }
    const std::from_chars_result res = std::from_chars(rest.data(), rest.data() + rest.size(), outVal);
    return res.ec == std::errc { };
}

/// @brief Queries reclaimable OpenZFS ARC bytes (`max(0, size - c_min)`) (`REQ-019-02`).
/// @return Reclaimable ARC bytes, or `0` if unavailable.
/// @throws None (noexcept).
/// @satisfies REQ-019-13
[[nodiscard]] inline std::size_t queryReclaimableZfsArcBytes() noexcept
{
    std::ifstream arcstats("/proc/spl/kstat/zfs/arcstats");
    if (!arcstats.is_open()) {
        return 0U;
    }
    std::size_t arcSize = 0U;
    std::size_t arcMin  = 0U;
    std::string line;
    while (std::getline(arcstats, line)) {
        std::size_t val = 0U;
        if (line.starts_with("size ")) {
            std::size_t sp = line.rfind(' ');
            if ((sp != std::string::npos) && parseLeadingUint(std::string_view(line).substr(sp + 1U), "", val)) {
                arcSize = val;
            }
        } else if (line.starts_with("c_min ")) {
            std::size_t sp = line.rfind(' ');
            if ((sp != std::string::npos) && parseLeadingUint(std::string_view(line).substr(sp + 1U), "", val)) {
                arcMin = val;
            }
        } else {
            // Other ARC statistics are irrelevant to reclaimable headroom.
        }
    }
    return (arcSize > arcMin) ? (arcSize - arcMin) : 0U;
}

/// @brief Queries Linux `MemAvailable` plus optional reclaimable OpenZFS ARC in bytes (`REQ-019-02`).
/// @param[in] isZfs When `true`, adds reclaimable ZFS ARC bytes with saturation.
/// @return Effective available host RAM in bytes, or `0` if unavailable.
/// @throws None (noexcept).
/// @satisfies REQ-019-13
[[nodiscard]] inline std::size_t queryHostEffectiveMemAvailableBytes(bool isZfs) noexcept
{
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo.is_open()) {
        return 0U;
    }
    constexpr std::string_view prefix { "MemAvailable:" };
    constexpr std::size_t bytesPerKib = 1024U;
    std::size_t availBytes            = 0U;
    std::string line;
    while (std::getline(meminfo, line)) {
        std::size_t kib = 0U;
        if (parseLeadingUint(line, prefix, kib)) {
            availBytes = (kib <= (std::numeric_limits<std::size_t>::max() / bytesPerKib)) ? (kib * bytesPerKib) : std::numeric_limits<std::size_t>::max();
            break;
        }
    }
    if (!isZfs || (availBytes == 0U)) {
        return availBytes;
    }
    const std::size_t arcReclaim = queryReclaimableZfsArcBytes();
    const std::size_t maxSz      = std::numeric_limits<std::size_t>::max();
    return (availBytes <= (maxSz - arcReclaim)) ? (availBytes + arcReclaim) : maxSz;
}

[[nodiscard]] std::expected<Qwen4ExpConfig, herald::types::APIError> parseConfig(const gguf::FileView& view);

} // namespace herald::runner
