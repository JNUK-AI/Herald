// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-07, REQ-019-02, REQ-020-03, REQ-021-03.
#include "compute/CpuBackend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "herald/runner/Qwen35Runner.hpp"
#include "herald/runner/Qwen4ExpRunner.hpp"
#include "herald/server/InferenceServer.hpp"
#include "herald/server/TcpServer.hpp"
#include "opencl/OpenCLBackend.hpp"
#include "speculative/NgramProposer.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace herald::app {

/// @brief Active `TcpServer` pointer signalled by `SIGINT`/`SIGTERM` (async-signal-safe).
// misra-cpp23-exempt: MISRA-M23-015 (posix-signal-atomic) - async-signal-safe POSIX shutdown handle
std::atomic<herald::server::TcpServer*> gTcpServer { nullptr };

/// @brief Async-signal-safe handler requesting graceful `TcpServer` shutdown (`POSIX.1-2024`).
/// @param[in] signum Received POSIX signal number (unused).
/// @throws None (noexcept).
void handleShutdownSignal(int signum) noexcept
{
    (void)signum;
    herald::server::TcpServer* const server = gTcpServer.load(std::memory_order_acquire);
    if (server != nullptr) {
        server->requestStop();
    }
}

/// @brief Requested compute backend selection mode (`REQ-008`).
enum class BackendMode : std::uint8_t {
    Auto, ///< Prefer OpenCL when available, falling back to `CpuBackend`.
    OpenCL, ///< Require `OpenCLBackend` (fail if unavailable).
    Cpu ///< Force `compute::CpuBackend`.
};

/// @brief Requested multi-GPU split strategy (`REQ-019-02`, `REQ-019-06`).
enum class SplitMode : std::uint8_t {
    Auto, ///< Pick tensor parallelism only on symmetric fast links without DFlash2.
    Layer, ///< Pipeline-parallel layer splitting across devices.
    Tensor ///< Force tensor parallelism across devices.
};

/// @brief Parsed command-line options for the Herald server executable.
struct CliOptions {
    std::string host { "127.0.0.1" }; ///< Bind IPv4 address.
    std::uint16_t port { 8080 }; ///< TCP listen port.
    std::optional<std::string> apiKey { }; ///< Optional Bearer API key (`RFC 6750`).
    std::optional<std::string> modelPath { }; ///< Optional GGUF v3 model path (`REQ-009`).
    std::optional<std::string> modelId { }; ///< Optional model ID advertised by `GET /v1/models` (`REQ-012-01`).
    std::optional<std::string> corsOrigin { }; ///< Optional `Access-Control-Allow-Origin` value (`REQ-017-01`).
    BackendMode backendMode { BackendMode::Auto }; ///< Compute backend selection (`REQ-008`).
    compute::KernelProfile kernelProfile { compute::KernelProfile::Auto }; ///< Kernel hierarchy selection.
    std::string kernelProfileOverride { }; ///< Optional explicit profile override.
    bool enableMtp { true }; ///< Enables MTP speculative decoding when weights exist (`REQ-009`).
    bool enableQsa { true }; ///< Enables QSA sparse FlashAttention (`REQ-019-02`).
    std::size_t mtpDraftTokens { 2 }; ///< Speculative draft count per step (`[1, 3]`).
    double mtpPMin { 0.15 }; ///< Minimum top-1 draft probability to continue MTP chaining (`REQ-019-02`).
    std::size_t pipelineWindows { 1 }; ///< Speculative dual-GPU pipeline windows (`1` or `2`).
    std::string dflashModelPath { }; ///< Optional DFlash2 draft GGUF path (`REQ-021-03`).
    speculative::NgramKind specType { speculative::NgramKind::Off }; ///< Draftless speculation strategy (`REQ-020-03`).
    std::size_t specK { speculative::maxSpecWindow }; ///< Speculative verification window (`[2, 4]`).
    std::optional<std::size_t> specN { std::nullopt }; ///< Exact key length or minimum SAM match.
    std::size_t specM { speculative::defaultContinuationLength }; ///< Maximum continuation length (`[1, 64]`).
    std::uint32_t specMinHits { 1 }; ///< Minimum hits before trusting a `MapK` key.
    std::size_t prefixCacheSlots { 4 }; ///< Maximum cached prefix snapshots (`0` disables).
    herald::types::PrefixCachePrecision prefixCachePrecision { herald::types::PrefixCachePrecision::F16 }; ///< Prefix cache precision.
    compute::KvCacheType kvCacheType { compute::KvCacheType::F16 }; ///< Active on-device KV cache format.
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache context length (`[64, 262144]`).
    std::size_t defaultMaxTokens { 16384 }; ///< Default completion token cap when `max_tokens` is omitted (`0` = remaining context, `REQ-019-02`).
    bool kvGrow { true }; ///< Grow-on-demand KV cache allocation (`REQ-019-02`).
    bool kvStreaming { true }; ///< Stream overflow KV to pinned host (`REQ-019-02`).
    bool enableThinking { false }; ///< Default thinking mode (`REQ-009`).
    std::size_t maxConnections { 16 }; ///< Worker thread count serving TCP connections.
    std::size_t maxQueued { 8 }; ///< Maximum queued inference requests (`REQ-014-01`).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum FIFO queue wait time in milliseconds.
    int readTimeoutMs { 30000 }; ///< Per-socket read/write timeout in milliseconds.
    int keepAliveTimeoutMs { 5000 }; ///< Idle wait between keep-alive requests in milliseconds.
    std::size_t maxKeepAliveRequests { 64 }; ///< Maximum requests per persistent connection.
    bool logRequests { true }; ///< Emit compact JSON access log lines (`REQ-018-07`).
    herald::runner::PleIoMode pleIoMode { herald::runner::PleIoMode::Auto }; ///< PLE table host I/O policy (`REQ-019-02`).
    std::optional<std::size_t> gpuMoeLayers { std::nullopt }; ///< Offloaded MoE layers (`REQ-019-02`).
    std::size_t ubatch { 512 }; ///< Prefill microbatch size (`[64, 2048]`).
    std::string moeProfilePath { }; ///< Optional MoE expert activation profile input path.
    std::string moeProfileOutPath { }; ///< Optional MoE expert activation profile output path.
    double pcieFrac { -1.0 }; ///< Optional cold-miss GPU PCIe fraction.
    std::optional<std::size_t> maxGpus { std::nullopt }; ///< Maximum OpenCL GPUs to use.
    SplitMode splitMode { SplitMode::Layer }; ///< Multi-GPU split mode (`REQ-019-02`, `REQ-019-06`).
    bool tensorParallel { false }; ///< Resolved tensor-parallel override when `splitMode == Tensor`.
    bool showHelp { false }; ///< Print usage and exit cleanly when `true`.
};

/// @brief Parses a bounded integer or floating-point CLI value via `std::from_chars`.
/// @tparam T Arithmetic target type.
/// @param[in] text Input argument text.
/// @param[in] lo Inclusive lower bound.
/// @param[in] hi Inclusive upper bound.
/// @return Parsed value in `[lo, hi]`, or `std::nullopt`.
/// @throws None (noexcept).
template <typename T>
[[nodiscard]] std::optional<T> parseBounded(std::string_view text, T lo, T hi) noexcept
{
    T value { };
    const std::from_chars_result res = std::from_chars(text.data(), text.data() + text.size(), value);
    if ((res.ec != std::errc { }) || (res.ptr != text.data() + text.size()) || (value < lo) || (value > hi)) {
        return std::nullopt;
    }
    return value;
}

/// @brief Formats a `PrefixCachePrecision` enumerator for startup logs.
/// @param[in] prec Precision enumerator.
/// @return Lowercase label.
/// @throws None (noexcept).
[[nodiscard]] std::string_view precisionLabel(herald::types::PrefixCachePrecision prec) noexcept
{
    switch (prec) {
    case herald::types::PrefixCachePrecision::F32:
        return "f32";
    case herald::types::PrefixCachePrecision::F16:
        return "f16";
    case herald::types::PrefixCachePrecision::Q8_0:
        return "q8_0";
    case herald::types::PrefixCachePrecision::Q4_0:
        return "q4_0";
    default:
        return "f16";
    }
}

/// @brief Formats a `compute::KvCacheType` enumerator for startup logs.
/// @param[in] kvType KV cache storage format.
/// @return Lowercase label.
/// @throws None (noexcept).
[[nodiscard]] std::string_view kvTypeLabel(compute::KvCacheType kvType) noexcept
{
    switch (kvType) {
    case compute::KvCacheType::F32:
        return "f32";
    case compute::KvCacheType::F16:
        return "f16";
    case compute::KvCacheType::Q8_0:
        return "q8_0";
    case compute::KvCacheType::Q4_0:
        return "q4_0";
    default:
        return "f16";
    }
}

/// @brief Parses a `compute::KvCacheType` string token.
/// @param[in] text Raw CLI argument.
/// @return Parsed format, or `std::nullopt`.
/// @throws None (noexcept).
[[nodiscard]] std::optional<compute::KvCacheType> parseKvType(std::string_view text) noexcept
{
    if (text == "f32") {
        return compute::KvCacheType::F32;
    }
    if (text == "f16") {
        return compute::KvCacheType::F16;
    }
    if (text == "q8_0") {
        return compute::KvCacheType::Q8_0;
    }
    if (text == "q4_0") {
        return compute::KvCacheType::Q4_0;
    }
    return std::nullopt;
}

/// @brief Parses a `PrefixCachePrecision` string token.
/// @param[in] text Raw CLI argument.
/// @return Parsed precision, or `std::nullopt`.
/// @throws None (noexcept).
[[nodiscard]] std::optional<herald::types::PrefixCachePrecision> parsePrefixPrecision(std::string_view text) noexcept
{
    if (text == "f32") {
        return herald::types::PrefixCachePrecision::F32;
    }
    if (text == "f16") {
        return herald::types::PrefixCachePrecision::F16;
    }
    if (text == "q8_0") {
        return herald::types::PrefixCachePrecision::Q8_0;
    }
    if (text == "q4_0") {
        return herald::types::PrefixCachePrecision::Q4_0;
    }
    return std::nullopt;
}

/// @brief Parses a `herald::runner::PleIoMode` string token (`REQ-019-02`).
/// @param[in] text Raw CLI argument (`"auto"`, `"ram"`, `"mmap"`, or `"pread"`).
/// @return Parsed policy, or `std::nullopt`.
/// @throws None (noexcept).
[[nodiscard]] std::optional<herald::runner::PleIoMode> parsePleIoMode(std::string_view text) noexcept
{
    if (text == "auto") {
        return herald::runner::PleIoMode::Auto;
    }
    if (text == "ram") {
        return herald::runner::PleIoMode::Ram;
    }
    if (text == "mmap") {
        return herald::runner::PleIoMode::Mmap;
    }
    if (text == "pread") {
        return herald::runner::PleIoMode::Pread;
    }
    return std::nullopt;
}

/// @brief Formats an active `herald::runner::PleIoMode` for startup logs (`REQ-019-02`).
/// @param[in] mode Resolved PLE I/O mode.
/// @return Canonical startup log label.
/// @throws None (noexcept).
[[nodiscard]] std::string_view pleIoModeLabel(herald::runner::PleIoMode mode) noexcept
{
    switch (mode) {
    case herald::runner::PleIoMode::Ram:
        return ", ple=ram";
    case herald::runner::PleIoMode::Pread:
        return ", ple=zfs-pread";
    case herald::runner::PleIoMode::Mmap:
        return ", ple=mmap";
    case herald::runner::PleIoMode::Auto:
        return ", ple=auto";
    default:
        return ", ple=mmap";
    }
}

/// @brief Prints command-line usage information to stdout.
/// @throws None.
void printUsage()
{
    std::cout << "Usage: herald [--host <ipv4>] [--port <port>] [--api-key <token>] [--model <gguf-path>] [--model-id <name>] "
                 "[--backend auto|opencl|cpu] [--kernel-profile auto|generic|x86_64/generic|amd/zen3|amd/gfx1200] "
                 "[--max-context <64..262144>] [--default-max-tokens <0..262144>] [--kv-grow|--no-kv-grow] [--kv-streaming|--no-kv-streaming] [--ple-io auto|ram|mmap|pread] [--enable-thinking] [--kv-cache-type f16|q8_0|q4_0|f32] [--prefix-cache-type f16|q8_0|q4_0|f32] "
                 "[--prefix-cache-slots <0..64>] [--no-prefix-cache] [--max-connections <n>] [--max-queued <0..64>] "
                 "[--queue-timeout-ms <0..600000>] [--read-timeout-ms <ms>] [--cors-origin <origin>] "
                 "[--keep-alive-timeout-ms <0..600000>] [--max-keep-alive-requests <1..1024>] [--gpus auto|N] [--split-mode auto|layer|tensor] [--tensor-parallel] [--gpu-moe-layers auto|N] [--ubatch <64..2048>] [--moe-profile <path>] [--moe-profile-out <path>] [--pcie-frac <0..1>] [--log-requests|--no-log-requests] [--no-mtp] [--mtp-drafts <1..3>] [--mtp-p-min <0..1>] [--pipeline-windows <1|2>] [--dflash-model <gguf-path>] [--no-qsa] "
                 "[--spec-type off|pld|sam|prompt-lookup|ngram-simple|ngram-map-k] [--spec-k <2..4>] [--spec-n <2..64>] [--spec-m <1..64>] [--spec-min-hits <1..1000>]\n";
}

/// @brief Parses boolean toggle flags that take no following argument.
/// @param[in] arg Flag text.
/// @param[in,out] opts Target options struct.
/// @return `true` if `arg` matched a toggle flag.
/// @throws None (noexcept).
[[nodiscard]] bool parseToggleFlag(std::string_view arg, CliOptions& opts) noexcept
{
    if (arg == "--kv-grow") {
        opts.kvGrow = true;
        return true;
    }
    if (arg == "--no-kv-grow") {
        opts.kvGrow = false;
        return true;
    }
    if (arg == "--kv-streaming") {
        opts.kvStreaming = true;
        return true;
    }
    if (arg == "--no-kv-streaming") {
        opts.kvStreaming = false;
        return true;
    }
    if (arg == "--enable-thinking") {
        opts.enableThinking = true;
        return true;
    }
    if (arg == "--no-prefix-cache") {
        opts.prefixCacheSlots = 0;
        return true;
    }
    if (arg == "--tensor-parallel") {
        opts.splitMode      = SplitMode::Tensor;
        opts.tensorParallel = true;
        return true;
    }
    if (arg == "--log-requests") {
        opts.logRequests = true;
        return true;
    }
    if (arg == "--no-log-requests") {
        opts.logRequests = false;
        return true;
    }
    if (arg == "--no-mtp") {
        opts.enableMtp = false;
        return true;
    }
    if (arg == "--no-qsa") {
        opts.enableQsa = false;
        return true;
    }
    return false;
}

/// @brief Parses string/enum server and backend flags taking one value.
/// @param[in] arg Flag name.
/// @param[in] val Next argument string.
/// @param[in,out] opts Target options struct.
/// @return `1` if consumed and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws std::bad_alloc if copying strings fails.
[[nodiscard]] int parseServerValueFlag(std::string_view arg, std::string_view val, CliOptions& opts)
{
    if (arg == "--host") {
        opts.host = std::string(val);
        return 1;
    }
    if (arg == "--api-key") {
        opts.apiKey = std::string(val);
        return 1;
    }
    if (arg == "--model") {
        opts.modelPath = std::string(val);
        return 1;
    }
    if (arg == "--model-id") {
        opts.modelId = std::string(val);
        return 1;
    }
    if (arg == "--cors-origin") {
        if (val.empty() || (val.find_first_of("\r\n") != std::string_view::npos)) {
            return -1;
        }
        opts.corsOrigin = std::string(val);
        return 1;
    }
    if (arg == "--moe-profile") {
        opts.moeProfilePath = std::string(val);
        return 1;
    }
    if (arg == "--moe-profile-out") {
        opts.moeProfileOutPath = std::string(val);
        return 1;
    }
    if (arg == "--dflash-model") {
        if (val.empty()) {
            return -1;
        }
        opts.dflashModelPath = std::string(val);
        return 1;
    }
    return 0;
}

/// @brief Parses the `--kernel-profile` flag value.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if valid, `-1` if invalid.
/// @throws std::bad_alloc if copying profile string fails.
[[nodiscard]] int parseKernelProfileFlag(std::string_view val, CliOptions& opts)
{
    if (val == "auto") {
        opts.kernelProfile = compute::KernelProfile::Auto;
        opts.kernelProfileOverride.clear();
        return 1;
    }
    if (val == "generic") {
        opts.kernelProfile         = compute::KernelProfile::Generic;
        opts.kernelProfileOverride = "generic";
        return 1;
    }
    if ((val == "x86_64/generic") || (val == "amd/zen3") || (val == "amd/gfx1200")) {
        opts.kernelProfile         = compute::KernelProfile::Auto;
        opts.kernelProfileOverride = std::string(val);
        return 1;
    }
    return -1;
}

/// @brief Parses `--backend`, `--kernel-profile`, and `--split-mode` flags.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if matched and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws std::bad_alloc if copying profile string fails.
[[nodiscard]] int parseBackendOrProfileFlag(std::string_view arg, std::string_view val, CliOptions& opts)
{
    if (arg == "--backend") {
        if (val == "auto") {
            opts.backendMode = BackendMode::Auto;
        } else if (val == "opencl") {
            opts.backendMode = BackendMode::OpenCL;
        } else if (val == "cpu") {
            opts.backendMode = BackendMode::Cpu;
        } else {
            return -1;
        }
        return 1;
    }
    if (arg == "--kernel-profile") {
        return parseKernelProfileFlag(val, opts);
    }
    if (arg == "--split-mode") {
        if (val == "auto") {
            opts.splitMode      = SplitMode::Auto;
            opts.tensorParallel = false;
            return 1;
        }
        if (val == "layer") {
            opts.splitMode      = SplitMode::Layer;
            opts.tensorParallel = false;
            return 1;
        }
        if (val == "tensor") {
            opts.splitMode      = SplitMode::Tensor;
            opts.tensorParallel = true;
            return 1;
        }
        return -1;
    }
    return 0;
}

/// @brief Parses a bounded scalar value into `dst`, returning `1` on success or `-1` on invalid input.
/// @tparam T Target arithmetic type.
/// @param[in] val Raw flag value string.
/// @param[in] minVal Inclusive minimum.
/// @param[in] maxVal Inclusive maximum.
/// @param[out] dst Destination field updated on success.
/// @return `1` on valid parse, `-1` otherwise.
/// @throws None (noexcept).
template <typename T>
[[nodiscard]] int assignBounded(std::string_view val, T minVal, T maxVal, T& dst) noexcept
{
    const std::optional<T> parsed = parseBounded<T>(val, minVal, maxVal);
    if (!parsed.has_value()) {
        return -1;
    }
    dst = *parsed;
    return 1;
}

/// @brief Parses an optional bounded value (`auto` resets to `std::nullopt`).
/// @param[in] val Raw flag value string.
/// @param[in] minVal Inclusive minimum.
/// @param[in] maxVal Inclusive maximum.
/// @param[out] dst Destination optional field updated on success.
/// @return `1` on valid parse, `-1` otherwise.
/// @throws None (noexcept).
[[nodiscard]] int assignAutoOrBounded(std::string_view val, std::size_t minVal, std::size_t maxVal, std::optional<std::size_t>& dst) noexcept
{
    if (val == "auto") {
        dst = std::nullopt;
        return 1;
    }
    const std::optional<std::size_t> parsed = parseBounded<std::size_t>(val, minVal, maxVal);
    if (!parsed.has_value()) {
        return -1;
    }
    dst = *parsed;
    return 1;
}

/// @brief Parses an enum-typed flag using `parser`, returning `1` on success or `-1` on error.
/// @tparam Enum Target enum type.
/// @tparam Fn Callable mapping `std::string_view` to `std::optional<Enum>`.
/// @param[in] val Raw flag value string.
/// @param[in] parser Enum parser callable.
/// @param[out] dst Destination enum field updated on success.
/// @return `1` on valid parse, `-1` otherwise.
/// @throws None (noexcept).
template <typename Enum, typename Fn>
[[nodiscard]] int assignEnum(std::string_view val, Fn parser, Enum& dst) noexcept
{
    const std::optional<Enum> parsed = parser(val);
    if (!parsed.has_value()) {
        return -1;
    }
    dst = *parsed;
    return 1;
}

/// @brief Parses backend, split, and kernel-profile enum flags.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if matched and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws std::bad_alloc if copying profile string fails.
[[nodiscard]] int parseEnumValueFlag(std::string_view arg, std::string_view val, CliOptions& opts)
{
    const int base = parseBackendOrProfileFlag(arg, val, opts);
    if (base != 0) {
        return base;
    }
    if (arg == "--kv-cache-type") {
        return assignEnum(val, parseKvType, opts.kvCacheType);
    }
    if (arg == "--prefix-cache-type") {
        return assignEnum(val, parsePrefixPrecision, opts.prefixCachePrecision);
    }
    if (arg == "--ple-io") {
        return assignEnum(val, parsePleIoMode, opts.pleIoMode);
    }
    if (arg == "--spec-type") {
        return assignEnum(val, speculative::parseNgramKind, opts.specType);
    }
    return 0;
}

/// @brief Parses numeric server and queue configuration flags.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if matched and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws None (noexcept).
[[nodiscard]] int parseServerNumericFlag(std::string_view arg, std::string_view val, CliOptions& opts) noexcept
{
    if (arg == "--port") {
        return assignBounded<std::uint16_t>(val, 1, 65535, opts.port);
    }
    if (arg == "--max-context") {
        return assignBounded<std::size_t>(val, 64, 262144, opts.maxContextTokens);
    }
    if (arg == "--default-max-tokens") {
        return assignBounded<std::size_t>(val, 0, 262144, opts.defaultMaxTokens);
    }
    if (arg == "--prefix-cache-slots") {
        return assignBounded<std::size_t>(val, 0, 64, opts.prefixCacheSlots);
    }
    if (arg == "--max-connections") {
        return assignBounded<std::size_t>(val, 1, 65535, opts.maxConnections);
    }
    if (arg == "--max-queued") {
        return assignBounded<std::size_t>(val, 0, 64, opts.maxQueued);
    }
    if (arg == "--queue-timeout-ms") {
        return assignBounded<std::uint64_t>(val, 0, 600000, opts.queueTimeoutMs);
    }
    if (arg == "--read-timeout-ms") {
        return assignBounded<int>(val, 100, 6000000, opts.readTimeoutMs);
    }
    if (arg == "--keep-alive-timeout-ms") {
        return assignBounded<int>(val, 0, 600000, opts.keepAliveTimeoutMs);
    }
    if (arg == "--max-keep-alive-requests") {
        return assignBounded<std::size_t>(val, 1, 1024, opts.maxKeepAliveRequests);
    }
    return 0;
}

/// @brief Parses numeric runner tuning and speculative decoding flags.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if matched and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws None (noexcept).
[[nodiscard]] int parseRunnerSpecFlag(std::string_view arg, std::string_view val, CliOptions& opts) noexcept
{
    if (arg == "--pipeline-windows") {
        return assignBounded<std::size_t>(val, 1, 2, opts.pipelineWindows);
    }
    if (arg == "--spec-k") {
        return assignBounded<std::size_t>(val, 2, speculative::maxSpecWindow, opts.specK);
    }
    if (arg == "--spec-n") {
        std::size_t parsed = 0;
        const int rc       = assignBounded<std::size_t>(val, speculative::minKeyLength, speculative::maxKeyLength, parsed);
        if (rc == 1) {
            opts.specN = parsed;
        }
        return rc;
    }
    if (arg == "--spec-m") {
        return assignBounded<std::size_t>(val, 1, speculative::maxContinuationLength, opts.specM);
    }
    if (arg == "--spec-min-hits") {
        return assignBounded<std::uint32_t>(val, 1, 1000, opts.specMinHits);
    }
    return 0;
}

/// @brief Parses numeric GPU, MTP, and speculative decoding flags.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if matched and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws None (noexcept).
[[nodiscard]] int parseRunnerNumericFlag(std::string_view arg, std::string_view val, CliOptions& opts) noexcept
{
    if (arg == "--gpus") {
        return assignAutoOrBounded(val, 1, 16, opts.maxGpus);
    }
    if (arg == "--gpu-moe-layers") {
        return assignAutoOrBounded(val, 0, 256, opts.gpuMoeLayers);
    }
    if (arg == "--ubatch") {
        return assignBounded<std::size_t>(val, 64, 2048, opts.ubatch);
    }
    if (arg == "--pcie-frac") {
        return assignBounded<double>(val, 0.0, 1.0, opts.pcieFrac);
    }
    if (arg == "--mtp-drafts") {
        return assignBounded<std::size_t>(val, 1, 3, opts.mtpDraftTokens);
    }
    if (arg == "--mtp-p-min") {
        return assignBounded<double>(val, 0.0, 1.0, opts.mtpPMin);
    }
    return parseRunnerSpecFlag(arg, val, opts);
}

/// @brief Parses CLI arguments into `CliOptions`.
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return Parsed `CliOptions`, or `std::nullopt` on invalid flag/value.
/// @throws std::bad_alloc if copying strings fails.
[[nodiscard]] std::optional<CliOptions> parseArgs(int argc, char* argv[])
{
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if ((arg == "--help") || (arg == "-h")) {
            opts.showHelp = true;
            return opts;
        }
        if (parseToggleFlag(arg, opts)) {
            continue;
        }
        if (i + 1 >= argc) {
            return std::nullopt;
        }
        const std::string_view val(argv[++i]);
        int rc = parseServerValueFlag(arg, val, opts);
        if (rc == 0) {
            rc = parseEnumValueFlag(arg, val, opts);
        }
        if (rc == 0) {
            rc = parseServerNumericFlag(arg, val, opts);
        }
        if (rc == 0) {
            rc = parseRunnerNumericFlag(arg, val, opts);
        }
        if (rc <= 0) {
            return std::nullopt;
        }
    }
    return opts;
}

/// @brief Probes the `general.architecture` metadata string of a GGUF file (`REQ-019-02`).
/// @param[in] path Filesystem path to the GGUF file.
/// @return Architecture string, or empty string if unreadable.
/// @throws std::bad_alloc if copying the architecture string fails.
[[nodiscard]] std::string detectGgufArchitecture(const std::string& path)
{
    std::expected<gguf::MappedFile, gguf::ErrorCode> probeMap = gguf::MappedFile::openReadOnly(path);
    if (!probeMap) {
        return { };
    }
    std::expected<gguf::FileView, gguf::ErrorCode> probeView = gguf::FileView::parse(probeMap->bytes());
    if (!probeView) {
        return { };
    }
    std::optional<std::string_view> archVal = probeView->getString("general.architecture");
    return archVal ? std::string(*archVal) : std::string { };
}

/// @brief Logs selected compute backends and optional PCIe/VRAM topology (`REQ-008`).
/// @param[in] arch Detected GGUF architecture string.
/// @param[in] backends Initialised compute backend list.
/// @throws None.
void logBackends(std::string_view arch, const std::vector<std::shared_ptr<compute::Backend>>& backends)
{
    for (std::size_t d = 0; d < backends.size(); ++d) {
        const std::shared_ptr<compute::Backend>& b = backends[d];
        const compute::DeviceTopologyInfo topo     = b->deviceTopology();
        std::cout << "Using backend";
        if ((arch == "qwen4exp") && (backends.size() > 1)) {
            std::cout << '[' << d << ']';
        }
        std::cout << ": " << b->info().name << " (" << b->info().deviceName << ", profile=" << b->info().kernelProfile;
        if (!topo.pciBdf.empty()) {
            const std::size_t totalMB = topo.totalMemBytes / (1000ULL * 1000ULL);
            const std::size_t freeMB  = topo.freeMemBytes / (1000ULL * 1000ULL);
            std::cout << ", pci=" << topo.pciBdf << ", vram_free=" << freeMB << '/' << totalMB << " MB, pcie_bw=" << topo.estPcieBandwidthGBps << " GB/s";
        }
        std::cout << ")\n";
    }
}

/// @brief Probes and opens OpenCL backends for the selected architecture (`REQ-008`).
/// @param[in] opts Parsed CLI options.
/// @param[in] arch Detected GGUF architecture.
/// @return Opened OpenCL backends (empty if unavailable or failed).
/// @throws std::bad_alloc if backend vector growth fails.
[[nodiscard]] std::vector<std::shared_ptr<compute::Backend>> probeOpenClBackends(const CliOptions& opts, std::string_view arch)
{
    std::vector<std::shared_ptr<compute::Backend>> backends;
    const opencl::DeviceSelection probeSel { .kernelProfile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride };

    const std::size_t availGpus  = opencl::OpenCLBackend::enumerateDeviceCount(probeSel);
    const std::size_t maxForArch = (arch == "qwen4exp") ? opts.maxGpus.value_or(availGpus) : 1;
    const std::size_t targetGpus = std::min(availGpus, maxForArch);
    for (std::size_t d = 0; d < targetGpus; ++d) {
        const opencl::DeviceSelection sel { .deviceIndex = d, .kernelProfile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride };
        std::expected<std::unique_ptr<opencl::OpenCLBackend>, compute::ErrorCode> ocl = opencl::OpenCLBackend::create(sel);
        if (ocl.has_value()) {
            backends.push_back(std::shared_ptr<compute::Backend>(std::move(*ocl)));
        } else if ((d == 0) && (opts.backendMode == BackendMode::OpenCL)) {
            return { };
        } else {
            break;
        }
    }
    if ((arch == "qwen4exp") && !opts.maxGpus.has_value() && (backends.size() > 1)) {
        std::stable_sort(backends.begin(), backends.end(), [](const std::shared_ptr<compute::Backend>& lhs, const std::shared_ptr<compute::Backend>& rhs) {
            const compute::DeviceTopologyInfo lt = lhs->deviceTopology();
            const compute::DeviceTopologyInfo rt = rhs->deviceTopology();
            const std::size_t lFree              = (lt.freeMemBytes > 0) ? lt.freeMemBytes : lt.totalMemBytes;
            const std::size_t rFree              = (rt.freeMemBytes > 0) ? rt.freeMemBytes : rt.totalMemBytes;
            return (lFree != rFree) ? (lFree < rFree) : (lt.estPcieBandwidthGBps < rt.estPcieBandwidthGBps);
        });
    }
    return backends;
}

/// @brief Enumerates and creates OpenCL backends or falls back to CPU (`REQ-008`).
/// @param[in] opts Parsed CLI options.
/// @param[in] arch Detected GGUF architecture.
/// @return Non-empty backend list, or empty when `--backend opencl` fails.
/// @throws std::bad_alloc if backend vector growth fails.
[[nodiscard]] std::vector<std::shared_ptr<compute::Backend>> initialiseBackends(const CliOptions& opts, std::string_view arch)
{
    std::vector<std::shared_ptr<compute::Backend>> backends;
    if (opts.backendMode != BackendMode::Cpu) {
        backends = probeOpenClBackends(opts, arch);
        logBackends(arch, backends);
        if (backends.empty() && (opts.backendMode == BackendMode::OpenCL)) {
            std::cerr << "OpenCL backend requested (--backend opencl) but unavailable\n";
            return { };
        }
        if (backends.empty()) {
            std::cout << "OpenCL unavailable; falling back to CPU backend\n";
        }
    }
    if (backends.empty()) {
        std::shared_ptr<compute::CpuBackend> cpu = std::make_shared<compute::CpuBackend>(compute::CpuOptions { .profile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride });
        std::cout << "Using backend: " << cpu->info().name << " (" << cpu->info().deviceName << ", profile=" << cpu->info().kernelProfile << ")\n";
        backends.push_back(std::move(cpu));
    }
    return backends;
}

/// @brief Resolves whether multi-GPU execution uses tensor parallelism (`REQ-019-06`).
/// @param[in] opts Parsed CLI options.
/// @param[in] backends Initialised compute backends.
/// @return `true` when tensor parallelism should be enabled.
/// @throws std::bad_alloc if collecting topology records fails.
[[nodiscard]] bool resolveTensorParallelFlag(
    const CliOptions& opts,
    const std::vector<std::shared_ptr<compute::Backend>>& backends)
{
    if (opts.splitMode != SplitMode::Auto) {
        return opts.tensorParallel;
    }
    std::vector<compute::DeviceTopologyInfo> topos;
    topos.reserve(backends.size());
    for (const std::shared_ptr<compute::Backend>& b : backends) {
        topos.push_back(b->deviceTopology());
    }
    return herald::runner::shouldUseAutoTensorParallel(topos, !opts.dflashModelPath.empty());
}

/// @brief Loads a Qwen4Exp model runner and logs its active configuration (`REQ-019-02`).
/// @param[in] opts Parsed CLI options.
/// @param[in] specCfg Validated draftless speculation config.
/// @param[in] backends Initialised compute backends.
/// @return Owning runner on success, or `nullptr` on failure.
/// @throws std::bad_alloc if formatting startup logs fails.
[[nodiscard]] std::unique_ptr<herald::runner::Qwen4ExpModelRunner> loadQwen4Exp(
    const CliOptions& opts,
    const speculative::NgramConfig& specCfg,
    std::vector<std::shared_ptr<compute::Backend>> backends)
{
    herald::runner::Qwen4ExpRunnerOptions q4Opts;
    q4Opts.maxQueued                                                                                    = opts.maxQueued;
    q4Opts.queueTimeoutMs                                                                               = opts.queueTimeoutMs;
    q4Opts.maxContextTokens                                                                             = opts.maxContextTokens;
    q4Opts.defaultMaxTokens                                                                             = opts.defaultMaxTokens;
    q4Opts.kvGrow                                                                                       = opts.kvGrow;
    q4Opts.kvStreaming                                                                                  = opts.kvStreaming;
    q4Opts.pleIoMode                                                                                    = opts.pleIoMode;
    q4Opts.enableThinking                                                                               = opts.enableThinking;
    q4Opts.kvCacheType                                                                                  = opts.kvCacheType;
    q4Opts.prefixCacheSlots                                                                             = opts.prefixCacheSlots;
    q4Opts.prefixCachePrecision                                                                         = opts.prefixCachePrecision;
    q4Opts.gpuMoeLayers                                                                                 = opts.gpuMoeLayers;
    q4Opts.maxPrefillBatch                                                                              = opts.ubatch;
    q4Opts.moeProfilePath                                                                               = opts.moeProfilePath;
    q4Opts.moeProfileOutPath                                                                            = opts.moeProfileOutPath;
    q4Opts.pcieFrac                                                                                     = opts.pcieFrac;
    q4Opts.tensorParallel                                                                               = resolveTensorParallelFlag(opts, backends);
    q4Opts.enableMtp                                                                                    = specCfg.enabled() ? false : opts.enableMtp;
    q4Opts.mtpDraftTokens                                                                               = opts.mtpDraftTokens;
    q4Opts.mtpPMin                                                                                      = opts.mtpPMin;
    q4Opts.pipelineWindows                                                                              = opts.pipelineWindows;
    q4Opts.dflashModelPath                                                                              = opts.dflashModelPath;
    q4Opts.enableQsa                                                                                    = opts.enableQsa;
    q4Opts.specConfig                                                                                   = specCfg;
    std::expected<std::unique_ptr<herald::runner::Qwen4ExpModelRunner>, herald::types::APIError> loaded = herald::runner::Qwen4ExpModelRunner::loadFromFile(*opts.modelPath, std::move(backends), q4Opts);
    if (!loaded) {
        std::cerr << "Failed to load Qwen4Exp model: " << loaded.error().message << '\n';
        return nullptr;
    }
    const std::string_view pleTag   = ((*loaded)->config().pleNgramSize > 0U) ? pleIoModeLabel((*loaded)->activePleIoMode()) : "";
    const std::string_view splitTag = ((*loaded)->deviceCount() >= 2U) ? ((*loaded)->tensorParallelActive() ? ", split=tp" : ", split=pp") : "";
    std::cout << "Loaded Qwen4Exp GGUF v3 model (" << (*loaded)->config().numLayers << " trunk layers, gpus=" << (*loaded)->deviceCount()
              << splitTag << ", kv_cache=" << kvTypeLabel(opts.kvCacheType) << ", prefix_cache=" << opts.prefixCacheSlots << "x" << precisionLabel(opts.prefixCachePrecision)
              << ", MTP=" << ((*loaded)->mtpActive() ? "enabled" : "disabled") << ((*loaded)->dflashActive() ? ", DFlash2=enabled" : "") << pleTag << ")\n";
    return std::move(*loaded);
}

/// @brief Loads a Qwen3.5 model runner and logs its active configuration (`REQ-009`).
/// @param[in] opts Parsed CLI options.
/// @param[in] specCfg Validated draftless speculation config.
/// @param[in] backend Primary compute backend.
/// @return Owning runner on success, or `nullptr` on failure.
/// @throws std::bad_alloc if formatting startup logs fails.
[[nodiscard]] std::unique_ptr<herald::runner::Qwen35ModelRunner> loadQwen35(
    const CliOptions& opts,
    const speculative::NgramConfig& specCfg,
    std::shared_ptr<compute::Backend> backend)
{
    herald::runner::Qwen35RunnerOptions runnerOpts;
    runnerOpts.maxQueued                                                                              = opts.maxQueued;
    runnerOpts.queueTimeoutMs                                                                         = opts.queueTimeoutMs;
    runnerOpts.maxContextTokens                                                                       = opts.maxContextTokens;
    runnerOpts.defaultMaxTokens                                                                       = opts.defaultMaxTokens;
    runnerOpts.enableThinking                                                                         = opts.enableThinking;
    runnerOpts.enableMtp                                                                              = specCfg.enabled() ? false : opts.enableMtp;
    runnerOpts.mtpDraftTokens                                                                         = opts.mtpDraftTokens;
    runnerOpts.specConfig                                                                             = specCfg;
    runnerOpts.prefixCacheSlots                                                                       = opts.prefixCacheSlots;
    runnerOpts.prefixCachePrecision                                                                   = opts.prefixCachePrecision;
    runnerOpts.kvCacheType                                                                            = opts.kvCacheType;
    std::expected<std::unique_ptr<herald::runner::Qwen35ModelRunner>, herald::types::APIError> loaded = herald::runner::Qwen35ModelRunner::loadFromFile(*opts.modelPath, std::move(backend), runnerOpts);
    if (!loaded) {
        std::cerr << "Failed to load Qwen3.5 model: " << loaded.error().message << '\n';
        return nullptr;
    }
    std::cout << "Loaded Qwen3.5 GGUF v3 model (" << (*loaded)->config().numLayers << " trunk layers, kv_cache=" << kvTypeLabel(opts.kvCacheType)
              << ", prefix_cache=" << opts.prefixCacheSlots << "x" << precisionLabel(opts.prefixCachePrecision)
              << ", MTP=" << ((*loaded)->mtpActive() ? "enabled" : "disabled") << ")\n";
    return std::move(*loaded);
}

/// @brief Installs a POSIX signal handler with an empty signal mask (`REQ-001-01`).
/// @param[in] signum POSIX signal number.
/// @param[in] handler Signal disposition callback.
/// @throws None (noexcept).
void installSignalHandler(int signum, void (*const handler)(int)) noexcept
{
    struct sigaction action { };
    action.sa_handler = handler;
    sigemptyset(&action.sa_mask);
    (void)::sigaction(signum, &action, nullptr);
}

/// @brief Instantiates the configured GGUF model runner (Qwen4Exp or Qwen3.5) (`REQ-009`, `REQ-019-02`).
/// @param[in] opts Parsed CLI options.
/// @param[out] qwenRunner Receives Qwen3.5 runner if selected.
/// @param[out] qwen4Runner Receives Qwen4Exp runner if selected.
/// @return Non-null pointer to the loaded runner, or `nullptr` on failure.
/// @throws std::bad_alloc if loading logs or buffers fails.
[[nodiscard]] herald::runner::ModelRunner* loadConfiguredRunner(
    const CliOptions& opts,
    std::unique_ptr<herald::runner::Qwen35ModelRunner>& qwenRunner,
    std::unique_ptr<herald::runner::Qwen4ExpModelRunner>& qwen4Runner)
{
    const std::string arch                                  = detectGgufArchitecture(*opts.modelPath);
    std::vector<std::shared_ptr<compute::Backend>> backends = initialiseBackends(opts, arch);
    if (backends.empty()) {
        return nullptr;
    }
    const speculative::NgramConfig specCfg = speculative::NgramConfig {
        .kind = opts.specType, .n = opts.specN.value_or(speculative::defaultKeyLength(opts.specType)), .m = opts.specM, .minHits = opts.specMinHits, .specK = opts.specK
    }
                                                 .validated();
    if (arch == "qwen4exp") {
        qwen4Runner = loadQwen4Exp(opts, specCfg, std::move(backends));
        return qwen4Runner.get();
    }
    qwenRunner = loadQwen35(opts, specCfg, backends.front());
    return qwenRunner.get();
}

/// @brief Runs the configured Herald inference server until signalled to stop (`REQ-001-01`).
/// @param[in] opts Parsed CLI options.
/// @return Process exit code (`EXIT_SUCCESS` or `EXIT_FAILURE`).
/// @throws std::bad_alloc if constructing server buffers fails.
[[nodiscard]] int runServer(const CliOptions& opts)
{
    installSignalHandler(SIGPIPE, SIG_IGN);
    herald::runner::DeterministicModelRunner deterministicRunner(4, "Hello from Herald.", opts.maxQueued, opts.queueTimeoutMs);
    std::unique_ptr<herald::runner::Qwen35ModelRunner> qwenRunner;
    std::unique_ptr<herald::runner::Qwen4ExpModelRunner> qwen4Runner;
    herald::runner::ModelRunner* activeRunner = &deterministicRunner;
    if (opts.modelPath.has_value()) {
        activeRunner = loadConfiguredRunner(opts, qwenRunner, qwen4Runner);
        if (activeRunner == nullptr) {
            return EXIT_FAILURE;
        }
    }
    herald::server::ServerConfig config;
    config.bearerToken = opts.apiKey;
    config.corsOrigin  = opts.corsOrigin;
    config.logRequests = opts.logRequests;
    config.logErrors   = true;
    config.modelId     = (opts.modelId.has_value() && !opts.modelId->empty()) ? *opts.modelId
                                                                              : (opts.modelPath.has_value() ? std::filesystem::path(*opts.modelPath).stem().string() : std::string("herald-deterministic"));
    herald::server::InferenceServer server(*activeRunner, std::move(config));
    herald::server::TcpServerConfig tcpCfg { .host = opts.host, .port = opts.port, .maxConnections = opts.maxConnections, .readTimeoutMs = opts.readTimeoutMs, .maxKeepAliveRequests = opts.maxKeepAliveRequests, .keepAliveTimeoutMs = opts.keepAliveTimeoutMs };
    std::expected<std::unique_ptr<herald::server::TcpServer>, std::string> tcpServer = herald::server::TcpServer::bind(server, std::move(tcpCfg));
    if (!tcpServer.has_value()) {
        std::cerr << tcpServer.error() << '\n';
        return EXIT_FAILURE;
    }
    gTcpServer.store(tcpServer->get(), std::memory_order_release);
    installSignalHandler(SIGINT, handleShutdownSignal);
    installSignalHandler(SIGTERM, handleShutdownSignal);
    std::cout << "Herald listening on http://" << opts.host << ':' << tcpServer->get()->boundPort() << "/v1/chat/completions\n" // sec-allow
              << std::flush;
    tcpServer->get()->serve();
    gTcpServer.store(nullptr, std::memory_order_release);
    return EXIT_SUCCESS;
}

} // namespace herald::app

/// @brief Entry point for the Herald OpenAI-compatible GGUF inference server (`REQ-001-01`..`REQ-021-03`).
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return `EXIT_SUCCESS` on clean exit, `EXIT_FAILURE` on startup error.
/// @throws None (catches fatal startup errors as exit codes).
int main(int argc, char* argv[])
{
    const std::optional<herald::app::CliOptions> opts = herald::app::parseArgs(argc, argv);
    if (!opts) {
        herald::app::printUsage();
        return EXIT_FAILURE;
    }
    if (opts->showHelp) {
        herald::app::printUsage();
        return EXIT_SUCCESS;
    }
    return herald::app::runServer(*opts);
}
