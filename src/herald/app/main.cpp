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
    Cpu ///< Force `Compute::CpuBackend`.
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
    Compute::KernelProfile kernelProfile { Compute::KernelProfile::Auto }; ///< Kernel hierarchy selection.
    std::string kernelProfileOverride { }; ///< Optional explicit profile override.
    bool enableMtp { true }; ///< Enables MTP speculative decoding when weights exist (`REQ-009`).
    bool enableQsa { true }; ///< Enables QSA sparse FlashAttention (`REQ-019-02`).
    std::size_t mtpDraftTokens { 2 }; ///< Speculative draft count per step (`[1, 3]`).
    double mtpPMin { 0.15 }; ///< Minimum top-1 draft probability to continue MTP chaining (`REQ-019-02`).
    std::size_t pipelineWindows { 1 }; ///< Speculative dual-GPU pipeline windows (`1` or `2`).
    std::string dflashModelPath { }; ///< Optional DFlash2 draft GGUF path (`REQ-021-03`).
    Speculative::NgramKind specType { Speculative::NgramKind::Off }; ///< Draftless speculation strategy (`REQ-020-03`).
    std::size_t specK { Speculative::maxSpecWindow }; ///< Speculative verification window (`[2, 4]`).
    std::optional<std::size_t> specN { std::nullopt }; ///< Exact key length or minimum SAM match.
    std::size_t specM { Speculative::defaultContinuationLength }; ///< Maximum continuation length (`[1, 64]`).
    std::uint32_t specMinHits { 1 }; ///< Minimum hits before trusting a `MapK` key.
    std::size_t prefixCacheSlots { 4 }; ///< Maximum cached prefix snapshots (`0` disables).
    herald::types::PrefixCachePrecision prefixCachePrecision { herald::types::PrefixCachePrecision::F16 }; ///< Prefix cache precision.
    Compute::KvCacheType kvCacheType { Compute::KvCacheType::F16 }; ///< Active on-device KV cache format.
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache context length (`[64, 262144]`).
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
    std::optional<std::size_t> gpuMoeLayers { std::nullopt }; ///< Offloaded MoE layers (`REQ-019-02`).
    std::size_t ubatch { 512 }; ///< Prefill microbatch size (`[64, 2048]`).
    std::string moeProfilePath { }; ///< Optional MoE expert activation profile input path.
    std::string moeProfileOutPath { }; ///< Optional MoE expert activation profile output path.
    double pcieFrac { -1.0 }; ///< Optional cold-miss GPU PCIe fraction.
    std::optional<std::size_t> maxGpus { std::nullopt }; ///< Maximum OpenCL GPUs to use.
    bool tensorParallel { false }; ///< Enable multi-GPU tensor parallelism.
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
    if (res.ec != std::errc { } || res.ptr != text.data() + text.size() || value < lo || value > hi) {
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

/// @brief Formats a `Compute::KvCacheType` enumerator for startup logs.
/// @param[in] kvType KV cache storage format.
/// @return Lowercase label.
/// @throws None (noexcept).
[[nodiscard]] std::string_view kvTypeLabel(Compute::KvCacheType kvType) noexcept
{
    switch (kvType) {
    case Compute::KvCacheType::F32:
        return "f32";
    case Compute::KvCacheType::F16:
        return "f16";
    case Compute::KvCacheType::Q8_0:
        return "q8_0";
    case Compute::KvCacheType::Q4_0:
        return "q4_0";
    default:
        return "f16";
    }
}

/// @brief Parses a `Compute::KvCacheType` string token.
/// @param[in] text Raw CLI argument.
/// @return Parsed format, or `std::nullopt`.
/// @throws None (noexcept).
[[nodiscard]] std::optional<Compute::KvCacheType> parseKvType(std::string_view text) noexcept
{
    if (text == "f32") {
        return Compute::KvCacheType::F32;
    }
    if (text == "f16") {
        return Compute::KvCacheType::F16;
    }
    if (text == "q8_0") {
        return Compute::KvCacheType::Q8_0;
    }
    if (text == "q4_0") {
        return Compute::KvCacheType::Q4_0;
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

/// @brief Prints command-line usage information to stdout.
/// @throws None.
void printUsage()
{
    std::cout << "Usage: herald [--host <ipv4>] [--port <port>] [--api-key <token>] [--model <gguf-path>] [--model-id <name>] "
                 "[--backend auto|opencl|cpu] [--kernel-profile auto|generic|x86_64/generic|amd/zen3|amd/gfx1200] "
                 "[--max-context <64..262144>] [--kv-grow|--no-kv-grow] [--kv-streaming|--no-kv-streaming] [--enable-thinking] [--kv-cache-type f16|q8_0|q4_0|f32] [--prefix-cache-type f16|q8_0|q4_0|f32] "
                 "[--prefix-cache-slots <0..64>] [--no-prefix-cache] [--max-connections <n>] [--max-queued <0..64>] "
                 "[--queue-timeout-ms <0..600000>] [--read-timeout-ms <ms>] [--cors-origin <origin>] "
                 "[--keep-alive-timeout-ms <0..600000>] [--max-keep-alive-requests <1..1024>] [--gpus auto|N] [--split-mode layer|tensor] [--tensor-parallel] [--gpu-moe-layers auto|N] [--ubatch <64..2048>] [--moe-profile <path>] [--moe-profile-out <path>] [--pcie-frac <0..1>] [--log-requests|--no-log-requests] [--no-mtp] [--mtp-drafts <1..3>] [--mtp-p-min <0..1>] [--pipeline-windows <1|2>] [--dflash-model <gguf-path>] [--no-qsa] "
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
        if (val.empty() || val.find_first_of("\r\n") != std::string_view::npos) {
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

/// @brief Parses backend, split, and kernel-profile enum flags.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if matched and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws std::bad_alloc if copying profile string fails.
[[nodiscard]] int parseEnumValueFlag(std::string_view arg, std::string_view val, CliOptions& opts)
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
        if (val == "auto") {
            opts.kernelProfile = Compute::KernelProfile::Auto;
            opts.kernelProfileOverride.clear();
        } else if (val == "generic") {
            opts.kernelProfile = Compute::KernelProfile::Generic;
            opts.kernelProfileOverride = "generic";
        } else if (val == "x86_64/generic" || val == "amd/zen3" || val == "amd/gfx1200") {
            opts.kernelProfile = Compute::KernelProfile::Auto;
            opts.kernelProfileOverride = std::string(val);
        } else {
            return -1;
        }
        return 1;
    }
    if (arg == "--split-mode") {
        if (val != "layer" && val != "tensor") {
            return -1;
        }
        opts.tensorParallel = (val == "tensor");
        return 1;
    }
    if (arg == "--kv-cache-type") {
        const std::optional<Compute::KvCacheType> kv = parseKvType(val);
        if (!kv) {
            return -1;
        }
        opts.kvCacheType = *kv;
        return 1;
    }
    if (arg == "--prefix-cache-type") {
        const std::optional<herald::types::PrefixCachePrecision> pc = parsePrefixPrecision(val);
        if (!pc) {
            return -1;
        }
        opts.prefixCachePrecision = *pc;
        return 1;
    }
    if (arg == "--spec-type") {
        const std::optional<Speculative::NgramKind> kind = Speculative::parseNgramKind(val);
        if (!kind) {
            return -1;
        }
        opts.specType = *kind;
        return 1;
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
        const std::optional<std::uint16_t> v = parseBounded<std::uint16_t>(val, 1, 65535);
        if (!v) {
            return -1;
        }
        opts.port = *v;
        return 1;
    }
    if (arg == "--max-context") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 64, 262144);
        if (!v) {
            return -1;
        }
        opts.maxContextTokens = *v;
        return 1;
    }
    if (arg == "--prefix-cache-slots") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 0, 64);
        if (!v) {
            return -1;
        }
        opts.prefixCacheSlots = *v;
        return 1;
    }
    if (arg == "--max-connections") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 1, 65535);
        if (!v) {
            return -1;
        }
        opts.maxConnections = *v;
        return 1;
    }
    if (arg == "--max-queued") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 0, 64);
        if (!v) {
            return -1;
        }
        opts.maxQueued = *v;
        return 1;
    }
    if (arg == "--queue-timeout-ms") {
        const std::optional<std::uint64_t> v = parseBounded<std::uint64_t>(val, 0, 600000);
        if (!v) {
            return -1;
        }
        opts.queueTimeoutMs = *v;
        return 1;
    }
    if (arg == "--read-timeout-ms") {
        const std::optional<int> v = parseBounded<int>(val, 100, 6000000);
        if (!v) {
            return -1;
        }
        opts.readTimeoutMs = *v;
        return 1;
    }
    if (arg == "--keep-alive-timeout-ms") {
        const std::optional<int> v = parseBounded<int>(val, 0, 600000);
        if (!v) {
            return -1;
        }
        opts.keepAliveTimeoutMs = *v;
        return 1;
    }
    if (arg == "--max-keep-alive-requests") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 1, 1024);
        if (!v) {
            return -1;
        }
        opts.maxKeepAliveRequests = *v;
        return 1;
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
        if (val == "auto") {
            opts.maxGpus = std::nullopt;
            return 1;
        }
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 1, 16);
        if (!v) {
            return -1;
        }
        opts.maxGpus = *v;
        return 1;
    }
    if (arg == "--gpu-moe-layers") {
        if (val == "auto") {
            opts.gpuMoeLayers = std::nullopt;
            return 1;
        }
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 0, 256);
        if (!v) {
            return -1;
        }
        opts.gpuMoeLayers = *v;
        return 1;
    }
    if (arg == "--ubatch") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 64, 2048);
        if (!v) {
            return -1;
        }
        opts.ubatch = *v;
        return 1;
    }
    if (arg == "--pcie-frac") {
        const std::optional<double> v = parseBounded<double>(val, 0.0, 1.0);
        if (!v) {
            return -1;
        }
        opts.pcieFrac = *v;
        return 1;
    }
    if (arg == "--mtp-drafts") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 1, 3);
        if (!v) {
            return -1;
        }
        opts.mtpDraftTokens = *v;
        return 1;
    }
    if (arg == "--mtp-p-min") {
        const std::optional<double> v = parseBounded<double>(val, 0.0, 1.0);
        if (!v) {
            return -1;
        }
        opts.mtpPMin = *v;
        return 1;
    }
    if (arg == "--pipeline-windows") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 1, 2);
        if (!v) {
            return -1;
        }
        opts.pipelineWindows = *v;
        return 1;
    }
    if (arg == "--spec-k") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 2, Speculative::maxSpecWindow);
        if (!v) {
            return -1;
        }
        opts.specK = *v;
        return 1;
    }
    if (arg == "--spec-n") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, Speculative::minKeyLength, Speculative::maxKeyLength);
        if (!v) {
            return -1;
        }
        opts.specN = *v;
        return 1;
    }
    if (arg == "--spec-m") {
        const std::optional<std::size_t> v = parseBounded<std::size_t>(val, 1, Speculative::maxContinuationLength);
        if (!v) {
            return -1;
        }
        opts.specM = *v;
        return 1;
    }
    if (arg == "--spec-min-hits") {
        const std::optional<std::uint32_t> v = parseBounded<std::uint32_t>(val, 1, 1000);
        if (!v) {
            return -1;
        }
        opts.specMinHits = *v;
        return 1;
    }
    return 0;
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
        if (arg == "--help" || arg == "-h") {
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
    std::expected<Gguf::MappedFile, Gguf::ErrorCode> probeMap = Gguf::MappedFile::openReadOnly(path);
    if (!probeMap) {
        return { };
    }
    std::expected<Gguf::FileView, Gguf::ErrorCode> probeView = Gguf::FileView::parse(probeMap->bytes());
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
void logBackends(std::string_view arch, const std::vector<std::shared_ptr<Compute::Backend>>& backends)
{
    for (std::size_t d = 0; d < backends.size(); ++d) {
        const std::shared_ptr<Compute::Backend>& b = backends[d];
        const Compute::DeviceTopologyInfo topo = b->deviceTopology();
        std::cout << "Using backend";
        if (arch == "qwen4exp" && backends.size() > 1) {
            std::cout << '[' << d << ']';
        }
        std::cout << ": " << b->info().name << " (" << b->info().deviceName << ", profile=" << b->info().kernelProfile;
        if (!topo.pciBdf.empty()) {
            const std::size_t totalMB = topo.totalMemBytes / (1000ULL * 1000ULL);
            const std::size_t freeMB = topo.freeMemBytes / (1000ULL * 1000ULL);
            std::cout << ", pci=" << topo.pciBdf << ", vram_free=" << freeMB << '/' << totalMB << " MB, pcie_bw=" << topo.estPcieBandwidthGBps << " GB/s";
        }
        std::cout << ")\n";
    }
}

/// @brief Enumerates and creates OpenCL backends or falls back to CPU (`REQ-008`).
/// @param[in] opts Parsed CLI options.
/// @param[in] arch Detected GGUF architecture.
/// @return Non-empty backend list, or empty when `--backend opencl` fails.
/// @throws std::bad_alloc if backend vector growth fails.
[[nodiscard]] std::vector<std::shared_ptr<Compute::Backend>> initialiseBackends(const CliOptions& opts, std::string_view arch)
{
    std::vector<std::shared_ptr<Compute::Backend>> backends;
    if (opts.backendMode != BackendMode::Cpu) {
        const OpenCL::DeviceSelection probeSel { .kernelProfile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride };
        const std::size_t availGpus = OpenCL::OpenCLBackend::enumerateDeviceCount(probeSel);
        const std::size_t maxForArch = (arch == "qwen4exp") ? opts.maxGpus.value_or(availGpus) : 1;
        const std::size_t targetGpus = std::min(availGpus, maxForArch);
        for (std::size_t d = 0; d < targetGpus; ++d) {
            const OpenCL::DeviceSelection sel { .deviceIndex = d, .kernelProfile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride };
            std::expected<std::unique_ptr<OpenCL::OpenCLBackend>, Compute::ErrorCode> ocl = OpenCL::OpenCLBackend::create(sel);
            if (ocl) {
                backends.push_back(std::shared_ptr<Compute::Backend>(std::move(*ocl)));
            } else if (d == 0 && opts.backendMode == BackendMode::OpenCL) {
                std::cerr << "OpenCL backend requested (--backend opencl) but unavailable\n";
                return { };
            } else {
                break;
            }
        }
        if (arch == "qwen4exp" && !opts.maxGpus.has_value() && backends.size() > 1) {
            std::stable_sort(backends.begin(), backends.end(), [](const std::shared_ptr<Compute::Backend>& lhs, const std::shared_ptr<Compute::Backend>& rhs) {
                const Compute::DeviceTopologyInfo lt = lhs->deviceTopology();
                const Compute::DeviceTopologyInfo rt = rhs->deviceTopology();
                const std::size_t lFree = lt.freeMemBytes > 0 ? lt.freeMemBytes : lt.totalMemBytes;
                const std::size_t rFree = rt.freeMemBytes > 0 ? rt.freeMemBytes : rt.totalMemBytes;
                return (lFree != rFree) ? (lFree < rFree) : (lt.estPcieBandwidthGBps < rt.estPcieBandwidthGBps);
            });
        }
        logBackends(arch, backends);
        if (backends.empty() && opts.backendMode == BackendMode::OpenCL) {
            std::cerr << "OpenCL backend requested (--backend opencl) but unavailable\n";
            return { };
        }
        if (backends.empty()) {
            std::cout << "OpenCL unavailable; falling back to CPU backend\n";
        }
    }
    if (backends.empty()) {
        std::shared_ptr<Compute::CpuBackend> cpu = std::make_shared<Compute::CpuBackend>(Compute::CpuOptions { .profile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride });
        std::cout << "Using backend: " << cpu->info().name << " (" << cpu->info().deviceName << ", profile=" << cpu->info().kernelProfile << ")\n";
        backends.push_back(std::move(cpu));
    }
    return backends;
}

/// @brief Loads a Qwen4Exp model runner and logs its active configuration (`REQ-019-02`).
/// @param[in] opts Parsed CLI options.
/// @param[in] specCfg Validated draftless speculation config.
/// @param[in] backends Initialised compute backends.
/// @return Owning runner on success, or `nullptr` on failure.
/// @throws std::bad_alloc if formatting startup logs fails.
[[nodiscard]] std::unique_ptr<herald::runner::Qwen4ExpModelRunner> loadQwen4Exp(
    const CliOptions& opts,
    const Speculative::NgramConfig& specCfg,
    std::vector<std::shared_ptr<Compute::Backend>> backends)
{
    herald::runner::Qwen4ExpRunnerOptions q4Opts;
    q4Opts.maxQueued = opts.maxQueued;
    q4Opts.queueTimeoutMs = opts.queueTimeoutMs;
    q4Opts.maxContextTokens = opts.maxContextTokens;
    q4Opts.kvGrow = opts.kvGrow;
    q4Opts.kvStreaming = opts.kvStreaming;
    q4Opts.enableThinking = opts.enableThinking;
    q4Opts.kvCacheType = opts.kvCacheType;
    q4Opts.prefixCacheSlots = opts.prefixCacheSlots;
    q4Opts.prefixCachePrecision = opts.prefixCachePrecision;
    q4Opts.gpuMoeLayers = opts.gpuMoeLayers;
    q4Opts.maxPrefillBatch = opts.ubatch;
    q4Opts.moeProfilePath = opts.moeProfilePath;
    q4Opts.moeProfileOutPath = opts.moeProfileOutPath;
    q4Opts.pcieFrac = opts.pcieFrac;
    q4Opts.tensorParallel = opts.tensorParallel;
    q4Opts.enableMtp = specCfg.enabled() ? false : opts.enableMtp;
    q4Opts.mtpDraftTokens = opts.mtpDraftTokens;
    q4Opts.mtpPMin = opts.mtpPMin;
    q4Opts.pipelineWindows = opts.pipelineWindows;
    q4Opts.dflashModelPath = opts.dflashModelPath;
    q4Opts.enableQsa = opts.enableQsa;
    q4Opts.specConfig = specCfg;
    std::expected<std::unique_ptr<herald::runner::Qwen4ExpModelRunner>, herald::types::APIError> loaded = herald::runner::Qwen4ExpModelRunner::loadFromFile(*opts.modelPath, std::move(backends), q4Opts);
    if (!loaded) {
        std::cerr << "Failed to load Qwen4Exp model: " << loaded.error().message << '\n';
        return nullptr;
    }
    std::cout << "Loaded Qwen4Exp GGUF v3 model (" << (*loaded)->config().numLayers << " trunk layers, gpus=" << (*loaded)->deviceCount()
              << ", kv_cache=" << kvTypeLabel(opts.kvCacheType) << ", prefix_cache=" << opts.prefixCacheSlots << "x" << precisionLabel(opts.prefixCachePrecision)
              << ", MTP=" << ((*loaded)->mtpActive() ? "enabled" : "disabled") << ((*loaded)->dflashActive() ? ", DFlash2=enabled" : "") << ")\n";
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
    const Speculative::NgramConfig& specCfg,
    std::shared_ptr<Compute::Backend> backend)
{
    herald::runner::Qwen35RunnerOptions runnerOpts;
    runnerOpts.maxQueued = opts.maxQueued;
    runnerOpts.queueTimeoutMs = opts.queueTimeoutMs;
    runnerOpts.maxContextTokens = opts.maxContextTokens;
    runnerOpts.enableThinking = opts.enableThinking;
    runnerOpts.enableMtp = specCfg.enabled() ? false : opts.enableMtp;
    runnerOpts.mtpDraftTokens = opts.mtpDraftTokens;
    runnerOpts.specConfig = specCfg;
    runnerOpts.prefixCacheSlots = opts.prefixCacheSlots;
    runnerOpts.prefixCachePrecision = opts.prefixCachePrecision;
    runnerOpts.kvCacheType = opts.kvCacheType;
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

/// @brief Runs the configured Herald inference server until signalled to stop (`REQ-001-01`).
/// @param[in] opts Parsed CLI options.
/// @return Process exit code (`EXIT_SUCCESS` or `EXIT_FAILURE`).
/// @throws std::bad_alloc if constructing server buffers fails.
[[nodiscard]] int runServer(const CliOptions& opts)
{
    struct sigaction ignorePipe { };
    ignorePipe.sa_handler = SIG_IGN;
    sigemptyset(&ignorePipe.sa_mask);
    (void)::sigaction(SIGPIPE, &ignorePipe, nullptr);
    herald::runner::DeterministicModelRunner deterministicRunner(4, "Hello from Herald.", opts.maxQueued, opts.queueTimeoutMs);
    std::unique_ptr<herald::runner::Qwen35ModelRunner> qwenRunner;
    std::unique_ptr<herald::runner::Qwen4ExpModelRunner> qwen4Runner;
    herald::runner::ModelRunner* activeRunner = &deterministicRunner;
    if (opts.modelPath) {
        const std::string arch = detectGgufArchitecture(*opts.modelPath);
        std::vector<std::shared_ptr<Compute::Backend>> backends = initialiseBackends(opts, arch);
        if (backends.empty()) {
            return EXIT_FAILURE;
        }
        const Speculative::NgramConfig specCfg = Speculative::NgramConfig {
            .kind = opts.specType, .n = opts.specN.value_or(Speculative::defaultKeyLength(opts.specType)), .m = opts.specM, .minHits = opts.specMinHits, .specK = opts.specK
        }
                                                     .validated();
        if (arch == "qwen4exp") {
            qwen4Runner = loadQwen4Exp(opts, specCfg, std::move(backends));
            if (!qwen4Runner) {
                return EXIT_FAILURE;
            }
            activeRunner = qwen4Runner.get();
        } else {
            qwenRunner = loadQwen35(opts, specCfg, backends.front());
            if (!qwenRunner) {
                return EXIT_FAILURE;
            }
            activeRunner = qwenRunner.get();
        }
    }
    herald::server::ServerConfig config;
    config.bearerToken = opts.apiKey;
    config.corsOrigin = opts.corsOrigin;
    config.logRequests = opts.logRequests;
    config.logErrors = true;
    config.modelId = (opts.modelId && !opts.modelId->empty()) ? *opts.modelId
                                                              : (opts.modelPath ? std::filesystem::path(*opts.modelPath).stem().string() : std::string("herald-deterministic"));
    herald::server::InferenceServer server(*activeRunner, std::move(config));
    herald::server::TcpServerConfig tcpCfg { .host = opts.host, .port = opts.port, .maxConnections = opts.maxConnections, .readTimeoutMs = opts.readTimeoutMs, .maxKeepAliveRequests = opts.maxKeepAliveRequests, .keepAliveTimeoutMs = opts.keepAliveTimeoutMs };
    std::expected<std::unique_ptr<herald::server::TcpServer>, std::string> tcpServer = herald::server::TcpServer::bind(server, std::move(tcpCfg));
    if (!tcpServer) {
        std::cerr << tcpServer.error() << '\n';
        return EXIT_FAILURE;
    }
    gTcpServer.store(tcpServer->get(), std::memory_order_release);
    struct sigaction stopAction { };
    stopAction.sa_handler = handleShutdownSignal;
    sigemptyset(&stopAction.sa_mask);
    (void)::sigaction(SIGINT, &stopAction, nullptr);
    (void)::sigaction(SIGTERM, &stopAction, nullptr);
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
