// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-019-02.
#include "compute/CpuBackend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/InferenceServer.hpp"
#include "herald/ModelRunner.hpp"
#include "herald/Qwen35Runner.hpp"
#include "herald/Qwen4ExpRunner.hpp"
#include "herald/TcpServer.hpp"
#include "opencl/OpenCLBackend.hpp"
#include "speculative/NgramProposer.hpp"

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

/// @brief Minimal CLI parsing and signal wiring for the `herald` executable (`REQ-001-01`, `REQ-007-01`, `REQ-008`).
namespace {

/// @brief Active `TcpServer` pointer signaled by `SIGINT`/`SIGTERM` (async-signal-safe).
std::atomic<Herald::TcpServer*> gTcpServer { nullptr };

/// @brief Async-signal-safe handler requesting graceful `TcpServer` shutdown (`POSIX.1-2024`).
/// @param[in] signum Received POSIX signal number (unused).
/// @throws None (noexcept).
void handleShutdownSignal(int signum) noexcept
{
    (void)signum;
    if (auto* server = gTcpServer.load(std::memory_order_acquire))
        server->requestStop();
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
    std::optional<std::string> corsOrigin { }; ///< Optional `Access-Control-Allow-Origin` header value (`REQ-017-01`).
    BackendMode backendMode { BackendMode::Auto }; ///< Compute backend selection (`REQ-008`).
    Compute::KernelProfile kernelProfile { Compute::KernelProfile::Auto }; ///< Kernel hierarchy selection (`COMP-005`, `OCL-005`).
    std::string kernelProfileOverride { }; ///< Optional explicit profile (`"generic"`, `"x86_64/generic"`, `"amd/zen3"`, `"amd/gfx1200"`).
    bool enableMtp { true }; ///< Enables MTP speculative decoding when weights exist (`REQ-009`).
    bool enableQsa { true }; ///< Enables QSA sparse FlashAttention when indexer weights exist (`REQ-019-02`).
    std::size_t mtpDraftTokens { 2 }; ///< Speculative draft count per step (`[1, 3]`).
    double mtpPMin { 0.15 }; ///< Minimum top-1 draft probability to continue MTP chaining (`REQ-019-02`).
    std::size_t pipelineWindows { 1 }; ///< Speculative dual-GPU pipeline windows (`1` or `2`, `REQ-019-02`).
    std::string dflashModelPath { }; ///< Optional DFlash2 parallel block-diffusion draft GGUF path (`REQ-021-03`).
    Speculative::NgramKind specType { Speculative::NgramKind::Off }; ///< Draftless speculative decoding strategy (`REQ-020-03`).
    std::size_t specK { Speculative::maxSpecWindow }; ///< Total speculative verification window `[t0, d_1..d_{k-1}]` (`[2, 4]`, `REQ-020-03`).
    std::optional<std::size_t> specN { std::nullopt }; ///< Exact key length or minimum SAM match (`std::nullopt` = strategy default, `REQ-020-03`).
    std::size_t specM { Speculative::defaultContinuationLength }; ///< Maximum continuation length proposed per hit (`[1, 64]`, `REQ-020-03`).
    std::uint32_t specMinHits { 1 }; ///< Minimum hits before trusting a `MapK` key (`REQ-020-03`).
    std::size_t prefixCacheSlots { 4 }; ///< Maximum cached prefix snapshots (`0` disables prefix caching).
    Herald::PrefixCachePrecision prefixCachePrecision { Herald::PrefixCachePrecision::F16 }; ///< Prefix cache storage precision.
    Compute::KvCacheType kvCacheType { Compute::KvCacheType::F16 }; ///< Active on-device KV cache storage format (`f16`, `q8_0`, `q4_0`, `f32`).
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache context length (`[64, 262144]`, `REQ-009`).
    bool kvGrow { true }; ///< Grow-on-demand KV cache allocation (`--kv-grow` / `--no-kv-grow`, `REQ-019-02`).
    bool kvStreaming { true }; ///< Stream overflow KV to pinned host when VRAM headroom is exhausted (`--kv-streaming` / `--no-kv-streaming`, `REQ-019-02`).
    bool enableThinking { false }; ///< Default Qwen3.5 thinking mode when request omits `enable_thinking` (`REQ-009`).
    std::size_t maxConnections { 16 }; ///< Worker thread count serving concurrent TCP connections (`REQ-004-01`).
    std::size_t maxQueued { 8 }; ///< Maximum queued inference requests before immediate `429` (`REQ-014-01`).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum FIFO queue wait time in milliseconds (`REQ-014-01`).
    int readTimeoutMs { 30000 }; ///< Per-socket read/write timeout in milliseconds (`REQ-008`).
    int keepAliveTimeoutMs { 5000 }; ///< Idle wait between keep-alive requests in milliseconds (`REQ-017-01`).
    std::size_t maxKeepAliveRequests { 64 }; ///< Maximum sequential requests per persistent connection (`REQ-017-01`).
    bool logRequests { true }; ///< Emit compact JSON access log lines to `stderr` (`REQ-018-07`).
    std::optional<std::size_t> gpuMoeLayers { std::nullopt }; ///< Offloaded MoE layers (`std::nullopt` = auto, `REQ-008`, `REQ-019-02`).
    std::size_t ubatch { 512 }; ///< Prefill microbatch size (`[64, 2048]`, `REQ-019-02`).
    std::string moeProfilePath { }; ///< Optional MoE expert activation profile input path (`REQ-019-02`).
    std::string moeProfileOutPath { }; ///< Optional MoE expert activation profile output path (`REQ-019-02`).
    double pcieFrac { -1.0 }; ///< Optional cold-miss GPU PCIe fraction (`< 0` = auto, `REQ-019-02`).
    std::optional<std::size_t> maxGpus { std::nullopt }; ///< Maximum OpenCL GPUs to use (`std::nullopt` = auto, `REQ-008`, `REQ-019-02`).
    bool tensorParallel { false }; ///< Enable multi-GPU tensor parallelism (`--tensor-parallel` / `--split-mode tensor`, `REQ-008`, `REQ-019-02`).
    bool showHelp { false }; ///< Print usage and exit cleanly when `true`.
};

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
        if (arg == "--host" && i + 1 < argc) {
            opts.host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            const std::string_view portStr(argv[++i]);
            std::uint16_t port = 0;
            const auto [ptr, ec] = std::from_chars(portStr.data(), portStr.data() + portStr.size(), port);
            if (ec != std::errc { } || ptr != portStr.data() + portStr.size() || port == 0)
                return std::nullopt;
            opts.port = port;
        } else if (arg == "--api-key" && i + 1 < argc) {
            opts.apiKey = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            opts.modelPath = argv[++i];
        } else if (arg == "--model-id" && i + 1 < argc) {
            opts.modelId = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            const std::string_view mode(argv[++i]);
            if (mode == "auto")
                opts.backendMode = BackendMode::Auto;
            else if (mode == "opencl")
                opts.backendMode = BackendMode::OpenCL;
            else if (mode == "cpu")
                opts.backendMode = BackendMode::Cpu;
            else
                return std::nullopt;
        } else if (arg == "--kernel-profile" && i + 1 < argc) {
            const std::string_view profile(argv[++i]);
            if (profile == "auto") {
                opts.kernelProfile = Compute::KernelProfile::Auto;
                opts.kernelProfileOverride.clear();
            } else if (profile == "generic") {
                opts.kernelProfile = Compute::KernelProfile::Generic;
                opts.kernelProfileOverride = "generic";
            } else if (profile == "x86_64/generic" || profile == "amd/zen3" || profile == "amd/gfx1200") {
                opts.kernelProfile = Compute::KernelProfile::Auto;
                opts.kernelProfileOverride = std::string(profile);
            } else {
                return std::nullopt;
            }
        } else if (arg == "--max-context" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t maxCtx = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), maxCtx);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || maxCtx < 64 || maxCtx > 262144)
                return std::nullopt;
            opts.maxContextTokens = maxCtx;
        } else if (arg == "--kv-grow") {
            opts.kvGrow = true;
        } else if (arg == "--no-kv-grow") {
            opts.kvGrow = false;
        } else if (arg == "--kv-streaming") {
            opts.kvStreaming = true;
        } else if (arg == "--no-kv-streaming") {
            opts.kvStreaming = false;
        } else if (arg == "--enable-thinking") {
            opts.enableThinking = true;
        } else if (arg == "--kv-cache-type" && i + 1 < argc) {
            const std::string_view typeStr(argv[++i]);
            if (typeStr == "f32")
                opts.kvCacheType = Compute::KvCacheType::F32;
            else if (typeStr == "f16")
                opts.kvCacheType = Compute::KvCacheType::F16;
            else if (typeStr == "q8_0")
                opts.kvCacheType = Compute::KvCacheType::Q8_0;
            else if (typeStr == "q4_0")
                opts.kvCacheType = Compute::KvCacheType::Q4_0;
            else
                return std::nullopt;
        } else if (arg == "--prefix-cache-type" && i + 1 < argc) {
            const std::string_view typeStr(argv[++i]);
            if (typeStr == "f32")
                opts.prefixCachePrecision = Herald::PrefixCachePrecision::F32;
            else if (typeStr == "f16")
                opts.prefixCachePrecision = Herald::PrefixCachePrecision::F16;
            else if (typeStr == "q8_0")
                opts.prefixCachePrecision = Herald::PrefixCachePrecision::Q8_0;
            else if (typeStr == "q4_0")
                opts.prefixCachePrecision = Herald::PrefixCachePrecision::Q4_0;
            else
                return std::nullopt;
        } else if (arg == "--prefix-cache-slots" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t slots = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), slots);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || slots > 64)
                return std::nullopt;
            opts.prefixCacheSlots = slots;
        } else if (arg == "--no-prefix-cache") {
            opts.prefixCacheSlots = 0;
        } else if (arg == "--max-connections" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t maxConn = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), maxConn);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || maxConn == 0)
                return std::nullopt;
            opts.maxConnections = maxConn;
        } else if (arg == "--max-queued" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t maxQ = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), maxQ);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || maxQ > 64)
                return std::nullopt;
            opts.maxQueued = maxQ;
        } else if (arg == "--queue-timeout-ms" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::uint64_t timeoutMs = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), timeoutMs);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || timeoutMs > 600000)
                return std::nullopt;
            opts.queueTimeoutMs = timeoutMs;
        } else if (arg == "--read-timeout-ms" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            int timeoutMs = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), timeoutMs);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || timeoutMs < 100)
                return std::nullopt;
            opts.readTimeoutMs = timeoutMs;
        } else if (arg == "--cors-origin" && i + 1 < argc) {
            const std::string_view origin(argv[++i]);
            if (origin.empty() || origin.find_first_of("\r\n") != std::string_view::npos)
                return std::nullopt;
            opts.corsOrigin = std::string(origin);
        } else if (arg == "--keep-alive-timeout-ms" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            int kaMs = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), kaMs);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || kaMs < 0 || kaMs > 600000)
                return std::nullopt;
            opts.keepAliveTimeoutMs = kaMs;
        } else if (arg == "--max-keep-alive-requests" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t maxKa = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), maxKa);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || maxKa < 1 || maxKa > 1024)
                return std::nullopt;
            opts.maxKeepAliveRequests = maxKa;
        } else if (arg == "--gpus" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            if (valStr == "auto") {
                opts.maxGpus = std::nullopt;
            } else {
                std::size_t count = 0;
                const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), count);
                if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || count < 1 || count > 16)
                    return std::nullopt;
                opts.maxGpus = count;
            }
        } else if (arg == "--tensor-parallel") {
            opts.tensorParallel = true;
        } else if (arg == "--split-mode" && i + 1 < argc) {
            const std::string_view mode(argv[++i]);
            if (mode == "layer")
                opts.tensorParallel = false;
            else if (mode == "tensor")
                opts.tensorParallel = true;
            else
                return std::nullopt;
        } else if (arg == "--gpu-moe-layers" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            if (valStr == "auto") {
                opts.gpuMoeLayers = std::nullopt;
            } else {
                std::size_t count = 0;
                const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), count);
                if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || count > 256)
                    return std::nullopt;
                opts.gpuMoeLayers = count;
            }
        } else if (arg == "--ubatch" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t val = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), val);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || val < 64 || val > 2048)
                return std::nullopt;
            opts.ubatch = val;
        } else if (arg == "--moe-profile" && i + 1 < argc) {
            opts.moeProfilePath = argv[++i];
        } else if (arg == "--moe-profile-out" && i + 1 < argc) {
            opts.moeProfileOutPath = argv[++i];
        } else if (arg == "--pcie-frac" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            double frac = -1.0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), frac);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || frac < 0.0 || frac > 1.0)
                return std::nullopt;
            opts.pcieFrac = frac;
        } else if (arg == "--log-requests") {
            opts.logRequests = true;
        } else if (arg == "--no-log-requests") {
            opts.logRequests = false;
        } else if (arg == "--no-mtp") {
            opts.enableMtp = false;
        } else if (arg == "--no-qsa") {
            opts.enableQsa = false;
        } else if (arg == "--mtp-drafts" && i + 1 < argc) {
            const std::string_view draftStr(argv[++i]);
            std::size_t drafts = 0;
            const auto [ptr, ec] = std::from_chars(draftStr.data(), draftStr.data() + draftStr.size(), drafts);
            if (ec != std::errc { } || ptr != draftStr.data() + draftStr.size() || drafts < 1 || drafts > 3)
                return std::nullopt;
            opts.mtpDraftTokens = drafts;
        } else if (arg == "--mtp-p-min" && i + 1 < argc) {
            const std::string_view pStr(argv[++i]);
            double pMin = 0.15;
            const auto [ptr, ec] = std::from_chars(pStr.data(), pStr.data() + pStr.size(), pMin);
            if (ec != std::errc { } || ptr != pStr.data() + pStr.size() || pMin < 0.0 || pMin > 1.0)
                return std::nullopt;
            opts.mtpPMin = pMin;
        } else if (arg == "--pipeline-windows" && i + 1 < argc) {
            const std::string_view wStr(argv[++i]);
            std::size_t wins = 1;
            const auto [ptr, ec] = std::from_chars(wStr.data(), wStr.data() + wStr.size(), wins);
            if (ec != std::errc { } || ptr != wStr.data() + wStr.size() || (wins != 1 && wins != 2))
                return std::nullopt;
            opts.pipelineWindows = wins;
        } else if (arg == "--dflash-model" && i + 1 < argc) {
            opts.dflashModelPath = argv[++i];
            if (opts.dflashModelPath.empty())
                return std::nullopt;
        } else if (arg == "--spec-type" && i + 1 < argc) {
            const auto parsed = Speculative::parseNgramKind(argv[++i]);
            if (!parsed)
                return std::nullopt;
            opts.specType = *parsed;
        } else if (arg == "--spec-k" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t val = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), val);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || val < 2 || val > Speculative::maxSpecWindow)
                return std::nullopt;
            opts.specK = val;
        } else if (arg == "--spec-n" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t val = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), val);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || val < Speculative::minKeyLength || val > Speculative::maxKeyLength)
                return std::nullopt;
            opts.specN = val;
        } else if (arg == "--spec-m" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::size_t val = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), val);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || val < 1 || val > Speculative::maxContinuationLength)
                return std::nullopt;
            opts.specM = val;
        } else if (arg == "--spec-min-hits" && i + 1 < argc) {
            const std::string_view valStr(argv[++i]);
            std::uint32_t val = 0;
            const auto [ptr, ec] = std::from_chars(valStr.data(), valStr.data() + valStr.size(), val);
            if (ec != std::errc { } || ptr != valStr.data() + valStr.size() || val < 1 || val > 1000)
                return std::nullopt;
            opts.specMinHits = val;
        } else {
            return std::nullopt;
        }
    }
    return opts;
}

} // namespace

/// @brief Entry point for the Herald OpenAI-compatible GGUF inference server (`REQ-001-01`..`REQ-011`).
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return `EXIT_SUCCESS` on clean exit, `EXIT_FAILURE` on startup error.
/// @throws None (catches fatal startup errors as exit codes).
int main(int argc, char* argv[])
{
    const auto opts = parseArgs(argc, argv);
    if (!opts) {
        printUsage();
        return EXIT_FAILURE;
    }
    if (opts->showHelp) {
        printUsage();
        return EXIT_SUCCESS;
    }

    // Ignore SIGPIPE so abrupt SSE client disconnects fail send() instead of killing the process (REQ-003-01).
    struct sigaction ignorePipe { };
    ignorePipe.sa_handler = SIG_IGN;
    sigemptyset(&ignorePipe.sa_mask);
    (void)::sigaction(SIGPIPE, &ignorePipe, nullptr);

    Herald::DeterministicModelRunner deterministicRunner(4, "Hello from Herald.", opts->maxQueued, opts->queueTimeoutMs);
    std::unique_ptr<Herald::Qwen35ModelRunner> qwenRunner;
    std::unique_ptr<Herald::Qwen4ExpModelRunner> qwen4Runner;
    Herald::ModelRunner* activeRunner = &deterministicRunner;

    if (opts->modelPath) {
        // Detect GGUF architecture before dispatching runner and sizing OpenCL device count (REQ-019-02).
        std::string arch;
        if (auto probeMap = Gguf::MappedFile::openReadOnly(*opts->modelPath); probeMap) {
            if (auto probeView = Gguf::FileView::parse(probeMap->bytes()); probeView) {
                if (auto archVal = probeView->getString("general.architecture"); archVal)
                    arch = std::string(*archVal);
            }
        }

        std::vector<std::shared_ptr<Compute::Backend>> backends;
        if (opts->backendMode != BackendMode::Cpu) {
            const OpenCL::DeviceSelection probeSel {
                .kernelProfile = opts->kernelProfile,
                .profileOverride = opts->kernelProfileOverride
            };
            const std::size_t availGpus = OpenCL::OpenCLBackend::enumerateDeviceCount(probeSel);
            const std::size_t maxForArch = (arch == "qwen4exp") ? (opts->maxGpus.value_or(availGpus)) : 1;
            const std::size_t targetGpus = std::min(availGpus, maxForArch);
            for (std::size_t d = 0; d < targetGpus; ++d) {
                const OpenCL::DeviceSelection sel {
                    .deviceIndex = d,
                    .kernelProfile = opts->kernelProfile,
                    .profileOverride = opts->kernelProfileOverride
                };
                if (auto ocl = OpenCL::OpenCLBackend::create(sel); ocl) {
                    auto b = std::shared_ptr<Compute::Backend>(std::move(*ocl));
                    backends.push_back(std::move(b));
                } else if (d == 0 && opts->backendMode == BackendMode::OpenCL) {
                    std::cerr << "OpenCL backend requested (--backend opencl) but unavailable\n";
                    return EXIT_FAILURE;
                } else {
                    break;
                }
            }
            // REQ-008: When --gpus auto selects multiple GPUs, sort ascending by
            // (freeMemBytes, estPcieBandwidthGBps) so the heavier / latency-critical
            // final stage (output.weight + blk.40 MTP + more experts) lands on the
            // GPU with higher free VRAM and upstream PCIe bandwidth.
            if (arch == "qwen4exp" && !opts->maxGpus.has_value() && backends.size() > 1) {
                std::stable_sort(
                    backends.begin(),
                    backends.end(),
                    [](const std::shared_ptr<Compute::Backend>& lhs, const std::shared_ptr<Compute::Backend>& rhs) {
                        const auto lt = lhs->deviceTopology();
                        const auto rt = rhs->deviceTopology();
                        const std::size_t lFree = lt.freeMemBytes > 0 ? lt.freeMemBytes : lt.totalMemBytes;
                        const std::size_t rFree = rt.freeMemBytes > 0 ? rt.freeMemBytes : rt.totalMemBytes;
                        if (lFree != rFree)
                            return lFree < rFree;
                        return lt.estPcieBandwidthGBps < rt.estPcieBandwidthGBps;
                    });
            }
            for (std::size_t d = 0; d < backends.size(); ++d) {
                const auto& b = backends[d];
                const auto topo = b->deviceTopology();
                if (arch == "qwen4exp" && backends.size() > 1) {
                    std::cout << "Using backend[" << d << "]: " << b->info().name
                              << " (" << b->info().deviceName
                              << ", profile=" << b->info().kernelProfile;
                } else {
                    std::cout << "Using backend: " << b->info().name
                              << " (" << b->info().deviceName
                              << ", profile=" << b->info().kernelProfile;
                }
                if (!topo.pciBdf.empty()) {
                    const std::size_t totalMiB = topo.totalMemBytes / (1024ULL * 1024ULL);
                    const std::size_t freeMiB = topo.freeMemBytes / (1024ULL * 1024ULL);
                    std::cout << ", pci=" << topo.pciBdf
                              << ", vram_free=" << freeMiB << '/' << totalMiB << " MiB"
                              << ", pcie_bw=" << topo.estPcieBandwidthGBps << " GB/s";
                }
                std::cout << ")\n";
            }
            if (backends.empty()) {
                if (opts->backendMode == BackendMode::OpenCL) {
                    std::cerr << "OpenCL backend requested (--backend opencl) but unavailable\n";
                    return EXIT_FAILURE;
                }
                std::cout << "OpenCL unavailable; falling back to CPU backend\n";
            }
        }
        if (backends.empty()) {
            auto cpu = std::make_shared<Compute::CpuBackend>(Compute::CpuOptions {
                .profile = opts->kernelProfile,
                .profileOverride = opts->kernelProfileOverride });
            std::cout << "Using backend: " << cpu->info().name
                      << " (" << cpu->info().deviceName
                      << ", profile=" << cpu->info().kernelProfile << ")\n";
            backends.push_back(std::move(cpu));
        }
        std::shared_ptr<Compute::Backend> backend = backends.front();

        const Speculative::NgramConfig specCfg = Speculative::NgramConfig {
            .kind = opts->specType,
            .n = opts->specN.value_or(Speculative::defaultKeyLength(opts->specType)),
            .m = opts->specM,
            .minHits = opts->specMinHits,
            .specK = opts->specK
        }
                                                     .validated();

        if (arch == "qwen4exp") {
            Herald::Qwen4ExpRunnerOptions q4Opts;
            q4Opts.maxQueued = opts->maxQueued;
            q4Opts.queueTimeoutMs = opts->queueTimeoutMs;
            q4Opts.maxContextTokens = opts->maxContextTokens;
            q4Opts.kvGrow = opts->kvGrow;
            q4Opts.kvStreaming = opts->kvStreaming;
            q4Opts.enableThinking = opts->enableThinking;
            q4Opts.kvCacheType = opts->kvCacheType;
            q4Opts.prefixCacheSlots = opts->prefixCacheSlots;
            q4Opts.prefixCachePrecision = opts->prefixCachePrecision;
            q4Opts.gpuMoeLayers = opts->gpuMoeLayers;
            q4Opts.maxPrefillBatch = opts->ubatch;
            q4Opts.moeProfilePath = opts->moeProfilePath;
            q4Opts.moeProfileOutPath = opts->moeProfileOutPath;
            q4Opts.pcieFrac = opts->pcieFrac;
            q4Opts.tensorParallel = opts->tensorParallel;
            q4Opts.enableMtp = specCfg.enabled() ? false : opts->enableMtp;
            q4Opts.mtpDraftTokens = opts->mtpDraftTokens;
            q4Opts.mtpPMin = opts->mtpPMin;
            q4Opts.pipelineWindows = opts->pipelineWindows;
            q4Opts.dflashModelPath = opts->dflashModelPath;
            q4Opts.enableQsa = opts->enableQsa;
            q4Opts.specConfig = specCfg;
            auto loaded = Herald::Qwen4ExpModelRunner::loadFromFile(*opts->modelPath, std::move(backends), q4Opts);
            if (!loaded) {
                std::cerr << "Failed to load Qwen4Exp model: " << loaded.error().message << '\n';
                return EXIT_FAILURE;
            }
            qwen4Runner = std::move(*loaded);
            activeRunner = qwen4Runner.get();
            std::size_t pleCount = 0;
            for (const bool hasPle : qwen4Runner->config().pleLayers) {
                if (hasPle)
                    ++pleCount;
            }
            std::string splitStr;
            const auto& counts = qwen4Runner->perDeviceLayerCounts();
            if (qwen4Runner->tensorParallelActive()) {
                splitStr = "TP " + std::to_string(qwen4Runner->config().numLayers) + "x" + std::to_string(counts.size());
            } else {
                for (std::size_t d = 0; d < counts.size(); ++d) {
                    if (d > 0)
                        splitStr.push_back('+');
                    splitStr.append(std::to_string(counts[d]));
                }
            }
            const std::string_view pcName = [&]() noexcept -> std::string_view {
                switch (opts->prefixCachePrecision) {
                case Herald::PrefixCachePrecision::F32:
                    return "f32";
                case Herald::PrefixCachePrecision::F16:
                    return "f16";
                case Herald::PrefixCachePrecision::Q8_0:
                    return "q8_0";
                case Herald::PrefixCachePrecision::Q4_0:
                    return "q4_0";
                }
                return "f16";
            }();
            const std::string_view kvName = [&]() noexcept -> std::string_view {
                switch (opts->kvCacheType) {
                case Compute::KvCacheType::F32:
                    return "f32";
                case Compute::KvCacheType::F16:
                    return "f16";
                case Compute::KvCacheType::Q8_0:
                    return "q8_0";
                case Compute::KvCacheType::Q4_0:
                    return "q4_0";
                }
                return "f16";
            }();
            std::cout << "Loaded Qwen4Exp GGUF v3 model (" << qwen4Runner->config().numLayers
                      << " trunk layers, gpus=" << qwen4Runner->deviceCount()
                      << " [" << splitStr
                      << "], hc=" << qwen4Runner->config().hcCount
                      << ", experts=" << qwen4Runner->config().expertCount
                      << "/top-" << qwen4Runner->config().expertUsedCount
                      << ", ple_layers=" << pleCount
                      << ", gpu_moe_layers=" << qwen4Runner->gpuMoeLayerCount() << '/' << qwen4Runner->config().numLayers
                      << ", vocab=" << qwen4Runner->config().vocabSize
                      << ", max_ctx=" << opts->maxContextTokens
                      << ", kv_cache=" << kvName
                      << ", prefix_cache=" << (opts->prefixCacheSlots > 0 ? (std::to_string(opts->prefixCacheSlots) + "x" + std::string(pcName)) : "disabled")
                      << ", MTP=" << (qwen4Runner->mtpActive() ? ("enabled (drafts=" + std::to_string(opts->mtpDraftTokens) + ")") : "disabled")
                      << (qwen4Runner->dflashActive() ? ", DFlash2=enabled" : "")
                      << ", QSA=" << (qwen4Runner->qsaActive() ? ("top-" + std::to_string(qwen4Runner->config().indexerTopK) + "/pool-" + std::to_string(qwen4Runner->config().indexerCompressRatio)) : "disabled")
                      << (specCfg.enabled()
                                 ? (", spec=" + std::string(Speculative::ngramKindName(specCfg.kind))
                                       + "(k=" + std::to_string(specCfg.specK)
                                       + ",n=" + std::to_string(specCfg.n)
                                       + ",m=" + std::to_string(specCfg.m) + ")")
                                 : "")
                      << ", queue=" << opts->maxQueued << "@" << opts->queueTimeoutMs << "ms)\n";
        } else {
            Herald::Qwen35RunnerOptions runnerOpts;
            runnerOpts.maxQueued = opts->maxQueued;
            runnerOpts.queueTimeoutMs = opts->queueTimeoutMs;
            runnerOpts.maxContextTokens = opts->maxContextTokens;
            runnerOpts.enableThinking = opts->enableThinking;
            runnerOpts.enableMtp = specCfg.enabled() ? false : opts->enableMtp;
            runnerOpts.mtpDraftTokens = opts->mtpDraftTokens;
            runnerOpts.specConfig = specCfg;
            runnerOpts.prefixCacheSlots = opts->prefixCacheSlots;
            runnerOpts.prefixCachePrecision = opts->prefixCachePrecision;
            runnerOpts.kvCacheType = opts->kvCacheType;
            auto loaded = Herald::Qwen35ModelRunner::loadFromFile(*opts->modelPath, std::move(backend), runnerOpts);
            if (!loaded) {
                std::cerr << "Failed to load Qwen3.5 model: " << loaded.error().message << '\n';
                return EXIT_FAILURE;
            }
            qwenRunner = std::move(*loaded);
            activeRunner = qwenRunner.get();
            const std::string_view pcName = [&]() noexcept -> std::string_view {
                switch (opts->prefixCachePrecision) {
                case Herald::PrefixCachePrecision::F32:
                    return "f32";
                case Herald::PrefixCachePrecision::F16:
                    return "f16";
                case Herald::PrefixCachePrecision::Q8_0:
                    return "q8_0";
                case Herald::PrefixCachePrecision::Q4_0:
                    return "q4_0";
                }
                return "f16";
            }();
            const std::string_view kvName = [&]() noexcept -> std::string_view {
                switch (opts->kvCacheType) {
                case Compute::KvCacheType::F32:
                    return "f32";
                case Compute::KvCacheType::F16:
                    return "f16";
                case Compute::KvCacheType::Q8_0:
                    return "q8_0";
                case Compute::KvCacheType::Q4_0:
                    return "q4_0";
                }
                return "f16";
            }();
            std::cout << "Loaded Qwen3.5 GGUF v3 model (" << qwenRunner->config().numLayers
                      << " trunk layers, vocab=" << qwenRunner->config().vocabSize
                      << ", max_ctx=" << opts->maxContextTokens
                      << ", kv_cache=" << kvName
                      << ", queue=" << opts->maxQueued << "@" << opts->queueTimeoutMs << "ms"
                      << ", prefix_cache=" << (opts->prefixCacheSlots > 0 ? (std::to_string(opts->prefixCacheSlots) + "x" + std::string(pcName)) : "disabled")
                      << ", MTP=" << (qwenRunner->mtpActive() ? ("enabled (drafts=" + std::to_string(opts->mtpDraftTokens) + ")") : "disabled")
                      << (specCfg.enabled()
                                 ? (", spec=" + std::string(Speculative::ngramKindName(specCfg.kind))
                                       + "(k=" + std::to_string(specCfg.specK)
                                       + ",n=" + std::to_string(specCfg.n)
                                       + ",m=" + std::to_string(specCfg.m) + ")")
                                 : "")
                      << ")\n";
        }
    }

    Herald::ServerConfig config;
    config.bearerToken = opts->apiKey;
    config.corsOrigin = opts->corsOrigin;
    config.logRequests = opts->logRequests;
    config.logErrors = true;
    if (opts->modelId && !opts->modelId->empty()) {
        config.modelId = *opts->modelId;
    } else if (opts->modelPath) {
        config.modelId = std::filesystem::path(*opts->modelPath).stem().string();
    } else {
        config.modelId = "herald-deterministic";
    }
    Herald::InferenceServer server(*activeRunner, std::move(config));

    Herald::TcpServerConfig tcpCfg;
    tcpCfg.host = opts->host;
    tcpCfg.port = opts->port;
    tcpCfg.maxConnections = opts->maxConnections;
    tcpCfg.readTimeoutMs = opts->readTimeoutMs;
    tcpCfg.keepAliveTimeoutMs = opts->keepAliveTimeoutMs;
    tcpCfg.maxKeepAliveRequests = opts->maxKeepAliveRequests;

    auto tcpServer = Herald::TcpServer::bind(server, std::move(tcpCfg));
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

    std::cout << "Herald listening on http://" << opts->host << ':' << tcpServer->get()->boundPort() // sec-allow
              << "/v1/chat/completions\n"
              << std::flush;

    tcpServer->get()->serve();
    gTcpServer.store(nullptr, std::memory_order_release);
    return EXIT_SUCCESS;
}
