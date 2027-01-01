// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-07, REQ-019-02, REQ-020-03, REQ-021-03.
#include "CommandLine.hpp"

namespace herald::app {

/// @brief Parses a bounded integer or floating-point CLI value via `std::from_chars`.
/// @tparam T Arithmetic target type.
/// @param[in] text Input argument text.
/// @param[in] lo Inclusive lower bound.
/// @param[in] hi Inclusive upper bound.
/// @return Parsed value in `[lo, hi]`, or `std::nullopt`.
/// @throws None (noexcept).
/// @satisfies REQ-023-02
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
/// @satisfies REQ-019-02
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
/// @satisfies REQ-019-02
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
/// @satisfies REQ-019-02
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
/// @satisfies REQ-019-02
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
/// @satisfies REQ-019-02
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
/// @satisfies REQ-019-02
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
/// @satisfies REQ-023-01
void printUsage()
{
    std::cout << "Usage: herald [--host <ipv4>] [--port <port>] [--api-key <token>] [--model <gguf-path>] [--model-id <name>] "
                 "[--embed-model <gguf-path>] [--embed-model-id <name>] [--embed-backend auto|opencl|cpu] "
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
/// @satisfies REQ-023-01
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

/// @brief Parses embedding and auxiliary model path flags (`REQ-023-01`, `REQ-025-06`).
/// @param[in] arg Flag name.
/// @param[in] val Next argument string.
/// @param[in,out] opts Target options struct.
/// @return `1` if consumed and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws std::bad_alloc if copying strings fails.
/// @satisfies REQ-025-06
[[nodiscard]] int parseModelPathFlag(std::string_view arg, std::string_view val, CliOptions& opts)
{
    if (arg == "--embed-model") {
        if (val.empty()) {
            return -1;
        }
        opts.embedModelPath = std::string(val);
        return 1;
    }
    if (arg == "--embed-model-id") {
        if (val.empty()) {
            return -1;
        }
        opts.embedModelId = std::string(val);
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

/// @brief Parses string/enum server and backend flags taking one value.
/// @param[in] arg Flag name.
/// @param[in] val Next argument string.
/// @param[in,out] opts Target options struct.
/// @return `1` if consumed and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws std::bad_alloc if copying strings fails.
/// @satisfies REQ-023-01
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
    return parseModelPathFlag(arg, val, opts);
}

/// @brief Parses the `--kernel-profile` flag value.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if valid, `-1` if invalid.
/// @throws std::bad_alloc if copying profile string fails.
/// @satisfies REQ-023-03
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

/// @brief Parses a `BackendMode` string token (`REQ-023-03`).
/// @param[in] val Raw backend mode string.
/// @return Matching `BackendMode`, or `std::nullopt`.
/// @throws None (noexcept).
/// @satisfies REQ-023-03
[[nodiscard]] std::optional<BackendMode> parseBackendModeToken(std::string_view val) noexcept
{
    if (val == "auto") {
        return BackendMode::Auto;
    }
    if (val == "opencl") {
        return BackendMode::OpenCL;
    }
    if (val == "cpu") {
        return BackendMode::Cpu;
    }
    return std::nullopt;
}

/// @brief Parses `--backend`, `--embed-backend`, `--kernel-profile`, and `--split-mode` flags.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Target options struct.
/// @return `1` if matched and valid, `0` if unrecognised, `-1` if invalid value.
/// @throws std::bad_alloc if copying profile string fails.
/// @satisfies REQ-023-03
[[nodiscard]] int parseBackendOrProfileFlag(std::string_view arg, std::string_view val, CliOptions& opts)
{
    if ((arg == "--backend") || (arg == "--embed-backend")) {
        const std::optional<BackendMode> mode = parseBackendModeToken(val);
        if (!mode.has_value()) {
            return -1;
        }
        if (arg == "--backend") {
            opts.backendMode = *mode;
        } else {
            opts.embedBackendMode = *mode;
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
/// @satisfies REQ-023-02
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
/// @satisfies REQ-023-02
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
/// @satisfies REQ-023-01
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
/// @satisfies REQ-023-01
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
/// @satisfies REQ-023-02
[[nodiscard]] int parseServerNumericFlag(std::string_view arg, std::string_view val, CliOptions& opts) noexcept
{
    if (arg == "--port") {
        return assignBounded<std::uint16_t>(val, 1, 65535, opts.port);
    }
    if (arg == "--max-context") {
        const int rc = assignBounded<std::size_t>(val, 64, 262144, opts.maxContextTokens);
        if (rc == 1) {
            opts.maxContextExplicit = true;
        }
        return rc;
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
/// @satisfies REQ-020-03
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
/// @satisfies REQ-023-02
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
/// @satisfies REQ-023-01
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

} // namespace herald::app
