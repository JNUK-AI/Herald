#pragma once

// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-07, REQ-019-02, REQ-020-03, REQ-021-03.
#include "compute/CpuBackend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "herald/runner/Qwen35Runner.hpp"
#include "herald/runner/Qwen3EmbeddingRunner.hpp"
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
/// @brief Requested compute backend selection mode (`REQ-008`).
/// @satisfies REQ-023-03
enum class BackendMode : std::uint8_t {
    Auto, ///< Prefer OpenCL when available, falling back to `CpuBackend`.
    OpenCL, ///< Require `OpenCLBackend` (fail if unavailable).
    Cpu ///< Force `compute::CpuBackend`.
};

/// @brief Requested multi-GPU split strategy (`REQ-019-02`, `REQ-019-06`).
/// @satisfies REQ-019-02
enum class SplitMode : std::uint8_t {
    Auto, ///< Pick tensor parallelism only on symmetric fast links without DFlash2.
    Layer, ///< Pipeline-parallel layer splitting across devices.
    Tensor ///< Force tensor parallelism across devices.
};

/// @brief Parsed command-line options for the Herald server executable.
/// @satisfies REQ-023-01
struct CliOptions {
    std::string host { "127.0.0.1" }; ///< Bind IPv4 address.
    std::uint16_t port { 8080 }; ///< TCP listen port.
    std::optional<std::string> apiKey { }; ///< Optional Bearer API key (`RFC 6750`).
    std::optional<std::string> modelPath { }; ///< Optional GGUF v3 model path (`REQ-009`).
    std::optional<std::string> modelId { }; ///< Optional model ID advertised by `GET /v1/models` (`REQ-012-01`).
    std::optional<std::string> embedModelPath { }; ///< Optional GGUF v3 embedding model path (`REQ-025-06`).
    std::optional<std::string> embedModelId { }; ///< Optional embedding model ID advertised by `GET /v1/models` (`REQ-025-06`).
    std::optional<BackendMode> embedBackendMode { }; ///< Optional compute backend override for embeddings (`REQ-025-06`).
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
    bool maxContextExplicit { false }; ///< `true` when `--max-context` was explicitly passed on CLI (`REQ-025-06`).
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

[[nodiscard]] std::string_view precisionLabel(herald::types::PrefixCachePrecision prec) noexcept;
[[nodiscard]] std::string_view kvTypeLabel(compute::KvCacheType kvType) noexcept;
[[nodiscard]] std::string_view pleIoModeLabel(herald::runner::PleIoMode mode) noexcept;
void printUsage();
[[nodiscard]] std::optional<CliOptions> parseArgs(int argc, char* argv[]);

} // namespace herald::app
