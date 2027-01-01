#pragma once

#include "compute/Backend.hpp"
#include "gguf/ShardedFile.hpp"
#include "herald/runner/DFlash2Drafter.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "speculative/NgramProposer.hpp"
#include "tokenizer/BpeTokenizer.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace herald::runner {

namespace detail {

    /// @brief Shape parameters for grouped RMSNorm (`REQ-019-01`).
    /// @satisfies REQ-019-04
    struct GroupedNormShape {
        std::size_t groups { 0 }; ///< Number of Hyper-Connection streams (`hcCount`).
        std::size_t groupSize { 0 }; ///< Elements per stream (`hiddenDim`).
        float eps { 1e-6F }; ///< Stability epsilon.
    };

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `Qwen4ExpModelRunner` failures (`REQ-004-01`, `REQ-019-01`).
    /// @param[in] message Human-readable error message.
    /// @param[in] code Optional machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    /// @satisfies REQ-004-01
    [[nodiscard]] herald::types::APIError runnerError(std::string message, std::string code = "qwen4exp_error");

    /// @brief Computes `1 / (1 + exp(-x))` (`REQ-019-01`).
    /// @param[in] x Scalar logit.
    /// @return Sigmoid probability in `[0, 1]`.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-04
    [[nodiscard]] float sigmoid(float x) noexcept;

    /// @brief Computes `x * sigmoid(x)` (`REQ-019-01`).
    /// @param[in] x Scalar activation.
    /// @return SiLU output.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-04
    [[nodiscard]] float silu(float x) noexcept;

    /// @brief Computes `floor(amount * weight / totalWeight)` without 64-bit integer overflow (`REQ-008`, `REQ-019-01`).
    /// @param[in] weight Numerator share weight for the target device.
    /// @param[in] totalWeight Denominator total weight across eligible devices.
    /// @param[in] amount Total byte amount to apportion.
    /// @return Clamped share in `[0, amount]`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t proportionalShare(std::size_t weight, std::size_t totalWeight, std::size_t amount) noexcept;

    /// @brief Converts raw bytes of a quantized tensor row into `out` floats (`REQ-019-01`, `GGUF-003`).
    /// @param[in] src Pointer to the encoded row bytes.
    /// @param[in] type Quantization/element format.
    /// @param[in] count Number of logical elements in the row.
    /// @param[out] out Output float pointer of length `count`.
    /// @return `true` if `type` is supported, `false` otherwise.
    /// @throws None (noexcept).
    [[nodiscard]] bool dequantizeRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept;

    /// @brief Computes grouped RMSNorm over `shape.groups` independent vectors (`REQ-019-01`).
    /// @param[in] x Input buffer `[groups * groupSize]`.
    /// @param[in] w Per-element folded RMSNorm gamma `[groups * groupSize]` or broadcast `[groupSize]`.
    /// @param[in] shape Group count, group size, and stability epsilon.
    /// @param[out] out Output buffer `[groups * groupSize]`.
    /// @throws None (noexcept).
    void groupedRmsNorm(const float* x, std::span<const float> w, const GroupedNormShape& shape, float* out) noexcept;

    /// @brief Releases a compute backend buffer handle and resets it to `invalidBufferId` (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] backend Compute backend owning `id`.
    /// @param[in,out] id Buffer handle to release.
    /// @throws None (noexcept).
    void releaseComputeBuffer(compute::Backend& backend, compute::BufferId& id) noexcept;

    /// @brief Releases a compute backend buffer handle by value without resetting the caller's copy (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] backend Compute backend owning `id`.
    /// @param[in] id Buffer handle to release.
    /// @throws None (noexcept).
    void releaseComputeBufferId(compute::Backend& backend, compute::BufferId id) noexcept;

    /// @brief Clamps MoE worker thread count into `[1, 16]` (`REQ-019-01`).
    /// @param[in] requested Requested thread count (`0` uses hardware concurrency).
    /// @return Clamped thread count in `[1, 16]`.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-08
    [[nodiscard]] std::size_t resolveMoeThreads(std::size_t requested) noexcept;

    /// @brief Converts a `compute::ErrorCode` expected into an `APIError` expected (`REQ-008`, `REQ-019-01`).
    /// @param[in] res Compute backend result.
    /// @param[in] code Optional machine-readable error code.
    /// @return Empty expected on success, or HTTP 500 `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    /// @satisfies REQ-008
    [[nodiscard]] inline std::expected<void, herald::types::APIError> wrapCompute(
        std::expected<void, compute::ErrorCode> res,
        std::string code = "qwen4exp_error")
    {
        if (!res) {
            return std::unexpected(runnerError(std::string(compute::describeError(res.error())), std::move(code)));
        }
        return { };
    }

} // namespace detail

/// @brief Architectural hyperparameters parsed from a `qwen4exp` GGUF v3 header (`REQ-019-01`).
/// @satisfies REQ-019-01
struct Qwen4ExpConfig {
    std::uint32_t numLayers { 0 }; ///< Active trunk decoder blocks (excludes MTP/NextN tail layer).
    std::uint32_t numMtpLayers { 0 }; ///< Auxiliary NextN/MTP layers (`qwen4exp.nextn_predict_layers`).
    std::uint32_t hiddenDim { 0 }; ///< Per-stream residual width (`qwen4exp.embedding_length`).
    std::uint32_t hcCount { 0 }; ///< Parallel Hyper-Connection residual streams (`qwen4exp.hyper_connection.count`).
    std::uint32_t hcLowRank { 0 }; ///< Hyper-Connection bottleneck width (`qwen4exp.hyper_connection.low_rank`).
    std::uint32_t numQHeads { 0 }; ///< Full-attention query head count (`qwen4exp.attention.head_count`).
    std::uint32_t numKVHeads { 0 }; ///< Full-attention key/value head count (`qwen4exp.attention.head_count_kv`).
    std::uint32_t headDim { 0 }; ///< Full-attention per-head width (`qwen4exp.attention.key_length`).
    std::uint32_t ropeDim { 0 }; ///< Leading rotated dimensions per head (`qwen4exp.rope.dimension_count`).
    float ropeFreqBase { 10000000.0F }; ///< RoPE frequency base (`qwen4exp.rope.freq_base`).
    float rmsEps { 1e-6F }; ///< RMSNorm / L2Norm stability epsilon.
    std::uint32_t ssmConvKernel { 4 }; ///< Gated DeltaNet causal conv1d kernel size.
    std::uint32_t ssmStateSize { 128 }; ///< Per-head DeltaNet state dimension.
    std::uint32_t ssmGroupCount { 16 }; ///< DeltaNet key/query head count.
    std::uint32_t ssmTimeStepRank { 32 }; ///< DeltaNet value/state head count.
    std::uint32_t ssmInnerSize { 4096 }; ///< DeltaNet inner value width.
    std::uint32_t expertCount { 0 }; ///< Total routed experts per MoE layer.
    std::uint32_t expertUsedCount { 0 }; ///< Active top-K experts selected per token.
    std::uint32_t expertFfnDim { 0 }; ///< Per-expert SwiGLU intermediate width.
    std::uint32_t sharedExpertFfnDim { 0 }; ///< Shared expert SwiGLU intermediate width.
    std::uint32_t pleNgramSize { 0 }; ///< PLE n-gram order (`0` if PLE absent).
    std::uint32_t pleHeadsPerNgram { 0 }; ///< PLE hash heads per n-gram order.
    std::uint32_t pleConvKernel { 0 }; ///< PLE dilated depthwise conv1d kernel width.
    std::uint32_t pleEmbedDim { 0 }; ///< Per-head embedding dimension in `per_layer_token_embd.weight`.
    std::uint32_t pleEosTokenId { 0 }; ///< EOS token ID used to reset the PLE n-gram window.
    std::uint32_t vocabSize { 0 }; ///< Vocabulary row count derived from `token_embd.weight`.
    std::uint32_t contextLength { 0 }; ///< Native context length from GGUF metadata.
    std::uint32_t indexerHeadCount { 0 }; ///< QSA sparse indexer query head count (`qwen4exp.attention.indexer.head_count`).
    std::uint32_t indexerKeyLength { 0 }; ///< QSA sparse indexer head dimension (`qwen4exp.attention.indexer.key_length`).
    std::uint32_t indexerTopK { 0 }; ///< QSA sparse indexer token budget (`qwen4exp.attention.indexer.top_k`).
    std::uint32_t indexerCompressRatio { 0 }; ///< First positive QSA key block pooling ratio.
    std::vector<std::uint32_t> indexerCompressRatios; ///< Per-layer QSA pooling ratio (`0` = dense/recurrent).
    std::vector<bool> recurrentLayers; ///< Per-layer flag: `true` for Gated DeltaNet, `false` for full attention.
    std::vector<bool> pleLayers; ///< Per-layer flag: `true` where PLE n-gram injection executes.
    std::vector<std::uint64_t> pleMultipliers; ///< Hash multipliers `[pleNgramSize]`.
    std::vector<std::uint64_t> pleHeadOffsets; ///< Row offsets into `per_layer_token_embd.weight`.
    std::vector<std::uint64_t> pleHeadVocabSizes; ///< Per-head prime table sizes.
    bool usesQwen38ChatTemplate { false }; ///< `true` when GGUF metadata selects Qwen3.8 `<tool_response>` ChatML (`REQ-019-42`).
};

/// @brief Host I/O strategy for the shard-2 PLE n-gram embedding table (`REQ-019-01`, `REQ-019-02`).
/// @satisfies REQ-019-02
enum class PleIoMode : std::uint8_t {
    Auto, ///< Keep `mmap` on non-ZFS; on OpenZFS use resident anonymous `ram` when RAM fits, else `pread()`.
    Ram, ///< Materialise the PLE table into read-only anonymous RAM and release file VFS pages.
    Mmap, ///< Force zero-copy `mmap` lookups regardless of filesystem type.
    Pread ///< Force `pread()` lookups and drop VFS page-cache pages for the PLE tensor.
};

/// @brief Minimum host `MemAvailable` headroom preserved above both PLE copies for automatic `ram`/`mmap` (`8 GiB`, `REQ-019-01`).
inline constexpr std::size_t kPleMmapHeadroomBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;

/// @brief Resolves the effective PLE table I/O policy for this host (`REQ-019-02`).
/// @details Honours explicit `Ram`, `Mmap`, or `Pread` overrides. Under `Auto`, keeps zero-copy `mmap`
///          on non-ZFS filesystems. On OpenZFS, never returns `Mmap`: picks anonymous `Ram` when
///          `availableBytes` covers both copies and `kPleMmapHeadroomBytes` after upload, else `Pread` (`REQ-019-29`).
/// @param[in] requested Configured PLE I/O policy.
/// @param[in] isZfs `true` when the shard resides on an OpenZFS filesystem.
/// @param[in] pleBytes Byte footprint of `per_layer_token_embd.weight`.
/// @param[in] availableBytes Host `MemAvailable` after upload in bytes (`0` when unknown).
/// @return Effective `PleIoMode` (`Ram`, `Mmap`, or `Pread`).
/// @throws None (noexcept).
[[nodiscard]] PleIoMode resolvePleIoMode(
    PleIoMode requested,
    bool isZfs,
    std::size_t pleBytes,
    std::size_t availableBytes) noexcept;

/// @brief Decides whether `m_pleTable` lookups should use `pread()` rather than RAM/`mmap` (`REQ-019-02`).
/// @param[in] mode Configured PLE I/O policy.
/// @param[in] isZfs `true` when the shard resides on an OpenZFS filesystem.
/// @param[in] pleBytes Byte footprint of `per_layer_token_embd.weight`.
/// @param[in] hostMemAvailableBytes Linux `MemAvailable` after upload in bytes (`0` when unknown).
/// @return `true` when `resolvePleIoMode(...) == PleIoMode::Pread`.
/// @throws None (noexcept).
[[nodiscard]] bool shouldUseZfsPlePread(
    PleIoMode mode,
    bool isZfs,
    std::size_t pleBytes,
    std::size_t hostMemAvailableBytes) noexcept;

/// @brief Decides whether `--split-mode auto` should choose tensor parallelism over pipeline parallelism (`REQ-019-06`).
/// @details Returns `false` for fewer than two GPUs, when any GPU sits behind
///          a narrow PCIe link (`< 12.0 GB/s`), or when free VRAM across GPUs is asymmetric (`min < 0.88 * max`).
/// @param[in] topologies Per-device topology records reported by compute backends.
/// @param[in] hasDflash `true` when a DFlash2 draft model is configured (supported on GPU 1 in TP mode).
/// @return `true` when symmetric tensor parallelism is beneficial and safe.
/// @throws None (noexcept).
[[nodiscard]] bool shouldUseAutoTensorParallel(
    std::span<const compute::DeviceTopologyInfo> topologies,
    bool hasDflash) noexcept;

/// @brief Runtime options configuring `Qwen4ExpModelRunner` (`REQ-005-04`, `REQ-006-01`, `REQ-008`, `REQ-019-01`).
/// @satisfies REQ-019-01
struct Qwen4ExpRunnerOptions {
    std::size_t maxConcurrent { 1 }; ///< Maximum simultaneous requests (`429` bound).
    std::size_t maxQueued { 8 }; ///< Maximum queued waiters before immediate `429` (`REQ-014-01`).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum FIFO queue wait time in milliseconds (`REQ-014-01`).
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache sequence length allocated per full-attn layer.
    std::size_t defaultMaxTokens { 16384 }; ///< Default completion token cap when `max_tokens` is omitted (`0` = remaining context, `REQ-019-02`).
    bool kvGrow { true }; ///< Grow-on-demand KV allocation starting at `min(maxContextTokens, kvGrowStep)` (`REQ-019-01`).
    std::size_t kvGrowStep { 8192 }; ///< Token increment used when growing KV caches (`--kv-grow`, `REQ-019-01`).
    bool kvStreaming { true }; ///< Stream overflow sparse Q4_0 KV from `PinnedHostZeroCopy` above VRAM cap (`REQ-019-01`).
    PleIoMode pleIoMode { PleIoMode::Auto }; ///< Host PLE n-gram table I/O policy (`REQ-019-01`, `REQ-019-02`).
    bool enableThinking { false }; ///< Leaves `<think>` open when `true`; closes `<think></think>` when `false`.
    compute::KvCacheType kvCacheType { compute::KvCacheType::F16 }; ///< Active KV cache format (`F16`, `Q8_0`, `Q4_0`, `F32`).
    std::size_t prefixCacheSlots { 4 }; ///< Maximum cached prefix snapshots (`0` disables prefix caching, `REQ-019-01`).
    herald::types::PrefixCachePrecision prefixCachePrecision { herald::types::PrefixCachePrecision::F16 }; ///< Storage precision for cached recurrent state (`REQ-019-01`).
    std::optional<std::size_t> gpuMoeLayers { std::nullopt }; ///< MoE layers offloaded to GPU (`std::nullopt` = auto-size from VRAM, `0` = all CPU, `REQ-008`, `REQ-019-01`).
    std::string moeProfilePath { }; ///< Optional path to `(numLayers x numExperts)` activation profile for tiered hot/cold placement (`REQ-019-01`).
    std::string moeProfileOutPath { }; ///< Optional output path to save collected expert activation histograms (`REQ-019-01`).
    double pcieFrac { -1.0 }; ///< Optional cold-miss GPU PCIe fraction (`< 0` = auto, `[0, 1]` = explicit, `REQ-019-01`).
    std::size_t maxPrefillBatch { 512 }; ///< Maximum prompt chunk size for batched prefill (`[1, 2048]`, `REQ-008`, `REQ-019-01`).
    bool tensorParallel { false }; ///< Enables multi-GPU tensor parallelism when `backends.size() >= 2` (`REQ-008`, `REQ-019-01`).
    std::size_t moeThreads { 0 }; ///< Worker threads for parallel top-K CPU MoE (`0` = auto up to 16).
    std::optional<std::uint64_t> seed { std::nullopt }; ///< Optional deterministic PRNG seed for sampling.
    bool enableMtp { true }; ///< Enables native `blk.40` NextN/MTP speculative decoding when weights exist (`REQ-008`, `REQ-019-01`).
    std::size_t mtpDraftTokens { 2 }; ///< Speculative draft token count per MTP step (`[1, 3]`, `REQ-019-01`).
    double mtpPMin { 0.15 }; ///< Minimum top-1 probability to chain additional MTP drafts (`REQ-019-01`).
    std::size_t pipelineWindows { 1 }; ///< Speculative pipeline windows (`1` or `2`, `REQ-019-01`).
    std::string dflashModelPath { }; ///< Optional DFlash2 draft GGUF v3 path (`REQ-021-02`; overrides `blk.40` MTP).
    bool enableQsa { true }; ///< Enables QSA sparse FlashAttention when indexer weights exist (`REQ-008`, `REQ-019-01`).
    speculative::NgramConfig specConfig { }; ///< Optional draftless SAM/PLD or n-gram speculative decoding (`REQ-020-02`).
};

/// @brief Multi-GPU pipeline-parallel trunk layer placement plan (`REQ-008`, `REQ-019-01`).
/// @details Assigns each trunk layer to a compute device slot and records whether its routed
///          MoE weights should reside on that device, keeping proportional shares overflow-safe
///          across multi-GiB VRAM budgets.
/// @satisfies REQ-019-08
struct PipelineLayerPlan {
    std::vector<std::size_t> layerDevice; ///< Target device index per trunk layer (`0..numDevices-1`).
    std::vector<bool> wantMoeOnDevice; ///< Whether each trunk layer's MoE weights should be placed on its assigned device.
    std::size_t outputDeviceIdx { 0 }; ///< Device index hosting the output norm and LM head.
};

/// @brief Input bundle for `planPipelineLayerPlacement` (`REQ-008`, `REQ-019-01`).
/// @satisfies REQ-019-08
struct PipelinePlacementInput {
    std::span<const std::size_t> deviceBudgets; ///< Available byte budget per device slot.
    std::span<const std::size_t> denseBytes; ///< Dense tensor byte footprint per trunk layer.
    std::span<const std::size_t> moeBytes; ///< Routed MoE tensor byte footprint per trunk layer.
    const std::vector<bool>* moeSupported { nullptr }; ///< Per-layer flag indicating whether GPU MoE offload is supported.
    std::size_t outputBytes { 0 }; ///< Output norm and LM head byte footprint placed on `outputDeviceIdx`.
    std::size_t targetGpuMoeLayers { 0 }; ///< Maximum number of trunk layers requested for GPU MoE offload.
    bool explicitMoeCount { false }; ///< If `true`, honours `targetGpuMoeLayers` on single-GPU even past budget.
    std::span<const double> devicePcieBwGBps { }; ///< Optional estimated PCIe bandwidth per device slot in GB/s (`REQ-019-36`).
};

/// @brief Computes an overflow-safe pipeline-parallel layer placement across devices (`REQ-008`, `REQ-019-01`).
/// @details Balances trunk layers proportionally to each device's available VRAM budget without
///          64-bit multiplication overflow (`ISO/IEC 14882:2024 [basic.fundamental]`).
/// @param[in] input Device budgets, per-layer footprints, and MoE offload policy.
/// @return Computed `PipelineLayerPlan` covering all `input.denseBytes.size()` trunk layers.
/// @throws std::bad_alloc if internal vectors fail to allocate.
[[nodiscard]] PipelineLayerPlan planPipelineLayerPlacement(const PipelinePlacementInput& input);

/// @brief Selects the backing memory tier for a grown KV cache layer (`REQ-008`, `REQ-019-01`).
/// @details Keeps KV caches in `DeviceLocal` VRAM whenever CPU execution is active, streaming
///          overflow is disabled, free VRAM telemetry is unavailable (`0`), or the temporary
///          peak (`tempPeakLayerKvBytes`) fits within `freeVramBytes` while keeping
///          `safetyReserveBytes` free.
/// @param[in] kvStreaming Enables `PinnedHostZeroCopy` spillover when VRAM headroom is exhausted.
/// @param[in] isCpuBackend `true` when the owning backend is `compute::BackendKind::CpuReference`.
/// @param[in] freeVramBytes Reported free VRAM in bytes (`0` when unknown).
/// @param[in] tempPeakLayerKvBytes Peak temporary byte footprint while old and new K+V buffers coexist.
/// @param[in] safetyReserveBytes Minimum VRAM headroom preserved after growth (default `512 MiB`).
/// @return Selected `compute::MemoryTier`.
/// @throws None (noexcept).
[[nodiscard]] compute::MemoryTier selectKvCacheTier(
    bool kvStreaming,
    bool isCpuBackend,
    std::size_t freeVramBytes,
    std::size_t tempPeakLayerKvBytes,
    std::size_t safetyReserveBytes = 512ULL * 1024ULL * 1024ULL) noexcept;

} // namespace herald::runner
