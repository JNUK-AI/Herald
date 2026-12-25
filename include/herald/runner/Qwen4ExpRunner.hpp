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
    [[nodiscard]] herald::types::APIError runnerError(std::string message, std::string code = "qwen4exp_error");

    /// @brief Computes `1 / (1 + exp(-x))` (`REQ-019-01`).
    /// @param[in] x Scalar logit.
    /// @return Sigmoid probability in `[0, 1]`.
    /// @throws None (noexcept).
    [[nodiscard]] float sigmoid(float x) noexcept;

    /// @brief Computes `x * sigmoid(x)` (`REQ-019-01`).
    /// @param[in] x Scalar activation.
    /// @return SiLU output.
    /// @throws None (noexcept).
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
    [[nodiscard]] std::size_t resolveMoeThreads(std::size_t requested) noexcept;

    /// @brief Converts a `compute::ErrorCode` expected into an `APIError` expected (`REQ-008`, `REQ-019-01`).
    /// @param[in] res Compute backend result.
    /// @param[in] code Optional machine-readable error code.
    /// @return Empty expected on success, or HTTP 500 `APIError`.
    /// @throws std::bad_alloc if string copying fails.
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
};

/// @brief Host I/O strategy for the shard-2 PLE n-gram embedding table (`REQ-019-01`, `REQ-019-02`).
enum class PleIoMode : std::uint8_t {
    Auto, ///< Keep `mmap` on non-ZFS; on OpenZFS use resident anonymous THP `ram` when RAM fits, else `pread()`.
    Ram, ///< Materialise the PLE table into read-only anonymous THP RAM and release file VFS pages.
    Mmap, ///< Force zero-copy `mmap` lookups regardless of filesystem type.
    Pread ///< Force `pread()` lookups and drop VFS page-cache pages for the PLE tensor.
};

/// @brief Minimum host `MemAvailable` headroom preserved above the PLE table size for automatic `ram`/`mmap` (`8 GiB`, `REQ-019-01`).
inline constexpr std::size_t kPleMmapHeadroomBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;

/// @brief Resolves the effective PLE table I/O policy for this host (`REQ-019-02`).
/// @details Honours explicit `Ram`, `Mmap`, or `Pread` overrides. Under `Auto`, keeps zero-copy `mmap`
///          on non-ZFS filesystems. On OpenZFS, never returns `Mmap`: picks anonymous THP `Ram` when
///          `effectiveMemAvailableBytes` holds `pleBytes + kPleMmapHeadroomBytes`, else `Pread`.
/// @param[in] requested Configured PLE I/O policy.
/// @param[in] isZfs `true` when the shard resides on an OpenZFS filesystem.
/// @param[in] pleBytes Byte footprint of `per_layer_token_embd.weight`.
/// @param[in] effectiveMemAvailableBytes Host `MemAvailable` plus reclaimable ZFS ARC in bytes (`0` when unknown).
/// @return Effective `PleIoMode` (`Ram`, `Mmap`, or `Pread`).
/// @throws None (noexcept).
[[nodiscard]] PleIoMode resolvePleIoMode(
    PleIoMode requested,
    bool isZfs,
    std::size_t pleBytes,
    std::size_t effectiveMemAvailableBytes) noexcept;

/// @brief Decides whether `m_pleTable` lookups should use `pread()` rather than RAM/`mmap` (`REQ-019-02`).
/// @param[in] mode Configured PLE I/O policy.
/// @param[in] isZfs `true` when the shard resides on an OpenZFS filesystem.
/// @param[in] pleBytes Byte footprint of `per_layer_token_embd.weight`.
/// @param[in] hostMemAvailableBytes Linux `MemAvailable` (plus reclaimable ARC on OpenZFS) in bytes (`0` when unknown).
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
struct PipelineLayerPlan {
    std::vector<std::size_t> layerDevice; ///< Target device index per trunk layer (`0..numDevices-1`).
    std::vector<bool> wantMoeOnDevice; ///< Whether each trunk layer's MoE weights should be placed on its assigned device.
    std::size_t outputDeviceIdx { 0 }; ///< Device index hosting the output norm and LM head.
};

/// @brief Input bundle for `planPipelineLayerPlacement` (`REQ-008`, `REQ-019-01`).
struct PipelinePlacementInput {
    std::span<const std::size_t> deviceBudgets; ///< Available byte budget per device slot.
    std::span<const std::size_t> denseBytes; ///< Dense tensor byte footprint per trunk layer.
    std::span<const std::size_t> moeBytes; ///< Routed MoE tensor byte footprint per trunk layer.
    const std::vector<bool>* moeSupported { nullptr }; ///< Per-layer flag indicating whether GPU MoE offload is supported.
    std::size_t outputBytes { 0 }; ///< Output norm and LM head byte footprint placed on `outputDeviceIdx`.
    std::size_t targetGpuMoeLayers { 0 }; ///< Maximum number of trunk layers requested for GPU MoE offload.
    bool explicitMoeCount { false }; ///< If `true`, honours `targetGpuMoeLayers` on single-GPU even past budget.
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

/// @brief Multi-shard `qwen4exp` `ModelRunner` with Hyper-Connections, PLE n-gram table, and Sparse MoE (`REQ-019-01`).
/// @details Keeps dense weights (`~2.95 GB`) on the supplied `compute::Backend` (e.g., OpenCL `gfx1200`)
///          and executes 256-expert MoE FFNs and `IQ4_NL` PLE lookups directly from zero-copy POSIX
///          `mmap` shard views on the host CPU thread pool.
class Qwen4ExpModelRunner final : public ModelRunner {
public:
    /// @brief Opens a single-file or multi-shard `qwen4exp` GGUF v3 model on a single backend (`REQ-019-01`, `GGUF-005`).
    /// @param[in] firstShardPath Path to the model file or shard `00001-of-MMMMM.gguf`.
    /// @param[in] backend Shared compute backend executing dense tensor operations.
    /// @param[in] options Optional runtime limits and formatting flags.
    /// @return Owned `Qwen4ExpModelRunner`, or pre-commit `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal tables or scratch buffers fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError> loadFromFile(
        std::string_view firstShardPath,
        std::shared_ptr<compute::Backend> backend,
        Qwen4ExpRunnerOptions options = { })
    {
        return loadFromFile(firstShardPath, std::vector<std::shared_ptr<compute::Backend>> { std::move(backend) }, std::move(options));
    }

    /// @brief Opens a single-file or multi-shard `qwen4exp` GGUF v3 model across multiple backends (`REQ-008`, `REQ-019-01`, `GGUF-005`).
    /// @param[in] firstShardPath Path to the model file or shard `00001-of-MMMMM.gguf`.
    /// @param[in] backends Ordered non-empty list of compute backends for pipeline-parallel layer placement.
    /// @param[in] options Optional runtime limits and formatting flags.
    /// @return Owned `Qwen4ExpModelRunner`, or pre-commit `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal tables or scratch buffers fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError> loadFromFile(
        std::string_view firstShardPath,
        std::vector<std::shared_ptr<compute::Backend>> backends,
        Qwen4ExpRunnerOptions options = { })
    {
        std::expected<gguf::ShardedModel, gguf::ErrorCode> sharded = gguf::ShardedModel::open(firstShardPath);
        if (!sharded) {
            return std::unexpected(detail::runnerError(std::string(gguf::describeError(sharded.error())), "gguf_load_failed"));
        }
        return initialize(std::make_unique<gguf::ShardedModel>(std::move(*sharded)), std::move(backends), std::move(options));
    }

    /// @brief Loads a `qwen4exp` model from a single in-memory GGUF v3 buffer on one backend (used by synthetic tests).
    /// @param[in] buffer Read-only GGUF v3 byte span kept alive by the caller.
    /// @param[in] backend Shared compute backend executing dense tensor operations.
    /// @param[in] options Optional runtime limits and formatting flags.
    /// @return Owned `Qwen4ExpModelRunner`, or pre-commit `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal tables or scratch buffers fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<compute::Backend> backend,
        Qwen4ExpRunnerOptions options = { })
    {
        return loadFromBuffer(buffer, std::vector<std::shared_ptr<compute::Backend>> { std::move(backend) }, std::move(options));
    }

    /// @brief Loads a `qwen4exp` model from an in-memory GGUF v3 buffer across multiple backends (used by synthetic tests).
    /// @param[in] buffer Read-only GGUF v3 byte span kept alive by the caller.
    /// @param[in] backends Ordered non-empty list of compute backends for pipeline-parallel layer placement.
    /// @param[in] options Optional runtime limits and formatting flags.
    /// @return Owned `Qwen4ExpModelRunner`, or pre-commit `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal tables or scratch buffers fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::vector<std::shared_ptr<compute::Backend>> backends,
        Qwen4ExpRunnerOptions options = { })
    {
        std::expected<gguf::ShardedModel, gguf::ErrorCode> sharded = gguf::ShardedModel::fromSingleBuffer(buffer);
        if (!sharded) {
            return std::unexpected(detail::runnerError(std::string(gguf::describeError(sharded.error())), "gguf_parse_failed"));
        }
        return initialize(std::make_unique<gguf::ShardedModel>(std::move(*sharded)), std::move(backends), std::move(options));
    }

    /// @brief Stops worker pools and frees all backend buffers deterministically (`OCL-003`).
    /// @throws None (noexcept).
    ~Qwen4ExpModelRunner() noexcept override { releaseBuffers(); }

    /// @brief Deleted copy constructor (runner owns unique backend buffers and worker threads).
    Qwen4ExpModelRunner(const Qwen4ExpModelRunner&) = delete;
    /// @brief Deleted copy assignment operator.
    Qwen4ExpModelRunner& operator=(const Qwen4ExpModelRunner&) = delete;
    /// @brief Deleted move constructor.
    Qwen4ExpModelRunner(Qwen4ExpModelRunner&&) = delete;
    /// @brief Deleted move assignment operator.
    Qwen4ExpModelRunner& operator=(Qwen4ExpModelRunner&&) = delete;

    /// @brief Returns parsed `qwen4exp` hyperparameters.
    /// @return Const reference to `Qwen4ExpConfig`.
    /// @throws None (noexcept).
    [[nodiscard]] const Qwen4ExpConfig& config() const noexcept { return m_config; }

    /// @brief Returns the number of loaded GGUF shard files (`GGUF-005`).
    /// @return Loaded shard count (`>= 1`).
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t shardCount() const noexcept { return m_model ? m_model->shardCount() : 0; }

    /// @brief Returns the number of trunk MoE layers resident on compute backends (`REQ-008`, `REQ-019-01`).
    /// @return Count of GPU-offloaded MoE layers (`0..numLayers`).
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t gpuMoeLayerCount() const noexcept { return m_gpuMoeLayerCount; }

    /// @brief Returns the number of attached compute backend devices (`REQ-008`, `REQ-019-01`).
    /// @return Device slot count (`>= 1`).
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t deviceCount() const noexcept { return m_devices.size(); }

    /// @brief Returns the count of trunk layers assigned to each device slot (`REQ-008`, `REQ-019-01`).
    /// @return Vector indexed by device slot whose elements sum to `config().numLayers` in PP mode, or equal `config().numLayers` per GPU in TP mode.
    /// @throws None (noexcept).
    [[nodiscard]] const std::vector<std::size_t>& perDeviceLayerCounts() const noexcept { return m_perDeviceLayerCounts; }

    /// @brief Returns `true` when dual/multi-GPU tensor parallelism is active (`REQ-008`, `REQ-019-01`).
    /// @return `true` if layers are tensor-sharded across all attached backends.
    /// @throws None (noexcept).
    [[nodiscard]] bool tensorParallelActive() const noexcept { return m_tensorParallel; }

    /// @brief Returns `true` when native `blk.40` MTP speculative decoding weights are loaded and active (`REQ-019-01`).
    /// @return `true` if MTP speculative decoding is active.
    /// @throws None (noexcept).
    [[nodiscard]] bool mtpActive() const noexcept { return m_mtpActive; }

    /// @brief Returns `true` when DFlash2 parallel block speculative decoding is active (`REQ-021-02`).
    /// @return `true` if a DFlash2 draft model is loaded and enabled.
    /// @throws None (noexcept).
    [[nodiscard]] bool dflashActive() const noexcept { return m_dflash != nullptr; }

    /// @brief Returns `true` when PLE n-gram lookups use `pread()` against OpenZFS ARC (`REQ-019-01`).
    /// @return `true` if `m_pleTable` uses `pread()`, else `false` (`ram` or `mmap`).
    /// @throws None (noexcept).
    [[nodiscard]] bool pleUsesPread() const noexcept { return m_pleUsePread; }

    /// @brief Returns the active resolved PLE table I/O strategy (`REQ-019-02`).
    /// @return Effective `PleIoMode` (`Ram`, `Mmap`, or `Pread`).
    /// @throws None (noexcept).
    [[nodiscard]] PleIoMode activePleIoMode() const noexcept { return m_activePleIoMode; }

    /// @brief Returns `true` when QSA sparse FlashAttention indexer weights are loaded and active (`REQ-019-01`).
    /// @return `true` if QSA sparse attention is active.
    /// @throws None (noexcept).
    [[nodiscard]] bool qsaActive() const noexcept { return m_qsaActive; }

    /// @brief Returns MTP draft acceptance counters from the most recent `generate`/`generateStreaming` call (`REQ-019-01`).
    /// @return `MtpStats` record.
    /// @throws None (noexcept).
    [[nodiscard]] MtpStats lastMtpStats() const noexcept { return m_lastMtpStats; }

    /// @brief Returns draftless speculative counters from the most recent `generate`/`generateStreaming` call (`REQ-020-02`).
    /// @return `speculative::ProposerStats` record.
    /// @throws None (noexcept).
    [[nodiscard]] speculative::ProposerStats lastSpecStats() const noexcept { return m_lastSpecStats; }

    /// @copydoc ModelRunner::tryAcquireSlot
    [[nodiscard]] bool tryAcquireSlot() noexcept override;

    /// @copydoc ModelRunner::releaseSlot
    void releaseSlot() noexcept override;

    /// @copydoc ModelRunner::cancelQueuedSlots
    void cancelQueuedSlots() noexcept override;

    /// @copydoc ModelRunner::telemetrySnapshot
    [[nodiscard]] RunnerTelemetry telemetrySnapshot() const noexcept override;

    /// @copydoc ModelRunner::generate
    [[nodiscard]] std::expected<GenerationOutput, herald::types::APIError> generate(
        const herald::types::ChatCompletionRequest& request) override;

    /// @copydoc ModelRunner::generateStreaming
    [[nodiscard]] std::expected<herald::types::TokenUsage, herald::types::APIError> generateStreaming(
        const herald::types::ChatCompletionRequest& request,
        const TokenCallback& onToken) override;

private:
    friend struct ForwardOps; ///< Internal single-token forward helpers (`REQ-019-04`).
    friend struct StateOps; ///< Internal state, snapshot, and KV-growth helpers (`REQ-019-03`).
    friend struct BatchOps; ///< Internal batched prefill helpers (`REQ-019-05`).
    friend struct TpOps; ///< Internal tensor-parallel execution helpers (`REQ-019-06`).
    friend struct SpecOps; ///< Internal speculative verify and MTP helpers (`REQ-020-02`, `REQ-021-02`).
    friend struct DecodeOps; ///< Internal sampling and streaming decode helpers (`REQ-019-07`).
    friend struct RunnerInitOps; ///< Internal initialization, sharding, and cleanup helpers (`REQ-019-01`).

    /// @brief Maximum prompt token chunk processed in one batched prefill pass (`REQ-008`, `REQ-019-01`).
    static constexpr std::size_t kMaxPrefillBatch = 2048;

    /// @brief Maximum candidate window verified in one speculative forward pass (`REQ-020-02`, `REQ-021-02`).
    static constexpr std::size_t kMaxSpecBatch = 8;

    /// @brief Returns a speculative snapshot buffer array initialized to `invalidBufferId`.
    /// @return Array of `kMaxSpecBatch - 1` invalid buffer handles.
    /// @throws None (noexcept).
    static constexpr std::array<compute::BufferId, kMaxSpecBatch - 1> makeInvalidSnaps() noexcept
    {
        std::array<compute::BufferId, kMaxSpecBatch - 1> arr { };
        arr.fill(compute::invalidBufferId);
        return arr;
    }

    /// @brief Descriptor for a dense weight matrix uploaded to `compute::Backend`.
    struct DeviceWeight {
        compute::BufferId id { compute::invalidBufferId }; ///< Backend buffer handle.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Uploaded quantization format (`F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
        std::size_t rows { 0 }; ///< Output row count (`ne[1]`).
        std::size_t cols { 0 }; ///< Inner dimension (`ne[0]`).
    };

    /// @brief Non-owning host `mmap` reference to a quantized 2D/3D tensor.
    struct HostTensor {
        const std::byte* data { nullptr }; ///< Pointer into owning shard mapping.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Quantization format.
        std::size_t ne0 { 0 }; ///< Innermost extent.
        std::size_t ne1 { 0 }; ///< Middle extent (rows per expert or vocab size).
        std::size_t ne2 { 0 }; ///< Outer extent (expert count, or `1` for 2D).
        std::size_t rowBytes { 0 }; ///< Encoded byte length of one `ne0`-element row.
    };

    /// @brief Per-rank tensor-parallel weights and states for one layer (`REQ-008`, `REQ-019-01`).
    struct LayerShard {
        std::size_t deviceIdx { 0 }; ///< Owning device slot index in `m_devices`.
        compute::BufferId hcAttnNormDev { compute::invalidBufferId }; ///< Replicated `hc_attn_norm`.
        std::size_t hcAttnNormElems { 0 }; ///< Element count of `hcAttnNormDev`.
        DeviceWeight hcAttnDownInject; ///< Replicated `hc_attn_down_inject`.
        DeviceWeight hcAttnUp; ///< Replicated `hc_attn_up`.
        compute::BufferId hcFfnNormDev { compute::invalidBufferId }; ///< Replicated `hc_ffn_norm`.
        std::size_t hcFfnNormElems { 0 }; ///< Element count of `hcFfnNormDev`.
        DeviceWeight hcFfnDownInject; ///< Replicated `hc_ffn_down_inject`.
        DeviceWeight hcFfnUp; ///< Replicated `hc_ffn_up`.
        DeviceWeight attnQkvGate; ///< Sharded DeltaNet `[Q_loc, K_loc, V_cyc, Z_cyc]`.
        DeviceWeight ssmBetaAlpha; ///< Sharded DeltaNet `[beta_cyc, alpha_cyc]`.
        DeviceWeight ssmConv1d; ///< Sharded DeltaNet conv1d weights `[localConvDim * kernel]`.
        DeviceWeight ssmDtBias; ///< Sharded DeltaNet `dt_bias [localValHeads]`.
        DeviceWeight ssmA; ///< Sharded DeltaNet `ssm_a [localValHeads]`.
        DeviceWeight ssmNorm; ///< Replicated per-head RMSNorm `[stateDim]`.
        DeviceWeight ssmOut; ///< Column-sharded DeltaNet output `[hiddenDim, localValDim]`.
        compute::BufferId convState { compute::invalidBufferId }; ///< Sharded conv1d history.
        compute::BufferId ssmState { compute::invalidBufferId }; ///< Sharded DeltaNet state.
        std::array<compute::BufferId, kMaxSpecBatch - 1> convStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `convState` (`REQ-020-02`, `REQ-021-02`).
        std::array<compute::BufferId, kMaxSpecBatch - 1> ssmStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `ssmState` (`REQ-020-02`, `REQ-021-02`).
        DeviceWeight attnQ; ///< Row-sharded Q+gate `[localQDim * 2, hiddenDim]`.
        DeviceWeight attnK; ///< Row-sharded K `[localKvDim, hiddenDim]`.
        DeviceWeight attnV; ///< Row-sharded V `[localKvDim, hiddenDim]`.
        DeviceWeight attnOutput; ///< Column-sharded O `[hiddenDim, localQDim]`.
        DeviceWeight attnQNorm; ///< Replicated Q norm `[headDim]`.
        DeviceWeight attnKNorm; ///< Replicated K norm `[headDim]`.
        compute::BufferId kCache { compute::invalidBufferId }; ///< Sharded key cache.
        compute::BufferId vCache { compute::invalidBufferId }; ///< Sharded value cache.
        std::size_t kvCapacity { 0 }; ///< Currently allocated token capacity of `kCache`/`vCache` (`--kv-grow`).
        bool hasQsa { false }; ///< `true` when QSA sparse indexer weights & caches are active on this shard (`REQ-019-01`).
        DeviceWeight indexKProj; ///< Replicated QSA `indexer.k_proj` `[idxDim, hiddenDim]` (device-native precision).
        DeviceWeight indexQProj; ///< Replicated QSA `indexer.q_proj` `[idxHeads * idxDim, hiddenDim]` (device-native precision).
        DeviceWeight indexKNorm; ///< Replicated QSA `indexer.k_norm` `[idxDim]` (`F32`).
        DeviceWeight indexQNorm; ///< Replicated QSA `indexer.q_norm` `[idxDim]` (`F32`).
        compute::BufferId idxKRawRing { compute::invalidBufferId }; ///< Raw QSA key ring `[16, idxDim]` (`F32`).
        compute::BufferId idxKPoolCache { compute::invalidBufferId }; ///< Pooled QSA key cache `[maxPools, idxDim]` (`F16`).
        bool moeOnDevice { false }; ///< `true` when this rank's MoE expert shard is in VRAM.
        DeviceWeight routerWeightDev; ///< Replicated router `[expertCount, hiddenDim]`.
        DeviceWeight sharedGateWeightDev; ///< Replicated shared gate `[1, hiddenDim]`.
        compute::BufferId gateExpsDev { compute::invalidBufferId }; ///< Row-sharded 3D gate experts.
        compute::BufferId upExpsDev { compute::invalidBufferId }; ///< Row-sharded 3D up experts.
        compute::BufferId downExpsDev { compute::invalidBufferId }; ///< Column-sharded 3D down experts.
        DeviceWeight gateShexp; ///< Row-sharded shared expert gate `[localShFfn, hiddenDim]`.
        DeviceWeight upShexp; ///< Row-sharded shared expert up `[localShFfn, hiddenDim]`.
        DeviceWeight downShexp; ///< Column-sharded shared expert down `[hiddenDim, localShFfn]`.
    };

    /// @brief All weights and persistent state owned by one `qwen4exp` trunk layer.
    struct LayerWeights {
        std::size_t deviceIdx { 0 }; ///< Index into `m_devices` owning this layer's device tensors and states (`REQ-008`, `REQ-019-01`).
        bool isRecurrent { false }; ///< `true` for Gated DeltaNet, `false` for full GQA/QSA attention.
        bool hasPle { false }; ///< `true` when this layer injects PLE n-gram features.
        std::vector<LayerShard> shards; ///< Populated with `tpSize` shards when `m_tensorParallel` is active.

        // Hyper-Connection parameters (attention and FFN mixers).
        std::vector<float> hcAttnNorm; ///< Grouped RMSNorm gamma `[hiddenDim]` (or `[hcDim]`).
        compute::BufferId hcAttnNormDev { compute::invalidBufferId }; ///< Device copy of `hcAttnNorm`.
        std::size_t hcAttnNormElems { 0 }; ///< Logical element count of `hcAttnNorm`.
        DeviceWeight hcAttnDownInject; ///< Merged `[hcLowRank + hcCount, hcDim]` matrix.
        DeviceWeight hcAttnUp; ///< `[hcDim, hcLowRank]` matrix.
        std::vector<float> hcFfnNorm; ///< Grouped RMSNorm gamma `[hiddenDim]` (or `[hcDim]`).
        compute::BufferId hcFfnNormDev { compute::invalidBufferId }; ///< Device copy of `hcFfnNorm`.
        std::size_t hcFfnNormElems { 0 }; ///< Logical element count of `hcFfnNorm`.
        DeviceWeight hcFfnDownInject; ///< Merged `[hcLowRank + hcCount, hcDim]` matrix.
        DeviceWeight hcFfnUp; ///< `[hcDim, hcLowRank]` matrix.

        // Optional PLE layer weights (layer 1 on Qwen4-35B-A3B).
        DeviceWeight pleKey; ///< Device-native precision (converted from `BF16`) `[hcDim, pleTotalDim]`.
        DeviceWeight pleValue; ///< Device-native precision (converted from `BF16`) `[hiddenDim, pleTotalDim]`.
        std::vector<float> pleNormKey; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleNormQuery; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleNormConv; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleConv1d; ///< Dilated depthwise kernel `[hcDim * kernelSize]`, `F32`.
        compute::BufferId pleNormKeyDev { compute::invalidBufferId }; ///< Device copy of `pleNormKey` (`REQ-019-01`).
        compute::BufferId pleNormQueryDev { compute::invalidBufferId }; ///< Device copy of `pleNormQuery` (`REQ-019-01`).
        compute::BufferId pleNormConvDev { compute::invalidBufferId }; ///< Device copy of `pleNormConv` (`REQ-019-01`).
        compute::BufferId pleConv1dDev { compute::invalidBufferId }; ///< Device copy of `pleConv1d` (`REQ-019-01`).
        compute::BufferId pleConvRingDev { compute::invalidBufferId }; ///< Circular device conv1d ring `[histLen * hcDim]`.
        compute::BufferId pleConvRingPrevDev { compute::invalidBufferId }; ///< Pre-verify backup ring for on-device rollback (`REQ-020-02`, `REQ-021-02`).
        std::size_t pleHistLen { 0 }; ///< Logical circular ring length `(convKernel - 1) * ngramSize`.
        std::size_t pleRingHead { 0 }; ///< Ring index pointing to the oldest history frame.
        std::size_t pleVerifySavedHead { 0 }; ///< Saved `pleRingHead` prior to speculative verify batch (`REQ-020-02`, `REQ-021-02`).
        bool pleRingOnDevice { false }; ///< `true` when `pleConvRingDev` holds the canonical PLE history.
        std::vector<float> pleConvHistory; ///< Circular/shifted conv history `[histLen * hcDim]`.
        std::array<std::vector<float>, kMaxSpecBatch - 1> pleConvHistorySnaps; ///< Speculative rollback snapshots for `pleConvHistory` (`REQ-020-02`, `REQ-021-02`).

        // Recurrent Gated DeltaNet weights & state.
        DeviceWeight attnQkvGate; ///< Fused `[qkv + z, hiddenDim]`.
        DeviceWeight ssmBetaAlpha; ///< Fused `[2 * numVHeads, hiddenDim]`.
        DeviceWeight ssmConv1d; ///< Causal conv1d weights.
        DeviceWeight ssmDtBias; ///< Per-head softplus bias.
        DeviceWeight ssmA; ///< Per-head negative log-decay multiplier.
        DeviceWeight ssmNorm; ///< Per-head RMSNorm gamma (`[stateDim]`).
        DeviceWeight ssmOut; ///< Output projection `[hiddenDim, innerSize]`.
        compute::BufferId convState { compute::invalidBufferId }; ///< Device conv1d history buffer.
        compute::BufferId ssmState { compute::invalidBufferId }; ///< Device recurrent DeltaNet state buffer.
        std::array<compute::BufferId, kMaxSpecBatch - 1> convStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `convState` (`REQ-020-02`, `REQ-021-02`).
        std::array<compute::BufferId, kMaxSpecBatch - 1> ssmStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `ssmState` (`REQ-020-02`, `REQ-021-02`).

        // Full attention weights & KV cache.
        DeviceWeight attnQ; ///< `[numQHeads * headDim * 2, hiddenDim]`.
        DeviceWeight attnK; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnV; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnOutput; ///< `[hiddenDim, numQHeads * headDim]`.
        DeviceWeight attnQNorm; ///< Per-head Q RMSNorm gamma.
        DeviceWeight attnKNorm; ///< Per-head K RMSNorm gamma.
        compute::BufferId kCache { compute::invalidBufferId }; ///< Device key cache.
        compute::BufferId vCache { compute::invalidBufferId }; ///< Device value cache.
        std::size_t kvCapacity { 0 }; ///< Currently allocated token capacity of `kCache`/`vCache` (`--kv-grow`).
        bool kvInHost { false }; ///< `true` when `kCache`/`vCache` live in `PinnedHostZeroCopy` (`--kv-streaming`).
        bool hasQsa { false }; ///< `true` when QSA sparse indexer weights & caches are active on this layer (`REQ-019-01`).
        DeviceWeight indexKProj; ///< QSA `indexer.k_proj` `[idxDim, hiddenDim]` (`F32`).
        DeviceWeight indexQProj; ///< QSA `indexer.q_proj` `[idxHeads * idxDim, hiddenDim]` (`F32`).
        DeviceWeight indexKNorm; ///< QSA `indexer.k_norm` `[idxDim]` (`F32`).
        DeviceWeight indexQNorm; ///< QSA `indexer.q_norm` `[idxDim]` (`F32`).
        compute::BufferId idxKRawRing { compute::invalidBufferId }; ///< Raw QSA key ring `[16, idxDim]` (`F32`).
        compute::BufferId idxKPoolCache { compute::invalidBufferId }; ///< Pooled QSA key cache `[maxPools, idxDim]` (`F16`).

        // Sparse MoE router & zero-copy mmap expert tensors + optional GPU offload + device shared expert.
        bool moeOnDevice { false }; ///< `true` when routed expert tensors live in backend VRAM (`REQ-008`, `REQ-019-01`).
        std::vector<float> routerWeight; ///< Host `F32` `[expertCount * hiddenDim]`.
        std::vector<float> sharedGateWeight; ///< Host `F32` `[hiddenDim]`.
        DeviceWeight routerWeightDev; ///< Device `F32` router weights `[expertCount, hiddenDim]` when `moeOnDevice`.
        DeviceWeight sharedGateWeightDev; ///< Device `F32` shared gate `[1, hiddenDim]` when `moeOnDevice`.
        HostTensor gateExps; ///< Zero-copy `[hiddenDim, expertFfnDim, expertCount]`.
        HostTensor upExps; ///< Zero-copy `[hiddenDim, expertFfnDim, expertCount]`.
        HostTensor downExps; ///< Zero-copy `[expertFfnDim, hiddenDim, expertCount]`.
        compute::BufferId gateExpsDev { compute::invalidBufferId }; ///< Device 3D hot gate experts when `moeOnDevice`.
        compute::BufferId upExpsDev { compute::invalidBufferId }; ///< Device 3D hot up experts when `moeOnDevice`.
        compute::BufferId downExpsDev { compute::invalidBufferId }; ///< Device 3D hot down experts when `moeOnDevice`.
        compute::BufferId gateExpsHost { compute::invalidBufferId }; ///< Pinned-host zero-copy cold gate experts (`REQ-008`, `REQ-019-01`).
        compute::BufferId upExpsHost { compute::invalidBufferId }; ///< Pinned-host zero-copy cold up experts (`REQ-008`, `REQ-019-01`).
        compute::BufferId downExpsHost { compute::invalidBufferId }; ///< Pinned-host zero-copy cold down experts (`REQ-008`, `REQ-019-01`).
        compute::BufferId expertRemapDev { compute::invalidBufferId }; ///< Device `int32_t[expertCount]` hot/cold remap (`invalidBufferId` when all in VRAM).
        std::size_t vramExpertCount { 0 }; ///< Number of experts resident in `DeviceLocal` VRAM.
        std::size_t coldExpertCount { 0 }; ///< Number of experts resident in `PinnedHostZeroCopy` RAM.
        DeviceWeight gateShexp; ///< Device shared expert gate `[expertFfnDim, hiddenDim]`.
        DeviceWeight upShexp; ///< Device shared expert up `[expertFfnDim, hiddenDim]`.
        DeviceWeight downShexp; ///< Device shared expert down `[hiddenDim, expertFfnDim]`.
    };

    /// @brief Persistent lightweight thread pool executing top-K MoE experts in parallel (`REQ-019-01`).
    class ExpertPool {
    public:
        /// @brief Spawns `threadCount` worker threads (0 runs inline on caller).
        /// @param[in] threadCount Number of background worker threads.
        /// @throws std::system_error if OS thread creation fails.
        explicit ExpertPool(std::size_t threadCount)
        {
            startWorkers(threadCount);
        }

        /// @brief Signals shutdown and joins all worker threads.
        /// @throws None (noexcept).
        ~ExpertPool() noexcept { shutdown(); }

        /// @brief Deleted copy constructor (owns worker threads and synchronization primitives).
        ExpertPool(const ExpertPool&) = delete;
        /// @brief Deleted copy assignment operator.
        ExpertPool& operator=(const ExpertPool&) = delete;
        /// @brief Deleted move constructor.
        ExpertPool(ExpertPool&&) = delete;
        /// @brief Deleted move assignment operator.
        ExpertPool& operator=(ExpertPool&&) = delete;

        /// @brief Executes `task(i)` for `i in [0, count)` across workers and waits for completion.
        /// @param[in] count Number of independent tasks.
        /// @param[in] task Callable invoked with each task index.
        /// @throws None (assumes `task` does not throw).
        void parallelFor(std::size_t count, const std::function<void(std::size_t)>& task) noexcept;

    private:
        /// @brief Spawns `threadCount` background worker threads.
        /// @param[in] threadCount Number of threads to launch.
        /// @throws std::system_error if OS thread creation fails.
        void startWorkers(std::size_t threadCount);

        /// @brief Signals worker shutdown and joins all threads.
        /// @throws None (noexcept).
        void shutdown() noexcept;
        std::vector<std::thread> m_workers; ///< Background worker threads.
        std::mutex m_mutex; ///< Protects work item publication.
        std::condition_variable m_cvWork; ///< Wakes workers when a batch arrives.
        std::condition_variable m_cvDone; ///< Wakes caller when a batch completes.
        const std::function<void(std::size_t)>* m_task { nullptr }; ///< Active batch callable.
        std::size_t m_count { 0 }; ///< Active batch task count.
        std::atomic<std::size_t> m_next { 0 }; ///< Next unclaimed task index.
        std::size_t m_remaining { 0 }; ///< Active tasks not yet finished.
        std::uint64_t m_generation { 0 }; ///< Monotonic batch generation counter.
        bool m_stop { false }; ///< Shutdown flag.
    };

    /// @brief Compute backend handle and per-device scratch buffers for pipeline parallelism (`REQ-008`, `REQ-019-01`).
    struct DeviceSlot {
        std::shared_ptr<compute::Backend> backend; ///< Owned compute backend handle for this device.
        compute::BufferId bufResHc { compute::invalidBufferId }; ///< Resident multi-stream residual `[hcDim]`.
        compute::BufferId bufHcIn { compute::invalidBufferId }; ///< Grouped-normed HC input `[hcDim]`.
        compute::BufferId bufHcLo { compute::invalidBufferId }; ///< HC low-rank (+ inject) output `[hcLowRank + hcCount]`.
        compute::BufferId bufHcGate { compute::invalidBufferId }; ///< HC gate output `[hcDim]`.
        compute::BufferId bufMixed { compute::invalidBufferId }; ///< Mixed vector `[hiddenDim]`.
        compute::BufferId bufBlockOut { compute::invalidBufferId }; ///< Sublayer output `[hiddenDim]`.
        compute::BufferId bufRouterLogits { compute::invalidBufferId }; ///< Device router logits `[expertCount]`.
        compute::BufferId bufExpIds { compute::invalidBufferId }; ///< Device top-K expert IDs `[topK]` uint32.
        compute::BufferId bufExpWeights { compute::invalidBufferId }; ///< Device top-K normalized weights `[topK]` float.
        compute::BufferId bufShGateScalar { compute::invalidBufferId }; ///< Device shared expert gate logit `[1]`.
        compute::BufferId bufMoeGate { compute::invalidBufferId }; ///< Device active expert gate projections `[topK * expertFfnDim]`.
        compute::BufferId bufMoeUp { compute::invalidBufferId }; ///< Device active expert up projections `[topK * expertFfnDim]`.
        compute::BufferId bufMoeOut { compute::invalidBufferId }; ///< Device active expert outputs `[topK * hiddenDim]`.
        compute::BufferId bufQkvGate { compute::invalidBufferId }; ///< Recurrent fused QKV+Z `[8192 + 4096]`.
        compute::BufferId bufQkv { compute::invalidBufferId }; ///< Recurrent QKV slice `[8192]`.
        compute::BufferId bufZGate { compute::invalidBufferId }; ///< Recurrent Z gate slice `[4096]`.
        compute::BufferId bufBetaAlpha { compute::invalidBufferId }; ///< Recurrent fused beta+alpha `[64]`.
        compute::BufferId bufBetaRaw { compute::invalidBufferId }; ///< Recurrent beta slice `[32]`.
        compute::BufferId bufAlphaRaw { compute::invalidBufferId }; ///< Recurrent alpha slice `[32]`.
        compute::BufferId bufConvOut { compute::invalidBufferId }; ///< Recurrent conv1d output `[8192]`.
        compute::BufferId bufGdnQ { compute::invalidBufferId }; ///< DeltaNet Q `[4096]`.
        compute::BufferId bufGdnK { compute::invalidBufferId }; ///< DeltaNet K `[4096]`.
        compute::BufferId bufGdnV { compute::invalidBufferId }; ///< DeltaNet V `[4096]`.
        compute::BufferId bufDecay { compute::invalidBufferId }; ///< DeltaNet decay `[32]`.
        compute::BufferId bufBeta { compute::invalidBufferId }; ///< DeltaNet beta `[32]`.
        compute::BufferId bufGdnOut { compute::invalidBufferId }; ///< DeltaNet output `[4096]`.
        compute::BufferId bufQFull { compute::invalidBufferId }; ///< Full-attn Q+gate `[numQHeads * headDim * 2]`.
        compute::BufferId bufQ { compute::invalidBufferId }; ///< Full-attn Q `[numQHeads * headDim]`.
        compute::BufferId bufQGate { compute::invalidBufferId }; ///< Full-attn gate `[numQHeads * headDim]`.
        compute::BufferId bufK { compute::invalidBufferId }; ///< Full-attn K `[kvDim]`.
        compute::BufferId bufV { compute::invalidBufferId }; ///< Full-attn V `[kvDim]`.
        compute::BufferId bufAttnOut { compute::invalidBufferId }; ///< Full-attn output `[numQHeads * headDim]`.
        compute::BufferId bufShGate { compute::invalidBufferId }; ///< Shared expert gate `[expertFfnDim]`.
        compute::BufferId bufShUp { compute::invalidBufferId }; ///< Shared expert up `[expertFfnDim]`.
        compute::BufferId bufPleEmb { compute::invalidBufferId }; ///< PLE gathered embedding `[pleTotalDim]`.
        compute::BufferId bufPleKey { compute::invalidBufferId }; ///< PLE key output `[hcDim]`.
        compute::BufferId bufPleVal { compute::invalidBufferId }; ///< PLE value output `[hiddenDim]`.
        compute::BufferId bufPleGated { compute::invalidBufferId }; ///< On-device PLE gated value `[hcDim]`.
        compute::BufferId bufPleConvIn { compute::invalidBufferId }; ///< On-device PLE grouped-normed conv input `[hcDim]`.
        compute::BufferId bufLogits { compute::invalidBufferId }; ///< LM head output logits `[vocabSize]` (output device only).
        compute::BufferId bufArgmaxVal { compute::invalidBufferId }; ///< On-device argmax value `[1]` (output device only).
        compute::BufferId bufArgmaxIdx { compute::invalidBufferId }; ///< On-device argmax index `[1]` (output device only).
        compute::BufferId bufTopKVals { compute::invalidBufferId }; ///< On-device top-K candidate values `[256]` (output/TP devices).
        compute::BufferId bufTopKIds { compute::invalidBufferId }; ///< On-device top-K candidate IDs `[256]` (output/TP devices).
        compute::BufferId bufSeenTokens { compute::invalidBufferId }; ///< Unique generated token IDs for on-device penalties.
        std::size_t seenTokensCap { 0 }; ///< Capacity of `bufSeenTokens` in `std::uint32_t` entries.
        std::size_t uploadedSeenCount { 0 }; ///< Number of unique seen IDs already uploaded for the active request.

        // Lazily allocated batched prefill scratch buffers (`kMaxPrefillBatch = 512`, REQ-008, REQ-019-01).
        bool batchAllocated { false }; ///< `true` once batched prefill buffers are allocated on this device.
        compute::BufferId bufBatchResHc { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchHcIn { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchHcLo { compute::invalidBufferId }; ///< `[B, hcLowRank + hcCount]`.
        compute::BufferId bufBatchHcLoOnly { compute::invalidBufferId }; ///< Tightly packed `[B, hcLowRank]` slice for `hc_*_up`.
        compute::BufferId bufBatchHcGate { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchMixed { compute::invalidBufferId }; ///< `[B, hiddenDim]`.
        compute::BufferId bufBatchBlockOut { compute::invalidBufferId }; ///< `[B, hiddenDim]`.
        compute::BufferId bufBatchRouterLogits { compute::invalidBufferId }; ///< `[B, expertCount]`.
        compute::BufferId bufBatchExpIds { compute::invalidBufferId }; ///< `[B, topK]` uint32.
        compute::BufferId bufBatchExpOffsets { compute::invalidBufferId }; ///< CSR expert offsets `[expertCount + 1]` uint32.
        compute::BufferId bufBatchSortedSlots { compute::invalidBufferId }; ///< CSR sorted active slots `[B * topK]` uint32.
        compute::BufferId bufBatchExpWeights { compute::invalidBufferId }; ///< `[B, topK]` float.
        compute::BufferId bufBatchShGateScalar { compute::invalidBufferId }; ///< `[B]` float.
        compute::BufferId bufBatchMoeGate { compute::invalidBufferId }; ///< `[B * topK, expertFfnDim]`.
        compute::BufferId bufBatchMoeUp { compute::invalidBufferId }; ///< `[B * topK, expertFfnDim]`.
        compute::BufferId bufBatchMoeOut { compute::invalidBufferId }; ///< `[B * topK, hiddenDim]`.
        compute::BufferId bufBatchQkvGate { compute::invalidBufferId }; ///< `[B, convDim + valDim]`.
        compute::BufferId bufBatchQkv { compute::invalidBufferId }; ///< `[B, convDim]`.
        compute::BufferId bufBatchZGate { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchBetaAlpha { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank * 2]`.
        compute::BufferId bufBatchBetaRaw { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchAlphaRaw { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchConvOut { compute::invalidBufferId }; ///< `[B, convDim]`.
        compute::BufferId bufBatchGdnQ { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchGdnK { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchGdnV { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchDecay { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchBeta { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchGdnOut { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchQFull { compute::invalidBufferId }; ///< `[B, qDim * 2]`.
        compute::BufferId bufBatchQ { compute::invalidBufferId }; ///< `[B, qDim]`.
        compute::BufferId bufBatchQGate { compute::invalidBufferId }; ///< `[B, qDim]`.
        compute::BufferId bufBatchK { compute::invalidBufferId }; ///< `[B, kvDim]`.
        compute::BufferId bufBatchV { compute::invalidBufferId }; ///< `[B, kvDim]`.
        compute::BufferId bufBatchAttnOut { compute::invalidBufferId }; ///< `[B, qDim]`.
        compute::BufferId bufBatchShGate { compute::invalidBufferId }; ///< `[B, sharedExpertFfnDim]`.
        compute::BufferId bufBatchShUp { compute::invalidBufferId }; ///< `[B, sharedExpertFfnDim]`.
        compute::BufferId bufBatchPleEmb { compute::invalidBufferId }; ///< `[B, pleTotalDim]`.
        std::vector<float> hBatchPleEmb; ///< Reusable per-device host staging for batched PLE pre-upload (`REQ-008`, `REQ-019-01`).
        compute::BufferId bufBatchPleKey { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchPleVal { compute::invalidBufferId }; ///< `[B, hiddenDim]`.
        compute::BufferId bufBatchPleGated { compute::invalidBufferId }; ///< On-device batched PLE gated value `[B, hcDim]`.
        compute::BufferId bufBatchPleConvIn { compute::invalidBufferId }; ///< On-device batched PLE conv input `[B, hcDim]`.
        compute::BufferId bufBatchAllReduceF16 { compute::invalidBufferId }; ///< Packed FP16 staging `[B * hiddenDim]` for TP All-Reduce (`REQ-008`, `REQ-019-01`).
        compute::BufferId bufSsmSnapF16 { compute::invalidBufferId }; ///< Reusable on-GPU FP16 snapshot scratch for `ssmState` (`REQ-019-01`).
        std::size_t ssmSnapF16Elems { 0 }; ///< Capacity of `bufSsmSnapF16` in `uint16_t` elements.
        compute::BufferId bufVerifyLogits { compute::invalidBufferId }; ///< Batched verification logits `[kMaxSpecBatch * shardVocab]` (`REQ-020-02`).
        compute::BufferId bufVerifyTopKVals { compute::invalidBufferId }; ///< Batched verify top-K logit values `[kMaxSpecBatch * 256]` (`REQ-020-02`).
        compute::BufferId bufVerifyTopKIds { compute::invalidBufferId }; ///< Batched verify top-K/argmax IDs `[kMaxSpecBatch * 256]` (`REQ-020-02`).

        // 2-slot VRAM cold-expert staging ring for async H2D overlap during prefill (REQ-008, REQ-019-01).
        std::array<compute::BufferId, 2> stageGate { compute::invalidBufferId, compute::invalidBufferId }; ///< Ping-pong VRAM gate staging slots.
        std::array<compute::BufferId, 2> stageUp { compute::invalidBufferId, compute::invalidBufferId }; ///< Ping-pong VRAM up staging slots.
        std::array<compute::BufferId, 2> stageDown { compute::invalidBufferId, compute::invalidBufferId }; ///< Ping-pong VRAM down staging slots.
        std::size_t stageGateBytes { 0 }; ///< Capacity of each `stageGate` slot in bytes.
        std::size_t stageUpBytes { 0 }; ///< Capacity of each `stageUp` slot in bytes.
        std::size_t stageDownBytes { 0 }; ///< Capacity of each `stageDown` slot in bytes.

        // Native Qwen4 MTP (`blk.40`) scratch buffers (allocated only when `m_mtpActive`, REQ-019-01).
        compute::BufferId bufMtpLastHidden { compute::invalidBufferId }; ///< Latest trunk `res_hc` `[hcDim]` carried across chunks & snapshots.
        compute::BufferId bufMtpChainHidden { compute::invalidBufferId }; ///< MTP output `res_hc` `[hcDim]` for chained draft steps.
        compute::BufferId bufMtpBatchH { compute::invalidBufferId }; ///< Pending decode hidden states `[kMaxSpecBatch, hcDim]`.
        compute::BufferId bufMtpENorm { compute::invalidBufferId }; ///< Single-token MTP embedding norm scratch `[hiddenDim]`.
        compute::BufferId bufMtpEhIn { compute::invalidBufferId }; ///< Single-token MTP `[e_norm; h_norm]` concat `[hcCount * 2 * hiddenDim]`.
        compute::BufferId bufBatchMtpENorm { compute::invalidBufferId }; ///< Batched MTP embedding norm scratch `[B, hiddenDim]`.
        compute::BufferId bufBatchMtpEhIn { compute::invalidBufferId }; ///< Batched MTP `[e_norm; h_norm]` concat `[B, hcCount * 2 * hiddenDim]`.
        compute::BufferId bufDflashMeanTmp { compute::invalidBufferId }; ///< Scratch `[maxBatch, hiddenDim]` for DFlash2 tap (`REQ-021-02`).
        compute::BufferId bufDflashConcat { compute::invalidBufferId }; ///< Concatenated `[maxBatch, nTarget * hiddenDim]` (`REQ-021-02`).
        std::size_t dflashBufBatchCap { 0 }; ///< Allocated batch capacity of DFlash2 tap buffers.

        // QSA sparse indexer scratch buffers (allocated only when `m_qsaActive`, REQ-019-01).
        compute::BufferId bufIdxKRaw { compute::invalidBufferId }; ///< Single-token raw indexer key `[idxDim]`.
        compute::BufferId bufIdxQ { compute::invalidBufferId }; ///< Single-token indexer query `[idxHeads * idxDim]`.
        compute::BufferId bufQsaSelIdx { compute::invalidBufferId }; ///< Single-token selected KV indices `[maxSelected]`.
        compute::BufferId bufQsaSelCnt { compute::invalidBufferId }; ///< Single-token selected KV count `[1]`.
        compute::BufferId bufBatchIdxKRaw { compute::invalidBufferId }; ///< Batched raw indexer keys `[B, idxDim]`.
        compute::BufferId bufBatchIdxQ { compute::invalidBufferId }; ///< Batched indexer queries `[B, idxHeads * idxDim]`.
        compute::BufferId bufBatchQsaSelIdx { compute::invalidBufferId }; ///< Batched selected KV indices `[B, maxSelected]`.
        compute::BufferId bufBatchQsaSelCnt { compute::invalidBufferId }; ///< Batched selected KV counts `[B]`.
    };

    /// @brief Native Qwen4 NextN/MTP (`blk.<numLayers>`) head weights and decoder block (`REQ-019-01`).
    struct MtpBlock {
        std::size_t eNormElems { 0 }; ///< Element count of `nextn.enorm`.
        std::size_t hNormElems { 0 }; ///< Element count of `nextn.hnorm`.
        std::size_t hcHeadNormElems { 0 }; ///< Element count of `nextn.hc_head_norm`.
        compute::BufferId eNormDev { compute::invalidBufferId }; ///< PP `nextn.enorm` `[hiddenDim]`.
        compute::BufferId hNormDev { compute::invalidBufferId }; ///< PP `nextn.hnorm` `[hcDim]` or `[hiddenDim]`.
        DeviceWeight ehProj; ///< PP `nextn.eh_proj` `[hiddenDim, 2 * hiddenDim]`.
        compute::BufferId hcHeadNormDev { compute::invalidBufferId }; ///< PP `nextn.hc_head_norm`.
        DeviceWeight hcHeadDown; ///< PP `nextn.hc_head_down` `[hcLowRank, hcDim]`.
        DeviceWeight hcHeadUp; ///< PP `nextn.hc_head_up` `[hcDim, hcLowRank]`.
        std::vector<compute::BufferId> eNormShards; ///< TP replicated `nextn.enorm` per rank.
        std::vector<compute::BufferId> hNormShards; ///< TP replicated `nextn.hnorm` per rank.
        std::vector<DeviceWeight> ehProjShards; ///< TP replicated `nextn.eh_proj` per rank.
        std::vector<compute::BufferId> hcHeadNormShards; ///< TP replicated `nextn.hc_head_norm` per rank.
        std::vector<DeviceWeight> hcHeadDownShards; ///< TP replicated `nextn.hc_head_down` per rank.
        std::vector<DeviceWeight> hcHeadUpShards; ///< TP replicated `nextn.hc_head_up` per rank.
        LayerWeights layer; ///< Full-attention + Sparse MoE decoder block (`isRecurrent = false`, `hasPle = false`).
    };

    /// @brief Passkey restricting construction to `Qwen4ExpModelRunner::initialize` while allowing `std::make_unique`.
    struct PassKey {
        /// @brief Default constructor.
        /// @throws None (noexcept).
        explicit PassKey() noexcept = default;
    };

    /// @brief Parameter bundle passed to the `Qwen4ExpModelRunner` constructor (`REQ-019-01`).
    struct Qwen4ExpInitArgs {
        std::unique_ptr<gguf::ShardedModel> model; ///< Owning `ShardedModel`.
        tokenizer::BpeTokenizer tokenizer; ///< Loaded BPE tokenizer.
        std::vector<std::shared_ptr<compute::Backend>> backends; ///< Ordered compute backend handles.
        Qwen4ExpConfig config; ///< Parsed hyperparameters.
        Qwen4ExpRunnerOptions options; ///< Runtime options.
    };

    /// @brief Probability distribution list alias avoiding parser comma inflation (`REQ-019-07`).
    using TokenProbList = std::vector<std::pair<std::uint32_t, double>>;

    /// @brief Weight bundle for Hyper-Connection stream mixing (`REQ-019-04`, `REQ-019-05`).
    struct HcMixWeights {
        compute::BufferId normWeightDev { compute::invalidBufferId }; ///< Device grouped RMSNorm gamma buffer.
        std::size_t normElems { 0 }; ///< Element count of `normWeightDev`.
        const DeviceWeight* downInject { nullptr }; ///< Down+inject matrix `[hcLowRank + hcCount, hcDim]`.
        const DeviceWeight* up { nullptr }; ///< Up-projection matrix `[hcDim, hcLowRank]`.
    };

    /// @brief Argument bundle for `runPrefillLayerRange` (`REQ-019-05`).
    struct PrefillRangeArgs {
        std::size_t devIdx { 0 }; ///< Device slot index owning `[layerBegin, layerEnd)`.
        std::size_t layerBegin { 0 }; ///< Inclusive starting layer index.
        std::size_t layerEnd { 0 }; ///< Exclusive ending layer index.
        std::span<const std::uint32_t> tokens; ///< Token batch for this chunk.
        std::size_t startPos { 0 }; ///< Starting KV sequence position.
        bool isFirstStage { false }; ///< If `true`, embeds `tokens` into `hostResidual` and uploads.
        bool isLastStage { false }; ///< If `true`, downloads final hidden or computes logits/MTP.
        bool computeLogits { false }; ///< If `true` and `isLastStage`, computes logits for last token.
        std::span<float> hostResidual; ///< Caller-owned handoff buffer `[batch * hcDim]`.
        std::span<const std::uint32_t> priorHistory; ///< Read-only token history prior to `tokens[0]`.
    };

    /// @brief Argument bundle for `runMtpForward` (`REQ-019-01`, `REQ-020-02`).
    struct MtpForwardArgs {
        std::span<const std::uint32_t> tokens; ///< Input token slice (`1 <= tokens.size() <= kMaxPrefillBatch`).
        bool useBatchH { false }; ///< When `true`, reads `dev.bufMtpBatchH`.
        bool useChainH { false }; ///< When `true` and `batch == 1`, reads `dev.bufMtpChainHidden`.
        std::size_t kvPosStart { 0 }; ///< Starting KV cache slot index.
        std::size_t ropePosStart { 0 }; ///< Starting RoPE position index (`kvPosStart + 1`).
        bool computeLogits { false }; ///< When `true`, computes logits for the last token into `bufLogits`.
    };

public:
    /// @brief Passkey-guarded constructor used by `initialize()`; use `loadFromFile()` or `loadFromBuffer()`.
    /// @param[in] key Private construction token.
    /// @param[in] args Initialized model, tokenizer, backends, config, and options.
    /// @throws std::bad_alloc if internal device slot vectors fail to allocate.
    Qwen4ExpModelRunner(PassKey key, Qwen4ExpInitArgs args);

private:
    /// @brief Parses configuration, partitions layers across backends, allocates buffers, and loads all weights.
    /// @param[in] model Opened `ShardedModel`.
    /// @param[in] backends Ordered non-empty compute backend handles.
    /// @param[in] options Runtime options.
    /// @return Initialized `Qwen4ExpModelRunner`, or pre-commit `500` `APIError`.
    /// @throws std::bad_alloc if allocations fail.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError> initialize(
        std::unique_ptr<gguf::ShardedModel> model,
        std::vector<std::shared_ptr<compute::Backend>> backends,
        Qwen4ExpRunnerOptions options);

    /// @brief Releases all allocated backend buffers across all device slots.
    /// @throws None (noexcept).
    void releaseBuffers() noexcept;

    /// @brief Resets all KV caches, DeltaNet states, PLE conv history, and token history.
    /// @throws None (noexcept).
    void resetState() noexcept;

    /// @brief Dispatches a matrix-vector product on `dev.backend` according to `w.type`.
    /// @param[in,out] dev Owning device slot.
    /// @param[out] dst Output device buffer `[w.rows]`.
    /// @param[in] w Uploaded device weight descriptor.
    /// @param[in] vec Input device buffer `[w.cols]`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> matVec(
        DeviceSlot& dev,
        compute::BufferId dst,
        const DeviceWeight& w,
        compute::BufferId vec) const noexcept;

    /// @brief Dispatches a batched matrix-matrix product on `dev.backend` according to `w.type` (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] dev Owning device slot.
    /// @param[out] dst Output device buffer `[batch, w.rows]`.
    /// @param[in] w Uploaded device weight descriptor.
    /// @param[in] mat Input device buffer `[batch, w.cols]`.
    /// @param[in] batch Number of prompt tokens in the batch.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> matMat(
        DeviceSlot& dev,
        compute::BufferId dst,
        const DeviceWeight& w,
        compute::BufferId mat,
        std::size_t batch) const noexcept;

    /// @brief Ensures all full-attention KV caches hold at least `requiredTokens` (`--kv-grow`, `--kv-streaming`, `REQ-019-01`).
    /// @param[in] requiredTokens Minimum required KV sequence capacity.
    /// @return Empty expected on success, or `500` `APIError` on allocation/copy failure.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureKvCapacity(std::size_t requiredTokens) noexcept;

    /// @brief Lazily allocates batched prefill scratch buffers on `dev` (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] dev Device slot requiring batched scratch buffers.
    /// @param[in] needsPle `true` when `dev` owns at least one PLE layer.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureBatchBuffers(
        DeviceSlot& dev,
        bool needsPle) const noexcept;

    /// @brief Executes one batched prefill chunk across all layers and pipeline-parallel devices (`REQ-008`, `REQ-019-01`).
    /// @param[in] tokens Prompt token slice (`2 <= tokens.size() <= kMaxPrefillBatch`).
    /// @param[in] startPos Sequence position of `tokens[0]`.
    /// @param[in] computeLogits When `true`, computes logits for `tokens.back()` into `m_devices[m_outputDeviceIdx].bufLogits`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardPrefillBatch(
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool computeLogits);

    /// @brief Executes resident batched on-device Hyper-Connection mix writing result to `dev.bufBatchMixed` (`REQ-019-05`).
    /// @param[in,out] dev Owning device slot.
    /// @param[in] weights Hyper-Connection norm, down+inject, and up weights.
    /// @param[in] batch Number of tokens.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runHcMixBatch(
        DeviceSlot& dev,
        const HcMixWeights& weights,
        std::size_t batch) const noexcept;

    /// @brief Runs the post-norm portion of batched Hyper-Connection stream mixing (`REQ-008`, `REQ-019-01`).
    /// @details Skips `groupedRmsNorm` because `dev.bufBatchHcIn` was already populated by a fused
    ///          `hcResidualInjectAndNorm` call.
    /// @param[in,out] dev Target device slot.
    /// @param[in] downInject Down+inject matrix `[hcLowRank + hcCount, hcDim]` (or down-only).
    /// @param[in] up Up-projection matrix `[hcDim, hcLowRank]`.
    /// @param[in] batch Number of tokens.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runHcMixPostNormBatch(
        DeviceSlot& dev,
        const DeviceWeight& downInject,
        const DeviceWeight& up,
        std::size_t batch) const noexcept;

    /// @brief Executes batched PLE n-gram lookup/projection and sequential dilated conv1d updates (`REQ-019-01`, `REQ-020-02`).
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in,out] resHcBatch Multi-stream residuals `[batch, hcCount * hiddenDim]`.
    /// @param[in,out] layer Layer owning PLE weights and conv history.
    /// @param[in] tokens Batch of token IDs.
    /// @param[in] captureSnaps When `true`, saves `pleConvHistory` after steps `0..batch-2` for rollback.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> runPleLayerBatch(
        DeviceSlot& dev,
        std::vector<float>& resHcBatch,
        LayerWeights& layer,
        std::span<const std::uint32_t> tokens,
        bool captureSnaps = false);

    /// @brief Unrolls `layer.pleConvRingDev` into canonical host `layer.pleConvHistory` (`REQ-019-01`).
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in,out] layer Layer owning PLE ring state.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if staging buffer allocation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> syncPleRingToHost(DeviceSlot& dev, LayerWeights& layer) const;

    /// @brief Uploads canonical host `layer.pleConvHistory` to `layer.pleConvRingDev` at head `0` (`REQ-019-01`).
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in,out] layer Layer owning PLE ring state.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> syncPleRingToDevice(DeviceSlot& dev, LayerWeights& layer) const noexcept;

    /// @brief Prepares the n-gram PLE embedding row lookup into `m_hPleEmb` on the host (`REQ-008`, `REQ-019-01`).
    /// @param[in] tokenId Current token ID.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> preparePleEmbeddingHost(std::uint32_t tokenId) noexcept;

    /// @brief Reads and dequantizes one row of `m_pleTable`, using `pread()` when backed by OpenZFS (`REQ-019-01`).
    /// @param[in] row Zero-based row index in `[0, m_pleTable.ne1)`.
    /// @param[in] headDim Element count per PLE head.
    /// @param[out] out Destination float buffer of length `headDim`.
    /// @return `true` on success, `false` on I/O or unsupported quantization format.
    /// @throws None (noexcept).
    [[nodiscard]] bool dequantizePleRow(std::uint64_t row, std::size_t headDim, float* out) const noexcept;

    /// @brief Prepares batched n-gram PLE embeddings into `outEmb`, parallelizing large chunks (`REQ-008`, `REQ-019-01`).
    /// @param[in] tokens Batch of token IDs.
    /// @param[in] priorHistory Token history preceding `tokens[0]` (enables race-free pipelining).
    /// @param[out] outEmb Reusable host buffer filled with `tokens.size() * pleTotalDim` floats.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if `outEmb` fails to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> preparePleEmbeddingBatchHost(
        std::span<const std::uint32_t> tokens,
        std::span<const std::uint32_t> priorHistory,
        std::vector<float>& outEmb);

    /// @brief Executes single-token Layer-1 PLE entirely on-device without downloading `bufResHc` (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in,out] layer PLE layer weights and circular ring state.
    /// @param[in] tokenId Current token ID.
    /// @param[in] pleEmbPreUploaded `true` when `dev.bufPleEmb` was already uploaded prior to layer 0.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host n-gram lookup buffer fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runPleLayerDevice(
        DeviceSlot& dev,
        LayerWeights& layer,
        std::uint32_t tokenId,
        bool pleEmbPreUploaded = false);

    /// @brief Executes batched Layer-1 PLE entirely on-device without downloading `bufBatchResHc` (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in,out] layer PLE layer weights and circular ring state.
    /// @param[in] tokens Batch of token IDs.
    /// @param[in] priorHistory Token history preceding `tokens[0]` (enables race-free pipelining).
    /// @param[in] pleEmbPreUploaded `true` when `dev.bufBatchPleEmb` was already uploaded prior to layer 0.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host n-gram lookup buffer fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runPleLayerBatchDevice(
        DeviceSlot& dev,
        LayerWeights& layer,
        std::span<const std::uint32_t> tokens,
        std::span<const std::uint32_t> priorHistory,
        bool pleEmbPreUploaded = false);

    /// @brief Runs a contiguous pipeline stage `[args.layerBegin, args.layerEnd)` on one device slot (`REQ-008`, `REQ-019-05`).
    /// @param[in] args Pipeline stage range, token span, position, and residual handoff buffers.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if temporary host staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runPrefillLayerRange(const PrefillRangeArgs& args);

    /// @brief Lazily allocates speculative rollback snapshots and verification logits (`REQ-020-02`).
    /// @param[in] neededSnaps Minimum number of recurrent snapshot slots required (`[1, kMaxSpecBatch - 1]`).
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureSpecBuffers(std::size_t neededSnaps = kMaxSpecBatch - 1U) noexcept;

    /// @brief Runs batched speculative verification of `[t0, d_1..d_{k-1}]` capturing snapshots (`REQ-020-02`).
    /// @param[in] tokens Candidate sequence (`2 <= tokens.size() <= kMaxSpecBatch`).
    /// @param[in] startPos Sequence position of `tokens[0]`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardBatchVerify(
        std::span<const std::uint32_t> tokens,
        std::size_t startPos);

    /// @brief Tensor-parallel implementation of `forwardBatchVerify()` (`REQ-008`, `REQ-020-02`).
    /// @param[in] tokens Candidate sequence (`2 <= tokens.size() <= kMaxSpecBatch`).
    /// @param[in] startPos Sequence position of `tokens[0]`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardBatchVerifyTp(
        std::span<const std::uint32_t> tokens,
        std::size_t startPos);

    /// @brief Restores recurrent, PLE conv, and token-history state to snapshot `accepted` (`REQ-020-02`).
    /// @param[in] accepted Number of accepted draft tokens (`0..batch-2`).
    /// @param[in] batch Total candidate count passed to `forwardBatchVerify`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> restoreSpecStep(
        std::size_t accepted,
        std::size_t batch) noexcept;

    /// @brief Executes batched Sparse MoE on device or CPU fallback, writing to `dev.bufBatchBlockOut` (`REQ-019-01`).
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in] layer Layer owning router, experts, and shared expert.
    /// @param[in] batch Number of tokens.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> runMoeFfnBatch(
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t batch);

    /// @brief Runs one single-token forward step updating all states and writing logits to `m_devices[m_outputDeviceIdx].bufLogits`.
    /// @param[in] tokenId Input token ID.
    /// @param[in] position Sequence position index.
    /// @param[in] computeLogits When `true`, executes output HC mix and LM head projection.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host scratch buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardToken(
        std::uint32_t tokenId,
        std::size_t position,
        bool computeLogits);

    /// @brief Executes resident on-device Hyper-Connection mix writing result to `dev.bufMixed` (`REQ-019-01`).
    /// @details Runs `groupedRmsNorm -> matVec(downInject) -> hcActivateLo -> matVec(up) -> hcCombineStreams`
    ///          entirely on `dev.backend` with zero host↔device transfers.
    /// @param[in,out] dev Owning device slot.
    /// @param[in] normWeightDev Device grouped RMSNorm gamma buffer.
    /// @param[in] normElems Element count of `normWeightDev`.
    /// @param[in] downInject Down+inject matrix `[hcLowRank + hcCount, hcDim]` (or down-only).
    /// @param[in] up Up-projection matrix `[hcDim, hcLowRank]`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runHcMixDevice(
        DeviceSlot& dev,
        compute::BufferId normWeightDev,
        std::size_t normElems,
        const DeviceWeight& downInject,
        const DeviceWeight& up) const noexcept;

    /// @brief Runs the post-norm portion of single-token Hyper-Connection stream mixing (`REQ-008`, `REQ-019-01`).
    /// @details Skips `groupedRmsNorm` because `dev.bufHcIn` was already populated by a fused
    ///          `hcResidualInjectAndNorm` call.
    /// @param[in,out] dev Target device slot.
    /// @param[in] downInject Down+inject matrix `[hcLowRank + hcCount, hcDim]` (or down-only).
    /// @param[in] up Up-projection matrix `[hcDim, hcLowRank]`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runHcMixPostNormDevice(
        DeviceSlot& dev,
        const DeviceWeight& downInject,
        const DeviceWeight& up) const noexcept;

    /// @brief Executes the PLE n-gram lookup, gating, and dilated depthwise conv1d on `resHc`.
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in,out] resHc Multi-stream residual `[hcCount * hiddenDim]`.
    /// @param[in,out] layer Layer owning PLE weights and conv history.
    /// @param[in] tokenId Current input token ID.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runPleLayer(
        DeviceSlot& dev,
        std::vector<float>& resHc,
        LayerWeights& layer,
        std::uint32_t tokenId);

    /// @brief Executes Sparse MoE on device (`layer.moeOnDevice`) or CPU+GPU overlap, writing to `dev.bufBlockOut` (`REQ-019-01`).
    /// @param[in,out] dev Device slot owning `layer`.
    /// @param[in] layer Layer owning router, experts, and shared expert.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runMoeFfn(
        DeviceSlot& dev,
        const LayerWeights& layer);

    /// @brief Executes `task(rank)` across all tensor-parallel ranks in parallel (`REQ-008`, `REQ-019-01`).
    /// @param[in] task Callable invoked once per rank `0..m_devices.size()-1`.
    /// @return First `APIError` observed across ranks, or empty expected on success.
    /// @throws None (assumes `task` handles recoverable errors via `std::expected`).
    [[nodiscard]] std::expected<void, herald::types::APIError> parallelDevices(
        const std::function<std::expected<void, herald::types::APIError>(std::size_t)>& task) noexcept;

    /// @brief Sums `bufBlockOut` / `bufBatchBlockOut` across all TP ranks and broadcasts the sum (`REQ-008`, `REQ-019-01`).
    /// @details Uses direct FP32 transfers for `batch < 16` (latency-bound decode) and GPU-assisted
    ///          FP16 compression for `batch >= 16` (halves PCIe bandwidth on prefill).
    /// @param[in] batch Number of tokens in the active `blockOut` buffer.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> allReduceBlockOut(std::size_t batch);

    /// @brief Executes single-token forward pass in tensor-parallel mode (`REQ-008`, `REQ-019-01`).
    /// @param[in] tokenId Input token ID.
    /// @param[in] position Sequence position index.
    /// @param[in] computeLogits When `true`, computes sharded output logits on every rank.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardTokenTp(
        std::uint32_t tokenId,
        std::size_t position,
        bool computeLogits);

    /// @brief Executes batched prefill chunk in tensor-parallel mode (`REQ-008`, `REQ-019-01`).
    /// @param[in] tokens Prompt token slice (`2 <= tokens.size() <= kMaxPrefillBatch`).
    /// @param[in] startPos Sequence position of `tokens[0]`.
    /// @param[in] computeLogits When `true`, computes sharded output logits for `tokens.back()` on every rank.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardPrefillBatchTp(
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool computeLogits);

    /// @brief Executes one rank's tensor-sharded Sparse MoE FFN (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] dev Rank device slot.
    /// @param[in] layer Owning layer metadata.
    /// @param[in] shard Rank-local sharded MoE weights.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runMoeFfnShard(
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard) const noexcept;

    /// @brief Executes one rank's batched tensor-sharded Sparse MoE FFN (`REQ-008`, `REQ-019-01`).
    /// @param[in,out] dev Rank device slot.
    /// @param[in] layer Owning layer metadata.
    /// @param[in] shard Rank-local sharded MoE weights.
    /// @param[in] batch Number of tokens.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> runMoeFfnBatchShard(
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard,
        std::size_t batch) const noexcept;

    /// @brief Applies repetition and presence penalties on-device across PP or TP ranks (`REQ-019-07`).
    /// @param[in] request Active request parameters.
    /// @param[in] seenIds Unique seen token IDs to penalize.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> applySamplingPenalties(
        const herald::types::ChatCompletionRequest& request,
        std::span<const std::uint32_t> seenIds) noexcept;

    /// @brief Samples the next token ID from `m_devices[m_outputDeviceIdx].bufLogits` using request sampling controls.
    /// @details Applies repetition and presence penalties on-device (`applyTokenPenalties`) and uses
    ///          on-device `argmax` or 2-stage bitonic `topKSelect` (`1 <= top_k <= 256`) to avoid
    ///          downloading full-vocabulary logits over PCIe (`REQ-008`, `REQ-009`, `REQ-019-01`).
    /// @param[in] request Active request parameters.
    /// @param[in] uniqueSeenIds Unique token IDs generated so far (for `repetition_penalty` / `presence_penalty`).
    /// @param[in] stepIndex Decode step index used to advance the per-request seeded PRNG.
    /// @return Sampled token ID on success, or `500` `APIError`.
    /// @throws std::bad_alloc if candidate buffer growth fails.
    [[nodiscard]] std::expected<std::uint32_t, herald::types::APIError> sampleNextToken(
        const herald::types::ChatCompletionRequest& request,
        std::span<const std::uint32_t> uniqueSeenIds,
        std::size_t stepIndex);

    /// @brief Builds a normalized `(tokenId, probability)` distribution from active `bufLogits` (`REQ-019-07`).
    /// @details Used by stochastic MTP speculative decoding for exact Leviathan et al. residual resampling.
    /// @param[in] request Active request sampling parameters.
    /// @param[in] uniqueSeenIds Unique token IDs seen so far (for repetition/presence penalties).
    /// @param[out] outDist Normalized candidate distribution sorted descending by logit.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if candidate buffers fail to grow.
    [[nodiscard]] std::expected<void, herald::types::APIError> buildSamplingDistribution(
        const herald::types::ChatCompletionRequest& request,
        std::span<const std::uint32_t> uniqueSeenIds,
        TokenProbList& outDist);

    /// @brief Runs one single-token native Qwen4 MTP (`blk.40`) step (`REQ-019-01`).
    /// @param[in] tokenId Input token ID paired with `hBuf`.
    /// @param[in] hBuf Device residual buffer `[hcDim]` on `outDev` (PP) or `hBufs[r]` (TP).
    /// @param[in] kvPos KV cache slot index (`ropePos - 1`).
    /// @param[in] ropePos RoPE sequence position index (`kvPos + 1`).
    /// @param[in] computeLogits When `true`, computes `nextn.hc_head_*` and `lmHead` into `bufLogits`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardMtpToken(
        std::uint32_t tokenId,
        compute::BufferId hBuf,
        std::size_t kvPos,
        std::size_t ropePos,
        bool computeLogits);

    /// @brief Runs a batched native Qwen4 MTP (`blk.40`) pass (`REQ-019-01`).
    /// @details For `batch == 1`, delegates to `forwardMtpToken()`. In TP mode, `hBuf` is the
    ///          `BufferId` offset selected on each rank via `useBatchH`.
    /// @param[in] tokens Input token slice (`1 <= tokens.size() <= kMaxPrefillBatch`).
    /// @param[in] hBuf Source device hidden buffer (`[batch, hcDim]`).
    /// @param[in] kvPosStart Starting KV cache slot index (`ropePosStart - 1`).
    /// @param[in] ropePosStart Starting RoPE sequence position index (`kvPosStart + 1`).
    /// @param[in] computeLogits When `true`, computes logits for `tokens.back()` into `bufLogits`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardMtpBatch(
        std::span<const std::uint32_t> tokens,
        compute::BufferId hBuf,
        std::size_t kvPosStart,
        std::size_t ropePosStart,
        bool computeLogits);

    /// @brief Executes one native Qwen4 MTP (`blk.40`) step on PP or TP using explicit per-rank hidden buffers (`REQ-019-01`, `REQ-020-02`).
    /// @param[in] args MTP token span, buffer selection flags, positions, and logit flag.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host staging buffers fail to resize.
    [[nodiscard]] std::expected<void, herald::types::APIError> runMtpForward(const MtpForwardArgs& args);

    std::unique_ptr<gguf::ShardedModel> m_model; ///< Owned multi-shard GGUF v3 mappings.
    tokenizer::BpeTokenizer m_tokenizer; ///< Loaded GPT-2 BPE tokenizer.
    std::vector<DeviceSlot> m_devices; ///< Ordered pipeline-parallel device slots (`REQ-008`, `REQ-019-01`).
    std::vector<std::size_t> m_perDeviceLayerCounts; ///< Layer counts assigned to each device slot.
    std::size_t m_outputDeviceIdx { 0 }; ///< Device slot owning `output_hc_*`, `lmHead`, and logit buffers.
    std::size_t m_pleDeviceIdx { 0 }; ///< Device slot hosting PLE weights, rings, and scratch in TP mode (`REQ-019-01`).
    bool m_tensorParallel { false }; ///< `true` when layers are tensor-sharded across `m_devices` (`REQ-008`, `REQ-019-01`).
    std::size_t m_tpSize { 1 }; ///< Active tensor-parallel world size (`1` in PP mode).
    std::size_t m_tpLocalQHeads { 0 }; ///< Per-rank full-attn Q heads in TP mode.
    std::size_t m_tpLocalKVHeads { 0 }; ///< Per-rank full-attn KV heads in TP mode.
    std::size_t m_tpLocalSsmG { 0 }; ///< Per-rank DeltaNet key/query heads in TP mode.
    std::size_t m_tpLocalSsmV { 0 }; ///< Per-rank DeltaNet value/state heads in TP mode.
    std::size_t m_tpLocalExpFfn { 0 }; ///< Per-rank routed expert intermediate width in TP mode.
    std::size_t m_tpLocalShFfn { 0 }; ///< Per-rank shared expert intermediate width in TP mode.
    std::vector<DeviceWeight> m_lmHeadShards; ///< Per-rank row-sharded LM head weights in TP mode.
    std::vector<std::size_t> m_lmHeadRowOffsets; ///< Per-rank starting vocab row index in TP mode.
    std::vector<compute::BufferId> m_outputHcNormShards; ///< Replicated output HC norm per rank in TP mode.
    std::vector<DeviceWeight> m_outputHcDownShards; ///< Replicated output HC down per rank in TP mode.
    std::vector<DeviceWeight> m_outputHcUpShards; ///< Replicated output HC up per rank in TP mode.
    std::vector<std::vector<float>> m_hTpPartials; ///< Host FP32 staging buffers per TP rank.
    std::vector<std::vector<std::uint16_t>> m_hTpPartialsF16; ///< Host FP16 staging buffers per TP rank.
    std::vector<float> m_hTpReduced; ///< Persistent host FP32 reduced staging buffer for async TP broadcasts (`REQ-019-06`).
    std::vector<std::uint16_t> m_hTpReducedF16; ///< Persistent host FP16 reduced staging buffer for async TP broadcasts (`REQ-019-06`).
    std::size_t m_dflashDeviceIdx { 0 }; ///< Device slot hosting DFlash2 drafter and tap concat buffer (`REQ-021-02`).
    DeviceWeight m_dflashLmHead; ///< Full unsharded LM head copy on `m_dflashDeviceIdx` when TP + DFlash2 is active (`REQ-021-02`).
    std::vector<std::thread> m_tpWorkers; ///< Dedicated low-latency workers for TP ranks `1..N-1`.
    std::mutex m_tpMutex; ///< Protects TP worker shutdown/wait fallback.
    std::atomic<std::uint64_t> m_tpGen { 0 }; ///< Monotonic TP dispatch generation counter.
    std::atomic<std::size_t> m_tpPending { 0 }; ///< Remaining TP workers for active dispatch.
    std::atomic<bool> m_tpStop { false }; ///< Shutdown flag for TP worker threads.
    const std::function<std::expected<void, herald::types::APIError>(std::size_t)>* m_tpTask { nullptr }; ///< Active TP rank callable.
    std::vector<std::expected<void, herald::types::APIError>> m_tpResults; ///< Per-rank status slots for active TP dispatch.
    Qwen4ExpConfig m_config; ///< Parsed hyperparameters.
    Qwen4ExpRunnerOptions m_options; ///< Runtime options.
    AdmissionQueue m_admission; ///< Bounded FIFO request admission queue (`REQ-014-01`).
    std::atomic<bool> m_shutdownRequested { false }; ///< Cooperative cancellation flag raised on server shutdown (`REQ-014-03`).
    std::mutex m_execMutex; ///< Serializes access to mutable device/host model state.
    std::mt19937_64 m_rng; ///< Sampling PRNG.
    ExpertPool m_expertPool; ///< Persistent thread pool for parallel top-K MoE execution.

    // Model-level tensors.
    HostTensor m_tokEmbd; ///< Zero-copy `token_embd.weight`.
    HostTensor m_pleTable; ///< Shard-2 `per_layer_token_embd.weight`.
    void* m_pleAnonPtr { nullptr }; ///< Anonymous THP RAM mapping when `m_activePleIoMode == PleIoMode::Ram`.
    std::size_t m_pleAnonBytes { 0 }; ///< Byte size of `m_pleAnonPtr`.
    std::size_t m_pleShardIndex { 0 }; ///< Shard index owning `m_pleTable`.
    PleIoMode m_activePleIoMode { PleIoMode::Mmap }; ///< Resolved PLE table I/O mode (`REQ-019-02`).
    bool m_pleUsePread { false }; ///< `true` when `m_pleTable` uses `pread()` against OpenZFS ARC.
    std::vector<float> m_outputHcNorm; ///< Final HC mixer norm gamma `[hiddenDim]` (or `[hcDim]`).
    compute::BufferId m_outputHcNormDev { compute::invalidBufferId }; ///< Device copy of `m_outputHcNorm`.
    std::size_t m_outputHcNormElems { 0 }; ///< Logical element count of `m_outputHcNorm`.
    DeviceWeight m_outputHcDown; ///< Final HC down projection `[hcLowRank, hcDim]`.
    DeviceWeight m_outputHcUp; ///< Final HC up projection `[hcDim, hcLowRank]`.
    DeviceWeight m_lmHead; ///< Output projection `[vocabSize, hiddenDim]`.
    std::vector<LayerWeights> m_layers; ///< Trunk layers `[0..numLayers)`.
    std::size_t m_gpuMoeLayerCount { 0 }; ///< Number of trunk MoE layers offloaded to GPU.

    // Host scratch buffers (reused across tokens for zero per-token allocation).
    std::vector<float> m_hResHc; ///< Multi-stream residual `[hcDim]`.
    std::vector<float> m_hXn; ///< Grouped-normed HC input `[hcDim]`.
    std::vector<float> m_hLoInject; ///< HC down+inject output `[hcLowRank + hcCount]`.
    std::vector<float> m_hGate; ///< HC up gate output `[hcDim]`.
    std::vector<float> m_hMixed; ///< Mixed hidden vector `[hiddenDim]`.
    std::vector<float> m_hBlockOut; ///< Sublayer output `[hiddenDim]`.
    std::vector<float> m_hInject; ///< HC inject weights `[hcCount]`.
    std::vector<float> m_hRouterLogits; ///< MoE router logits `[expertCount]`.
    std::vector<float> m_hMoeOut; ///< MoE output accumulator `[hiddenDim]`.
    std::vector<float> m_hShOut; ///< Shared expert output `[hiddenDim]`.
    std::vector<float> m_hPleEmb; ///< Gathered PLE n-gram embedding `[pleTotalDim]`.
    std::vector<float> m_hPleKey; ///< PLE projected key `[hcDim]`.
    std::vector<float> m_hPleVal; ///< PLE projected value `[hiddenDim]`.
    std::vector<float> m_hPleQNorm; ///< PLE normed query `[hcDim]`.
    std::vector<float> m_hPleGated; ///< PLE gated value `[hcDim]`.
    std::vector<float> m_hPleConvIn; ///< PLE normed conv input `[hcDim]`.
    std::vector<std::vector<float>> m_hExpOut; ///< Per-active-expert output buffers `[expertUsedCount][hiddenDim]`.
    std::vector<std::vector<float>> m_hExpInter; ///< Per-active-expert SwiGLU buffers `[expertUsedCount][expertFfnDim]`.
    std::vector<std::uint32_t> m_tokHistory; ///< Recent token IDs for PLE n-gram context.

    // Host staging buffers for batched prefill (`kMaxPrefillBatch`, REQ-008, REQ-019-01).
    std::vector<float> m_hBatchResHc; ///< `[B, hcDim]`.
    std::vector<float> m_hBatchMixed; ///< `[B, hiddenDim]`.
    std::vector<float> m_hBatchBlockOut; ///< `[B, hiddenDim]`.
    std::vector<float> m_hBatchShOut; ///< `[B, hiddenDim]`.
    std::vector<float> m_hBatchPleEmb; ///< `[B, pleTotalDim]`.
    std::vector<float> m_hBatchPleKey; ///< `[B, hcDim]`.
    std::vector<float> m_hBatchPleVal; ///< `[B, hiddenDim]`.

    /// @brief Host-packed recurrent/PLE/KV snapshot for `Qwen4ExpModelRunner` prefix reuse (`REQ-018-05`, `REQ-019-01`).
    struct PrefixSnapshot {
        std::vector<std::uint32_t> tokens; ///< Exact prompt token prefix corresponding to this snapshot.
        std::uint64_t lastUsedTick { 0 }; ///< Monotonic LRU access tick.
        std::vector<std::vector<std::byte>> convStates; ///< Raw `convState` bytes per recurrent layer.
        std::vector<std::vector<std::byte>> ssmStates; ///< Packed `ssmState` bytes per recurrent layer.
        std::vector<std::vector<float>> pleConvHistories; ///< PLE conv1d ring history per PLE layer.
        std::vector<std::uint32_t> tokHistory; ///< Token ID history for PLE n-gram hashing.
        std::vector<std::vector<std::byte>> kCaches; ///< Raw `kCache[0..S*kvRowBytes)` per full-attn layer.
        std::vector<std::vector<std::byte>> vCaches; ///< Raw `vCache[0..S*kvRowBytes)` per full-attn layer.
        std::vector<std::vector<std::byte>> mtpKCaches; ///< Raw MTP `kCache[0..(S-1)*kvRowBytes)` (`1` in PP, `tpSize` in TP, `REQ-019-01`).
        std::vector<std::vector<std::byte>> mtpVCaches; ///< Raw MTP `vCache[0..(S-1)*kvRowBytes)` (`1` in PP, `tpSize` in TP, `REQ-019-01`).
        std::vector<float> mtpLastHidden; ///< Last trunk `res_hc` `[hcDim]` captured at snapshot end (`REQ-019-01`).
        std::vector<std::vector<std::byte>> qsaRawRings; ///< QSA `idxKRawRing` bytes per QSA layer/shard (`REQ-019-01`).
        std::vector<std::vector<std::byte>> qsaPoolCaches; ///< QSA `idxKPoolCache` bytes per QSA layer/shard (`REQ-019-01`).
        std::optional<DFlash2Drafter::Snapshot> dflashSnap; ///< Optional DFlash2 sliding-window KV snapshot (`REQ-021-02`).
        std::size_t totalBytes { 0 }; ///< Total resident host bytes for this snapshot.
    };

    /// @brief Downloads, packs, and LRU-caches the current model state after `prefixTokens` (`REQ-019-01`).
    /// @param[in] prefixTokens Exact prompt token prefix already processed into device/host state.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if snapshot buffers fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> capturePrefixSnapshot(std::span<const std::uint32_t> prefixTokens);

    /// @brief Restores a cached `PrefixSnapshot` into device and host state (`REQ-019-01`).
    /// @param[in] snap Cached snapshot to restore.
    /// @param[in] skipAppendOnlyCaches When `true`, skips re-uploading append-only KV, QSA pool, and MTP KV caches because `snap.tokens` is already a prefix of `m_liveTokens`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if temporary unpack staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> restorePrefixSnapshot(
        const PrefixSnapshot& snap,
        bool skipAppendOnlyCaches = false);

    /// @brief Character-to-token boundary marker at a ChatML `<|im_start|>` delimiter (`REQ-019-07`).
    struct PromptTokenBoundary {
        std::size_t charOffset { 0 }; ///< UTF-8 byte offset in `m_cachedPromptText`.
        std::size_t tokenOffset { 0 }; ///< Corresponding token count in `m_cachedPromptIds`.
    };

    std::vector<PrefixSnapshot> m_prefixCache; ///< Bounded LRU cache of host-packed prefix snapshots.
    std::vector<std::vector<std::byte>> m_stagingConvScratch; ///< Reusable convState snapshot buffers avoiding per-turn page faults (`REQ-019-03`).
    std::vector<std::vector<std::byte>> m_stagingSsmScratch; ///< Reusable ssmState snapshot buffers avoiding per-turn page faults (`REQ-019-03`).
    std::string m_cachedPromptText; ///< Most recently encoded formatted ChatML prompt (`REQ-019-07`).
    std::vector<std::uint32_t> m_cachedPromptIds; ///< Token IDs corresponding to `m_cachedPromptText` (`REQ-019-07`).
    std::vector<PromptTokenBoundary> m_cachedPromptBoundaries; ///< Monotonic `<|im_start|>` and EOF boundaries (`REQ-019-07`).
    std::optional<speculative::NgramProposer> m_cachedProposer; ///< Cached incremental draftless proposer reused across turns (`REQ-020-02`).
    std::vector<std::uint32_t> m_cachedProposerTokens; ///< Exact committed token sequence indexed by `m_cachedProposer` (`REQ-020-02`).
    std::vector<std::uint32_t> m_liveTokens; ///< Exact token prefix currently resident in live state.
    std::uint64_t m_prefixCacheTick { 0 }; ///< Monotonic LRU counter.
    std::atomic<std::uint64_t> m_prefixCacheHitsAtomic { 0 }; ///< Lock-free prefix cache hit counter (`REQ-018-05`).
    std::atomic<std::uint64_t> m_prefixCacheMissesAtomic { 0 }; ///< Lock-free prefix cache miss counter (`REQ-018-05`).
    std::atomic<std::uint64_t> m_prefixCacheTokensReusedAtomic { 0 }; ///< Lock-free reused prompt token counter (`REQ-018-05`).
    std::atomic<std::size_t> m_prefixCacheEntriesAtomic { 0 }; ///< Lock-free resident snapshot gauge (`REQ-018-05`).
    std::atomic<std::size_t> m_prefixCacheBytesAtomic { 0 }; ///< Lock-free resident snapshot byte gauge (`REQ-018-05`).
    std::atomic<std::uint64_t> m_nextToolCallBatchId { 0 }; ///< Monotonic counter ensuring unique multi-turn tool call IDs (`REQ-013-05`).
    std::size_t m_specSnapCount { 0 }; ///< Number of allocated speculative rollback snapshot slots (`[0, kMaxSpecBatch - 1]`, `REQ-020-02`).
    speculative::ProposerStats m_lastSpecStats { }; ///< Draftless speculative counters from the last request (`REQ-020-02`).
    std::atomic<std::uint64_t> m_specDraftsProposedTotal { 0 }; ///< Lock-free cumulative draftless proposed drafts (`REQ-018-05`, `REQ-020-02`).
    std::atomic<std::uint64_t> m_specDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative draftless accepted drafts (`REQ-018-05`, `REQ-020-02`).
    std::atomic<std::uint64_t> m_specDraftsExaminedTotal { 0 }; ///< Lock-free cumulative draftless examined drafts (`REQ-018-05`, `REQ-020-02`).
    bool m_mtpActive { false }; ///< `true` when native `blk.40` MTP head is loaded and enabled (`REQ-019-01`).
    bool m_qsaActive { false }; ///< `true` when QSA sparse FlashAttention indexer is loaded and enabled (`REQ-019-01`).
    std::optional<MtpBlock> m_mtp; ///< Owned native Qwen4 MTP (`blk.<numLayers>`) weights and KV cache (`REQ-019-01`).
    MtpStats m_lastMtpStats { }; ///< MTP draft acceptance counters from the last request (`REQ-019-01`).
    /// @brief Ensures DFlash2 tap buffers exist on `dev` for `batch` tokens (`REQ-021-02`).
    /// @param[in,out] dev Device slot needing tap scratch.
    /// @param[in] batch Required token count.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureDflashTapBuffers(DeviceSlot& dev, std::size_t batch) noexcept;

    /// @brief Taps layer `il` input residual via `hcStreamMean` into `m_dflashTapHost` (`REQ-021-02`).
    /// @param[in,out] dev Device slot running layer `il`.
    /// @param[in] il Trunk layer index.
    /// @param[in] resHcBuf Device residual stream buffer `[batch, hcDim]`.
    /// @param[in] batch Token count.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if staging buffer allocation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> tapDflashLayer(
        DeviceSlot& dev,
        std::size_t il,
        compute::BufferId resHcBuf,
        std::size_t batch);

    /// @brief Uploads committed tapped features from `m_dflashTapHost` into DFlash2 KV cache (`REQ-021-02`).
    /// @param[in] count Number of committed tokens (`<= tapped batch`).
    /// @param[in] startPos Absolute sequence position of token `0`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> flushDflashTap(std::size_t count, std::size_t startPos) noexcept;

    std::atomic<std::uint64_t> m_mtpDraftsProposedTotal { 0 }; ///< Lock-free cumulative MTP proposed drafts (`REQ-018-05`, `REQ-019-01`).
    std::atomic<std::uint64_t> m_mtpDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative MTP accepted drafts (`REQ-018-05`, `REQ-019-01`).
    std::unique_ptr<DFlash2Drafter> m_dflash; ///< Optional DFlash2 parallel block drafter (`REQ-021-02`).
    std::vector<int> m_dflashLayerSlot; ///< Maps trunk layer index to DFlash2 tap slot (`-1` if unused).
    std::size_t m_dflashOnDeviceCount { 0 }; ///< Tokens currently tapped directly into `outDev.bufDflashConcat` on GPU (`REQ-021-02`).
    std::vector<float> m_dflashTapHost; ///< Host interleaved target features `[batch, nTarget * hiddenDim]`.
    std::vector<float> m_dflashMeanHost; ///< Reusable host staging `[batch, hiddenDim]` for one tapped layer.
};

} // namespace herald::runner
