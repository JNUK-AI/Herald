#pragma once

#include "herald/runner/Qwen4ExpTypes.hpp"

namespace herald::runner {

/// @brief Multi-shard `qwen4exp` `ModelRunner` with Hyper-Connections, PLE n-gram table, and Sparse MoE (`REQ-019-01`).
/// @details Keeps dense weights (`~2.95 GB`) on the supplied `compute::Backend` (e.g., OpenCL `gfx1200`)
///          and executes 256-expert MoE FFNs and `IQ4_NL` PLE lookups directly from zero-copy POSIX
///          `mmap` shard views on the host CPU thread pool.
/// @satisfies REQ-019-01
class Qwen4ExpModelRunner final : public ModelRunner, private Qwen4ExpTypes {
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

    /// @brief Describe the loaded device placement for the startup log.
    /// @details REQ-019-08 reports Qwen4-35B-A3B placement before lazy batch allocation.
    /// @return Device counts, memory estimates and prefill limits.
    /// @throws std::bad_alloc if the log string cannot be allocated.
    [[nodiscard]] std::string placementSummary() const;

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

    /// @brief Passkey restricting construction to `Qwen4ExpModelRunner::initialize` while allowing `std::make_unique`.
    /// @satisfies REQ-019-03
    struct PassKey {
        /// @brief Default constructor.
        /// @throws None (noexcept).
        explicit PassKey() noexcept = default;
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

    /// @brief Prepare the vocabulary for sampling and apply any active penalties.
    /// @details REQ-019-18 gathers pipeline rows before the REQ-019-07 penalty pass. Tensor ranks retain their local rows.
    /// @param[in] request Active request parameters.
    /// @param[in] seenIds Unique seen token IDs to penalize.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> prepareSamplingLogits(
        const herald::types::ChatCompletionRequest& request,
        std::span<const std::uint32_t> seenIds) noexcept;

    /// @brief Samples the next token ID from `m_devices[m_outputDeviceIdx].bufLogits` using request sampling controls.
    /// @details Applies repetition and presence penalties on-device (`applyTokenPenalties`) and uses
    ///          on-device `argmax` or 2-stage bitonic `topKSelect` (`1 <= top_k <= 256`) to avoid
    ///          downloading full-vocabulary logits over PCIe (`REQ-008`, `REQ-009`, `REQ-019-01`).
    /// @param[in] request Active request parameters.
    /// @param[in] uniqueSeenIds Unique token IDs generated so far (for `repetition_penalty` / `presence_penalty`).
    /// @param[in] constraint Active strict output grammar, or null for ordinary sampling (REQ-015-02).
    /// @param[in] stepIndex Decode step index used to advance the per-request seeded PRNG.
    /// @return Sampled token ID on success, or `500` `APIError`.
    /// @throws std::bad_alloc if candidate buffer growth fails.
    [[nodiscard]] std::expected<std::uint32_t, herald::types::APIError> sampleNextToken(
        const herald::types::ChatCompletionRequest& request, std::span<const std::uint32_t> uniqueSeenIds,
        std::size_t stepIndex, const json::JsonConstraint* constraint = nullptr);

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

    std::unique_ptr<const std::byte[]> m_tokenStorage; ///< Optional host copy of encoded GGUF v3 token rows (`REQ-019-25`).
    HostTensor m_tokEmbd; ///< Token rows backed by the shard or `m_tokenStorage`.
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
