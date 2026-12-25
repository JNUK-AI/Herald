#pragma once

#include "compute/Backend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "herald/types/ToolCalling.hpp"
#include "speculative/NgramProposer.hpp"
#include "tokenizer/BpeTokenizer.hpp"
#include "json/Constraint.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace herald::runner {

/// @brief Architectural hyperparameters parsed from a Qwen3.5 GGUF v3 header (`REQ-009`).
struct Qwen35Config {
    std::uint32_t numLayers { 0 }; ///< Active trunk decoder blocks (excludes MTP/NextN tail layers).
    std::uint32_t numMtpLayers { 0 }; ///< Multi-Token Prediction auxiliary layers (`qwen35.nextn_predict_layers`).
    std::uint32_t hiddenDim { 0 }; ///< Residual stream width (`qwen35.embedding_length`).
    std::uint32_t ffnDim { 0 }; ///< SwiGLU intermediate width (`qwen35.feed_forward_length`).
    std::uint32_t numQHeads { 0 }; ///< Full-attention query head count (`qwen35.attention.head_count`).
    std::uint32_t numKVHeads { 0 }; ///< Full-attention key/value head count (`qwen35.attention.head_count_kv`).
    std::uint32_t headDim { 0 }; ///< Full-attention per-head width (`qwen35.attention.key_length`).
    std::uint32_t ropeDim { 0 }; ///< Leading rotated dimensions per head (`qwen35.rope.dimension_count`).
    float ropeFreqBase { 10000000.0F }; ///< RoPE frequency base (`qwen35.rope.freq_base`).
    float rmsEps { 1e-6F }; ///< RMSNorm / L2Norm stability epsilon (`qwen35.attention.layer_norm_rms_epsilon`).
    std::uint32_t fullAttnInterval { 4 }; ///< Interval placing full GQA layers (`(l + 1) % interval == 0`).
    std::uint32_t ssmConvKernel { 4 }; ///< Causal depthwise conv1d kernel size (`qwen35.ssm.conv_kernel`).
    std::uint32_t ssmStateSize { 128 }; ///< Per-head DeltaNet state dimension (`qwen35.ssm.state_size`).
    std::uint32_t ssmGroupCount { 16 }; ///< DeltaNet key/query head count (`qwen35.ssm.group_count`).
    std::uint32_t ssmTimeStepRank { 32 }; ///< DeltaNet value/state head count (`qwen35.ssm.time_step_rank`).
    std::uint32_t ssmInnerSize { 4096 }; ///< DeltaNet inner value width (`qwen35.ssm.inner_size`).
    std::uint32_t vocabSize { 0 }; ///< Vocabulary row count derived from `token_embd.weight`.
    std::uint32_t contextLength { 0 }; ///< Native training context length from GGUF metadata (`0` if unspecified).
};

/// @brief Runtime options configuring `Qwen35ModelRunner` (`REQ-005-03`, `REQ-006-01`, `REQ-008`, `REQ-009`).
struct Qwen35RunnerOptions {
    std::size_t maxConcurrent { 1 }; ///< Maximum simultaneous requests (`429` bound).
    std::size_t maxQueued { 8 }; ///< Maximum queued waiters before immediate `429` (`REQ-014-02`).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum FIFO queue wait time in milliseconds (`REQ-014-02`).
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache sequence length allocated per full-attn layer.
    std::size_t defaultMaxTokens { 16384 }; ///< Default completion token cap when `max_tokens` is omitted (`0` = remaining context, `REQ-019-02`).
    bool enableThinking { false }; ///< Leaves `<think>\n` open when `true`; closes empty block when `false`.
    bool enableMtp { true }; ///< Enables Multi-Token Prediction speculative decoding when weights exist (`REQ-009`).
    std::size_t mtpDraftTokens { 2 }; ///< Speculative tokens drafted per verification step (`[1, 3]`).
    speculative::NgramConfig specConfig { }; ///< Optional draftless SAM/PLD or n-gram speculative decoding (`REQ-020-01`).
    std::size_t prefixCacheSlots { 4 }; ///< Maximum cached prefix snapshots (`0` disables prefix caching).
    herald::types::PrefixCachePrecision prefixCachePrecision { herald::types::PrefixCachePrecision::F16 }; ///< Quantization format for cached prefix snapshots.
    compute::KvCacheType kvCacheType { compute::KvCacheType::F16 }; ///< Active on-device KV cache storage format (`F16`, `Q8_0`, `Q4_0`, `F32`).
    std::optional<std::uint64_t> seed { std::nullopt }; ///< Optional deterministic PRNG seed for sampling.
};

/// @brief Diagnostics summarizing host prefix state cache usage and reuse (`REQ-009`).
struct PrefixCacheStats {
    std::uint64_t hits { 0 }; ///< Number of requests that restored a cached prefix snapshot.
    std::uint64_t misses { 0 }; ///< Number of requests that prefilled cold from token 0.
    std::uint64_t tokensReused { 0 }; ///< Cumulative prompt tokens skipped via prefix cache hits.
    std::size_t cachedEntries { 0 }; ///< Number of snapshots currently resident in host RAM.
    std::size_t cachedBytes { 0 }; ///< Total packed byte footprint of resident snapshots.
};

/// @brief Production Qwen3.5 hybrid Gated DeltaNet + full GQA `ModelRunner` over `compute::Backend` (`REQ-005-03`..`REQ-009`).
/// @details Loads GGUF v3 weights (`F32`, `Q4_K`, `Q5_K`, `Q6_K`), embeds the standalone `lib/tokenizer`
///          BPE encoder/decoder, executes every trunk layer on the supplied `compute::Backend`
///          (CPU reference or live OpenCL `gfx1200`), and releases all backend buffers deterministically.
class Qwen35ModelRunner final : public ModelRunner {
public:
    /// @brief Pass-key restricting `std::make_unique<Qwen35ModelRunner>` to factory loaders (`REQ-009`).
    struct PassKey { };

    /// @brief Constructs a runner via factory `PassKey` (`REQ-009`).
    /// @param[in] key Factory construction token.
    /// @param[in] backend Compute backend instance.
    /// @param[in] options Runner options.
    /// @throws None (noexcept).
    Qwen35ModelRunner(PassKey key, std::shared_ptr<compute::Backend> backend, Qwen35RunnerOptions options);

    /// @brief Loads a Qwen3.5 GGUF v3 model file from disk (`REQ-009`).
    /// @param[in] path Path to the GGUF v3 model artifact.
    /// @param[in] backend Shared compute backend executing tensor operations.
    /// @param[in] options Optional runtime limits and prompt formatting flags.
    /// @return Owned `Qwen35ModelRunner`, or pre-commit `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen35ModelRunner>, herald::types::APIError> loadFromFile(
        std::string_view path,
        std::shared_ptr<compute::Backend> backend,
        Qwen35RunnerOptions options = { })
    {
        if (!backend) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::InternalServerError, "Compute backend is null", "server_error", "invalid_backend"));
        }
        std::unique_ptr<Qwen35ModelRunner> runner       = std::make_unique<Qwen35ModelRunner>(PassKey { }, std::move(backend), options);
        std::expected<void, herald::types::APIError> ok = runner->initializeFromFile(path);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return runner;
    }

    /// @brief Loads a Qwen3.5 GGUF v3 model from an in-memory buffer (used by synthetic tests).
    /// @details Caller must keep `buffer` alive for the lifetime of the returned runner because
    ///          `token_embd.weight` rows are dequantized directly from the mapped view.
    /// @param[in] buffer Read-only GGUF v3 byte span.
    /// @param[in] backend Shared compute backend executing tensor operations.
    /// @param[in] options Optional runtime limits and prompt formatting flags.
    /// @return Owned `Qwen35ModelRunner`, or pre-commit `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen35ModelRunner>, herald::types::APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<compute::Backend> backend,
        Qwen35RunnerOptions options = { })
    {
        if (!backend) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::InternalServerError, "Compute backend is null", "server_error", "invalid_backend"));
        }
        std::unique_ptr<Qwen35ModelRunner> runner       = std::make_unique<Qwen35ModelRunner>(PassKey { }, std::move(backend), options);
        std::expected<void, herald::types::APIError> ok = runner->initialize(buffer);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return runner;
    }

    /// @brief Frees every allocated `compute::BufferId` before releasing the backend reference.
    /// @throws None (noexcept).
    ~Qwen35ModelRunner() noexcept override;

    /// @brief Deleted copy constructor (runner owns unique device buffers).
    Qwen35ModelRunner(const Qwen35ModelRunner&) = delete;
    /// @brief Deleted copy assignment operator (runner owns unique device buffers).
    Qwen35ModelRunner& operator=(const Qwen35ModelRunner&) = delete;
    /// @brief Deleted move constructor (runner holds pinned buffer handles).
    Qwen35ModelRunner(Qwen35ModelRunner&&) = delete;
    /// @brief Deleted move assignment operator (runner holds pinned buffer handles).
    Qwen35ModelRunner& operator=(Qwen35ModelRunner&&) = delete;

    /// @brief Returns the parsed Qwen3.5 architectural configuration.
    /// @return Const reference to `Qwen35Config`.
    /// @throws None (noexcept).
    [[nodiscard]] const Qwen35Config& config() const noexcept { return m_config; }

    /// @brief Returns the active compute backend metadata.
    /// @return Const reference to `compute::BackendInfo`.
    /// @throws None (noexcept).
    [[nodiscard]] const compute::BackendInfo& backendInfo() const noexcept { return m_backend->info(); }

    /// @brief Reports whether the MTP speculative draft head is loaded and active (`REQ-009`).
    /// @return `true` if `blk.<numLayers>` MTP tensors were loaded and enabled.
    /// @throws None (noexcept).
    [[nodiscard]] bool mtpActive() const noexcept { return m_mtp.loaded; }

    /// @brief Returns draft acceptance counters from the most recent `generate`/`generateStreaming` call.
    /// @return `MtpStats` record.
    /// @throws None (noexcept).
    [[nodiscard]] MtpStats lastMtpStats() const noexcept { return m_lastMtpStats; }

    /// @brief Returns draftless speculative counters from the most recent `generate`/`generateStreaming` call (`REQ-020-01`).
    /// @return `speculative::ProposerStats` record.
    /// @throws None (noexcept).
    [[nodiscard]] speculative::ProposerStats lastSpecStats() const noexcept { return m_lastSpecStats; }

    /// @brief Returns cumulative prefix state cache statistics (`REQ-009`).
    /// @return `PrefixCacheStats` snapshot.
    /// @throws None (noexcept).
    [[nodiscard]] PrefixCacheStats prefixCacheStats() const noexcept { return m_prefixCacheStats; }

    /// @brief Drops all cached prefix snapshots from host memory (`REQ-009`).
    /// @throws None (noexcept).
    void clearPrefixCache() noexcept;

    /// @copydoc ModelRunner::tryAcquireSlot
    [[nodiscard]] bool tryAcquireSlot() noexcept override;

    /// @copydoc ModelRunner::releaseSlot
    void releaseSlot() noexcept override;

    /// @copydoc ModelRunner::cancelQueuedSlots
    void cancelQueuedSlots() noexcept override;

    /// @brief Returns current admission queue statistics (`REQ-014-02`).
    /// @return `AdmissionStats` snapshot.
    /// @throws None (noexcept).
    [[nodiscard]] AdmissionStats admissionStats() const noexcept;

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
    /// @brief Uploaded weight tensor descriptor bound to a backend buffer handle.
    struct WeightTensor {
        compute::BufferId id { compute::invalidBufferId }; ///< Allocated backend buffer handle.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Storage format (`F32`, `Q4_K`, `Q5_K`, `Q6_K`).
        std::size_t rows { 0 }; ///< Matrix row count (output dimension).
        std::size_t cols { 0 }; ///< Matrix column count (input dimension).
    };

    /// @brief Weights and mutable state buffers for one trunk decoder layer (`0..numLayers-1`).
    struct LayerData {
        bool isRecurrent { false }; ///< `true` for Gated DeltaNet; `false` for full GQA attention.
        WeightTensor attnNorm; ///< Pre-attention RMSNorm weights `[hiddenDim]`.
        WeightTensor postAttnNorm; ///< Pre-FFN RMSNorm weights `[hiddenDim]`.
        WeightTensor ffnGate; ///< SwiGLU gate projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnUp; ///< SwiGLU up projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnDown; ///< SwiGLU down projection `[hiddenDim, ffnDim]`.

        // Gated DeltaNet tensors (populated when `isRecurrent == true`).
        WeightTensor attnQkv; ///< Fused QKV projection `[convDim, hiddenDim]`.
        WeightTensor attnGate; ///< Output gate projection `[innerSize, hiddenDim]`.
        WeightTensor ssmAlpha; ///< Decay gate projection `[timeStepRank, hiddenDim]`.
        WeightTensor ssmBeta; ///< Update step projection `[timeStepRank, hiddenDim]`.
        WeightTensor ssmConv1d; ///< Causal conv1d weights `[convDim, convKernel]`.
        WeightTensor ssmDtBias; ///< Time-step bias `[timeStepRank]`.
        WeightTensor ssmA; ///< `-exp(A_log)` factors `[timeStepRank]`.
        WeightTensor ssmNorm; ///< Per-head DeltaNet output RMSNorm `[stateSize]`.
        WeightTensor ssmOut; ///< DeltaNet output projection `[hiddenDim, innerSize]`.
        compute::BufferId convState { compute::invalidBufferId }; ///< Mutable on-device conv1d rolling window `[convDim * (convKernel - 1)]`.
        compute::BufferId ssmState { compute::invalidBufferId }; ///< Mutable on-device recurrent state `[timeStepRank * stateSize * stateSize]`.
        std::array<compute::BufferId, 3> convStateSnaps { compute::invalidBufferId, compute::invalidBufferId, compute::invalidBufferId }; ///< MTP rollback snapshots for `convState`.
        std::array<compute::BufferId, 3> ssmStateSnaps { compute::invalidBufferId, compute::invalidBufferId, compute::invalidBufferId }; ///< MTP rollback snapshots for `ssmState`.

        // Full GQA gated attention tensors (populated when `isRecurrent == false`).
        WeightTensor attnQ; ///< Double-width interleaved Q+gate projection `[numQHeads * headDim * 2, hiddenDim]`.
        WeightTensor attnK; ///< Key projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnV; ///< Value projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnQNorm; ///< Per-head query RMSNorm `[headDim]`.
        WeightTensor attnKNorm; ///< Per-head key RMSNorm `[headDim]`.
        WeightTensor attnOutput; ///< Attention output projection `[hiddenDim, numQHeads * headDim]`.
        compute::BufferId kCache { compute::invalidBufferId }; ///< KV cache keys `[maxContextTokens, numKVHeads, headDim]`.
        compute::BufferId vCache { compute::invalidBufferId }; ///< KV cache values `[maxContextTokens, numKVHeads, headDim]`.
    };

    /// @brief Weights and KV cache for the Qwen3.5 NextN/MTP speculative draft layer (`blk.<numLayers>`, `REQ-009`).
    struct MtpLayerData {
        bool loaded { false }; ///< `true` when MTP tensors and caches are initialized.
        WeightTensor enorm; ///< Pre-projection embedding RMSNorm `[hiddenDim]`.
        WeightTensor hnorm; ///< Pre-projection hidden-state RMSNorm `[hiddenDim]`.
        WeightTensor ehProj; ///< Fusion projection `[hiddenDim, 2 * hiddenDim]` (`Q8_0` on Qwen3.5-4B).
        WeightTensor sharedHeadNorm; ///< Final RMSNorm before tied LM head `[hiddenDim]`.
        WeightTensor attnNorm; ///< Pre-attention RMSNorm `[hiddenDim]`.
        WeightTensor attnQ; ///< Interleaved Q+gate projection `[numQHeads * headDim * 2, hiddenDim]`.
        WeightTensor attnK; ///< Key projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnV; ///< Value projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnQNorm; ///< Per-head query RMSNorm `[headDim]`.
        WeightTensor attnKNorm; ///< Per-head key RMSNorm `[headDim]`.
        WeightTensor attnOutput; ///< Attention output projection `[hiddenDim, numQHeads * headDim]`.
        WeightTensor postAttnNorm; ///< Pre-FFN RMSNorm `[hiddenDim]`.
        WeightTensor ffnGate; ///< SwiGLU gate projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnUp; ///< SwiGLU up projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnDown; ///< SwiGLU down projection `[hiddenDim, ffnDim]`.
        compute::BufferId kCache { compute::invalidBufferId }; ///< MTP KV cache keys `[maxContextTokens, numKVHeads, headDim]`.
        compute::BufferId vCache { compute::invalidBufferId }; ///< MTP KV cache values `[maxContextTokens, numKVHeads, headDim]`.
    };

    /// @brief Maps a GGUF file from disk and invokes `initialize` (`REQ-009`).
    /// @param[in] path Path to the GGUF v3 model file.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromFile(std::string_view path);

    /// @brief Bundled trunk layer tensor dimensions (`REQ-009`).
    struct LayerDims {
        std::size_t convDim { 0 }; ///< DeltaNet conv1d width.
        std::size_t valDim { 0 }; ///< DeltaNet inner value width.
        std::size_t qFullDim { 0 }; ///< Full-attn interleaved Q+gate width.
        std::size_t qDim { 0 }; ///< Full-attn query width.
        std::size_t kvDim { 0 }; ///< Full-attn key/value width.
        std::size_t kvRowBytes { 0 }; ///< Encoded byte width per KV row.
    };

    /// @brief Allocates a float32 device buffer of `count` elements and tracks it (`REQ-008`).
    /// @param[in] count Element count.
    /// @param[out] dst Output buffer identifier.
    /// @return `true` on success, `false` on allocation failure.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] bool allocF32(std::size_t count, compute::BufferId& dst);

    /// @brief Parses and validates `m_config` from `m_ggufView` (`REQ-009`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseModelConfig();

    /// @brief Loads `output_norm`, `lm_head`, and `token_embd` tensors (`REQ-009`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadHeaderWeights();

    /// @brief Loads common, recurrent, or GQA tensors for one trunk layer (`REQ-009`).
    /// @param[in] layerIdx Layer index `[0, numLayers)`.
    /// @param[in] dims Derived tensor dimensions.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadSingleLayer(std::uint32_t layerIdx, const LayerDims& dims);

    /// @brief Allocates single-token and batched scratch buffers (`REQ-008`, `REQ-009`).
    /// @param[in] dims Derived tensor dimensions.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] std::expected<void, herald::types::APIError> allocateScratchBuffers(const LayerDims& dims);

    /// @brief Allocates batched prefill scratch buffers (`REQ-008`, `REQ-009`).
    /// @param[in] dims Derived tensor dimensions.
    /// @return `true` on success.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] bool allocateBatchScratch(const LayerDims& dims);

    /// @brief Loads optional NextN/MTP speculative draft layer tensors (`REQ-009`).
    /// @param[in] dims Derived tensor dimensions.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadMtpLayer(const LayerDims& dims);

    /// @brief Allocates speculative rollback snapshots and MTP scratch buffers (`REQ-009`, `REQ-020-01`).
    /// @param[in] dims Derived tensor dimensions.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] std::expected<void, herald::types::APIError> allocateSpecSnapshots(const LayerDims& dims);

    /// @brief Returns whether the active KV cache format matches `headDim` constraints (`REQ-008`).
    /// @return `true` when valid.
    /// @throws None (noexcept).
    [[nodiscard]] bool validateKvCacheType() const noexcept;

    /// @brief Runs single-token recurrent DeltaNet sub-block for `layer` (`REQ-009`).
    /// @param[in,out] layer Active recurrent layer.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardTokenRecurrent(LayerData& layer) noexcept;

    /// @brief Runs single-token full GQA attention sub-block for `layer` (`REQ-009`).
    /// @param[in,out] layer Active attention layer.
    /// @param[in] pos Sequence position index.
    /// @param[in] attnScale Attention scaling factor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardTokenAttention(LayerData& layer, std::size_t pos, float attnScale) noexcept;

    /// @brief Runs single-token SwiGLU FFN and next-layer RMSNorm (`REQ-009`).
    /// @param[in] layer Active layer.
    /// @param[in] nextNormId Next layer's `attnNorm` (or `outputNorm`), or `invalidBufferId` to skip.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardTokenFfn(const LayerData& layer, compute::BufferId nextNormId) noexcept;

    /// @brief Runs batched recurrent DeltaNet sub-block for `layer` (`REQ-009`).
    /// @param[in,out] layer Active recurrent layer.
    /// @param[in] batch Token batch size.
    /// @param[in] captureSnaps When `true`, writes speculative rollback snapshots.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardBatchRecurrent(LayerData& layer, std::size_t batch, bool captureSnaps) noexcept;

    /// @brief Runs batched full GQA attention sub-block for `layer` (`REQ-009`).
    /// @param[in,out] layer Active attention layer.
    /// @param[in] posStart Starting sequence position index.
    /// @param[in] batch Token batch size.
    /// @param[in] attnScale Attention scaling factor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardBatchAttention(LayerData& layer, std::size_t posStart, std::size_t batch, float attnScale) noexcept;

    /// @brief Runs batched SwiGLU FFN and next-layer RMSNorm (`REQ-009`).
    /// @param[in] layer Active layer.
    /// @param[in] batch Token batch size.
    /// @param[in] nextNormId Next layer's `attnNorm` (or `outputNorm`), or `invalidBufferId` to skip.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardBatchFfn(const LayerData& layer, std::size_t batch, compute::BufferId nextNormId) noexcept;

    /// @brief Runs MTP attention sub-block for a single token (`REQ-009`).
    /// @param[in] mtpPos KV cache slot index.
    /// @param[in] ropePos RoPE position index.
    /// @param[in] attnScale Attention scaling factor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardMtpTokenAttn(std::size_t mtpPos, std::size_t ropePos, float attnScale) noexcept;

    /// @brief Runs batched MTP fusion of token embeddings and hidden states (`REQ-009`).
    /// @param[in] tokenIds Batch token IDs.
    /// @param[in] hPrevBatchBuf Previous hidden states `[batch, hiddenDim]`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardMtpBatchFusion(std::span<const std::uint32_t> tokenIds, compute::BufferId hPrevBatchBuf) noexcept;

    /// @brief Runs batched MTP attention sub-block (`REQ-009`).
    /// @param[in] mtpPosStart First KV cache slot index.
    /// @param[in] ropePosStart First RoPE position index.
    /// @param[in] batch Token batch size.
    /// @param[in] attnScale Attention scaling factor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardMtpBatchAttn(std::size_t mtpPosStart, std::size_t ropePosStart, std::size_t batch, float attnScale) noexcept;

    /// @brief Releases all owned backend buffers deterministically (`REQ-008`).
    /// @throws None (noexcept).
    void releaseBuffers() noexcept;

    /// @brief Allocates a backend buffer and tracks it for deterministic cleanup.
    /// @param[in] byteSize Positive allocation byte size.
    /// @return Allocated `compute::BufferId` or `APIError`.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] std::expected<compute::BufferId, herald::types::APIError> allocTracked(std::size_t byteSize);

    /// @brief Uploads a required tensor from `m_ggufView` into the compute backend.
    /// @param[in] name Exact GGUF tensor name.
    /// @param[in] expectedRows Expected matrix row count (or vector length for 1D tensors).
    /// @param[in] expectedCols Expected matrix column count (`1` for 1D tensors).
    /// @return Populated `WeightTensor` or `APIError`.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] std::expected<WeightTensor, herald::types::APIError> uploadWeight(
        std::string_view name,
        std::size_t expectedRows,
        std::size_t expectedCols);

    /// @brief Looks up and dequantizes one token embedding row on-device (`REQ-009`).
    /// @param[in] dst Output float buffer (`m_tokenEmbd.cols` floats).
    /// @param[in] tokenId Vocabulary token index (`< m_tokenEmbd.rows`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> embeddingLookup(
        compute::BufferId dst,
        std::uint32_t tokenId) noexcept;

    /// @brief Looks up and dequantizes `batch` token embedding rows on-device (`REQ-009`).
    /// @param[in] dst Output float buffer (`batch * m_tokenEmbd.cols` floats).
    /// @param[in] tokenIds Device buffer holding `batch` `std::uint32_t` token indices.
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> embeddingLookupBatch(
        compute::BufferId dst,
        compute::BufferId tokenIds,
        std::size_t batch) noexcept;

    /// @brief Dispatches matrix-vector multiply over `F32`, `Q4_K`, `Q5_K`, or `Q6_K` weights.
    /// @param[in] dst Output float buffer (`w.rows` floats).
    /// @param[in] w Weight tensor descriptor.
    /// @param[in] vec Input float buffer (`w.cols` floats).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> matVec(
        compute::BufferId dst,
        const WeightTensor& w,
        compute::BufferId vec) noexcept;

    /// @brief Dispatches batched matrix multiply over `F32`, `Q4_K`, `Q5_K`, or `Q6_K` weights.
    /// @param[in] dst Output float buffer (`batch * w.rows` floats).
    /// @param[in] w Weight tensor descriptor.
    /// @param[in] mat Input float buffer (`batch * w.cols` floats).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> matMat(
        compute::BufferId dst,
        const WeightTensor& w,
        compute::BufferId mat,
        std::size_t batch) noexcept;

    /// @brief Parses configuration, validates/uploads weights, and allocates scratch/state buffers.
    /// @param[in] buffer Backing GGUF v3 bytes.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal allocations fail.
    [[nodiscard]] std::expected<void, herald::types::APIError> initialize(std::span<const std::byte> buffer);

    /// @brief Clears recurrent conv/SSM states before starting a new request.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> resetStates();

    /// @brief Executes one forward step for `tokenId` at sequence position `pos`.
    /// @details When `computeLogits == true`, logits remain on-device in `m_bufLogits` for
    ///          `sampleNextTokenOnDevice()` (eliminating the `~1.7 ms` PCIe download).
    /// @param[in] tokenId Input vocabulary token ID.
    /// @param[in] pos Sequence position index (`< maxContextTokens`).
    /// @param[in] computeLogits When `false`, skips final RMSNorm and LM head (prefill speedup).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardToken(
        std::uint32_t tokenId,
        std::size_t pos,
        bool computeLogits);

    /// @brief Executes a batched prefill chunk (`2..maxPrefillBatch` tokens) across all layers (`REQ-009`).
    /// @param[in] tokenIds Prompt token IDs for this chunk.
    /// @param[in] posStart Starting sequence position index.
    /// @param[in] computeLastLogits When `true`, computes LM-head logits for the last token into `m_bufLogits`.
    /// @param[in] computeAllNorms When `true`, applies final `output_norm` to all batch rows in `m_bufBNorm`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardBatch(
        std::span<const std::uint32_t> tokenIds,
        std::size_t posStart,
        bool computeLastLogits,
        bool computeAllNorms = false);

    /// @brief Runs a single-token MTP draft step from `(tokenId, hPrevBuf)` (`REQ-009`).
    /// @param[in] tokenId Token ID whose embedding is fused with `hPrevBuf`.
    /// @param[in] hPrevBuf Device buffer holding the preceding hidden state (`hiddenDim` floats).
    /// @param[in] mtpPos KV cache slot index inside `m_mtp.kCache`/`vCache`.
    /// @param[in] ropePos Position index applied to MTP RoPE.
    /// @param[in] computeLogits When `true`, projects `m_bufNorm` through `m_lmHead` into `m_bufLogits`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardMtpToken(
        std::uint32_t tokenId,
        compute::BufferId hPrevBuf,
        std::size_t mtpPos,
        std::size_t ropePos,
        bool computeLogits);

    /// @brief Runs a batched MTP forward pass over `(tokenIds[i], hPrevBatchBuf[i])` pairs (`REQ-009`).
    /// @param[in] tokenIds Token IDs for each pair.
    /// @param[in] hPrevBatchBuf Device buffer of shape `[batch, hiddenDim]`.
    /// @param[in] mtpPosStart First KV cache slot index in `m_mtp.kCache`/`vCache`.
    /// @param[in] ropePosStart First RoPE position index.
    /// @param[in] computeLastLogits When `true`, projects the last MTP output row into `m_bufLogits`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardMtpBatch(
        std::span<const std::uint32_t> tokenIds,
        compute::BufferId hPrevBatchBuf,
        std::size_t mtpPosStart,
        std::size_t ropePosStart,
        bool computeLastLogits);

    /// @brief Runs batched speculative verification of `[t_0, d_1, ..., d_K]` with state snapshots (`REQ-009`).
    /// @details Leaves per-token post-`output_norm` hidden states in `m_bufBNorm` and logits in
    ///          `m_bufVerifyLogits`. Captures recurrent state snapshots after tokens `0..batch-2`.
    /// @param[in] tokenIds Drafted token sequence of length `2..maxMtpDrafts+1`.
    /// @param[in] posStart Sequence position of `tokenIds[0]`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> forwardBatchVerify(
        std::span<const std::uint32_t> tokenIds,
        std::size_t posStart);

    /// @brief Restores all recurrent layers' conv1d and DeltaNet states from snapshot `snapSlot` (`REQ-009`).
    /// @param[in] snapSlot Snapshot index in `[0, m_mtpDraftCount)`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> restoreRecurrentSnapshot(std::size_t snapSlot) noexcept;

    /// @brief Per-request sampling hyperparameters derived from `ChatCompletionRequest` (`REQ-004-01`, `REQ-009`).
    struct SamplingParams {
        double temperature { 0.0 }; ///< Sampling temperature (`0.0` = greedy argmax).
        double topP { 1.0 }; ///< Nucleus probability threshold in `[0.0, 1.0]`.
        double minP { 0.0 }; ///< Minimum relative probability threshold in `[0.0, 1.0]`.
        std::optional<std::uint64_t> topK { }; ///< Optional top-K candidate cap (`>= 1`).
        double presencePenalty { 0.0 }; ///< Optional additive presence penalty in `[-2.0, 2.0]`.
        double repetitionPenalty { 1.0 }; ///< Multiplicative repetition penalty in `[0.01, 10.0]`.
    };

    /// @brief Ranked candidate logit pair retained during sampling (`REQ-009`).
    struct SampleCandidate {
        float logit { 0.0F }; ///< Penalized or raw logit value for token `id`.
        std::uint32_t id { 0 }; ///< Vocabulary token index.
    };

    /// @brief Extracts top penalized candidates from on-device `m_bufLogits`, optionally filtered by `constraint` (`REQ-009`, `REQ-015-02`).
    /// @details Downloads only 4 bytes for unconstrained unpenalized greedy decoding; falls back to
    ///          full host logits when `topK > 512`, filtered GPU candidates overflow `512`, or no
    ///          top-512 token satisfies `constraint`.
    /// @param[in] params Active sampling hyperparameters.
    /// @param[in] seenTokens Distinct tokens already emitted in the current completion.
    /// @param[in] extraSeen Additional speculative draft tokens preceding the current position.
    /// @param[out] outCandidates Filtered candidate list sorted descending by penalized logit.
    /// @param[in] constraint Optional active JSON constraint automaton (`nullptr` for unconstrained decoding).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if allocating candidate buffers fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> extractPenalizedCandidates(
        const SamplingParams& params,
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen,
        std::vector<SampleCandidate>& outCandidates,
        const json::JsonConstraint* constraint = nullptr);

    /// @brief Builds a normalized `top_p` / `top_k` / `presence_penalty` distribution from `m_bufLogits` (`REQ-009`, `REQ-015-02`).
    /// @param[in] params Active sampling hyperparameters.
    /// @param[in] seenTokens Distinct tokens already emitted in the current completion.
    /// @param[in] extraSeen Additional speculative draft tokens preceding the current position.
    /// @param[out] distOut Normalized `(tokenId, probability)` pairs summing to `1.0`.
    /// @param[in] constraint Optional active JSON constraint automaton (`nullptr` for unconstrained decoding).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if allocating distribution storage fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> buildSamplingDistribution(
        const SamplingParams& params,
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen,
        std::vector<std::pair<std::uint32_t, double>>& distOut,
        const json::JsonConstraint* constraint = nullptr);

    /// @brief Samples the next token directly from on-device `m_bufLogits` (`REQ-009`, `REQ-015-02`).
    /// @details Applies `presence_penalty`, `top_k`, `temperature`, `top_p`, and optional
    ///          `json::JsonConstraint` masking consistently across greedy and sampled decoding.
    /// @param[in] params Active sampling hyperparameters.
    /// @param[in] seenTokens Distinct tokens already emitted in the current completion.
    /// @param[in] extraSeen Additional speculative draft tokens preceding the current position.
    /// @param[in,out] rng PRNG used when `params.temperature > 0.0`.
    /// @param[in] constraint Optional active JSON constraint automaton (`nullptr` for unconstrained decoding).
    /// @return Selected token ID, or `APIError`.
    /// @throws std::bad_alloc if fallback host download fails.
    [[nodiscard]] std::expected<std::uint32_t, herald::types::APIError> sampleNextTokenOnDevice(
        const SamplingParams& params,
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen,
        std::mt19937_64& rng,
        const json::JsonConstraint* constraint = nullptr);

    /// @brief Checks whether a candidate token passes the optional JSON constraint (`REQ-015-02`).
    /// @param[in] id Vocabulary token ID.
    /// @param[in] constraint Optional active JSON constraint automaton.
    /// @return `true` if allowed.
    /// @throws None (noexcept).
    [[nodiscard]] bool isTokenAllowedByConstraint(std::uint32_t id, const json::JsonConstraint* constraint) const noexcept;

    /// @brief Uploads unique seen token IDs and applies penalties on-device (`REQ-009`).
    /// @param[in] params Sampling parameters.
    /// @param[in] seenTokens Distinct tokens emitted so far.
    /// @param[in] extraSeen Additional speculative draft tokens.
    /// @return `true` if penalties were applied on-device, `false` if skipped, or `APIError`.
    /// @throws std::bad_alloc if staging buffer allocation fails.
    [[nodiscard]] std::expected<bool, herald::types::APIError> applyPenaltiesOnDevice(
        const SamplingParams& params,
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen);

    /// @brief Fast unconstrained on-device argmax or bitonic top-K selection (`REQ-009`).
    /// @param[in] targetCap Number of candidates to select.
    /// @param[in] isGreedy Uses 4-byte argmax when `true`.
    /// @param[out] outCandidates Selected candidate list.
    /// @return `true` if handled on-device, `false` if caller must fall back, or `APIError`.
    /// @throws std::bad_alloc if candidate vector fails to grow.
    [[nodiscard]] std::expected<bool, herald::types::APIError> selectUnconstrainedFast(
        std::size_t targetCap,
        bool isGreedy,
        std::vector<SampleCandidate>& outCandidates);

    /// @brief Bundled candidate selection context (`REQ-009`, `REQ-015-02`).
    struct CandidateSelectCtx {
        const SamplingParams* params { nullptr }; ///< Active sampling parameters.
        const std::unordered_set<std::uint32_t>* seenTokens { nullptr }; ///< Emitted token set.
        std::span<const std::uint32_t> extraSeen { }; ///< Speculative draft prefix.
        const json::JsonConstraint* constraint { nullptr }; ///< Optional JSON constraint.
        std::size_t targetCap { 1 }; ///< Candidate retention limit.
        bool hasPenalty { false }; ///< Presence penalty active.
        bool hasRepPenalty { false }; ///< Repetition penalty active.
        bool isGreedy { true }; ///< Greedy decoding active.
        bool penaltiesApplied { false }; ///< On-device penalties already applied.
    };

    /// @brief Tier-1 on-device filtered candidate selection (`REQ-009`, `REQ-015-02`).
    /// @param[in] ctx Candidate selection context.
    /// @param[out] outCandidates Filtered candidates sorted descending.
    /// @return `true` if handled in tier 1, `false` to fall back to tier 2, or `APIError`.
    /// @throws std::bad_alloc if candidate vectors fail to grow.
    [[nodiscard]] std::expected<bool, herald::types::APIError> selectFilteredTier1(
        const CandidateSelectCtx& ctx,
        std::vector<SampleCandidate>& outCandidates);

    /// @brief Tier-2 full-vocabulary host logit scan (`REQ-009`, `REQ-015-02`).
    /// @param[in] ctx Candidate selection context.
    /// @param[out] outCandidates Top candidates sorted descending.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if host logit download buffer fails to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> selectFullVocabHost(
        const CandidateSelectCtx& ctx,
        std::vector<SampleCandidate>& outCandidates);

    /// @brief Forward declaration for host-packed prefix cache payload (`REQ-009`).
    struct PackedTensor;
    struct PrefixSnapshot;

    /// @brief Downloads and packs a device float buffer into a `PackedTensor` (`REQ-009`).
    /// @param[in] buf Source device buffer.
    /// @param[in] count Float element count.
    /// @param[out] dst Output packed tensor.
    /// @param[in,out] scratch Reusable host float staging vector.
    /// @return Packed byte size added, or `APIError`.
    /// @throws std::bad_alloc if staging allocation fails.
    [[nodiscard]] std::expected<std::size_t, herald::types::APIError> downloadAndPackTensor(
        compute::BufferId buf,
        std::size_t count,
        PackedTensor& dst,
        std::vector<float>& scratch) const;

    /// @brief Downloads raw encoded KV bytes into a `PackedTensor` (`REQ-009`).
    /// @param[in] buf Source device buffer.
    /// @param[in] byteCount Raw byte count.
    /// @param[out] dst Output packed tensor.
    /// @return Byte count added, or `APIError`.
    /// @throws std::bad_alloc if destination buffer fails to resize.
    [[nodiscard]] std::expected<std::size_t, herald::types::APIError> downloadRawKvTensor(
        compute::BufferId buf,
        std::size_t byteCount,
        PackedTensor& dst) const;

    /// @brief Evicts least-recently-used prefix cache entries while at capacity (`REQ-009`).
    /// @throws None (noexcept).
    void evictPrefixCacheIfFull() noexcept;

    /// @brief Mutable state carried across helper stages of `generateStreaming()` (`REQ-009`).
    struct GenerateCtx {
        const herald::types::ChatCompletionRequest* request { nullptr }; ///< Active request.
        const TokenCallback* onToken { nullptr }; ///< Optional streaming callback.
        std::vector<std::uint32_t> promptIds; ///< Tokenised prompt IDs.
        std::size_t pos { 0 }; ///< Active KV sequence position.
        std::size_t mtpPos { 0 }; ///< Active MTP KV cache position.
        std::uint64_t cachedPromptTokens { 0 }; ///< Reused prefix token count.
        std::uint64_t prefillUs { 0 }; ///< Measured prefill latency in microseconds.
        std::uint64_t maxGen { 0 }; ///< Maximum completion tokens.
        std::uint64_t completionTokens { 0 }; ///< Generated tokens emitted so far.
        SamplingParams sampling { }; ///< Active sampling hyperparameters.
        SamplingParams greedySampling { }; ///< Greedy counterpart for draft verification.
        bool isGreedy { true }; ///< `true` when temperature <= `1e-6`.
        std::unordered_set<std::uint32_t> seenTokens; ///< Distinct emitted tokens.
        std::mt19937_64 rng; ///< Per-request PRNG.
        std::string accumulated; ///< Accumulated text for stop sequence matching.
        herald::types::FinishReason reason { herald::types::FinishReason::Length }; ///< Active finish reason.
        bool cancelled { false }; ///< Set when `onToken` returns `false`.
        bool stopLoop { false }; ///< Set on stop token, stop sequence, or cancellation.
        bool emittedStreamEvent { false }; ///< `true` once at least one SSE token event was emitted.
        std::size_t silentBufferedTokens { 0 }; ///< Consecutive decoded tokens producing zero wire events (`REQ-003-03`).
        bool constraintActive { false }; ///< `true` once thinking ends or is disabled.
        std::optional<herald::types::StreamingToolCallParser> toolParser; ///< Optional tool-call XML parser.
        std::optional<json::JsonConstraint> jsonConstraint; ///< Optional JSON Schema constraint.
        herald::types::StreamingThinkingParser thinkingParser { false }; ///< Reasoning tag parser.
        std::optional<std::chrono::steady_clock::time_point> decodeStart; ///< Start of decode clock.
    };

    /// @brief Computes sorted unique prefix cache checkpoint boundaries (`REQ-009`).
    /// @param[in] formatted Formatted prompt metadata.
    /// @param[in] promptIds Tokenised prompt.
    /// @return Sorted unique checkpoint offsets strictly shorter than `promptIds.size()`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::vector<std::size_t> buildPrefixCheckpoints(
        const herald::types::FormattedChatPrompt& formatted,
        std::span<const std::uint32_t> promptIds) const;

    /// @brief Restores the longest matching prefix snapshot or resets recurrent states (`REQ-009`).
    /// @param[in,out] ctx Generation context receiving `pos`, `mtpPos`, and `cachedPromptTokens`.
    /// @return Restored token offset, or `APIError`.
    /// @throws std::bad_alloc if temporary staging fails.
    [[nodiscard]] std::expected<std::size_t, herald::types::APIError> restoreOrResetPrefix(GenerateCtx& ctx);

    /// @brief Runs chunked prefill over `ctx.promptIds[offset..end)` with optional MTP & checkpoints (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] offset Starting token offset after prefix restore.
    /// @param[in] checkpoints Sorted checkpoint boundaries.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runPrefillLoop(
        GenerateCtx& ctx,
        std::size_t offset,
        std::span<const std::size_t> checkpoints);

    /// @brief Initialises optional `json::JsonConstraint` for `ctx` (`REQ-015-02`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] toolsActive `true` when tool calls suppress JSON response constraints.
    /// @param[in] effectiveThinking `true` when reasoning precedes constrained JSON.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if schema compilation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> initGenerateConstraint(
        GenerateCtx& ctx,
        bool toolsActive,
        bool effectiveThinking);

    /// @brief Emits one generated token through stop sequences, thinking, JSON, and tool parsers (`REQ-009`, `REQ-013-04`, `REQ-016-04`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] nextId Token ID to emit.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if string or parser buffers fail to grow.
    [[nodiscard]] std::expected<void, herald::types::APIError> emitDecodedToken(GenerateCtx& ctx, std::uint32_t nextId);

    /// @brief Runs draftless SAM/PLD or n-gram greedy speculative decoding loop (`REQ-020-01`).
    /// @param[in,out] ctx Generation context.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if proposer buffers fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftlessDecodeLoop(GenerateCtx& ctx);

    /// @brief Runs standard single-token decode loop (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if sampling buffers fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> runStandardDecodeLoop(GenerateCtx& ctx);

    /// @brief Runs native NextN/MTP speculative decoding loop (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if speculative buffers fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> runMtpDecodeLoop(GenerateCtx& ctx);

    /// @brief Alias for normalized `(tokenId, probability)` candidate distributions (`REQ-009`).
    using TokenProbList = std::vector<std::pair<std::uint32_t, double>>;

    /// @brief Alias for up to three drafted speculative token IDs (`REQ-009`).
    using DraftTokenArray = std::array<std::uint32_t, 3>;

    /// @brief Alias for up to three per-draft probability distributions (`REQ-009`).
    using DraftDistArray = std::array<TokenProbList, 3>;

    /// @brief Alias for `(acceptedCount, bonusOrCorrectionToken)` verification result (`REQ-009`).
    using VerifyResult = std::pair<std::size_t, std::uint32_t>;

    /// @brief Generates up to `draftCount` chained MTP drafts (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] pendingTokens Pending teacher-forced token IDs.
    /// @param[in] draftCount Number of drafts to produce.
    /// @param[out] drafts Drafted token array.
    /// @param[out] draftDists Per-draft probability distributions (used when stochastic).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if distribution vectors fail to grow.
    [[nodiscard]] std::expected<void, herald::types::APIError> draftMtpTokens(
        GenerateCtx& ctx,
        const std::vector<std::uint32_t>& pendingTokens,
        std::size_t draftCount,
        DraftTokenArray& drafts,
        DraftDistArray& draftDists);

    /// @brief Verifies drafted tokens and returns `{accepted, bonusToken}` (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] draftCount Number of drafted tokens.
    /// @param[in] drafts Drafted token array.
    /// @param[in] draftDists Draft distributions for stochastic rejection sampling.
    /// @return Pair of `{acceptedCount, bonusOrCorrectionToken}`, or `APIError`.
    /// @throws std::bad_alloc if residual resampling buffers fail to allocate.
    [[nodiscard]] std::expected<VerifyResult, herald::types::APIError> verifyMtpDrafts(
        GenerateCtx& ctx,
        std::size_t draftCount,
        const DraftTokenArray& drafts,
        const DraftDistArray& draftDists);

    /// @brief Flushes thinking and tool-call parsers and emits the final `TokenEvent` (`REQ-003-02`, `REQ-013-04`, `REQ-016-04`).
    /// @param[in,out] ctx Generation context.
    /// @throws std::bad_alloc if parser buffers fail to allocate.
    void flushDecodeParsers(GenerateCtx& ctx) const;

    /// @brief Loads recurrent DeltaNet tensors and state buffers for one layer (`REQ-009`).
    /// @param[in] prefix Layer tensor prefix (`blk.<l>.`).
    /// @param[in] dims Derived tensor dimensions.
    /// @param[in,out] layer Target layer record.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadRecurrentLayer(
        const std::string& prefix,
        const LayerDims& dims,
        LayerData& layer);

    /// @brief Loads full GQA attention tensors and KV caches for one layer (`REQ-009`).
    /// @param[in] prefix Layer tensor prefix (`blk.<l>.`).
    /// @param[in] dims Derived tensor dimensions.
    /// @param[in,out] layer Target layer record.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadAttentionLayer(
        const std::string& prefix,
        const LayerDims& dims,
        LayerData& layer);

    /// @brief Allocates reusable MTP scratch buffers when `m_mtp.loaded` is `true` (`REQ-009`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] std::expected<void, herald::types::APIError> allocateMtpScratch();

    /// @brief Snapshots all trunk layers into `snap` (`REQ-009`).
    /// @param[in] kvBytes Bytes per attention KV cache.
    /// @param[in,out] snap Target snapshot.
    /// @param[in,out] scratch Reusable host float staging buffer.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> snapshotTrunkLayers(
        std::size_t kvBytes,
        PrefixSnapshot& snap,
        std::vector<float>& scratch) const;

    /// @brief Executes one prefill step of length `1` (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] offset Current token offset.
    /// @param[in] isLast `true` when this token produces prompt logits.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> prefillSingleStep(
        GenerateCtx& ctx,
        std::size_t offset,
        bool isLast);

    /// @brief Executes one batched prefill chunk (`chunk > 1`) (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] offset Current token offset.
    /// @param[in] chunk Token chunk length.
    /// @param[in] isLast `true` when this chunk produces prompt logits.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> prefillBatchStep(
        GenerateCtx& ctx,
        std::size_t offset,
        std::size_t chunk,
        bool isLast);

    /// @brief Verifies one draftless speculative proposal and updates state (`REQ-020-01`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] t0 Anchor token ID.
    /// @param[in] proposal Drafted continuation tokens.
    /// @param[in,out] proposer Active n-gram proposer.
    /// @return Next correction token ID, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<std::uint32_t, herald::types::APIError> verifyDraftlessProposal(
        GenerateCtx& ctx,
        std::uint32_t t0,
        const std::vector<std::uint32_t>& proposal,
        speculative::NgramProposer& proposer);

    /// @brief Runs one MTP draft+verify+emit cycle (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] draftCount Number of drafts to generate.
    /// @param[in,out] pendingTokens Teacher-forced tokens pending MTP sync.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if speculative buffers fail to grow.
    [[nodiscard]] std::expected<void, herald::types::APIError> runMtpVerifyCycle(
        GenerateCtx& ctx,
        std::size_t draftCount,
        std::vector<std::uint32_t>& pendingTokens);

    /// @brief Dispatches decoded events through thinking/tool callbacks (`REQ-013-04`, `REQ-016-04`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] thinkingEvents Output events from `thinkingParser.feed()`.
    /// @throws std::bad_alloc if tool parser allocates.
    void dispatchThinkingEvents(
        GenerateCtx& ctx,
        const std::vector<herald::types::TokenEvent>& thinkingEvents) const;

    /// @brief Initialises sampling parameters, PRNG, tool parser, and JSON constraint (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @param[in] effectiveThinking Effective thinking mode flag.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if constraint compilation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> configureDecodeContext(
        GenerateCtx& ctx,
        bool effectiveThinking);

    /// @brief Lazily caches decoded token byte strings and stop/special flags for constrained decoding (`REQ-015-02`).
    /// @throws std::bad_alloc if cache allocation fails.
    void ensureVocabPiecesCached();

    std::shared_ptr<compute::Backend> m_backend; ///< Active compute backend (CPU or OpenCL).
    Qwen35RunnerOptions m_options; ///< Runtime limits and formatting flags.
    AdmissionQueue m_admission; ///< Bounded FIFO request admission queue (`REQ-014-02`).
    std::mutex m_execMutex; ///< Serializes access to mutable layer states and scratch buffers.
    std::optional<gguf::MappedFile> m_mappedFile { }; ///< Optional mmap backing storage.
    std::optional<gguf::FileView> m_ggufView { }; ///< Parsed GGUF v3 view.
    std::optional<tokenizer::BpeTokenizer> m_tokenizer { }; ///< Loaded BPE tokenizer.
    Qwen35Config m_config { }; ///< Model hyperparameters.
    std::vector<compute::BufferId> m_ownedBuffers { }; ///< All backend buffers released in destructor.

    WeightTensor m_tokenEmbd; ///< On-device `token_embd.weight` (aliases `m_lmHead` when tied).
    WeightTensor m_lmHead; ///< Explicit `output.weight` or tied `token_embd.weight`.
    WeightTensor m_outputNorm; ///< Final RMSNorm `[hiddenDim]`.
    std::vector<LayerData> m_layers; ///< Trunk decoder layers (`0..numLayers-1`).
    MtpLayerData m_mtp { }; ///< Optional Qwen3.5 NextN/MTP draft layer (`blk.<numLayers>`).
    std::size_t m_mtpDraftCount { 1 }; ///< Active clamped draft count in `[1, maxMtpDrafts]`.
    MtpStats m_lastMtpStats { }; ///< Draft acceptance counters from the last request.

    // Reusable scratch buffers shared across layers during forwardToken().
    compute::BufferId m_bufX { compute::invalidBufferId }; ///< Residual stream `[hiddenDim]`.
    compute::BufferId m_bufNorm { compute::invalidBufferId }; ///< Normalized hidden state `[hiddenDim]`.
    compute::BufferId m_bufProj { compute::invalidBufferId }; ///< Layer output projection `[hiddenDim]`.
    compute::BufferId m_bufFfnGate { compute::invalidBufferId }; ///< FFN gate `[ffnDim]`.
    compute::BufferId m_bufFfnUp { compute::invalidBufferId }; ///< FFN up `[ffnDim]`.
    compute::BufferId m_bufQkv { compute::invalidBufferId }; ///< DeltaNet QKV projection `[convDim]`.
    compute::BufferId m_bufConvOut { compute::invalidBufferId }; ///< DeltaNet conv1d+SiLU output `[convDim]`.
    compute::BufferId m_bufZGate { compute::invalidBufferId }; ///< DeltaNet output gate `[innerSize]`.
    compute::BufferId m_bufAlpha { compute::invalidBufferId }; ///< DeltaNet alpha `[timeStepRank]`.
    compute::BufferId m_bufBeta { compute::invalidBufferId }; ///< DeltaNet beta `[timeStepRank]`.
    compute::BufferId m_bufDecay { compute::invalidBufferId }; ///< DeltaNet decay `[timeStepRank]`.
    compute::BufferId m_bufGdnQ { compute::invalidBufferId }; ///< Tiled DeltaNet Q `[innerSize]`.
    compute::BufferId m_bufGdnK { compute::invalidBufferId }; ///< Tiled DeltaNet K `[innerSize]`.
    compute::BufferId m_bufGdnV { compute::invalidBufferId }; ///< DeltaNet V `[innerSize]`.
    compute::BufferId m_bufGdnOut { compute::invalidBufferId }; ///< DeltaNet output `[innerSize]`.
    compute::BufferId m_bufQFull { compute::invalidBufferId }; ///< Full-attn double-width Q+gate `[numQHeads * headDim * 2]`.
    compute::BufferId m_bufQ { compute::invalidBufferId }; ///< Full-attn Q `[numQHeads * headDim]`.
    compute::BufferId m_bufQGate { compute::invalidBufferId }; ///< Full-attn output gate `[numQHeads * headDim]`.
    compute::BufferId m_bufK { compute::invalidBufferId }; ///< Full-attn K `[numKVHeads * headDim]`.
    compute::BufferId m_bufV { compute::invalidBufferId }; ///< Full-attn V `[numKVHeads * headDim]`.
    compute::BufferId m_bufAttnOut { compute::invalidBufferId }; ///< Full-attn output `[numQHeads * headDim]`.
    compute::BufferId m_bufLogits { compute::invalidBufferId }; ///< LM head output logits `[vocabSize]`.

    // On-device logit reduction scratch buffers (avoids 1 MB/tok PCIe download).
    compute::BufferId m_bufArgmaxVal { compute::invalidBufferId }; ///< Max logit scalar `[1]`.
    compute::BufferId m_bufArgmaxIdx { compute::invalidBufferId }; ///< Argmax token ID scalar `[1]`.
    compute::BufferId m_bufTopVals { compute::invalidBufferId }; ///< Filtered candidate logits `[512]`.
    compute::BufferId m_bufTopIds { compute::invalidBufferId }; ///< Filtered candidate IDs `[512]`.
    compute::BufferId m_bufTopCount { compute::invalidBufferId }; ///< Filtered match count `[1]`.
    compute::BufferId m_bufSeenTokens { compute::invalidBufferId }; ///< Unique generated token IDs for on-device penalties (`REQ-009`).
    std::size_t m_seenTokensCap { 0 }; ///< Capacity of `m_bufSeenTokens` in `std::uint32_t` entries.

    // Reusable batched prefill scratch buffers (`maxPrefillBatch = 128`).
    static constexpr std::size_t maxPrefillBatch { 128 }; ///< Maximum prompt chunk size for GEMM prefill.
    static constexpr std::size_t maxMtpDrafts { 3 }; ///< Maximum speculative draft tokens per verify step.
    compute::BufferId m_bufTokenIds { compute::invalidBufferId }; ///< Uploaded batch token IDs `[128]`.
    compute::BufferId m_bufBX { compute::invalidBufferId }; ///< Batched residual stream `[B * hiddenDim]`.
    compute::BufferId m_bufBNorm { compute::invalidBufferId }; ///< Batched normalized hidden `[B * hiddenDim]`.
    compute::BufferId m_bufBProj { compute::invalidBufferId }; ///< Batched output projection `[B * hiddenDim]`.
    compute::BufferId m_bufBFfnGate { compute::invalidBufferId }; ///< Batched FFN gate `[B * ffnDim]`.
    compute::BufferId m_bufBFfnUp { compute::invalidBufferId }; ///< Batched FFN up `[B * ffnDim]`.
    compute::BufferId m_bufBQkv { compute::invalidBufferId }; ///< Batched DeltaNet QKV `[B * convDim]`.
    compute::BufferId m_bufBConvOut { compute::invalidBufferId }; ///< Batched DeltaNet conv1d output `[B * convDim]`.
    compute::BufferId m_bufBZGate { compute::invalidBufferId }; ///< Batched DeltaNet output gate `[B * innerSize]`.
    compute::BufferId m_bufBAlpha { compute::invalidBufferId }; ///< Batched DeltaNet alpha `[B * timeStepRank]`.
    compute::BufferId m_bufBBeta { compute::invalidBufferId }; ///< Batched DeltaNet beta `[B * timeStepRank]`.
    compute::BufferId m_bufBDecay { compute::invalidBufferId }; ///< Batched DeltaNet decay `[B * timeStepRank]`.
    compute::BufferId m_bufBGdnQ { compute::invalidBufferId }; ///< Batched tiled DeltaNet Q `[B * innerSize]`.
    compute::BufferId m_bufBGdnK { compute::invalidBufferId }; ///< Batched tiled DeltaNet K `[B * innerSize]`.
    compute::BufferId m_bufBGdnV { compute::invalidBufferId }; ///< Batched DeltaNet V `[B * innerSize]`.
    compute::BufferId m_bufBGdnOut { compute::invalidBufferId }; ///< Batched DeltaNet output `[B * innerSize]`.
    compute::BufferId m_bufBQFull { compute::invalidBufferId }; ///< Batched full-attn Q+gate `[B * numQHeads * headDim * 2]`.
    compute::BufferId m_bufBQ { compute::invalidBufferId }; ///< Batched full-attn Q `[B * numQHeads * headDim]`.
    compute::BufferId m_bufBQGate { compute::invalidBufferId }; ///< Batched full-attn gate `[B * numQHeads * headDim]`.
    compute::BufferId m_bufBK { compute::invalidBufferId }; ///< Batched full-attn K `[B * numKVHeads * headDim]`.
    compute::BufferId m_bufBV { compute::invalidBufferId }; ///< Batched full-attn V `[B * numKVHeads * headDim]`.
    compute::BufferId m_bufBAttnOut { compute::invalidBufferId }; ///< Batched full-attn output `[B * numQHeads * headDim]`.

    /// @brief Host-packed tensor payload stored inside a `PrefixSnapshot` (`REQ-009`, `GGUF-003`).
    struct PackedTensor {
        std::size_t elementCount { 0 }; ///< Logical float count before tail zero-padding.
        std::vector<std::byte> bytes; ///< Packed bytes encoded with `m_options.prefixCachePrecision`.
    };

    /// @brief Complete host snapshot of trunk recurrent, KV, and optional MTP state after a prompt prefix (`REQ-009`).
    struct PrefixSnapshot {
        std::vector<std::uint32_t> tokens; ///< Exact prompt token prefix corresponding to this snapshot.
        std::uint64_t lastUsedTick { 0 }; ///< Monotonic LRU access tick.
        std::vector<PackedTensor> convStates; ///< Packed `convState` per recurrent layer.
        std::vector<PackedTensor> ssmStates; ///< Packed `ssmState` per recurrent layer.
        std::vector<PackedTensor> kCaches; ///< Packed `kCache[0..S)` per full-attention layer.
        std::vector<PackedTensor> vCaches; ///< Packed `vCache[0..S)` per full-attention layer.
        PackedTensor mtpKCache; ///< Packed `m_mtp.kCache[0..S-1)` when MTP is loaded.
        PackedTensor mtpVCache; ///< Packed `m_mtp.vCache[0..S-1)` when MTP is loaded.
        PackedTensor mtpLastHidden; ///< Packed `m_bufMtpLastHidden` (`h_{S-1}`) when MTP is loaded.
        std::size_t totalBytes { 0 }; ///< Sum of packed tensor byte sizes.
    };

    /// @brief Downloads, packs, and LRU-caches the current model state after `prefixTokens` (`REQ-009`).
    /// @param[in] prefixTokens Exact prompt token prefix already processed into device state.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if snapshot buffers fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> capturePrefixSnapshot(std::span<const std::uint32_t> prefixTokens);

    /// @brief Unpacks and uploads a cached `PrefixSnapshot` into device recurrent/KV/MTP buffers (`REQ-009`).
    /// @param[in] snap Cached snapshot to restore.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if temporary unpack staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> restorePrefixSnapshot(const PrefixSnapshot& snap) const;

    /// @brief Dispatches the selected decode loop strategy (`REQ-009`).
    /// @param[in,out] ctx Generation context.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runActiveDecodeMode(GenerateCtx& ctx);

    std::vector<PrefixSnapshot> m_prefixCache; ///< Bounded LRU cache of host-packed prefix snapshots.
    std::uint64_t m_prefixCacheTick { 0 }; ///< Monotonic LRU counter.
    PrefixCacheStats m_prefixCacheStats { }; ///< Cumulative cache hit/miss and footprint stats.

    std::atomic<std::uint64_t> m_prefixCacheHitsAtomic { 0 }; ///< Lock-free prefix hit counter (`REQ-018-04`).
    std::atomic<std::uint64_t> m_prefixCacheMissesAtomic { 0 }; ///< Lock-free prefix miss counter (`REQ-018-04`).
    std::atomic<std::uint64_t> m_prefixCacheTokensReusedAtomic { 0 }; ///< Lock-free reused token counter (`REQ-018-04`).
    std::atomic<std::size_t> m_prefixCacheEntriesAtomic { 0 }; ///< Lock-free cache entry gauge (`REQ-018-04`).
    std::atomic<std::size_t> m_prefixCacheBytesAtomic { 0 }; ///< Lock-free cache byte gauge (`REQ-018-04`).
    std::atomic<std::uint64_t> m_mtpDraftsProposedTotal { 0 }; ///< Lock-free cumulative MTP proposed drafts (`REQ-018-04`).
    std::atomic<std::uint64_t> m_mtpDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative MTP accepted drafts (`REQ-018-04`).
    speculative::ProposerStats m_lastSpecStats { }; ///< Draftless speculative counters from the last request (`REQ-020-01`).
    std::atomic<std::uint64_t> m_specDraftsProposedTotal { 0 }; ///< Lock-free cumulative draftless proposed drafts (`REQ-018-04`, `REQ-020-01`).
    std::atomic<std::uint64_t> m_specDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative draftless accepted drafts (`REQ-018-04`, `REQ-020-01`).
    std::atomic<std::uint64_t> m_specDraftsExaminedTotal { 0 }; ///< Lock-free cumulative draftless examined drafts (`REQ-018-04`, `REQ-020-01`).
    std::atomic<std::uint64_t> m_nextToolCallBatchId { 0 }; ///< Monotonic counter ensuring unique multi-turn tool call IDs (`REQ-013-04`).
    std::atomic<bool> m_shutdownRequested { false }; ///< Cooperative cancellation flag raised on server shutdown (`REQ-014-03`).

    std::vector<std::string> m_vocabPieces; ///< Lazily decoded raw byte strings per token ID (`REQ-015-02`).
    std::vector<std::uint8_t> m_vocabFlags; ///< Per-token flags: bit 0 = stop token, bit 1 = special/control (`REQ-015-02`).
    std::optional<std::uint32_t> m_thinkCloseTokenId { }; ///< Cached token ID for `</think>` (`REQ-015-02`).

    // Optional MTP speculative decoding scratch buffers (`m_mtp.loaded == true`).
    compute::BufferId m_bufMtpLastHidden { compute::invalidBufferId }; ///< Saved last trunk hidden state across prefill chunks `[hiddenDim]`.
    compute::BufferId m_bufMtpHidden { compute::invalidBufferId }; ///< Running MTP hidden state for chained drafts `[hiddenDim]`.
    compute::BufferId m_bufMtpEmb { compute::invalidBufferId }; ///< Single-token MTP embedding scratch `[hiddenDim]`.
    compute::BufferId m_bufMtpConcat { compute::invalidBufferId }; ///< Single-token `[enorm(e), hnorm(h)]` `[2 * hiddenDim]`.
    compute::BufferId m_bufMtpBEmb { compute::invalidBufferId }; ///< Batched MTP embedding scratch `[B * hiddenDim]`.
    compute::BufferId m_bufMtpBConcat { compute::invalidBufferId }; ///< Batched `[enorm(e), hnorm(h)]` `[B * 2 * hiddenDim]`.
    compute::BufferId m_bufMtpBH { compute::invalidBufferId }; ///< Pending teacher-forced trunk hidden states `[(maxMtpDrafts + 2) * hiddenDim]`.
    compute::BufferId m_bufVerifyLogits { compute::invalidBufferId }; ///< Verification logits `[(maxMtpDrafts + 1) * vocabSize]`.
};

} // namespace herald::runner
