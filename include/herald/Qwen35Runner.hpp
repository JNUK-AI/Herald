#pragma once

#include "compute/Backend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/ModelRunner.hpp"
#include "speculative/NgramProposer.hpp"
#include "tokenizer/BpeTokenizer.hpp"
#include "json/Constraint.hpp"

#include <atomic>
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

namespace Herald {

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

/// @brief Runtime options configuring `Qwen35ModelRunner` (`REQ-005`, `REQ-006`, `REQ-008`, `REQ-009`).
struct Qwen35RunnerOptions {
    std::size_t maxConcurrent { 1 }; ///< Maximum simultaneous requests (`429` bound).
    std::size_t maxQueued { 8 }; ///< Maximum queued waiters before immediate `429` (`REQ-014`).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum FIFO queue wait time in milliseconds (`REQ-014`).
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache sequence length allocated per full-attn layer.
    bool enableThinking { false }; ///< Leaves `<think>\n` open when `true`; closes empty block when `false`.
    bool enableMtp { true }; ///< Enables Multi-Token Prediction speculative decoding when weights exist (`REQ-009`).
    std::size_t mtpDraftTokens { 2 }; ///< Speculative tokens drafted per verification step (`[1, 3]`).
    Speculative::NgramConfig specConfig { }; ///< Optional draftless SAM/PLD or n-gram speculative decoding (`REQ-020`).
    std::size_t prefixCacheSlots { 4 }; ///< Maximum cached prefix snapshots (`0` disables prefix caching).
    PrefixCachePrecision prefixCachePrecision { PrefixCachePrecision::F16 }; ///< Quantization format for cached prefix snapshots.
    Compute::KvCacheType kvCacheType { Compute::KvCacheType::F16 }; ///< Active on-device KV cache storage format (`F16`, `Q8_0`, `Q4_0`, `F32`).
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

/// @brief Diagnostics summarizing MTP speculative draft acceptance for the most recent request (`REQ-009`).
struct MtpStats {
    std::uint64_t draftsProposed { 0 }; ///< Total speculative draft tokens proposed.
    std::uint64_t draftsAccepted { 0 }; ///< Total speculative draft tokens accepted by the trunk verifier.
};

/// @brief Production Qwen3.5 hybrid Gated DeltaNet + full GQA `ModelRunner` over `Compute::Backend` (`REQ-005`..`REQ-009`).
/// @details Loads GGUF v3 weights (`F32`, `Q4_K`, `Q5_K`, `Q6_K`), embeds the standalone `lib/tokenizer`
///          BPE encoder/decoder, executes every trunk layer on the supplied `Compute::Backend`
///          (CPU reference or live OpenCL `gfx1200`), and releases all backend buffers deterministically.
class Qwen35ModelRunner final : public ModelRunner {
public:
    /// @brief Loads a Qwen3.5 GGUF v3 model file from disk (`REQ-009`).
    /// @param[in] path Path to the GGUF v3 model artifact.
    /// @param[in] backend Shared compute backend executing tensor operations.
    /// @param[in] options Optional runtime limits and prompt formatting flags.
    /// @return Owned `Qwen35ModelRunner`, or pre-commit `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen35ModelRunner>, APIError> loadFromFile(
        std::string_view path,
        std::shared_ptr<Compute::Backend> backend,
        Qwen35RunnerOptions options = { });

    /// @brief Loads a Qwen3.5 GGUF v3 model from an in-memory buffer (used by synthetic tests).
    /// @details Caller must keep `buffer` alive for the lifetime of the returned runner because
    ///          `token_embd.weight` rows are dequantized directly from the mapped view.
    /// @param[in] buffer Read-only GGUF v3 byte span.
    /// @param[in] backend Shared compute backend executing tensor operations.
    /// @param[in] options Optional runtime limits and prompt formatting flags.
    /// @return Owned `Qwen35ModelRunner`, or pre-commit `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen35ModelRunner>, APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<Compute::Backend> backend,
        Qwen35RunnerOptions options = { });

    /// @brief Frees every allocated `Compute::BufferId` before releasing the backend reference.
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
    /// @return Const reference to `Compute::BackendInfo`.
    /// @throws None (noexcept).
    [[nodiscard]] const Compute::BackendInfo& backendInfo() const noexcept { return m_backend->info(); }

    /// @brief Reports whether the MTP speculative draft head is loaded and active (`REQ-009`).
    /// @return `true` if `blk.<numLayers>` MTP tensors were loaded and enabled.
    /// @throws None (noexcept).
    [[nodiscard]] bool mtpActive() const noexcept { return m_mtp.loaded; }

    /// @brief Returns draft acceptance counters from the most recent `generate`/`generateStreaming` call.
    /// @return `MtpStats` record.
    /// @throws None (noexcept).
    [[nodiscard]] MtpStats lastMtpStats() const noexcept { return m_lastMtpStats; }

    /// @brief Returns draftless speculative counters from the most recent `generate`/`generateStreaming` call (`REQ-020`).
    /// @return `Speculative::ProposerStats` record.
    /// @throws None (noexcept).
    [[nodiscard]] Speculative::ProposerStats lastSpecStats() const noexcept { return m_lastSpecStats; }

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

    /// @brief Returns current admission queue statistics (`REQ-014`).
    /// @return `AdmissionStats` snapshot.
    /// @throws None (noexcept).
    [[nodiscard]] AdmissionStats admissionStats() const noexcept;

    /// @copydoc ModelRunner::telemetrySnapshot
    [[nodiscard]] RunnerTelemetry telemetrySnapshot() const noexcept override;

    /// @copydoc ModelRunner::generate
    [[nodiscard]] std::expected<GenerationOutput, APIError> generate(
        const ChatCompletionRequest& request) override;

    /// @copydoc ModelRunner::generateStreaming
    [[nodiscard]] std::expected<TokenUsage, APIError> generateStreaming(
        const ChatCompletionRequest& request,
        const TokenCallback& onToken) override;

private:
    /// @brief Uploaded weight tensor descriptor bound to a backend buffer handle.
    struct WeightTensor {
        Compute::BufferId id { Compute::invalidBufferId }; ///< Allocated backend buffer handle.
        Gguf::TensorType type { Gguf::TensorType::F32 }; ///< Storage format (`F32`, `Q4_K`, `Q5_K`, `Q6_K`).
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
        Compute::BufferId convState { Compute::invalidBufferId }; ///< Mutable on-device conv1d rolling window `[convDim * (convKernel - 1)]`.
        Compute::BufferId ssmState { Compute::invalidBufferId }; ///< Mutable on-device recurrent state `[timeStepRank * stateSize * stateSize]`.
        std::array<Compute::BufferId, 3> convStateSnaps { Compute::invalidBufferId, Compute::invalidBufferId, Compute::invalidBufferId }; ///< MTP rollback snapshots for `convState`.
        std::array<Compute::BufferId, 3> ssmStateSnaps { Compute::invalidBufferId, Compute::invalidBufferId, Compute::invalidBufferId }; ///< MTP rollback snapshots for `ssmState`.

        // Full GQA gated attention tensors (populated when `isRecurrent == false`).
        WeightTensor attnQ; ///< Double-width interleaved Q+gate projection `[numQHeads * headDim * 2, hiddenDim]`.
        WeightTensor attnK; ///< Key projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnV; ///< Value projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnQNorm; ///< Per-head query RMSNorm `[headDim]`.
        WeightTensor attnKNorm; ///< Per-head key RMSNorm `[headDim]`.
        WeightTensor attnOutput; ///< Attention output projection `[hiddenDim, numQHeads * headDim]`.
        Compute::BufferId kCache { Compute::invalidBufferId }; ///< KV cache keys `[maxContextTokens, numKVHeads, headDim]`.
        Compute::BufferId vCache { Compute::invalidBufferId }; ///< KV cache values `[maxContextTokens, numKVHeads, headDim]`.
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
        Compute::BufferId kCache { Compute::invalidBufferId }; ///< MTP KV cache keys `[maxContextTokens, numKVHeads, headDim]`.
        Compute::BufferId vCache { Compute::invalidBufferId }; ///< MTP KV cache values `[maxContextTokens, numKVHeads, headDim]`.
    };

    /// @brief Private constructor initialized by factory methods.
    /// @param[in] backend Compute backend instance.
    /// @param[in] options Runner options.
    /// @throws None (noexcept).
    Qwen35ModelRunner(std::shared_ptr<Compute::Backend> backend, Qwen35RunnerOptions options);

    /// @brief Allocates a backend buffer and tracks it for deterministic cleanup.
    /// @param[in] byteSize Positive allocation byte size.
    /// @return Allocated `Compute::BufferId` or `APIError`.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] std::expected<Compute::BufferId, APIError> allocTracked(std::size_t byteSize);

    /// @brief Uploads a required tensor from `m_ggufView` into the compute backend.
    /// @param[in] name Exact GGUF tensor name.
    /// @param[in] expectedRows Expected matrix row count (or vector length for 1D tensors).
    /// @param[in] expectedCols Expected matrix column count (`1` for 1D tensors).
    /// @return Populated `WeightTensor` or `APIError`.
    /// @throws std::bad_alloc if tracking vector fails to grow.
    [[nodiscard]] std::expected<WeightTensor, APIError> uploadWeight(
        std::string_view name,
        std::size_t expectedRows,
        std::size_t expectedCols);

    /// @brief Looks up and dequantizes one token embedding row on-device (`REQ-009`).
    /// @param[in] dst Output float buffer (`m_tokenEmbd.cols` floats).
    /// @param[in] tokenId Vocabulary token index (`< m_tokenEmbd.rows`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> embeddingLookup(
        Compute::BufferId dst,
        std::uint32_t tokenId) noexcept;

    /// @brief Looks up and dequantizes `batch` token embedding rows on-device (`REQ-009`).
    /// @param[in] dst Output float buffer (`batch * m_tokenEmbd.cols` floats).
    /// @param[in] tokenIds Device buffer holding `batch` `std::uint32_t` token indices.
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> embeddingLookupBatch(
        Compute::BufferId dst,
        Compute::BufferId tokenIds,
        std::size_t batch) noexcept;

    /// @brief Dispatches matrix-vector multiply over `F32`, `Q4_K`, `Q5_K`, or `Q6_K` weights.
    /// @param[in] dst Output float buffer (`w.rows` floats).
    /// @param[in] w Weight tensor descriptor.
    /// @param[in] vec Input float buffer (`w.cols` floats).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> matVec(
        Compute::BufferId dst,
        const WeightTensor& w,
        Compute::BufferId vec) noexcept;

    /// @brief Dispatches batched matrix multiply over `F32`, `Q4_K`, `Q5_K`, or `Q6_K` weights.
    /// @param[in] dst Output float buffer (`batch * w.rows` floats).
    /// @param[in] w Weight tensor descriptor.
    /// @param[in] mat Input float buffer (`batch * w.cols` floats).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> matMat(
        Compute::BufferId dst,
        const WeightTensor& w,
        Compute::BufferId mat,
        std::size_t batch) noexcept;

    /// @brief Parses configuration, validates/uploads weights, and allocates scratch/state buffers.
    /// @param[in] buffer Backing GGUF v3 bytes.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal allocations fail.
    [[nodiscard]] std::expected<void, APIError> initialize(std::span<const std::byte> buffer);

    /// @brief Clears recurrent conv/SSM states before starting a new request.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> resetStates();

    /// @brief Executes one forward step for `tokenId` at sequence position `pos`.
    /// @details When `computeLogits == true`, logits remain on-device in `m_bufLogits` for
    ///          `sampleNextTokenOnDevice()` (eliminating the `~1.7 ms` PCIe download).
    /// @param[in] tokenId Input vocabulary token ID.
    /// @param[in] pos Sequence position index (`< maxContextTokens`).
    /// @param[in] computeLogits When `false`, skips final RMSNorm and LM head (prefill speedup).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> forwardToken(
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
    [[nodiscard]] std::expected<void, APIError> forwardBatch(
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
    [[nodiscard]] std::expected<void, APIError> forwardMtpToken(
        std::uint32_t tokenId,
        Compute::BufferId hPrevBuf,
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
    [[nodiscard]] std::expected<void, APIError> forwardMtpBatch(
        std::span<const std::uint32_t> tokenIds,
        Compute::BufferId hPrevBatchBuf,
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
    [[nodiscard]] std::expected<void, APIError> forwardBatchVerify(
        std::span<const std::uint32_t> tokenIds,
        std::size_t posStart);

    /// @brief Restores all recurrent layers' conv1d and DeltaNet states from snapshot `snapSlot` (`REQ-009`).
    /// @param[in] snapSlot Snapshot index in `[0, m_mtpDraftCount)`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> restoreRecurrentSnapshot(std::size_t snapSlot) noexcept;

    /// @brief Per-request sampling hyperparameters derived from `ChatCompletionRequest` (`REQ-004`, `REQ-009`).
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

    /// @brief Extracts top penalized candidates from on-device `m_bufLogits`, optionally filtered by `constraint` (`REQ-009`, `REQ-015`).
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
    [[nodiscard]] std::expected<void, APIError> extractPenalizedCandidates(
        const SamplingParams& params,
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen,
        std::vector<SampleCandidate>& outCandidates,
        const Json::JsonConstraint* constraint = nullptr);

    /// @brief Builds a normalized `top_p` / `top_k` / `presence_penalty` distribution from `m_bufLogits` (`REQ-009`, `REQ-015`).
    /// @param[in] params Active sampling hyperparameters.
    /// @param[in] seenTokens Distinct tokens already emitted in the current completion.
    /// @param[in] extraSeen Additional speculative draft tokens preceding the current position.
    /// @param[out] distOut Normalized `(tokenId, probability)` pairs summing to `1.0`.
    /// @param[in] constraint Optional active JSON constraint automaton (`nullptr` for unconstrained decoding).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if allocating distribution storage fails.
    [[nodiscard]] std::expected<void, APIError> buildSamplingDistribution(
        const SamplingParams& params,
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen,
        std::vector<std::pair<std::uint32_t, double>>& distOut,
        const Json::JsonConstraint* constraint = nullptr);

    /// @brief Samples the next token directly from on-device `m_bufLogits` (`REQ-009`, `REQ-015`).
    /// @details Applies `presence_penalty`, `top_k`, `temperature`, `top_p`, and optional
    ///          `Json::JsonConstraint` masking consistently across greedy and sampled decoding.
    /// @param[in] params Active sampling hyperparameters.
    /// @param[in] seenTokens Distinct tokens already emitted in the current completion.
    /// @param[in] extraSeen Additional speculative draft tokens preceding the current position.
    /// @param[in,out] rng PRNG used when `params.temperature > 0.0`.
    /// @param[in] constraint Optional active JSON constraint automaton (`nullptr` for unconstrained decoding).
    /// @return Selected token ID, or `APIError`.
    /// @throws std::bad_alloc if fallback host download fails.
    [[nodiscard]] std::expected<std::uint32_t, APIError> sampleNextTokenOnDevice(
        const SamplingParams& params,
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen,
        std::mt19937_64& rng,
        const Json::JsonConstraint* constraint = nullptr);

    /// @brief Lazily caches decoded token byte strings and stop/special flags for constrained decoding (`REQ-015`).
    /// @throws std::bad_alloc if cache allocation fails.
    void ensureVocabPiecesCached();

    std::shared_ptr<Compute::Backend> m_backend; ///< Active compute backend (CPU or OpenCL).
    Qwen35RunnerOptions m_options; ///< Runtime limits and formatting flags.
    AdmissionQueue m_admission; ///< Bounded FIFO request admission queue (`REQ-014`).
    std::mutex m_execMutex; ///< Serializes access to mutable layer states and scratch buffers.
    std::optional<Gguf::MappedFile> m_mappedFile { }; ///< Optional mmap backing storage.
    std::optional<Gguf::FileView> m_ggufView { }; ///< Parsed GGUF v3 view.
    std::optional<Tokenizer::BpeTokenizer> m_tokenizer { }; ///< Loaded BPE tokenizer.
    Qwen35Config m_config { }; ///< Model hyperparameters.
    std::vector<Compute::BufferId> m_ownedBuffers { }; ///< All backend buffers released in destructor.

    WeightTensor m_tokenEmbd; ///< On-device `token_embd.weight` (aliases `m_lmHead` when tied).
    WeightTensor m_lmHead; ///< Explicit `output.weight` or tied `token_embd.weight`.
    WeightTensor m_outputNorm; ///< Final RMSNorm `[hiddenDim]`.
    std::vector<LayerData> m_layers; ///< Trunk decoder layers (`0..numLayers-1`).
    MtpLayerData m_mtp { }; ///< Optional Qwen3.5 NextN/MTP draft layer (`blk.<numLayers>`).
    std::size_t m_mtpDraftCount { 1 }; ///< Active clamped draft count in `[1, maxMtpDrafts]`.
    MtpStats m_lastMtpStats { }; ///< Draft acceptance counters from the last request.

    // Reusable scratch buffers shared across layers during forwardToken().
    Compute::BufferId m_bufX { Compute::invalidBufferId }; ///< Residual stream `[hiddenDim]`.
    Compute::BufferId m_bufNorm { Compute::invalidBufferId }; ///< Normalized hidden state `[hiddenDim]`.
    Compute::BufferId m_bufProj { Compute::invalidBufferId }; ///< Layer output projection `[hiddenDim]`.
    Compute::BufferId m_bufFfnGate { Compute::invalidBufferId }; ///< FFN gate `[ffnDim]`.
    Compute::BufferId m_bufFfnUp { Compute::invalidBufferId }; ///< FFN up `[ffnDim]`.
    Compute::BufferId m_bufQkv { Compute::invalidBufferId }; ///< DeltaNet QKV projection `[convDim]`.
    Compute::BufferId m_bufConvOut { Compute::invalidBufferId }; ///< DeltaNet conv1d+SiLU output `[convDim]`.
    Compute::BufferId m_bufZGate { Compute::invalidBufferId }; ///< DeltaNet output gate `[innerSize]`.
    Compute::BufferId m_bufAlpha { Compute::invalidBufferId }; ///< DeltaNet alpha `[timeStepRank]`.
    Compute::BufferId m_bufBeta { Compute::invalidBufferId }; ///< DeltaNet beta `[timeStepRank]`.
    Compute::BufferId m_bufDecay { Compute::invalidBufferId }; ///< DeltaNet decay `[timeStepRank]`.
    Compute::BufferId m_bufGdnQ { Compute::invalidBufferId }; ///< Tiled DeltaNet Q `[innerSize]`.
    Compute::BufferId m_bufGdnK { Compute::invalidBufferId }; ///< Tiled DeltaNet K `[innerSize]`.
    Compute::BufferId m_bufGdnV { Compute::invalidBufferId }; ///< DeltaNet V `[innerSize]`.
    Compute::BufferId m_bufGdnOut { Compute::invalidBufferId }; ///< DeltaNet output `[innerSize]`.
    Compute::BufferId m_bufQFull { Compute::invalidBufferId }; ///< Full-attn double-width Q+gate `[numQHeads * headDim * 2]`.
    Compute::BufferId m_bufQ { Compute::invalidBufferId }; ///< Full-attn Q `[numQHeads * headDim]`.
    Compute::BufferId m_bufQGate { Compute::invalidBufferId }; ///< Full-attn output gate `[numQHeads * headDim]`.
    Compute::BufferId m_bufK { Compute::invalidBufferId }; ///< Full-attn K `[numKVHeads * headDim]`.
    Compute::BufferId m_bufV { Compute::invalidBufferId }; ///< Full-attn V `[numKVHeads * headDim]`.
    Compute::BufferId m_bufAttnOut { Compute::invalidBufferId }; ///< Full-attn output `[numQHeads * headDim]`.
    Compute::BufferId m_bufLogits { Compute::invalidBufferId }; ///< LM head output logits `[vocabSize]`.

    // On-device logit reduction scratch buffers (avoids 1 MB/tok PCIe download).
    Compute::BufferId m_bufArgmaxVal { Compute::invalidBufferId }; ///< Max logit scalar `[1]`.
    Compute::BufferId m_bufArgmaxIdx { Compute::invalidBufferId }; ///< Argmax token ID scalar `[1]`.
    Compute::BufferId m_bufTopVals { Compute::invalidBufferId }; ///< Filtered candidate logits `[512]`.
    Compute::BufferId m_bufTopIds { Compute::invalidBufferId }; ///< Filtered candidate IDs `[512]`.
    Compute::BufferId m_bufTopCount { Compute::invalidBufferId }; ///< Filtered match count `[1]`.
    Compute::BufferId m_bufSeenTokens { Compute::invalidBufferId }; ///< Unique generated token IDs for on-device penalties (`REQ-009`).
    std::size_t m_seenTokensCap { 0 }; ///< Capacity of `m_bufSeenTokens` in `std::uint32_t` entries.

    // Reusable batched prefill scratch buffers (`maxPrefillBatch = 128`).
    static constexpr std::size_t maxPrefillBatch { 128 }; ///< Maximum prompt chunk size for GEMM prefill.
    static constexpr std::size_t maxMtpDrafts { 3 }; ///< Maximum speculative draft tokens per verify step.
    Compute::BufferId m_bufTokenIds { Compute::invalidBufferId }; ///< Uploaded batch token IDs `[128]`.
    Compute::BufferId m_bufBX { Compute::invalidBufferId }; ///< Batched residual stream `[B * hiddenDim]`.
    Compute::BufferId m_bufBNorm { Compute::invalidBufferId }; ///< Batched normalized hidden `[B * hiddenDim]`.
    Compute::BufferId m_bufBProj { Compute::invalidBufferId }; ///< Batched output projection `[B * hiddenDim]`.
    Compute::BufferId m_bufBFfnGate { Compute::invalidBufferId }; ///< Batched FFN gate `[B * ffnDim]`.
    Compute::BufferId m_bufBFfnUp { Compute::invalidBufferId }; ///< Batched FFN up `[B * ffnDim]`.
    Compute::BufferId m_bufBQkv { Compute::invalidBufferId }; ///< Batched DeltaNet QKV `[B * convDim]`.
    Compute::BufferId m_bufBConvOut { Compute::invalidBufferId }; ///< Batched DeltaNet conv1d output `[B * convDim]`.
    Compute::BufferId m_bufBZGate { Compute::invalidBufferId }; ///< Batched DeltaNet output gate `[B * innerSize]`.
    Compute::BufferId m_bufBAlpha { Compute::invalidBufferId }; ///< Batched DeltaNet alpha `[B * timeStepRank]`.
    Compute::BufferId m_bufBBeta { Compute::invalidBufferId }; ///< Batched DeltaNet beta `[B * timeStepRank]`.
    Compute::BufferId m_bufBDecay { Compute::invalidBufferId }; ///< Batched DeltaNet decay `[B * timeStepRank]`.
    Compute::BufferId m_bufBGdnQ { Compute::invalidBufferId }; ///< Batched tiled DeltaNet Q `[B * innerSize]`.
    Compute::BufferId m_bufBGdnK { Compute::invalidBufferId }; ///< Batched tiled DeltaNet K `[B * innerSize]`.
    Compute::BufferId m_bufBGdnV { Compute::invalidBufferId }; ///< Batched DeltaNet V `[B * innerSize]`.
    Compute::BufferId m_bufBGdnOut { Compute::invalidBufferId }; ///< Batched DeltaNet output `[B * innerSize]`.
    Compute::BufferId m_bufBQFull { Compute::invalidBufferId }; ///< Batched full-attn Q+gate `[B * numQHeads * headDim * 2]`.
    Compute::BufferId m_bufBQ { Compute::invalidBufferId }; ///< Batched full-attn Q `[B * numQHeads * headDim]`.
    Compute::BufferId m_bufBQGate { Compute::invalidBufferId }; ///< Batched full-attn gate `[B * numQHeads * headDim]`.
    Compute::BufferId m_bufBK { Compute::invalidBufferId }; ///< Batched full-attn K `[B * numKVHeads * headDim]`.
    Compute::BufferId m_bufBV { Compute::invalidBufferId }; ///< Batched full-attn V `[B * numKVHeads * headDim]`.
    Compute::BufferId m_bufBAttnOut { Compute::invalidBufferId }; ///< Batched full-attn output `[B * numQHeads * headDim]`.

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
    [[nodiscard]] std::expected<void, APIError> capturePrefixSnapshot(std::span<const std::uint32_t> prefixTokens);

    /// @brief Unpacks and uploads a cached `PrefixSnapshot` into device recurrent/KV/MTP buffers (`REQ-009`).
    /// @param[in] snap Cached snapshot to restore.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if temporary unpack staging fails.
    [[nodiscard]] std::expected<void, APIError> restorePrefixSnapshot(const PrefixSnapshot& snap);

    std::vector<PrefixSnapshot> m_prefixCache; ///< Bounded LRU cache of host-packed prefix snapshots.
    std::uint64_t m_prefixCacheTick { 0 }; ///< Monotonic LRU counter.
    PrefixCacheStats m_prefixCacheStats { }; ///< Cumulative cache hit/miss and footprint stats.

    std::atomic<std::uint64_t> m_prefixCacheHitsAtomic { 0 }; ///< Lock-free prefix hit counter (`REQ-018`).
    std::atomic<std::uint64_t> m_prefixCacheMissesAtomic { 0 }; ///< Lock-free prefix miss counter (`REQ-018`).
    std::atomic<std::uint64_t> m_prefixCacheTokensReusedAtomic { 0 }; ///< Lock-free reused token counter (`REQ-018`).
    std::atomic<std::size_t> m_prefixCacheEntriesAtomic { 0 }; ///< Lock-free cache entry gauge (`REQ-018`).
    std::atomic<std::size_t> m_prefixCacheBytesAtomic { 0 }; ///< Lock-free cache byte gauge (`REQ-018`).
    std::atomic<std::uint64_t> m_mtpDraftsProposedTotal { 0 }; ///< Lock-free cumulative MTP proposed drafts (`REQ-018`).
    std::atomic<std::uint64_t> m_mtpDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative MTP accepted drafts (`REQ-018`).
    Speculative::ProposerStats m_lastSpecStats { }; ///< Draftless speculative counters from the last request (`REQ-020`).
    std::atomic<std::uint64_t> m_specDraftsProposedTotal { 0 }; ///< Lock-free cumulative draftless proposed drafts (`REQ-018`, `REQ-020`).
    std::atomic<std::uint64_t> m_specDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative draftless accepted drafts (`REQ-018`, `REQ-020`).
    std::atomic<std::uint64_t> m_specDraftsExaminedTotal { 0 }; ///< Lock-free cumulative draftless examined drafts (`REQ-018`, `REQ-020`).
    std::atomic<std::uint64_t> m_nextToolCallBatchId { 0 }; ///< Monotonic counter ensuring unique multi-turn tool call IDs (`REQ-013`).

    std::vector<std::string> m_vocabPieces; ///< Lazily decoded raw byte strings per token ID (`REQ-015`).
    std::vector<std::uint8_t> m_vocabFlags; ///< Per-token flags: bit 0 = stop token, bit 1 = special/control (`REQ-015`).
    std::optional<std::uint32_t> m_thinkCloseTokenId { }; ///< Cached token ID for `</think>` (`REQ-015`).

    // Optional MTP speculative decoding scratch buffers (`m_mtp.loaded == true`).
    Compute::BufferId m_bufMtpLastHidden { Compute::invalidBufferId }; ///< Saved last trunk hidden state across prefill chunks `[hiddenDim]`.
    Compute::BufferId m_bufMtpHidden { Compute::invalidBufferId }; ///< Running MTP hidden state for chained drafts `[hiddenDim]`.
    Compute::BufferId m_bufMtpEmb { Compute::invalidBufferId }; ///< Single-token MTP embedding scratch `[hiddenDim]`.
    Compute::BufferId m_bufMtpConcat { Compute::invalidBufferId }; ///< Single-token `[enorm(e), hnorm(h)]` `[2 * hiddenDim]`.
    Compute::BufferId m_bufMtpBEmb { Compute::invalidBufferId }; ///< Batched MTP embedding scratch `[B * hiddenDim]`.
    Compute::BufferId m_bufMtpBConcat { Compute::invalidBufferId }; ///< Batched `[enorm(e), hnorm(h)]` `[B * 2 * hiddenDim]`.
    Compute::BufferId m_bufMtpBH { Compute::invalidBufferId }; ///< Pending teacher-forced trunk hidden states `[(maxMtpDrafts + 2) * hiddenDim]`.
    Compute::BufferId m_bufVerifyLogits { Compute::invalidBufferId }; ///< Verification logits `[(maxMtpDrafts + 1) * vocabSize]`.
};

} // namespace Herald
