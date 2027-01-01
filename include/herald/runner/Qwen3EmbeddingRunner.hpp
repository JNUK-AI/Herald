#pragma once

#include "compute/Backend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/runner/EmbeddingRunner.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "tokenizer/BpeTokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace herald::runner {

/// @brief Architectural hyperparameters parsed from a `qwen3` embedding GGUF v3 file (`REQ-025-05`).
/// @satisfies REQ-025-05
struct Qwen3EmbeddingConfig {
    std::uint32_t numLayers { 0 }; ///< Transformer block count (`qwen3.block_count`).
    std::uint32_t hiddenDim { 0 }; ///< Hidden residual dimension (`qwen3.embedding_length`).
    std::uint32_t ffnDim { 0 }; ///< SwiGLU intermediate dimension (`qwen3.feed_forward_length`).
    std::uint32_t numQHeads { 0 }; ///< Query attention head count (`qwen3.attention.head_count`).
    std::uint32_t numKVHeads { 0 }; ///< Key/value head count (`qwen3.attention.head_count_kv`).
    std::uint32_t headDim { 0 }; ///< Per-head dimension (`qwen3.attention.key_length`).
    float ropeFreqBase { 1000000.0F }; ///< RoPE frequency base (`qwen3.rope.freq_base`).
    float rmsEps { 1e-6F }; ///< RMSNorm stability epsilon (`qwen3.attention.layer_norm_rms_epsilon`).
    std::uint32_t contextLength { 32768 }; ///< Model context window (`qwen3.context_length`).
    std::uint32_t vocabSize { 0 }; ///< Vocabulary size from `tokenizer.ggml.tokens`.
    bool addEosToken { false }; ///< Appends EOS token to string inputs (`tokenizer.ggml.add_eos_token`).
};

/// @brief Runtime options configuring `Qwen3EmbeddingRunner` (`REQ-025-05`).
/// @satisfies REQ-025-05
struct Qwen3EmbeddingOptions {
    std::size_t maxConcurrent { 1 }; ///< Active slot cap (`>= 1`).
    std::size_t maxQueued { 8 }; ///< Maximum queued waiters (`0` disables queueing).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum queue wait time in milliseconds.
    std::size_t maxContextTokens { 0 }; ///< Effective context cap (`0` uses model `context_length`).
    std::size_t maxBatchTokens { 0 }; ///< Micro-batch scratch capacity (`0` = auto: `2048` CPU, `512` GPU).
};

/// @brief Production Qwen3 last-token pooling `EmbeddingRunner` over `compute::Backend` (`REQ-025-05`).
/// @details Loads GGUF v3 weights (`F32`, `F16`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`), keeps
///          `token_embd.weight` mapped on the host to avoid unnecessary VRAM pressure, executes
///          causal GQA layers with per-head QK RMSNorm and split-half RoPE, isolates packed
///          sequences starting at position `0`, and returns MRL-truncated L2-normalised vectors.
/// @satisfies REQ-025-05
class Qwen3EmbeddingRunner final : public EmbeddingRunner {
public:
    /// @brief Pass-key restricting direct construction to factory loaders (`REQ-025-05`).
    /// @satisfies REQ-025-05
    struct PassKey { };

    /// @brief Constructs a `Qwen3EmbeddingRunner` via factory `PassKey` (`REQ-025-05`).
    /// @param[in] key Factory construction token.
    /// @param[in] backend Compute backend executing transformer operations.
    /// @param[in] options Runtime admission and batching options.
    /// @throws std::bad_alloc if reserving admission queue storage fails.
    Qwen3EmbeddingRunner(
        PassKey key,
        std::shared_ptr<compute::Backend> backend,
        Qwen3EmbeddingOptions options);

    /// @brief Loads a Qwen3 embedding GGUF v3 model file from disk (`REQ-025-05`).
    /// @param[in] path Filesystem path to the GGUF v3 embedding model.
    /// @param[in] backend Shared compute backend instance.
    /// @param[in] options Optional runtime limits.
    /// @return Owned `Qwen3EmbeddingRunner`, or `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen3EmbeddingRunner>, herald::types::APIError> loadFromFile(
        std::string_view path,
        std::shared_ptr<compute::Backend> backend,
        Qwen3EmbeddingOptions options = { });

    /// @brief Loads a Qwen3 embedding GGUF v3 model from an in-memory buffer (for tests).
    /// @details Caller must keep `buffer` alive for the lifetime of the runner because
    ///          `token_embd.weight` rows are dequantised directly from the mapped view.
    /// @param[in] buffer Read-only GGUF v3 byte span.
    /// @param[in] backend Shared compute backend instance.
    /// @param[in] options Optional runtime limits.
    /// @return Owned `Qwen3EmbeddingRunner`, or `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen3EmbeddingRunner>, herald::types::APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<compute::Backend> backend,
        Qwen3EmbeddingOptions options = { });

    /// @brief Frees all owned `compute::BufferId` allocations deterministically (`REQ-008`).
    /// @throws None (noexcept).
    ~Qwen3EmbeddingRunner() noexcept override;

    /// @brief Deleted copy constructor (runner owns unique device buffers).
    Qwen3EmbeddingRunner(const Qwen3EmbeddingRunner&) = delete;
    /// @brief Deleted copy assignment operator (runner owns unique device buffers).
    Qwen3EmbeddingRunner& operator=(const Qwen3EmbeddingRunner&) = delete;
    /// @brief Deleted move constructor (runner owns pinned handles).
    Qwen3EmbeddingRunner(Qwen3EmbeddingRunner&&) = delete;
    /// @brief Deleted move assignment operator (runner owns pinned handles).
    Qwen3EmbeddingRunner& operator=(Qwen3EmbeddingRunner&&) = delete;

    /// @brief Returns the parsed Qwen3 embedding architectural configuration.
    /// @return Const reference to `Qwen3EmbeddingConfig`.
    /// @throws None (noexcept).
    [[nodiscard]] const Qwen3EmbeddingConfig& config() const noexcept { return m_config; }

    /// @brief Returns the active compute backend metadata.
    /// @return Const reference to `compute::BackendInfo`.
    /// @throws None (noexcept).
    [[nodiscard]] const compute::BackendInfo& backendInfo() const noexcept { return m_backend->info(); }

    /// @copydoc EmbeddingRunner::tryAcquireSlot
    [[nodiscard]] bool tryAcquireSlot() noexcept override;

    /// @copydoc EmbeddingRunner::releaseSlot
    void releaseSlot() noexcept override;

    /// @copydoc EmbeddingRunner::cancelQueuedSlots
    void cancelQueuedSlots() noexcept override;

    /// @copydoc EmbeddingRunner::embeddingDim
    [[nodiscard]] std::size_t embeddingDim() const noexcept override { return m_config.hiddenDim; }

    /// @copydoc EmbeddingRunner::maxContextTokens
    [[nodiscard]] std::size_t maxContextTokens() const noexcept override { return m_effectiveMaxContext; }

    /// @copydoc EmbeddingRunner::embed
    [[nodiscard]] std::expected<EmbeddingOutput, herald::types::APIError> embed(
        const herald::types::EmbeddingRequest& request) override;

private:
    /// @brief Descriptor for one uploaded model weight tensor (`REQ-025-05`).
    /// @satisfies REQ-025-05
    struct WeightTensor {
        compute::BufferId id { compute::invalidBufferId }; ///< Device buffer handle.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< GGUF tensor storage type.
        std::size_t rows { 0 }; ///< Output row count.
        std::size_t cols { 0 }; ///< Input column count.
    };

    /// @brief Uploaded weights for one Qwen3 causal transformer layer (`REQ-025-05`).
    /// @satisfies REQ-025-05
    struct LayerWeights {
        WeightTensor attnNorm; ///< Pre-attention RMSNorm weight `[hiddenDim]`.
        WeightTensor attnQ; ///< Query projection `[qDim, hiddenDim]` (no Q gate).
        WeightTensor attnK; ///< Key projection `[kvDim, hiddenDim]`.
        WeightTensor attnV; ///< Value projection `[kvDim, hiddenDim]`.
        WeightTensor attnQNorm; ///< Per-head query RMSNorm `[headDim]`.
        WeightTensor attnKNorm; ///< Per-head key RMSNorm `[headDim]`.
        WeightTensor attnOutput; ///< Attention output projection `[hiddenDim, qDim]`.
        WeightTensor ffnNorm; ///< Pre-FFN RMSNorm weight `[hiddenDim]`.
        WeightTensor ffnGate; ///< SwiGLU gate projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnUp; ///< SwiGLU up projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnDown; ///< SwiGLU down projection `[hiddenDim, ffnDim]`.
    };

    /// @brief Contiguous sequence span inside a packed micro-batch (`REQ-025-05`).
    /// @satisfies REQ-025-05
    struct SequenceSpan {
        std::size_t start { 0 }; ///< Starting token offset in the micro-batch.
        std::size_t length { 0 }; ///< Number of tokens in this sequence.
    };

    /// @brief Initializes from a mapped GGUF file path on disk (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromFile(std::string_view path);

    /// @brief Parses metadata, uploads weights, and allocates scratch buffers (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> initialize(std::span<const std::byte> buffer);

    /// @brief Parses and validates `qwen3.*` metadata fields (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> parseModelConfig();

    /// @brief Loads `token_embd.weight` host view and `output_norm.weight` (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> loadHeaderWeights();

    /// @brief Uploads all tensors for one transformer layer (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> loadSingleLayer(std::uint32_t layerIdx);

    /// @brief Allocates reusable micro-batch scratch buffers (`REQ-008`, `REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> allocateScratchBuffers();

    /// @brief Grows the shared FP32 KV cache pair to hold at least `neededTokens` rows (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureKvCapacity(std::size_t neededTokens);

    /// @brief Lazily allocates per-sequence slice scratch buffers used on fallback attention (`REQ-008`, `REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureSeqSliceBuffers();

    /// @brief Allocates a tracked backend buffer released on destruction (`REQ-008`).
    [[nodiscard]] std::expected<compute::BufferId, herald::types::APIError> allocTracked(std::size_t byteSize);

    /// @brief Allocates a tracked FP32 device buffer of `count` elements (`REQ-008`).
    [[nodiscard]] bool allocF32(std::size_t count, compute::BufferId& dst);

    /// @brief Uploads a required tensor into the compute backend (`REQ-025-05`).
    [[nodiscard]] std::expected<WeightTensor, herald::types::APIError> uploadWeight(
        std::string_view name,
        std::size_t expectedRows,
        std::size_t expectedCols);

    /// @brief Releases all tracked backend buffers deterministically (`REQ-008`).
    void releaseBuffers() noexcept;

    /// @brief Tokenises and validates all request input sequences (`REQ-025-05`).
    [[nodiscard]] std::expected<std::vector<std::vector<std::uint32_t>>, herald::types::APIError> prepareSequences(
        const herald::types::EmbeddingRequest& request,
        std::uint64_t& outTotalTokens) const;

    /// @brief Dequantises token rows for packed sequences and uploads them to `m_bufX` (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> lookupAndUploadTokens(
        const std::vector<std::uint32_t>& flatTokens,
        std::vector<float>& hostScratch) const;

    /// @brief Runs linear projection for batch size `1` or `> 1` (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> project(
        compute::BufferId dst,
        const WeightTensor& w,
        compute::BufferId src,
        std::size_t batch) const noexcept;

    /// @brief Buffer bundle passed to `runSingleSequenceAttention` (`REQ-025-05`).
    /// @satisfies REQ-025-05
    struct SeqAttnBuffers {
        compute::BufferId qBuf { compute::invalidBufferId }; ///< Query buffer.
        compute::BufferId kBuf { compute::invalidBufferId }; ///< Key buffer.
        compute::BufferId vBuf { compute::invalidBufferId }; ///< Value buffer.
        compute::BufferId outBuf { compute::invalidBufferId }; ///< Attention output buffer.
    };

    /// @brief Runs attention norm, RoPE, KV append, and causal GQA over one contiguous sequence (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> runSingleSequenceAttention(
        const LayerWeights& layer,
        std::size_t posStart,
        std::size_t len,
        const SeqAttnBuffers& bufs) const;

    /// @brief Executes one chunk of a long sequence inside `runLongSequence` (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> runLongChunk(
        const LayerWeights& layer,
        std::vector<float>& seqHidden,
        std::size_t pos,
        std::size_t chunk) const;

    /// @brief Executes one transformer layer for a packed micro-batch (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> runPackedLayer(
        const LayerWeights& layer,
        std::span<const SequenceSpan> spans,
        std::size_t n,
        compute::BufferId nextNorm);

    /// @brief Executes layer attention across one or more isolated sequence spans (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> runPackedAttention(
        const LayerWeights& layer,
        std::span<const SequenceSpan> spans,
        std::size_t totalTokens);

    /// @brief Executes fallback KV-cached attention across isolated spans when fused op is unsupported (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> runFallbackPackedAttention(
        const LayerWeights& layer,
        std::span<const SequenceSpan> spans,
        std::size_t maxSpanLen);

    /// @brief Runs the SwiGLU FFN and trailing fused add+RMSNorm for one layer (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> runLayerFfnAndNorm(
        const LayerWeights& layer,
        compute::BufferId nextNormId,
        std::size_t batch) const noexcept;

    /// @brief Runs a packed micro-batch of sequences whose total tokens fit in `m_maxBatchTokens` (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> runMicroBatch(
        std::span<const std::vector<std::uint32_t>> seqs,
        std::optional<std::size_t> dimensions,
        std::vector<std::vector<float>>& outEmbeddings);

    /// @brief Runs one long sequence (`len > m_maxBatchTokens`) using layer-outer chunking (`REQ-025-05`).
    [[nodiscard]] std::expected<std::vector<float>, herald::types::APIError> runLongSequence(
        std::span<const std::uint32_t> tokens,
        std::optional<std::size_t> dimensions);

    /// @brief Downloads and normalises final token embeddings from a packed micro-batch (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> collectMicroBatchOutputs(
        std::span<const SequenceSpan> spans,
        std::optional<std::size_t> dimensions,
        std::vector<std::vector<float>>& outEmbeddings) const;

    std::shared_ptr<compute::Backend> m_backend; ///< Active compute backend (CPU or OpenCL).
    Qwen3EmbeddingOptions m_options; ///< Runtime admission and batching options.
    AdmissionQueue m_admission; ///< Bounded FIFO request admission queue.
    std::mutex m_execMutex; ///< Serializes access to mutable scratch and KV buffers.
    std::optional<gguf::MappedFile> m_mappedFile { }; ///< Optional mmap backing storage.
    std::optional<gguf::FileView> m_ggufView { }; ///< Parsed GGUF v3 view.
    std::optional<tokenizer::BpeTokenizer> m_tokenizer { }; ///< Loaded BPE tokeniser.
    Qwen3EmbeddingConfig m_config { }; ///< Model hyperparameters.
    std::size_t m_effectiveMaxContext { 0 }; ///< Effective context length cap.
    std::size_t m_maxBatchTokens { 512 }; ///< Micro-batch scratch token capacity.
    std::optional<std::uint32_t> m_eosTokenId { }; ///< Optional EOS token appended to strings.

    std::span<const std::byte> m_tokenEmbdSpan { }; ///< Host-mapped `token_embd.weight` bytes.
    gguf::TensorType m_tokenEmbdType { gguf::TensorType::F32 }; ///< Format of `token_embd.weight`.
    std::size_t m_tokenEmbdRowBytes { 0 }; ///< Encoded byte stride of one embedding row.
    std::vector<float> m_hostOutputNorm; ///< Host copy of `output_norm.weight` for long sequences.

    WeightTensor m_outputNorm; ///< Final `output_norm.weight` on device.
    std::vector<LayerWeights> m_layers; ///< Uploaded transformer block weights.
    std::vector<compute::BufferId> m_ownedBuffers; ///< All owned device buffers freed on destruction.

    std::size_t m_kvCapTokens { 0 }; ///< Allocated row capacity of shared KV cache buffers.
    compute::BufferId m_bufKCache { compute::invalidBufferId }; ///< Shared FP32 K cache.
    compute::BufferId m_bufVCache { compute::invalidBufferId }; ///< Shared FP32 V cache.

    compute::BufferId m_bufX { compute::invalidBufferId }; ///< Residual hidden state `[batch, hidden]`.
    compute::BufferId m_bufNorm { compute::invalidBufferId }; ///< Normalised state `[batch, hidden]`.
    compute::BufferId m_bufProj { compute::invalidBufferId }; ///< Sublayer output `[batch, hidden]`.
    compute::BufferId m_bufQ { compute::invalidBufferId }; ///< Projected Q `[batch, qDim]`.
    compute::BufferId m_bufK { compute::invalidBufferId }; ///< Projected K `[batch, kvDim]`.
    compute::BufferId m_bufV { compute::invalidBufferId }; ///< Projected V `[batch, kvDim]`.
    compute::BufferId m_bufAttnOut { compute::invalidBufferId }; ///< Attention output `[batch, qDim]`.
    compute::BufferId m_bufSeqQ { compute::invalidBufferId }; ///< Isolated sequence Q slice `[batch, qDim]`.
    compute::BufferId m_bufSeqK { compute::invalidBufferId }; ///< Isolated sequence K slice `[batch, kvDim]`.
    compute::BufferId m_bufSeqV { compute::invalidBufferId }; ///< Isolated sequence V slice `[batch, kvDim]`.
    compute::BufferId m_bufSeqOut { compute::invalidBufferId }; ///< Isolated sequence attention output.
    compute::BufferId m_bufFfnGate { compute::invalidBufferId }; ///< SwiGLU gate `[batch, ffnDim]`.
    compute::BufferId m_bufFfnUp { compute::invalidBufferId }; ///< SwiGLU up `[batch, ffnDim]`.
};

} // namespace herald::runner
