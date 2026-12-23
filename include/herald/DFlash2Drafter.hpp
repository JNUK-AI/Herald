#pragma once

#include "compute/Backend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Herald {

/// @brief Architectural hyperparameters parsed from a `dflash` GGUF v3 header (`REQ-021-01`).
struct DFlash2Config {
    std::uint32_t numLayers { 0 }; ///< Transformer block count (`dflash.block_count`).
    std::uint32_t blockSize { 8 }; ///< Parallel draft block width including anchor (`dflash.block_size`).
    std::uint32_t hiddenDim { 0 }; ///< Hidden width (`dflash.embedding_length`).
    std::uint32_t ffnDim { 0 }; ///< SwiGLU FFN intermediate width (`dflash.feed_forward_length`).
    std::uint32_t numQHeads { 0 }; ///< Attention query head count (`dflash.attention.head_count`).
    std::uint32_t numKVHeads { 0 }; ///< Attention KV head count (`dflash.attention.head_count_kv`).
    std::uint32_t headDim { 0 }; ///< Per-head dimension (`dflash.attention.key_length`).
    std::uint32_t ropeDim { 0 }; ///< Leading rotated dimensions per head (`dflash.rope.dimension_count`).
    float ropeFreqBase { 10000000.0F }; ///< RoPE frequency base (`dflash.rope.freq_base`).
    float rmsEps { 1e-6F }; ///< RMSNorm stability epsilon (`dflash.attention.layer_norm_rms_epsilon`).
    std::uint32_t convKernelSize { 2 }; ///< Grouped dynamic conv tap count (`dflash.conv_kernel_size`).
    std::uint32_t convGroupSize { 16 }; ///< Channels sharing one dynamic coeff (`dflash.conv_group_size`).
    std::uint32_t selectorRank { 0 }; ///< Low-rank path selector width (`dflash.selector_rank`).
    std::uint32_t selectorTopK { 0 }; ///< Candidate count per slot (`dflash.selector_top_k`).
    float logitScale { 1.0F }; ///< Output logit scaling applied before selector (`dflash.logit_scale`).
    std::uint32_t slidingWindow { 2048 }; ///< KV sliding-window capacity (`dflash.attention.sliding_window`).
    std::uint32_t maskTokenId { 0 }; ///< Mask token ID filling draft slots `1..blockSize-1`.
    std::vector<std::uint32_t> targetLayers; ///< Target trunk layer indices tapped into `fc.weight`.
};

/// @brief Read-only view of the target model's host-mapped token embedding table (`REQ-021-01`).
struct DFlash2TokEmbdView {
    const std::byte* data { nullptr }; ///< Raw embedding tensor bytes.
    Gguf::TensorType type { Gguf::TensorType::F32 }; ///< Element quantization format.
    std::size_t rowBytes { 0 }; ///< Bytes per vocabulary row.
    std::size_t cols { 0 }; ///< Embedding width (`hiddenDim`).
    std::size_t vocabSize { 0 }; ///< Number of rows.
};

/// @brief RadixArk DFlash2 parallel block-diffusion speculative drafter (`REQ-007-01`, `REQ-008`, `REQ-021-01`).
/// @details Runs on a single compute backend (co-located with the target model's output LM head),
///          maintains a compact `F16` sliding-window KV cache seeded from target-layer stream-mean
///          features, executes grouped dynamic causal convolutions per layer, and greedily walks
///          the low-rank predecessor/successor candidate lattice on the host.
class DFlash2Drafter final {
public:
    /// @brief Loads a DFlash2 GGUF v3 draft model from disk (`REQ-021-01`).
    /// @param[in] path Path to the `dflash` GGUF v3 file.
    /// @param[in] backend Shared compute backend co-located with the target LM head.
    /// @return Owned `DFlash2Drafter`, or `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<DFlash2Drafter>, APIError> loadFromFile(
        std::string_view path,
        std::shared_ptr<Compute::Backend> backend);

    /// @brief Loads a DFlash2 GGUF v3 draft model from an in-memory buffer (for synthetic tests).
    /// @param[in] buffer Read-only GGUF v3 byte span kept alive by the caller.
    /// @param[in] backend Shared compute backend co-located with the target LM head.
    /// @return Owned `DFlash2Drafter`, or `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<DFlash2Drafter>, APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<Compute::Backend> backend);

    /// @brief Releases all allocated backend buffers deterministically (`OCL-003`).
    /// @throws None (noexcept).
    ~DFlash2Drafter() noexcept;

    /// @brief Deleted copy constructor.
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    /// @brief Deleted copy assignment operator.
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;
    /// @brief Deleted move constructor.
    DFlash2Drafter(DFlash2Drafter&&) = delete;
    /// @brief Deleted move assignment operator.
    DFlash2Drafter& operator=(DFlash2Drafter&&) = delete;

    /// @brief Returns parsed DFlash2 architectural parameters.
    /// @return Const reference to `DFlash2Config`.
    /// @throws None (noexcept).
    [[nodiscard]] const DFlash2Config& config() const noexcept { return m_config; }

    /// @brief Resets the sliding-window KV cache cursor to zero (`REQ-021-01`).
    /// @throws None (noexcept).
    void reset() noexcept
    {
        m_kvLen = 0;
        m_kvStartPos = 0;
    }

    /// @brief Returns the number of committed target tokens currently in the draft KV cache.
    /// @return Committed KV token count.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t kvLen() const noexcept { return m_kvLen; }

    /// @brief Encodes concatenated target-layer features and appends their K/V into the draft cache (`REQ-021-01`).
    /// @param[in] concatFeaturesDev Device buffer holding `[count, nTarget * hiddenDim]` floats.
    /// @param[in] count Number of committed target tokens (`> 0`).
    /// @param[in] startPos Absolute sequence position of token `0`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> injectTargetFeatures(
        Compute::BufferId concatFeaturesDev,
        std::size_t count,
        std::size_t startPos) noexcept;

    /// @brief Generates up to `maxDrafts` speculative tokens in a single parallel block pass (`REQ-021-01`).
    /// @param[in] anchorToken Last committed target token ID.
    /// @param[in] absPos Absolute sequence position of `anchorToken`.
    /// @param[in] tokEmbd Read-only view of the target model's embedding table.
    /// @param[in] lmHeadId Device buffer ID of the target model's output LM head.
    /// @param[in] lmHeadType Quantization type of the target LM head.
    /// @param[in] vocabSize Vocabulary size of the target model.
    /// @param[in] pMin Minimum selector transition probability to continue drafting (`0` disables pruning).
    /// @param[in] maxDrafts Maximum number of draft tokens to emit (`<= blockSize - 1`).
    /// @return Vector of drafted token IDs (possibly empty if `pMin` rejects slot 1).
    /// @throws std::bad_alloc if draft vector fails to allocate.
    [[nodiscard]] std::expected<std::vector<std::uint32_t>, APIError> draftBlock(
        std::uint32_t anchorToken,
        std::size_t absPos,
        const DFlash2TokEmbdView& tokEmbd,
        Compute::BufferId lmHeadId,
        Gguf::TensorType lmHeadType,
        std::size_t vocabSize,
        double pMin,
        std::size_t maxDrafts);

private:
    /// @brief Weight descriptor on `m_backend`.
    struct DeviceWeight {
        Compute::BufferId id { Compute::invalidBufferId }; ///< Device buffer handle.
        Gguf::TensorType type { Gguf::TensorType::F32 }; ///< Storage format (`Q8_0`, `F32`, `Q4_K`, etc.).
        std::size_t rows { 0 }; ///< Output rows.
        std::size_t cols { 0 }; ///< Input columns.
    };

    /// @brief Host mmap'd embedding table view for selector predecessor/successor rows.
    struct HostTableView {
        const std::byte* data { nullptr }; ///< Raw mmap pointer.
        Gguf::TensorType type { Gguf::TensorType::F32 }; ///< Storage format.
        std::size_t rowBytes { 0 }; ///< Bytes per vocabulary row.
        std::size_t cols { 0 }; ///< Rank (`selectorRank`).
        std::size_t rows { 0 }; ///< Vocabulary size.
    };

    /// @brief Per-layer DFlash2 weights and sliding-window KV cache buffers.
    struct LayerWeights {
        Compute::BufferId attnNorm { Compute::invalidBufferId }; ///< `[hiddenDim]` F32.
        Compute::BufferId attnConvBase { Compute::invalidBufferId }; ///< `[2 * kernel * hiddenDim]` F32.
        DeviceWeight attnConvProj; ///< `[2 * kernel * nGroups, hiddenDim]`.
        DeviceWeight attnQ; ///< `[qDim, hiddenDim]`.
        DeviceWeight attnK; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnV; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnOutput; ///< `[hiddenDim, qDim]`.
        Compute::BufferId attnQNorm { Compute::invalidBufferId }; ///< `[headDim]` F32.
        Compute::BufferId attnKNorm { Compute::invalidBufferId }; ///< `[headDim]` F32.
        Compute::BufferId ffnNorm { Compute::invalidBufferId }; ///< `[hiddenDim]` F32.
        Compute::BufferId ffnConvBase { Compute::invalidBufferId }; ///< `[2 * kernel * hiddenDim]` F32.
        DeviceWeight ffnConvProj; ///< `[2 * kernel * nGroups, hiddenDim]`.
        DeviceWeight ffnGate; ///< `[ffnDim, hiddenDim]`.
        DeviceWeight ffnUp; ///< `[ffnDim, hiddenDim]`.
        DeviceWeight ffnDown; ///< `[hiddenDim, ffnDim]`.
        Compute::BufferId kCache { Compute::invalidBufferId }; ///< Sliding-window `F16` K cache.
        Compute::BufferId vCache { Compute::invalidBufferId }; ///< Sliding-window `F16` V cache.
    };

    /// @brief Default private constructor; use factory loaders.
    DFlash2Drafter() noexcept = default;

    /// @brief Initializes weights and scratch buffers from an opened GGUF file view.
    /// @param[in] view Parsed GGUF v3 file view.
    /// @param[in] backend Target compute backend.
    /// @return Initialized `DFlash2Drafter` or `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] static std::expected<std::unique_ptr<DFlash2Drafter>, APIError> initialize(
        const Gguf::FileView& view,
        std::shared_ptr<Compute::Backend> backend);

    /// @brief Dispatches matrix-matrix multiply for supported weight formats (`batch >= 1`).
    /// @param[in] dst Output device buffer `[batch, w.rows]` F32.
    /// @param[in] w Device weight descriptor.
    /// @param[in] mat Input device buffer `[batch, w.cols]` F32.
    /// @param[in] batch Row count (`>= 1`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> matMat(
        Compute::BufferId dst,
        const DeviceWeight& w,
        Compute::BufferId mat,
        std::size_t batch) const noexcept;

    /// @brief Dispatches matrix-matrix multiply against an arbitrary backend weight handle (shared LM head).
    /// @param[in] dst Output device buffer `[batch, rows]` F32.
    /// @param[in] weightId Device weight handle.
    /// @param[in] type Quantization type.
    /// @param[in] rows Output rows.
    /// @param[in] cols Input columns.
    /// @param[in] mat Input device buffer `[batch, cols]` F32.
    /// @param[in] batch Row count (`>= 1`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> matMatRaw(
        Compute::BufferId dst,
        Compute::BufferId weightId,
        Gguf::TensorType type,
        std::size_t rows,
        std::size_t cols,
        Compute::BufferId mat,
        std::size_t batch) const noexcept;

    /// @brief Compacts the sliding-window KV cache when near capacity.
    /// @param[in] incoming New token count to append (plus draft block headroom).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> ensureKvSpace(std::size_t incoming) noexcept;

    /// @brief Ensures encoder scratch buffers can hold `batch` tokens.
    /// @param[in] batch Required token count.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> ensureInjectScratch(std::size_t batch) noexcept;

    /// @brief Releases all backend buffers owned by this drafter.
    /// @throws None (noexcept).
    void releaseBuffers() noexcept;

    std::unique_ptr<Gguf::MappedFile> m_mappedFile; ///< Owning mmap handle when loaded from disk.
    std::shared_ptr<Compute::Backend> m_backend; ///< Shared compute backend.
    DFlash2Config m_config; ///< Parsed hyperparameters.
    std::size_t m_kvCap { 0 }; ///< Allocated KV cache slot capacity.
    std::size_t m_kvLen { 0 }; ///< Active committed KV rows in cache.
    std::size_t m_kvStartPos { 0 }; ///< Absolute sequence position of KV slot `0`.

    DeviceWeight m_fc; ///< Encoder projection `[hiddenDim, nTarget * hiddenDim]`.
    Compute::BufferId m_encOutputNorm { Compute::invalidBufferId }; ///< Encoder output RMSNorm.
    Compute::BufferId m_outputNorm { Compute::invalidBufferId }; ///< Decoder output RMSNorm.
    DeviceWeight m_selectorHidden; ///< Selector gate projection `[selectorRank, hiddenDim]`.
    HostTableView m_selectorPred; ///< Host mmap'd predecessor embeddings `[vocab, rank]`.
    HostTableView m_selectorSucc; ///< Host mmap'd successor embeddings `[vocab, rank]`.
    std::vector<LayerWeights> m_layers; ///< Transformer layer weights and KV caches.

    // Scratch buffers for parallel draft block (`B = blockSize`).
    Compute::BufferId m_bufX { Compute::invalidBufferId }; ///< `[B, hiddenDim]`
    Compute::BufferId m_bufNorm { Compute::invalidBufferId }; ///< `[B, hiddenDim]`
    Compute::BufferId m_bufConvDyn { Compute::invalidBufferId }; ///< `[B, 2 * kernel * nGroups]`
    Compute::BufferId m_bufConvOut { Compute::invalidBufferId }; ///< `[B, hiddenDim]`
    Compute::BufferId m_bufQ { Compute::invalidBufferId }; ///< `[B, qDim]`
    Compute::BufferId m_bufK { Compute::invalidBufferId }; ///< `[B, kvDim]`
    Compute::BufferId m_bufV { Compute::invalidBufferId }; ///< `[B, kvDim]`
    Compute::BufferId m_bufAttnOut { Compute::invalidBufferId }; ///< `[B, qDim]`
    Compute::BufferId m_bufProjOut { Compute::invalidBufferId }; ///< `[B, hiddenDim]`
    Compute::BufferId m_bufFfnGate { Compute::invalidBufferId }; ///< `[B, ffnDim]`
    Compute::BufferId m_bufFfnUp { Compute::invalidBufferId }; ///< `[B, ffnDim]`
    Compute::BufferId m_bufSelGate { Compute::invalidBufferId }; ///< `[B-1, selectorRank]`
    Compute::BufferId m_bufLogits { Compute::invalidBufferId }; ///< `[B-1, vocabSize]` batched draft logits.
    Compute::BufferId m_bufSlotLogits { Compute::invalidBufferId }; ///< `[vocabSize]` single-slot slice for `topKSelect`.
    Compute::BufferId m_bufTopKVals { Compute::invalidBufferId }; ///< `[256]`
    Compute::BufferId m_bufTopKIds { Compute::invalidBufferId }; ///< `[256]`
    Compute::BufferId m_bufDraftHidden { Compute::invalidBufferId }; ///< `[B-1, hiddenDim]` batched draft rows.

    // Lazily sized encoder scratch (`injectTargetFeatures`).
    std::size_t m_injectCap { 0 }; ///< Current capacity in tokens.
    Compute::BufferId m_bufInjG { Compute::invalidBufferId }; ///< `[m_injectCap, hiddenDim]`
    Compute::BufferId m_bufInjK { Compute::invalidBufferId }; ///< `[m_injectCap, kvDim]`
    Compute::BufferId m_bufInjV { Compute::invalidBufferId }; ///< `[m_injectCap, kvDim]`
};

} // namespace Herald
