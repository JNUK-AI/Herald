#pragma once

#include "compute/Backend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "herald/types/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace herald::runner {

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
    gguf::TensorType type { gguf::TensorType::F32 }; ///< Element quantization format.
    std::size_t rowBytes { 0 }; ///< Bytes per vocabulary row.
    std::size_t cols { 0 }; ///< Embedding width (`hiddenDim`).
    std::size_t vocabSize { 0 }; ///< Number of rows.
};

/// @brief Parameters bundled for `DFlash2Drafter::draftBlock` (`REQ-021-01`).
struct DFlash2DraftRequest {
    std::uint32_t anchorToken { 0 }; ///< Last committed target token ID.
    std::size_t absPos { 0 }; ///< Absolute sequence position of `anchorToken`.
    const DFlash2TokEmbdView* tokEmbd { nullptr }; ///< Read-only view of the target model's embedding table.
    compute::BufferId lmHeadId { compute::invalidBufferId }; ///< Device buffer ID of the target model's output LM head.
    gguf::TensorType lmHeadType { gguf::TensorType::F32 }; ///< Quantization type of the target LM head.
    std::size_t vocabSize { 0 }; ///< Vocabulary size of the target model.
    double pMin { 0.0 }; ///< Minimum selector transition probability to continue drafting (`0` disables pruning).
    std::size_t maxDrafts { 0 }; ///< Maximum number of draft tokens to emit (`<= blockSize - 1`).
};

/// @brief RadixArk DFlash2 parallel block-diffusion speculative drafter (`REQ-007-01`, `REQ-008`, `REQ-021-01`).
/// @details Runs on a single compute backend (co-located with the target model's output LM head),
///          maintains a compact `F16` sliding-window KV cache seeded from target-layer stream-mean
///          features, executes grouped dynamic causal convolutions per layer, and greedily walks
///          the low-rank predecessor/successor candidate lattice on the host.
class DFlash2Drafter final {
public:
    /// @brief Pass-key restricting `std::make_unique<DFlash2Drafter>` to factory loaders (`REQ-021-01`).
    struct PassKey { };

    /// @brief Constructs an empty drafter via private-intent `PassKey` (`REQ-021-01`).
    /// @param[in] key Factory construction token.
    /// @throws None (noexcept).
    explicit DFlash2Drafter(PassKey key) noexcept
    {
        (void)key;
    }

    /// @brief Loads a DFlash2 GGUF v3 draft model from disk (`REQ-021-01`).
    /// @param[in] path Path to the `dflash` GGUF v3 file.
    /// @param[in] backend Shared compute backend co-located with the target LM head.
    /// @return Owned `DFlash2Drafter`, or `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<DFlash2Drafter>, herald::types::APIError> loadFromFile(
        std::string_view path,
        std::shared_ptr<compute::Backend> backend)
    {
        std::unique_ptr<DFlash2Drafter> drafter         = std::make_unique<DFlash2Drafter>(PassKey { });
        std::expected<void, herald::types::APIError> ok = drafter->initializeFromFile(path, std::move(backend));
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return drafter;
    }

    /// @brief Loads a DFlash2 GGUF v3 draft model from an in-memory buffer (for synthetic tests).
    /// @param[in] buffer Read-only GGUF v3 byte span kept alive by the caller.
    /// @param[in] backend Shared compute backend co-located with the target LM head.
    /// @return Owned `DFlash2Drafter`, or `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<DFlash2Drafter>, herald::types::APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<compute::Backend> backend)
    {
        std::unique_ptr<DFlash2Drafter> drafter         = std::make_unique<DFlash2Drafter>(PassKey { });
        std::expected<void, herald::types::APIError> ok = drafter->initializeFromBuffer(buffer, std::move(backend));
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return drafter;
    }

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
        m_kvLen      = 0;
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
    [[nodiscard]] std::expected<void, herald::types::APIError> injectTargetFeatures(
        compute::BufferId concatFeaturesDev,
        std::size_t count,
        std::size_t startPos) noexcept;

    /// @brief Generates up to `request.maxDrafts` speculative tokens in a single parallel block pass (`REQ-021-01`).
    /// @param[in] request Bundled anchor, target LM head, and pruning parameters.
    /// @return Vector of drafted token IDs (possibly empty if `pMin` rejects slot 1).
    /// @throws std::bad_alloc if draft vector fails to allocate.
    [[nodiscard]] std::expected<std::vector<std::uint32_t>, herald::types::APIError> draftBlock(
        const DFlash2DraftRequest& request);

private:
    /// @brief Weight descriptor on `m_backend`.
    struct DeviceWeight {
        compute::BufferId id { compute::invalidBufferId }; ///< Device buffer handle.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Storage format (`Q8_0`, `F32`, `Q4_K`, etc.).
        std::size_t rows { 0 }; ///< Output rows.
        std::size_t cols { 0 }; ///< Input columns.
    };

    /// @brief Host mmap'd embedding table view for selector predecessor/successor rows.
    struct HostTableView {
        const std::byte* data { nullptr }; ///< Raw mmap pointer.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Storage format.
        std::size_t rowBytes { 0 }; ///< Bytes per vocabulary row.
        std::size_t cols { 0 }; ///< Rank (`selectorRank`).
        std::size_t rows { 0 }; ///< Vocabulary size.
    };

    /// @brief Per-layer DFlash2 weights and sliding-window KV cache buffers.
    struct LayerWeights {
        compute::BufferId attnNorm { compute::invalidBufferId }; ///< `[hiddenDim]` F32.
        compute::BufferId attnConvBase { compute::invalidBufferId }; ///< `[2 * kernel * hiddenDim]` F32.
        DeviceWeight attnConvProj; ///< `[2 * kernel * nGroups, hiddenDim]`.
        DeviceWeight attnQ; ///< `[qDim, hiddenDim]`.
        DeviceWeight attnK; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnV; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnOutput; ///< `[hiddenDim, qDim]`.
        compute::BufferId attnQNorm { compute::invalidBufferId }; ///< `[headDim]` F32.
        compute::BufferId attnKNorm { compute::invalidBufferId }; ///< `[headDim]` F32.
        compute::BufferId ffnNorm { compute::invalidBufferId }; ///< `[hiddenDim]` F32.
        compute::BufferId ffnConvBase { compute::invalidBufferId }; ///< `[2 * kernel * hiddenDim]` F32.
        DeviceWeight ffnConvProj; ///< `[2 * kernel * nGroups, hiddenDim]`.
        DeviceWeight ffnGate; ///< `[ffnDim, hiddenDim]`.
        DeviceWeight ffnUp; ///< `[ffnDim, hiddenDim]`.
        DeviceWeight ffnDown; ///< `[hiddenDim, ffnDim]`.
        compute::BufferId kCache { compute::invalidBufferId }; ///< Sliding-window `F16` K cache.
        compute::BufferId vCache { compute::invalidBufferId }; ///< Sliding-window `F16` V cache.
    };

    /// @brief Initialises this drafter from a GGUF file on disk (`REQ-021-01`).
    /// @param[in] path Path to the `dflash` GGUF v3 file.
    /// @param[in] backend Shared compute backend.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromFile(
        std::string_view path,
        std::shared_ptr<compute::Backend> backend);

    /// @brief Initialises this drafter from an in-memory GGUF buffer (`REQ-021-01`).
    /// @param[in] buffer Read-only GGUF v3 byte span.
    /// @param[in] backend Shared compute backend.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<compute::Backend> backend);

    /// @brief Initialises weights and scratch buffers from a parsed GGUF view (`REQ-021-01`).
    /// @param[in] view Parsed GGUF v3 file view.
    /// @param[in] backend Shared compute backend.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromView(
        const gguf::FileView& view,
        std::shared_ptr<compute::Backend> backend);

    /// @brief Uploads a 1D F32 tensor into a device buffer (`REQ-021-01`).
    /// @param[in] view Parsed GGUF file view.
    /// @param[in] name Tensor name.
    /// @param[out] out Allocated device buffer ID.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> uploadF32Tensor(
        const gguf::FileView& view,
        std::string_view name,
        compute::BufferId& out) const;

    /// @brief Uploads a 2D weight matrix into a device buffer (`REQ-021-01`).
    /// @param[in] view Parsed GGUF file view.
    /// @param[in] name Tensor name.
    /// @param[out] out Device weight descriptor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> uploadMatrixTensor(
        const gguf::FileView& view,
        std::string_view name,
        DeviceWeight& out) const;

    /// @brief Loads all per-layer DFlash2 weights and KV caches (`REQ-021-01`).
    /// @param[in] view Parsed GGUF file view.
    /// @param[in] kvRowBytes Bytes per KV row.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if layer vector fails to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadLayerWeights(
        const gguf::FileView& view,
        std::size_t kvRowBytes);

    /// @brief Allocates reusable parallel block-diffusion scratch buffers (`REQ-021-01`).
    /// @param[in] qDim Query projection width.
    /// @param[in] kvDim Key/value projection width.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> allocateScratchBuffers(
        std::size_t qDim,
        std::size_t kvDim) noexcept;

    /// @brief Runs QKV projections and dynamic conv for one draft attention sub-block (`REQ-021-01`).
    /// @param[in] layer Layer weights.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftAttnQkv(const LayerWeights& layer);

    /// @brief Runs RoPE, KV append, attention, and output residual for one draft layer (`REQ-021-01`).
    /// @param[in,out] layer Layer weights and KV cache.
    /// @param[in] absPos Absolute sequence position of anchor token.
    /// @param[in] attnScale Attention scaling factor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftAttnCore(
        LayerWeights& layer,
        std::size_t absPos,
        float attnScale);

    /// @brief Computes draft logits and downloads selector gate vectors (`REQ-021-01`).
    /// @param[in] request Bundled draft block request.
    /// @param[in] nDraft Number of draft slots (`>= 1`).
    /// @param[out] gateHost Destination gate buffer `[nDraft * selectorRank]`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> computeDraftLogits(
        const DFlash2DraftRequest& request,
        std::size_t nDraft,
        std::vector<float>& gateHost);

    /// @brief Runs one transformer layer's attention sub-block over the parallel draft block (`REQ-021-01`).
    /// @param[in,out] layer Layer weights and KV cache.
    /// @param[in] absPos Absolute sequence position of anchor token.
    /// @param[in] attnScale Attention scaling factor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftAttention(
        LayerWeights& layer,
        std::size_t absPos,
        float attnScale);

    /// @brief Runs one transformer layer's FFN sub-block over the parallel draft block (`REQ-021-01`).
    /// @param[in] layer Layer weights.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftFfn(const LayerWeights& layer);

    /// @brief Runs one transformer layer over the parallel draft block (`REQ-021-01`).
    /// @param[in,out] layer Layer weights and KV cache.
    /// @param[in] absPos Absolute sequence position of anchor token.
    /// @param[in] attnScale Attention scaling factor.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftLayer(
        LayerWeights& layer,
        std::size_t absPos,
        float attnScale);

    /// @brief Uploads anchor and mask token embeddings for the draft block (`REQ-021-01`).
    /// @param[in] request Bundled draft block request.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if host staging allocation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> prepareDraftEmbeddings(
        const DFlash2DraftRequest& request);

    /// @brief Runs greedy low-rank predecessor/successor selection over one draft slot (`REQ-021-01`).
    /// @param[in] slot Draft slot index `[0, nDraft)`.
    /// @param[in] prevTok Previously selected token ID.
    /// @param[in] gateRow Pointer to `[rank]` selector gate weights for `slot`.
    /// @param[in] request Bundled draft block request.
    /// @return Selected token ID, or `std::nullopt` when pruned by `pMin`, or `APIError`.
    /// @throws std::bad_alloc if temporary buffers fail to allocate.
    [[nodiscard]] std::expected<std::optional<std::uint32_t>, herald::types::APIError> selectDraftToken(
        std::size_t slot,
        std::uint32_t prevTok,
        const float* gateRow,
        const DFlash2DraftRequest& request);

    /// @brief Executes matrix-matrix multiply for a `DeviceWeight` handle (`REQ-021-01`).
    /// @param[in] dst Output device buffer `[batch, w.rows]` F32.
    /// @param[in] w Device weight descriptor.
    /// @param[in] mat Input device buffer `[batch, w.cols]` F32.
    /// @param[in] batch Row count (`>= 1`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> matMat(
        compute::BufferId dst,
        const DeviceWeight& w,
        compute::BufferId mat,
        std::size_t batch) const noexcept;

    /// @brief Dispatches matrix-matrix multiply against an arbitrary `DeviceWeight` descriptor (`REQ-021-01`).
    /// @param[in] dst Output device buffer `[batch, w.rows]` F32.
    /// @param[in] w Device weight descriptor.
    /// @param[in] mat Input device buffer `[batch, w.cols]` F32.
    /// @param[in] batch Row count (`>= 1`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> matMatRaw(
        compute::BufferId dst,
        const DeviceWeight& w,
        compute::BufferId mat,
        std::size_t batch) const noexcept;

    /// @brief Compacts the sliding-window KV cache when near capacity.
    /// @param[in] incoming New token count to append (plus draft block headroom).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureKvSpace(std::size_t incoming) noexcept;

    /// @brief Ensures encoder scratch buffers can hold `batch` tokens.
    /// @param[in] batch Required token count.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureInjectScratch(std::size_t batch) noexcept;

    /// @brief Uploads all weight tensors for a single DFlash2 layer (`REQ-021-01`).
    /// @param[in] view Parsed GGUF file view.
    /// @param[in] prefix Layer tensor prefix (`blk.<i>.`).
    /// @param[in,out] layer Target layer weight struct.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if staging fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadSingleLayerTensors(
        const gguf::FileView& view,
        const std::string& prefix,
        LayerWeights& layer) const;

    /// @brief Releases all backend buffers owned by this drafter.
    /// @throws None (noexcept).
    void releaseBuffers() noexcept;

    /// @brief Releases all reusable scratch buffers owned by this drafter.
    /// @throws None (noexcept).
    void releaseScratchBuffers() noexcept;

    std::unique_ptr<gguf::MappedFile> m_mappedFile; ///< Owning mmap handle when loaded from disk.
    std::shared_ptr<compute::Backend> m_backend; ///< Shared compute backend.
    DFlash2Config m_config; ///< Parsed hyperparameters.
    std::size_t m_kvCap { 0 }; ///< Allocated KV cache slot capacity.
    std::size_t m_kvLen { 0 }; ///< Active committed KV rows in cache.
    std::size_t m_kvStartPos { 0 }; ///< Absolute sequence position of KV slot `0`.

    DeviceWeight m_fc; ///< Encoder projection `[hiddenDim, nTarget * hiddenDim]`.
    compute::BufferId m_encOutputNorm { compute::invalidBufferId }; ///< Encoder output RMSNorm.
    compute::BufferId m_outputNorm { compute::invalidBufferId }; ///< Decoder output RMSNorm.
    DeviceWeight m_selectorHidden; ///< Selector gate projection `[selectorRank, hiddenDim]`.
    HostTableView m_selectorPred; ///< Host mmap'd predecessor embeddings `[vocab, rank]`.
    HostTableView m_selectorSucc; ///< Host mmap'd successor embeddings `[vocab, rank]`.
    std::vector<LayerWeights> m_layers; ///< Transformer layer weights and KV caches.

    // Scratch buffers for parallel draft block (`B = blockSize`).
    compute::BufferId m_bufX { compute::invalidBufferId }; ///< `[B, hiddenDim]`
    compute::BufferId m_bufNorm { compute::invalidBufferId }; ///< `[B, hiddenDim]`
    compute::BufferId m_bufConvDyn { compute::invalidBufferId }; ///< `[B, 2 * kernel * nGroups]`
    compute::BufferId m_bufConvOut { compute::invalidBufferId }; ///< `[B, hiddenDim]`
    compute::BufferId m_bufQ { compute::invalidBufferId }; ///< `[B, qDim]`
    compute::BufferId m_bufK { compute::invalidBufferId }; ///< `[B, kvDim]`
    compute::BufferId m_bufV { compute::invalidBufferId }; ///< `[B, kvDim]`
    compute::BufferId m_bufAttnOut { compute::invalidBufferId }; ///< `[B, qDim]`
    compute::BufferId m_bufProjOut { compute::invalidBufferId }; ///< `[B, hiddenDim]`
    compute::BufferId m_bufFfnGate { compute::invalidBufferId }; ///< `[B, ffnDim]`
    compute::BufferId m_bufFfnUp { compute::invalidBufferId }; ///< `[B, ffnDim]`
    compute::BufferId m_bufSelGate { compute::invalidBufferId }; ///< `[B-1, selectorRank]`
    compute::BufferId m_bufLogits { compute::invalidBufferId }; ///< `[B-1, vocabSize]` batched draft logits.
    compute::BufferId m_bufSlotLogits { compute::invalidBufferId }; ///< `[vocabSize]` single-slot slice for `topKSelect`.
    compute::BufferId m_bufTopKVals { compute::invalidBufferId }; ///< `[256]`
    compute::BufferId m_bufTopKIds { compute::invalidBufferId }; ///< `[256]`
    compute::BufferId m_bufDraftHidden { compute::invalidBufferId }; ///< `[B-1, hiddenDim]` batched draft rows.

    // Lazily sized encoder scratch (`injectTargetFeatures`).
    std::size_t m_injectCap { 0 }; ///< Current capacity in tokens.
    compute::BufferId m_bufInjG { compute::invalidBufferId }; ///< `[m_injectCap, hiddenDim]`
    compute::BufferId m_bufInjK { compute::invalidBufferId }; ///< `[m_injectCap, kvDim]`
    compute::BufferId m_bufInjV { compute::invalidBufferId }; ///< `[m_injectCap, kvDim]`
};

} // namespace herald::runner
