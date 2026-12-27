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
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace herald::runner {

/// @brief Architectural hyperparameters parsed from a `dflash` GGUF v3 header (`REQ-021-01`).
/// @satisfies REQ-021-01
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
    float embeddingScale { 0.0F }; ///< Optional input embedding scale (`dflash.embedding_scale`).
    float attentionScale { 0.0F }; ///< Optional KQ attention scale override (`dflash.attention.scale`).
    float finalLogitSoftcapping { 0.0F }; ///< Optional tanh logit softcap (`dflash.final_logit_softcapping`).
    std::uint32_t slidingWindow { 0U }; ///< KV sliding-window capacity (`0` = full-context growth).
    std::uint32_t contextLength { 131074U }; ///< Declared context length (`dflash.context_length`).
    bool causalAttn { false }; ///< Block-internal causal mask flag (`dflash.attention.causal`).
    std::uint32_t maskTokenId { 0 }; ///< Mask token ID filling draft slots `1..blockSize-1`.
    std::vector<std::uint32_t> targetLayers; ///< Target trunk layer indices tapped into `fc.weight`.
};

/// @brief Read-only view of the target model's host-mapped token embedding table (`REQ-021-01`).
/// @satisfies REQ-021-01
struct DFlash2TokEmbdView {
    const std::byte* data { nullptr }; ///< Raw embedding tensor bytes.
    gguf::TensorType type { gguf::TensorType::F32 }; ///< Element quantization format.
    std::size_t rowBytes { 0 }; ///< Bytes per vocabulary row.
    std::size_t cols { 0 }; ///< Embedding width (`hiddenDim`).
    std::size_t vocabSize { 0 }; ///< Number of rows.
};

/// @brief Normalized candidate probability distribution `(tokenId, prob)` for one DFlash2 draft slot (`REQ-021-01`).
using DFlash2SlotDist = std::vector<std::pair<std::uint32_t, double>>;

/// @brief Parameters bundled for `DFlash2Drafter::draftBlock` (`REQ-021-01`).
/// @satisfies REQ-021-01
struct DFlash2DraftRequest {
    std::uint32_t anchorToken { 0 }; ///< Last committed target token ID.
    std::size_t absPos { 0 }; ///< Absolute sequence position of `anchorToken`.
    const DFlash2TokEmbdView* tokEmbd { nullptr }; ///< Read-only view of the target model's embedding table.
    compute::BufferId lmHeadId { compute::invalidBufferId }; ///< Device buffer ID of the target model's output LM head.
    gguf::TensorType lmHeadType { gguf::TensorType::F32 }; ///< Quantization type of the target LM head.
    std::size_t vocabSize { 0 }; ///< Vocabulary size of the target model.
    double pMin { 0.0 }; ///< Minimum selector transition probability to continue drafting (`0` disables pruning).
    double tailPMin { 0.0 }; ///< Minimum selector transition probability for tail slots (`slot >= 1`).
    std::size_t maxDrafts { 0 }; ///< Maximum number of draft tokens to emit (`<= blockSize - 1`).
    bool sample { false }; ///< Sample stochastically from selector candidate probabilities when `true`.
    float temperature { 1.0F }; ///< Temperature scaling selector scores when `sample == true`.
    std::mt19937_64* rng { nullptr }; ///< Caller PRNG used when `sample == true`.
    std::vector<DFlash2SlotDist>* outDistributions { nullptr }; ///< Optional per-slot normalized draft distributions `q_s`.
};

/// @brief RadixArk DFlash2 parallel block-diffusion speculative drafter (`REQ-007-01`, `REQ-008`, `REQ-021-01`).
/// @details Runs on a single compute backend (co-located with the target model's output LM head),
///          maintains a compact `F16` sliding-window KV cache seeded from target-layer stream-mean
///          features, executes grouped dynamic causal convolutions per layer, and greedily walks
///          the low-rank predecessor/successor candidate lattice on the host.
/// @satisfies REQ-021-01
class DFlash2Drafter final {
public:
    /// @brief Pass-key restricting `std::make_unique<DFlash2Drafter>` to factory loaders (`REQ-021-01`).
    /// @satisfies REQ-021-02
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
    /// @param[in] maxContextTokens Maximum KV context capacity when sliding-window metadata is absent.
    /// @return Owned `DFlash2Drafter`, or `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<DFlash2Drafter>, herald::types::APIError> loadFromFile(
        std::string_view path,
        std::shared_ptr<compute::Backend> backend,
        std::size_t maxContextTokens = 131074U)
    {
        std::unique_ptr<DFlash2Drafter> drafter         = std::make_unique<DFlash2Drafter>(PassKey { });
        std::expected<void, herald::types::APIError> ok = drafter->initializeFromFile(path, std::move(backend), maxContextTokens);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return drafter;
    }

    /// @brief Loads a DFlash2 GGUF v3 draft model from an in-memory buffer (for synthetic tests).
    /// @param[in] buffer Read-only GGUF v3 byte span kept alive by the caller.
    /// @param[in] backend Shared compute backend co-located with the target LM head.
    /// @param[in] maxContextTokens Maximum KV context capacity when sliding-window metadata is absent.
    /// @return Owned `DFlash2Drafter`, or `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<DFlash2Drafter>, herald::types::APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<compute::Backend> backend,
        std::size_t maxContextTokens = 131074U)
    {
        std::unique_ptr<DFlash2Drafter> drafter         = std::make_unique<DFlash2Drafter>(PassKey { });
        std::expected<void, herald::types::APIError> ok = drafter->initializeFromBuffer(buffer, std::move(backend), maxContextTokens);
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

    /// @brief Host snapshot of the DFlash2 sliding-window KV cache (`REQ-021-01`).
    /// @satisfies REQ-021-01
    struct Snapshot {
        std::size_t kvLen { 0 }; ///< Active committed KV row count.
        std::size_t kvStartPos { 0 }; ///< Absolute sequence position of KV slot `0`.
        std::vector<std::vector<std::byte>> kCaches; ///< Packed `F16` K cache bytes per draft layer.
        std::vector<std::vector<std::byte>> vCaches; ///< Packed `F16` V cache bytes per draft layer.
    };

    /// @brief Returns the number of committed target tokens currently in the draft KV cache.
    /// @return Committed KV token count.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t kvLen() const noexcept { return m_kvLen; }

    /// @brief Captures a host snapshot of the active sliding-window KV cache (`REQ-021-01`).
    /// @return Populated `Snapshot` on success, or `500` `APIError`.
    /// @throws std::bad_alloc if snapshot storage fails to allocate.
    [[nodiscard]] std::expected<Snapshot, herald::types::APIError> captureSnapshot() const;

    /// @brief Restores the sliding-window KV cache from a previously captured `Snapshot` (`REQ-021-01`).
    /// @param[in] snap Snapshot previously returned by `captureSnapshot()`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> restoreSnapshot(const Snapshot& snap) noexcept;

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
    /// @satisfies REQ-021-02
    struct DeviceWeight {
        compute::BufferId id { compute::invalidBufferId }; ///< Device buffer handle.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Storage format (`Q8_0`, `F32`, `Q4_K`, etc.).
        std::size_t rows { 0 }; ///< Output rows.
        std::size_t cols { 0 }; ///< Input columns.
    };

    /// @brief Host mmap'd embedding table view for selector predecessor/successor rows.
    /// @satisfies REQ-021-01
    struct HostTableView {
        const std::byte* data { nullptr }; ///< Raw mmap pointer.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Storage format.
        std::size_t rowBytes { 0 }; ///< Bytes per vocabulary row.
        std::size_t cols { 0 }; ///< Rank (`selectorRank`).
        std::size_t rows { 0 }; ///< Vocabulary size.
    };

    /// @brief Per-layer DFlash2 weights and sliding-window KV cache buffers.
    /// @satisfies REQ-021-02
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
    /// @param[in] maxContextTokens Maximum KV context capacity when sliding-window metadata is absent.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromFile(
        std::string_view path,
        std::shared_ptr<compute::Backend> backend,
        std::size_t maxContextTokens);

    /// @brief Initialises this drafter from an in-memory GGUF buffer (`REQ-021-01`).
    /// @param[in] buffer Read-only GGUF v3 byte span.
    /// @param[in] backend Shared compute backend.
    /// @param[in] maxContextTokens Maximum KV context capacity when sliding-window metadata is absent.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<compute::Backend> backend,
        std::size_t maxContextTokens);

    /// @brief Initialises weights and scratch buffers from a parsed GGUF view (`REQ-021-01`).
    /// @param[in] view Parsed GGUF v3 file view.
    /// @param[in] backend Shared compute backend.
    /// @param[in] maxContextTokens Maximum KV context capacity when sliding-window metadata is absent.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if internal staging tables fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> initializeFromView(
        const gguf::FileView& view,
        std::shared_ptr<compute::Backend> backend,
        std::size_t maxContextTokens);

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
    /// @param[in] activeBlock Active block token count (`1 + nDraft`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftAttnQkv(
        const LayerWeights& layer,
        std::size_t activeBlock);

    /// @brief Runs RoPE, KV append, attention, and output residual for one draft layer (`REQ-021-01`).
    /// @param[in,out] layer Layer weights and KV cache.
    /// @param[in] absPos Absolute sequence position of anchor token.
    /// @param[in] attnScale Attention scaling factor.
    /// @param[in] activeBlock Active block token count (`1 + nDraft`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftAttnCore(
        LayerWeights& layer,
        std::size_t absPos,
        float attnScale,
        std::size_t activeBlock);

    /// @brief Batched host readout of selector gates and top-K draft candidates (`REQ-021-01`).
    /// @satisfies REQ-021-01
    struct DraftBatchReadout {
        std::vector<float> gates; ///< Selector gate matrix `[nDraft * selectorRank]`.
        std::vector<float> topVals; ///< Top-K logit values `[nDraft * topK]`.
        std::vector<std::uint32_t> topIds; ///< Top-K candidate token IDs `[nDraft * topK]`.
        std::size_t topK { 0 }; ///< Candidate count per slot.
    };

    /// @brief Computes draft logits, runs batched top-K selection, and downloads all readout tensors (`REQ-021-01`).
    /// @param[in] request Bundled draft block request.
    /// @param[in] nDraft Number of draft slots (`>= 1`).
    /// @param[in] activeBlock Active block token count (`1 + nDraft`).
    /// @param[out] out Populated gates and per-slot top-K candidate arrays.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if readout vectors fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> computeAndReadDraftCandidates(
        const DFlash2DraftRequest& request,
        std::size_t nDraft,
        std::size_t activeBlock,
        DraftBatchReadout& out);

    /// @brief Downloads selector gates and batched top-K candidates in one flush cycle (`REQ-021-01`).
    /// @param[in] nDraft Number of draft slots (`>= 1`).
    /// @param[in] topK Candidate count per slot.
    /// @param[out] out Populated gates and per-slot top-K candidate arrays.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if readout vectors fail to allocate.
    [[nodiscard]] std::expected<void, herald::types::APIError> downloadDraftReadout(
        std::size_t nDraft,
        std::size_t topK,
        DraftBatchReadout& out);

    /// @brief Selects draft tokens sequentially from pre-fetched selector candidates (`REQ-021-01`).
    /// @param[in] nDraft Number of draft slots (`>= 1`).
    /// @param[in] readout Pre-fetched selector gates and top-K candidates.
    /// @param[in,out] request Bundled draft request (optional `outDistributions` appended on sample).
    /// @return Vector of drafted token IDs (possibly shorter than `nDraft` if `pMin` prunes a slot).
    /// @throws std::bad_alloc if draft vector fails to allocate.
    [[nodiscard]] std::expected<std::vector<std::uint32_t>, herald::types::APIError> collectSelectedDrafts(
        std::size_t nDraft,
        const DraftBatchReadout& readout,
        const DFlash2DraftRequest& request);

    /// @brief Runs one transformer layer's attention sub-block over the parallel draft block (`REQ-021-01`).
    /// @param[in,out] layer Layer weights and KV cache.
    /// @param[in] absPos Absolute sequence position of anchor token.
    /// @param[in] attnScale Attention scaling factor.
    /// @param[in] activeBlock Active block token count (`1 + nDraft`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftAttention(
        LayerWeights& layer,
        std::size_t absPos,
        float attnScale,
        std::size_t activeBlock);

    /// @brief Runs one transformer layer's FFN sub-block over the parallel draft block (`REQ-021-01`).
    /// @param[in] layer Layer weights.
    /// @param[in] activeBlock Active block token count (`1 + nDraft`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftFfn(
        const LayerWeights& layer,
        std::size_t activeBlock);

    /// @brief Runs one transformer layer over the parallel draft block (`REQ-021-01`).
    /// @param[in,out] layer Layer weights and KV cache.
    /// @param[in] absPos Absolute sequence position of anchor token.
    /// @param[in] attnScale Attention scaling factor.
    /// @param[in] activeBlock Active block token count (`1 + nDraft`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> runDraftLayer(
        LayerWeights& layer,
        std::size_t absPos,
        float attnScale,
        std::size_t activeBlock);

    /// @brief Uploads anchor and mask token embeddings for the active draft block (`REQ-021-01`).
    /// @param[in] request Bundled draft block request.
    /// @param[in] activeBlock Active block token count (`1 + nDraft`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if host staging allocation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> prepareDraftEmbeddings(
        const DFlash2DraftRequest& request,
        std::size_t activeBlock);

    /// @brief Selects one draft token on the host from pre-fetched selector candidates (`REQ-021-01`).
    /// @param[in] slot Draft slot index `[0, nDraft)`.
    /// @param[in] prevTok Previously selected token ID.
    /// @param[in] readout Pre-fetched selector gates and top-K candidates.
    /// @param[in,out] request Bundled draft request (optional `outDistributions` appended on sample).
    /// @return Selected token ID, or `std::nullopt` when pruned by `pMin`, or `APIError`.
    /// @throws std::bad_alloc if temporary buffers fail to allocate.
    [[nodiscard]] std::expected<std::optional<std::uint32_t>, herald::types::APIError> selectDraftTokenHost(
        std::size_t slot,
        std::uint32_t prevTok,
        const DraftBatchReadout& readout,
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

    /// @brief Slices the trailing `slidingWindow` rows when an inject batch exceeds KV capacity (`REQ-021-01`).
    /// @param[in,out] concatFeaturesDev Updated to point at `m_bufTailConcat` on success.
    /// @param[in,out] count Updated to the kept tail token count.
    /// @param[in,out] startPos Updated to the absolute position of the first kept tail token.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> sliceTailFeatures(
        compute::BufferId& concatFeaturesDev,
        std::size_t& count,
        std::size_t& startPos) noexcept;
    /// @brief Ensures KV/encoder capacity and projects target features through `fc` and RMSNorm (`REQ-021-01`).
    /// @param[in] concatFeaturesDev Device buffer holding `[count, nTarget * hiddenDim]` floats.
    /// @param[in] count Number of committed target tokens (`> 0`).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> encodeTargetFeatures(
        compute::BufferId concatFeaturesDev,
        std::size_t count) noexcept;

    /// @brief Projects encoded target features into one layer's K/V cache with RoPE (`REQ-021-01`).
    /// @param[in,out] layer Target layer weights and KV cache.
    /// @param[in] count Number of committed target tokens (`> 0`).
    /// @param[in] startPos Absolute sequence position of token `0`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> injectLayerKv(
        LayerWeights& layer,
        std::size_t count,
        std::size_t startPos) noexcept;

    /// @brief Grows per-layer KV caches geometrically up to `m_maxKvCap` (`REQ-021-01`).
    /// @param[in] neededCap Minimum required KV slot capacity.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> growKvCaches(std::size_t neededCap) noexcept;

    /// @brief Ensures the lazy compaction scratch buffer can hold `keepBytes` (`REQ-021-01`).
    /// @param[in] keepBytes Required byte capacity.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureCompactBuffer(std::size_t keepBytes) noexcept;

    /// @brief Compacts per-layer KV caches in-place to retain the trailing window (`REQ-021-01`).
    /// @param[in] incoming New token count to append (excluding draft block headroom).
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> compactKvCaches(std::size_t incoming) noexcept;

    /// @brief Grows or compacts the KV cache when near capacity (`REQ-021-01`).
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
    std::size_t m_maxKvCap { 0 }; ///< Maximum KV cache slot capacity before compaction.
    std::size_t m_compactCapBytes { 0 }; ///< Allocated byte capacity of `m_bufKvCompact`.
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
    compute::BufferId m_bufBatchTopKVals { compute::invalidBufferId }; ///< `[B-1, 256]` batched top-K logit values.
    compute::BufferId m_bufBatchTopKIds { compute::invalidBufferId }; ///< `[B-1, 256]` batched top-K token IDs.
    compute::BufferId m_bufKvCompact { compute::invalidBufferId }; ///< On-device KV compaction scratch buffer.
    compute::BufferId m_bufDraftHidden { compute::invalidBufferId }; ///< `[B-1, hiddenDim]` batched draft rows.

    // Lazily sized encoder scratch (`injectTargetFeatures`).
    std::size_t m_injectCap { 0 }; ///< Current capacity in tokens.
    compute::BufferId m_bufInjG { compute::invalidBufferId }; ///< `[m_injectCap, hiddenDim]`
    compute::BufferId m_bufInjK { compute::invalidBufferId }; ///< `[m_injectCap, kvDim]`
    compute::BufferId m_bufInjV { compute::invalidBufferId }; ///< `[m_injectCap, kvDim]`
    compute::BufferId m_bufTailConcat { compute::invalidBufferId }; ///< Tail-slice buffer when `count > slidingWindow`.
    std::vector<float> m_hDraftEmb; ///< Persistent host staging for async DFlash2 block embedding upload (`REQ-021-01`).
};

} // namespace herald::runner
