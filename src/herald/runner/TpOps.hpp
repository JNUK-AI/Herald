#pragma once

// REQ-019-06, REQ-008, REQ-019-01.
#include "Qwen4ExpTpUtils.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Friend helper struct decomposing tensor-parallel execution (`REQ-019-06`).
struct TpOps {
    using DeviceSlot   = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard   = Qwen4ExpModelRunner::LayerShard;
    [[nodiscard]] static bool useFp16AllReduce(const Qwen4ExpModelRunner& runner, std::size_t batch) noexcept;

    /// @brief Descriptor for one TP `blockOut` partial download (`REQ-019-06`).
    struct TpPartialRef {
        std::size_t rank { 0U };
        std::size_t batch { 1U };
        std::size_t count { 0U };
        bool useF16 { false };
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> downloadBlockOutPartial(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const TpPartialRef& ref) noexcept;

    static void reducePartialsIntoReduced(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> uploadReducedBlockOutAsync(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t batch, std::size_t count, bool useF16) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> uploadReducedBlockOutRankAsync(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t rank, std::pair<std::size_t, std::size_t> batchCount, bool useF16) noexcept;

    static void ensureTpStaging(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16);
    [[nodiscard]] static std::expected<void, herald::types::APIError> allReduceFp16(Qwen4ExpModelRunner& runner, std::size_t count);
    [[nodiscard]] static std::expected<void, herald::types::APIError> allReduceFp32(Qwen4ExpModelRunner& runner, std::size_t batch, std::size_t count);
    [[nodiscard]] static std::expected<void, compute::ErrorCode> dispatchFusedShardSwiGlu(compute::Backend& backend, gguf::TensorType type, const compute::FusedSwiGluParams& params) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryFusedSharedShard(DeviceSlot& dev, const LayerShard& shard, std::size_t localShFfn, std::size_t hidden) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runUnfusedMoeShard(DeviceSlot& dev, const LayerWeights& layer, const LayerShard& shard, std::pair<std::size_t, std::size_t> dims, std::size_t topK) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchMoeGrouped(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, const LayerShard& shard, std::size_t active) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchMoeSingle(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, const LayerShard& shard, std::size_t active) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchMoeDispatch(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, const LayerShard& shard, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> broadcastHostResidual(Qwen4ExpModelRunner& runner, const std::vector<float>& hostBuf, bool isBatch, std::size_t skipRank = std::numeric_limits<std::size_t>::max());
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectSingleRecurrentRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh, std::size_t localConvDim) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runRecurrentRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionCoreRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh, std::size_t position, float attnScale) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh, std::size_t position, float attnScale) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectBatchRecurrentRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerShard& sh, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchRecurrentRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttentionCoreRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh, std::pair<std::size_t, std::size_t> posBatch, float attnScale) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttentionRank(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh, std::pair<std::size_t, std::size_t> posBatch, float attnScale) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runPleSingleTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, std::uint32_t tokenId, bool normReady);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runPleBatchTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, std::span<const std::uint32_t> tokens, bool normReady);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> flushPendingFfnBeforePle(Qwen4ExpModelRunner& runner, std::size_t batch, bool pendingFfn);
    [[nodiscard]] static bool shouldTapDflashTp(const Qwen4ExpModelRunner& runner, std::size_t rank, std::size_t il) noexcept;

    /// @brief Context bundle for single-token TP barrier helpers (`REQ-019-06`, `REQ-021-02`).
    struct TpLayerCtx {
        std::size_t il { 0U };
        std::size_t position { 0U };
        bool normReady { false };
        bool pendingFfn { false };
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSingleAttnBarrierTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, const TpLayerCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSingleFfnBarrierTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, std::size_t count);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runSingleLayerTp(Qwen4ExpModelRunner& runner, std::size_t il, std::uint32_t tokenId, std::size_t position, bool pendingFfn);

    /// @brief Context bundle for batched TP barrier helpers (`REQ-019-06`, `REQ-021-02`).
    struct TpBatchLayerCtx {
        std::size_t il { 0U };
        std::span<const std::uint32_t> tokens { };
        std::size_t startPos { 0U };
        bool normReady { false };
        bool pendingFfn { false };
        bool useF16 { false };
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttnBarrierTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, const TpBatchLayerCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchFfnBarrierTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, const TpBatchLayerCtx& ctx);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runBatchLayerTp(Qwen4ExpModelRunner& runner, std::size_t il, std::span<const std::uint32_t> tokens, std::size_t startPos, bool pendingFfn);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertShard(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerShard& shard) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> prepareTpBatchResiduals(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> applyPendingFfnSingle(Qwen4ExpModelRunner& runner, std::size_t rank, bool computeLogits) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> flushAndProjectTpSingle(Qwen4ExpModelRunner& runner, bool computeLogits, bool pendingFfn);
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeTpSingleOutput(Qwen4ExpModelRunner& runner, std::uint32_t tokenId, std::size_t position, bool computeLogits, bool pendingFfn);
    [[nodiscard]] static std::expected<void, herald::types::APIError> carryTpBatchMtpState(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens, std::size_t startPos);
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeTpBatchOutput(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens, std::size_t startPos, bool computeLogits, bool pendingFfn);
};
/// @endcond

} // namespace herald::runner
