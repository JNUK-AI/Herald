#pragma once

// REQ-020-02, REQ-021-02, REQ-008, REQ-019-01.
#include "Qwen4ExpSpecUtils.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Friend helper struct decomposing speculative verification and MTP (`REQ-020-02`, `REQ-021-02`).
struct SpecOps {
    using DeviceSlot    = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights  = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard    = Qwen4ExpModelRunner::LayerShard;
    using DeviceWeight  = Qwen4ExpModelRunner::DeviceWeight;
    using MtpBlock      = Qwen4ExpModelRunner::MtpBlock;
    using MtpArgsAndEmb = std::pair<const Qwen4ExpModelRunner::MtpForwardArgs*, const std::vector<float>*>;
    [[nodiscard]] static ConvSsmBytes computeRecurrentBytes(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedBatchTokens(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens);
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferBatchResidual(Qwen4ExpModelRunner& runner, std::size_t srcDev, std::size_t dstDev) noexcept;

    /// @brief Shared projection bundle for PP/TP speculative recurrent verification (`REQ-020-02`).
    struct VerifyRecurrentWeights {
        const DeviceWeight* attnQkvGate { nullptr };
        const DeviceWeight* attnQkv { nullptr };
        const DeviceWeight* attnGate { nullptr };
        const DeviceWeight* ssmBetaAlpha { nullptr };
        std::size_t ssmG { 0 };
        std::size_t ssmV { 0 };
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectVerifyRecurrent(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const VerifyRecurrentWeights& w, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyRecurrentPp(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::size_t batch) noexcept;

    /// @brief Resolved attention handles for PP or TP verify (`REQ-020-02`).
    struct VerifyAttnView {
        std::size_t qHeads { 0 };
        std::size_t kvHeads { 0 };
        const DeviceWeight* wQ { nullptr };
        const DeviceWeight* wK { nullptr };
        const DeviceWeight* wV { nullptr };
        const DeviceWeight* wO { nullptr };
        const DeviceWeight* wQN { nullptr };
        const DeviceWeight* wKN { nullptr };
        const DeviceWeight* idxKProj { nullptr };
        const DeviceWeight* idxQProj { nullptr };
        const DeviceWeight* idxKNorm { nullptr };
        const DeviceWeight* idxQNorm { nullptr };
        compute::BufferId kC { compute::invalidBufferId };
        compute::BufferId vC { compute::invalidBufferId };
        compute::BufferId ring { compute::invalidBufferId };
        compute::BufferId pool { compute::invalidBufferId };
        bool hasQsa { false };
    };
    [[nodiscard]] static VerifyAttnView resolveVerifyAttnView(const Qwen4ExpModelRunner& runner, const LayerWeights& layer, const LayerShard* sh) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttnCore(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const VerifyAttnView& v, PosBatch posBatch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttention(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, const LayerShard* sh, PosBatch posBatch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyRecurrentTp(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerShard& sh, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prepareVerifyLayerPp(Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t il, std::span<const std::uint32_t> tokens, bool normReady);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> finishVerifyLayerPp(Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t il, std::size_t batch);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyLayerPp(Qwen4ExpModelRunner& runner, std::size_t il, std::span<const std::uint32_t> tokens, std::size_t startPos, bool normReady);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyPlePp(Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::span<const std::uint32_t> tokens);
    [[nodiscard]] static std::expected<void, herald::types::APIError> computeVerifyLogitsPp(const Qwen4ExpModelRunner& runner, DeviceSlot& outDev, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyPleAndBroadcastTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, std::span<const std::uint32_t> tokens, bool normReady);
    [[nodiscard]] static bool useVerifyFp16AllReduce(const Qwen4ExpModelRunner& runner, std::size_t batch) noexcept;

    static void ensureVerifyTpStaging(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16);
    [[nodiscard]] static std::expected<void, herald::types::APIError> downloadVerifyPartial(Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t rank, std::size_t count, bool useF16) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> uploadVerifyReducedAsync(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t rank, std::size_t count, bool useF16) noexcept;

    static void reduceVerifyPartials(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) noexcept;

    /// @brief Context bundle for TP speculative verify barrier helpers (`REQ-019-06`, `REQ-020-02`).
    struct VerifyLayerCtx {
        std::size_t il { 0U };
        std::span<const std::uint32_t> tokens { };
        std::size_t startPos { 0U };
        bool normReady { false };
        bool pendingFfn { false };
        bool useF16 { false };
    };
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prepareVerifyPleTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, std::span<const std::uint32_t> tokens, bool pendingFfn, bool useF16);
    [[nodiscard]] static bool shouldTapDflashVerify(const Qwen4ExpModelRunner& runner, std::size_t rank, std::size_t il) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttnBarrierTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, const VerifyLayerCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyFfnBarrierTp(Qwen4ExpModelRunner& runner, LayerWeights& layer, const VerifyLayerCtx& ctx);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyLayerTp(Qwen4ExpModelRunner& runner, std::size_t il, std::span<const std::uint32_t> tokens, std::size_t startPos, bool pendingFfn);
    [[nodiscard]] static std::expected<void, herald::types::APIError> computeVerifyLogitsTp(Qwen4ExpModelRunner& runner, std::size_t batch, bool pendingFfn);

    /// @brief Resolved MTP projection weights for PP or TP execution (`REQ-019-01`, `REQ-020-02`).
    struct MtpProjView {
        const LayerShard* sh { nullptr };
        compute::BufferId eNormW { compute::invalidBufferId };
        compute::BufferId hNormW { compute::invalidBufferId };
        const DeviceWeight* ehProjW { nullptr };
        HeadCounts heads { 0, 0 };
    };
    [[nodiscard]] static MtpProjView resolveMtpProjView(const Qwen4ExpModelRunner& runner, const MtpBlock& mtp, std::size_t rank) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleAttn(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const MtpBlock& mtp, std::size_t rank, const MtpArgsAndEmb& ctx) noexcept;

    /// @brief Bundle for MTP core attention parameters (`REQ-019-01`, `REQ-020-02`).
    struct MtpCorePos {
        HeadCounts heads;
        std::size_t kvPos { 0 };
        std::size_t ropePos { 0 };
        std::size_t batch { 1 };
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectMtpSingleQkv(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const VerifyAttnView& v, const LayerWeights& layer, const LayerShard* sh) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleCore(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, const LayerShard* sh, const MtpCorePos& pos) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchAttn(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const MtpBlock& mtp, std::size_t rank, const MtpArgsAndEmb& ctx) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectMtpBatchQkv(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const VerifyAttnView& v, const Qwen4ExpModelRunner::HcMixWeights& mixW, std::size_t batch) noexcept;
    [[nodiscard]] static Qwen4ExpModelRunner::HcMixWeights resolveMtpMixWeights(const LayerWeights& layer, const LayerShard* sh) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchCore(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, const LayerShard* sh, const MtpCorePos& pos) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleTail(Qwen4ExpModelRunner& runner, MtpBlock& mtp, bool computeLogits);
    [[nodiscard]] static std::expected<void, herald::types::APIError> finishMtpSingleTailTp(Qwen4ExpModelRunner& runner, MtpBlock& mtp, std::size_t hcBytes, bool computeLogits);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleTailTp(Qwen4ExpModelRunner& runner, MtpBlock& mtp, std::size_t hcBytes, bool computeLogits);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchTail(Qwen4ExpModelRunner& runner, MtpBlock& mtp, std::size_t batch, bool computeLogits);
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocPlePrevRings(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> restorePleLayerOnDevice(Qwen4ExpModelRunner& runner, LayerWeights& layer, std::size_t accepted) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocTpVerifyLogitBuffers(Qwen4ExpModelRunner& runner);
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocAllSpecSnapshots(Qwen4ExpModelRunner& runner, ConvSsmBytes bytes, std::size_t neededSnaps);
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocTpSpecLayerSnaps(Qwen4ExpModelRunner& runner, ConvSsmBytes bytes, std::size_t neededSnaps);
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreRecurrentSpecSnaps(Qwen4ExpModelRunner& runner, std::size_t accepted, ConvSsmBytes bytes) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> ensurePpBatchBuffers(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> ensureMtpBatchBuffers(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedMtpTokens(const Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens, std::vector<float>& embHost);
    [[nodiscard]] static bool isInvalidSpecBatch(std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> runAllVerifyLayersPp(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens, std::size_t startPos, std::size_t curDev);
    [[nodiscard]] static std::expected<void, herald::types::APIError> finishMtpBatchTailTp(Qwen4ExpModelRunner& runner, MtpBlock& mtp, PosBatch offBatch, bool computeLogits);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchTailTp(Qwen4ExpModelRunner& runner, MtpBlock& mtp, PosBatch offBatch, bool computeLogits);
    [[nodiscard]] static std::expected<void, herald::types::APIError> prepareVerifyKvAndSnaps(Qwen4ExpModelRunner& runner, std::size_t startPos, std::size_t batch) noexcept;
};
/// @endcond

} // namespace herald::runner
