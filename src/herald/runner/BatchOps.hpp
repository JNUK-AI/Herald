#pragma once

// REQ-019-05, REQ-008, REQ-019-01.
#include "Qwen4ExpBatchUtils.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Friend helper struct decomposing batched prefill execution (`REQ-019-05`).
struct BatchOps {
    using DeviceSlot   = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using PleKeyVal    = std::pair<float*, const float*>;

    /// @brief Buffer triplet for host CPU MoE fallback (`REQ-019-05`).
    struct HostMoeTokenBufs {
        const float* mixed { nullptr }; ///< Mixed hidden vector `[hiddenDim]`.
        const float* shOut { nullptr }; ///< Shared expert output `[hiddenDim]`.
        float* blkOut { nullptr }; ///< Output accumulator `[hiddenDim]`.
    };

    /// @brief Derived buffer dimensions for `ensureBatchBuffers` (`REQ-019-05`).
    struct BatchBufDims {
        std::size_t batchCap { 1 };
        std::size_t hcDim { 0 };
        std::size_t effSsmV { 0 };
        std::size_t effQHeads { 0 };
        std::size_t effKvHeads { 0 };
        std::size_t effExpFfn { 0 };
        std::size_t effShFfn { 0 };
        std::size_t convDim { 0 };
        std::size_t valDim { 0 };
        std::size_t qDim { 0 };
        std::size_t kvDim { 0 };
        std::size_t pleTotalDim { 0 };
    };
    [[nodiscard]] static BatchBufDims computeBatchDims(const Qwen4ExpModelRunner& runner) noexcept;

    /// @brief Allocates a table of `(elemCount, targetBuf)` F32 batch scratch buffers (`REQ-019-05`).
    template <std::size_t N>
    [[nodiscard]] static bool allocF32Table(compute::Backend& bk, const std::array<std::pair<std::size_t, compute::BufferId*>, N>& specs) noexcept
    {
        return std::all_of(specs.begin(), specs.end(), [&bk](const std::pair<std::size_t, compute::BufferId*>& s) noexcept {
            return allocF32IfInvalid(bk, s.first, *s.second);
        });
    }
    [[nodiscard]] static bool deviceNeedsBatchMoeUp(const Qwen4ExpModelRunner& runner, const DeviceSlot& dev) noexcept;
    [[nodiscard]] static bool deviceNeedsFusedQkvGate(const Qwen4ExpModelRunner& runner, const DeviceSlot& dev) noexcept;
    [[nodiscard]] static bool allocCoreBatchBufs(const Qwen4ExpConfig& c, DeviceSlot& dev, const BatchBufDims& d, bool needsMoeUp) noexcept;
    [[nodiscard]] static bool allocLayerBatchBufs(DeviceSlot& dev, const BatchBufDims& d, bool needsFusedQkvGate) noexcept;
    [[nodiscard]] static bool allocBatchIndexBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, std::size_t b) noexcept;
    [[nodiscard]] static bool allocAuxBatchBufs(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const BatchBufDims& d, bool needsPle) noexcept;
    [[nodiscard]] static bool allocPleBatchBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, const BatchBufDims& d) noexcept;
    [[nodiscard]] static bool allocQsaBatchBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, std::size_t b) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> gatherPleRow(const Qwen4ExpModelRunner& runner, const std::array<std::uint64_t, 8>& ctx, float* embOut) noexcept;

    static void applyPleBatchHostStep(Qwen4ExpModelRunner& runner, LayerWeights& layer, float* resHc, const PleKeyVal& keyVal) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeGroupedDevice(const Qwen4ExpConfig& c, DeviceSlot& dev, const LayerWeights& layer, std::size_t active) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDirectDevice(const Qwen4ExpConfig& c, DeviceSlot& dev, const LayerWeights& layer, std::size_t active, bool useTiered) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDirectUnfused(const Qwen4ExpConfig& c, DeviceSlot& dev, const LayerWeights& layer, std::size_t active, bool useTiered) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeBatchDevice(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertBatch(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, std::size_t batch) noexcept;

    static void combineHostMoeOutputs(const Qwen4ExpModelRunner& runner, const LayerWeights& layer, const HostMoeTokenBufs& bufs, const TopKWeights& topWeights) noexcept;

    static void runHostMoeToken(Qwen4ExpModelRunner& runner, const LayerWeights& layer, const float* mixed, const float* shOut, float* blkOut) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectBatchRecurrent(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchRecurrent(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::size_t batch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttnCore(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, PosBatch posBatch) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttention(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, PosBatch posBatch) noexcept;
    /// @brief Tracks one in-flight asynchronous SDMA lookahead copy of a cold MoE layer (`REQ-019-38`).
    /// @satisfies REQ-019-38
    struct ColdMoePrefetch {
        std::size_t stagedLayer { std::numeric_limits<std::size_t>::max() }; ///< Layer index being prefetched into slot 0, or `max()`.
        std::array<compute::FenceId, 3> copyFences { compute::invalidFenceId, compute::invalidFenceId, compute::invalidFenceId }; ///< Gate, up, and optional down SDMA transfer fences.
        compute::FenceId readyFence { compute::invalidFenceId }; ///< Compute fence gating overwrite of slot 0.
        bool stageDown { false }; ///< True when `stageDown[0]` is staged alongside gate and up.
    };

    /// @brief Releases all active fences stored in `pf` and resets `stagedLayer` (`REQ-019-38`).
    static void releaseColdPrefetch(compute::Backend& bk, ColdMoePrefetch& pf) noexcept;
    [[nodiscard]] static bool queryColdTripletSizes(const compute::Backend& bk, const LayerWeights& layer, std::array<std::size_t, 3>& outSizes) noexcept;
    [[nodiscard]] static std::array<std::size_t, 3> maxColdSlotSizes(const Qwen4ExpModelRunner& runner, const DeviceSlot& dev, const std::array<std::size_t, 3>& minSizes) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runWithSlot0Experts(Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::size_t batch, bool stageDown);
    static void scheduleNextColdPrefetch(Qwen4ExpModelRunner& runner, DeviceSlot& dev, DimPair range, std::size_t batch, ColdMoePrefetch& pf) noexcept;
    [[nodiscard]] static bool canStageColdMoe(const DeviceSlot& dev, const LayerWeights& layer, std::size_t batch) noexcept;
    [[nodiscard]] static bool ensureSingleColdSlot(DeviceSlot& dev, const LayerWeights& layer, const std::array<std::size_t, 3>& sizes, bool& outStageDown) noexcept;
    static void prefetchNextColdMoe(Qwen4ExpModelRunner& runner, DeviceSlot& dev, DimPair range, std::size_t batch, ColdMoePrefetch& pf) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> dispatchStagedMoeSwap(Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, const std::array<std::size_t, 3>& sizes, std::pair<std::size_t, bool> batchAndDown);
    [[nodiscard]] static std::size_t findPreUploadPle(const std::vector<LayerWeights>& layers, DimPair range, std::size_t targetDev) noexcept;

    /// @brief Bundled arguments for `runBatchPleIfPresent` (`REQ-019-05`, `CC-002`).
    struct PleBatchArgs {
        std::span<const std::uint32_t> tokens; ///< Current batch token IDs.
        std::span<const std::uint32_t> prior; ///< Prior history token IDs.
        bool preUp { false }; ///< Whether PLE rows are pre-uploaded.
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchPleIfPresent(Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, const PleBatchArgs& args);

    /// @brief Executes one batched layer step (PLE + HC + Attn/GDN + FFN + fuse) (`REQ-019-05`).
    struct BatchLayerCtx {
        std::span<const std::uint32_t> tokens;
        std::span<const std::uint32_t> prior;
        std::size_t startPos { 0 };
        std::size_t prePle { 0 };
        std::size_t layerEnd { 0 };
        bool allowStagedMoe { false };
        bool normReady { false };
        ColdMoePrefetch prefetch { };
    };
    [[nodiscard]] static std::expected<bool, herald::types::APIError> consumeOrStageColdMoe(Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, DimPair ilBatch, BatchLayerCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runOneBatchLayer(Qwen4ExpModelRunner& runner, std::size_t il, BatchLayerCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchLayerFfnAndFuse(Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t il, BatchLayerCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> carryBatchMtpState(Qwen4ExpModelRunner& runner, DeviceSlot& outDev, std::span<const std::uint32_t> tokens, std::size_t startPos);
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeBatchOutput(Qwen4ExpModelRunner& runner, DeviceSlot& outDev, std::span<const std::uint32_t> tokens, std::size_t startPos, std::pair<bool, bool> flags);
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedInto(const Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens, std::span<float> dst) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferToOutputDevice(Qwen4ExpModelRunner& runner, std::size_t srcDev, std::size_t batch, bool computeLogits);
    [[nodiscard]] static std::expected<void, herald::types::APIError> preUploadPleIfUnique(Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::span<const std::uint32_t> tokens, std::span<const std::uint32_t> prior, std::size_t prePle);
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectAndDownloadPleBatch(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, std::span<const std::uint32_t> tokens);
    [[nodiscard]] static std::expected<void, herald::types::APIError> ensureAllDeviceBatchBuffers(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> handoffBatchDevice(Qwen4ExpModelRunner& runner, std::size_t srcDev, std::size_t dstDev) noexcept;
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> runAllBatchLayers(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens, std::size_t startPos, std::size_t curDev, std::size_t prePle);
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> prepareAndRunBatchLayers(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens, std::size_t startPos);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchLayerLoop(Qwen4ExpModelRunner& runner, std::size_t layerBegin, BatchLayerCtx& ctx, DeviceSlot& dev);
};
/// @endcond

} // namespace herald::runner
