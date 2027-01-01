#pragma once

// REQ-019-03, REQ-008, REQ-019-01, REQ-021-02.
#include "Qwen4ExpStateUtils.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Friend helper struct decomposing state reset, snapshots, and KV growth (`REQ-019-03`).
struct StateOps {
    using DeviceSlot     = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights   = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard     = Qwen4ExpModelRunner::LayerShard;
    using PrefixSnapshot = Qwen4ExpModelRunner::PrefixSnapshot;

    /// @brief Staged snapshot vectors committed atomically after all D2H transfers succeed (`REQ-019-03`).
    struct CaptureStaging {
        std::vector<std::vector<std::byte>> convStates;
        std::vector<std::vector<std::byte>> ssmStates;
        std::vector<std::vector<float>> pleHistories;
        std::vector<std::vector<std::byte>> kCaches;
        std::vector<std::vector<std::byte>> vCaches;
        std::vector<std::vector<std::byte>> qsaRawRings;
        std::vector<std::vector<std::byte>> qsaPoolCaches;
        std::vector<std::vector<std::byte>> mtpKCaches;
        std::vector<std::vector<std::byte>> mtpVCaches;
        std::vector<float> mtpLastHidden;
        std::optional<DFlash2Drafter::Snapshot> dflashSnap;
        std::vector<float> ssmTmp;
        bool isSystemCheckpoint { false };
    };

    /// @brief Dimensions controlling snapshot capture/restore (`REQ-019-03`).
    struct SnapshotDims {
        std::size_t seqLen { 0 };
        std::size_t parentLen { 0 };
        std::size_t convBytes { 0 };
        std::size_t ssmElems { 0 };
        std::size_t kvRowBytes { 0 };
        bool useParent { false };
        bool packF16 { true };
    };
    [[nodiscard]] static SnapshotDims computeDims(const Qwen4ExpModelRunner& runner, std::size_t seqLen, std::size_t parentLen, bool useParent) noexcept;

    static void ensureSnapF16Buffer(DeviceSlot& snapDev, std::size_t ssmElems) noexcept;
    [[nodiscard]] static std::size_t findDeviceSlotIdx(const Qwen4ExpModelRunner& runner, const compute::Backend& backend) noexcept;

    /// @brief Pre-assigned snapshot slot offsets for one trunk layer (`REQ-019-03`).
    struct LayerCaptureSlots {
        std::size_t recIdx { 0 };
        std::size_t attnIdx { 0 };
        std::size_t pleIdx { 0 };
        std::size_t qsaIdx { 0 };
    };

    /// @brief Per-thread capture context indexing pre-sized `CaptureStaging` slots (`REQ-019-03`).
    struct CaptureWorkCtx {
        const SnapshotDims* dims { nullptr };
        CaptureStaging* staging { nullptr };
        std::vector<float>* ssmTmp { nullptr };
        LayerCaptureSlots cur { };
    };

    static void prepareCaptureStaging(Qwen4ExpModelRunner& runner, CaptureStaging& staging, std::vector<LayerCaptureSlots>& slots);

    static void recycleCaptureScratch(Qwen4ExpModelRunner& runner, CaptureStaging& staging) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureSsmState(Qwen4ExpModelRunner& runner, const compute::Backend& backend, compute::BufferId ssmSt, CaptureWorkCtx& work);
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureOneSlot(Qwen4ExpModelRunner& runner, const compute::Backend& backend, bool isRecurrent, const std::array<compute::BufferId, 4>& bufs, CaptureWorkCtx& work);
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureQsaSlot(const Qwen4ExpModelRunner& runner, const compute::Backend& backend, std::pair<compute::BufferId, compute::BufferId> bufs, CaptureWorkCtx& work);
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureTrunkLayer(Qwen4ExpModelRunner& runner, LayerWeights& layer, CaptureWorkCtx& work);
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureLayerQsa(const Qwen4ExpModelRunner& runner, const LayerWeights& layer, CaptureWorkCtx& work);
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureDeviceLayers(Qwen4ExpModelRunner& runner, const std::vector<LayerCaptureSlots>& slots, CaptureWorkCtx& work, std::size_t devFilter);
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureAllTrunkLayers(Qwen4ExpModelRunner& runner, const SnapshotDims& dims, CaptureStaging& staging);
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureMtpState(Qwen4ExpModelRunner& runner, const SnapshotDims& dims, CaptureStaging& staging);
    [[nodiscard]] static std::size_t computeSnapBytes(const PrefixSnapshot& s) noexcept;
    [[nodiscard]] static std::pair<bool, std::size_t> findSnapshotOrParentIdx(const Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> prefixTokens) noexcept;
    [[nodiscard]] static bool shouldExtendInPlace(bool hasParent, std::size_t parentLen, std::size_t cacheSize, std::size_t cacheSlots, bool parentIsSystem = false) noexcept;

    static void commitSnapshot(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> prefixTokens, PrefixSnapshot* parent, bool extendInPlace, CaptureStaging& staging);

    static void appendDeltaLists(PrefixSnapshot& parent, const CaptureStaging& staging);

    static void populateSnapCaches(PrefixSnapshot& snap, const PrefixSnapshot* parent, CaptureStaging& staging);
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreSsmState(Qwen4ExpModelRunner& runner, compute::Backend& backend, compute::BufferId ssmSt, const std::vector<std::byte>& packed, std::vector<float>& ssmTmp);

    /// @brief Context bundle for `restoreOneSlot` (`REQ-019-03`).
    struct RestoreSlotCtx {
        const PrefixSnapshot* snap { nullptr }; ///< Source snapshot being restored.
        std::vector<float>* ssmTmp { nullptr }; ///< Reusable host FP32 staging vector.
        std::array<std::size_t, 2> cursors { 0, 0 }; ///< `[recIdx, attnIdx]` cursors.
        bool skipAppendOnly { false }; ///< Skip append-only KV upload when prefix-live.
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreOneSlot(Qwen4ExpModelRunner& runner, compute::Backend& backend, bool isRecurrent, const std::array<compute::BufferId, 4>& bufs, RestoreSlotCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreQsaCaches(Qwen4ExpModelRunner& runner, const PrefixSnapshot& snap, bool skipAppendOnly) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreQsaOne(compute::Backend& backend, std::pair<compute::BufferId, compute::BufferId> bufs, const PrefixSnapshot& snap, std::size_t qIdx, bool skipAppendOnly) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreMtpState(Qwen4ExpModelRunner& runner, const PrefixSnapshot& snap, bool skipAppendOnly) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> growKvBuffers(const Qwen4ExpModelRunner& runner, compute::Backend& devB, std::pair<compute::BufferId*, compute::BufferId*> bufs, std::size_t oldCap, std::pair<std::size_t, std::size_t> newCapRowBytes) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> growLayerKv(Qwen4ExpModelRunner& runner, LayerWeights& layer, std::size_t newCap, std::size_t kvRowBytes) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> growTpKvCaches(Qwen4ExpModelRunner& runner, std::size_t requiredTokens, std::size_t kvRowBytes, std::size_t growStep) noexcept;

    static void resetTpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept;

    static void resetPpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept;
    [[nodiscard]] static bool allDflashTargetsOnOutputDev(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> copyDflashTapOnDevice(DeviceSlot& dev, std::size_t batch, std::size_t nTarget, std::size_t hidden, std::size_t slotOff) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreOneLayerState(Qwen4ExpModelRunner& runner, LayerWeights& layer, RestoreSlotCtx& ctx, std::size_t& pleIdx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> tapDflashOnDevice(Qwen4ExpModelRunner& runner, DeviceSlot& dev, compute::BufferId resHcBuf, std::size_t batch, std::size_t slotOff) noexcept;
    [[nodiscard]] static bool canTapDflashOnDevice(const Qwen4ExpModelRunner& runner, const DeviceSlot& dev, std::size_t batch) noexcept;
};
/// @endcond

} // namespace herald::runner
