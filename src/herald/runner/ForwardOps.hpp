#pragma once

// REQ-019-04, REQ-008, REQ-019-01.
#include "Qwen4ExpForwardUtils.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Friend helper namespace struct decomposing single-token forward execution (`REQ-019-04`).
struct ForwardOps {
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectVocabulary(Qwen4ExpModelRunner& runner);
    using DeviceSlot   = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using DeviceWeight = Qwen4ExpModelRunner::DeviceWeight;
    [[nodiscard]] static std::expected<void, herald::types::APIError> lookupPleRows(Qwen4ExpModelRunner& runner, std::uint32_t tokenId);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeExperts(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeFused(DeviceSlot& dev, const LayerWeights& layer, bool useTiered, const Qwen4ExpConfig& cfg) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeUnfused(DeviceSlot& dev, const LayerWeights& layer, bool useTiered, const Qwen4ExpConfig& cfg) noexcept;
    [[nodiscard]] static std::expected<void, compute::ErrorCode> dispatchFusedSwiGlu(compute::Backend& backend, gguf::TensorType type, const compute::FusedSwiGluParams& params) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryFusedSharedSwiGlu(DeviceSlot& dev, const LayerWeights& layer, std::size_t sharedFf, std::size_t hidden) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDevice(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertUnfused(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, std::size_t shFf) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeHostFallback(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer);

    static void dispatchHostExperts(Qwen4ExpModelRunner& runner, const LayerWeights& layer, const TopKIds& topIds, std::size_t topK, DimPair dims) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> combineHostMoeAndShared(Qwen4ExpModelRunner& runner, DeviceSlot& dev, const LayerWeights& layer, const std::array<float, 16>& topWeights, std::size_t topK) noexcept;
    [[nodiscard]] static std::size_t findPreUploadedPleLayer(const std::vector<LayerWeights>& layers, std::size_t curDev) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectSingleRecurrent(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::size_t convDim) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runRecurrentSublayer(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionCore(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::size_t position, float attnScale) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionSublayer(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::size_t position, float attnScale) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> injectResidualAndMaybeNorm(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t il, std::size_t curDev, bool computeLogits) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferResidual(Qwen4ExpModelRunner& runner, std::size_t srcDev, std::size_t dstDev) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runLayerPleIfPresent(Qwen4ExpModelRunner& runner, DeviceSlot& dev, LayerWeights& layer, std::uint32_t tokenId, bool preUploaded);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prepareSingleLayer(Qwen4ExpModelRunner& runner, DeviceSlot& dev, std::size_t il, std::uint32_t tokenId, std::pair<bool, bool> preUpAndNorm);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSingleLayerStep(Qwen4ExpModelRunner& runner, std::size_t il, std::uint32_t tokenId, std::size_t position, std::pair<std::size_t, std::size_t>& statePair);
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> embedAndUploadToken(Qwen4ExpModelRunner& runner, std::uint32_t tokenId, std::size_t curDev);
    /// @brief Check whether the first layer can cover the positional reads.
    /// @details REQ-019-31 relies on the first submission under OpenCL 1.2 §5.13.
    /// @param[in] layers Ordered layer assignments.
    /// @param[in] candidate Unique device embedding layer or the layer count.
    /// @param[in] positionalReads True for file-backed positional reads.
    /// @return True for an independent predecessor on the same queue.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-31
    [[nodiscard]] static bool shouldDeferPle(std::span<const LayerWeights> layers, std::size_t candidate, bool positionalReads) noexcept;
    /// @brief Check the periodic submission after one layer.
    /// @details REQ-019-24. OpenCL 1.2 §5.13 makes a blocking handoff read flush the source queue.
    /// @param[in] layers Ordered device assignments.
    /// @param[in] layer Global layer index.
    /// @param[in] localIndex Zero-based index within the current stage.
    /// @return True if the scheduled flush is still necessary.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-24
    [[nodiscard]] static bool shouldFlushLayer(std::span<const LayerWeights> layers, std::size_t layer, std::size_t localIndex) noexcept;
    [[nodiscard]] static std::expected<std::pair<std::size_t, bool>, herald::types::APIError> runAllSingleLayers(Qwen4ExpModelRunner& runner, std::uint32_t tokenId, std::size_t position, std::size_t curDev, std::pair<std::size_t, std::size_t>& statePair);
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeForwardOutput(Qwen4ExpModelRunner& runner, std::uint32_t tokenId, std::size_t position, bool computeLogits, bool normReady);
};
/// @endcond

} // namespace herald::runner
