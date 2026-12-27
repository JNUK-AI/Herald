// REQ-019-04, REQ-008, REQ-019-01.
#include "ForwardOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Looks up and dequantizes PLE n-gram rows into `runner.m_hPleEmb` (`REQ-019-04`).
/// @param[in,out] runner Target runner instance.
/// @param[in] tokenId Current token ID.
/// @return Empty expected on success, or `APIError`.
/// @throws std::bad_alloc if error formatting allocates.
auto ForwardOps::lookupPleRows(
    Qwen4ExpModelRunner& runner,
    std::uint32_t tokenId) -> std::expected<void, herald::types::APIError>
{
    const std::size_t nGram                = runner.m_config.pleNgramSize;
    const std::size_t perGram              = runner.m_config.pleHeadsPerNgram;
    const std::size_t headDim              = runner.m_config.pleEmbedDim;
    const std::array<std::uint64_t, 8> ctx = buildPleContext(runner.m_tokHistory, tokenId, nGram, runner.m_config.pleEosTokenId);
    for (std::size_t n = 2; n <= nGram; ++n) {
        std::uint64_t mixed = ctx[0] * runner.m_config.pleMultipliers[0];
        for (std::size_t j = 1; j < n; ++j) {
            mixed ^= ctx[j] * runner.m_config.pleMultipliers[j];
        }
        const std::size_t baseHead = (n - 2) * perGram;
        for (std::size_t g = 0; g < perGram; ++g) {
            const std::size_t hi    = baseHead + g;
            const std::uint64_t row = (mixed % runner.m_config.pleHeadVocabSizes[hi]) + runner.m_config.pleHeadOffsets[hi];
            if (row >= runner.m_pleTable.ne1) {
                return std::unexpected(detail::runnerError("PLE row index out of range", "invalid_ple_row"));
            }
            if (!runner.dequantizePleRow(row, headDim, runner.m_hPleEmb.data() + hi * headDim)) {
                return std::unexpected(detail::runnerError("Unsupported or unreadable PLE table row", "unsupported_type"));
            }
        }
    }
    return { };
}

/// @brief Runs fused or fallback device SwiGLU for the routed MoE experts (`REQ-019-04`).
/// @param[in] runner Owning runner.
/// @param[in,out] dev Owning device slot.
/// @param[in] layer Owning layer.
/// @return Empty expected on success, or `APIError`.
/// @throws None (noexcept).
auto ForwardOps::runDeviceMoeExperts(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t topK                          = runner.m_config.expertUsedCount;
    const std::size_t hidden                        = runner.m_config.hiddenDim;
    const std::size_t ff                            = runner.m_config.expertFfnDim;
    const bool useTiered                            = (layer.expertRemapDev != compute::invalidBufferId);
    const bool canFuse                              = supportsFusedMoeSwiGlu(layer.gateExps.type, layer.upExps.type);
    std::expected<void, herald::types::APIError> ok = canFuse
        ? runDeviceMoeFused(dev, layer, useTiered, runner.m_config)
        : runDeviceMoeUnfused(dev, layer, useTiered, runner.m_config);
    if (!ok) {
        return ok;
    }
    return useTiered
        ? detail::wrapCompute(dev.backend->moeMatVecTiered({ dev.bufMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true }))
        : detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true }));
}

/// @brief Runs fused `moeFusedSwiGlu` (tiered or resident) (`REQ-019-04`).
auto ForwardOps::runDeviceMoeFused(
    DeviceSlot& dev,
    const LayerWeights& layer,
    bool useTiered,
    const Qwen4ExpConfig& cfg) noexcept -> std::expected<void, herald::types::APIError>
{
    return useTiered
        ? detail::wrapCompute(dev.backend->moeFusedSwiGluTiered({ dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, cfg.expertFfnDim, cfg.hiddenDim, cfg.expertUsedCount }))
        : detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, cfg.expertFfnDim, cfg.hiddenDim, cfg.expertUsedCount }));
}

/// @brief Runs unfused gate, up, and `siluMul` MoE projections (`REQ-019-04`).
auto ForwardOps::runDeviceMoeUnfused(
    DeviceSlot& dev,
    const LayerWeights& layer,
    bool useTiered,
    const Qwen4ExpConfig& cfg) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t ff                            = cfg.expertFfnDim;
    const std::size_t hidden                        = cfg.hiddenDim;
    const std::size_t topK                          = cfg.expertUsedCount;
    const std::expected<void, compute::ErrorCode> g = useTiered
        ? dev.backend->moeMatVecTiered({ dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false })
        : dev.backend->moeMatVec({ dev.bufMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false });
    if (!g) {
        return detail::wrapCompute(g);
    }
    const std::expected<void, compute::ErrorCode> u = useTiered
        ? dev.backend->moeMatVecTiered({ dev.bufMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false })
        : dev.backend->moeMatVec({ dev.bufMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false });
    if (!u) {
        return detail::wrapCompute(u);
    }
    return detail::wrapCompute(dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * ff));
}

/// @brief Dispatches a fused shared-expert SwiGLU kernel matching `type` (`REQ-019-04`).
auto ForwardOps::dispatchFusedSwiGlu(
    compute::Backend& backend,
    gguf::TensorType type,
    const compute::FusedSwiGluParams& params) noexcept -> std::expected<void, compute::ErrorCode>
{
    const bool kAligned = (params.cols % 256) == 0;
    if ((type == gguf::TensorType::Q8_0) && ((params.cols % 32) == 0)) {
        return backend.fusedSwiGluQ80(params);
    }
    if (kAligned && (type == gguf::TensorType::Q4_K)) {
        return backend.fusedSwiGluQ4K(params);
    }
    if (kAligned && (type == gguf::TensorType::Q5_K)) {
        return backend.fusedSwiGluQ5K(params);
    }
    if (kAligned && (type == gguf::TensorType::Q6_K)) {
        return backend.fusedSwiGluQ6K(params);
    }
    return std::unexpected(compute::ErrorCode::NotSupported);
}

/// @brief Dispatches fused shared-expert SwiGLU when supported (`REQ-019-04`).
auto ForwardOps::tryFusedSharedSwiGlu(
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t sharedFf,
    std::size_t hidden) noexcept -> std::expected<bool, herald::types::APIError>
{
    if ((layer.gateShexp.type != layer.upShexp.type) || (layer.gateShexp.cols != hidden)) {
        return false;
    }
    const compute::FusedSwiGluParams params { dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, sharedFf, hidden };
    const std::expected<void, compute::ErrorCode> fr = dispatchFusedSwiGlu(*dev.backend, layer.gateShexp.type, params);
    if (fr.has_value()) {
        return true;
    }
    if (fr.error() == compute::ErrorCode::NotSupported) {
        return false;
    }
    return std::unexpected(detail::runnerError(std::string(compute::describeError(fr.error()))));
}

/// @brief Runs full on-device Sparse MoE and gated shared expert (`REQ-019-04`).
auto ForwardOps::runMoeDevice(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t nExp                                = runner.m_config.expertCount;
    const std::size_t topK                                = runner.m_config.expertUsedCount;
    const std::size_t hidden                              = runner.m_config.hiddenDim;
    const std::size_t shFf                                = runner.m_config.sharedExpertFfnDim;
    const std::expected<void, herald::types::APIError> r2 = runner.matVec(dev, dev.bufRouterLogits, layer.routerWeightDev, dev.bufMixed);
    if (!r2) {
        return r2;
    }
    const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, nExp, topK }));
    if (!tk2) {
        return tk2;
    }
    const std::expected<void, herald::types::APIError> ex2 = runDeviceMoeExperts(runner, dev, layer);
    if (!ex2) {
        return ex2;
    }
    const std::expected<bool, herald::types::APIError> fused = tryFusedSharedSwiGlu(dev, layer, shFf, hidden);
    if (!fused) {
        return std::unexpected(fused.error());
    }
    if (!*fused) {
        const std::expected<void, herald::types::APIError> s = runSharedExpertUnfused(runner, dev, layer, shFf);
        if (!s) {
            return s;
        }
    }
    const std::expected<void, herald::types::APIError> d2 = runner.matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate);
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> sg = runner.matVec(dev, dev.bufShGateScalar, layer.sharedGateWeightDev, dev.bufMixed);
    if (!sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, hidden, topK }));
}

/// @brief Runs unfused shared expert gate, up, and `siluMul` (`REQ-019-04`).
auto ForwardOps::runSharedExpertUnfused(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t shFf) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> g2 = runner.matVec(dev, dev.bufShGate, layer.gateShexp, dev.bufMixed);
    if (!g2) {
        return g2;
    }
    const std::expected<void, herald::types::APIError> u = runner.matVec(dev, dev.bufShUp, layer.upShexp, dev.bufMixed);
    if (!u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, shFf));
}

/// @brief Runs hybrid host CPU MoE fallback overlapped with GPU shared expert (`REQ-019-04`).
auto ForwardOps::runMoeHostFallback(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer) -> std::expected<void, herald::types::APIError>
{
    const std::size_t nExp                                = runner.m_config.expertCount;
    const std::size_t topK                                = runner.m_config.expertUsedCount;
    const std::size_t hidden                              = runner.m_config.hiddenDim;
    const std::size_t ff                                  = runner.m_config.expertFfnDim;
    const std::expected<void, herald::types::APIError> s2 = runSharedExpertUnfused(runner, dev, layer, runner.m_config.sharedExpertFfnDim);
    if (!s2) {
        return s2;
    }
    const std::expected<void, herald::types::APIError> d2 = runner.matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate);
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(dev.backend->download(dev.bufMixed, std::as_writable_bytes(std::span(runner.m_hMixed))));
    if (!dl) {
        return dl;
    }
    for (std::size_t e = 0; e < nExp; ++e) {
        const float* w = layer.routerWeight.data() + e * hidden;
        float dot      = 0.0F;
        for (std::size_t idx = 0; idx < hidden; ++idx) {
            dot += w[idx] * runner.m_hMixed[idx];
        }
        runner.m_hRouterLogits[e] = dot;
    }
    softmaxInPlace(runner.m_hRouterLogits, nExp);
    std::array<std::size_t, 16> topIds { };
    std::array<float, 16> topWeights { };
    selectTopKExperts(runner.m_hRouterLogits, nExp, topK, topIds, topWeights);
    dispatchHostExperts(runner, layer, topIds, topK, { hidden, ff });
    return combineHostMoeAndShared(runner, dev, layer, topWeights, topK);
}

/// @brief Dispatches selected experts across `m_expertPool` (`REQ-019-04`).
auto ForwardOps::dispatchHostExperts(
    Qwen4ExpModelRunner& runner,
    const LayerWeights& layer,
    const TopKIds& topIds,
    std::size_t topK,
    DimPair dims) noexcept -> void
{
    const std::size_t hidden = dims.first;
    const std::size_t ff     = dims.second;
    runner.m_expertPool.parallelFor(topK, [&](std::size_t k) {
        const std::size_t e = topIds[k];
        const HostExpertSlice ex {
            layer.gateExps.data + e * ff * layer.gateExps.rowBytes,
            layer.upExps.data + e * ff * layer.upExps.rowBytes,
            layer.downExps.data + e * hidden * layer.downExps.rowBytes,
            layer.gateExps.rowBytes,
            layer.upExps.rowBytes,
            layer.downExps.rowBytes,
            layer.gateExps.type,
            layer.upExps.type,
            layer.downExps.type
        };
        runOneHostExpert(ex, dims, runner.m_hMixed.data(), runner.m_hExpInter[k].data(), runner.m_hExpOut[k].data());
    });
}

/// @brief Combines host expert outputs with the gated GPU shared expert output (`REQ-019-04`).
auto ForwardOps::combineHostMoeAndShared(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    const std::array<float, 16>& topWeights,
    std::size_t topK) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(dev.backend->download(dev.bufBlockOut, std::as_writable_bytes(std::span(runner.m_hShOut))));
    if (!dl) {
        return dl;
    }
    const std::size_t hidden = runner.m_config.hiddenDim;
    float shDot              = 0.0F;
    for (std::size_t d = 0; d < hidden; ++d) {
        shDot += layer.sharedGateWeight[d] * runner.m_hMixed[d];
    }
    const float shScale = detail::sigmoid(shDot);
    for (std::size_t d = 0; d < hidden; ++d) {
        float acc = runner.m_hShOut[d] * shScale;
        for (std::size_t k = 0; k < topK; ++k) {
            acc += runner.m_hExpOut[k][d] * topWeights[k];
        }
        runner.m_hBlockOut[d] = acc;
    }
    return detail::wrapCompute(dev.backend->upload(dev.bufBlockOut, std::as_bytes(std::span(runner.m_hBlockOut))));
}

/// @brief Finds the unique PLE layer eligible for pre-upload before layer 0 (`REQ-019-04`).
auto ForwardOps::findPreUploadedPleLayer(
    const std::vector<LayerWeights>& layers,
    std::size_t curDev) noexcept -> std::size_t
{
    std::size_t match = layers.size();
    for (std::size_t il = 0; il < layers.size(); ++il) {
        const LayerWeights& layer = layers[il];
        if (layer.hasPle && layer.pleConvRingDev != compute::invalidBufferId && (layer.deviceIdx == curDev)) {
            if (match != layers.size()) {
                return layers.size();
            }
            match = il;
        }
    }
    return match;
}
/// @endcond

} // namespace herald::runner
