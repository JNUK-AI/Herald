// REQ-019-05, REQ-019-37, REQ-008, REQ-019-01.
#include "BatchOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Computes `BatchBufDims` from runner geometry (`REQ-019-05`).
auto BatchOps::computeBatchDims(const Qwen4ExpModelRunner& runner) noexcept -> BatchBufDims
{
    const Qwen4ExpConfig& c  = runner.m_config;
    const std::size_t effG   = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(c.ssmGroupCount);
    const std::size_t effV   = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(c.ssmTimeStepRank);
    const std::size_t effQ   = runner.m_tensorParallel ? runner.m_tpLocalQHeads : static_cast<std::size_t>(c.numQHeads);
    const std::size_t effKv  = runner.m_tensorParallel ? runner.m_tpLocalKVHeads : static_cast<std::size_t>(c.numKVHeads);
    const std::size_t valDim = effV * c.ssmStateSize;
    return BatchBufDims {
        .batchCap    = std::clamp<std::size_t>(std::max(runner.m_options.maxPrefillBatch, Qwen4ExpModelRunner::kMaxSpecBatch), 1, Qwen4ExpModelRunner::kMaxPrefillBatch),
        .hcDim       = static_cast<std::size_t>(c.hcCount) * c.hiddenDim,
        .effSsmV     = effV,
        .effQHeads   = effQ,
        .effKvHeads  = effKv,
        .effExpFfn   = runner.m_tensorParallel ? runner.m_tpLocalExpFfn : static_cast<std::size_t>(c.expertFfnDim),
        .effShFfn    = runner.m_tensorParallel ? runner.m_tpLocalShFfn : static_cast<std::size_t>(c.sharedExpertFfnDim),
        .convDim     = effG * c.ssmStateSize * 2 + valDim,
        .valDim      = valDim,
        .qDim        = effQ * c.headDim,
        .kvDim       = effKv * c.headDim,
        .pleTotalDim = c.pleHeadOffsets.size() * c.pleEmbedDim
    };
}

/// @brief Returns `true` when any device MoE layer on `dev` requires unfused `bufBatchMoeUp` (`REQ-019-05`).
auto BatchOps::deviceNeedsBatchMoeUp(const Qwen4ExpModelRunner& runner, const DeviceSlot& dev) noexcept -> bool
{
    const auto needsUnfused = [](const LayerWeights& layer) noexcept {
        return !supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type);
    };
    if (runner.m_tensorParallel) {
        return std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) noexcept {
            if (!needsUnfused(layer)) {
                return false;
            }
            return std::any_of(layer.shards.begin(), layer.shards.end(), [&](const Qwen4ExpModelRunner::LayerShard& sh) noexcept {
                return sh.moeOnDevice ? (&runner.m_devices[sh.deviceIdx] == &dev) : false;
            });
        });
    }
    const bool trunkNeeds = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) noexcept {
        if (!layer.moeOnDevice) {
            return false;
        }
        return (&runner.m_devices[layer.deviceIdx] == &dev) ? needsUnfused(layer) : false;
    });
    if (trunkNeeds) {
        return true;
    }
    if (!runner.m_mtpActive || !runner.m_mtp.has_value()) {
        return false;
    }
    return runner.m_mtp->layer.moeOnDevice ? needsUnfused(runner.m_mtp->layer) : false;
}

/// @brief Allocates core Hyper-Connection and MoE batch scratch buffers (`REQ-019-05`).
auto BatchOps::allocCoreBatchBufs(const Qwen4ExpConfig& c, DeviceSlot& dev, const BatchBufDims& d, bool needsMoeUp) noexcept -> bool
{
    const std::size_t b    = d.batchCap;
    const std::size_t topK = c.expertUsedCount;
    const std::array<std::pair<std::size_t, compute::BufferId*>, 14> specs { {
        { b * d.hcDim, &dev.bufBatchResHc },
        { b * d.hcDim, &dev.bufBatchHcIn },
        { b * (c.hcLowRank + c.hcCount), &dev.bufBatchHcLo },
        { b * c.hcLowRank, &dev.bufBatchHcLoOnly },
        { b * d.hcDim, &dev.bufBatchHcGate },
        { b * c.hiddenDim, &dev.bufBatchMixed },
        { b * c.hiddenDim, &dev.bufBatchBlockOut },
        { b * c.expertCount, &dev.bufBatchRouterLogits },
        { b * topK, &dev.bufBatchExpWeights },
        { b, &dev.bufBatchShGateScalar },
        { b * topK * d.effExpFfn, &dev.bufBatchMoeGate },
        { b * topK * c.hiddenDim, &dev.bufBatchMoeOut },
        { b * d.effShFfn, &dev.bufBatchShGate },
        { b * d.effShFfn, &dev.bufBatchShUp },
    } };
    return allocF32Table(*dev.backend, specs) && (!needsMoeUp || allocF32IfInvalid(*dev.backend, b * topK * d.effExpFfn, dev.bufBatchMoeUp));
}

/// @brief Returns `true` when any recurrent layer on `dev` uses a fused `attn_qkv_gate` matrix (`REQ-019-39`).
/// @satisfies REQ-019-39
auto BatchOps::deviceNeedsFusedQkvGate(const Qwen4ExpModelRunner& runner, const DeviceSlot& dev) noexcept -> bool
{
    if (runner.m_tensorParallel) {
        return std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) noexcept {
            if (!layer.isRecurrent) {
                return false;
            }
            return std::any_of(layer.shards.begin(), layer.shards.end(), [&](const Qwen4ExpModelRunner::LayerShard& sh) noexcept {
                return (&runner.m_devices[sh.deviceIdx] == &dev) && (sh.attnQkvGate.id != compute::invalidBufferId);
            });
        });
    }
    return std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) noexcept {
        return layer.isRecurrent && (&runner.m_devices[layer.deviceIdx] == &dev) && (layer.attnQkvGate.id != compute::invalidBufferId);
    });
}

/// @brief Allocates recurrent and full-attention batch scratch buffers (`REQ-019-05`, `REQ-019-39`).
auto BatchOps::allocLayerBatchBufs(DeviceSlot& dev, const BatchBufDims& d, bool needsFusedQkvGate) noexcept -> bool
{
    const std::size_t b = d.batchCap;
    const std::array<std::pair<std::size_t, compute::BufferId*>, 16> specs { {
        { b * d.convDim, &dev.bufBatchQkv },
        { b * d.valDim, &dev.bufBatchZGate },
        { b * d.effSsmV * 2, &dev.bufBatchBetaAlpha },
        { b * d.convDim, &dev.bufBatchConvOut },
        { b * d.valDim, &dev.bufBatchGdnQ },
        { b * d.valDim, &dev.bufBatchGdnK },
        { b * d.valDim, &dev.bufBatchGdnV },
        { b * d.effSsmV, &dev.bufBatchDecay },
        { b * d.effSsmV, &dev.bufBatchBeta },
        { b * d.valDim, &dev.bufBatchGdnOut },
        { b * d.qDim * 2, &dev.bufBatchQFull },
        { b * d.qDim, &dev.bufBatchQ },
        { b * d.qDim, &dev.bufBatchQGate },
        { b * d.kvDim, &dev.bufBatchK },
        { b * d.kvDim, &dev.bufBatchV },
        { b * d.qDim, &dev.bufBatchAttnOut },
    } };
    // REQ-019-39: skip the 32 MiB fused QKV-gate scratch buffer on unfused models such as Qwen3.8.
    return allocF32Table(*dev.backend, specs)
        && (!needsFusedQkvGate || allocF32IfInvalid(*dev.backend, b * (d.convDim + d.valDim), dev.bufBatchQkvGate));
}

/// @brief Allocates routing index byte buffers for batched MoE (`REQ-019-05`).
auto BatchOps::allocBatchIndexBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, std::size_t b) noexcept -> bool
{
    const std::size_t topK = c.expertUsedCount;
    return allocBytesIfInvalid(bk, b * topK * sizeof(std::uint32_t), dev.bufBatchExpIds)
        && allocBytesIfInvalid(bk, (c.expertCount + 1) * sizeof(std::uint32_t), dev.bufBatchExpOffsets)
        && allocBytesIfInvalid(bk, b * topK * sizeof(std::uint32_t), dev.bufBatchSortedSlots);
}

/// @brief Allocates index, TP All-Reduce, PLE, MTP, and QSA auxiliary batch buffers (`REQ-019-05`).
auto BatchOps::allocAuxBatchBufs(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const BatchBufDims& d, bool needsPle) noexcept -> bool
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t b     = d.batchCap;
    compute::Backend& bk    = *dev.backend;
    const bool tpOk         = !runner.m_tensorParallel || allocBytesIfInvalid(bk, b * c.hiddenDim * sizeof(std::uint16_t), dev.bufBatchAllReduceF16);
    const bool pleOk        = !(needsPle && (d.pleTotalDim > 0)) || allocPleBatchBufs(c, bk, dev, d);
    const bool mtpOk        = !runner.m_mtpActive || (allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchMtpENorm) && allocF32IfInvalid(bk, b * d.hcDim * 2, dev.bufBatchMtpEhIn));
    const bool qsaOk        = !runner.m_qsaActive || allocQsaBatchBufs(c, bk, dev, b);
    return tpOk && allocBatchIndexBufs(c, bk, dev, b) && pleOk && mtpOk && qsaOk;
}

/// @brief Allocates optional batched PLE scratch buffers (`REQ-019-05`).
auto BatchOps::allocPleBatchBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, const BatchBufDims& d) noexcept -> bool
{
    const std::size_t b = d.batchCap;
    return allocF32IfInvalid(bk, b * d.pleTotalDim, dev.bufBatchPleEmb)
        && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleKey)
        && allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchPleVal)
        && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleGated)
        && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleConvIn);
}

/// @brief Allocates optional QSA indexer scratch buffers (`REQ-019-05`).
auto BatchOps::allocQsaBatchBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, std::size_t b) noexcept -> bool
{
    if ((c.indexerHeadCount == 0) || (c.indexerKeyLength == 0) || (c.indexerCompressRatio == 0) || (c.indexerTopK == 0)) {
        return true;
    }
    const std::size_t idxDim   = c.indexerKeyLength;
    const std::size_t idxHeads = c.indexerHeadCount;
    const std::size_t maxSel   = (c.indexerTopK / c.indexerCompressRatio) * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
    return allocF32IfInvalid(bk, idxDim, dev.bufIdxKRaw)
        && allocF32IfInvalid(bk, idxHeads * idxDim, dev.bufIdxQ)
        && allocF32IfInvalid(bk, b * idxDim, dev.bufBatchIdxKRaw)
        && allocF32IfInvalid(bk, b * idxHeads * idxDim, dev.bufBatchIdxQ)
        && allocBytesIfInvalid(bk, maxSel * sizeof(std::uint32_t), dev.bufQsaSelIdx)
        && allocBytesIfInvalid(bk, sizeof(std::uint32_t), dev.bufQsaSelCnt)
        && allocBytesIfInvalid(bk, b * maxSel * sizeof(std::uint32_t), dev.bufBatchQsaSelIdx)
        && allocBytesIfInvalid(bk, b * sizeof(std::uint32_t), dev.bufBatchQsaSelCnt);
}

/// @brief Gathers and dequantizes PLE n-gram rows for token index `t` (`REQ-019-05`).
auto BatchOps::gatherPleRow(
    const Qwen4ExpModelRunner& runner,
    const std::array<std::uint64_t, 8>& ctx,
    float* embOut) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    for (std::size_t n = 2; n <= c.pleNgramSize; ++n) {
        std::uint64_t mixed = ctx[0] * c.pleMultipliers[0];
        for (std::size_t j = 1; j < n; ++j) {
            mixed ^= ctx[j] * c.pleMultipliers[j];
        }
        const std::size_t baseHead = (n - 2) * c.pleHeadsPerNgram;
        for (std::size_t g = 0; g < c.pleHeadsPerNgram; ++g) {
            const std::size_t hi    = baseHead + g;
            const std::uint64_t row = (mixed % c.pleHeadVocabSizes[hi]) + c.pleHeadOffsets[hi];
            if (row >= runner.m_pleTable.ne1) {
                return std::unexpected(detail::runnerError("PLE row index out of range", "invalid_ple_row"));
            }
            if (!runner.dequantizePleRow(row, c.pleEmbedDim, embOut + hi * c.pleEmbedDim)) {
                return std::unexpected(detail::runnerError("Unsupported or unreadable PLE table row", "unsupported_type"));
            }
        }
    }
    return { };
}

/// @brief Applies one token's host PLE gating and dilated conv1d update (`REQ-019-05`).
auto BatchOps::applyPleBatchHostStep(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    float* resHc,
    const PleKeyVal& keyVal) noexcept -> void
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t hc    = c.hcCount;
    const std::size_t h     = c.hiddenDim;
    const std::size_t hcDim = hc * h;
    const detail::GroupedNormShape shape { hc, h, c.rmsEps };
    float* pleKey = keyVal.first;
    detail::groupedRmsNorm(pleKey, layer.pleNormKey, shape, pleKey);
    detail::groupedRmsNorm(resHc, layer.pleNormQuery, shape, runner.m_hPleQNorm.data());
    const float scale = 1.0F / std::sqrt(static_cast<float>(h));
    for (std::size_t s = 0; s < hc; ++s) {
        float dot = 0.0F;
        for (std::size_t d = 0; d < h; ++d) {
            dot += pleKey[s * h + d] * runner.m_hPleQNorm[s * h + d];
        }
        const float mag  = std::sqrt(std::max(std::abs(dot * scale), 1e-6F));
        const float sgn  = (dot > 0.0F) ? 1.0F : ((dot < 0.0F) ? -1.0F : 0.0F);
        const float gate = detail::sigmoid(sgn * mag);
        for (std::size_t d = 0; d < h; ++d) {
            runner.m_hPleGated[s * h + d] = keyVal.second[d] * gate;
        }
    }
    detail::groupedRmsNorm(runner.m_hPleGated.data(), layer.pleNormConv, shape, runner.m_hPleConvIn.data());
    const std::size_t kern    = c.pleConvKernel;
    const std::size_t dil     = c.pleNgramSize;
    const std::size_t histLen = (kern - 1) * dil;
    for (std::size_t ch = 0; ch < hcDim; ++ch) {
        float acc = layer.pleConv1d[ch * kern + (kern - 1)] * runner.m_hPleConvIn[ch];
        for (std::size_t k = 0; k + 1 < kern; ++k) {
            acc += layer.pleConv1d[ch * kern + k] * layer.pleConvHistory[(k * dil) * hcDim + ch];
        }
        resHc[ch] += runner.m_hPleGated[ch] + detail::silu(acc);
    }
    if (histLen > 1) {
        std::memmove(layer.pleConvHistory.data(), layer.pleConvHistory.data() + hcDim, (histLen - 1) * hcDim * sizeof(float));
    }
    std::memcpy(layer.pleConvHistory.data() + (histLen - 1) * hcDim, runner.m_hPleConvIn.data(), hcDim * sizeof(float));
}

/// @brief Runs GPU grouped routed MoE projections including tiered/pinned layers (`batch >= 2`) (`REQ-019-05`, `REQ-019-37`).
/// @satisfies REQ-019-37
auto BatchOps::runMoeGroupedDevice(
    const Qwen4ExpConfig& c,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t active) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> s = detail::wrapCompute(dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, c.expertCount));
    if (!s) {
        return s;
    }
    if (supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type)) {
        const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeGroupedFusedSwiGlu({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount, layer.gateExpsHost, layer.upExpsHost, layer.expertRemapDev }));
        if (!f) {
            return f;
        }
    } else {
        const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount, layer.gateExpsHost, layer.expertRemapDev }));
        if (!g) {
            return g;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount, layer.upExpsHost, layer.expertRemapDev }));
        if (!u) {
            return u;
        }
        const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * c.expertFfnDim));
        if (!sm) {
            return sm;
        }
    }
    return detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.hiddenDim, c.expertFfnDim, c.expertCount, active, 1, layer.downExpsHost, layer.expertRemapDev }));
}

/// @brief Runs GPU tiered or non-grouped routed MoE projections (`REQ-019-05`).
auto BatchOps::runMoeDirectDevice(
    const Qwen4ExpConfig& c,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t active,
    bool useTiered) noexcept -> std::expected<void, herald::types::APIError>
{
    const bool canFuse                                    = supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type);
    const std::expected<void, herald::types::APIError> gu = canFuse
        ? (useTiered
                  ? detail::wrapCompute(dev.backend->moeFusedSwiGluTiered({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, c.expertUsedCount }))
                  : detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, c.expertUsedCount })))
        : runMoeDirectUnfused(c, dev, layer, active, useTiered);
    if (!gu) {
        return gu;
    }
    return useTiered
        ? detail::wrapCompute(dev.backend->moeMatVecTiered({ dev.bufBatchMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, c.expertFfnDim, active, true, 1 }))
        : detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, c.expertFfnDim, active, true, 1 }));
}

/// @brief Runs unfused gate, up, and `siluMul` direct MoE projections (`REQ-019-05`).
auto BatchOps::runMoeDirectUnfused(
    const Qwen4ExpConfig& c,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t active,
    bool useTiered) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, compute::ErrorCode> g = useTiered
        ? dev.backend->moeMatVecTiered({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount })
        : dev.backend->moeMatVec({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount });
    if (!g) {
        return detail::wrapCompute(g);
    }
    const std::expected<void, compute::ErrorCode> u = useTiered
        ? dev.backend->moeMatVecTiered({ dev.bufBatchMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount })
        : dev.backend->moeMatVec({ dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount });
    if (!u) {
        return detail::wrapCompute(u);
    }
    return detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * c.expertFfnDim));
}

/// @brief Runs GPU batched Sparse MoE and gated shared expert (`REQ-019-05`).
auto BatchOps::runMoeBatchDevice(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                               = runner.m_config;
    const std::size_t active                              = batch * c.expertUsedCount;
    const std::expected<void, herald::types::APIError> r2 = runner.matMat(dev, dev.bufBatchRouterLogits, layer.routerWeightDev, dev.bufBatchMixed, batch);
    if (!r2) {
        return r2;
    }
    const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, c.expertCount, c.expertUsedCount, batch }));
    if (!tk2) {
        return tk2;
    }
    // REQ-019-37: keep expert-grouped CSR scheduling active across tiered and host-pinned layers for prefill batches.
    const bool useTiered                                  = (layer.expertRemapDev != compute::invalidBufferId);
    const bool useGrouped                                 = (batch >= 2U);
    const std::expected<void, herald::types::APIError> ex = useGrouped
        ? runMoeGroupedDevice(c, dev, layer, active)
        : runMoeDirectDevice(c, dev, layer, active, useTiered);
    if (!ex) {
        return ex;
    }
    const std::expected<void, herald::types::APIError> sh2 = runSharedExpertBatch(runner, dev, layer, batch);
    if (!sh2) {
        return sh2;
    }
    const std::expected<void, herald::types::APIError> sg = runner.matMat(dev, dev.bufBatchShGateScalar, layer.sharedGateWeightDev, dev.bufBatchMixed, batch);
    if (!sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, c.hiddenDim, c.expertUsedCount, batch }));
}

/// @brief Runs batched GPU shared expert (`REQ-019-05`).
auto BatchOps::runSharedExpertBatch(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> g2 = runner.matMat(dev, dev.bufBatchShGate, layer.gateShexp, dev.bufBatchMixed, batch);
    if (!g2) {
        return g2;
    }
    const std::expected<void, herald::types::APIError> u2 = runner.matMat(dev, dev.bufBatchShUp, layer.upShexp, dev.bufBatchMixed, batch);
    if (!u2) {
        return u2;
    }
    const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * runner.m_config.sharedExpertFfnDim));
    if (!sm) {
        return sm;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, layer.downShexp, dev.bufBatchShGate, batch);
}

/// @brief Combines shared expert and weighted routed expert outputs on host (`REQ-019-05`).
auto BatchOps::combineHostMoeOutputs(
    const Qwen4ExpModelRunner& runner,
    const LayerWeights& layer,
    const HostMoeTokenBufs& bufs,
    const TopKWeights& topWeights) noexcept -> void
{
    const Qwen4ExpConfig& c = runner.m_config;
    float shDot             = 0.0F;
    for (std::size_t d = 0; d < c.hiddenDim; ++d) {
        shDot += layer.sharedGateWeight[d] * bufs.mixed[d];
    }
    const float shScale = detail::sigmoid(shDot);
    for (std::size_t d = 0; d < c.hiddenDim; ++d) {
        float acc = bufs.shOut[d] * shScale;
        for (std::size_t k = 0; k < c.expertUsedCount; ++k) {
            acc += runner.m_hExpOut[k][d] * topWeights[k];
        }
        bufs.blkOut[d] = acc;
    }
}

/// @brief Computes one token's host CPU MoE output in batched fallback (`REQ-019-05`).
auto BatchOps::runHostMoeToken(
    Qwen4ExpModelRunner& runner,
    const LayerWeights& layer,
    const float* mixed,
    const float* shOut,
    float* blkOut) noexcept -> void
{
    const Qwen4ExpConfig& c = runner.m_config;
    for (std::size_t e = 0; e < c.expertCount; ++e) {
        const float* w = layer.routerWeight.data() + e * c.hiddenDim;
        float dot      = 0.0F;
        for (std::size_t d = 0; d < c.hiddenDim; ++d) {
            dot += w[d] * mixed[d];
        }
        runner.m_hRouterLogits[e] = dot;
    }
    softmaxBatchInPlace(runner.m_hRouterLogits, c.expertCount);
    TopKIds topIds { };
    TopKWeights topWeights { };
    selectTopKBatch(runner.m_hRouterLogits, c.expertCount, c.expertUsedCount, topIds, topWeights);
    runner.m_expertPool.parallelFor(c.expertUsedCount, [&](std::size_t k) {
        const std::size_t e    = topIds[k];
        const std::byte* gBase = layer.gateExps.data + e * c.expertFfnDim * layer.gateExps.rowBytes;
        const std::byte* uBase = layer.upExps.data + e * c.expertFfnDim * layer.upExps.rowBytes;
        const std::byte* dBase = layer.downExps.data + e * c.hiddenDim * layer.downExps.rowBytes;
        float* inter           = runner.m_hExpInter[k].data();
        float* out             = runner.m_hExpOut[k].data();
        for (std::size_t r = 0; r < c.expertFfnDim; ++r) {
            const float g = compute::dotQuantizedRow(gBase + r * layer.gateExps.rowBytes, layer.gateExps.type, mixed, c.hiddenDim);
            const float u = compute::dotQuantizedRow(uBase + r * layer.upExps.rowBytes, layer.upExps.type, mixed, c.hiddenDim);
            inter[r]      = detail::silu(g) * u;
        }
        for (std::size_t r = 0; r < c.hiddenDim; ++r) {
            out[r] = compute::dotQuantizedRow(dBase + r * layer.downExps.rowBytes, layer.downExps.type, inter, c.expertFfnDim);
        }
    });
    combineHostMoeOutputs(runner, layer, HostMoeTokenBufs { mixed, shOut, blkOut }, topWeights);
}

/// @brief Runs batched QKV/beta/alpha projections for recurrent layers (`REQ-019-05`).
auto BatchOps::projectBatchRecurrent(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    if (layer.attnQkvGate.id != compute::invalidBufferId) {
        const std::expected<void, herald::types::APIError> ok1 = runner.matMat(dev, dev.bufBatchQkvGate, layer.attnQkvGate, dev.bufBatchMixed, batch);
        if (!ok1) {
            return ok1;
        }
    } else {
        const std::expected<void, herald::types::APIError> okQ = runner.matMat(dev, dev.bufBatchQkv, layer.attnQkv, dev.bufBatchMixed, batch);
        if (!okQ) {
            return okQ;
        }
        const std::expected<void, herald::types::APIError> okG = runner.matMat(dev, dev.bufBatchZGate, layer.attnGate, dev.bufBatchMixed, batch);
        if (!okG) {
            return okG;
        }
    }
    return runner.matMat(dev, dev.bufBatchBetaAlpha, layer.ssmBetaAlpha, dev.bufBatchMixed, batch);
}

/// @brief Runs batched recurrent Gated DeltaNet sublayer (`REQ-019-05`).
auto BatchOps::runBatchRecurrent(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                 = runner.m_config;
    const std::size_t valDim                                = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
    const std::size_t convDim                               = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim;
    const bool fusedQkv                                     = (layer.attnQkvGate.id != compute::invalidBufferId);
    const std::size_t qkvGateStride                         = fusedQkv ? (convDim + valDim) : 0U;
    const compute::BufferId qkvBuf                          = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchQkv;
    const compute::BufferId gateBuf                         = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchZGate;
    const std::size_t gateOff                               = fusedQkv ? convDim : 0U;
    const std::size_t gateHeadsPerTok                       = fusedQkv ? static_cast<std::size_t>(c.ssmTimeStepRank) : 0U;
    const std::expected<void, herald::types::APIError> proj = projectBatchRecurrent(runner, dev, layer, batch);
    if (!proj) {
        return proj;
    }
    // REQ-019-05: strided views eliminate four copyFloatSliceBatch launches per DeltaNet layer.
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatch({ dev.bufBatchConvOut, layer.convState, qkvBuf, layer.ssmConv1d.id, convDim, c.ssmConvKernel, batch, qkvGateStride, 0 }));
    if (!ok5) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, layer.ssmDtBias.id, layer.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, batch, c.ssmTimeStepRank * 2, c.ssmTimeStepRank, 0 }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatch({ dev.bufBatchGdnOut, layer.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, c.ssmTimeStepRank, c.ssmStateSize, batch }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, gateBuf, layer.ssmNorm.id, batch * c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, gateOff, qkvGateStride, gateHeadsPerTok }));
    if (!ok2) {
        return ok2;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, layer.ssmOut, dev.bufBatchGdnOut, batch);
}

/// @brief Runs batched QSA sparse or dense attention core (`REQ-019-05`).
auto BatchOps::runBatchAttnCore(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    PosBatch posBatch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    if (!layer.hasQsa) {
        return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
    }
    const std::size_t cr                                   = c.indexerCompressRatio;
    const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
    const std::expected<void, herald::types::APIError> ok6 = runner.matMat(dev, dev.bufBatchIdxKRaw, layer.indexKProj, dev.bufBatchMixed, posBatch.second);
    if (!ok6) {
        return ok6;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ layer.idxKPoolCache, layer.idxKRawRing, dev.bufBatchIdxKRaw, layer.indexKNorm.id, posBatch.first, posBatch.second, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    if (posBatch.first + posBatch.second <= c.indexerTopK) {
        return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
    }
    const std::expected<void, herald::types::APIError> ok4 = runner.matMat(dev, dev.bufBatchIdxQ, layer.indexQProj, dev.bufBatchMixed, posBatch.second);
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufBatchIdxQ, dev.bufBatchIdxQ, layer.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, layer.idxKPoolCache, posBatch.first, posBatch.second, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
    if (!ok2) {
        return ok2;
    }
    return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse({ dev.bufBatchAttnOut, dev.bufBatchQ, layer.kCache, layer.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, c.numQHeads, c.numKVHeads, c.headDim, posBatch.second, attnScale, runner.m_options.kvCacheType }));
}
/// @endcond

} // namespace herald::runner
