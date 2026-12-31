// REQ-020-02, REQ-021-02, REQ-008, REQ-019-01.
#include "SpecOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Computes `(convBytes, ssmBytes)` for active TP or PP geometry (`REQ-020-02`).
auto SpecOps::computeRecurrentBytes(const Qwen4ExpModelRunner& runner) noexcept -> ConvSsmBytes
{
    const std::size_t effG      = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(runner.m_config.ssmGroupCount);
    const std::size_t effV      = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(runner.m_config.ssmTimeStepRank);
    const std::size_t convDim   = (effG * 2 + effV) * runner.m_config.ssmStateSize;
    const std::size_t convBytes = convDim * static_cast<std::size_t>(runner.m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmBytes  = effV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize * sizeof(float);
    return { convBytes, ssmBytes };
}

/// @brief Embeds `tokens` into `runner.m_hBatchResHc` tiled across `hcCount` streams (`REQ-020-02`).
auto SpecOps::embedBatchTokens(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens) -> std::expected<void, herald::types::APIError>
{
    const std::size_t batch  = tokens.size();
    const std::size_t hidden = runner.m_config.hiddenDim;
    const std::size_t hcDim  = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
    runner.m_hBatchResHc.resize(batch * hcDim);
    for (std::size_t t = 0; t < batch; ++t) {
        if (tokens[t] >= runner.m_config.vocabSize) {
            return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
        }
        float* dst              = runner.m_hBatchResHc.data() + t * hcDim;
        const std::byte* embRow = runner.m_tokEmbd.data + static_cast<std::size_t>(tokens[t]) * runner.m_tokEmbd.rowBytes;
        if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, dst)) {
            return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
        }
        for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
            std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
        }
    }
    return { };
}

/// @brief Transfers `bufBatchResHc` between PP devices (`REQ-020-02`).
auto SpecOps::transferBatchResidual(
    Qwen4ExpModelRunner& runner,
    std::size_t srcDev,
    std::size_t dstDev) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
    if (!d) {
        return d;
    }
    return detail::wrapCompute(runner.m_devices[dstDev].backend->upload(runner.m_devices[dstDev].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
}

/// @brief Runs QKV/beta/alpha projections for verify recurrent step (`REQ-020-02`, `REQ-019-34`).
/// @satisfies REQ-019-34
auto SpecOps::projectVerifyRecurrent(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const VerifyRecurrentWeights& w,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    if (w.attnQkvGate->id != compute::invalidBufferId) {
        const std::expected<void, herald::types::APIError> ok1 = runner.matMat(dev, dev.bufBatchQkvGate, *w.attnQkvGate, dev.bufBatchMixed, batch);
        if (!ok1.has_value()) {
            return ok1;
        }
    } else {
        const std::expected<void, herald::types::APIError> okQ = runner.matMat(dev, dev.bufBatchQkv, *w.attnQkv, dev.bufBatchMixed, batch);
        if (!okQ.has_value()) {
            return okQ;
        }
        const std::expected<void, herald::types::APIError> okG = runner.matMat(dev, dev.bufBatchZGate, *w.attnGate, dev.bufBatchMixed, batch);
        if (!okG.has_value()) {
            return okG;
        }
    }
    return runner.matMat(dev, dev.bufBatchBetaAlpha, *w.ssmBetaAlpha, dev.bufBatchMixed, batch);
}

/// @brief Runs batched speculative recurrent step capturing snapshots (`REQ-020-02`, `REQ-019-34`).
/// @satisfies REQ-019-34
auto SpecOps::runVerifyRecurrentPp(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c         = runner.m_config;
    const std::size_t valDim        = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
    const std::size_t convDim       = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim;
    const bool fusedQkv             = (layer.attnQkvGate.id != compute::invalidBufferId);
    const std::size_t stride        = fusedQkv ? (convDim + valDim) : 0U;
    const compute::BufferId qkvBuf  = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchQkv;
    const compute::BufferId gateBuf = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchZGate;
    const std::size_t gateOff       = fusedQkv ? convDim : 0U;
    const std::size_t gateHpt       = fusedQkv ? static_cast<std::size_t>(c.ssmTimeStepRank) : 0U;
    const std::span<const compute::BufferId> convSnaps(layer.convStateSnaps.data(), batch - 1);
    const std::span<const compute::BufferId> ssmSnaps(layer.ssmStateSnaps.data(), batch - 1);
    const VerifyRecurrentWeights rw { &layer.attnQkvGate, &layer.attnQkv, &layer.attnGate, &layer.ssmBetaAlpha, c.ssmGroupCount, c.ssmTimeStepRank };
    const std::expected<void, herald::types::APIError> proj = projectVerifyRecurrent(runner, dev, rw, batch);
    if (!proj.has_value()) {
        return proj;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatchSnap({ dev.bufBatchConvOut, layer.convState, qkvBuf, layer.ssmConv1d.id, convSnaps, convDim, c.ssmConvKernel, batch, stride, 0 }));
    if (!ok5.has_value()) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, layer.ssmDtBias.id, layer.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, batch, c.ssmTimeStepRank * 2, c.ssmTimeStepRank, 0 }));
    if (!ok4.has_value()) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatchSnap({ dev.bufBatchGdnOut, layer.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, c.ssmTimeStepRank, c.ssmStateSize, batch }));
    if (!ok3.has_value()) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, gateBuf, layer.ssmNorm.id, batch * c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, gateOff, stride, gateHpt }));
    if (!ok2.has_value()) {
        return ok2;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, layer.ssmOut, dev.bufBatchGdnOut, batch);
}

/// @brief Builds a `VerifyAttnView` selecting TP shard or full PP layer (`REQ-020-02`).
auto SpecOps::resolveVerifyAttnView(const Qwen4ExpModelRunner& runner, const LayerWeights& layer, const LayerShard* sh) noexcept -> VerifyAttnView
{
    if (sh != nullptr) {
        return VerifyAttnView { runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, &sh->attnQ, &sh->attnK, &sh->attnV, &sh->attnOutput, &sh->attnQNorm, &sh->attnKNorm, &sh->indexKProj, &sh->indexQProj, &sh->indexKNorm, &sh->indexQNorm, sh->kCache, sh->vCache, sh->idxKRawRing, sh->idxKPoolCache, sh->hasQsa };
    }
    return VerifyAttnView { runner.m_config.numQHeads, runner.m_config.numKVHeads, &layer.attnQ, &layer.attnK, &layer.attnV, &layer.attnOutput, &layer.attnQNorm, &layer.attnKNorm, &layer.indexKProj, &layer.indexQProj, &layer.indexKNorm, &layer.indexQNorm, layer.kCache, layer.vCache, layer.idxKRawRing, layer.idxKPoolCache, layer.hasQsa };
}

/// @brief Runs batched speculative attention core (QSA sparse or dense) (`REQ-020-02`).
auto SpecOps::runVerifyAttnCore(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const VerifyAttnView& v,
    PosBatch posBatch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    if (!v.hasQsa) {
        return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, v.kC, v.vC, v.qHeads, v.kvHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
    }
    const std::size_t cr                                   = c.indexerCompressRatio;
    const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
    const std::expected<void, herald::types::APIError> ok6 = runner.matMat(dev, dev.bufBatchIdxKRaw, *v.idxKProj, dev.bufBatchMixed, posBatch.second);
    if (!ok6.has_value()) {
        return ok6;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ v.pool, v.ring, dev.bufBatchIdxKRaw, v.idxKNorm->id, posBatch.first, posBatch.second, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
    if (!ok5.has_value()) {
        return ok5;
    }
    if (posBatch.first + posBatch.second <= c.indexerTopK) {
        return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, v.kC, v.vC, v.qHeads, v.kvHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
    }
    const std::expected<void, herald::types::APIError> ok4 = runner.matMat(dev, dev.bufBatchIdxQ, *v.idxQProj, dev.bufBatchMixed, posBatch.second);
    if (!ok4.has_value()) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufBatchIdxQ, dev.bufBatchIdxQ, v.idxQNorm->id, c.indexerHeadCount, c.indexerKeyLength, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
    if (!ok3.has_value()) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, v.pool, posBatch.first, posBatch.second, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
    if (!ok2.has_value()) {
        return ok2;
    }
    return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse({ dev.bufBatchAttnOut, dev.bufBatchQ, v.kC, v.vC, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, v.qHeads, v.kvHeads, c.headDim, posBatch.second, attnScale, runner.m_options.kvCacheType }));
}

/// @brief Runs batched speculative full-attention sublayer for PP or TP (`REQ-020-02`).
auto SpecOps::runVerifyAttention(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard* sh,
    PosBatch posBatch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const VerifyAttnView v                                 = resolveVerifyAttnView(runner, layer, sh);
    const std::expected<void, herald::types::APIError> ok9 = runner.matMat(dev, dev.bufBatchQFull, *v.wQ, dev.bufBatchMixed, posBatch.second);
    if (!ok9.has_value()) {
        return ok9;
    }
    const std::expected<void, herald::types::APIError> ok8 = runner.matMat(dev, dev.bufBatchK, *v.wK, dev.bufBatchMixed, posBatch.second);
    if (!ok8.has_value()) {
        return ok8;
    }
    const std::expected<void, herald::types::APIError> ok7 = runner.matMat(dev, dev.bufBatchV, *v.wV, dev.bufBatchMixed, posBatch.second);
    if (!ok7.has_value()) {
        return ok7;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, v.wQN->id, v.qHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
    if (!ok5.has_value()) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ v.kC, v.vC, dev.bufBatchK, dev.bufBatchV, v.wKN->id, v.kvHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps, runner.m_options.kvCacheType }));
    if (!ok4.has_value()) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = runVerifyAttnCore(runner, dev, v, posBatch);
    if (!ok3.has_value()) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, posBatch.second * v.qHeads * c.headDim));
    if (!ok2.has_value()) {
        return ok2;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, *v.wO, dev.bufBatchAttnOut, posBatch.second);
}

/// @brief Runs batched speculative recurrent step on one TP rank (`REQ-020-02`).
auto SpecOps::runVerifyRecurrentTp(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c         = runner.m_config;
    const std::size_t localValDim   = runner.m_tpLocalSsmV * c.ssmStateSize;
    const std::size_t localConvDim  = runner.m_tpLocalSsmG * c.ssmStateSize * 2 + localValDim;
    const bool fusedQkv             = (sh.attnQkvGate.id != compute::invalidBufferId);
    const std::size_t stride        = fusedQkv ? (localConvDim + localValDim) : 0U;
    const compute::BufferId qkvBuf  = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchQkv;
    const compute::BufferId gateBuf = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchZGate;
    const std::size_t gateOff       = fusedQkv ? localConvDim : 0U;
    const std::size_t gateHpt       = fusedQkv ? runner.m_tpLocalSsmV : 0U;
    const std::span<const compute::BufferId> convSnaps(sh.convStateSnaps.data(), batch - 1);
    const std::span<const compute::BufferId> ssmSnaps(sh.ssmStateSnaps.data(), batch - 1);
    const VerifyRecurrentWeights rw { &sh.attnQkvGate, &sh.attnQkv, &sh.attnGate, &sh.ssmBetaAlpha, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV };
    const std::expected<void, herald::types::APIError> proj = projectVerifyRecurrent(runner, dev, rw, batch);
    if (!proj.has_value()) {
        return proj;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatchSnap({ dev.bufBatchConvOut, sh.convState, qkvBuf, sh.ssmConv1d.id, convSnaps, localConvDim, c.ssmConvKernel, batch, stride, 0 }));
    if (!ok5.has_value()) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, batch, runner.m_tpLocalSsmV * 2, runner.m_tpLocalSsmV, 0 }));
    if (!ok4.has_value()) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatchSnap({ dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, runner.m_tpLocalSsmV, c.ssmStateSize, batch }));
    if (!ok3.has_value()) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, gateBuf, sh.ssmNorm.id, batch * runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, gateOff, stride, gateHpt }));
    if (!ok2.has_value()) {
        return ok2;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, sh.ssmOut, dev.bufBatchGdnOut, batch);
}

/// @brief Runs optional DFlash2 tap and PLE verify step before a PP verify layer (`REQ-020-02`).
auto SpecOps::prepareVerifyLayerPp(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t il,
    std::span<const std::uint32_t> tokens,
    bool normReady) -> std::expected<bool, herald::types::APIError>
{
    LayerWeights& layer = runner.m_layers[il];
    if ((runner.m_dflash != nullptr) && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0)) {
        const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufBatchResHc, tokens.size());
        if (!t.has_value()) {
            return std::unexpected(t.error());
        }
    }
    if (layer.hasPle) {
        const std::expected<void, herald::types::APIError> ok = runVerifyPlePp(runner, dev, layer, tokens);
        if (!ok.has_value()) {
            return std::unexpected(ok.error());
        }
        return false;
    }
    return normReady;
}

/// @brief Runs the FFN and residual/norm fusion tail of one PP verify layer (`REQ-020-02`).
auto SpecOps::finishVerifyLayerPp(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t il,
    std::size_t batch) -> std::expected<bool, herald::types::APIError>
{
    LayerWeights& layer                                    = runner.m_layers[il];
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
    if (!rn2.has_value()) {
        return std::unexpected(rn2.error());
    }
    const std::expected<void, herald::types::APIError> fm2 = runner.runHcMixPostNormBatch(dev, layer.hcFfnDownInject, layer.hcFfnUp, batch);
    if (!fm2.has_value()) {
        return std::unexpected(fm2.error());
    }
    const std::expected<void, herald::types::APIError> moe = runner.runMoeFfnBatch(dev, layer, batch);
    if (!moe.has_value()) {
        return std::unexpected(moe.error());
    }
    const bool fuseNext                                   = ((il + 1 < runner.m_layers.size()) && (runner.m_layers[il + 1].deviceIdx == layer.deviceIdx) && !runner.m_layers[il + 1].hasPle);
    const std::expected<void, herald::types::APIError> fu = fuseNext
        ? detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, runner.m_layers[il + 1].hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_layers[il + 1].hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }))
        : detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
    return fu.has_value() ? std::expected<bool, herald::types::APIError>(fuseNext) : std::unexpected(fu.error());
}

/// @brief Runs one PP speculative verify layer (`REQ-020-02`).
auto SpecOps::runVerifyLayerPp(
    Qwen4ExpModelRunner& runner,
    std::size_t il,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool normReady) -> std::expected<bool, herald::types::APIError>
{
    LayerWeights& layer                                      = runner.m_layers[il];
    DeviceSlot& dev                                          = runner.m_devices[layer.deviceIdx];
    const std::size_t batch                                  = tokens.size();
    const std::expected<bool, herald::types::APIError> ready = prepareVerifyLayerPp(runner, dev, il, tokens, normReady);
    if (!ready.has_value()) {
        return ready;
    }
    const std::expected<void, herald::types::APIError> h = *ready
        ? runner.runHcMixPostNormBatch(dev, layer.hcAttnDownInject, layer.hcAttnUp, batch)
        : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { layer.hcAttnNormDev, layer.hcAttnNormElems, &layer.hcAttnDownInject, &layer.hcAttnUp }, batch);
    if (!h.has_value()) {
        return std::unexpected(h.error());
    }
    const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
        ? runVerifyRecurrentPp(runner, dev, layer, batch)
        : runVerifyAttention(runner, dev, layer, nullptr, { startPos, batch });
    if (!sub.has_value()) {
        return std::unexpected(sub.error());
    }
    return finishVerifyLayerPp(runner, dev, il, batch);
}

/// @brief Runs on-device (when allocated) or host PLE batch step capturing rollback state (`REQ-020-02`, `REQ-021-02`).
auto SpecOps::runVerifyPlePp(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens) -> std::expected<void, herald::types::APIError>
{
    if ((layer.pleConvRingDev != compute::invalidBufferId) && (layer.pleConvRingPrevDev != compute::invalidBufferId) && (layer.pleHistLen > 0U)) {
        const std::expected<void, herald::types::APIError> syncOk = runner.syncPleRingToDevice(dev, layer);
        if (!syncOk) {
            return syncOk;
        }
        const std::size_t ringBytes                           = layer.pleHistLen * static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
        layer.pleVerifySavedHead                              = layer.pleRingHead;
        const std::expected<void, herald::types::APIError> cp = detail::wrapCompute(dev.backend->copyBuffer(layer.pleConvRingPrevDev, layer.pleConvRingDev, ringBytes));
        if (!cp) {
            return cp;
        }
        return runner.runPleLayerBatchDevice(dev, layer, tokens, runner.m_tokHistory, false);
    }
    const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatch(dev, runner.m_hBatchResHc, layer, tokens, true);
    if (!p) {
        return p;
    }
    return detail::wrapCompute(dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
}

/// @brief Computes batched output logits for PP speculative verify (`REQ-020-02`).
auto SpecOps::computeVerifyLogitsPp(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& outDev,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                               = runner.m_config;
    const bool broadcast                                  = (runner.m_outputHcNormElems == c.hiddenDim);
    const std::expected<void, herald::types::APIError> n2 = detail::wrapCompute(outDev.backend->groupedRmsNorm({ outDev.bufBatchHcIn, outDev.bufBatchResHc, runner.m_outputHcNormDev, batch * c.hcCount, c.hiddenDim, broadcast, c.rmsEps, c.hcCount }));
    if (!n2) {
        return n2;
    }
    const std::expected<void, herald::types::APIError> d2 = runner.matMat(outDev, outDev.bufBatchHcLo, runner.m_outputHcDown, outDev.bufBatchHcIn, batch);
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> a2 = detail::wrapCompute(outDev.backend->hcActivateLo(outDev.bufBatchHcLo, batch * c.hcLowRank, c.hcCount, 1));
    if (!a2) {
        return a2;
    }
    const std::expected<void, herald::types::APIError> u2 = runner.matMat(outDev, outDev.bufBatchHcGate, runner.m_outputHcUp, outDev.bufBatchHcLo, batch);
    if (!u2) {
        return u2;
    }
    const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(outDev.backend->hcCombineStreams({ outDev.bufBatchMixed, outDev.bufBatchHcIn, outDev.bufBatchHcGate, c.hcCount, c.hiddenDim, batch }));
    if (!cs) {
        return cs;
    }
    const std::expected<void, herald::types::APIError> lm = runner.matMat(outDev, outDev.bufVerifyLogits, runner.m_lmHead, outDev.bufBatchMixed, batch);
    if (lm) {
        (void)outDev.backend->flush();
    }
    return lm;
}

/// @brief Runs optional rank-0 PLE verify step and broadcasts updated residual to TP ranks (`REQ-020-02`).
auto SpecOps::runVerifyPleAndBroadcastTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    bool normReady) -> std::expected<bool, herald::types::APIError>
{
    if (!layer.hasPle) {
        return normReady;
    }
    DeviceSlot& devPle                                     = runner.m_devices[runner.m_pleDeviceIdx];
    const std::expected<void, herald::types::APIError> ok2 = runVerifyPlePp(runner, devPle, layer, tokens);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const bool hasDevRing = (layer.pleConvRingDev != compute::invalidBufferId) && (layer.pleConvRingPrevDev != compute::invalidBufferId) && (layer.pleHistLen > 0U);
    if (hasDevRing) {
        const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(devPle.backend->download(devPle.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!dl) {
            return std::unexpected(dl.error());
        }
    }
    const std::expected<void, herald::types::APIError> b = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        if (hasDevRing && (r == runner.m_pleDeviceIdx)) {
            return { };
        }
        return detail::wrapCompute(runner.m_devices[r].backend->uploadAsync(runner.m_devices[r].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    });
    return b ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(b.error());
}

/// @brief Returns `true` when TP verify all-reduce should use FP16 wire staging (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::useVerifyFp16AllReduce(const Qwen4ExpModelRunner& runner, std::size_t batch) noexcept -> bool
{
    return (batch >= 16U)
        && (runner.m_devices[0].backend->info().kind != compute::BackendKind::CpuReference)
        && (runner.m_devices[0].bufBatchAllReduceF16 != compute::invalidBufferId);
}

/// @brief Ensures persistent TP verify staging vectors hold at least `count` elements (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::ensureVerifyTpStaging(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) -> void
{
    const std::size_t redCount = (runner.m_tpSize == 2U) ? (2U * count) : count;
    if (useF16) {
        for (std::size_t r = 0U; r < runner.m_tpSize; ++r) {
            runner.m_hTpPartialsF16[r].resize(std::max(runner.m_hTpPartialsF16[r].size(), count));
        }
        runner.m_hTpReducedF16.resize(std::max(runner.m_hTpReducedF16.size(), redCount));
        return;
    }
    for (std::size_t r = 0U; r < runner.m_tpSize; ++r) {
        runner.m_hTpPartials[r].resize(std::max(runner.m_hTpPartials[r].size(), count));
    }
    runner.m_hTpReduced.resize(std::max(runner.m_hTpReduced.size(), redCount));
}

/// @brief Downloads one rank's verify `bufBatchBlockOut` partial into host staging (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::downloadVerifyPartial(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t rank,
    std::size_t count,
    bool useF16) noexcept -> std::expected<void, herald::types::APIError>
{
    if (useF16) {
        const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f32ToF16(dev.bufBatchAllReduceF16, dev.bufBatchBlockOut, count));
        if (!c) {
            return c;
        }
        if (runner.m_tpSize == 2U) {
            // Round local partial identically through IEEE binary16 before on-device peer sum.
            const std::expected<void, herald::types::APIError> rt = detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count));
            if (!rt) {
                return rt;
            }
        }
        return detail::wrapCompute(dev.backend->download(dev.bufBatchAllReduceF16, std::as_writable_bytes(std::span(runner.m_hTpPartialsF16[rank].data(), count))));
    }
    return detail::wrapCompute(dev.backend->download(dev.bufBatchBlockOut, std::as_writable_bytes(std::span(runner.m_hTpPartials[rank].data(), count))));
}

/// @brief Uploads peer partial or reduced verify `blockOut` into `dev` asynchronously (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::uploadVerifyReducedAsync(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t rank,
    std::size_t count,
    bool useF16) noexcept -> std::expected<void, herald::types::APIError>
{
    if (runner.m_tpSize == 2U) {
        const std::size_t peer = 1U - rank;
        if (useF16) {
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpReducedF16.data() + (peer * count), count))));
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchMixed, dev.bufBatchAllReduceF16, count));
            return c ? detail::wrapCompute(dev.backend->add(dev.bufBatchBlockOut, dev.bufBatchBlockOut, dev.bufBatchMixed, count)) : c;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchMixed, std::as_bytes(std::span(runner.m_hTpReduced.data() + (peer * count), count))));
        return u ? detail::wrapCompute(dev.backend->add(dev.bufBatchBlockOut, dev.bufBatchBlockOut, dev.bufBatchMixed, count)) : u;
    }
    if (useF16) {
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpReducedF16.data(), count))));
        if (!u) {
            return u;
        }
        return detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count));
    }
    return detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchBlockOut, std::as_bytes(std::span(runner.m_hTpReduced.data(), count))));
}

/// @brief Reduces host verify partials into persistent reduced staging (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::reduceVerifyPartials(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) noexcept -> void
{
    if (runner.m_tpSize == 2U) {
        // REQ-019-06, REQ-020-02: snapshot 2-rank partials between barriers so rank r cannot overwrite
        // m_hTpPartials[r] while peer (1 - r) is still uploading the prior partial.
        if (useF16) {
            std::memcpy(runner.m_hTpReducedF16.data(), runner.m_hTpPartialsF16[0].data(), count * sizeof(std::uint16_t));
            std::memcpy(runner.m_hTpReducedF16.data() + count, runner.m_hTpPartialsF16[1].data(), count * sizeof(std::uint16_t));
        } else {
            std::memcpy(runner.m_hTpReduced.data(), runner.m_hTpPartials[0].data(), count * sizeof(float));
            std::memcpy(runner.m_hTpReduced.data() + count, runner.m_hTpPartials[1].data(), count * sizeof(float));
        }
        return;
    }
    if (useF16) {
        std::uint16_t* dst = runner.m_hTpReducedF16.data();
        for (std::size_t i = 0U; i < count; ++i) {
            float sum = 0.0F;
            for (std::size_t r = 0U; r < runner.m_tpSize; ++r) {
                sum += gguf::fp16ToFloat32(runner.m_hTpPartialsF16[r][i]);
            }
            dst[i] = gguf::float32ToFp16(sum);
        }
        return;
    }
    float* dst = runner.m_hTpReduced.data();
    std::memcpy(dst, runner.m_hTpPartials[0].data(), count * sizeof(float));
    for (std::size_t r = 1U; r < runner.m_tpSize; ++r) {
        const float* src = runner.m_hTpPartials[r].data();
        for (std::size_t i = 0U; i < count; ++i) {
            dst[i] += src[i];
        }
    }
}

/// @brief Flushes pending FFN residual and runs optional PLE step before a TP verify layer (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::prepareVerifyPleTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    bool pendingFfn,
    bool useF16) -> std::expected<bool, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t batch = tokens.size();
    const std::size_t count = batch * c.hiddenDim;
    if (pendingFfn) {
        const std::expected<void, herald::types::APIError> fl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                      = runner.m_devices[r];
            const std::expected<void, herald::types::APIError> u = uploadVerifyReducedAsync(runner, dev, r, count, useF16);
            return u ? detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch })) : u;
        });
        if (!fl) {
            return std::unexpected(fl.error());
        }
    }
    return runVerifyPleAndBroadcastTp(runner, layer, tokens, false);
}

/// @brief Returns `true` when TP rank `r` should record a DFlash2 tap for layer `il` (`REQ-019-06`, `REQ-021-02`).
auto SpecOps::shouldTapDflashVerify(
    const Qwen4ExpModelRunner& runner,
    std::size_t rank,
    std::size_t il) noexcept -> bool
{
    return (rank == runner.m_dflashDeviceIdx) && (runner.m_dflash != nullptr)
        && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0);
}

/// @brief Runs the attention barrier of one TP speculative verify layer (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::runVerifyAttnBarrierTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    const VerifyLayerCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t batch = ctx.tokens.size();
    const std::size_t count = batch * c.hiddenDim;
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev = runner.m_devices[r];
        LayerShard& sh  = layer.shards[r];
        bool localNorm  = ctx.normReady;
        if (ctx.pendingFfn) {
            const std::expected<void, herald::types::APIError> u = uploadVerifyReducedAsync(runner, dev, r, count, ctx.useF16);
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
            if (!rn) {
                return rn;
            }
            localNorm = true;
        }
        if (shouldTapDflashVerify(runner, r, ctx.il)) {
            const std::expected<void, herald::types::APIError> tp = runner.tapDflashLayer(dev, ctx.il, dev.bufBatchResHc, batch);
            if (!tp) {
                return tp;
            }
        }
        const std::expected<void, herald::types::APIError> h = localNorm
            ? runner.runHcMixPostNormBatch(dev, sh.hcAttnDownInject, sh.hcAttnUp, batch)
            : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { sh.hcAttnNormDev, sh.hcAttnNormElems, &sh.hcAttnDownInject, &sh.hcAttnUp }, batch);
        if (!h) {
            return h;
        }
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? runVerifyRecurrentTp(runner, dev, sh, batch)
            : runVerifyAttention(runner, dev, layer, &sh, { ctx.startPos, batch });
        return sub ? downloadVerifyPartial(runner, dev, r, count, ctx.useF16) : sub;
    });
}

/// @brief Runs the FFN barrier of one TP speculative verify layer (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::runVerifyFfnBarrierTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    const VerifyLayerCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t batch = ctx.tokens.size();
    const std::size_t count = batch * c.hiddenDim;
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                      = runner.m_devices[r];
        LayerShard& sh                                       = layer.shards[r];
        const std::expected<void, herald::types::APIError> u = uploadVerifyReducedAsync(runner, dev, r, count, ctx.useF16);
        if (!u) {
            return u;
        }
        const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
        if (!rn2) {
            return rn2;
        }
        const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch);
        if (!fm) {
            return fm;
        }
        const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, layer, sh, batch);
        return m ? downloadVerifyPartial(runner, dev, r, count, ctx.useF16) : m;
    });
}

/// @brief Runs one TP speculative verify layer with 2 `parallelDevices` barriers (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::runVerifyLayerTp(
    Qwen4ExpModelRunner& runner,
    std::size_t il,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool pendingFfn) -> std::expected<bool, herald::types::APIError>
{
    LayerWeights& layer     = runner.m_layers[il];
    const std::size_t count = tokens.size() * runner.m_config.hiddenDim;
    const bool useF16       = useVerifyFp16AllReduce(runner, tokens.size());
    bool normReady          = false;
    if (layer.hasPle) {
        const std::expected<bool, herald::types::APIError> ready = prepareVerifyPleTp(runner, layer, tokens, pendingFfn, useF16);
        if (!ready.has_value()) {
            return ready;
        }
        normReady  = *ready;
        pendingFfn = false;
    }
    ensureVerifyTpStaging(runner, count, useF16);
    const VerifyLayerCtx ctx { il, tokens, startPos, normReady, pendingFfn, useF16 };
    const std::expected<void, herald::types::APIError> s1 = runVerifyAttnBarrierTp(runner, layer, ctx);
    if (!s1) {
        return std::unexpected(s1.error());
    }
    reduceVerifyPartials(runner, count, useF16);
    const std::expected<void, herald::types::APIError> s2 = runVerifyFfnBarrierTp(runner, layer, ctx);
    if (!s2) {
        return std::unexpected(s2.error());
    }
    reduceVerifyPartials(runner, count, useF16);
    return true;
}
/// @endcond

} // namespace herald::runner
