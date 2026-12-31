// REQ-019-04, REQ-008, REQ-019-01.
#include "ForwardOps.hpp"

namespace herald::runner {

namespace {

    /// @brief Attempts fused `F16` hyper-connection up-projection and stream combination (`REQ-019-40`).
    /// @param[in,out] backend Compute backend owning the hyper-connection buffers.
    /// @param[in] params Dimensions and buffer IDs for `hcUpCombine`.
    /// @return `true` on fused completion, `false` on `NotSupported`, or an `APIError`.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-40
    [[nodiscard]] std::expected<bool, herald::types::APIError> tryHcUpCombineF16(
        compute::Backend& backend,
        const compute::HcUpCombineParams& params) noexcept
    {
        const std::expected<void, compute::ErrorCode> fr = backend.hcUpCombine(params);
        if (fr.has_value()) {
            return true;
        }
        if (fr.error() == compute::ErrorCode::NotSupported) {
            return false;
        }
        return std::unexpected(detail::wrapCompute(fr).error());
    }

} // namespace

/// @cond INTERNAL
/// @brief Overlap independent vocabulary projections on the two pipeline queues.
/// @details REQ-019-15 preserves token order in disjoint buffers until the sampler selects its reduction.
///          REQ-019-19 transfers the hidden vector before the peer projection consumes it.
/// @param[in,out] runner Pipeline owner after final hidden-state mixing.
/// @return Success once both projections are queued, or the first backend error.
/// @throws std::bad_alloc if error construction fails.
auto ForwardOps::projectVocabulary(Qwen4ExpModelRunner& runner) -> std::expected<void, herald::types::APIError>
{
    DeviceSlot& peer = runner.m_devices.front();
    DeviceSlot& out  = runner.m_devices[runner.m_outputDeviceIdx];
    if (peer.tailLogits.empty()) {
        return runner.matVec(out, out.bufLogits, runner.m_lmHead, out.bufMixed);
    }
    const std::span<float> mixed(runner.m_hMixed);
    const std::expected<void, herald::types::APIError> read = detail::wrapCompute(out.backend->download(out.bufMixed, std::as_writable_bytes(mixed)));
    if (!read) {
        return read;
    }
    const std::expected<void, herald::types::APIError> local = runner.matVec(out, out.bufLogits, runner.m_lmHead, out.bufMixed);
    if (!local) {
        return local;
    }
    // OpenCL 1.2 §5.13. Submit the output partition before the peer transfer.
    const std::expected<void, herald::types::APIError> submit = detail::wrapCompute(out.backend->flush());
    if (!submit) {
        return submit;
    }
    // REQ-019-19. The peer owns a copy even if projection submission fails and the runner reuses mixed.
    const std::expected<void, herald::types::APIError> copy = detail::wrapCompute(peer.backend->uploadStaged(peer.bufMixed, std::as_bytes(mixed)));
    if (!copy) {
        return copy;
    }
    // REQ-019-17. Queue the peer projection ahead of its reduction or blocking gather.
    return runner.matVec(peer, peer.bufLogits, peer.vocabularyTail, peer.bufMixed);
}

/// @brief Projects fused or split DeltaNet inputs and runs causal conv1d SiLU (`REQ-019-34`).
/// @satisfies REQ-019-34
auto ForwardOps::projectSingleRecurrent(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::size_t convDim) noexcept -> std::expected<void, herald::types::APIError>
{
    const bool fusedQkv = (layer.attnQkvGate.id != compute::invalidBufferId);
    if (fusedQkv) {
        const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufQkvGate, layer.attnQkvGate, dev.bufMixed);
        if (!ok) {
            return ok;
        }
    } else {
        const std::expected<void, herald::types::APIError> okQ = runner.matVec(dev, dev.bufQkv, layer.attnQkv, dev.bufMixed);
        if (!okQ) {
            return okQ;
        }
        const std::expected<void, herald::types::APIError> okG = runner.matVec(dev, dev.bufZGate, layer.attnGate, dev.bufMixed);
        if (!okG) {
            return okG;
        }
    }
    const std::expected<void, herald::types::APIError> okB = runner.matVec(dev, dev.bufBetaAlpha, layer.ssmBetaAlpha, dev.bufMixed);
    if (!okB) {
        return okB;
    }
    const compute::BufferId qkvBuf = fusedQkv ? dev.bufQkvGate : dev.bufQkv;
    return detail::wrapCompute(dev.backend->causalConv1dSilu({ dev.bufConvOut, layer.convState, qkvBuf, layer.ssmConv1d.id, convDim, runner.m_config.ssmConvKernel }));
}

/// @brief Runs single-token recurrent Gated DeltaNet sublayer (`REQ-019-04`, `REQ-019-34`).
/// @satisfies REQ-019-34
auto ForwardOps::runRecurrentSublayer(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::size_t keyDim                               = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
    const std::size_t valDim                               = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
    const std::size_t convDim                              = keyDim * 2 + valDim;
    const std::expected<void, herald::types::APIError> ok5 = projectSingleRecurrent(runner, dev, layer, convDim);
    if (!ok5) {
        return ok5;
    }
    const bool fusedQkv                                    = (layer.attnQkvGate.id != compute::invalidBufferId);
    const compute::BufferId gateBuf                        = fusedQkv ? dev.bufQkvGate : dev.bufZGate;
    const std::size_t gateOff                              = fusedQkv ? convDim : 0U;
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepare({ dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, layer.ssmDtBias.id, layer.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, c.ssmTimeStepRank }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetStep({ dev.bufGdnOut, layer.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, c.ssmTimeStepRank, c.ssmStateSize }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufGdnOut, dev.bufGdnOut, gateBuf, layer.ssmNorm.id, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, gateOff }));
    if (!ok2) {
        return ok2;
    }
    return runner.matVec(dev, dev.bufBlockOut, layer.ssmOut, dev.bufGdnOut);
}

/// @brief Runs QSA sparse or dense attention core for one full-attention layer (`REQ-019-04`).
auto ForwardOps::runAttentionCore(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::size_t position,
    float attnScale) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    if (!layer.hasQsa) {
        return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
    }
    const std::size_t idxDim                               = c.indexerKeyLength;
    const std::size_t idxHeads                             = c.indexerHeadCount;
    const std::size_t cr                                   = c.indexerCompressRatio;
    const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
    const std::expected<void, herald::types::APIError> ok6 = runner.matVec(dev, dev.bufIdxKRaw, layer.indexKProj, dev.bufMixed);
    if (!ok6) {
        return ok6;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ layer.idxKPoolCache, layer.idxKRawRing, dev.bufIdxKRaw, layer.indexKNorm.id, position, 1, idxDim, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    if (position + 1 <= c.indexerTopK) {
        return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
    }
    const std::expected<void, herald::types::APIError> ok4 = runner.matVec(dev, dev.bufIdxQ, layer.indexQProj, dev.bufMixed);
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufIdxQ, dev.bufIdxQ, layer.indexQNorm.id, idxHeads, idxDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, layer.idxKPoolCache, position, 1, idxHeads, idxDim, cr, c.indexerTopK }));
    if (!ok2) {
        return ok2;
    }
    return detail::wrapCompute(dev.backend->gqaAttentionSparse({ dev.bufAttnOut, dev.bufQ, layer.kCache, layer.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, c.numQHeads, c.numKVHeads, c.headDim, maxSel, attnScale, runner.m_options.kvCacheType }));
}

/// @brief Runs single-token full GQA/QSA attention sublayer (`REQ-019-04`).
auto ForwardOps::runAttentionSublayer(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::size_t position,
    float attnScale) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::size_t qDim                                 = static_cast<std::size_t>(c.numQHeads) * c.headDim;
    const std::expected<void, herald::types::APIError> ok9 = runner.matVec(dev, dev.bufQFull, layer.attnQ, dev.bufMixed);
    if (!ok9) {
        return ok9;
    }
    const std::expected<void, herald::types::APIError> ok8 = runner.matVec(dev, dev.bufK, layer.attnK, dev.bufMixed);
    if (!ok8) {
        return ok8;
    }
    const std::expected<void, herald::types::APIError> ok7 = runner.matVec(dev, dev.bufV, layer.attnV, dev.bufMixed);
    if (!ok7) {
        return ok7;
    }
    // REQ-008 / REQ-019-04: fused split + per-head RMSNorm + NeoX RoPE avoids global Q round-trip.
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufQ, dev.bufQGate, dev.bufQFull, layer.attnQNorm.id, c.numQHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ layer.kCache, layer.vCache, dev.bufK, dev.bufV, layer.attnKNorm.id, c.numKVHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps, runner.m_options.kvCacheType }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = runAttentionCore(runner, dev, layer, position, attnScale);
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, qDim));
    if (!ok2) {
        return ok2;
    }
    return runner.matVec(dev, dev.bufBlockOut, layer.attnOutput, dev.bufAttnOut);
}

/// @brief Injects FFN residual and fuses next norm when staying on device (`REQ-019-04`).
auto ForwardOps::injectResidualAndMaybeNorm(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t il,
    std::size_t curDev,
    bool computeLogits) noexcept -> std::expected<bool, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const bool hasNextSame  = (il + 1 < runner.m_layers.size())
        && (runner.m_layers[il + 1].deviceIdx == curDev)
        && !runner.m_layers[il + 1].hasPle;
    if (hasNextSame) {
        const LayerWeights& next                              = runner.m_layers[il + 1];
        const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, next.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, next.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
        return ok ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(ok.error());
    }
    const bool fuseOut = (il + 1 == runner.m_layers.size()) && computeLogits && (curDev == runner.m_outputDeviceIdx);
    if (fuseOut) {
        const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, runner.m_outputHcNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_outputHcNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
        return ok ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(ok.error());
    }
    const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
    return ok ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(ok.error());
}

/// @brief Moves `bufResHc` between two device slots across a pipeline boundary (`REQ-019-04`).
/// @details REQ-019-19 keeps the producer read blocking and orders the destination write before its next layer.
/// @param[in,out] runner Owner of the reusable host residual.
/// @param[in] srcDev Producing device index.
/// @param[in] dstDev Consuming device index.
/// @return The first transfer error or successful submission.
/// @throws None (noexcept).
/// @satisfies REQ-019-19
auto ForwardOps::transferResidual(
    Qwen4ExpModelRunner& runner,
    std::size_t srcDev,
    std::size_t dstDev) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
    if (!dl) {
        return dl;
    }
    // REQ-019-19. Queue order protects the device input while the host reuses the residual.
    return detail::wrapCompute(runner.m_devices[dstDev].backend->uploadStaged(runner.m_devices[dstDev].bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
}

/// @brief Runs optional PLE step on device or host fallback (`REQ-019-04`).
auto ForwardOps::runLayerPleIfPresent(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::uint32_t tokenId,
    bool preUploaded) -> std::expected<void, herald::types::APIError>
{
    if (layer.pleConvRingDev != compute::invalidBufferId) {
        return runner.runPleLayerDevice(dev, layer, tokenId, preUploaded);
    }
    const std::expected<void, herald::types::APIError> dl2 = detail::wrapCompute(dev.backend->download(dev.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
    if (!dl2) {
        return dl2;
    }
    const std::expected<void, herald::types::APIError> p = runner.runPleLayer(dev, runner.m_hResHc, layer, tokenId);
    if (!p) {
        return p;
    }
    return detail::wrapCompute(dev.backend->uploadStaged(dev.bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
}

/// @brief Runs optional DFlash2 tap and PLE injection before a single-token layer (`REQ-019-04`).
auto ForwardOps::prepareSingleLayer(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t il,
    std::uint32_t tokenId,
    std::pair<bool, bool> preUpAndNorm) -> std::expected<bool, herald::types::APIError>
{
    LayerWeights& layer = runner.m_layers[il];
    if ((runner.m_dflash != nullptr) && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0)) {
        const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufResHc, 1);
        if (!t) {
            return std::unexpected(t.error());
        }
    }
    if (layer.hasPle) {
        const std::expected<void, herald::types::APIError> p = runLayerPleIfPresent(runner, dev, layer, tokenId, preUpAndNorm.first);
        if (!p) {
            return std::unexpected(p.error());
        }
        return false;
    }
    return preUpAndNorm.second;
}

/// @brief Executes one trunk layer during single-token forward pass (`REQ-019-04`).
auto ForwardOps::runSingleLayerStep(
    Qwen4ExpModelRunner& runner,
    std::size_t il,
    std::uint32_t tokenId,
    std::size_t position,
    std::pair<std::size_t, std::size_t>& statePair) -> std::expected<void, herald::types::APIError>
{
    LayerWeights& layer                                          = runner.m_layers[il];
    DeviceSlot& dev                                              = runner.m_devices[layer.deviceIdx];
    const std::expected<bool, herald::types::APIError> normReady = prepareSingleLayer(runner, dev, il, tokenId, { il == statePair.second, (statePair.first & 1U) != 0U });
    if (!normReady.has_value()) {
        return std::unexpected(normReady.error());
    }
    const std::expected<void, herald::types::APIError> mix = *normReady
        ? runner.runHcMixPostNormDevice(dev, layer.hcAttnDownInject, layer.hcAttnUp)
        : runner.runHcMixDevice(dev, layer.hcAttnNormDev, layer.hcAttnNormElems, layer.hcAttnDownInject, layer.hcAttnUp);
    if (!mix) {
        return mix;
    }
    const float attnScale                                  = 1.0F / std::sqrt(static_cast<float>(runner.m_config.headDim));
    const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
        ? runRecurrentSublayer(runner, dev, layer)
        : runAttentionSublayer(runner, dev, layer, position, attnScale);
    if (!sub) {
        return sub;
    }
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
    if (!rn2) {
        return rn2;
    }
    const std::expected<void, herald::types::APIError> fm2 = runner.runHcMixPostNormDevice(dev, layer.hcFfnDownInject, layer.hcFfnUp);
    if (!fm2) {
        return fm2;
    }
    const std::expected<void, herald::types::APIError> moe = runner.runMoeFfn(dev, layer);
    if (!moe) {
        return moe;
    }
    const std::expected<bool, herald::types::APIError> nextNorm = injectResidualAndMaybeNorm(runner, dev, il, layer.deviceIdx, (statePair.first & 2U) != 0U);
    if (!nextNorm.has_value()) {
        return std::unexpected(nextNorm.error());
    }
    statePair.first = (statePair.first & ~1ULL) | (*nextNorm ? 1ULL : 0ULL);
    return { };
}

/// @brief Embeds `tokenId`, uploads to `curDev`, and optionally pre-uploads PLE row (`REQ-019-04`).
/// @details REQ-019-19 separates the lifetime of both embedding rows from the next token.
/// @param[in,out] runner Owner of the embedding and host scratch buffers.
/// @param[in] tokenId Input token.
/// @param[in] curDev Initial device index.
/// @return The preloaded layer index, the missing-layer sentinel or an upload error.
/// @throws std::bad_alloc if host allocation fails.
/// @satisfies REQ-019-19
auto ForwardOps::embedAndUploadToken(
    Qwen4ExpModelRunner& runner,
    std::uint32_t tokenId,
    std::size_t curDev) -> std::expected<std::size_t, herald::types::APIError>
{
    const std::size_t hidden = runner.m_config.hiddenDim;
    const std::byte* embRow  = runner.m_tokEmbd.data + static_cast<std::size_t>(tokenId) * runner.m_tokEmbd.rowBytes;
    if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, runner.m_hResHc.data())) {
        return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
    }
    for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
        std::memcpy(runner.m_hResHc.data() + s * hidden, runner.m_hResHc.data(), hidden * sizeof(float));
    }
    // REQ-019-19. A later preparation failure can return before either upload finishes.
    const std::expected<void, herald::types::APIError> up = detail::wrapCompute(runner.m_devices[curDev].backend->uploadStaged(runner.m_devices[curDev].bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
    if (!up) {
        return std::unexpected(up.error());
    }
    const std::size_t prePle = findPreUploadedPleLayer(runner.m_layers, curDev);
    // REQ-019-31. The sentinel routes the read through the consumer after layer zero submits.
    if (shouldDeferPle(runner.m_layers, prePle, runner.m_pleUsePread)) {
        return runner.m_layers.size();
    }
    if (prePle < runner.m_layers.size()) {
        const std::expected<void, herald::types::APIError> p2 = runner.preparePleEmbeddingHost(tokenId);
        if (!p2) {
            return std::unexpected(p2.error());
        }
        const std::expected<void, herald::types::APIError> pu = detail::wrapCompute(runner.m_devices[curDev].backend->uploadStaged(runner.m_devices[curDev].bufPleEmb, std::as_bytes(std::span(runner.m_hPleEmb))));
        if (!pu) {
            return std::unexpected(pu.error());
        }
    }
    return prePle;
}

/// @brief Check whether the first layer can cover the positional reads.
/// @details REQ-019-31 relies on the first submission under OpenCL 1.2 §5.13.
/// @param[in] layers Ordered layer assignments.
/// @param[in] candidate Unique device embedding layer or the layer count.
/// @param[in] positionalReads True for file-backed positional reads.
/// @return True for an independent predecessor on the same queue.
/// @throws None (noexcept).
/// @satisfies REQ-019-31
auto ForwardOps::shouldDeferPle(std::span<const LayerWeights> layers, std::size_t candidate, bool positionalReads) noexcept -> bool
{
    return positionalReads && (candidate == 1U) && (layers.size() > 1U) && !layers[0].hasPle
        && layers[1].hasPle && (layers[0].deviceIdx == layers[1].deviceIdx);
}

/// @brief Check the periodic submission after one layer.
/// @details REQ-019-24. OpenCL 1.2 §5.13 makes a blocking handoff read flush the source queue.
/// @param[in] layers Ordered device assignments.
/// @param[in] layer Global layer index.
/// @param[in] localIndex Zero-based index within the current stage.
/// @return True if the scheduled flush is still necessary.
/// @throws None (noexcept).
/// @satisfies REQ-019-24
auto ForwardOps::shouldFlushLayer(std::span<const LayerWeights> layers, std::size_t layer, std::size_t localIndex) noexcept -> bool
{
    if (((localIndex % 4U) != 0U) || (layer >= layers.size())) {
        return false;
    }
    // REQ-019-24. Only a device transition guarantees the next operation is a blocking read.
    return (layer + 1U == layers.size()) || (layers[layer + 1U].deviceIdx == layers[layer].deviceIdx);
}

/// @brief Runs all trunk layers for single-token forward pass (`REQ-019-04`).
auto ForwardOps::runAllSingleLayers(
    Qwen4ExpModelRunner& runner,
    std::uint32_t tokenId,
    std::size_t position,
    std::size_t curDev,
    std::pair<std::size_t, std::size_t>& statePair) -> std::expected<std::pair<std::size_t, bool>, herald::types::APIError>
{
    std::size_t layersOnCurDev = 0;
    for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
        if (runner.m_layers[il].deviceIdx != curDev) {
            const std::expected<void, herald::types::APIError> tr = transferResidual(runner, curDev, runner.m_layers[il].deviceIdx);
            if (!tr) {
                return std::unexpected(tr.error());
            }
            curDev = runner.m_layers[il].deviceIdx;
            statePair.first &= ~1ULL;
            layersOnCurDev = 0;
        }
        const std::expected<void, herald::types::APIError> st = runSingleLayerStep(runner, il, tokenId, position, statePair);
        if (!st) {
            return std::unexpected(st.error());
        }
        // REQ-019-04 / OpenCL 1.2 §5.13: submit early, then overlap subsequent
        // groups with host dispatch without waiting for queue completion.
        if (shouldFlushLayer(runner.m_layers, il, layersOnCurDev)) {
            (void)runner.m_devices[curDev].backend->flush();
        }
        ++layersOnCurDev;
    }
    return std::pair<std::size_t, bool> { curDev, (statePair.first & 1ULL) != 0ULL };
}

/// @brief Computes output logits and updates MTP hidden carry buffer (`REQ-019-04`).
auto ForwardOps::finalizeForwardOutput(
    Qwen4ExpModelRunner& runner,
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits,
    bool normReady) -> std::expected<void, herald::types::APIError>
{
    DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
    if (computeLogits) {
        const std::expected<void, herald::types::APIError> mix = normReady
            ? runner.runHcMixPostNormDevice(outDev, runner.m_outputHcDown, runner.m_outputHcUp)
            : runner.runHcMixDevice(outDev, runner.m_outputHcNormDev, runner.m_outputHcNormElems, runner.m_outputHcDown, runner.m_outputHcUp);
        if (!mix) {
            return mix;
        }
        const std::expected<void, herald::types::APIError> lm = ForwardOps::projectVocabulary(runner);
        if (!lm) {
            return lm;
        }
    }
    if (!runner.m_mtpActive || !runner.m_mtp) {
        return { };
    }
    const std::size_t hcBytes                             = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
    const std::expected<void, herald::types::APIError> c0 = detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpChainHidden, outDev.bufResHc, hcBytes));
    if (!c0) {
        return c0;
    }
    if (position > 0) {
        const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&tokenId, 1), false, false, position - 1, position, false });
        if (!m) {
            return m;
        }
    }
    return detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcBytes));
}
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::matVec(
    DeviceSlot& dev,
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId vec) const noexcept
{
    const MatVecCall call { dst, w.id, w.type, w.rows, w.cols, vec };
    std::expected<void, compute::ErrorCode> res = dispatchMatVecBase(*dev.backend, call);
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        res = dispatchMatVecKQuant(*dev.backend, call);
    }
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        return std::unexpected(detail::runnerError("Unsupported device matVec weight type", "unsupported_type"));
    }
    return detail::wrapCompute(res, "matvec_failed");
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixPostNormDevice(
    DeviceSlot& dev,
    const DeviceWeight& downInject,
    const DeviceWeight& up) const noexcept
{
    const std::size_t hc                                   = m_config.hcCount;
    const std::size_t h                                    = m_config.hiddenDim;
    const std::size_t loDim                                = m_config.hcLowRank;
    const std::expected<void, herald::types::APIError> ok2 = this->matVec(dev, dev.bufHcLo, downInject, dev.bufHcIn);
    if (!ok2) {
        return ok2;
    }
    if ((up.type == gguf::TensorType::Q8_0) && ((loDim % 32) == 0)) {
        const std::expected<void, compute::ErrorCode> fr = dev.backend->hcUpCombineQ80({ dev.bufMixed, dev.bufHcIn, up.id, dev.bufHcLo, hc, h, loDim, 1 });
        if (fr) {
            return { };
        }
        if (fr.error() != compute::ErrorCode::NotSupported) {
            return detail::wrapCompute(fr);
        }
    }
    if (up.type == gguf::TensorType::F16) {
        // REQ-019-40: fuse hcActivateLo + FP16 up-projection + stream combination to eliminate 97 launches/token.
        const std::expected<bool, herald::types::APIError> fused = tryHcUpCombineF16(
            *dev.backend, { dev.bufMixed, dev.bufHcIn, up.id, dev.bufHcLo, hc, h, loDim, loDim + hc, 1U, true });
        if (!fused) {
            return std::unexpected(fused.error());
        }
        if (*fused) {
            return { };
        }
    }
    const std::expected<void, herald::types::APIError> act2 = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufHcLo, loDim, hc));
    if (!act2) {
        return act2;
    }
    const std::expected<void, herald::types::APIError> u = matVec(dev, dev.bufHcGate, up, dev.bufHcLo);
    if (!u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->hcCombineStreams({ dev.bufMixed, dev.bufHcIn, dev.bufHcGate, hc, h }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixDevice(
    DeviceSlot& dev,
    compute::BufferId normWeightDev,
    std::size_t normElems,
    const DeviceWeight& downInject,
    const DeviceWeight& up) const noexcept
{
    const std::size_t hc                                 = m_config.hcCount;
    const std::size_t h                                  = m_config.hiddenDim;
    const bool broadcast                                 = (normElems == h);
    const std::expected<void, herald::types::APIError> n = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufHcIn, dev.bufResHc, normWeightDev, hc, h, broadcast, m_config.rmsEps }));
    if (!n) {
        return n;
    }
    return this->runHcMixPostNormDevice(dev, downInject, up);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayer(
    DeviceSlot& dev,
    std::vector<float>& resHc,
    LayerWeights& layer,
    std::uint32_t tokenId)
{
    const std::expected<void, herald::types::APIError> ok2 = ForwardOps::lookupPleRows(*this, tokenId);
    if (!ok2) {
        return ok2;
    }
    const std::expected<void, herald::types::APIError> up2 = detail::wrapCompute(dev.backend->uploadStaged(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb))));
    if (!up2) {
        return up2;
    }
    const std::expected<void, herald::types::APIError> k2 = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb);
    if (!k2) {
        return k2;
    }
    const std::expected<void, herald::types::APIError> v2 = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb);
    if (!v2) {
        return v2;
    }
    const std::expected<void, herald::types::APIError> dk2 = detail::wrapCompute(dev.backend->download(dev.bufPleKey, std::as_writable_bytes(std::span(m_hPleKey))));
    if (!dk2) {
        return dk2;
    }
    const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(dev.backend->download(dev.bufPleVal, std::as_writable_bytes(std::span(m_hPleVal))));
    if (!dv) {
        return dv;
    }
    const detail::GroupedNormShape shape { m_config.hcCount, m_config.hiddenDim, m_config.rmsEps };
    detail::groupedRmsNorm(m_hPleKey.data(), layer.pleNormKey, shape, m_hPleKey.data());
    detail::groupedRmsNorm(resHc.data(), layer.pleNormQuery, shape, m_hPleQNorm.data());
    gatePleHost(m_hPleKey, m_hPleQNorm, m_hPleVal, { shape.groups, shape.groupSize }, m_hPleGated);
    detail::groupedRmsNorm(m_hPleGated.data(), layer.pleNormConv, shape, m_hPleConvIn.data());
    const PleConvArgs convArgs { &layer.pleConv1d, &layer.pleConvHistory, &m_hPleConvIn, &m_hPleGated, m_config.pleConvKernel, m_config.pleNgramSize };
    applyPleConvAndShift(convArgs, resHc);
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfn(
    DeviceSlot& dev,
    const LayerWeights& layer)
{
    if (layer.moeOnDevice) {
        return ForwardOps::runMoeDevice(*this, dev, layer);
    }
    m_hRouterLogits.assign(m_config.expertCount, 0.0F);
    return ForwardOps::runMoeHostFallback(*this, dev, layer);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    if (m_tensorParallel) {
        return forwardTokenTp(tokenId, position, computeLogits);
    }
    if (tokenId >= m_config.vocabSize) {
        return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
    }
    const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(position + 1);
    if (!kv) {
        return kv;
    }
    const std::size_t initDev                                        = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    const std::expected<std::size_t, herald::types::APIError> prePle = ForwardOps::embedAndUploadToken(*this, tokenId, initDev);
    if (!prePle) {
        return std::unexpected(prePle.error());
    }
    std::pair<std::size_t, std::size_t> statePair { computeLogits ? 2ULL : 0ULL, *prePle };
    const std::expected<std::pair<std::size_t, bool>, herald::types::APIError> res = ForwardOps::runAllSingleLayers(*this, tokenId, position, initDev, statePair);
    if (!res) {
        return std::unexpected(res.error());
    }
    m_tokHistory.push_back(tokenId);
    if (!computeLogits && !m_mtpActive) {
        return { };
    }
    bool normReady = res->second;
    if (res->first != m_outputDeviceIdx) {
        const std::expected<void, herald::types::APIError> tr = ForwardOps::transferResidual(*this, res->first, m_outputDeviceIdx);
        if (!tr) {
            return tr;
        }
        normReady = false;
    }
    return ForwardOps::finalizeForwardOutput(*this, tokenId, position, computeLogits, normReady);
}

} // namespace herald::runner
