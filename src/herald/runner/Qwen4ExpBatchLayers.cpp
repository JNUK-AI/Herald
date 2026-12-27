// REQ-019-05, REQ-008, REQ-019-01.
#include "BatchOps.hpp"
#include "ForwardOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Runs batched full GQA/QSA attention sublayer (`REQ-019-05`).
auto BatchOps::runBatchAttention(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    PosBatch posBatch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::expected<void, herald::types::APIError> ok9 = runner.matMat(dev, dev.bufBatchQFull, layer.attnQ, dev.bufBatchMixed, posBatch.second);
    if (!ok9) {
        return ok9;
    }
    const std::expected<void, herald::types::APIError> ok8 = runner.matMat(dev, dev.bufBatchK, layer.attnK, dev.bufBatchMixed, posBatch.second);
    if (!ok8) {
        return ok8;
    }
    const std::expected<void, herald::types::APIError> ok7 = runner.matMat(dev, dev.bufBatchV, layer.attnV, dev.bufBatchMixed, posBatch.second);
    if (!ok7) {
        return ok7;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, layer.attnQNorm.id, c.numQHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ layer.kCache, layer.vCache, dev.bufBatchK, dev.bufBatchV, layer.attnKNorm.id, c.numKVHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps, runner.m_options.kvCacheType }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = runBatchAttnCore(runner, dev, layer, posBatch);
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, posBatch.second * c.numQHeads * c.headDim));
    if (!ok2) {
        return ok2;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, layer.attnOutput, dev.bufBatchAttnOut, posBatch.second);
}

/// @brief Returns `true` when cold-only MoE staging is eligible for `layer` (`REQ-019-05`).
auto BatchOps::canStageColdMoe(const DeviceSlot& dev, const LayerWeights& layer, std::size_t batch) noexcept -> bool
{
    return (batch >= 32) && layer.moeOnDevice && (layer.coldExpertCount > 0)
        && (layer.vramExpertCount == 0) && (dev.backend->info().kind != compute::BackendKind::CpuReference);
}

/// @brief Stage cold experts after checking each ring slot (`REQ-019-16`).
auto BatchOps::tryRunStagedColdMoe(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    DimPair ilBatch) -> std::expected<bool, herald::types::APIError>
{
    if (!canStageColdMoe(dev, layer, ilBatch.second)) {
        return false;
    }
    const std::expected<std::size_t, compute::ErrorCode> gB = dev.backend->bufferSize(layer.gateExpsHost);
    const std::expected<std::size_t, compute::ErrorCode> uB = dev.backend->bufferSize(layer.upExpsHost);
    const std::expected<std::size_t, compute::ErrorCode> dB = dev.backend->bufferSize(layer.downExpsHost);
    if (!gB.has_value() || !uB.has_value() || !dB.has_value()) {
        return false;
    }
    const std::size_t ri = ilBatch.first & 1U;
    ensureStagingSlot(*dev.backend, dev.stageGate[ri], *gB);
    ensureStagingSlot(*dev.backend, dev.stageUp[ri], *uB);
    ensureStagingSlot(*dev.backend, dev.stageDown[ri], *dB);
    const bool ready = (dev.stageGate[ri] != compute::invalidBufferId) && (dev.stageUp[ri] != compute::invalidBufferId) && (dev.stageDown[ri] != compute::invalidBufferId);
    if (!ready) {
        return false;
    }
    const std::expected<void, herald::types::APIError> res = dispatchStagedMoeSwap(runner, dev, layer, { *gB, *uB, *dB }, ilBatch);
    return res.has_value() ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(res.error());
}

/// @brief Copies cold experts into ring slot, runs `runMoeFfnBatch`, and restores handles (`REQ-019-05`).
auto BatchOps::dispatchStagedMoeSwap(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    const std::array<std::size_t, 3>& sizes,
    DimPair ilBatch) -> std::expected<void, herald::types::APIError>
{
    const std::size_t ri = ilBatch.first & 1U;
    // REQ-019-16. Never publish stale or partially copied weights to an expert kernel.
    const std::expected<void, compute::ErrorCode> copied = copyStagedExperts(*dev.backend, { dev.stageGate[ri], dev.stageUp[ri], dev.stageDown[ri] },
        { layer.gateExpsHost, layer.upExpsHost, layer.downExpsHost }, sizes);
    if (!copied) {
        return detail::wrapCompute(copied);
    }
    const std::array<compute::BufferId, 4> orig { layer.gateExpsDev, layer.upExpsDev, layer.downExpsDev, layer.expertRemapDev };
    layer.gateExpsDev.value                                   = dev.stageGate[ri].value;
    layer.upExpsDev.value                                     = dev.stageUp[ri].value;
    layer.downExpsDev.value                                   = dev.stageDown[ri].value;
    layer.expertRemapDev.value                                = compute::invalidBufferId.value;
    const std::expected<void, herald::types::APIError> moeRes = runner.runMoeFfnBatch(dev, layer, ilBatch.second);
    layer.gateExpsDev.value                                   = orig[0].value;
    layer.upExpsDev.value                                     = orig[1].value;
    layer.downExpsDev.value                                   = orig[2].value;
    layer.expertRemapDev.value                                = orig[3].value;
    return moeRes;
}

/// @brief Finds the unique PLE layer in `[begin, end)` eligible for pre-upload (`REQ-019-05`).
auto BatchOps::findPreUploadPle(
    const std::vector<LayerWeights>& layers,
    DimPair range,
    std::size_t targetDev) noexcept -> std::size_t
{
    // REQ-019-05: the stage boundary can be a valid layer on the next device.
    // Use the global sentinel expected by preUploadPleIfUnique.
    std::size_t match = layers.size();
    for (std::size_t il = range.first; il < range.second; ++il) {
        const LayerWeights& layer = layers[il];
        if (layer.hasPle && layer.pleConvRingDev != compute::invalidBufferId && (layer.deviceIdx == targetDev)) {
            if (match != layers.size()) {
                return layers.size();
            }
            match = il;
        }
    }
    return match;
}

/// @brief Runs optional PLE batch layer on device or host fallback (`REQ-019-05`).
auto BatchOps::runBatchPleIfPresent(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    const PleBatchArgs& args) -> std::expected<void, herald::types::APIError>
{
    if (layer.pleConvRingDev != compute::invalidBufferId) {
        return runner.runPleLayerBatchDevice(dev, layer, args.tokens, args.prior, args.preUp);
    }
    const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatch(dev, runner.m_hBatchResHc, layer, args.tokens);
    if (!p) {
        return p;
    }
    return detail::wrapCompute(dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
}

auto BatchOps::runOneBatchLayer(
    Qwen4ExpModelRunner& runner,
    std::size_t il,
    BatchLayerCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    LayerWeights& layer     = runner.m_layers[il];
    DeviceSlot& dev         = runner.m_devices[layer.deviceIdx];
    const std::size_t batch = ctx.tokens.size();
    if ((runner.m_dflash != nullptr) && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0)) {
        const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufBatchResHc, batch);
        if (!t) {
            return t;
        }
    }
    if (layer.hasPle) {
        const std::expected<void, herald::types::APIError> p = runBatchPleIfPresent(runner, dev, layer, PleBatchArgs { ctx.tokens, ctx.prior, il == ctx.prePle });
        if (!p) {
            return p;
        }
        ctx.normReady = false;
    }
    const std::expected<void, herald::types::APIError> h = ctx.normReady
        ? runner.runHcMixPostNormBatch(dev, layer.hcAttnDownInject, layer.hcAttnUp, batch)
        : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { layer.hcAttnNormDev, layer.hcAttnNormElems, &layer.hcAttnDownInject, &layer.hcAttnUp }, batch);
    if (!h) {
        return h;
    }
    const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
        ? runBatchRecurrent(runner, dev, layer, batch)
        : runBatchAttention(runner, dev, layer, { ctx.startPos, batch });
    if (!sub) {
        return sub;
    }
    return runBatchLayerFfnAndFuse(runner, dev, il, ctx);
}

/// @brief Runs batched FFN and fuses residual + next layer norm (`REQ-019-05`).
auto BatchOps::runBatchLayerFfnAndFuse(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t il,
    BatchLayerCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    LayerWeights& layer                                    = runner.m_layers[il];
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::size_t batch                                = ctx.tokens.size();
    const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
    if (!rn2) {
        return rn2;
    }
    const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormBatch(dev, layer.hcFfnDownInject, layer.hcFfnUp, batch);
    if (!fm) {
        return fm;
    }
    bool moeDone = false;
    if (ctx.allowStagedMoe) {
        const std::expected<bool, herald::types::APIError> st = tryRunStagedColdMoe(runner, dev, layer, { il, batch });
        if (!st) {
            return std::unexpected(st.error());
        }
        moeDone = *st;
    }
    if (!moeDone) {
        const std::expected<void, herald::types::APIError> moe = runner.runMoeFfnBatch(dev, layer, batch);
        if (!moe) {
            return moe;
        }
    }
    const bool fuseNext = ((il + 1 < ctx.layerEnd) && (runner.m_layers[il + 1].deviceIdx == layer.deviceIdx) && !runner.m_layers[il + 1].hasPle);
    ctx.normReady       = fuseNext;
    return fuseNext
        ? detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, runner.m_layers[il + 1].hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_layers[il + 1].hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }))
        : detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
}

/// @brief Advances MTP hidden-state carry after a prefill batch (`REQ-019-05`).
auto BatchOps::carryBatchMtpState(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& outDev,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos) -> std::expected<void, herald::types::APIError>
{
    if (!runner.m_mtpActive || !runner.m_mtp.has_value()) {
        return { };
    }
    const std::size_t batch                               = tokens.size();
    const std::size_t hcDim                               = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
    const std::size_t lastOff                             = (batch - 1) * hcDim;
    const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufMtpChainHidden, outDev.bufBatchResHc, lastOff, hcDim));
    if (!cs) {
        return cs;
    }
    if (startPos > 0) {
        const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(0, 1), false, false, startPos - 1, startPos, false });
        if (!m) {
            return m;
        }
    }
    if (batch > 1) {
        const std::size_t ropeBase                           = (startPos == 0) ? 1 : (startPos + 1);
        const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(1), false, false, startPos, ropeBase, false });
        if (!m) {
            return m;
        }
    }
    return detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcDim * sizeof(float)));
}

/// @brief Finalizes batched prefill logits and MTP hidden state carry (`REQ-019-05`).
auto BatchOps::finalizeBatchOutput(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& outDev,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    std::pair<bool, bool> flags) -> std::expected<void, herald::types::APIError>
{
    if (flags.first) {
        const std::size_t hcDim   = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        const std::size_t lastOff = (tokens.size() - 1) * hcDim;
        if (flags.second) {
            const std::expected<void, herald::types::APIError> sl = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufResHc, outDev.bufBatchResHc, lastOff, hcDim));
            if (!sl) {
                return sl;
            }
        }
        const std::expected<void, herald::types::APIError> hm2 = runner.runHcMixDevice(outDev, runner.m_outputHcNormDev, runner.m_outputHcNormElems, runner.m_outputHcDown, runner.m_outputHcUp);
        if (!hm2) {
            return hm2;
        }
        const std::expected<void, herald::types::APIError> lm = ForwardOps::projectVocabulary(runner);
        if (!lm) {
            return lm;
        }
    }
    return carryBatchMtpState(runner, outDev, tokens, startPos);
}

/// @brief Embeds `tokens` into `dst` tiled across `hcCount` streams (`REQ-019-05`).
auto BatchOps::embedInto(
    const Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens,
    std::span<float> dst) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t hidden = runner.m_config.hiddenDim;
    const std::size_t hcDim  = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        if (tokens[t] >= runner.m_config.vocabSize) {
            return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
        }
        float* row              = dst.data() + t * hcDim;
        const std::byte* embRow = runner.m_tokEmbd.data + static_cast<std::size_t>(tokens[t]) * runner.m_tokEmbd.rowBytes;
        if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, row)) {
            return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
        }
        for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
            std::memcpy(row + s * hidden, row, hidden * sizeof(float));
        }
    }
    return { };
}

/// @brief Transfers prefill residual from `srcDev` to output device (`REQ-019-05`).
auto BatchOps::transferToOutputDevice(
    Qwen4ExpModelRunner& runner,
    std::size_t srcDev,
    std::size_t batch,
    bool computeLogits) -> std::expected<void, herald::types::APIError>
{
    DeviceSlot& outDev      = runner.m_devices[runner.m_outputDeviceIdx];
    const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
    if (runner.m_mtpActive) {
        runner.m_hBatchResHc.resize(batch * hcDim);
        const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!d) {
            return d;
        }
        return detail::wrapCompute(outDev.backend->upload(outDev.bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    }
    if (!computeLogits) {
        return { };
    }
    const std::size_t lastOff                             = (batch - 1) * hcDim;
    const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hResHc)), lastOff * sizeof(float)));
    if (!d2) {
        return d2;
    }
    return detail::wrapCompute(outDev.backend->upload(outDev.bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
}

/// @brief Pre-uploads the unique PLE embedding table slice before layer 0 (`REQ-019-05`).
auto BatchOps::preUploadPleIfUnique(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> prior,
    std::size_t prePle) -> std::expected<void, herald::types::APIError>
{
    if (prePle >= runner.m_layers.size()) {
        return { };
    }
    const std::expected<void, herald::types::APIError> p = runner.preparePleEmbeddingBatchHost(tokens, prior, dev.hBatchPleEmb);
    if (!p) {
        return p;
    }
    return detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(dev.hBatchPleEmb))));
}

/// @brief Uploads host PLE embeddings, projects key/value on device, and downloads them (`REQ-019-05`).
auto BatchOps::projectAndDownloadPleBatch(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::span<const std::uint32_t> tokens) -> std::expected<void, herald::types::APIError>
{
    const std::size_t batch       = tokens.size();
    const std::size_t hcDim       = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
    const std::size_t pleTotalDim = runner.m_config.pleHeadOffsets.size() * runner.m_config.pleEmbedDim;
    runner.m_hBatchPleEmb.resize(batch * pleTotalDim);
    runner.m_hBatchPleKey.resize(batch * hcDim);
    runner.m_hBatchPleVal.resize(batch * runner.m_config.hiddenDim);
    const std::expected<void, herald::types::APIError> p2 = runner.preparePleEmbeddingBatchHost(tokens, runner.m_tokHistory, runner.m_hBatchPleEmb);
    if (!p2) {
        return p2;
    }
    const std::expected<void, herald::types::APIError> u2 = detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(runner.m_hBatchPleEmb))));
    if (!u2) {
        return u2;
    }
    const std::expected<void, herald::types::APIError> k2 = runner.matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch);
    if (!k2) {
        return k2;
    }
    const std::expected<void, herald::types::APIError> v2 = runner.matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch);
    if (!v2) {
        return v2;
    }
    const std::expected<void, herald::types::APIError> dk = detail::wrapCompute(dev.backend->download(dev.bufBatchPleKey, std::as_writable_bytes(std::span(runner.m_hBatchPleKey))));
    if (!dk) {
        return dk;
    }
    return detail::wrapCompute(dev.backend->download(dev.bufBatchPleVal, std::as_writable_bytes(std::span(runner.m_hBatchPleVal))));
}

/// @brief Ensures batched prefill scratch buffers exist on every active device (`REQ-019-05`).
auto BatchOps::ensureAllDeviceBatchBuffers(Qwen4ExpModelRunner& runner) noexcept -> std::expected<void, herald::types::APIError>
{
    for (std::size_t d = 0; d < runner.m_devices.size(); ++d) {
        if (runner.m_perDeviceLayerCounts[d] == 0) {
            continue;
        }
        const bool needsPle                                   = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) {
            return (layer.deviceIdx == d) && layer.hasPle;
        });
        const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[d], needsPle);
        if (!ok) {
            return ok;
        }
    }
    return { };
}

/// @brief Transfers batched residual between pipeline stages (`REQ-019-05`).
auto BatchOps::handoffBatchDevice(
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

/// @brief Executes all trunk layers across pipeline stages, returning final device index (`REQ-019-05`).
auto BatchOps::runAllBatchLayers(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    std::size_t curDev,
    std::size_t prePle) -> std::expected<std::size_t, herald::types::APIError>
{
    BatchLayerCtx ctx { .tokens = tokens, .prior = runner.m_tokHistory, .startPos = startPos, .prePle = prePle, .layerEnd = runner.m_layers.size(), .allowStagedMoe = true, .normReady = false };
    std::size_t onCur = 0;
    for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
        if (runner.m_layers[il].deviceIdx != curDev) {
            const std::expected<void, herald::types::APIError> h = handoffBatchDevice(runner, curDev, runner.m_layers[il].deviceIdx);
            if (!h) {
                return std::unexpected(h.error());
            }
            curDev        = runner.m_layers[il].deviceIdx;
            ctx.normReady = false;
            onCur         = 0;
        }
        const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx);
        if (!st) {
            return std::unexpected(st.error());
        }
        if ((onCur == 0) || ((onCur % 4) == 0)) {
            (void)runner.m_devices[curDev].backend->flush();
        }
        ++onCur;
    }
    return curDev;
}

/// @brief Embeds tokens, uploads residual, runs all trunk layers, and updates token history (`REQ-019-05`).
auto BatchOps::prepareAndRunBatchLayers(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos) -> std::expected<std::size_t, herald::types::APIError>
{
    const std::size_t batch                                = tokens.size();
    const std::expected<void, herald::types::APIError> eb2 = ensureAllDeviceBatchBuffers(runner);
    if (!eb2) {
        return std::unexpected(eb2.error());
    }
    runner.m_hBatchResHc.resize(batch * runner.m_config.hcCount * runner.m_config.hiddenDim);
    const std::expected<void, herald::types::APIError> em2 = embedInto(runner, tokens, runner.m_hBatchResHc);
    if (!em2) {
        return std::unexpected(em2.error());
    }
    const std::size_t initDev                              = runner.m_layers.empty() ? runner.m_outputDeviceIdx : runner.m_layers[0].deviceIdx;
    const std::expected<void, herald::types::APIError> up2 = detail::wrapCompute(runner.m_devices[initDev].backend->upload(runner.m_devices[initDev].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    if (!up2) {
        return std::unexpected(up2.error());
    }
    const std::size_t prePle                              = findPreUploadPle(runner.m_layers, { 0, runner.m_layers.size() }, initDev);
    const std::expected<void, herald::types::APIError> pu = preUploadPleIfUnique(runner, runner.m_devices[initDev], tokens, runner.m_tokHistory, prePle);
    if (!pu) {
        return std::unexpected(pu.error());
    }
    const std::expected<std::size_t, herald::types::APIError> finalDev = runAllBatchLayers(runner, tokens, startPos, initDev, prePle);
    if (!finalDev) {
        return std::unexpected(finalDev.error());
    }
    for (const std::uint32_t tok : tokens) {
        runner.m_tokHistory.push_back(tok);
    }
    return *finalDev;
}

/// @brief Executes a single-device contiguous layer range loop (`REQ-019-05`).
auto BatchOps::runBatchLayerLoop(
    Qwen4ExpModelRunner& runner,
    std::size_t layerBegin,
    BatchLayerCtx& ctx,
    DeviceSlot& dev) -> std::expected<void, herald::types::APIError>
{
    for (std::size_t il = layerBegin; il < ctx.layerEnd; ++il) {
        const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx);
        if (!st) {
            return st;
        }
        if ((il == layerBegin) || (((il - layerBegin) % 4) == 0)) {
            (void)dev.backend->flush();
        }
    }
    return { };
}
/// @endcond

} // namespace herald::runner
