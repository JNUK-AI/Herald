// REQ-019-06, REQ-008, REQ-019-01.
#include "TpOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Returns `true` when TP rank `rank` should record a DFlash2 tap for layer `il` (`REQ-019-06`, `REQ-021-02`).
auto TpOps::shouldTapDflashTp(
    const Qwen4ExpModelRunner& runner,
    std::size_t rank,
    std::size_t il) noexcept -> bool
{
    return (rank == runner.m_dflashDeviceIdx) && (runner.m_dflash != nullptr)
        && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0);
}

/// @brief Runs the attention barrier of one single-token TP layer (`REQ-019-06`, `REQ-021-02`).
auto TpOps::runSingleAttnBarrierTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    const TpLayerCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t count = c.hiddenDim;
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev = runner.m_devices[r];
        LayerShard& sh  = layer.shards[r];
        bool localNorm  = ctx.normReady;
        if (ctx.pendingFfn) {
            const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { 1U, count }, false);
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
            if (!rn) {
                return rn;
            }
            localNorm = true;
        }
        if (shouldTapDflashTp(runner, r, ctx.il)) {
            const std::expected<void, herald::types::APIError> tp = runner.tapDflashLayer(dev, ctx.il, dev.bufResHc, 1U);
            if (!tp) {
                return tp;
            }
        }
        const std::expected<void, herald::types::APIError> h = localNorm
            ? runner.runHcMixPostNormDevice(dev, sh.hcAttnDownInject, sh.hcAttnUp)
            : runner.runHcMixDevice(dev, sh.hcAttnNormDev, sh.hcAttnNormElems, sh.hcAttnDownInject, sh.hcAttnUp);
        if (!h) {
            return h;
        }
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? runRecurrentRank(runner, dev, sh)
            : runAttentionRank(runner, dev, sh, ctx.position, attnScale);
        return sub ? downloadBlockOutPartial(runner, dev, { r, 1U, count, false }) : sub;
    });
}

/// @brief Runs the FFN barrier of one single-token TP layer (`REQ-019-06`, `REQ-021-02`).
auto TpOps::runSingleFfnBarrierTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    std::size_t count) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                      = runner.m_devices[r];
        LayerShard& sh                                       = layer.shards[r];
        const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { 1U, count }, false);
        if (!u) {
            return u;
        }
        const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
        if (!rn2) {
            return rn2;
        }
        const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormDevice(dev, sh.hcFfnDownInject, sh.hcFfnUp);
        if (!h) {
            return h;
        }
        const std::expected<void, herald::types::APIError> m = runner.runMoeFfnShard(dev, layer, sh);
        return m ? downloadBlockOutPartial(runner, dev, { r, 1U, count, false }) : m;
    });
}

/// @brief Executes one single-token TP layer with 2 `parallelDevices` barriers (`REQ-019-06`, `REQ-021-02`).
auto TpOps::runSingleLayerTp(
    Qwen4ExpModelRunner& runner,
    std::size_t il,
    std::uint32_t tokenId,
    std::size_t position,
    bool pendingFfn) -> std::expected<bool, herald::types::APIError>
{
    LayerWeights& layer     = runner.m_layers[il];
    const std::size_t count = runner.m_config.hiddenDim;
    bool normReady          = false;
    if (layer.hasPle) {
        const std::expected<bool, herald::types::APIError> fp = flushPendingFfnBeforePle(runner, 1U, pendingFfn);
        if (!fp) {
            return fp;
        }
        pendingFfn                                            = false;
        const std::expected<bool, herald::types::APIError> nr = runPleSingleTp(runner, layer, tokenId, false);
        if (!nr) {
            return nr;
        }
        normReady = *nr;
    }
    ensureTpStaging(runner, count, false);
    const std::expected<void, herald::types::APIError> s1 = runSingleAttnBarrierTp(runner, layer, { il, position, normReady, pendingFfn });
    if (!s1) {
        return std::unexpected(s1.error());
    }
    reducePartialsIntoReduced(runner, count, false);
    const std::expected<void, herald::types::APIError> s2 = runSingleFfnBarrierTp(runner, layer, count);
    if (!s2) {
        return std::unexpected(s2.error());
    }
    reducePartialsIntoReduced(runner, count, false);
    return true;
}

/// @brief Runs the attention barrier of one batched TP layer (`REQ-019-06`, `REQ-021-02`).
auto TpOps::runBatchAttnBarrierTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    const TpBatchLayerCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t batch = ctx.tokens.size();
    const std::size_t count = batch * c.hiddenDim;
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev = runner.m_devices[r];
        LayerShard& sh  = layer.shards[r];
        bool localNorm  = ctx.normReady;
        if (ctx.pendingFfn) {
            const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, ctx.useF16);
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
            if (!rn) {
                return rn;
            }
            localNorm = true;
        }
        if (shouldTapDflashTp(runner, r, ctx.il)) {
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
            ? runBatchRecurrentRank(runner, dev, sh, batch)
            : runBatchAttentionRank(runner, dev, sh, { ctx.startPos, batch }, attnScale);
        return sub ? downloadBlockOutPartial(runner, dev, { r, batch, count, ctx.useF16 }) : sub;
    });
}

/// @brief Runs the FFN barrier of one batched TP layer (`REQ-019-06`, `REQ-021-02`).
auto TpOps::runBatchFfnBarrierTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    const TpBatchLayerCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t batch = ctx.tokens.size();
    const std::size_t count = batch * c.hiddenDim;
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                      = runner.m_devices[r];
        LayerShard& sh                                       = layer.shards[r];
        const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, ctx.useF16);
        if (!u) {
            return u;
        }
        const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
        if (!rn2) {
            return rn2;
        }
        const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch);
        if (!h) {
            return h;
        }
        const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, layer, sh, batch);
        return m ? downloadBlockOutPartial(runner, dev, { r, batch, count, ctx.useF16 }) : m;
    });
}

/// @brief Executes one batched TP layer with 2 `parallelDevices` barriers (`REQ-019-06`, `REQ-021-02`).
auto TpOps::runBatchLayerTp(
    Qwen4ExpModelRunner& runner,
    std::size_t il,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool pendingFfn) -> std::expected<bool, herald::types::APIError>
{
    LayerWeights& layer     = runner.m_layers[il];
    const std::size_t batch = tokens.size();
    const std::size_t count = batch * runner.m_config.hiddenDim;
    const bool useF16       = useFp16AllReduce(runner, batch);
    bool normReady          = false;
    if (layer.hasPle) {
        const std::expected<bool, herald::types::APIError> fp = flushPendingFfnBeforePle(runner, batch, pendingFfn);
        if (!fp) {
            return fp;
        }
        pendingFfn                                            = false;
        const std::expected<bool, herald::types::APIError> nr = runPleBatchTp(runner, layer, tokens, false);
        if (!nr) {
            return nr;
        }
        normReady = *nr;
    }
    ensureTpStaging(runner, count, useF16);
    const TpBatchLayerCtx ctx { il, tokens, startPos, normReady, pendingFfn, useF16 };
    const std::expected<void, herald::types::APIError> s1 = runBatchAttnBarrierTp(runner, layer, ctx);
    if (!s1) {
        return std::unexpected(s1.error());
    }
    reducePartialsIntoReduced(runner, count, useF16);
    const std::expected<void, herald::types::APIError> s2 = runBatchFfnBarrierTp(runner, layer, ctx);
    if (!s2) {
        return std::unexpected(s2.error());
    }
    reducePartialsIntoReduced(runner, count, useF16);
    return true;
}

/// @brief Runs shared expert SwiGLU (fused or fallback) for one TP shard (`REQ-019-06`).
auto TpOps::runSharedExpertShard(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerShard& shard) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<bool, herald::types::APIError> fused = tryFusedSharedShard(dev, shard, runner.m_tpLocalShFfn, runner.m_config.hiddenDim);
    if (!fused) {
        return std::unexpected(fused.error());
    }
    if (*fused) {
        return { };
    }
    const std::expected<void, herald::types::APIError> g2 = runner.matVec(dev, dev.bufShGate, shard.gateShexp, dev.bufMixed);
    if (!g2) {
        return g2;
    }
    const std::expected<void, herald::types::APIError> u = runner.matVec(dev, dev.bufShUp, shard.upShexp, dev.bufMixed);
    if (!u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, runner.m_tpLocalShFfn));
}

/// @brief Ensures batch buffers and uploads embedded prompt batch to all TP ranks (`REQ-019-06`).
auto TpOps::prepareTpBatchResiduals(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens) -> std::expected<void, herald::types::APIError>
{
    const std::size_t batch  = tokens.size();
    const std::size_t hidden = runner.m_config.hiddenDim;
    const std::size_t hcDim  = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
    for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
        const bool needsPle                                   = (r == runner.m_pleDeviceIdx) && std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [](const LayerWeights& layer) { return layer.hasPle; });
        const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[r], needsPle);
        if (!ok) {
            return ok;
        }
    }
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
    return broadcastHostResidual(runner, runner.m_hBatchResHc, true);
}

/// @brief Injects a deferred single-token FFN residual on one TP rank (`REQ-019-06`).
auto TpOps::applyPendingFfnSingle(
    Qwen4ExpModelRunner& runner,
    std::size_t rank,
    bool computeLogits) noexcept -> std::expected<bool, herald::types::APIError>
{
    const Qwen4ExpConfig& c                              = runner.m_config;
    DeviceSlot& dev                                      = runner.m_devices[rank];
    const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, rank, { 1U, c.hiddenDim }, false);
    if (!u) {
        return std::unexpected(u.error());
    }
    if (computeLogits) {
        const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, runner.m_outputHcNormShards[rank], c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_outputHcNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
        return rn ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(rn.error());
    }
    const std::expected<void, herald::types::APIError> ri = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
    return ri ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(ri.error());
}

/// @brief Runs single-token TP deferred residual injection and optional logits head (`REQ-019-06`).
auto TpOps::flushAndProjectTpSingle(
    Qwen4ExpModelRunner& runner,
    bool computeLogits,
    bool pendingFfn) -> std::expected<void, herald::types::APIError>
{
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev = runner.m_devices[r];
        bool normReady  = false;
        if (pendingFfn) {
            const std::expected<bool, herald::types::APIError> nr = applyPendingFfnSingle(runner, r, computeLogits);
            if (!nr) {
                return std::unexpected(nr.error());
            }
            normReady = *nr;
        }
        if (!computeLogits) {
            return detail::wrapCompute(dev.backend->flush());
        }
        const std::expected<void, herald::types::APIError> h = normReady
            ? runner.runHcMixPostNormDevice(dev, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r])
            : runner.runHcMixDevice(dev, runner.m_outputHcNormShards[r], runner.m_outputHcNormElems, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r]);
        if (!h) {
            return h;
        }
        const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed);
        return m ? detail::wrapCompute(dev.backend->flush()) : m;
    });
}

/// @brief Finalizes TP single-token logits and MTP hidden state carry (`REQ-019-06`).
auto TpOps::finalizeTpSingleOutput(
    Qwen4ExpModelRunner& runner,
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits,
    bool pendingFfn) -> std::expected<void, herald::types::APIError>
{
    if (computeLogits || pendingFfn) {
        const std::expected<void, herald::types::APIError> ok = flushAndProjectTpSingle(runner, computeLogits, pendingFfn);
        if (!ok) {
            return ok;
        }
    }
    if (!runner.m_mtpActive || !runner.m_mtp) {
        return { };
    }
    const std::size_t hcBytes                              = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
    const std::expected<void, herald::types::APIError> ok2 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpChainHidden, runner.m_devices[r].bufResHc, hcBytes)); });
    if (!ok2) {
        return ok2;
    }
    if (position > 0) {
        const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&tokenId, 1), false, false, position - 1, position, false });
        if (!m) {
            return m;
        }
    }
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpLastHidden, runner.m_devices[r].bufMtpChainHidden, hcBytes)); });
}

/// @brief Advances TP MTP hidden-state carry after a prefill batch (`REQ-019-06`).
auto TpOps::carryTpBatchMtpState(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos) -> std::expected<void, herald::types::APIError>
{
    if (!runner.m_mtpActive || !runner.m_mtp.has_value()) {
        return { };
    }
    const std::size_t batch                                = tokens.size();
    const std::size_t hcDim                                = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
    const std::size_t lastOffset                           = (batch - 1) * hcDim;
    const std::expected<void, herald::types::APIError> ok2 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyFloatSlice(runner.m_devices[r].bufMtpChainHidden, runner.m_devices[r].bufBatchResHc, lastOffset, hcDim)); });
    if (!ok2) {
        return ok2;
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
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpLastHidden, runner.m_devices[r].bufMtpChainHidden, hcDim * sizeof(float))); });
}

/// @brief Finalizes TP batched logits and MTP hidden state carry (`REQ-019-06`).
auto TpOps::finalizeTpBatchOutput(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits,
    bool pendingFfn) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t batch = tokens.size();
    const std::size_t count = batch * c.hiddenDim;
    const bool useF16       = useFp16AllReduce(runner, batch);
    if (computeLogits || pendingFfn) {
        const std::size_t hcDim                               = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
        const std::size_t lastOffset                          = (batch - 1U) * hcDim;
        const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            if (pendingFfn) {
                const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, useF16);
                if (!u) {
                    return u;
                }
                const std::expected<void, herald::types::APIError> ri = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
                if (!ri) {
                    return ri;
                }
            }
            if (!computeLogits) {
                return detail::wrapCompute(dev.backend->flush());
            }
            const std::expected<void, herald::types::APIError> c2 = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufResHc, dev.bufBatchResHc, lastOffset, hcDim));
            if (!c2) {
                return c2;
            }
            const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, runner.m_outputHcNormShards[r], runner.m_outputHcNormElems, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r]);
            if (!h) {
                return h;
            }
            const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed);
            return m.has_value() ? detail::wrapCompute(dev.backend->flush()) : m;
        });
        if (!ok) {
            return ok;
        }
    }
    return carryTpBatchMtpState(runner, tokens, startPos);
}
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::parallelDevices(
    const std::function<std::expected<void, herald::types::APIError>(std::size_t)>& task) noexcept
{
    if (m_tpSize <= 1) {
        return task(0);
    }
    m_tpTask = &task;
    m_tpPending.store(m_tpSize - 1, std::memory_order_release);
    m_tpGen.fetch_add(1, std::memory_order_release);
    m_tpResults[0] = task(0);
    while (m_tpPending.load(std::memory_order_acquire) != 0) {
        std::this_thread::yield();
    }
    for (std::size_t r = 0; r < m_tpSize; ++r) {
        if (!m_tpResults[r]) {
            return std::unexpected(m_tpResults[r].error());
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::allReduceBlockOut(std::size_t batch)
{
    const std::size_t count = batch * m_config.hiddenDim;
    if (batch >= 16) {
        m_hTpPartialsF16[0].resize(std::max(m_hTpPartialsF16[0].size(), count));
        return TpOps::allReduceFp16(*this, count);
    }
    m_hTpPartials[0].resize(std::max(m_hTpPartials[0].size(), count));
    return TpOps::allReduceFp32(*this, batch, count);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfnShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard) const noexcept
{
    if (!shard.moeOnDevice) {
        return std::unexpected(detail::runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));
    }
    const Qwen4ExpConfig& c                               = m_config;
    const std::expected<void, herald::types::APIError> r2 = matVec(dev, dev.bufRouterLogits, shard.routerWeightDev, dev.bufMixed);
    if (!r2) {
        return r2;
    }
    const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, c.expertCount, c.expertUsedCount }));
    if (!tk2) {
        return tk2;
    }
    const std::expected<void, herald::types::APIError> ex = supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)
        ? detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, m_tpLocalExpFfn, c.hiddenDim, c.expertUsedCount }))
        : TpOps::runUnfusedMoeShard(dev, layer, shard, { c.hiddenDim, m_tpLocalExpFfn }, c.expertUsedCount);
    if (!ex) {
        return ex;
    }
    const std::expected<void, herald::types::APIError> dn2 = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, c.hiddenDim, m_tpLocalExpFfn, c.expertUsedCount, true }));
    if (!dn2) {
        return dn2;
    }
    const std::expected<void, herald::types::APIError> sh2 = TpOps::runSharedExpertShard(*this, dev, shard);
    if (!sh2) {
        return sh2;
    }
    const std::expected<void, herald::types::APIError> d2 = matVec(dev, dev.bufBlockOut, shard.downShexp, dev.bufShGate);
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> sg = matVec(dev, dev.bufShGateScalar, shard.sharedGateWeightDev, dev.bufMixed);
    if (!sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, c.hiddenDim, c.expertUsedCount }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfnBatchShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::size_t batch) const noexcept
{
    if (!shard.moeOnDevice) {
        return std::unexpected(detail::runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));
    }
    const Qwen4ExpConfig& c                               = m_config;
    const std::expected<void, herald::types::APIError> r2 = matMat(dev, dev.bufBatchRouterLogits, shard.routerWeightDev, dev.bufBatchMixed, batch);
    if (!r2) {
        return r2;
    }
    const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, c.expertCount, c.expertUsedCount, batch }));
    if (!tk2) {
        return tk2;
    }
    const std::expected<void, herald::types::APIError> ex = TpOps::runBatchMoeDispatch(*this, dev, layer, shard, batch);
    if (!ex) {
        return ex;
    }
    const std::expected<void, herald::types::APIError> g2 = matMat(dev, dev.bufBatchShGate, shard.gateShexp, dev.bufBatchMixed, batch);
    if (!g2) {
        return g2;
    }
    const std::expected<void, herald::types::APIError> u2 = matMat(dev, dev.bufBatchShUp, shard.upShexp, dev.bufBatchMixed, batch);
    if (!u2) {
        return u2;
    }
    const std::expected<void, herald::types::APIError> sm2 = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * m_tpLocalShFfn));
    if (!sm2) {
        return sm2;
    }
    const std::expected<void, herald::types::APIError> d2 = matMat(dev, dev.bufBatchBlockOut, shard.downShexp, dev.bufBatchShGate, batch);
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> sg = matMat(dev, dev.bufBatchShGateScalar, shard.sharedGateWeightDev, dev.bufBatchMixed, batch);
    if (!sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, c.hiddenDim, c.expertUsedCount, batch }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardTokenTp(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    if (tokenId >= m_config.vocabSize) {
        return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
    }
    const std::expected<void, herald::types::APIError> kv2 = ensureKvCapacity(position + 1);
    if (!kv2) {
        return kv2;
    }
    const std::size_t hidden = m_config.hiddenDim;
    const std::byte* embRow  = m_tokEmbd.data + static_cast<std::size_t>(tokenId) * m_tokEmbd.rowBytes;
    if (!detail::dequantizeRow(embRow, m_tokEmbd.type, hidden, m_hResHc.data())) {
        return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
    }
    for (std::size_t s = 1; s < m_config.hcCount; ++s) {
        std::memcpy(m_hResHc.data() + s * hidden, m_hResHc.data(), hidden * sizeof(float));
    }
    const std::expected<void, herald::types::APIError> b = TpOps::broadcastHostResidual(*this, m_hResHc, false);
    if (!b) {
        return b;
    }
    bool pendingFfn = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = TpOps::runSingleLayerTp(*this, il, tokenId, position, pendingFfn);
        if (!next) {
            return std::unexpected(next.error());
        }
        pendingFfn = *next;
    }
    m_tokHistory.push_back(tokenId);
    if (!computeLogits && !m_mtpActive && !pendingFfn) {
        return { };
    }
    return TpOps::finalizeTpSingleOutput(*this, tokenId, position, computeLogits, pendingFfn);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardPrefillBatchTp(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    const std::size_t batch = tokens.size();
    if ((batch == 0) || (batch > kMaxPrefillBatch)) {
        return std::unexpected(detail::runnerError("Invalid prefill batch size", "invalid_batch"));
    }
    if (batch == 1) {
        return forwardTokenTp(tokens[0], startPos, computeLogits);
    }
    const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(startPos + batch);
    if (!kv) {
        return kv;
    }
    const std::expected<void, herald::types::APIError> prep = TpOps::prepareTpBatchResiduals(*this, tokens);
    if (!prep) {
        return prep;
    }
    bool pendingFfn = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = TpOps::runBatchLayerTp(*this, il, tokens, startPos, pendingFfn);
        if (!next) {
            return std::unexpected(next.error());
        }
        pendingFfn = *next;
    }
    for (const std::uint32_t tok : tokens) {
        m_tokHistory.push_back(tok);
    }
    if (!computeLogits && !m_mtpActive && !pendingFfn) {
        return { };
    }
    return TpOps::finalizeTpBatchOutput(*this, tokens, startPos, computeLogits, pendingFfn);
}

} // namespace herald::runner
