// REQ-020-02, REQ-021-02, REQ-008, REQ-019-01.
#include "SpecOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Computes batched output logits across TP ranks for speculative verify (`REQ-020-02`).
auto SpecOps::computeVerifyLogitsTp(
    Qwen4ExpModelRunner& runner,
    std::size_t batch,
    bool pendingFfn) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    const std::size_t count = batch * c.hiddenDim;
    const bool useF16       = useVerifyFp16AllReduce(runner, batch);
    const bool broadcast    = (runner.m_outputHcNormElems == c.hiddenDim);
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev = runner.m_devices[r];
        bool normReady  = false;
        if (pendingFfn) {
            const std::expected<void, herald::types::APIError> u = uploadVerifyReducedAsync(runner, dev, r, count, useF16);
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, runner.m_outputHcNormShards[r], c.hcLowRank, c.hcCount, c.hiddenDim, broadcast, c.rmsEps, c.hcCount, batch }));
            if (!rn) {
                return rn;
            }
            normReady = true;
        }
        if (!normReady) {
            const std::expected<void, herald::types::APIError> n2 = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufBatchHcIn, dev.bufBatchResHc, runner.m_outputHcNormShards[r], batch * c.hcCount, c.hiddenDim, broadcast, c.rmsEps, c.hcCount }));
            if (!n2) {
                return n2;
            }
        }
        const std::expected<void, herald::types::APIError> d2 = runner.matMat(dev, dev.bufBatchHcLo, runner.m_outputHcDownShards[r], dev.bufBatchHcIn, batch);
        if (!d2) {
            return d2;
        }
        const std::expected<void, herald::types::APIError> a2 = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufBatchHcLo, batch * c.hcLowRank, c.hcCount, 1));
        if (!a2) {
            return a2;
        }
        const std::expected<void, herald::types::APIError> u2 = runner.matMat(dev, dev.bufBatchHcGate, runner.m_outputHcUpShards[r], dev.bufBatchHcLo, batch);
        if (!u2) {
            return u2;
        }
        const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(dev.backend->hcCombineStreams({ dev.bufBatchMixed, dev.bufBatchHcIn, dev.bufBatchHcGate, c.hcCount, c.hiddenDim, batch }));
        if (!cs) {
            return cs;
        }
        const std::expected<void, herald::types::APIError> lm = runner.matMat(dev, dev.bufVerifyLogits, runner.m_lmHeadShards[r], dev.bufBatchMixed, batch);
        return lm ? detail::wrapCompute(dev.backend->flush()) : lm;
    });
}

/// @brief Selects PP or TP projection weights and head counts for an MTP rank (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::resolveMtpProjView(const Qwen4ExpModelRunner& runner, const MtpBlock& mtp, std::size_t rank) noexcept -> MtpProjView
{
    if (runner.m_tensorParallel) {
        return MtpProjView { &mtp.layer.shards[rank], mtp.eNormShards[rank], mtp.hNormShards[rank], &mtp.ehProjShards[rank], { runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads } };
    }
    return MtpProjView { nullptr, mtp.eNormDev, mtp.hNormDev, &mtp.ehProj, { runner.m_config.numQHeads, runner.m_config.numKVHeads } };
}

/// @brief Runs single-token MTP attention block on one device or TP shard (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::runMtpSingleAttn(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const MtpBlock& mtp,
    std::size_t rank,
    const MtpArgsAndEmb& ctx) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                               = runner.m_config;
    const MtpProjView pv                                  = resolveMtpProjView(runner, mtp, rank);
    const compute::BufferId hSrc                          = ctx.first->useChainH ? dev.bufMtpChainHidden : (ctx.first->useBatchH ? dev.bufMtpBatchH : dev.bufMtpLastHidden);
    const std::expected<void, herald::types::APIError> e5 = detail::wrapCompute(dev.backend->upload(dev.bufMtpENorm, std::as_bytes(std::span(*ctx.second))));
    if (!e5.has_value()) {
        return e5;
    }
    const std::expected<void, herald::types::APIError> e4 = detail::wrapCompute(dev.backend->headRmsNorm({ dev.bufMtpENorm, dev.bufMtpENorm, pv.eNormW, 1, c.hiddenDim, c.rmsEps }));
    if (!e4.has_value()) {
        return e4;
    }
    const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufHcIn, hSrc, pv.hNormW, c.hcCount, c.hiddenDim, mtp.hNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
    if (!e3.has_value()) {
        return e3;
    }
    const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->mtpConcatHc({ dev.bufMtpEhIn, dev.bufMtpENorm, dev.bufHcIn, c.hcCount, c.hiddenDim, 1 }));
    if (!e2.has_value()) {
        return e2;
    }
    const std::expected<void, herald::types::APIError> m = runner.matMat(dev, dev.bufResHc, *pv.ehProjW, dev.bufMtpEhIn, c.hcCount);
    if (!m.has_value()) {
        return m;
    }
    return runMtpSingleCore(runner, dev, mtp.layer, pv.sh, { pv.heads, ctx.first->kvPosStart, ctx.first->ropePosStart, 1 });
}

/// @brief Runs single-token MTP HC mix + QKV projection (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::projectMtpSingleQkv(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const VerifyAttnView& v,
    const LayerWeights& layer,
    const LayerShard* sh) noexcept -> std::expected<void, herald::types::APIError>
{
    const compute::BufferId hcAttnN                       = (sh != nullptr) ? sh->hcAttnNormDev : layer.hcAttnNormDev;
    const std::size_t hcAttnNE                            = (sh != nullptr) ? sh->hcAttnNormElems : layer.hcAttnNormElems;
    const DeviceWeight& downW                             = (sh != nullptr) ? sh->hcAttnDownInject : layer.hcAttnDownInject;
    const DeviceWeight& upW                               = (sh != nullptr) ? sh->hcAttnUp : layer.hcAttnUp;
    const std::expected<void, herald::types::APIError> h2 = runner.runHcMixDevice(dev, hcAttnN, hcAttnNE, downW, upW);
    if (!h2.has_value()) {
        return h2;
    }
    const std::expected<void, herald::types::APIError> q2 = runner.matVec(dev, dev.bufQFull, *v.wQ, dev.bufMixed);
    if (!q2.has_value()) {
        return q2;
    }
    const std::expected<void, herald::types::APIError> k2 = runner.matVec(dev, dev.bufK, *v.wK, dev.bufMixed);
    if (!k2.has_value()) {
        return k2;
    }
    return runner.matVec(dev, dev.bufV, *v.wV, dev.bufMixed);
}

/// @brief Runs single-token MTP HC mix + QKV + RoPE + KV append + attention (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::runMtpSingleCore(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard* sh,
    const MtpCorePos& pos) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                               = runner.m_config;
    const float attnScale                                 = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    const VerifyAttnView v                                = resolveVerifyAttnView(runner, layer, sh);
    const std::expected<void, herald::types::APIError> pr = projectMtpSingleQkv(runner, dev, v, layer, sh);
    if (!pr.has_value()) {
        return pr;
    }
    const std::expected<void, herald::types::APIError> e6 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufQ, dev.bufQGate, dev.bufQFull, v.wQN->id, pos.heads.first, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
    if (!e6.has_value()) {
        return e6;
    }
    const std::expected<void, herald::types::APIError> e5 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufK, dev.bufK, v.wKN->id, pos.heads.second, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
    if (!e5.has_value()) {
        return e5;
    }
    const std::expected<void, herald::types::APIError> e4 = detail::wrapCompute(dev.backend->kvCacheAppend({ v.kC, v.vC, dev.bufK, dev.bufV, pos.kvPos, pos.heads.second * c.headDim, runner.m_options.kvCacheType }));
    if (!e4.has_value()) {
        return e4;
    }
    const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, v.kC, v.vC, pos.heads.first, pos.heads.second, c.headDim, pos.kvPos + 1, attnScale, runner.m_options.kvCacheType }));
    if (!e3.has_value()) {
        return e3;
    }
    const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, pos.heads.first * c.headDim));
    if (!e2.has_value()) {
        return e2;
    }
    const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufBlockOut, *v.wO, dev.bufAttnOut);
    return (m.has_value() && runner.m_tensorParallel) ? detail::wrapCompute(dev.backend->flush()) : m;
}

/// @brief Runs batched MTP attention block on one device or TP shard (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::runMtpBatchAttn(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const MtpBlock& mtp,
    std::size_t rank,
    const MtpArgsAndEmb& ctx) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                               = runner.m_config;
    const std::size_t batch                               = ctx.first->tokens.size();
    const bool isTp                                       = runner.m_tensorParallel;
    const LayerShard* sh                                  = isTp ? &mtp.layer.shards[rank] : nullptr;
    const compute::BufferId eNormW                        = isTp ? mtp.eNormShards[rank] : mtp.eNormDev;
    const compute::BufferId hNormW                        = isTp ? mtp.hNormShards[rank] : mtp.hNormDev;
    const DeviceWeight& ehProjW                           = isTp ? mtp.ehProjShards[rank] : mtp.ehProj;
    const HeadCounts heads                                = isTp ? HeadCounts { runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads } : HeadCounts { c.numQHeads, c.numKVHeads };
    const compute::BufferId hSrc                          = ctx.first->useBatchH ? dev.bufMtpBatchH : dev.bufBatchResHc;
    const std::expected<void, herald::types::APIError> e5 = detail::wrapCompute(dev.backend->upload(dev.bufBatchMtpENorm, std::as_bytes(std::span(*ctx.second))));
    if (!e5.has_value()) {
        return e5;
    }
    const std::expected<void, herald::types::APIError> e4 = detail::wrapCompute(dev.backend->headRmsNorm({ dev.bufBatchMtpENorm, dev.bufBatchMtpENorm, eNormW, batch, c.hiddenDim, c.rmsEps }));
    if (!e4.has_value()) {
        return e4;
    }
    const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufBatchHcIn, hSrc, hNormW, batch * c.hcCount, c.hiddenDim, mtp.hNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
    if (!e3.has_value()) {
        return e3;
    }
    const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->mtpConcatHc({ dev.bufBatchMtpEhIn, dev.bufBatchMtpENorm, dev.bufBatchHcIn, c.hcCount, c.hiddenDim, batch }));
    if (!e2.has_value()) {
        return e2;
    }
    const std::expected<void, herald::types::APIError> m = runner.matMat(dev, dev.bufBatchResHc, ehProjW, dev.bufBatchMtpEhIn, batch * c.hcCount);
    if (!m.has_value()) {
        return m;
    }
    return runMtpBatchCore(runner, dev, mtp.layer, sh, { heads, ctx.first->kvPosStart, ctx.first->ropePosStart, batch });
}

/// @brief Runs batched MTP HC mix + QKV projection (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::projectMtpBatchQkv(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const VerifyAttnView& v,
    const Qwen4ExpModelRunner::HcMixWeights& mixW,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> h2 = runner.runHcMixBatch(dev, mixW, batch);
    if (!h2.has_value()) {
        return h2;
    }
    const std::expected<void, herald::types::APIError> q2 = runner.matMat(dev, dev.bufBatchQFull, *v.wQ, dev.bufBatchMixed, batch);
    if (!q2.has_value()) {
        return q2;
    }
    const std::expected<void, herald::types::APIError> k2 = runner.matMat(dev, dev.bufBatchK, *v.wK, dev.bufBatchMixed, batch);
    if (!k2.has_value()) {
        return k2;
    }
    return runner.matMat(dev, dev.bufBatchV, *v.wV, dev.bufBatchMixed, batch);
}

/// @brief Resolves Hyper-Connection attention mix weights from shard or full layer (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::resolveMtpMixWeights(const LayerWeights& layer, const LayerShard* sh) noexcept -> Qwen4ExpModelRunner::HcMixWeights
{
    if (sh != nullptr) {
        return Qwen4ExpModelRunner::HcMixWeights { sh->hcAttnNormDev, sh->hcAttnNormElems, &sh->hcAttnDownInject, &sh->hcAttnUp };
    }
    return Qwen4ExpModelRunner::HcMixWeights { layer.hcAttnNormDev, layer.hcAttnNormElems, &layer.hcAttnDownInject, &layer.hcAttnUp };
}

/// @brief Runs batched MTP HC mix + QKV + RoPE + KV append + attention (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::runMtpBatchCore(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard* sh,
    const MtpCorePos& pos) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                               = runner.m_config;
    const float attnScale                                 = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    const VerifyAttnView v                                = resolveVerifyAttnView(runner, layer, sh);
    const std::expected<void, herald::types::APIError> pr = projectMtpBatchQkv(runner, dev, v, resolveMtpMixWeights(layer, sh), pos.batch);
    if (!pr.has_value()) {
        return pr;
    }
    const std::expected<void, herald::types::APIError> e6 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, v.wQN->id, pos.heads.first, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, pos.batch, c.rmsEps }));
    if (!e6.has_value()) {
        return e6;
    }
    const std::expected<void, herald::types::APIError> e5 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufBatchK, dev.bufBatchK, v.wKN->id, pos.heads.second, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, pos.batch, c.rmsEps }));
    if (!e5.has_value()) {
        return e5;
    }
    const std::expected<void, herald::types::APIError> e4 = detail::wrapCompute(dev.backend->kvCacheAppendBatch({ v.kC, v.vC, dev.bufBatchK, dev.bufBatchV, pos.kvPos, pos.heads.second * c.headDim, pos.batch, runner.m_options.kvCacheType }));
    if (!e4.has_value()) {
        return e4;
    }
    const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, v.kC, v.vC, pos.heads.first, pos.heads.second, c.headDim, pos.kvPos, pos.batch, attnScale, runner.m_options.kvCacheType }));
    if (!e3.has_value()) {
        return e3;
    }
    const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, pos.batch * pos.heads.first * c.headDim));
    if (!e2.has_value()) {
        return e2;
    }
    const std::expected<void, herald::types::APIError> m = runner.matMat(dev, dev.bufBatchBlockOut, *v.wO, dev.bufBatchAttnOut, pos.batch);
    return (m.has_value() && runner.m_tensorParallel) ? detail::wrapCompute(dev.backend->flush()) : m;
}

/// @brief Runs single-token MTP FFN + residual + optional logits (PP/TP) (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::runMtpSingleTail(
    Qwen4ExpModelRunner& runner,
    MtpBlock& mtp,
    bool computeLogits) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c   = runner.m_config;
    const std::size_t hcBytes = static_cast<std::size_t>(c.hcCount) * c.hiddenDim * sizeof(float);
    if (!runner.m_tensorParallel) {
        DeviceSlot& dev                                       = runner.m_devices[mtp.layer.deviceIdx];
        const std::expected<void, herald::types::APIError> e4 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, mtp.layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, mtp.layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
        if (!e4) {
            return e4;
        }
        const std::expected<void, herald::types::APIError> h3 = runner.runHcMixPostNormDevice(dev, mtp.layer.hcFfnDownInject, mtp.layer.hcFfnUp);
        if (!h3) {
            return h3;
        }
        const std::expected<void, herald::types::APIError> m2 = runner.runMoeFfn(dev, mtp.layer);
        if (!m2) {
            return m2;
        }
        const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
        if (!e3) {
            return e3;
        }
        const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->copyBuffer(dev.bufMtpChainHidden, dev.bufResHc, hcBytes));
        if (!e2) {
            return e2;
        }
        if (!computeLogits) {
            return { };
        }
        const std::expected<void, herald::types::APIError> h2 = runner.runHcMixDevice(dev, mtp.hcHeadNormDev, mtp.hcHeadNormElems, mtp.hcHeadDown, mtp.hcHeadUp);
        if (!h2) {
            return h2;
        }
        return runner.matVec(dev, dev.bufLogits, runner.m_lmHead, dev.bufMixed);
    }
    return runMtpSingleTailTp(runner, mtp, hcBytes, computeLogits);
}

/// @brief Runs TP single-token MTP residual copy and optional head projection (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::finishMtpSingleTailTp(
    Qwen4ExpModelRunner& runner,
    MtpBlock& mtp,
    std::size_t hcBytes,
    bool computeLogits) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                       = runner.m_devices[r];
        const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
        if (!e3.has_value()) {
            return e3;
        }
        const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->copyBuffer(dev.bufMtpChainHidden, dev.bufResHc, hcBytes));
        if (!e2.has_value()) {
            return e2;
        }
        if (computeLogits) {
            const std::expected<void, herald::types::APIError> h2 = runner.runHcMixDevice(dev, mtp.hcHeadNormShards[r], mtp.hcHeadNormElems, mtp.hcHeadDownShards[r], mtp.hcHeadUpShards[r]);
            if (!h2.has_value()) {
                return h2;
            }
            const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed);
            if (!m.has_value()) {
                return m;
            }
        }
        return detail::wrapCompute(dev.backend->flush());
    });
}

/// @brief Runs TP single-token MTP FFN + all-reduce + optional logits (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::runMtpSingleTailTp(
    Qwen4ExpModelRunner& runner,
    MtpBlock& mtp,
    std::size_t hcBytes,
    bool computeLogits) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::expected<void, herald::types::APIError> ar3 = runner.allReduceBlockOut(1);
    if (!ar3.has_value()) {
        return ar3;
    }
    const std::expected<void, herald::types::APIError> ffn = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                       = runner.m_devices[r];
        const LayerShard& sh                                  = mtp.layer.shards[r];
        const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
        if (!e2.has_value()) {
            return e2;
        }
        const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormDevice(dev, sh.hcFfnDownInject, sh.hcFfnUp);
        if (!h.has_value()) {
            return h;
        }
        const std::expected<void, herald::types::APIError> m = runner.runMoeFfnShard(dev, mtp.layer, sh);
        return m.has_value() ? detail::wrapCompute(dev.backend->flush()) : m;
    });
    if (!ffn.has_value()) {
        return ffn;
    }
    const std::expected<void, herald::types::APIError> ar2 = runner.allReduceBlockOut(1);
    if (!ar2.has_value()) {
        return ar2;
    }
    return finishMtpSingleTailTp(runner, mtp, hcBytes, computeLogits);
}

/// @brief Runs batched MTP FFN + residual + optional logits (PP/TP) (`REQ-019-01`, `REQ-020-02`).
auto SpecOps::runMtpBatchTail(
    Qwen4ExpModelRunner& runner,
    MtpBlock& mtp,
    std::size_t batch,
    bool computeLogits) -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c   = runner.m_config;
    const std::size_t hcDim   = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
    const std::size_t lastOff = (batch - 1) * hcDim;
    if (!runner.m_tensorParallel) {
        DeviceSlot& dev                                       = runner.m_devices[mtp.layer.deviceIdx];
        const std::expected<void, herald::types::APIError> e5 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, mtp.layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, mtp.layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
        if (!e5) {
            return e5;
        }
        const std::expected<void, herald::types::APIError> h3 = runner.runHcMixPostNormBatch(dev, mtp.layer.hcFfnDownInject, mtp.layer.hcFfnUp, batch);
        if (!h3) {
            return h3;
        }
        const std::expected<void, herald::types::APIError> m2 = runner.runMoeFfnBatch(dev, mtp.layer, batch);
        if (!m2) {
            return m2;
        }
        const std::expected<void, herald::types::APIError> e4 = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
        if (!e4) {
            return e4;
        }
        const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, lastOff, hcDim));
        if (!e3) {
            return e3;
        }
        if (!computeLogits) {
            return { };
        }
        const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->copyBuffer(dev.bufResHc, dev.bufMtpChainHidden, hcDim * sizeof(float)));
        if (!e2) {
            return e2;
        }
        const std::expected<void, herald::types::APIError> h2 = runner.runHcMixDevice(dev, mtp.hcHeadNormDev, mtp.hcHeadNormElems, mtp.hcHeadDown, mtp.hcHeadUp);
        if (!h2) {
            return h2;
        }
        return runner.matVec(dev, dev.bufLogits, runner.m_lmHead, dev.bufMixed);
    }
    return runMtpBatchTailTp(runner, mtp, { lastOff, batch }, computeLogits);
}

/// @brief Allocates on-device PLE pre-verify backup rings (`REQ-020-02`, `REQ-021-02`).
auto SpecOps::allocPlePrevRings(Qwen4ExpModelRunner& runner) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
    for (LayerWeights& layer : runner.m_layers) {
        if (!layer.hasPle || (layer.pleConvRingDev == compute::invalidBufferId) || (layer.pleHistLen == 0U)) {
            continue;
        }
        const std::size_t devIdx                              = runner.m_tensorParallel ? runner.m_pleDeviceIdx : layer.deviceIdx;
        const std::expected<void, herald::types::APIError> ok = ensureBufferAllocated(*runner.m_devices[devIdx].backend, layer.pleConvRingPrevDev, layer.pleHistLen * hcDim * sizeof(float), "Failed to allocate PLE verify backup ring");
        if (!ok) {
            return ok;
        }
    }
    return { };
}

/// @brief Restores one layer's PLE circular ring on-device after speculative rollback (`REQ-020-02`, `REQ-021-02`).
auto SpecOps::restorePleLayerOnDevice(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    std::size_t accepted) noexcept -> std::expected<void, herald::types::APIError>
{
    DeviceSlot& dev                                       = runner.m_devices[runner.m_tensorParallel ? runner.m_pleDeviceIdx : layer.deviceIdx];
    const std::size_t slotBytes                           = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
    const std::expected<void, herald::types::APIError> cp = detail::wrapCompute(dev.backend->copyBuffer(layer.pleConvRingDev, layer.pleConvRingPrevDev, layer.pleHistLen * slotBytes));
    if (!cp) {
        return cp;
    }
    for (std::size_t t = 0U; t <= accepted; ++t) {
        const std::size_t dstSlot                              = (layer.pleVerifySavedHead + t) % layer.pleHistLen;
        const std::expected<void, herald::types::APIError> row = detail::wrapCompute(dev.backend->copyBuffer(layer.pleConvRingDev, dev.bufBatchPleConvIn, slotBytes, dstSlot * slotBytes, t * slotBytes));
        if (!row) {
            return row;
        }
    }
    layer.pleRingHead = (layer.pleVerifySavedHead + accepted + 1U) % layer.pleHistLen;
    return { };
}

/// @brief Allocates TP speculative verify logits and top-K scratch buffers on all ranks (`REQ-019-06`, `REQ-020-02`).
auto SpecOps::allocTpVerifyLogitBuffers(Qwen4ExpModelRunner& runner) -> std::expected<void, herald::types::APIError>
{
    for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
        const std::expected<void, herald::types::APIError> ok = ensureBufferAllocated(*runner.m_devices[r].backend, runner.m_devices[r].bufVerifyLogits, Qwen4ExpModelRunner::kMaxSpecBatch * runner.m_lmHeadShards[r].rows * sizeof(float), "Failed to allocate TP speculative verify logits");
        if (!ok) {
            return ok;
        }
        const std::expected<void, herald::types::APIError> okV = ensureBufferAllocated(*runner.m_devices[r].backend, runner.m_devices[r].bufVerifyTopKVals, Qwen4ExpModelRunner::kMaxSpecBatch * 256U * sizeof(float), "Failed to allocate TP speculative verify top-K values");
        if (!okV) {
            return okV;
        }
        const std::expected<void, herald::types::APIError> okI = ensureBufferAllocated(*runner.m_devices[r].backend, runner.m_devices[r].bufVerifyTopKIds, Qwen4ExpModelRunner::kMaxSpecBatch * 256U * sizeof(std::uint32_t), "Failed to allocate TP speculative verify top-K IDs");
        if (!okI) {
            return okI;
        }
    }
    return { };
}

/// @brief Allocates speculative snapshot arrays across TP or PP layers up to `neededSnaps` (`REQ-020-02`).
auto SpecOps::allocAllSpecSnapshots(
    Qwen4ExpModelRunner& runner,
    ConvSsmBytes bytes,
    std::size_t neededSnaps) -> std::expected<void, herald::types::APIError>
{
    if (runner.m_tensorParallel) {
        const std::expected<void, herald::types::APIError> lb = allocTpVerifyLogitBuffers(runner);
        if (!lb) {
            return lb;
        }
        const std::expected<void, herald::types::APIError> tpOk = allocTpSpecLayerSnaps(runner, bytes, neededSnaps);
        return tpOk ? allocPlePrevRings(runner) : tpOk;
    }
    DeviceSlot& outDev                                     = runner.m_devices[runner.m_outputDeviceIdx];
    const std::expected<void, herald::types::APIError> ok2 = ensureBufferAllocated(*outDev.backend, outDev.bufVerifyLogits, Qwen4ExpModelRunner::kMaxSpecBatch * runner.m_config.vocabSize * sizeof(float), "Failed to allocate speculative verify logits");
    if (!ok2) {
        return ok2;
    }
    const std::expected<void, herald::types::APIError> okV = ensureBufferAllocated(*outDev.backend, outDev.bufVerifyTopKVals, Qwen4ExpModelRunner::kMaxSpecBatch * 256U * sizeof(float), "Failed to allocate speculative verify top-K values");
    if (!okV) {
        return okV;
    }
    const std::expected<void, herald::types::APIError> okI = ensureBufferAllocated(*outDev.backend, outDev.bufVerifyTopKIds, Qwen4ExpModelRunner::kMaxSpecBatch * 256U * sizeof(std::uint32_t), "Failed to allocate speculative verify top-K IDs");
    if (!okI) {
        return okI;
    }
    for (LayerWeights& layer : runner.m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        const std::expected<void, herald::types::APIError> ok = allocSnapPairArray(*runner.m_devices[layer.deviceIdx].backend, layer.convStateSnaps, layer.ssmStateSnaps, { neededSnaps, bytes }, "Failed to allocate speculative snapshots");
        if (!ok) {
            return ok;
        }
    }
    return allocPlePrevRings(runner);
}

/// @brief Allocates TP recurrent speculative snapshot arrays up to `neededSnaps` (`REQ-020-02`).
auto SpecOps::allocTpSpecLayerSnaps(
    Qwen4ExpModelRunner& runner,
    ConvSsmBytes bytes,
    std::size_t neededSnaps) -> std::expected<void, herald::types::APIError>
{
    for (LayerWeights& layer : runner.m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        for (LayerShard& sh : layer.shards) {
            const std::expected<void, herald::types::APIError> ok = allocSnapPairArray(*runner.m_devices[sh.deviceIdx].backend, sh.convStateSnaps, sh.ssmStateSnaps, { neededSnaps, bytes }, "Failed to allocate TP speculative snapshots");
            if (!ok) {
                return ok;
            }
        }
    }
    return { };
}

/// @brief Restores all recurrent speculative snapshots in TP or PP mode (`REQ-020-02`).
auto SpecOps::restoreRecurrentSpecSnaps(
    Qwen4ExpModelRunner& runner,
    std::size_t accepted,
    ConvSsmBytes bytes) noexcept -> std::expected<void, herald::types::APIError>
{
    if (runner.m_tensorParallel) {
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            compute::Backend& b = *runner.m_devices[r].backend;
            for (LayerWeights& layer : runner.m_layers) {
                if (!layer.isRecurrent) {
                    continue;
                }
                const LayerShard& sh                                  = layer.shards[r];
                const std::expected<void, herald::types::APIError> cp = copySnapPair(b, { sh.convState, sh.convStateSnaps[accepted], sh.ssmState, sh.ssmStateSnaps[accepted] }, bytes);
                if (!cp) {
                    return cp;
                }
            }
            return { };
        });
    }
    for (LayerWeights& layer : runner.m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        const std::expected<void, herald::types::APIError> cp = copySnapPair(*runner.m_devices[layer.deviceIdx].backend, { layer.convState, layer.convStateSnaps[accepted], layer.ssmState, layer.ssmStateSnaps[accepted] }, bytes);
        if (!cp) {
            return cp;
        }
    }
    return { };
}
/// @endcond

} // namespace herald::runner
