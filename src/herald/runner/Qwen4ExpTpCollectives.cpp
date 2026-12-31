// REQ-019-06, REQ-008, REQ-019-01.
#include "TpOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Returns `true` when TP all-reduce should use FP16 wire staging (`REQ-019-06`).
auto TpOps::useFp16AllReduce(const Qwen4ExpModelRunner& runner, std::size_t batch) noexcept -> bool
{
    return (batch >= 16U)
        && (runner.m_devices[0].backend->info().kind != compute::BackendKind::CpuReference)
        && (runner.m_devices[0].bufBatchAllReduceF16 != compute::invalidBufferId);
}

/// @brief Downloads one TP rank's `blockOut` partial into host staging (`REQ-019-06`).
auto TpOps::downloadBlockOutPartial(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const TpPartialRef& ref) noexcept -> std::expected<void, herald::types::APIError>
{
    if (ref.useF16) {
        const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f32ToF16(dev.bufBatchAllReduceF16, dev.bufBatchBlockOut, ref.count));
        if (!c) {
            return c;
        }
        if (runner.m_tpSize == 2U) {
            // Round local partial identically through IEEE binary16 before on-device peer sum.
            const std::expected<void, herald::types::APIError> rt = detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, ref.count));
            if (!rt) {
                return rt;
            }
        }
        return detail::wrapCompute(dev.backend->download(dev.bufBatchAllReduceF16, std::as_writable_bytes(std::span(runner.m_hTpPartialsF16[ref.rank].data(), ref.count))));
    }
    const compute::BufferId buf = (ref.batch == 1U) ? dev.bufBlockOut : dev.bufBatchBlockOut;
    return detail::wrapCompute(dev.backend->download(buf, std::as_writable_bytes(std::span(runner.m_hTpPartials[ref.rank].data(), ref.count))));
}

/// @brief Reduces host TP partials into the persistent reduced staging buffer (`REQ-019-06`).
auto TpOps::reducePartialsIntoReduced(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) noexcept -> void
{
    if (runner.m_tpSize == 2U) {
        // REQ-019-06: snapshot 2-rank partials between barriers so rank r cannot overwrite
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
        for (std::size_t i = 0; i < count; ++i) {
            float sum = 0.0F;
            for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
                sum += gguf::fp16ToFloat32(runner.m_hTpPartialsF16[r][i]);
            }
            dst[i] = gguf::float32ToFp16(sum);
        }
        return;
    }
    float* dst = runner.m_hTpReduced.data();
    std::memcpy(dst, runner.m_hTpPartials[0].data(), count * sizeof(float));
    for (std::size_t r = 1; r < runner.m_tpSize; ++r) {
        const float* src = runner.m_hTpPartials[r].data();
        for (std::size_t i = 0; i < count; ++i) {
            dst[i] += src[i];
        }
    }
}

/// @brief Uploads reduced host `blockOut` into `dev` using non-blocking `uploadAsync` (`REQ-019-06`).
auto TpOps::uploadReducedBlockOutAsync(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t batch,
    std::size_t count,
    bool useF16) noexcept -> std::expected<void, herald::types::APIError>
{
    if (useF16) {
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpReducedF16.data(), count))));
        if (!u) {
            return u;
        }
        return detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count));
    }
    const compute::BufferId buf = (batch == 1U) ? dev.bufBlockOut : dev.bufBatchBlockOut;
    return detail::wrapCompute(dev.backend->uploadAsync(buf, std::as_bytes(std::span(runner.m_hTpReduced.data(), count))));
}

/// @brief Uploads peer partial and sums on-device for 2-rank TP, avoiding host FP16 loops (`REQ-019-06`).
auto TpOps::uploadReducedBlockOutRankAsync(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    std::size_t rank,
    std::pair<std::size_t, std::size_t> batchCount,
    bool useF16) noexcept -> std::expected<void, herald::types::APIError>
{
    if (runner.m_tpSize != 2U) {
        return uploadReducedBlockOutAsync(runner, dev, batchCount.first, batchCount.second, useF16);
    }
    const std::size_t peer         = 1U - rank;
    const std::size_t count        = batchCount.second;
    const compute::BufferId dstBuf = (batchCount.first == 1U) ? dev.bufBlockOut : dev.bufBatchBlockOut;
    const compute::BufferId tmpBuf = (batchCount.first == 1U) ? dev.bufMixed : dev.bufBatchMixed;
    if (useF16) {
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpReducedF16.data() + (peer * count), count))));
        if (!u) {
            return u;
        }
        const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f16ToF32(tmpBuf, dev.bufBatchAllReduceF16, count));
        return c ? detail::wrapCompute(dev.backend->add(dstBuf, dstBuf, tmpBuf, count)) : c;
    }
    const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(tmpBuf, std::as_bytes(std::span(runner.m_hTpReduced.data() + (peer * count), count))));
    return u ? detail::wrapCompute(dev.backend->add(dstBuf, dstBuf, tmpBuf, count)) : u;
}

/// @brief Ensures persistent TP host staging vectors hold at least `count` elements (`REQ-019-06`).
auto TpOps::ensureTpStaging(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) -> void
{
    const std::size_t redCount = (runner.m_tpSize == 2U) ? (2U * count) : count;
    if (useF16) {
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            runner.m_hTpPartialsF16[r].resize(std::max(runner.m_hTpPartialsF16[r].size(), count));
        }
        runner.m_hTpReducedF16.resize(std::max(runner.m_hTpReducedF16.size(), redCount));
        return;
    }
    for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
        runner.m_hTpPartials[r].resize(std::max(runner.m_hTpPartials[r].size(), count));
    }
    runner.m_hTpReduced.resize(std::max(runner.m_hTpReduced.size(), redCount));
}

/// @brief All-reduces `bufBatchBlockOut` using FP16 host staging (`REQ-019-06`).
auto TpOps::allReduceFp16(
    Qwen4ExpModelRunner& runner,
    std::size_t count) -> std::expected<void, herald::types::APIError>
{
    ensureTpStaging(runner, count, true);
    const std::expected<void, herald::types::APIError> dl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        return downloadBlockOutPartial(runner, runner.m_devices[r], { r, 2U, count, true });
    });
    if (!dl) {
        return dl;
    }
    reducePartialsIntoReduced(runner, count, true);
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                      = runner.m_devices[r];
        const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { 2U, count }, true);
        return u ? detail::wrapCompute(dev.backend->flush()) : u;
    });
}

/// @brief All-reduces `blockOut` using FP32 host staging (`REQ-019-06`).
auto TpOps::allReduceFp32(
    Qwen4ExpModelRunner& runner,
    std::size_t batch,
    std::size_t count) -> std::expected<void, herald::types::APIError>
{
    ensureTpStaging(runner, count, false);
    const std::expected<void, herald::types::APIError> dl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        return downloadBlockOutPartial(runner, runner.m_devices[r], { r, batch, count, false });
    });
    if (!dl) {
        return dl;
    }
    reducePartialsIntoReduced(runner, count, false);
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                      = runner.m_devices[r];
        const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, false);
        return u ? detail::wrapCompute(dev.backend->flush()) : u;
    });
}

/// @brief Dispatches a fused shared-expert SwiGLU kernel matching `type` (`REQ-019-06`).
auto TpOps::dispatchFusedShardSwiGlu(
    compute::Backend& backend,
    gguf::TensorType type,
    const compute::FusedSwiGluParams& params) noexcept -> std::expected<void, compute::ErrorCode>
{
    const bool aligned = (params.cols % 256) == 0;
    if ((type == gguf::TensorType::Q8_0) && ((params.cols % 32) == 0)) {
        return backend.fusedSwiGluQ80(params);
    }
    if (aligned && (type == gguf::TensorType::Q4_K)) {
        return backend.fusedSwiGluQ4K(params);
    }
    if (aligned && (type == gguf::TensorType::Q5_K)) {
        return backend.fusedSwiGluQ5K(params);
    }
    if (aligned && (type == gguf::TensorType::Q6_K)) {
        return backend.fusedSwiGluQ6K(params);
    }
    return std::unexpected(compute::ErrorCode::NotSupported);
}

/// @brief Runs fused shared-expert SwiGLU on one TP shard when supported (`REQ-019-06`).
auto TpOps::tryFusedSharedShard(
    DeviceSlot& dev,
    const LayerShard& shard,
    std::size_t localShFfn,
    std::size_t hidden) noexcept -> std::expected<bool, herald::types::APIError>
{
    if ((shard.gateShexp.type != shard.upShexp.type) || (shard.gateShexp.cols != hidden)) {
        return false;
    }
    const compute::FusedSwiGluParams params { dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden };
    const std::expected<void, compute::ErrorCode> fr = dispatchFusedShardSwiGlu(*dev.backend, shard.gateShexp.type, params);
    if (fr.has_value()) {
        return true;
    }
    if (fr.error() == compute::ErrorCode::NotSupported) {
        return false;
    }
    return std::unexpected(detail::runnerError(std::string(compute::describeError(fr.error()))));
}

/// @brief Runs unfused routed expert projections for single-token TP shard (`REQ-019-06`).
auto TpOps::runUnfusedMoeShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::pair<std::size_t, std::size_t> dims,
    std::size_t topK) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> g2 = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, dims.second, dims.first, topK, false }));
    if (!g2) {
        return g2;
    }
    const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, dims.second, dims.first, topK, false }));
    if (!u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * dims.second));
}

/// @brief Runs grouped routed MoE projections for batched TP shard (`REQ-019-06`).
auto TpOps::runBatchMoeGrouped(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::size_t active) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                              = runner.m_config;
    const std::size_t localFf                            = runner.m_tpLocalExpFfn;
    const std::expected<void, herald::types::APIError> s = detail::wrapCompute(dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, c.expertCount));
    if (!s) {
        return s;
    }
    if (supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)) {
        const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeGroupedFusedSwiGlu({ dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
        if (!f) {
            return f;
        }
    } else {
        const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
        if (!g) {
            return g;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
        if (!u) {
            return u;
        }
        const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf));
        if (!sm) {
            return sm;
        }
    }
    return detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.hiddenDim, localFf, c.expertCount, active, 1 }));
}

/// @brief Runs single-token routed MoE projections for batched TP shard (`batch == 1`) (`REQ-019-06`).
auto TpOps::runBatchMoeSingle(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::size_t active) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c   = runner.m_config;
    const std::size_t localFf = runner.m_tpLocalExpFfn;
    if (supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)) {
        const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, c.expertUsedCount }));
        if (!f) {
            return f;
        }
    } else {
        const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, false, c.expertUsedCount }));
        if (!g) {
            return g;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, false, c.expertUsedCount }));
        if (!u) {
            return u;
        }
        const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf));
        if (!sm) {
            return sm;
        }
    }
    return detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, localFf, active, true, 1 }));
}

/// @brief Dispatches batched routed MoE via CSR grouping or direct kernels (`REQ-019-06`).
auto TpOps::runBatchMoeDispatch(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t active = batch * runner.m_config.expertUsedCount;
    return (batch >= 2U)
        ? runBatchMoeGrouped(runner, dev, layer, shard, active)
        : runBatchMoeSingle(runner, dev, layer, shard, active);
}

/// @brief Broadcasts `bufResHc` or `bufBatchResHc` from `runner.m_hResHc` / `m_hBatchResHc` (`REQ-019-06`).
auto TpOps::broadcastHostResidual(
    Qwen4ExpModelRunner& runner,
    const std::vector<float>& hostBuf,
    bool isBatch,
    std::size_t skipRank) -> std::expected<void, herald::types::APIError>
{
    return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        if (r == skipRank) {
            return { };
        }
        DeviceSlot& dev             = runner.m_devices[r];
        const compute::BufferId dst = isBatch ? dev.bufBatchResHc : dev.bufResHc;
        return detail::wrapCompute(dev.backend->uploadAsync(dst, std::as_bytes(std::span(hostBuf))));
    });
}

/// @brief Projects fused or split DeltaNet inputs and runs causal conv1d SiLU for one TP rank (`REQ-019-34`).
/// @satisfies REQ-019-34
auto TpOps::projectSingleRecurrentRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh,
    std::size_t localConvDim) noexcept -> std::expected<void, herald::types::APIError>
{
    const bool fusedQkv = (sh.attnQkvGate.id != compute::invalidBufferId);
    if (fusedQkv) {
        const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufQkvGate, sh.attnQkvGate, dev.bufMixed);
        if (!ok) {
            return ok;
        }
    } else {
        const std::expected<void, herald::types::APIError> okQ = runner.matVec(dev, dev.bufQkv, sh.attnQkv, dev.bufMixed);
        if (!okQ) {
            return okQ;
        }
        const std::expected<void, herald::types::APIError> okG = runner.matVec(dev, dev.bufZGate, sh.attnGate, dev.bufMixed);
        if (!okG) {
            return okG;
        }
    }
    const std::expected<void, herald::types::APIError> okB = runner.matVec(dev, dev.bufBetaAlpha, sh.ssmBetaAlpha, dev.bufMixed);
    if (!okB) {
        return okB;
    }
    const compute::BufferId qkvBuf = fusedQkv ? dev.bufQkvGate : dev.bufQkv;
    return detail::wrapCompute(dev.backend->causalConv1dSilu({ dev.bufConvOut, sh.convState, qkvBuf, sh.ssmConv1d.id, localConvDim, runner.m_config.ssmConvKernel }));
}

/// @brief Runs single-token sharded recurrent sublayer on one TP rank (`REQ-019-06`).
auto TpOps::runRecurrentRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::size_t localConvDim                         = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * c.ssmStateSize;
    const std::expected<void, herald::types::APIError> ok5 = projectSingleRecurrentRank(runner, dev, sh, localConvDim);
    if (!ok5) {
        return ok5;
    }
    const bool fusedQkv                                    = (sh.attnQkvGate.id != compute::invalidBufferId);
    const compute::BufferId gateBuf                        = fusedQkv ? dev.bufQkvGate : dev.bufZGate;
    const std::size_t gateOff                              = fusedQkv ? localConvDim : 0U;
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepare({ dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, runner.m_tpLocalSsmV }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetStep({ dev.bufGdnOut, sh.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, runner.m_tpLocalSsmV, c.ssmStateSize }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufGdnOut, dev.bufGdnOut, gateBuf, sh.ssmNorm.id, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, gateOff }));
    if (!ok2) {
        return ok2;
    }
    return runner.matVec(dev, dev.bufBlockOut, sh.ssmOut, dev.bufGdnOut);
}

/// @brief Runs single-token sharded attention core (QSA sparse or dense) on one TP rank (`REQ-019-06`).
auto TpOps::runAttentionCoreRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh,
    std::size_t position,
    float attnScale) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c = runner.m_config;
    if (!sh.hasQsa) {
        return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
    }
    const std::size_t cr                                   = c.indexerCompressRatio;
    const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
    const std::expected<void, herald::types::APIError> ok6 = runner.matVec(dev, dev.bufIdxKRaw, sh.indexKProj, dev.bufMixed);
    if (!ok6) {
        return ok6;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ sh.idxKPoolCache, sh.idxKRawRing, dev.bufIdxKRaw, sh.indexKNorm.id, position, 1, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    if (position + 1 <= c.indexerTopK) {
        return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
    }
    const std::expected<void, herald::types::APIError> ok4 = runner.matVec(dev, dev.bufIdxQ, sh.indexQProj, dev.bufMixed);
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufIdxQ, dev.bufIdxQ, sh.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, sh.idxKPoolCache, position, 1, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
    if (!ok2) {
        return ok2;
    }
    return detail::wrapCompute(dev.backend->gqaAttentionSparse({ dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, maxSel, attnScale, runner.m_options.kvCacheType }));
}

/// @brief Runs single-token sharded GQA/QSA attention sublayer on one TP rank (`REQ-019-06`).
auto TpOps::runAttentionRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh,
    std::size_t position,
    float attnScale) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::size_t localQDim                            = runner.m_tpLocalQHeads * c.headDim;
    const std::expected<void, herald::types::APIError> ok9 = runner.matVec(dev, dev.bufQFull, sh.attnQ, dev.bufMixed);
    if (!ok9) {
        return ok9;
    }
    const std::expected<void, herald::types::APIError> ok8 = runner.matVec(dev, dev.bufK, sh.attnK, dev.bufMixed);
    if (!ok8) {
        return ok8;
    }
    const std::expected<void, herald::types::APIError> ok7 = runner.matVec(dev, dev.bufV, sh.attnV, dev.bufMixed);
    if (!ok7) {
        return ok7;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufQ, dev.bufQGate, dev.bufQFull, sh.attnQNorm.id, runner.m_tpLocalQHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ sh.kCache, sh.vCache, dev.bufK, dev.bufV, sh.attnKNorm.id, runner.m_tpLocalKVHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps, runner.m_options.kvCacheType }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = runAttentionCoreRank(runner, dev, sh, position, attnScale);
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, localQDim));
    if (!ok2) {
        return ok2;
    }
    return runner.matVec(dev, dev.bufBlockOut, sh.attnOutput, dev.bufAttnOut);
}

/// @brief Runs batched sharded QKV/beta/alpha projections on one TP rank (`REQ-019-06`).
auto TpOps::projectBatchRecurrentRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    const LayerShard& sh,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    if (sh.attnQkvGate.id != compute::invalidBufferId) {
        const std::expected<void, herald::types::APIError> ok1 = runner.matMat(dev, dev.bufBatchQkvGate, sh.attnQkvGate, dev.bufBatchMixed, batch);
        if (!ok1) {
            return ok1;
        }
    } else {
        const std::expected<void, herald::types::APIError> okQ = runner.matMat(dev, dev.bufBatchQkv, sh.attnQkv, dev.bufBatchMixed, batch);
        if (!okQ) {
            return okQ;
        }
        const std::expected<void, herald::types::APIError> okG = runner.matMat(dev, dev.bufBatchZGate, sh.attnGate, dev.bufBatchMixed, batch);
        if (!okG) {
            return okG;
        }
    }
    return runner.matMat(dev, dev.bufBatchBetaAlpha, sh.ssmBetaAlpha, dev.bufBatchMixed, batch);
}

/// @brief Runs batched sharded recurrent sublayer on one TP rank (`REQ-019-06`).
auto TpOps::runBatchRecurrentRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                 = runner.m_config;
    const std::size_t localValDim                           = runner.m_tpLocalSsmV * c.ssmStateSize;
    const std::size_t localConvDim                          = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * c.ssmStateSize;
    const bool fusedQkv                                     = (sh.attnQkvGate.id != compute::invalidBufferId);
    const std::size_t qkvGateStride                         = fusedQkv ? (localConvDim + localValDim) : 0U;
    const compute::BufferId qkvBuf                          = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchQkv;
    const compute::BufferId gateBuf                         = fusedQkv ? dev.bufBatchQkvGate : dev.bufBatchZGate;
    const std::size_t gateOff                               = fusedQkv ? localConvDim : 0U;
    const std::size_t gateHeadsPerTok                       = fusedQkv ? runner.m_tpLocalSsmV : 0U;
    const std::expected<void, herald::types::APIError> proj = projectBatchRecurrentRank(runner, dev, sh, batch);
    if (!proj) {
        return proj;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatch({ dev.bufBatchConvOut, sh.convState, qkvBuf, sh.ssmConv1d.id, localConvDim, c.ssmConvKernel, batch, qkvGateStride, 0 }));
    if (!ok5) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, batch, runner.m_tpLocalSsmV * 2, runner.m_tpLocalSsmV, 0 }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatch({ dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, runner.m_tpLocalSsmV, c.ssmStateSize, batch }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, gateBuf, sh.ssmNorm.id, batch * runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, gateOff, qkvGateStride, gateHeadsPerTok }));
    if (!ok2) {
        return ok2;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, sh.ssmOut, dev.bufBatchGdnOut, batch);
}

/// @brief Runs batched sharded attention core (QSA sparse or dense) on one TP rank (`REQ-019-06`).
auto TpOps::runBatchAttentionCoreRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh,
    std::pair<std::size_t, std::size_t> posBatch,
    float attnScale) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c    = runner.m_config;
    const std::size_t startPos = posBatch.first;
    const std::size_t batch    = posBatch.second;
    if (!sh.hasQsa) {
        return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, startPos, batch, attnScale, runner.m_options.kvCacheType }));
    }
    const std::size_t cr                                   = c.indexerCompressRatio;
    const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
    const std::expected<void, herald::types::APIError> ok6 = runner.matMat(dev, dev.bufBatchIdxKRaw, sh.indexKProj, dev.bufBatchMixed, batch);
    if (!ok6) {
        return ok6;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ sh.idxKPoolCache, sh.idxKRawRing, dev.bufBatchIdxKRaw, sh.indexKNorm.id, startPos, batch, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    if (startPos + batch <= c.indexerTopK) {
        return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, startPos, batch, attnScale, runner.m_options.kvCacheType }));
    }
    const std::expected<void, herald::types::APIError> ok4 = runner.matMat(dev, dev.bufBatchIdxQ, sh.indexQProj, dev.bufBatchMixed, batch);
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufBatchIdxQ, dev.bufBatchIdxQ, sh.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps }));
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, sh.idxKPoolCache, startPos, batch, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
    if (!ok2) {
        return ok2;
    }
    return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse({ dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, batch, attnScale, runner.m_options.kvCacheType }));
}

/// @brief Runs batched sharded GQA/QSA attention sublayer on one TP rank (`REQ-019-06`).
auto TpOps::runBatchAttentionRank(
    const Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerShard& sh,
    std::pair<std::size_t, std::size_t> posBatch,
    float attnScale) noexcept -> std::expected<void, herald::types::APIError>
{
    const Qwen4ExpConfig& c                                = runner.m_config;
    const std::size_t startPos                             = posBatch.first;
    const std::size_t batch                                = posBatch.second;
    const std::expected<void, herald::types::APIError> ok9 = runner.matMat(dev, dev.bufBatchQFull, sh.attnQ, dev.bufBatchMixed, batch);
    if (!ok9) {
        return ok9;
    }
    const std::expected<void, herald::types::APIError> ok8 = runner.matMat(dev, dev.bufBatchK, sh.attnK, dev.bufBatchMixed, batch);
    if (!ok8) {
        return ok8;
    }
    const std::expected<void, herald::types::APIError> ok7 = runner.matMat(dev, dev.bufBatchV, sh.attnV, dev.bufBatchMixed, batch);
    if (!ok7) {
        return ok7;
    }
    const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, sh.attnQNorm.id, runner.m_tpLocalQHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps }));
    if (!ok5) {
        return ok5;
    }
    const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ sh.kCache, sh.vCache, dev.bufBatchK, dev.bufBatchV, sh.attnKNorm.id, runner.m_tpLocalKVHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps, runner.m_options.kvCacheType }));
    if (!ok4) {
        return ok4;
    }
    const std::expected<void, herald::types::APIError> ok3 = runBatchAttentionCoreRank(runner, dev, sh, posBatch, attnScale);
    if (!ok3) {
        return ok3;
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * runner.m_tpLocalQHeads * c.headDim));
    if (!ok2) {
        return ok2;
    }
    return runner.matMat(dev, dev.bufBatchBlockOut, sh.attnOutput, dev.bufBatchAttnOut, batch);
}

/// @brief Runs optional single-token PLE layer on rank 0 and broadcasts residual (`REQ-019-06`).
auto TpOps::runPleSingleTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    std::uint32_t tokenId,
    bool normReady) -> std::expected<bool, herald::types::APIError>
{
    if (!layer.hasPle) {
        return normReady;
    }
    DeviceSlot& dev0 = runner.m_devices[runner.m_pleDeviceIdx];
    if (layer.pleConvRingDev != compute::invalidBufferId) {
        const std::expected<void, herald::types::APIError> p = runner.runPleLayerDevice(dev0, layer, tokenId, false);
        if (!p.has_value()) {
            return std::unexpected(p.error());
        }
        const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev0.backend->download(dev0.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
        if (!d.has_value()) {
            return std::unexpected(d.error());
        }
        const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hResHc, false, runner.m_pleDeviceIdx);
        return b.has_value() ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(b.error());
    }
    const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev0.backend->download(dev0.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
    if (!d2) {
        return std::unexpected(d2.error());
    }
    const std::expected<void, herald::types::APIError> p2 = runner.runPleLayer(dev0, runner.m_hResHc, layer, tokenId);
    if (!p2) {
        return std::unexpected(p2.error());
    }
    const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hResHc, false);
    if (!b) {
        return std::unexpected(b.error());
    }
    return false;
}

/// @brief Runs optional batched PLE layer on rank 0 and broadcasts residual (`REQ-019-06`).
auto TpOps::runPleBatchTp(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    bool normReady) -> std::expected<bool, herald::types::APIError>
{
    if (!layer.hasPle) {
        return normReady;
    }
    DeviceSlot& dev0 = runner.m_devices[runner.m_pleDeviceIdx];
    if (layer.pleConvRingDev != compute::invalidBufferId) {
        const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatchDevice(dev0, layer, tokens, runner.m_tokHistory, false);
        if (!p.has_value()) {
            return std::unexpected(p.error());
        }
        const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev0.backend->download(dev0.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!d.has_value()) {
            return std::unexpected(d.error());
        }
        const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hBatchResHc, true, runner.m_pleDeviceIdx);
        return b.has_value() ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(b.error());
    }
    const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev0.backend->download(dev0.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
    if (!d2) {
        return std::unexpected(d2.error());
    }
    const std::expected<void, herald::types::APIError> p2 = runner.runPleLayerBatch(dev0, runner.m_hBatchResHc, layer, tokens);
    if (!p2) {
        return std::unexpected(p2.error());
    }
    const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hBatchResHc, true);
    if (!b) {
        return std::unexpected(b.error());
    }
    return false;
}

/// @brief Flushes deferred FFN residual injection before a host-side PLE layer (`REQ-019-06`).
auto TpOps::flushPendingFfnBeforePle(
    Qwen4ExpModelRunner& runner,
    std::size_t batch,
    bool pendingFfn) -> std::expected<bool, herald::types::APIError>
{
    if (!pendingFfn) {
        return false;
    }
    const Qwen4ExpConfig& c                               = runner.m_config;
    const std::size_t count                               = batch * c.hiddenDim;
    const bool useF16                                     = useFp16AllReduce(runner, batch);
    const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
        DeviceSlot& dev                                      = runner.m_devices[r];
        const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, useF16);
        if (!u) {
            return u;
        }
        if (batch == 1U) {
            return detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
        }
        return detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
    });
    return ok ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(ok.error());
}
/// @endcond

} // namespace herald::runner
