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

/// @brief Releases any active transfer or compute fences stored in `pf` (`REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::releaseColdPrefetch(compute::Backend& bk, ColdMoePrefetch& pf) noexcept -> void
{
    for (compute::FenceId& fence : pf.copyFences) {
        if (fence != compute::invalidFenceId) {
            bk.releaseFence(fence);
            fence = compute::invalidFenceId;
        }
    }
    if (pf.readyFence != compute::invalidFenceId) {
        bk.releaseFence(pf.readyFence);
        pf.readyFence = compute::invalidFenceId;
    }
    pf.stagedLayer = std::numeric_limits<std::size_t>::max();
    pf.stageDown   = false;
}

/// @brief Returns `true` when cold-only MoE staging is eligible for `layer` (`REQ-019-05`, `REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::canStageColdMoe(const DeviceSlot& dev, const LayerWeights& layer, std::size_t batch) noexcept -> bool
{
    return (batch >= 64U) && layer.moeOnDevice && (layer.coldExpertCount > 0U)
        && (layer.vramExpertCount == 0U) && (dev.backend->info().kind != compute::BackendKind::CpuReference);
}

namespace {

    /// @brief Computes saturating positive growth bytes (`need - cur`, or `0`).
    /// @param[in] need Required byte capacity.
    /// @param[in] cur Current allocated byte capacity.
    /// @return Additional bytes needed.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-38
    [[nodiscard]] std::size_t growthBytes(std::size_t need, std::size_t cur) noexcept
    {
        return (need > cur) ? (need - cur) : 0U;
    }

    /// @brief Waits on and releases any partially submitted transfer fences (`REQ-019-38`).
    /// @param[in,out] bk Owning compute backend.
    /// @param[in] fences Transfer fence triplet to drain.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-38
    void drainTransferFences(compute::Backend& bk, const std::array<compute::FenceId, 3>& fences) noexcept
    {
        for (const compute::FenceId fence : fences) {
            if (fence != compute::invalidFenceId) {
                (void)bk.waitFence(fence);
                bk.releaseFence(fence);
            }
        }
    }

    /// @brief Enqueues async SDMA copies for `count` cold buffers (`2` gate+up or `3` full triplet) (`REQ-019-38`).
    /// @param[in,out] bk Owning compute backend.
    /// @param[in] dstSlots Destination VRAM staging slots.
    /// @param[in] srcHost Source host-pinned expert buffers.
    /// @param[in] sizes Packed byte sizes for each buffer.
    /// @param[in] gateAndCount `{ gateFence, copyCount }`.
    /// @return Populated fence array on success, or `std::nullopt` after draining partial copies.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-38
    [[nodiscard]] std::optional<std::array<compute::FenceId, 3>> enqueueAsyncColdCopies(
        compute::Backend& bk,
        const std::array<compute::BufferId, 3>& dstSlots,
        const std::array<compute::BufferId, 3>& srcHost,
        const std::array<std::size_t, 3>& sizes,
        std::pair<compute::FenceId, std::size_t> gateAndCount) noexcept
    {
        std::array<compute::FenceId, 3> fences { compute::invalidFenceId, compute::invalidFenceId, compute::invalidFenceId };
        for (std::size_t i = 0U; i < gateAndCount.second; ++i) {
            const std::expected<compute::FenceId, compute::ErrorCode> f = bk.copyBufferAsyncOnTransferQueue(
                { .dst = dstSlots[i], .src = srcHost[i], .dstOffset = 0U, .srcOffset = 0U, .byteSize = sizes[i], .waitComputeFence = gateAndCount.first });
            if ((!f.has_value()) || (*f == compute::invalidFenceId)) {
                drainTransferFences(bk, fences);
                return std::nullopt;
            }
            fences[i] = *f;
        }
        return fences;
    }

} // namespace

/// @brief Ensures single-slot cold MoE staging buffers fit within live VRAM headroom (`REQ-019-16`, `REQ-019-38`).
/// @details Keeps `Q2_0` down matrices on contiguous zero-copy PCIe (~24.6 GB/s) or degrades to
///          gate+up-only staging when full triplet staging would breach the 384 MiB reserve.
/// @satisfies REQ-019-38
auto BatchOps::ensureSingleColdSlot(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const std::array<std::size_t, 3>& sizes,
    bool& outStageDown) noexcept -> bool
{
    compute::Backend& bk       = *dev.backend;
    const std::size_t curGu    = bk.bufferSize(dev.stageGate[0]).value_or(0U) + bk.bufferSize(dev.stageUp[0]).value_or(0U);
    const std::size_t curDn    = bk.bufferSize(dev.stageDown[0]).value_or(0U);
    const std::size_t needGu   = sizes[0] + sizes[1];
    const std::size_t extraGu  = growthBytes(needGu, curGu);
    const std::size_t extraAll = growthBytes(needGu + sizes[2], curGu + curDn);
    const std::size_t freeVram = bk.deviceTopology().freeMemBytes;
    // REQ-019-38: leave 384 MiB headroom for full triplet staging, or 96 MiB for gate+up-only staging.
    constexpr std::size_t kFullReserveBytes = 384ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kGuReserveBytes   = 96ULL * 1024ULL * 1024ULL;
    const bool downFits                     = (freeVram == 0U) || (freeVram >= (extraAll + kFullReserveBytes));
    bool wantDown                           = (layer.downExps.type != gguf::TensorType::Q2_0) && downFits;
    if ((!wantDown) && (freeVram > 0U) && (freeVram < (extraGu + kGuReserveBytes))) {
        outStageDown = false;
        return false;
    }
    ensureStagingSlot(bk, dev.stageGate[0], sizes[0]);
    ensureStagingSlot(bk, dev.stageUp[0], sizes[1]);
    if (wantDown) {
        ensureStagingSlot(bk, dev.stageDown[0], sizes[2]);
        if (dev.stageDown[0] == compute::invalidBufferId) {
            wantDown = false;
        }
    }
    outStageDown = wantDown;
    return (dev.stageGate[0] != compute::invalidBufferId) && (dev.stageUp[0] != compute::invalidBufferId);
}

/// @brief Resolves packed byte sizes for a cold-pinned expert triplet (`REQ-019-16`, `REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::queryColdTripletSizes(
    const compute::Backend& bk,
    const LayerWeights& layer,
    std::array<std::size_t, 3>& outSizes) noexcept -> bool
{
    const std::expected<std::size_t, compute::ErrorCode> gB = bk.bufferSize(layer.gateExpsHost);
    const std::expected<std::size_t, compute::ErrorCode> uB = bk.bufferSize(layer.upExpsHost);
    const std::expected<std::size_t, compute::ErrorCode> dB = bk.bufferSize(layer.downExpsHost);
    if ((!gB.has_value()) || (!uB.has_value()) || (!dB.has_value())) {
        return false;
    }
    outSizes = { *gB, *uB, *dB };
    return true;
}

/// @brief Computes maximum `[gate, up, down]` byte sizes across all cold MoE layers on `dev` (`REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::maxColdSlotSizes(
    const Qwen4ExpModelRunner& runner,
    const DeviceSlot& dev,
    const std::array<std::size_t, 3>& minSizes) noexcept -> std::array<std::size_t, 3>
{
    std::array<std::size_t, 3> maxSizes = minSizes;
    for (const LayerWeights& cand : runner.m_layers) {
        std::array<std::size_t, 3> candSizes { };
        if ((&runner.m_devices[cand.deviceIdx] == &dev) && (cand.vramExpertCount == 0U)
            && (cand.coldExpertCount > 0U) && queryColdTripletSizes(*dev.backend, cand, candSizes)) {
            maxSizes[0] = std::max(maxSizes[0], candSizes[0]);
            maxSizes[1] = std::max(maxSizes[1], candSizes[1]);
            maxSizes[2] = std::max(maxSizes[2], candSizes[2]);
        }
    }
    return maxSizes;
}

/// @brief Runs `runMoeFfnBatch` with single-slot staged VRAM handles installed (`REQ-019-16`, `REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::runWithSlot0Experts(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    std::size_t batch,
    bool stageDown) -> std::expected<void, herald::types::APIError>
{
    const std::array<compute::BufferId, 4> orig { layer.gateExpsDev, layer.upExpsDev, layer.downExpsDev, layer.expertRemapDev };
    layer.gateExpsDev.value = dev.stageGate[0].value;
    layer.upExpsDev.value   = dev.stageUp[0].value;
    if (stageDown) {
        layer.downExpsDev.value = dev.stageDown[0].value;
    }
    // REQ-019-38: clearing expertRemapDev uses direct contiguous indexing for both VRAM SwiGLU and zero-copy Q2_0 down.
    layer.expertRemapDev.value                                = compute::invalidBufferId.value;
    const std::expected<void, herald::types::APIError> moeRes = runner.runMoeFfnBatch(dev, layer, batch);
    layer.gateExpsDev.value                                   = orig[0].value;
    layer.upExpsDev.value                                     = orig[1].value;
    layer.downExpsDev.value                                   = orig[2].value;
    layer.expertRemapDev.value                                = orig[3].value;
    return moeRes;
}

/// @brief Records a compute fence and starts async prefetch for the next cold layer on `dev` (`REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::scheduleNextColdPrefetch(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    DimPair range,
    std::size_t batch,
    ColdMoePrefetch& pf) noexcept -> void
{
    const std::expected<compute::FenceId, compute::ErrorCode> fence = dev.backend->recordComputeFence();
    if ((!fence.has_value()) || (*fence == compute::invalidFenceId)) {
        return;
    }
    pf.readyFence = *fence;
    prefetchNextColdMoe(runner, dev, range, batch, pf);
}

/// @brief Enqueues async SDMA copies for the next eligible cold MoE layer into slot 0 (`REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::prefetchNextColdMoe(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    DimPair range,
    std::size_t batch,
    ColdMoePrefetch& pf) noexcept -> void
{
    if (pf.readyFence == compute::invalidFenceId) {
        return;
    }
    const compute::FenceId gateFence = pf.readyFence;
    pf.readyFence                    = compute::invalidFenceId;
    std::size_t target               = range.second;
    for (std::size_t k = range.first; k < range.second; ++k) {
        const LayerWeights& cand = runner.m_layers[k];
        if ((&runner.m_devices[cand.deviceIdx] == &dev) && canStageColdMoe(dev, cand, batch)) {
            target = k;
            break;
        }
    }
    std::array<std::size_t, 3> sizes { };
    bool stageDown = false;
    if ((target >= range.second) || (!queryColdTripletSizes(*dev.backend, runner.m_layers[target], sizes)) || (!ensureSingleColdSlot(dev, runner.m_layers[target], maxColdSlotSizes(runner, dev, sizes), stageDown))) {
        dev.backend->releaseFence(gateFence);
        return;
    }
    const LayerWeights& layer = runner.m_layers[target];
    const std::array<compute::BufferId, 3> dstSlots { dev.stageGate[0], dev.stageUp[0], dev.stageDown[0] };
    const std::array<compute::BufferId, 3> srcHost { layer.gateExpsHost, layer.upExpsHost, layer.downExpsHost };
    const std::size_t copyCount = stageDown ? 3U : 2U;
    const std::optional<std::array<compute::FenceId, 3>> fences
        = enqueueAsyncColdCopies(*dev.backend, dstSlots, srcHost, sizes, { gateFence, copyCount });
    dev.backend->releaseFence(gateFence);
    if (!fences.has_value()) {
        return;
    }
    pf.stagedLayer = target;
    pf.copyFences  = *fences;
    pf.stageDown   = stageDown;
}

/// @brief Consumes an async-prefetched cold MoE layer or stages it synchronously into slot 0 (`REQ-019-16`, `REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::consumeOrStageColdMoe(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    DimPair ilBatch,
    BatchLayerCtx& ctx) -> std::expected<bool, herald::types::APIError>
{
    if (ctx.prefetch.stagedLayer == ilBatch.first) {
        const bool stageDown = ctx.prefetch.stageDown;
        for (const compute::FenceId f : ctx.prefetch.copyFences) {
            if (f == compute::invalidFenceId) {
                continue;
            }
            const std::expected<void, compute::ErrorCode> w = dev.backend->enqueueComputeWait(f);
            if (!w.has_value()) {
                releaseColdPrefetch(*dev.backend, ctx.prefetch);
                return std::unexpected(detail::wrapCompute(w).error());
            }
        }
        releaseColdPrefetch(*dev.backend, ctx.prefetch);
        const std::expected<void, herald::types::APIError> moeRes = runWithSlot0Experts(runner, dev, layer, ilBatch.second, stageDown);
        if (!moeRes.has_value()) {
            return std::unexpected(moeRes.error());
        }
        scheduleNextColdPrefetch(runner, dev, { ilBatch.first + 1U, ctx.layerEnd }, ilBatch.second, ctx.prefetch);
        return true;
    }
    if (!canStageColdMoe(dev, layer, ilBatch.second)) {
        return false;
    }
    std::array<std::size_t, 3> sizes { };
    bool stageDown = false;
    if ((!queryColdTripletSizes(*dev.backend, layer, sizes)) || (!ensureSingleColdSlot(dev, layer, maxColdSlotSizes(runner, dev, sizes), stageDown))) {
        return false;
    }
    releaseColdPrefetch(*dev.backend, ctx.prefetch);
    const std::expected<void, herald::types::APIError> res = dispatchStagedMoeSwap(runner, dev, layer, sizes, { ilBatch.second, stageDown });
    if (!res.has_value()) {
        return std::unexpected(res.error());
    }
    scheduleNextColdPrefetch(runner, dev, { ilBatch.first + 1U, ctx.layerEnd }, ilBatch.second, ctx.prefetch);
    return true;
}

/// @brief Copies cold experts into slot 0, runs `runMoeFfnBatch`, and restores handles (`REQ-019-05`, `REQ-019-38`).
/// @satisfies REQ-019-38
auto BatchOps::dispatchStagedMoeSwap(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    LayerWeights& layer,
    const std::array<std::size_t, 3>& sizes,
    std::pair<std::size_t, bool> batchAndDown) -> std::expected<void, herald::types::APIError>
{
    // REQ-019-16. Never publish stale or partially copied weights to an expert kernel.
    if (batchAndDown.second) {
        const std::expected<void, compute::ErrorCode> copied = copyStagedExperts(*dev.backend, { dev.stageGate[0], dev.stageUp[0], dev.stageDown[0] },
            { layer.gateExpsHost, layer.upExpsHost, layer.downExpsHost }, sizes);
        if (!copied) {
            return detail::wrapCompute(copied);
        }
    } else {
        const std::array<compute::BufferId, 2> slots { dev.stageGate[0], dev.stageUp[0] };
        const std::array<compute::BufferId, 2> weights { layer.gateExpsHost, layer.upExpsHost };
        for (std::size_t i = 0U; i < 2U; ++i) {
            const std::expected<void, compute::ErrorCode> copied = dev.backend->copyBuffer(slots[i], weights[i], sizes[i]);
            if (!copied) {
                return detail::wrapCompute(copied);
            }
        }
    }
    return runWithSlot0Experts(runner, dev, layer, batchAndDown.first, batchAndDown.second);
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
        const std::expected<bool, herald::types::APIError> st = consumeOrStageColdMoe(runner, dev, layer, { il, batch }, ctx);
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
    BatchLayerCtx ctx { .tokens = tokens, .prior = runner.m_tokHistory, .startPos = startPos, .prePle = prePle, .layerEnd = runner.m_layers.size(), .allowStagedMoe = true, .normReady = false, .prefetch = { } };
    scheduleNextColdPrefetch(runner, runner.m_devices[curDev], { 0U, ctx.layerEnd }, tokens.size(), ctx.prefetch);
    std::size_t onCur = 0;
    for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
        if (runner.m_layers[il].deviceIdx != curDev) {
            releaseColdPrefetch(*runner.m_devices[curDev].backend, ctx.prefetch);
            const std::expected<void, herald::types::APIError> h = handoffBatchDevice(runner, curDev, runner.m_layers[il].deviceIdx);
            if (!h) {
                return std::unexpected(h.error());
            }
            curDev        = runner.m_layers[il].deviceIdx;
            ctx.normReady = false;
            onCur         = 0;
            scheduleNextColdPrefetch(runner, runner.m_devices[curDev], { il, ctx.layerEnd }, tokens.size(), ctx.prefetch);
        }
        const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx);
        if (!st) {
            releaseColdPrefetch(*runner.m_devices[curDev].backend, ctx.prefetch);
            return std::unexpected(st.error());
        }
        if ((onCur == 0) || ((onCur % 4) == 0)) {
            (void)runner.m_devices[curDev].backend->flush();
        }
        ++onCur;
    }
    releaseColdPrefetch(*runner.m_devices[curDev].backend, ctx.prefetch);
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

/// @brief Executes a single-device contiguous layer range loop (`REQ-019-05`, `REQ-019-38`).
auto BatchOps::runBatchLayerLoop(
    Qwen4ExpModelRunner& runner,
    std::size_t layerBegin,
    BatchLayerCtx& ctx,
    DeviceSlot& dev) -> std::expected<void, herald::types::APIError>
{
    if (ctx.allowStagedMoe && (ctx.prefetch.stagedLayer >= ctx.layerEnd)) {
        scheduleNextColdPrefetch(runner, dev, { layerBegin, ctx.layerEnd }, ctx.tokens.size(), ctx.prefetch);
    }
    for (std::size_t il = layerBegin; il < ctx.layerEnd; ++il) {
        const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx);
        if (!st) {
            releaseColdPrefetch(*dev.backend, ctx.prefetch);
            return st;
        }
        if ((il == layerBegin) || (((il - layerBegin) % 4) == 0)) {
            (void)dev.backend->flush();
        }
    }
    releaseColdPrefetch(*dev.backend, ctx.prefetch);
    return { };
}
/// @endcond

} // namespace herald::runner
