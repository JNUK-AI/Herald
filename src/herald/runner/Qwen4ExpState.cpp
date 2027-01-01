// REQ-019-03, REQ-008, REQ-019-01, REQ-021-02.
#include "StateOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Restores one layer/shard during `restorePrefixSnapshot` (`REQ-019-03`).
auto StateOps::restoreOneSlot(
    Qwen4ExpModelRunner& runner,
    compute::Backend& backend,
    bool isRecurrent,
    const std::array<compute::BufferId, 4>& bufs,
    RestoreSlotCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    const PrefixSnapshot& snap = *ctx.snap;
    if (!isRecurrent) {
        const std::size_t idx = ctx.cursors[1]++;
        return uploadKvPairIfNeeded(backend, { bufs[2], bufs[3] }, snap.kCaches[idx], snap.vCaches[idx], ctx.skipAppendOnly);
    }
    const std::size_t idx                                 = ctx.cursors[0]++;
    const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.upload(bufs[0], snap.convStates[idx]));
    if (!ok) {
        return ok;
    }
    return restoreSsmState(runner, backend, bufs[1], snap.ssmStates[idx], *ctx.ssmTmp);
}

/// @brief Restores QSA raw rings and pooled caches from `snap` (`REQ-019-03`).
auto StateOps::restoreQsaCaches(
    Qwen4ExpModelRunner& runner,
    const PrefixSnapshot& snap,
    bool skipAppendOnly) noexcept -> std::expected<void, herald::types::APIError>
{
    if (!runner.m_qsaActive || snap.qsaRawRings.empty()) {
        return { };
    }
    std::size_t qIdx = 0;
    for (LayerWeights& layer : runner.m_layers) {
        if (!layer.hasQsa) {
            continue;
        }
        if (!runner.m_tensorParallel && (qIdx < snap.qsaRawRings.size())) {
            const std::expected<void, herald::types::APIError> ok = restoreQsaOne(*runner.m_devices[layer.deviceIdx].backend, { layer.idxKRawRing, layer.idxKPoolCache }, snap, qIdx++, skipAppendOnly);
            if (!ok) {
                return ok;
            }
            continue;
        }
        for (LayerShard& sh : layer.shards) {
            if (!sh.hasQsa || (qIdx >= snap.qsaRawRings.size())) {
                continue;
            }
            const std::expected<void, herald::types::APIError> ok = restoreQsaOne(*runner.m_devices[sh.deviceIdx].backend, { sh.idxKRawRing, sh.idxKPoolCache }, snap, qIdx++, skipAppendOnly);
            if (!ok) {
                return ok;
            }
        }
    }
    return { };
}

/// @brief Restores one QSA ring/pool pair (`REQ-019-03`).
auto StateOps::restoreQsaOne(
    compute::Backend& backend,
    std::pair<compute::BufferId, compute::BufferId> bufs,
    const PrefixSnapshot& snap,
    std::size_t qIdx,
    bool skipAppendOnly) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.upload(bufs.first, snap.qsaRawRings[qIdx]));
    if (!ok) {
        return ok;
    }
    if (skipAppendOnly || snap.qsaPoolCaches[qIdx].empty()) {
        return { };
    }
    return detail::wrapCompute(backend.upload(bufs.second, snap.qsaPoolCaches[qIdx]));
}

/// @brief Restores MTP KV caches and last hidden state (`REQ-019-03`).
auto StateOps::restoreMtpState(
    Qwen4ExpModelRunner& runner,
    const PrefixSnapshot& snap,
    bool skipAppendOnly) noexcept -> std::expected<void, herald::types::APIError>
{
    if (!runner.m_mtpActive || !runner.m_mtp || snap.mtpLastHidden.empty()) {
        return { };
    }
    if (!runner.m_tensorParallel) {
        if (snap.mtpKCaches.empty()) {
            return { };
        }
        compute::Backend& b                                   = *runner.m_devices[runner.m_mtp->layer.deviceIdx].backend;
        const std::expected<void, herald::types::APIError> ok = uploadKvPairIfNeeded(b, { runner.m_mtp->layer.kCache, runner.m_mtp->layer.vCache }, snap.mtpKCaches[0], snap.mtpVCaches[0], skipAppendOnly);
        if (!ok) {
            return ok;
        }
        return detail::wrapCompute(runner.m_devices[runner.m_outputDeviceIdx].backend->upload(runner.m_devices[runner.m_outputDeviceIdx].bufMtpLastHidden, std::as_bytes(std::span(snap.mtpLastHidden))));
    }
    for (std::size_t r = 0; (r < runner.m_mtp->layer.shards.size()) && (r < snap.mtpKCaches.size()); ++r) {
        LayerShard& sh                                         = runner.m_mtp->layer.shards[r];
        compute::Backend& b                                    = *runner.m_devices[sh.deviceIdx].backend;
        const std::expected<void, herald::types::APIError> ok3 = uploadKvPairIfNeeded(b, { sh.kCache, sh.vCache }, snap.mtpKCaches[r], snap.mtpVCaches[r], skipAppendOnly);
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(b.upload(runner.m_devices[sh.deviceIdx].bufMtpLastHidden, std::as_bytes(std::span(snap.mtpLastHidden))));
        if (!ok2) {
            return ok2;
        }
    }
    return { };
}

/// @brief Grows one `(kCache, vCache)` buffer pair on `devB` preserving existing contents (`REQ-019-03`).
auto StateOps::growKvBuffers(
    const Qwen4ExpModelRunner& runner,
    compute::Backend& devB,
    std::pair<compute::BufferId*, compute::BufferId*> bufs,
    std::size_t oldCap,
    std::pair<std::size_t, std::size_t> newCapRowBytes) noexcept -> std::expected<bool, herald::types::APIError>
{
    const bool isCpu                                   = (devB.info().kind == compute::BackendKind::CpuReference);
    const std::size_t layerKvBytes                     = mulSaturate(newCapRowBytes.first, newCapRowBytes.second);
    const std::size_t tempPeakBytes                    = mulSaturate(layerKvBytes, 2ULL);
    compute::MemoryTier tier                           = selectKvCacheTier(runner.m_options.kvStreaming, isCpu, devB.deviceTopology().freeMemBytes, tempPeakBytes);
    std::pair<compute::BufferId, compute::BufferId> kv = allocateKvPair(devB, layerKvBytes, tier);
    if ((kv.first == compute::invalidBufferId) && (tier == compute::MemoryTier::DeviceLocal) && runner.m_options.kvStreaming && !isCpu) {
        tier = compute::MemoryTier::PinnedHostZeroCopy;
        kv   = allocateKvPair(devB, layerKvBytes, tier);
    }
    if (kv.first == compute::invalidBufferId) {
        return std::unexpected(detail::runnerError("Failed to grow KV cache", "alloc_failed"));
    }
    const std::size_t oldBytes = oldCap * newCapRowBytes.second;
    if ((oldBytes > 0) && (!devB.copyBuffer(kv.first, *bufs.first, oldBytes, 0, 0) || !devB.copyBuffer(kv.second, *bufs.second, oldBytes, 0, 0))) {
        detail::releaseComputeBufferId(devB, kv.first);
        detail::releaseComputeBufferId(devB, kv.second);
        return std::unexpected(detail::runnerError("Failed to copy KV cache during growth", "copy_failed"));
    }
    detail::releaseComputeBufferId(devB, *bufs.first);
    detail::releaseComputeBufferId(devB, *bufs.second);
    bufs.first->value  = kv.first.value;
    bufs.second->value = kv.second.value;
    return tier == compute::MemoryTier::PinnedHostZeroCopy;
}

/// @brief Grows one full-attention layer's KV cache preserving existing contents (`REQ-019-03`).
auto StateOps::growLayerKv(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    std::size_t newCap,
    std::size_t kvRowBytes) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<bool, herald::types::APIError> inHost = growKvBuffers(
        runner,
        *runner.m_devices[layer.deviceIdx].backend,
        { &layer.kCache, &layer.vCache },
        layer.kvCapacity,
        { newCap, kvRowBytes });
    if (!inHost) {
        return std::unexpected(inHost.error());
    }
    layer.kvCapacity = newCap;
    layer.kvInHost   = *inHost;
    return { };
}

/// @brief Grows all TP shards of full-attention layers to cover `requiredTokens` (`REQ-019-03`).
auto StateOps::growTpKvCaches(
    Qwen4ExpModelRunner& runner,
    std::size_t requiredTokens,
    std::size_t kvRowBytes,
    std::size_t growStep) noexcept -> std::expected<void, herald::types::APIError>
{
    for (LayerWeights& layer : runner.m_layers) {
        if (layer.isRecurrent) {
            continue;
        }
        for (LayerShard& sh : layer.shards) {
            if ((sh.kCache == compute::invalidBufferId) || (sh.kvCapacity >= requiredTokens)) {
                continue;
            }
            const std::size_t newCap = computeNextKvCap(sh.kvCapacity, requiredTokens, growStep, runner.m_options.maxContextTokens);
            if (newCap <= sh.kvCapacity) {
                continue;
            }
            const std::expected<bool, herald::types::APIError> ok = growKvBuffers(
                runner,
                *runner.m_devices[sh.deviceIdx].backend,
                { &sh.kCache, &sh.vCache },
                sh.kvCapacity,
                { newCap, kvRowBytes });
            if (!ok) {
                return std::unexpected(ok.error());
            }
            sh.kvCapacity = newCap;
        }
    }
    return { };
}

/// @brief Resets all layers in tensor-parallel mode (`REQ-019-03`).
auto StateOps::resetTpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept -> void
{
    const std::size_t localConvDim = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * runner.m_config.ssmStateSize;
    const std::size_t convBytes    = localConvDim * (runner.m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmBytes     = runner.m_tpLocalSsmV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize * sizeof(float);
    const std::vector<std::byte> zeros(std::max({ convBytes, ssmBytes, qsaRingBytes }), std::byte { 0 });
    for (LayerWeights& layer : runner.m_layers) {
        for (LayerShard& sh : layer.shards) {
            compute::Backend& b = *runner.m_devices[sh.deviceIdx].backend;
            if (layer.isRecurrent) {
                zeroDeviceBuffer(b, sh.convState, zeros, convBytes);
                zeroDeviceBuffer(b, sh.ssmState, zeros, ssmBytes);
            } else if (layer.hasQsa && sh.hasQsa) {
                zeroDeviceBuffer(b, sh.idxKRawRing, zeros, qsaRingBytes);
            } else {
                // Non-recurrent shards without QSA carry no ring state to zero.
            }
        }
        if (layer.hasPle) {
            std::fill(layer.pleConvHistory.begin(), layer.pleConvHistory.end(), 0.0F);
            layer.pleRingHead     = 0;
            layer.pleRingOnDevice = (layer.pleConvRingDev != compute::invalidBufferId);
            if (layer.pleRingOnDevice) {
                const std::vector<std::byte> ringZeros(layer.pleConvHistory.size() * sizeof(float), std::byte { 0 });
                (void)runner.m_devices[runner.m_pleDeviceIdx].backend->upload(layer.pleConvRingDev, ringZeros);
            }
        }
    }
}

/// @brief Resets all layers in single/pipeline-parallel mode (`REQ-019-03`).
auto StateOps::resetPpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept -> void
{
    const std::size_t convDim   = (static_cast<std::size_t>(runner.m_config.ssmGroupCount) * 2 + runner.m_config.ssmTimeStepRank) * runner.m_config.ssmStateSize;
    const std::size_t convBytes = convDim * (runner.m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmBytes  = static_cast<std::size_t>(runner.m_config.ssmTimeStepRank) * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize * sizeof(float);
    const std::vector<std::byte> zeros(std::max({ convBytes, ssmBytes, qsaRingBytes }), std::byte { 0 });
    for (LayerWeights& layer : runner.m_layers) {
        compute::Backend& b = *runner.m_devices[layer.deviceIdx].backend;
        if (layer.isRecurrent) {
            zeroDeviceBuffer(b, layer.convState, zeros, convBytes);
            zeroDeviceBuffer(b, layer.ssmState, zeros, ssmBytes);
        } else if (layer.hasQsa) {
            zeroDeviceBuffer(b, layer.idxKRawRing, zeros, qsaRingBytes);
        } else {
            // Non-recurrent layers without QSA carry no ring state to zero.
        }
        if (layer.hasPle) {
            std::fill(layer.pleConvHistory.begin(), layer.pleConvHistory.end(), 0.0F);
            layer.pleRingHead     = 0;
            layer.pleRingOnDevice = (layer.pleConvRingDev != compute::invalidBufferId);
            if (layer.pleRingOnDevice) {
                const std::vector<std::byte> ringZeros(layer.pleConvHistory.size() * sizeof(float), std::byte { 0 });
                (void)b.upload(layer.pleConvRingDev, ringZeros);
            }
        }
    }
}

/// @brief Returns `true` when every DFlash2 target layer sits on the DFlash2 device (`REQ-021-02`).
auto StateOps::allDflashTargetsOnOutputDev(const Qwen4ExpModelRunner& runner) noexcept -> bool
{
    if (runner.m_dflash == nullptr) {
        return false;
    }
    return std::all_of(runner.m_dflash->config().targetLayers.begin(), runner.m_dflash->config().targetLayers.end(), [&](std::uint32_t tl) noexcept {
        return runner.m_tensorParallel
            ? (tl < runner.m_layers.size())
            : ((tl < runner.m_layers.size()) && (runner.m_layers[tl].deviceIdx == runner.m_dflashDeviceIdx));
    });
}

/// @brief Copies one tapped layer's mean rows directly into `dev.bufDflashConcat` on GPU (`REQ-021-02`).
auto StateOps::copyDflashTapOnDevice(
    DeviceSlot& dev,
    std::size_t batch,
    std::size_t nTarget,
    std::size_t hidden,
    std::size_t slotOff) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t rowBytes = hidden * sizeof(float);
    for (std::size_t t = 0U; t < batch; ++t) {
        const std::size_t dstOff                              = (t * nTarget * hidden + slotOff) * sizeof(float);
        const std::expected<void, herald::types::APIError> cp = detail::wrapCompute(dev.backend->copyBuffer(dev.bufDflashConcat, dev.bufDflashMeanTmp, rowBytes, dstOff, t * rowBytes));
        if (!cp) {
            return cp;
        }
    }
    return { };
}

/// @brief Restores one layer's recurrent/KV/PLE state from `ctx.snap` (`REQ-019-03`).
auto StateOps::restoreOneLayerState(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    RestoreSlotCtx& ctx,
    std::size_t& pleIdx) -> std::expected<void, herald::types::APIError>
{
    if (!runner.m_tensorParallel) {
        const std::array<compute::BufferId, 4> bufs { layer.convState, layer.ssmState, layer.kCache, layer.vCache };
        const std::expected<void, herald::types::APIError> ok = restoreOneSlot(runner, *runner.m_devices[layer.deviceIdx].backend, layer.isRecurrent, bufs, ctx);
        if (!ok) {
            return ok;
        }
    } else {
        for (LayerShard& sh : layer.shards) {
            const std::array<compute::BufferId, 4> bufs { sh.convState, sh.ssmState, sh.kCache, sh.vCache };
            const std::expected<void, herald::types::APIError> ok = restoreOneSlot(runner, *runner.m_devices[sh.deviceIdx].backend, layer.isRecurrent, bufs, ctx);
            if (!ok) {
                return ok;
            }
        }
    }
    if (layer.hasPle) {
        layer.pleConvHistory  = ctx.snap->pleConvHistories[pleIdx++];
        layer.pleRingOnDevice = false;
        layer.pleRingHead     = 0;
    }
    return { };
}

/// @brief Copies one tapped layer's mean rows directly into `dev.bufDflashConcat` on GPU (`REQ-021-02`).
auto StateOps::tapDflashOnDevice(
    Qwen4ExpModelRunner& runner,
    DeviceSlot& dev,
    compute::BufferId resHcBuf,
    std::size_t batch,
    std::size_t slotOff) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::size_t hidden                              = runner.m_config.hiddenDim;
    const std::size_t nTarget                             = runner.m_dflash->config().targetLayers.size();
    const std::expected<void, compute::ErrorCode> strided = dev.backend->hcStreamMeanStrided({ dev.bufDflashConcat, resHcBuf, runner.m_config.hcCount, hidden, nTarget * hidden, slotOff, batch });
    if (strided.has_value()) {
        runner.m_dflashOnDeviceCount = batch;
        return { };
    }
    if (strided.error() != compute::ErrorCode::NotSupported) {
        return detail::wrapCompute(strided);
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->hcStreamMean(dev.bufDflashMeanTmp, resHcBuf, runner.m_config.hcCount, hidden, batch));
    if (!ok2) {
        return ok2;
    }
    const std::expected<void, herald::types::APIError> cp = copyDflashTapOnDevice(dev, batch, nTarget, hidden, slotOff);
    if (!cp) {
        return cp;
    }
    runner.m_dflashOnDeviceCount = batch;
    return { };
}

/// @brief Checks whether `dev` can record DFlash2 taps directly into `bufDflashConcat` on-device (`REQ-021-02`).
auto StateOps::canTapDflashOnDevice(
    const Qwen4ExpModelRunner& runner,
    const DeviceSlot& dev,
    std::size_t batch) noexcept -> bool
{
    return (&dev == &runner.m_devices[runner.m_dflashDeviceIdx])
        && (batch > 0U)
        && (dev.bufDflashConcat != compute::invalidBufferId)
        && allDflashTargetsOnOutputDev(runner);
}
/// @endcond

void Qwen4ExpModelRunner::resetState() noexcept
{
    const std::size_t qsaRingBytes = m_qsaActive ? (16ULL * m_config.indexerKeyLength * sizeof(float)) : 0;
    if (m_tensorParallel) {
        StateOps::resetTpLayers(*this, qsaRingBytes);
    } else {
        StateOps::resetPpLayers(*this, qsaRingBytes);
    }
    m_tokHistory.clear();
    m_liveTokens.clear();
    if (m_dflash != nullptr) {
        m_dflash->reset();
        m_dflashOnDeviceCount = 0U;
    }
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureDflashTapBuffers(
    DeviceSlot& dev,
    std::size_t batch) noexcept
{
    if (!m_dflash || (batch == 0) || (batch <= dev.dflashBufBatchCap)) {
        return { };
    }
    const std::size_t hidden  = m_config.hiddenDim;
    const std::size_t nTarget = m_dflash->config().targetLayers.size();
    const bool isOutDev       = (&dev == &m_devices[m_dflashDeviceIdx]);
    detail::releaseComputeBuffer(*dev.backend, dev.bufDflashMeanTmp);
    if (isOutDev) {
        detail::releaseComputeBuffer(*dev.backend, dev.bufDflashConcat);
    }
    const std::expected<compute::BufferId, compute::ErrorCode> meanId = dev.backend->allocate(batch * hidden * sizeof(float));
    if (!meanId) {
        dev.dflashBufBatchCap = 0;
        return std::unexpected(detail::runnerError("Failed to allocate DFlash2 mean tap buffer", "alloc_failed"));
    }
    dev.bufDflashMeanTmp.value = meanId->value;
    if (isOutDev) {
        const std::expected<compute::BufferId, compute::ErrorCode> concatId = dev.backend->allocate(batch * nTarget * hidden * sizeof(float));
        if (!concatId) {
            detail::releaseComputeBuffer(*dev.backend, dev.bufDflashMeanTmp);
            dev.dflashBufBatchCap = 0;
            return std::unexpected(detail::runnerError("Failed to allocate DFlash2 concat tap buffer", "alloc_failed"));
        }
        dev.bufDflashConcat.value = concatId->value;
    }
    dev.dflashBufBatchCap = batch;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::tapDflashLayer(
    DeviceSlot& dev,
    std::size_t il,
    compute::BufferId resHcBuf,
    std::size_t batch)
{
    if (!m_dflash || (il >= m_dflashLayerSlot.size()) || (m_dflashLayerSlot[il] < 0)) {
        return { };
    }
    const std::expected<void, herald::types::APIError> ok3 = ensureDflashTapBuffers(dev, batch);
    if (!ok3) {
        return ok3;
    }
    const std::size_t hidden  = m_config.hiddenDim;
    const std::size_t nTarget = m_dflash->config().targetLayers.size();
    const std::size_t slotOff = static_cast<std::size_t>(m_dflashLayerSlot[il]) * hidden;
    if (StateOps::canTapDflashOnDevice(*this, dev, batch)) {
        return StateOps::tapDflashOnDevice(*this, dev, resHcBuf, batch, slotOff);
    }
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->hcStreamMean(dev.bufDflashMeanTmp, resHcBuf, m_config.hcCount, hidden, batch));
    if (!ok2) {
        return ok2;
    }
    m_dflashOnDeviceCount         = 0U;
    const std::size_t meanElems   = batch * hidden;
    const std::size_t concatElems = batch * nTarget * hidden;
    this->m_dflashMeanHost.resize(std::max(m_dflashMeanHost.size(), meanElems));
    m_dflashTapHost.resize(std::max(m_dflashTapHost.size(), concatElems));
    if (!dev.backend->download(dev.bufDflashMeanTmp, std::as_writable_bytes(std::span<float>(m_dflashMeanHost.data(), meanElems)))) {
        return std::unexpected(detail::runnerError("Failed to download DFlash2 mean tap", "download_failed"));
    }
    for (std::size_t t = 0; t < batch; ++t) {
        std::memcpy(m_dflashTapHost.data() + t * nTarget * hidden + slotOff, m_dflashMeanHost.data() + t * hidden, hidden * sizeof(float));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::flushDflashTap(
    std::size_t count,
    std::size_t startPos) noexcept
{
    if (!m_dflash || (count == 0)) {
        return { };
    }
    DeviceSlot& outDev = m_devices[m_dflashDeviceIdx];
    if (m_dflashOnDeviceCount >= count) {
        m_dflashOnDeviceCount = 0U;
        return m_dflash->injectTargetFeatures(outDev.bufDflashConcat, count, startPos);
    }
    const std::size_t elems = count * m_dflash->config().targetLayers.size() * m_config.hiddenDim;
    if (elems > m_dflashTapHost.size()) {
        return std::unexpected(detail::runnerError("DFlash2 tap buffer underflow", "dflash_tap_underflow"));
    }
    const std::expected<void, herald::types::APIError> ok = this->ensureDflashTapBuffers(outDev, count);
    if (!ok) {
        return ok;
    }
    if (!outDev.backend->upload(outDev.bufDflashConcat, std::as_bytes(std::span<const float>(m_dflashTapHost.data(), elems)))) {
        return std::unexpected(detail::runnerError("Failed to upload DFlash2 concat tap", "upload_failed"));
    }
    return m_dflash->injectTargetFeatures(outDev.bufDflashConcat, count, startPos);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::capturePrefixSnapshot(
    std::span<const std::uint32_t> prefixTokens,
    bool isSystemCheckpoint)
{
    if ((m_options.prefixCacheSlots == 0) || prefixTokens.empty()) {
        return { };
    }
    const std::pair<bool, std::size_t> hit = StateOps::findSnapshotOrParentIdx(*this, prefixTokens);
    if (hit.first) {
        m_prefixCache[hit.second].lastUsedTick       = ++m_prefixCacheTick;
        m_prefixCache[hit.second].isSystemCheckpoint = std::max(m_prefixCache[hit.second].isSystemCheckpoint, isSystemCheckpoint);
        return { };
    }
    PrefixSnapshot* parent            = (hit.second < m_prefixCache.size()) ? &m_prefixCache[hit.second] : nullptr;
    const std::size_t parentLen       = (parent != nullptr) ? parent->tokens.size() : 0;
    const StateOps::SnapshotDims dims = StateOps::computeDims(*this, prefixTokens.size(), parentLen, parent != nullptr);
    StateOps::CaptureStaging staging;
    staging.isSystemCheckpoint                              = isSystemCheckpoint;
    const std::expected<void, herald::types::APIError> trOk = StateOps::captureAllTrunkLayers(*this, dims, staging);
    if (!trOk) {
        StateOps::recycleCaptureScratch(*this, staging);
        return trOk;
    }
    const std::expected<void, herald::types::APIError> ok2 = StateOps::captureMtpState(*this, dims, staging);
    if (!ok2) {
        StateOps::recycleCaptureScratch(*this, staging);
        return ok2;
    }
    if (m_dflash != nullptr) {
        const std::expected<DFlash2Drafter::Snapshot, herald::types::APIError> dfSnap = m_dflash->captureSnapshot();
        if (!dfSnap) {
            StateOps::recycleCaptureScratch(*this, staging);
            return std::unexpected(dfSnap.error());
        }
        staging.dflashSnap.emplace(std::move(*dfSnap));
    }
    const bool parentIsSys   = (parent != nullptr) && parent->isSystemCheckpoint;
    const bool extendInPlace = StateOps::shouldExtendInPlace(parent != nullptr, parentLen, m_prefixCache.size(), m_options.prefixCacheSlots, parentIsSys);
    StateOps::commitSnapshot(*this, prefixTokens, parent, extendInPlace, staging);
    std::size_t totalBytes = 0;
    for (const PrefixSnapshot& s : m_prefixCache) {
        totalBytes += s.totalBytes;
    }
    m_prefixCacheEntriesAtomic.store(m_prefixCache.size(), std::memory_order_relaxed);
    m_prefixCacheBytesAtomic.store(totalBytes, std::memory_order_relaxed);
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::restorePrefixSnapshot(
    const PrefixSnapshot& snap,
    bool skipAppendOnlyCaches)
{
    const std::expected<void, herald::types::APIError> ok2 = ensureKvCapacity(snap.tokens.size());
    if (!ok2) {
        return ok2;
    }
    std::vector<float> ssmTmp;
    std::size_t pleIdx = 0;
    StateOps::RestoreSlotCtx ctx { .snap = &snap, .ssmTmp = &ssmTmp, .cursors = { 0, 0 }, .skipAppendOnly = skipAppendOnlyCaches };
    for (LayerWeights& layer : m_layers) {
        const std::expected<void, herald::types::APIError> ok = StateOps::restoreOneLayerState(*this, layer, ctx, pleIdx);
        if (!ok) {
            return ok;
        }
    }
    const std::expected<void, herald::types::APIError> q2 = StateOps::restoreQsaCaches(*this, snap, skipAppendOnlyCaches);
    if (!q2) {
        return q2;
    }
    const std::expected<void, herald::types::APIError> m = StateOps::restoreMtpState(*this, snap, skipAppendOnlyCaches);
    if (!m) {
        return m;
    }
    if ((m_dflash != nullptr) && snap.dflashSnap.has_value()) {
        const std::expected<void, herald::types::APIError> dfOk = m_dflash->restoreSnapshot(*snap.dflashSnap);
        if (!dfOk) {
            return dfOk;
        }
        m_dflashOnDeviceCount = 0U;
    }
    m_tokHistory = snap.tokHistory;
    m_liveTokens = snap.tokens;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureKvCapacity(std::size_t requiredTokens) noexcept
{
    if (requiredTokens == 0) {
        return { };
    }
    const std::size_t effKvHeads = m_tensorParallel ? m_tpLocalKVHeads : static_cast<std::size_t>(m_config.numKVHeads);
    const std::size_t kvRowBytes = compute::kvCacheRowBytes(m_options.kvCacheType, effKvHeads * m_config.headDim);
    if (kvRowBytes == 0) {
        return { };
    }
    const std::size_t growStep = std::max<std::size_t>(1, m_options.kvGrowStep);
    if (m_tensorParallel) {
        return StateOps::growTpKvCaches(*this, requiredTokens, kvRowBytes, growStep);
    }
    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        if (m_layers[i].isRecurrent || (m_layers[i].kCache == compute::invalidBufferId) || (m_layers[i].kvCapacity >= requiredTokens)) {
            continue;
        }
        const std::size_t newCap = computeNextKvCap(m_layers[i].kvCapacity, requiredTokens, growStep, m_options.maxContextTokens);
        if (newCap <= m_layers[i].kvCapacity) {
            continue;
        }
        const std::expected<void, herald::types::APIError> ok = StateOps::growLayerKv(*this, m_layers[i], newCap, kvRowBytes);
        if (!ok) {
            return ok;
        }
        m_layers[i].kvCapacity = newCap;
    }
    return { };
}

} // namespace herald::runner
