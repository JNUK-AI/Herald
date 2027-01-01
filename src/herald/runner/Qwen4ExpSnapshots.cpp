// REQ-019-03, REQ-008, REQ-019-01, REQ-021-02, REQ-019-43.
#include "StateOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Computes `SnapshotDims` for the current runner configuration (`REQ-019-03`).
auto StateOps::computeDims(const Qwen4ExpModelRunner& runner, std::size_t seqLen, std::size_t parentLen, bool useParent) noexcept -> SnapshotDims
{
    const std::size_t effSsmG    = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(runner.m_config.ssmGroupCount);
    const std::size_t effSsmV    = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(runner.m_config.ssmTimeStepRank);
    const std::size_t effKvHeads = runner.m_tensorParallel ? runner.m_tpLocalKVHeads : static_cast<std::size_t>(runner.m_config.numKVHeads);
    const std::size_t convDim    = effSsmG * runner.m_config.ssmStateSize * 2 + effSsmV * runner.m_config.ssmStateSize;
    return SnapshotDims {
        .seqLen     = seqLen,
        .parentLen  = parentLen,
        .convBytes  = convDim * (runner.m_config.ssmConvKernel - 1) * sizeof(float),
        .ssmElems   = effSsmV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize,
        .kvRowBytes = compute::kvCacheRowBytes(runner.m_options.kvCacheType, effKvHeads * runner.m_config.headDim),
        .useParent  = useParent,
        .packF16    = runner.m_options.prefixCachePrecision != herald::types::PrefixCachePrecision::F32
    };
}

/// @brief Ensures `snapDev->bufSsmSnapF16` holds at least `ssmElems` FP16 values (`REQ-019-03`).
auto StateOps::ensureSnapF16Buffer(DeviceSlot& snapDev, std::size_t ssmElems) noexcept -> void
{
    if (snapDev.bufSsmSnapF16 != compute::invalidBufferId && (snapDev.ssmSnapF16Elems >= ssmElems)) {
        return;
    }
    detail::releaseComputeBuffer(*snapDev.backend, snapDev.bufSsmSnapF16);
    const std::expected<compute::BufferId, compute::ErrorCode> id = snapDev.backend->allocate(ssmElems * sizeof(std::uint16_t));
    if (id) {
        snapDev.bufSsmSnapF16   = *id;
        snapDev.ssmSnapF16Elems = ssmElems;
    }
}

/// @brief Finds the index of the `DeviceSlot` matching `backend` (`REQ-019-03`).
auto StateOps::findDeviceSlotIdx(const Qwen4ExpModelRunner& runner, const compute::Backend& backend) noexcept -> std::size_t
{
    for (std::size_t i = 0; i < runner.m_devices.size(); ++i) {
        if (runner.m_devices[i].backend.get() == &backend) {
            return i;
        }
    }
    return runner.m_devices.size();
}

/// @brief Pre-computes per-layer staging slot indices and reuses scratch pools (`REQ-019-03`).
auto StateOps::prepareCaptureStaging(
    Qwen4ExpModelRunner& runner,
    CaptureStaging& staging,
    std::vector<LayerCaptureSlots>& slots) -> void
{
    slots.resize(runner.m_layers.size());
    std::size_t nRec  = 0;
    std::size_t nAttn = 0;
    std::size_t nPle  = 0;
    std::size_t nQsa  = 0;
    for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
        const LayerWeights& layer = runner.m_layers[il];
        slots[il]                 = LayerCaptureSlots { .recIdx = nRec, .attnIdx = nAttn, .pleIdx = nPle, .qsaIdx = nQsa };
        const std::size_t mult    = runner.m_tensorParallel ? layer.shards.size() : 1U;
        if (layer.isRecurrent) {
            nRec += mult;
        } else {
            nAttn += mult;
        }
        if (layer.hasPle) {
            ++nPle;
        }
        if (layer.hasQsa && (runner.m_config.indexerCompressRatio != 0U)) {
            if (!runner.m_tensorParallel) {
                ++nQsa;
            } else {
                for (const LayerShard& sh : layer.shards) {
                    if (sh.hasQsa) {
                        ++nQsa;
                    }
                }
            }
        }
    }
    if (runner.m_stagingConvScratch.size() == nRec) {
        staging.convStates = std::move(runner.m_stagingConvScratch);
    } else {
        staging.convStates.resize(nRec);
    }
    if (runner.m_stagingSsmScratch.size() == nRec) {
        staging.ssmStates = std::move(runner.m_stagingSsmScratch);
    } else {
        staging.ssmStates.resize(nRec);
    }
    staging.kCaches.resize(nAttn);
    staging.vCaches.resize(nAttn);
    staging.pleHistories.resize(nPle);
    staging.qsaRawRings.resize(nQsa);
    staging.qsaPoolCaches.resize(nQsa);
}

/// @brief Returns reusable recurrent snapshot vectors back to `runner` (`REQ-019-03`).
auto StateOps::recycleCaptureScratch(Qwen4ExpModelRunner& runner, CaptureStaging& staging) noexcept -> void
{
    if (!staging.convStates.empty()) {
        runner.m_stagingConvScratch = std::move(staging.convStates);
    }
    if (!staging.ssmStates.empty()) {
        runner.m_stagingSsmScratch = std::move(staging.ssmStates);
    }
}

/// @brief Downloads and optionally FP16-packs one recurrent `ssmState` (`REQ-019-03`).
auto StateOps::captureSsmState(
    Qwen4ExpModelRunner& runner,
    const compute::Backend& backend,
    compute::BufferId ssmSt,
    CaptureWorkCtx& work) -> std::expected<void, herald::types::APIError>
{
    const SnapshotDims& dims       = *work.dims;
    std::vector<std::byte>& target = work.staging->ssmStates[work.cur.recIdx];
    if (!dims.packF16) {
        target.resize(dims.ssmElems * sizeof(float));
        return detail::wrapCompute(backend.download(ssmSt, target));
    }
    target.resize(dims.ssmElems * sizeof(std::uint16_t));
    const std::size_t slotIdx = findDeviceSlotIdx(runner, backend);
    DeviceSlot* snapDev       = (slotIdx < runner.m_devices.size()) ? &runner.m_devices[slotIdx] : nullptr;
    if ((snapDev != nullptr) && (backend.info().kind != compute::BackendKind::CpuReference)) {
        ensureSnapF16Buffer(*snapDev, dims.ssmElems);
        if ((snapDev->bufSsmSnapF16 != compute::invalidBufferId)
            && snapDev->backend->f32ToF16(snapDev->bufSsmSnapF16, ssmSt, dims.ssmElems).has_value()
            && snapDev->backend->download(snapDev->bufSsmSnapF16, target).has_value()) {
            return { };
        }
    }
    work.ssmTmp->resize(dims.ssmElems);
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(backend.download(ssmSt, std::as_writable_bytes(std::span(*work.ssmTmp))));
    if (!ok2) {
        return ok2;
    }
    for (std::size_t i = 0; i < dims.ssmElems; ++i) {
        const std::uint16_t h = gguf::float32ToFp16((*work.ssmTmp)[i]);
        std::memcpy(target.data() + i * 2, &h, 2);
    }
    return { };
}

/// @brief Captures one recurrent or full-attention layer/shard (`REQ-019-03`).
auto StateOps::captureOneSlot(
    Qwen4ExpModelRunner& runner,
    const compute::Backend& backend,
    bool isRecurrent,
    const std::array<compute::BufferId, 4>& bufs,
    CaptureWorkCtx& work) -> std::expected<void, herald::types::APIError>
{
    const SnapshotDims& dims = *work.dims;
    if (!isRecurrent) {
        const std::size_t idx     = work.cur.attnIdx++;
        const std::size_t oldKv   = dims.useParent ? (dims.parentLen * dims.kvRowBytes) : 0;
        const std::size_t deltaKv = (dims.seqLen * dims.kvRowBytes) - oldKv;
        return downloadKvDeltaInto(backend, { bufs[2], bufs[3] }, { oldKv, deltaKv }, work.staging->kCaches[idx], work.staging->vCaches[idx]);
    }
    std::vector<std::byte>& conv = work.staging->convStates[work.cur.recIdx];
    conv.resize(dims.convBytes);
    const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(bufs[0], conv));
    if (!ok) {
        return ok;
    }
    const std::expected<void, herald::types::APIError> ssmOk = captureSsmState(runner, backend, bufs[1], work);
    ++work.cur.recIdx;
    return ssmOk;
}

/// @brief Captures QSA ring and pooled cache delta for one slot (`REQ-019-03`).
auto StateOps::captureQsaSlot(
    const Qwen4ExpModelRunner& runner,
    const compute::Backend& backend,
    std::pair<compute::BufferId, compute::BufferId> bufs,
    CaptureWorkCtx& work) -> std::expected<void, herald::types::APIError>
{
    const SnapshotDims& dims     = *work.dims;
    const std::size_t idx        = work.cur.qsaIdx++;
    const std::size_t idxDim     = runner.m_config.indexerKeyLength;
    const std::size_t cr         = runner.m_config.indexerCompressRatio;
    const std::size_t ringBytes  = 16ULL * idxDim * sizeof(float);
    const std::size_t oldPool    = dims.useParent ? ((dims.parentLen / cr) * idxDim * sizeof(std::uint16_t)) : 0;
    const std::size_t deltaPool  = ((dims.seqLen / cr) * idxDim * sizeof(std::uint16_t)) - oldPool;
    std::vector<std::byte>& rBuf = work.staging->qsaRawRings[idx];
    std::vector<std::byte>& pBuf = work.staging->qsaPoolCaches[idx];
    rBuf.resize(ringBytes);
    pBuf.resize(deltaPool);
    const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(backend.download(bufs.first, rBuf));
    if (!ok2) {
        return ok2;
    }
    if (deltaPool > 0) {
        const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(bufs.second, pBuf, oldPool));
        if (!ok) {
            return ok;
        }
    }
    return { };
}

/// @brief Captures one trunk layer into pre-sized `work.staging` slots (`REQ-019-03`).
auto StateOps::captureTrunkLayer(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    CaptureWorkCtx& work) -> std::expected<void, herald::types::APIError>
{
    if (runner.m_tensorParallel) {
        for (const LayerShard& sh : layer.shards) {
            const std::array<compute::BufferId, 4> bufs { sh.convState, sh.ssmState, sh.kCache, sh.vCache };
            const std::expected<void, herald::types::APIError> ok = captureOneSlot(runner, *runner.m_devices[sh.deviceIdx].backend, layer.isRecurrent, bufs, work);
            if (!ok) {
                return ok;
            }
        }
    } else {
        const std::array<compute::BufferId, 4> bufs { layer.convState, layer.ssmState, layer.kCache, layer.vCache };
        const std::expected<void, herald::types::APIError> ok = captureOneSlot(runner, *runner.m_devices[layer.deviceIdx].backend, layer.isRecurrent, bufs, work);
        if (!ok) {
            return ok;
        }
    }
    if (layer.hasPle) {
        if (layer.pleRingOnDevice) {
            const std::expected<void, herald::types::APIError> ok = runner.syncPleRingToHost(runner.m_devices[layer.deviceIdx], layer);
            if (!ok) {
                return ok;
            }
        }
        work.staging->pleHistories[work.cur.pleIdx++] = layer.pleConvHistory;
    }
    return captureLayerQsa(runner, layer, work);
}

/// @brief Captures QSA rings/pools for `layer` when active (`REQ-019-03`).
auto StateOps::captureLayerQsa(
    const Qwen4ExpModelRunner& runner,
    const LayerWeights& layer,
    CaptureWorkCtx& work) -> std::expected<void, herald::types::APIError>
{
    if (!layer.hasQsa || (runner.m_config.indexerCompressRatio == 0)) {
        return { };
    }
    if (!runner.m_tensorParallel) {
        return captureQsaSlot(runner, *runner.m_devices[layer.deviceIdx].backend, { layer.idxKRawRing, layer.idxKPoolCache }, work);
    }
    for (const LayerShard& sh : layer.shards) {
        if (!sh.hasQsa) {
            continue;
        }
        const std::expected<void, herald::types::APIError> ok = captureQsaSlot(runner, *runner.m_devices[sh.deviceIdx].backend, { sh.idxKRawRing, sh.idxKPoolCache }, work);
        if (!ok) {
            return ok;
        }
    }
    return { };
}

/// @brief Captures all trunk layers belonging to `devFilter` (or all layers when `std::nullopt`) (`REQ-019-03`).
auto StateOps::captureDeviceLayers(
    Qwen4ExpModelRunner& runner,
    const std::vector<LayerCaptureSlots>& slots,
    CaptureWorkCtx& work,
    std::size_t devFilter) -> std::expected<void, herald::types::APIError>
{
    for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
        if ((devFilter != runner.m_devices.size()) && (runner.m_layers[il].deviceIdx != devFilter)) {
            continue;
        }
        work.cur                                              = slots[il];
        const std::expected<void, herald::types::APIError> ok = captureTrunkLayer(runner, runner.m_layers[il], work);
        if (!ok) {
            return ok;
        }
    }
    return { };
}

/// @brief Captures trunk layers sequentially or across 2 PP devices concurrently (`REQ-019-03`).
auto StateOps::captureAllTrunkLayers(
    Qwen4ExpModelRunner& runner,
    const SnapshotDims& dims,
    CaptureStaging& staging) -> std::expected<void, herald::types::APIError>
{
    std::vector<LayerCaptureSlots> slots;
    prepareCaptureStaging(runner, staging, slots);
    const bool parallel2Gpu = !runner.m_tensorParallel && (runner.m_devices.size() == 2U)
        && (runner.m_perDeviceLayerCounts[0] > 0U) && (runner.m_perDeviceLayerCounts[1] > 0U);
    if (!parallel2Gpu) {
        CaptureWorkCtx work { .dims = &dims, .staging = &staging, .ssmTmp = &staging.ssmTmp };
        return captureDeviceLayers(runner, slots, work, runner.m_devices.size());
    }
    std::expected<void, herald::types::APIError> res1;
    std::vector<float> ssmTmp1;
    std::thread dev1Thread([&runner, &dims, &staging, &slots, &ssmTmp1, &res1]() {
        CaptureWorkCtx w1 { .dims = &dims, .staging = &staging, .ssmTmp = &ssmTmp1 };
        res1 = captureDeviceLayers(runner, slots, w1, 1U);
    });
    CaptureWorkCtx w0 { .dims = &dims, .staging = &staging, .ssmTmp = &staging.ssmTmp };
    const std::expected<void, herald::types::APIError> res0 = captureDeviceLayers(runner, slots, w0, 0U);
    dev1Thread.join();
    return res0 ? res1 : res0;
}

/// @brief Captures MTP KV cache deltas and last trunk hidden state (`REQ-019-03`).
auto StateOps::captureMtpState(
    Qwen4ExpModelRunner& runner,
    const SnapshotDims& dims,
    CaptureStaging& staging) -> std::expected<void, herald::types::APIError>
{
    if (!runner.m_mtpActive || !runner.m_mtp) {
        return { };
    }
    const std::size_t oldMtp   = (dims.useParent && (dims.parentLen > 1)) ? ((dims.parentLen - 1) * dims.kvRowBytes) : 0;
    const std::size_t deltaMtp = ((dims.seqLen > 1) ? ((dims.seqLen - 1) * dims.kvRowBytes) : 0) - oldMtp;
    if (runner.m_tensorParallel) {
        for (const LayerShard& sh : runner.m_mtp->layer.shards) {
            const std::expected<void, herald::types::APIError> ok = downloadKvDelta(*runner.m_devices[sh.deviceIdx].backend, { sh.kCache, sh.vCache }, { oldMtp, deltaMtp }, staging.mtpKCaches, staging.mtpVCaches);
            if (!ok) {
                return ok;
            }
        }
    } else {
        const std::expected<void, herald::types::APIError> ok = downloadKvDelta(*runner.m_devices[runner.m_mtp->layer.deviceIdx].backend, { runner.m_mtp->layer.kCache, runner.m_mtp->layer.vCache }, { oldMtp, deltaMtp }, staging.mtpKCaches, staging.mtpVCaches);
        if (!ok) {
            return ok;
        }
    }
    const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
    staging.mtpLastHidden.resize(hcDim);
    DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
    return detail::wrapCompute(outDev.backend->download(outDev.bufMtpLastHidden, std::as_writable_bytes(std::span(staging.mtpLastHidden))));
}

/// @brief Computes total resident host bytes for `s` (`REQ-019-03`).
auto StateOps::computeSnapBytes(const PrefixSnapshot& s) noexcept -> std::size_t
{
    std::size_t bytes = s.tokens.size() * sizeof(std::uint32_t)
        + s.tokHistory.size() * sizeof(std::uint32_t)
        + s.mtpLastHidden.size() * sizeof(float)
        + sumByteVectors(s.convStates) + sumByteVectors(s.ssmStates)
        + sumByteVectors(s.kCaches) + sumByteVectors(s.vCaches)
        + sumByteVectors(s.qsaRawRings) + sumByteVectors(s.qsaPoolCaches)
        + sumByteVectors(s.mtpKCaches) + sumByteVectors(s.mtpVCaches);
    for (const std::vector<float>& v : s.pleConvHistories) {
        bytes += v.size() * sizeof(float);
    }
    if (s.dflashSnap.has_value()) {
        bytes += sumByteVectors(s.dflashSnap->kCaches) + sumByteVectors(s.dflashSnap->vCaches);
    }
    return bytes;
}

/// @brief Looks up an exact matching snapshot or the longest strict-prefix parent index (`REQ-019-03`).
auto StateOps::findSnapshotOrParentIdx(
    const Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> prefixTokens) noexcept -> std::pair<bool, std::size_t>
{
    std::size_t parentIdx = runner.m_prefixCache.size();
    std::size_t parentLen = 0;
    for (std::size_t i = 0; i < runner.m_prefixCache.size(); ++i) {
        const PrefixSnapshot& s = runner.m_prefixCache[i];
        const std::size_t len   = s.tokens.size();
        if ((len == prefixTokens.size()) && std::equal(s.tokens.begin(), s.tokens.end(), prefixTokens.begin())) {
            return { true, i };
        }
        if ((len > parentLen) && (len < prefixTokens.size()) && std::equal(s.tokens.begin(), s.tokens.end(), prefixTokens.begin())) {
            parentIdx = i;
            parentLen = len;
        }
    }
    return { false, parentIdx };
}

/// @brief Returns `true` when `parent` should be extended in-place rather than copied (`REQ-019-03`, `REQ-019-43`).
/// @satisfies REQ-019-43
auto StateOps::shouldExtendInPlace(
    bool hasParent,
    std::size_t parentLen,
    std::size_t cacheSize,
    std::size_t cacheSlots,
    bool parentIsSystem) noexcept -> bool
{
    if (!hasParent) {
        return false;
    }
    // REQ-019-43: preserve a shared system+tools checkpoint while free cache slots remain.
    if (parentIsSystem && (cacheSize < cacheSlots)) {
        return false;
    }
    return (parentLen >= 4096ULL) || ((cacheSize >= cacheSlots) && (parentLen >= 256ULL));
}

/// @brief Commits staged snapshot data in-place or as a new LRU entry (`REQ-019-03`, `REQ-019-43`).
auto StateOps::commitSnapshot(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> prefixTokens,
    PrefixSnapshot* parent,
    bool extendInPlace,
    CaptureStaging& staging) -> void
{
    if (extendInPlace && (parent != nullptr)) {
        parent->tokens.assign(prefixTokens.begin(), prefixTokens.end());
        parent->lastUsedTick       = ++runner.m_prefixCacheTick;
        parent->tokHistory         = runner.m_tokHistory;
        parent->isSystemCheckpoint = parent->isSystemCheckpoint && staging.isSystemCheckpoint;
        parent->convStates.swap(staging.convStates);
        parent->ssmStates.swap(staging.ssmStates);
        runner.m_stagingConvScratch = std::move(staging.convStates);
        runner.m_stagingSsmScratch  = std::move(staging.ssmStates);
        parent->pleConvHistories    = std::move(staging.pleHistories);
        parent->qsaRawRings         = std::move(staging.qsaRawRings);
        parent->mtpLastHidden       = std::move(staging.mtpLastHidden);
        parent->dflashSnap          = std::move(staging.dflashSnap);
        appendDeltaLists(*parent, staging);
        parent->totalBytes = computeSnapBytes(*parent);
        return;
    }
    PrefixSnapshot snap;
    snap.tokens.assign(prefixTokens.begin(), prefixTokens.end());
    snap.lastUsedTick       = ++runner.m_prefixCacheTick;
    snap.tokHistory         = runner.m_tokHistory;
    snap.isSystemCheckpoint = staging.isSystemCheckpoint;
    snap.convStates         = std::move(staging.convStates);
    snap.ssmStates          = std::move(staging.ssmStates);
    snap.pleConvHistories   = std::move(staging.pleHistories);
    snap.qsaRawRings        = std::move(staging.qsaRawRings);
    snap.mtpLastHidden      = std::move(staging.mtpLastHidden);
    snap.dflashSnap         = std::move(staging.dflashSnap);
    populateSnapCaches(snap, parent, staging);
    snap.totalBytes = computeSnapBytes(snap);
    if (runner.m_prefixCache.size() >= runner.m_options.prefixCacheSlots) {
        const std::vector<PrefixSnapshot>::iterator lru = std::min_element(runner.m_prefixCache.begin(), runner.m_prefixCache.end(), [](const PrefixSnapshot& a, const PrefixSnapshot& b) { return a.lastUsedTick < b.lastUsedTick; });
        if (lru != runner.m_prefixCache.end()) {
            runner.m_prefixCache.erase(lru);
        }
    }
    runner.m_prefixCache.push_back(std::move(snap));
}

/// @brief Appends delta KV/QSA/MTP vectors into `parent` (`REQ-019-03`).
auto StateOps::appendDeltaLists(PrefixSnapshot& parent, const CaptureStaging& staging) -> void
{
    for (std::size_t i = 0; (i < parent.kCaches.size()) && (i < staging.kCaches.size()); ++i) {
        appendBytes(parent.kCaches[i], staging.kCaches[i]);
        appendBytes(parent.vCaches[i], staging.vCaches[i]);
    }
    for (std::size_t i = 0; (i < parent.qsaPoolCaches.size()) && (i < staging.qsaPoolCaches.size()); ++i) {
        appendBytes(parent.qsaPoolCaches[i], staging.qsaPoolCaches[i]);
    }
    for (std::size_t i = 0; (i < parent.mtpKCaches.size()) && (i < staging.mtpKCaches.size()); ++i) {
        appendBytes(parent.mtpKCaches[i], staging.mtpKCaches[i]);
        appendBytes(parent.mtpVCaches[i], staging.mtpVCaches[i]);
    }
}

/// @brief Populates `snap`'s KV/QSA/MTP vectors by merging with `parent` or moving deltas (`REQ-019-03`).
auto StateOps::populateSnapCaches(PrefixSnapshot& snap, const PrefixSnapshot* parent, CaptureStaging& staging) -> void
{
    if (!(parent != nullptr)) {
        snap.kCaches       = std::move(staging.kCaches);
        snap.vCaches       = std::move(staging.vCaches);
        snap.qsaPoolCaches = std::move(staging.qsaPoolCaches);
        snap.mtpKCaches    = std::move(staging.mtpKCaches);
        snap.mtpVCaches    = std::move(staging.mtpVCaches);
        return;
    }
    for (std::size_t i = 0; (i < parent->kCaches.size()) && (i < staging.kCaches.size()); ++i) {
        snap.kCaches.push_back(concatBytes(parent->kCaches[i], staging.kCaches[i]));
        snap.vCaches.push_back(concatBytes(parent->vCaches[i], staging.vCaches[i]));
    }
    for (std::size_t i = 0; (i < parent->qsaPoolCaches.size()) && (i < staging.qsaPoolCaches.size()); ++i) {
        snap.qsaPoolCaches.push_back(concatBytes(parent->qsaPoolCaches[i], staging.qsaPoolCaches[i]));
    }
    for (std::size_t i = 0; (i < parent->mtpKCaches.size()) && (i < staging.mtpKCaches.size()); ++i) {
        snap.mtpKCaches.push_back(concatBytes(parent->mtpKCaches[i], staging.mtpKCaches[i]));
        snap.mtpVCaches.push_back(concatBytes(parent->mtpVCaches[i], staging.mtpVCaches[i]));
    }
}

/// @brief Restores one recurrent `ssmState` from packed FP16 or raw FP32 bytes (`REQ-019-03`).
auto StateOps::restoreSsmState(
    Qwen4ExpModelRunner& runner,
    compute::Backend& backend,
    compute::BufferId ssmSt,
    const std::vector<std::byte>& packed,
    std::vector<float>& ssmTmp) -> std::expected<void, herald::types::APIError>
{
    const bool packF16 = (runner.m_options.prefixCachePrecision != herald::types::PrefixCachePrecision::F32);
    if (!packF16) {
        return detail::wrapCompute(backend.upload(ssmSt, packed));
    }
    const std::size_t effSsmV  = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(runner.m_config.ssmTimeStepRank);
    const std::size_t ssmElems = effSsmV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize;
    const std::size_t slotIdx  = findDeviceSlotIdx(runner, backend);
    DeviceSlot* snapDev        = (slotIdx < runner.m_devices.size()) ? &runner.m_devices[slotIdx] : nullptr;
    if ((snapDev != nullptr) && (backend.info().kind != compute::BackendKind::CpuReference)) {
        ensureSnapF16Buffer(*snapDev, ssmElems);
        if ((snapDev->bufSsmSnapF16 != compute::invalidBufferId)
            && snapDev->backend->upload(snapDev->bufSsmSnapF16, packed).has_value()
            && snapDev->backend->f16ToF32(ssmSt, snapDev->bufSsmSnapF16, ssmElems).has_value()) {
            return { };
        }
    }
    ssmTmp.resize(ssmElems);
    for (std::size_t i = 0; i < ssmElems; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, packed.data() + i * 2, 2);
        ssmTmp[i] = gguf::fp16ToFloat32(h);
    }
    return detail::wrapCompute(backend.upload(ssmSt, std::as_bytes(std::span(ssmTmp))));
}
/// @endcond

} // namespace herald::runner
