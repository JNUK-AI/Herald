// REQ-019-03, REQ-008, REQ-019-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace herald::runner {

namespace {

    /// @brief Appends `delta` bytes onto `target` when non-empty (`REQ-019-03`).
    /// @param[in,out] target Destination byte buffer.
    /// @param[in] delta Source byte slice to append.
    /// @throws std::bad_alloc if buffer growth fails.
    void appendBytes(std::vector<std::byte>& target, const std::vector<std::byte>& delta)
    {
        if (!delta.empty()) {
            target.insert(target.end(), delta.begin(), delta.end());
        }
    }

    /// @brief Concatenates `base` and `delta` into a new vector (`REQ-019-03`).
    /// @param[in] base Prefix byte slice.
    /// @param[in] delta Suffix byte slice.
    /// @return Combined byte vector.
    /// @throws std::bad_alloc if allocation fails.
    [[nodiscard]] std::vector<std::byte> concatBytes(
        const std::vector<std::byte>& base,
        const std::vector<std::byte>& delta)
    {
        std::vector<std::byte> out;
        out.reserve(base.size() + delta.size());
        out.insert(out.end(), base.begin(), base.end());
        out.insert(out.end(), delta.begin(), delta.end());
        return out;
    }

    /// @brief Sums byte sizes across a vector of byte vectors (`REQ-019-03`).
    /// @param[in] list Vector of byte arrays.
    /// @return Total byte count.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t sumByteVectors(const std::vector<std::vector<std::byte>>& list) noexcept
    {
        std::size_t total = 0;
        for (const std::vector<std::byte>& v : list) {
            total += v.size();
        }
        return total;
    }

    /// @brief Computes geometric KV growth target capped at `maxCtx` (`REQ-019-03`).
    /// @param[in] curCap Current token capacity.
    /// @param[in] required Required token count.
    /// @param[in] growStep Minimum growth step.
    /// @param[in] maxCtx Hard maximum context window.
    /// @return Next capacity in `[curCap, maxCtx]`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t computeNextKvCap(
        std::size_t curCap,
        std::size_t required,
        std::size_t growStep,
        std::size_t maxCtx) noexcept
    {
        const std::size_t maxSz = std::numeric_limits<std::size_t>::max();
        std::size_t cap         = curCap;
        while ((cap < required) && (cap < maxCtx)) {
            const std::size_t byStep   = (cap <= maxSz - growStep) ? (cap + growStep) : maxCtx;
            const std::size_t byDouble = ((cap > 0) && (cap <= maxSz / 2)) ? (cap * 2) : byStep;
            cap                        = std::max(byStep, byDouble);
        }
        return std::min<std::size_t>(cap, maxCtx);
    }

    /// @brief Uploads a zero buffer into recurrent or QSA raw ring slots (`REQ-019-03`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] buf Target buffer handle.
    /// @param[in] zeros Zero-filled staging span.
    /// @param[in] byteCount Number of bytes to upload.
    /// @throws None (noexcept).
    void zeroDeviceBuffer(
        compute::Backend& backend,
        compute::BufferId buf,
        const std::vector<std::byte>& zeros,
        std::size_t byteCount) noexcept
    {
        if (buf != compute::invalidBufferId && (byteCount > 0)) {
            (void)backend.upload(buf, std::span<const std::byte>(zeros.data(), byteCount));
        }
    }

    /// @brief Downloads a slice of `kC` and `vC` into `outK` and `outV` (`REQ-019-03`).
    /// @param[in] backend Compute backend.
    /// @param[in] pair Pair `(kCache, vCache)`.
    /// @param[in] byteRange Pair `(oldBytes, deltaBytes)`.
    /// @param[out] outK Downloaded K delta slot.
    /// @param[out] outV Downloaded V delta slot.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if allocation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> downloadKvDeltaInto(
        const compute::Backend& backend,
        std::pair<compute::BufferId, compute::BufferId> pair,
        std::pair<std::size_t, std::size_t> byteRange,
        std::vector<std::byte>& outK,
        std::vector<std::byte>& outV)
    {
        outK.resize(byteRange.second);
        outV.resize(byteRange.second);
        if (byteRange.second > 0) {
            const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(backend.download(pair.first, outK, byteRange.first));
            if (!ok3) {
                return ok3;
            }
            const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(backend.download(pair.second, outV, byteRange.first));
            if (!ok2) {
                return ok2;
            }
        }
        return { };
    }

    /// @brief Downloads a slice of `kC` and `vC` into `outK` and `outV` (`REQ-019-03`).
    /// @param[in] backend Compute backend.
    /// @param[in] pair Pair `(kCache, vCache)`.
    /// @param[in] byteRange Pair `(oldBytes, deltaBytes)`.
    /// @param[out] outK Downloaded K delta list.
    /// @param[out] outV Downloaded V delta list.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if allocation fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> downloadKvDelta(
        const compute::Backend& backend,
        std::pair<compute::BufferId, compute::BufferId> pair,
        std::pair<std::size_t, std::size_t> byteRange,
        std::vector<std::vector<std::byte>>& outK,
        std::vector<std::vector<std::byte>>& outV)
    {
        std::vector<std::byte> kRaw;
        std::vector<std::byte> vRaw;
        const std::expected<void, herald::types::APIError> ok = downloadKvDeltaInto(backend, pair, byteRange, kRaw, vRaw);
        if (!ok) {
            return ok;
        }
        outK.push_back(std::move(kRaw));
        outV.push_back(std::move(vRaw));
        return { };
    }

    /// @brief Computes overflow-safe byte product `a * b` saturating at `max()` (`REQ-019-03`).
    /// @param[in] a First factor.
    /// @param[in] b Second factor.
    /// @return Saturated product.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t mulSaturate(std::size_t a, std::size_t b) noexcept
    {
        if ((a == 0) || (b == 0)) {
            return 0;
        }
        const std::size_t maxSz = std::numeric_limits<std::size_t>::max();
        return (a <= maxSz / b) ? (a * b) : maxSz;
    }

    /// @brief Uploads a pair of K/V buffers if non-empty and not skipped (`REQ-019-03`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] pair Pair `(kCache, vCache)`.
    /// @param[in] kData Key cache bytes.
    /// @param[in] vData Value cache bytes.
    /// @param[in] skip When `true`, skips append-only upload.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> uploadKvPairIfNeeded(
        compute::Backend& backend,
        std::pair<compute::BufferId, compute::BufferId> pair,
        const std::vector<std::byte>& kData,
        const std::vector<std::byte>& vData,
        bool skip) noexcept
    {
        if (skip || kData.empty()) {
            return { };
        }
        const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.upload(pair.first, kData));
        if (!ok) {
            return ok;
        }
        return detail::wrapCompute(backend.upload(pair.second, vData));
    }

    /// @brief Allocates a `(K, V)` cache buffer pair in `tier` (`REQ-019-03`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] layerKvBytes Byte size per buffer.
    /// @param[in] tier Target memory tier.
    /// @return Pair of allocated handles or `invalidBufferId` on failure.
    /// @throws None (noexcept).
    [[nodiscard]] std::pair<compute::BufferId, compute::BufferId> allocateKvPair(
        compute::Backend& backend,
        std::size_t layerKvBytes,
        compute::MemoryTier tier) noexcept
    {
        const std::expected<compute::BufferId, compute::ErrorCode> k = backend.allocateTiered(layerKvBytes, tier, false);
        if (!k) {
            return { compute::invalidBufferId, compute::invalidBufferId };
        }
        const std::expected<compute::BufferId, compute::ErrorCode> v = backend.allocateTiered(layerKvBytes, tier, false);
        if (!v) {
            detail::releaseComputeBufferId(backend, *k);
            return { compute::invalidBufferId, compute::invalidBufferId };
        }
        return { *k, *v };
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing state reset, snapshots, and KV growth (`REQ-019-03`).
struct StateOps {
    using DeviceSlot     = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights   = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard     = Qwen4ExpModelRunner::LayerShard;
    using PrefixSnapshot = Qwen4ExpModelRunner::PrefixSnapshot;

    /// @brief Staged snapshot vectors committed atomically after all D2H transfers succeed (`REQ-019-03`).
    struct CaptureStaging {
        std::vector<std::vector<std::byte>> convStates;
        std::vector<std::vector<std::byte>> ssmStates;
        std::vector<std::vector<float>> pleHistories;
        std::vector<std::vector<std::byte>> kCaches;
        std::vector<std::vector<std::byte>> vCaches;
        std::vector<std::vector<std::byte>> qsaRawRings;
        std::vector<std::vector<std::byte>> qsaPoolCaches;
        std::vector<std::vector<std::byte>> mtpKCaches;
        std::vector<std::vector<std::byte>> mtpVCaches;
        std::vector<float> mtpLastHidden;
        std::optional<DFlash2Drafter::Snapshot> dflashSnap;
        std::vector<float> ssmTmp;
    };

    /// @brief Dimensions controlling snapshot capture/restore (`REQ-019-03`).
    struct SnapshotDims {
        std::size_t seqLen { 0 };
        std::size_t parentLen { 0 };
        std::size_t convBytes { 0 };
        std::size_t ssmElems { 0 };
        std::size_t kvRowBytes { 0 };
        bool useParent { false };
        bool packF16 { true };
    };

    /// @brief Computes `SnapshotDims` for the current runner configuration (`REQ-019-03`).
    [[nodiscard]] static SnapshotDims computeDims(const Qwen4ExpModelRunner& runner, std::size_t seqLen, std::size_t parentLen, bool useParent) noexcept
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
    static void ensureSnapF16Buffer(DeviceSlot& snapDev, std::size_t ssmElems) noexcept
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
    [[nodiscard]] static std::size_t findDeviceSlotIdx(const Qwen4ExpModelRunner& runner, const compute::Backend& backend) noexcept
    {
        for (std::size_t i = 0; i < runner.m_devices.size(); ++i) {
            if (runner.m_devices[i].backend.get() == &backend) {
                return i;
            }
        }
        return runner.m_devices.size();
    }

    /// @brief Pre-assigned snapshot slot offsets for one trunk layer (`REQ-019-03`).
    struct LayerCaptureSlots {
        std::size_t recIdx { 0 };
        std::size_t attnIdx { 0 };
        std::size_t pleIdx { 0 };
        std::size_t qsaIdx { 0 };
    };

    /// @brief Per-thread capture context indexing pre-sized `CaptureStaging` slots (`REQ-019-03`).
    struct CaptureWorkCtx {
        const SnapshotDims* dims { nullptr };
        CaptureStaging* staging { nullptr };
        std::vector<float>* ssmTmp { nullptr };
        LayerCaptureSlots cur { };
    };

    /// @brief Pre-computes per-layer staging slot indices and reuses scratch pools (`REQ-019-03`).
    static void prepareCaptureStaging(
        Qwen4ExpModelRunner& runner,
        CaptureStaging& staging,
        std::vector<LayerCaptureSlots>& slots)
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
    static void recycleCaptureScratch(Qwen4ExpModelRunner& runner, CaptureStaging& staging) noexcept
    {
        if (!staging.convStates.empty()) {
            runner.m_stagingConvScratch = std::move(staging.convStates);
        }
        if (!staging.ssmStates.empty()) {
            runner.m_stagingSsmScratch = std::move(staging.ssmStates);
        }
    }

    /// @brief Downloads and optionally FP16-packs one recurrent `ssmState` (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureSsmState(
        Qwen4ExpModelRunner& runner,
        const compute::Backend& backend,
        compute::BufferId ssmSt,
        CaptureWorkCtx& work)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureOneSlot(
        Qwen4ExpModelRunner& runner,
        const compute::Backend& backend,
        bool isRecurrent,
        const std::array<compute::BufferId, 4>& bufs,
        CaptureWorkCtx& work)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureQsaSlot(
        const Qwen4ExpModelRunner& runner,
        const compute::Backend& backend,
        std::pair<compute::BufferId, compute::BufferId> bufs,
        CaptureWorkCtx& work)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureTrunkLayer(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        CaptureWorkCtx& work)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureLayerQsa(
        const Qwen4ExpModelRunner& runner,
        const LayerWeights& layer,
        CaptureWorkCtx& work)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureDeviceLayers(
        Qwen4ExpModelRunner& runner,
        const std::vector<LayerCaptureSlots>& slots,
        CaptureWorkCtx& work,
        std::size_t devFilter)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureAllTrunkLayers(
        Qwen4ExpModelRunner& runner,
        const SnapshotDims& dims,
        CaptureStaging& staging)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureMtpState(
        Qwen4ExpModelRunner& runner,
        const SnapshotDims& dims,
        CaptureStaging& staging)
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
    [[nodiscard]] static std::size_t computeSnapBytes(const PrefixSnapshot& s) noexcept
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
    [[nodiscard]] static std::pair<bool, std::size_t> findSnapshotOrParentIdx(
        const Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> prefixTokens) noexcept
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

    /// @brief Returns `true` when `parent` should be extended in-place rather than copied (`REQ-019-03`).
    [[nodiscard]] static bool shouldExtendInPlace(
        bool hasParent,
        std::size_t parentLen,
        std::size_t cacheSize,
        std::size_t cacheSlots) noexcept
    {
        if (!hasParent) {
            return false;
        }
        return (parentLen >= 4096ULL) || ((cacheSize >= cacheSlots) && (parentLen >= 256ULL));
    }

    /// @brief Commits staged snapshot data in-place or as a new LRU entry (`REQ-019-03`).
    static void commitSnapshot(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> prefixTokens,
        PrefixSnapshot* parent,
        bool extendInPlace,
        CaptureStaging& staging)
    {
        if (extendInPlace && (parent != nullptr)) {
            parent->tokens.assign(prefixTokens.begin(), prefixTokens.end());
            parent->lastUsedTick = ++runner.m_prefixCacheTick;
            parent->tokHistory   = runner.m_tokHistory;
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
        snap.lastUsedTick     = ++runner.m_prefixCacheTick;
        snap.tokHistory       = runner.m_tokHistory;
        snap.convStates       = std::move(staging.convStates);
        snap.ssmStates        = std::move(staging.ssmStates);
        snap.pleConvHistories = std::move(staging.pleHistories);
        snap.qsaRawRings      = std::move(staging.qsaRawRings);
        snap.mtpLastHidden    = std::move(staging.mtpLastHidden);
        snap.dflashSnap       = std::move(staging.dflashSnap);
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
    static void appendDeltaLists(PrefixSnapshot& parent, const CaptureStaging& staging)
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
    static void populateSnapCaches(PrefixSnapshot& snap, const PrefixSnapshot* parent, CaptureStaging& staging)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreSsmState(
        Qwen4ExpModelRunner& runner,
        compute::Backend& backend,
        compute::BufferId ssmSt,
        const std::vector<std::byte>& packed,
        std::vector<float>& ssmTmp)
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

    /// @brief Context bundle for `restoreOneSlot` (`REQ-019-03`).
    struct RestoreSlotCtx {
        const PrefixSnapshot* snap { nullptr }; ///< Source snapshot being restored.
        std::vector<float>* ssmTmp { nullptr }; ///< Reusable host FP32 staging vector.
        std::array<std::size_t, 2> cursors { 0, 0 }; ///< `[recIdx, attnIdx]` cursors.
        bool skipAppendOnly { false }; ///< Skip append-only KV upload when prefix-live.
    };

    /// @brief Restores one layer/shard during `restorePrefixSnapshot` (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreOneSlot(
        Qwen4ExpModelRunner& runner,
        compute::Backend& backend,
        bool isRecurrent,
        const std::array<compute::BufferId, 4>& bufs,
        RestoreSlotCtx& ctx)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreQsaCaches(
        Qwen4ExpModelRunner& runner,
        const PrefixSnapshot& snap,
        bool skipAppendOnly) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreQsaOne(
        compute::Backend& backend,
        std::pair<compute::BufferId, compute::BufferId> bufs,
        const PrefixSnapshot& snap,
        std::size_t qIdx,
        bool skipAppendOnly) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreMtpState(
        Qwen4ExpModelRunner& runner,
        const PrefixSnapshot& snap,
        bool skipAppendOnly) noexcept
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
    [[nodiscard]] static std::expected<bool, herald::types::APIError> growKvBuffers(
        const Qwen4ExpModelRunner& runner,
        compute::Backend& devB,
        std::pair<compute::BufferId*, compute::BufferId*> bufs,
        std::size_t oldCap,
        std::pair<std::size_t, std::size_t> newCapRowBytes) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> growLayerKv(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        std::size_t newCap,
        std::size_t kvRowBytes) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> growTpKvCaches(
        Qwen4ExpModelRunner& runner,
        std::size_t requiredTokens,
        std::size_t kvRowBytes,
        std::size_t growStep) noexcept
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
    static void resetTpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept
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
    static void resetPpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept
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
    [[nodiscard]] static bool allDflashTargetsOnOutputDev(const Qwen4ExpModelRunner& runner) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> copyDflashTapOnDevice(
        DeviceSlot& dev,
        std::size_t batch,
        std::size_t nTarget,
        std::size_t hidden,
        std::size_t slotOff) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreOneLayerState(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        RestoreSlotCtx& ctx,
        std::size_t& pleIdx)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> tapDflashOnDevice(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        compute::BufferId resHcBuf,
        std::size_t batch,
        std::size_t slotOff) noexcept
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
    [[nodiscard]] static bool canTapDflashOnDevice(
        const Qwen4ExpModelRunner& runner,
        const DeviceSlot& dev,
        std::size_t batch) noexcept
    {
        return (&dev == &runner.m_devices[runner.m_dflashDeviceIdx])
            && (batch > 0U)
            && (dev.bufDflashConcat != compute::invalidBufferId)
            && allDflashTargetsOnOutputDev(runner);
    }
};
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

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::capturePrefixSnapshot(std::span<const std::uint32_t> prefixTokens)
{
    if ((m_options.prefixCacheSlots == 0) || prefixTokens.empty()) {
        return { };
    }
    const std::pair<bool, std::size_t> hit = StateOps::findSnapshotOrParentIdx(*this, prefixTokens);
    if (hit.first) {
        m_prefixCache[hit.second].lastUsedTick = ++m_prefixCacheTick;
        return { };
    }
    PrefixSnapshot* parent            = (hit.second < m_prefixCache.size()) ? &m_prefixCache[hit.second] : nullptr;
    const std::size_t parentLen       = (parent != nullptr) ? parent->tokens.size() : 0;
    const StateOps::SnapshotDims dims = StateOps::computeDims(*this, prefixTokens.size(), parentLen, parent != nullptr);
    StateOps::CaptureStaging staging;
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
    const bool extendInPlace = StateOps::shouldExtendInPlace(parent != nullptr, parentLen, m_prefixCache.size(), m_options.prefixCacheSlots);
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
