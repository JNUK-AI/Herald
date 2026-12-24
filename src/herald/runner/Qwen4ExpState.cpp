// REQ-019-03, REQ-008, REQ-019-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <string>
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
        std::size_t cap = curCap;
        while (cap < required && cap < maxCtx) {
            const std::size_t byStep = (cap <= maxSz - growStep) ? (cap + growStep) : maxCtx;
            const std::size_t byDouble = (cap > 0 && cap <= maxSz / 2) ? (cap * 2) : byStep;
            cap = std::max(byStep, byDouble);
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
        Compute::Backend& backend,
        Compute::BufferId buf,
        const std::vector<std::byte>& zeros,
        std::size_t byteCount) noexcept
    {
        if (buf != Compute::invalidBufferId && byteCount > 0) {
            (void)backend.upload(buf, std::span<const std::byte>(zeros.data(), byteCount));
        }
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
        const Compute::Backend& backend,
        std::pair<Compute::BufferId, Compute::BufferId> pair,
        std::pair<std::size_t, std::size_t> byteRange,
        std::vector<std::vector<std::byte>>& outK,
        std::vector<std::vector<std::byte>>& outV)
    {
        std::vector<std::byte> kRaw(byteRange.second);
        std::vector<std::byte> vRaw(byteRange.second);
        if (byteRange.second > 0) {
            if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(pair.first, kRaw, byteRange.first)); !ok) {
                return ok;
            }
            if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(pair.second, vRaw, byteRange.first)); !ok) {
                return ok;
            }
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
        if (a == 0 || b == 0) {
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
        Compute::Backend& backend,
        std::pair<Compute::BufferId, Compute::BufferId> pair,
        const std::vector<std::byte>& kData,
        const std::vector<std::byte>& vData,
        bool skip) noexcept
    {
        if (skip || kData.empty()) {
            return { };
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.upload(pair.first, kData)); !ok) {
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
    [[nodiscard]] std::pair<Compute::BufferId, Compute::BufferId> allocateKvPair(
        Compute::Backend& backend,
        std::size_t layerKvBytes,
        Compute::MemoryTier tier) noexcept
    {
        const std::expected<Compute::BufferId, Compute::ErrorCode> k = backend.allocateTiered(layerKvBytes, tier, false);
        if (!k) {
            return { Compute::invalidBufferId, Compute::invalidBufferId };
        }
        const std::expected<Compute::BufferId, Compute::ErrorCode> v = backend.allocateTiered(layerKvBytes, tier, false);
        if (!v) {
            detail::releaseComputeBufferId(backend, *k);
            return { Compute::invalidBufferId, Compute::invalidBufferId };
        }
        return { *k, *v };
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing state reset, snapshots, and KV growth (`REQ-019-03`).
struct StateOps {
    using DeviceSlot = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard = Qwen4ExpModelRunner::LayerShard;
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
        const std::size_t effSsmG = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(runner.m_config.ssmGroupCount);
        const std::size_t effSsmV = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(runner.m_config.ssmTimeStepRank);
        const std::size_t effKvHeads = runner.m_tensorParallel ? runner.m_tpLocalKVHeads : static_cast<std::size_t>(runner.m_config.numKVHeads);
        const std::size_t convDim = effSsmG * runner.m_config.ssmStateSize * 2 + effSsmV * runner.m_config.ssmStateSize;
        return SnapshotDims {
            .seqLen = seqLen,
            .parentLen = parentLen,
            .convBytes = convDim * (runner.m_config.ssmConvKernel - 1) * sizeof(float),
            .ssmElems = effSsmV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize,
            .kvRowBytes = Compute::kvCacheRowBytes(runner.m_options.kvCacheType, effKvHeads * runner.m_config.headDim),
            .useParent = useParent,
            .packF16 = runner.m_options.prefixCachePrecision != herald::types::PrefixCachePrecision::F32
        };
    }

    /// @brief Ensures `snapDev->bufSsmSnapF16` holds at least `ssmElems` FP16 values (`REQ-019-03`).
    static void ensureSnapF16Buffer(DeviceSlot& snapDev, std::size_t ssmElems) noexcept
    {
        if (snapDev.bufSsmSnapF16 != Compute::invalidBufferId && snapDev.ssmSnapF16Elems >= ssmElems) {
            return;
        }
        detail::releaseComputeBuffer(*snapDev.backend, snapDev.bufSsmSnapF16);
        const std::expected<Compute::BufferId, Compute::ErrorCode> id = snapDev.backend->allocate(ssmElems * sizeof(std::uint16_t));
        if (id) {
            snapDev.bufSsmSnapF16 = *id;
            snapDev.ssmSnapF16Elems = ssmElems;
        }
    }

    /// @brief Finds the index of the `DeviceSlot` matching `backend` (`REQ-019-03`).
    [[nodiscard]] static std::size_t findDeviceSlotIdx(const Qwen4ExpModelRunner& runner, const Compute::Backend& backend) noexcept
    {
        for (std::size_t i = 0; i < runner.m_devices.size(); ++i) {
            if (runner.m_devices[i].backend.get() == &backend) {
                return i;
            }
        }
        return runner.m_devices.size();
    }

    /// @brief Downloads and optionally FP16-packs one recurrent `ssmState` (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureSsmState(
        Qwen4ExpModelRunner& runner,
        const Compute::Backend& backend,
        Compute::BufferId ssmSt,
        const SnapshotDims& dims,
        CaptureStaging& out)
    {
        if (!dims.packF16) {
            std::vector<std::byte> raw(dims.ssmElems * sizeof(float));
            if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(ssmSt, raw)); !ok) {
                return ok;
            }
            out.ssmStates.push_back(std::move(raw));
            return { };
        }
        std::vector<std::byte> packed(dims.ssmElems * sizeof(std::uint16_t));
        const std::size_t slotIdx = findDeviceSlotIdx(runner, backend);
        DeviceSlot* snapDev = (slotIdx < runner.m_devices.size()) ? &runner.m_devices[slotIdx] : nullptr;
        if (snapDev && backend.info().kind != Compute::BackendKind::CpuReference) {
            ensureSnapF16Buffer(*snapDev, dims.ssmElems);
            if (snapDev->bufSsmSnapF16 != Compute::invalidBufferId
                && snapDev->backend->f32ToF16(snapDev->bufSsmSnapF16, ssmSt, dims.ssmElems)
                && snapDev->backend->download(snapDev->bufSsmSnapF16, packed)) {
                out.ssmStates.push_back(std::move(packed));
                return { };
            }
        }
        out.ssmTmp.resize(dims.ssmElems);
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(ssmSt, std::as_writable_bytes(std::span(out.ssmTmp)))); !ok) {
            return ok;
        }
        for (std::size_t i = 0; i < dims.ssmElems; ++i) {
            const std::uint16_t h = Gguf::float32ToFp16(out.ssmTmp[i]);
            std::memcpy(packed.data() + i * 2, &h, 2);
        }
        out.ssmStates.push_back(std::move(packed));
        return { };
    }

    /// @brief Captures one recurrent or full-attention layer/shard (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureOneSlot(
        Qwen4ExpModelRunner& runner,
        const Compute::Backend& backend,
        bool isRecurrent,
        const std::array<Compute::BufferId, 4>& bufs,
        const std::pair<const SnapshotDims*, CaptureStaging*>& state)
    {
        const SnapshotDims& dims = *state.first;
        CaptureStaging& out = *state.second;
        if (!isRecurrent) {
            const std::size_t oldKv = dims.useParent ? (dims.parentLen * dims.kvRowBytes) : 0;
            const std::size_t deltaKv = (dims.seqLen * dims.kvRowBytes) - oldKv;
            return downloadKvDelta(backend, { bufs[2], bufs[3] }, { oldKv, deltaKv }, out.kCaches, out.vCaches);
        }
        std::vector<std::byte> conv(dims.convBytes);
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(bufs[0], conv)); !ok) {
            return ok;
        }
        out.convStates.push_back(std::move(conv));
        return captureSsmState(runner, backend, bufs[1], dims, out);
    }

    /// @brief Captures QSA ring and pooled cache delta for one slot (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureQsaSlot(
        const Qwen4ExpModelRunner& runner,
        const Compute::Backend& backend,
        std::pair<Compute::BufferId, Compute::BufferId> bufs,
        const SnapshotDims& dims,
        CaptureStaging& out)
    {
        const std::size_t idxDim = runner.m_config.indexerKeyLength;
        const std::size_t cr = runner.m_config.indexerCompressRatio;
        const std::size_t ringBytes = 16ULL * idxDim * sizeof(float);
        const std::size_t oldPool = dims.useParent ? ((dims.parentLen / cr) * idxDim * sizeof(std::uint16_t)) : 0;
        const std::size_t deltaPool = ((dims.seqLen / cr) * idxDim * sizeof(std::uint16_t)) - oldPool;
        std::vector<std::byte> rBuf(ringBytes);
        std::vector<std::byte> pBuf(deltaPool);
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(bufs.first, rBuf)); !ok) {
            return ok;
        }
        if (deltaPool > 0) {
            if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.download(bufs.second, pBuf, oldPool)); !ok) {
                return ok;
            }
        }
        out.qsaRawRings.push_back(std::move(rBuf));
        out.qsaPoolCaches.push_back(std::move(pBuf));
        return { };
    }

    /// @brief Captures all trunk layers into `staging` (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureTrunkLayer(
        Qwen4ExpModelRunner& runner,
        LayerWeights& l,
        const SnapshotDims& dims,
        CaptureStaging& staging)
    {
        const std::pair<const SnapshotDims*, CaptureStaging*> st { &dims, &staging };
        if (runner.m_tensorParallel) {
            for (const LayerShard& sh : l.shards) {
                const std::array<Compute::BufferId, 4> bufs { sh.convState, sh.ssmState, sh.kCache, sh.vCache };
                if (const std::expected<void, herald::types::APIError> ok = captureOneSlot(runner, *runner.m_devices[sh.deviceIdx].backend, l.isRecurrent, bufs, st); !ok) {
                    return ok;
                }
            }
        } else {
            const std::array<Compute::BufferId, 4> bufs { l.convState, l.ssmState, l.kCache, l.vCache };
            if (const std::expected<void, herald::types::APIError> ok = captureOneSlot(runner, *runner.m_devices[l.deviceIdx].backend, l.isRecurrent, bufs, st); !ok) {
                return ok;
            }
        }
        if (l.hasPle) {
            if (l.pleRingOnDevice) {
                if (const std::expected<void, herald::types::APIError> ok = runner.syncPleRingToHost(runner.m_devices[l.deviceIdx], l); !ok) {
                    return ok;
                }
            }
            staging.pleHistories.push_back(l.pleConvHistory);
        }
        return captureLayerQsa(runner, l, dims, staging);
    }

    /// @brief Captures QSA rings/pools for `l` when active (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> captureLayerQsa(
        const Qwen4ExpModelRunner& runner,
        const LayerWeights& l,
        const SnapshotDims& dims,
        CaptureStaging& staging)
    {
        if (!l.hasQsa || runner.m_config.indexerCompressRatio == 0) {
            return { };
        }
        if (!runner.m_tensorParallel) {
            return captureQsaSlot(runner, *runner.m_devices[l.deviceIdx].backend, { l.idxKRawRing, l.idxKPoolCache }, dims, staging);
        }
        for (const LayerShard& sh : l.shards) {
            if (!sh.hasQsa) {
                continue;
            }
            if (const std::expected<void, herald::types::APIError> ok = captureQsaSlot(runner, *runner.m_devices[sh.deviceIdx].backend, { sh.idxKRawRing, sh.idxKPoolCache }, dims, staging); !ok) {
                return ok;
            }
        }
        return { };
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
        const std::size_t oldMtp = (dims.useParent && dims.parentLen > 1) ? ((dims.parentLen - 1) * dims.kvRowBytes) : 0;
        const std::size_t deltaMtp = ((dims.seqLen > 1) ? ((dims.seqLen - 1) * dims.kvRowBytes) : 0) - oldMtp;
        if (runner.m_tensorParallel) {
            for (const LayerShard& sh : runner.m_mtp->layer.shards) {
                if (const std::expected<void, herald::types::APIError> ok = downloadKvDelta(*runner.m_devices[sh.deviceIdx].backend, { sh.kCache, sh.vCache }, { oldMtp, deltaMtp }, staging.mtpKCaches, staging.mtpVCaches); !ok) {
                    return ok;
                }
            }
        } else {
            if (const std::expected<void, herald::types::APIError> ok = downloadKvDelta(*runner.m_devices[runner.m_mtp->layer.deviceIdx].backend, { runner.m_mtp->layer.kCache, runner.m_mtp->layer.vCache }, { oldMtp, deltaMtp }, staging.mtpKCaches, staging.mtpVCaches); !ok) {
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
            const std::size_t len = s.tokens.size();
            if (len == prefixTokens.size() && std::equal(s.tokens.begin(), s.tokens.end(), prefixTokens.begin())) {
                return { true, i };
            }
            if (len > parentLen && len < prefixTokens.size() && std::equal(s.tokens.begin(), s.tokens.end(), prefixTokens.begin())) {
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
        return parentLen >= 4096ULL || (cacheSize >= cacheSlots && parentLen >= 256ULL);
    }

    /// @brief Commits staged snapshot data in-place or as a new LRU entry (`REQ-019-03`).
    static void commitSnapshot(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> prefixTokens,
        PrefixSnapshot* parent,
        bool extendInPlace,
        CaptureStaging& staging)
    {
        if (extendInPlace && parent) {
            parent->tokens.assign(prefixTokens.begin(), prefixTokens.end());
            parent->lastUsedTick = ++runner.m_prefixCacheTick;
            parent->tokHistory = runner.m_tokHistory;
            parent->convStates = std::move(staging.convStates);
            parent->ssmStates = std::move(staging.ssmStates);
            parent->pleConvHistories = std::move(staging.pleHistories);
            parent->qsaRawRings = std::move(staging.qsaRawRings);
            parent->mtpLastHidden = std::move(staging.mtpLastHidden);
            appendDeltaLists(*parent, staging);
            parent->totalBytes = computeSnapBytes(*parent);
            return;
        }
        PrefixSnapshot snap;
        snap.tokens.assign(prefixTokens.begin(), prefixTokens.end());
        snap.lastUsedTick = ++runner.m_prefixCacheTick;
        snap.tokHistory = runner.m_tokHistory;
        snap.convStates = std::move(staging.convStates);
        snap.ssmStates = std::move(staging.ssmStates);
        snap.pleConvHistories = std::move(staging.pleHistories);
        snap.qsaRawRings = std::move(staging.qsaRawRings);
        snap.mtpLastHidden = std::move(staging.mtpLastHidden);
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
        for (std::size_t i = 0; i < parent.kCaches.size() && i < staging.kCaches.size(); ++i) {
            appendBytes(parent.kCaches[i], staging.kCaches[i]);
            appendBytes(parent.vCaches[i], staging.vCaches[i]);
        }
        for (std::size_t i = 0; i < parent.qsaPoolCaches.size() && i < staging.qsaPoolCaches.size(); ++i) {
            appendBytes(parent.qsaPoolCaches[i], staging.qsaPoolCaches[i]);
        }
        for (std::size_t i = 0; i < parent.mtpKCaches.size() && i < staging.mtpKCaches.size(); ++i) {
            appendBytes(parent.mtpKCaches[i], staging.mtpKCaches[i]);
            appendBytes(parent.mtpVCaches[i], staging.mtpVCaches[i]);
        }
    }

    /// @brief Populates `snap`'s KV/QSA/MTP vectors by merging with `parent` or moving deltas (`REQ-019-03`).
    static void populateSnapCaches(PrefixSnapshot& snap, const PrefixSnapshot* parent, CaptureStaging& staging)
    {
        if (!parent) {
            snap.kCaches = std::move(staging.kCaches);
            snap.vCaches = std::move(staging.vCaches);
            snap.qsaPoolCaches = std::move(staging.qsaPoolCaches);
            snap.mtpKCaches = std::move(staging.mtpKCaches);
            snap.mtpVCaches = std::move(staging.mtpVCaches);
            return;
        }
        for (std::size_t i = 0; i < parent->kCaches.size() && i < staging.kCaches.size(); ++i) {
            snap.kCaches.push_back(concatBytes(parent->kCaches[i], staging.kCaches[i]));
            snap.vCaches.push_back(concatBytes(parent->vCaches[i], staging.vCaches[i]));
        }
        for (std::size_t i = 0; i < parent->qsaPoolCaches.size() && i < staging.qsaPoolCaches.size(); ++i) {
            snap.qsaPoolCaches.push_back(concatBytes(parent->qsaPoolCaches[i], staging.qsaPoolCaches[i]));
        }
        for (std::size_t i = 0; i < parent->mtpKCaches.size() && i < staging.mtpKCaches.size(); ++i) {
            snap.mtpKCaches.push_back(concatBytes(parent->mtpKCaches[i], staging.mtpKCaches[i]));
            snap.mtpVCaches.push_back(concatBytes(parent->mtpVCaches[i], staging.mtpVCaches[i]));
        }
    }

    /// @brief Restores one recurrent `ssmState` from packed FP16 or raw FP32 bytes (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreSsmState(
        Qwen4ExpModelRunner& runner,
        Compute::Backend& backend,
        Compute::BufferId ssmSt,
        const std::vector<std::byte>& packed,
        std::vector<float>& ssmTmp)
    {
        const bool packF16 = (runner.m_options.prefixCachePrecision != herald::types::PrefixCachePrecision::F32);
        if (!packF16) {
            return detail::wrapCompute(backend.upload(ssmSt, packed));
        }
        const std::size_t effSsmV = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(runner.m_config.ssmTimeStepRank);
        const std::size_t ssmElems = effSsmV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize;
        const std::size_t slotIdx = findDeviceSlotIdx(runner, backend);
        DeviceSlot* snapDev = (slotIdx < runner.m_devices.size()) ? &runner.m_devices[slotIdx] : nullptr;
        if (snapDev && backend.info().kind != Compute::BackendKind::CpuReference) {
            ensureSnapF16Buffer(*snapDev, ssmElems);
            if (snapDev->bufSsmSnapF16 != Compute::invalidBufferId
                && snapDev->backend->upload(snapDev->bufSsmSnapF16, packed)
                && snapDev->backend->f16ToF32(ssmSt, snapDev->bufSsmSnapF16, ssmElems)) {
                return { };
            }
        }
        ssmTmp.resize(ssmElems);
        for (std::size_t i = 0; i < ssmElems; ++i) {
            std::uint16_t h = 0;
            std::memcpy(&h, packed.data() + i * 2, 2);
            ssmTmp[i] = Gguf::fp16ToFloat32(h);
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
        Compute::Backend& backend,
        bool isRecurrent,
        const std::array<Compute::BufferId, 4>& bufs,
        RestoreSlotCtx& ctx)
    {
        const PrefixSnapshot& snap = *ctx.snap;
        if (!isRecurrent) {
            const std::size_t idx = ctx.cursors[1]++;
            return uploadKvPairIfNeeded(backend, { bufs[2], bufs[3] }, snap.kCaches[idx], snap.vCaches[idx], ctx.skipAppendOnly);
        }
        const std::size_t idx = ctx.cursors[0]++;
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.upload(bufs[0], snap.convStates[idx])); !ok) {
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
        for (LayerWeights& l : runner.m_layers) {
            if (!l.hasQsa) {
                continue;
            }
            if (!runner.m_tensorParallel && qIdx < snap.qsaRawRings.size()) {
                if (const std::expected<void, herald::types::APIError> ok = restoreQsaOne(*runner.m_devices[l.deviceIdx].backend, { l.idxKRawRing, l.idxKPoolCache }, snap, qIdx++, skipAppendOnly); !ok) {
                    return ok;
                }
                continue;
            }
            for (LayerShard& sh : l.shards) {
                if (!sh.hasQsa || qIdx >= snap.qsaRawRings.size()) {
                    continue;
                }
                if (const std::expected<void, herald::types::APIError> ok = restoreQsaOne(*runner.m_devices[sh.deviceIdx].backend, { sh.idxKRawRing, sh.idxKPoolCache }, snap, qIdx++, skipAppendOnly); !ok) {
                    return ok;
                }
            }
        }
        return { };
    }

    /// @brief Restores one QSA ring/pool pair (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreQsaOne(
        Compute::Backend& backend,
        std::pair<Compute::BufferId, Compute::BufferId> bufs,
        const PrefixSnapshot& snap,
        std::size_t qIdx,
        bool skipAppendOnly) noexcept
    {
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.upload(bufs.first, snap.qsaRawRings[qIdx])); !ok) {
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
            Compute::Backend& b = *runner.m_devices[runner.m_mtp->layer.deviceIdx].backend;
            if (const std::expected<void, herald::types::APIError> ok = uploadKvPairIfNeeded(b, { runner.m_mtp->layer.kCache, runner.m_mtp->layer.vCache }, snap.mtpKCaches[0], snap.mtpVCaches[0], skipAppendOnly); !ok) {
                return ok;
            }
            return detail::wrapCompute(runner.m_devices[runner.m_outputDeviceIdx].backend->upload(runner.m_devices[runner.m_outputDeviceIdx].bufMtpLastHidden, std::as_bytes(std::span(snap.mtpLastHidden))));
        }
        for (std::size_t r = 0; r < runner.m_mtp->layer.shards.size() && r < snap.mtpKCaches.size(); ++r) {
            LayerShard& sh = runner.m_mtp->layer.shards[r];
            Compute::Backend& b = *runner.m_devices[sh.deviceIdx].backend;
            if (const std::expected<void, herald::types::APIError> ok = uploadKvPairIfNeeded(b, { sh.kCache, sh.vCache }, snap.mtpKCaches[r], snap.mtpVCaches[r], skipAppendOnly); !ok) {
                return ok;
            }
            if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(b.upload(runner.m_devices[sh.deviceIdx].bufMtpLastHidden, std::as_bytes(std::span(snap.mtpLastHidden)))); !ok) {
                return ok;
            }
        }
        return { };
    }

    /// @brief Grows one full-attention layer's KV cache preserving existing contents (`REQ-019-03`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> growLayerKv(
        Qwen4ExpModelRunner& runner,
        LayerWeights& l,
        std::size_t newCap,
        std::size_t kvRowBytes) noexcept
    {
        Compute::Backend& devB = *runner.m_devices[l.deviceIdx].backend;
        const bool isCpu = (devB.info().kind == Compute::BackendKind::CpuReference);
        const std::size_t layerKvBytes = mulSaturate(newCap, kvRowBytes);
        const std::size_t tempPeakBytes = mulSaturate(layerKvBytes, 2ULL);
        Compute::MemoryTier tier = selectKvCacheTier(runner.m_options.kvStreaming, isCpu, devB.deviceTopology().freeMemBytes, tempPeakBytes);
        std::pair<Compute::BufferId, Compute::BufferId> kv = allocateKvPair(devB, layerKvBytes, tier);
        if (kv.first == Compute::invalidBufferId && tier == Compute::MemoryTier::DeviceLocal && runner.m_options.kvStreaming && !isCpu) {
            tier = Compute::MemoryTier::PinnedHostZeroCopy;
            kv = allocateKvPair(devB, layerKvBytes, tier);
        }
        if (kv.first == Compute::invalidBufferId) {
            return std::unexpected(detail::runnerError("Failed to grow KV cache", "alloc_failed"));
        }
        const std::size_t oldBytes = l.kvCapacity * kvRowBytes;
        if (oldBytes > 0 && (!devB.copyBuffer(kv.first, l.kCache, oldBytes, 0, 0) || !devB.copyBuffer(kv.second, l.vCache, oldBytes, 0, 0))) {
            detail::releaseComputeBufferId(devB, kv.first);
            detail::releaseComputeBufferId(devB, kv.second);
            return std::unexpected(detail::runnerError("Failed to copy KV cache during growth", "copy_failed"));
        }
        detail::releaseComputeBufferId(devB, l.kCache);
        detail::releaseComputeBufferId(devB, l.vCache);
        l.kCache.value = kv.first.value;
        l.vCache.value = kv.second.value;
        l.kvCapacity = newCap;
        l.kvInHost = (tier == Compute::MemoryTier::PinnedHostZeroCopy);
        return { };
    }

    /// @brief Resets all layers in tensor-parallel mode (`REQ-019-03`).
    static void resetTpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept
    {
        const std::size_t localConvDim = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * runner.m_config.ssmStateSize;
        const std::size_t convBytes = localConvDim * (runner.m_config.ssmConvKernel - 1) * sizeof(float);
        const std::size_t ssmBytes = runner.m_tpLocalSsmV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize * sizeof(float);
        const std::vector<std::byte> zeros(std::max({ convBytes, ssmBytes, qsaRingBytes }), std::byte { 0 });
        for (LayerWeights& l : runner.m_layers) {
            for (LayerShard& sh : l.shards) {
                Compute::Backend& b = *runner.m_devices[sh.deviceIdx].backend;
                if (l.isRecurrent) {
                    zeroDeviceBuffer(b, sh.convState, zeros, convBytes);
                    zeroDeviceBuffer(b, sh.ssmState, zeros, ssmBytes);
                } else if (l.hasQsa && sh.hasQsa) {
                    zeroDeviceBuffer(b, sh.idxKRawRing, zeros, qsaRingBytes);
                }
            }
            if (l.hasPle) {
                std::fill(l.pleConvHistory.begin(), l.pleConvHistory.end(), 0.0F);
            }
        }
    }

    /// @brief Resets all layers in single/pipeline-parallel mode (`REQ-019-03`).
    static void resetPpLayers(Qwen4ExpModelRunner& runner, std::size_t qsaRingBytes) noexcept
    {
        const std::size_t convDim = (static_cast<std::size_t>(runner.m_config.ssmGroupCount) * 2 + runner.m_config.ssmTimeStepRank) * runner.m_config.ssmStateSize;
        const std::size_t convBytes = convDim * (runner.m_config.ssmConvKernel - 1) * sizeof(float);
        const std::size_t ssmBytes = static_cast<std::size_t>(runner.m_config.ssmTimeStepRank) * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize * sizeof(float);
        const std::vector<std::byte> zeros(std::max({ convBytes, ssmBytes, qsaRingBytes }), std::byte { 0 });
        for (LayerWeights& l : runner.m_layers) {
            Compute::Backend& b = *runner.m_devices[l.deviceIdx].backend;
            if (l.isRecurrent) {
                zeroDeviceBuffer(b, l.convState, zeros, convBytes);
                zeroDeviceBuffer(b, l.ssmState, zeros, ssmBytes);
            } else if (l.hasQsa) {
                zeroDeviceBuffer(b, l.idxKRawRing, zeros, qsaRingBytes);
            }
            if (l.hasPle) {
                std::fill(l.pleConvHistory.begin(), l.pleConvHistory.end(), 0.0F);
                l.pleRingHead = 0;
                l.pleRingOnDevice = (l.pleConvRingDev != Compute::invalidBufferId);
                if (l.pleRingOnDevice) {
                    const std::vector<std::byte> ringZeros(l.pleConvHistory.size() * sizeof(float), std::byte { 0 });
                    (void)b.upload(l.pleConvRingDev, ringZeros);
                }
            }
        }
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
    if (!m_tensorParallel && m_dflash) {
        m_dflash->reset();
    }
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureDflashTapBuffers(
    DeviceSlot& dev,
    std::size_t batch) noexcept
{
    if (!m_dflash || batch == 0 || batch <= dev.dflashBufBatchCap) {
        return { };
    }
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t nTarget = m_dflash->config().targetLayers.size();
    const bool isOutDev = (&dev == &m_devices[m_outputDeviceIdx]);
    detail::releaseComputeBuffer(*dev.backend, dev.bufDflashMeanTmp);
    if (isOutDev) {
        detail::releaseComputeBuffer(*dev.backend, dev.bufDflashConcat);
    }
    const std::expected<Compute::BufferId, Compute::ErrorCode> meanId = dev.backend->allocate(batch * hidden * sizeof(float));
    if (!meanId) {
        dev.dflashBufBatchCap = 0;
        return std::unexpected(detail::runnerError("Failed to allocate DFlash2 mean tap buffer", "alloc_failed"));
    }
    dev.bufDflashMeanTmp.value = meanId->value;
    if (isOutDev) {
        const std::expected<Compute::BufferId, Compute::ErrorCode> concatId = dev.backend->allocate(batch * nTarget * hidden * sizeof(float));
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
    Compute::BufferId resHcBuf,
    std::size_t batch)
{
    if (!m_dflash || il >= m_dflashLayerSlot.size() || m_dflashLayerSlot[il] < 0) {
        return { };
    }
    if (const std::expected<void, herald::types::APIError> ok = ensureDflashTapBuffers(dev, batch); !ok) {
        return ok;
    }
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t nTarget = m_dflash->config().targetLayers.size();
    if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcStreamMean(dev.bufDflashMeanTmp, resHcBuf, m_config.hcCount, hidden, batch)); !ok) {
        return ok;
    }
    const std::size_t meanElems = batch * hidden;
    const std::size_t concatElems = batch * nTarget * hidden;
    m_dflashMeanHost.resize(std::max(m_dflashMeanHost.size(), meanElems));
    m_dflashTapHost.resize(std::max(m_dflashTapHost.size(), concatElems));
    if (!dev.backend->download(dev.bufDflashMeanTmp, std::as_writable_bytes(std::span<float>(m_dflashMeanHost.data(), meanElems)))) {
        return std::unexpected(detail::runnerError("Failed to download DFlash2 mean tap", "download_failed"));
    }
    const std::size_t slotOff = static_cast<std::size_t>(m_dflashLayerSlot[il]) * hidden;
    for (std::size_t t = 0; t < batch; ++t) {
        std::memcpy(m_dflashTapHost.data() + t * nTarget * hidden + slotOff, m_dflashMeanHost.data() + t * hidden, hidden * sizeof(float));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::flushDflashTap(
    std::size_t count,
    std::size_t startPos) noexcept
{
    if (!m_dflash || count == 0) {
        return { };
    }
    const std::size_t elems = count * m_dflash->config().targetLayers.size() * m_config.hiddenDim;
    if (elems > m_dflashTapHost.size()) {
        return std::unexpected(detail::runnerError("DFlash2 tap buffer underflow", "dflash_tap_underflow"));
    }
    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
    if (const std::expected<void, herald::types::APIError> ok = ensureDflashTapBuffers(outDev, count); !ok) {
        return ok;
    }
    if (!outDev.backend->upload(outDev.bufDflashConcat, std::as_bytes(std::span<const float>(m_dflashTapHost.data(), elems)))) {
        return std::unexpected(detail::runnerError("Failed to upload DFlash2 concat tap", "upload_failed"));
    }
    return m_dflash->injectTargetFeatures(outDev.bufDflashConcat, count, startPos);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::capturePrefixSnapshot(std::span<const std::uint32_t> prefixTokens)
{
    if (m_options.prefixCacheSlots == 0 || prefixTokens.empty()) {
        return { };
    }
    const std::pair<bool, std::size_t> hit = StateOps::findSnapshotOrParentIdx(*this, prefixTokens);
    if (hit.first) {
        m_prefixCache[hit.second].lastUsedTick = ++m_prefixCacheTick;
        return { };
    }
    PrefixSnapshot* parent = (hit.second < m_prefixCache.size()) ? &m_prefixCache[hit.second] : nullptr;
    const std::size_t parentLen = parent ? parent->tokens.size() : 0;
    const StateOps::SnapshotDims dims = StateOps::computeDims(*this, prefixTokens.size(), parentLen, parent != nullptr);
    StateOps::CaptureStaging staging;
    for (LayerWeights& l : m_layers) {
        if (const std::expected<void, herald::types::APIError> ok = StateOps::captureTrunkLayer(*this, l, dims, staging); !ok) {
            return ok;
        }
    }
    if (const std::expected<void, herald::types::APIError> ok = StateOps::captureMtpState(*this, dims, staging); !ok) {
        return ok;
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
    if (const std::expected<void, herald::types::APIError> ok = ensureKvCapacity(snap.tokens.size()); !ok) {
        return ok;
    }
    std::vector<float> ssmTmp;
    std::size_t pleIdx = 0;
    StateOps::RestoreSlotCtx ctx { .snap = &snap, .ssmTmp = &ssmTmp, .cursors = { 0, 0 }, .skipAppendOnly = skipAppendOnlyCaches };
    for (LayerWeights& l : m_layers) {
        if (!m_tensorParallel) {
            const std::array<Compute::BufferId, 4> bufs { l.convState, l.ssmState, l.kCache, l.vCache };
            if (const std::expected<void, herald::types::APIError> ok = StateOps::restoreOneSlot(*this, *m_devices[l.deviceIdx].backend, l.isRecurrent, bufs, ctx); !ok) {
                return ok;
            }
        } else {
            for (LayerShard& sh : l.shards) {
                const std::array<Compute::BufferId, 4> bufs { sh.convState, sh.ssmState, sh.kCache, sh.vCache };
                if (const std::expected<void, herald::types::APIError> ok = StateOps::restoreOneSlot(*this, *m_devices[sh.deviceIdx].backend, l.isRecurrent, bufs, ctx); !ok) {
                    return ok;
                }
            }
        }
        if (l.hasPle) {
            l.pleConvHistory = snap.pleConvHistories[pleIdx++];
            l.pleRingOnDevice = false;
            l.pleRingHead = 0;
        }
    }
    if (const std::expected<void, herald::types::APIError> q = StateOps::restoreQsaCaches(*this, snap, skipAppendOnlyCaches); !q) {
        return q;
    }
    if (const std::expected<void, herald::types::APIError> m = StateOps::restoreMtpState(*this, snap, skipAppendOnlyCaches); !m) {
        return m;
    }
    m_tokHistory = snap.tokHistory;
    m_liveTokens = snap.tokens;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureKvCapacity(std::size_t requiredTokens) noexcept
{
    if (m_tensorParallel || requiredTokens == 0) {
        return { };
    }
    const std::size_t kvRowBytes = Compute::kvCacheRowBytes(m_options.kvCacheType, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    if (kvRowBytes == 0) {
        return { };
    }
    const std::size_t growStep = std::max<std::size_t>(1, m_options.kvGrowStep);
    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        if (m_layers[i].isRecurrent || m_layers[i].kCache == Compute::invalidBufferId || m_layers[i].kvCapacity >= requiredTokens) {
            continue;
        }
        const std::size_t newCap = computeNextKvCap(m_layers[i].kvCapacity, requiredTokens, growStep, m_options.maxContextTokens);
        if (newCap <= m_layers[i].kvCapacity) {
            continue;
        }
        if (const std::expected<void, herald::types::APIError> ok = StateOps::growLayerKv(*this, m_layers[i], newCap, kvRowBytes); !ok) {
            return ok;
        }
        m_layers[i].kvCapacity = newCap;
    }
    return { };
}

} // namespace herald::runner
