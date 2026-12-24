// REQ-020-02, REQ-021-02, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace herald::runner {

namespace {

    using PosBatch = std::pair<std::size_t, std::size_t>;
    using ConvSsmBytes = std::pair<std::size_t, std::size_t>;
    using HeadCounts = std::pair<std::size_t, std::size_t>;

    /// @brief Allocates one buffer if currently invalid (`REQ-020-02`).
    /// @param[in,out] backend Compute backend.
    /// @param[in,out] target Buffer handle to populate.
    /// @param[in] byteSize Requested allocation size in bytes.
    /// @param[in] errMsg Error message on failure.
    /// @return Empty expected on success, or HTTP 500 `APIError`.
    /// @throws std::bad_alloc if error string copying fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureBufferAllocated(
        Compute::Backend& backend,
        Compute::BufferId& target,
        std::size_t byteSize,
        const char* errMsg)
    {
        if (target != Compute::invalidBufferId) {
            return { };
        }
        const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(byteSize);
        if (!id) {
            return std::unexpected(detail::runnerError(errMsg, "alloc_failed"));
        }
        target.value = id->value;
        return { };
    }

    /// @brief Allocates a snapshot array of `(conv, ssm)` buffers (`REQ-020-02`).
    /// @tparam N Array extent.
    /// @param[in,out] backend Compute backend.
    /// @param[out] convSnaps Output conv snapshot handles.
    /// @param[out] ssmSnaps Output SSM snapshot handles.
    /// @param[in] bytes Pair `(convBytes, ssmBytes)`.
    /// @param[in] errMsg Error message on failure.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error string copying fails.
    template <std::size_t N>
    [[nodiscard]] std::expected<void, herald::types::APIError> allocSnapPairArray(
        Compute::Backend& backend,
        std::array<Compute::BufferId, N>& convSnaps,
        std::array<Compute::BufferId, N>& ssmSnaps,
        ConvSsmBytes bytes,
        const char* errMsg)
    {
        for (std::size_t s = 0; s < N; ++s) {
            const std::expected<Compute::BufferId, Compute::ErrorCode> cs = backend.allocate(bytes.first);
            const std::expected<Compute::BufferId, Compute::ErrorCode> ss = backend.allocate(bytes.second);
            if (!cs || !ss) {
                if (cs) {
                    detail::releaseComputeBufferId(backend, *cs);
                }
                if (ss) {
                    detail::releaseComputeBufferId(backend, *ss);
                }
                return std::unexpected(detail::runnerError(errMsg, "alloc_failed"));
            }
            convSnaps[s].value = cs->value;
            ssmSnaps[s].value = ss->value;
        }
        return { };
    }

    /// @brief Copies one `(conv, ssm)` snapshot back to live state (`REQ-020-02`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] bufs Four handles `{convState, convSnap, ssmState, ssmSnap}`.
    /// @param[in] bytes Pair `(convBytes, ssmBytes)`.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> copySnapPair(
        Compute::Backend& backend,
        const std::array<Compute::BufferId, 4>& bufs,
        ConvSsmBytes bytes) noexcept
    {
        if (const std::expected<void, herald::types::APIError> c = detail::wrapCompute(backend.copyBuffer(bufs[0], bufs[1], bytes.first)); !c) {
            return c;
        }
        return detail::wrapCompute(backend.copyBuffer(bufs[2], bufs[3], bytes.second));
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing speculative verification and MTP (`REQ-020-02`, `REQ-021-02`).
struct SpecOps {
    using DeviceSlot = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard = Qwen4ExpModelRunner::LayerShard;
    using DeviceWeight = Qwen4ExpModelRunner::DeviceWeight;
    using MtpBlock = Qwen4ExpModelRunner::MtpBlock;
    using MtpArgsAndEmb = std::pair<const Qwen4ExpModelRunner::MtpForwardArgs*, const std::vector<float>*>;

    /// @brief Computes `(convBytes, ssmBytes)` for active TP or PP geometry (`REQ-020-02`).
    [[nodiscard]] static ConvSsmBytes computeRecurrentBytes(const Qwen4ExpModelRunner& runner) noexcept
    {
        const std::size_t effG = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(runner.m_config.ssmGroupCount);
        const std::size_t effV = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(runner.m_config.ssmTimeStepRank);
        const std::size_t convDim = (effG * 2 + effV) * runner.m_config.ssmStateSize;
        const std::size_t convBytes = convDim * static_cast<std::size_t>(runner.m_config.ssmConvKernel - 1) * sizeof(float);
        const std::size_t ssmBytes = effV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize * sizeof(float);
        return { convBytes, ssmBytes };
    }

    /// @brief Embeds `tokens` into `runner.m_hBatchResHc` tiled across `hcCount` streams (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedBatchTokens(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens)
    {
        const std::size_t batch = tokens.size();
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
        runner.m_hBatchResHc.resize(batch * hcDim);
        for (std::size_t t = 0; t < batch; ++t) {
            if (tokens[t] >= runner.m_config.vocabSize) {
                return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
            }
            float* dst = runner.m_hBatchResHc.data() + t * hcDim;
            const std::byte* embRow = runner.m_tokEmbd.data + static_cast<std::size_t>(tokens[t]) * runner.m_tokEmbd.rowBytes;
            if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, dst)) {
                return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
            }
            for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
                std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
            }
        }
        return { };
    }

    /// @brief Transfers `bufBatchResHc` between PP devices (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferBatchResidual(
        Qwen4ExpModelRunner& runner,
        std::size_t srcDev,
        std::size_t dstDev) noexcept
    {
        if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc)))); !d) {
            return d;
        }
        return detail::wrapCompute(runner.m_devices[dstDev].backend->upload(runner.m_devices[dstDev].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    }

    /// @brief Runs batched speculative recurrent step capturing snapshots (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyRecurrentPp(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t valDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t convDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim;
        const std::span<const Compute::BufferId> convSnaps(l.convStateSnaps.data(), batch - 1);
        const std::span<const Compute::BufferId> ssmSnaps(l.ssmStateSnaps.data(), batch - 1);
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchQkvGate, l.attnQkvGate, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, convDim + valDim, 0, convDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, convDim + valDim, convDim, valDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchBetaAlpha, l.ssmBetaAlpha, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, c.ssmTimeStepRank * 2, 0, c.ssmTimeStepRank, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, c.ssmTimeStepRank * 2, c.ssmTimeStepRank, c.ssmTimeStepRank, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->causalConv1dSiluBatchSnap(dev.bufBatchConvOut, l.convState, dev.bufBatchQkv, l.ssmConv1d.id, convSnaps, convDim, c.ssmConvKernel, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->deltaNetPrepareBatch(dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, l.ssmDtBias.id, l.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->gatedDeltaNetBatchSnap(dev.bufBatchGdnOut, l.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, c.ssmTimeStepRank, c.ssmStateSize, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, l.ssmNorm.id, batch * c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps)); !ok) {
            return ok;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, l.ssmOut, dev.bufBatchGdnOut, batch);
    }

    /// @brief Runs batched speculative attention core (QSA sparse or dense) (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttnCore(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& l,
        const LayerShard* sh,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t qHeads = sh ? runner.m_tpLocalQHeads : static_cast<std::size_t>(c.numQHeads);
        const std::size_t kvHeads = sh ? runner.m_tpLocalKVHeads : static_cast<std::size_t>(c.numKVHeads);
        const Compute::BufferId kC = sh ? sh->kCache : l.kCache;
        const Compute::BufferId vC = sh ? sh->vCache : l.vCache;
        const bool hasQsa = sh ? sh->hasQsa : l.hasQsa;
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        if (!hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, kC, vC, qHeads, kvHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType));
        }
        const DeviceWeight& idxKProj = sh ? sh->indexKProj : l.indexKProj;
        const DeviceWeight& idxQProj = sh ? sh->indexQProj : l.indexQProj;
        const DeviceWeight& idxKNorm = sh ? sh->indexKNorm : l.indexKNorm;
        const DeviceWeight& idxQNorm = sh ? sh->indexQNorm : l.indexQNorm;
        const Compute::BufferId ring = sh ? sh->idxKRawRing : l.idxKRawRing;
        const Compute::BufferId pool = sh ? sh->idxKPoolCache : l.idxKPoolCache;
        const std::size_t cr = c.indexerCompressRatio;
        const std::size_t maxSel = (c.indexerTopK / cr) * cr + (cr - 1);
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchIdxKRaw, idxKProj, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys(pool, ring, dev.bufBatchIdxKRaw, idxKNorm.id, posBatch.first, posBatch.second, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps)); !ok) {
            return ok;
        }
        if (posBatch.first + posBatch.second <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, kC, vC, qHeads, kvHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType));
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchIdxQ, idxQProj, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, idxQNorm.id, c.indexerHeadCount, c.indexerKeyLength, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, pool, posBatch.first, posBatch.second, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK)); !ok) {
            return ok;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, kC, vC, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, qHeads, kvHeads, c.headDim, posBatch.second, attnScale, runner.m_options.kvCacheType));
    }

    /// @brief Runs batched speculative full-attention sublayer for PP or TP (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttention(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& l,
        const LayerShard* sh,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t qHeads = sh ? runner.m_tpLocalQHeads : static_cast<std::size_t>(c.numQHeads);
        const std::size_t kvHeads = sh ? runner.m_tpLocalKVHeads : static_cast<std::size_t>(c.numKVHeads);
        const DeviceWeight& wQ = sh ? sh->attnQ : l.attnQ;
        const DeviceWeight& wK = sh ? sh->attnK : l.attnK;
        const DeviceWeight& wV = sh ? sh->attnV : l.attnV;
        const DeviceWeight& wO = sh ? sh->attnOutput : l.attnOutput;
        const DeviceWeight& wQN = sh ? sh->attnQNorm : l.attnQNorm;
        const DeviceWeight& wKN = sh ? sh->attnKNorm : l.attnKNorm;
        const Compute::BufferId kC = sh ? sh->kCache : l.kCache;
        const Compute::BufferId vC = sh ? sh->vCache : l.vCache;
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchQFull, wQ, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchK, wK, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchV, wV, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, posBatch.second * qHeads, c.headDim)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, wQN.id, qHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->kNormRopeKvStore(kC, vC, dev.bufBatchK, dev.bufBatchV, wKN.id, kvHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps, runner.m_options.kvCacheType)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runVerifyAttnCore(runner, dev, l, sh, posBatch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, posBatch.second * qHeads * c.headDim)); !ok) {
            return ok;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, wO, dev.bufBatchAttnOut, posBatch.second);
    }

    /// @brief Runs batched speculative recurrent step on one TP rank (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyRecurrentTp(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t localValDim = runner.m_tpLocalSsmV * c.ssmStateSize;
        const std::size_t localConvDim = runner.m_tpLocalSsmG * c.ssmStateSize * 2 + localValDim;
        const std::span<const Compute::BufferId> convSnaps(sh.convStateSnaps.data(), batch - 1);
        const std::span<const Compute::BufferId> ssmSnaps(sh.ssmStateSnaps.data(), batch - 1);
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchQkvGate, sh.attnQkvGate, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, localConvDim + localValDim, 0, localConvDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, localConvDim + localValDim, localConvDim, localValDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchBetaAlpha, sh.ssmBetaAlpha, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, runner.m_tpLocalSsmV * 2, 0, runner.m_tpLocalSsmV, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, runner.m_tpLocalSsmV * 2, runner.m_tpLocalSsmV, runner.m_tpLocalSsmV, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->causalConv1dSiluBatchSnap(dev.bufBatchConvOut, sh.convState, dev.bufBatchQkv, sh.ssmConv1d.id, convSnaps, localConvDim, c.ssmConvKernel, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->deltaNetPrepareBatch(dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->gatedDeltaNetBatchSnap(dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, runner.m_tpLocalSsmV, c.ssmStateSize, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, sh.ssmNorm.id, batch * runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps)); !ok) {
            return ok;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, sh.ssmOut, dev.bufBatchGdnOut, batch);
    }

    /// @brief Runs one PP speculative verify layer (`REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyLayerPp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool normReady)
    {
        LayerWeights& l = runner.m_layers[il];
        DeviceSlot& dev = runner.m_devices[l.deviceIdx];
        const std::size_t batch = tokens.size();
        if (runner.m_dflash && il < runner.m_dflashLayerSlot.size() && runner.m_dflashLayerSlot[il] >= 0) {
            if (const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufBatchResHc, batch); !t) {
                return std::unexpected(t.error());
            }
        }
        if (l.hasPle) {
            if (const std::expected<void, herald::types::APIError> ok = runVerifyPlePp(runner, dev, l, tokens); !ok) {
                return std::unexpected(ok.error());
            }
            normReady = false;
        }
        const std::expected<void, herald::types::APIError> h = normReady
            ? runner.runHcMixPostNormBatch(dev, l.hcAttnDownInject, l.hcAttnUp, batch)
            : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { l.hcAttnNormDev, l.hcAttnNormElems, &l.hcAttnDownInject, &l.hcAttnUp }, batch);
        if (!h) {
            return std::unexpected(h.error());
        }
        const std::expected<void, herald::types::APIError> sub = l.isRecurrent
            ? runVerifyRecurrentPp(runner, dev, l, batch)
            : runVerifyAttention(runner, dev, l, nullptr, { startPos, batch });
        if (!sub) {
            return std::unexpected(sub.error());
        }
        const Qwen4ExpConfig& c = runner.m_config;
        if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, l.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, l.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch)); !rn) {
            return std::unexpected(rn.error());
        }
        if (const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormBatch(dev, l.hcFfnDownInject, l.hcFfnUp, batch); !fm) {
            return std::unexpected(fm.error());
        }
        if (const std::expected<void, herald::types::APIError> moe = runner.runMoeFfnBatch(dev, l, batch); !moe) {
            return std::unexpected(moe.error());
        }
        const bool fuseNext = (il + 1 < runner.m_layers.size() && runner.m_layers[il + 1].deviceIdx == l.deviceIdx && !runner.m_layers[il + 1].hasPle);
        const std::expected<void, herald::types::APIError> fu = fuseNext
            ? detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, runner.m_layers[il + 1].hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_layers[il + 1].hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch))
            : detail::wrapCompute(dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch));
        return fu ? std::expected<bool, herald::types::APIError>(fuseNext) : std::unexpected(fu.error());
    }

    /// @brief Runs host PLE batch step capturing rollback snapshots (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyPlePp(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        std::span<const std::uint32_t> tokens)
    {
        if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc)))); !d) {
            return d;
        }
        if (const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatch(dev, runner.m_hBatchResHc, l, tokens, true); !p) {
            return p;
        }
        return detail::wrapCompute(dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    }

    /// @brief Computes batched output logits for PP speculative verify (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> computeVerifyLogitsPp(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& outDev,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const bool broadcast = (runner.m_outputHcNormElems == c.hiddenDim);
        if (const std::expected<void, herald::types::APIError> n = detail::wrapCompute(outDev.backend->groupedRmsNorm(outDev.bufBatchHcIn, outDev.bufBatchResHc, runner.m_outputHcNormDev, batch * c.hcCount, c.hiddenDim, broadcast, c.rmsEps, c.hcCount)); !n) {
            return n;
        }
        if (const std::expected<void, herald::types::APIError> d = runner.matMat(outDev, outDev.bufBatchHcLo, runner.m_outputHcDown, outDev.bufBatchHcIn, batch); !d) {
            return d;
        }
        if (const std::expected<void, herald::types::APIError> a = detail::wrapCompute(outDev.backend->hcActivateLo(outDev.bufBatchHcLo, batch * c.hcLowRank, c.hcCount, 1)); !a) {
            return a;
        }
        if (const std::expected<void, herald::types::APIError> u = runner.matMat(outDev, outDev.bufBatchHcGate, runner.m_outputHcUp, outDev.bufBatchHcLo, batch); !u) {
            return u;
        }
        if (const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(outDev.backend->hcCombineStreams(outDev.bufBatchMixed, outDev.bufBatchHcIn, outDev.bufBatchHcGate, c.hcCount, c.hiddenDim, batch)); !cs) {
            return cs;
        }
        return runner.matMat(outDev, outDev.bufVerifyLogits, runner.m_lmHead, outDev.bufBatchMixed, batch);
    }

    /// @brief Runs one TP speculative verify layer (`REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyLayerTp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool normReady)
    {
        LayerWeights& l = runner.m_layers[il];
        const std::size_t batch = tokens.size();
        if (l.hasPle) {
            if (const std::expected<void, herald::types::APIError> ok = runVerifyPlePp(runner, runner.m_devices[0], l, tokens); !ok) {
                return std::unexpected(ok.error());
            }
            if (const std::expected<void, herald::types::APIError> b = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->upload(runner.m_devices[r].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc)))); }); !b) {
                return std::unexpected(b.error());
            }
            normReady = false;
        }
        if (const std::expected<void, herald::types::APIError> s1 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                LayerShard& sh = l.shards[r];
                const std::expected<void, herald::types::APIError> h = normReady
                    ? runner.runHcMixPostNormBatch(dev, sh.hcAttnDownInject, sh.hcAttnUp, batch)
                    : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { sh.hcAttnNormDev, sh.hcAttnNormElems, &sh.hcAttnDownInject, &sh.hcAttnUp }, batch);
                if (!h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> sub = l.isRecurrent
                    ? runVerifyRecurrentTp(runner, dev, sh, batch)
                    : runVerifyAttention(runner, dev, l, &sh, { startPos, batch });
                return sub ? detail::wrapCompute(dev.backend->flush()) : sub;
            });
            !s1) {
            return std::unexpected(s1.error());
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(batch); !ar) {
            return std::unexpected(ar.error());
        }
        return runVerifyLayerFfnTp(runner, il, batch);
    }

    /// @brief Runs TP speculative verify MoE FFN sublayer and fuses next norm (`REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyLayerFfnTp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::size_t batch)
    {
        LayerWeights& l = runner.m_layers[il];
        const Qwen4ExpConfig& c = runner.m_config;
        if (const std::expected<void, herald::types::APIError> s2 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                LayerShard& sh = l.shards[r];
                if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch)); !rn) {
                    return rn;
                }
                if (const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch); !fm) {
                    return fm;
                }
                const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, l, sh, batch);
                return m ? detail::wrapCompute(dev.backend->flush()) : m;
            });
            !s2) {
            return std::unexpected(s2.error());
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(batch); !ar) {
            return std::unexpected(ar.error());
        }
        const bool fuseNext = (il + 1 < runner.m_layers.size() && !runner.m_layers[il + 1].hasPle);
        if (const std::expected<void, herald::types::APIError> fu = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                if (fuseNext) {
                    const LayerShard& next = runner.m_layers[il + 1].shards[r];
                    return detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, next.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, next.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch));
                }
                return detail::wrapCompute(dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch));
            });
            !fu) {
            return std::unexpected(fu.error());
        }
        return fuseNext;
    }

    /// @brief Computes batched output logits across TP ranks for speculative verify (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> computeVerifyLogitsTp(
        Qwen4ExpModelRunner& runner,
        std::size_t batch)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const bool broadcast = (runner.m_outputHcNormElems == c.hiddenDim);
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            if (const std::expected<void, herald::types::APIError> n = detail::wrapCompute(dev.backend->groupedRmsNorm(dev.bufBatchHcIn, dev.bufBatchResHc, runner.m_outputHcNormShards[r], batch * c.hcCount, c.hiddenDim, broadcast, c.rmsEps, c.hcCount)); !n) {
                return n;
            }
            if (const std::expected<void, herald::types::APIError> d = runner.matMat(dev, dev.bufBatchHcLo, runner.m_outputHcDownShards[r], dev.bufBatchHcIn, batch); !d) {
                return d;
            }
            if (const std::expected<void, herald::types::APIError> a = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufBatchHcLo, batch * c.hcLowRank, c.hcCount, 1)); !a) {
                return a;
            }
            if (const std::expected<void, herald::types::APIError> u = runner.matMat(dev, dev.bufBatchHcGate, runner.m_outputHcUpShards[r], dev.bufBatchHcLo, batch); !u) {
                return u;
            }
            if (const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(dev.backend->hcCombineStreams(dev.bufBatchMixed, dev.bufBatchHcIn, dev.bufBatchHcGate, c.hcCount, c.hiddenDim, batch)); !cs) {
                return cs;
            }
            const std::expected<void, herald::types::APIError> lm = runner.matMat(dev, dev.bufVerifyLogits, runner.m_lmHeadShards[r], dev.bufBatchMixed, batch);
            return lm ? detail::wrapCompute(dev.backend->flush()) : lm;
        });
    }

    /// @brief Runs single-token MTP attention block on one device or TP shard (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleAttn(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const MtpBlock& mtp,
        std::size_t rank,
        const MtpArgsAndEmb& ctx) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const bool isTp = runner.m_tensorParallel;
        const LayerShard* sh = isTp ? &mtp.layer.shards[rank] : nullptr;
        const Compute::BufferId eNormW = isTp ? mtp.eNormShards[rank] : mtp.eNormDev;
        const Compute::BufferId hNormW = isTp ? mtp.hNormShards[rank] : mtp.hNormDev;
        const DeviceWeight& ehProjW = isTp ? mtp.ehProjShards[rank] : mtp.ehProj;
        const HeadCounts heads = isTp ? HeadCounts { runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads } : HeadCounts { c.numQHeads, c.numKVHeads };
        const Compute::BufferId hSrc = ctx.first->useChainH ? dev.bufMtpChainHidden : (ctx.first->useBatchH ? dev.bufMtpBatchH : dev.bufMtpLastHidden);
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->upload(dev.bufMtpENorm, std::as_bytes(std::span(*ctx.second)))); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->headRmsNorm(dev.bufMtpENorm, dev.bufMtpENorm, eNormW, 1, c.hiddenDim, c.rmsEps)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->groupedRmsNorm(dev.bufHcIn, hSrc, hNormW, c.hcCount, c.hiddenDim, mtp.hNormElems == c.hiddenDim, c.rmsEps, c.hcCount)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->mtpConcatHc(dev.bufMtpEhIn, dev.bufMtpENorm, dev.bufHcIn, c.hcCount, c.hiddenDim, 1)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> m = runner.matMat(dev, dev.bufResHc, ehProjW, dev.bufMtpEhIn, c.hcCount); !m) {
            return m;
        }
        return runMtpSingleCore(runner, dev, mtp.layer, sh, { heads, ctx.first->kvPosStart, ctx.first->ropePosStart });
    }

    /// @brief Bundle for MTP core attention parameters (`REQ-019-01`, `REQ-020-02`).
    struct MtpCorePos {
        HeadCounts heads;
        std::size_t kvPos { 0 };
        std::size_t ropePos { 0 };
    };

    /// @brief Runs single-token MTP HC mix + QKV + RoPE + KV append + attention (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleCore(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard* sh,
        const MtpCorePos& pos) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        const Compute::BufferId hcAttnN = sh ? sh->hcAttnNormDev : layer.hcAttnNormDev;
        const std::size_t hcAttnNE = sh ? sh->hcAttnNormElems : layer.hcAttnNormElems;
        if (const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, hcAttnN, hcAttnNE, sh ? sh->hcAttnDownInject : layer.hcAttnDownInject, sh ? sh->hcAttnUp : layer.hcAttnUp); !h) {
            return h;
        }
        if (const std::expected<void, herald::types::APIError> q = runner.matVec(dev, dev.bufQFull, sh ? sh->attnQ : layer.attnQ, dev.bufMixed); !q) {
            return q;
        }
        if (const std::expected<void, herald::types::APIError> k = runner.matVec(dev, dev.bufK, sh ? sh->attnK : layer.attnK, dev.bufMixed); !k) {
            return k;
        }
        if (const std::expected<void, herald::types::APIError> v = runner.matVec(dev, dev.bufV, sh ? sh->attnV : layer.attnV, dev.bufMixed); !v) {
            return v;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->splitInterleaved(dev.bufQ, dev.bufQGate, dev.bufQFull, pos.heads.first, c.headDim)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufQ, dev.bufQ, (sh ? sh->attnQNorm : layer.attnQNorm).id, pos.heads.first, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufK, dev.bufK, (sh ? sh->attnKNorm : layer.attnKNorm).id, pos.heads.second, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps)); !e) {
            return e;
        }
        const Compute::BufferId kC = sh ? sh->kCache : layer.kCache;
        const Compute::BufferId vC = sh ? sh->vCache : layer.vCache;
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->kvCacheAppend(kC, vC, dev.bufK, dev.bufV, pos.kvPos, pos.heads.second * c.headDim, runner.m_options.kvCacheType)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, kC, vC, pos.heads.first, pos.heads.second, c.headDim, pos.kvPos + 1, attnScale, runner.m_options.kvCacheType)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, pos.heads.first * c.headDim)); !e) {
            return e;
        }
        const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufBlockOut, sh ? sh->attnOutput : layer.attnOutput, dev.bufAttnOut);
        return (m && runner.m_tensorParallel) ? detail::wrapCompute(dev.backend->flush()) : m;
    }

    /// @brief Runs batched MTP attention block on one device or TP shard (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchAttn(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const MtpBlock& mtp,
        std::size_t rank,
        const MtpArgsAndEmb& ctx) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = ctx.first->tokens.size();
        const bool isTp = runner.m_tensorParallel;
        const LayerShard* sh = isTp ? &mtp.layer.shards[rank] : nullptr;
        const Compute::BufferId eNormW = isTp ? mtp.eNormShards[rank] : mtp.eNormDev;
        const Compute::BufferId hNormW = isTp ? mtp.hNormShards[rank] : mtp.hNormDev;
        const DeviceWeight& ehProjW = isTp ? mtp.ehProjShards[rank] : mtp.ehProj;
        const HeadCounts heads = isTp ? HeadCounts { runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads } : HeadCounts { c.numQHeads, c.numKVHeads };
        const Compute::BufferId hSrc = ctx.first->useBatchH ? dev.bufMtpBatchH : dev.bufBatchResHc;
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->upload(dev.bufBatchMtpENorm, std::as_bytes(std::span(*ctx.second)))); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->headRmsNorm(dev.bufBatchMtpENorm, dev.bufBatchMtpENorm, eNormW, batch, c.hiddenDim, c.rmsEps)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->groupedRmsNorm(dev.bufBatchHcIn, hSrc, hNormW, batch * c.hcCount, c.hiddenDim, mtp.hNormElems == c.hiddenDim, c.rmsEps, c.hcCount)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->mtpConcatHc(dev.bufBatchMtpEhIn, dev.bufBatchMtpENorm, dev.bufBatchHcIn, c.hcCount, c.hiddenDim, batch)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> m = runner.matMat(dev, dev.bufBatchResHc, ehProjW, dev.bufBatchMtpEhIn, batch * c.hcCount); !m) {
            return m;
        }
        return runMtpBatchCore(runner, dev, mtp.layer, sh, { heads, ctx.first->kvPosStart, ctx.first->ropePosStart }, batch);
    }

    /// @brief Runs batched MTP HC mix + QKV + RoPE + KV append + attention (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchCore(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard* sh,
        const MtpCorePos& pos,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        const Qwen4ExpModelRunner::HcMixWeights mixW { sh ? sh->hcAttnNormDev : layer.hcAttnNormDev, sh ? sh->hcAttnNormElems : layer.hcAttnNormElems, sh ? &sh->hcAttnDownInject : &layer.hcAttnDownInject, sh ? &sh->hcAttnUp : &layer.hcAttnUp };
        if (const std::expected<void, herald::types::APIError> h = runner.runHcMixBatch(dev, mixW, batch); !h) {
            return h;
        }
        if (const std::expected<void, herald::types::APIError> q = runner.matMat(dev, dev.bufBatchQFull, sh ? sh->attnQ : layer.attnQ, dev.bufBatchMixed, batch); !q) {
            return q;
        }
        if (const std::expected<void, herald::types::APIError> k = runner.matMat(dev, dev.bufBatchK, sh ? sh->attnK : layer.attnK, dev.bufBatchMixed, batch); !k) {
            return k;
        }
        if (const std::expected<void, herald::types::APIError> v = runner.matMat(dev, dev.bufBatchV, sh ? sh->attnV : layer.attnV, dev.bufBatchMixed, batch); !v) {
            return v;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * pos.heads.first, c.headDim)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, (sh ? sh->attnQNorm : layer.attnQNorm).id, pos.heads.first, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchK, dev.bufBatchK, (sh ? sh->attnKNorm : layer.attnKNorm).id, pos.heads.second, c.headDim, pos.ropePos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps)); !e) {
            return e;
        }
        const Compute::BufferId kC = sh ? sh->kCache : layer.kCache;
        const Compute::BufferId vC = sh ? sh->vCache : layer.vCache;
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->kvCacheAppendBatch(kC, vC, dev.bufBatchK, dev.bufBatchV, pos.kvPos, pos.heads.second * c.headDim, batch, runner.m_options.kvCacheType)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, kC, vC, pos.heads.first, pos.heads.second, c.headDim, pos.kvPos, batch, attnScale, runner.m_options.kvCacheType)); !e) {
            return e;
        }
        if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * pos.heads.first * c.headDim)); !e) {
            return e;
        }
        const std::expected<void, herald::types::APIError> m = runner.matMat(dev, dev.bufBatchBlockOut, sh ? sh->attnOutput : layer.attnOutput, dev.bufBatchAttnOut, batch);
        return (m && runner.m_tensorParallel) ? detail::wrapCompute(dev.backend->flush()) : m;
    }

    /// @brief Runs single-token MTP FFN + residual + optional logits (PP/TP) (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleTail(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        bool computeLogits)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t hcBytes = static_cast<std::size_t>(c.hcCount) * c.hiddenDim * sizeof(float);
        if (!runner.m_tensorParallel) {
            DeviceSlot& dev = runner.m_devices[mtp.layer.deviceIdx];
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, mtp.layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, mtp.layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount)); !e) {
                return e;
            }
            if (const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormDevice(dev, mtp.layer.hcFfnDownInject, mtp.layer.hcFfnUp); !h) {
                return h;
            }
            if (const std::expected<void, herald::types::APIError> m = runner.runMoeFfn(dev, mtp.layer); !m) {
                return m;
            }
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim)); !e) {
                return e;
            }
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->copyBuffer(dev.bufMtpChainHidden, dev.bufResHc, hcBytes)); !e) {
                return e;
            }
            if (!computeLogits) {
                return { };
            }
            if (const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, mtp.hcHeadNormDev, mtp.hcHeadNormElems, mtp.hcHeadDown, mtp.hcHeadUp); !h) {
                return h;
            }
            return runner.matVec(dev, dev.bufLogits, runner.m_lmHead, dev.bufMixed);
        }
        return runMtpSingleTailTp(runner, mtp, hcBytes, computeLogits);
    }

    /// @brief Runs TP single-token MTP FFN + all-reduce + optional logits (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleTailTp(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        std::size_t hcBytes,
        bool computeLogits)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(1); !ar) {
            return ar;
        }
        if (const std::expected<void, herald::types::APIError> ffn = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                const LayerShard& sh = mtp.layer.shards[r];
                if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount)); !e) {
                    return e;
                }
                if (const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormDevice(dev, sh.hcFfnDownInject, sh.hcFfnUp); !h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> m = runner.runMoeFfnShard(dev, mtp.layer, sh);
                return m ? detail::wrapCompute(dev.backend->flush()) : m;
            });
            !ffn) {
            return ffn;
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(1); !ar) {
            return ar;
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim)); !e) {
                return e;
            }
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->copyBuffer(dev.bufMtpChainHidden, dev.bufResHc, hcBytes)); !e) {
                return e;
            }
            if (computeLogits) {
                if (const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, mtp.hcHeadNormShards[r], mtp.hcHeadNormElems, mtp.hcHeadDownShards[r], mtp.hcHeadUpShards[r]); !h) {
                    return h;
                }
                if (const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed); !m) {
                    return m;
                }
            }
            return detail::wrapCompute(dev.backend->flush());
        });
    }

    /// @brief Runs batched MTP FFN + residual + optional logits (PP/TP) (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchTail(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        std::size_t batch,
        bool computeLogits)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
        const std::size_t lastOff = (batch - 1) * hcDim;
        if (!runner.m_tensorParallel) {
            DeviceSlot& dev = runner.m_devices[mtp.layer.deviceIdx];
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, mtp.layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, mtp.layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch)); !e) {
                return e;
            }
            if (const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormBatch(dev, mtp.layer.hcFfnDownInject, mtp.layer.hcFfnUp, batch); !h) {
                return h;
            }
            if (const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatch(dev, mtp.layer, batch); !m) {
                return m;
            }
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch)); !e) {
                return e;
            }
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, lastOff, hcDim)); !e) {
                return e;
            }
            if (!computeLogits) {
                return { };
            }
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->copyBuffer(dev.bufResHc, dev.bufMtpChainHidden, hcDim * sizeof(float))); !e) {
                return e;
            }
            if (const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, mtp.hcHeadNormDev, mtp.hcHeadNormElems, mtp.hcHeadDown, mtp.hcHeadUp); !h) {
                return h;
            }
            return runner.matVec(dev, dev.bufLogits, runner.m_lmHead, dev.bufMixed);
        }
        return runMtpBatchTailTp(runner, mtp, { lastOff, batch }, computeLogits);
    }

    /// @brief Allocates speculative snapshot arrays across TP or PP layers (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocAllSpecSnapshots(
        Qwen4ExpModelRunner& runner,
        ConvSsmBytes bytes)
    {
        if (runner.m_tensorParallel) {
            for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
                if (const std::expected<void, herald::types::APIError> ok = ensureBufferAllocated(*runner.m_devices[r].backend, runner.m_devices[r].bufVerifyLogits, Qwen4ExpModelRunner::kMaxSpecBatch * runner.m_lmHeadShards[r].rows * sizeof(float), "Failed to allocate TP speculative verify logits"); !ok) {
                    return ok;
                }
            }
            return allocTpSpecLayerSnaps(runner, bytes);
        }
        DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
        if (const std::expected<void, herald::types::APIError> ok = ensureBufferAllocated(*outDev.backend, outDev.bufVerifyLogits, Qwen4ExpModelRunner::kMaxSpecBatch * runner.m_config.vocabSize * sizeof(float), "Failed to allocate speculative verify logits"); !ok) {
            return ok;
        }
        for (LayerWeights& l : runner.m_layers) {
            if (!l.isRecurrent) {
                continue;
            }
            if (const std::expected<void, herald::types::APIError> ok = allocSnapPairArray(*runner.m_devices[l.deviceIdx].backend, l.convStateSnaps, l.ssmStateSnaps, bytes, "Failed to allocate speculative snapshots"); !ok) {
                return ok;
            }
        }
        return { };
    }

    /// @brief Allocates TP recurrent speculative snapshot arrays (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocTpSpecLayerSnaps(
        Qwen4ExpModelRunner& runner,
        ConvSsmBytes bytes)
    {
        for (LayerWeights& l : runner.m_layers) {
            if (!l.isRecurrent) {
                continue;
            }
            for (LayerShard& sh : l.shards) {
                if (const std::expected<void, herald::types::APIError> ok = allocSnapPairArray(*runner.m_devices[sh.deviceIdx].backend, sh.convStateSnaps, sh.ssmStateSnaps, bytes, "Failed to allocate TP speculative snapshots"); !ok) {
                    return ok;
                }
            }
        }
        return { };
    }

    /// @brief Restores all recurrent speculative snapshots in TP or PP mode (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreRecurrentSpecSnaps(
        Qwen4ExpModelRunner& runner,
        std::size_t accepted,
        ConvSsmBytes bytes) noexcept
    {
        if (runner.m_tensorParallel) {
            return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                Compute::Backend& b = *runner.m_devices[r].backend;
                for (LayerWeights& l : runner.m_layers) {
                    if (!l.isRecurrent) {
                        continue;
                    }
                    const LayerShard& sh = l.shards[r];
                    if (const std::expected<void, herald::types::APIError> cp = copySnapPair(b, { sh.convState, sh.convStateSnaps[accepted], sh.ssmState, sh.ssmStateSnaps[accepted] }, bytes); !cp) {
                        return cp;
                    }
                }
                return { };
            });
        }
        for (LayerWeights& l : runner.m_layers) {
            if (!l.isRecurrent) {
                continue;
            }
            if (const std::expected<void, herald::types::APIError> cp = copySnapPair(*runner.m_devices[l.deviceIdx].backend, { l.convState, l.convStateSnaps[accepted], l.ssmState, l.ssmStateSnaps[accepted] }, bytes); !cp) {
                return cp;
            }
        }
        return { };
    }

    /// @brief Ensures batch scratch buffers exist on all active PP devices (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> ensurePpBatchBuffers(Qwen4ExpModelRunner& runner) noexcept
    {
        for (std::size_t d = 0; d < runner.m_devices.size(); ++d) {
            if (runner.m_perDeviceLayerCounts[d] == 0 && d != runner.m_outputDeviceIdx) {
                continue;
            }
            const bool needsPle = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& l) { return l.deviceIdx == d && l.hasPle; });
            if (const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[d], needsPle); !ok) {
                return ok;
            }
        }
        return { };
    }

    /// @brief Ensures MTP batch scratch buffers exist on all active devices (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> ensureMtpBatchBuffers(Qwen4ExpModelRunner& runner) noexcept
    {
        if (!runner.m_tensorParallel) {
            return runner.ensureBatchBuffers(runner.m_devices[runner.m_mtp->layer.deviceIdx], false);
        }
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            if (const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[r], false); !ok) {
                return ok;
            }
        }
        return { };
    }

    /// @brief Dequantizes MTP token embeddings into `embHost` (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedMtpTokens(
        const Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::vector<float>& embHost)
    {
        const std::size_t hidden = runner.m_config.hiddenDim;
        embHost.resize(tokens.size() * hidden);
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            if (tokens[t] >= runner.m_config.vocabSize) {
                return std::unexpected(detail::runnerError("MTP token ID out of range", "invalid_token"));
            }
            const std::byte* embRow = runner.m_tokEmbd.data + static_cast<std::size_t>(tokens[t]) * runner.m_tokEmbd.rowBytes;
            if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, embHost.data() + t * hidden)) {
                return std::unexpected(detail::runnerError("Unsupported token_embd type in MTP", "unsupported_type"));
            }
        }
        return { };
    }

    /// @brief Returns `true` when a speculative verify batch size is out of bounds (`REQ-020-02`).
    [[nodiscard]] static bool isInvalidSpecBatch(std::size_t batch) noexcept
    {
        return batch < 2 || batch > Qwen4ExpModelRunner::kMaxSpecBatch;
    }

    /// @brief Runs all PP speculative verify layers returning final device index (`REQ-020-02`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> runAllVerifyLayersPp(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        std::size_t curDev)
    {
        bool normReady = false;
        for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
            if (runner.m_layers[il].deviceIdx != curDev) {
                if (const std::expected<void, herald::types::APIError> tr = transferBatchResidual(runner, curDev, runner.m_layers[il].deviceIdx); !tr) {
                    return std::unexpected(tr.error());
                }
                curDev = runner.m_layers[il].deviceIdx;
                normReady = false;
            }
            const std::expected<bool, herald::types::APIError> next = runVerifyLayerPp(runner, il, tokens, startPos, normReady);
            if (!next) {
                return std::unexpected(next.error());
            }
            normReady = *next;
        }
        return curDev;
    }

    /// @brief Runs TP batched MTP FFN + all-reduce + optional logits (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchTailTp(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        PosBatch offBatch,
        bool computeLogits)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
        const std::size_t batch = offBatch.second;
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(batch); !ar) {
            return ar;
        }
        if (const std::expected<void, herald::types::APIError> ffn = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                const LayerShard& sh = mtp.layer.shards[r];
                if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch)); !e) {
                    return e;
                }
                if (const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch); !h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, mtp.layer, sh, batch);
                return m ? detail::wrapCompute(dev.backend->flush()) : m;
            });
            !ffn) {
            return ffn;
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(batch); !ar) {
            return ar;
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch)); !e) {
                return e;
            }
            if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, offBatch.first, hcDim)); !e) {
                return e;
            }
            if (computeLogits) {
                if (const std::expected<void, herald::types::APIError> e = detail::wrapCompute(dev.backend->copyBuffer(dev.bufResHc, dev.bufMtpChainHidden, hcDim * sizeof(float))); !e) {
                    return e;
                }
                if (const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, mtp.hcHeadNormShards[r], mtp.hcHeadNormElems, mtp.hcHeadDownShards[r], mtp.hcHeadUpShards[r]); !h) {
                    return h;
                }
                if (const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed); !m) {
                    return m;
                }
            }
            return detail::wrapCompute(dev.backend->flush());
        });
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureSpecBuffers() noexcept
{
    if (m_specAllocated) {
        return { };
    }
    const ConvSsmBytes bytes = SpecOps::computeRecurrentBytes(*this);
    if (const std::expected<void, herald::types::APIError> ok = SpecOps::allocAllSpecSnapshots(*this, bytes); !ok) {
        return ok;
    }
    m_specAllocated = true;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::restoreSpecStep(
    std::size_t accepted,
    std::size_t batch) noexcept
{
    if (accepted >= kMaxSpecBatch - 1 || batch < 2) {
        return std::unexpected(detail::runnerError("Invalid speculative rollback index", "invalid_rollback"));
    }
    const ConvSsmBytes bytes = SpecOps::computeRecurrentBytes(*this);
    if (const std::expected<void, herald::types::APIError> ok = SpecOps::restoreRecurrentSpecSnaps(*this, accepted, bytes); !ok) {
        return ok;
    }
    for (LayerWeights& l : m_layers) {
        if (l.hasPle && accepted < l.pleConvHistorySnaps.size()) {
            l.pleConvHistory = l.pleConvHistorySnaps[accepted];
            l.pleRingOnDevice = false;
            l.pleRingHead = 0;
        }
    }
    const std::size_t drop = (batch - 1) - accepted;
    m_tokHistory.resize(m_tokHistory.size() >= drop ? (m_tokHistory.size() - drop) : 0);
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardBatchVerify(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos)
{
    if (m_tensorParallel) {
        return forwardBatchVerifyTp(tokens, startPos);
    }
    const std::size_t batch = tokens.size();
    if (SpecOps::isInvalidSpecBatch(batch)) {
        return std::unexpected(detail::runnerError("Invalid speculative verify batch size", "invalid_batch"));
    }
    if (const std::expected<void, herald::types::APIError> sp = ensureSpecBuffers(); !sp) {
        return sp;
    }
    if (const std::expected<void, herald::types::APIError> bb = SpecOps::ensurePpBatchBuffers(*this); !bb) {
        return bb;
    }
    if (const std::expected<void, herald::types::APIError> em = SpecOps::embedBatchTokens(*this, tokens); !em) {
        return em;
    }
    const std::size_t initDev = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    if (const std::expected<void, herald::types::APIError> up = detail::wrapCompute(m_devices[initDev].backend->upload(m_devices[initDev].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc)))); !up) {
        return up;
    }
    const std::expected<std::size_t, herald::types::APIError> endDev = SpecOps::runAllVerifyLayersPp(*this, tokens, startPos, initDev);
    if (!endDev) {
        return std::unexpected(endDev.error());
    }
    for (const std::uint32_t tok : tokens) {
        m_tokHistory.push_back(tok);
    }
    if (*endDev != m_outputDeviceIdx) {
        if (const std::expected<void, herald::types::APIError> tr = SpecOps::transferBatchResidual(*this, *endDev, m_outputDeviceIdx); !tr) {
            return tr;
        }
    }
    return SpecOps::computeVerifyLogitsPp(*this, m_devices[m_outputDeviceIdx], batch);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardBatchVerifyTp(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos)
{
    const std::size_t batch = tokens.size();
    if (SpecOps::isInvalidSpecBatch(batch)) {
        return std::unexpected(detail::runnerError("Invalid speculative verify batch size", "invalid_batch"));
    }
    if (const std::expected<void, herald::types::APIError> sp = ensureSpecBuffers(); !sp) {
        return sp;
    }
    for (std::size_t r = 0; r < m_tpSize; ++r) {
        const bool needsPle = (r == 0) && std::any_of(m_layers.begin(), m_layers.end(), [](const LayerWeights& l) { return l.hasPle; });
        if (const std::expected<void, herald::types::APIError> ok = ensureBatchBuffers(m_devices[r], needsPle); !ok) {
            return ok;
        }
    }
    if (const std::expected<void, herald::types::APIError> em = SpecOps::embedBatchTokens(*this, tokens); !em) {
        return em;
    }
    if (const std::expected<void, herald::types::APIError> up = parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(m_devices[r].backend->upload(m_devices[r].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc)))); }); !up) {
        return up;
    }
    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = SpecOps::runVerifyLayerTp(*this, il, tokens, startPos, normReady);
        if (!next) {
            return std::unexpected(next.error());
        }
        normReady = *next;
    }
    for (const std::uint32_t tok : tokens) {
        m_tokHistory.push_back(tok);
    }
    return SpecOps::computeVerifyLogitsTp(*this, batch);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardMtpToken(
    std::uint32_t tokenId,
    Compute::BufferId hBuf,
    std::size_t kvPos,
    std::size_t ropePos,
    bool computeLogits)
{
    (void)hBuf;
    return runMtpForward(MtpForwardArgs { std::span(&tokenId, 1), false, false, kvPos, ropePos, computeLogits });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardMtpBatch(
    std::span<const std::uint32_t> tokens,
    Compute::BufferId hBuf,
    std::size_t kvPosStart,
    std::size_t ropePosStart,
    bool computeLogits)
{
    (void)hBuf;
    return runMtpForward(MtpForwardArgs { tokens, true, false, kvPosStart, ropePosStart, computeLogits });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMtpForward(const MtpForwardArgs& args)
{
    if (!m_mtpActive || !m_mtp || args.tokens.empty()) {
        return { };
    }
    const std::size_t batch = args.tokens.size();
    if (batch > kMaxPrefillBatch) {
        return std::unexpected(detail::runnerError("MTP batch size exceeds kMaxPrefillBatch", "invalid_batch"));
    }
    std::vector<float> embHost;
    if (const std::expected<void, herald::types::APIError> em = SpecOps::embedMtpTokens(*this, args.tokens, embHost); !em) {
        return em;
    }
    const SpecOps::MtpArgsAndEmb ctx { &args, &embHost };
    if (batch == 1) {
        const std::expected<void, herald::types::APIError> attn = m_tensorParallel
            ? parallelDevices([&](std::size_t r) { return SpecOps::runMtpSingleAttn(*this, m_devices[r], *m_mtp, r, ctx); })
            : SpecOps::runMtpSingleAttn(*this, m_devices[m_mtp->layer.deviceIdx], *m_mtp, 0, ctx);
        return attn ? SpecOps::runMtpSingleTail(*this, *m_mtp, args.computeLogits) : attn;
    }
    if (const std::expected<void, herald::types::APIError> bb = SpecOps::ensureMtpBatchBuffers(*this); !bb) {
        return bb;
    }
    const std::expected<void, herald::types::APIError> attn = m_tensorParallel
        ? parallelDevices([&](std::size_t r) { return SpecOps::runMtpBatchAttn(*this, m_devices[r], *m_mtp, r, ctx); })
        : SpecOps::runMtpBatchAttn(*this, m_devices[m_mtp->layer.deviceIdx], *m_mtp, 0, ctx);
    return attn ? SpecOps::runMtpBatchTail(*this, *m_mtp, batch, args.computeLogits) : attn;
}

} // namespace herald::runner
