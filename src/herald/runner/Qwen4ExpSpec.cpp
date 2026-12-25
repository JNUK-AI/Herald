// REQ-020-02, REQ-021-02, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace herald::runner {

namespace {

    using PosBatch     = std::pair<std::size_t, std::size_t>;
    using ConvSsmBytes = std::pair<std::size_t, std::size_t>;
    using HeadCounts   = std::pair<std::size_t, std::size_t>;

    /// @brief Allocates one buffer if currently invalid (`REQ-020-02`).
    /// @param[in,out] backend Compute backend.
    /// @param[in,out] target Buffer handle to populate.
    /// @param[in] byteSize Requested allocation size in bytes.
    /// @param[in] errMsg Error message on failure.
    /// @return Empty expected on success, or HTTP 500 `APIError`.
    /// @throws std::bad_alloc if error string copying fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> ensureBufferAllocated(
        compute::Backend& backend,
        compute::BufferId& target,
        std::size_t byteSize,
        const char* errMsg)
    {
        if (target != compute::invalidBufferId) {
            return { };
        }
        const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(byteSize);
        if (!id) {
            return std::unexpected(detail::runnerError(errMsg, "alloc_failed"));
        }
        target.value = id->value;
        return { };
    }

    /// @brief Allocates a snapshot array of `(conv, ssm)` buffers (`REQ-020-02`).
    /// @brief Allocates missing `(conv, ssm)` snapshot buffer pairs up to `countBytes.first` slots (`REQ-020-02`).
    /// @tparam N Array extent.
    /// @param[in,out] backend Compute backend.
    /// @param[in,out] convSnaps Output conv snapshot handles.
    /// @param[in,out] ssmSnaps Output SSM snapshot handles.
    /// @param[in] countBytes Pair `(neededSnaps, (convBytes, ssmBytes))`.
    /// @param[in] errMsg Error message on failure.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error string copying fails.
    template <std::size_t N>
    [[nodiscard]] std::expected<void, herald::types::APIError> allocSnapPairArray(
        compute::Backend& backend,
        std::array<compute::BufferId, N>& convSnaps,
        std::array<compute::BufferId, N>& ssmSnaps,
        std::pair<std::size_t, ConvSsmBytes> countBytes,
        const char* errMsg)
    {
        const std::size_t limit   = std::min(countBytes.first, N);
        const ConvSsmBytes& bytes = countBytes.second;
        for (std::size_t s = 0; s < limit; ++s) {
            if ((convSnaps[s] != compute::invalidBufferId) && (ssmSnaps[s] != compute::invalidBufferId)) {
                continue;
            }
            const std::expected<compute::BufferId, compute::ErrorCode> cs = backend.allocate(bytes.first);
            const std::expected<compute::BufferId, compute::ErrorCode> ss = backend.allocate(bytes.second);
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
            ssmSnaps[s].value  = ss->value;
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
        compute::Backend& backend,
        const std::array<compute::BufferId, 4>& bufs,
        ConvSsmBytes bytes) noexcept
    {
        const std::expected<void, herald::types::APIError> c = detail::wrapCompute(backend.copyBuffer(bufs[0], bufs[1], bytes.first));
        if (!c) {
            return c;
        }
        return detail::wrapCompute(backend.copyBuffer(bufs[2], bufs[3], bytes.second));
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing speculative verification and MTP (`REQ-020-02`, `REQ-021-02`).
struct SpecOps {
    using DeviceSlot    = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights  = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard    = Qwen4ExpModelRunner::LayerShard;
    using DeviceWeight  = Qwen4ExpModelRunner::DeviceWeight;
    using MtpBlock      = Qwen4ExpModelRunner::MtpBlock;
    using MtpArgsAndEmb = std::pair<const Qwen4ExpModelRunner::MtpForwardArgs*, const std::vector<float>*>;

    /// @brief Computes `(convBytes, ssmBytes)` for active TP or PP geometry (`REQ-020-02`).
    [[nodiscard]] static ConvSsmBytes computeRecurrentBytes(const Qwen4ExpModelRunner& runner) noexcept
    {
        const std::size_t effG      = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(runner.m_config.ssmGroupCount);
        const std::size_t effV      = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(runner.m_config.ssmTimeStepRank);
        const std::size_t convDim   = (effG * 2 + effV) * runner.m_config.ssmStateSize;
        const std::size_t convBytes = convDim * static_cast<std::size_t>(runner.m_config.ssmConvKernel - 1) * sizeof(float);
        const std::size_t ssmBytes  = effV * runner.m_config.ssmStateSize * runner.m_config.ssmStateSize * sizeof(float);
        return { convBytes, ssmBytes };
    }

    /// @brief Embeds `tokens` into `runner.m_hBatchResHc` tiled across `hcCount` streams (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedBatchTokens(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens)
    {
        const std::size_t batch  = tokens.size();
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t hcDim  = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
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
        return { };
    }

    /// @brief Transfers `bufBatchResHc` between PP devices (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferBatchResidual(
        Qwen4ExpModelRunner& runner,
        std::size_t srcDev,
        std::size_t dstDev) noexcept
    {
        const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!d) {
            return d;
        }
        return detail::wrapCompute(runner.m_devices[dstDev].backend->upload(runner.m_devices[dstDev].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    }

    /// @brief Shared projection bundle for PP/TP speculative recurrent verification (`REQ-020-02`).
    struct VerifyRecurrentWeights {
        const DeviceWeight* attnQkvGate { nullptr };
        const DeviceWeight* ssmBetaAlpha { nullptr };
        std::size_t ssmG { 0 };
        std::size_t ssmV { 0 };
    };

    /// @brief Runs QKV/beta/alpha projections for verify recurrent step (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectVerifyRecurrent(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const VerifyRecurrentWeights& w,
        std::size_t batch) noexcept
    {
        const std::expected<void, herald::types::APIError> ok1 = runner.matMat(dev, dev.bufBatchQkvGate, *w.attnQkvGate, dev.bufBatchMixed, batch);
        if (!ok1.has_value()) {
            return ok1;
        }
        return runner.matMat(dev, dev.bufBatchBetaAlpha, *w.ssmBetaAlpha, dev.bufBatchMixed, batch);
    }

    /// @brief Runs batched speculative recurrent step capturing snapshots (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyRecurrentPp(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c   = runner.m_config;
        const std::size_t valDim  = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t convDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim;
        const std::size_t stride  = convDim + valDim;
        const std::span<const compute::BufferId> convSnaps(layer.convStateSnaps.data(), batch - 1);
        const std::span<const compute::BufferId> ssmSnaps(layer.ssmStateSnaps.data(), batch - 1);
        const VerifyRecurrentWeights rw { &layer.attnQkvGate, &layer.ssmBetaAlpha, c.ssmGroupCount, c.ssmTimeStepRank };
        const std::expected<void, herald::types::APIError> proj = projectVerifyRecurrent(runner, dev, rw, batch);
        if (!proj.has_value()) {
            return proj;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatchSnap({ dev.bufBatchConvOut, layer.convState, dev.bufBatchQkvGate, layer.ssmConv1d.id, convSnaps, convDim, c.ssmConvKernel, batch, stride, 0 }));
        if (!ok5.has_value()) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, layer.ssmDtBias.id, layer.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, batch, c.ssmTimeStepRank * 2, c.ssmTimeStepRank, 0 }));
        if (!ok4.has_value()) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatchSnap({ dev.bufBatchGdnOut, layer.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, c.ssmTimeStepRank, c.ssmStateSize, batch }));
        if (!ok3.has_value()) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchQkvGate, layer.ssmNorm.id, batch * c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, convDim, stride, c.ssmTimeStepRank }));
        if (!ok2.has_value()) {
            return ok2;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, layer.ssmOut, dev.bufBatchGdnOut, batch);
    }

    /// @brief Resolved attention handles for PP or TP verify (`REQ-020-02`).
    struct VerifyAttnView {
        std::size_t qHeads { 0 };
        std::size_t kvHeads { 0 };
        const DeviceWeight* wQ { nullptr };
        const DeviceWeight* wK { nullptr };
        const DeviceWeight* wV { nullptr };
        const DeviceWeight* wO { nullptr };
        const DeviceWeight* wQN { nullptr };
        const DeviceWeight* wKN { nullptr };
        const DeviceWeight* idxKProj { nullptr };
        const DeviceWeight* idxQProj { nullptr };
        const DeviceWeight* idxKNorm { nullptr };
        const DeviceWeight* idxQNorm { nullptr };
        compute::BufferId kC { compute::invalidBufferId };
        compute::BufferId vC { compute::invalidBufferId };
        compute::BufferId ring { compute::invalidBufferId };
        compute::BufferId pool { compute::invalidBufferId };
        bool hasQsa { false };
    };

    /// @brief Builds a `VerifyAttnView` selecting TP shard or full PP layer (`REQ-020-02`).
    [[nodiscard]] static VerifyAttnView resolveVerifyAttnView(const Qwen4ExpModelRunner& runner, const LayerWeights& layer, const LayerShard* sh) noexcept
    {
        if (sh != nullptr) {
            return VerifyAttnView { runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, &sh->attnQ, &sh->attnK, &sh->attnV, &sh->attnOutput, &sh->attnQNorm, &sh->attnKNorm, &sh->indexKProj, &sh->indexQProj, &sh->indexKNorm, &sh->indexQNorm, sh->kCache, sh->vCache, sh->idxKRawRing, sh->idxKPoolCache, sh->hasQsa };
        }
        return VerifyAttnView { runner.m_config.numQHeads, runner.m_config.numKVHeads, &layer.attnQ, &layer.attnK, &layer.attnV, &layer.attnOutput, &layer.attnQNorm, &layer.attnKNorm, &layer.indexKProj, &layer.indexQProj, &layer.indexKNorm, &layer.indexQNorm, layer.kCache, layer.vCache, layer.idxKRawRing, layer.idxKPoolCache, layer.hasQsa };
    }

    /// @brief Runs batched speculative attention core (QSA sparse or dense) (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttnCore(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const VerifyAttnView& v,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        if (!v.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, v.kC, v.vC, v.qHeads, v.kvHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
        }
        const std::size_t cr                                   = c.indexerCompressRatio;
        const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
        const std::expected<void, herald::types::APIError> ok6 = runner.matMat(dev, dev.bufBatchIdxKRaw, *v.idxKProj, dev.bufBatchMixed, posBatch.second);
        if (!ok6.has_value()) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ v.pool, v.ring, dev.bufBatchIdxKRaw, v.idxKNorm->id, posBatch.first, posBatch.second, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
        if (!ok5.has_value()) {
            return ok5;
        }
        if (posBatch.first + posBatch.second <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, v.kC, v.vC, v.qHeads, v.kvHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
        }
        const std::expected<void, herald::types::APIError> ok4 = runner.matMat(dev, dev.bufBatchIdxQ, *v.idxQProj, dev.bufBatchMixed, posBatch.second);
        if (!ok4.has_value()) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufBatchIdxQ, dev.bufBatchIdxQ, v.idxQNorm->id, c.indexerHeadCount, c.indexerKeyLength, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
        if (!ok3.has_value()) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, v.pool, posBatch.first, posBatch.second, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
        if (!ok2.has_value()) {
            return ok2;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse({ dev.bufBatchAttnOut, dev.bufBatchQ, v.kC, v.vC, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, v.qHeads, v.kvHeads, c.headDim, posBatch.second, attnScale, runner.m_options.kvCacheType }));
    }

    /// @brief Runs batched speculative full-attention sublayer for PP or TP (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttention(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard* sh,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const VerifyAttnView v                                 = resolveVerifyAttnView(runner, layer, sh);
        const std::expected<void, herald::types::APIError> ok9 = runner.matMat(dev, dev.bufBatchQFull, *v.wQ, dev.bufBatchMixed, posBatch.second);
        if (!ok9.has_value()) {
            return ok9;
        }
        const std::expected<void, herald::types::APIError> ok8 = runner.matMat(dev, dev.bufBatchK, *v.wK, dev.bufBatchMixed, posBatch.second);
        if (!ok8.has_value()) {
            return ok8;
        }
        const std::expected<void, herald::types::APIError> ok7 = runner.matMat(dev, dev.bufBatchV, *v.wV, dev.bufBatchMixed, posBatch.second);
        if (!ok7.has_value()) {
            return ok7;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, v.wQN->id, v.qHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
        if (!ok5.has_value()) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ v.kC, v.vC, dev.bufBatchK, dev.bufBatchV, v.wKN->id, v.kvHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps, runner.m_options.kvCacheType }));
        if (!ok4.has_value()) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = runVerifyAttnCore(runner, dev, v, posBatch);
        if (!ok3.has_value()) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, posBatch.second * v.qHeads * c.headDim));
        if (!ok2.has_value()) {
            return ok2;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, *v.wO, dev.bufBatchAttnOut, posBatch.second);
    }

    /// @brief Runs batched speculative recurrent step on one TP rank (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyRecurrentTp(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c        = runner.m_config;
        const std::size_t localValDim  = runner.m_tpLocalSsmV * c.ssmStateSize;
        const std::size_t localConvDim = runner.m_tpLocalSsmG * c.ssmStateSize * 2 + localValDim;
        const std::size_t stride       = localConvDim + localValDim;
        const std::span<const compute::BufferId> convSnaps(sh.convStateSnaps.data(), batch - 1);
        const std::span<const compute::BufferId> ssmSnaps(sh.ssmStateSnaps.data(), batch - 1);
        const VerifyRecurrentWeights rw { &sh.attnQkvGate, &sh.ssmBetaAlpha, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV };
        const std::expected<void, herald::types::APIError> proj = projectVerifyRecurrent(runner, dev, rw, batch);
        if (!proj.has_value()) {
            return proj;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatchSnap({ dev.bufBatchConvOut, sh.convState, dev.bufBatchQkvGate, sh.ssmConv1d.id, convSnaps, localConvDim, c.ssmConvKernel, batch, stride, 0 }));
        if (!ok5.has_value()) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, batch, runner.m_tpLocalSsmV * 2, runner.m_tpLocalSsmV, 0 }));
        if (!ok4.has_value()) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatchSnap({ dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, runner.m_tpLocalSsmV, c.ssmStateSize, batch }));
        if (!ok3.has_value()) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchQkvGate, sh.ssmNorm.id, batch * runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, localConvDim, stride, runner.m_tpLocalSsmV }));
        if (!ok2.has_value()) {
            return ok2;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, sh.ssmOut, dev.bufBatchGdnOut, batch);
    }

    /// @brief Runs optional DFlash2 tap and PLE verify step before a PP verify layer (`REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prepareVerifyLayerPp(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t il,
        std::span<const std::uint32_t> tokens,
        bool normReady)
    {
        LayerWeights& layer = runner.m_layers[il];
        if ((runner.m_dflash != nullptr) && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0)) {
            const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufBatchResHc, tokens.size());
            if (!t.has_value()) {
                return std::unexpected(t.error());
            }
        }
        if (layer.hasPle) {
            const std::expected<void, herald::types::APIError> ok = runVerifyPlePp(runner, dev, layer, tokens);
            if (!ok.has_value()) {
                return std::unexpected(ok.error());
            }
            return false;
        }
        return normReady;
    }

    /// @brief Runs the FFN and residual/norm fusion tail of one PP verify layer (`REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> finishVerifyLayerPp(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t il,
        std::size_t batch)
    {
        LayerWeights& layer                                    = runner.m_layers[il];
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
        if (!rn2.has_value()) {
            return std::unexpected(rn2.error());
        }
        const std::expected<void, herald::types::APIError> fm2 = runner.runHcMixPostNormBatch(dev, layer.hcFfnDownInject, layer.hcFfnUp, batch);
        if (!fm2.has_value()) {
            return std::unexpected(fm2.error());
        }
        const std::expected<void, herald::types::APIError> moe = runner.runMoeFfnBatch(dev, layer, batch);
        if (!moe.has_value()) {
            return std::unexpected(moe.error());
        }
        const bool fuseNext                                   = ((il + 1 < runner.m_layers.size()) && (runner.m_layers[il + 1].deviceIdx == layer.deviceIdx) && !runner.m_layers[il + 1].hasPle);
        const std::expected<void, herald::types::APIError> fu = fuseNext
            ? detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, runner.m_layers[il + 1].hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_layers[il + 1].hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }))
            : detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
        return fu.has_value() ? std::expected<bool, herald::types::APIError>(fuseNext) : std::unexpected(fu.error());
    }

    /// @brief Runs one PP speculative verify layer (`REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyLayerPp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool normReady)
    {
        LayerWeights& layer                                      = runner.m_layers[il];
        DeviceSlot& dev                                          = runner.m_devices[layer.deviceIdx];
        const std::size_t batch                                  = tokens.size();
        const std::expected<bool, herald::types::APIError> ready = prepareVerifyLayerPp(runner, dev, il, tokens, normReady);
        if (!ready.has_value()) {
            return ready;
        }
        const std::expected<void, herald::types::APIError> h = *ready
            ? runner.runHcMixPostNormBatch(dev, layer.hcAttnDownInject, layer.hcAttnUp, batch)
            : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { layer.hcAttnNormDev, layer.hcAttnNormElems, &layer.hcAttnDownInject, &layer.hcAttnUp }, batch);
        if (!h.has_value()) {
            return std::unexpected(h.error());
        }
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? runVerifyRecurrentPp(runner, dev, layer, batch)
            : runVerifyAttention(runner, dev, layer, nullptr, { startPos, batch });
        if (!sub.has_value()) {
            return std::unexpected(sub.error());
        }
        return finishVerifyLayerPp(runner, dev, il, batch);
    }

    /// @brief Runs on-device (when allocated) or host PLE batch step capturing rollback state (`REQ-020-02`, `REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyPlePp(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        std::span<const std::uint32_t> tokens)
    {
        if ((layer.pleConvRingDev != compute::invalidBufferId) && (layer.pleConvRingPrevDev != compute::invalidBufferId) && (layer.pleHistLen > 0U)) {
            const std::expected<void, herald::types::APIError> syncOk = runner.syncPleRingToDevice(dev, layer);
            if (!syncOk) {
                return syncOk;
            }
            const std::size_t ringBytes                           = layer.pleHistLen * static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
            layer.pleVerifySavedHead                              = layer.pleRingHead;
            const std::expected<void, herald::types::APIError> cp = detail::wrapCompute(dev.backend->copyBuffer(layer.pleConvRingPrevDev, layer.pleConvRingDev, ringBytes));
            if (!cp) {
                return cp;
            }
            return runner.runPleLayerBatchDevice(dev, layer, tokens, runner.m_tokHistory, false);
        }
        const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!d2) {
            return d2;
        }
        const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatch(dev, runner.m_hBatchResHc, layer, tokens, true);
        if (!p) {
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
        const Qwen4ExpConfig& c                               = runner.m_config;
        const bool broadcast                                  = (runner.m_outputHcNormElems == c.hiddenDim);
        const std::expected<void, herald::types::APIError> n2 = detail::wrapCompute(outDev.backend->groupedRmsNorm({ outDev.bufBatchHcIn, outDev.bufBatchResHc, runner.m_outputHcNormDev, batch * c.hcCount, c.hiddenDim, broadcast, c.rmsEps, c.hcCount }));
        if (!n2) {
            return n2;
        }
        const std::expected<void, herald::types::APIError> d2 = runner.matMat(outDev, outDev.bufBatchHcLo, runner.m_outputHcDown, outDev.bufBatchHcIn, batch);
        if (!d2) {
            return d2;
        }
        const std::expected<void, herald::types::APIError> a2 = detail::wrapCompute(outDev.backend->hcActivateLo(outDev.bufBatchHcLo, batch * c.hcLowRank, c.hcCount, 1));
        if (!a2) {
            return a2;
        }
        const std::expected<void, herald::types::APIError> u2 = runner.matMat(outDev, outDev.bufBatchHcGate, runner.m_outputHcUp, outDev.bufBatchHcLo, batch);
        if (!u2) {
            return u2;
        }
        const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(outDev.backend->hcCombineStreams({ outDev.bufBatchMixed, outDev.bufBatchHcIn, outDev.bufBatchHcGate, c.hcCount, c.hiddenDim, batch }));
        if (!cs) {
            return cs;
        }
        const std::expected<void, herald::types::APIError> lm = runner.matMat(outDev, outDev.bufVerifyLogits, runner.m_lmHead, outDev.bufBatchMixed, batch);
        if (lm) {
            (void)outDev.backend->flush();
        }
        return lm;
    }

    /// @brief Runs optional rank-0 PLE verify step and broadcasts updated residual to TP ranks (`REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyPleAndBroadcastTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        std::span<const std::uint32_t> tokens,
        bool normReady)
    {
        if (!layer.hasPle) {
            return normReady;
        }
        DeviceSlot& devPle                                     = runner.m_devices[runner.m_pleDeviceIdx];
        const std::expected<void, herald::types::APIError> ok2 = runVerifyPlePp(runner, devPle, layer, tokens);
        if (!ok2) {
            return std::unexpected(ok2.error());
        }
        const bool hasDevRing = (layer.pleConvRingDev != compute::invalidBufferId) && (layer.pleConvRingPrevDev != compute::invalidBufferId) && (layer.pleHistLen > 0U);
        if (hasDevRing) {
            const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(devPle.backend->download(devPle.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
            if (!dl) {
                return std::unexpected(dl.error());
            }
        }
        const std::expected<void, herald::types::APIError> b = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            if (hasDevRing && (r == runner.m_pleDeviceIdx)) {
                return { };
            }
            return detail::wrapCompute(runner.m_devices[r].backend->uploadAsync(runner.m_devices[r].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
        });
        return b ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(b.error());
    }

    /// @brief Returns `true` when TP verify all-reduce should use FP16 wire staging (`REQ-019-06`, `REQ-020-02`).
    [[nodiscard]] static bool useVerifyFp16AllReduce(const Qwen4ExpModelRunner& runner, std::size_t batch) noexcept
    {
        return (batch >= 16U)
            && (runner.m_devices[0].backend->info().kind != compute::BackendKind::CpuReference)
            && (runner.m_devices[0].bufBatchAllReduceF16 != compute::invalidBufferId);
    }

    /// @brief Ensures persistent TP verify staging vectors hold at least `count` elements (`REQ-019-06`, `REQ-020-02`).
    static void ensureVerifyTpStaging(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16)
    {
        if (useF16) {
            for (std::size_t r = 0U; r < runner.m_tpSize; ++r) {
                runner.m_hTpPartialsF16[r].resize(std::max(runner.m_hTpPartialsF16[r].size(), count));
            }
            runner.m_hTpReducedF16.resize(std::max(runner.m_hTpReducedF16.size(), count));
            return;
        }
        for (std::size_t r = 0U; r < runner.m_tpSize; ++r) {
            runner.m_hTpPartials[r].resize(std::max(runner.m_hTpPartials[r].size(), count));
        }
        runner.m_hTpReduced.resize(std::max(runner.m_hTpReduced.size(), count));
    }

    /// @brief Downloads one rank's verify `bufBatchBlockOut` partial into host staging (`REQ-019-06`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> downloadVerifyPartial(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t rank,
        std::size_t count,
        bool useF16) noexcept
    {
        if (useF16) {
            const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f32ToF16(dev.bufBatchAllReduceF16, dev.bufBatchBlockOut, count));
            if (!c) {
                return c;
            }
            if (runner.m_tpSize == 2U) {
                // Round local partial identically through IEEE binary16 before on-device peer sum.
                const std::expected<void, herald::types::APIError> rt = detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count));
                if (!rt) {
                    return rt;
                }
            }
            return detail::wrapCompute(dev.backend->download(dev.bufBatchAllReduceF16, std::as_writable_bytes(std::span(runner.m_hTpPartialsF16[rank].data(), count))));
        }
        return detail::wrapCompute(dev.backend->download(dev.bufBatchBlockOut, std::as_writable_bytes(std::span(runner.m_hTpPartials[rank].data(), count))));
    }

    /// @brief Uploads peer partial or reduced verify `blockOut` into `dev` asynchronously (`REQ-019-06`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> uploadVerifyReducedAsync(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t rank,
        std::size_t count,
        bool useF16) noexcept
    {
        if (runner.m_tpSize == 2U) {
            const std::size_t peer = 1U - rank;
            if (useF16) {
                const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpPartialsF16[peer].data(), count))));
                if (!u) {
                    return u;
                }
                const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchMixed, dev.bufBatchAllReduceF16, count));
                return c ? detail::wrapCompute(dev.backend->add(dev.bufBatchBlockOut, dev.bufBatchBlockOut, dev.bufBatchMixed, count)) : c;
            }
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchMixed, std::as_bytes(std::span(runner.m_hTpPartials[peer].data(), count))));
            return u ? detail::wrapCompute(dev.backend->add(dev.bufBatchBlockOut, dev.bufBatchBlockOut, dev.bufBatchMixed, count)) : u;
        }
        if (useF16) {
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpReducedF16.data(), count))));
            if (!u) {
                return u;
            }
            return detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count));
        }
        return detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchBlockOut, std::as_bytes(std::span(runner.m_hTpReduced.data(), count))));
    }

    /// @brief Reduces host verify partials into persistent reduced staging (`REQ-019-06`, `REQ-020-02`).
    static void reduceVerifyPartials(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) noexcept
    {
        if (runner.m_tpSize == 2U) {
            return;
        }
        if (useF16) {
            std::uint16_t* dst = runner.m_hTpReducedF16.data();
            for (std::size_t i = 0U; i < count; ++i) {
                float sum = 0.0F;
                for (std::size_t r = 0U; r < runner.m_tpSize; ++r) {
                    sum += gguf::fp16ToFloat32(runner.m_hTpPartialsF16[r][i]);
                }
                dst[i] = gguf::float32ToFp16(sum);
            }
            return;
        }
        float* dst = runner.m_hTpReduced.data();
        std::memcpy(dst, runner.m_hTpPartials[0].data(), count * sizeof(float));
        for (std::size_t r = 1U; r < runner.m_tpSize; ++r) {
            const float* src = runner.m_hTpPartials[r].data();
            for (std::size_t i = 0U; i < count; ++i) {
                dst[i] += src[i];
            }
        }
    }

    /// @brief Context bundle for TP speculative verify barrier helpers (`REQ-019-06`, `REQ-020-02`).
    struct VerifyLayerCtx {
        std::size_t il { 0U };
        std::span<const std::uint32_t> tokens { };
        std::size_t startPos { 0U };
        bool normReady { false };
        bool pendingFfn { false };
        bool useF16 { false };
    };

    /// @brief Flushes pending FFN residual and runs optional PLE step before a TP verify layer (`REQ-019-06`, `REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prepareVerifyPleTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        std::span<const std::uint32_t> tokens,
        bool pendingFfn,
        bool useF16)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = tokens.size();
        const std::size_t count = batch * c.hiddenDim;
        if (pendingFfn) {
            const std::expected<void, herald::types::APIError> fl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev                                      = runner.m_devices[r];
                const std::expected<void, herald::types::APIError> u = uploadVerifyReducedAsync(runner, dev, r, count, useF16);
                return u ? detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch })) : u;
            });
            if (!fl) {
                return std::unexpected(fl.error());
            }
        }
        return runVerifyPleAndBroadcastTp(runner, layer, tokens, false);
    }

    /// @brief Returns `true` when TP rank `r` should record a DFlash2 tap for layer `il` (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static bool shouldTapDflashVerify(
        const Qwen4ExpModelRunner& runner,
        std::size_t rank,
        std::size_t il) noexcept
    {
        return (rank == runner.m_dflashDeviceIdx) && (runner.m_dflash != nullptr)
            && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0);
    }

    /// @brief Runs the attention barrier of one TP speculative verify layer (`REQ-019-06`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyAttnBarrierTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        const VerifyLayerCtx& ctx)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = ctx.tokens.size();
        const std::size_t count = batch * c.hiddenDim;
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            LayerShard& sh  = layer.shards[r];
            bool localNorm  = ctx.normReady;
            if (ctx.pendingFfn) {
                const std::expected<void, herald::types::APIError> u = uploadVerifyReducedAsync(runner, dev, r, count, ctx.useF16);
                if (!u) {
                    return u;
                }
                const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
                if (!rn) {
                    return rn;
                }
                localNorm = true;
            }
            if (shouldTapDflashVerify(runner, r, ctx.il)) {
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
                ? runVerifyRecurrentTp(runner, dev, sh, batch)
                : runVerifyAttention(runner, dev, layer, &sh, { ctx.startPos, batch });
            return sub ? downloadVerifyPartial(runner, dev, r, count, ctx.useF16) : sub;
        });
    }

    /// @brief Runs the FFN barrier of one TP speculative verify layer (`REQ-019-06`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runVerifyFfnBarrierTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        const VerifyLayerCtx& ctx)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = ctx.tokens.size();
        const std::size_t count = batch * c.hiddenDim;
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                      = runner.m_devices[r];
            LayerShard& sh                                       = layer.shards[r];
            const std::expected<void, herald::types::APIError> u = uploadVerifyReducedAsync(runner, dev, r, count, ctx.useF16);
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
            if (!rn2) {
                return rn2;
            }
            const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch);
            if (!fm) {
                return fm;
            }
            const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, layer, sh, batch);
            return m ? downloadVerifyPartial(runner, dev, r, count, ctx.useF16) : m;
        });
    }

    /// @brief Runs one TP speculative verify layer with 2 `parallelDevices` barriers (`REQ-019-06`, `REQ-020-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runVerifyLayerTp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool pendingFfn)
    {
        LayerWeights& layer     = runner.m_layers[il];
        const std::size_t count = tokens.size() * runner.m_config.hiddenDim;
        const bool useF16       = useVerifyFp16AllReduce(runner, tokens.size());
        bool normReady          = false;
        if (layer.hasPle) {
            const std::expected<bool, herald::types::APIError> ready = prepareVerifyPleTp(runner, layer, tokens, pendingFfn, useF16);
            if (!ready.has_value()) {
                return ready;
            }
            normReady  = *ready;
            pendingFfn = false;
        }
        ensureVerifyTpStaging(runner, count, useF16);
        const VerifyLayerCtx ctx { il, tokens, startPos, normReady, pendingFfn, useF16 };
        const std::expected<void, herald::types::APIError> s1 = runVerifyAttnBarrierTp(runner, layer, ctx);
        if (!s1) {
            return std::unexpected(s1.error());
        }
        reduceVerifyPartials(runner, count, useF16);
        const std::expected<void, herald::types::APIError> s2 = runVerifyFfnBarrierTp(runner, layer, ctx);
        if (!s2) {
            return std::unexpected(s2.error());
        }
        reduceVerifyPartials(runner, count, useF16);
        return true;
    }

    /// @brief Computes batched output logits across TP ranks for speculative verify (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> computeVerifyLogitsTp(
        Qwen4ExpModelRunner& runner,
        std::size_t batch,
        bool pendingFfn)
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

    /// @brief Resolved MTP projection weights for PP or TP execution (`REQ-019-01`, `REQ-020-02`).
    struct MtpProjView {
        const LayerShard* sh { nullptr };
        compute::BufferId eNormW { compute::invalidBufferId };
        compute::BufferId hNormW { compute::invalidBufferId };
        const DeviceWeight* ehProjW { nullptr };
        HeadCounts heads { 0, 0 };
    };

    /// @brief Selects PP or TP projection weights and head counts for an MTP rank (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static MtpProjView resolveMtpProjView(const Qwen4ExpModelRunner& runner, const MtpBlock& mtp, std::size_t rank) noexcept
    {
        if (runner.m_tensorParallel) {
            return MtpProjView { &mtp.layer.shards[rank], mtp.eNormShards[rank], mtp.hNormShards[rank], &mtp.ehProjShards[rank], { runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads } };
        }
        return MtpProjView { nullptr, mtp.eNormDev, mtp.hNormDev, &mtp.ehProj, { runner.m_config.numQHeads, runner.m_config.numKVHeads } };
    }

    /// @brief Runs single-token MTP attention block on one device or TP shard (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleAttn(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const MtpBlock& mtp,
        std::size_t rank,
        const MtpArgsAndEmb& ctx) noexcept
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

    /// @brief Bundle for MTP core attention parameters (`REQ-019-01`, `REQ-020-02`).
    struct MtpCorePos {
        HeadCounts heads;
        std::size_t kvPos { 0 };
        std::size_t ropePos { 0 };
        std::size_t batch { 1 };
    };

    /// @brief Runs single-token MTP HC mix + QKV projection (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectMtpSingleQkv(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const VerifyAttnView& v,
        const LayerWeights& layer,
        const LayerShard* sh) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleCore(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard* sh,
        const MtpCorePos& pos) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchAttn(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const MtpBlock& mtp,
        std::size_t rank,
        const MtpArgsAndEmb& ctx) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectMtpBatchQkv(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const VerifyAttnView& v,
        const Qwen4ExpModelRunner::HcMixWeights& mixW,
        std::size_t batch) noexcept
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
    [[nodiscard]] static Qwen4ExpModelRunner::HcMixWeights resolveMtpMixWeights(const LayerWeights& layer, const LayerShard* sh) noexcept
    {
        if (sh != nullptr) {
            return Qwen4ExpModelRunner::HcMixWeights { sh->hcAttnNormDev, sh->hcAttnNormElems, &sh->hcAttnDownInject, &sh->hcAttnUp };
        }
        return Qwen4ExpModelRunner::HcMixWeights { layer.hcAttnNormDev, layer.hcAttnNormElems, &layer.hcAttnDownInject, &layer.hcAttnUp };
    }

    /// @brief Runs batched MTP HC mix + QKV + RoPE + KV append + attention (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchCore(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard* sh,
        const MtpCorePos& pos) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleTail(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        bool computeLogits)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> finishMtpSingleTailTp(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        std::size_t hcBytes,
        bool computeLogits)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpSingleTailTp(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        std::size_t hcBytes,
        bool computeLogits)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchTail(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        std::size_t batch,
        bool computeLogits)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocPlePrevRings(Qwen4ExpModelRunner& runner) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> restorePleLayerOnDevice(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        std::size_t accepted) noexcept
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocTpVerifyLogitBuffers(Qwen4ExpModelRunner& runner)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocAllSpecSnapshots(
        Qwen4ExpModelRunner& runner,
        ConvSsmBytes bytes,
        std::size_t neededSnaps)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> allocTpSpecLayerSnaps(
        Qwen4ExpModelRunner& runner,
        ConvSsmBytes bytes,
        std::size_t neededSnaps)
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
    [[nodiscard]] static std::expected<void, herald::types::APIError> restoreRecurrentSpecSnaps(
        Qwen4ExpModelRunner& runner,
        std::size_t accepted,
        ConvSsmBytes bytes) noexcept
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

    /// @brief Ensures batch scratch buffers exist on all active PP devices (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> ensurePpBatchBuffers(Qwen4ExpModelRunner& runner) noexcept
    {
        for (std::size_t d = 0; d < runner.m_devices.size(); ++d) {
            if ((runner.m_perDeviceLayerCounts[d] == 0) && (d != runner.m_outputDeviceIdx)) {
                continue;
            }
            const bool needsPle                                   = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) { return (layer.deviceIdx == d) && layer.hasPle; });
            const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[d], needsPle);
            if (!ok) {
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
            const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[r], false);
            if (!ok) {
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
        return (batch < 2) || (batch > Qwen4ExpModelRunner::kMaxSpecBatch);
    }

    /// @brief Runs all PP speculative verify layers returning final device index (`REQ-020-02`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> runAllVerifyLayersPp(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        std::size_t curDev)
    {
        bool normReady          = false;
        std::size_t layersOnDev = 0U;
        for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
            if (runner.m_layers[il].deviceIdx != curDev) {
                const std::expected<void, herald::types::APIError> tr = transferBatchResidual(runner, curDev, runner.m_layers[il].deviceIdx);
                if (!tr) {
                    return std::unexpected(tr.error());
                }
                curDev      = runner.m_layers[il].deviceIdx;
                normReady   = false;
                layersOnDev = 0U;
            }
            const std::expected<bool, herald::types::APIError> next = runVerifyLayerPp(runner, il, tokens, startPos, normReady);
            if (!next) {
                return std::unexpected(next.error());
            }
            if ((layersOnDev == 0U) || ((layersOnDev % 4U) == 0U)) {
                (void)runner.m_devices[curDev].backend->flush();
            }
            ++layersOnDev;
            normReady = *next;
        }
        return curDev;
    }

    /// @brief Runs TP batched MTP residual slice copy and optional head projection (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finishMtpBatchTailTp(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        PosBatch offBatch,
        bool computeLogits)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
        const std::size_t batch = offBatch.second;
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                       = runner.m_devices[r];
            const std::expected<void, herald::types::APIError> e4 = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
            if (!e4.has_value()) {
                return e4;
            }
            const std::expected<void, herald::types::APIError> e3 = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, offBatch.first, hcDim));
            if (!e3.has_value()) {
                return e3;
            }
            if (computeLogits) {
                const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->copyBuffer(dev.bufResHc, dev.bufMtpChainHidden, hcDim * sizeof(float)));
                if (!e2.has_value()) {
                    return e2;
                }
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

    /// @brief Runs TP batched MTP FFN + all-reduce + optional logits (`REQ-019-01`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpBatchTailTp(
        Qwen4ExpModelRunner& runner,
        MtpBlock& mtp,
        PosBatch offBatch,
        bool computeLogits)
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::size_t batch                                = offBatch.second;
        const std::expected<void, herald::types::APIError> ar3 = runner.allReduceBlockOut(batch);
        if (!ar3.has_value()) {
            return ar3;
        }
        const std::expected<void, herald::types::APIError> ffn = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                       = runner.m_devices[r];
            const LayerShard& sh                                  = mtp.layer.shards[r];
            const std::expected<void, herald::types::APIError> e2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
            if (!e2.has_value()) {
                return e2;
            }
            const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch);
            if (!h.has_value()) {
                return h;
            }
            const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, mtp.layer, sh, batch);
            return m.has_value() ? detail::wrapCompute(dev.backend->flush()) : m;
        });
        if (!ffn.has_value()) {
            return ffn;
        }
        const std::expected<void, herald::types::APIError> ar2 = runner.allReduceBlockOut(batch);
        if (!ar2.has_value()) {
            return ar2;
        }
        return finishMtpBatchTailTp(runner, mtp, offBatch, computeLogits);
    }

    /// @brief Ensures KV cache capacity and right-sized speculative snapshots before verify (`REQ-019-03`, `REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> prepareVerifyKvAndSnaps(
        Qwen4ExpModelRunner& runner,
        std::size_t startPos,
        std::size_t batch) noexcept
    {
        const std::expected<void, herald::types::APIError> kv = runner.ensureKvCapacity(startPos + batch);
        if (!kv) {
            return kv;
        }
        const std::size_t minSnaps = (runner.m_config.expertCount >= 64U) ? 3U : (Qwen4ExpModelRunner::kMaxSpecBatch - 1U);
        return runner.ensureSpecBuffers(std::max(batch - 1U, minSnaps));
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureSpecBuffers(std::size_t neededSnaps) noexcept
{
    const std::size_t target = std::clamp<std::size_t>(neededSnaps, 1U, kMaxSpecBatch - 1U);
    if (m_specSnapCount >= target) {
        return { };
    }
    const ConvSsmBytes bytes                              = SpecOps::computeRecurrentBytes(*this);
    const std::expected<void, herald::types::APIError> ok = SpecOps::allocAllSpecSnapshots(*this, bytes, target);
    if (!ok) {
        return ok;
    }
    m_specSnapCount = target;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::restoreSpecStep(
    std::size_t accepted,
    std::size_t batch) noexcept
{
    if ((accepted >= m_specSnapCount) || (batch < 2)) {
        return std::unexpected(detail::runnerError("Invalid speculative rollback index", "invalid_rollback"));
    }
    const ConvSsmBytes bytes                              = SpecOps::computeRecurrentBytes(*this);
    const std::expected<void, herald::types::APIError> ok = SpecOps::restoreRecurrentSpecSnaps(*this, accepted, bytes);
    if (!ok) {
        return ok;
    }
    for (LayerWeights& layer : m_layers) {
        if (!layer.hasPle) {
            continue;
        }
        if (layer.pleRingOnDevice && (layer.pleConvRingPrevDev != compute::invalidBufferId) && (layer.pleHistLen > 0U)) {
            const std::expected<void, herald::types::APIError> rb = SpecOps::restorePleLayerOnDevice(*this, layer, accepted);
            if (!rb) {
                return rb;
            }
        } else if (accepted < layer.pleConvHistorySnaps.size()) {
            layer.pleConvHistory  = layer.pleConvHistorySnaps[accepted];
            layer.pleRingOnDevice = false;
            layer.pleRingHead     = 0;
        } else {
            // Layer has no captured PLE rollback state.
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
    const std::expected<void, herald::types::APIError> prep = SpecOps::prepareVerifyKvAndSnaps(*this, startPos, batch);
    if (!prep) {
        return prep;
    }
    const std::expected<void, herald::types::APIError> bb2 = SpecOps::ensurePpBatchBuffers(*this);
    if (!bb2) {
        return bb2;
    }
    const std::expected<void, herald::types::APIError> em2 = SpecOps::embedBatchTokens(*this, tokens);
    if (!em2) {
        return em2;
    }
    const std::size_t initDev                             = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    const std::expected<void, herald::types::APIError> up = detail::wrapCompute(m_devices[initDev].backend->upload(m_devices[initDev].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))));
    if (!up) {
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
        const std::expected<void, herald::types::APIError> tr = SpecOps::transferBatchResidual(*this, *endDev, m_outputDeviceIdx);
        if (!tr) {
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
    const std::expected<void, herald::types::APIError> prep = SpecOps::prepareVerifyKvAndSnaps(*this, startPos, batch);
    if (!prep) {
        return prep;
    }
    for (std::size_t r = 0; r < m_tpSize; ++r) {
        const bool needsPle                                   = (r == m_pleDeviceIdx) && std::any_of(m_layers.begin(), m_layers.end(), [](const LayerWeights& layer) { return layer.hasPle; });
        const std::expected<void, herald::types::APIError> ok = ensureBatchBuffers(m_devices[r], needsPle);
        if (!ok) {
            return ok;
        }
    }
    const std::expected<void, herald::types::APIError> em2 = SpecOps::embedBatchTokens(*this, tokens);
    if (!em2) {
        return em2;
    }
    const std::expected<void, herald::types::APIError> up = parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(m_devices[r].backend->uploadAsync(m_devices[r].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc)))); });
    if (!up) {
        return up;
    }
    bool pendingFfn = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = SpecOps::runVerifyLayerTp(*this, il, tokens, startPos, pendingFfn);
        if (!next) {
            return std::unexpected(next.error());
        }
        pendingFfn = *next;
    }
    for (const std::uint32_t tok : tokens) {
        m_tokHistory.push_back(tok);
    }
    return SpecOps::computeVerifyLogitsTp(*this, batch, pendingFfn);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardMtpToken(
    std::uint32_t tokenId,
    compute::BufferId hBuf,
    std::size_t kvPos,
    std::size_t ropePos,
    bool computeLogits)
{
    (void)hBuf;
    return this->runMtpForward(MtpForwardArgs { std::span(&tokenId, 1), false, false, kvPos, ropePos, computeLogits });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardMtpBatch(
    std::span<const std::uint32_t> tokens,
    compute::BufferId hBuf,
    std::size_t kvPosStart,
    std::size_t ropePosStart,
    bool computeLogits)
{
    (void)hBuf;
    return this->runMtpForward(MtpForwardArgs { tokens, true, false, kvPosStart, ropePosStart, computeLogits });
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
    const std::expected<void, herald::types::APIError> em2 = SpecOps::embedMtpTokens(*this, args.tokens, embHost);
    if (!em2) {
        return em2;
    }
    const SpecOps::MtpArgsAndEmb ctx { &args, &embHost };
    if (batch == 1) {
        const std::expected<void, herald::types::APIError> attn = m_tensorParallel
            ? parallelDevices([&](std::size_t r) { return SpecOps::runMtpSingleAttn(*this, m_devices[r], *m_mtp, r, ctx); })
            : SpecOps::runMtpSingleAttn(*this, m_devices[m_mtp->layer.deviceIdx], *m_mtp, 0, ctx);
        return attn ? SpecOps::runMtpSingleTail(*this, *m_mtp, args.computeLogits) : attn;
    }
    const std::expected<void, herald::types::APIError> bb = SpecOps::ensureMtpBatchBuffers(*this);
    if (!bb) {
        return bb;
    }
    const std::expected<void, herald::types::APIError> attn = m_tensorParallel
        ? parallelDevices([&](std::size_t r) { return SpecOps::runMtpBatchAttn(*this, m_devices[r], *m_mtp, r, ctx); })
        : SpecOps::runMtpBatchAttn(*this, m_devices[m_mtp->layer.deviceIdx], *m_mtp, 0, ctx);
    return attn ? SpecOps::runMtpBatchTail(*this, *m_mtp, batch, args.computeLogits) : attn;
}

} // namespace herald::runner
