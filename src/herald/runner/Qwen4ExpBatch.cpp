// REQ-019-05, REQ-008, REQ-019-01.
#include "BatchOps.hpp"

namespace herald::runner {

namespace {

    /// @brief Attempts fused `F16` hyper-connection up-projection and stream combination (`REQ-019-40`).
    /// @param[in,out] backend Compute backend owning the batch hyper-connection buffers.
    /// @param[in] upType Tensor type of the hyper-connection up-projection weight.
    /// @param[in] params Dimensions and buffer IDs for `hcUpCombine`.
    /// @return `true` on fused completion, `false` when skipped or `NotSupported`, or an `APIError`.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-40
    [[nodiscard]] std::expected<bool, herald::types::APIError> tryHcUpCombineBatchF16(
        compute::Backend& backend,
        gguf::TensorType upType,
        const compute::HcUpCombineParams& params) noexcept
    {
        if ((params.batch >= 16U) || (upType != gguf::TensorType::F16)) {
            return false;
        }
        const std::expected<void, compute::ErrorCode> fr = backend.hcUpCombine(params);
        if (fr.has_value()) {
            return true;
        }
        if (fr.error() == compute::ErrorCode::NotSupported) {
            return false;
        }
        return std::unexpected(detail::wrapCompute(fr).error());
    }

    /// @brief Attempts fused `Q8_0` hyper-connection up-projection and stream combination (`REQ-019-05`).
    /// @param[in,out] backend Compute backend owning the batch hyper-connection buffers.
    /// @param[in] upType Tensor type of the hyper-connection up-projection weight.
    /// @param[in] params Dimensions and buffer IDs for `hcUpCombineQ80`.
    /// @return `true` on fused completion, `false` when skipped or `NotSupported`, or an `APIError`.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-05
    [[nodiscard]] std::expected<bool, herald::types::APIError> tryHcUpCombineBatchQ80(
        compute::Backend& backend,
        gguf::TensorType upType,
        const compute::HcUpCombineQ80Params& params) noexcept
    {
        // REQ-019-05: the gfx1200 fused kernel rereads all up weights per token.
        // From 16 rows the Q8_0 WMMA path can reuse each tile across tokens.
        const bool useTiled = (params.batch >= 16U) && ((params.loDim % 64U) == 0U) && (backend.info().kernelProfile == "amd/gfx1200");
        if (useTiled || (upType != gguf::TensorType::Q8_0) || ((params.loDim % 32U) != 0U)) {
            return false;
        }
        const std::expected<void, compute::ErrorCode> fr = backend.hcUpCombineQ80(params);
        if (fr.has_value()) {
            return true;
        }
        if (fr.error() == compute::ErrorCode::NotSupported) {
            return false;
        }
        return std::unexpected(detail::wrapCompute(fr).error());
    }

} // namespace

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::matMat(
    DeviceSlot& dev,
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId mat,
    std::size_t batch) const noexcept
{
    if (batch == 1) {
        return matVec(dev, dst, w, mat);
    }
    const MatMatCall call { dst, w.id, w.type, w.rows, w.cols, mat, batch };
    std::expected<void, compute::ErrorCode> res = dispatchMatMatBase(*dev.backend, call);
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        res = dispatchMatMatKQuant(*dev.backend, call);
    }
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        return std::unexpected(detail::runnerError("Unsupported device matMat weight type", "unsupported_type"));
    }
    return detail::wrapCompute(res, "matmat_failed");
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureBatchBuffers(
    DeviceSlot& dev,
    bool needsPle) const noexcept
{
    if (dev.batchAllocated) {
        return { };
    }
    const BatchOps::BatchBufDims dims = BatchOps::computeBatchDims(*this);
    const bool needsMoeUp             = BatchOps::deviceNeedsBatchMoeUp(*this, dev);
    const bool needsFusedQkvGate      = BatchOps::deviceNeedsFusedQkvGate(*this, dev);
    if (!BatchOps::allocCoreBatchBufs(m_config, dev, dims, needsMoeUp)
        || !BatchOps::allocLayerBatchBufs(dev, dims, needsFusedQkvGate)
        || !BatchOps::allocAuxBatchBufs(*this, dev, dims, needsPle)) {
        return std::unexpected(detail::runnerError("Failed to allocate batched prefill scratch buffers", "alloc_failed"));
    }
    dev.batchAllocated = true;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixPostNormBatch(
    DeviceSlot& dev,
    const DeviceWeight& downInject,
    const DeviceWeight& up,
    std::size_t batch) const noexcept
{
    const std::expected<void, herald::types::APIError> ok2 = this->matMat(dev, dev.bufBatchHcLo, downInject, dev.bufBatchHcIn, batch);
    if (!ok2) {
        return ok2;
    }
    const std::expected<bool, herald::types::APIError> q80Fused = tryHcUpCombineBatchQ80(
        *dev.backend, up.type, { dev.bufBatchMixed, dev.bufBatchHcIn, up.id, dev.bufBatchHcLo, m_config.hcCount, m_config.hiddenDim, m_config.hcLowRank, batch });
    if (!q80Fused) {
        return std::unexpected(q80Fused.error());
    }
    if (*q80Fused) {
        return { };
    }
    const std::expected<void, herald::types::APIError> act2 = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufBatchHcLo, m_config.hcLowRank, m_config.hcCount, batch, dev.bufBatchHcLoOnly));
    if (!act2) {
        return act2;
    }
    // REQ-019-40: small-batch FP16 hyper-connection fusion avoids re-materialising gates before combine.
    const std::expected<bool, herald::types::APIError> f16Fused = tryHcUpCombineBatchF16(
        *dev.backend, up.type, { dev.bufBatchMixed, dev.bufBatchHcIn, up.id, dev.bufBatchHcLoOnly, m_config.hcCount, m_config.hiddenDim, m_config.hcLowRank, m_config.hcLowRank, batch });
    if (!f16Fused) {
        return std::unexpected(f16Fused.error());
    }
    if (*f16Fused) {
        return { };
    }
    const std::expected<void, herald::types::APIError> u = matMat(dev, dev.bufBatchHcGate, up, dev.bufBatchHcLoOnly, batch);
    if (!u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->hcCombineStreams({ dev.bufBatchMixed, dev.bufBatchHcIn, dev.bufBatchHcGate, m_config.hcCount, m_config.hiddenDim, batch }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixBatch(
    DeviceSlot& dev,
    const HcMixWeights& weights,
    std::size_t batch) const noexcept
{
    const std::size_t hc                                 = m_config.hcCount;
    const std::size_t h                                  = m_config.hiddenDim;
    const bool broadcast                                 = (weights.normElems == h);
    const std::expected<void, herald::types::APIError> n = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufBatchHcIn, dev.bufBatchResHc, weights.normWeightDev, batch * hc, h, broadcast, m_config.rmsEps, hc }));
    if (!n) {
        return n;
    }
    return this->runHcMixPostNormBatch(dev, *weights.downInject, *weights.up, batch);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::syncPleRingToHost(DeviceSlot& dev, LayerWeights& layer) const
{
    if (!layer.pleRingOnDevice || (layer.pleConvRingDev == compute::invalidBufferId) || (layer.pleHistLen == 0)) {
        return { };
    }
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    std::vector<float> raw(layer.pleHistLen * hcDim);
    const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev.backend->download(layer.pleConvRingDev, std::as_writable_bytes(std::span(raw))));
    if (!d) {
        return d;
    }
    layer.pleConvHistory.resize(layer.pleHistLen * hcDim);
    for (std::size_t k = 0; k < layer.pleHistLen; ++k) {
        const std::size_t phys = (layer.pleRingHead + k) % layer.pleHistLen;
        std::memcpy(layer.pleConvHistory.data() + k * hcDim, raw.data() + phys * hcDim, hcDim * sizeof(float));
    }
    layer.pleRingOnDevice = false;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::syncPleRingToDevice(DeviceSlot& dev, LayerWeights& layer) const noexcept
{
    if (layer.pleRingOnDevice || (layer.pleConvRingDev == compute::invalidBufferId) || (layer.pleHistLen == 0)) {
        return { };
    }
    const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(layer.pleConvRingDev, std::as_bytes(std::span(layer.pleConvHistory))));
    if (!u) {
        return u;
    }
    layer.pleRingHead     = 0;
    layer.pleRingOnDevice = true;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::preparePleEmbeddingHost(std::uint32_t tokenId) noexcept
{
    const std::span<const std::uint32_t> tokSpan(&tokenId, 1);
    const std::array<std::uint64_t, 8> ctx = buildBatchPleContext(m_tokHistory, tokSpan, 0, m_config.pleNgramSize, m_config.pleEosTokenId);
    return BatchOps::gatherPleRow(*this, ctx, m_hPleEmb.data());
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayerDevice(
    DeviceSlot& dev,
    LayerWeights& layer,
    std::uint32_t tokenId,
    bool pleEmbPreUploaded)
{
    const std::expected<void, herald::types::APIError> s2 = syncPleRingToDevice(dev, layer);
    if (!s2) {
        return s2;
    }
    if (!pleEmbPreUploaded) {
        const std::expected<void, herald::types::APIError> p2 = preparePleEmbeddingHost(tokenId);
        if (!p2) {
            return p2;
        }
        // REQ-019-31. OpenCL 1.2 §5.2.2 orders the staged write before both projections.
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadStaged(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb))));
        if (!u) {
            return u;
        }
    }
    const std::size_t hc                                  = m_config.hcCount;
    const std::size_t h                                   = m_config.hiddenDim;
    const std::expected<void, herald::types::APIError> k2 = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb);
    if (!k2) {
        return k2;
    }
    const std::expected<void, herald::types::APIError> v2 = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb);
    if (!v2) {
        return v2;
    }
    const std::expected<void, herald::types::APIError> ng2 = detail::wrapCompute(dev.backend->pleNormGate({ dev.bufPleGated, dev.bufResHc, dev.bufPleKey, dev.bufPleVal, layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, 1, m_config.rmsEps }));
    if (!ng2) {
        return ng2;
    }
    const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufPleConvIn, dev.bufPleGated, layer.pleNormConvDev, hc, h, false, m_config.rmsEps, hc }));
    if (!rn2) {
        return rn2;
    }
    const std::expected<void, herald::types::APIError> cv = detail::wrapCompute(dev.backend->pleCircularConv1dAdd({ dev.bufResHc, dev.bufPleGated, dev.bufPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev, hc * h, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, 1 }));
    if (!cv) {
        return cv;
    }
    layer.pleRingHead = (layer.pleRingHead + 1) % layer.pleHistLen;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::preparePleEmbeddingBatchHost(
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> priorHistory,
    std::vector<float>& outEmb)
{
    const std::size_t batch       = tokens.size();
    const std::size_t pleTotalDim = m_config.pleHeadOffsets.size() * m_config.pleEmbedDim;
    if ((batch == 0) || (pleTotalDim == 0)) {
        return { };
    }
    outEmb.resize(batch * pleTotalDim);
    // REQ-019-32, REQ-019-39: deduplicate identical n-gram contexts across ram, mmap, and pread modes.
    const PleSources sources = (batch >= 2U) ? planPleReuse(priorHistory, tokens, m_config.pleNgramSize, m_config.pleEosTokenId) : PleSources { };
    std::atomic<bool> failed { false };
    std::expected<void, herald::types::APIError> firstErr;
    const std::function<void(std::size_t)> fillRow = [&](std::size_t t) {
        if ((t < sources.size()) && (sources[t] != 0U)) {
            return;
        }
        const std::array<std::uint64_t, 8> ctx               = buildBatchPleContext(priorHistory, tokens, t, m_config.pleNgramSize, m_config.pleEosTokenId);
        const std::expected<void, herald::types::APIError> r = BatchOps::gatherPleRow(*this, ctx, outEmb.data() + t * pleTotalDim);
        if (!r && !failed.exchange(true, std::memory_order_relaxed)) {
            firstErr = std::unexpected(r.error());
        }
    };
    constexpr std::size_t kMinPleParallelPread = 2U;
    constexpr std::size_t kMinPleParallelMmap  = 32U;
    const std::size_t minParallel              = m_pleUsePread ? kMinPleParallelPread : kMinPleParallelMmap;
    if (batch >= minParallel) {
        m_expertPool.parallelFor(batch, fillRow);
    } else {
        for (std::size_t t = 0; t < batch; ++t) {
            fillRow(t);
        }
    }
    if (failed.load(std::memory_order_relaxed)) {
        return firstErr;
    }
    // REQ-019-32. No worker may still be writing a source row.
    copyPleRows(sources, pleTotalDim, outEmb);
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayerBatchDevice(
    DeviceSlot& dev,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> priorHistory,
    bool pleEmbPreUploaded)
{
    const std::size_t batch                               = tokens.size();
    const std::expected<void, herald::types::APIError> s2 = syncPleRingToDevice(dev, layer);
    if (!s2) {
        return s2;
    }
    if (!pleEmbPreUploaded) {
        const std::expected<void, herald::types::APIError> p2 = preparePleEmbeddingBatchHost(tokens, priorHistory, dev.hBatchPleEmb);
        if (!p2) {
            return p2;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(dev.hBatchPleEmb))));
        if (!u) {
            return u;
        }
    }
    const std::size_t hc                                  = m_config.hcCount;
    const std::size_t h                                   = m_config.hiddenDim;
    const std::expected<void, herald::types::APIError> k2 = matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch);
    if (!k2) {
        return k2;
    }
    const std::expected<void, herald::types::APIError> v2 = matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch);
    if (!v2) {
        return v2;
    }
    const std::expected<void, herald::types::APIError> ng2 = detail::wrapCompute(dev.backend->pleNormGate({ dev.bufBatchPleGated, dev.bufBatchResHc, dev.bufBatchPleKey, dev.bufBatchPleVal, layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, batch, m_config.rmsEps }));
    if (!ng2) {
        return ng2;
    }
    const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufBatchPleConvIn, dev.bufBatchPleGated, layer.pleNormConvDev, batch * hc, h, false, m_config.rmsEps, hc }));
    if (!rn2) {
        return rn2;
    }
    const std::expected<void, herald::types::APIError> cv = detail::wrapCompute(dev.backend->pleCircularConv1dAdd({ dev.bufBatchResHc, dev.bufBatchPleGated, dev.bufBatchPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev, hc * h, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, batch }));
    if (!cv) {
        return cv;
    }
    layer.pleRingHead = (layer.pleRingHead + batch) % layer.pleHistLen;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayerBatch(
    DeviceSlot& dev,
    std::vector<float>& resHcBatch,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    bool captureSnaps)
{
    if (layer.pleRingOnDevice) {
        const std::expected<void, herald::types::APIError> s = syncPleRingToHost(dev, layer);
        if (!s) {
            return s;
        }
    }
    const std::expected<void, herald::types::APIError> pr = BatchOps::projectAndDownloadPleBatch(*this, dev, layer, tokens);
    if (!pr) {
        return pr;
    }
    const std::size_t batch = tokens.size();
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    for (std::size_t t = 0; t < batch; ++t) {
        BatchOps::applyPleBatchHostStep(*this, layer, resHcBatch.data() + t * hcDim, { m_hBatchPleKey.data() + t * hcDim, m_hBatchPleVal.data() + t * m_config.hiddenDim });
        if (captureSnaps && (t + 1 < batch) && (t < layer.pleConvHistorySnaps.size())) {
            layer.pleConvHistorySnaps[t] = layer.pleConvHistory;
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfnBatch(
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t batch)
{
    if (layer.moeOnDevice) {
        return BatchOps::runMoeBatchDevice(*this, dev, layer, batch);
    }
    const std::expected<void, herald::types::APIError> sh2 = BatchOps::runSharedExpertBatch(*this, dev, layer, batch);
    if (!sh2) {
        return sh2;
    }
    const std::size_t hidden = m_config.hiddenDim;
    m_hBatchMixed.resize(batch * hidden);
    m_hBatchBlockOut.resize(batch * hidden);
    m_hBatchShOut.resize(batch * hidden);
    const std::expected<void, herald::types::APIError> dm2 = detail::wrapCompute(dev.backend->download(dev.bufBatchMixed, std::as_writable_bytes(std::span(m_hBatchMixed))));
    if (!dm2) {
        return dm2;
    }
    const std::expected<void, herald::types::APIError> ds = detail::wrapCompute(dev.backend->download(dev.bufBatchBlockOut, std::as_writable_bytes(std::span(m_hBatchShOut))));
    if (!ds) {
        return ds;
    }
    for (std::size_t t = 0; t < batch; ++t) {
        BatchOps::runHostMoeToken(*this, layer, m_hBatchMixed.data() + t * hidden, m_hBatchShOut.data() + t * hidden, m_hBatchBlockOut.data() + t * hidden);
    }
    return detail::wrapCompute(dev.backend->upload(dev.bufBatchBlockOut, std::as_bytes(std::span(m_hBatchBlockOut))));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardPrefillBatch(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    if (m_tensorParallel) {
        return forwardPrefillBatchTp(tokens, startPos, computeLogits);
    }
    const std::size_t batch = tokens.size();
    if ((batch == 0) || (batch > kMaxPrefillBatch)) {
        return std::unexpected(detail::runnerError("Invalid prefill batch size", "invalid_batch"));
    }
    const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(startPos + batch);
    if (!kv) {
        return kv;
    }
    if (batch == 1) {
        return forwardToken(tokens[0], startPos, computeLogits);
    }
    const std::expected<std::size_t, herald::types::APIError> finalDev = BatchOps::prepareAndRunBatchLayers(*this, tokens, startPos);
    if (!finalDev) {
        return std::unexpected(finalDev.error());
    }
    if (!computeLogits && !m_mtpActive) {
        return { };
    }
    if (*finalDev != m_outputDeviceIdx) {
        const std::expected<void, herald::types::APIError> tr = BatchOps::transferToOutputDevice(*this, *finalDev, batch, computeLogits);
        if (!tr) {
            return tr;
        }
    }
    return BatchOps::finalizeBatchOutput(*this, m_devices[m_outputDeviceIdx], tokens, startPos, { computeLogits, (*finalDev == m_outputDeviceIdx) || m_mtpActive });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPrefillLayerRange(const PrefillRangeArgs& args)
{
    const std::size_t batch = args.tokens.size();
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    DeviceSlot& dev         = m_devices[args.devIdx];
    // REQ-019-38: kick off async SDMA prefetch for the first cold layer before embed, residual upload, and PLE gather.
    BatchOps::BatchLayerCtx ctx { .tokens = args.tokens, .prior = args.priorHistory, .startPos = args.startPos, .prePle = args.layerEnd, .layerEnd = args.layerEnd, .allowStagedMoe = true, .normReady = false, .prefetch = { } };
    BatchOps::scheduleNextColdPrefetch(*this, dev, { args.layerBegin, args.layerEnd }, batch, ctx.prefetch);
    if (args.isFirstStage) {
        const std::expected<void, herald::types::APIError> em = BatchOps::embedInto(*this, args.tokens, args.hostResidual);
        if (!em) {
            BatchOps::releaseColdPrefetch(*dev.backend, ctx.prefetch);
            return em;
        }
    }
    const std::expected<void, herald::types::APIError> up2 = detail::wrapCompute(m_devices[args.devIdx].backend->upload(dev.bufBatchResHc, std::as_bytes(args.hostResidual.subspan(0, batch * hcDim))));
    if (!up2) {
        BatchOps::releaseColdPrefetch(*dev.backend, ctx.prefetch);
        return up2;
    }
    const std::size_t prePle                               = args.isFirstStage ? BatchOps::findPreUploadPle(m_layers, { args.layerBegin, args.layerEnd }, args.devIdx) : args.layerEnd;
    const std::expected<void, herald::types::APIError> pu2 = BatchOps::preUploadPleIfUnique(*this, dev, args.tokens, args.priorHistory, prePle);
    if (!pu2) {
        BatchOps::releaseColdPrefetch(*dev.backend, ctx.prefetch);
        return pu2;
    }
    ctx.prePle                                            = prePle;
    const std::expected<void, herald::types::APIError> lp = BatchOps::runBatchLayerLoop(*this, args.layerBegin, ctx, dev);
    if (!lp) {
        return lp;
    }
    if (!args.isLastStage) {
        return detail::wrapCompute(m_devices[args.devIdx].backend->download(dev.bufBatchResHc, std::as_writable_bytes(args.hostResidual.subspan(0, batch * hcDim))));
    }
    if (!args.computeLogits && !m_mtpActive) {
        return { };
    }
    return BatchOps::finalizeBatchOutput(*this, dev, args.tokens, args.startPos, { args.computeLogits, true });
}

} // namespace herald::runner
