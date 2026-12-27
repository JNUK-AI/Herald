// REQ-020-02, REQ-021-02, REQ-008, REQ-019-01.
#include "SpecOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Ensures batch scratch buffers exist on all active PP devices (`REQ-020-02`).
auto SpecOps::ensurePpBatchBuffers(Qwen4ExpModelRunner& runner) noexcept -> std::expected<void, herald::types::APIError>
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
auto SpecOps::ensureMtpBatchBuffers(Qwen4ExpModelRunner& runner) noexcept -> std::expected<void, herald::types::APIError>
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
auto SpecOps::embedMtpTokens(
    const Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens,
    std::vector<float>& embHost) -> std::expected<void, herald::types::APIError>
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
auto SpecOps::isInvalidSpecBatch(std::size_t batch) noexcept -> bool
{
    return (batch < 2) || (batch > Qwen4ExpModelRunner::kMaxSpecBatch);
}

/// @brief Runs all PP speculative verify layers returning final device index (`REQ-020-02`).
auto SpecOps::runAllVerifyLayersPp(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    std::size_t curDev) -> std::expected<std::size_t, herald::types::APIError>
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
auto SpecOps::finishMtpBatchTailTp(
    Qwen4ExpModelRunner& runner,
    MtpBlock& mtp,
    PosBatch offBatch,
    bool computeLogits) -> std::expected<void, herald::types::APIError>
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
auto SpecOps::runMtpBatchTailTp(
    Qwen4ExpModelRunner& runner,
    MtpBlock& mtp,
    PosBatch offBatch,
    bool computeLogits) -> std::expected<void, herald::types::APIError>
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
auto SpecOps::prepareVerifyKvAndSnaps(
    Qwen4ExpModelRunner& runner,
    std::size_t startPos,
    std::size_t batch) noexcept -> std::expected<void, herald::types::APIError>
{
    const std::expected<void, herald::types::APIError> kv = runner.ensureKvCapacity(startPos + batch);
    if (!kv) {
        return kv;
    }
    const std::size_t minSnaps = (runner.m_config.expertCount >= 64U) ? 3U : (Qwen4ExpModelRunner::kMaxSpecBatch - 1U);
    return runner.ensureSpecBuffers(std::max(batch - 1U, minSnaps));
}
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
