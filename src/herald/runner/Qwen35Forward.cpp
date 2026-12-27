// REQ-005-03, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-04.
#include "Qwen35DecodeUtils.hpp"

namespace herald::runner {

std::expected<void, herald::types::APIError> Qwen35ModelRunner::resetStates()
{
    const std::size_t keyDim     = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim     = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convElems  = (keyDim * 2 + valDim) * static_cast<std::size_t>(m_config.ssmConvKernel - 1);
    const std::size_t stateElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    std::vector<float> zeros(std::max(convElems, stateElems), 0.0F);
    const std::span<const std::byte> convZeroBytes  = std::as_bytes(std::span(zeros.data(), convElems));
    const std::span<const std::byte> stateZeroBytes = std::as_bytes(std::span(zeros.data(), stateElems));
    for (LayerData& layer : m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        const std::expected<void, compute::ErrorCode> up3 = this->m_backend->upload(layer.convState, convZeroBytes);
        if (!up3) {
            return std::unexpected(computeErr(up3.error(), "conv_reset_failed"));
        }
        const std::expected<void, compute::ErrorCode> up2 = m_backend->upload(layer.ssmState, stateZeroBytes);
        if (!up2) {
            return std::unexpected(computeErr(up2.error(), "state_reset_failed"));
        }
    }
    return { };
}

void Qwen35ModelRunner::clearPrefixCache() noexcept
{
    m_prefixCache.clear();
    m_prefixCacheStats.cachedEntries = 0;
    m_prefixCacheStats.cachedBytes   = 0;
    m_prefixCacheEntriesAtomic.store(0, std::memory_order_relaxed);
    m_prefixCacheBytesAtomic.store(0, std::memory_order_relaxed);
}

std::expected<std::size_t, herald::types::APIError> Qwen35ModelRunner::downloadAndPackTensor(
    compute::BufferId buf,
    std::size_t count,
    PackedTensor& dst,
    std::vector<float>& scratch) const
{
    dst.elementCount = count;
    if (count == 0) {
        dst.bytes.clear();
        return 0U;
    }
    scratch.resize(count);
    const std::expected<void, compute::ErrorCode> dl = m_backend->download(buf, std::as_writable_bytes(std::span(scratch)));
    if (!dl) {
        return std::unexpected(computeErr(dl.error(), "prefix_cache_download_failed"));
    }
    packFloatBuffer(scratch, m_options.prefixCachePrecision, dst.bytes);
    return dst.bytes.size();
}

std::expected<std::size_t, herald::types::APIError> Qwen35ModelRunner::downloadRawKvTensor(
    compute::BufferId buf,
    std::size_t byteCount,
    PackedTensor& dst) const
{
    dst.elementCount = byteCount;
    dst.bytes.resize(byteCount);
    if (byteCount == 0) {
        return 0U;
    }
    const std::expected<void, compute::ErrorCode> dl = m_backend->download(buf, std::span<std::byte>(dst.bytes));
    if (!dl) {
        return std::unexpected(computeErr(dl.error(), "prefix_cache_download_failed"));
    }
    return dst.bytes.size();
}

void Qwen35ModelRunner::evictPrefixCacheIfFull() noexcept
{
    while (m_prefixCache.size() >= m_options.prefixCacheSlots) {
        const std::vector<PrefixSnapshot>::iterator lruIt = std::min_element(
            m_prefixCache.begin(), m_prefixCache.end(),
            [](const PrefixSnapshot& a, const PrefixSnapshot& b) noexcept {
                return a.lastUsedTick < b.lastUsedTick;
            });
        m_prefixCacheStats.cachedBytes -= lruIt->totalBytes;
        m_prefixCache.erase(lruIt);
    }
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::snapshotTrunkLayers(
    std::size_t kvBytes,
    PrefixSnapshot& snap,
    std::vector<float>& scratch) const
{
    const std::size_t keyDim     = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim     = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convElems  = (keyDim * 2 + valDim) * static_cast<std::size_t>(m_config.ssmConvKernel - 1);
    const std::size_t stateElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    for (const LayerData& layer : m_layers) {
        PackedTensor first;
        PackedTensor second;
        const std::expected<std::size_t, herald::types::APIError> b1 = layer.isRecurrent
            ? downloadAndPackTensor(layer.convState, convElems, first, scratch)
            : downloadRawKvTensor(layer.kCache, kvBytes, first);
        const std::expected<std::size_t, herald::types::APIError> b2 = layer.isRecurrent
            ? downloadAndPackTensor(layer.ssmState, stateElems, second, scratch)
            : downloadRawKvTensor(layer.vCache, kvBytes, second);
        if (!b1 || !b2) {
            return std::unexpected(runnerError("Failed to snapshot trunk layer prefix state", "prefix_cache_download_failed"));
        }
        snap.totalBytes += (*b1 + *b2);
        if (layer.isRecurrent) {
            snap.convStates.push_back(std::move(first));
            snap.ssmStates.push_back(std::move(second));
        } else {
            snap.kCaches.push_back(std::move(first));
            snap.vCaches.push_back(std::move(second));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::capturePrefixSnapshot(
    std::span<const std::uint32_t> prefixTokens)
{
    if ((m_options.prefixCacheSlots == 0) || prefixTokens.empty()) {
        return { };
    }
    for (PrefixSnapshot& existing : m_prefixCache) {
        if ((existing.tokens.size() == prefixTokens.size())
            && std::equal(existing.tokens.begin(), existing.tokens.end(), prefixTokens.begin())) {
            existing.lastUsedTick = ++m_prefixCacheTick;
            return { };
        }
    }
    const std::size_t seqLen     = prefixTokens.size();
    const std::size_t kvRowBytes = compute::kvCacheRowBytes(m_options.kvCacheType, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    PrefixSnapshot snap;
    snap.tokens.assign(prefixTokens.begin(), prefixTokens.end());
    snap.lastUsedTick = ++m_prefixCacheTick;
    std::vector<float> scratch;
    const std::expected<void, herald::types::APIError> ok = snapshotTrunkLayers(seqLen * kvRowBytes, snap, scratch);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if (m_mtp.loaded) {
        const std::size_t mtpKvBytes                                 = (seqLen > 0 ? seqLen - 1 : 0) * kvRowBytes;
        const std::expected<std::size_t, herald::types::APIError> bK = downloadRawKvTensor(m_mtp.kCache, mtpKvBytes, snap.mtpKCache);
        const std::expected<std::size_t, herald::types::APIError> bV = downloadRawKvTensor(m_mtp.vCache, mtpKvBytes, snap.mtpVCache);
        const std::expected<std::size_t, herald::types::APIError> bH = downloadAndPackTensor(m_bufMtpLastHidden, m_config.hiddenDim, snap.mtpLastHidden, scratch);
        if (!bK || !bV || !bH) {
            return std::unexpected(runnerError("Failed to snapshot MTP prefix state", "prefix_cache_download_failed"));
        }
        snap.totalBytes += (*bK + *bV + *bH);
    }
    evictPrefixCacheIfFull();
    m_prefixCacheStats.cachedBytes += snap.totalBytes;
    m_prefixCache.push_back(std::move(snap));
    m_prefixCacheStats.cachedEntries = m_prefixCache.size();
    m_prefixCacheEntriesAtomic.store(m_prefixCacheStats.cachedEntries, std::memory_order_relaxed);
    m_prefixCacheBytesAtomic.store(m_prefixCacheStats.cachedBytes, std::memory_order_relaxed);
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::restorePrefixSnapshot(const PrefixSnapshot& snap) const
{
    std::vector<float> scratch;
    std::size_t recIdx  = 0;
    std::size_t attnIdx = 0;
    for (const LayerData& layer : m_layers) {
        bool ok = false;
        if (layer.isRecurrent) {
            const PrefixUnpackArgs convArgs { snap.convStates[recIdx].elementCount, &snap.convStates[recIdx].bytes, m_options.prefixCachePrecision, &scratch };
            const PrefixUnpackArgs ssmArgs { snap.ssmStates[recIdx].elementCount, &snap.ssmStates[recIdx].bytes, m_options.prefixCachePrecision, &scratch };
            ok = uploadPackedPrefixFloats(*m_backend, layer.convState, convArgs) && uploadPackedPrefixFloats(*m_backend, layer.ssmState, ssmArgs);
            ++recIdx;
        } else {
            ok = uploadRawPrefixBytes(*m_backend, snap.kCaches[attnIdx].bytes, layer.kCache) && uploadRawPrefixBytes(*m_backend, snap.vCaches[attnIdx].bytes, layer.vCache);
            ++attnIdx;
        }
        if (!ok) {
            return std::unexpected(runnerError("Failed to restore layer prefix state", "prefix_cache_upload_failed"));
        }
    }
    if (m_mtp.loaded) {
        const PrefixUnpackArgs hArgs { snap.mtpLastHidden.elementCount, &snap.mtpLastHidden.bytes, m_options.prefixCachePrecision, &scratch };
        if (!uploadRawPrefixBytes(*m_backend, snap.mtpKCache.bytes, m_mtp.kCache) || !uploadRawPrefixBytes(*m_backend, snap.mtpVCache.bytes, m_mtp.vCache) || !uploadPackedPrefixFloats(*m_backend, m_bufMtpLastHidden, hArgs)) {
            return std::unexpected(runnerError("Failed to restore MTP prefix state", "prefix_cache_upload_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardTokenRecurrent(LayerData& layer) noexcept
{
    const std::size_t nKHeads  = m_config.ssmGroupCount;
    const std::size_t nVHeads  = m_config.ssmTimeStepRank;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t convDim  = (nKHeads * stateDim) * 2 + (nVHeads * stateDim);
    const bool ok              = this->matVec(m_bufQkv, layer.attnQkv, m_bufNorm).has_value()
        && matVec(m_bufZGate, layer.attnGate, m_bufNorm).has_value()
        && matVec(m_bufAlpha, layer.ssmAlpha, m_bufNorm).has_value()
        && matVec(m_bufBeta, layer.ssmBeta, m_bufNorm).has_value()
        && m_backend->causalConv1dSilu({ m_bufConvOut, layer.convState, m_bufQkv, layer.ssmConv1d.id, convDim, m_config.ssmConvKernel }).has_value()
        && m_backend->deltaNetPrepare({ m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta, m_bufConvOut, m_bufAlpha, m_bufBeta, layer.ssmDtBias.id, layer.ssmA.id, nKHeads, nVHeads, stateDim, m_config.rmsEps }).has_value()
        && m_backend->gatedDeltaNetStep({ m_bufGdnOut, layer.ssmState, m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta, nVHeads, stateDim }).has_value()
        && m_backend->gatedRmsNormSilu({ m_bufGdnOut, m_bufGdnOut, layer.ssmNorm.id, m_bufZGate, nVHeads, stateDim, m_config.rmsEps }).has_value()
        && matVec(m_bufProj, layer.ssmOut, m_bufGdnOut).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("Recurrent DeltaNet forward step failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardTokenAttention(LayerData& layer, std::size_t pos, float attnScale) noexcept
{
    const std::size_t hd   = m_config.headDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const bool ok          = this->matVec(m_bufQFull, layer.attnQ, m_bufNorm).has_value()
        && matVec(m_bufK, layer.attnK, m_bufNorm).has_value()
        && matVec(m_bufV, layer.attnV, m_bufNorm).has_value()
        && m_backend->splitInterleaved(m_bufQ, m_bufQGate, m_bufQFull, m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufQ, m_bufQ, layer.attnQNorm.id, m_config.numQHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps }).has_value()
        && m_backend->kNormRopeKvStore({ layer.kCache, layer.vCache, m_bufK, m_bufV, layer.attnKNorm.id, m_config.numKVHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttention({ m_bufAttnOut, m_bufQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, pos + 1, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufAttnOut, m_bufAttnOut, m_bufQGate, qDim).has_value()
        && matVec(m_bufProj, layer.attnOutput, m_bufAttnOut).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("GQA attention forward step failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardTokenFfn(const LayerData& layer, compute::BufferId nextNormId) noexcept
{
    const std::size_t hidden = m_config.hiddenDim;
    const float eps          = m_config.rmsEps;
    if (!this->m_backend->addRmsNorm({ m_bufNorm, m_bufX, m_bufProj, layer.postAttnNorm.id, hidden, eps })) {
        return std::unexpected(runnerError("Post-attention RMSNorm failed"));
    }
    bool swigluOk = false;
    if ((layer.ffnGate.type == gguf::TensorType::Q4_K) && (layer.ffnUp.type == gguf::TensorType::Q4_K)) {
        swigluOk = m_backend->fusedSwiGluQ4K({ m_bufFfnGate, layer.ffnGate.id, layer.ffnUp.id, m_bufNorm, m_config.ffnDim, hidden }).has_value();
    } else {
        swigluOk = matVec(m_bufFfnGate, layer.ffnGate, m_bufNorm).has_value()
            && matVec(m_bufFfnUp, layer.ffnUp, m_bufNorm).has_value()
            && m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, m_config.ffnDim).has_value();
    }
    if (!swigluOk || !matVec(m_bufProj, layer.ffnDown, m_bufFfnGate)) {
        return std::unexpected(runnerError("FFN forward step failed"));
    }
    if (nextNormId != compute::invalidBufferId && !m_backend->addRmsNorm({ m_bufNorm, m_bufX, m_bufProj, nextNormId, hidden, eps })) {
        return std::unexpected(runnerError("End-of-layer RMSNorm failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t pos,
    bool computeLogits)
{
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::expected<void, herald::types::APIError> ok = embeddingLookup(m_bufX, tokenId);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));
    if (!m_layers.empty() && !this->m_backend->rmsNorm(m_bufNorm, m_bufX, m_layers[0].attnNorm.id, m_config.hiddenDim, m_config.rmsEps)) {
        return std::unexpected(runnerError("Initial RMSNorm failed"));
    }
    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        LayerData& layer                                       = m_layers[layerIdx];
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? forwardTokenRecurrent(layer)
            : forwardTokenAttention(layer, pos, attnScale);
        if (!sub) {
            return std::unexpected(sub.error());
        }
        const compute::BufferId nextNorm                       = (layerIdx + 1 < m_layers.size()) ? m_layers[layerIdx + 1].attnNorm.id : (computeLogits ? m_outputNorm.id : compute::invalidBufferId);
        const std::expected<void, herald::types::APIError> ffn = forwardTokenFfn(layer, nextNorm);
        if (!ffn) {
            return std::unexpected(ffn.error());
        }
    }
    return computeLogits ? matVec(m_bufLogits, m_lmHead, m_bufNorm) : std::expected<void, herald::types::APIError> { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchRecurrent(LayerData& layer, std::size_t batch, bool captureSnaps) noexcept
{
    const std::size_t nKHeads  = m_config.ssmGroupCount;
    const std::size_t nVHeads  = m_config.ssmTimeStepRank;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t convDim  = (nKHeads * stateDim) * 2 + (nVHeads * stateDim);
    const bool projOk          = this->matMat(m_bufBQkv, layer.attnQkv, m_bufBNorm, batch).has_value()
        && matMat(m_bufBZGate, layer.attnGate, m_bufBNorm, batch).has_value()
        && matMat(m_bufBAlpha, layer.ssmAlpha, m_bufBNorm, batch).has_value()
        && matMat(m_bufBBeta, layer.ssmBeta, m_bufBNorm, batch).has_value();
    if (!projOk) {
        return std::unexpected(runnerError("Batched DeltaNet projections failed"));
    }
    const bool convOk = captureSnaps
        ? m_backend->causalConv1dSiluBatchSnap({ m_bufBConvOut, layer.convState, m_bufBQkv, layer.ssmConv1d.id, std::span<const compute::BufferId>(layer.convStateSnaps.data(), batch - 1), convDim, m_config.ssmConvKernel, batch }).has_value()
        : m_backend->causalConv1dSiluBatch({ m_bufBConvOut, layer.convState, m_bufBQkv, layer.ssmConv1d.id, convDim, m_config.ssmConvKernel, batch }).has_value();
    if (!convOk || !m_backend->deltaNetPrepareBatch({ m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta, m_bufBConvOut, m_bufBAlpha, m_bufBBeta, layer.ssmDtBias.id, layer.ssmA.id, nKHeads, nVHeads, stateDim, m_config.rmsEps, batch })) {
        return std::unexpected(runnerError("Batched DeltaNet prep failed"));
    }
    const bool gdnOk = captureSnaps
        ? m_backend->gatedDeltaNetBatchSnap({ m_bufBGdnOut, layer.ssmState, m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta, std::span<const compute::BufferId>(layer.ssmStateSnaps.data(), batch - 1), nVHeads, stateDim, batch }).has_value()
        : m_backend->gatedDeltaNetBatch({ m_bufBGdnOut, layer.ssmState, m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta, nVHeads, stateDim, batch }).has_value();
    if (!gdnOk || !m_backend->gatedRmsNormSilu({ m_bufBGdnOut, m_bufBGdnOut, layer.ssmNorm.id, m_bufBZGate, batch * nVHeads, stateDim, m_config.rmsEps }) || !matMat(m_bufBProj, layer.ssmOut, m_bufBGdnOut, batch)) {
        return std::unexpected(runnerError("Batched DeltaNet recurrence failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchAttention(LayerData& layer, std::size_t posStart, std::size_t batch, float attnScale) noexcept
{
    const std::size_t hd   = m_config.headDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const bool ok          = this->matMat(m_bufBQFull, layer.attnQ, m_bufBNorm, batch).has_value()
        && matMat(m_bufBK, layer.attnK, m_bufBNorm, batch).has_value()
        && matMat(m_bufBV, layer.attnV, m_bufBNorm, batch).has_value()
        && m_backend->splitInterleaved(m_bufBQ, m_bufBQGate, m_bufBQFull, batch * m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufBQ, m_bufBQ, layer.attnQNorm.id, m_config.numQHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps }).has_value()
        && m_backend->kNormRopeKvStore({ layer.kCache, layer.vCache, m_bufBK, m_bufBV, layer.attnKNorm.id, m_config.numKVHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttentionBatch({ m_bufBAttnOut, m_bufBQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, posStart, batch, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufBAttnOut, m_bufBAttnOut, m_bufBQGate, batch * qDim).has_value()
        && matMat(m_bufBProj, layer.attnOutput, m_bufBAttnOut, batch).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("Batched GQA attention failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchFfn(const LayerData& layer, std::size_t batch, compute::BufferId nextNormId) noexcept
{
    const std::size_t hidden = m_config.hiddenDim;
    const float eps          = m_config.rmsEps;
    const bool ok            = this->m_backend->addRmsNormBatch({ m_bufBNorm, m_bufBX, m_bufBProj, layer.postAttnNorm.id, hidden, batch, eps }).has_value()
        && matMat(m_bufBFfnGate, layer.ffnGate, m_bufBNorm, batch).has_value()
        && matMat(m_bufBFfnUp, layer.ffnUp, m_bufBNorm, batch).has_value()
        && m_backend->siluMul(m_bufBFfnGate, m_bufBFfnGate, m_bufBFfnUp, batch * m_config.ffnDim).has_value()
        && matMat(m_bufBProj, layer.ffnDown, m_bufBFfnGate, batch).has_value();
    if (!ok) {
        return std::unexpected(runnerError("Batched FFN failed"));
    }
    if (nextNormId != compute::invalidBufferId && !m_backend->addRmsNormBatch({ m_bufBNorm, m_bufBX, m_bufBProj, nextNormId, hidden, batch, eps })) {
        return std::unexpected(runnerError("Batched end-of-layer RMSNorm failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatch(
    std::span<const std::uint32_t> tokenIds,
    std::size_t posStart,
    bool computeLastLogits,
    bool computeAllNorms)
{
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::size_t batch = tokenIds.size();
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));
    if (!this->m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds))) {
        return std::unexpected(runnerError("Batch token ID upload failed"));
    }
    if (!embeddingLookupBatch(m_bufBX, m_bufTokenIds, batch)) {
        return std::unexpected(runnerError("Batch embedding lookup failed"));
    }
    const compute::BufferId firstNorm = pickBufferId(m_layers.empty(), compute::invalidBufferId, m_layers[0].attnNorm.id);
    const InitBatchNormArgs normArgs { m_bufBNorm, m_bufBX, firstNorm, m_config.hiddenDim, batch };
    if (!runInitBatchNorm(*m_backend, normArgs, m_config.rmsEps)) {
        return std::unexpected(runnerError("Initial batch RMSNorm failed"));
    }
    const bool needFinalNorm = eitherFlag(computeLastLogits, computeAllNorms);
    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        LayerData& layer                                       = m_layers[layerIdx];
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? forwardBatchRecurrent(layer, batch, false)
            : forwardBatchAttention(layer, posStart, batch, attnScale);
        if (!sub) {
            return std::unexpected(sub.error());
        }
        const bool hasNext                                     = (layerIdx + 1 < m_layers.size());
        const compute::BufferId nextCandidate                  = pickBufferId(hasNext, m_layers[hasNext ? (layerIdx + 1) : 0].attnNorm.id, compute::invalidBufferId);
        const compute::BufferId nextNormId                     = resolveBatchNextNormId(hasNext, needFinalNorm, nextCandidate, m_outputNorm.id);
        const std::expected<void, herald::types::APIError> ffn = forwardBatchFfn(layer, batch, nextNormId);
        if (!ffn) {
            return std::unexpected(ffn.error());
        }
    }
    if (!computeLastLogits) {
        return { };
    }
    if (!m_backend->copyFloatSlice(m_bufNorm, m_bufBNorm, (batch - 1) * m_config.hiddenDim, m_config.hiddenDim)) {
        return std::unexpected(runnerError("Failed to slice final batch hidden state"));
    }
    return matVec(m_bufLogits, m_lmHead, m_bufNorm);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::restoreRecurrentSnapshot(std::size_t snapSlot) noexcept
{
    const std::size_t keyDim     = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim     = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convBytes  = (keyDim * 2 + valDim) * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t stateBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    for (LayerData& layer : m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        if (!this->m_backend->copyBuffer(layer.convState, layer.convStateSnaps[snapSlot], convBytes)
            || !m_backend->copyBuffer(layer.ssmState, layer.ssmStateSnaps[snapSlot], stateBytes)) {
            return std::unexpected(runnerError("Failed to restore speculative snapshot", "mtp_restore_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpTokenAttn(std::size_t mtpPos, std::size_t ropePos, float attnScale) noexcept
{
    const std::size_t hd    = m_config.headDim;
    const std::size_t qDim  = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * hd;
    const bool ok           = this->m_backend->rmsNorm(m_bufNorm, m_bufX, m_mtp.attnNorm.id, m_config.hiddenDim, m_config.rmsEps).has_value()
        && matVec(m_bufQFull, m_mtp.attnQ, m_bufNorm).has_value()
        && matVec(m_bufK, m_mtp.attnK, m_bufNorm).has_value()
        && matVec(m_bufV, m_mtp.attnV, m_bufNorm).has_value()
        && m_backend->splitInterleaved(m_bufQ, m_bufQGate, m_bufQFull, m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufQ, m_bufQ, m_mtp.attnQNorm.id, m_config.numQHeads, hd, ropePos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps }).has_value()
        && m_backend->headRmsNormRope({ m_bufK, m_bufK, m_mtp.attnKNorm.id, m_config.numKVHeads, hd, ropePos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps }).has_value()
        && m_backend->kvCacheAppend({ m_mtp.kCache, m_mtp.vCache, m_bufK, m_bufV, mtpPos, kvDim, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttention({ m_bufAttnOut, m_bufQ, m_mtp.kCache, m_mtp.vCache, m_config.numQHeads, m_config.numKVHeads, hd, mtpPos + 1, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufAttnOut, m_bufAttnOut, m_bufQGate, qDim).has_value()
        && matVec(m_bufProj, m_mtp.attnOutput, m_bufAttnOut).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("MTP attention failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpToken(
    std::uint32_t tokenId,
    compute::BufferId hPrevBuf,
    std::size_t mtpPos,
    std::size_t ropePos,
    bool computeLogits)
{
    const std::size_t hidden = m_config.hiddenDim;
    const float eps          = m_config.rmsEps;
    const bool fuseOk        = embeddingLookup(m_bufMtpEmb, tokenId).has_value()
        && this->m_backend->rmsNorm(m_bufMtpConcat, m_bufMtpEmb, m_mtp.enorm.id, hidden, eps).has_value()
        && m_backend->rmsNorm(m_bufNorm, hPrevBuf, m_mtp.hnorm.id, hidden, eps).has_value()
        && m_backend->copyBuffer(m_bufMtpConcat, m_bufNorm, hidden * sizeof(float), hidden * sizeof(float), 0).has_value()
        && matVec(m_bufX, m_mtp.ehProj, m_bufMtpConcat).has_value();
    if (!fuseOk) {
        return std::unexpected(runnerError("MTP fusion failed"));
    }
    const std::expected<void, herald::types::APIError> ok3 = forwardMtpTokenAttn(mtpPos, ropePos, 1.0F / std::sqrt(static_cast<float>(m_config.headDim)));
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    LayerData ffnView;
    ffnView.postAttnNorm                                   = m_mtp.postAttnNorm;
    ffnView.ffnGate                                        = m_mtp.ffnGate;
    ffnView.ffnUp                                          = m_mtp.ffnUp;
    ffnView.ffnDown                                        = m_mtp.ffnDown;
    const std::expected<void, herald::types::APIError> ok2 = forwardTokenFfn(ffnView, m_mtp.sharedHeadNorm.id);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    return computeLogits ? matVec(m_bufLogits, m_lmHead, m_bufNorm) : std::expected<void, herald::types::APIError> { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpBatchFusion(
    std::span<const std::uint32_t> tokenIds,
    compute::BufferId hPrevBatchBuf) noexcept
{
    const std::size_t batch       = tokenIds.size();
    const std::size_t hidden      = m_config.hiddenDim;
    const std::size_t hiddenBytes = hidden * sizeof(float);
    const bool prepOk             = this->m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds)).has_value()
        && embeddingLookupBatch(m_bufMtpBEmb, m_bufTokenIds, batch).has_value()
        && m_backend->rmsNormBatch({ m_bufMtpBEmb, m_bufMtpBEmb, m_mtp.enorm.id, hidden, batch, m_config.rmsEps }).has_value()
        && m_backend->rmsNormBatch({ m_bufBNorm, hPrevBatchBuf, m_mtp.hnorm.id, hidden, batch, m_config.rmsEps }).has_value();
    if (!prepOk) {
        return std::unexpected(runnerError("MTP batch fusion prep failed"));
    }
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t dstBase = b * 2 * hiddenBytes;
        if (!m_backend->copyBuffer(m_bufMtpBConcat, m_bufMtpBEmb, hiddenBytes, dstBase, b * hiddenBytes)
            || !m_backend->copyBuffer(m_bufMtpBConcat, m_bufBNorm, hiddenBytes, dstBase + hiddenBytes, b * hiddenBytes)) {
            return std::unexpected(runnerError("MTP batch concat copy failed"));
        }
    }
    return matMat(m_bufBX, m_mtp.ehProj, m_bufMtpBConcat, batch);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpBatchAttn(
    std::size_t mtpPosStart,
    std::size_t ropePosStart,
    std::size_t batch,
    float attnScale) noexcept
{
    const std::size_t hd    = m_config.headDim;
    const std::size_t qDim  = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * hd;
    const bool ok           = this->m_backend->rmsNormBatch({ m_bufBNorm, m_bufBX, m_mtp.attnNorm.id, m_config.hiddenDim, batch, m_config.rmsEps }).has_value()
        && matMat(m_bufBQFull, m_mtp.attnQ, m_bufBNorm, batch).has_value()
        && matMat(m_bufBK, m_mtp.attnK, m_bufBNorm, batch).has_value()
        && matMat(m_bufBV, m_mtp.attnV, m_bufBNorm, batch).has_value()
        && m_backend->splitInterleaved(m_bufBQ, m_bufBQGate, m_bufBQFull, batch * m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufBQ, m_bufBQ, m_mtp.attnQNorm.id, m_config.numQHeads, hd, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps }).has_value()
        && m_backend->headRmsNormRope({ m_bufBK, m_bufBK, m_mtp.attnKNorm.id, m_config.numKVHeads, hd, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps }).has_value()
        && m_backend->kvCacheAppendBatch({ m_mtp.kCache, m_mtp.vCache, m_bufBK, m_bufBV, mtpPosStart, kvDim, batch, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttentionBatch({ m_bufBAttnOut, m_bufBQ, m_mtp.kCache, m_mtp.vCache, m_config.numQHeads, m_config.numKVHeads, hd, mtpPosStart, batch, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufBAttnOut, m_bufBAttnOut, m_bufBQGate, batch * qDim).has_value()
        && matMat(m_bufBProj, m_mtp.attnOutput, m_bufBAttnOut, batch).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("MTP batch attention failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpBatch(
    std::span<const std::uint32_t> tokenIds,
    compute::BufferId hPrevBatchBuf,
    std::size_t mtpPosStart,
    std::size_t ropePosStart,
    bool computeLastLogits)
{
    const std::size_t batch = tokenIds.size();
    if (batch == 0) {
        return { };
    }
    if (batch == 1) {
        return forwardMtpToken(tokenIds[0], hPrevBatchBuf, mtpPosStart, ropePosStart, computeLastLogits);
    }
    const std::expected<void, herald::types::APIError> ok4 = this->forwardMtpBatchFusion(tokenIds, hPrevBatchBuf);
    if (!ok4) {
        return std::unexpected(ok4.error());
    }
    const std::expected<void, herald::types::APIError> ok3 = forwardMtpBatchAttn(mtpPosStart, ropePosStart, batch, 1.0F / std::sqrt(static_cast<float>(m_config.headDim)));
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    LayerData ffnView;
    ffnView.postAttnNorm                                   = m_mtp.postAttnNorm;
    ffnView.ffnGate                                        = m_mtp.ffnGate;
    ffnView.ffnUp                                          = m_mtp.ffnUp;
    ffnView.ffnDown                                        = m_mtp.ffnDown;
    const std::expected<void, herald::types::APIError> ok2 = forwardBatchFfn(ffnView, batch, m_mtp.sharedHeadNorm.id);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    if (!computeLastLogits) {
        return { };
    }
    if (!m_backend->copyFloatSlice(m_bufNorm, m_bufBNorm, (batch - 1) * m_config.hiddenDim, m_config.hiddenDim)) {
        return std::unexpected(runnerError("Failed to slice final MTP hidden state"));
    }
    return matVec(m_bufLogits, m_lmHead, m_bufNorm);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchVerify(
    std::span<const std::uint32_t> tokenIds,
    std::size_t posStart)
{
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::size_t batch = tokenIds.size();
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));
    if (!this->m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds)) || !embeddingLookupBatch(m_bufBX, m_bufTokenIds, batch)) {
        return std::unexpected(runnerError("Verify batch embedding lookup failed"));
    }
    if (!m_layers.empty() && !m_backend->rmsNormBatch({ m_bufBNorm, m_bufBX, m_layers[0].attnNorm.id, m_config.hiddenDim, batch, m_config.rmsEps })) {
        return std::unexpected(runnerError("Initial verify RMSNorm failed"));
    }
    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        LayerData& layer                                       = m_layers[layerIdx];
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? forwardBatchRecurrent(layer, batch, true)
            : forwardBatchAttention(layer, posStart, batch, attnScale);
        if (!sub) {
            return std::unexpected(sub.error());
        }
        const compute::BufferId nextNorm                       = (layerIdx + 1 < m_layers.size()) ? m_layers[layerIdx + 1].attnNorm.id : m_outputNorm.id;
        const std::expected<void, herald::types::APIError> ffn = forwardBatchFfn(layer, batch, nextNorm);
        if (!ffn) {
            return std::unexpected(ffn.error());
        }
    }
    return matMat(m_bufVerifyLogits, m_lmHead, m_bufBNorm, batch);
}

} // namespace herald::runner
