// REQ-007-01, REQ-008, REQ-019-01, REQ-021-01.
#include "DFlash2Kernels.hpp"

namespace herald::runner {

std::expected<void, herald::types::APIError> DFlash2Drafter::matMat(
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId mat,
    std::size_t batch) const noexcept
{
    return matMatRaw(dst, w, mat, batch);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::matMatRaw(
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId mat,
    std::size_t batch) const noexcept
{
    if (batch == 1) {
        return dispatchDflashMatVec(*m_backend, dst, { w.id, w.type }, { w.rows, w.cols }, mat);
    }
    return dispatchDflashMatMat(*m_backend, dst, { w.id, w.type }, { w.rows, w.cols, batch }, mat);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureInjectScratch(std::size_t batch) noexcept
{
    if (batch <= m_injectCap) {
        return { };
    }
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    releaseComputeBuffer(*m_backend, m_bufInjG);
    releaseComputeBuffer(*m_backend, m_bufInjK);
    releaseComputeBuffer(*m_backend, m_bufInjV);
    const std::expected<compute::BufferId, compute::ErrorCode> g = m_backend->allocate(batch * m_config.hiddenDim * sizeof(float));
    const std::expected<compute::BufferId, compute::ErrorCode> k = m_backend->allocate(batch * kvDim * sizeof(float));
    const std::expected<compute::BufferId, compute::ErrorCode> v = m_backend->allocate(batch * kvDim * sizeof(float));
    if (!g || !k || !v) {
        if (g) {
            releaseComputeBufferId(*m_backend, *g);
        }
        if (k) {
            releaseComputeBufferId(*m_backend, *k);
        }
        if (v) {
            releaseComputeBufferId(*m_backend, *v);
        }
        m_injectCap = 0;
        return std::unexpected(dflashError("Failed to allocate DFlash2 inject scratch", "alloc_failed"));
    }
    m_bufInjG   = *g;
    m_bufInjK   = *k;
    m_bufInjV   = *v;
    m_injectCap = batch;
    return { };
}

std::expected<DFlash2Drafter::Snapshot, herald::types::APIError> DFlash2Drafter::captureSnapshot() const
{
    Snapshot snap;
    snap.kvLen                 = m_kvLen;
    snap.kvStartPos            = m_kvStartPos;
    const std::size_t rowBytes = compute::kvCacheRowBytes(
        compute::KvCacheType::F16, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    const std::size_t bytes = m_kvLen * rowBytes;
    snap.kCaches.reserve(m_layers.size());
    snap.vCaches.reserve(m_layers.size());
    for (const LayerWeights& layer : m_layers) {
        std::vector<std::byte> kRaw(bytes);
        std::vector<std::byte> vRaw(bytes);
        if (bytes > 0U) {
            if (!m_backend->download(layer.kCache, kRaw) || !m_backend->download(layer.vCache, vRaw)) {
                return std::unexpected(dflashError("Failed to capture DFlash2 KV snapshot", "download_failed"));
            }
        }
        snap.kCaches.push_back(std::move(kRaw));
        snap.vCaches.push_back(std::move(vRaw));
    }
    return snap;
}

std::expected<void, herald::types::APIError> DFlash2Drafter::restoreSnapshot(const Snapshot& snap) noexcept
{
    if ((snap.kCaches.size() != m_layers.size()) || (snap.vCaches.size() != m_layers.size())) {
        return std::unexpected(dflashError("DFlash2 snapshot layer count mismatch", "snapshot_mismatch"));
    }
    if ((snap.kvLen + m_config.blockSize) > m_kvCap) {
        const std::expected<void, herald::types::APIError> gr = growKvCaches(snap.kvLen + m_config.blockSize);
        if (!gr) {
            return gr;
        }
    }
    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        if (!snap.kCaches[i].empty()) {
            if (!m_backend->upload(m_layers[i].kCache, snap.kCaches[i])
                || !m_backend->upload(m_layers[i].vCache, snap.vCaches[i])) {
                return std::unexpected(dflashError("Failed to restore DFlash2 KV snapshot", "upload_failed"));
            }
        }
    }
    m_kvLen      = snap.kvLen;
    m_kvStartPos = snap.kvStartPos;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::growKvCaches(std::size_t neededCap) noexcept
{
    if (neededCap <= m_kvCap) {
        return { };
    }
    const std::size_t target = std::min(m_maxKvCap, std::max(neededCap, m_kvCap * 2U));
    if (target <= m_kvCap) {
        return std::unexpected(dflashError("DFlash2 KV capacity exceeded", "kv_cap_exceeded"));
    }
    const std::size_t rowBytes = compute::kvCacheRowBytes(
        compute::KvCacheType::F16, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    const std::size_t newBytes  = target * rowBytes;
    const std::size_t copyBytes = m_kvLen * rowBytes;
    for (LayerWeights& layer : m_layers) {
        const std::expected<compute::BufferId, compute::ErrorCode> nk = m_backend->allocate(newBytes);
        const std::expected<compute::BufferId, compute::ErrorCode> nv = m_backend->allocate(newBytes);
        if (!nk || !nv) {
            releaseExpectedBuffer(*m_backend, nk);
            releaseExpectedBuffer(*m_backend, nv);
            return std::unexpected(dflashError("Failed to grow DFlash2 KV cache", "alloc_failed"));
        }
        const bool cpOk = (copyBytes == 0U)
            || (m_backend->copyBuffer(*nk, layer.kCache, copyBytes, 0U, 0U).has_value()
                && m_backend->copyBuffer(*nv, layer.vCache, copyBytes, 0U, 0U).has_value());
        if (!cpOk) {
            releaseComputeBufferId(*m_backend, *nk);
            releaseComputeBufferId(*m_backend, *nv);
            return std::unexpected(dflashError("Failed to copy DFlash2 KV cache during growth", "copy_failed"));
        }
        releaseComputeBuffer(*m_backend, layer.kCache);
        releaseComputeBuffer(*m_backend, layer.vCache);
        layer.kCache = *nk;
        layer.vCache = *nv;
    }
    m_kvCap = target;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureCompactBuffer(std::size_t keepBytes) noexcept
{
    if (keepBytes <= m_compactCapBytes) {
        return { };
    }
    releaseComputeBuffer(*m_backend, m_bufKvCompact);
    const std::expected<compute::BufferId, compute::ErrorCode> buf = m_backend->allocate(keepBytes);
    if (!buf) {
        m_compactCapBytes = 0U;
        return std::unexpected(dflashError("Failed to allocate DFlash2 KV compact scratch", "alloc_failed"));
    }
    m_bufKvCompact    = *buf;
    m_compactCapBytes = keepBytes;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::compactKvCaches(std::size_t incoming) noexcept
{
    constexpr std::size_t kKvCompactSlack = 128U;
    const std::size_t reserve             = incoming + m_config.blockSize;
    const std::size_t maxKeep             = (m_kvCap > reserve) ? (m_kvCap - reserve) : 0U;
    const std::size_t slack               = ((incoming < kKvCompactSlack) && (maxKeep > kKvCompactSlack)) ? kKvCompactSlack : 0U;
    const std::size_t keep                = std::min(m_kvLen, maxKeep - slack);
    const std::size_t drop                = m_kvLen - keep;
    if (keep == 0U) {
        m_kvLen = 0U;
        m_kvStartPos += drop;
        return { };
    }
    const std::size_t rowBytes = compute::kvCacheRowBytes(
        compute::KvCacheType::F16, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    const std::size_t keepB                               = keep * rowBytes;
    const std::size_t dropB                               = drop * rowBytes;
    const std::expected<void, herald::types::APIError> cb = ensureCompactBuffer(keepB);
    if (!cb) {
        return cb;
    }
    for (LayerWeights& layer : m_layers) {
        const bool ok = m_backend->copyBuffer(m_bufKvCompact, layer.kCache, keepB, 0, dropB).has_value()
            && m_backend->copyBuffer(layer.kCache, m_bufKvCompact, keepB, 0, 0).has_value()
            && m_backend->copyBuffer(m_bufKvCompact, layer.vCache, keepB, 0, dropB).has_value()
            && m_backend->copyBuffer(layer.vCache, m_bufKvCompact, keepB, 0, 0).has_value();
        if (!ok) {
            return std::unexpected(dflashError("DFlash2 KV compact failed", "kv_compact_failed"));
        }
    }
    m_kvLen = keep;
    m_kvStartPos += drop;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureKvSpace(std::size_t incoming) noexcept
{
    const std::size_t needed = m_kvLen + incoming + m_config.blockSize;
    if (needed <= m_kvCap) {
        return { };
    }
    if ((m_kvCap < m_maxKvCap) && (incoming + m_config.blockSize <= m_maxKvCap)) {
        const std::expected<void, herald::types::APIError> gr = growKvCaches(std::min(needed, m_maxKvCap));
        if (!gr) {
            return gr;
        }
        if (needed <= m_kvCap) {
            return { };
        }
    }
    return compactKvCaches(incoming);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::sliceTailFeatures(
    compute::BufferId& concatFeaturesDev,
    std::size_t& count,
    std::size_t& startPos) noexcept
{
    const std::size_t maxSlots = m_maxKvCap - m_config.blockSize;
    const std::size_t keepTail = (m_config.slidingWindow > 0U) ? std::min<std::size_t>(m_config.slidingWindow, maxSlots) : maxSlots;
    if ((keepTail == 0U) || (m_fc.cols == 0U)) {
        m_kvLen      = 0;
        m_kvStartPos = startPos + count;
        count        = 0U;
        return { };
    }
    if (m_bufTailConcat == compute::invalidBufferId) {
        const std::expected<compute::BufferId, compute::ErrorCode> tb = m_backend->allocate(keepTail * m_fc.cols * sizeof(float));
        if (!tb) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 tail slice buffer", "alloc_failed"));
        }
        m_bufTailConcat.value = tb->value;
    }
    const std::size_t skipRows = count - keepTail;
    if (!m_backend->copyFloatSlice(m_bufTailConcat, concatFeaturesDev, skipRows * m_fc.cols, keepTail * m_fc.cols).has_value()) {
        return std::unexpected(dflashError("Failed to slice DFlash2 tail features", "compute_failed"));
    }
    m_kvLen           = 0U;
    m_kvStartPos      = startPos + skipRows;
    concatFeaturesDev = m_bufTailConcat;
    count             = keepTail;
    startPos += skipRows;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::encodeTargetFeatures(
    compute::BufferId concatFeaturesDev,
    std::size_t count) noexcept
{
    const std::expected<void, herald::types::APIError> kvOk = this->ensureKvSpace(count);
    if (!kvOk) {
        return std::unexpected(kvOk.error());
    }
    const std::expected<void, herald::types::APIError> scOk = this->ensureInjectScratch(count);
    if (!scOk) {
        return std::unexpected(scOk.error());
    }
    const std::expected<void, herald::types::APIError> fcOk = this->matMat(m_bufInjG, m_fc, concatFeaturesDev, count);
    if (!fcOk) {
        return std::unexpected(fcOk.error());
    }
    const std::expected<void, compute::ErrorCode> normOk = m_backend->rmsNormBatch({ m_bufInjG, m_bufInjG, m_encOutputNorm, m_config.hiddenDim, count, m_config.rmsEps });
    if (!normOk) {
        return std::unexpected(dflashComputeError(normOk.error()));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::injectLayerKv(
    LayerWeights& layer,
    std::size_t count,
    std::size_t startPos) noexcept
{
    const DFlash2Config& c                                 = m_config;
    const std::size_t kvDim                                = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const std::expected<void, herald::types::APIError> kOk = matMat(m_bufInjK, layer.attnK, m_bufInjG, count);
    if (!kOk) {
        return std::unexpected(kOk.error());
    }
    const std::expected<void, herald::types::APIError> vOk = matMat(m_bufInjV, layer.attnV, m_bufInjG, count);
    if (!vOk) {
        return std::unexpected(vOk.error());
    }
    const bool kvOk = m_backend->headRmsNormRope({ m_bufInjK, m_bufInjK, layer.attnKNorm, c.numKVHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, count, c.rmsEps }).has_value()
        && m_backend->kvCacheAppendBatch({ layer.kCache, layer.vCache, m_bufInjK, m_bufInjV, m_kvLen, kvDim, count, compute::KvCacheType::F16 }).has_value();
    if (!kvOk) {
        return std::unexpected(dflashError("Failed to inject DFlash2 layer KV", "compute_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::injectTargetFeatures(
    compute::BufferId concatFeaturesDev,
    std::size_t count,
    std::size_t startPos) noexcept
{
    if (count == 0) {
        return { };
    }
    if (count >= m_maxKvCap) {
        if (m_kvCap < m_maxKvCap) {
            const std::expected<void, herald::types::APIError> gr = growKvCaches(m_maxKvCap);
            if (!gr) {
                return gr;
            }
        }
        const std::expected<void, herald::types::APIError> sl = sliceTailFeatures(concatFeaturesDev, count, startPos);
        if (!sl || (count == 0U)) {
            return sl;
        }
    }
    const std::expected<void, herald::types::APIError> encOk = encodeTargetFeatures(concatFeaturesDev, count);
    if (!encOk) {
        return std::unexpected(encOk.error());
    }
    for (LayerWeights& layer : m_layers) {
        const std::expected<void, herald::types::APIError> layOk = injectLayerKv(layer, count, startPos);
        if (!layOk) {
            return std::unexpected(layOk.error());
        }
    }
    m_kvLen += count;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttnQkv(
    const LayerWeights& layer,
    std::size_t activeBlock)
{
    const DFlash2Config& c = m_config;
    const bool ok          = this->m_backend->rmsNormBatch({ m_bufNorm, m_bufX, layer.attnNorm, c.hiddenDim, activeBlock, c.rmsEps }).has_value()
        && matMat(m_bufConvDyn, layer.attnConvProj, m_bufNorm, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufNorm, m_bufConvDyn, layer.attnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 0 }).has_value()
        && matMat(m_bufQ, layer.attnQ, m_bufConvOut, activeBlock).has_value()
        && matMat(m_bufK, layer.attnK, m_bufConvOut, activeBlock).has_value()
        && matMat(m_bufV, layer.attnV, m_bufConvOut, activeBlock).has_value();
    if (!ok) {
        return std::unexpected(dflashError("DFlash2 attention QKV projection failed", "proj_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttnCore(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale,
    std::size_t activeBlock)
{
    const DFlash2Config& c  = m_config;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const bool ok           = this->m_backend->headRmsNormRope({ m_bufQ, m_bufQ, layer.attnQNorm, c.numQHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, activeBlock, c.rmsEps }).has_value()
        && m_backend->headRmsNormRope({ m_bufK, m_bufK, layer.attnKNorm, c.numKVHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, activeBlock, c.rmsEps }).has_value()
        && m_backend->kvCacheAppendBatch({ layer.kCache, layer.vCache, m_bufK, m_bufV, m_kvLen, kvDim, activeBlock, compute::KvCacheType::F16 }).has_value()
        && m_backend->gqaAttentionBatch({ m_bufAttnOut, m_bufQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, m_kvLen, activeBlock, attnScale, compute::KvCacheType::F16, c.causalAttn }).has_value()
        && matMat(m_bufProjOut, layer.attnOutput, m_bufAttnOut, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufProjOut, m_bufConvDyn, layer.attnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 1 }).has_value()
        && m_backend->add(m_bufX, m_bufX, m_bufConvOut, activeBlock * c.hiddenDim).has_value();
    if (!ok) {
        return std::unexpected(dflashError("DFlash2 attention block failed", "attn_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttention(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale,
    std::size_t activeBlock)
{
    const std::expected<void, herald::types::APIError> ok = this->runDraftAttnQkv(layer, activeBlock);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return runDraftAttnCore(layer, absPos, attnScale, activeBlock);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::downloadDraftReadout(
    std::size_t nDraft,
    std::size_t topK,
    DraftBatchReadout& out)
{
    (void)m_backend->flush();
    out.topK = topK;
    out.gates.resize(nDraft * m_config.selectorRank);
    out.topVals.resize(nDraft * topK);
    out.topIds.resize(nDraft * topK);
    const bool dlOk = m_backend->download(m_bufSelGate, std::as_writable_bytes(std::span(out.gates))).has_value()
        && m_backend->download(m_bufBatchTopKVals, std::as_writable_bytes(std::span(out.topVals))).has_value()
        && m_backend->download(m_bufBatchTopKIds, std::as_writable_bytes(std::span(out.topIds))).has_value();
    if (!dlOk) {
        return std::unexpected(dflashError("Failed to read DFlash2 draft candidates", "download_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::computeAndReadDraftCandidates(
    const DFlash2DraftRequest& request,
    std::size_t nDraft,
    std::size_t activeBlock,
    DraftBatchReadout& out)
{
    const DFlash2Config& c = m_config;
    const std::size_t topK = std::min<std::size_t>(c.selectorTopK, std::min<std::size_t>(request.vocabSize, 256U));

    const DeviceWeight lmHead { .id = request.lmHeadId, .type = request.lmHeadType, .rows = request.vocabSize, .cols = c.hiddenDim };

    bool ok = this->m_backend->rmsNormBatch({ m_bufX, m_bufX, m_outputNorm, c.hiddenDim, activeBlock, c.rmsEps }).has_value()
        && m_backend->copyFloatSlice(m_bufDraftHidden, m_bufX, c.hiddenDim, nDraft * c.hiddenDim).has_value()
        && matMatRaw(m_bufLogits, lmHead, m_bufDraftHidden, nDraft).has_value()
        && matMat(m_bufSelGate, m_selectorHidden, m_bufDraftHidden, nDraft).has_value();
    if (ok) {
        const std::expected<void, compute::ErrorCode> batchTopK = m_backend->topKSelectBatch({ m_bufBatchTopKVals, m_bufBatchTopKIds, m_bufLogits, request.vocabSize, topK, nDraft });
        if (!batchTopK.has_value()) {
            ok = (batchTopK.error() == compute::ErrorCode::NotSupported);
            for (std::size_t slot = 0; ok && (slot < nDraft); ++slot) {
                ok = m_backend->copyFloatSlice(m_bufSlotLogits, m_bufLogits, slot * request.vocabSize, request.vocabSize).has_value()
                    && m_backend->topKSelect(m_bufTopKVals, m_bufTopKIds, m_bufSlotLogits, request.vocabSize, topK).has_value()
                    && m_backend->copyBuffer(m_bufBatchTopKVals, m_bufTopKVals, topK * sizeof(float), slot * topK * sizeof(float), 0).has_value()
                    && m_backend->copyBuffer(m_bufBatchTopKIds, m_bufTopKIds, topK * sizeof(std::uint32_t), slot * topK * sizeof(std::uint32_t), 0).has_value();
            }
        }
    }
    if (!ok) {
        return std::unexpected(dflashError("Failed to compute DFlash2 draft logits", "draft_logits_failed"));
    }
    return downloadDraftReadout(nDraft, topK, out);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftFfn(
    const LayerWeights& layer,
    std::size_t activeBlock)
{
    const DFlash2Config& c = m_config;
    const bool ffnOk       = this->m_backend->rmsNormBatch({ m_bufNorm, m_bufX, layer.ffnNorm, c.hiddenDim, activeBlock, c.rmsEps }).has_value()
        && matMat(m_bufConvDyn, layer.ffnConvProj, m_bufNorm, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufNorm, m_bufConvDyn, layer.ffnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 0 }).has_value()
        && matMat(m_bufFfnGate, layer.ffnGate, m_bufConvOut, activeBlock).has_value()
        && matMat(m_bufFfnUp, layer.ffnUp, m_bufConvOut, activeBlock).has_value()
        && m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, activeBlock * c.ffnDim).has_value()
        && matMat(m_bufProjOut, layer.ffnDown, m_bufFfnGate, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufProjOut, m_bufConvDyn, layer.ffnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 1 }).has_value()
        && m_backend->add(m_bufX, m_bufX, m_bufConvOut, activeBlock * c.hiddenDim).has_value();
    if (!ffnOk) {
        return std::unexpected(dflashError("DFlash2 FFN block failed", "ffn_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftLayer(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale,
    std::size_t activeBlock)
{
    const std::expected<void, herald::types::APIError> ok = this->runDraftAttention(layer, absPos, attnScale, activeBlock);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return runDraftFfn(layer, activeBlock);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::prepareDraftEmbeddings(
    const DFlash2DraftRequest& request,
    std::size_t activeBlock)
{
    const DFlash2Config& c            = m_config;
    const DFlash2TokEmbdView& tokEmbd = *request.tokEmbd;
    if ((request.anchorToken >= tokEmbd.vocabSize) || (c.maskTokenId >= tokEmbd.vocabSize)) {
        return std::unexpected(dflashError("DFlash2 token ID out of range", "invalid_token"));
    }
    m_hDraftEmb.resize(activeBlock * c.hiddenDim);
    std::vector<float>& embHost = m_hDraftEmb;
    std::vector<float> maskEmb(c.hiddenDim);
    if (!dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(request.anchorToken) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, embHost.data())
        || !dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(c.maskTokenId) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, maskEmb.data())) {
        return std::unexpected(dflashError("Unsupported target token embedding format", "unsupported_type"));
    }
    for (std::size_t t = 1; t < activeBlock; ++t) {
        std::memcpy(embHost.data() + t * c.hiddenDim, maskEmb.data(), c.hiddenDim * sizeof(float));
    }
    if (std::abs(c.embeddingScale) > 0.0F) {
        for (float& val : embHost) {
            val *= c.embeddingScale;
        }
    }
    if (!this->m_backend->uploadAsync(m_bufX, std::as_bytes(std::span(embHost)))) {
        return std::unexpected(dflashError("Failed to upload DFlash2 block embeddings", "upload_failed"));
    }
    return { };
}

std::expected<std::optional<std::uint32_t>, herald::types::APIError> DFlash2Drafter::selectDraftTokenHost(
    std::size_t slot,
    std::uint32_t prevTok,
    const DraftBatchReadout& readout,
    const DFlash2DraftRequest& request)
{
    const DFlash2Config& c = m_config;
    const std::size_t topK = readout.topK;
    const std::size_t rank = c.selectorRank;
    const float* gateRow   = readout.gates.data() + slot * rank;
    const std::span<const float> slotVals(readout.topVals.data() + slot * topK, topK);
    const std::span<const std::uint32_t> slotIds(readout.topIds.data() + slot * topK, topK);
    std::vector<float> predVec(rank);
    if ((prevTok >= m_selectorPred.rows)
        || !dequantizeRowDflash(m_selectorPred.data + static_cast<std::size_t>(prevTok) * m_selectorPred.rowBytes, m_selectorPred.type, rank, predVec.data())) {
        return std::unexpected(dflashError("Failed to decode DFlash2 predecessor row", "unsupported_type"));
    }
    for (std::size_t r = 0; r < rank; ++r) {
        predVec[r] *= gateRow[r];
    }
    const std::tuple<const std::byte*, gguf::TensorType, std::size_t, std::size_t> succMeta { m_selectorSucc.data, m_selectorSucc.type, m_selectorSucc.rowBytes, m_selectorSucc.rows };
    std::vector<float> succVec(rank);
    std::vector<float> scores(topK);
    std::size_t bestIdx = 0;
    float bestScore     = -std::numeric_limits<float>::infinity();
    for (std::size_t k = 0; k < topK; ++k) {
        float baseUnary = slotVals[k] * c.logitScale;
        if (c.finalLogitSoftcapping > 0.0F) {
            baseUnary = c.finalLogitSoftcapping * std::tanh(baseUnary / c.finalLogitSoftcapping);
        }
        const std::optional<float> sc = scoreCandidatePair(succMeta, slotIds[k], predVec, succVec, baseUnary);
        if (!sc) {
            return std::unexpected(dflashError("Failed to score DFlash2 candidate", "unsupported_type"));
        }
        scores[k] = *sc;
        if (*sc > bestScore) {
            bestScore = *sc;
            bestIdx   = k;
        }
    }
    const double effPMin = (slot == 0U) ? request.pMin : std::max(request.pMin, request.tailPMin);
    return finalizeDflashSlotChoice(slotIds, scores, { bestScore, bestIdx }, request, effPMin);
}

std::expected<std::vector<std::uint32_t>, herald::types::APIError> DFlash2Drafter::collectSelectedDrafts(
    std::size_t nDraft,
    const DraftBatchReadout& readout,
    const DFlash2DraftRequest& request)
{
    std::vector<std::uint32_t> drafts;
    std::uint32_t prevTok = request.anchorToken;
    for (std::size_t slot = 0; slot < nDraft; ++slot) {
        const std::expected<std::optional<std::uint32_t>, herald::types::APIError> sel = selectDraftTokenHost(slot, prevTok, readout, request);
        if (!sel) {
            return std::unexpected(sel.error());
        }
        if (!*sel) {
            break;
        }
        prevTok = **sel;
        drafts.push_back(prevTok);
    }
    return drafts;
}

std::expected<std::vector<std::uint32_t>, herald::types::APIError> DFlash2Drafter::draftBlock(
    const DFlash2DraftRequest& request)
{
    if (request.outDistributions != nullptr) {
        request.outDistributions->clear();
    }
    const DFlash2Config& c   = m_config;
    const std::size_t nDraft = std::min<std::size_t>(request.maxDrafts, c.blockSize - 1);
    if (nDraft == 0) {
        return std::vector<std::uint32_t> { };
    }
    if ((m_kvLen + nDraft + 1U) > m_kvCap) {
        if ((m_kvCap >= m_maxKvCap) || !growKvCaches(m_kvLen + nDraft + 1U).has_value()) {
            return std::vector<std::uint32_t> { };
        }
    }
    const std::size_t activeBlock                          = nDraft + 1U;
    const std::expected<void, herald::types::APIError> ok3 = prepareDraftEmbeddings(request, activeBlock);
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    const float attnScale = (c.attentionScale > 0.0F) ? c.attentionScale : (1.0F / std::sqrt(static_cast<float>(c.headDim)));
    for (std::size_t li = 0; li < m_layers.size(); ++li) {
        const std::expected<void, herald::types::APIError> ok = this->runDraftLayer(m_layers[li], request.absPos, attnScale, activeBlock);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    DraftBatchReadout readout;
    const std::expected<void, herald::types::APIError> ok2 = computeAndReadDraftCandidates(request, nDraft, activeBlock, readout);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    return collectSelectedDrafts(nDraft, readout, request);
}

} // namespace herald::runner
