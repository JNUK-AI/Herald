// REQ-005-03, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-04.
#include "Qwen35DecodeUtils.hpp"

namespace herald::runner {

Qwen35ModelRunner::Qwen35ModelRunner(PassKey key, std::shared_ptr<compute::Backend> backend, Qwen35RunnerOptions options)
    : m_backend { std::move(backend) }
    , m_options { options }
    , m_admission { options.maxConcurrent, options.maxQueued, options.queueTimeoutMs }
{
    (void)key;
}

void Qwen35ModelRunner::releaseBuffers() noexcept
{
    if (!m_backend) {
        return;
    }
    releaseComputeBuffer(*m_backend, m_bufSeenTokens);
    for (compute::BufferId& id : m_ownedBuffers) {
        releaseComputeBuffer(*m_backend, id);
    }
    this->m_ownedBuffers.clear();
}

Qwen35ModelRunner::~Qwen35ModelRunner() noexcept
{
    m_admission.shutdown();
    releaseBuffers();
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::initializeFromFile(std::string_view path)
{
    const std::expected<std::string, herald::types::APIError> resolved = resolveModelPath(path);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }
    std::expected<gguf::MappedFile, gguf::ErrorCode> mapped = gguf::MappedFile::openReadOnly(*resolved);
    if (!mapped) {
        return std::unexpected(runnerError(std::string(gguf::describeError(mapped.error())), "model_load_failed"));
    }
    m_mappedFile = std::move(*mapped);
    return this->initialize(m_mappedFile->bytes());
}

std::expected<compute::BufferId, herald::types::APIError> Qwen35ModelRunner::allocTracked(std::size_t byteSize)
{
    const std::expected<compute::BufferId, compute::ErrorCode> id = this->m_backend->allocate(byteSize);
    if (!id) {
        return std::unexpected(computeErr(id.error(), "backend_alloc_failed"));
    }
    m_ownedBuffers.push_back(*id);
    return *id;
}

bool Qwen35ModelRunner::allocF32(std::size_t count, compute::BufferId& dst)
{
    const std::expected<compute::BufferId, herald::types::APIError> id = allocTracked(count * sizeof(float));
    if (!id) {
        return false;
    }
    dst.value = id->value;
    return true;
}

std::expected<Qwen35ModelRunner::WeightTensor, herald::types::APIError> Qwen35ModelRunner::uploadWeight(
    std::string_view name,
    std::size_t expectedRows,
    std::size_t expectedCols)
{
    const gguf::TensorInfo* const info = m_ggufView->findTensor(name);
    if (!(info != nullptr)) {
        return std::unexpected(runnerError("Missing required tensor: " + std::string(name), "missing_tensor"));
    }
    if (!isSupportedWeightType(info->type)) {
        return std::unexpected(runnerError("Unsupported tensor format for: " + std::string(name), "unsupported_tensor_type"));
    }
    if (info->elementCount() != expectedRows * expectedCols) {
        return std::unexpected(runnerError("Unexpected tensor shape for: " + std::string(name), "invalid_tensor_shape"));
    }
    const std::span<const std::byte> bytes                             = m_ggufView->tensorData(*info);
    const std::expected<compute::BufferId, herald::types::APIError> id = this->allocTracked(bytes.size());
    if (!id) {
        return std::unexpected(id.error());
    }
    const std::expected<void, compute::ErrorCode> up = m_backend->upload(*id, bytes);
    if (!up) {
        return std::unexpected(computeErr(up.error(), "backend_upload_failed"));
    }
    return WeightTensor { .id = *id, .type = info->type, .rows = expectedRows, .cols = expectedCols };
}

bool Qwen35ModelRunner::validateKvCacheType() const noexcept
{
    const std::size_t kvDim      = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t kvRowBytes = compute::kvCacheRowBytes(m_options.kvCacheType, kvDim);
    const bool quantized         = ((m_options.kvCacheType == compute::KvCacheType::Q8_0) || (m_options.kvCacheType == compute::KvCacheType::Q4_0));
    return (kvRowBytes != 0) && (!quantized || ((m_config.headDim % 32) == 0));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::embeddingLookup(
    compute::BufferId dst,
    std::uint32_t tokenId) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (m_tokenEmbd.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->embeddingLookupF32(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->embeddingLookupQ4K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->embeddingLookupQ5K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->embeddingLookupQ6K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    default:
        return std::unexpected(runnerError("Unsupported embedding format", "unsupported_embedding"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "embedding_lookup_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::embeddingLookupBatch(
    compute::BufferId dst,
    compute::BufferId tokenIds,
    std::size_t batch) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (m_tokenEmbd.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->embeddingLookupBatchF32({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->embeddingLookupBatchQ4K({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->embeddingLookupBatchQ5K({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->embeddingLookupBatchQ6K({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    default:
        return std::unexpected(runnerError("Unsupported embedding format", "unsupported_embedding"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "embedding_batch_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::matVec(
    compute::BufferId dst,
    const WeightTensor& w,
    compute::BufferId vec) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (w.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->matVecF32(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->matVecQ4K(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->matVecQ5K(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->matVecQ6K(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q8_0:
        res = m_backend->matVecQ80(dst, w.id, vec, w.rows, w.cols);
        break;
    default:
        return std::unexpected(runnerError("Unsupported weight format", "unsupported_weight"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "matvec_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::matMat(
    compute::BufferId dst,
    const WeightTensor& w,
    compute::BufferId mat,
    std::size_t batch) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (w.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->matMatF32({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->matMatQ4K({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->matMatQ5K({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->matMatQ6K({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q8_0:
        res = m_backend->matMatQ80({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    default:
        return std::unexpected(runnerError("Unsupported weight format", "unsupported_weight"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "matmat_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::parseModelConfig()
{
    if (!hasRequiredQwen35Meta(*m_ggufView)) {
        return std::unexpected(runnerError("Missing required qwen35.* hyperparameters in GGUF metadata", "missing_hparams"));
    }
    const std::uint32_t nextn   = m_ggufView->getUInt32("qwen35.nextn_predict_layers").value_or(0U);
    const std::uint32_t headDim = *m_ggufView->getUInt32("qwen35.attention.key_length");
    this->m_config              = Qwen35Config {
        .numLayers        = *m_ggufView->getUInt32("qwen35.block_count") - nextn,
        .numMtpLayers     = nextn,
        .hiddenDim        = *m_ggufView->getUInt32("qwen35.embedding_length"),
        .ffnDim           = *m_ggufView->getUInt32("qwen35.feed_forward_length"),
        .numQHeads        = *m_ggufView->getUInt32("qwen35.attention.head_count"),
        .numKVHeads       = *m_ggufView->getUInt32("qwen35.attention.head_count_kv"),
        .headDim          = headDim,
        .ropeDim          = m_ggufView->getUInt32("qwen35.rope.dimension_count").value_or(headDim),
        .ropeFreqBase     = m_ggufView->getFloat32("qwen35.rope.freq_base").value_or(10000000.0F),
        .rmsEps           = m_ggufView->getFloat32("qwen35.attention.layer_norm_rms_epsilon").value_or(1e-6F),
        .fullAttnInterval = m_ggufView->getUInt32("qwen35.full_attention_interval").value_or(4U),
        .ssmConvKernel    = *m_ggufView->getUInt32("qwen35.ssm.conv_kernel"),
        .ssmStateSize     = *m_ggufView->getUInt32("qwen35.ssm.state_size"),
        .ssmGroupCount    = *m_ggufView->getUInt32("qwen35.ssm.group_count"),
        .ssmTimeStepRank  = *m_ggufView->getUInt32("qwen35.ssm.time_step_rank"),
        .ssmInnerSize     = *m_ggufView->getUInt32("qwen35.ssm.inner_size"),
        .vocabSize        = static_cast<std::uint32_t>(m_tokenizer->vocabSize()),
        .contextLength    = m_ggufView->getUInt32("qwen35.context_length").value_or(0U)
    };
    if ((m_options.maxContextTokens == 0) || ((m_config.contextLength > 0) && (m_options.maxContextTokens > m_config.contextLength))) {
        return std::unexpected(runnerError("Requested maxContextTokens exceeds model context_length", "invalid_context_length"));
    }
    if (((m_config.ssmTimeStepRank % m_config.ssmGroupCount) != 0) || ((m_config.numQHeads % m_config.numKVHeads) != 0)) {
        return std::unexpected(runnerError("Invalid head divisibility in qwen35 metadata", "invalid_hparams"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadHeaderWeights()
{
    const std::expected<WeightTensor, herald::types::APIError> outNorm = this->uploadWeight("output_norm.weight", m_config.hiddenDim, 1);
    if (!outNorm) {
        return std::unexpected(outNorm.error());
    }
    m_outputNorm                                                      = *outNorm;
    const bool hasSeparateOutput                                      = (m_ggufView->findTensor("output.weight") != nullptr);
    const std::string_view headName                                   = hasSeparateOutput ? "output.weight" : "token_embd.weight";
    const std::expected<WeightTensor, herald::types::APIError> lmHead = uploadWeight(headName, m_config.vocabSize, m_config.hiddenDim);
    if (!lmHead) {
        return std::unexpected(lmHead.error());
    }
    m_lmHead = *lmHead;
    if (!hasSeparateOutput) {
        m_tokenEmbd = m_lmHead;
        return { };
    }
    const std::expected<WeightTensor, herald::types::APIError> embd = uploadWeight("token_embd.weight", m_config.vocabSize, m_config.hiddenDim);
    if (!embd) {
        return std::unexpected(embd.error());
    }
    m_tokenEmbd = *embd;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadRecurrentLayer(
    const std::string& prefix,
    const LayerDims& dims,
    LayerData& layer)
{
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 9> recSpecs { {
        { "attn_qkv.weight", dims.convDim, m_config.hiddenDim, &layer.attnQkv },
        { "attn_gate.weight", dims.valDim, m_config.hiddenDim, &layer.attnGate },
        { "ssm_alpha.weight", m_config.ssmTimeStepRank, m_config.hiddenDim, &layer.ssmAlpha },
        { "ssm_beta.weight", m_config.ssmTimeStepRank, m_config.hiddenDim, &layer.ssmBeta },
        { "ssm_conv1d.weight", dims.convDim, m_config.ssmConvKernel, &layer.ssmConv1d },
        { "ssm_dt.bias", m_config.ssmTimeStepRank, 1, &layer.ssmDtBias },
        { "ssm_a", m_config.ssmTimeStepRank, 1, &layer.ssmA },
        { "ssm_norm.weight", m_config.ssmStateSize, 1, &layer.ssmNorm },
        { "ssm_out.weight", m_config.hiddenDim, dims.valDim, &layer.ssmOut },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : recSpecs) {
        const std::expected<WeightTensor, herald::types::APIError> w = this->uploadWeight(prefix + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::size_t convBytes                                          = dims.convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t stateBytes                                         = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    const std::expected<compute::BufferId, herald::types::APIError> csId = allocTracked(convBytes);
    const std::expected<compute::BufferId, herald::types::APIError> stId = allocTracked(stateBytes);
    if (!csId || !stId) {
        return std::unexpected(runnerError("Failed to allocate DeltaNet state for " + prefix, "state_alloc_failed"));
    }
    layer.convState = *csId;
    layer.ssmState  = *stId;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadAttentionLayer(
    const std::string& prefix,
    const LayerDims& dims,
    LayerData& layer)
{
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 6> attnSpecs { {
        { "attn_q.weight", dims.qFullDim, m_config.hiddenDim, &layer.attnQ },
        { "attn_k.weight", dims.kvDim, m_config.hiddenDim, &layer.attnK },
        { "attn_v.weight", dims.kvDim, m_config.hiddenDim, &layer.attnV },
        { "attn_q_norm.weight", m_config.headDim, 1, &layer.attnQNorm },
        { "attn_k_norm.weight", m_config.headDim, 1, &layer.attnKNorm },
        { "attn_output.weight", m_config.hiddenDim, dims.qDim, &layer.attnOutput },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : attnSpecs) {
        const std::expected<WeightTensor, herald::types::APIError> w = this->uploadWeight(prefix + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::expected<compute::BufferId, herald::types::APIError> kc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    const std::expected<compute::BufferId, herald::types::APIError> vc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    if (!kc || !vc) {
        return std::unexpected(runnerError("Failed to allocate KV cache for " + prefix, "kv_alloc_failed"));
    }
    layer.kCache = *kc;
    layer.vCache = *vc;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadSingleLayer(std::uint32_t layerIdx, const LayerDims& dims)
{
    LayerData layer;
    const std::string prefix = "blk." + std::to_string(layerIdx) + ".";
    layer.isRecurrent        = ((layerIdx + 1) % m_config.fullAttnInterval) != 0;
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 5> commonSpecs { {
        { "attn_norm.weight", m_config.hiddenDim, 1, &layer.attnNorm },
        { "post_attention_norm.weight", m_config.hiddenDim, 1, &layer.postAttnNorm },
        { "ffn_gate.weight", m_config.ffnDim, m_config.hiddenDim, &layer.ffnGate },
        { "ffn_up.weight", m_config.ffnDim, m_config.hiddenDim, &layer.ffnUp },
        { "ffn_down.weight", m_config.hiddenDim, m_config.ffnDim, &layer.ffnDown },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : commonSpecs) {
        const std::expected<WeightTensor, herald::types::APIError> w = uploadWeight(prefix + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
        ? loadRecurrentLayer(prefix, dims, layer)
        : loadAttentionLayer(prefix, dims, layer);
    if (!sub) {
        return std::unexpected(sub.error());
    }
    m_layers.push_back(std::move(layer));
    return { };
}

bool Qwen35ModelRunner::allocateBatchScratch(const LayerDims& dims)
{
    const std::array<std::pair<compute::BufferId*, std::size_t>, 22> specs { {
        { &m_bufTokenIds, maxPrefillBatch },
        { &m_bufBX, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufBNorm, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufBProj, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufBFfnGate, maxPrefillBatch * m_config.ffnDim },
        { &m_bufBFfnUp, maxPrefillBatch * m_config.ffnDim },
        { &m_bufBQkv, maxPrefillBatch * dims.convDim },
        { &m_bufBConvOut, maxPrefillBatch * dims.convDim },
        { &m_bufBZGate, maxPrefillBatch * dims.valDim },
        { &m_bufBAlpha, maxPrefillBatch * m_config.ssmTimeStepRank },
        { &m_bufBBeta, maxPrefillBatch * m_config.ssmTimeStepRank },
        { &m_bufBDecay, maxPrefillBatch * m_config.ssmTimeStepRank },
        { &m_bufBGdnQ, maxPrefillBatch * dims.valDim },
        { &m_bufBGdnK, maxPrefillBatch * dims.valDim },
        { &m_bufBGdnV, maxPrefillBatch * dims.valDim },
        { &m_bufBGdnOut, maxPrefillBatch * dims.valDim },
        { &m_bufBQFull, maxPrefillBatch * dims.qFullDim },
        { &m_bufBQ, maxPrefillBatch * dims.qDim },
        { &m_bufBQGate, maxPrefillBatch * dims.qDim },
        { &m_bufBK, maxPrefillBatch * dims.kvDim },
        { &m_bufBV, maxPrefillBatch * dims.kvDim },
        { &m_bufBAttnOut, maxPrefillBatch * dims.qDim },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : specs) {
        if (!this->allocF32(s.second, *s.first)) {
            return false;
        }
    }
    return true;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::allocateScratchBuffers(const LayerDims& dims)
{
    const std::array<std::pair<compute::BufferId*, std::size_t>, 27> specs { {
        { &m_bufX, m_config.hiddenDim },
        { &m_bufNorm, m_config.hiddenDim },
        { &m_bufProj, m_config.hiddenDim },
        { &m_bufFfnGate, m_config.ffnDim },
        { &m_bufFfnUp, m_config.ffnDim },
        { &m_bufQkv, dims.convDim },
        { &m_bufConvOut, dims.convDim },
        { &m_bufZGate, dims.valDim },
        { &m_bufAlpha, m_config.ssmTimeStepRank },
        { &m_bufBeta, m_config.ssmTimeStepRank },
        { &m_bufDecay, m_config.ssmTimeStepRank },
        { &m_bufGdnQ, dims.valDim },
        { &m_bufGdnK, dims.valDim },
        { &m_bufGdnV, dims.valDim },
        { &m_bufGdnOut, dims.valDim },
        { &m_bufQFull, dims.qFullDim },
        { &m_bufQ, dims.qDim },
        { &m_bufQGate, dims.qDim },
        { &m_bufK, dims.kvDim },
        { &m_bufV, dims.kvDim },
        { &m_bufAttnOut, dims.qDim },
        { &m_bufLogits, m_config.vocabSize },
        { &m_bufArgmaxVal, 1 },
        { &m_bufArgmaxIdx, 1 },
        { &m_bufTopVals, 512 },
        { &m_bufTopIds, 512 },
        { &m_bufTopCount, 1 },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : specs) {
        if (!this->allocF32(s.second, *s.first)) {
            return std::unexpected(runnerError("Failed to allocate runner scratch buffers", "scratch_alloc_failed"));
        }
    }
    if (!allocateBatchScratch(dims)) {
        return std::unexpected(runnerError("Failed to allocate batch scratch buffers", "scratch_alloc_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadMtpLayer(const LayerDims& dims)
{
    m_mtpDraftCount       = std::clamp<std::size_t>(m_options.mtpDraftTokens, 1, maxMtpDrafts);
    const std::string pfx = "blk." + std::to_string(m_config.numLayers) + ".";
    if (!m_options.enableMtp || (m_config.numMtpLayers < 1) || (m_ggufView->findTensor(pfx + "nextn.eh_proj.weight") == nullptr)) {
        return { };
    }
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 15> specs { {
        { "nextn.enorm.weight", m_config.hiddenDim, 1, &m_mtp.enorm },
        { "nextn.hnorm.weight", m_config.hiddenDim, 1, &m_mtp.hnorm },
        { "nextn.eh_proj.weight", m_config.hiddenDim, m_config.hiddenDim * 2, &m_mtp.ehProj },
        { "nextn.shared_head_norm.weight", m_config.hiddenDim, 1, &m_mtp.sharedHeadNorm },
        { "attn_norm.weight", m_config.hiddenDim, 1, &m_mtp.attnNorm },
        { "attn_q.weight", dims.qFullDim, m_config.hiddenDim, &m_mtp.attnQ },
        { "attn_k.weight", dims.kvDim, m_config.hiddenDim, &m_mtp.attnK },
        { "attn_v.weight", dims.kvDim, m_config.hiddenDim, &m_mtp.attnV },
        { "attn_q_norm.weight", m_config.headDim, 1, &m_mtp.attnQNorm },
        { "attn_k_norm.weight", m_config.headDim, 1, &m_mtp.attnKNorm },
        { "attn_output.weight", m_config.hiddenDim, dims.qDim, &m_mtp.attnOutput },
        { "post_attention_norm.weight", m_config.hiddenDim, 1, &m_mtp.postAttnNorm },
        { "ffn_gate.weight", m_config.ffnDim, m_config.hiddenDim, &m_mtp.ffnGate },
        { "ffn_up.weight", m_config.ffnDim, m_config.hiddenDim, &m_mtp.ffnUp },
        { "ffn_down.weight", m_config.hiddenDim, m_config.ffnDim, &m_mtp.ffnDown },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : specs) {
        const std::expected<WeightTensor, herald::types::APIError> w = uploadWeight(pfx + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::expected<compute::BufferId, herald::types::APIError> kc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    const std::expected<compute::BufferId, herald::types::APIError> vc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    if (!kc || !vc) {
        return std::unexpected(runnerError("Failed to allocate MTP KV cache", "mtp_kv_alloc_failed"));
    }
    m_mtp.kCache.value = kc->value;
    m_mtp.vCache.value = vc->value;
    m_mtp.loaded       = true;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::allocateMtpScratch()
{
    if (!m_mtp.loaded) {
        return { };
    }
    const std::array<std::pair<compute::BufferId*, std::size_t>, 7> mtpSpecs { {
        { &m_bufMtpLastHidden, m_config.hiddenDim },
        { &m_bufMtpHidden, m_config.hiddenDim },
        { &m_bufMtpEmb, m_config.hiddenDim },
        { &m_bufMtpConcat, m_config.hiddenDim * 2 },
        { &m_bufMtpBEmb, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufMtpBConcat, maxPrefillBatch * m_config.hiddenDim * 2 },
        { &m_bufMtpBH, (maxMtpDrafts + 2) * m_config.hiddenDim },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : mtpSpecs) {
        if (!this->allocF32(s.second, *s.first)) {
            return std::unexpected(runnerError("Failed to allocate MTP scratch buffers", "mtp_scratch_alloc_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::allocateSpecSnapshots(const LayerDims& dims)
{
    const std::size_t specDraftCount = m_options.specConfig.enabled() ? (m_options.specConfig.validated().specK - 1) : 0;
    const std::size_t snapSlotCount  = std::max(m_mtp.loaded ? m_mtpDraftCount : 0U, specDraftCount);
    if (snapSlotCount == 0) {
        return allocateMtpScratch();
    }
    const std::size_t convBytes  = dims.convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t stateBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    for (LayerData& layer : m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        for (std::size_t s = 0; s < snapSlotCount; ++s) {
            const std::expected<compute::BufferId, herald::types::APIError> cs = this->allocTracked(convBytes);
            const std::expected<compute::BufferId, herald::types::APIError> ss = allocTracked(stateBytes);
            if (!cs || !ss) {
                return std::unexpected(runnerError("Failed to allocate speculative recurrent snapshots", "mtp_snap_alloc_failed"));
            }
            layer.convStateSnaps[s] = *cs;
            layer.ssmStateSnaps[s]  = *ss;
        }
    }
    if (!allocF32((maxMtpDrafts + 1) * m_config.vocabSize, m_bufVerifyLogits)) {
        return std::unexpected(runnerError("Failed to allocate verify logit buffer", "mtp_scratch_alloc_failed"));
    }
    return allocateMtpScratch();
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::initialize(std::span<const std::byte> buffer)
{
    std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(buffer);
    if (!view) {
        return std::unexpected(runnerError(std::string(gguf::describeError(view.error())), "model_parse_failed"));
    }
    m_ggufView                                 = std::move(*view);
    const std::optional<std::string_view> arch = m_ggufView->getString("general.architecture");
    if (!arch || (*arch != "qwen35")) {
        return std::unexpected(runnerError("Expected general.architecture == 'qwen35'", "unsupported_architecture"));
    }
    std::expected<tokenizer::BpeTokenizer, tokenizer::ErrorCode> tok = tokenizer::BpeTokenizer::fromGguf(*m_ggufView);
    if (!tok) {
        return std::unexpected(runnerError(std::string(tokenizer::describeError(tok.error())), "tokenizer_load_failed"));
    }
    m_tokenizer                                            = std::move(*tok);
    const std::expected<void, herald::types::APIError> ok5 = this->parseModelConfig();
    if (!ok5) {
        return std::unexpected(ok5.error());
    }
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::expected<void, herald::types::APIError> ok4 = loadHeaderWeights();
    if (!ok4) {
        return std::unexpected(ok4.error());
    }
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t kvDim  = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const LayerDims dims {
        .convDim = keyDim * 2 + valDim, .valDim = valDim, .qFullDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim * 2, .qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim, .kvDim = kvDim, .kvRowBytes = compute::kvCacheRowBytes(m_options.kvCacheType, kvDim)
    };
    m_layers.reserve(m_config.numLayers);
    for (std::uint32_t layer = 0; layer < m_config.numLayers; ++layer) {
        const std::expected<void, herald::types::APIError> ok = loadSingleLayer(layer, dims);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    const std::expected<void, herald::types::APIError> ok3 = allocateScratchBuffers(dims);
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    const std::expected<void, herald::types::APIError> ok2 = loadMtpLayer(dims);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    return allocateSpecSnapshots(dims);
}

} // namespace herald::runner
