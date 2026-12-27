// REQ-007-01, REQ-008, REQ-019-01, REQ-021-01.
#include "DFlash2Kernels.hpp"

namespace herald::runner {

DFlash2Drafter::~DFlash2Drafter() noexcept
{
    releaseBuffers();
}

void DFlash2Drafter::releaseScratchBuffers() noexcept
{
    compute::Backend& b = *m_backend;
    const std::array<compute::BufferId*, 24> bufs {
        &m_bufX, &m_bufNorm, &m_bufConvDyn, &m_bufConvOut, &m_bufQ, &m_bufK, &m_bufV,
        &m_bufAttnOut, &m_bufProjOut, &m_bufFfnGate, &m_bufFfnUp, &m_bufSelGate,
        &m_bufLogits, &m_bufSlotLogits, &m_bufTopKVals, &m_bufTopKIds,
        &m_bufBatchTopKVals, &m_bufBatchTopKIds, &m_bufKvCompact, &m_bufDraftHidden,
        &m_bufInjG, &m_bufInjK, &m_bufInjV, &m_bufTailConcat
    };
    for (compute::BufferId* const id : bufs) {
        releaseComputeBuffer(b, *id);
    }
    m_injectCap       = 0;
    m_compactCapBytes = 0;
}

void DFlash2Drafter::releaseBuffers() noexcept
{
    if (!m_backend) {
        return;
    }
    compute::Backend& b = *m_backend;
    releaseComputeBuffer(b, m_fc.id);
    releaseComputeBuffer(b, m_encOutputNorm);
    releaseComputeBuffer(b, m_outputNorm);
    releaseComputeBuffer(b, m_selectorHidden.id);
    for (LayerWeights& layer : m_layers) {
        const std::array<compute::BufferId*, 17> layerBufs {
            &layer.attnNorm, &layer.attnConvBase, &layer.attnConvProj.id, &layer.attnQ.id, &layer.attnK.id, &layer.attnV.id,
            &layer.attnOutput.id, &layer.attnQNorm, &layer.attnKNorm, &layer.ffnNorm, &layer.ffnConvBase, &layer.ffnConvProj.id,
            &layer.ffnGate.id, &layer.ffnUp.id, &layer.ffnDown.id, &layer.kCache, &layer.vCache
        };
        for (compute::BufferId* const id : layerBufs) {
            releaseComputeBuffer(b, *id);
        }
    }
    this->m_layers.clear();
    this->releaseScratchBuffers();
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromFile(
    std::string_view path,
    std::shared_ptr<compute::Backend> backend,
    std::size_t maxContextTokens)
{
    std::expected<gguf::MappedFile, gguf::ErrorCode> mapped = gguf::MappedFile::openReadOnly(path);
    if (!mapped) {
        return std::unexpected(dflashError("Failed to mmap DFlash2 model: " + std::string(path), "mmap_failed"));
    }
    const std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(mapped->bytes());
    if (!view) {
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 header", "parse_failed"));
    }
    std::expected<void, herald::types::APIError> ok = this->initializeFromView(*view, std::move(backend), maxContextTokens);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    m_mappedFile = std::make_unique<gguf::MappedFile>(std::move(*mapped));
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<compute::Backend> backend,
    std::size_t maxContextTokens)
{
    const std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(buffer);
    if (!view) {
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 buffer", "parse_failed"));
    }
    return this->initializeFromView(*view, std::move(backend), maxContextTokens);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::uploadF32Tensor(
    const gguf::FileView& view,
    std::string_view name,
    compute::BufferId& out) const
{
    const gguf::TensorInfo* const ref = view.findTensor(name);
    if (ref == nullptr) {
        return std::unexpected(dflashError("Missing DFlash2 tensor: " + std::string(name), "missing_tensor"));
    }
    const std::span<const std::byte> data = view.tensorData(*ref);
    std::size_t elems                     = 1;
    for (std::uint32_t d = 0; d < ref->dimensionCount; ++d) {
        elems *= static_cast<std::size_t>(ref->dimensions[d]);
    }
    std::vector<float> tmp(elems);
    if (!dequantizeRowDflash(data.data(), ref->type, elems, tmp.data())) {
        return std::unexpected(dflashError("Unsupported DFlash2 F32 tensor: " + std::string(name), "unsupported_type"));
    }
    const std::expected<compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, std::as_bytes(std::span(tmp)));
    if (!id) {
        return std::unexpected(id.error());
    }
    out = *id;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::uploadMatrixTensor(
    const gguf::FileView& view,
    std::string_view name,
    DeviceWeight& out) const
{
    const gguf::TensorInfo* const ref = view.findTensor(name);
    if ((ref == nullptr) || (ref->dimensionCount < 2)) {
        return std::unexpected(dflashError("Missing DFlash2 matrix: " + std::string(name), "missing_tensor"));
    }
    const std::span<const std::byte> data = view.tensorData(*ref);
    const std::size_t cols                = static_cast<std::size_t>(ref->dimensions[0]);
    const std::size_t rows                = static_cast<std::size_t>(ref->dimensions[1]);
    if (isNativeMatType(ref->type)) {
        const std::expected<compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, data);
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = ref->type, .rows = rows, .cols = cols };
        return { };
    }
    std::vector<float> tmp(rows * cols);
    if (!dequantizeRowDflash(data.data(), ref->type, rows * cols, tmp.data())) {
        return std::unexpected(dflashError("Unsupported DFlash2 matrix: " + std::string(name), "unsupported_type"));
    }
    const std::expected<compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, std::as_bytes(std::span(tmp)));
    if (!id) {
        return std::unexpected(id.error());
    }
    out = DeviceWeight { .id = *id, .type = gguf::TensorType::F32, .rows = rows, .cols = cols };
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::loadSingleLayerTensors(
    const gguf::FileView& view,
    const std::string& prefix,
    LayerWeights& layer) const
{
    const std::array<std::pair<std::string_view, compute::BufferId*>, 5> f32Specs { {
        { "attn_norm.weight", &layer.attnNorm },
        { "attn_conv_base", &layer.attnConvBase },
        { "attn_q_norm.weight", &layer.attnQNorm },
        { "attn_k_norm.weight", &layer.attnKNorm },
        { "ffn_norm.weight", &layer.ffnNorm },
    } };
    for (const std::pair<std::string_view, compute::BufferId*>& spec : f32Specs) {
        const std::expected<void, herald::types::APIError> ok = uploadF32Tensor(view, prefix + std::string(spec.first), *spec.second);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    const std::expected<void, herald::types::APIError> ok2 = uploadF32Tensor(view, prefix + "ffn_conv_base", layer.ffnConvBase);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::array<std::pair<std::string_view, DeviceWeight*>, 9> matSpecs { {
        { "attn_conv_proj.weight", &layer.attnConvProj },
        { "attn_q.weight", &layer.attnQ },
        { "attn_k.weight", &layer.attnK },
        { "attn_v.weight", &layer.attnV },
        { "attn_output.weight", &layer.attnOutput },
        { "ffn_conv_proj.weight", &layer.ffnConvProj },
        { "ffn_gate.weight", &layer.ffnGate },
        { "ffn_up.weight", &layer.ffnUp },
        { "ffn_down.weight", &layer.ffnDown },
    } };
    for (const std::pair<std::string_view, DeviceWeight*>& spec : matSpecs) {
        const std::expected<void, herald::types::APIError> ok = uploadMatrixTensor(view, prefix + std::string(spec.first), *spec.second);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::loadLayerWeights(
    const gguf::FileView& view,
    std::size_t kvRowBytes)
{
    m_layers.resize(m_config.numLayers);
    for (std::uint32_t i = 0; i < m_config.numLayers; ++i) {
        LayerWeights& layer                                   = m_layers[i];
        const std::expected<void, herald::types::APIError> ok = loadSingleLayerTensors(view, "blk." + std::to_string(i) + ".", layer);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        const std::expected<compute::BufferId, compute::ErrorCode> kc = this->m_backend->allocate(m_kvCap * kvRowBytes);
        const std::expected<compute::BufferId, compute::ErrorCode> vc = m_backend->allocate(m_kvCap * kvRowBytes);
        if (!kc || !vc) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 KV cache", "alloc_failed"));
        }
        layer.kCache = *kc;
        layer.vCache = *vc;
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::allocateScratchBuffers(
    std::size_t qDim,
    std::size_t kvDim) noexcept
{
    compute::Backend& b          = *m_backend;
    const DFlash2Config& c       = m_config;
    const std::size_t block      = c.blockSize;
    const std::size_t convDynDim = 2ULL * c.convKernelSize * (c.hiddenDim / c.convGroupSize);
    const std::size_t draftRows  = block - 1;
    const std::array<std::pair<compute::BufferId*, std::size_t>, 17> specs { {
        { &m_bufX, block * c.hiddenDim },
        { &m_bufNorm, block * c.hiddenDim },
        { &m_bufConvDyn, block * convDynDim },
        { &m_bufConvOut, block * c.hiddenDim },
        { &m_bufQ, block * qDim },
        { &m_bufK, block * kvDim },
        { &m_bufV, block * kvDim },
        { &m_bufAttnOut, block * qDim },
        { &m_bufProjOut, block * c.hiddenDim },
        { &m_bufFfnGate, block * c.ffnDim },
        { &m_bufFfnUp, block * c.ffnDim },
        { &m_bufSelGate, draftRows * c.selectorRank },
        { &m_bufLogits, draftRows * m_selectorPred.rows },
        { &m_bufSlotLogits, m_selectorPred.rows },
        { &m_bufTopKVals, 256 },
        { &m_bufBatchTopKVals, draftRows * 256 },
        { &m_bufDraftHidden, draftRows * c.hiddenDim },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : specs) {
        s.first->value = allocF32Buf(b, s.second).value;
        if (*s.first == compute::invalidBufferId) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 scratch buffers", "alloc_failed"));
        }
    }
    const std::expected<compute::BufferId, compute::ErrorCode> topKIds  = b.allocate(256 * sizeof(std::uint32_t));
    const std::expected<compute::BufferId, compute::ErrorCode> batchIds = b.allocate(draftRows * 256 * sizeof(std::uint32_t));
    if (!topKIds || !batchIds) {
        releaseExpectedBuffer(b, topKIds);
        releaseExpectedBuffer(b, batchIds);
        return std::unexpected(dflashError("Failed to allocate DFlash2 scratch buffers", "alloc_failed"));
    }
    m_bufTopKIds.value      = topKIds->value;
    m_bufBatchTopKIds.value = batchIds->value;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromView(
    const gguf::FileView& view,
    std::shared_ptr<compute::Backend> backend,
    std::size_t maxContextTokens)
{
    if (!backend) {
        return std::unexpected(dflashError("DFlash2 backend must not be null", "null_backend"));
    }
    std::expected<DFlash2Config, herald::types::APIError> cfg = parseDFlash2Config(view);
    if (!cfg) {
        return std::unexpected(cfg.error());
    }
    m_backend = std::move(backend);
    m_config  = std::move(*cfg);
    std::tuple<gguf::TensorType, std::size_t, std::size_t, std::size_t> predMeta { };
    std::tuple<gguf::TensorType, std::size_t, std::size_t, std::size_t> succMeta { };
    const bool weightsOk = uploadMatrixTensor(view, "fc.weight", m_fc).has_value()
        && uploadF32Tensor(view, "enc.output_norm.weight", m_encOutputNorm).has_value()
        && uploadF32Tensor(view, "output_norm.weight", m_outputNorm).has_value()
        && uploadMatrixTensor(view, "selector_hidden.weight", m_selectorHidden).has_value()
        && bindDflashHostTable(view, "selector_predecessor.weight", m_selectorPred.data, predMeta)
        && bindDflashHostTable(view, "selector_successor.weight", m_selectorSucc.data, succMeta);
    if (!weightsOk) {
        return std::unexpected(dflashError("Failed to load DFlash2 header tensors", "missing_tensor"));
    }
    std::tie(m_selectorPred.type, m_selectorPred.rowBytes, m_selectorPred.cols, m_selectorPred.rows) = predMeta;
    std::tie(m_selectorSucc.type, m_selectorSucc.rowBytes, m_selectorSucc.cols, m_selectorSucc.rows) = succMeta;
    const std::size_t kvDim                                                                          = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t qDim                                                                           = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t winLimit                                                                       = (m_config.slidingWindow > 0U)
        ? static_cast<std::size_t>(m_config.slidingWindow)
        : std::max<std::size_t>(maxContextTokens, 1U);
    m_maxKvCap                                                                                       = winLimit + m_config.blockSize;
    m_kvCap                                                                                          = (m_config.slidingWindow > 0U) ? m_maxKvCap : std::min<std::size_t>(m_maxKvCap, 4096U + m_config.blockSize);
    const std::expected<void, herald::types::APIError> ok                                            = loadLayerWeights(view, compute::kvCacheRowBytes(compute::KvCacheType::F16, kvDim));
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return allocateScratchBuffers(qDim, kvDim);
}

} // namespace herald::runner
