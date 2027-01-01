// REQ-007-01, REQ-008, REQ-025-05.
#include "herald/runner/Qwen3EmbeddingRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>

namespace herald::runner {

namespace {

    /// @brief Constructs a `500` server `APIError` for Qwen3 embedding failures (`REQ-025-05`).
    [[nodiscard]] herald::types::APIError embedError(std::string message, std::string code = "embedding_failed")
    {
        return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Converts a `compute::ErrorCode` into a `500` `APIError` (`REQ-025-05`).
    [[nodiscard]] herald::types::APIError embedComputeErr(compute::ErrorCode code, std::string tag)
    {
        return embedError("Compute backend error during embedding: " + std::string(compute::describeError(code)), std::move(tag));
    }

    /// @brief Reports whether a projection tensor type is supported by `compute::Backend` (`REQ-025-05`).
    [[nodiscard]] bool isSupportedProjType(gguf::TensorType type) noexcept
    {
        switch (type) {
        case gguf::TensorType::F32:
        case gguf::TensorType::F16:
        case gguf::TensorType::Q4_K:
        case gguf::TensorType::Q5_K:
        case gguf::TensorType::Q6_K:
        case gguf::TensorType::Q8_0:
            return true;
        default:
            return false;
        }
    }

    /// @brief Computes byte stride for one row of `token_embd.weight` (`REQ-025-05`).
    [[nodiscard]] std::size_t embeddingRowBytes(gguf::TensorType type, std::size_t cols) noexcept
    {
        switch (type) {
        case gguf::TensorType::F32:
            return cols * sizeof(float);
        case gguf::TensorType::F16:
        case gguf::TensorType::BF16:
            return cols * sizeof(std::uint16_t);
        case gguf::TensorType::Q8_0:
            return (cols % gguf::q80BlockElements == 0U) ? ((cols / gguf::q80BlockElements) * gguf::q80BlockBytes) : 0U;
        case gguf::TensorType::Q4_K:
            return (cols % gguf::superBlockElements == 0U) ? ((cols / gguf::superBlockElements) * gguf::q4KBlockBytes) : 0U;
        case gguf::TensorType::Q5_K:
            return (cols % gguf::superBlockElements == 0U) ? ((cols / gguf::superBlockElements) * gguf::q5KBlockBytes) : 0U;
        case gguf::TensorType::Q6_K:
            return (cols % gguf::superBlockElements == 0U) ? ((cols / gguf::superBlockElements) * gguf::q6KBlockBytes) : 0U;
        default:
            return 0U;
        }
    }

    /// @brief Reads `qwen3.attention.head_count_kv` supporting scalar or array metadata (`REQ-025-05`).
    [[nodiscard]] std::optional<std::uint32_t> readKvHeadCount(const gguf::FileView& view) noexcept
    {
        const std::optional<std::uint32_t> scalar = view.getUInt32("qwen3.attention.head_count_kv");
        if (scalar.has_value()) {
            return scalar;
        }
        const std::vector<std::uint32_t>* const uArr = view.getUInt32Array("qwen3.attention.head_count_kv");
        if ((uArr != nullptr) && !uArr->empty()) {
            return uArr->front();
        }
        const std::vector<std::int32_t>* const iArr = view.getInt32Array("qwen3.attention.head_count_kv");
        if ((iArr != nullptr) && !iArr->empty() && (iArr->front() > 0)) {
            return static_cast<std::uint32_t>(iArr->front());
        }
        return std::nullopt;
    }

    /// @brief Reports whether all required Qwen3 hyperparameter optionals are present and positive (`REQ-025-05`).
    [[nodiscard]] bool hasPositiveDim(const std::optional<std::uint32_t>& value) noexcept
    {
        return value.has_value() && (*value > 0U);
    }

    /// @brief Finds the exclusive end index of a packed micro-batch starting at `start` (`REQ-025-05`).
    [[nodiscard]] std::size_t packMicroBatchEnd(
        std::span<const std::vector<std::uint32_t>> seqs,
        std::size_t start,
        std::size_t maxBatchTokens) noexcept
    {
        std::size_t idx         = start;
        std::size_t batchTokens = 0U;
        while ((idx < seqs.size()) && (seqs[idx].size() <= maxBatchTokens)) {
            if ((idx > start) && (batchTokens + seqs[idx].size() > maxBatchTokens)) {
                break;
            }
            batchTokens += seqs[idx].size();
            ++idx;
        }
        return idx;
    }

    /// @brief Validates token sequence lengths and vocabulary bounds (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> validateTokenSequences(
        std::span<const std::vector<std::uint32_t>> seqs,
        std::size_t maxContext,
        std::uint32_t vocabSize,
        std::uint64_t& outTotalTokens)
    {
        for (const std::vector<std::uint32_t>& seq : seqs) {
            if (seq.empty()) {
                return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Input sequence must not be empty", "invalid_request_error", "invalid_input_length", "input"));
            }
            if (seq.size() > maxContext) {
                return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Input sequence length exceeds configured context length", "invalid_request_error", "context_length_exceeded", "input"));
            }
            for (const std::uint32_t id : seq) {
                if (id >= vocabSize) {
                    return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Token ID exceeds vocabulary size", "invalid_request_error", "invalid_token_id", "input"));
                }
            }
            outTotalTokens += seq.size();
        }
        return { };
    }

} // namespace

Qwen3EmbeddingRunner::Qwen3EmbeddingRunner(
    PassKey key,
    std::shared_ptr<compute::Backend> backend,
    Qwen3EmbeddingOptions options)
    : m_backend(std::move(backend))
    , m_options(options)
    , m_admission(options.maxConcurrent, options.maxQueued, options.queueTimeoutMs)
    , m_maxBatchTokens((options.maxBatchTokens > 0U)
              ? options.maxBatchTokens
              : (((m_backend != nullptr) && (m_backend->info().kind == compute::BackendKind::CpuReference)) ? 2048U : 512U))
{
    (void)key;
}

std::expected<std::unique_ptr<Qwen3EmbeddingRunner>, herald::types::APIError> Qwen3EmbeddingRunner::loadFromFile(
    std::string_view path,
    std::shared_ptr<compute::Backend> backend,
    Qwen3EmbeddingOptions options)
{
    if (!backend) {
        return std::unexpected(embedError("Compute backend is null", "invalid_backend"));
    }
    std::unique_ptr<Qwen3EmbeddingRunner> runner    = std::make_unique<Qwen3EmbeddingRunner>(PassKey { }, std::move(backend), options);
    std::expected<void, herald::types::APIError> ok = runner->initializeFromFile(path);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return runner;
}

std::expected<std::unique_ptr<Qwen3EmbeddingRunner>, herald::types::APIError> Qwen3EmbeddingRunner::loadFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<compute::Backend> backend,
    Qwen3EmbeddingOptions options)
{
    if (!backend) {
        return std::unexpected(embedError("Compute backend is null", "invalid_backend"));
    }
    std::unique_ptr<Qwen3EmbeddingRunner> runner    = std::make_unique<Qwen3EmbeddingRunner>(PassKey { }, std::move(backend), options);
    std::expected<void, herald::types::APIError> ok = runner->initialize(buffer);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return runner;
}

Qwen3EmbeddingRunner::~Qwen3EmbeddingRunner() noexcept
{
    m_admission.shutdown();
    releaseBuffers();
}

void Qwen3EmbeddingRunner::releaseBuffers() noexcept
{
    if (!m_backend) {
        return;
    }
    releaseComputeBuffer(*m_backend, m_bufKCache);
    releaseComputeBuffer(*m_backend, m_bufVCache);
    for (compute::BufferId& id : m_ownedBuffers) {
        releaseComputeBuffer(*m_backend, id);
    }
    m_ownedBuffers.clear();
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::initializeFromFile(std::string_view path)
{
    const std::expected<std::string, herald::types::APIError> resolved = resolveModelPath(path);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }
    std::expected<gguf::MappedFile, gguf::ErrorCode> mapped = gguf::MappedFile::openReadOnly(*resolved);
    if (!mapped) {
        return std::unexpected(embedError(std::string(gguf::describeError(mapped.error())), "model_load_failed"));
    }
    m_mappedFile = std::move(*mapped);
    return initialize(m_mappedFile->bytes());
}

std::expected<compute::BufferId, herald::types::APIError> Qwen3EmbeddingRunner::allocTracked(std::size_t byteSize)
{
    const std::expected<compute::BufferId, compute::ErrorCode> id = m_backend->allocate(byteSize);
    if (!id) {
        return std::unexpected(embedComputeErr(id.error(), "backend_alloc_failed"));
    }
    m_ownedBuffers.push_back(*id);
    return *id;
}

bool Qwen3EmbeddingRunner::allocF32(std::size_t count, compute::BufferId& dst)
{
    const std::expected<compute::BufferId, herald::types::APIError> id = allocTracked(count * sizeof(float));
    if (!id) {
        return false;
    }
    dst = *id;
    return true;
}

std::expected<Qwen3EmbeddingRunner::WeightTensor, herald::types::APIError> Qwen3EmbeddingRunner::uploadWeight(
    std::string_view name,
    std::size_t expectedRows,
    std::size_t expectedCols)
{
    const gguf::TensorInfo* const info = m_ggufView->findTensor(name);
    if (info == nullptr) {
        return std::unexpected(embedError("Missing required tensor: " + std::string(name), "missing_tensor"));
    }
    if (!isSupportedProjType(info->type)) {
        return std::unexpected(embedError("Unsupported tensor format for: " + std::string(name), "unsupported_tensor_type"));
    }
    if (info->elementCount() != expectedRows * expectedCols) {
        return std::unexpected(embedError("Unexpected tensor shape for: " + std::string(name), "invalid_tensor_shape"));
    }
    const std::span<const std::byte> bytes                             = m_ggufView->tensorData(*info);
    const std::expected<compute::BufferId, herald::types::APIError> id = allocTracked(bytes.size());
    if (!id) {
        return std::unexpected(id.error());
    }
    const std::expected<void, compute::ErrorCode> up = m_backend->upload(*id, bytes);
    if (!up) {
        return std::unexpected(embedComputeErr(up.error(), "backend_upload_failed"));
    }
    return WeightTensor { .id = *id, .type = info->type, .rows = expectedRows, .cols = expectedCols };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::parseModelConfig()
{
    const std::optional<std::uint32_t> layers = m_ggufView->getUInt32("qwen3.block_count");
    const std::optional<std::uint32_t> hidden = m_ggufView->getUInt32("qwen3.embedding_length");
    const std::optional<std::uint32_t> ffn    = m_ggufView->getUInt32("qwen3.feed_forward_length");
    const std::optional<std::uint32_t> qHeads = m_ggufView->getUInt32("qwen3.attention.head_count");
    const std::optional<std::uint32_t> kvH    = readKvHeadCount(*m_ggufView);
    const bool dimsOk                         = hasPositiveDim(layers) && hasPositiveDim(hidden) && hasPositiveDim(ffn) && hasPositiveDim(qHeads) && hasPositiveDim(kvH);
    if (!dimsOk) {
        return std::unexpected(embedError("Missing required qwen3.* hyperparameters in GGUF metadata", "missing_hparams"));
    }
    const std::uint32_t pooling = m_ggufView->getUInt32("qwen3.pooling_type").value_or(3U);
    if (pooling != 3U) {
        return std::unexpected(embedError("Only last-token pooling (qwen3.pooling_type == 3) is supported", "unsupported_pooling"));
    }
    const std::uint32_t headDim = m_ggufView->getUInt32("qwen3.attention.key_length").value_or(*hidden / *qHeads);
    if ((headDim == 0U) || ((headDim % 2U) != 0U) || ((*qHeads % *kvH) != 0U)) {
        return std::unexpected(embedError("Invalid head dimensions or divisibility in qwen3 metadata", "invalid_hparams"));
    }
    const std::uint32_t ctxLen = m_ggufView->getUInt32("qwen3.context_length").value_or(32768U);
    m_config                   = Qwen3EmbeddingConfig {
        .numLayers     = *layers,
        .hiddenDim     = *hidden,
        .ffnDim        = *ffn,
        .numQHeads     = *qHeads,
        .numKVHeads    = *kvH,
        .headDim       = headDim,
        .ropeFreqBase  = m_ggufView->getFloat32("qwen3.rope.freq_base").value_or(1000000.0F),
        .rmsEps        = m_ggufView->getFloat32("qwen3.attention.layer_norm_rms_epsilon").value_or(1e-6F),
        .contextLength = ctxLen,
        .vocabSize     = static_cast<std::uint32_t>(m_tokenizer->vocabSize()),
        .addEosToken   = m_ggufView->getBool("tokenizer.ggml.add_eos_token").value_or(false)
    };
    m_effectiveMaxContext = (m_options.maxContextTokens == 0U) ? ctxLen : std::min<std::size_t>(m_options.maxContextTokens, ctxLen);
    m_eosTokenId          = m_tokenizer->eosTokenId();
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::loadHeaderWeights()
{
    const gguf::TensorInfo* const embInfo = m_ggufView->findTensor("token_embd.weight");
    if (embInfo == nullptr) {
        return std::unexpected(embedError("Missing required tensor: token_embd.weight", "missing_tensor"));
    }
    if (embInfo->elementCount() != static_cast<std::size_t>(m_config.vocabSize) * m_config.hiddenDim) {
        return std::unexpected(embedError("Unexpected tensor shape for token_embd.weight", "invalid_tensor_shape"));
    }
    m_tokenEmbdRowBytes = embeddingRowBytes(embInfo->type, m_config.hiddenDim);
    if ((m_config.vocabSize == 0U) || (m_tokenEmbdRowBytes == 0U)
        || (m_tokenEmbdRowBytes > std::numeric_limits<std::size_t>::max() / m_config.vocabSize)) {
        return std::unexpected(embedError("Unsupported token_embd.weight quantisation format", "unsupported_embedding"));
    }
    m_tokenEmbdSpan = m_ggufView->tensorData(*embInfo);
    if (m_tokenEmbdSpan.size() < static_cast<std::size_t>(m_config.vocabSize) * m_tokenEmbdRowBytes) {
        return std::unexpected(embedError("Truncated token_embd.weight tensor data", "invalid_tensor_shape"));
    }
    m_tokenEmbdType                                                    = embInfo->type;
    const std::expected<WeightTensor, herald::types::APIError> outNorm = uploadWeight("output_norm.weight", m_config.hiddenDim, 1);
    if (!outNorm) {
        return std::unexpected(outNorm.error());
    }
    if (outNorm->type != gguf::TensorType::F32) {
        return std::unexpected(embedError("output_norm.weight must be FP32", "unsupported_norm_type"));
    }
    m_outputNorm                               = *outNorm;
    const gguf::TensorInfo* const normInfo     = m_ggufView->findTensor("output_norm.weight");
    const std::span<const std::byte> normBytes = m_ggufView->tensorData(*normInfo);
    if (normBytes.size() < static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float)) {
        return std::unexpected(embedError("Truncated output_norm.weight tensor data", "invalid_tensor_shape"));
    }
    m_hostOutputNorm.resize(m_config.hiddenDim);
    std::memcpy(m_hostOutputNorm.data(), normBytes.data(), m_config.hiddenDim * sizeof(float));
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::loadSingleLayer(std::uint32_t layerIdx)
{
    const std::string p = "blk." + std::to_string(layerIdx) + ".";
    const std::size_t h = m_config.hiddenDim;
    const std::size_t q = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t k = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t f = m_config.ffnDim;

    LayerWeights layer;
    const std::pair<const char*, std::tuple<WeightTensor*, std::size_t, std::size_t>> specs[] = {
        { "attn_norm.weight", { &layer.attnNorm, h, 1U } },
        { "attn_q.weight", { &layer.attnQ, q, h } },
        { "attn_k.weight", { &layer.attnK, k, h } },
        { "attn_v.weight", { &layer.attnV, k, h } },
        { "attn_q_norm.weight", { &layer.attnQNorm, m_config.headDim, 1U } },
        { "attn_k_norm.weight", { &layer.attnKNorm, m_config.headDim, 1U } },
        { "attn_output.weight", { &layer.attnOutput, h, q } },
        { "ffn_norm.weight", { &layer.ffnNorm, h, 1U } },
        { "ffn_gate.weight", { &layer.ffnGate, f, h } },
        { "ffn_up.weight", { &layer.ffnUp, f, h } },
        { "ffn_down.weight", { &layer.ffnDown, h, f } }
    };
    for (const auto& [suffix, target] : specs) {
        const std::expected<WeightTensor, herald::types::APIError> w = uploadWeight(p + suffix, std::get<1>(target), std::get<2>(target));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<0>(target) = *w;
    }
    const bool normsF32 = (layer.attnNorm.type == gguf::TensorType::F32)
        && (layer.attnQNorm.type == gguf::TensorType::F32)
        && (layer.attnKNorm.type == gguf::TensorType::F32)
        && (layer.ffnNorm.type == gguf::TensorType::F32);
    if (!normsF32) {
        return std::unexpected(embedError("Per-layer norm tensors must be FP32", "unsupported_norm_type"));
    }
    m_layers.push_back(layer);
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::allocateScratchBuffers()
{
    const std::size_t b  = m_maxBatchTokens;
    const std::size_t h  = m_config.hiddenDim;
    const std::size_t q  = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kv = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t f  = m_config.ffnDim;

    const std::pair<std::size_t, compute::BufferId*> plan[] = {
        { b * h, &m_bufX },
        { b * h, &m_bufNorm },
        { b * h, &m_bufProj },
        { b * q, &m_bufQ },
        { b * kv, &m_bufK },
        { b * kv, &m_bufV },
        { b * q, &m_bufAttnOut },
        { b * f, &m_bufFfnGate },
        { b * f, &m_bufFfnUp }
    };
    for (const auto& [count, dst] : plan) {
        if (!allocF32(count, *dst)) {
            return std::unexpected(embedError("Failed to allocate Qwen3 embedding scratch buffers", "backend_alloc_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::ensureSeqSliceBuffers()
{
    if (m_bufSeqQ != compute::invalidBufferId) {
        return { };
    }
    const std::size_t b                                     = m_maxBatchTokens;
    const std::size_t q                                     = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kv                                    = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::pair<std::size_t, compute::BufferId*> plan[] = {
        { b * q, &m_bufSeqQ },
        { b * kv, &m_bufSeqK },
        { b * kv, &m_bufSeqV },
        { b * q, &m_bufSeqOut }
    };
    for (const auto& [count, dst] : plan) {
        if (!allocF32(count, *dst)) {
            return std::unexpected(embedError("Failed to allocate sequence slice scratch buffers", "backend_alloc_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::ensureKvCapacity(std::size_t neededTokens)
{
    if (neededTokens <= m_kvCapTokens) {
        return { };
    }
    if (neededTokens > m_effectiveMaxContext) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::BadRequest,
            "Input sequence exceeds configured context length",
            "invalid_request_error",
            "context_length_exceeded",
            "input"));
    }
    const std::size_t kvDim                                        = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t bytes                                        = neededTokens * kvDim * sizeof(float);
    const std::expected<compute::BufferId, compute::ErrorCode> kId = m_backend->allocate(bytes);
    const std::expected<compute::BufferId, compute::ErrorCode> vId = m_backend->allocate(bytes);
    if (!kId || !vId) {
        if (kId) {
            releaseComputeBufferId(*m_backend, *kId);
        }
        if (vId) {
            releaseComputeBufferId(*m_backend, *vId);
        }
        return std::unexpected(embedError("Failed to grow shared KV cache for embedding sequence", "backend_alloc_failed"));
    }
    releaseComputeBuffer(*m_backend, m_bufKCache);
    releaseComputeBuffer(*m_backend, m_bufVCache);
    m_bufKCache   = *kId;
    m_bufVCache   = *vId;
    m_kvCapTokens = neededTokens;
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::initialize(std::span<const std::byte> buffer)
{
    std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(buffer);
    if (!view) {
        return std::unexpected(embedError(std::string(gguf::describeError(view.error())), "invalid_gguf"));
    }
    m_ggufView                                 = std::move(*view);
    const std::optional<std::string_view> arch = m_ggufView->getString("general.architecture");
    if (!arch.has_value() || (*arch != "qwen3")) {
        return std::unexpected(embedError("Expected GGUF general.architecture == 'qwen3'", "unsupported_architecture"));
    }
    std::expected<tokenizer::BpeTokenizer, tokenizer::ErrorCode> tok = tokenizer::BpeTokenizer::fromGguf(*m_ggufView);
    if (!tok) {
        return std::unexpected(embedError(std::string(tokenizer::describeError(tok.error())), "tokenizer_load_failed"));
    }
    m_tokenizer                                              = std::move(*tok);
    const std::expected<void, herald::types::APIError> cfgOk = parseModelConfig();
    if (!cfgOk) {
        return cfgOk;
    }
    const std::expected<void, herald::types::APIError> hdrOk = loadHeaderWeights();
    if (!hdrOk) {
        return hdrOk;
    }
    m_layers.reserve(m_config.numLayers);
    for (std::uint32_t i = 0; i < m_config.numLayers; ++i) {
        const std::expected<void, herald::types::APIError> layerOk = loadSingleLayer(i);
        if (!layerOk) {
            releaseBuffers();
            return layerOk;
        }
    }
    const std::expected<void, herald::types::APIError> scratchOk = allocateScratchBuffers();
    if (!scratchOk) {
        releaseBuffers();
        return scratchOk;
    }
    return { };
}

bool Qwen3EmbeddingRunner::tryAcquireSlot() noexcept
{
    return m_admission.acquire();
}

void Qwen3EmbeddingRunner::releaseSlot() noexcept
{
    m_admission.release();
}

void Qwen3EmbeddingRunner::cancelQueuedSlots() noexcept
{
    m_admission.shutdown();
}

std::expected<std::vector<std::vector<std::uint32_t>>, herald::types::APIError> Qwen3EmbeddingRunner::prepareSequences(
    const herald::types::EmbeddingRequest& request,
    std::uint64_t& outTotalTokens) const
{
    std::vector<std::vector<std::uint32_t>> seqs;
    outTotalTokens = 0U;
    if (!request.tokenInputs.empty()) {
        seqs = request.tokenInputs;
    } else if (!request.textInputs.empty()) {
        seqs.reserve(request.textInputs.size());
        for (const std::string& text : request.textInputs) {
            std::vector<std::uint32_t> ids = m_tokenizer->encode(text);
            // Qwen3-Embedding GGUF sets tokenizer.ggml.add_eos_token=true for string inputs only.
            if (m_config.addEosToken && m_eosTokenId.has_value() && (ids.empty() || (ids.back() != *m_eosTokenId))) {
                ids.push_back(*m_eosTokenId);
            }
            seqs.push_back(std::move(ids));
        }
    } else {
        return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Parameter 'input' must not be empty", "invalid_request_error", "invalid_value", "input"));
    }
    const std::expected<void, herald::types::APIError> validOk = validateTokenSequences(seqs, m_effectiveMaxContext, m_config.vocabSize, outTotalTokens);
    if (!validOk) {
        return std::unexpected(validOk.error());
    }
    return seqs;
}

std::expected<EmbeddingRunner::EmbeddingOutput, herald::types::APIError> Qwen3EmbeddingRunner::embed(
    const herald::types::EmbeddingRequest& request)
{
    if (request.dimensions.has_value() && ((*request.dimensions == 0U) || (*request.dimensions > m_config.hiddenDim))) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::BadRequest,
            "Parameter 'dimensions' must be in [1, " + std::to_string(m_config.hiddenDim) + "]",
            "invalid_request_error",
            "invalid_value",
            "dimensions"));
    }
    std::uint64_t totalTokens                                                            = 0U;
    std::expected<std::vector<std::vector<std::uint32_t>>, herald::types::APIError> seqs = prepareSequences(request, totalTokens);
    if (!seqs) {
        return std::unexpected(seqs.error());
    }
    std::lock_guard<std::mutex> lock(m_execMutex);
    EmbeddingOutput out;
    out.embeddings.reserve(seqs->size());
    std::size_t idx = 0U;
    while (idx < seqs->size()) {
        if ((*seqs)[idx].size() > m_maxBatchTokens) {
            std::expected<std::vector<float>, herald::types::APIError> single = runLongSequence((*seqs)[idx], request.dimensions);
            if (!single) {
                return std::unexpected(single.error());
            }
            out.embeddings.push_back(std::move(*single));
            ++idx;
            continue;
        }
        const std::size_t start                               = idx;
        idx                                                   = packMicroBatchEnd(*seqs, start, m_maxBatchTokens);
        const std::expected<void, herald::types::APIError> ok = runMicroBatch(
            std::span<const std::vector<std::uint32_t>>(seqs->data() + start, idx - start),
            request.dimensions,
            out.embeddings);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    out.usage = herald::types::EmbeddingUsage { .promptTokens = totalTokens, .totalTokens = totalTokens };
    return out;
}

} // namespace herald::runner
