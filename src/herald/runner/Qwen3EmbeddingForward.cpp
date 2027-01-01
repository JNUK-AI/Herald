// REQ-007-01, REQ-008, REQ-025-05.
#include "herald/runner/Qwen3EmbeddingRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <string>

namespace herald::runner {

namespace {

    /// @brief Constructs a `500` server `APIError` for Qwen3 embedding execution (`REQ-025-05`).
    [[nodiscard]] herald::types::APIError forwardError(std::string message, std::string code = "embedding_forward_failed")
    {
        return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Dequantises a contiguous block-quantised row (`REQ-025-05`).
    template <typename BlockT, std::size_t BlockElems, std::size_t BlockBytes, typename DecodeFn>
    void dequantizeBlockRow(const std::byte* src, std::size_t cols, float* dst, DecodeFn decode) noexcept
    {
        const std::size_t numBlocks = cols / BlockElems;
        for (std::size_t b = 0; b < numBlocks; ++b) {
            BlockT blk { };
            std::memcpy(&blk, src + b * BlockBytes, sizeof(BlockT));
            decode(blk, std::span<float, BlockElems>(dst + b * BlockElems, BlockElems));
        }
    }

    /// @brief Dequantises a contiguous FP16 or BF16 row into FP32 host memory (`REQ-025-05`).
    void dequantizeHalfRow(const std::byte* src, std::size_t cols, float* dst, bool isBf16) noexcept
    {
        for (std::size_t i = 0; i < cols; ++i) {
            std::uint16_t bits = 0U;
            std::memcpy(&bits, src + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
            dst[i] = isBf16 ? gguf::bf16ToFloat32(bits) : gguf::fp16ToFloat32(bits);
        }
    }

    /// @brief Dequantises one token embedding row into FP32 host memory (`REQ-025-05`).
    [[nodiscard]] bool dequantizeEmbeddingRow(
        const std::byte* src,
        gguf::TensorType type,
        std::size_t cols,
        float* dst) noexcept
    {
        switch (type) {
        case gguf::TensorType::F32:
            std::memcpy(dst, src, cols * sizeof(float));
            return true;
        case gguf::TensorType::F16:
            dequantizeHalfRow(src, cols, dst, false);
            return true;
        case gguf::TensorType::BF16:
            dequantizeHalfRow(src, cols, dst, true);
            return true;
        case gguf::TensorType::Q8_0:
            dequantizeBlockRow<gguf::BlockQ80, gguf::q80BlockElements, gguf::q80BlockBytes>(src, cols, dst, gguf::dequantizeQ80);
            return true;
        case gguf::TensorType::Q4_K:
            dequantizeBlockRow<gguf::BlockQ4K, gguf::superBlockElements, gguf::q4KBlockBytes>(src, cols, dst, gguf::dequantizeQ4K);
            return true;
        case gguf::TensorType::Q5_K:
            dequantizeBlockRow<gguf::BlockQ5K, gguf::superBlockElements, gguf::q5KBlockBytes>(src, cols, dst, gguf::dequantizeQ5K);
            return true;
        case gguf::TensorType::Q6_K:
            dequantizeBlockRow<gguf::BlockQ6K, gguf::superBlockElements, gguf::q6KBlockBytes>(src, cols, dst, gguf::dequantizeQ6K);
            return true;
        default:
            return false;
        }
    }

    /// @brief Applies optional MRL truncation, L2 normalisation in `double`, and finiteness check (`REQ-025-05`).
    [[nodiscard]] std::expected<void, herald::types::APIError> truncateAndNormalizeOutput(
        std::vector<float>& vec,
        std::optional<std::size_t> dimensions) noexcept
    {
        if (dimensions.has_value() && (*dimensions < vec.size())) {
            vec.resize(*dimensions);
        }
        double sumSq = 0.0;
        for (const float v : vec) {
            sumSq += static_cast<double>(v) * static_cast<double>(v);
        }
        const double inv = 1.0 / std::max(std::sqrt(sumSq), 1e-12);
        for (float& v : vec) {
            v = static_cast<float>(static_cast<double>(v) * inv);
            if (!std::isfinite(v)) {
                return std::unexpected(forwardError("Non-finite embedding element produced", "non_finite_embedding"));
            }
        }
        return { };
    }

    /// @brief Applies host-side RMSNorm to one hidden vector (`REQ-025-05`).
    void applyHostRmsNorm(std::vector<float>& vec, const std::vector<float>& weight, float eps) noexcept
    {
        double sumSq = 0.0;
        for (const float v : vec) {
            sumSq += static_cast<double>(v) * static_cast<double>(v);
        }
        const double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(vec.size()) + static_cast<double>(eps));
        for (std::size_t i = 0; i < vec.size(); ++i) {
            vec[i] = static_cast<float>(static_cast<double>(vec[i]) * invRms * static_cast<double>(weight[i]));
        }
    }

    /// @brief Parameter bundle for single-token matrix-vector dispatch (`REQ-025-05`).
    struct MatVecArgs {
        compute::BufferId dst; ///< Destination buffer handle.
        compute::BufferId weight; ///< Weight matrix buffer handle.
        gguf::TensorType type; ///< GGUF storage type of `weight`.
        compute::BufferId src; ///< Source activation vector handle.
        std::size_t rows; ///< Matrix row count.
        std::size_t cols; ///< Matrix column count.
    };

    /// @brief Dispatches a single-token matrix-vector projection (`REQ-025-05`).
    /// @return `std::nullopt` when `args.type` is unsupported, or the backend result.
    [[nodiscard]] std::optional<std::expected<void, compute::ErrorCode>> dispatchMatVec(
        compute::Backend& backend,
        const MatVecArgs& args) noexcept
    {
        switch (args.type) {
        case gguf::TensorType::F32:
            return backend.matVecF32(args.dst, args.weight, args.src, args.rows, args.cols);
        case gguf::TensorType::F16:
            return backend.matVecF16(args.dst, args.weight, args.src, args.rows, args.cols);
        case gguf::TensorType::Q4_K:
            return backend.matVecQ4K(args.dst, args.weight, args.src, args.rows, args.cols);
        case gguf::TensorType::Q5_K:
            return backend.matVecQ5K(args.dst, args.weight, args.src, args.rows, args.cols);
        case gguf::TensorType::Q6_K:
            return backend.matVecQ6K(args.dst, args.weight, args.src, args.rows, args.cols);
        case gguf::TensorType::Q8_0:
            return backend.matVecQ80(args.dst, args.weight, args.src, args.rows, args.cols);
        default:
            return std::nullopt;
        }
    }

    /// @brief Dispatches a batched matrix-matrix projection (`REQ-025-05`).
    /// @return `std::nullopt` when `type` is unsupported, or the backend result.
    [[nodiscard]] std::optional<std::expected<void, compute::ErrorCode>> dispatchMatMat(
        compute::Backend& backend,
        gguf::TensorType type,
        const compute::MatMatParams& params) noexcept
    {
        switch (type) {
        case gguf::TensorType::F32:
            return backend.matMatF32(params);
        case gguf::TensorType::F16:
            return backend.matMatF16(params);
        case gguf::TensorType::Q4_K:
            return backend.matMatQ4K(params);
        case gguf::TensorType::Q5_K:
            return backend.matMatQ5K(params);
        case gguf::TensorType::Q6_K:
            return backend.matMatQ6K(params);
        case gguf::TensorType::Q8_0:
            return backend.matMatQ80(params);
        default:
            return std::nullopt;
        }
    }

} // namespace

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::lookupAndUploadTokens(
    const std::vector<std::uint32_t>& flatTokens,
    std::vector<float>& hostScratch) const
{
    const std::size_t h = m_config.hiddenDim;
    hostScratch.resize(flatTokens.size() * h);
    for (std::size_t t = 0; t < flatTokens.size(); ++t) {
        const std::byte* const rowPtr = m_tokenEmbdSpan.data() + static_cast<std::size_t>(flatTokens[t]) * m_tokenEmbdRowBytes;
        if (!dequantizeEmbeddingRow(rowPtr, m_tokenEmbdType, h, hostScratch.data() + t * h)) {
            return std::unexpected(forwardError("Failed to dequantise token embedding row", "embedding_lookup_failed"));
        }
    }
    const std::expected<void, compute::ErrorCode> up = m_backend->upload(m_bufX, std::as_bytes(std::span<const float>(hostScratch)));
    if (!up) {
        return std::unexpected(forwardError("Failed to upload token embeddings: " + std::string(compute::describeError(up.error())), "backend_upload_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::project(
    compute::BufferId dst,
    const WeightTensor& w,
    compute::BufferId src,
    std::size_t batch) const noexcept
{
    const std::optional<std::expected<void, compute::ErrorCode>> res = (batch == 1U)
        ? dispatchMatVec(*m_backend, MatVecArgs { dst, w.id, w.type, src, w.rows, w.cols })
        : dispatchMatMat(*m_backend, w.type, compute::MatMatParams { dst, w.id, src, w.rows, w.cols, batch });
    if (!res.has_value()) {
        return std::unexpected(forwardError("Unsupported projection format", "unsupported_weight"));
    }
    if (!*res) {
        return std::unexpected(forwardError("Projection dispatch failed: " + std::string(compute::describeError(res->error())), "matmul_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::runSingleSequenceAttention(
    const LayerWeights& layer,
    std::size_t posStart,
    std::size_t len,
    const SeqAttnBuffers& bufs) const
{
    const std::size_t hd = m_config.headDim;
    const float scale    = 1.0F / std::sqrt(static_cast<float>(hd));
    const bool prepOk    = m_backend->headRmsNormRope({ bufs.qBuf, bufs.qBuf, layer.attnQNorm.id, m_config.numQHeads, hd, posStart, m_config.ropeFreqBase, hd, len, m_config.rmsEps }).has_value()
        && m_backend->kNormRopeKvStore({ m_bufKCache, m_bufVCache, bufs.kBuf, bufs.vBuf, layer.attnKNorm.id, m_config.numKVHeads, hd, posStart, m_config.ropeFreqBase, hd, len, m_config.rmsEps, compute::KvCacheType::F32 }).has_value();
    if (!prepOk) {
        return std::unexpected(forwardError("QK RMSNorm/RoPE/KV-store failed", "attn_prep_failed"));
    }
    const std::expected<void, compute::ErrorCode> attnRes = (len == 1U)
        ? m_backend->gqaAttention({ bufs.outBuf, bufs.qBuf, m_bufKCache, m_bufVCache, m_config.numQHeads, m_config.numKVHeads, hd, posStart + 1U, scale, compute::KvCacheType::F32 })
        : m_backend->gqaAttentionBatch({ bufs.outBuf, bufs.qBuf, m_bufKCache, m_bufVCache, m_config.numQHeads, m_config.numKVHeads, hd, posStart, len, scale, compute::KvCacheType::F32, true });
    if (!attnRes) {
        return std::unexpected(forwardError("GQA attention failed: " + std::string(compute::describeError(attnRes.error())), "attn_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::runFallbackPackedAttention(
    const LayerWeights& layer,
    std::span<const SequenceSpan> spans,
    std::size_t maxSpanLen)
{
    const std::expected<void, herald::types::APIError> kvOk = ensureKvCapacity(maxSpanLen);
    if (!kvOk) {
        return kvOk;
    }
    if (spans.size() == 1U) {
        return runSingleSequenceAttention(layer, 0U, spans[0].length, SeqAttnBuffers { m_bufQ, m_bufK, m_bufV, m_bufAttnOut });
    }
    const std::expected<void, herald::types::APIError> sliceOk = ensureSeqSliceBuffers();
    if (!sliceOk) {
        return sliceOk;
    }
    const std::size_t qRowBytes  = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim * sizeof(float);
    const std::size_t kvRowBytes = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim * sizeof(float);
    for (const SequenceSpan& sp : spans) {
        const std::size_t qBytes  = sp.length * qRowBytes;
        const std::size_t kvBytes = sp.length * kvRowBytes;
        const bool copyInOk       = m_backend->copyBuffer(m_bufSeqQ, m_bufQ, qBytes, 0U, sp.start * qRowBytes).has_value()
            && m_backend->copyBuffer(m_bufSeqK, m_bufK, kvBytes, 0U, sp.start * kvRowBytes).has_value()
            && m_backend->copyBuffer(m_bufSeqV, m_bufV, kvBytes, 0U, sp.start * kvRowBytes).has_value();
        if (!copyInOk) {
            return std::unexpected(forwardError("Failed to slice isolated sequence QKV buffers", "attn_slice_failed"));
        }
        const std::expected<void, herald::types::APIError> attnOk = runSingleSequenceAttention(layer, 0U, sp.length, SeqAttnBuffers { m_bufSeqQ, m_bufSeqK, m_bufSeqV, m_bufSeqOut });
        if (!attnOk || !m_backend->copyBuffer(m_bufAttnOut, m_bufSeqOut, qBytes, sp.start * qRowBytes, 0U)) {
            return attnOk ? std::unexpected(forwardError("Failed to scatter isolated attention output", "attn_scatter_failed")) : attnOk;
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::runPackedAttention(
    const LayerWeights& layer,
    std::span<const SequenceSpan> spans,
    std::size_t totalTokens)
{
    (void)totalTokens;
    std::vector<compute::PackedSpan> packedSpans;
    packedSpans.reserve(spans.size());
    std::size_t maxSpanLen = 0U;
    for (const SequenceSpan& sp : spans) {
        packedSpans.push_back(compute::PackedSpan { .start = sp.start, .length = sp.length });
        maxSpanLen = std::max(maxSpanLen, sp.length);
    }
    const compute::PackedCausalAttnParams p { m_bufAttnOut, m_bufQ, m_bufK, m_bufV, layer.attnQNorm.id, layer.attnKNorm.id, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, m_config.ropeFreqBase, m_config.rmsEps, packedSpans };
    const std::expected<void, compute::ErrorCode> fused = m_backend->packedCausalAttention(p);
    if (fused.has_value()) {
        return { };
    }
    if (fused.error() != compute::ErrorCode::NotSupported) {
        return std::unexpected(forwardError("Packed causal attention failed: " + std::string(compute::describeError(fused.error())), "attn_failed"));
    }
    return runFallbackPackedAttention(layer, spans, maxSpanLen);
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::runLayerFfnAndNorm(
    const LayerWeights& layer,
    compute::BufferId nextNormId,
    std::size_t batch) const noexcept
{
    const std::size_t h = m_config.hiddenDim;
    const std::size_t f = m_config.ffnDim;
    const float eps     = m_config.rmsEps;
    const bool preFfnOk = ((batch == 1U)
            ? m_backend->addRmsNorm({ m_bufNorm, m_bufX, m_bufProj, layer.ffnNorm.id, h, eps })
            : m_backend->addRmsNormBatch({ m_bufNorm, m_bufX, m_bufProj, layer.ffnNorm.id, h, batch, eps }))
                              .has_value();
    const bool ffnOk    = preFfnOk
        && project(m_bufFfnGate, layer.ffnGate, m_bufNorm, batch).has_value()
        && project(m_bufFfnUp, layer.ffnUp, m_bufNorm, batch).has_value()
        && m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, batch * f).has_value()
        && project(m_bufProj, layer.ffnDown, m_bufFfnGate, batch).has_value();
    if (!ffnOk) {
        return std::unexpected(forwardError("Qwen3 FFN sublayer failed", "ffn_failed"));
    }
    if (nextNormId == compute::invalidBufferId) {
        if (!m_backend->add(m_bufX, m_bufX, m_bufProj, batch * h)) {
            return std::unexpected(forwardError("Qwen3 residual add failed", "residual_add_failed"));
        }
        return { };
    }
    const bool endNormOk = ((batch == 1U)
            ? m_backend->addRmsNorm({ m_bufNorm, m_bufX, m_bufProj, nextNormId, h, eps })
            : m_backend->addRmsNormBatch({ m_bufNorm, m_bufX, m_bufProj, nextNormId, h, batch, eps }))
                               .has_value();
    return endNormOk ? std::expected<void, herald::types::APIError> { } : std::unexpected(forwardError("Qwen3 trailing add+RMSNorm failed", "norm_failed"));
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::collectMicroBatchOutputs(
    std::span<const SequenceSpan> spans,
    std::optional<std::size_t> dimensions,
    std::vector<std::vector<float>>& outEmbeddings) const
{
    const std::size_t h = m_config.hiddenDim;
    for (const SequenceSpan& sp : spans) {
        std::vector<float> emb(h, 0.0F);
        const std::size_t lastOffsetBytes                = (sp.start + sp.length - 1U) * h * sizeof(float);
        const std::expected<void, compute::ErrorCode> dl = m_backend->download(m_bufNorm, std::as_writable_bytes(std::span<float>(emb)), lastOffsetBytes);
        if (!dl) {
            return std::unexpected(forwardError("Failed to download pooled embedding", "backend_download_failed"));
        }
        const std::expected<void, herald::types::APIError> normOk = truncateAndNormalizeOutput(emb, dimensions);
        if (!normOk) {
            return normOk;
        }
        outEmbeddings.push_back(std::move(emb));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::runPackedLayer(
    const LayerWeights& layer,
    std::span<const SequenceSpan> spans,
    std::size_t n,
    compute::BufferId nextNorm)
{
    const bool qkvOk = project(m_bufQ, layer.attnQ, m_bufNorm, n).has_value()
        && project(m_bufK, layer.attnK, m_bufNorm, n).has_value()
        && project(m_bufV, layer.attnV, m_bufNorm, n).has_value();
    if (!qkvOk) {
        return std::unexpected(forwardError("Qwen3 QKV projection failed", "matmul_failed"));
    }
    const std::expected<void, herald::types::APIError> aOk = runPackedAttention(layer, spans, n);
    if (!aOk) {
        return aOk;
    }
    const std::expected<void, herald::types::APIError> oOk = project(m_bufProj, layer.attnOutput, m_bufAttnOut, n);
    if (!oOk) {
        return oOk;
    }
    return runLayerFfnAndNorm(layer, nextNorm, n);
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::runMicroBatch(
    std::span<const std::vector<std::uint32_t>> seqs,
    std::optional<std::size_t> dimensions,
    std::vector<std::vector<float>>& outEmbeddings)
{
    std::vector<SequenceSpan> spans;
    spans.reserve(seqs.size());
    std::vector<std::uint32_t> flatTokens;
    for (const std::vector<std::uint32_t>& seq : seqs) {
        spans.push_back(SequenceSpan { .start = flatTokens.size(), .length = seq.size() });
        flatTokens.insert(flatTokens.end(), seq.begin(), seq.end());
    }
    const std::size_t n = flatTokens.size();
    std::vector<float> hostScratch;
    const std::expected<void, herald::types::APIError> up = lookupAndUploadTokens(flatTokens, hostScratch);
    if (!up) {
        return up;
    }
    const std::size_t h   = m_config.hiddenDim;
    const bool initNormOk = ((n == 1U)
            ? m_backend->rmsNorm(m_bufNorm, m_bufX, m_layers[0].attnNorm.id, h, m_config.rmsEps)
            : m_backend->rmsNormBatch({ m_bufNorm, m_bufX, m_layers[0].attnNorm.id, h, n, m_config.rmsEps }))
                                .has_value();
    if (!initNormOk) {
        return std::unexpected(forwardError("Initial RMSNorm failed", "norm_failed"));
    }
    for (std::size_t li = 0; li < m_layers.size(); ++li) {
        const compute::BufferId nextNorm                       = (li + 1U < m_layers.size()) ? m_layers[li + 1U].attnNorm.id : m_outputNorm.id;
        const std::expected<void, herald::types::APIError> lOk = runPackedLayer(m_layers[li], spans, n, nextNorm);
        if (!lOk) {
            return lOk;
        }
    }
    return collectMicroBatchOutputs(spans, dimensions, outEmbeddings);
}

std::expected<void, herald::types::APIError> Qwen3EmbeddingRunner::runLongChunk(
    const LayerWeights& layer,
    std::vector<float>& seqHidden,
    std::size_t pos,
    std::size_t chunk) const
{
    const std::size_t h = m_config.hiddenDim;
    const std::span<float> slice(seqHidden.data() + pos * h, chunk * h);
    const bool upOk   = m_backend->upload(m_bufX, std::as_bytes(slice)).has_value();
    const bool normOk = upOk && ((chunk == 1U) ? m_backend->rmsNorm(m_bufNorm, m_bufX, layer.attnNorm.id, h, m_config.rmsEps) : m_backend->rmsNormBatch({ m_bufNorm, m_bufX, layer.attnNorm.id, h, chunk, m_config.rmsEps })).has_value();
    const bool qkvOk  = normOk
        && project(m_bufQ, layer.attnQ, m_bufNorm, chunk).has_value()
        && project(m_bufK, layer.attnK, m_bufNorm, chunk).has_value()
        && project(m_bufV, layer.attnV, m_bufNorm, chunk).has_value();
    if (!qkvOk) {
        return std::unexpected(forwardError("Long-sequence QKV stage failed", "matmul_failed"));
    }
    const std::expected<void, herald::types::APIError> aOk = runSingleSequenceAttention(layer, pos, chunk, SeqAttnBuffers { m_bufQ, m_bufK, m_bufV, m_bufAttnOut });
    if (!aOk) {
        return aOk;
    }
    const std::expected<void, herald::types::APIError> oOk = project(m_bufProj, layer.attnOutput, m_bufAttnOut, chunk);
    if (!oOk) {
        return oOk;
    }
    const std::expected<void, herald::types::APIError> fOk = runLayerFfnAndNorm(layer, compute::invalidBufferId, chunk);
    if (!fOk) {
        return fOk;
    }
    if (!m_backend->download(m_bufX, std::as_writable_bytes(slice))) {
        return std::unexpected(forwardError("Long-sequence residual download failed", "backend_download_failed"));
    }
    return { };
}

std::expected<std::vector<float>, herald::types::APIError> Qwen3EmbeddingRunner::runLongSequence(
    std::span<const std::uint32_t> tokens,
    std::optional<std::size_t> dimensions)
{
    const std::expected<void, herald::types::APIError> kvOk = ensureKvCapacity(tokens.size());
    if (!kvOk) {
        return std::unexpected(kvOk.error());
    }
    const std::size_t h = m_config.hiddenDim;
    std::vector<float> seqHidden(tokens.size() * h, 0.0F);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const std::byte* const rowPtr = m_tokenEmbdSpan.data() + static_cast<std::size_t>(tokens[t]) * m_tokenEmbdRowBytes;
        if (!dequantizeEmbeddingRow(rowPtr, m_tokenEmbdType, h, seqHidden.data() + t * h)) {
            return std::unexpected(forwardError("Failed to dequantise long-sequence embedding row", "embedding_lookup_failed"));
        }
    }
    for (const LayerWeights& layer : m_layers) {
        for (std::size_t pos = 0; pos < tokens.size(); pos += m_maxBatchTokens) {
            const std::size_t chunk                               = std::min(m_maxBatchTokens, tokens.size() - pos);
            const std::expected<void, herald::types::APIError> ok = runLongChunk(layer, seqHidden, pos, chunk);
            if (!ok) {
                return std::unexpected(ok.error());
            }
        }
    }
    std::vector<float> emb(seqHidden.end() - static_cast<std::ptrdiff_t>(h), seqHidden.end());
    applyHostRmsNorm(emb, m_hostOutputNorm, m_config.rmsEps);
    const std::expected<void, herald::types::APIError> normOk = truncateAndNormalizeOutput(emb, dimensions);
    if (!normOk) {
        return std::unexpected(normOk.error());
    }
    return emb;
}

} // namespace herald::runner
