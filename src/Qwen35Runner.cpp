// REQ-005, REQ-006, REQ-007, REQ-008, REQ-009.
#include "herald/Qwen35Runner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <random>
#include <string>
#include <utility>

namespace Herald {

namespace {

    /// @brief Builds a `500 Internal Server Error` `APIError` for runner failures.
    /// @param[in] message Human-readable diagnostic message.
    /// @param[in] code Short machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] APIError runnerError(std::string message, std::string code = "model_execution_error")
    {
        return makeApiError(Http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Candidate entry retained during single-pass top-K nucleus sampling (`REQ-009`).
    struct SampleCandidate {
        float logit { 0.0F }; ///< Raw logit value for token `id`.
        std::uint32_t id { 0 }; ///< Vocabulary token index.
    };

    /// @brief Samples the next token ID from `logits` using greedy argmax or temperature + `top_p`.
    /// @details Uses a zero-allocation stack-resident min-heap of size `K = 256` to select the top-K
    ///          candidates in `O(V + K log K)` time without sorting the entire vocabulary (`REQ-009`,
    ///          `ISO/IEC 14882:2024`). Ties break deterministically by smaller token ID.
    /// @param[in] logits Vocabulary logits vector.
    /// @param[in] temperature Sampling temperature (`0.0` = greedy argmax).
    /// @param[in] topP Nucleus probability threshold in `(0.0, 1.0]`.
    /// @param[in,out] rng Pseudo-random generator used when `temperature > 0.0`.
    /// @return Selected token ID, or `0` if `logits` is empty.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint32_t sampleNextToken(
        std::span<const float> logits,
        double temperature,
        double topP,
        std::mt19937_64& rng) noexcept
    {
        if (logits.empty())
            return 0U;

        if (temperature <= 1e-6) {
            std::size_t bestIdx = 0;
            float bestVal = logits[0];
            for (std::size_t i = 1; i < logits.size(); ++i) {
                if (logits[i] > bestVal) {
                    bestVal = logits[i];
                    bestIdx = i;
                }
            }
            return static_cast<std::uint32_t>(bestIdx);
        }

        constexpr std::size_t maxCandidates = 256;
        const std::size_t cap = std::min<std::size_t>(logits.size(), maxCandidates);
        std::array<SampleCandidate, maxCandidates> top { };
        std::array<float, maxCandidates> probs { };

        // Strict weak ordering placing the worst of the top-K candidates at the heap root `top[0]`.
        const auto better = [](const SampleCandidate& a, const SampleCandidate& b) noexcept {
            return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
        };

        for (std::size_t i = 0; i < cap; ++i)
            top[i] = SampleCandidate { .logit = logits[i], .id = static_cast<std::uint32_t>(i) };
        const auto topEnd = top.begin() + static_cast<std::ptrdiff_t>(cap);
        std::make_heap(top.begin(), topEnd, better);

        for (std::size_t i = cap; i < logits.size(); ++i) {
            const float v = logits[i];
            if (!(v > top[0].logit))
                continue;
            std::pop_heap(top.begin(), topEnd, better);
            top[cap - 1] = SampleCandidate { .logit = v, .id = static_cast<std::uint32_t>(i) };
            std::push_heap(top.begin(), topEnd, better);
        }

        std::sort(top.begin(), topEnd, better);

        const float invTemp = 1.0F / static_cast<float>(temperature);
        const float maxLogit = top[0].logit * invTemp;
        double total = 0.0;
        for (std::size_t i = 0; i < cap; ++i) {
            const float p = std::exp(top[i].logit * invTemp - maxLogit);
            probs[i] = p;
            total += static_cast<double>(p);
        }

        double cumulative = 0.0;
        std::size_t keep = 0;
        for (std::size_t i = 0; i < cap; ++i) {
            probs[i] = static_cast<float>(static_cast<double>(probs[i]) / total);
            cumulative += static_cast<double>(probs[i]);
            ++keep;
            if (cumulative >= topP)
                break;
        }

        std::uniform_real_distribution<double> dist(0.0, cumulative);
        const double target = dist(rng);
        double acc = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            acc += static_cast<double>(probs[i]);
            if (acc >= target)
                return top[i].id;
        }
        return top[keep - 1].id;
    }

} // namespace

Qwen35ModelRunner::Qwen35ModelRunner(std::shared_ptr<Compute::Backend> backend, Qwen35RunnerOptions options) noexcept
    : m_backend(std::move(backend))
    , m_options(options)
{
}

Qwen35ModelRunner::~Qwen35ModelRunner() noexcept
{
    if (!m_backend)
        return;
    for (const auto id : m_ownedBuffers)
        (void)m_backend->free(id);
    m_ownedBuffers.clear();
}

std::expected<std::unique_ptr<Qwen35ModelRunner>, APIError> Qwen35ModelRunner::loadFromFile(
    std::string_view path,
    std::shared_ptr<Compute::Backend> backend,
    Qwen35RunnerOptions options)
{
    if (!backend)
        return std::unexpected(runnerError("Compute backend is null", "invalid_backend"));

    auto mapped = Gguf::MappedFile::openReadOnly(path);
    if (!mapped)
        return std::unexpected(runnerError(std::string(Gguf::describeError(mapped.error())), "model_load_failed"));

    std::unique_ptr<Qwen35ModelRunner> runner(new Qwen35ModelRunner(std::move(backend), options));
    runner->m_mappedFile = std::move(*mapped);
    if (auto init = runner->initialize(runner->m_mappedFile->bytes()); !init)
        return std::unexpected(init.error());
    return runner;
}

std::expected<std::unique_ptr<Qwen35ModelRunner>, APIError> Qwen35ModelRunner::loadFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<Compute::Backend> backend,
    Qwen35RunnerOptions options)
{
    if (!backend)
        return std::unexpected(runnerError("Compute backend is null", "invalid_backend"));

    std::unique_ptr<Qwen35ModelRunner> runner(new Qwen35ModelRunner(std::move(backend), options));
    if (auto init = runner->initialize(buffer); !init)
        return std::unexpected(init.error());
    return runner;
}

std::expected<Compute::BufferId, APIError> Qwen35ModelRunner::allocTracked(std::size_t byteSize)
{
    auto id = m_backend->allocate(byteSize);
    if (!id)
        return std::unexpected(runnerError(std::string(Compute::describeError(id.error())), "backend_alloc_failed"));
    m_ownedBuffers.push_back(*id);
    return *id;
}

std::expected<Qwen35ModelRunner::WeightTensor, APIError> Qwen35ModelRunner::uploadWeight(
    std::string_view name,
    std::size_t expectedRows,
    std::size_t expectedCols)
{
    const auto* info = m_ggufView->findTensor(name);
    if (!info)
        return std::unexpected(runnerError("Missing required tensor: " + std::string(name), "missing_tensor"));
    if (info->type != Gguf::TensorType::F32
        && info->type != Gguf::TensorType::Q4_K
        && info->type != Gguf::TensorType::Q5_K
        && info->type != Gguf::TensorType::Q6_K
        && info->type != Gguf::TensorType::Q8_0) {
        return std::unexpected(runnerError("Unsupported tensor format for: " + std::string(name), "unsupported_tensor_type"));
    }

    const std::size_t expectedElems = expectedRows * expectedCols;
    if (info->elementCount() != expectedElems)
        return std::unexpected(runnerError("Unexpected tensor shape for: " + std::string(name), "invalid_tensor_shape"));

    const auto bytes = m_ggufView->tensorData(*info);
    auto id = allocTracked(bytes.size());
    if (!id)
        return std::unexpected(id.error());
    if (const auto up = m_backend->upload(*id, bytes); !up)
        return std::unexpected(runnerError(std::string(Compute::describeError(up.error())), "backend_upload_failed"));

    return WeightTensor {
        .id = *id,
        .type = info->type,
        .rows = expectedRows,
        .cols = expectedCols
    };
}

std::expected<void, APIError> Qwen35ModelRunner::embeddingLookup(
    Compute::BufferId dst,
    std::uint32_t tokenId) noexcept
{
    std::expected<void, Compute::ErrorCode> res { };
    switch (m_tokenEmbd.type) {
    case Gguf::TensorType::F32:
        res = m_backend->embeddingLookupF32(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case Gguf::TensorType::Q4_K:
        res = m_backend->embeddingLookupQ4K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case Gguf::TensorType::Q5_K:
        res = m_backend->embeddingLookupQ5K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case Gguf::TensorType::Q6_K:
        res = m_backend->embeddingLookupQ6K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_0:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::BF16:
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Unsupported embedding format", "server_error", "unsupported_embedding"));
    }
    if (!res)
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, std::string(Compute::describeError(res.error())), "server_error", "embedding_lookup_failed"));
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::embeddingLookupBatch(
    Compute::BufferId dst,
    Compute::BufferId tokenIds,
    std::size_t batch) noexcept
{
    std::expected<void, Compute::ErrorCode> res { };
    switch (m_tokenEmbd.type) {
    case Gguf::TensorType::F32:
        res = m_backend->embeddingLookupBatchF32(dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch);
        break;
    case Gguf::TensorType::Q4_K:
        res = m_backend->embeddingLookupBatchQ4K(dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch);
        break;
    case Gguf::TensorType::Q5_K:
        res = m_backend->embeddingLookupBatchQ5K(dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch);
        break;
    case Gguf::TensorType::Q6_K:
        res = m_backend->embeddingLookupBatchQ6K(dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch);
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_0:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::BF16:
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Unsupported embedding format", "server_error", "unsupported_embedding"));
    }
    if (!res)
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, std::string(Compute::describeError(res.error())), "server_error", "embedding_batch_failed"));
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::matVec(
    Compute::BufferId dst,
    const WeightTensor& w,
    Compute::BufferId vec) noexcept
{
    std::expected<void, Compute::ErrorCode> res { };
    switch (w.type) {
    case Gguf::TensorType::F32:
        res = m_backend->matVecF32(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q4_K:
        res = m_backend->matVecQ4K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q5_K:
        res = m_backend->matVecQ5K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q6_K:
        res = m_backend->matVecQ6K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q8_0:
        res = m_backend->matVecQ80(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::BF16:
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Unsupported weight format", "server_error", "unsupported_weight"));
    }
    if (!res)
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, std::string(Compute::describeError(res.error())), "server_error", "matvec_failed"));
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::matMat(
    Compute::BufferId dst,
    const WeightTensor& w,
    Compute::BufferId mat,
    std::size_t batch) noexcept
{
    std::expected<void, Compute::ErrorCode> res { };
    switch (w.type) {
    case Gguf::TensorType::F32:
        res = m_backend->matMatF32(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q4_K:
        res = m_backend->matMatQ4K(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q5_K:
        res = m_backend->matMatQ5K(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q6_K:
        res = m_backend->matMatQ6K(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q8_0:
        res = m_backend->matMatQ80(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::BF16:
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Unsupported weight format", "server_error", "unsupported_weight"));
    }
    if (!res)
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, std::string(Compute::describeError(res.error())), "server_error", "matmat_failed"));
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::initialize(std::span<const std::byte> buffer)
{
    auto view = Gguf::FileView::parse(buffer);
    if (!view)
        return std::unexpected(runnerError(std::string(Gguf::describeError(view.error())), "model_parse_failed"));
    m_ggufView = std::move(*view);

    const auto arch = m_ggufView->getString("general.architecture");
    if (!arch || *arch != "qwen35")
        return std::unexpected(runnerError("Expected general.architecture == 'qwen35'", "unsupported_architecture"));

    auto tok = Tokenizer::BpeTokenizer::fromGguf(*m_ggufView);
    if (!tok)
        return std::unexpected(runnerError(std::string(Tokenizer::describeError(tok.error())), "tokenizer_load_failed"));
    m_tokenizer = std::move(*tok);

    const auto blockCount = m_ggufView->getUInt32("qwen35.block_count");
    const std::uint32_t nextn = m_ggufView->getUInt32("qwen35.nextn_predict_layers").value_or(0U);
    const auto hiddenDim = m_ggufView->getUInt32("qwen35.embedding_length");
    const auto ffnDim = m_ggufView->getUInt32("qwen35.feed_forward_length");
    const auto numQHeads = m_ggufView->getUInt32("qwen35.attention.head_count");
    const auto numKVHeads = m_ggufView->getUInt32("qwen35.attention.head_count_kv");
    const auto headDim = m_ggufView->getUInt32("qwen35.attention.key_length");
    const auto ropeDim = m_ggufView->getUInt32("qwen35.rope.dimension_count").value_or(headDim.value_or(0U));
    const auto ssmConv = m_ggufView->getUInt32("qwen35.ssm.conv_kernel");
    const auto ssmState = m_ggufView->getUInt32("qwen35.ssm.state_size");
    const auto ssmGroups = m_ggufView->getUInt32("qwen35.ssm.group_count");
    const auto ssmRank = m_ggufView->getUInt32("qwen35.ssm.time_step_rank");
    const auto ssmInner = m_ggufView->getUInt32("qwen35.ssm.inner_size");

    if (!blockCount || *blockCount <= nextn || !hiddenDim || !ffnDim || !numQHeads || !numKVHeads || !headDim
        || !ssmConv || !ssmState || !ssmGroups || !ssmRank || !ssmInner) {
        return std::unexpected(runnerError("Missing required qwen35.* hyperparameters in GGUF metadata", "missing_hparams"));
    }

    m_config = Qwen35Config {
        .numLayers = *blockCount - nextn,
        .numMtpLayers = nextn,
        .hiddenDim = *hiddenDim,
        .ffnDim = *ffnDim,
        .numQHeads = *numQHeads,
        .numKVHeads = *numKVHeads,
        .headDim = *headDim,
        .ropeDim = ropeDim,
        .ropeFreqBase = m_ggufView->getFloat32("qwen35.rope.freq_base").value_or(10000000.0F),
        .rmsEps = m_ggufView->getFloat32("qwen35.attention.layer_norm_rms_epsilon").value_or(1e-6F),
        .fullAttnInterval = m_ggufView->getUInt32("qwen35.full_attention_interval").value_or(4U),
        .ssmConvKernel = *ssmConv,
        .ssmStateSize = *ssmState,
        .ssmGroupCount = *ssmGroups,
        .ssmTimeStepRank = *ssmRank,
        .ssmInnerSize = *ssmInner,
        .vocabSize = static_cast<std::uint32_t>(m_tokenizer->vocabSize())
    };

    if (m_config.ssmTimeStepRank % m_config.ssmGroupCount != 0)
        return std::unexpected(runnerError("ssm.time_step_rank must be divisible by ssm.group_count", "invalid_hparams"));
    if (m_config.numQHeads % m_config.numKVHeads != 0)
        return std::unexpected(runnerError("attention.head_count must be divisible by head_count_kv", "invalid_hparams"));

    auto outNorm = uploadWeight("output_norm.weight", m_config.hiddenDim, 1);
    if (!outNorm)
        return std::unexpected(outNorm.error());
    m_outputNorm = *outNorm;

    const bool hasSeparateOutput = (m_ggufView->findTensor("output.weight") != nullptr);
    const std::string_view headTensorName = hasSeparateOutput ? "output.weight" : "token_embd.weight";
    auto lmHead = uploadWeight(headTensorName, m_config.vocabSize, m_config.hiddenDim);
    if (!lmHead)
        return std::unexpected(lmHead.error());
    m_lmHead = *lmHead;
    if (hasSeparateOutput) {
        auto embd = uploadWeight("token_embd.weight", m_config.vocabSize, m_config.hiddenDim);
        if (!embd)
            return std::unexpected(embd.error());
        m_tokenEmbd = *embd;
    } else {
        // Tied embeddings (Qwen3.5-4B): reuse the already-resident VRAM buffer with zero extra memory.
        m_tokenEmbd = m_lmHead;
    }

    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qFullDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim * 2;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;

    m_layers.reserve(m_config.numLayers);
    for (std::uint32_t l = 0; l < m_config.numLayers; ++l) {
        LayerData layer;
        const std::string prefix = "blk." + std::to_string(l) + ".";
        layer.isRecurrent = ((l + 1) % m_config.fullAttnInterval) != 0;

        auto an = uploadWeight(prefix + "attn_norm.weight", m_config.hiddenDim, 1);
        auto pn = uploadWeight(prefix + "post_attention_norm.weight", m_config.hiddenDim, 1);
        auto fg = uploadWeight(prefix + "ffn_gate.weight", m_config.ffnDim, m_config.hiddenDim);
        auto fu = uploadWeight(prefix + "ffn_up.weight", m_config.ffnDim, m_config.hiddenDim);
        auto fd = uploadWeight(prefix + "ffn_down.weight", m_config.hiddenDim, m_config.ffnDim);
        if (!an || !pn || !fg || !fu || !fd)
            return std::unexpected(runnerError("Failed to upload common tensors for " + prefix, "tensor_load_failed"));
        layer.attnNorm = *an;
        layer.postAttnNorm = *pn;
        layer.ffnGate = *fg;
        layer.ffnUp = *fu;
        layer.ffnDown = *fd;

        if (layer.isRecurrent) {
            auto qkv = uploadWeight(prefix + "attn_qkv.weight", convDim, m_config.hiddenDim);
            auto gate = uploadWeight(prefix + "attn_gate.weight", valDim, m_config.hiddenDim);
            auto alpha = uploadWeight(prefix + "ssm_alpha.weight", m_config.ssmTimeStepRank, m_config.hiddenDim);
            auto beta = uploadWeight(prefix + "ssm_beta.weight", m_config.ssmTimeStepRank, m_config.hiddenDim);
            auto conv = uploadWeight(prefix + "ssm_conv1d.weight", convDim, m_config.ssmConvKernel);
            auto dt = uploadWeight(prefix + "ssm_dt.bias", m_config.ssmTimeStepRank, 1);
            auto ssmA = uploadWeight(prefix + "ssm_a", m_config.ssmTimeStepRank, 1);
            auto sn = uploadWeight(prefix + "ssm_norm.weight", m_config.ssmStateSize, 1);
            auto so = uploadWeight(prefix + "ssm_out.weight", m_config.hiddenDim, valDim);
            if (!qkv || !gate || !alpha || !beta || !conv || !dt || !ssmA || !sn || !so)
                return std::unexpected(runnerError("Failed to upload DeltaNet tensors for " + prefix, "tensor_load_failed"));
            layer.attnQkv = *qkv;
            layer.attnGate = *gate;
            layer.ssmAlpha = *alpha;
            layer.ssmBeta = *beta;
            layer.ssmConv1d = *conv;
            layer.ssmDtBias = *dt;
            layer.ssmA = *ssmA;
            layer.ssmNorm = *sn;
            layer.ssmOut = *so;
            const std::size_t convStateBytes = convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
            auto csId = allocTracked(convStateBytes);
            if (!csId)
                return std::unexpected(csId.error());
            layer.convState = *csId;
            const std::size_t stateBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
            auto stId = allocTracked(stateBytes);
            if (!stId)
                return std::unexpected(stId.error());
            layer.ssmState = *stId;
        } else {
            auto q = uploadWeight(prefix + "attn_q.weight", qFullDim, m_config.hiddenDim);
            auto k = uploadWeight(prefix + "attn_k.weight", kvDim, m_config.hiddenDim);
            auto v = uploadWeight(prefix + "attn_v.weight", kvDim, m_config.hiddenDim);
            auto qn = uploadWeight(prefix + "attn_q_norm.weight", m_config.headDim, 1);
            auto kn = uploadWeight(prefix + "attn_k_norm.weight", m_config.headDim, 1);
            auto ao = uploadWeight(prefix + "attn_output.weight", m_config.hiddenDim, qDim);
            if (!q || !k || !v || !qn || !kn || !ao)
                return std::unexpected(runnerError("Failed to upload GQA tensors for " + prefix, "tensor_load_failed"));
            layer.attnQ = *q;
            layer.attnK = *k;
            layer.attnV = *v;
            layer.attnQNorm = *qn;
            layer.attnKNorm = *kn;
            layer.attnOutput = *ao;
            const std::size_t kvCacheBytes = m_options.maxContextTokens * kvDim * sizeof(float);
            auto kc = allocTracked(kvCacheBytes);
            auto vc = allocTracked(kvCacheBytes);
            if (!kc || !vc)
                return std::unexpected(runnerError("Failed to allocate KV cache for " + prefix, "kv_alloc_failed"));
            layer.kCache = *kc;
            layer.vCache = *vc;
        }
        m_layers.push_back(std::move(layer));
    }

    auto allocF = [&](std::size_t count, Compute::BufferId& dst) -> std::expected<void, APIError> {
        auto id = allocTracked(count * sizeof(float));
        if (!id)
            return std::unexpected(id.error());
        dst = *id;
        return { };
    };

    if (!allocF(m_config.hiddenDim, m_bufX)
        || !allocF(m_config.hiddenDim, m_bufNorm)
        || !allocF(m_config.hiddenDim, m_bufProj)
        || !allocF(m_config.ffnDim, m_bufFfnGate)
        || !allocF(m_config.ffnDim, m_bufFfnUp)
        || !allocF(convDim, m_bufQkv)
        || !allocF(convDim, m_bufConvOut)
        || !allocF(valDim, m_bufZGate)
        || !allocF(m_config.ssmTimeStepRank, m_bufAlpha)
        || !allocF(m_config.ssmTimeStepRank, m_bufBeta)
        || !allocF(m_config.ssmTimeStepRank, m_bufDecay)
        || !allocF(valDim, m_bufGdnQ)
        || !allocF(valDim, m_bufGdnK)
        || !allocF(valDim, m_bufGdnV)
        || !allocF(valDim, m_bufGdnOut)
        || !allocF(qFullDim, m_bufQFull)
        || !allocF(qDim, m_bufQ)
        || !allocF(qDim, m_bufQGate)
        || !allocF(kvDim, m_bufK)
        || !allocF(kvDim, m_bufV)
        || !allocF(qDim, m_bufAttnOut)
        || !allocF(m_config.vocabSize, m_bufLogits)
        || !allocF(1, m_bufArgmaxVal)
        || !allocF(1, m_bufArgmaxIdx)
        || !allocF(512, m_bufTopVals)
        || !allocF(512, m_bufTopIds)
        || !allocF(1, m_bufTopCount)
        || !allocF(maxPrefillBatch, m_bufTokenIds)
        || !allocF(maxPrefillBatch * m_config.hiddenDim, m_bufBX)
        || !allocF(maxPrefillBatch * m_config.hiddenDim, m_bufBNorm)
        || !allocF(maxPrefillBatch * m_config.hiddenDim, m_bufBProj)
        || !allocF(maxPrefillBatch * m_config.ffnDim, m_bufBFfnGate)
        || !allocF(maxPrefillBatch * m_config.ffnDim, m_bufBFfnUp)
        || !allocF(maxPrefillBatch * convDim, m_bufBQkv)
        || !allocF(maxPrefillBatch * convDim, m_bufBConvOut)
        || !allocF(maxPrefillBatch * valDim, m_bufBZGate)
        || !allocF(maxPrefillBatch * m_config.ssmTimeStepRank, m_bufBAlpha)
        || !allocF(maxPrefillBatch * m_config.ssmTimeStepRank, m_bufBBeta)
        || !allocF(maxPrefillBatch * m_config.ssmTimeStepRank, m_bufBDecay)
        || !allocF(maxPrefillBatch * valDim, m_bufBGdnQ)
        || !allocF(maxPrefillBatch * valDim, m_bufBGdnK)
        || !allocF(maxPrefillBatch * valDim, m_bufBGdnV)
        || !allocF(maxPrefillBatch * valDim, m_bufBGdnOut)
        || !allocF(maxPrefillBatch * qFullDim, m_bufBQFull)
        || !allocF(maxPrefillBatch * qDim, m_bufBQ)
        || !allocF(maxPrefillBatch * qDim, m_bufBQGate)
        || !allocF(maxPrefillBatch * kvDim, m_bufBK)
        || !allocF(maxPrefillBatch * kvDim, m_bufBV)
        || !allocF(maxPrefillBatch * qDim, m_bufBAttnOut)) {
        return std::unexpected(runnerError("Failed to allocate runner scratch buffers", "scratch_alloc_failed"));
    }

    // Load optional Qwen3.5 NextN/MTP speculative draft layer (`blk.<numLayers>.*`, REQ-009).
    m_mtpDraftCount = std::clamp<std::size_t>(m_options.mtpDraftTokens, 1, maxMtpDrafts);
    const std::string mtpPrefix = "blk." + std::to_string(m_config.numLayers) + ".";
    if (m_options.enableMtp && nextn >= 1 && m_ggufView->findTensor(mtpPrefix + "nextn.eh_proj.weight") != nullptr) {
        auto enorm = uploadWeight(mtpPrefix + "nextn.enorm.weight", m_config.hiddenDim, 1);
        auto hnorm = uploadWeight(mtpPrefix + "nextn.hnorm.weight", m_config.hiddenDim, 1);
        auto ehProj = uploadWeight(mtpPrefix + "nextn.eh_proj.weight", m_config.hiddenDim, m_config.hiddenDim * 2);
        auto shNorm = uploadWeight(mtpPrefix + "nextn.shared_head_norm.weight", m_config.hiddenDim, 1);
        auto an = uploadWeight(mtpPrefix + "attn_norm.weight", m_config.hiddenDim, 1);
        auto aq = uploadWeight(mtpPrefix + "attn_q.weight", qFullDim, m_config.hiddenDim);
        auto ak = uploadWeight(mtpPrefix + "attn_k.weight", kvDim, m_config.hiddenDim);
        auto av = uploadWeight(mtpPrefix + "attn_v.weight", kvDim, m_config.hiddenDim);
        auto aqn = uploadWeight(mtpPrefix + "attn_q_norm.weight", m_config.headDim, 1);
        auto akn = uploadWeight(mtpPrefix + "attn_k_norm.weight", m_config.headDim, 1);
        auto ao = uploadWeight(mtpPrefix + "attn_output.weight", m_config.hiddenDim, qDim);
        auto pn = uploadWeight(mtpPrefix + "post_attention_norm.weight", m_config.hiddenDim, 1);
        auto fg = uploadWeight(mtpPrefix + "ffn_gate.weight", m_config.ffnDim, m_config.hiddenDim);
        auto fu = uploadWeight(mtpPrefix + "ffn_up.weight", m_config.ffnDim, m_config.hiddenDim);
        auto fd = uploadWeight(mtpPrefix + "ffn_down.weight", m_config.hiddenDim, m_config.ffnDim);
        if (!enorm || !hnorm || !ehProj || !shNorm || !an || !aq || !ak || !av || !aqn || !akn || !ao || !pn || !fg || !fu || !fd)
            return std::unexpected(runnerError("Failed to upload MTP tensors for " + mtpPrefix, "mtp_load_failed"));

        const std::size_t kvCacheBytes = m_options.maxContextTokens * kvDim * sizeof(float);
        auto kc = allocTracked(kvCacheBytes);
        auto vc = allocTracked(kvCacheBytes);
        if (!kc || !vc)
            return std::unexpected(runnerError("Failed to allocate MTP KV cache", "mtp_kv_alloc_failed"));

        m_mtp = MtpLayerData {
            .loaded = true,
            .enorm = *enorm,
            .hnorm = *hnorm,
            .ehProj = *ehProj,
            .sharedHeadNorm = *shNorm,
            .attnNorm = *an,
            .attnQ = *aq,
            .attnK = *ak,
            .attnV = *av,
            .attnQNorm = *aqn,
            .attnKNorm = *akn,
            .attnOutput = *ao,
            .postAttnNorm = *pn,
            .ffnGate = *fg,
            .ffnUp = *fu,
            .ffnDown = *fd,
            .kCache = *kc,
            .vCache = *vc
        };

        const std::size_t convStateBytes = convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
        const std::size_t stateBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
        for (auto& layer : m_layers) {
            if (!layer.isRecurrent)
                continue;
            for (std::size_t s = 0; s < m_mtpDraftCount; ++s) {
                auto cs = allocTracked(convStateBytes);
                auto ss = allocTracked(stateBytes);
                if (!cs || !ss)
                    return std::unexpected(runnerError("Failed to allocate MTP recurrent snapshots", "mtp_snap_alloc_failed"));
                layer.convStateSnaps[s] = *cs;
                layer.ssmStateSnaps[s] = *ss;
            }
        }

        if (!allocF(m_config.hiddenDim, m_bufMtpLastHidden)
            || !allocF(m_config.hiddenDim, m_bufMtpHidden)
            || !allocF(m_config.hiddenDim, m_bufMtpEmb)
            || !allocF(m_config.hiddenDim * 2, m_bufMtpConcat)
            || !allocF(maxPrefillBatch * m_config.hiddenDim, m_bufMtpBEmb)
            || !allocF(maxPrefillBatch * m_config.hiddenDim * 2, m_bufMtpBConcat)
            || !allocF((maxMtpDrafts + 2) * m_config.hiddenDim, m_bufMtpBH)
            || !allocF((maxMtpDrafts + 1) * m_config.vocabSize, m_bufVerifyLogits)) {
            return std::unexpected(runnerError("Failed to allocate MTP scratch buffers", "mtp_scratch_alloc_failed"));
        }
    }

    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::resetStates()
{
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convElems = convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1);
    const std::size_t stateElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    std::vector<float> zeros(std::max(convElems, stateElems), 0.0F);
    const auto convZeroBytes = std::as_bytes(std::span(zeros.data(), convElems));
    const auto stateZeroBytes = std::as_bytes(std::span(zeros.data(), stateElems));

    for (auto& layer : m_layers) {
        if (!layer.isRecurrent)
            continue;
        if (const auto up = m_backend->upload(layer.convState, convZeroBytes); !up)
            return std::unexpected(runnerError(std::string(Compute::describeError(up.error())), "conv_reset_failed"));
        if (const auto up = m_backend->upload(layer.ssmState, stateZeroBytes); !up)
            return std::unexpected(runnerError(std::string(Compute::describeError(up.error())), "state_reset_failed"));
    }
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t pos,
    bool computeLogits)
{
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t kSize = m_config.ssmConvKernel;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t nKHeads = m_config.ssmGroupCount;
    const std::size_t nVHeads = m_config.ssmTimeStepRank;
    const std::size_t keyDim = nKHeads * stateDim;
    const std::size_t valDim = nVHeads * stateDim;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;

    if (auto ok = embeddingLookup(m_bufX, tokenId); !ok)
        return std::unexpected(ok.error());

    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    if (!m_layers.empty()) {
        if (auto ok = m_backend->rmsNorm(m_bufNorm, m_bufX, m_layers[0].attnNorm.id, hidden, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        auto& layer = m_layers[layerIdx];
        if (layer.isRecurrent) {
            if (auto ok = matVec(m_bufQkv, layer.attnQkv, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufZGate, layer.attnGate, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufAlpha, layer.ssmAlpha, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufBeta, layer.ssmBeta, m_bufNorm); !ok)
                return std::unexpected(ok.error());

            // Execute causal conv1d + SiLU, DeltaNet prep, recurrence, and gated RMSNorm fully on-device.
            if (auto ok = m_backend->causalConv1dSilu(m_bufConvOut, layer.convState, m_bufQkv, layer.ssmConv1d.id, convDim, kSize); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->deltaNetPrepare(
                    m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta,
                    m_bufConvOut, m_bufAlpha, m_bufBeta, layer.ssmDtBias.id, layer.ssmA.id,
                    nKHeads, nVHeads, stateDim, eps);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->gatedDeltaNetStep(
                    m_bufGdnOut, layer.ssmState, m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta, nVHeads, stateDim);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->gatedRmsNormSilu(m_bufGdnOut, m_bufGdnOut, layer.ssmNorm.id, m_bufZGate, nVHeads, stateDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

            if (auto ok = matVec(m_bufProj, layer.ssmOut, m_bufGdnOut); !ok)
                return std::unexpected(ok.error());
        } else {
            // Full GQA gated attention (interleaved double-width attn_q -> [Q_h, gate_h]) fully on-device.
            if (auto ok = matVec(m_bufQFull, layer.attnQ, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufK, layer.attnK, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufV, layer.attnV, m_bufNorm); !ok)
                return std::unexpected(ok.error());

            const std::size_t hd = m_config.headDim;
            if (auto ok = m_backend->splitInterleaved(m_bufQ, m_bufQGate, m_bufQFull, m_config.numQHeads, hd); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufQ, m_bufQ, layer.attnQNorm.id, m_config.numQHeads, hd, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufK, m_bufK, layer.attnKNorm.id, m_config.numKVHeads, hd, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->rope(m_bufQ, m_bufQ, m_config.numQHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->rope(m_bufK, m_bufK, m_config.numKVHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->kvCacheAppend(layer.kCache, layer.vCache, m_bufK, m_bufV, pos, kvDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->gqaAttention(
                    m_bufAttnOut, m_bufQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, pos + 1, attnScale);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->sigmoidMul(m_bufAttnOut, m_bufAttnOut, m_bufQGate, qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

            if (auto ok = matVec(m_bufProj, layer.attnOutput, m_bufAttnOut); !ok)
                return std::unexpected(ok.error());
        }

        // Fused attention residual + post-attention RMSNorm + SwiGLU FFN.
        if (auto ok = m_backend->addRmsNorm(m_bufNorm, m_bufX, m_bufProj, layer.postAttnNorm.id, hidden, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (layer.ffnGate.type == Gguf::TensorType::Q4_K && layer.ffnUp.type == Gguf::TensorType::Q4_K) {
            if (auto ok = m_backend->fusedSwiGluQ4K(m_bufFfnGate, layer.ffnGate.id, layer.ffnUp.id, m_bufNorm, m_config.ffnDim, hidden); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else {
            if (auto ok = matVec(m_bufFfnGate, layer.ffnGate, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufFfnUp, layer.ffnUp, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, m_config.ffnDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = matVec(m_bufProj, layer.ffnDown, m_bufFfnGate); !ok)
            return std::unexpected(ok.error());

        // Fuse end-of-layer FFN residual add with the next layer's attnNorm (or final outputNorm).
        if (layerIdx + 1 < m_layers.size()) {
            if (auto ok = m_backend->addRmsNorm(m_bufNorm, m_bufX, m_bufProj, m_layers[layerIdx + 1].attnNorm.id, hidden, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else if (computeLogits) {
            if (auto ok = m_backend->addRmsNorm(m_bufNorm, m_bufX, m_bufProj, m_outputNorm.id, hidden, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
    }

    if (!computeLogits)
        return { };

    if (auto ok = matVec(m_bufLogits, m_lmHead, m_bufNorm); !ok)
        return std::unexpected(ok.error());
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::forwardBatch(
    std::span<const std::uint32_t> tokenIds,
    std::size_t posStart,
    bool computeLastLogits,
    bool computeAllNorms)
{
    const std::size_t batch = tokenIds.size();
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t kSize = m_config.ssmConvKernel;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t nKHeads = m_config.ssmGroupCount;
    const std::size_t nVHeads = m_config.ssmTimeStepRank;
    const std::size_t keyDim = nKHeads * stateDim;
    const std::size_t valDim = nVHeads * stateDim;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    if (auto ok = m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds)); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = embeddingLookupBatch(m_bufBX, m_bufTokenIds, batch); !ok)
        return std::unexpected(ok.error());

    if (!m_layers.empty()) {
        if (auto ok = m_backend->rmsNormBatch(m_bufBNorm, m_bufBX, m_layers[0].attnNorm.id, hidden, batch, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        auto& layer = m_layers[layerIdx];
        if (layer.isRecurrent) {
            if (auto ok = matMat(m_bufBQkv, layer.attnQkv, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBZGate, layer.attnGate, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBAlpha, layer.ssmAlpha, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBBeta, layer.ssmBeta, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());

            if (auto ok = m_backend->causalConv1dSiluBatch(m_bufBConvOut, layer.convState, m_bufBQkv, layer.ssmConv1d.id, convDim, kSize, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->deltaNetPrepareBatch(
                    m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta,
                    m_bufBConvOut, m_bufBAlpha, m_bufBBeta, layer.ssmDtBias.id, layer.ssmA.id,
                    nKHeads, nVHeads, stateDim, eps, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->gatedDeltaNetBatch(
                    m_bufBGdnOut, layer.ssmState, m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta, nVHeads, stateDim, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->gatedRmsNormSilu(m_bufBGdnOut, m_bufBGdnOut, layer.ssmNorm.id, m_bufBZGate, batch * nVHeads, stateDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

            if (auto ok = matMat(m_bufBProj, layer.ssmOut, m_bufBGdnOut, batch); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = matMat(m_bufBQFull, layer.attnQ, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBK, layer.attnK, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBV, layer.attnV, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());

            const std::size_t hd = m_config.headDim;
            if (auto ok = m_backend->splitInterleaved(m_bufBQ, m_bufBQGate, m_bufBQFull, batch * m_config.numQHeads, hd); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufBQ, m_bufBQ, layer.attnQNorm.id, batch * m_config.numQHeads, hd, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufBK, m_bufBK, layer.attnKNorm.id, batch * m_config.numKVHeads, hd, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->ropeBatch(m_bufBQ, m_bufBQ, m_config.numQHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->ropeBatch(m_bufBK, m_bufBK, m_config.numKVHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->kvCacheAppendBatch(layer.kCache, layer.vCache, m_bufBK, m_bufBV, posStart, kvDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->gqaAttentionBatch(
                    m_bufBAttnOut, m_bufBQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, posStart, batch, attnScale);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->sigmoidMul(m_bufBAttnOut, m_bufBAttnOut, m_bufBQGate, batch * qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

            if (auto ok = matMat(m_bufBProj, layer.attnOutput, m_bufBAttnOut, batch); !ok)
                return std::unexpected(ok.error());
        }

        if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, layer.postAttnNorm.id, hidden, batch, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufBFfnGate, layer.ffnGate, m_bufBNorm, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(m_bufBFfnUp, layer.ffnUp, m_bufBNorm, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->siluMul(m_bufBFfnGate, m_bufBFfnGate, m_bufBFfnUp, batch * m_config.ffnDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufBProj, layer.ffnDown, m_bufBFfnGate, batch); !ok)
            return std::unexpected(ok.error());

        if (layerIdx + 1 < m_layers.size()) {
            if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, m_layers[layerIdx + 1].attnNorm.id, hidden, batch, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else if (computeLastLogits || computeAllNorms) {
            if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, m_outputNorm.id, hidden, batch, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
    }

    if (!computeLastLogits)
        return { };

    // Copy the last token's normalized hidden state and run LM-head GEMV into m_bufLogits.
    if (auto ok = m_backend->copyFloatSlice(m_bufNorm, m_bufBNorm, (batch - 1) * hidden, hidden); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return matVec(m_bufLogits, m_lmHead, m_bufNorm);
}

std::expected<void, APIError> Qwen35ModelRunner::restoreRecurrentSnapshot(std::size_t snapSlot) noexcept
{
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convBytes = convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t stateBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);

    for (auto& layer : m_layers) {
        if (!layer.isRecurrent)
            continue;
        if (auto ok = m_backend->copyBuffer(layer.convState, layer.convStateSnaps[snapSlot], convBytes); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "mtp_restore_failed"));
        if (auto ok = m_backend->copyBuffer(layer.ssmState, layer.ssmStateSnaps[snapSlot], stateBytes); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "mtp_restore_failed"));
    }
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::forwardMtpToken(
    std::uint32_t tokenId,
    Compute::BufferId hPrevBuf,
    std::size_t mtpPos,
    std::size_t ropePos,
    bool computeLogits)
{
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hiddenBytes = hidden * sizeof(float);
    const std::size_t hd = m_config.headDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * hd;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(hd));

    // Qwen3.5 NextN / MTP fusion: eh_proj([enorm(embed(t_{i+1})), hnorm(h_i)]).
    if (auto ok = embeddingLookup(m_bufMtpEmb, tokenId); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->rmsNorm(m_bufMtpConcat, m_bufMtpEmb, m_mtp.enorm.id, hidden, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->rmsNorm(m_bufNorm, hPrevBuf, m_mtp.hnorm.id, hidden, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->copyBuffer(m_bufMtpConcat, m_bufNorm, hiddenBytes, hiddenBytes, 0); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufX, m_mtp.ehProj, m_bufMtpConcat); !ok)
        return std::unexpected(ok.error());

    // Full GQA gated attention block (blk.<numLayers>).
    if (auto ok = m_backend->rmsNorm(m_bufNorm, m_bufX, m_mtp.attnNorm.id, hidden, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufQFull, m_mtp.attnQ, m_bufNorm); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(m_bufK, m_mtp.attnK, m_bufNorm); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(m_bufV, m_mtp.attnV, m_bufNorm); !ok)
        return std::unexpected(ok.error());

    if (auto ok = m_backend->splitInterleaved(m_bufQ, m_bufQGate, m_bufQFull, m_config.numQHeads, hd); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->headRmsNorm(m_bufQ, m_bufQ, m_mtp.attnQNorm.id, m_config.numQHeads, hd, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->headRmsNorm(m_bufK, m_bufK, m_mtp.attnKNorm.id, m_config.numKVHeads, hd, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->rope(m_bufQ, m_bufQ, m_config.numQHeads, hd, ropePos, m_config.ropeFreqBase, m_config.ropeDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->rope(m_bufK, m_bufK, m_config.numKVHeads, hd, ropePos, m_config.ropeFreqBase, m_config.ropeDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->kvCacheAppend(m_mtp.kCache, m_mtp.vCache, m_bufK, m_bufV, mtpPos, kvDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->gqaAttention(
            m_bufAttnOut, m_bufQ, m_mtp.kCache, m_mtp.vCache, m_config.numQHeads, m_config.numKVHeads, hd, mtpPos + 1, attnScale);
        !ok) {
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = m_backend->sigmoidMul(m_bufAttnOut, m_bufAttnOut, m_bufQGate, qDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufProj, m_mtp.attnOutput, m_bufAttnOut); !ok)
        return std::unexpected(ok.error());

    // SwiGLU FFN + shared_head_norm.
    if (auto ok = m_backend->addRmsNorm(m_bufNorm, m_bufX, m_bufProj, m_mtp.postAttnNorm.id, hidden, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (m_mtp.ffnGate.type == Gguf::TensorType::Q4_K && m_mtp.ffnUp.type == Gguf::TensorType::Q4_K) {
        if (auto ok = m_backend->fusedSwiGluQ4K(m_bufFfnGate, m_mtp.ffnGate.id, m_mtp.ffnUp.id, m_bufNorm, m_config.ffnDim, hidden); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    } else {
        if (auto ok = matVec(m_bufFfnGate, m_mtp.ffnGate, m_bufNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matVec(m_bufFfnUp, m_mtp.ffnUp, m_bufNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, m_config.ffnDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = matVec(m_bufProj, m_mtp.ffnDown, m_bufFfnGate); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->addRmsNorm(m_bufNorm, m_bufX, m_bufProj, m_mtp.sharedHeadNorm.id, hidden, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    if (!computeLogits)
        return { };
    return matVec(m_bufLogits, m_lmHead, m_bufNorm);
}

std::expected<void, APIError> Qwen35ModelRunner::forwardMtpBatch(
    std::span<const std::uint32_t> tokenIds,
    Compute::BufferId hPrevBatchBuf,
    std::size_t mtpPosStart,
    std::size_t ropePosStart,
    bool computeLastLogits)
{
    const std::size_t batch = tokenIds.size();
    if (batch == 0)
        return { };
    if (batch == 1)
        return forwardMtpToken(tokenIds[0], hPrevBatchBuf, mtpPosStart, ropePosStart, computeLastLogits);

    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hiddenBytes = hidden * sizeof(float);
    const std::size_t hd = m_config.headDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * hd;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(hd));

    if (auto ok = m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds)); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = embeddingLookupBatch(m_bufMtpBEmb, m_bufTokenIds, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->rmsNormBatch(m_bufMtpBEmb, m_bufMtpBEmb, m_mtp.enorm.id, hidden, batch, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->rmsNormBatch(m_bufBNorm, hPrevBatchBuf, m_mtp.hnorm.id, hidden, batch, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t dstBase = b * 2 * hiddenBytes;
        if (auto ok = m_backend->copyBuffer(m_bufMtpBConcat, m_bufMtpBEmb, hiddenBytes, dstBase, b * hiddenBytes); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->copyBuffer(m_bufMtpBConcat, m_bufBNorm, hiddenBytes, dstBase + hiddenBytes, b * hiddenBytes); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    if (auto ok = matMat(m_bufBX, m_mtp.ehProj, m_bufMtpBConcat, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->rmsNormBatch(m_bufBNorm, m_bufBX, m_mtp.attnNorm.id, hidden, batch, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(m_bufBQFull, m_mtp.attnQ, m_bufBNorm, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(m_bufBK, m_mtp.attnK, m_bufBNorm, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(m_bufBV, m_mtp.attnV, m_bufBNorm, batch); !ok)
        return std::unexpected(ok.error());

    if (auto ok = m_backend->splitInterleaved(m_bufBQ, m_bufBQGate, m_bufBQFull, batch * m_config.numQHeads, hd); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->headRmsNorm(m_bufBQ, m_bufBQ, m_mtp.attnQNorm.id, batch * m_config.numQHeads, hd, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->headRmsNorm(m_bufBK, m_bufBK, m_mtp.attnKNorm.id, batch * m_config.numKVHeads, hd, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->ropeBatch(m_bufBQ, m_bufBQ, m_config.numQHeads, hd, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->ropeBatch(m_bufBK, m_bufBK, m_config.numKVHeads, hd, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->kvCacheAppendBatch(m_mtp.kCache, m_mtp.vCache, m_bufBK, m_bufBV, mtpPosStart, kvDim, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->gqaAttentionBatch(
            m_bufBAttnOut, m_bufBQ, m_mtp.kCache, m_mtp.vCache, m_config.numQHeads, m_config.numKVHeads, hd, mtpPosStart, batch, attnScale);
        !ok) {
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = m_backend->sigmoidMul(m_bufBAttnOut, m_bufBAttnOut, m_bufBQGate, batch * qDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(m_bufBProj, m_mtp.attnOutput, m_bufBAttnOut, batch); !ok)
        return std::unexpected(ok.error());

    if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, m_mtp.postAttnNorm.id, hidden, batch, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(m_bufBFfnGate, m_mtp.ffnGate, m_bufBNorm, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(m_bufBFfnUp, m_mtp.ffnUp, m_bufBNorm, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->siluMul(m_bufBFfnGate, m_bufBFfnGate, m_bufBFfnUp, batch * m_config.ffnDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(m_bufBProj, m_mtp.ffnDown, m_bufBFfnGate, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, m_mtp.sharedHeadNorm.id, hidden, batch, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    if (!computeLastLogits)
        return { };
    if (auto ok = m_backend->copyFloatSlice(m_bufNorm, m_bufBNorm, (batch - 1) * hidden, hidden); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return matVec(m_bufLogits, m_lmHead, m_bufNorm);
}

std::expected<void, APIError> Qwen35ModelRunner::forwardBatchVerify(
    std::span<const std::uint32_t> tokenIds,
    std::size_t posStart)
{
    const std::size_t batch = tokenIds.size();
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t kSize = m_config.ssmConvKernel;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t nKHeads = m_config.ssmGroupCount;
    const std::size_t nVHeads = m_config.ssmTimeStepRank;
    const std::size_t keyDim = nKHeads * stateDim;
    const std::size_t valDim = nVHeads * stateDim;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    if (auto ok = m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds)); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = embeddingLookupBatch(m_bufBX, m_bufTokenIds, batch); !ok)
        return std::unexpected(ok.error());

    if (!m_layers.empty()) {
        if (auto ok = m_backend->rmsNormBatch(m_bufBNorm, m_bufBX, m_layers[0].attnNorm.id, hidden, batch, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        auto& layer = m_layers[layerIdx];
        if (layer.isRecurrent) {
            if (auto ok = matMat(m_bufBQkv, layer.attnQkv, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBZGate, layer.attnGate, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBAlpha, layer.ssmAlpha, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBBeta, layer.ssmBeta, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());

            // Zero-copy conv1d + DeltaNet verify pass with fused rollback snapshot writes.
            const std::span<const Compute::BufferId> convSnaps(layer.convStateSnaps.data(), batch - 1);
            const std::span<const Compute::BufferId> ssmSnaps(layer.ssmStateSnaps.data(), batch - 1);
            if (auto ok = m_backend->causalConv1dSiluBatchSnap(
                    m_bufBConvOut, layer.convState, m_bufBQkv, layer.ssmConv1d.id, convSnaps, convDim, kSize, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->deltaNetPrepareBatch(
                    m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta,
                    m_bufBConvOut, m_bufBAlpha, m_bufBBeta, layer.ssmDtBias.id, layer.ssmA.id,
                    nKHeads, nVHeads, stateDim, eps, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->gatedDeltaNetBatchSnap(
                    m_bufBGdnOut, layer.ssmState, m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta,
                    ssmSnaps, nVHeads, stateDim, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }

            if (auto ok = m_backend->gatedRmsNormSilu(m_bufBGdnOut, m_bufBGdnOut, layer.ssmNorm.id, m_bufBZGate, batch * nVHeads, stateDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(m_bufBProj, layer.ssmOut, m_bufBGdnOut, batch); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = matMat(m_bufBQFull, layer.attnQ, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBK, layer.attnK, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(m_bufBV, layer.attnV, m_bufBNorm, batch); !ok)
                return std::unexpected(ok.error());

            const std::size_t hd = m_config.headDim;
            if (auto ok = m_backend->splitInterleaved(m_bufBQ, m_bufBQGate, m_bufBQFull, batch * m_config.numQHeads, hd); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufBQ, m_bufBQ, layer.attnQNorm.id, batch * m_config.numQHeads, hd, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufBK, m_bufBK, layer.attnKNorm.id, batch * m_config.numKVHeads, hd, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->ropeBatch(m_bufBQ, m_bufBQ, m_config.numQHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->ropeBatch(m_bufBK, m_bufBK, m_config.numKVHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->kvCacheAppendBatch(layer.kCache, layer.vCache, m_bufBK, m_bufBV, posStart, kvDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->gqaAttentionBatch(
                    m_bufBAttnOut, m_bufBQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, posStart, batch, attnScale);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->sigmoidMul(m_bufBAttnOut, m_bufBAttnOut, m_bufBQGate, batch * qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(m_bufBProj, layer.attnOutput, m_bufBAttnOut, batch); !ok)
                return std::unexpected(ok.error());
        }

        if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, layer.postAttnNorm.id, hidden, batch, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufBFfnGate, layer.ffnGate, m_bufBNorm, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(m_bufBFfnUp, layer.ffnUp, m_bufBNorm, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->siluMul(m_bufBFfnGate, m_bufBFfnGate, m_bufBFfnUp, batch * m_config.ffnDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufBProj, layer.ffnDown, m_bufBFfnGate, batch); !ok)
            return std::unexpected(ok.error());

        if (layerIdx + 1 < m_layers.size()) {
            if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, m_layers[layerIdx + 1].attnNorm.id, hidden, batch, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else {
            if (auto ok = m_backend->addRmsNormBatch(m_bufBNorm, m_bufBX, m_bufBProj, m_outputNorm.id, hidden, batch, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
    }

    return matMat(m_bufVerifyLogits, m_lmHead, m_bufBNorm, batch);
}

std::expected<std::uint32_t, APIError> Qwen35ModelRunner::sampleNextTokenOnDevice(
    double temperature,
    double topP,
    std::mt19937_64& rng)
{
    if (auto ok = m_backend->argmax(m_bufArgmaxVal, m_bufArgmaxIdx, m_bufLogits, m_config.vocabSize); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    if (temperature <= 1e-6) {
        std::uint32_t bestId = 0;
        if (!m_backend->download(m_bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1))))
            return std::unexpected(runnerError("Failed to download argmax token ID"));
        return bestId;
    }

    constexpr std::size_t maxFiltered = 512;
    const float margin = 16.0F * static_cast<float>(temperature);
    if (auto ok = m_backend->filterLogitsAbove(
            m_bufTopVals, m_bufTopIds, m_bufTopCount, m_bufLogits, m_bufArgmaxVal, m_config.vocabSize, margin, maxFiltered);
        !ok) {
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    std::uint32_t count = 0;
    if (!m_backend->download(m_bufTopCount, std::as_writable_bytes(std::span(&count, 1))))
        return std::unexpected(runnerError("Failed to download filtered candidate count"));

    if (count == 0 || count > maxFiltered) {
        std::vector<float> logits(m_config.vocabSize, 0.0F);
        if (!m_backend->download(m_bufLogits, std::as_writable_bytes(std::span(logits))))
            return std::unexpected(runnerError("Failed to download fallback logits"));
        return sampleNextToken(logits, temperature, topP, rng);
    }

    std::array<float, maxFiltered> vals { };
    std::array<std::uint32_t, maxFiltered> ids { };
    if (!m_backend->download(m_bufTopVals, std::as_writable_bytes(std::span(vals.data(), count)))
        || !m_backend->download(m_bufTopIds, std::as_writable_bytes(std::span(ids.data(), count)))) {
        return std::unexpected(runnerError("Failed to download filtered logit candidates"));
    }

    std::array<SampleCandidate, maxFiltered> candidates { };
    for (std::size_t i = 0; i < count; ++i)
        candidates[i] = SampleCandidate { .logit = vals[i], .id = ids[i] };

    // Atomic append order on GPU is nondeterministic; sort deterministically by (logit desc, id asc).
    std::sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(count), [](const SampleCandidate& a, const SampleCandidate& b) noexcept {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });

    const std::size_t cap = std::min<std::size_t>(count, 256);
    const float invTemp = 1.0F / static_cast<float>(temperature);
    const float maxLogit = candidates[0].logit * invTemp;
    std::array<float, 256> probs { };
    double total = 0.0;
    for (std::size_t i = 0; i < cap; ++i) {
        const float p = std::exp(candidates[i].logit * invTemp - maxLogit);
        probs[i] = p;
        total += static_cast<double>(p);
    }

    double cumulative = 0.0;
    std::size_t keep = 0;
    for (std::size_t i = 0; i < cap; ++i) {
        probs[i] = static_cast<float>(static_cast<double>(probs[i]) / total);
        cumulative += static_cast<double>(probs[i]);
        ++keep;
        if (cumulative >= topP)
            break;
    }

    std::uniform_real_distribution<double> dist(0.0, cumulative);
    const double target = dist(rng);
    double acc = 0.0;
    for (std::size_t i = 0; i < keep; ++i) {
        acc += static_cast<double>(probs[i]);
        if (acc >= target)
            return candidates[i].id;
    }
    return candidates[keep - 1].id;
}

bool Qwen35ModelRunner::tryAcquireSlot() noexcept
{
    std::size_t current = m_inFlight.load(std::memory_order_relaxed);
    while (current < m_options.maxConcurrent) {
        if (m_inFlight.compare_exchange_weak(
                current, current + 1, std::memory_order_acquire, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

void Qwen35ModelRunner::releaseSlot() noexcept
{
    m_inFlight.fetch_sub(1, std::memory_order_release);
}

std::expected<ModelRunner::GenerationOutput, APIError> Qwen35ModelRunner::generate(
    const ChatCompletionRequest& request)
{
    GenerationOutput output;
    auto usage = generateStreaming(request, [&](const TokenEvent& ev) {
        output.events.push_back(ev);
        return true;
    });
    if (!usage)
        return std::unexpected(usage.error());
    output.usage = *usage;
    return output;
}

std::expected<TokenUsage, APIError> Qwen35ModelRunner::generateStreaming(
    const ChatCompletionRequest& request,
    const TokenCallback& onToken)
{
    std::lock_guard<std::mutex> lock(m_execMutex);

    std::vector<Tokenizer::ChatTurn> turns;
    turns.reserve(request.messages.size());
    for (const auto& msg : request.messages)
        turns.push_back(Tokenizer::ChatTurn { .role = roleToString(msg.role), .content = msg.content });

    const std::string prompt = Tokenizer::BpeTokenizer::formatQwen35Chat(turns, m_options.enableThinking);
    const std::vector<std::uint32_t> promptIds = m_tokenizer->encode(prompt);
    if (promptIds.empty() || promptIds.size() >= m_options.maxContextTokens) {
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            "Prompt token count exceeds configured context window",
            "invalid_request_error",
            "context_length_exceeded"));
    }

    if (auto ok = resetStates(); !ok)
        return std::unexpected(ok.error());
    m_lastMtpStats = MtpStats { };

    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hiddenBytes = hidden * sizeof(float);
    const std::size_t vocab = m_config.vocabSize;
    std::size_t pos = 0;
    std::size_t mtpPos = 0;
    std::size_t offset = 0;

    while (offset < promptIds.size()) {
        const std::size_t remaining = promptIds.size() - offset;
        const std::size_t chunk = std::min(remaining, maxPrefillBatch);
        const bool isLast = (offset + chunk == promptIds.size());
        if (chunk == 1) {
            if (auto ok = forwardToken(promptIds[offset], pos, isLast || m_mtp.loaded); !ok)
                return std::unexpected(ok.error());
            if (m_mtp.loaded) {
                if (offset > 0) {
                    if (auto ok = forwardMtpToken(promptIds[offset], m_bufMtpLastHidden, mtpPos, mtpPos + 1, false); !ok)
                        return std::unexpected(ok.error());
                    ++mtpPos;
                }
                if (auto ok = m_backend->copyBuffer(m_bufMtpLastHidden, m_bufNorm, hiddenBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
        } else {
            if (auto ok = forwardBatch(
                    std::span<const std::uint32_t>(promptIds.data() + offset, chunk),
                    pos,
                    isLast,
                    m_mtp.loaded);
                !ok) {
                return std::unexpected(ok.error());
            }
            if (m_mtp.loaded) {
                if (offset > 0) {
                    if (auto ok = forwardMtpToken(promptIds[offset], m_bufMtpLastHidden, mtpPos, mtpPos + 1, false); !ok)
                        return std::unexpected(ok.error());
                    ++mtpPos;
                }
                // Copy chunk's final trunk hidden state BEFORE forwardMtpBatch reuses m_bufBNorm as scratch.
                if (auto ok = m_backend->copyBuffer(m_bufMtpLastHidden, m_bufBNorm, hiddenBytes, 0, (chunk - 1) * hiddenBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = forwardMtpBatch(
                        std::span<const std::uint32_t>(promptIds.data() + offset + 1, chunk - 1),
                        m_bufBNorm,
                        mtpPos,
                        mtpPos + 1,
                        false);
                    !ok) {
                    return std::unexpected(ok.error());
                }
                mtpPos += (chunk - 1);
            }
        }
        offset += chunk;
        pos += chunk;
    }

    const std::uint64_t defaultMax = 256;
    const std::uint64_t maxGen = request.maxTokens.value_or(defaultMax);
    const double temperature = request.temperature.value_or(0.0);
    const double topP = request.topP.value_or(1.0);
    const bool isGreedy = (temperature <= 1e-6);
    std::mt19937_64 rng(m_options.seed.value_or(0x486572616C64ULL));

    std::string accumulated;
    std::uint64_t completionTokens = 0;
    FinishReason reason = FinishReason::Length;
    bool cancelled = false;
    bool stopLoop = false;

    auto emitToken = [&](std::uint32_t nextId) -> std::expected<bool, APIError> {
        ++completionTokens;
        if (m_tokenizer->isStopToken(nextId)) {
            reason = FinishReason::Stop;
            stopLoop = true;
            return true;
        }
        const auto piece = m_tokenizer->decodeToken(nextId, true);
        if (!piece)
            return std::unexpected(runnerError(std::string(Tokenizer::describeError(piece.error()))));

        std::string emit = *piece;
        accumulated.append(emit);

        bool hitStop = false;
        for (const auto& stopSeq : request.stop) {
            if (!stopSeq.empty()) {
                if (const std::size_t found = accumulated.find(stopSeq); found != std::string::npos) {
                    const std::size_t trim = accumulated.size() - found;
                    if (trim <= emit.size())
                        emit.resize(emit.size() - trim);
                    hitStop = true;
                    break;
                }
            }
        }

        if (!emit.empty() && onToken) {
            // Emit delta immediately before launching the next forward pass (REQ-003).
            if (!onToken(TokenEvent { .text = std::move(emit), .isFinal = false, .finishReason = std::nullopt })) {
                cancelled = true;
                stopLoop = true;
                return true;
            }
        }
        if (hitStop) {
            reason = FinishReason::Stop;
            stopLoop = true;
        }
        return true;
    };

    auto extractTopP = [&](std::vector<std::pair<std::uint32_t, double>>& distOut) -> std::expected<void, APIError> {
        distOut.clear();
        if (auto ok = m_backend->argmax(m_bufArgmaxVal, m_bufArgmaxIdx, m_bufLogits, vocab); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        constexpr std::size_t maxFiltered = 512;
        const float margin = 16.0F * static_cast<float>(temperature);
        if (auto ok = m_backend->filterLogitsAbove(
                m_bufTopVals, m_bufTopIds, m_bufTopCount, m_bufLogits, m_bufArgmaxVal, vocab, margin, maxFiltered);
            !ok) {
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        std::uint32_t count = 0;
        if (!m_backend->download(m_bufTopCount, std::as_writable_bytes(std::span(&count, 1))))
            return std::unexpected(runnerError("Failed to download filtered candidate count"));

        std::vector<SampleCandidate> candidates;
        if (count == 0 || count > maxFiltered) {
            std::vector<float> logits(vocab, 0.0F);
            if (!m_backend->download(m_bufLogits, std::as_writable_bytes(std::span(logits))))
                return std::unexpected(runnerError("Failed to download fallback logits"));
            candidates.reserve(std::min<std::size_t>(vocab, 256));
            for (std::size_t i = 0; i < vocab; ++i)
                candidates.push_back(SampleCandidate { .logit = logits[i], .id = static_cast<std::uint32_t>(i) });
            const std::size_t cap = std::min<std::size_t>(candidates.size(), 256);
            std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(cap), candidates.end(),
                [](const SampleCandidate& a, const SampleCandidate& b) noexcept {
                    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
                });
            candidates.resize(cap);
        } else {
            std::array<float, maxFiltered> vals { };
            std::array<std::uint32_t, maxFiltered> ids { };
            if (!m_backend->download(m_bufTopVals, std::as_writable_bytes(std::span(vals.data(), count)))
                || !m_backend->download(m_bufTopIds, std::as_writable_bytes(std::span(ids.data(), count)))) {
                return std::unexpected(runnerError("Failed to download filtered logit candidates"));
            }
            candidates.resize(count);
            for (std::size_t i = 0; i < count; ++i)
                candidates[i] = SampleCandidate { .logit = vals[i], .id = ids[i] };
            std::sort(candidates.begin(), candidates.end(), [](const SampleCandidate& a, const SampleCandidate& b) noexcept {
                return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
            });
            if (candidates.size() > 256)
                candidates.resize(256);
        }

        const float invTemp = 1.0F / static_cast<float>(temperature);
        const float maxLogit = candidates[0].logit * invTemp;
        double total = 0.0;
        distOut.reserve(candidates.size());
        for (const auto& c : candidates) {
            const double p = static_cast<double>(std::exp(c.logit * invTemp - maxLogit));
            distOut.emplace_back(c.id, p);
            total += p;
        }
        double cumulative = 0.0;
        std::size_t keep = 0;
        for (auto& [id, p] : distOut) {
            p /= total;
            cumulative += p;
            ++keep;
            if (cumulative >= topP)
                break;
        }
        distOut.resize(keep);
        for (auto& [id, p] : distOut)
            p /= cumulative;
        return { };
    };

    auto sampleFromDist = [&](const std::vector<std::pair<std::uint32_t, double>>& dist) -> std::uint32_t {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const double target = u(rng);
        double acc = 0.0;
        for (const auto& [id, p] : dist) {
            acc += p;
            if (acc >= target)
                return id;
        }
        return dist.back().first;
    };

    auto lookupProb = [](const std::vector<std::pair<std::uint32_t, double>>& dist, std::uint32_t id) -> double {
        for (const auto& [cid, p] : dist) {
            if (cid == id)
                return p;
        }
        return 0.0;
    };

    if (!m_mtp.loaded || maxGen == 0) {
        for (std::uint64_t step = 0; step < maxGen && pos < m_options.maxContextTokens; ++step) {
            const auto sampled = sampleNextTokenOnDevice(temperature, topP, rng);
            if (!sampled)
                return std::unexpected(sampled.error());
            const std::uint32_t nextId = *sampled;
            if (auto ok = emitToken(nextId); !ok)
                return std::unexpected(ok.error());
            if (stopLoop)
                break;
            if (step + 1 < maxGen && pos < m_options.maxContextTokens) {
                if (auto ok = forwardToken(nextId, pos++, true); !ok)
                    return std::unexpected(ok.error());
            }
        }
    } else {
        // Sample and emit the first token immediately from prefill logits (preserves low SSE TTFT).
        const auto firstTok = sampleNextTokenOnDevice(temperature, topP, rng);
        if (!firstTok)
            return std::unexpected(firstTok.error());
        std::uint32_t lastToken = *firstTok;
        if (auto ok = emitToken(lastToken); !ok)
            return std::unexpected(ok.error());

        // Pending accepted (tokenId, trunkHidden) pairs awaiting teacher-forced insertion into m_mtp KV cache.
        std::vector<std::uint32_t> pendingTokens { lastToken };
        if (auto ok = m_backend->copyBuffer(m_bufMtpBH, m_bufMtpLastHidden, hiddenBytes); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

        std::array<std::uint32_t, maxMtpDrafts> drafts { };
        std::array<std::uint32_t, maxMtpDrafts + 1> verifyIds { };
        std::array<std::vector<std::pair<std::uint32_t, double>>, maxMtpDrafts> draftDists;
        std::vector<std::pair<std::uint32_t, double>> targetDist;

        while (!stopLoop && completionTokens < maxGen && pos < m_options.maxContextTokens) {
            const std::uint64_t remainingGen = maxGen - completionTokens;
            const std::size_t remainingCtx = (m_options.maxContextTokens - pos > 1) ? (m_options.maxContextTokens - pos - 1) : 0;
            const std::size_t draftCount = std::min<std::size_t>(
                m_mtpDraftCount,
                std::min<std::size_t>(static_cast<std::size_t>(remainingGen > 0 ? remainingGen - 1 : 0), remainingCtx));

            if (draftCount == 0) {
                if (auto ok = forwardToken(pendingTokens.back(), pos++, true); !ok)
                    return std::unexpected(ok.error());
                const auto sampled = sampleNextTokenOnDevice(temperature, topP, rng);
                if (!sampled)
                    return std::unexpected(sampled.error());
                if (auto ok = emitToken(*sampled); !ok)
                    return std::unexpected(ok.error());
                break;
            }

            // 1. Sync pending teacher-forced (token, trunkHidden) pairs into MTP KV cache and predict first draft.
            if (auto ok = forwardMtpBatch(pendingTokens, m_bufMtpBH, mtpPos, mtpPos + 1, true); !ok)
                return std::unexpected(ok.error());
            mtpPos += pendingTokens.size();

            if (isGreedy) {
                const auto d0 = sampleNextTokenOnDevice(0.0, 1.0, rng);
                if (!d0)
                    return std::unexpected(d0.error());
                drafts[0] = *d0;
            } else {
                if (auto ok = extractTopP(draftDists[0]); !ok)
                    return std::unexpected(ok.error());
                drafts[0] = sampleFromDist(draftDists[0]);
            }

            // 2. Chain additional MTP drafts if draftCount > 1 (using MTP's own hidden state).
            for (std::size_t k = 1; k < draftCount; ++k) {
                if (auto ok = m_backend->copyBuffer(m_bufMtpHidden, m_bufNorm, hiddenBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = forwardMtpToken(drafts[k - 1], m_bufMtpHidden, mtpPos + k - 1, mtpPos + k, true); !ok)
                    return std::unexpected(ok.error());
                if (isGreedy) {
                    const auto dk = sampleNextTokenOnDevice(0.0, 1.0, rng);
                    if (!dk)
                        return std::unexpected(dk.error());
                    drafts[k] = *dk;
                } else {
                    if (auto ok = extractTopP(draftDists[k]); !ok)
                        return std::unexpected(ok.error());
                    drafts[k] = sampleFromDist(draftDists[k]);
                }
            }

            m_lastMtpStats.draftsProposed += draftCount;

            // 3. Verify [lastAccepted, draft_0, ..., draft_{draftCount-1}] in one trunk forwardBatchVerify pass.
            verifyIds[0] = pendingTokens.back();
            for (std::size_t k = 0; k < draftCount; ++k)
                verifyIds[k + 1] = drafts[k];

            if (auto ok = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), draftCount + 1), pos); !ok)
                return std::unexpected(ok.error());

            std::size_t accepted = 0;
            std::uint32_t nextBonusToken = 0;
            for (std::size_t s = 0; s <= draftCount; ++s) {
                if (auto ok = m_backend->copyFloatSlice(m_bufLogits, m_bufVerifyLogits, s * vocab, vocab); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

                if (isGreedy) {
                    const auto tId = sampleNextTokenOnDevice(0.0, 1.0, rng);
                    if (!tId)
                        return std::unexpected(tId.error());
                    if (s < draftCount && *tId == drafts[s]) {
                        ++accepted;
                        continue;
                    }
                    nextBonusToken = *tId;
                    break;
                }

                if (auto ok = extractTopP(targetDist); !ok)
                    return std::unexpected(ok.error());
                if (s == draftCount) {
                    nextBonusToken = sampleFromDist(targetDist);
                    break;
                }
                const std::uint32_t d = drafts[s];
                const double pD = lookupProb(targetDist, d);
                const double qD = lookupProb(draftDists[s], d);
                std::uniform_real_distribution<double> u(0.0, 1.0);
                if (qD > 0.0 && u(rng) * qD < pD) {
                    ++accepted;
                    continue;
                }
                // Exact Leviathan et al. residual resampling from norm(max(0, p - q)).
                std::vector<std::pair<std::uint32_t, double>> residual;
                residual.reserve(targetDist.size());
                double sumRes = 0.0;
                for (const auto& [tid, p] : targetDist) {
                    const double diff = std::max(0.0, p - lookupProb(draftDists[s], tid));
                    if (diff > 0.0) {
                        residual.emplace_back(tid, diff);
                        sumRes += diff;
                    }
                }
                if (sumRes > 0.0) {
                    for (auto& [tid, r] : residual)
                        r /= sumRes;
                    nextBonusToken = sampleFromDist(residual);
                } else {
                    nextBonusToken = sampleFromDist(targetDist);
                }
                break;
            }

            m_lastMtpStats.draftsAccepted += accepted;

            // 4. Emit accepted drafts followed by the bonus/corrected token, enforcing EOS/stop/maxGen per token.
            pendingTokens.clear();
            for (std::size_t s = 0; s < accepted && !stopLoop && completionTokens < maxGen; ++s) {
                pendingTokens.push_back(drafts[s]);
                if (auto ok = emitToken(drafts[s]); !ok)
                    return std::unexpected(ok.error());
            }
            if (!stopLoop && completionTokens < maxGen) {
                pendingTokens.push_back(nextBonusToken);
                if (auto ok = emitToken(nextBonusToken); !ok)
                    return std::unexpected(ok.error());
            }

            // 5. Roll back DeltaNet/conv1d state to the exact accepted prefix if any draft was rejected.
            if (accepted < draftCount) {
                if (auto ok = restoreRecurrentSnapshot(accepted); !ok)
                    return std::unexpected(ok.error());
            }
            pos += (accepted + 1);

            if (!pendingTokens.empty()) {
                if (auto ok = m_backend->copyBuffer(m_bufMtpBH, m_bufBNorm, (accepted + 1) * hiddenBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
        }
    }

    if (!cancelled && onToken)
        (void)onToken(TokenEvent { .text = "", .isFinal = true, .finishReason = reason });

    const auto usage = makeTokenUsage(static_cast<std::uint64_t>(promptIds.size()), completionTokens);
    if (!usage)
        return std::unexpected(runnerError("Token usage accounting overflow", "usage_overflow"));
    return *usage;
}

} // namespace Herald
