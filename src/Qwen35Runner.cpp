// REQ-005, REQ-006, REQ-007, REQ-008, REQ-009.
#include "herald/Qwen35Runner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numeric>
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

    /// @brief Numerically stable softplus `log(1 + exp(x))`.
    /// @param[in] x Scalar input.
    /// @return Strictly positive softplus value.
    /// @throws None (noexcept).
    [[nodiscard]] float softplus(float x) noexcept
    {
        if (x > 20.0F)
            return x;
        if (x < -20.0F)
            return std::exp(x);
        return std::log1p(std::exp(x));
    }

    /// @brief Logistic sigmoid `1 / (1 + exp(-x))`.
    /// @param[in] x Scalar input.
    /// @return Value in `[0, 1]`.
    /// @throws None (noexcept).
    [[nodiscard]] float sigmoid(float x) noexcept
    {
        return 1.0F / (1.0F + std::exp(-x));
    }

    /// @brief Sigmoid Linear Unit `x * sigmoid(x)`.
    /// @param[in] x Scalar input.
    /// @return Activated scalar.
    /// @throws None (noexcept).
    [[nodiscard]] float silu(float x) noexcept
    {
        return x * sigmoid(x);
    }

    /// @brief L2-normalizes a vector in place with epsilon stability (`Qwen3_5GatedDeltaNet`).
    /// @param[in,out] vec Vector span to normalize.
    /// @param[in] eps Stability epsilon.
    /// @param[in] scale Additional post-normalization scale factor.
    /// @throws None (noexcept).
    void l2NormalizeInPlace(std::span<float> vec, float eps, float scale = 1.0F) noexcept
    {
        double sumSq = 0.0;
        for (const float v : vec)
            sumSq += static_cast<double>(v) * static_cast<double>(v);
        const float factor = scale / std::sqrt(static_cast<float>(sumSq) + eps);
        for (float& v : vec)
            v *= factor;
    }

    /// @brief Applies in-place RMSNorm using host weight vector (`Qwen3_5Attention` Q/K norm and DeltaNet norm).
    /// @param[in,out] vec Vector to normalize.
    /// @param[in] weight Scale weights of matching length.
    /// @param[in] eps Stability epsilon.
    /// @throws None (noexcept).
    void hostRmsNormInPlace(std::span<float> vec, std::span<const float> weight, float eps) noexcept
    {
        double sumSq = 0.0;
        for (const float v : vec)
            sumSq += static_cast<double>(v) * static_cast<double>(v);
        const float invRms = 1.0F / std::sqrt(static_cast<float>(sumSq / static_cast<double>(vec.size())) + eps);
        for (std::size_t i = 0; i < vec.size(); ++i)
            vec[i] = vec[i] * invRms * weight[i];
    }

    /// @brief Reads an entire `F32` tensor into a host vector.
    /// @param[in] view Parsed GGUF view.
    /// @param[in] name Exact tensor name.
    /// @param[in] expectedCount Expected float element count.
    /// @return Host float vector or `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::expected<std::vector<float>, APIError> readHostF32(
        const Gguf::FileView& view,
        std::string_view name,
        std::size_t expectedCount)
    {
        const auto* info = view.findTensor(name);
        if (!info)
            return std::unexpected(runnerError("Missing required F32 tensor: " + std::string(name), "missing_tensor"));
        if (info->type != Gguf::TensorType::F32)
            return std::unexpected(runnerError("Expected F32 tensor for: " + std::string(name), "invalid_tensor_type"));
        if (info->elementCount() != expectedCount)
            return std::unexpected(runnerError("Unexpected element count for: " + std::string(name), "invalid_tensor_shape"));

        const auto bytes = view.tensorData(*info);
        std::vector<float> out(expectedCount, 0.0F);
        std::memcpy(out.data(), bytes.data(), expectedCount * sizeof(float));
        return out;
    }

    /// @brief Dequantizes one row of `token_embd.weight` (`F32`, `Q4_K`, `Q5_K`, or `Q6_K`) into `out`.
    /// @param[in] view Parsed GGUF view.
    /// @param[in] info Embedding tensor descriptor `[hiddenDim, vocabSize]`.
    /// @param[in] tokenId Row index in `[0, vocabSize)`.
    /// @param[out] out Destination span receiving `hiddenDim` floats.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> dequantizeEmbeddingRow(
        const Gguf::FileView& view,
        const Gguf::TensorInfo& info,
        std::uint32_t tokenId,
        std::span<float> out) noexcept
    {
        const std::size_t cols = out.size();
        const auto bytes = view.tensorData(info);

        if (info.type == Gguf::TensorType::F32) {
            const std::size_t rowBytes = cols * sizeof(float);
            const std::size_t offset = static_cast<std::size_t>(tokenId) * rowBytes;
            if (offset + rowBytes > bytes.size())
                return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Embedding row out of bounds", "server_error", "oob_embedding"));
            std::memcpy(out.data(), bytes.data() + offset, rowBytes);
            return { };
        }

        if ((cols % Gguf::superBlockElements) != 0)
            return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Quantized embedding width misaligned", "server_error", "bad_embedding_shape"));

        const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
        std::array<float, Gguf::superBlockElements> blockOut { };

        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            const std::size_t blockIdx = static_cast<std::size_t>(tokenId) * blocksPerRow + b;
            const std::size_t outBase = b * Gguf::superBlockElements;

            switch (info.type) {
            case Gguf::TensorType::Q4_K: {
                Gguf::BlockQ4K blk { };
                std::memcpy(&blk, bytes.data() + blockIdx * Gguf::q4KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ4K(blk, blockOut);
                break;
            }
            case Gguf::TensorType::Q5_K: {
                Gguf::BlockQ5K blk { };
                std::memcpy(&blk, bytes.data() + blockIdx * Gguf::q5KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ5K(blk, blockOut);
                break;
            }
            case Gguf::TensorType::Q6_K: {
                Gguf::BlockQ6K blk { };
                std::memcpy(&blk, bytes.data() + blockIdx * Gguf::q6KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ6K(blk, blockOut);
                break;
            }
            case Gguf::TensorType::F32:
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
                return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Unsupported embedding tensor format", "server_error", "unsupported_embedding"));
            }

            std::memcpy(out.data() + outBase, blockOut.data(), blockOut.size() * sizeof(float));
        }
        return { };
    }

    /// @brief Samples the next token ID from `logits` using greedy argmax or temperature + `top_p`.
    /// @param[in] logits Vocabulary logits vector.
    /// @param[in] temperature Sampling temperature (`0.0` = greedy argmax).
    /// @param[in] topP Nucleus probability threshold in `(0.0, 1.0]`.
    /// @param[in,out] rng Pseudo-random generator used when `temperature > 0.0`.
    /// @return Selected token ID.
    /// @throws std::bad_alloc if candidate index vector fails to allocate.
    [[nodiscard]] std::uint32_t sampleNextToken(
        std::span<const float> logits,
        double temperature,
        double topP,
        std::mt19937_64& rng)
    {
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

        const float invTemp = 1.0F / static_cast<float>(temperature);
        std::vector<std::uint32_t> indices(logits.size());
        std::iota(indices.begin(), indices.end(), 0U);
        std::sort(indices.begin(), indices.end(), [&](std::uint32_t a, std::uint32_t b) {
            return logits[a] > logits[b];
        });

        const float maxLogit = logits[indices[0]] * invTemp;
        std::vector<float> probs;
        probs.reserve(std::min<std::size_t>(logits.size(), 128));
        double total = 0.0;
        const std::size_t cap = std::min<std::size_t>(logits.size(), 256);
        for (std::size_t i = 0; i < cap; ++i) {
            const float p = std::exp(logits[indices[i]] * invTemp - maxLogit);
            probs.push_back(p);
            total += static_cast<double>(p);
        }

        double cumulative = 0.0;
        std::size_t keep = 0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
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
                return indices[i];
        }
        return indices[keep - 1];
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
        && info->type != Gguf::TensorType::Q6_K) {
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
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, "Unsupported weight format", "server_error", "unsupported_weight"));
    }
    if (!res)
        return std::unexpected(makeApiError(Http::StatusCode::InternalServerError, std::string(Compute::describeError(res.error())), "server_error", "matvec_failed"));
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

    m_tokenEmbdInfo = m_ggufView->findTensor("token_embd.weight");
    if (!m_tokenEmbdInfo || m_tokenEmbdInfo->elementCount() != static_cast<std::uint64_t>(m_config.vocabSize) * m_config.hiddenDim)
        return std::unexpected(runnerError("Missing or malformed token_embd.weight", "missing_tensor"));

    auto outNorm = uploadWeight("output_norm.weight", m_config.hiddenDim, 1);
    if (!outNorm)
        return std::unexpected(outNorm.error());
    m_outputNorm = *outNorm;

    const std::string_view headTensorName = m_ggufView->findTensor("output.weight") ? "output.weight" : "token_embd.weight";
    auto lmHead = uploadWeight(headTensorName, m_config.vocabSize, m_config.hiddenDim);
    if (!lmHead)
        return std::unexpected(lmHead.error());
    m_lmHead = *lmHead;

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
            auto conv = readHostF32(*m_ggufView, prefix + "ssm_conv1d.weight", static_cast<std::size_t>(m_config.ssmConvKernel) * convDim);
            auto dt = readHostF32(*m_ggufView, prefix + "ssm_dt.bias", m_config.ssmTimeStepRank);
            auto ssmA = readHostF32(*m_ggufView, prefix + "ssm_a", m_config.ssmTimeStepRank);
            auto sn = uploadWeight(prefix + "ssm_norm.weight", m_config.ssmStateSize, 1);
            auto so = uploadWeight(prefix + "ssm_out.weight", m_config.hiddenDim, valDim);
            if (!qkv || !gate || !alpha || !beta || !conv || !dt || !ssmA || !sn || !so)
                return std::unexpected(runnerError("Failed to upload DeltaNet tensors for " + prefix, "tensor_load_failed"));
            layer.attnQkv = *qkv;
            layer.attnGate = *gate;
            layer.ssmAlpha = *alpha;
            layer.ssmBeta = *beta;
            layer.ssmConv1d = std::move(*conv);
            layer.ssmDtBias = std::move(*dt);
            layer.ssmA = std::move(*ssmA);
            layer.ssmNorm = *sn;
            layer.ssmOut = *so;
            layer.convState.assign(static_cast<std::size_t>(m_config.ssmConvKernel - 1) * convDim, 0.0F);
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
        || !allocF(valDim, m_bufZGate)
        || !allocF(m_config.ssmTimeStepRank, m_bufAlpha)
        || !allocF(m_config.ssmTimeStepRank, m_bufBeta)
        || !allocF(m_config.ssmTimeStepRank, m_bufDecay)
        || !allocF(valDim, m_bufGdnQ)
        || !allocF(valDim, m_bufGdnK)
        || !allocF(valDim, m_bufGdnV)
        || !allocF(valDim, m_bufGdnOut)
        || !allocF(m_config.ssmStateSize, m_bufGdnNorm)
        || !allocF(qFullDim, m_bufQFull)
        || !allocF(qDim, m_bufQ)
        || !allocF(kvDim, m_bufK)
        || !allocF(kvDim, m_bufV)
        || !allocF(qDim, m_bufAttnOut)
        || !allocF(m_config.vocabSize, m_bufLogits)) {
        return std::unexpected(runnerError("Failed to allocate runner scratch buffers", "scratch_alloc_failed"));
    }

    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::resetStates()
{
    const std::size_t stateElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    std::vector<float> zeros(stateElems, 0.0F);
    const auto zeroBytes = std::as_bytes(std::span(zeros));

    for (auto& layer : m_layers) {
        if (!layer.isRecurrent)
            continue;
        std::fill(layer.convState.begin(), layer.convState.end(), 0.0F);
        if (const auto up = m_backend->upload(layer.ssmState, zeroBytes); !up)
            return std::unexpected(runnerError(std::string(Compute::describeError(up.error())), "state_reset_failed"));
    }
    return { };
}

std::expected<void, APIError> Qwen35ModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t pos,
    bool computeLogits,
    std::vector<float>& outLogits)
{
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t kSize = m_config.ssmConvKernel;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t nKHeads = m_config.ssmGroupCount;
    const std::size_t nVHeads = m_config.ssmTimeStepRank;
    const std::size_t keyDim = nKHeads * stateDim;
    const std::size_t valDim = nVHeads * stateDim;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qFullDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim * 2;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;

    std::vector<float> embdRow(hidden, 0.0F);
    if (auto ok = dequantizeEmbeddingRow(*m_ggufView, *m_tokenEmbdInfo, tokenId, embdRow); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->upload(m_bufX, std::as_bytes(std::span(embdRow))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    std::vector<float> qkvHost(convDim);
    std::vector<float> convOut(convDim);
    std::vector<float> zHost(valDim);
    std::vector<float> alphaHost(nVHeads);
    std::vector<float> betaHost(nVHeads);
    std::vector<float> decayHost(nVHeads);
    std::vector<float> qTiled(valDim);
    std::vector<float> kTiled(valDim);
    std::vector<float> gdnOutHost(valDim);
    std::vector<float> qFullHost(qFullDim);
    std::vector<float> qHost(qDim);
    std::vector<float> gateHost(qDim);
    std::vector<float> kHost(kvDim);
    std::vector<float> vHost(kvDim);
    std::vector<float> attnHost(qDim);

    const float gdnQScale = 1.0F / std::sqrt(static_cast<float>(stateDim));
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    for (auto& layer : m_layers) {
        if (auto ok = m_backend->rmsNorm(m_bufNorm, m_bufX, layer.attnNorm.id, hidden, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

        if (layer.isRecurrent) {
            if (auto ok = matVec(m_bufQkv, layer.attnQkv, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufZGate, layer.attnGate, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufAlpha, layer.ssmAlpha, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufBeta, layer.ssmBeta, m_bufNorm); !ok)
                return std::unexpected(ok.error());

            if (!m_backend->download(m_bufQkv, std::as_writable_bytes(std::span(qkvHost)))
                || !m_backend->download(m_bufZGate, std::as_writable_bytes(std::span(zHost)))
                || !m_backend->download(m_bufAlpha, std::as_writable_bytes(std::span(alphaHost)))
                || !m_backend->download(m_bufBeta, std::as_writable_bytes(std::span(betaHost)))) {
                return std::unexpected(runnerError("Failed to download DeltaNet projections"));
            }

            // Causal depthwise conv1d (kernel size kSize) + SiLU activation.
            const std::size_t hist = kSize - 1;
            for (std::size_t c = 0; c < convDim; ++c) {
                double acc = 0.0;
                const std::size_t wBase = c * kSize;
                for (std::size_t t = 0; t < hist; ++t)
                    acc += static_cast<double>(layer.convState[t * convDim + c]) * static_cast<double>(layer.ssmConv1d[wBase + t]);
                acc += static_cast<double>(qkvHost[c]) * static_cast<double>(layer.ssmConv1d[wBase + hist]);
                convOut[c] = silu(static_cast<float>(acc));
            }
            for (std::size_t t = 0; t + 1 < hist; ++t)
                std::memcpy(layer.convState.data() + t * convDim, layer.convState.data() + (t + 1) * convDim, convDim * sizeof(float));
            if (hist > 0)
                std::memcpy(layer.convState.data() + (hist - 1) * convDim, qkvHost.data(), convDim * sizeof(float));

            // Per-head L2Norm on Q and K (with 1/sqrt(stateDim) scale on Q) and tile nKHeads -> nVHeads.
            std::span<float> qRaw(convOut.data(), keyDim);
            std::span<float> kRaw(convOut.data() + keyDim, keyDim);
            std::span<float> vRaw(convOut.data() + 2 * keyDim, valDim);
            for (std::size_t h = 0; h < nKHeads; ++h) {
                l2NormalizeInPlace(qRaw.subspan(h * stateDim, stateDim), eps, gdnQScale);
                l2NormalizeInPlace(kRaw.subspan(h * stateDim, stateDim), eps, 1.0F);
            }
            for (std::size_t vh = 0; vh < nVHeads; ++vh) {
                // Qwen3.5 uses cyclic repeat/tile mapping (ggml_repeat_4d) from groupCount to timeStepRank.
                const std::size_t kh = vh % nKHeads;
                std::memcpy(qTiled.data() + vh * stateDim, qRaw.data() + kh * stateDim, stateDim * sizeof(float));
                std::memcpy(kTiled.data() + vh * stateDim, kRaw.data() + kh * stateDim, stateDim * sizeof(float));
            }

            for (std::size_t vh = 0; vh < nVHeads; ++vh) {
                const float g = layer.ssmA[vh] * softplus(alphaHost[vh] + layer.ssmDtBias[vh]);
                decayHost[vh] = std::exp(g);
                betaHost[vh] = sigmoid(betaHost[vh]);
            }

            if (!m_backend->upload(m_bufGdnQ, std::as_bytes(std::span(qTiled)))
                || !m_backend->upload(m_bufGdnK, std::as_bytes(std::span(kTiled)))
                || !m_backend->upload(m_bufGdnV, std::as_bytes(std::span(vRaw)))
                || !m_backend->upload(m_bufDecay, std::as_bytes(std::span(decayHost)))
                || !m_backend->upload(m_bufBeta, std::as_bytes(std::span(betaHost)))) {
                return std::unexpected(runnerError("Failed to upload DeltaNet inputs"));
            }

            if (auto ok = m_backend->gatedDeltaNetStep(
                    m_bufGdnOut, layer.ssmState, m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta, nVHeads, stateDim);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }

            // Per-head gated RMSNorm: rmsNorm(out_h, ssm_norm) * silu(z_h).
            if (!m_backend->download(m_bufGdnOut, std::as_writable_bytes(std::span(gdnOutHost))))
                return std::unexpected(runnerError("Failed to download DeltaNet output"));
            std::vector<float> ssmNormHost(stateDim);
            if (!m_backend->download(layer.ssmNorm.id, std::as_writable_bytes(std::span(ssmNormHost))))
                return std::unexpected(runnerError("Failed to download ssm_norm"));
            for (std::size_t vh = 0; vh < nVHeads; ++vh) {
                std::span<float> headOut(gdnOutHost.data() + vh * stateDim, stateDim);
                hostRmsNormInPlace(headOut, ssmNormHost, eps);
                for (std::size_t d = 0; d < stateDim; ++d)
                    headOut[d] *= silu(zHost[vh * stateDim + d]);
            }
            if (!m_backend->upload(m_bufGdnOut, std::as_bytes(std::span(gdnOutHost))))
                return std::unexpected(runnerError("Failed to upload gated DeltaNet output"));

            if (auto ok = matVec(m_bufProj, layer.ssmOut, m_bufGdnOut); !ok)
                return std::unexpected(ok.error());
        } else {
            // Full GQA gated attention (interleaved double-width attn_q -> [Q_h, gate_h]).
            if (auto ok = matVec(m_bufQFull, layer.attnQ, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufK, layer.attnK, m_bufNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufV, layer.attnV, m_bufNorm); !ok)
                return std::unexpected(ok.error());

            if (!m_backend->download(m_bufQFull, std::as_writable_bytes(std::span(qFullHost))))
                return std::unexpected(runnerError("Failed to download full-attn Q+gate"));
            const std::size_t hd = m_config.headDim;
            for (std::size_t h = 0; h < m_config.numQHeads; ++h) {
                std::memcpy(qHost.data() + h * hd, qFullHost.data() + h * (2 * hd), hd * sizeof(float));
                std::memcpy(gateHost.data() + h * hd, qFullHost.data() + h * (2 * hd) + hd, hd * sizeof(float));
            }

            // Per-head Q/K RMSNorm before partial RoPE.
            if (!m_backend->download(m_bufK, std::as_writable_bytes(std::span(kHost)))
                || !m_backend->download(m_bufV, std::as_writable_bytes(std::span(vHost)))) {
                return std::unexpected(runnerError("Failed to download K/V"));
            }
            std::vector<float> qnHost(hd);
            std::vector<float> knHost(hd);
            if (!m_backend->download(layer.attnQNorm.id, std::as_writable_bytes(std::span(qnHost)))
                || !m_backend->download(layer.attnKNorm.id, std::as_writable_bytes(std::span(knHost)))) {
                return std::unexpected(runnerError("Failed to download Q/K norms"));
            }
            for (std::size_t h = 0; h < m_config.numQHeads; ++h)
                hostRmsNormInPlace(std::span<float>(qHost.data() + h * hd, hd), qnHost, eps);
            for (std::size_t h = 0; h < m_config.numKVHeads; ++h)
                hostRmsNormInPlace(std::span<float>(kHost.data() + h * hd, hd), knHost, eps);

            if (!m_backend->upload(m_bufQ, std::as_bytes(std::span(qHost)))
                || !m_backend->upload(m_bufK, std::as_bytes(std::span(kHost)))) {
                return std::unexpected(runnerError("Failed to upload normed Q/K"));
            }
            if (auto ok = m_backend->rope(m_bufQ, m_bufQ, m_config.numQHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->rope(m_bufK, m_bufK, m_config.numKVHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

            // Append roped K and raw V to KV cache slot `pos`.
            if (!m_backend->download(m_bufK, std::as_writable_bytes(std::span(kHost))))
                return std::unexpected(runnerError("Failed to download roped K"));
            const std::size_t kvOffsetBytes = pos * kvDim * sizeof(float);
            if (!m_backend->upload(layer.kCache, std::as_bytes(std::span(kHost)), kvOffsetBytes)
                || !m_backend->upload(layer.vCache, std::as_bytes(std::span(vHost)), kvOffsetBytes)) {
                return std::unexpected(runnerError("Failed to append KV cache"));
            }

            if (auto ok = m_backend->gqaAttention(
                    m_bufAttnOut, m_bufQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, pos + 1, attnScale);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }

            if (!m_backend->download(m_bufAttnOut, std::as_writable_bytes(std::span(attnHost))))
                return std::unexpected(runnerError("Failed to download attention output"));
            for (std::size_t i = 0; i < qDim; ++i)
                attnHost[i] *= sigmoid(gateHost[i]);
            if (!m_backend->upload(m_bufAttnOut, std::as_bytes(std::span(attnHost))))
                return std::unexpected(runnerError("Failed to upload gated attention output"));

            if (auto ok = matVec(m_bufProj, layer.attnOutput, m_bufAttnOut); !ok)
                return std::unexpected(ok.error());
        }

        // Attention residual + post-attention RMSNorm + SwiGLU FFN + residual.
        if (auto ok = m_backend->add(m_bufX, m_bufX, m_bufProj, hidden); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->rmsNorm(m_bufNorm, m_bufX, layer.postAttnNorm.id, hidden, eps); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matVec(m_bufFfnGate, layer.ffnGate, m_bufNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matVec(m_bufFfnUp, layer.ffnUp, m_bufNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, m_config.ffnDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matVec(m_bufProj, layer.ffnDown, m_bufFfnGate); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->add(m_bufX, m_bufX, m_bufProj, hidden); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    if (!computeLogits)
        return { };

    if (auto ok = m_backend->rmsNorm(m_bufNorm, m_bufX, m_outputNorm.id, hidden, eps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufLogits, m_lmHead, m_bufNorm); !ok)
        return std::unexpected(ok.error());
    outLogits.resize(m_config.vocabSize);
    if (!m_backend->download(m_bufLogits, std::as_writable_bytes(std::span(outLogits))))
        return std::unexpected(runnerError("Failed to download output logits"));
    return { };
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

    std::vector<float> logits;
    std::size_t pos = 0;
    for (std::size_t i = 0; i < promptIds.size(); ++i) {
        const bool isLast = (i + 1 == promptIds.size());
        if (auto ok = forwardToken(promptIds[i], pos++, isLast, logits); !ok)
            return std::unexpected(ok.error());
    }

    const std::uint64_t defaultMax = 256;
    const std::uint64_t maxGen = request.maxTokens.value_or(defaultMax);
    const double temperature = request.temperature.value_or(0.0);
    const double topP = request.topP.value_or(1.0);
    std::mt19937_64 rng(m_options.seed.value_or(0x486572616C64ULL));

    GenerationOutput output;
    std::string accumulated;
    std::uint64_t completionTokens = 0;
    FinishReason reason = FinishReason::Length;

    for (std::uint64_t step = 0; step < maxGen && pos < m_options.maxContextTokens; ++step) {
        const std::uint32_t nextId = sampleNextToken(logits, temperature, topP, rng);
        ++completionTokens;

        if (m_tokenizer->isStopToken(nextId)) {
            reason = FinishReason::Stop;
            break;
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

        if (!emit.empty())
            output.events.push_back(TokenEvent { .text = std::move(emit), .isFinal = false, .finishReason = std::nullopt });
        if (hitStop) {
            reason = FinishReason::Stop;
            break;
        }

        if (step + 1 < maxGen && pos < m_options.maxContextTokens) {
            if (auto ok = forwardToken(nextId, pos++, true, logits); !ok)
                return std::unexpected(ok.error());
        }
    }

    output.events.push_back(TokenEvent { .text = "", .isFinal = true, .finishReason = reason });
    const auto usage = makeTokenUsage(static_cast<std::uint64_t>(promptIds.size()), completionTokens);
    if (!usage)
        return std::unexpected(runnerError("Token usage accounting overflow", "usage_overflow"));
    output.usage = *usage;
    return output;
}

} // namespace Herald
