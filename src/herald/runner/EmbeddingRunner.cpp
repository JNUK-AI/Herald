// REQ-004-01, REQ-014-01, REQ-025-04.
#include "herald/runner/EmbeddingRunner.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>

namespace herald::runner {

namespace {

    /// @brief L2-normalises a vector in double precision after optional MRL truncation (`REQ-025-04`).
    /// @param[in,out] vec Raw embedding vector.
    /// @param[in] dimensions Optional truncated output width.
    /// @throws None (noexcept).
    void truncateAndNormalize(std::vector<float>& vec, std::optional<std::size_t> dimensions) noexcept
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
        }
    }

    /// @brief Synthesises a deterministic non-zero embedding vector from a hash seed (`REQ-025-04`).
    /// @param[in] seed Input hash seed.
    /// @param[in] fullDim Full embedding dimension prior to truncation.
    /// @param[in] dimensions Optional MRL truncation dimension.
    /// @return L2-normalised deterministic vector.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::vector<float> synthesizeVector(
        std::uint64_t seed,
        std::size_t fullDim,
        std::optional<std::size_t> dimensions)
    {
        std::vector<float> vec(fullDim, 0.0F);
        std::uint64_t state = seed ^ 0x9E3779B97F4A7C15ULL;
        for (std::size_t i = 0; i < fullDim; ++i) {
            state                        = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const std::int32_t signedVal = static_cast<std::int32_t>((state >> 33U) & 0xFFFFU) - 32768;
            vec[i]                       = (static_cast<float>(signedVal) / 32768.0F) + (i == 0U ? 0.25F : 0.0F);
        }
        truncateAndNormalize(vec, dimensions);
        return vec;
    }

    /// @brief Validates token-ID inputs and returns deterministic embeddings (`REQ-025-04`).
    /// @param[in] request Embedding request holding `tokenInputs`.
    /// @param[in] maxCtx Maximum sequence length.
    /// @param[in] vocabSize Exclusive token ID bound.
    /// @param[in] fullDim Full vector width.
    /// @return Validated `EmbeddingOutput` or `400` `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::expected<EmbeddingRunner::EmbeddingOutput, herald::types::APIError> embedTokenSequences(
        const herald::types::EmbeddingRequest& request,
        std::size_t maxCtx,
        std::size_t vocabSize,
        std::size_t fullDim)
    {
        EmbeddingRunner::EmbeddingOutput out;
        out.embeddings.reserve(request.tokenInputs.size());
        std::uint64_t totalTokens = 0;
        for (const std::vector<std::uint32_t>& seq : request.tokenInputs) {
            if (seq.empty() || (seq.size() > maxCtx)) {
                return std::unexpected(herald::types::makeApiError(
                    http::StatusCode::BadRequest,
                    "Input token sequence length is invalid",
                    "invalid_request_error",
                    "invalid_input_length",
                    "input"));
            }
            std::uint64_t seed = seq.size();
            for (const std::uint32_t id : seq) {
                if (id >= vocabSize) {
                    return std::unexpected(herald::types::makeApiError(
                        http::StatusCode::BadRequest,
                        "Token ID exceeds vocabulary size",
                        "invalid_request_error",
                        "invalid_token_id",
                        "input"));
                }
                seed = seed * 1315423911ULL + id + 1ULL;
            }
            totalTokens += seq.size();
            out.embeddings.push_back(synthesizeVector(seed, fullDim, request.dimensions));
        }
        out.usage = herald::types::EmbeddingUsage { .promptTokens = totalTokens, .totalTokens = totalTokens };
        return out;
    }

    /// @brief Estimates tokens for text inputs and returns deterministic embeddings (`REQ-025-04`).
    /// @param[in] request Embedding request holding `textInputs`.
    /// @param[in] maxCtx Maximum sequence length.
    /// @param[in] fullDim Full vector width.
    /// @return Validated `EmbeddingOutput` or `400` `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::expected<EmbeddingRunner::EmbeddingOutput, herald::types::APIError> embedTextSequences(
        const herald::types::EmbeddingRequest& request,
        std::size_t maxCtx,
        std::size_t fullDim)
    {
        EmbeddingRunner::EmbeddingOutput out;
        out.embeddings.reserve(request.textInputs.size());
        std::uint64_t totalTokens = 0;
        for (const std::string& text : request.textInputs) {
            const std::size_t approxTokens = std::max<std::size_t>(1U, (text.size() + 3U) / 4U);
            if (approxTokens > maxCtx) {
                return std::unexpected(herald::types::makeApiError(
                    http::StatusCode::BadRequest,
                    "Input text exceeds maximum context length",
                    "invalid_request_error",
                    "context_length_exceeded",
                    "input"));
            }
            std::uint64_t seed = 1469598103934665603ULL;
            for (const char ch : text) {
                seed ^= static_cast<unsigned char>(ch);
                seed *= 1099511628211ULL;
            }
            totalTokens += approxTokens;
            out.embeddings.push_back(synthesizeVector(seed, fullDim, request.dimensions));
        }
        out.usage = herald::types::EmbeddingUsage { .promptTokens = totalTokens, .totalTokens = totalTokens };
        return out;
    }

} // namespace

DeterministicEmbeddingRunner::DeterministicEmbeddingRunner(
    std::size_t dim,
    std::size_t maxContext,
    std::size_t vocabSize,
    std::size_t maxConcurrent)
    : m_dim(std::max<std::size_t>(1U, dim))
    , m_maxContext(std::max<std::size_t>(1U, maxContext))
    , m_vocabSize(std::max<std::size_t>(1U, vocabSize))
    , m_admission(maxConcurrent, 0U, 0U)
{
}

DeterministicEmbeddingRunner::~DeterministicEmbeddingRunner() noexcept
{
    m_admission.shutdown();
}

bool DeterministicEmbeddingRunner::tryAcquireSlot() noexcept
{
    return m_admission.acquire();
}

void DeterministicEmbeddingRunner::releaseSlot() noexcept
{
    m_admission.release();
}

void DeterministicEmbeddingRunner::cancelQueuedSlots() noexcept
{
    m_admission.shutdown();
}

std::expected<EmbeddingRunner::EmbeddingOutput, herald::types::APIError> DeterministicEmbeddingRunner::embed(
    const herald::types::EmbeddingRequest& request)
{
    if (m_simulateFailure) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::InternalServerError,
            "Simulated embedding execution failure",
            "server_error",
            "embedding_failed"));
    }
    if (request.dimensions.has_value() && ((*request.dimensions == 0U) || (*request.dimensions > m_dim))) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::BadRequest,
            "Parameter 'dimensions' must be in [1, " + std::to_string(m_dim) + "]",
            "invalid_request_error",
            "invalid_value",
            "dimensions"));
    }
    if (!request.tokenInputs.empty()) {
        return embedTokenSequences(request, m_maxContext, m_vocabSize, m_dim);
    }
    if (!request.textInputs.empty()) {
        return embedTextSequences(request, m_maxContext, m_dim);
    }
    return std::unexpected(herald::types::makeApiError(
        http::StatusCode::BadRequest,
        "Parameter 'input' must not be empty",
        "invalid_request_error",
        "invalid_value",
        "input"));
}

} // namespace herald::runner
