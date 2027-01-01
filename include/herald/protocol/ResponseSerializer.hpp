#pragma once

#include "herald/types/Types.hpp"

#include <expected>
#include <string>

namespace herald::protocol {

/// @brief Implements `ResponseSerializer` from `model/sysml/HeraldBlocks.sysml` (`REQ-002-02`, `REQ-003-01`, `REQ-004-01`, `REQ-005-02`, `REQ-006-01`).
/// @details Assembles JSON payloads, verifies `REQ-005-02` token usage accounting, validates every
///          serialized structure against the corresponding Draft-07 schema in `Schemas.hpp`, and
///          emits compact single-line RFC 8259 JSON via `lib/json`.
/// @satisfies REQ-002-02
class ResponseSerializer {
public:
    /// @brief Serializes a non-streaming `ChatCompletionResponse` (`REQ-002-02`, `REQ-005-02`, `REQ-006-01`).
    /// @details Rejects inconsistent `usage` sums before serialization (`REQ005_UsageAccountingInv`).
    /// @param[in] response Response object to serialize.
    /// @return Compact JSON string conforming to `chatCompletionResponseSchema()`, or `500` `APIError`.
    /// @throws std::bad_alloc if JSON construction or serialization fails.
    [[nodiscard]] std::expected<std::string, herald::types::APIError> serializeResponse(const herald::types::ChatCompletionResponse& response) const;

    /// @brief Serializes an SSE streaming `ChatCompletionChunk` (`REQ-003-01`, `REQ-006-01`).
    /// @details Output is guaranteed single-line (no raw CR/LF) for `sse::StreamEncoder`.
    /// @param[in] chunk Chunk object to serialize.
    /// @return Compact single-line JSON string conforming to `chatCompletionChunkSchema()`, or `500` `APIError`.
    /// @throws std::bad_alloc if JSON construction or serialization fails.
    [[nodiscard]] std::expected<std::string, herald::types::APIError> serializeChunk(const herald::types::ChatCompletionChunk& chunk) const;

    /// @brief Serializes an OpenAI-compatible `APIError` envelope (`REQ-004-01`).
    /// @details Validates against `apiErrorSchema()` before returning.
    /// @param[in] error Error envelope to serialize.
    /// @return Compact JSON string matching `model/schemas/api_error.schema.json`.
    /// @throws std::bad_alloc if JSON construction or serialization fails.
    [[nodiscard]] std::string serializeError(const herald::types::APIError& error) const;

    /// @brief Serializes a `GET /v1/models` response payload (`REQ-012-03`).
    /// @details Validates against `modelsListResponseSchema()` before returning.
    /// @param[in] response Models list response to serialize.
    /// @return Compact JSON string matching `model/schemas/models_list_response.schema.json`, or `500` `APIError`.
    /// @throws std::bad_alloc if JSON construction or serialization fails.
    [[nodiscard]] std::expected<std::string, herald::types::APIError> serializeModelsList(const herald::types::ModelsListResponse& response) const;

    /// @brief Serializes a `GET /health` liveness payload (`REQ-012-03`).
    /// @details Validates against `healthResponseSchema()` before returning.
    /// @param[in] response Health response to serialize.
    /// @return Compact JSON string matching `model/schemas/health_response.schema.json`, or `500` `APIError`.
    /// @throws std::bad_alloc if JSON construction or serialization fails.
    [[nodiscard]] std::expected<std::string, herald::types::APIError> serializeHealth(const herald::types::HealthResponse& response) const;

    /// @brief Serializes a `POST /v1/embeddings` response payload (`REQ-025-03`).
    /// @details Enforces `totalTokens == promptTokens`, finite vector elements, float or RFC 4648
    ///          base64 encoding, and validation against `embeddingResponseSchema()`.
    /// @param[in] response Embedding response object to serialize.
    /// @return Compact JSON string matching `model/schemas/embedding_response.schema.json`, or `500` `APIError`.
    /// @throws std::bad_alloc if JSON construction or serialization fails.
    [[nodiscard]] std::expected<std::string, herald::types::APIError> serializeEmbeddingResponse(const herald::types::EmbeddingResponse& response) const;
};

} // namespace herald::protocol
