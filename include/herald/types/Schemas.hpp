#pragma once

#include "json/Value.hpp"

namespace herald::types {

/// @brief Returns the parsed Draft-07 schema for `POST /v1/chat/completions` requests (`REQ-001-01`).
/// @details Mirrors `model/schemas/chat_completion_request.schema.json`.
/// @return Const reference to the singleton parsed `Json::Value` schema.
/// @throws std::bad_alloc or std::runtime_error only on first initialization failure.
[[nodiscard]] const Json::Value& chatCompletionRequestSchema();

/// @brief Returns the parsed Draft-07 schema for non-streaming `200` responses (`REQ-002-01`, `REQ-005-01`, `REQ-006-01`).
/// @details Mirrors `model/schemas/chat_completion_response.schema.json`.
/// @return Const reference to the singleton parsed `Json::Value` schema.
/// @throws std::bad_alloc or std::runtime_error only on first initialization failure.
[[nodiscard]] const Json::Value& chatCompletionResponseSchema();

/// @brief Returns the parsed Draft-07 schema for SSE streaming chunk payloads (`REQ-003-01`, `REQ-006-01`).
/// @details Mirrors `model/schemas/chat_completion_chunk.schema.json`.
/// @return Const reference to the singleton parsed `Json::Value` schema.
/// @throws std::bad_alloc or std::runtime_error only on first initialization failure.
[[nodiscard]] const Json::Value& chatCompletionChunkSchema();

/// @brief Returns the parsed Draft-07 schema for OpenAI-compatible error envelopes (`REQ-004-03`).
/// @details Mirrors `model/schemas/api_error.schema.json`.
/// @return Const reference to the singleton parsed `Json::Value` schema.
/// @throws std::bad_alloc or std::runtime_error only on first initialization failure.
[[nodiscard]] const Json::Value& apiErrorSchema();

/// @brief Returns the parsed Draft-07 schema for `GET /v1/models` responses (`REQ-012-01`).
/// @details Mirrors `model/schemas/models_list_response.schema.json`.
/// @return Const reference to the singleton parsed `Json::Value` schema.
/// @throws std::bad_alloc or std::runtime_error only on first initialization failure.
[[nodiscard]] const Json::Value& modelsListResponseSchema();

/// @brief Returns the parsed Draft-07 schema for `GET /health` responses (`REQ-012-01`).
/// @details Mirrors `model/schemas/health_response.schema.json`.
/// @return Const reference to the singleton parsed `Json::Value` schema.
/// @throws std::bad_alloc or std::runtime_error only on first initialization failure.
[[nodiscard]] const Json::Value& healthResponseSchema();

} // namespace herald::types
