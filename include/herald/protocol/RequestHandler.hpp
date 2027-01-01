#pragma once

#include "herald/types/Types.hpp"
#include "http/Types.hpp"
#include "json/Value.hpp"

#include <expected>
#include <optional>
#include <string_view>

namespace herald::protocol {

/// @brief Parsed HTTP/1.1 request paired with its matched `EndpointRoute` (`REQ-001-01`, `REQ-012-01`).
/// @satisfies REQ-001-01
struct RoutedHttpRequest {
    herald::types::EndpointRoute route { herald::types::EndpointRoute::ChatCompletions }; ///< Matched endpoint route.
    http::Request request; ///< Parsed HTTP/1.1 request message.
};

/// @brief Implements the `RequestHandler` block from `model/sysml/HeraldBlocks.sysml` (`REQ-001-01`, `REQ-004-02`, `REQ-012-01`).
/// @details Enforces HTTP/1.1 routing (`400`/`404`/`405`), Bearer auth (`401`, `RFC 6750`),
///          RFC 8259 JSON parsing (`400`), Draft-07 schema validation (`400`), and sampling
///          parameter bounds validation (`400`).
/// @satisfies REQ-001-01
class RequestHandler {
public:
    /// @brief Parses and routes an inbound HTTP/1.1 request across all Herald endpoints (`REQ-001-01`, `REQ-012-01`, `REQ-017-01`).
    /// @details Routes `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, and optional
    ///          CORS `OPTIONS` preflights on known paths when `corsEnabled` is `true`.
    ///          Returns `400` on malformed HTTP, `404` on unknown path, and `405` on wrong method.
    /// @param[in] rawHttp Raw HTTP/1.1 request bytes.
    /// @param[in] corsEnabled Permits `OPTIONS` preflight routing on known endpoint paths when `true`.
    /// @return `RoutedHttpRequest`, or `APIError` (`400`/`404`/`405`).
    /// @throws std::bad_alloc if constructing strings or errors fails.
    [[nodiscard]] std::expected<RoutedHttpRequest, herald::types::APIError> parseAndRouteHttp(
        std::string_view rawHttp,
        bool corsEnabled = false) const;

    /// @brief Parses and routes an inbound HTTP/1.1 request (`ParseHTTP`, `REQ-001-01`, `REQ-004-02`).
    /// @details Returns `400` on malformed HTTP, `404` on unknown path, and `405` on non-`POST`.
    /// @param[in] rawHttp Raw HTTP/1.1 request bytes.
    /// @return Parsed `http::Request`, or `APIError` (`400`/`404`/`405`).
    /// @throws std::bad_alloc if constructing strings or errors fails.
    [[nodiscard]] std::expected<http::Request, herald::types::APIError> parseHttp(std::string_view rawHttp) const;

    /// @brief Validates optional Bearer authentication (`ValidateAuth`, `RFC 6750`, `REQ-004-02`).
    /// @details If `expectedToken` is `std::nullopt`, authentication is disabled and succeeds.
    ///          Uses constant-time byte comparison when comparing tokens.
    /// @param[in] request Parsed HTTP/1.1 request.
    /// @param[in] expectedToken Optional configured Bearer token.
    /// @return Empty expected on success, or `401` `APIError`.
    /// @throws std::bad_alloc if constructing error strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> validateAuth(
        const http::Request& request,
        std::optional<std::string_view> expectedToken) const;

    /// @brief Parses the HTTP request body as RFC 8259 JSON (`ParseJSON`, `REQ-001-01`, `REQ-004-02`).
    /// @param[in] body Raw request body string.
    /// @return Parsed `json::Value`, or `400` `APIError`.
    /// @throws std::bad_alloc if JSON allocation fails.
    [[nodiscard]] std::expected<json::Value, herald::types::APIError> parseJson(std::string_view body) const;

    /// @brief Validates the parsed JSON value against `chatCompletionRequestSchema()` (`ValidateSchema`).
    /// @param[in] root Parsed request JSON value.
    /// @return Empty expected on conformance, or `400` `APIError`.
    /// @throws std::bad_alloc if formatting error messages fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> validateSchema(const json::Value& root) const;

    /// @brief Extracts and bounds-checks a typed `ChatCompletionRequest` (`ValidateParams`, `REQ-004-02`).
    /// @details Enforces `temperature ∈ [0, 2]`, `top_p ∈ [0, 1]`, `max_tokens ≥ 1`, and `|stop| ≤ 4`.
    /// @param[in] root Schema-validated JSON request object.
    /// @return Typed `ChatCompletionRequest`, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or vectors fails.
    [[nodiscard]] std::expected<herald::types::ChatCompletionRequest, herald::types::APIError> validateParams(const json::Value& root) const;

    /// @brief Validates a parsed JSON value against `embeddingRequestSchema()` (`REQ-025-02`).
    /// @param[in] root Parsed request JSON value.
    /// @return Empty expected on conformance, or `400` `APIError`.
    /// @throws std::bad_alloc if formatting error messages fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> validateEmbeddingSchema(const json::Value& root) const;

    /// @brief Extracts and bounds-checks a typed `EmbeddingRequest` (`REQ-025-02`).
    /// @details Accepts string, string array, token-ID array, or array of token-ID arrays,
    ///          validating `encoding_format`, `dimensions`, and token ID bounds.
    /// @param[in] root Schema-validated JSON request object.
    /// @return Typed `EmbeddingRequest`, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or vectors fails.
    [[nodiscard]] std::expected<herald::types::EmbeddingRequest, herald::types::APIError> validateEmbeddingParams(const json::Value& root) const;
};

} // namespace herald::protocol
