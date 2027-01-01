#pragma once

// REQ-001-01, REQ-004-02, REQ-007-01, REQ-010.
#include "herald/protocol/RequestHandler.hpp"

#include "herald/types/Schemas.hpp"
#include "http/Parser.hpp"
#include "json/Constraint.hpp"
#include "json/Parser.hpp"
#include "json/Schema.hpp"
#include "json/Serializer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

namespace herald::protocol {

/// @brief Constant-time byte comparison to avoid timing side channels on Bearer tokens (`RFC 6750`).
/// @param[in] lhs First token view.
/// @param[in] rhs Second token view.
/// @return `true` if both tokens have equal length and identical bytes.
/// @throws None (noexcept).
/// @satisfies REQ-001-01
[[nodiscard]] inline bool constantTimeEquals(std::string_view lhs, std::string_view rhs) noexcept
{
    if (lhs.size() != rhs.size()) {
        return false;
    }
    unsigned char diff = 0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const unsigned int xorByte = static_cast<unsigned int>(static_cast<unsigned char>(lhs[i])) ^ static_cast<unsigned int>(static_cast<unsigned char>(rhs[i]));
        diff                       = static_cast<unsigned char>(static_cast<unsigned int>(diff) | xorByte);
    }
    return static_cast<int>(diff) == 0;
}

/// @brief Constructs a `400 Bad Request` parameter validation `APIError` (`REQ-004-02`).
/// @param[in] message Human-readable diagnostic message.
/// @param[in] code Machine-readable error code.
/// @param[in] param Offending parameter name.
/// @return Typed `APIError` carrying `http::StatusCode::BadRequest`.
/// @throws std::bad_alloc if string construction fails.
/// @satisfies REQ-004-02
[[nodiscard]] inline herald::types::APIError makeParamError(std::string message, std::string code, std::string param)
{
    return herald::types::makeApiError(http::StatusCode::BadRequest, std::move(message), "invalid_request_error", std::move(code), std::move(param));
}

/// @brief Constructs a `405 Method Not Allowed` `APIError` for a known route (`RFC 9110 §15.5.6`).
/// @param[in] message Method mismatch description.
/// @return Typed `APIError` carrying `http::StatusCode::MethodNotAllowed`.
/// @throws std::bad_alloc if string construction fails.
/// @satisfies REQ-001-01
[[nodiscard]] inline herald::types::APIError makeMethodNotAllowed(std::string message)
{
    return herald::types::makeApiError(http::StatusCode::MethodNotAllowed, std::move(message), "invalid_request_error", "method_not_allowed");
}

/// @brief Matches a known endpoint path to its allowed POST or GET route (`REQ-001-01`, `REQ-025-02`).
/// @param[in] path Stripped request target path.
/// @param[in] method Parsed HTTP method.
/// @return Matched route, or `405` `APIError`.
/// @throws std::bad_alloc if constructing error strings fails.
/// @satisfies REQ-025-02
[[nodiscard]] inline std::expected<herald::types::EndpointRoute, herald::types::APIError> matchKnownRoute(
    std::string_view path,
    http::Method method)
{
    if ((path == herald::types::chatCompletionsPath) || (path == herald::types::embeddingsPath)) {
        if (method != http::Method::Post) {
            return std::unexpected(makeMethodNotAllowed("Only HTTP POST is allowed on " + std::string(path)));
        }
        return (path == herald::types::chatCompletionsPath) ? herald::types::EndpointRoute::ChatCompletions : herald::types::EndpointRoute::Embeddings;
    }
    if (method != http::Method::Get) {
        return std::unexpected(makeMethodNotAllowed("Only HTTP GET is allowed on " + std::string(path)));
    }
    if (path == herald::types::modelsPath) {
        return herald::types::EndpointRoute::Models;
    }
    return (path == herald::types::healthPath) ? herald::types::EndpointRoute::Health : herald::types::EndpointRoute::Metrics;
}

/// @brief Maps a stripped HTTP path and method to its `EndpointRoute` (`REQ-001-01`, `REQ-012-01`).
/// @param[in] path Request target with query string stripped.
/// @param[in] method Parsed HTTP method.
/// @param[in] corsEnabled Enables unauthenticated `OPTIONS` preflights on known paths.
/// @return Matched route, or `404`/`405` `APIError`.
/// @throws std::bad_alloc if constructing error strings fails.
/// @satisfies REQ-001-01
[[nodiscard]] inline std::expected<herald::types::EndpointRoute, herald::types::APIError> matchEndpointRoute(
    std::string_view path,
    http::Method method,
    bool corsEnabled)
{
    const bool isKnown = ((path == herald::types::chatCompletionsPath) || (path == herald::types::embeddingsPath) || (path == herald::types::modelsPath) || (path == herald::types::healthPath) || (path == herald::types::metricsPath));
    if (!isKnown) {
        // RFC 9110 §15.5.5: unknown request target path returns 404 Not Found.
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::NotFound,
            "Unknown endpoint path '" + std::string(path) + "'",
            "invalid_request_error",
            "not_found"));
    }
    if (corsEnabled && (method == http::Method::Options)) {
        // RFC 9110 §9.3.7 / REQ-017-01: route CORS preflight unauthenticated on known paths.
        return herald::types::EndpointRoute::OptionsPreflight;
    }
    return matchKnownRoute(path, method);
}

} // namespace herald::protocol
