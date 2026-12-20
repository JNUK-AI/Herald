// REQ-001, REQ-004, REQ-007, REQ-010.
#include "herald/RequestHandler.hpp"

#include "herald/Schemas.hpp"
#include "http/Parser.hpp"
#include "json/Parser.hpp"
#include "json/Schema.hpp"

#include <cmath>
#include <string>

namespace Herald {

namespace {

    /// @brief Constant-time byte comparison to avoid timing side channels on Bearer tokens (`RFC 6750`).
    /// @param[in] lhs First token view.
    /// @param[in] rhs Second token view.
    /// @return `true` if both tokens have equal length and identical bytes.
    /// @throws None (noexcept).
    [[nodiscard]] bool constantTimeEquals(std::string_view lhs, std::string_view rhs) noexcept
    {
        if (lhs.size() != rhs.size())
            return false;
        unsigned char diff = 0;
        for (std::size_t i = 0; i < lhs.size(); ++i)
            diff |= static_cast<unsigned char>(lhs[i] ^ rhs[i]);
        return diff == 0;
    }

} // namespace

std::expected<RoutedHttpRequest, APIError> RequestHandler::parseAndRouteHttp(std::string_view rawHttp) const
{
    auto parsed = Http::parseRequest(rawHttp);
    if (!parsed) {
        // RFC 9110 §15.5.1: malformed/incomplete/oversized HTTP maps to 400 Bad Request.
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            std::string(Http::describeParseError(parsed.error())),
            "invalid_request_error",
            "malformed_http"));
    }

    // Strip optional query string when routing against canonical endpoint paths.
    std::string_view path = parsed->target;
    if (const std::size_t qpos = path.find('?'); qpos != std::string_view::npos)
        path = path.substr(0, qpos);

    if (path == chatCompletionsPath) {
        if (parsed->method != Http::Method::Post) {
            // RFC 9110 §15.5.6: non-POST verb on /v1/chat/completions returns 405 Method Not Allowed.
            return std::unexpected(makeApiError(
                Http::StatusCode::MethodNotAllowed,
                "Only HTTP POST is allowed on /v1/chat/completions",
                "invalid_request_error",
                "method_not_allowed"));
        }
        return RoutedHttpRequest { .route = EndpointRoute::ChatCompletions, .request = std::move(*parsed) };
    }

    if (path == modelsPath) {
        if (parsed->method != Http::Method::Get) {
            // RFC 9110 §15.5.6: non-GET verb on /v1/models returns 405 Method Not Allowed.
            return std::unexpected(makeApiError(
                Http::StatusCode::MethodNotAllowed,
                "Only HTTP GET is allowed on /v1/models",
                "invalid_request_error",
                "method_not_allowed"));
        }
        return RoutedHttpRequest { .route = EndpointRoute::Models, .request = std::move(*parsed) };
    }

    if (path == healthPath) {
        if (parsed->method != Http::Method::Get) {
            // RFC 9110 §15.5.6: non-GET verb on /health returns 405 Method Not Allowed.
            return std::unexpected(makeApiError(
                Http::StatusCode::MethodNotAllowed,
                "Only HTTP GET is allowed on /health",
                "invalid_request_error",
                "method_not_allowed"));
        }
        return RoutedHttpRequest { .route = EndpointRoute::Health, .request = std::move(*parsed) };
    }

    // RFC 9110 §15.5.5: unknown request target path returns 404 Not Found.
    return std::unexpected(makeApiError(
        Http::StatusCode::NotFound,
        "Unknown endpoint path '" + std::string(path) + "'",
        "invalid_request_error",
        "not_found"));
}

std::expected<Http::Request, APIError> RequestHandler::parseHttp(std::string_view rawHttp) const
{
    auto parsed = Http::parseRequest(rawHttp);
    if (!parsed) {
        // RFC 9110 §15.5.1: malformed/incomplete/oversized HTTP maps to 400 Bad Request.
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            std::string(Http::describeParseError(parsed.error())),
            "invalid_request_error",
            "malformed_http"));
    }

    // Strip optional query string when routing against the canonical endpoint path.
    std::string_view path = parsed->target;
    if (const std::size_t qpos = path.find('?'); qpos != std::string_view::npos)
        path = path.substr(0, qpos);

    if (path != chatCompletionsPath) {
        // RFC 9110 §15.5.5: unknown request target path returns 404 Not Found.
        return std::unexpected(makeApiError(
            Http::StatusCode::NotFound,
            "Unknown endpoint path '" + std::string(path) + "'",
            "invalid_request_error",
            "not_found"));
    }

    if (parsed->method != Http::Method::Post) {
        // RFC 9110 §15.5.6: non-POST verb on /v1/chat/completions returns 405 Method Not Allowed.
        return std::unexpected(makeApiError(
            Http::StatusCode::MethodNotAllowed,
            "Only HTTP POST is allowed on /v1/chat/completions",
            "invalid_request_error",
            "method_not_allowed"));
    }

    return std::move(*parsed);
}

std::expected<void, APIError> RequestHandler::validateAuth(
    const Http::Request& request,
    std::optional<std::string_view> expectedToken) const
{
    if (!expectedToken)
        return { };

    const auto token = Http::extractBearerToken(request);
    if (!token) {
        // RFC 6750 §3.1 / RFC 9110 §15.5.2: missing or malformed Bearer token -> 401.
        return std::unexpected(makeApiError(
            Http::StatusCode::Unauthorized,
            std::string(Http::describeBearerError(token.error())),
            "authentication_error",
            "invalid_api_key"));
    }

    if (!constantTimeEquals(*token, *expectedToken)) {
        return std::unexpected(makeApiError(
            Http::StatusCode::Unauthorized,
            "Invalid Bearer API key",
            "authentication_error",
            "invalid_api_key"));
    }

    return { };
}

std::expected<Json::Value, APIError> RequestHandler::parseJson(std::string_view body) const
{
    auto parsed = Json::parse(body);
    if (!parsed) {
        // RFC 8259 / RFC 9110 §15.5.1: invalid JSON body -> 400 Bad Request.
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            std::string(Json::describeParseError(parsed.error().code)),
            "invalid_request_error",
            "invalid_json"));
    }
    return std::move(*parsed);
}

std::expected<void, APIError> RequestHandler::validateSchema(const Json::Value& root) const
{
    const auto res = Json::validate(root, chatCompletionRequestSchema());
    if (!res) {
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            res.error().path + ": " + res.error().detail,
            "invalid_request_error",
            "invalid_schema"));
    }
    return { };
}

std::expected<ChatCompletionRequest, APIError> RequestHandler::validateParams(const Json::Value& root) const
{
    ChatCompletionRequest req;

    const auto* modelNode = root.find("model");
    if (!modelNode || !modelNode->isString() || modelNode->asString().empty()) {
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            "Parameter 'model' must be a non-empty string",
            "invalid_request_error",
            "invalid_value",
            "model"));
    }
    req.model = modelNode->asString();

    const auto* messagesNode = root.find("messages");
    if (!messagesNode || !messagesNode->isArray() || messagesNode->asArray().empty()) {
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            "Parameter 'messages' must be a non-empty array",
            "invalid_request_error",
            "invalid_value",
            "messages"));
    }
    for (const auto& item : messagesNode->asArray()) {
        const auto* roleNode = item.find("role");
        const auto* contentNode = item.find("content");
        const auto role = roleNode && roleNode->isString() ? parseRole(roleNode->asString()) : std::nullopt;
        if (!role || !contentNode || !contentNode->isString()) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Each message must contain valid 'role' and 'content'",
                "invalid_request_error",
                "invalid_value",
                "messages"));
        }
        req.messages.push_back(ChatMessage { .role = *role, .content = contentNode->asString() });
    }

    if (const auto* streamNode = root.find("stream")) {
        if (!streamNode->isBool()) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'stream' must be a boolean",
                "invalid_request_error",
                "invalid_type",
                "stream"));
        }
        req.stream = streamNode->asBool();
    }

    if (const auto* maxTokNode = root.find("max_tokens"); maxTokNode && !maxTokNode->isNull()) {
        if (!maxTokNode->isInteger() || maxTokNode->asNumber() < static_cast<double>(minMaxTokens)) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'max_tokens' must be an integer >= 1",
                "invalid_request_error",
                "invalid_value",
                "max_tokens"));
        }
        req.maxTokens = static_cast<std::uint64_t>(maxTokNode->asNumber());
    }

    // REQ-012: max_completion_tokens takes precedence over legacy max_tokens when both are supplied.
    if (const auto* maxCompNode = root.find("max_completion_tokens"); maxCompNode && !maxCompNode->isNull()) {
        if (!maxCompNode->isInteger() || maxCompNode->asNumber() < static_cast<double>(minMaxTokens)) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'max_completion_tokens' must be an integer >= 1",
                "invalid_request_error",
                "invalid_value",
                "max_completion_tokens"));
        }
        req.maxTokens = static_cast<std::uint64_t>(maxCompNode->asNumber());
    }

    if (const auto* seedNode = root.find("seed"); seedNode && !seedNode->isNull()) {
        if (!seedNode->isInteger()) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'seed' must be an integer",
                "invalid_request_error",
                "invalid_type",
                "seed"));
        }
        req.seed = static_cast<std::int64_t>(seedNode->asNumber());
    }

    if (const auto* nNode = root.find("n"); nNode && !nNode->isNull()) {
        if (!nNode->isInteger() || static_cast<std::int64_t>(nNode->asNumber()) != 1) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'n' must equal 1",
                "invalid_request_error",
                "invalid_value",
                "n"));
        }
        req.n = 1;
    }

    if (const auto* userNode = root.find("user"); userNode && !userNode->isNull()) {
        if (!userNode->isString()) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'user' must be a string",
                "invalid_request_error",
                "invalid_type",
                "user"));
        }
        req.user = userNode->asString();
    }

    if (const auto* streamOptsNode = root.find("stream_options"); streamOptsNode && !streamOptsNode->isNull()) {
        if (!streamOptsNode->isObject()) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'stream_options' must be an object",
                "invalid_request_error",
                "invalid_type",
                "stream_options"));
        }
        if (const auto* incUsageNode = streamOptsNode->find("include_usage")) {
            if (!incUsageNode->isBool()) {
                return std::unexpected(makeApiError(
                    Http::StatusCode::BadRequest,
                    "Parameter 'stream_options.include_usage' must be a boolean",
                    "invalid_request_error",
                    "invalid_type",
                    "stream_options"));
            }
            req.streamIncludeUsage = incUsageNode->asBool();
        }
    }

    if (const auto* tempNode = root.find("temperature"); tempNode && !tempNode->isNull()) {
        const double temp = tempNode->isNumber() ? tempNode->asNumber() : -1.0;
        if (!tempNode->isNumber() || !std::isfinite(temp) || temp < minTemperature || temp > maxTemperature) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'temperature' must be in [0.0, 2.0]",
                "invalid_request_error",
                "invalid_value",
                "temperature"));
        }
        req.temperature = temp;
    }

    if (const auto* topPNode = root.find("top_p"); topPNode && !topPNode->isNull()) {
        const double topP = topPNode->isNumber() ? topPNode->asNumber() : -1.0;
        if (!topPNode->isNumber() || !std::isfinite(topP) || topP < minTopP || topP > maxTopP) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'top_p' must be in [0.0, 1.0]",
                "invalid_request_error",
                "invalid_value",
                "top_p"));
        }
        req.topP = topP;
    }

    if (const auto* topKNode = root.find("top_k"); topKNode && !topKNode->isNull()) {
        if (!topKNode->isInteger() || topKNode->asNumber() < static_cast<double>(minTopK)) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'top_k' must be an integer >= 1",
                "invalid_request_error",
                "invalid_value",
                "top_k"));
        }
        req.topK = static_cast<std::uint64_t>(topKNode->asNumber());
    }

    if (const auto* penaltyNode = root.find("presence_penalty"); penaltyNode && !penaltyNode->isNull()) {
        const double penalty = penaltyNode->isNumber() ? penaltyNode->asNumber() : 0.0;
        if (!penaltyNode->isNumber() || !std::isfinite(penalty)
            || penalty < minPresencePenalty || penalty > maxPresencePenalty) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'presence_penalty' must be in [-2.0, 2.0]",
                "invalid_request_error",
                "invalid_value",
                "presence_penalty"));
        }
        req.presencePenalty = penalty;
    }

    if (const auto* thinkNode = root.find("enable_thinking"); thinkNode && !thinkNode->isNull()) {
        if (!thinkNode->isBool()) {
            return std::unexpected(makeApiError(
                Http::StatusCode::BadRequest,
                "Parameter 'enable_thinking' must be a boolean",
                "invalid_request_error",
                "invalid_type",
                "enable_thinking"));
        }
        req.enableThinking = thinkNode->asBool();
    }

    if (const auto* stopNode = root.find("stop"); stopNode && !stopNode->isNull()) {
        if (stopNode->isString()) {
            req.stop.push_back(stopNode->asString());
        } else if (stopNode->isArray()) {
            const auto& arr = stopNode->asArray();
            if (arr.empty() || arr.size() > maxStopSequences) {
                return std::unexpected(makeApiError(
                    Http::StatusCode::BadRequest,
                    "Parameter 'stop' array must contain between 1 and 4 strings",
                    "invalid_request_error",
                    "invalid_value",
                    "stop"));
            }
            for (const auto& entry : arr) {
                if (!entry.isString()) {
                    return std::unexpected(makeApiError(
                        Http::StatusCode::BadRequest,
                        "Parameter 'stop' entries must be strings",
                        "invalid_request_error",
                        "invalid_type",
                        "stop"));
                }
                req.stop.push_back(entry.asString());
            }
        }
    }

    return req;
}

} // namespace Herald
