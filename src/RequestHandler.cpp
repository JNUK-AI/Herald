// REQ-001-01, REQ-004-02, REQ-007-01, REQ-010.
#include "herald/RequestHandler.hpp"

#include "herald/Schemas.hpp"
#include "http/Parser.hpp"
#include "json/Constraint.hpp"
#include "json/Parser.hpp"
#include "json/Schema.hpp"
#include "json/Serializer.hpp"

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
        if (lhs.size() != rhs.size()) {
            return false;
        }
        unsigned char diff = 0;
        for (std::size_t i = 0; i < lhs.size(); ++i) {
            diff |= static_cast<unsigned char>(lhs[i] ^ rhs[i]);
        }
        return diff == 0;
    }

    /// @brief Constructs a `400 Bad Request` parameter validation `APIError` (`REQ-004-02`).
    /// @param[in] message Human-readable diagnostic message.
    /// @param[in] code Machine-readable error code.
    /// @param[in] param Offending parameter name.
    /// @return Typed `APIError` carrying `Http::StatusCode::BadRequest`.
    /// @throws std::bad_alloc if string construction fails.
    [[nodiscard]] APIError makeParamError(std::string message, std::string code, std::string param)
    {
        return makeApiError(Http::StatusCode::BadRequest, std::move(message), "invalid_request_error", std::move(code), std::move(param));
    }

    /// @brief Constructs a `405 Method Not Allowed` `APIError` for a known route (`RFC 9110 §15.5.6`).
    /// @param[in] message Method mismatch description.
    /// @return Typed `APIError` carrying `Http::StatusCode::MethodNotAllowed`.
    /// @throws std::bad_alloc if string construction fails.
    [[nodiscard]] APIError makeMethodNotAllowed(std::string message)
    {
        return makeApiError(Http::StatusCode::MethodNotAllowed, std::move(message), "invalid_request_error", "method_not_allowed");
    }

    /// @brief Maps a stripped HTTP path and method to its `EndpointRoute` (`REQ-001-01`, `REQ-012-01`).
    /// @param[in] path Request target with query string stripped.
    /// @param[in] method Parsed HTTP method.
    /// @param[in] corsEnabled Enables unauthenticated `OPTIONS` preflights on known paths.
    /// @return Matched route, or `404`/`405` `APIError`.
    /// @throws std::bad_alloc if constructing error strings fails.
    [[nodiscard]] std::expected<EndpointRoute, APIError> matchEndpointRoute(
        std::string_view path,
        Http::Method method,
        bool corsEnabled)
    {
        const bool isKnown = (path == chatCompletionsPath || path == modelsPath || path == healthPath || path == metricsPath);
        if (!isKnown) {
            // RFC 9110 §15.5.5: unknown request target path returns 404 Not Found.
            return std::unexpected(makeApiError(
                Http::StatusCode::NotFound,
                "Unknown endpoint path '" + std::string(path) + "'",
                "invalid_request_error",
                "not_found"));
        }
        if (corsEnabled && method == Http::Method::Options) {
            // RFC 9110 §9.3.7 / REQ-017-01: route CORS preflight unauthenticated on known paths.
            return EndpointRoute::OptionsPreflight;
        }
        if (path == chatCompletionsPath) {
            if (method != Http::Method::Post) {
                return std::unexpected(makeMethodNotAllowed("Only HTTP POST is allowed on /v1/chat/completions"));
            }
            return EndpointRoute::ChatCompletions;
        }
        if (method != Http::Method::Get) {
            return std::unexpected(makeMethodNotAllowed("Only HTTP GET is allowed on " + std::string(path)));
        }
        if (path == modelsPath) {
            return EndpointRoute::Models;
        }
        return path == healthPath ? EndpointRoute::Health : EndpointRoute::Metrics;
    }

    /// @brief Parses one tool call inside an assistant history message (`REQ-013-02`).
    /// @param[in] tcVal JSON element from `messages[].tool_calls`.
    /// @return Validated `ToolCall`, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<ToolCall, APIError> parseMessageToolCall(const Json::Value& tcVal)
    {
        const Json::Value* const idNode = tcVal.find("id");
        const Json::Value* const fnNode = tcVal.find("function");
        const Json::Value* const fnName = fnNode ? fnNode->find("name") : nullptr;
        const Json::Value* const fnArgs = fnNode ? fnNode->find("arguments") : nullptr;
        if (!idNode || !idNode->isString() || !fnName || !fnName->isString() || !fnArgs || !fnArgs->isString()) {
            return std::unexpected(makeParamError(
                "Each tool_call must contain id, type='function', and function.{name,arguments}",
                "invalid_value",
                "messages"));
        }
        return ToolCall {
            .id = idNode->asString(),
            .type = "function",
            .function = ToolCallFunction { .name = fnName->asString(), .arguments = fnArgs->asString() }
        };
    }

    /// @brief Validates and populates `content` on a parsed `ChatMessage` (`REQ-013-02`).
    /// @param[in] item Message JSON object.
    /// @param[in,out] msg Partially populated message whose `role` and `toolCalls` are set.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying message content fails.
    [[nodiscard]] std::expected<void, APIError> parseMessageContent(const Json::Value& item, ChatMessage& msg)
    {
        const Json::Value* const contentNode = item.find("content");
        if (!contentNode || contentNode->isNull()) {
            // OpenAI permits null/omitted content only on assistant messages carrying tool_calls (REQ-013-02).
            if (msg.role == MessageRole::Assistant && !msg.toolCalls.empty()) {
                msg.contentIsNull = true;
                return { };
            }
            return std::unexpected(makeParamError(
                "Each message must contain string 'content' unless it is an assistant message with 'tool_calls'",
                "invalid_value",
                "messages"));
        }
        if (!contentNode->isString()) {
            return std::unexpected(makeParamError("Message 'content' must be a string or null", "invalid_type", "messages"));
        }
        msg.content = contentNode->asString();
        return { };
    }

    /// @brief Parses `model` and `messages` from a request object (`REQ-004-02`, `REQ-013-02`).
    /// @param[in] root Schema-validated request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or growing `messages` fails.
    [[nodiscard]] std::expected<void, APIError> parseModelAndMessages(const Json::Value& root, ChatCompletionRequest& req)
    {
        const Json::Value* const modelNode = root.find("model");
        if (!modelNode || !modelNode->isString() || modelNode->asString().empty()) {
            return std::unexpected(makeParamError("Parameter 'model' must be a non-empty string", "invalid_value", "model"));
        }
        req.model = modelNode->asString();

        const Json::Value* const messagesNode = root.find("messages");
        if (!messagesNode || !messagesNode->isArray() || messagesNode->asArray().empty()) {
            return std::unexpected(makeParamError("Parameter 'messages' must be a non-empty array", "invalid_value", "messages"));
        }
        for (const Json::Value& item : messagesNode->asArray()) {
            const Json::Value* const roleNode = item.find("role");
            const std::optional<MessageRole> role = roleNode && roleNode->isString() ? parseRole(roleNode->asString()) : std::nullopt;
            if (!role) {
                return std::unexpected(makeParamError("Each message must contain a valid 'role'", "invalid_value", "messages"));
            }
            ChatMessage msg;
            msg.role = *role;
            if (const Json::Value* const nameNode = item.find("name"); nameNode && !nameNode->isNull()) {
                msg.name = nameNode->asString();
            }
            if (const Json::Value* const tcIdNode = item.find("tool_call_id"); tcIdNode && !tcIdNode->isNull()) {
                msg.toolCallId = tcIdNode->asString();
            }
            if (const Json::Value* const tcsNode = item.find("tool_calls"); tcsNode && !tcsNode->isNull()) {
                for (const Json::Value& tcVal : tcsNode->asArray()) {
                    const std::expected<ToolCall, APIError> tc = parseMessageToolCall(tcVal);
                    if (!tc) {
                        return std::unexpected(tc.error());
                    }
                    msg.toolCalls.push_back(*tc);
                }
            }
            const std::expected<void, APIError> contentOk = parseMessageContent(item, msg);
            if (!contentOk) {
                return contentOk;
            }
            req.messages.push_back(std::move(msg));
        }
        return { };
    }

    /// @brief Parses an optional finite floating-point parameter within `[low, high]` (`REQ-004-02`).
    /// @param[in] root Request JSON object.
    /// @param[in] key Field name to inspect.
    /// @param[in] low Inclusive minimum value.
    /// @param[in] high Inclusive maximum value.
    /// @param[out] dst Optional destination updated when `key` is present and non-null.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if formatting error messages fails.
    [[nodiscard]] std::expected<void, APIError> parseBoundedDouble(
        const Json::Value& root,
        std::string_view key,
        double low,
        double high,
        std::optional<double>& dst)
    {
        const Json::Value* const node = root.find(key);
        if (!node || node->isNull()) {
            return { };
        }
        const double value = node->isNumber() ? node->asNumber() : low - 1.0;
        if (!node->isNumber() || !std::isfinite(value) || value < low || value > high) {
            return std::unexpected(makeParamError("Parameter '" + std::string(key) + "' is out of range", "invalid_value", std::string(key)));
        }
        dst = value;
        return { };
    }

    /// @brief Parses an optional positive integer parameter (`REQ-004-02`).
    /// @param[in] root Request JSON object.
    /// @param[in] key Field name to inspect.
    /// @param[in] minValue Minimum accepted integer value.
    /// @param[out] dst Optional destination updated when `key` is present and non-null.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if formatting error messages fails.
    [[nodiscard]] std::expected<void, APIError> parsePositiveUint(
        const Json::Value& root,
        std::string_view key,
        std::uint64_t minValue,
        std::optional<std::uint64_t>& dst)
    {
        const Json::Value* const node = root.find(key);
        if (!node || node->isNull()) {
            return { };
        }
        if (!node->isInteger() || node->asNumber() < static_cast<double>(minValue)) {
            return std::unexpected(makeParamError(
                "Parameter '" + std::string(key) + "' must be an integer >= " + std::to_string(minValue),
                "invalid_value",
                std::string(key)));
        }
        dst = static_cast<std::uint64_t>(node->asNumber());
        return { };
    }

    /// @brief Parses `stream`, `stream_options`, `seed`, `n`, `user`, and token limits (`REQ-012-01`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<void, APIError> parseTransportOptions(const Json::Value& root, ChatCompletionRequest& req)
    {
        if (const Json::Value* const streamNode = root.find("stream")) {
            if (!streamNode->isBool()) {
                return std::unexpected(makeParamError("Parameter 'stream' must be a boolean", "invalid_type", "stream"));
            }
            req.stream = streamNode->asBool();
        }
        if (const std::expected<void, APIError> ok = parsePositiveUint(root, "max_tokens", minMaxTokens, req.maxTokens); !ok) {
            return ok;
        }
        // REQ-012-01: max_completion_tokens takes precedence over legacy max_tokens when both are supplied.
        if (const std::expected<void, APIError> ok = parsePositiveUint(root, "max_completion_tokens", minMaxTokens, req.maxTokens); !ok) {
            return ok;
        }
        if (const Json::Value* const seedNode = root.find("seed"); seedNode && !seedNode->isNull()) {
            if (!seedNode->isInteger()) {
                return std::unexpected(makeParamError("Parameter 'seed' must be an integer", "invalid_type", "seed"));
            }
            req.seed = static_cast<std::int64_t>(seedNode->asNumber());
        }
        if (const Json::Value* const nNode = root.find("n"); nNode && !nNode->isNull()) {
            if (!nNode->isInteger() || static_cast<std::int64_t>(nNode->asNumber()) != 1) {
                return std::unexpected(makeParamError("Parameter 'n' must equal 1", "invalid_value", "n"));
            }
            req.n = 1;
        }
        if (const Json::Value* const userNode = root.find("user"); userNode && !userNode->isNull()) {
            if (!userNode->isString()) {
                return std::unexpected(makeParamError("Parameter 'user' must be a string", "invalid_type", "user"));
            }
            req.user = userNode->asString();
        }
        if (const Json::Value* const opts = root.find("stream_options"); opts && !opts->isNull()) {
            if (!opts->isObject()) {
                return std::unexpected(makeParamError("Parameter 'stream_options' must be an object", "invalid_type", "stream_options"));
            }
            if (const Json::Value* const inc = opts->find("include_usage")) {
                if (!inc->isBool()) {
                    return std::unexpected(makeParamError("Parameter 'stream_options.include_usage' must be a boolean", "invalid_type", "stream_options"));
                }
                req.streamIncludeUsage = inc->asBool();
            }
        }
        return { };
    }

    /// @brief Parses sampling bounds, `reasoning_effort`, and `enable_thinking` (`REQ-004-02`, `REQ-016-01`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<void, APIError> parseSamplingAndThinking(const Json::Value& root, ChatCompletionRequest& req)
    {
        if (const std::expected<void, APIError> ok = parseBoundedDouble(root, "temperature", minTemperature, maxTemperature, req.temperature); !ok) {
            return ok;
        }
        if (const std::expected<void, APIError> ok = parseBoundedDouble(root, "top_p", minTopP, maxTopP, req.topP); !ok) {
            return ok;
        }
        if (const std::expected<void, APIError> ok = parsePositiveUint(root, "top_k", minTopK, req.topK); !ok) {
            return ok;
        }
        if (const std::expected<void, APIError> ok = parseBoundedDouble(root, "presence_penalty", minPresencePenalty, maxPresencePenalty, req.presencePenalty); !ok) {
            return ok;
        }
        if (const std::expected<void, APIError> ok = parseBoundedDouble(root, "min_p", minMinP, maxMinP, req.minP); !ok) {
            return ok;
        }
        if (const std::expected<void, APIError> ok = parseBoundedDouble(root, "repetition_penalty", minRepetitionPenalty, maxRepetitionPenalty, req.repetitionPenalty); !ok) {
            return ok;
        }
        if (const Json::Value* const eff = root.find("reasoning_effort"); eff && !eff->isNull()) {
            if (!eff->isString()) {
                return std::unexpected(makeParamError("Parameter 'reasoning_effort' must be a string", "invalid_type", "reasoning_effort"));
            }
            const std::string_view val = eff->asString();
            const bool validEffort = (val == "off" || val == "none" || val == "minimal" || val == "low" || val == "medium" || val == "high" || val == "xhigh");
            if (!validEffort) {
                return std::unexpected(makeParamError("Invalid 'reasoning_effort' value", "invalid_value", "reasoning_effort"));
            }
            req.reasoningEffort = std::string(val);
        }
        if (const Json::Value* const think = root.find("enable_thinking"); think && !think->isNull()) {
            if (!think->isBool()) {
                return std::unexpected(makeParamError("Parameter 'enable_thinking' must be a boolean", "invalid_type", "enable_thinking"));
            }
            req.enableThinking = think->asBool();
        } else if (req.reasoningEffort) {
            req.enableThinking = (*req.reasoningEffort != "none" && *req.reasoningEffort != "off");
        }
        return { };
    }

    /// @brief Extracts parameter property types from a tool's JSON Schema object (`REQ-013-02`).
    /// @param[in] paramsNode Tool `function.parameters` JSON object.
    /// @param[in,out] def Destination `ToolDefinition`.
    /// @throws std::bad_alloc if inserting into `parameterTypes` fails.
    void extractToolParameterTypes(const Json::Value& paramsNode, ToolDefinition& def)
    {
        const std::expected<std::string, Json::SerializeErrorCode> serParams = Json::serialize(paramsNode);
        if (serParams) {
            def.function.parametersJson = *serParams;
        }
        const Json::Value* const propsNode = paramsNode.find("properties");
        if (!propsNode || !propsNode->isObject()) {
            return;
        }
        for (const std::pair<std::string, Json::Value>& entry : propsNode->asObject()) {
            if (!entry.second.isObject()) {
                continue;
            }
            if (const Json::Value* const tNode = entry.second.find("type"); tNode && tNode->isString()) {
                def.function.parameterTypes.emplace(entry.first, tNode->asString());
            }
        }
    }

    /// @brief Parses OpenAI `tools` declarations (`REQ-013-02`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or serialising tool schemas fails.
    [[nodiscard]] std::expected<void, APIError> parseTools(const Json::Value& root, ChatCompletionRequest& req)
    {
        const Json::Value* const toolsNode = root.find("tools");
        if (!toolsNode || toolsNode->isNull()) {
            return { };
        }
        for (const Json::Value& toolVal : toolsNode->asArray()) {
            const Json::Value* const fnNode = toolVal.find("function");
            const Json::Value* const nameNode = fnNode ? fnNode->find("name") : nullptr;
            if (!fnNode || !nameNode || !nameNode->isString() || nameNode->asString().empty()) {
                return std::unexpected(makeParamError("Each tool must define function.name", "invalid_value", "tools"));
            }
            ToolDefinition def;
            def.type = "function";
            def.function.name = nameNode->asString();
            if (const Json::Value* const desc = fnNode->find("description"); desc && desc->isString()) {
                def.function.description = desc->asString();
            }
            if (const Json::Value* const params = fnNode->find("parameters"); params && params->isObject()) {
                extractToolParameterTypes(*params, def);
            }
            std::expected<std::string, Json::SerializeErrorCode> raw = Json::serialize(toolVal);
            if (raw) {
                def.rawJson = std::move(*raw);
            }
            req.tools.push_back(std::move(def));
        }
        return { };
    }

    /// @brief Parses `tool_choice` policy against declared `req.tools` (`REQ-013-02`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request containing parsed `tools`.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if constructing error strings fails.
    [[nodiscard]] std::expected<void, APIError> parseToolChoice(const Json::Value& root, ChatCompletionRequest& req)
    {
        const Json::Value* const tcNode = root.find("tool_choice");
        if (!tcNode || tcNode->isNull()) {
            return { };
        }
        if (tcNode->isString()) {
            const std::string_view mode = tcNode->asString();
            if (mode == "auto") {
                req.toolChoiceMode = ToolChoiceMode::Auto;
                return { };
            }
            if (mode == "none") {
                req.toolChoiceMode = ToolChoiceMode::None;
                return { };
            }
            if (mode == "required" && !req.tools.empty()) {
                req.toolChoiceMode = ToolChoiceMode::Required;
                return { };
            }
            return std::unexpected(makeParamError("Invalid 'tool_choice' value", "invalid_value", "tool_choice"));
        }
        if (!tcNode->isObject()) {
            return { };
        }
        const Json::Value* const fnNode = tcNode->find("function");
        const Json::Value* const nameNode = fnNode ? fnNode->find("name") : nullptr;
        if (!nameNode || !nameNode->isString()) {
            return std::unexpected(makeParamError("Parameter 'tool_choice.function.name' must be a non-empty string", "invalid_value", "tool_choice"));
        }
        const std::string& wanted = nameNode->asString();
        for (const ToolDefinition& tool : req.tools) {
            if (tool.function.name == wanted) {
                req.toolChoiceMode = ToolChoiceMode::Function;
                req.forcedToolName = wanted;
                return { };
            }
        }
        return std::unexpected(makeParamError("Parameter 'tool_choice' references undeclared tool '" + wanted + "'", "invalid_value", "tool_choice"));
    }

    /// @brief Parses `response_format` and compiles supplied JSON Schema constraints (`REQ-015-01`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or compiling schemas fails.
    [[nodiscard]] std::expected<void, APIError> parseResponseFormat(const Json::Value& root, ChatCompletionRequest& req)
    {
        const Json::Value* const rfNode = root.find("response_format");
        if (!rfNode || rfNode->isNull()) {
            return { };
        }
        const Json::Value* const typeNode = rfNode->find("type");
        if (!rfNode->isObject() || !typeNode || !typeNode->isString()) {
            return std::unexpected(makeParamError("Parameter 'response_format' must be an object with string field 'type'", "invalid_value", "response_format"));
        }
        const std::string_view rfType = typeNode->asString();
        if (rfType == "text") {
            req.responseFormat.type = ResponseFormatType::Text;
            return { };
        }
        if (rfType == "json_object") {
            req.responseFormat.type = ResponseFormatType::JsonObject;
            return { };
        }
        if (rfType != "json_schema") {
            return std::unexpected(makeParamError("Parameter 'response_format.type' must be 'text', 'json_object', or 'json_schema'", "invalid_value", "response_format"));
        }
        const Json::Value* const jsNode = rfNode->find("json_schema");
        const Json::Value* const nameNode = jsNode ? jsNode->find("name") : nullptr;
        if (!jsNode || !jsNode->isObject() || !nameNode || !nameNode->isString() || nameNode->asString().empty()) {
            return std::unexpected(makeParamError("Parameter 'response_format.json_schema.name' must be a non-empty string", "invalid_value", "response_format"));
        }
        req.responseFormat.type = ResponseFormatType::JsonSchema;
        req.responseFormat.schemaName = nameNode->asString();
        if (const Json::Value* const desc = jsNode->find("description"); desc && desc->isString()) {
            req.responseFormat.schemaDescription = desc->asString();
        }
        if (const Json::Value* const strict = jsNode->find("strict"); strict && strict->isBool()) {
            req.responseFormat.strict = strict->asBool();
        }
        const Json::Value* const schemaNode = jsNode->find("schema");
        if (!schemaNode || schemaNode->isNull()) {
            return { };
        }
        if (!schemaNode->isObject()) {
            return std::unexpected(makeParamError("Parameter 'response_format.json_schema.schema' must be an object", "invalid_schema", "response_format"));
        }
        const std::expected<Json::JsonConstraint, Json::ConstraintError> compiled = Json::JsonConstraint::fromSchema(*schemaNode);
        if (!compiled) {
            return std::unexpected(makeParamError("Invalid response_format schema: " + compiled.error().detail, "invalid_schema", "response_format"));
        }
        std::expected<std::string, Json::SerializeErrorCode> ser = Json::serialize(*schemaNode);
        if (ser) {
            req.responseFormat.schemaJson = std::move(*ser);
        }
        return { };
    }

    /// @brief Parses optional `stop` string or string array (`REQ-004-02`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying stop strings fails.
    [[nodiscard]] std::expected<void, APIError> parseStopSequences(const Json::Value& root, ChatCompletionRequest& req)
    {
        const Json::Value* const stopNode = root.find("stop");
        if (!stopNode || stopNode->isNull()) {
            return { };
        }
        if (stopNode->isString()) {
            req.stop.push_back(stopNode->asString());
            return { };
        }
        if (!stopNode->isArray()) {
            return { };
        }
        const Json::Value::Array& arr = stopNode->asArray();
        if (arr.empty() || arr.size() > maxStopSequences) {
            return std::unexpected(makeParamError("Parameter 'stop' array must contain between 1 and 4 strings", "invalid_value", "stop"));
        }
        for (const Json::Value& entry : arr) {
            if (!entry.isString()) {
                return std::unexpected(makeParamError("Parameter 'stop' entries must be strings", "invalid_type", "stop"));
            }
            req.stop.push_back(entry.asString());
        }
        return { };
    }

} // namespace

std::expected<RoutedHttpRequest, APIError> RequestHandler::parseAndRouteHttp(
    std::string_view rawHttp,
    bool corsEnabled) const
{
    std::expected<Http::Request, Http::ParseErrorCode> parsed = Http::parseRequest(rawHttp);
    if (!parsed) {
        // RFC 9110 §15.5.1: malformed/incomplete/oversized HTTP maps to 400 Bad Request.
        return std::unexpected(makeApiError(
            Http::StatusCode::BadRequest,
            std::string(Http::describeParseError(parsed.error())),
            "invalid_request_error",
            "malformed_http"));
    }
    std::string_view path = parsed->target;
    if (const std::size_t qpos = path.find('?'); qpos != std::string_view::npos) {
        path = path.substr(0, qpos);
    }
    const std::expected<EndpointRoute, APIError> route = matchEndpointRoute(path, parsed->method, corsEnabled);
    if (!route) {
        return std::unexpected(route.error());
    }
    return RoutedHttpRequest { .route = *route, .request = std::move(*parsed) };
}

std::expected<Http::Request, APIError> RequestHandler::parseHttp(std::string_view rawHttp) const
{
    const std::expected<RoutedHttpRequest, APIError> routed = parseAndRouteHttp(rawHttp, false);
    if (!routed) {
        return std::unexpected(routed.error());
    }
    if (routed->route != EndpointRoute::ChatCompletions) {
        return std::unexpected(makeApiError(
            Http::StatusCode::NotFound,
            "Unknown endpoint path '" + routed->request.target + "'",
            "invalid_request_error",
            "not_found"));
    }
    return routed->request;
}

std::expected<void, APIError> RequestHandler::validateAuth(
    const Http::Request& request,
    std::optional<std::string_view> expectedToken) const
{
    if (!expectedToken) {
        return { };
    }
    const std::expected<std::string_view, Http::BearerErrorCode> token = Http::extractBearerToken(request);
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
    std::expected<Json::Value, Json::ParseError> parsed = Json::parse(body);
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
    const std::expected<void, Json::ValidationError> res = Json::validate(root, chatCompletionRequestSchema());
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
    if (const std::expected<void, APIError> ok = parseModelAndMessages(root, req); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, APIError> ok = parseTransportOptions(root, req); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, APIError> ok = parseSamplingAndThinking(root, req); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, APIError> ok = parseTools(root, req); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, APIError> ok = parseToolChoice(root, req); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, APIError> ok = parseResponseFormat(root, req); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, APIError> ok = parseStopSequences(root, req); !ok) {
        return std::unexpected(ok.error());
    }
    return req;
}

} // namespace Herald
