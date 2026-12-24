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
#include <string>

namespace herald::protocol {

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
    [[nodiscard]] herald::types::APIError makeParamError(std::string message, std::string code, std::string param)
    {
        return herald::types::makeApiError(http::StatusCode::BadRequest, std::move(message), "invalid_request_error", std::move(code), std::move(param));
    }

    /// @brief Constructs a `405 Method Not Allowed` `APIError` for a known route (`RFC 9110 §15.5.6`).
    /// @param[in] message Method mismatch description.
    /// @return Typed `APIError` carrying `http::StatusCode::MethodNotAllowed`.
    /// @throws std::bad_alloc if string construction fails.
    [[nodiscard]] herald::types::APIError makeMethodNotAllowed(std::string message)
    {
        return herald::types::makeApiError(http::StatusCode::MethodNotAllowed, std::move(message), "invalid_request_error", "method_not_allowed");
    }

    /// @brief Maps a stripped HTTP path and method to its `EndpointRoute` (`REQ-001-01`, `REQ-012-01`).
    /// @param[in] path Request target with query string stripped.
    /// @param[in] method Parsed HTTP method.
    /// @param[in] corsEnabled Enables unauthenticated `OPTIONS` preflights on known paths.
    /// @return Matched route, or `404`/`405` `APIError`.
    /// @throws std::bad_alloc if constructing error strings fails.
    [[nodiscard]] std::expected<herald::types::EndpointRoute, herald::types::APIError> matchEndpointRoute(
        std::string_view path,
        http::Method method,
        bool corsEnabled)
    {
        const bool isKnown = ((path == herald::types::chatCompletionsPath) || (path == herald::types::modelsPath) || (path == herald::types::healthPath) || (path == herald::types::metricsPath));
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
        if (path == herald::types::chatCompletionsPath) {
            if (method != http::Method::Post) {
                return std::unexpected(makeMethodNotAllowed("Only HTTP POST is allowed on /v1/chat/completions"));
            }
            return herald::types::EndpointRoute::ChatCompletions;
        }
        if (method != http::Method::Get) {
            return std::unexpected(makeMethodNotAllowed("Only HTTP GET is allowed on " + std::string(path)));
        }
        if (path == herald::types::modelsPath) {
            return herald::types::EndpointRoute::Models;
        }
        return path == herald::types::healthPath ? herald::types::EndpointRoute::Health : herald::types::EndpointRoute::Metrics;
    }

    /// @brief Parses one tool call inside an assistant history message (`REQ-013-02`).
    /// @param[in] tcVal JSON element from `messages[].tool_calls`.
    /// @return Validated `ToolCall`, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<herald::types::ToolCall, herald::types::APIError> parseMessageToolCall(const json::Value& tcVal)
    {
        const json::Value* const idNode = tcVal.find("id");
        const json::Value* const fnNode = tcVal.find("function");
        const json::Value* const fnName = (fnNode != nullptr) ? fnNode->find("name") : nullptr;
        const json::Value* const fnArgs = (fnNode != nullptr) ? fnNode->find("arguments") : nullptr;
        if (!(idNode != nullptr) || !idNode->isString() || !(fnName != nullptr) || !fnName->isString() || !(fnArgs != nullptr) || !fnArgs->isString()) {
            return std::unexpected(makeParamError(
                "Each tool_call must contain id, type='function', and function.{name,arguments}",
                "invalid_value",
                "messages"));
        }
        return herald::types::ToolCall {
            .id       = idNode->asString(),
            .type     = "function",
            .function = herald::types::ToolCallFunction { .name = fnName->asString(), .arguments = fnArgs->asString() }
        };
    }

    /// @brief Validates and populates `content` on a parsed `ChatMessage` (`REQ-013-02`).
    /// @param[in] item Message JSON object.
    /// @param[in,out] msg Partially populated message whose `role` and `toolCalls` are set.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying message content fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseMessageContent(const json::Value& item, herald::types::ChatMessage& msg)
    {
        const json::Value* const contentNode = item.find("content");
        if (!(contentNode != nullptr) || contentNode->isNull()) {
            // OpenAI permits null/omitted content only on assistant messages carrying tool_calls (REQ-013-02).
            if ((msg.role == herald::types::MessageRole::Assistant) && !msg.toolCalls.empty()) {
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

    /// @brief Parses one validated message object into `ChatMessage` (`REQ-004-02`, `REQ-013-02`).
    /// @brief Parses optional `tool_calls` array from a message object (`REQ-013-02`).
    /// @param[in] item Message JSON object.
    /// @param[out] outCalls Destination vector receiving parsed tool calls.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if growing `outCalls` fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseMessageToolCalls(
        const json::Value& item,
        std::vector<herald::types::ToolCall>& outCalls)
    {
        const json::Value* const tcsNode = item.find("tool_calls");
        if ((tcsNode == nullptr) || tcsNode->isNull()) {
            return { };
        }
        for (const json::Value& tcVal : tcsNode->asArray()) {
            const std::expected<herald::types::ToolCall, herald::types::APIError> tc = parseMessageToolCall(tcVal);
            if (!tc) {
                return std::unexpected(tc.error());
            }
            outCalls.push_back(*tc);
        }
        return { };
    }

    /// @param[in] item Message JSON object.
    /// @return Parsed `ChatMessage` or `400` `APIError`.
    /// @throws std::bad_alloc if string or vector allocation fails.
    [[nodiscard]] std::expected<herald::types::ChatMessage, herald::types::APIError> parseOneMessage(const json::Value& item)
    {
        const json::Value* const roleNode                    = item.find("role");
        const std::optional<herald::types::MessageRole> role = ((roleNode != nullptr) && roleNode->isString()) ? herald::types::parseRole(roleNode->asString()) : std::nullopt;
        if (!role) {
            return std::unexpected(makeParamError("Each message must contain a valid 'role'", "invalid_value", "messages"));
        }
        herald::types::ChatMessage msg;
        msg.role                          = *role;
        const json::Value* const nameNode = item.find("name");
        if ((nameNode != nullptr) && !nameNode->isNull()) {
            msg.name = nameNode->asString();
        }
        const json::Value* const tcIdNode = item.find("tool_call_id");
        if ((tcIdNode != nullptr) && !tcIdNode->isNull()) {
            msg.toolCallId = tcIdNode->asString();
        }
        const std::expected<void, herald::types::APIError> tcsOk = parseMessageToolCalls(item, msg.toolCalls);
        if (!tcsOk) {
            return std::unexpected(tcsOk.error());
        }
        const std::expected<void, herald::types::APIError> contentOk = parseMessageContent(item, msg);
        if (!contentOk) {
            return std::unexpected(contentOk.error());
        }
        return msg;
    }

    /// @brief Parses `model` and `messages` from a request object (`REQ-004-02`, `REQ-013-02`).
    /// @param[in] root Schema-validated request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or growing `messages` fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseModelAndMessages(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const modelNode = root.find("model");
        if (!(modelNode != nullptr) || !modelNode->isString() || modelNode->asString().empty()) {
            return std::unexpected(makeParamError("Parameter 'model' must be a non-empty string", "invalid_value", "model"));
        }
        req.model                             = modelNode->asString();
        const json::Value* const messagesNode = root.find("messages");
        if (!(messagesNode != nullptr) || !messagesNode->isArray() || messagesNode->asArray().empty()) {
            return std::unexpected(makeParamError("Parameter 'messages' must be a non-empty array", "invalid_value", "messages"));
        }
        for (const json::Value& item : messagesNode->asArray()) {
            std::expected<herald::types::ChatMessage, herald::types::APIError> msg = parseOneMessage(item);
            if (!msg) {
                return std::unexpected(msg.error());
            }
            req.messages.push_back(std::move(*msg));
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
    [[nodiscard]] std::expected<void, herald::types::APIError> parseBoundedDouble(
        const json::Value& root,
        std::string_view key,
        double low,
        double high,
        std::optional<double>& dst)
    {
        const json::Value* const node = root.find(key);
        if (!(node != nullptr) || node->isNull()) {
            return { };
        }
        const double value = node->isNumber() ? node->asNumber() : low - 1.0;
        if (!node->isNumber() || !std::isfinite(value) || (value < low) || (value > high)) {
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
    [[nodiscard]] std::expected<void, herald::types::APIError> parsePositiveUint(
        const json::Value& root,
        std::string_view key,
        std::uint64_t minValue,
        std::optional<std::uint64_t>& dst)
    {
        const json::Value* const node = root.find(key);
        if (!(node != nullptr) || node->isNull()) {
            return { };
        }
        if (!node->isInteger() || (node->asNumber() < static_cast<double>(minValue))) {
            return std::unexpected(makeParamError(
                "Parameter '" + std::string(key) + "' must be an integer >= " + std::to_string(minValue),
                "invalid_value",
                std::string(key)));
        }
        dst = static_cast<std::uint64_t>(node->asNumber());
        return { };
    }

    /// @brief Parses optional `stream_options` object (`REQ-012-01`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if constructing error strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseStreamOptions(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const opts = root.find("stream_options");
        if (!(opts != nullptr) || opts->isNull()) {
            return { };
        }
        if (!opts->isObject()) {
            return std::unexpected(makeParamError("Parameter 'stream_options' must be an object", "invalid_type", "stream_options"));
        }
        const json::Value* const inc = opts->find("include_usage");
        if (inc != nullptr) {
            if (!inc->isBool()) {
                return std::unexpected(makeParamError("Parameter 'stream_options.include_usage' must be a boolean", "invalid_type", "stream_options"));
            }
            req.streamIncludeUsage = inc->asBool();
        }
        return { };
    }

    /// @brief Parses `stream`, `stream_options`, `seed`, `n`, `user`, and token limits (`REQ-012-01`).
    /// @param[in] root Request JSON object.
    /// @brief Parses optional `seed`, `n`, and `user` request fields (`REQ-004-02`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseSeedAndUserOptions(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const seedNode = root.find("seed");
        if ((seedNode != nullptr) && !seedNode->isNull()) {
            if (!seedNode->isInteger()) {
                return std::unexpected(makeParamError("Parameter 'seed' must be an integer", "invalid_type", "seed"));
            }
            req.seed = static_cast<std::int64_t>(seedNode->asNumber());
        }
        const json::Value* const nNode = root.find("n");
        if ((nNode != nullptr) && !nNode->isNull()) {
            if (!nNode->isInteger() || (static_cast<std::int64_t>(nNode->asNumber()) != 1)) {
                return std::unexpected(makeParamError("Parameter 'n' must equal 1", "invalid_value", "n"));
            }
            req.n = 1;
        }
        const json::Value* const userNode = root.find("user");
        if ((userNode != nullptr) && !userNode->isNull()) {
            if (!userNode->isString()) {
                return std::unexpected(makeParamError("Parameter 'user' must be a string", "invalid_type", "user"));
            }
            req.user = userNode->asString();
        }
        return { };
    }

    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseTransportOptions(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const streamNode = root.find("stream");
        if (streamNode != nullptr) {
            if (!streamNode->isBool()) {
                return std::unexpected(makeParamError("Parameter 'stream' must be a boolean", "invalid_type", "stream"));
            }
            req.stream = streamNode->asBool();
        }
        const std::expected<void, herald::types::APIError> ok3 = parsePositiveUint(root, "max_tokens", herald::types::minMaxTokens, req.maxTokens);
        if (!ok3) {
            return ok3;
        }
        // REQ-012-01: max_completion_tokens takes precedence over legacy max_tokens when both are supplied.
        const std::expected<void, herald::types::APIError> ok2 = parsePositiveUint(root, "max_completion_tokens", herald::types::minMaxTokens, req.maxTokens);
        if (!ok2) {
            return ok2;
        }
        const std::expected<void, herald::types::APIError> ok1 = parseSeedAndUserOptions(root, req);
        if (!ok1) {
            return ok1;
        }
        return parseStreamOptions(root, req);
    }

    /// @brief Returns `true` when `val` is a supported `reasoning_effort` level (`REQ-016-01`).
    /// @param[in] val Candidate string value.
    /// @return `true` if valid, `false` otherwise.
    /// @throws None (noexcept).
    [[nodiscard]] bool isValidReasoningEffort(std::string_view val) noexcept
    {
        static constexpr std::array<std::string_view, 7> allowed { "off", "none", "minimal", "low", "medium", "high", "xhigh" };
        return std::find(allowed.begin(), allowed.end(), val) != allowed.end();
    }

    /// @brief Parses `reasoning_effort` and `enable_thinking` flags (`REQ-016-01`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseThinkingOptions(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const eff = root.find("reasoning_effort");
        if ((eff != nullptr) && !eff->isNull()) {
            if (!eff->isString()) {
                return std::unexpected(makeParamError("Parameter 'reasoning_effort' must be a string", "invalid_type", "reasoning_effort"));
            }
            if (!isValidReasoningEffort(eff->asString())) {
                return std::unexpected(makeParamError("Invalid 'reasoning_effort' value", "invalid_value", "reasoning_effort"));
            }
            req.reasoningEffort = std::string(eff->asString());
        }
        const json::Value* const think = root.find("enable_thinking");
        if ((think != nullptr) && !think->isNull()) {
            if (!think->isBool()) {
                return std::unexpected(makeParamError("Parameter 'enable_thinking' must be a boolean", "invalid_type", "enable_thinking"));
            }
            req.enableThinking = think->asBool();
        } else if (req.reasoningEffort.has_value()) {
            req.enableThinking = ((*req.reasoningEffort != "none") && (*req.reasoningEffort != "off"));
        } else {
            // Leave enableThinking at its default when neither flag is supplied.
        }
        return { };
    }

    /// @brief Parses sampling bounds, `reasoning_effort`, and `enable_thinking` (`REQ-004-02`, `REQ-016-01`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseSamplingAndThinking(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const std::expected<void, herald::types::APIError> ok7 = parseBoundedDouble(root, "temperature", herald::types::minTemperature, herald::types::maxTemperature, req.temperature);
        if (!ok7) {
            return ok7;
        }
        const std::expected<void, herald::types::APIError> ok6 = parseBoundedDouble(root, "top_p", herald::types::minTopP, herald::types::maxTopP, req.topP);
        if (!ok6) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = parsePositiveUint(root, "top_k", herald::types::minTopK, req.topK);
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = parseBoundedDouble(root, "presence_penalty", herald::types::minPresencePenalty, herald::types::maxPresencePenalty, req.presencePenalty);
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = parseBoundedDouble(root, "min_p", herald::types::minMinP, herald::types::maxMinP, req.minP);
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = parseBoundedDouble(root, "repetition_penalty", herald::types::minRepetitionPenalty, herald::types::maxRepetitionPenalty, req.repetitionPenalty);
        if (!ok2) {
            return ok2;
        }
        return parseThinkingOptions(root, req);
    }

    /// @brief Extracts parameter property types from a tool's JSON Schema object (`REQ-013-02`).
    /// @param[in] paramsNode Tool `function.parameters` JSON object.
    /// @param[in,out] def Destination `ToolDefinition`.
    /// @throws std::bad_alloc if inserting into `parameterTypes` fails.
    void extractToolParameterTypes(const json::Value& paramsNode, herald::types::ToolDefinition& def)
    {
        const std::expected<std::string, json::SerializeErrorCode> serParams = json::serialize(paramsNode);
        if (serParams) {
            def.function.parametersJson = *serParams;
        }
        const json::Value* const propsNode = paramsNode.find("properties");
        if (!(propsNode != nullptr) || !propsNode->isObject()) {
            return;
        }
        for (const std::pair<std::string, json::Value>& entry : propsNode->asObject()) {
            if (!entry.second.isObject()) {
                continue;
            }
            const json::Value* const tNode = entry.second.find("type");
            if ((tNode != nullptr) && tNode->isString()) {
                def.function.parameterTypes.emplace(entry.first, tNode->asString());
            }
        }
    }

    /// @brief Parses one OpenAI tool declaration object (`REQ-013-02`).
    /// @param[in] toolVal Tool JSON object.
    /// @return Parsed `ToolDefinition` or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or serialising schemas fails.
    [[nodiscard]] std::expected<herald::types::ToolDefinition, herald::types::APIError> parseOneTool(const json::Value& toolVal)
    {
        const json::Value* const fnNode   = toolVal.find("function");
        const json::Value* const nameNode = (fnNode != nullptr) ? fnNode->find("name") : nullptr;
        if (!(fnNode != nullptr) || !(nameNode != nullptr) || !nameNode->isString() || nameNode->asString().empty()) {
            return std::unexpected(makeParamError("Each tool must define function.name", "invalid_value", "tools"));
        }
        herald::types::ToolDefinition def;
        def.type                      = "function";
        def.function.name             = nameNode->asString();
        const json::Value* const desc = fnNode->find("description");
        if ((desc != nullptr) && desc->isString()) {
            def.function.description = desc->asString();
        }
        const json::Value* const params = fnNode->find("parameters");
        if ((params != nullptr) && params->isObject()) {
            extractToolParameterTypes(*params, def);
        }
        std::expected<std::string, json::SerializeErrorCode> raw = json::serialize(toolVal);
        if (raw) {
            def.rawJson = std::move(*raw);
        }
        return def;
    }

    /// @brief Parses OpenAI `tools` declarations (`REQ-013-02`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or serialising tool schemas fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseTools(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const toolsNode = root.find("tools");
        if (!(toolsNode != nullptr) || toolsNode->isNull()) {
            return { };
        }
        for (const json::Value& toolVal : toolsNode->asArray()) {
            std::expected<herald::types::ToolDefinition, herald::types::APIError> def = parseOneTool(toolVal);
            if (!def) {
                return std::unexpected(def.error());
            }
            req.tools.push_back(std::move(*def));
        }
        return { };
    }

    /// @brief Parses string-valued `tool_choice` (`"auto"`, `"none"`, or `"required"`) (`REQ-013-02`).
    /// @param[in] mode Raw choice string.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if constructing error strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseStringToolChoice(std::string_view mode, herald::types::ChatCompletionRequest& req)
    {
        if (mode == "auto") {
            req.toolChoiceMode = herald::types::ToolChoiceMode::Auto;
            return { };
        }
        if (mode == "none") {
            req.toolChoiceMode = herald::types::ToolChoiceMode::None;
            return { };
        }
        if ((mode == "required") && !req.tools.empty()) {
            req.toolChoiceMode = herald::types::ToolChoiceMode::Required;
            return { };
        }
        return std::unexpected(makeParamError("Invalid 'tool_choice' value", "invalid_value", "tool_choice"));
    }

    /// @brief Parses `tool_choice` policy against declared `req.tools` (`REQ-013-02`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request containing parsed `tools`.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if constructing error strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseToolChoice(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const tcNode = root.find("tool_choice");
        if (!(tcNode != nullptr) || tcNode->isNull()) {
            return { };
        }
        if (tcNode->isString()) {
            return parseStringToolChoice(tcNode->asString(), req);
        }
        if (!tcNode->isObject()) {
            return { };
        }
        const json::Value* const fnNode   = tcNode->find("function");
        const json::Value* const nameNode = (fnNode != nullptr) ? fnNode->find("name") : nullptr;
        if (!(nameNode != nullptr) || !nameNode->isString()) {
            return std::unexpected(makeParamError("Parameter 'tool_choice.function.name' must be a non-empty string", "invalid_value", "tool_choice"));
        }
        const std::string& wanted = nameNode->asString();
        for (const herald::types::ToolDefinition& tool : req.tools) {
            if (tool.function.name == wanted) {
                req.toolChoiceMode = herald::types::ToolChoiceMode::Function;
                req.forcedToolName = wanted;
                return { };
            }
        }
        return std::unexpected(makeParamError("Parameter 'tool_choice' references undeclared tool '" + wanted + "'", "invalid_value", "tool_choice"));
    }

    /// @brief Parses `response_format.json_schema` and validates its Draft-07 schema (`REQ-015-01`).
    /// @param[in] rfNode `response_format` JSON object.
    /// @brief Compiles and serialises an optional `response_format.json_schema.schema` (`REQ-015-01`).
    /// @param[in] jsNode Validated `json_schema` object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or compiling schemas fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> compileResponseSchema(const json::Value& jsNode, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const schemaNode = jsNode.find("schema");
        if ((schemaNode == nullptr) || schemaNode->isNull()) {
            return { };
        }
        if (!schemaNode->isObject()) {
            return std::unexpected(makeParamError("Parameter 'response_format.json_schema.schema' must be an object", "invalid_schema", "response_format"));
        }
        const std::expected<json::JsonConstraint, json::ConstraintError> compiled = json::JsonConstraint::fromSchema(*schemaNode);
        if (!compiled) {
            return std::unexpected(makeParamError("Invalid response_format schema: " + compiled.error().detail, "invalid_schema", "response_format"));
        }
        std::expected<std::string, json::SerializeErrorCode> ser = json::serialize(*schemaNode);
        if (ser.has_value()) {
            req.responseFormat.schemaJson = std::move(*ser);
        }
        return { };
    }

    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or compiling schemas fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseJsonSchemaFormat(const json::Value& rfNode, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const jsNode   = rfNode.find("json_schema");
        const json::Value* const nameNode = (jsNode != nullptr) ? jsNode->find("name") : nullptr;
        const bool badName                = (jsNode == nullptr) || !jsNode->isObject() || (nameNode == nullptr) || !nameNode->isString() || nameNode->asString().empty();
        if (badName) {
            return std::unexpected(makeParamError("Parameter 'response_format.json_schema.name' must be a non-empty string", "invalid_value", "response_format"));
        }
        req.responseFormat.type       = herald::types::ResponseFormatType::JsonSchema;
        req.responseFormat.schemaName = nameNode->asString();
        const json::Value* const desc = jsNode->find("description");
        if ((desc != nullptr) && desc->isString()) {
            req.responseFormat.schemaDescription = desc->asString();
        }
        const json::Value* const strict = jsNode->find("strict");
        if ((strict != nullptr) && strict->isBool()) {
            req.responseFormat.strict = strict->asBool();
        }
        return compileResponseSchema(*jsNode, req);
    }

    /// @brief Parses `response_format` and compiles supplied JSON Schema constraints (`REQ-015-01`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying strings or compiling schemas fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseResponseFormat(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const rfNode = root.find("response_format");
        if (!(rfNode != nullptr) || rfNode->isNull()) {
            return { };
        }
        const json::Value* const typeNode = rfNode->find("type");
        if (!rfNode->isObject() || !(typeNode != nullptr) || !typeNode->isString()) {
            return std::unexpected(makeParamError("Parameter 'response_format' must be an object with string field 'type'", "invalid_value", "response_format"));
        }
        const std::string_view rfType = typeNode->asString();
        if (rfType == "text") {
            req.responseFormat.type = herald::types::ResponseFormatType::Text;
            return { };
        }
        if (rfType == "json_object") {
            req.responseFormat.type = herald::types::ResponseFormatType::JsonObject;
            return { };
        }
        if (rfType != "json_schema") {
            return std::unexpected(makeParamError("Parameter 'response_format.type' must be 'text', 'json_object', or 'json_schema'", "invalid_value", "response_format"));
        }
        return parseJsonSchemaFormat(*rfNode, req);
    }

    /// @brief Parses optional `stop` string or string array (`REQ-004-02`).
    /// @param[in] root Request JSON object.
    /// @param[in,out] req Destination typed request.
    /// @return Empty expected on success, or `400` `APIError`.
    /// @throws std::bad_alloc if copying stop strings fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> parseStopSequences(const json::Value& root, herald::types::ChatCompletionRequest& req)
    {
        const json::Value* const stopNode = root.find("stop");
        if (!(stopNode != nullptr) || stopNode->isNull()) {
            return { };
        }
        if (stopNode->isString()) {
            req.stop.push_back(stopNode->asString());
            return { };
        }
        if (!stopNode->isArray()) {
            return { };
        }
        const json::Value::Array& arr = stopNode->asArray();
        if (arr.empty() || (arr.size() > herald::types::maxStopSequences)) {
            return std::unexpected(makeParamError("Parameter 'stop' array must contain between 1 and 4 strings", "invalid_value", "stop"));
        }
        for (const json::Value& entry : arr) {
            if (!entry.isString()) {
                return std::unexpected(makeParamError("Parameter 'stop' entries must be strings", "invalid_type", "stop"));
            }
            req.stop.push_back(entry.asString());
        }
        return { };
    }

} // namespace

std::expected<RoutedHttpRequest, herald::types::APIError> RequestHandler::parseAndRouteHttp(
    std::string_view rawHttp,
    bool corsEnabled) const
{
    std::expected<http::Request, http::ParseErrorCode> parsed = http::parseRequest(rawHttp);
    if (!parsed) {
        // RFC 9110 §15.5.1: malformed/incomplete/oversized HTTP maps to 400 Bad Request.
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::BadRequest,
            std::string(http::describeParseError(parsed.error())),
            "invalid_request_error",
            "malformed_http"));
    }
    std::string_view path  = parsed->target;
    const std::size_t qpos = path.find('?');
    if (qpos != std::string_view::npos) {
        path = path.substr(0, qpos);
    }
    const std::expected<herald::types::EndpointRoute, herald::types::APIError> route = matchEndpointRoute(path, parsed->method, corsEnabled);
    if (!route) {
        return std::unexpected(route.error());
    }
    return RoutedHttpRequest { .route = *route, .request = std::move(*parsed) };
}

std::expected<http::Request, herald::types::APIError> RequestHandler::parseHttp(std::string_view rawHttp) const
{
    const std::expected<RoutedHttpRequest, herald::types::APIError> routed = parseAndRouteHttp(rawHttp, false);
    if (!routed) {
        return std::unexpected(routed.error());
    }
    if (routed->route != herald::types::EndpointRoute::ChatCompletions) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::NotFound,
            "Unknown endpoint path '" + routed->request.target + "'",
            "invalid_request_error",
            "not_found"));
    }
    return routed->request;
}

std::expected<void, herald::types::APIError> RequestHandler::validateAuth(
    const http::Request& request,
    std::optional<std::string_view> expectedToken) const
{
    if (!expectedToken) {
        return { };
    }
    const std::expected<std::string_view, http::BearerErrorCode> token = http::extractBearerToken(request);
    if (!token) {
        // RFC 6750 §3.1 / RFC 9110 §15.5.2: missing or malformed Bearer token -> 401.
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::Unauthorized,
            std::string(http::describeBearerError(token.error())),
            "authentication_error",
            "invalid_api_key"));
    }
    if (!constantTimeEquals(*token, *expectedToken)) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::Unauthorized,
            "Invalid Bearer API key",
            "authentication_error",
            "invalid_api_key"));
    }
    return { };
}

std::expected<json::Value, herald::types::APIError> RequestHandler::parseJson(std::string_view body) const
{
    std::expected<json::Value, json::ParseError> parsed = json::parse(body);
    if (!parsed) {
        // RFC 8259 / RFC 9110 §15.5.1: invalid JSON body -> 400 Bad Request.
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::BadRequest,
            std::string(json::describeParseError(parsed.error().code)),
            "invalid_request_error",
            "invalid_json"));
    }
    return std::move(*parsed);
}

std::expected<void, herald::types::APIError> RequestHandler::validateSchema(const json::Value& root) const
{
    const std::expected<void, json::ValidationError> res = json::validate(root, herald::types::chatCompletionRequestSchema());
    if (!res) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::BadRequest,
            res.error().path + ": " + res.error().detail,
            "invalid_request_error",
            "invalid_schema"));
    }
    return { };
}

std::expected<herald::types::ChatCompletionRequest, herald::types::APIError> RequestHandler::validateParams(const json::Value& root) const
{
    herald::types::ChatCompletionRequest req;
    const std::expected<void, herald::types::APIError> ok8 = parseModelAndMessages(root, req);
    if (!ok8) {
        return std::unexpected(ok8.error());
    }
    const std::expected<void, herald::types::APIError> ok7 = parseTransportOptions(root, req);
    if (!ok7) {
        return std::unexpected(ok7.error());
    }
    const std::expected<void, herald::types::APIError> ok6 = parseSamplingAndThinking(root, req);
    if (!ok6) {
        return std::unexpected(ok6.error());
    }
    const std::expected<void, herald::types::APIError> ok5 = parseTools(root, req);
    if (!ok5) {
        return std::unexpected(ok5.error());
    }
    const std::expected<void, herald::types::APIError> ok4 = parseToolChoice(root, req);
    if (!ok4) {
        return std::unexpected(ok4.error());
    }
    const std::expected<void, herald::types::APIError> ok3 = parseResponseFormat(root, req);
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    const std::expected<void, herald::types::APIError> ok2 = parseStopSequences(root, req);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    return req;
}

} // namespace herald::protocol
