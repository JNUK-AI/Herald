// REQ-006-01, REQ-009, REQ-013-01, REQ-016-01, REQ-016-06, REQ-019-42.
#include "ChatTemplates.hpp"

namespace herald::types {

namespace {
    /// @brief Formats a request-unique tool call ID (`call_<prefix>_<index>`).
    /// @param[in] idPrefix Request identifier prefix.
    /// @param[in] index Zero-based call counter.
    /// @return Formatted identifier string.
    /// @throws std::bad_alloc if string allocation fails.
    [[nodiscard]] std::string makeToolCallId(std::string_view idPrefix, std::size_t index)
    {
        std::string callId = "call_";
        callId.append(idPrefix);
        callId.push_back('_');
        callId.append(std::to_string(index));
        return callId;
    }

    /// @brief Parses `<parameter=KEY>VAL</parameter>` pairs into a JSON object (`REQ-013-01`).
    /// @param[in] fnBody Inner body between `<function=NAME>` and `</function>`.
    /// @param[in] toolDef Optional matching tool schema for type hints.
    /// @return Populated `json::Value::Object`, or `std::nullopt` on malformed tags.
    /// @throws std::bad_alloc if JSON or string allocation fails.
    [[nodiscard]] std::optional<json::Value::Object> parseXmlParameters(
        std::string_view fnBody,
        const ToolDefinition* toolDef)
    {
        json::Value::Object argsObj;
        std::size_t cursor = 0;
        while (true) {
            const std::size_t pStart = fnBody.find(paramOpenTag, cursor);
            if (pStart == std::string_view::npos) {
                break;
            }
            const std::size_t pNameStart = pStart + paramOpenTag.size();
            const std::size_t pNameEnd   = fnBody.find('>', pNameStart);
            if (pNameEnd == std::string_view::npos) {
                return std::nullopt;
            }
            const std::string_view pName = trimWs(fnBody.substr(pNameStart, pNameEnd - pNameStart));
            const std::size_t pValStart  = pNameEnd + 1;
            const std::size_t pValEnd    = fnBody.find(paramCloseTag, pValStart);
            if (pName.empty() || (pValEnd == std::string_view::npos)) {
                return std::nullopt;
            }
            const std::string_view rawVal = stripEdgeNewlines(fnBody.substr(pValStart, pValEnd - pValStart));
            std::string_view declaredType;
            if (toolDef != nullptr) {
                const std::unordered_map<std::string, std::string>::const_iterator it = toolDef->function.parameterTypes.find(std::string(pName));
                if (it != toolDef->function.parameterTypes.end()) {
                    declaredType = it->second;
                }
            }
            argsObj.emplace_back(std::string(pName), convertParamValue(rawVal, declaredType));
            cursor = pValEnd + paramCloseTag.size();
        }
        return argsObj;
    }

    /// @brief Parses a JSON fallback tool-call payload (`{"name": ..., "arguments": ...}`).
    /// @param[in] trimmed Whitespace-trimmed block body.
    /// @param[in] callId Unique identifier to assign.
    /// @return Parsed `ToolCall`, or `std::nullopt` if malformed.
    /// @throws std::bad_alloc if string or JSON allocation fails.
    [[nodiscard]] std::optional<ToolCall> parseJsonToolCall(std::string_view trimmed, std::string callId)
    {
        std::expected<json::Value, json::ParseError> parsed = json::parse(trimmed);
        if (!parsed || !parsed->isObject()) {
            return std::nullopt;
        }
        const json::Value* const nameNode = parsed->find("name");
        if ((nameNode == nullptr) || !nameNode->isString() || nameNode->asString().empty()) {
            return std::nullopt;
        }
        std::string argsStr               = "{}";
        const json::Value* const argsNode = parsed->find("arguments");
        if (argsNode != nullptr) {
            if (argsNode->isString()) {
                argsStr = argsNode->asString();
            } else {
                std::expected<std::string, json::SerializeErrorCode> ser = json::serialize(*argsNode);
                if (ser) {
                    argsStr = *ser;
                }
            }
        }
        return ToolCall {
            .id       = std::move(callId),
            .type     = "function",
            .function = ToolCallFunction { .name = nameNode->asString(), .arguments = std::move(argsStr) }
        };
    }

    /// @brief Reports whether `sv` resembles structured tool-call markup (`REQ-013-01`).
    /// @param[in] sv Raw slice inside an unclosed or unparseable `<tool_call>` block.
    /// @return `true` when `sv` is empty or starts with XML/JSON tool delimiters.
    /// @throws None (noexcept).
    [[nodiscard]] bool looksLikeToolMarkup(std::string_view sv) noexcept
    {
        const std::string_view trimmed = trimWs(sv);
        if (trimmed.empty()) {
            return true;
        }
        if (trimmed.starts_with(fnOpenTag) || trimmed.starts_with(paramOpenTag) || trimmed.starts_with(openToolTag) || trimmed.starts_with('{')) {
            return true;
        }
        return fnOpenTag.starts_with(trimmed) || openToolTag.starts_with(trimmed);
    }

    /// @brief Finds an embedded `<tool_call>` followed by optional whitespace and `<function=` (`REQ-013-01`).
    /// @param[in] slice Substring to scan for a restarted `<tool_call>` header.
    /// @return Byte offset of the restarted `openToolTag`, or `std::string_view::npos`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t findRestartedToolCall(std::string_view slice) noexcept
    {
        std::size_t pos = 0;
        while (pos < slice.size()) {
            const std::size_t hit = slice.find(openToolTag, pos);
            if (hit == std::string_view::npos) {
                return std::string_view::npos;
            }
            std::size_t after = hit + openToolTag.size();
            while ((after < slice.size()) && isAsciiWs(slice[after])) {
                ++after;
            }
            if (slice.substr(after).starts_with(fnOpenTag)) {
                return hit;
            }
            pos = hit + openToolTag.size();
        }
        return std::string_view::npos;
    }

    /// @brief Extracts structured XML `ToolCall`s starting at `<function=` tags (`REQ-013-01`).
    /// @param[in] blockBody Inner text following `<tool_call>`.
    /// @param[in] tools Declared tool definitions.
    /// @param[in] requireClosedFunction Requires `</function>` when `true`.
    /// @param[in,out] emittedCalls Running call counter incremented per emitted call.
    /// @param[in] idPrefix Request identifier prefix.
    /// @return Extracted structured `ToolCall`s.
    /// @throws std::bad_alloc if constructing IDs or JSON values fails.
    [[nodiscard]] std::vector<ToolCall> extractXmlToolCalls(
        std::string_view blockBody,
        std::span<const ToolDefinition> tools,
        bool requireClosedFunction,
        std::size_t& emittedCalls,
        std::string_view idPrefix)
    {
        std::vector<ToolCall> calls;
        std::size_t cursor = 0;
        while (cursor < blockBody.size()) {
            const std::size_t fnStart = blockBody.find(fnOpenTag, cursor);
            const std::size_t nameEnd = (fnStart == std::string_view::npos) ? std::string_view::npos : blockBody.find('>', fnStart + fnOpenTag.size());
            if (nameEnd == std::string_view::npos) {
                break;
            }
            const std::size_t bodyStart  = nameEnd + 1;
            const std::size_t fnClosePos = blockBody.find(fnCloseTag, bodyStart);
            if (fnClosePos == std::string_view::npos) {
                if (requireClosedFunction) {
                    break;
                }
                const std::size_t rel = findRestartedToolCall(blockBody.substr(bodyStart));
                if (rel != std::string_view::npos) {
                    cursor = bodyStart + rel + openToolTag.size();
                    continue;
                }
                std::optional<ToolCall> call = parseToolCallBlock(blockBody.substr(fnStart), tools, makeToolCallId(idPrefix, emittedCalls));
                if (call) {
                    ++emittedCalls;
                    calls.push_back(std::move(*call));
                }
                break;
            }
            const std::size_t rel = findRestartedToolCall(blockBody.substr(bodyStart, fnClosePos - bodyStart));
            if (rel != std::string_view::npos) {
                cursor = bodyStart + rel + openToolTag.size();
                continue;
            }
            const std::size_t fnEnd      = fnClosePos + fnCloseTag.size();
            std::optional<ToolCall> call = parseToolCallBlock(blockBody.substr(fnStart, fnEnd - fnStart), tools, makeToolCallId(idPrefix, emittedCalls));
            if (call) {
                ++emittedCalls;
                calls.push_back(std::move(*call));
            }
            cursor = fnEnd;
        }
        return calls;
    }

    /// @brief Extracts one or more `ToolCall`s from a `<tool_call>` body (`REQ-013-01`).
    /// @param[in] blockBody Inner text following `<tool_call>`.
    /// @param[in] tools Declared tool definitions.
    /// @param[in] requireClosedFunction Requires `</function>` for XML calls when `true`.
    /// @param[in,out] emittedCalls Running call counter incremented per emitted call.
    /// @param[in] idPrefix Request identifier prefix.
    /// @return Extracted structured `ToolCall`s.
    /// @throws std::bad_alloc if constructing IDs or JSON values fails.
    [[nodiscard]] std::vector<ToolCall> extractToolCallsFromBody(
        std::string_view blockBody,
        std::span<const ToolDefinition> tools,
        bool requireClosedFunction,
        std::size_t& emittedCalls,
        std::string_view idPrefix)
    {
        if (blockBody.find(fnOpenTag) != std::string_view::npos) {
            return extractXmlToolCalls(blockBody, tools, requireClosedFunction, emittedCalls, idPrefix);
        }
        std::vector<ToolCall> calls;
        std::optional<ToolCall> call = parseToolCallBlock(blockBody, tools, makeToolCallId(idPrefix, emittedCalls));
        if (call) {
            ++emittedCalls;
            calls.push_back(std::move(*call));
        }
        return calls;
    }

    /// @brief Appends parsed tool calls as `TokenEvent` records (`REQ-013-01`).
    /// @param[in] calls Extracted tool calls moved into `events`.
    /// @param[in,out] events Output event list.
    /// @throws std::bad_alloc if growing `events` fails.
    void appendToolCallEvents(std::vector<ToolCall> calls, std::vector<TokenEvent>& events)
    {
        for (ToolCall& call : calls) {
            events.push_back(TokenEvent { .text = { }, .toolCall = std::move(call) });
        }
    }

    /// @brief Consumes leading CR/LF characters starting at `cursor`.
    /// @param[in] text Input buffer.
    /// @param[in,out] cursor Byte offset advanced past CR/LF bytes.
    /// @throws None (noexcept).
    void skipEdgeCrLf(std::string_view text, std::size_t& cursor) noexcept
    {
        while ((cursor < text.size()) && ((text[cursor] == '\r') || (text[cursor] == '\n'))) {
            ++cursor;
        }
    }

    /// @brief Returns the longest proper suffix of `text` that is a prefix of `tag`.
    /// @param[in] text Input text accumulated so far.
    /// @param[in] tag Target delimiter tag.
    /// @return Matching suffix length.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t trailingPrefixMatchLen(std::string_view text, std::string_view tag) noexcept
    {
        const std::size_t maxCheck = std::min(text.size(), tag.size() - 1);
        for (std::size_t len = maxCheck; len > 0; --len) {
            if (tag.starts_with(text.substr(text.size() - len))) {
                return len;
            }
        }
        return 0;
    }

} // namespace

/// @satisfies REQ-013-01
FormattedChatPrompt formatQwen35ChatPrompt(const ChatCompletionRequest& request, bool enableThinking)
{
    FormattedChatPrompt result;
    std::string& out       = result.fullPrompt;
    const bool toolsActive = !request.tools.empty() && (request.toolChoiceMode != ToolChoiceMode::None);
    std::string mergedSystem;
    const std::size_t numSys = mergeLeadingSystem(request.messages, mergedSystem);

    if (!toolsActive && (request.responseFormat.type == ResponseFormatType::JsonSchema) && request.responseFormat.schemaJson.has_value()) {
        if (!mergedSystem.empty()) {
            mergedSystem.append("\n\n");
        }
        mergedSystem.append("Respond ONLY with valid JSON conforming to the following JSON Schema:\n");
        mergedSystem.append(*request.responseFormat.schemaJson);
    }

    if (toolsActive) {
        appendQwen35ToolsSystem(request, mergedSystem, out);
        result.systemPrefixChars = out.size();
    } else if (!mergedSystem.empty()) {
        out.append("<|im_start|>system\n");
        out.append(mergedSystem);
        out.append("<|im_end|>\n");
        result.systemPrefixChars = out.size();
    } else {
        // Omit the system turn when neither system text nor tool definitions are present.
    }

    for (std::size_t i = numSys; i < request.messages.size(); ++i) {
        appendQwen35Message(request.messages, i, numSys, out);
    }
    result.historyPrefixChars = out.size();
    result.startsInThinking   = enableThinking;
    out.append(enableThinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return result;
}

/// @satisfies REQ-019-42
FormattedChatPrompt formatQwen38ChatPrompt(const ChatCompletionRequest& request, bool enableThinking)
{
    FormattedChatPrompt result;
    std::string& out = result.fullPrompt;
    std::string mergedSystem;
    const std::size_t numSys                         = mergeAllLeadingSystem(request.messages, mergedSystem);
    const std::pair<bool, std::string_view> thinking = resolveQwen38Thinking(request, enableThinking);
    const bool toolsActive                           = !request.tools.empty() && (request.toolChoiceMode != ToolChoiceMode::None);
    if (!toolsActive && (request.responseFormat.type == ResponseFormatType::JsonSchema) && request.responseFormat.schemaJson.has_value()) {
        if (!mergedSystem.empty()) {
            mergedSystem.append("\n\n");
        }
        mergedSystem.append("Respond ONLY with valid JSON conforming to the following JSON Schema:\n");
        mergedSystem.append(*request.responseFormat.schemaJson);
    }
    appendQwen38SystemTurn(request, thinking.second, mergedSystem, toolsActive, out);
    result.systemPrefixChars = out.size();
    for (std::size_t i = numSys; i < request.messages.size(); ++i) {
        appendQwen38Message(request.messages, i, numSys, out);
    }
    result.historyPrefixChars = out.size();
    result.startsInThinking   = thinking.first;
    out.append(thinking.first ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return result;
}

/// @satisfies REQ-013-01
FormattedChatPrompt formatQwen4ChatPrompt(const ChatCompletionRequest& request, bool enableThinking)
{
    FormattedChatPrompt result;
    std::string& out              = result.fullPrompt;
    const std::string_view effort = request.responseFormat.strict ? std::string_view { "off" } : resolveQwen4Effort(request, enableThinking);
    const bool toolsActive        = !request.tools.empty() && (request.toolChoiceMode != ToolChoiceMode::None);

    out.append("<|im_start|>system\nReasoning effort is set to ");
    out.append(effort);
    out.push_back('.');
    // REQ-015-02. Include the contract in the cached system prefix.
    if (request.responseFormat.strict && request.responseFormat.schemaJson.has_value()) {
        out.append("\n\nRespond ONLY with valid JSON conforming to the following JSON Schema:\n");
        out.append(*request.responseFormat.schemaJson);
    }
    if (toolsActive) {
        appendQwen4ToolsSection(request, out);
    }
    out.append("<|im_end|>\n");
    result.systemPrefixChars = out.size();

    for (const ChatMessage& msg : request.messages) {
        appendQwen4Message(msg, out);
    }
    result.historyPrefixChars = out.size();
    result.startsInThinking   = (effort != "off");
    out.append("<|im_start|>assistant\n<think>");
    if (effort == "off") {
        out.append("</think>");
    }
    return result;
}

/// @satisfies REQ-013-01
std::optional<ToolCall> parseToolCallBlock(
    std::string_view blockBody,
    std::span<const ToolDefinition> tools,
    std::string callId)
{
    const std::string_view trimmed = trimWs(blockBody);
    if (trimmed.empty()) {
        return std::nullopt;
    }
    const std::size_t fnStart = trimmed.find(fnOpenTag);
    if (fnStart == std::string_view::npos) {
        return parseJsonToolCall(trimmed, std::move(callId));
    }
    const std::size_t nameStart = fnStart + fnOpenTag.size();
    const std::size_t nameEnd   = trimmed.find('>', nameStart);
    if (nameEnd == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view fnName = trimWs(trimmed.substr(nameStart, nameEnd - nameStart));
    if (fnName.empty()) {
        return std::nullopt;
    }
    const std::size_t fnBodyStart              = nameEnd + 1;
    const std::size_t fnBodyEnd                = trimmed.find(fnCloseTag, fnBodyStart);
    const std::string_view fnBody              = (fnBodyEnd != std::string_view::npos)
        ? trimmed.substr(fnBodyStart, fnBodyEnd - fnBodyStart)
        : trimmed.substr(fnBodyStart);
    std::optional<json::Value::Object> argsObj = parseXmlParameters(fnBody, findTool(tools, fnName));
    if (!argsObj) {
        return std::nullopt;
    }
    const std::expected<std::string, json::SerializeErrorCode> serialised = json::serialize(json::Value(std::move(*argsObj)));
    if (!serialised) {
        return std::nullopt;
    }
    return ToolCall {
        .id       = std::move(callId),
        .type     = "function",
        .function = ToolCallFunction { .name = std::string(fnName), .arguments = *serialised }
    };
}

namespace {

    /// @brief Emits plain text ahead of `<tool_call>` and reports whether a tag opened (`REQ-013-04`).
    /// @param[in,out] buffer Pending stream buffer.
    /// @param[in,out] events Output token events.
    /// @return `true` when `<tool_call>` was entered and parsing should continue.
    /// @throws std::bad_alloc if appending events fails.
    [[nodiscard]] bool consumeOutsideToolCall(std::string& buffer, std::vector<TokenEvent>& events)
    {
        const std::size_t openPos = buffer.find(openToolTag);
        if (openPos != std::string::npos) {
            if (openPos > 0) {
                events.push_back(TokenEvent { .text = buffer.substr(0, openPos) });
            }
            buffer.erase(0, openPos + openToolTag.size());
            return true;
        }
        const std::size_t emitLen = buffer.size() - partialTagSuffixLen(buffer, openToolTag);
        if (emitLen > 0) {
            events.push_back(TokenEvent { .text = buffer.substr(0, emitLen) });
            buffer.erase(0, emitLen);
        }
        return false;
    }

    /// @brief Detects a restarted `<tool_call>` before `</tool_call>` and flushes the completed prefix (`REQ-013-04`).
    /// @param[in,out] buffer Pending stream buffer inside a tool call block.
    /// @param[in] closePos Position of `</tool_call>` in `buffer` (or `npos`).
    /// @param[in] tools Declared tool schema slice.
    /// @brief Bundled mutable state for `consumeRestartedToolCall` (`REQ-013-02`, `CC-002`).
    struct RestartCallCtx {
        std::string& buffer; ///< Active streaming tool-call buffer.
        std::size_t closePos; ///< Position of closing tag, or `npos`.
        std::span<const ToolDefinition> tools; ///< Active tool definitions.
        std::size_t& emittedCalls; ///< Running count of emitted tool calls.
        std::string_view idPrefix; ///< Tool call ID prefix.
        std::vector<TokenEvent>& events; ///< Output token events.
    };

    /// @brief Consumes a restarted `<tool_call>` inside an unclosed tool block (`REQ-013-02`).
    /// @param[in,out] ctx Bundled streaming parser state and outputs.
    /// @return `true` if a restarted tool call was consumed.
    /// @throws std::bad_alloc if extracting tool calls fails.
    [[nodiscard]] bool consumeRestartedToolCall(RestartCallCtx& ctx)
    {
        const std::size_t fnClosePos = ctx.buffer.find(fnCloseTag);
        if ((fnClosePos == std::string::npos) || ((ctx.closePos != std::string::npos) && (fnClosePos >= ctx.closePos))) {
            return false;
        }
        const std::size_t fnCloseEnd = fnClosePos + fnCloseTag.size();
        const std::size_t relRestart = findRestartedToolCall(ctx.buffer.substr(fnCloseEnd));
        const std::size_t nextOpen   = fnCloseEnd + relRestart;
        if ((relRestart == std::string::npos) || ((ctx.closePos != std::string::npos) && (nextOpen >= ctx.closePos))) {
            return false;
        }
        std::vector<ToolCall> calls = extractToolCallsFromBody(std::string_view(ctx.buffer).substr(0, fnCloseEnd), ctx.tools, true, ctx.emittedCalls, ctx.idPrefix);
        appendToolCallEvents(std::move(calls), ctx.events);
        ctx.buffer.erase(0, nextOpen + openToolTag.size());
        return true;
    }

} // namespace

StreamingToolCallParser::StreamingToolCallParser(std::span<const ToolDefinition> tools, std::string idPrefix)
    : m_tools(tools)
    , m_idPrefix(std::move(idPrefix))
{
}

std::vector<TokenEvent> StreamingToolCallParser::feed(std::string_view text)
{
    std::vector<TokenEvent> events;
    if (text.empty()) {
        return events;
    }
    m_buffer.append(text);
    while (!m_buffer.empty()) {
        if (!m_inToolCall) {
            if (!consumeOutsideToolCall(m_buffer, events)) {
                break;
            }
            m_inToolCall      = true;
            m_closeScanOffset = 0;
            continue;
        }
        const std::size_t closePos = m_buffer.find(closeToolTag, m_closeScanOffset);
        RestartCallCtx restartCtx { m_buffer, closePos, m_tools, m_emittedCalls, m_idPrefix, events };
        if (consumeRestartedToolCall(restartCtx)) {
            m_closeScanOffset = 0;
            continue;
        }
        if (closePos == std::string::npos) {
            // Advance past already-scanned bytes minus tag overlap to avoid O(N^2) rescans.
            m_closeScanOffset = (m_buffer.size() > closeToolTag.size()) ? (m_buffer.size() - closeToolTag.size() + 1U) : 0U;
            break;
        }
        const std::string body = m_buffer.substr(0, closePos);
        m_buffer.erase(0, closePos + closeToolTag.size());
        m_inToolCall                = false;
        m_closeScanOffset           = 0;
        std::vector<ToolCall> calls = extractToolCallsFromBody(body, m_tools, false, m_emittedCalls, m_idPrefix);
        if (!calls.empty()) {
            appendToolCallEvents(std::move(calls), events);
        } else if (!looksLikeToolMarkup(body)) {
            events.push_back(TokenEvent { .text = std::string(openToolTag) + body + std::string(closeToolTag) });
        } else {
            // Discard malformed tool-call markup rather than leaking partial XML tags.
        }
    }
    return events;
}

std::vector<TokenEvent> StreamingToolCallParser::flush()
{
    std::vector<TokenEvent> events;
    if (m_buffer.empty()) {
        return events;
    }
    if (m_inToolCall) {
        std::vector<ToolCall> calls = extractToolCallsFromBody(m_buffer, m_tools, true, m_emittedCalls, m_idPrefix);
        if (!calls.empty()) {
            appendToolCallEvents(std::move(calls), events);
        } else if (!looksLikeToolMarkup(m_buffer)) {
            std::string raw(openToolTag);
            raw.append(m_buffer);
            events.push_back(TokenEvent { .text = std::move(raw) });
        } else {
            // Discard truncated tool-call markup at stream end rather than emitting broken XML.
        }
        m_inToolCall      = false;
        m_closeScanOffset = 0;
    } else {
        events.push_back(TokenEvent { .text = std::move(m_buffer) });
    }
    m_buffer.clear();
    m_closeScanOffset = 0;
    return events;
}

namespace {

    /// @brief Result of scanning active reasoning text for an implicit `<tool_call>` start (`REQ-016-06`).
    /// @satisfies REQ-016-06
    enum class ToolBoundaryStatus : std::uint8_t {
        None, ///< No confirmed or pending tool-call header present.
        NeedMore, ///< `<tool_call>` was seen, but trailing bytes do not yet confirm or rule out a header.
        Confirmed ///< `<tool_call>` is followed by `<function=` or `{`.
    };

    /// @brief Status and byte offset returned by `scanToolBoundaryInThinking` (`REQ-016-06`).
    /// @satisfies REQ-016-06
    struct ToolBoundaryHit {
        ToolBoundaryStatus status { ToolBoundaryStatus::None }; ///< Match disposition.
        std::size_t offset { 0 }; ///< Offset of `openToolTag` within the scanned slice.
    };

    /// @brief Finds a confirmed or pending `<tool_call>` header inside active thinking text (`REQ-016-06`).
    /// @details Ignores prose occurrences such as `"<tool_call> tags"` so only `<tool_call><function=` or
    ///          `<tool_call>{` exits `Phase::InThinking`.
    /// @param[in] slice Unconsumed reasoning text slice.
    /// @return `ToolBoundaryHit` describing whether to split, wait, or keep streaming reasoning.
    /// @throws None (noexcept).
    /// @satisfies REQ-016-06
    [[nodiscard]] ToolBoundaryHit scanToolBoundaryInThinking(std::string_view slice) noexcept
    {
        std::size_t pos = 0;
        while (pos < slice.size()) {
            const std::size_t hit = slice.find(openToolTag, pos);
            if (hit == std::string_view::npos) {
                return { };
            }
            std::size_t after = hit + openToolTag.size();
            while ((after < slice.size()) && isAsciiWs(slice[after])) {
                ++after;
            }
            const std::string_view tail = slice.substr(after);
            if (tail.starts_with(fnOpenTag) || tail.starts_with('{')) {
                return ToolBoundaryHit { .status = ToolBoundaryStatus::Confirmed, .offset = hit };
            }
            if (tail.empty() || ((tail.size() < fnOpenTag.size()) && fnOpenTag.starts_with(tail))) {
                return ToolBoundaryHit { .status = ToolBoundaryStatus::NeedMore, .offset = hit };
            }
            pos = hit + openToolTag.size();
        }
        return { };
    }

    /// @brief Bundled mutable state for `stepThinkingPhase` (`REQ-016-02`, `REQ-016-06`, `CC-002`).
    struct ThinkingStepState {
        std::string& pending; ///< Buffered prefix awaiting tag resolution.
        std::size_t& cursor; ///< Cursor offset into `pending`.
        std::uint8_t& phaseCode; ///< Phase encoded as `0..4`.
        bool& thinkingEnded; ///< Set to `true` when `</think>` or a confirmed tool header is consumed.
        bool closeOnToolCall; ///< `true` when confirmed `<tool_call>` headers terminate thinking.
        bool& closedByToolCall; ///< `true` after implicit exit until any stray `</think>` is absorbed.
        std::vector<TokenEvent>& events; ///< Output token events.
    };

    /// @brief Advances `StreamingThinkingParser` out of `InThinking` on `</think>` or `<tool_call>` (`REQ-016-03`, `REQ-016-06`).
    /// @param[in] rem Remaining pending slice.
    /// @param[in,out] state Bundled parser state and output vector.
    /// @return `true` if the parser exited `InThinking` and caller should continue looping.
    /// @throws std::bad_alloc if appending events fails.
    /// @satisfies REQ-016-06
    [[nodiscard]] bool consumeInThinking(std::string_view rem, ThinkingStepState& state)
    {
        const std::size_t closePos = rem.find(closeThinkTag);
        if (state.closeOnToolCall) {
            const ToolBoundaryHit hit = scanToolBoundaryInThinking(rem);
            if ((hit.status != ToolBoundaryStatus::None) && ((closePos == std::string_view::npos) || (hit.offset < closePos))) {
                if (hit.offset > 0) {
                    state.events.push_back(TokenEvent { .text = std::string(rem.substr(0, hit.offset)), .isReasoning = true });
                }
                if (hit.status == ToolBoundaryStatus::Confirmed) {
                    state.cursor += hit.offset;
                    state.thinkingEnded    = true;
                    state.closedByToolCall = true;
                    state.phaseCode        = 4U;
                    return true;
                }
                state.pending.erase(0, state.cursor + hit.offset);
                return false;
            }
        }
        if (closePos != std::string_view::npos) {
            if (closePos > 0) {
                state.events.push_back(TokenEvent { .text = std::string(rem.substr(0, closePos)), .isReasoning = true });
            }
            state.cursor += closePos + closeThinkTag.size();
            state.thinkingEnded = true;
            state.phaseCode     = 3U;
            return true;
        }
        const std::size_t thinkHold = trailingPrefixMatchLen(rem, closeThinkTag);
        const std::size_t holdLen   = state.closeOnToolCall ? std::max(thinkHold, trailingPrefixMatchLen(rem, openToolTag)) : thinkHold;
        const std::size_t emitLen   = rem.size() - holdLen;
        if (emitLen > 0) {
            state.events.push_back(TokenEvent { .text = std::string(rem.substr(0, emitLen)), .isReasoning = true });
        }
        state.pending.erase(0, state.cursor + emitLen);
        return false;
    }

    /// @brief Emits content while absorbing a single stray `</think>` after implicit tool-call exit (`REQ-016-06`).
    /// @param[in] rem Remaining pending slice.
    /// @param[in,out] state Bundled parser state and output vector.
    /// @return `true` if `</think>` was absorbed and caller should continue looping.
    /// @throws std::bad_alloc if appending events fails.
    /// @satisfies REQ-016-06
    [[nodiscard]] bool consumeContentWithStrayClose(std::string_view rem, ThinkingStepState& state)
    {
        if (!state.closedByToolCall) {
            state.events.push_back(TokenEvent { .text = std::string(rem), .isReasoning = false });
            state.pending.clear();
            return false;
        }
        const std::size_t closePos = rem.find(closeThinkTag);
        if (closePos != std::string_view::npos) {
            if (closePos > 0) {
                state.events.push_back(TokenEvent { .text = std::string(rem.substr(0, closePos)), .isReasoning = false });
            }
            state.cursor += closePos + closeThinkTag.size();
            state.closedByToolCall = false;
            state.phaseCode        = 3U;
            return true;
        }
        const std::size_t emitLen = rem.size() - trailingPrefixMatchLen(rem, closeThinkTag);
        if (emitLen > 0) {
            state.events.push_back(TokenEvent { .text = std::string(rem.substr(0, emitLen)), .isReasoning = false });
        }
        state.pending.erase(0, state.cursor + emitLen);
        return false;
    }

    /// @brief Advances `StreamingThinkingParser` out of `DetectOpen` (`REQ-016-03`).
    /// @param[in] rem Remaining pending slice.
    /// @param[in,out] pending Full pending buffer.
    /// @param[in,out] cursor Cursor into `pending`.
    /// @param[in,out] events Output token events.
    /// @return `true` if `<think>` matched completely and caller should continue loop.
    /// @throws std::bad_alloc if appending events fails.
    [[nodiscard]] bool consumeDetectOpen(
        std::string_view rem,
        std::string& pending,
        std::size_t& cursor,
        std::vector<TokenEvent>& events)
    {
        if (rem.starts_with(openThinkTag)) {
            cursor += openThinkTag.size();
            return true;
        }
        if (openThinkTag.starts_with(rem)) {
            pending.erase(0, cursor);
            return false;
        }
        events.push_back(TokenEvent { .text = std::string(rem), .isReasoning = false });
        pending.clear();
        return false;
    }

    /// @brief Advances one whitespace-skipping phase of `StreamingThinkingParser` (`REQ-016-03`).
    /// @param[in] pending Full pending buffer.
    /// @param[in,out] cursor Cursor into `pending`.
    /// @return `true` when non-whitespace characters remain in `pending`.
    /// @throws None (noexcept).
    [[nodiscard]] bool finishedEdgeWs(const std::string& pending, std::size_t& cursor) noexcept
    {
        skipEdgeCrLf(pending, cursor);
        return cursor < pending.size();
    }

    /// @brief Advances one step of the streaming thinking parser state machine (`REQ-016-02`, `REQ-016-06`).
    /// @param[in] rem Unconsumed suffix of `pending`.
    /// @param[in,out] state Bundled parser state and output vector.
    /// @return `true` to continue looping, `false` to return `events`.
    /// @throws std::bad_alloc if appending events fails.
    [[nodiscard]] bool stepThinkingPhase(std::string_view rem, ThinkingStepState& state)
    {
        if (static_cast<int>(state.phaseCode) == 0) {
            if (!consumeDetectOpen(rem, state.pending, state.cursor, state.events)) {
                state.phaseCode = state.pending.empty() ? static_cast<std::uint8_t>(4U) : static_cast<std::uint8_t>(0U);
                return false;
            }
            state.phaseCode = 1U;
            return true;
        }
        if (static_cast<int>(state.phaseCode) == 2) {
            return consumeInThinking(rem, state);
        }
        if ((static_cast<int>(state.phaseCode) == 1) || (static_cast<int>(state.phaseCode) == 3)) {
            if (finishedEdgeWs(state.pending, state.cursor)) {
                state.phaseCode = static_cast<unsigned char>((static_cast<int>(state.phaseCode) == 1) ? 2U : 4U);
            }
            return true;
        }
        return consumeContentWithStrayClose(rem, state);
    }

} // namespace

std::vector<TokenEvent> StreamingThinkingParser::feed(std::string_view piece)
{
    std::vector<TokenEvent> events;
    if (piece.empty()) {
        return events;
    }
    if ((m_phase == Phase::Content) && !m_closedByToolCall) {
        events.push_back(TokenEvent { .text = std::string(piece), .isReasoning = false });
        return events;
    }
    m_pending.append(piece);
    std::size_t cursor     = 0;
    std::uint8_t phaseCode = static_cast<std::uint8_t>(m_phase);
    ThinkingStepState stepState { m_pending, cursor, phaseCode, m_thinkingEnded, m_closeOnToolCall, m_closedByToolCall, events };
    while (cursor < m_pending.size()) {
        const std::string_view rem(m_pending.data() + cursor, m_pending.size() - cursor);
        const bool keepGoing = stepThinkingPhase(rem, stepState);
        m_phase              = static_cast<Phase>(phaseCode);
        if (!keepGoing) {
            return events;
        }
    }
    this->m_pending.clear();
    return events;
}

std::vector<TokenEvent> StreamingThinkingParser::flush()
{
    std::vector<TokenEvent> events;
    if (m_pending.empty()) {
        return events;
    }
    if (m_phase == Phase::InThinking) {
        const bool truncatedTool = m_closeOnToolCall && m_pending.starts_with(openToolTag);
        if (truncatedTool) {
            m_thinkingEnded = true;
            m_phase         = Phase::Content;
        }
        events.push_back(TokenEvent { .text = std::move(m_pending), .isReasoning = !truncatedTool });
    } else if ((m_phase == Phase::DetectOpen) || (m_phase == Phase::Content)) {
        events.push_back(TokenEvent { .text = std::move(m_pending), .isReasoning = false });
    } else {
        // DetectClose/Done states do not carry unemitted pending text.
    }
    this->m_pending.clear();
    return events;
}

} // namespace herald::types
