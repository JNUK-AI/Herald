// REQ-006-01, REQ-009, REQ-013-01, REQ-016-01.
#include "herald/types/ToolCalling.hpp"

#include "json/Parser.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

#include <algorithm>
#include <expected>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

namespace herald::types {

namespace {

    /// @brief Opening tag delimiting a Qwen3.5 tool invocation block (`REQ-013-01`).
    constexpr std::string_view openToolTag { "<tool_call>" };

    /// @brief Closing tag delimiting a Qwen3.5 tool invocation block (`REQ-013-01`).
    constexpr std::string_view closeToolTag { "</tool_call>" };

    /// @brief Opening function tag inside an XML tool call block (`REQ-013-01`).
    constexpr std::string_view fnOpenTag { "<function=" };

    /// @brief Closing function tag inside an XML tool call block (`REQ-013-01`).
    constexpr std::string_view fnCloseTag { "</function>" };

    /// @brief Opening parameter tag inside an XML tool call block (`REQ-013-01`).
    constexpr std::string_view paramOpenTag { "<parameter=" };

    /// @brief Closing parameter tag inside an XML tool call block (`REQ-013-01`).
    constexpr std::string_view paramCloseTag { "</parameter>" };

    /// @brief Opening reasoning tag delimiting Qwen think blocks (`REQ-016-01`).
    constexpr std::string_view openThinkTag { "<think>" };

    /// @brief Closing reasoning tag delimiting Qwen think blocks (`REQ-016-01`).
    constexpr std::string_view closeThinkTag { "</think>" };

    /// @brief Reports whether `ch` is ASCII horizontal or vertical whitespace.
    /// @param[in] ch Character to inspect.
    /// @return `true` for space, tab, CR, or LF.
    /// @throws None (noexcept).
    [[nodiscard]] bool isAsciiWs(char ch) noexcept
    {
        return (ch == ' ') || (ch == '\t') || (ch == '\r') || (ch == '\n');
    }

    /// @brief Trims leading and trailing ASCII whitespace.
    /// @param[in] sv Input string view.
    /// @return Trimmed view.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view trimWs(std::string_view sv) noexcept
    {
        while (!sv.empty() && isAsciiWs(sv.front())) {
            sv.remove_prefix(1);
        }
        while (!sv.empty() && isAsciiWs(sv.back())) {
            sv.remove_suffix(1);
        }
        return sv;
    }

    /// @brief Strips at most one leading and one trailing newline from an XML parameter body.
    /// @param[in] sv Raw slice between `<parameter=name>` and `</parameter>`.
    /// @return Unwrapped parameter text.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view stripEdgeNewlines(std::string_view sv) noexcept
    {
        if (!sv.empty() && (sv.front() == '\r')) {
            sv.remove_prefix(1);
        }
        if (!sv.empty() && (sv.front() == '\n')) {
            sv.remove_prefix(1);
        }
        if (!sv.empty() && (sv.back() == '\n')) {
            sv.remove_suffix(1);
        }
        if (!sv.empty() && (sv.back() == '\r')) {
            sv.remove_suffix(1);
        }
        return sv;
    }

    /// @brief Looks up a declared `ToolDefinition` by function name.
    /// @param[in] tools Declared tool list.
    /// @param[in] name Function name to locate.
    /// @return Pointer to matching `ToolDefinition`, or `nullptr`.
    /// @throws None (noexcept).
    [[nodiscard]] const ToolDefinition* findTool(std::span<const ToolDefinition> tools, std::string_view name) noexcept
    {
        for (const ToolDefinition& tool : tools) {
            if (tool.function.name == name) {
                return &tool;
            }
        }
        return nullptr;
    }

    /// @brief Returns the length of the longest suffix of `buf` that is a prefix of `tag`.
    /// @param[in] buf Current trailing text buffer.
    /// @param[in] tag Tag prefix to match against.
    /// @return Number of bytes to retain so a split tag is not flushed early.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t partialTagSuffixLen(std::string_view buf, std::string_view tag) noexcept
    {
        const std::size_t maxLen = std::min(buf.size(), tag.size() - 1);
        for (std::size_t len = maxLen; len > 0; --len) {
            if (buf.substr(buf.size() - len) == tag.substr(0, len)) {
                return len;
            }
        }
        return 0;
    }

    /// @brief Converts a raw Qwen3.5 XML parameter value into a typed `json::Value` (`REQ-013-01`).
    /// @param[in] rawValue Unwrapped parameter text.
    /// @param[in] declaredType Optional JSON Schema `type` string.
    /// @return Typed `json::Value` preserving strings when `declaredType == "string"`.
    /// @throws std::bad_alloc if string or JSON allocation fails.
    [[nodiscard]] json::Value convertParamValue(std::string_view rawValue, std::string_view declaredType)
    {
        if (declaredType == "string") {
            return json::Value(std::string(rawValue));
        }
        const std::string_view trimmed = trimWs(rawValue);
        if (!trimmed.empty()) {
            std::expected<json::Value, json::ParseError> parsed = json::parse(trimmed);
            if (parsed.has_value()) {
                return std::move(*parsed);
            }
        }
        return json::Value(std::string(rawValue));
    }

    /// @brief Renders an assistant `ToolCall` back into Qwen3.5 XML format (`REQ-013-01`).
    /// @param[in] call Structured tool call to serialise.
    /// @param[in,out] out Destination prompt string.
    /// @throws std::bad_alloc if string or JSON allocation fails.
    void appendToolCallXml(const ToolCall& call, std::string& out)
    {
        out.append("<tool_call>\n<function=");
        out.append(call.function.name);
        out.append(">\n");
        std::expected<json::Value, json::ParseError> args = json::parse(call.function.arguments);
        if (!args || !args->isObject()) {
            out.append("</function>\n</tool_call>");
            return;
        }
        for (const std::pair<std::string, json::Value>& entry : args->asObject()) {
            out.append("<parameter=");
            out.append(entry.first);
            out.append(">\n");
            if (entry.second.isString()) {
                out.append(entry.second.asString());
            } else {
                std::expected<std::string, json::SerializeErrorCode> ser = json::serialize(entry.second);
                if (ser) {
                    out.append(*ser);
                }
            }
            out.append("\n</parameter>\n");
        }
        out.append("</function>\n</tool_call>");
    }

    /// @brief Merges up to two leading system messages matching Qwen3.5's chat template (`REQ-009`).
    /// @param[in] msgs Conversation messages.
    /// @param[out] mergedSystem Output merged system text.
    /// @return Number of leading system messages consumed (`0`, `1`, or `2`).
    /// @throws std::bad_alloc if string allocation fails.
    [[nodiscard]] std::size_t mergeLeadingSystem(
        const std::vector<ChatMessage>& msgs,
        std::string& mergedSystem)
    {
        if (msgs.empty() || (msgs[0].role != MessageRole::System)) {
            return 0;
        }
        mergedSystem = std::string(trimWs(msgs[0].content));
        if ((msgs.size() <= 1) || (msgs[1].role != MessageRole::System)) {
            return 1;
        }
        const std::string_view second = trimWs(msgs[1].content);
        if (!second.empty()) {
            if (!mergedSystem.empty()) {
                mergedSystem.push_back('\n');
            }
            mergedSystem.append(second);
        }
        return 2;
    }

    /// @brief Appends Qwen3.5 tool-calling system preamble when tools are active (`REQ-013-01`).
    /// @param[in] request Chat completion request holding tools and tool choice.
    /// @param[in] mergedSystem Optional merged system text.
    /// @param[in,out] out Destination prompt string.
    /// @throws std::bad_alloc if string allocation fails.
    void appendQwen35ToolsSystem(
        const ChatCompletionRequest& request,
        std::string_view mergedSystem,
        std::string& out)
    {
        out.append("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (const ToolDefinition& tool : request.tools) {
            out.push_back('\n');
            out.append(tool.rawJson);
        }
        out.append("\n</tools>");
        out.append(
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
            "value_1\n</parameter>\n<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\nthat can span\nmultiple lines\n"
            "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n");
        if (request.toolChoiceMode == ToolChoiceMode::Required) {
            out.append("- You MUST call one of the provided functions in your reply.\n");
        } else if ((request.toolChoiceMode == ToolChoiceMode::Function) && request.forcedToolName.has_value()) {
            out.append("- You MUST call the function '");
            out.append(*request.forcedToolName);
            out.append("' in your reply.\n");
        } else {
            // Auto/none tool choice emits no extra mandatory-call directive.
        }
        out.append("</IMPORTANT>");
        if (!mergedSystem.empty()) {
            out.append("\n\n");
            out.append(mergedSystem);
        }
        out.append("<|im_end|>\n");
    }

    /// @brief Appends one Qwen3.5 assistant turn and its XML tool calls onto `out` (`REQ-013-01`).
    /// @param[in] msg Assistant chat message.
    /// @param[in] content Trimmed message text.
    /// @param[in,out] out Destination prompt string.
    /// @throws std::bad_alloc if string allocation fails.
    void appendQwen35AssistantMessage(const ChatMessage& msg, std::string_view content, std::string& out)
    {
        out.append("<|im_start|>assistant\n");
        out.append(content);
        for (std::size_t tcIdx = 0; tcIdx < msg.toolCalls.size(); ++tcIdx) {
            if ((tcIdx == 0) && !content.empty()) {
                out.append("\n\n");
            } else if (tcIdx > 0) {
                out.push_back('\n');
            } else {
                // First tool call without prior assistant text needs no leading separator.
            }
            appendToolCallXml(msg.toolCalls[tcIdx], out);
        }
        out.append("<|im_end|>\n");
    }

    /// @brief Appends one Qwen3.5 conversation message onto `out` (`REQ-009`, `REQ-013-01`).
    /// @param[in] msgs Full message slice.
    /// @param[in] idx Index of the message to render.
    /// @param[in] numSys Count of consumed leading system messages.
    /// @param[in,out] out Destination prompt string.
    /// @throws std::bad_alloc if string allocation fails.
    void appendQwen35Message(
        const std::vector<ChatMessage>& msgs,
        std::size_t idx,
        std::size_t numSys,
        std::string& out)
    {
        const ChatMessage& msg = msgs[idx];
        if (msg.role == MessageRole::System) {
            return;
        }
        const std::string_view content = msg.contentIsNull ? std::string_view { } : trimWs(msg.content);
        if (msg.role == MessageRole::User) {
            out.append("<|im_start|>user\n");
            out.append(content);
            out.append("<|im_end|>\n");
            return;
        }
        if (msg.role == MessageRole::Assistant) {
            appendQwen35AssistantMessage(msg, content, out);
            return;
        }
        if (msg.role == MessageRole::Tool) {
            if (!((idx > numSys) && (msgs[idx - 1].role == MessageRole::Tool))) {
                out.append("<|im_start|>user");
            }
            out.append("\n<tool_response>\n");
            out.append(content);
            out.append("\n</tool_response>");
            if (!((idx + 1 < msgs.size()) && (msgs[idx + 1].role == MessageRole::Tool))) {
                out.append("<|im_end|>\n");
            }
        }
    }

    /// @brief Resolves OpenAI/Qwen reasoning effort onto Qwen4's native labels (`REQ-016-01`).
    /// @param[in] request Chat completion request.
    /// @param[in] enableThinking Default toggle when `reasoningEffort` is absent.
    /// @return One of `"off"`, `"low"`, `"high"`, or `"xhigh"`.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view resolveQwen4Effort(
        const ChatCompletionRequest& request,
        bool enableThinking) noexcept
    {
        if (!request.reasoningEffort) {
            return enableThinking ? std::string_view { "high" } : std::string_view { "off" };
        }
        const std::string_view raw = *request.reasoningEffort;
        if ((raw == "none") || (raw == "off")) {
            return "off";
        }
        if ((raw == "minimal") || (raw == "low")) {
            return "low";
        }
        if (raw == "xhigh") {
            return "xhigh";
        }
        return "high";
    }

    /// @brief Appends Qwen4 tool definitions to the system block (`REQ-013-01`, `REQ-019-01`).
    /// @param[in] request Chat completion request holding tools and tool choice.
    /// @param[in,out] out Destination prompt string.
    /// @throws std::bad_alloc if string allocation fails.
    void appendQwen4ToolsSection(const ChatCompletionRequest& request, std::string& out)
    {
        out.append("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const ToolDefinition& tool : request.tools) {
            if (!tool.rawJson.empty()) {
                out.append(tool.rawJson);
                out.push_back('\n');
            }
        }
        out.append("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                   "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                   "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        if (request.toolChoiceMode == ToolChoiceMode::Required) {
            out.append("\n\nYou must call at least one tool in your reply.");
        } else if ((request.toolChoiceMode == ToolChoiceMode::Function) && request.forcedToolName.has_value()) {
            out.append("\n\nYou must call the function '");
            out.append(*request.forcedToolName);
            out.append("' in your reply.");
        } else {
            // Auto/none tool choice emits no extra mandatory-call directive.
        }
    }

    /// @brief Appends one Qwen4 message preserving non-assistant whitespace (`REQ-013-01`, `REQ-019-01`).
    /// @param[in] msg Message to render.
    /// @param[in,out] out Destination prompt string.
    /// @throws std::bad_alloc if string allocation fails.
    void appendQwen4Message(const ChatMessage& msg, std::string& out)
    {
        const std::string_view rawContent = msg.contentIsNull ? std::string_view { } : std::string_view(msg.content);
        if (msg.role == MessageRole::System) {
            out.append("<|im_start|>system\n");
            out.append(rawContent);
            out.append("<|im_end|>\n");
            return;
        }
        if (msg.role == MessageRole::User) {
            out.append("<|im_start|>user\n");
            out.append(rawContent);
            out.append("<|im_end|>\n");
            return;
        }
        if (msg.role == MessageRole::Assistant) {
            out.append("<|im_start|>assistant\n<think>");
            if (msg.reasoningContent) {
                out.append(trimWs(*msg.reasoningContent));
            }
            out.append("</think>");
            out.append(trimWs(rawContent));
            for (const ToolCall& tc : msg.toolCalls) {
                appendToolCallXml(tc, out);
            }
            out.append("<|im_end|>\n");
            return;
        }
        if (msg.role == MessageRole::Tool) {
            out.append("<|im_start|>tool\n");
            out.append(rawContent);
            out.append("\n<|im_end|>\n");
        }
    }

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

FormattedChatPrompt formatQwen4ChatPrompt(const ChatCompletionRequest& request, bool enableThinking)
{
    FormattedChatPrompt result;
    std::string& out              = result.fullPrompt;
    const std::string_view effort = resolveQwen4Effort(request, enableThinking);
    const bool toolsActive        = !request.tools.empty() && (request.toolChoiceMode != ToolChoiceMode::None);

    out.append("<|im_start|>system\nReasoning effort is set to ");
    out.append(effort);
    out.push_back('.');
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

    /// @brief Advances `StreamingThinkingParser` out of `InThinking` when `</think>` appears (`REQ-016-03`).
    /// @param[in] rem Remaining pending slice.
    /// @param[in,out] pending Full pending buffer.
    /// @param[in,out] cursor Cursor into `pending`.
    /// @param[in,out] thinkingEnded Set to `true` when `</think>` is consumed.
    /// @param[in,out] events Output token events.
    /// @return `true` if `</think>` was found and caller should continue loop.
    /// @throws std::bad_alloc if appending events fails.
    [[nodiscard]] bool consumeInThinking(
        std::string_view rem,
        std::string& pending,
        std::size_t& cursor,
        bool& thinkingEnded,
        std::vector<TokenEvent>& events)
    {
        const std::size_t closePos = rem.find(closeThinkTag);
        if (closePos != std::string_view::npos) {
            if (closePos > 0) {
                events.push_back(TokenEvent { .text = std::string(rem.substr(0, closePos)), .isReasoning = true });
            }
            cursor += closePos + closeThinkTag.size();
            thinkingEnded = true;
            return true;
        }
        const std::size_t emitLen = rem.size() - trailingPrefixMatchLen(rem, closeThinkTag);
        if (emitLen > 0) {
            events.push_back(TokenEvent { .text = std::string(rem.substr(0, emitLen)), .isReasoning = true });
        }
        pending.erase(0, cursor + emitLen);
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

    /// @brief Runs one state-machine step inside `StreamingThinkingParser::feed` (`REQ-016-03`).
    /// @param[in] rem Remaining text view.
    /// @param[in,out] pending Full pending buffer.
    /// @brief Bundled mutable state for `stepThinkingPhase` (`REQ-016-02`, `CC-002`).
    struct ThinkingStepState {
        std::string& pending; ///< Buffered prefix awaiting tag resolution.
        std::size_t& cursor; ///< Cursor offset into `pending`.
        std::uint8_t& phaseCode; ///< Phase encoded as `0..4`.
        bool& thinkingEnded; ///< Set to `true` when `</think>` is consumed.
        std::vector<TokenEvent>& events; ///< Output token events.
    };

    /// @brief Advances one step of the streaming thinking parser state machine (`REQ-016-02`).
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
            if (!consumeInThinking(rem, state.pending, state.cursor, state.thinkingEnded, state.events)) {
                return false;
            }
            state.phaseCode = 3U;
            return true;
        }
        if ((static_cast<int>(state.phaseCode) == 1) || (static_cast<int>(state.phaseCode) == 3)) {
            if (finishedEdgeWs(state.pending, state.cursor)) {
                state.phaseCode = static_cast<unsigned char>((static_cast<int>(state.phaseCode) == 1) ? 2U : 4U);
            }
            return true;
        }
        state.events.push_back(TokenEvent { .text = std::string(rem), .isReasoning = false });
        state.pending.clear();
        return false;
    }

} // namespace

std::vector<TokenEvent> StreamingThinkingParser::feed(std::string_view piece)
{
    std::vector<TokenEvent> events;
    if (piece.empty()) {
        return events;
    }
    if (m_phase == Phase::Content) {
        events.push_back(TokenEvent { .text = std::string(piece), .isReasoning = false });
        return events;
    }
    m_pending.append(piece);
    std::size_t cursor     = 0;
    std::uint8_t phaseCode = static_cast<std::uint8_t>(m_phase);
    ThinkingStepState stepState { m_pending, cursor, phaseCode, m_thinkingEnded, events };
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
        events.push_back(TokenEvent { .text = std::move(m_pending), .isReasoning = true });
    } else if ((m_phase == Phase::DetectOpen) || (m_phase == Phase::Content)) {
        events.push_back(TokenEvent { .text = std::move(m_pending), .isReasoning = false });
    } else {
        // DetectClose/Done states do not carry unemitted pending text.
    }
    this->m_pending.clear();
    return events;
}

} // namespace herald::types
