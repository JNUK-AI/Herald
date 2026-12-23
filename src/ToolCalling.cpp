// REQ-006-01, REQ-009, REQ-013-01.
#include "herald/ToolCalling.hpp"

#include "json/Parser.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace Herald {

namespace {

    /// @brief Opening tag delimiting a Qwen3.5 tool invocation block (`REQ-013-01`).
    constexpr std::string_view openToolTag { "<tool_call>" };

    /// @brief Closing tag delimiting a Qwen3.5 tool invocation block (`REQ-013-01`).
    constexpr std::string_view closeToolTag { "</tool_call>" };

    /// @brief Trims leading and trailing ASCII whitespace.
    /// @param[in] sv Input string view.
    /// @return Trimmed view.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view trimWs(std::string_view sv) noexcept
    {
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
            sv.remove_prefix(1);
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
            sv.remove_suffix(1);
        return sv;
    }

    /// @brief Strips at most one leading and one trailing newline from an XML parameter body.
    /// @param[in] sv Raw slice between `<parameter=name>` and `</parameter>`.
    /// @return Unwrapped parameter text.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view stripEdgeNewlines(std::string_view sv) noexcept
    {
        if (!sv.empty() && sv.front() == '\r')
            sv.remove_prefix(1);
        if (!sv.empty() && sv.front() == '\n')
            sv.remove_prefix(1);
        if (!sv.empty() && sv.back() == '\n')
            sv.remove_suffix(1);
        if (!sv.empty() && sv.back() == '\r')
            sv.remove_suffix(1);
        return sv;
    }

    /// @brief Looks up a declared `ToolDefinition` by function name.
    /// @param[in] tools Declared tool list.
    /// @param[in] name Function name to locate.
    /// @return Pointer to matching `ToolDefinition`, or `nullptr`.
    /// @throws None (noexcept).
    [[nodiscard]] const ToolDefinition* findTool(std::span<const ToolDefinition> tools, std::string_view name) noexcept
    {
        for (const auto& t : tools) {
            if (t.function.name == name)
                return &t;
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
            if (buf.substr(buf.size() - len) == tag.substr(0, len))
                return len;
        }
        return 0;
    }

    /// @brief Converts a raw Qwen3.5 XML parameter value into a typed `Json::Value` (`REQ-013-01`).
    /// @param[in] rawValue Unwrapped parameter text.
    /// @param[in] declaredType Optional JSON Schema `type` string from `tools[].function.parameters`.
    /// @return Typed `Json::Value` (keeps string when `declaredType == "string"`).
    /// @throws std::bad_alloc if string or JSON allocation fails.
    [[nodiscard]] Json::Value convertParamValue(std::string_view rawValue, std::string_view declaredType)
    {
        if (declaredType == "string")
            return Json::Value(std::string(rawValue));
        const std::string_view trimmed = trimWs(rawValue);
        if (!trimmed.empty()) {
            if (auto parsed = Json::parse(trimmed); parsed.has_value())
                return std::move(*parsed);
        }
        return Json::Value(std::string(rawValue));
    }

    /// @brief Renders an assistant `ToolCall` back into Qwen3.5 XML format for multi-turn replay (`REQ-013-01`).
    /// @param[in] call Structured tool call to serialize.
    /// @param[in,out] out Destination prompt string.
    /// @throws std::bad_alloc if string or JSON allocation fails.
    void appendToolCallXml(const ToolCall& call, std::string& out)
    {
        out.append("<tool_call>\n<function=");
        out.append(call.function.name);
        out.append(">\n");
        if (auto args = Json::parse(call.function.arguments); args && args->isObject()) {
            for (const auto& [key, val] : args->asObject()) {
                out.append("<parameter=");
                out.append(key);
                out.append(">\n");
                if (val.isString()) {
                    out.append(val.asString());
                } else if (auto ser = Json::serialize(val); ser) {
                    out.append(*ser);
                }
                out.append("\n</parameter>\n");
            }
        }
        out.append("</function>\n</tool_call>");
    }

} // namespace

FormattedChatPrompt formatQwen35ChatPrompt(
    const ChatCompletionRequest& request,
    bool enableThinking)
{
    FormattedChatPrompt result;
    std::string& out = result.fullPrompt;
    const auto& msgs = request.messages;
    const bool toolsActive = !request.tools.empty() && request.toolChoiceMode != ToolChoiceMode::None;

    // Merge up to 2 leading system messages matching Qwen3.5 tokenizer.chat_template.
    std::size_t numSys = 0;
    std::string mergedSystem;
    if (!msgs.empty() && msgs[0].role == MessageRole::System) {
        mergedSystem = std::string(trimWs(msgs[0].content));
        numSys = 1;
        if (msgs.size() > 1 && msgs[1].role == MessageRole::System) {
            const std::string_view second = trimWs(msgs[1].content);
            if (!second.empty()) {
                if (!mergedSystem.empty())
                    mergedSystem.push_back('\n');
                mergedSystem.append(second);
            }
            numSys = 2;
        }
    }

    if (!toolsActive && request.responseFormat.type == ResponseFormatType::JsonSchema && request.responseFormat.schemaJson) {
        if (!mergedSystem.empty())
            mergedSystem.append("\n\n");
        mergedSystem.append("Respond ONLY with valid JSON conforming to the following JSON Schema:\n");
        mergedSystem.append(*request.responseFormat.schemaJson);
    }

    if (toolsActive) {
        out.append("<|im_start|>system\n");
        out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (const auto& tool : request.tools) {
            out.push_back('\n');
            out.append(tool.rawJson);
        }
        out.append("\n</tools>");
        out.append(
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n"
            "<function=example_function_name>\n"
            "<parameter=example_parameter_1>\n"
            "value_1\n"
            "</parameter>\n"
            "<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\n"
            "that can span\n"
            "multiple lines\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n\n"
            "<IMPORTANT>\n"
            "Reminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n");
        if (request.toolChoiceMode == ToolChoiceMode::Required) {
            out.append("- You MUST call one of the provided functions in your reply.\n");
        } else if (request.toolChoiceMode == ToolChoiceMode::Function && request.forcedToolName) {
            out.append("- You MUST call the function '");
            out.append(*request.forcedToolName);
            out.append("' in your reply.\n");
        }
        out.append("</IMPORTANT>");
        if (!mergedSystem.empty()) {
            out.append("\n\n");
            out.append(mergedSystem);
        }
        out.append("<|im_end|>\n");
        result.systemPrefixChars = out.size();
    } else if (!mergedSystem.empty()) {
        out.append("<|im_start|>system\n");
        out.append(mergedSystem);
        out.append("<|im_end|>\n");
        result.systemPrefixChars = out.size();
    }

    for (std::size_t i = numSys; i < msgs.size(); ++i) {
        const auto& msg = msgs[i];
        if (msg.role == MessageRole::System)
            continue;
        const std::string_view content = msg.contentIsNull ? std::string_view { } : trimWs(msg.content);

        if (msg.role == MessageRole::User) {
            out.append("<|im_start|>user\n");
            out.append(content);
            out.append("<|im_end|>\n");
        } else if (msg.role == MessageRole::Assistant) {
            out.append("<|im_start|>assistant\n");
            out.append(content);
            for (std::size_t tcIdx = 0; tcIdx < msg.toolCalls.size(); ++tcIdx) {
                if (tcIdx == 0) {
                    if (!content.empty())
                        out.append("\n\n");
                } else {
                    out.push_back('\n');
                }
                appendToolCallXml(msg.toolCalls[tcIdx], out);
            }
            out.append("<|im_end|>\n");
        } else if (msg.role == MessageRole::Tool) {
            // Group consecutive role="tool" messages into a single user turn matching Qwen3.5's template.
            const bool prevIsTool = (i > numSys && msgs[i - 1].role == MessageRole::Tool);
            const bool nextIsTool = (i + 1 < msgs.size() && msgs[i + 1].role == MessageRole::Tool);
            if (!prevIsTool)
                out.append("<|im_start|>user");
            out.append("\n<tool_response>\n");
            out.append(content);
            out.append("\n</tool_response>");
            if (!nextIsTool)
                out.append("<|im_end|>\n");
        }
    }

    result.historyPrefixChars = out.size();
    result.startsInThinking = enableThinking;
    if (enableThinking)
        out.append("<|im_start|>assistant\n<think>\n");
    else
        out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return result;
}

FormattedChatPrompt formatQwen4ChatPrompt(
    const ChatCompletionRequest& request,
    bool enableThinking)
{
    FormattedChatPrompt result;
    std::string& out = result.fullPrompt;

    // Map OpenAI/Qwen reasoning_effort values onto Qwen4's supported labels: off, low, high, xhigh.
    std::string_view effort = enableThinking ? std::string_view { "high" } : std::string_view { "off" };
    if (request.reasoningEffort) {
        const std::string_view raw = *request.reasoningEffort;
        if (raw == "none" || raw == "off")
            effort = "off";
        else if (raw == "minimal" || raw == "low")
            effort = "low";
        else if (raw == "xhigh")
            effort = "xhigh";
        else
            effort = "high";
    }

    const bool toolsActive = !request.tools.empty() && request.toolChoiceMode != ToolChoiceMode::None;

    out.append("<|im_start|>system\nReasoning effort is set to ");
    out.append(effort);
    out.push_back('.');
    if (toolsActive) {
        out.append("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const auto& tool : request.tools) {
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
        } else if (request.toolChoiceMode == ToolChoiceMode::Function && request.forcedToolName) {
            out.append("\n\nYou must call the function '");
            out.append(*request.forcedToolName);
            out.append("' in your reply.");
        }
    }
    out.append("<|im_end|>\n");
    result.systemPrefixChars = out.size();

    for (const auto& msg : request.messages) {
        // Match Qwen4's tokenizer.chat_template: preserve system/user/tool content verbatim
        // (including leading indentation and trailing newlines), trimming only assistant turns.
        const std::string_view rawContent = msg.contentIsNull ? std::string_view { } : std::string_view(msg.content);
        if (msg.role == MessageRole::System) {
            out.append("<|im_start|>system\n");
            out.append(rawContent);
            out.append("<|im_end|>\n");
        } else if (msg.role == MessageRole::User) {
            out.append("<|im_start|>user\n");
            out.append(rawContent);
            out.append("<|im_end|>\n");
        } else if (msg.role == MessageRole::Assistant) {
            out.append("<|im_start|>assistant\n<think>");
            if (msg.reasoningContent)
                out.append(trimWs(*msg.reasoningContent));
            out.append("</think>");
            out.append(trimWs(rawContent));
            for (const auto& tc : msg.toolCalls)
                appendToolCallXml(tc, out);
            out.append("<|im_end|>\n");
        } else if (msg.role == MessageRole::Tool) {
            out.append("<|im_start|>tool\n");
            out.append(rawContent);
            out.append("\n<|im_end|>\n");
        }
    }

    result.historyPrefixChars = out.size();
    result.startsInThinking = (effort != "off");
    out.append("<|im_start|>assistant\n<think>");
    if (effort == "off")
        out.append("</think>");
    return result;
}

std::optional<ToolCall> parseToolCallBlock(
    std::string_view blockBody,
    std::span<const ToolDefinition> tools,
    std::string callId)
{
    const std::string_view trimmed = trimWs(blockBody);
    if (trimmed.empty())
        return std::nullopt;

    // 1. Primary Qwen3.5 XML format: <function=NAME> <parameter=KEY>VAL</parameter> </function>.
    constexpr std::string_view fnOpen { "<function=" };
    constexpr std::string_view fnClose { "</function>" };
    if (const std::size_t fnStart = trimmed.find(fnOpen); fnStart != std::string_view::npos) {
        const std::size_t nameStart = fnStart + fnOpen.size();
        const std::size_t nameEnd = trimmed.find('>', nameStart);
        if (nameEnd == std::string_view::npos)
            return std::nullopt;
        const std::string_view fnName = trimWs(trimmed.substr(nameStart, nameEnd - nameStart));
        if (fnName.empty())
            return std::nullopt;

        const std::size_t fnBodyStart = nameEnd + 1;
        const std::size_t fnBodyEnd = trimmed.find(fnClose, fnBodyStart);
        const std::string_view fnBody = (fnBodyEnd != std::string_view::npos)
            ? trimmed.substr(fnBodyStart, fnBodyEnd - fnBodyStart)
            : trimmed.substr(fnBodyStart);

        const ToolDefinition* toolDef = findTool(tools, fnName);
        Json::Value::Object argsObj;

        constexpr std::string_view paramOpen { "<parameter=" };
        constexpr std::string_view paramClose { "</parameter>" };
        std::size_t cursor = 0;
        while (true) {
            const std::size_t pStart = fnBody.find(paramOpen, cursor);
            if (pStart == std::string_view::npos)
                break;
            const std::size_t pNameStart = pStart + paramOpen.size();
            const std::size_t pNameEnd = fnBody.find('>', pNameStart);
            if (pNameEnd == std::string_view::npos)
                return std::nullopt;
            const std::string_view pName = trimWs(fnBody.substr(pNameStart, pNameEnd - pNameStart));
            if (pName.empty())
                return std::nullopt;
            const std::size_t pValStart = pNameEnd + 1;
            const std::size_t pValEnd = fnBody.find(paramClose, pValStart);
            if (pValEnd == std::string_view::npos)
                return std::nullopt;
            const std::string_view rawVal = stripEdgeNewlines(fnBody.substr(pValStart, pValEnd - pValStart));
            std::string_view declaredType;
            if (toolDef) {
                if (const auto it = toolDef->function.parameterTypes.find(std::string(pName));
                    it != toolDef->function.parameterTypes.end()) {
                    declaredType = it->second;
                }
            }
            argsObj.emplace_back(std::string(pName), convertParamValue(rawVal, declaredType));
            cursor = pValEnd + paramClose.size();
        }

        const auto serialized = Json::serialize(Json::Value(std::move(argsObj)));
        if (!serialized)
            return std::nullopt;

        return ToolCall {
            .id = std::move(callId),
            .type = "function",
            .function = ToolCallFunction {
                .name = std::string(fnName),
                .arguments = *serialized }
        };
    }

    // 2. Fallback JSON format: {"name": "...", "arguments": {...}|"..."}.
    if (auto parsed = Json::parse(trimmed); parsed && parsed->isObject()) {
        const auto* nameNode = parsed->find("name");
        if (!nameNode || !nameNode->isString() || nameNode->asString().empty())
            return std::nullopt;
        std::string argsStr = "{}";
        if (const auto* argsNode = parsed->find("arguments")) {
            if (argsNode->isString()) {
                argsStr = argsNode->asString();
            } else if (auto ser = Json::serialize(*argsNode); ser) {
                argsStr = *ser;
            }
        }
        return ToolCall {
            .id = std::move(callId),
            .type = "function",
            .function = ToolCallFunction {
                .name = nameNode->asString(),
                .arguments = std::move(argsStr) }
        };
    }

    return std::nullopt;
}

namespace {

    /// @brief Reports whether `sv` resembles structured tool-call markup rather than plain text (`REQ-013-01`).
    /// @param[in] sv Raw slice inside an unclosed or unparseable `<tool_call>` block.
    /// @return `true` when `sv` is empty, starts with XML/JSON tool delimiters, or is a prefix of them.
    /// @throws None (noexcept).
    [[nodiscard]] bool looksLikeToolMarkup(std::string_view sv) noexcept
    {
        constexpr std::string_view fnOpen { "<function=" };
        constexpr std::string_view paramOpen { "<parameter=" };
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
            sv.remove_prefix(1);
        if (sv.empty())
            return true;
        if (sv.starts_with(fnOpen) || sv.starts_with(paramOpen) || sv.starts_with(openToolTag) || sv.starts_with('{'))
            return true;
        if (fnOpen.starts_with(sv) || openToolTag.starts_with(sv))
            return true;
        return false;
    }

    /// @brief Finds an embedded `<tool_call>` followed by optional whitespace and `<function=` (`REQ-013-01`).
    /// @details Distinguishes an abandoned/restarted tool-call block from literal `"<tool_call>"`
    ///          strings appearing inside shell commands or quoted parameter values.
    /// @param[in] slice Substring to scan for a restarted `<tool_call>` header.
    /// @return Byte offset of the restarted `openToolTag` within `slice`, or `std::string_view::npos`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t findRestartedToolCall(std::string_view slice) noexcept
    {
        constexpr std::string_view fnOpen { "<function=" };
        std::size_t pos = 0;
        while (pos < slice.size()) {
            const std::size_t hit = slice.find(openToolTag, pos);
            if (hit == std::string_view::npos)
                return std::string_view::npos;
            std::size_t after = hit + openToolTag.size();
            while (after < slice.size()
                && (slice[after] == ' ' || slice[after] == '\t' || slice[after] == '\r' || slice[after] == '\n')) {
                ++after;
            }
            if (slice.substr(after).starts_with(fnOpen))
                return hit;
            pos = hit + openToolTag.size();
        }
        return std::string_view::npos;
    }

    /// @brief Extracts one or more structured `ToolCall`s from a `<tool_call>` body (`REQ-013-01`).
    /// @details Recovers from abandoned/restarted `<tool_call><function=` prefixes and supports
    ///          multiple `<function=...>` blocks. When `requireClosedFunction` is `true` (at EOF or
    ///          when splitting consecutive unclosed blocks), skips incomplete `<function=` entries
    ///          lacking `</function>`.
    /// @param[in] blockBody Inner text following `<tool_call>`.
    /// @param[in] tools Declared tool definitions for parameter typing.
    /// @param[in] requireClosedFunction `true` to require `</function>` before emitting an XML call.
    /// @param[in,out] emittedCalls Running call counter incremented for each emitted `ToolCall`.
    /// @param[in] idPrefix Request-unique prefix used to synthesize `ToolCall::id`.
    /// @return Extracted structured `ToolCall`s in emission order.
    /// @throws std::bad_alloc if constructing IDs or parsed JSON values fails.
    [[nodiscard]] std::vector<ToolCall> extractToolCallsFromBody(
        std::string_view blockBody,
        std::span<const ToolDefinition> tools,
        bool requireClosedFunction,
        std::size_t& emittedCalls,
        std::string_view idPrefix)
    {
        constexpr std::string_view fnOpen { "<function=" };
        constexpr std::string_view fnClose { "</function>" };
        std::vector<ToolCall> calls;

        if (blockBody.find(fnOpen) != std::string_view::npos) {
            std::size_t cursor = 0;
            while (cursor < blockBody.size()) {
                const std::size_t fnStart = blockBody.find(fnOpen, cursor);
                if (fnStart == std::string_view::npos)
                    break;
                const std::size_t nameEnd = blockBody.find('>', fnStart + fnOpen.size());
                if (nameEnd == std::string_view::npos)
                    break;
                const std::size_t bodyStart = nameEnd + 1;
                const std::size_t fnClosePos = blockBody.find(fnClose, bodyStart);
                if (fnClosePos == std::string_view::npos) {
                    if (requireClosedFunction)
                        break;
                    if (const std::size_t rel = findRestartedToolCall(blockBody.substr(bodyStart));
                        rel != std::string_view::npos) {
                        cursor = bodyStart + rel + openToolTag.size();
                        continue;
                    }
                    std::string callId = "call_";
                    callId.append(idPrefix);
                    callId.push_back('_');
                    callId.append(std::to_string(emittedCalls));
                    if (auto call = parseToolCallBlock(blockBody.substr(fnStart), tools, std::move(callId))) {
                        ++emittedCalls;
                        calls.push_back(std::move(*call));
                    }
                    break;
                }

                // If an inner <tool_call><function= appears before </function>, the outer block was abandoned.
                if (const std::size_t rel = findRestartedToolCall(blockBody.substr(bodyStart, fnClosePos - bodyStart));
                    rel != std::string_view::npos) {
                    cursor = bodyStart + rel + openToolTag.size();
                    continue;
                }

                const std::size_t fnEnd = fnClosePos + fnClose.size();
                std::string callId = "call_";
                callId.append(idPrefix);
                callId.push_back('_');
                callId.append(std::to_string(emittedCalls));
                if (auto call = parseToolCallBlock(blockBody.substr(fnStart, fnEnd - fnStart), tools, std::move(callId))) {
                    ++emittedCalls;
                    calls.push_back(std::move(*call));
                }
                cursor = fnEnd;
            }
            return calls;
        }

        std::string callId = "call_";
        callId.append(idPrefix);
        callId.push_back('_');
        callId.append(std::to_string(emittedCalls));
        if (auto call = parseToolCallBlock(blockBody, tools, std::move(callId))) {
            ++emittedCalls;
            calls.push_back(std::move(*call));
        }
        return calls;
    }

} // namespace

StreamingToolCallParser::StreamingToolCallParser(
    std::span<const ToolDefinition> tools,
    std::string idPrefix)
    : m_tools(tools)
    , m_idPrefix(std::move(idPrefix))
{
}

std::vector<TokenEvent> StreamingToolCallParser::feed(std::string_view text)
{
    std::vector<TokenEvent> events;
    if (text.empty())
        return events;
    m_buffer.append(text);

    while (!m_buffer.empty()) {
        if (!m_inToolCall) {
            const std::size_t openPos = m_buffer.find(openToolTag);
            if (openPos != std::string::npos) {
                if (openPos > 0)
                    events.push_back(TokenEvent { .text = m_buffer.substr(0, openPos) });
                m_buffer.erase(0, openPos + openToolTag.size());
                m_inToolCall = true;
                continue;
            }
            const std::size_t hold = partialTagSuffixLen(m_buffer, openToolTag);
            const std::size_t emitLen = m_buffer.size() - hold;
            if (emitLen > 0) {
                events.push_back(TokenEvent { .text = m_buffer.substr(0, emitLen) });
                m_buffer.erase(0, emitLen);
            }
            break;
        }

        const std::size_t closePos = m_buffer.find(closeToolTag);
        constexpr std::string_view fnClose { "</function>" };
        const std::size_t fnClosePos = m_buffer.find(fnClose);
        if (fnClosePos != std::string::npos && (closePos == std::string::npos || fnClosePos < closePos)) {
            const std::size_t fnCloseEnd = fnClosePos + fnClose.size();
            const std::size_t relRestart = findRestartedToolCall(m_buffer.substr(fnCloseEnd));
            if (relRestart != std::string::npos) {
                const std::size_t nextOpen = fnCloseEnd + relRestart;
                if (closePos == std::string::npos || nextOpen < closePos) {
                    // Consecutive <tool_call> where the first omitted </tool_call>.
                    auto calls = extractToolCallsFromBody(
                        std::string_view(m_buffer).substr(0, fnCloseEnd),
                        m_tools,
                        true,
                        m_emittedCalls,
                        m_idPrefix);
                    for (auto& call : calls)
                        events.push_back(TokenEvent { .text = { }, .toolCall = std::move(call) });
                    m_buffer.erase(0, nextOpen + openToolTag.size());
                    m_inToolCall = true;
                    continue;
                }
            }
        }

        if (closePos == std::string::npos)
            break;

        const std::string body = m_buffer.substr(0, closePos);
        m_buffer.erase(0, closePos + closeToolTag.size());
        m_inToolCall = false;

        auto calls = extractToolCallsFromBody(body, m_tools, false, m_emittedCalls, m_idPrefix);
        if (!calls.empty()) {
            for (auto& call : calls)
                events.push_back(TokenEvent { .text = { }, .toolCall = std::move(call) });
        } else if (!looksLikeToolMarkup(body)) {
            // Preserve non-tool text rather than silently dropping ordinary output.
            std::string raw;
            raw.append(openToolTag);
            raw.append(body);
            raw.append(closeToolTag);
            events.push_back(TokenEvent { .text = std::move(raw) });
        }
    }

    return events;
}

std::vector<TokenEvent> StreamingToolCallParser::flush()
{
    std::vector<TokenEvent> events;
    if (m_buffer.empty())
        return events;
    if (m_inToolCall) {
        auto calls = extractToolCallsFromBody(m_buffer, m_tools, true, m_emittedCalls, m_idPrefix);
        if (!calls.empty()) {
            for (auto& call : calls)
                events.push_back(TokenEvent { .text = { }, .toolCall = std::move(call) });
        } else if (!looksLikeToolMarkup(m_buffer)) {
            std::string raw;
            raw.append(openToolTag);
            raw.append(m_buffer);
            events.push_back(TokenEvent { .text = std::move(raw) });
        }
        m_inToolCall = false;
    } else {
        events.push_back(TokenEvent { .text = std::move(m_buffer) });
    }
    m_buffer.clear();
    return events;
}

namespace {

    constexpr std::string_view openThinkTag { "<think>" };
    constexpr std::string_view closeThinkTag { "</think>" };

    /// @brief Returns the length of the longest proper suffix of `text` that is a prefix of `tag`.
    /// @param[in] text Input text accumulated so far.
    /// @param[in] tag Target delimiter tag (`"<think>"` or `"</think>"`).
    /// @return Matching suffix length in `[0, tag.size() - 1]`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t trailingPrefixMatchLen(std::string_view text, std::string_view tag) noexcept
    {
        const std::size_t maxCheck = std::min(text.size(), tag.size() - 1);
        for (std::size_t len = maxCheck; len > 0; --len) {
            if (tag.starts_with(text.substr(text.size() - len)))
                return len;
        }
        return 0;
    }

} // namespace

StreamingThinkingParser::StreamingThinkingParser(bool startInThinking) noexcept
    : m_phase(startInThinking ? Phase::InThinking : Phase::DetectOpen)
    , m_thinkingEnded(false)
{
}

std::vector<TokenEvent> StreamingThinkingParser::feed(std::string_view piece)
{
    std::vector<TokenEvent> events;
    if (piece.empty())
        return events;

    if (m_phase == Phase::Content) {
        events.push_back(TokenEvent { .text = std::string(piece), .isReasoning = false });
        return events;
    }

    m_pending.append(piece);
    std::size_t cursor = 0;

    while (cursor < m_pending.size()) {
        const std::string_view rem(m_pending.data() + cursor, m_pending.size() - cursor);
        switch (m_phase) {
        case Phase::DetectOpen: {
            if (rem.starts_with(openThinkTag)) {
                cursor += openThinkTag.size();
                m_phase = Phase::AfterOpenWs;
                continue;
            }
            if (openThinkTag.starts_with(rem)) {
                // Keep buffering partial "<think>" prefix.
                m_pending.erase(0, cursor);
                return events;
            }
            m_phase = Phase::Content;
            events.push_back(TokenEvent { .text = std::string(rem), .isReasoning = false });
            m_pending.clear();
            return events;
        }
        case Phase::AfterOpenWs: {
            while (cursor < m_pending.size() && (m_pending[cursor] == '\r' || m_pending[cursor] == '\n'))
                ++cursor;
            if (cursor < m_pending.size())
                m_phase = Phase::InThinking;
            continue;
        }
        case Phase::InThinking: {
            if (const std::size_t closePos = rem.find(closeThinkTag); closePos != std::string_view::npos) {
                if (closePos > 0)
                    events.push_back(TokenEvent { .text = std::string(rem.substr(0, closePos)), .isReasoning = true });
                cursor += closePos + closeThinkTag.size();
                m_thinkingEnded = true;
                m_phase = Phase::AfterThinkWs;
                continue;
            }
            const std::size_t keep = trailingPrefixMatchLen(rem, closeThinkTag);
            const std::size_t emitLen = rem.size() - keep;
            if (emitLen > 0)
                events.push_back(TokenEvent { .text = std::string(rem.substr(0, emitLen)), .isReasoning = true });
            cursor += emitLen;
            m_pending.erase(0, cursor);
            return events;
        }
        case Phase::AfterThinkWs: {
            while (cursor < m_pending.size() && (m_pending[cursor] == '\r' || m_pending[cursor] == '\n'))
                ++cursor;
            if (cursor < m_pending.size())
                m_phase = Phase::Content;
            continue;
        }
        case Phase::Content: {
            events.push_back(TokenEvent { .text = std::string(rem), .isReasoning = false });
            m_pending.clear();
            return events;
        }
        }
    }

    m_pending.clear();
    return events;
}

std::vector<TokenEvent> StreamingThinkingParser::flush()
{
    std::vector<TokenEvent> events;
    if (m_pending.empty())
        return events;
    if (m_phase == Phase::InThinking) {
        events.push_back(TokenEvent { .text = std::move(m_pending), .isReasoning = true });
    } else if (m_phase == Phase::DetectOpen || m_phase == Phase::Content) {
        events.push_back(TokenEvent { .text = std::move(m_pending), .isReasoning = false });
    }
    m_pending.clear();
    return events;
}

} // namespace Herald
