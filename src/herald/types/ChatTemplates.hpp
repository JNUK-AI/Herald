#pragma once

// REQ-006-01, REQ-009, REQ-013-01, REQ-016-01, REQ-019-42.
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

/// @brief Opening tag delimiting a Qwen3.5 tool invocation block (`REQ-013-01`).
inline constexpr std::string_view openToolTag { "<tool_call>" };

/// @brief Closing tag delimiting a Qwen3.5 tool invocation block (`REQ-013-01`).
inline constexpr std::string_view closeToolTag { "</tool_call>" };

/// @brief Opening function tag inside an XML tool call block (`REQ-013-01`).
inline constexpr std::string_view fnOpenTag { "<function=" };

/// @brief Closing function tag inside an XML tool call block (`REQ-013-01`).
inline constexpr std::string_view fnCloseTag { "</function>" };

/// @brief Opening parameter tag inside an XML tool call block (`REQ-013-01`).
inline constexpr std::string_view paramOpenTag { "<parameter=" };

/// @brief Closing parameter tag inside an XML tool call block (`REQ-013-01`).
inline constexpr std::string_view paramCloseTag { "</parameter>" };

/// @brief Opening reasoning tag delimiting Qwen think blocks (`REQ-016-01`).
inline constexpr std::string_view openThinkTag { "<think>" };

/// @brief Closing reasoning tag delimiting Qwen think blocks (`REQ-016-01`).
inline constexpr std::string_view closeThinkTag { "</think>" };

/// @brief Reports whether `ch` is ASCII horizontal or vertical whitespace.
/// @param[in] ch Character to inspect.
/// @return `true` for space, tab, CR, or LF.
/// @throws None (noexcept).
/// @satisfies REQ-013-01
[[nodiscard]] inline bool isAsciiWs(char ch) noexcept
{
    return (ch == ' ') || (ch == '\t') || (ch == '\r') || (ch == '\n');
}

/// @brief Trims leading and trailing ASCII whitespace.
/// @param[in] sv Input string view.
/// @return Trimmed view.
/// @throws None (noexcept).
/// @satisfies REQ-013-01
[[nodiscard]] inline std::string_view trimWs(std::string_view sv) noexcept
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
/// @satisfies REQ-013-01
[[nodiscard]] inline std::string_view stripEdgeNewlines(std::string_view sv) noexcept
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
/// @satisfies REQ-013-02
[[nodiscard]] inline const ToolDefinition* findTool(std::span<const ToolDefinition> tools, std::string_view name) noexcept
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
/// @satisfies REQ-013-01
[[nodiscard]] inline std::size_t partialTagSuffixLen(std::string_view buf, std::string_view tag) noexcept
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
/// @satisfies REQ-013-02
[[nodiscard]] inline json::Value convertParamValue(std::string_view rawValue, std::string_view declaredType)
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
/// @satisfies REQ-013-03
inline void appendToolCallXml(const ToolCall& call, std::string& out)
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
/// @satisfies REQ-013-04
[[nodiscard]] inline std::size_t mergeLeadingSystem(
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

/// @brief Appends the shared Qwen `# Tools` XML directive body onto `out` (`REQ-019-42`).
/// @param[in] request Chat completion request holding tools and tool choice.
/// @param[in,out] out Destination prompt string.
/// @throws std::bad_alloc if string allocation fails.
/// @satisfies REQ-019-42
inline void appendQwenToolsDirectiveBody(const ChatCompletionRequest& request, std::string& out)
{
    out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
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
}

/// @brief Appends Qwen3.5 tool-calling system preamble when tools are active (`REQ-013-01`).
/// @param[in] request Chat completion request holding tools and tool choice.
/// @param[in] mergedSystem Optional merged system text.
/// @param[in,out] out Destination prompt string.
/// @throws std::bad_alloc if string allocation fails.
/// @satisfies REQ-013-04
inline void appendQwen35ToolsSystem(
    const ChatCompletionRequest& request,
    std::string_view mergedSystem,
    std::string& out)
{
    out.append("<|im_start|>system\n");
    appendQwenToolsDirectiveBody(request, out);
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
/// @satisfies REQ-013-04
inline void appendQwen35AssistantMessage(const ChatMessage& msg, std::string_view content, std::string& out)
{
    out.append("<|im_start|>assistant\n");
    if (msg.reasoningContent.has_value()) {
        const std::string_view trimmedReasoning = trimWs(*msg.reasoningContent);
        if (!trimmedReasoning.empty()) {
            out.append("<think>\n");
            out.append(trimmedReasoning);
            out.append("\n</think>\n\n");
        }
    }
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
/// @satisfies REQ-013-04
inline void appendQwen35Message(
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
/// @satisfies REQ-013-05
[[nodiscard]] inline std::string_view resolveQwen4Effort(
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
/// @satisfies REQ-013-05
inline void appendQwen4ToolsSection(const ChatCompletionRequest& request, std::string& out)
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
/// @satisfies REQ-013-05
inline void appendQwen4Message(const ChatMessage& msg, std::string& out)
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

/// @brief Merges all leading system messages for Qwen3.8 ChatML prompts (`REQ-019-42`).
/// @param[in] msgs Conversation messages.
/// @param[out] mergedSystem Output newline-joined system text.
/// @return Count of leading system messages consumed.
/// @throws std::bad_alloc if string allocation fails.
/// @satisfies REQ-019-42
[[nodiscard]] inline std::size_t mergeAllLeadingSystem(
    const std::vector<ChatMessage>& msgs,
    std::string& mergedSystem)
{
    std::size_t count = 0;
    while ((count < msgs.size()) && (msgs[count].role == MessageRole::System)) {
        const std::string_view text = trimWs(msgs[count].content);
        if (!text.empty()) {
            if (!mergedSystem.empty()) {
                mergedSystem.push_back('\n');
            }
            mergedSystem.append(text);
        }
        ++count;
    }
    return count;
}

/// @brief Resolves Qwen3.8 thinking enablement and system instruction text (`REQ-019-42`).
/// @param[in] request Chat completion request.
/// @param[in] enableThinking Default toggle when `reasoningEffort` is absent.
/// @return Pair of `{startsInThinking, reasoningInstructionText}`.
/// @throws None (noexcept).
/// @satisfies REQ-019-42
[[nodiscard]] inline std::pair<bool, std::string_view> resolveQwen38Thinking(
    const ChatCompletionRequest& request,
    bool enableThinking) noexcept
{
    static constexpr std::string_view xhighInst {
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
    };
    static constexpr std::string_view lowInst {
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
    };
    if (request.responseFormat.strict || (request.enableThinking.has_value() && !*request.enableThinking)) {
        return { false, { } };
    }
    if (!request.reasoningEffort.has_value()) {
        return enableThinking ? std::pair<bool, std::string_view> { true, xhighInst } : std::pair<bool, std::string_view> { false, { } };
    }
    const std::string_view effort = *request.reasoningEffort;
    if ((effort == "off") || (effort == "none")) {
        return { false, { } };
    }
    if ((effort == "low") || (effort == "minimal")) {
        return { true, lowInst };
    }
    if (effort == "medium") {
        return { true, { } };
    }
    return { true, xhighInst };
}

/// @brief Emits Qwen3.8's single merged `<|im_start|>system` turn (`REQ-019-42`).
/// @param[in] request Chat completion request.
/// @param[in] reasoningInst Optional reasoning effort instruction sentence.
/// @param[in] mergedSystem Merged leading system text.
/// @param[in] toolsActive `true` when tool definitions are injected.
/// @param[in,out] out Destination prompt string.
/// @throws std::bad_alloc if string allocation fails.
/// @satisfies REQ-019-42
inline void appendQwen38SystemTurn(
    const ChatCompletionRequest& request,
    std::string_view reasoningInst,
    std::string_view mergedSystem,
    bool toolsActive,
    std::string& out)
{
    if (!toolsActive && reasoningInst.empty() && mergedSystem.empty()) {
        return;
    }
    out.append("<|im_start|>system\n");
    if (!reasoningInst.empty()) {
        out.append(reasoningInst);
        if (toolsActive || !mergedSystem.empty()) {
            out.append("\n\n");
        }
    }
    if (toolsActive) {
        appendQwenToolsDirectiveBody(request, out);
        if (!mergedSystem.empty()) {
            out.append("\n\n");
        }
    }
    out.append(mergedSystem);
    out.append("<|im_end|>\n");
}

/// @brief Appends one Qwen3.8 assistant message with `<think>\n...\n</think>\n\n` and XML tool calls (`REQ-019-42`).
/// @param[in] msg Assistant chat message.
/// @param[in] rawContent Trimmed message text.
/// @param[in,out] out Destination prompt string.
/// @throws std::bad_alloc if string allocation fails.
/// @satisfies REQ-019-42
inline void appendQwen38AssistantMessage(const ChatMessage& msg, std::string_view rawContent, std::string& out)
{
    std::string_view reasoning;
    std::string_view content = rawContent;
    if (msg.reasoningContent.has_value()) {
        reasoning = trimWs(*msg.reasoningContent);
    } else {
        const std::size_t closePos = content.find(closeThinkTag);
        if (closePos != std::string_view::npos) {
            std::string_view prefix   = content.substr(0, closePos);
            const std::size_t openPos = prefix.rfind(openThinkTag);
            if (openPos != std::string_view::npos) {
                prefix.remove_prefix(openPos + openThinkTag.size());
            }
            reasoning = trimWs(prefix);
            content   = trimWs(content.substr(closePos + closeThinkTag.size()));
        }
    }
    out.append("<|im_start|>assistant\n<think>\n");
    out.append(reasoning);
    out.append("\n</think>\n\n");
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

/// @brief Appends one Qwen3.8 conversation message using `<tool_response>` user turns (`REQ-019-42`).
/// @param[in] msgs Full message slice.
/// @param[in] idx Index of the message to render.
/// @param[in] numSys Count of consumed leading system messages.
/// @param[in,out] out Destination prompt string.
/// @throws std::bad_alloc if string allocation fails.
/// @satisfies REQ-019-42
inline void appendQwen38Message(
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
        appendQwen38AssistantMessage(msg, content, out);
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

} // namespace herald::types
