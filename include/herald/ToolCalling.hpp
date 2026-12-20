#pragma once

#include "herald/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Herald {

/// @brief Formatted Qwen3.5 ChatML prompt together with prefix-cache boundary offsets (`REQ-009`, `REQ-013`).
struct FormattedChatPrompt {
    std::string fullPrompt; ///< Complete ChatML prompt ready for BPE tokenization.
    std::size_t systemPrefixChars { 0 }; ///< Byte length of the leading system + `<tools>` block (`0` if absent).
    std::size_t historyPrefixChars { 0 }; ///< Byte length of all completed turns before the final assistant prompt.
};

/// @brief Formats an OpenAI `ChatCompletionRequest` using Qwen3.5's exact ChatML tool template (`REQ-009`, `REQ-013`).
/// @details Matches `tokenizer.chat_template` embedded in `Qwen3.5-4B-Q4_K_M.gguf`: injects `# Tools`
///          and `<tools>...</tools>` when tools are active (`toolChoiceMode != None`), renders assistant
///          `tool_calls` as `<tool_call><function=...><parameter=...>`, and groups consecutive
///          `role: "tool"` messages into `<|im_start|>user\n<tool_response>...</tool_response><|im_end|>\n`.
/// @param[in] request Validated chat completion request.
/// @param[in] enableThinking Leaves `<think>\n` open when `true`; closes empty block when `false`.
/// @return `FormattedChatPrompt` with system and history checkpoint byte offsets.
/// @throws std::bad_alloc if constructing prompt strings fails.
[[nodiscard]] FormattedChatPrompt formatQwen35ChatPrompt(
    const ChatCompletionRequest& request,
    bool enableThinking);

/// @brief Parses the body inside a `<tool_call>...</tool_call>` block into a `ToolCall` (`REQ-013`).
/// @details Supports Qwen3.5 XML `<function=NAME><parameter=KEY>VAL</parameter></function>` as the
///          primary format, using `ToolFunctionSpec::parameterTypes` to preserve string vs typed JSON
///          values, and falls back to JSON `{"name": "...", "arguments": {...}|"..."}` payloads.
/// @param[in] blockBody Inner text between `<tool_call>` and `</tool_call>`.
/// @param[in] tools Declared tool definitions for parameter type lookup.
/// @param[in] callId Unique identifier to assign to the parsed `ToolCall`.
/// @return Parsed `ToolCall`, or `std::nullopt` if the block is malformed.
/// @throws std::bad_alloc if constructing strings or JSON values fails.
[[nodiscard]] std::optional<ToolCall> parseToolCallBlock(
    std::string_view blockBody,
    std::span<const ToolDefinition> tools,
    std::string callId);

/// @brief Incremental token-stream parser extracting `<tool_call>...</tool_call>` blocks (`REQ-003`, `REQ-013`).
/// @details Buffers at most a partial `<tool_call>` prefix while outside a tool block so normal
///          assistant text streams immediately. When `</tool_call>` completes, emits a structured
///          `ToolCall` with a unique call ID (`call_<idPrefix>_<index>`).
class StreamingToolCallParser {
public:
    /// @brief Constructs a streaming parser tied to `tools` and an identifier prefix.
    /// @param[in] tools Declared tool definitions for parameter typing (must outlive the parser).
    /// @param[in] idPrefix Request-unique prefix used to synthesize `ToolCall::id`.
    /// @throws std::bad_alloc if copying `idPrefix` fails.
    StreamingToolCallParser(std::span<const ToolDefinition> tools, std::string idPrefix);

    /// @brief Consumes the next decoded text chunk and emits ready text / `ToolCall` events (`REQ-013`).
    /// @param[in] text Incremental decoded token text.
    /// @return Ordered `TokenEvent`s ready to emit immediately (`isFinal == false`).
    /// @throws std::bad_alloc if buffering or parsing allocates.
    [[nodiscard]] std::vector<TokenEvent> feed(std::string_view text);

    /// @brief Flushes any buffered trailing text at end-of-generation (`REQ-013`).
    /// @return Remaining `TokenEvent`s (plain text if a `<tool_call>` tag was never closed).
    /// @throws std::bad_alloc if building output events allocates.
    [[nodiscard]] std::vector<TokenEvent> flush();

    /// @brief Returns the count of structured `ToolCall`s emitted so far (`REQ-013`).
    /// @return Number of parsed `<tool_call>` blocks emitted.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t emittedToolCalls() const noexcept { return m_emittedCalls; }

private:
    std::span<const ToolDefinition> m_tools; ///< Non-owning view of declared tool schemas.
    std::string m_idPrefix; ///< Prefix for synthesized tool call IDs.
    std::string m_buffer; ///< Pending text awaiting tag completion.
    bool m_inToolCall { false }; ///< `true` while accumulating inside `<tool_call>...</tool_call>`.
    std::size_t m_emittedCalls { 0 }; ///< Count of emitted structured `ToolCall`s.
};

} // namespace Herald
