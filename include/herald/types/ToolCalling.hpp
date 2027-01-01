#pragma once

#include "herald/types/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace herald::types {

/// @brief Formatted Qwen3.5 ChatML prompt together with prefix-cache boundary offsets (`REQ-009`, `REQ-013-01`).
/// @satisfies REQ-013-01
struct FormattedChatPrompt {
    std::string fullPrompt; ///< Complete ChatML prompt ready for BPE tokenization.
    std::size_t systemPrefixChars { 0 }; ///< Byte length of the leading system + `<tools>` block (`0` if absent).
    std::size_t historyPrefixChars { 0 }; ///< Byte length of all completed turns before the final assistant prompt.
    bool startsInThinking { false }; ///< `true` when `fullPrompt` ends with an unclosed `<think>` tag (`REQ-016-01`).
};

/// @brief Formats an OpenAI `ChatCompletionRequest` using Qwen3.5's exact ChatML tool template (`REQ-009`, `REQ-013-01`).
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

/// @brief Formats an OpenAI `ChatCompletionRequest` using Qwen3.8's native `chat_template` (`REQ-019-42`).
/// @details Merges all leading system messages into one `<|im_start|>system` block, emits Qwen3.8's
///          `xhigh`/`low` reasoning effort instructions and `# Tools` XML directive, replays
///          assistant `<think>\n...\n</think>\n\n` blocks, wraps consecutive `role: "tool"` turns
///          inside `<|im_start|>user\n<tool_response>...</tool_response>`, and opens
///          `<|im_start|>assistant\n<think>\n` (or `<think>\n\n</think>\n\n` when thinking is off).
/// @param[in] request Validated chat completion request.
/// @param[in] enableThinking Leaves `<think>\n` open when `true`; closes empty block when `false`.
/// @return `FormattedChatPrompt` with system and history checkpoint byte offsets.
/// @throws std::bad_alloc if constructing prompt strings fails.
[[nodiscard]] FormattedChatPrompt formatQwen38ChatPrompt(
    const ChatCompletionRequest& request,
    bool enableThinking);

/// @brief Formats an OpenAI `ChatCompletionRequest` using Qwen4's native `chat_template` (`REQ-013-01`, `REQ-016-01`, `REQ-019-01`).
/// @details Emits `<|im_start|>system\nReasoning effort is set to <effort>.` (plus `# Tools` and
///          `<tools>...</tools>` when tools are active), renders assistant history with
///          `<think>...</think>` reasoning blocks and XML `<tool_call>` blocks, renders `role: "tool"`
///          turns as `<|im_start|>tool\n...\n<|im_end|>\n`, and opens `<|im_start|>assistant\n<think>`
///          (or closes `<think></think>` when thinking is off).
/// @param[in] request Validated chat completion request.
/// @param[in] enableThinking Leaves `<think>` open when `true`; closes `<think></think>` when `false`.
/// @return `FormattedChatPrompt` with system and history checkpoint byte offsets.
/// @throws std::bad_alloc if constructing prompt strings fails.
[[nodiscard]] FormattedChatPrompt formatQwen4ChatPrompt(
    const ChatCompletionRequest& request,
    bool enableThinking);

/// @brief Parses the body inside a `<tool_call>...</tool_call>` block into a `ToolCall` (`REQ-013-01`).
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

/// @brief Incremental token-stream parser extracting `<tool_call>...</tool_call>` blocks (`REQ-003-01`, `REQ-013-01`).
/// @details Buffers at most a partial `<tool_call>` prefix while outside a tool block so normal
///          assistant text streams immediately. When `</tool_call>` completes, emits a structured
///          `ToolCall` with a unique call ID (`call_<idPrefix>_<index>`).
/// @satisfies REQ-013-01
class StreamingToolCallParser {
public:
    /// @brief Constructs a streaming parser tied to `tools` and an identifier prefix.
    /// @param[in] tools Declared tool definitions for parameter typing (must outlive the parser).
    /// @param[in] idPrefix Request-unique prefix used to synthesize `ToolCall::id`.
    /// @throws std::bad_alloc if copying `idPrefix` fails.
    StreamingToolCallParser(std::span<const ToolDefinition> tools, std::string idPrefix);

    /// @brief Consumes the next decoded text chunk and emits ready text / `ToolCall` events (`REQ-013-01`).
    /// @param[in] text Incremental decoded token text.
    /// @return Ordered `TokenEvent`s ready to emit immediately (`isFinal == false`).
    /// @throws std::bad_alloc if buffering or parsing allocates.
    [[nodiscard]] std::vector<TokenEvent> feed(std::string_view text);

    /// @brief Flushes any buffered trailing text at end-of-generation (`REQ-013-01`).
    /// @return Remaining `TokenEvent`s; recovers complete unclosed tool calls and suppresses truncated `<tool_call>` markup rather than leaking raw XML into `content`.
    /// @throws std::bad_alloc if building output events allocates.
    [[nodiscard]] std::vector<TokenEvent> flush();

    /// @brief Returns the count of structured `ToolCall`s emitted so far (`REQ-013-01`).
    /// @return Number of parsed `<tool_call>` blocks emitted.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t emittedToolCalls() const noexcept { return m_emittedCalls; }

private:
    std::span<const ToolDefinition> m_tools; ///< Non-owning view of declared tool schemas.
    std::string m_idPrefix; ///< Prefix for synthesized tool call IDs.
    std::string m_buffer; ///< Pending text awaiting tag completion.
    std::size_t m_closeScanOffset { 0 }; ///< Incremental offset for `</tool_call>` searches (`REQ-013-05`).
    bool m_inToolCall { false }; ///< `true` while accumulating inside `<tool_call>...</tool_call>`.
    std::size_t m_emittedCalls { 0 }; ///< Count of emitted structured `ToolCall`s.
};

/// @brief Incremental parser separating Qwen3.5 `<think>...</think>` blocks from final content (`REQ-016-01`).
/// @details When `startInThinking` is `true` (prompt ended with `<think>\n`), streams text into
///          `TokenEvent::isReasoning = true` until `</think>`, trims immediate `\r`/`\n`
///          separators, then emits all remaining output as normal content (`isReasoning = false`).
///          When `startInThinking` is `false`, buffers at most a partial `"<think>"` prefix at
///          stream start so plain text streams with zero extra latency once diverged.
/// @satisfies REQ-016-01
class StreamingThinkingParser {
public:
    /// @brief Constructs a streaming thinking-block parser (`REQ-016-01`, `REQ-016-06`).
    /// @param[in] startInThinking `true` when the prompt already opened `<think>\n`.
    /// @param[in] closeOnToolCall `true` when active tools permit `<tool_call>` to close `<think>` implicitly.
    /// @throws None (noexcept).
    explicit StreamingThinkingParser(bool startInThinking, bool closeOnToolCall = false) noexcept
        : m_phase(startInThinking ? Phase::InThinking : Phase::DetectOpen)
        , m_thinkingEnded(false)
        , m_closeOnToolCall(closeOnToolCall)
        , m_closedByToolCall(false)
    {
    }

    /// @brief Consumes decoded text and emits separated reasoning and content `TokenEvent`s (`REQ-016-01`).
    /// @param[in] piece Incremental decoded token text.
    /// @return Ordered `TokenEvent`s tagged with `isReasoning`.
    /// @throws std::bad_alloc if buffering or building output events allocates.
    [[nodiscard]] std::vector<TokenEvent> feed(std::string_view piece);

    /// @brief Flushes any buffered trailing text at end-of-generation (`REQ-016-01`).
    /// @return Remaining buffered `TokenEvent`s tagged according to the active phase.
    /// @throws std::bad_alloc if building output events allocates.
    [[nodiscard]] std::vector<TokenEvent> flush();

    /// @brief Reports whether the parser is currently inside a `<think>` block.
    /// @return `true` while consuming reasoning text.
    /// @throws None (noexcept).
    [[nodiscard]] bool inThinking() const noexcept { return m_phase == Phase::InThinking; }

    /// @brief Reports whether a closing `</think>` tag has been consumed (`REQ-015-01`, `REQ-016-01`).
    /// @return `true` once reasoning has terminated and content mode has begun.
    /// @throws None (noexcept).
    [[nodiscard]] bool thinkingEnded() const noexcept { return m_thinkingEnded; }

private:
    /// @brief Internal finite-state phase of `StreamingThinkingParser`.
    enum class Phase : std::uint8_t {
        DetectOpen, ///< Checking whether output starts with `<think>`.
        AfterOpenWs, ///< Stripping optional leading `\r`/`\n` right after `<think>`.
        InThinking, ///< Inside `<think>...</think>` emitting `isReasoning = true`.
        AfterThinkWs, ///< Stripping leading `\r`/`\n` separators right after `</think>`.
        Content ///< Emitting normal assistant content (`isReasoning = false`).
    };

    Phase m_phase { Phase::Content }; ///< Current parser phase.
    bool m_thinkingEnded { false }; ///< `true` once `</think>` or a confirmed tool header has closed reasoning.
    bool m_closeOnToolCall { false }; ///< `true` when confirmed `<tool_call>` headers terminate active thinking (`REQ-016-06`).
    bool m_closedByToolCall { false }; ///< `true` after implicit tool-call exit until any stray `</think>` is absorbed.
    std::string m_pending; ///< Partial tag prefix buffer.
};

} // namespace herald::types
