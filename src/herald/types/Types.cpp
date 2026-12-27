// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-01, REQ-018-01.
#include "herald/types/Types.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <utility>

namespace herald::types {

namespace {

    /// @brief Canonical state labels indexed by `RequestState` ordinal (`REQ-004-01`).
    /// @details Keeps `stateToString` branch-bounded while matching `HeraldBehavior.sysml`.
    inline constexpr std::array<std::string_view, 13> requestStateNames = {
        "Init",
        "ParseHTTP",
        "ValidateAuth",
        "ParseJSON",
        "ValidateSchema",
        "ValidateParams",
        "Dispatch",
        "Generate",
        "Serialize",
        "EncodeSSE",
        "SendResponse",
        "SendError",
        "Done"
    };

} // namespace

/// @satisfies REQ-005-01
std::expected<TokenUsage, http::StatusCode> makeTokenUsage(
    std::uint64_t prompt,
    std::uint64_t completion,
    std::uint64_t cached,
    std::optional<std::uint64_t> prefillUs,
    std::optional<std::uint64_t> decodeUs) noexcept
{
    // REQ-005-01 / REQ005_UsageAccountingInv: reject unsigned wraparound or cached > prompt.
    if ((prompt > std::numeric_limits<std::uint64_t>::max() - completion) || (cached > prompt)) {
        return std::unexpected(http::StatusCode::InternalServerError);
    }

    return TokenUsage {
        .promptTokens     = prompt,
        .completionTokens = completion,
        .totalTokens      = prompt + completion,
        .cachedTokens     = cached,
        .prefillUs        = prefillUs,
        .decodeUs         = decodeUs
    };
}

/// @satisfies REQ-004-02
std::string_view roleToString(MessageRole role) noexcept
{
    switch (role) {
    case MessageRole::System:
        return "system";
    case MessageRole::User:
        return "user";
    case MessageRole::Assistant:
        return "assistant";
    case MessageRole::Tool:
        return "tool";
    default:
        return "";
    }
}

/// @satisfies REQ-004-02
std::optional<MessageRole> parseRole(std::string_view text) noexcept
{
    if (text == "system") {
        return MessageRole::System;
    }
    if (text == "user") {
        return MessageRole::User;
    }
    if (text == "assistant") {
        return MessageRole::Assistant;
    }
    if (text == "tool") {
        return MessageRole::Tool;
    }
    return std::nullopt;
}

/// @satisfies REQ-006-01
std::string_view finishReasonToString(FinishReason reason) noexcept
{
    switch (reason) {
    case FinishReason::Stop:
        return "stop";
    case FinishReason::Length:
        return "length";
    case FinishReason::ContentFilter:
        return "content_filter";
    case FinishReason::ToolCalls:
        return "tool_calls";
    case FinishReason::FunctionCall:
        return "function_call";
    default:
        return "";
    }
}

/// @satisfies REQ-001-02
std::string_view stateToString(RequestState state) noexcept
{
    const std::size_t index = static_cast<std::size_t>(state);
    if (index < requestStateNames.size()) {
        return requestStateNames[index];
    }
    std::unreachable();
}

/// @satisfies REQ-004-01
APIError makeApiError(
    http::StatusCode status,
    std::string message,
    std::string type,
    std::optional<std::string> code,
    std::optional<std::string> param)
{
    return APIError {
        .message    = std::move(message),
        .type       = std::move(type),
        .code       = std::move(code),
        .param      = std::move(param),
        .httpStatus = status
    };
}

} // namespace herald::types
