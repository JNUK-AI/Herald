// REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006, REQ-007, REQ-018.
#include "herald/Types.hpp"

#include <limits>
#include <utility>

namespace Herald {

std::expected<TokenUsage, Http::StatusCode> makeTokenUsage(
    std::uint64_t prompt,
    std::uint64_t completion,
    std::uint64_t cached,
    std::optional<std::uint64_t> prefillUs,
    std::optional<std::uint64_t> decodeUs) noexcept
{
    // REQ-005 / REQ005_UsageAccountingInv: reject unsigned wraparound or cached > prompt.
    if (prompt > std::numeric_limits<std::uint64_t>::max() - completion || cached > prompt)
        return std::unexpected(Http::StatusCode::InternalServerError);

    return TokenUsage {
        .promptTokens = prompt,
        .completionTokens = completion,
        .totalTokens = prompt + completion,
        .cachedTokens = cached,
        .prefillUs = prefillUs,
        .decodeUs = decodeUs
    };
}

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
    }
    std::unreachable();
}

std::optional<MessageRole> parseRole(std::string_view text) noexcept
{
    if (text == "system")
        return MessageRole::System;
    if (text == "user")
        return MessageRole::User;
    if (text == "assistant")
        return MessageRole::Assistant;
    if (text == "tool")
        return MessageRole::Tool;
    return std::nullopt;
}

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
    }
    std::unreachable();
}

std::string_view stateToString(RequestState state) noexcept
{
    switch (state) {
    case RequestState::Init:
        return "Init";
    case RequestState::ParseHTTP:
        return "ParseHTTP";
    case RequestState::ValidateAuth:
        return "ValidateAuth";
    case RequestState::ParseJSON:
        return "ParseJSON";
    case RequestState::ValidateSchema:
        return "ValidateSchema";
    case RequestState::ValidateParams:
        return "ValidateParams";
    case RequestState::Dispatch:
        return "Dispatch";
    case RequestState::Generate:
        return "Generate";
    case RequestState::Serialize:
        return "Serialize";
    case RequestState::EncodeSSE:
        return "EncodeSSE";
    case RequestState::SendResponse:
        return "SendResponse";
    case RequestState::SendError:
        return "SendError";
    case RequestState::Done:
        return "Done";
    }
    std::unreachable();
}

APIError makeApiError(
    Http::StatusCode status,
    std::string message,
    std::string type,
    std::optional<std::string> code,
    std::optional<std::string> param)
{
    return APIError {
        .message = std::move(message),
        .type = std::move(type),
        .code = std::move(code),
        .param = std::move(param),
        .httpStatus = status
    };
}

} // namespace Herald
