// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-03.
#include "../herald/types/Types.cpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

/// @brief Fails immediately with a diagnostic when `condition` is false (`REQ-007-03`).
/// @param[in] condition Predicate expected to evaluate to `true`.
/// @param[in] label Failure label written to `std::cerr`.
/// @throws None (exits with `EXIT_FAILURE` on assertion failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

} // namespace

/// @brief Standalone gcov coverage harness for `src/Types.cpp` (`REQ-001-01`..`REQ-007-03`).
/// @details Exercises `makeTokenUsage`, `roleToString`, `parseRole`, `finishReasonToString`,
///          `stateToString`, and `makeApiError` across every enumerator and error branch.
/// @return `EXIT_SUCCESS` when all checks pass.
/// @throws None (exits with `EXIT_FAILURE` on assertion failure).
/// @satisfies REQ-007-03
int main()
{
    using herald::types::FinishReason;
    using herald::types::makeApiError;
    using herald::types::makeTokenUsage;
    using herald::types::MessageRole;
    using herald::types::parseRole;
    using herald::types::RequestState;
    using herald::types::roleToString;
    using herald::types::stateToString;

    const auto okUsage = makeTokenUsage(10, 5, 3);
    expect(okUsage.has_value() && okUsage->totalTokens == 15 && okUsage->cachedTokens == 3
            && !okUsage->prefillUs.has_value() && !okUsage->decodeUs.has_value(),
        "valid usage");
    const auto timedUsage = makeTokenUsage(10, 5, 3, 1200, 3400);
    expect(timedUsage.has_value() && timedUsage->prefillUs == 1200 && timedUsage->decodeUs == 3400,
        "timed usage preserves prefillUs and decodeUs");
    expect(!makeTokenUsage(std::numeric_limits<std::uint64_t>::max(), 1, 0).has_value(), "overflow rejected");
    expect(!makeTokenUsage(2, 1, 5).has_value(), "cached > prompt rejected");

    expect(roleToString(MessageRole::System) == "system", "role System");
    expect(roleToString(MessageRole::User) == "user", "role User");
    expect(roleToString(MessageRole::Assistant) == "assistant", "role Assistant");
    expect(roleToString(MessageRole::Tool) == "tool", "role Tool");

    expect(parseRole("system") == MessageRole::System, "parse system");
    expect(parseRole("user") == MessageRole::User, "parse user");
    expect(parseRole("assistant") == MessageRole::Assistant, "parse assistant");
    expect(parseRole("tool") == MessageRole::Tool, "parse tool");
    expect(!parseRole("unknown").has_value(), "parse unknown");

    expect(herald::types::finishReasonToString(FinishReason::Stop) == "stop", "reason Stop");
    expect(herald::types::finishReasonToString(FinishReason::Length) == "length", "reason Length");
    expect(herald::types::finishReasonToString(FinishReason::ContentFilter) == "content_filter", "reason ContentFilter");
    expect(herald::types::finishReasonToString(FinishReason::ToolCalls) == "tool_calls", "reason ToolCalls");
    expect(herald::types::finishReasonToString(FinishReason::FunctionCall) == "function_call", "reason FunctionCall");

    expect(stateToString(RequestState::Init) == "Init", "state Init");
    expect(stateToString(RequestState::ParseHTTP) == "ParseHTTP", "state ParseHTTP");
    expect(stateToString(RequestState::ValidateAuth) == "ValidateAuth", "state ValidateAuth");
    expect(stateToString(RequestState::ParseJSON) == "ParseJSON", "state ParseJSON");
    expect(stateToString(RequestState::ValidateSchema) == "ValidateSchema", "state ValidateSchema");
    expect(stateToString(RequestState::ValidateParams) == "ValidateParams", "state ValidateParams");
    expect(stateToString(RequestState::Dispatch) == "Dispatch", "state Dispatch");
    expect(stateToString(RequestState::Generate) == "Generate", "state Generate");
    expect(stateToString(RequestState::Serialize) == "Serialize", "state Serialize");
    expect(stateToString(RequestState::EncodeSSE) == "EncodeSSE", "state EncodeSSE");
    expect(stateToString(RequestState::SendResponse) == "SendResponse", "state SendResponse");
    expect(stateToString(RequestState::SendError) == "SendError", "state SendError");
    expect(stateToString(RequestState::Done) == "Done", "state Done");

    const auto err = makeApiError(http::StatusCode::BadRequest, "bad", "invalid_request_error", "bad_code", "param");
    expect(err.httpStatus == http::StatusCode::BadRequest && err.message == "bad", "makeApiError");

    std::cout << "TypesCoverageTest PASSED\n";
    return EXIT_SUCCESS;
}
