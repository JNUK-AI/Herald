// REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006, REQ-007, REQ-009, REQ-010, REQ-011.
#include "herald/InferenceServer.hpp"
#include "herald/ModelRunner.hpp"
#include "herald/Schemas.hpp"
#include "herald/Types.hpp"
#include "json/Parser.hpp"
#include "json/Schema.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>

/// @brief Standalone end-to-end contract tests for Herald's 13-state `InferenceServer` (`REQ-001`..`REQ-007`).
namespace {

/// @brief Verifies a boolean condition and aborts with diagnostics on failure.
/// @param[in] condition Predicate expected to be `true`.
/// @param[in] label Descriptive assertion label.
/// @throws None (terminates process on failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Builds a raw HTTP/1.1 `POST /v1/chat/completions` request string.
/// @param[in] body JSON request payload.
/// @param[in] authHeader Optional `Authorization` header value.
/// @return Complete HTTP/1.1 wire bytes.
/// @throws std::bad_alloc if string construction fails.
std::string makePostRequest(std::string_view body, std::string_view authHeader = "")
{
    std::string req;
    req.append("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n");
    if (!authHeader.empty()) {
        req.append("Authorization: ");
        req.append(authHeader);
        req.append("\r\n");
    }
    req.append("Content-Length: ");
    req.append(std::to_string(body.size()));
    req.append("\r\n\r\n");
    req.append(body);
    return req;
}

/// @brief Extracts the HTTP response body following `\r\n\r\n`.
/// @param[in] wireBytes Complete HTTP/1.1 response bytes.
/// @return Body slice after the header terminator.
/// @throws None (noexcept).
std::string_view extractBody(std::string_view wireBytes) noexcept
{
    const std::size_t pos = wireBytes.find("\r\n\r\n");
    return (pos == std::string_view::npos) ? std::string_view { } : wireBytes.substr(pos + 4);
}

/// @brief Verifies that an error response matches `apiErrorSchema()` and terminates cleanly (`REQ-004`).
/// @param[in] resp Handled server response.
/// @param[in] expectedStatus Expected HTTP error status.
/// @param[in] label Assertion label.
/// @throws None (aborts via `expect` on failure).
void expectApiError(const Herald::HandledResponse& resp, Http::StatusCode expectedStatus, std::string_view label)
{
    expect(resp.status == expectedStatus, label);
    expect(resp.finalState == Herald::RequestState::Done, "TerminalCleanInv: finalState is Done");
    expect(resp.headersCommitted, "headersCommitted on error response");
    expect(!resp.doneEmitted, "doneEmitted false on error response");

    const auto parsed = Json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "error body parses as JSON");
    expect(Json::validate(*parsed, Herald::apiErrorSchema()).has_value(), "error body matches api_error.schema.json");
}

/// @brief Tests non-streaming `200`, `REQ-002`, `REQ-005` usage accounting, and `REQ-006` finish reasons.
/// @throws None (aborts via `expect` on failure).
void testNonStreamingSuccess()
{
    Herald::DeterministicModelRunner runner(2, "one two three");
    Herald::InferenceServer server(runner);

    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"hello world"}]})";
    const auto resp = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == Http::StatusCode::Ok, "non-streaming HTTP 200");
    expect(resp.finalState == Herald::RequestState::Done, "non-streaming reaches Done");
    expect(resp.headersCommitted && !resp.doneEmitted, "non-streaming flags");

    const auto parsed = Json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "response body is valid JSON");
    expect(Json::validate(*parsed, Herald::chatCompletionResponseSchema()).has_value(),
        "response matches chat_completion_response.schema.json");

    const auto* usage = parsed->find("usage");
    const auto prompt = static_cast<std::uint64_t>(usage->find("prompt_tokens")->asNumber());
    const auto completion = static_cast<std::uint64_t>(usage->find("completion_tokens")->asNumber());
    const auto total = static_cast<std::uint64_t>(usage->find("total_tokens")->asNumber());
    expect(total == prompt + completion, "REQ-005 total_tokens == prompt + completion");

    const auto* choices = parsed->find("choices");
    expect(choices->asArray()[0].find("finish_reason")->asString() == "stop", "default finish_reason is stop");

    // max_tokens = 2 forces finish_reason == "length".
    const std::string lenBody = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"hi"}],"max_tokens":2})";
    const auto lenResp = server.handleRawRequest(makePostRequest(lenBody));
    expect(lenResp.status == Http::StatusCode::Ok, "max_tokens HTTP 200");
    const auto lenJson = Json::parse(extractBody(lenResp.wireBytes));
    expect(lenJson->find("choices")->asArray()[0].find("finish_reason")->asString() == "length",
        "max_tokens produces finish_reason=length");

    // Overflow guard in makeTokenUsage (REQ-005).
    expect(!Herald::makeTokenUsage(std::numeric_limits<std::uint64_t>::max(), 1).has_value(),
        "makeTokenUsage rejects uint64 overflow");
}

/// @brief Tests streaming SSE wire framing, chunk schemas, and `[DONE]` termination (`REQ-003`, `REQ-006`).
/// @throws None (aborts via `expect` on failure).
void testStreamingSSE()
{
    Herald::DeterministicModelRunner runner(2, "alpha beta");
    Herald::InferenceServer server(runner);

    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"go"}],"stream":true})";
    const auto resp = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == Http::StatusCode::Ok, "SSE HTTP 200");
    expect(resp.finalState == Herald::RequestState::Done, "SSE reaches Done");
    expect(resp.headersCommitted && resp.doneEmitted, "SSE headersCommitted and doneEmitted true");
    expect(resp.wireBytes.find("Content-Type: text/event-stream\r\n") != std::string::npos,
        "SSE Content-Type header");

    std::string_view remaining = extractBody(resp.wireBytes);
    expect(!remaining.empty(), "SSE body non-empty");

    bool sawDone = false;
    std::size_t chunkCount = 0;
    while (!remaining.empty()) {
        const std::size_t sep = remaining.find("\n\n");
        expect(sep != std::string_view::npos, "each SSE frame terminated by double LF");
        const std::string_view frame = remaining.substr(0, sep);
        remaining.remove_prefix(sep + 2);

        expect(frame.starts_with("data: "), "SSE frame starts with 'data: '");
        const std::string_view payload = frame.substr(6);
        if (payload == "[DONE]") {
            sawDone = true;
            expect(remaining.empty(), "[DONE] is strictly the final frame");
        } else {
            const auto chunkJson = Json::parse(payload);
            expect(chunkJson.has_value(), "SSE chunk is valid JSON");
            expect(Json::validate(*chunkJson, Herald::chatCompletionChunkSchema()).has_value(),
                "SSE chunk matches chat_completion_chunk.schema.json");
            ++chunkCount;
        }
    }
    expect(sawDone && chunkCount >= 2, "SSE emitted chunks and terminal [DONE]");
}

/// @brief Tests all error status codes `400`, `401`, `404`, `405`, `429`, and `500` (`REQ-004`).
/// @throws None (aborts via `expect` on failure).
void testAllErrorStatuses()
{
    Herald::DeterministicModelRunner runner(1, "ok");
    Herald::ServerConfig cfg;
    cfg.bearerToken = "secret-token";
    Herald::InferenceServer server(runner, cfg);

    expectApiError(server.handleRawRequest("BADREQUEST\r\n\r\n"), Http::StatusCode::BadRequest, "400 malformed HTTP");
    expectApiError(server.handleRawRequest("POST /wrong HTTP/1.1\r\n\r\n"), Http::StatusCode::NotFound, "404 wrong path");
    expectApiError(server.handleRawRequest("GET /v1/chat/completions HTTP/1.1\r\n\r\n"),
        Http::StatusCode::MethodNotAllowed, "405 GET method");
    expectApiError(server.handleRawRequest(makePostRequest("{}")), Http::StatusCode::Unauthorized, "401 missing bearer");
    expectApiError(server.handleRawRequest(makePostRequest("{}", "Bearer wrong")),
        Http::StatusCode::Unauthorized, "401 wrong bearer");
    expectApiError(server.handleRawRequest(makePostRequest("{bad-json", "Bearer secret-token")),
        Http::StatusCode::BadRequest, "400 invalid JSON");
    expectApiError(server.handleRawRequest(makePostRequest(R"({"model":"x"})", "Bearer secret-token")),
        Http::StatusCode::BadRequest, "400 schema missing messages");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"temperature":3.0})",
                           "Bearer secret-token")),
        Http::StatusCode::BadRequest, "400 temperature out of range");

    // Exhaust concurrency slot to trigger 429 Too Many Requests.
    expect(runner.tryAcquireSlot(), "acquire sole slot");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}]})",
                           "Bearer secret-token")),
        Http::StatusCode::TooManyRequests, "429 capacity exhausted");
    runner.releaseSlot();

    // Simulate pre-commit model failure to trigger 500 Internal Server Error.
    runner.setSimulateFailure(true);
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}]})",
                           "Bearer secret-token")),
        Http::StatusCode::InternalServerError, "500 pre-commit failure");
}

} // namespace

/// @brief Entry point for Herald core server end-to-end tests (`REQ-001`..`REQ-011`).
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testNonStreamingSuccess();
    testStreamingSSE();
    testAllErrorStatuses();
    std::cout << "herald_tests PASSED\n";
    return EXIT_SUCCESS;
}
