#include "http/Parser.hpp"
#include "http/ResponseWriter.hpp"
#include "http/Types.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

/// @brief Minimal standalone test helpers for `lib/http` (`REQ-007`, `REQ-010`, `REQ-011`).
/// @details Uses only the C++23 standard library (`ISO/IEC 14882:2024`) with zero third-party
///          testing frameworks.
namespace {

/// @brief Verifies a boolean test condition and aborts with diagnostics on failure.
/// @details Reports the failed assertion label to `std::cerr` and exits with `EXIT_FAILURE`.
/// @param[in] condition Predicate expected to evaluate to `true`.
/// @param[in] label Descriptive assertion label.
/// @throws None (terminates process on failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Tests valid HTTP/1.1 request parsing and case-insensitive header lookup (`REQ-001`, `HTTP-001`).
/// @details Exercises `POST` with JSON body and `Content-Length`, plus `GET` without body.
/// @throws None (aborts via `expect` on failure).
void testParseValidRequests()
{
    const std::string_view rawPost = "POST /v1/chat/completions HTTP/1.1\r\n"
                                     "Host: localhost:8080\r\n"
                                     "authorization: Bearer sk-test.token_123=\r\n"
                                     "content-type: application/json\r\n"
                                     "Content-Length: 13\r\n"
                                     "\r\n"
                                     "{\"model\":\"x\"}";

    const auto req = Http::parseRequest(rawPost);
    expect(req.has_value(), "parse valid POST request");
    expect(req->method == Http::Method::Post, "method is POST");
    expect(Http::methodName(req->method) == "POST", "methodName POST");
    expect(req->target == "/v1/chat/completions", "target parsed");
    expect(req->version == "HTTP/1.1", "version parsed");
    expect(req->body == R"({"model":"x"})", "body parsed with exact Content-Length");
    expect(req->findHeader("Content-Type") == "application/json", "case-insensitive header lookup");
    expect(!req->findHeader("X-Missing").has_value(), "missing header returns nullopt");

    const std::string_view rawGet = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const auto getReq = Http::parseRequest(rawGet);
    expect(getReq.has_value() && getReq->method == Http::Method::Get && getReq->body.empty(),
        "parse GET without body");
}

/// @brief Tests rejection of every HTTP/1.1 parse error category (`REQ-001`, `REQ-004`, `HTTP-001`).
/// @details Covers incomplete data, bad request lines, HTTP/1.0, malformed headers, oversized
///          headers/bodies, invalid/conflicting Content-Length, and Transfer-Encoding.
/// @throws None (aborts via `expect` on failure).
void testParseErrors()
{
    expect(Http::parseRequest("POST /v1/chat/completions HTTP/1.1\r\n").error() == Http::ParseErrorCode::Incomplete,
        "incomplete headers");
    expect(Http::parseRequest("POST /v1 HTTP/1.1\r\nContent-Length: 5\r\n\r\nabc").error() == Http::ParseErrorCode::Incomplete,
        "incomplete body");
    expect(Http::parseRequest("BADLINE\r\n\r\n").error() == Http::ParseErrorCode::MalformedRequestLine,
        "malformed request line");
    expect(Http::parseRequest("POST /v1 HTTP/1.0\r\n\r\n").error() == Http::ParseErrorCode::UnsupportedHttpVersion,
        "unsupported HTTP/1.0");
    expect(Http::parseRequest("POST /v1 HTTP/1.1\r\nBadHeader\r\n\r\n").error() == Http::ParseErrorCode::MalformedHeader,
        "header missing colon");
    expect(Http::parseRequest("POST /v1 HTTP/1.1\r\nA: 123456\r\n\r\n", 10).error() == Http::ParseErrorCode::HeaderSectionTooLarge,
        "header section too large");
    expect(Http::parseRequest("POST /v1 HTTP/1.1\r\nContent-Length: abc\r\n\r\n").error() == Http::ParseErrorCode::InvalidContentLength,
        "invalid Content-Length");
    expect(Http::parseRequest("POST /v1 HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab").error() == Http::ParseErrorCode::ConflictingContentLength,
        "conflicting Content-Length");
    expect(Http::parseRequest("POST /v1 HTTP/1.1\r\nContent-Length: 100\r\n\r\n", Http::maxHeaderBytes, 10).error() == Http::ParseErrorCode::BodyTooLarge,
        "body too large");
    expect(Http::parseRequest("POST /v1 HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").error() == Http::ParseErrorCode::UnsupportedTransferEncoding,
        "reject Transfer-Encoding");
    expect(!Http::describeParseError(Http::ParseErrorCode::MalformedHeader).empty(), "describeParseError non-empty");
}

/// @brief Tests `Http::extractBearerToken` per `RFC 6750 §2.1` (`REQ-004`, `HTTP-002`).
/// @details Covers case-insensitive `Bearer` scheme, valid `b64token`, and all error cases.
/// @throws None (aborts via `expect` on failure).
void testBearerExtraction()
{
    Http::Request req;
    expect(Http::extractBearerToken(req).error() == Http::BearerErrorCode::MissingHeader, "missing Authorization");

    req.headers.push_back({ "Authorization", "Basic abc" });
    expect(Http::extractBearerToken(req).error() == Http::BearerErrorCode::InvalidScheme, "reject Basic scheme");

    req.headers.clear();
    req.headers.push_back({ "Authorization", "Bearer   " });
    expect(Http::extractBearerToken(req).error() == Http::BearerErrorCode::EmptyToken, "reject empty Bearer token");

    req.headers.clear();
    req.headers.push_back({ "Authorization", "Bearer bad token!" });
    expect(Http::extractBearerToken(req).error() == Http::BearerErrorCode::InvalidTokenCharacter,
        "reject invalid token characters");

    req.headers.clear();
    req.headers.push_back({ "authorization", "bEaReR AbC-123._~+/==" });
    const auto tok = Http::extractBearerToken(req);
    expect(tok.has_value() && *tok == "AbC-123._~+/==", "case-insensitive Bearer extraction succeeds");
    expect(!Http::describeBearerError(Http::BearerErrorCode::MissingHeader).empty(), "describeBearerError non-empty");
}

/// @brief Tests `Http::ResponseWriter` non-streaming and SSE commit lifecycles (`REQ-003`, `REQ-004`, `HTTP-003`).
/// @details Verifies irreversible header commitment (`NoErrorAfterSSECommitInv` / `RFC 9112 §6`)
///          and CR/LF rejection in header values.
/// @throws None (aborts via `expect` on failure).
void testResponseWriter()
{
    Http::ResponseWriter nonStream;
    expect(nonStream.state() == Http::WriterState::Open, "initial writer state Open");
    expect(!nonStream.headersCommitted(), "initial headersCommitted false");
    expect(!nonStream.committedStatus().has_value(), "initial committedStatus empty");

    expect(nonStream.writeStreamChunk("x").error() == Http::WriteErrorCode::NotCommitted,
        "writeStreamChunk rejected while Open");
    expect(nonStream.closeStream().error() == Http::WriteErrorCode::NotCommitted,
        "closeStream rejected while Open");
    expect(nonStream.writeResponse(Http::StatusCode::Ok, "text/plain\r\nEvil: 1", "hi").error() == Http::WriteErrorCode::InvalidHeaderValue,
        "reject CR/LF in Content-Type");

    const auto resp = nonStream.writeResponse(Http::StatusCode::BadRequest, "application/json", R"({"error":{}})");
    expect(resp.has_value(), "writeResponse succeeds");
    expect(resp->starts_with("HTTP/1.1 400 Bad Request\r\n"), "status line formatted");
    expect(resp->find("Content-Length: 12\r\n") != std::string::npos, "Content-Length formatted");
    expect(nonStream.state() == Http::WriterState::Closed, "non-stream state Closed");
    expect(nonStream.headersCommitted(), "non-stream headersCommitted true");
    expect(nonStream.committedStatus() == Http::StatusCode::BadRequest, "committedStatus recorded");
    expect(nonStream.writeResponse(Http::StatusCode::Ok, "text/plain", "x").error() == Http::WriteErrorCode::AlreadyClosed,
        "cannot write after close");

    Http::ResponseWriter streamWriter;
    const auto headers = streamWriter.commitEventStreamHeaders();
    expect(headers.has_value(), "commitEventStreamHeaders succeeds");
    expect(headers->find("HTTP/1.1 200 OK\r\n") == 0, "SSE status 200 OK");
    expect(headers->find("Content-Type: text/event-stream\r\n") != std::string::npos, "SSE Content-Type");
    expect(streamWriter.state() == Http::WriterState::Committed, "stream state Committed");
    expect(streamWriter.committedStatus() == Http::StatusCode::Ok, "StreamAlways200Inv");

    // Once committed, HTTP 500 or any status override MUST fail (NoErrorAfterSSECommitInv).
    expect(streamWriter.writeResponse(Http::StatusCode::InternalServerError, "application/json", "{}").error()
            == Http::WriteErrorCode::AlreadyCommitted,
        "forbid HTTP 500 after SSE header commit");
    expect(streamWriter.commitEventStreamHeaders().error() == Http::WriteErrorCode::AlreadyCommitted,
        "forbid double commit");

    const auto chunk = streamWriter.writeStreamChunk("data: [DONE]\n\n");
    expect(chunk.has_value() && *chunk == "data: [DONE]\n\n", "writeStreamChunk passes chunk through");
    expect(streamWriter.closeStream().has_value(), "closeStream succeeds");
    expect(streamWriter.state() == Http::WriterState::Closed, "stream state Closed");
    expect(streamWriter.writeStreamChunk("late").error() == Http::WriteErrorCode::AlreadyClosed,
        "forbid stream write after close");
    expect(!Http::describeWriteError(Http::WriteErrorCode::AlreadyCommitted).empty(), "describeWriteError non-empty");
}

/// @brief Tests zero-allocation `Http::inspectRequestFraming` for multi-packet reads (`REQ-001`, `REQ-004`, `HTTP-001`).
/// @throws None (aborts via `expect` on failure).
void testInspectRequestFraming()
{
    const auto partialHead = Http::inspectRequestFraming("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n");
    expect(partialHead.status == Http::FramingStatus::NeedMoreHeaders && !partialHead.error.has_value(),
        "framing need more headers");

    const auto splitSep = Http::inspectRequestFraming("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r");
    expect(splitSep.status == Http::FramingStatus::NeedMoreHeaders, "framing split CRLFCRLF");

    const auto bigHead = Http::inspectRequestFraming("POST /v1 HTTP/1.1\r\nA: 1234567890\r\n", 16);
    expect(bigHead.status == Http::FramingStatus::Invalid
            && bigHead.error == Http::ParseErrorCode::HeaderSectionTooLarge,
        "framing header too large");

    const std::string_view partialBody = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc";
    const auto needBody = Http::inspectRequestFraming(partialBody);
    expect(needBody.status == Http::FramingStatus::NeedMoreBody
            && needBody.expectedTotalBytes == (partialBody.find("\r\n\r\n") + 4 + 10)
            && !needBody.error.has_value(),
        "framing need more body with exact expectedTotalBytes");

    const std::string_view fullPost = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello";
    const auto completePost = Http::inspectRequestFraming(fullPost);
    expect(completePost.status == Http::FramingStatus::Complete
            && completePost.expectedTotalBytes == fullPost.size(),
        "framing complete POST");

    const std::string_view fullGet = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const auto completeGet = Http::inspectRequestFraming(fullGet);
    expect(completeGet.status == Http::FramingStatus::Complete
            && completeGet.expectedTotalBytes == fullGet.size(),
        "framing complete GET");

    const auto earlyBodyTooLarge = Http::inspectRequestFraming(
        "POST /v1 HTTP/1.1\r\nContent-Length: 100\r\n\r\n", Http::maxHeaderBytes, 16);
    expect(earlyBodyTooLarge.status == Http::FramingStatus::Invalid
            && earlyBodyTooLarge.error == Http::ParseErrorCode::BodyTooLarge,
        "framing rejects oversized Content-Length before body arrives");

    const auto te = Http::inspectRequestFraming(
        "POST /v1 HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n");
    expect(te.status == Http::FramingStatus::Invalid
            && te.error == Http::ParseErrorCode::UnsupportedTransferEncoding,
        "framing rejects Transfer-Encoding");

    const auto conflictCl = Http::inspectRequestFraming(
        "POST /v1 HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab");
    expect(conflictCl.status == Http::FramingStatus::Invalid
            && conflictCl.error == Http::ParseErrorCode::ConflictingContentLength,
        "framing rejects conflicting Content-Length");

    const auto badCl = Http::inspectRequestFraming(
        "POST /v1 HTTP/1.1\r\nContent-Length: xyz\r\n\r\n");
    expect(badCl.status == Http::FramingStatus::Invalid
            && badCl.error == Http::ParseErrorCode::InvalidContentLength,
        "framing rejects invalid Content-Length");

    const auto badLine = Http::inspectRequestFraming("BADLINE\r\n\r\n");
    expect(badLine.status == Http::FramingStatus::Invalid
            && badLine.error == Http::ParseErrorCode::MalformedRequestLine,
        "framing rejects malformed request line");

    const auto badVer = Http::inspectRequestFraming("POST /v1 HTTP/1.0\r\n\r\n");
    expect(badVer.status == Http::FramingStatus::Invalid
            && badVer.error == Http::ParseErrorCode::UnsupportedHttpVersion,
        "framing rejects HTTP/1.0");

    const auto badHeader = Http::inspectRequestFraming("POST /v1 HTTP/1.1\r\nNoColon\r\n\r\n");
    expect(badHeader.status == Http::FramingStatus::Invalid
            && badHeader.error == Http::ParseErrorCode::MalformedHeader,
        "framing rejects malformed header");
}

} // namespace

/// @brief Entry point for standalone `lib/http` unit tests (`REQ-001`, `REQ-003`, `REQ-004`, `REQ-007`, `REQ-010`, `REQ-011`).
/// @details Runs request parsing, error handling, Bearer extraction, and irreversible header commit tests.
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testParseValidRequests();
    testParseErrors();
    testBearerExtraction();
    testResponseWriter();
    testInspectRequestFraming();
    std::cout << "http_tests PASSED\n";
    return EXIT_SUCCESS;
}
