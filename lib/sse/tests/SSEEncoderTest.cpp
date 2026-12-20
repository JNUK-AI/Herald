#include "sse/SSEEncoder.hpp"

#include <cstdlib>
#include <iostream>
#include <string_view>

/// @brief Minimal standalone test helpers for `lib/sse` (`REQ-007`, `REQ-010`, `REQ-011`).
/// @details Uses only the C++23 standard library (`ISO/IEC 14882:2024`) with zero third-party
///          testing frameworks.
namespace {

/// @brief Verifies a boolean test condition and aborts with diagnostics on failure.
/// @details Reports the failed condition label to `std::cerr` and terminates immediately with
///          `EXIT_FAILURE` so CTest flags the failing assertion (`REQ-003`, `REQ-011`).
/// @param[in] condition Predicate expected to evaluate to `true`.
/// @param[in] label Descriptive assertion label for diagnostic output.
/// @throws None (terminates process on failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Tests `SSE::formatDataFrame` valid output and empty/CR/LF rejections (`REQ-003`, `SSE-001`).
/// @details Verifies `WHATWG HTML §9.2.6` canonical `data: <payload>\n\n` framing and error
///          reporting for empty payloads and embedded `\n` / `\r` characters.
/// @throws None (aborts via `expect` on failure).
void testFormatDataFrame()
{
    const auto ok = SSE::formatDataFrame(R"({"id":"c1"})");
    expect(ok.has_value(), "formatDataFrame accepts single-line JSON");
    expect(*ok == "data: {\"id\":\"c1\"}\n\n", "formatDataFrame emits canonical data frame");

    const auto empty = SSE::formatDataFrame("");
    expect(!empty.has_value() && empty.error() == SSE::EncodeError::EmptyPayload,
        "formatDataFrame rejects empty payload");

    const auto withLf = SSE::formatDataFrame("{\"a\":1}\n{\"b\":2}");
    expect(!withLf.has_value() && withLf.error() == SSE::EncodeError::ContainsEmbeddedNewline,
        "formatDataFrame rejects embedded LF");

    const auto withCr = SSE::formatDataFrame("{\"a\":1}\r{\"b\":2}");
    expect(!withCr.has_value() && withCr.error() == SSE::EncodeError::ContainsEmbeddedNewline,
        "formatDataFrame rejects embedded CR");

    expect(!SSE::describeError(SSE::EncodeError::EmptyPayload).empty(), "describeError EmptyPayload");
    expect(!SSE::describeError(SSE::EncodeError::ContainsEmbeddedNewline).empty(), "describeError ContainsEmbeddedNewline");
    expect(!SSE::describeError(SSE::EncodeError::InvalidState).empty(), "describeError InvalidState");
}

/// @brief Tests multi-chunk streaming followed by `encodeFinalChunk` and `encodeDone` (`REQ-003`, `SSE-002`).
/// @details Exercises `Open -> Open -> Finalized -> Closed` transitions matching
///          `lib/sse/model/SSEEncoder.tla` and verifies state queries at every step.
/// @throws None (aborts via `expect` on failure).
void testStepwiseStreamLifecycle()
{
    SSE::StreamEncoder encoder;
    expect(encoder.state() == SSE::StreamState::Open, "initial state is Open");
    expect(encoder.chunkCount() == 0, "initial chunkCount is 0");
    expect(!encoder.doneEmitted(), "initial doneEmitted is false");

    // Open -> encodeDone must fail before final_chunk (DoneOnlyLastInv).
    const auto prematureDone = encoder.encodeDone();
    expect(!prematureDone.has_value() && prematureDone.error() == SSE::EncodeError::InvalidState,
        "encodeDone rejected while Open");

    const auto c1 = encoder.encodeChunk(R"({"delta":"hi"})");
    expect(c1.has_value() && *c1 == "data: {\"delta\":\"hi\"}\n\n", "first chunk formatted");
    expect(encoder.chunkCount() == 1, "chunkCount incremented to 1");
    expect(encoder.state() == SSE::StreamState::Open, "state remains Open after chunk");

    // Invalid chunk payload must not mutate state or chunkCount.
    const auto badChunk = encoder.encodeChunk("bad\nchunk");
    expect(!badChunk.has_value() && badChunk.error() == SSE::EncodeError::ContainsEmbeddedNewline,
        "invalid chunk rejected");
    expect(encoder.chunkCount() == 1, "chunkCount unchanged after rejected chunk");
    expect(encoder.state() == SSE::StreamState::Open, "state unchanged after rejected chunk");

    const auto c2 = encoder.encodeChunk(R"({"delta":"!"})");
    expect(c2.has_value() && *c2 == "data: {\"delta\":\"!\"}\n\n", "second chunk formatted");
    expect(encoder.chunkCount() == 2, "chunkCount incremented to 2");

    // Open -> Finalized via encodeFinalChunk.
    const auto fin = encoder.encodeFinalChunk(R"({"finish_reason":"stop"})");
    expect(fin.has_value() && *fin == "data: {\"finish_reason\":\"stop\"}\n\n", "final chunk formatted");
    expect(encoder.state() == SSE::StreamState::Finalized, "state is Finalized");
    expect(!encoder.doneEmitted(), "doneEmitted still false while Finalized");

    // Invalid transitions while Finalized (NoChunkAfterFinalInv).
    const auto chunkAfterFinal = encoder.encodeChunk(R"({"delta":"late"})");
    expect(!chunkAfterFinal.has_value() && chunkAfterFinal.error() == SSE::EncodeError::InvalidState,
        "encodeChunk rejected while Finalized");
    const auto doubleFinal = encoder.encodeFinalChunk(R"({"finish_reason":"stop"})");
    expect(!doubleFinal.has_value() && doubleFinal.error() == SSE::EncodeError::InvalidState,
        "encodeFinalChunk rejected while Finalized");
    const auto atomicAfterFinal = encoder.finishWithFinalChunk(R"({"finish_reason":"stop"})");
    expect(!atomicAfterFinal.has_value() && atomicAfterFinal.error() == SSE::EncodeError::InvalidState,
        "finishWithFinalChunk rejected while Finalized");

    // Finalized -> Closed via encodeDone.
    const auto done = encoder.encodeDone();
    expect(done.has_value() && *done == SSE::doneFrame, "encodeDone emits canonical [DONE] frame");
    expect(encoder.state() == SSE::StreamState::Closed, "state is Closed");
    expect(encoder.doneEmitted(), "doneEmitted is true when Closed");

    // All encoding operations rejected while Closed.
    const auto chunkAfterClose = encoder.encodeChunk(R"({"delta":"x"})");
    expect(!chunkAfterClose.has_value() && chunkAfterClose.error() == SSE::EncodeError::InvalidState,
        "encodeChunk rejected while Closed");
    const auto finalAfterClose = encoder.encodeFinalChunk(R"({"finish_reason":"stop"})");
    expect(!finalAfterClose.has_value() && finalAfterClose.error() == SSE::EncodeError::InvalidState,
        "encodeFinalChunk rejected while Closed");
    const auto doneAfterClose = encoder.encodeDone();
    expect(!doneAfterClose.has_value() && doneAfterClose.error() == SSE::EncodeError::InvalidState,
        "encodeDone rejected while Closed");
    const auto atomicAfterClose = encoder.finishWithFinalChunk(R"({"finish_reason":"stop"})");
    expect(!atomicAfterClose.has_value() && atomicAfterClose.error() == SSE::EncodeError::InvalidState,
        "finishWithFinalChunk rejected while Closed");
}

/// @brief Tests atomic `finishWithFinalChunk` for 0-chunk and multi-chunk streams (`REQ-003`, `SSE-002`).
/// @details Confirms invalid payloads do not mutate state and valid payloads transition
///          `Open -> Closed` while emitting both the final chunk and `data: [DONE]\n\n`.
/// @throws None (aborts via `expect` on failure).
void testAtomicFinish()
{
    SSE::StreamEncoder zeroChunkEncoder;
    const auto badFinish = zeroChunkEncoder.finishWithFinalChunk("");
    expect(!badFinish.has_value() && badFinish.error() == SSE::EncodeError::EmptyPayload,
        "finishWithFinalChunk rejects empty payload");
    expect(zeroChunkEncoder.state() == SSE::StreamState::Open,
        "state remains Open after rejected finishWithFinalChunk");
    expect(!zeroChunkEncoder.doneEmitted(), "doneEmitted remains false after rejected finishWithFinalChunk");

    const auto okZero = zeroChunkEncoder.finishWithFinalChunk(R"({"finish_reason":"length"})");
    expect(okZero.has_value() && *okZero == "data: {\"finish_reason\":\"length\"}\n\ndata: [DONE]\n\n",
        "0-chunk finishWithFinalChunk emits final chunk and [DONE]");
    expect(zeroChunkEncoder.state() == SSE::StreamState::Closed, "0-chunk stream is Closed");
    expect(zeroChunkEncoder.doneEmitted(), "0-chunk stream doneEmitted is true");
    expect(zeroChunkEncoder.chunkCount() == 0, "0-chunk stream chunkCount is 0");

    SSE::StreamEncoder multiChunkEncoder;
    expect(multiChunkEncoder.encodeChunk(R"({"delta":"a"})").has_value(), "multi-chunk delta accepted");
    const auto okMulti = multiChunkEncoder.finishWithFinalChunk(R"({"finish_reason":"stop"})");
    expect(okMulti.has_value() && *okMulti == "data: {\"finish_reason\":\"stop\"}\n\ndata: [DONE]\n\n",
        "multi-chunk finishWithFinalChunk emits final chunk and [DONE]");
    expect(multiChunkEncoder.state() == SSE::StreamState::Closed, "multi-chunk stream is Closed");
    expect(multiChunkEncoder.doneEmitted(), "multi-chunk stream doneEmitted is true");
    expect(multiChunkEncoder.chunkCount() == 1, "multi-chunk stream chunkCount is 1");
}

} // namespace

/// @brief Entry point for standalone `lib/sse` unit tests (`REQ-003`, `REQ-007`, `REQ-010`, `REQ-011`).
/// @details Runs framing, stepwise lifecycle, and atomic termination tests against `SSE::StreamEncoder`.
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testFormatDataFrame();
    testStepwiseStreamLifecycle();
    testAtomicFinish();
    std::cout << "sse_tests PASSED\n";
    return EXIT_SUCCESS;
}
