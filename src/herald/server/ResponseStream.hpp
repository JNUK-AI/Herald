#pragma once

// REQ-001-02, REQ-002-02, REQ-003-02, REQ-004-01, REQ-005-02, REQ-006-01, REQ-012-02, REQ-016-03, REQ-017-02, REQ-018-03.
#include "herald/server/InferenceServer.hpp"

#include "http/Parser.hpp"
#include "http/ResponseWriter.hpp"
#include "sse/SSEEncoder.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <utility>
#include <vector>

namespace herald::server {

/// @brief Returns the current Unix epoch timestamp in seconds.
/// @return Non-negative epoch seconds.
/// @throws None (noexcept).
/// @satisfies REQ-018-03
[[nodiscard]] inline std::uint64_t nowEpochSeconds() noexcept
{
    const std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    const std::chrono::seconds::rep secs            = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
    return secs > 0 ? static_cast<std::uint64_t>(secs) : 0;
}

/// @brief Produces a bounded, printable-ASCII single-line preview for diagnostic logs (`REQ-004-01`, `REQ-018-03`).
/// @param[in] text Input byte slice.
/// @param[in] maxBytes Maximum bytes included before truncation.
/// @param[in] stopAtNewline Stops at the first CR/LF when `true`.
/// @return Scrubbed printable preview string.
/// @throws std::bad_alloc if allocation fails.
/// @satisfies REQ-018-03
[[nodiscard]] inline std::string makeLogPreview(std::string_view text, std::size_t maxBytes, bool stopAtNewline = false)
{
    if (stopAtNewline) {
        const std::size_t eol = text.find_first_of("\r\n");
        if (eol != std::string_view::npos) {
            text = text.substr(0, eol);
        }
    }
    const std::size_t n = std::min(text.size(), maxBytes);
    std::string out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        out.push_back(((c >= 0x20U) && (c <= 0x7EU)) ? static_cast<char>(c) : '.');
    }
    return out;
}

/// @brief RAII scope guard decrementing an atomic in-flight request counter (`REQ-018-03`).
/// @satisfies REQ-001-02
class ActiveRequestGuard final {
public:
    /// @brief Increments `counter` on entry.
    /// @param[in,out] counter Atomic counter tracking active HTTP requests.
    /// @throws None (noexcept).
    explicit ActiveRequestGuard(std::atomic<std::uint64_t>& counter) noexcept
        : m_counter(counter)
    {
        m_counter.fetch_add(1, std::memory_order_relaxed);
    }

    /// @brief Decrements `counter` on scope exit.
    /// @throws None (noexcept).
    ~ActiveRequestGuard() noexcept
    {
        m_counter.fetch_sub(1, std::memory_order_relaxed);
    }

    ActiveRequestGuard(const ActiveRequestGuard&)            = delete;
    ActiveRequestGuard& operator=(const ActiveRequestGuard&) = delete;
    ActiveRequestGuard(ActiveRequestGuard&&)                 = delete;
    ActiveRequestGuard& operator=(ActiveRequestGuard&&)      = delete;

private:
    std::atomic<std::uint64_t>& m_counter; ///< Tracked active request counter.
};

/// @brief Maps an `EndpointRoute` to its canonical Prometheus label (`REQ-018-03`).
/// @param[in] route Matched endpoint route.
/// @return Static lowercase route label.
/// @throws None (noexcept).
/// @satisfies REQ-018-03
[[nodiscard]] inline std::string_view routeLabel(herald::types::EndpointRoute route) noexcept
{
    switch (route) {
    case herald::types::EndpointRoute::ChatCompletions:
        return "chat_completions";
    case herald::types::EndpointRoute::Embeddings:
        return "embeddings";
    case herald::types::EndpointRoute::Models:
        return "models";
    case herald::types::EndpointRoute::Health:
        return "health";
    case herald::types::EndpointRoute::Metrics:
        return "metrics";
    case herald::types::EndpointRoute::OptionsPreflight:
        return "options";
    default:
        return "unknown";
    }
}

/// @brief Mutable per-request state passed across `InferenceServer` step helpers (`REQ-001-02`).
/// @satisfies REQ-001-02
struct RequestContext {
    herald::types::RequestState state { herald::types::RequestState::Init }; ///< Current state-machine state.
    http::ResponseWriter writer; ///< HTTP/1.1 response/SSE writer enforcing commit boundary.
    sse::StreamEncoder sseEncoder; ///< SSE chunk and `[DONE]` encoder.
    std::chrono::steady_clock::time_point reqStart; ///< Monotonic request start timestamp.
    std::string_view rawHttp; ///< Raw inbound HTTP request bytes.
    const InferenceServer::FallibleWireSink* sink { nullptr }; ///< Optional incremental wire sink.
    bool allowKeepAlive { false }; ///< Permits persistent keep-alive when `true`.
    bool corsEnabled { false }; ///< Enables CORS headers and `OPTIONS` preflight when `true`.
    std::vector<http::Header> corsHeaders; ///< CORS headers for standard responses.
    std::vector<http::Header> preflightHeaders; ///< CORS headers for `204` preflight responses.
    std::string completionId; ///< Request-unique OpenAI completion identifier.
    std::uint64_t created { 0 }; ///< Epoch seconds stamped onto responses and chunks.
    http::Request httpReq; ///< Parsed HTTP/1.1 request.
    herald::types::EndpointRoute route { herald::types::EndpointRoute::ChatCompletions }; ///< Matched route.
    json::Value jsonRoot; ///< Parsed request JSON body.
    herald::types::ChatCompletionRequest chatReq; ///< Validated chat completion request.
    herald::types::EmbeddingRequest embedReq; ///< Validated embedding request (`REQ-025-04`).
    herald::runner::ModelRunner::GenerationOutput genOut; ///< Non-streaming or fallback generation output.
    herald::runner::EmbeddingRunner::EmbeddingOutput embedOut; ///< Computed embedding output (`REQ-025-04`).
    herald::types::APIError currentError; ///< Active pre-commit error envelope.
    std::string responseBody; ///< Serialised non-streaming body.
    std::string responseContentType { "application/json" }; ///< Response MIME type.
    std::string wireBytes; ///< Buffered wire bytes when no sink is supplied.
    bool slotHeld { false }; ///< `true` while holding a chat runner execution slot.
    bool embedSlotHeld { false }; ///< `true` while holding an embedding runner slot (`REQ-025-04`).
    bool headersSent { false }; ///< `true` once response headers are flushed.
    bool doneEmitted { false }; ///< `true` once SSE `[DONE]` is emitted.
    bool streamedIncrementally { false }; ///< `true` when tokens streamed live.
    bool sinkBroken { false }; ///< `true` once the transport sink returned `false`.
    bool parsedHttpOk { false }; ///< `true` after `parseAndRouteHttp` succeeded.
    bool isPreflight { false }; ///< `true` for CORS `OPTIONS` preflight responses.
    bool keepAliveResp { false }; ///< `true` when response permits connection reuse.
    std::string_view matchedRouteLabel { "unknown" }; ///< Prometheus route label.
    std::optional<std::uint64_t> ttftUs { }; ///< Measured time to first token in microseconds.
    std::optional<std::uint64_t> logPrefillUs { }; ///< Runner-measured prefill duration in microseconds.
    std::optional<std::uint64_t> logDecodeUs { }; ///< Runner-measured decode duration in microseconds.
    std::uint64_t logPromptTokens { 0 }; ///< Logged prompt tokens.
    std::uint64_t logCachedTokens { 0 }; ///< Logged cached prefix tokens.
    std::uint64_t logCompletionTokens { 0 }; ///< Logged completion tokens.
    http::StatusCode finalStatus { http::StatusCode::Ok }; ///< Final HTTP status code.
    std::string_view errorStage { }; ///< State name where an error occurred.

    /// @brief Emits wire bytes to the active sink or appends to `wireBytes`.
    /// @param[in] bytes Serialised HTTP or SSE wire slice.
    /// @throws std::bad_alloc if appending to `wireBytes` fails.
    void emitWire(std::string_view bytes)
    {
        if ((sink != nullptr) && (*sink != nullptr)) {
            if (!sinkBroken && !(*sink)(bytes)) {
                sinkBroken = true;
            }
            return;
        }
        wireBytes.append(bytes);
    }

    /// @brief Records a pre-commit error and transitions to `RequestState::SendError`.
    /// @param[in] err Error envelope to send.
    /// @param[in] stage Name of the failing state-machine stage.
    /// @throws None (noexcept).
    void fail(herald::types::APIError err, std::string_view stage) noexcept
    {
        currentError = std::move(err);
        errorStage   = stage;
        state        = herald::types::RequestState::SendError;
    }
};

/// @brief Streaming delta tracking state shared across SSE chunk emission (`REQ-003-02`, `REQ-013-03`).
/// @satisfies REQ-003-01
struct StreamDeltaState {
    bool firstDelta { true }; ///< Emits `role: "assistant"` only on the first delta chunk.
    std::uint64_t nextToolIdx { 0 }; ///< Monotonic tool-call delta index.
    bool emittedToolCall { false }; ///< Tracks whether any tool call delta was emitted.
    herald::types::FinishReason finalReason { herald::types::FinishReason::Stop }; ///< Terminal finish reason.
};

/// @brief Populates CORS response and preflight headers when `corsOrigin` is valid (`REQ-017-02`).
/// @param[in] config Server runtime configuration.
/// @param[in,out] ctx Request context receiving configured CORS headers.
/// @throws std::bad_alloc if header copying fails.
/// @satisfies REQ-017-02
inline void configureCors(const ServerConfig& config, RequestContext& ctx)
{
    ctx.corsEnabled = config.corsOrigin.has_value()
        && !config.corsOrigin->empty()
        && (config.corsOrigin->find_first_of("\r\n") == std::string::npos);
    if (!ctx.corsEnabled) {
        return;
    }
    ctx.corsHeaders.push_back(http::Header { .name = "Access-Control-Allow-Origin", .value = *config.corsOrigin });
    ctx.preflightHeaders.push_back(http::Header { .name = "Access-Control-Allow-Origin", .value = *config.corsOrigin });
    ctx.preflightHeaders.push_back(http::Header { .name = "Access-Control-Allow-Methods", .value = "GET, POST, OPTIONS" });
    ctx.preflightHeaders.push_back(http::Header { .name = "Access-Control-Allow-Headers", .value = "Authorization, Content-Type" });
    ctx.preflightHeaders.push_back(http::Header { .name = "Access-Control-Max-Age", .value = "86400" });
}

/// @brief Builds a `ChoiceDelta` from one non-final `TokenEvent` (`REQ-003-02`, `REQ-016-03`).
/// @param[in] ev Token event to convert.
/// @param[in,out] delta Streaming delta state tracking role and tool index.
/// @return Populated `ChoiceDelta`.
/// @throws std::bad_alloc if string or vector allocation fails.
/// @satisfies REQ-003-01
[[nodiscard]] inline herald::types::ChoiceDelta buildChoiceDelta(const herald::types::TokenEvent& ev, StreamDeltaState& delta)
{
    herald::types::ChoiceDelta choiceDelta;
    choiceDelta.index = 0;
    choiceDelta.role  = delta.firstDelta ? std::optional<herald::types::MessageRole>(herald::types::MessageRole::Assistant) : std::nullopt;
    if (ev.isReasoning) {
        choiceDelta.reasoningContent = ev.text;
    } else if (ev.toolCall) {
        delta.emittedToolCall = true;
        choiceDelta.toolCalls.push_back(herald::types::ToolCallDelta {
            .index             = delta.nextToolIdx++,
            .id                = ev.toolCall->id,
            .type              = ev.toolCall->type,
            .functionName      = ev.toolCall->function.name,
            .functionArguments = ev.toolCall->function.arguments });
    } else {
        choiceDelta.content = ev.text;
    }
    delta.firstDelta = false;
    return choiceDelta;
}

/// @brief Encodes and emits one `TokenEvent` as an SSE chunk (`REQ-003-02`, `REQ-016-03`).
/// @param[in] ev Token event to encode.
/// @param[in] serializer JSON chunk serialiser.
/// @param[in,out] delta Tracking state for role and tool indices.
/// @param[in,out] ctx Active request context.
/// @throws std::bad_alloc if JSON or SSE formatting fails.
/// @satisfies REQ-003-02
inline void emitSseEventChunk(
    const herald::types::TokenEvent& ev,
    const herald::protocol::ResponseSerializer& serializer,
    StreamDeltaState& delta,
    RequestContext& ctx)
{
    if (ev.isFinal) {
        if (ev.finishReason) {
            delta.finalReason = *ev.finishReason;
        }
        return;
    }
    // REQ-003-02, REQ-003-03: An empty non-final event either flushes headers on the first buffered
    // token (e.g. `<tool_call>`) or emits a WHATWG HTML §9.2 SSE keep-alive comment once headers are live.
    herald::types::ChoiceDelta choiceDelta;
    if (!ev.isReasoning && !ev.toolCall.has_value() && ev.text.empty()) {
        if (!delta.firstDelta) {
            const std::expected<std::string_view, http::WriteErrorCode> ka = ctx.writer.writeStreamChunk(": keep-alive\n\n");
            if (ka.has_value()) {
                ctx.emitWire(*ka);
            }
            return;
        }
        choiceDelta.index = 0;
        choiceDelta.role  = herald::types::MessageRole::Assistant;
        delta.firstDelta  = false;
    } else {
        choiceDelta = buildChoiceDelta(ev, delta);
    }
    const herald::types::ChatCompletionChunk chunk {
        .id = ctx.completionId, .object = "chat.completion.chunk", .created = ctx.created, .model = ctx.chatReq.model, .choices = { std::move(choiceDelta) }
    };
    const std::expected<std::string, herald::types::APIError> json = serializer.serializeChunk(chunk);
    if (!json) {
        return;
    }
    const std::expected<std::string, sse::EncodeError> frame = ctx.sseEncoder.encodeChunk(*json);
    if (!frame) {
        return;
    }
    const std::expected<std::string_view, http::WriteErrorCode> out = ctx.writer.writeStreamChunk(*frame);
    if (out.has_value()) {
        ctx.emitWire(*out);
    }
}

/// @brief Writes a terminal SSE frame containing `payload` and `[DONE]` (`REQ-003-02`).
/// @param[in] payload Final JSON payload before `[DONE]`.
/// @param[in,out] ctx Active request context.
/// @throws std::bad_alloc if SSE encoding fails.
/// @satisfies REQ-003-02
inline void emitFinalSseFrame(std::string_view payload, RequestContext& ctx)
{
    const std::expected<std::string, sse::EncodeError> finished = ctx.sseEncoder.finishWithFinalChunk(payload);
    if (!finished) {
        return;
    }
    const std::expected<std::string_view, http::WriteErrorCode> out = ctx.writer.writeStreamChunk(*finished);
    if (out.has_value()) {
        ctx.emitWire(*out);
    }
    ctx.doneEmitted = ctx.sseEncoder.doneEmitted();
}

/// @brief Emits the terminal SSE finish chunk, optional usage chunk, and `[DONE]` marker (`REQ-003-02`, `REQ-012-02`).
/// @param[in] serializer JSON chunk serialiser.
/// @param[in] delta Final delta tracking state.
/// @param[in] usage Optional token usage attached when `streamIncludeUsage` is `true`.
/// @param[in,out] ctx Active request context.
/// @throws std::bad_alloc if JSON or SSE formatting fails.
/// @satisfies REQ-003-02
inline void emitSseTrailer(
    const herald::protocol::ResponseSerializer& serializer,
    StreamDeltaState& delta,
    const std::optional<herald::types::TokenUsage>& usage,
    RequestContext& ctx)
{
    if (delta.emittedToolCall && (delta.finalReason == herald::types::FinishReason::Stop)) {
        delta.finalReason = herald::types::FinishReason::ToolCalls;
    }
    const herald::types::ChatCompletionChunk finalChunk {
        .id = ctx.completionId, .object = "chat.completion.chunk", .created = ctx.created, .model = ctx.chatReq.model, .choices = { herald::types::ChoiceDelta { .index = 0, .role = delta.firstDelta ? std::optional<herald::types::MessageRole>(herald::types::MessageRole::Assistant) : std::nullopt, .content = std::nullopt, .toolCalls = { }, .finishReason = delta.finalReason } }
    };
    const std::string fallback = R"({"id":")" + ctx.completionId + R"(","object":"chat.completion.chunk","created":)"
        + std::to_string(ctx.created) + R"(,"model":")" + ctx.chatReq.model
        + R"(","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})";
    const std::expected<std::string, herald::types::APIError> finalJson = serializer.serializeChunk(finalChunk);
    const std::string_view finalPayload                                 = finalJson ? std::string_view(*finalJson) : std::string_view(fallback);
    if (!ctx.chatReq.streamIncludeUsage || !usage.has_value()) {
        emitFinalSseFrame(finalPayload, ctx);
        return;
    }
    const std::expected<std::string, sse::EncodeError> frame = ctx.sseEncoder.encodeChunk(finalPayload);
    if (frame.has_value()) {
        const std::expected<std::string_view, http::WriteErrorCode> out = ctx.writer.writeStreamChunk(*frame);
        if (out.has_value()) {
            ctx.emitWire(*out);
        }
    }
    const herald::types::ChatCompletionChunk usageChunk {
        .id = ctx.completionId, .object = "chat.completion.chunk", .created = ctx.created, .model = ctx.chatReq.model, .choices = { }, .usage = *usage
    };
    const std::expected<std::string, herald::types::APIError> usageJson = serializer.serializeChunk(usageChunk);
    if (usageJson.has_value()) {
        emitFinalSseFrame(*usageJson, ctx);
    }
}

/// @brief Commits `200 text/event-stream` headers once and records TTFT (`REQ-003-02`).
/// @param[in,out] ctx Active request context.
/// @return `true` if headers are committed, `false` on writer error.
/// @throws std::bad_alloc if header formatting fails.
/// @satisfies REQ-003-03
[[nodiscard]] inline bool ensureSseHeadersCommitted(RequestContext& ctx)
{
    if (ctx.headersSent) {
        return true;
    }
    const std::expected<std::string, http::WriteErrorCode> sseHeaders = ctx.writer.commitEventStreamHeaders(ctx.corsHeaders);
    if (!sseHeaders) {
        ctx.currentError = herald::types::makeApiError(
            http::StatusCode::InternalServerError, std::string(http::describeWriteError(sseHeaders.error())),
            "server_error", "sse_commit_failed");
        return false;
    }
    ctx.emitWire(*sseHeaders);
    ctx.headersSent           = true;
    ctx.finalStatus           = http::StatusCode::Ok;
    ctx.streamedIncrementally = true;
    if (!ctx.ttftUs) {
        const std::chrono::microseconds::rep elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - ctx.reqStart)
                                                           .count();
        ctx.ttftUs = elapsed > 0 ? static_cast<std::uint64_t>(elapsed) : 0ULL;
    }
    return true;
}

/// @brief Computes elapsed request duration in microseconds.
/// @param[in] start Monotonic start timestamp.
/// @return Non-negative duration in microseconds.
/// @throws None (noexcept).
/// @satisfies REQ-018-02
[[nodiscard]] inline std::uint64_t elapsedUs(std::chrono::steady_clock::time_point start) noexcept
{
    const std::chrono::microseconds::rep raw = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start)
                                                   .count();
    return raw > 0 ? static_cast<std::uint64_t>(raw) : 0ULL;
}

/// @brief Computes prefill tokens-per-second rate for structured logs (`REQ-018-03`).
/// @param[in] ctx Completed request context.
/// @return Finite prefill rate in tokens per second, or `0.0` when unavailable.
/// @throws None (noexcept).
/// @satisfies REQ-018-03
[[nodiscard]] inline double computePrefillRate(const RequestContext& ctx) noexcept
{
    const std::uint64_t uncached = (ctx.logPromptTokens > ctx.logCachedTokens) ? (ctx.logPromptTokens - ctx.logCachedTokens) : 0ULL;
    if (uncached == 0) {
        return 0.0;
    }
    const std::optional<std::uint64_t> us = ctx.logPrefillUs.has_value() ? ctx.logPrefillUs : ctx.ttftUs;
    if (!us.has_value() || (*us == 0)) {
        return 0.0;
    }
    const double rate = static_cast<double>(uncached) / (static_cast<double>(*us) / 1e6);
    return std::isfinite(rate) ? rate : 0.0;
}

/// @brief Computes decode tokens-per-second rate for structured logs (`REQ-018-03`).
/// @param[in] ctx Completed request context.
/// @param[in] durationUs Total wall-clock duration in microseconds.
/// @return Finite decode rate in tokens per second, or `0.0` when unavailable.
/// @throws None (noexcept).
/// @satisfies REQ-018-03
[[nodiscard]] inline double computeDecodeRate(const RequestContext& ctx, std::uint64_t durationUs) noexcept
{
    if (ctx.logCompletionTokens == 0) {
        return 0.0;
    }
    const std::uint64_t decToks = (ctx.logCompletionTokens > 1) ? (ctx.logCompletionTokens - 1) : ctx.logCompletionTokens;
    double rate                 = 0.0;
    if (ctx.logDecodeUs.has_value()) {
        rate = (*ctx.logDecodeUs > 0) ? (static_cast<double>(decToks) / (static_cast<double>(*ctx.logDecodeUs) / 1e6)) : 0.0;
    } else if (ctx.ttftUs.has_value() && (durationUs > *ctx.ttftUs)) {
        rate = static_cast<double>(decToks) / (static_cast<double>(durationUs - *ctx.ttftUs) / 1e6);
    } else if (durationUs > 0) {
        rate = static_cast<double>(ctx.logCompletionTokens) / (static_cast<double>(durationUs) / 1e6);
    } else {
        // Leave decode rate at 0.0 when no elapsed time was recorded.
    }
    return std::isfinite(rate) ? rate : 0.0;
}

/// @brief Computes prefill and decode tokens-per-second rates for structured logs (`REQ-018-03`).
/// @param[in] ctx Completed request context.
/// @param[in] durationUs Total wall-clock duration in microseconds.
/// @return Pair of `{prefillTokPerSec, decodeTokPerSec}`.
/// @throws None (noexcept).
/// @satisfies REQ-018-03
[[nodiscard]] inline std::pair<double, double> computeLogRates(const RequestContext& ctx, std::uint64_t durationUs) noexcept
{
    return { computePrefillRate(ctx), computeDecodeRate(ctx, durationUs) };
}

/// @brief Appends error diagnostic metadata to a structured access log object (`REQ-004-01`, `REQ-018-03`).
/// @param[in] ctx Completed failing request context.
/// @param[in,out] logObj JSON object receiving error attributes.
/// @throws std::bad_alloc if growing JSON containers fails.
/// @satisfies REQ-018-03
inline void appendErrorLogFields(const RequestContext& ctx, json::Value::Object& logObj)
{
    logObj.emplace_back("error_stage", json::Value(ctx.errorStage));
    logObj.emplace_back("error_type", json::Value(ctx.currentError.type));
    if (ctx.currentError.code) {
        logObj.emplace_back("error_code", json::Value(*ctx.currentError.code));
    }
    if (ctx.currentError.param) {
        logObj.emplace_back("error_param", json::Value(*ctx.currentError.param));
    }
    logObj.emplace_back("error_message", json::Value(ctx.currentError.message));
    if (!ctx.parsedHttpOk) {
        logObj.emplace_back("raw_bytes", json::Value(static_cast<std::int64_t>(ctx.rawHttp.size())));
        logObj.emplace_back("request_line_preview", json::Value(makeLogPreview(ctx.rawHttp, 160, true)));
        return;
    }
    if ((ctx.errorStage != "ParseJSON") && (ctx.errorStage != "ValidateSchema") && (ctx.errorStage != "ValidateParams")) {
        return;
    }
    logObj.emplace_back("body_bytes", json::Value(static_cast<std::int64_t>(ctx.httpReq.body.size())));
    if (ctx.errorStage == "ParseJSON") {
        logObj.emplace_back("body_preview", json::Value(makeLogPreview(ctx.httpReq.body, 200, false)));
        return;
    }
    if (ctx.jsonRoot.isObject()) {
        json::Value::Array keys;
        keys.reserve(ctx.jsonRoot.asObject().size());
        for (const std::pair<std::string, json::Value>& entry : ctx.jsonRoot.asObject()) {
            keys.emplace_back(entry.first);
        }
        logObj.emplace_back("request_keys", json::Value(std::move(keys)));
    }
}

/// @brief Builds the structured JSON access log string for a completed request (`REQ-018-03`).
/// @param[in] ctx Completed request context.
/// @param[in] durationUs Total request duration in microseconds.
/// @return Serialised JSON line if encoding succeeded.
/// @throws std::bad_alloc if building JSON fails.
/// @satisfies REQ-018-03
[[nodiscard]] inline std::expected<std::string, json::SerializeErrorCode> buildAccessLogJson(
    const RequestContext& ctx,
    std::uint64_t durationUs)
{
    const std::pair<double, double> rates = computeLogRates(ctx, durationUs);
    std::string_view logPath              = ctx.parsedHttpOk ? std::string_view(ctx.httpReq.target) : std::string_view("/");
    const std::size_t qpos                = logPath.find('?');
    if (qpos != std::string_view::npos) {
        logPath = logPath.substr(0, qpos);
    }
    const double durationMs = static_cast<double>(durationUs) / 1000.0;
    json::Value::Object logObj;
    logObj.emplace_back("ts", json::Value(static_cast<std::int64_t>(nowEpochSeconds())));
    logObj.emplace_back("method", json::Value(ctx.parsedHttpOk ? http::methodName(ctx.httpReq.method) : std::string_view("INVALID")));
    logObj.emplace_back("path", json::Value(logPath));
    logObj.emplace_back("status", json::Value(static_cast<std::int64_t>(static_cast<std::uint16_t>(ctx.finalStatus))));
    logObj.emplace_back("stream", json::Value(ctx.chatReq.stream));
    logObj.emplace_back("duration_ms", json::Value(std::isfinite(durationMs) ? durationMs : 0.0));
    logObj.emplace_back("ttft_ms", ctx.ttftUs ? json::Value(static_cast<double>(*ctx.ttftUs) / 1000.0) : json::Value(nullptr));
    logObj.emplace_back("prefill_ms", ctx.logPrefillUs ? json::Value(static_cast<double>(*ctx.logPrefillUs) / 1000.0) : json::Value(nullptr));
    logObj.emplace_back("decode_ms", ctx.logDecodeUs ? json::Value(static_cast<double>(*ctx.logDecodeUs) / 1000.0) : json::Value(nullptr));
    logObj.emplace_back("prompt_tokens", json::Value(static_cast<std::int64_t>(ctx.logPromptTokens)));
    logObj.emplace_back("cached_tokens", json::Value(static_cast<std::int64_t>(ctx.logCachedTokens)));
    logObj.emplace_back("completion_tokens", json::Value(static_cast<std::int64_t>(ctx.logCompletionTokens)));
    logObj.emplace_back("prefill_tokens_per_sec", json::Value(rates.first));
    logObj.emplace_back("decode_tokens_per_sec", json::Value(rates.second));
    logObj.emplace_back("tokens_per_sec", json::Value(rates.second));
    if (static_cast<int>(static_cast<std::uint16_t>(ctx.finalStatus)) >= 400) {
        appendErrorLogFields(ctx, logObj);
    }
    return json::serialize(json::Value(std::move(logObj)));
}

} // namespace herald::server
