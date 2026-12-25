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

namespace {

    /// @brief Returns the current Unix epoch timestamp in seconds.
    /// @return Non-negative epoch seconds.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint64_t nowEpochSeconds() noexcept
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
    [[nodiscard]] std::string makeLogPreview(std::string_view text, std::size_t maxBytes, bool stopAtNewline = false)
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
    [[nodiscard]] std::string_view routeLabel(herald::types::EndpointRoute route) noexcept
    {
        switch (route) {
        case herald::types::EndpointRoute::ChatCompletions:
            return "chat_completions";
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
        herald::runner::ModelRunner::GenerationOutput genOut; ///< Non-streaming or fallback generation output.
        herald::types::APIError currentError; ///< Active pre-commit error envelope.
        std::string responseBody; ///< Serialised non-streaming body.
        std::string responseContentType { "application/json" }; ///< Response MIME type.
        std::string wireBytes; ///< Buffered wire bytes when no sink is supplied.
        bool slotHeld { false }; ///< `true` while holding a runner execution slot.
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
    void configureCors(const ServerConfig& config, RequestContext& ctx)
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
    [[nodiscard]] herald::types::ChoiceDelta buildChoiceDelta(const herald::types::TokenEvent& ev, StreamDeltaState& delta)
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
    void emitSseEventChunk(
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
    void emitFinalSseFrame(std::string_view payload, RequestContext& ctx)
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
    void emitSseTrailer(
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
    [[nodiscard]] bool ensureSseHeadersCommitted(RequestContext& ctx)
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
    [[nodiscard]] std::uint64_t elapsedUs(std::chrono::steady_clock::time_point start) noexcept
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
    [[nodiscard]] double computePrefillRate(const RequestContext& ctx) noexcept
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
    [[nodiscard]] double computeDecodeRate(const RequestContext& ctx, std::uint64_t durationUs) noexcept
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
    [[nodiscard]] std::pair<double, double> computeLogRates(const RequestContext& ctx, std::uint64_t durationUs) noexcept
    {
        return { computePrefillRate(ctx), computeDecodeRate(ctx, durationUs) };
    }

    /// @brief Appends error diagnostic metadata to a structured access log object (`REQ-004-01`, `REQ-018-03`).
    /// @param[in] ctx Completed failing request context.
    /// @param[in,out] logObj JSON object receiving error attributes.
    /// @throws std::bad_alloc if growing JSON containers fails.
    void appendErrorLogFields(const RequestContext& ctx, json::Value::Object& logObj)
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
    [[nodiscard]] std::expected<std::string, json::SerializeErrorCode> buildAccessLogJson(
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

    /// @brief Handles `RequestState::ParseHTTP` and immediate non-chat routes (`REQ-001-02`, `REQ-012-02`, `REQ-017-02`, `REQ-018-03`).
    /// @param[in] handler Request HTTP/JSON handler.
    /// @param[in] serializer JSON response serialiser.
    /// @param[in] metricsRenderer Callback producing Prometheus exposition text.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if formatting responses fails.
    void stepParseHttp(
        const herald::protocol::RequestHandler& handler,
        const herald::protocol::ResponseSerializer& serializer,
        const std::function<std::string()>& metricsRenderer,
        RequestContext& ctx)
    {
        std::expected<herald::protocol::RoutedHttpRequest, herald::types::APIError> res = handler.parseAndRouteHttp(ctx.rawHttp, ctx.corsEnabled);
        if (!res) {
            ctx.fail(std::move(res.error()), "ParseHTTP");
            return;
        }
        ctx.parsedHttpOk      = true;
        ctx.route             = res->route;
        ctx.matchedRouteLabel = routeLabel(ctx.route);
        ctx.httpReq           = std::move(res->request);
        if (ctx.route == herald::types::EndpointRoute::OptionsPreflight) {
            ctx.isPreflight = true;
            ctx.finalStatus = http::StatusCode::NoContent;
            ctx.state       = herald::types::RequestState::SendResponse;
        } else if (ctx.route == herald::types::EndpointRoute::Metrics) {
            ctx.responseContentType = "text/plain; version=0.0.4; charset=utf-8";
            ctx.responseBody        = metricsRenderer();
            ctx.finalStatus         = http::StatusCode::Ok;
            ctx.state               = herald::types::RequestState::SendResponse;
        } else if (ctx.route == herald::types::EndpointRoute::Health) {
            std::expected<std::string, herald::types::APIError> healthJson = serializer.serializeHealth(herald::types::HealthResponse { .status = "ok" });
            if (!healthJson) {
                ctx.fail(std::move(healthJson.error()), "Serialize");
                return;
            }
            ctx.responseBody = std::move(*healthJson);
            ctx.finalStatus  = http::StatusCode::Ok;
            ctx.state        = herald::types::RequestState::SendResponse;
        } else {
            ctx.state = herald::types::RequestState::ValidateAuth;
        }
    }

    /// @brief Handles `RequestState::ValidateAuth` and `GET /v1/models` (`REQ-004-02`, `REQ-012-02`).
    /// @param[in] handler Request HTTP/auth handler.
    /// @param[in] serializer JSON response serialiser.
    /// @param[in] config Server runtime configuration.
    /// @param[in] startedAt Server startup epoch timestamp.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if formatting responses fails.
    void stepValidateAuth(
        const herald::protocol::RequestHandler& handler,
        const herald::protocol::ResponseSerializer& serializer,
        const ServerConfig& config,
        std::uint64_t startedAt,
        RequestContext& ctx)
    {
        const std::optional<std::string_view> expected       = config.bearerToken ? std::optional<std::string_view>(*config.bearerToken) : std::nullopt;
        std::expected<void, herald::types::APIError> authRes = handler.validateAuth(ctx.httpReq, expected);
        if (!authRes) {
            ctx.fail(std::move(authRes.error()), "ValidateAuth");
            return;
        }
        if (ctx.route != herald::types::EndpointRoute::Models) {
            ctx.state = herald::types::RequestState::ParseJSON;
            return;
        }
        herald::types::ModelsListResponse listResp;
        listResp.data.push_back(herald::types::ModelInfo { .id = config.modelId, .object = "model", .created = startedAt, .ownedBy = "herald" });
        std::expected<std::string, herald::types::APIError> modelsJson = serializer.serializeModelsList(listResp);
        if (!modelsJson) {
            ctx.fail(std::move(modelsJson.error()), "Serialize");
            return;
        }
        ctx.responseBody = std::move(*modelsJson);
        ctx.finalStatus  = http::StatusCode::Ok;
        ctx.state        = herald::types::RequestState::SendResponse;
    }

    /// @brief Copies usage telemetry fields into `RequestContext` (`REQ-018-03`).
    /// @param[in] usage Completed token usage.
    /// @param[in,out] ctx Request context receiving log counters.
    /// @throws None (noexcept).
    void recordLogUsage(const herald::types::TokenUsage& usage, RequestContext& ctx) noexcept
    {
        ctx.logPromptTokens     = usage.promptTokens;
        ctx.logCachedTokens     = usage.cachedTokens;
        ctx.logCompletionTokens = usage.completionTokens;
        ctx.logPrefillUs        = usage.prefillUs;
        ctx.logDecodeUs         = usage.decodeUs;
    }

    /// @brief Handles `RequestState::Generate` for both streaming and non-streaming requests (`REQ-003-02`, `REQ-005-02`).
    /// @param[in,out] runner Active model execution backend.
    /// @param[in] serializer JSON response/chunk serialiser.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if formatting responses fails.
    void stepGenerate(
        herald::runner::ModelRunner& runner,
        const herald::protocol::ResponseSerializer& serializer,
        RequestContext& ctx)
    {
        if (!ctx.chatReq.stream) {
            std::expected<herald::runner::ModelRunner::GenerationOutput, herald::types::APIError> res = runner.generate(ctx.chatReq);
            if (!res) {
                ctx.fail(std::move(res.error()), "Generate");
                return;
            }
            ctx.genOut = std::move(*res);
            recordLogUsage(ctx.genOut.usage, ctx);
            ctx.state = herald::types::RequestState::Serialize;
            return;
        }
        StreamDeltaState delta;
        std::expected<herald::types::TokenUsage, herald::types::APIError> res = runner.generateStreaming(ctx.chatReq, [&](const herald::types::TokenEvent& ev) {
            if (!ensureSseHeadersCommitted(ctx)) {
                return false;
            }
            emitSseEventChunk(ev, serializer, delta, ctx);
            return !ctx.sinkBroken;
        });
        if (!res && !ctx.headersSent) {
            if (ctx.currentError.message.empty()) {
                ctx.currentError = std::move(res.error());
            }
            ctx.errorStage = "Generate";
            ctx.state      = herald::types::RequestState::SendError;
            return;
        }
        if (res.has_value()) {
            recordLogUsage(*res, ctx);
        }
        if (!ensureSseHeadersCommitted(ctx)) {
            ctx.errorStage = "Generate";
            ctx.state      = herald::types::RequestState::SendError;
            return;
        }
        const std::optional<herald::types::TokenUsage> usage = res.has_value() ? std::optional<herald::types::TokenUsage>(*res) : std::nullopt;
        emitSseTrailer(serializer, delta, usage, ctx);
        ctx.state = herald::types::RequestState::SendResponse;
    }

    /// @brief Aggregates generated `TokenEvent` items into an assistant `ChatMessage` (`REQ-002-02`, `REQ-016-03`).
    /// @param[in] events Token events emitted during generation.
    /// @param[out] finishReason Resolved finish reason.
    /// @return Assembled assistant message.
    /// @throws std::bad_alloc if string or vector allocation fails.
    [[nodiscard]] herald::types::ChatMessage assembleAssistantMessage(
        const std::vector<herald::types::TokenEvent>& events,
        herald::types::FinishReason& finishReason)
    {
        std::string fullContent;
        std::string fullReasoning;
        std::vector<herald::types::ToolCall> toolCalls;
        finishReason = herald::types::FinishReason::Stop;
        for (const herald::types::TokenEvent& ev : events) {
            if (ev.isReasoning) {
                fullReasoning.append(ev.text);
            } else if (ev.toolCall) {
                toolCalls.push_back(*ev.toolCall);
            } else {
                fullContent.append(ev.text);
            }
            if (ev.isFinal && ev.finishReason.has_value()) {
                finishReason = *ev.finishReason;
            }
        }
        herald::types::ChatMessage assistantMsg;
        assistantMsg.role = herald::types::MessageRole::Assistant;
        if (!fullReasoning.empty()) {
            assistantMsg.reasoningContent = std::move(fullReasoning);
        }
        if (!toolCalls.empty()) {
            finishReason = (finishReason == herald::types::FinishReason::Stop) ? herald::types::FinishReason::ToolCalls : finishReason;
            if (fullContent.find_first_not_of(" \t\r\n") == std::string::npos) {
                assistantMsg.contentIsNull = true;
                fullContent.clear();
            }
            assistantMsg.toolCalls = std::move(toolCalls);
        }
        assistantMsg.content = std::move(fullContent);
        return assistantMsg;
    }

    /// @brief Handles `RequestState::Serialize` assembling non-streaming JSON responses (`REQ-002-02`, `REQ-005-02`, `REQ-016-03`).
    /// @param[in] serializer JSON response serialiser.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if building JSON fails.
    void stepSerialize(const herald::protocol::ResponseSerializer& serializer, RequestContext& ctx)
    {
        herald::types::FinishReason finishReason = herald::types::FinishReason::Stop;
        herald::types::ChatMessage assistantMsg  = assembleAssistantMessage(ctx.genOut.events, finishReason);
        const herald::types::ChatCompletionResponse resp {
            .id = ctx.completionId, .object = "chat.completion", .created = ctx.created, .model = ctx.chatReq.model, .choices = { herald::types::Choice { .index = 0, .message = std::move(assistantMsg), .finishReason = finishReason } }, .usage = ctx.genOut.usage
        };
        std::expected<std::string, herald::types::APIError> serialised = serializer.serializeResponse(resp);
        if (!serialised) {
            ctx.fail(std::move(serialised.error()), "Serialize");
            return;
        }
        ctx.responseBody = std::move(*serialised);
        ctx.finalStatus  = http::StatusCode::Ok;
        ctx.state        = herald::types::RequestState::SendResponse;
    }

    /// @brief Handles `RequestState::SendResponse` and releases any held slot (`REQ-003-02`, `REQ-017-02`).
    /// @param[in,out] runner Active model runner.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if formatting HTTP responses fails.
    void stepSendResponse(herald::runner::ModelRunner& runner, RequestContext& ctx)
    {
        if (ctx.headersSent) {
            (void)ctx.writer.closeStream();
        } else {
            const bool useKeepAlive                                        = ctx.allowKeepAlive && ctx.parsedHttpOk && http::wantsKeepAlive(ctx.httpReq);
            const http::StatusCode code                                    = ctx.isPreflight ? http::StatusCode::NoContent : http::StatusCode::Ok;
            const std::string_view ctype                                   = ctx.isPreflight ? std::string_view("") : std::string_view(ctx.responseContentType);
            const std::string_view body                                    = ctx.isPreflight ? std::string_view("") : std::string_view(ctx.responseBody);
            const std::vector<http::Header>& hdrs                          = ctx.isPreflight ? ctx.preflightHeaders : ctx.corsHeaders;
            const std::expected<std::string, http::WriteErrorCode> written = ctx.writer.writeResponse(code, ctype, body, hdrs, useKeepAlive);
            if (written) {
                ctx.emitWire(*written);
                ctx.headersSent   = ctx.writer.headersCommitted();
                ctx.keepAliveResp = useKeepAlive;
            }
        }
        if (ctx.slotHeld) {
            runner.releaseSlot();
            ctx.slotHeld = false;
        }
        ctx.state = herald::types::RequestState::Done;
    }

    /// @brief Handles `RequestState::SendError` and releases any held slot (`REQ-004-01`).
    /// @param[in] serializer Error envelope JSON serialiser.
    /// @param[in,out] runner Active model runner.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if formatting HTTP responses fails.
    void stepSendError(
        const herald::protocol::ResponseSerializer& serializer,
        herald::runner::ModelRunner& runner,
        RequestContext& ctx)
    {
        ctx.finalStatus                                                = ctx.currentError.httpStatus;
        const std::string errBody                                      = serializer.serializeError(ctx.currentError);
        const bool useKeepAlive                                        = ctx.allowKeepAlive && ctx.parsedHttpOk && http::wantsKeepAlive(ctx.httpReq);
        const std::expected<std::string, http::WriteErrorCode> written = ctx.writer.writeResponse(ctx.finalStatus, "application/json", errBody, ctx.corsHeaders, useKeepAlive);
        if (written) {
            ctx.emitWire(*written);
            ctx.headersSent   = ctx.writer.headersCommitted();
            ctx.keepAliveResp = useKeepAlive;
        }
        if (ctx.slotHeld) {
            runner.releaseSlot();
            ctx.slotHeld = false;
        }
        ctx.state = herald::types::RequestState::Done;
    }

    /// @brief Writes Prometheus HTTP status and route counters (`REQ-018-03`).
    /// @param[in,out] out Target output stream.
    /// @param[in] statusCounts Eight HTTP status counters.
    /// @param[in] routeCounts Six route counters.
    /// @throws std::bad_alloc if stream buffering fails.
    void appendPrometheusHttpCounters(
        std::ostringstream& out,
        const std::array<std::uint64_t, 8>& statusCounts,
        const std::array<std::uint64_t, 6>& routeCounts)
    {
        out << "# HELP herald_http_requests_total Completed HTTP requests by status code.\n"
            << "# TYPE herald_http_requests_total counter\n"
            << "herald_http_requests_total{status=\"200\"} " << statusCounts[0] << "\n"
            << "herald_http_requests_total{status=\"204\"} " << statusCounts[1] << "\n"
            << "herald_http_requests_total{status=\"400\"} " << statusCounts[2] << "\n"
            << "herald_http_requests_total{status=\"401\"} " << statusCounts[3] << "\n"
            << "herald_http_requests_total{status=\"404\"} " << statusCounts[4] << "\n"
            << "herald_http_requests_total{status=\"405\"} " << statusCounts[5] << "\n"
            << "herald_http_requests_total{status=\"429\"} " << statusCounts[6] << "\n"
            << "herald_http_requests_total{status=\"500\"} " << statusCounts[7] << "\n"
            << "# HELP herald_http_route_requests_total Completed HTTP requests by matched route.\n"
            << "# TYPE herald_http_route_requests_total counter\n"
            << "herald_http_route_requests_total{route=\"chat_completions\"} " << routeCounts[0] << "\n"
            << "herald_http_route_requests_total{route=\"models\"} " << routeCounts[1] << "\n"
            << "herald_http_route_requests_total{route=\"health\"} " << routeCounts[2] << "\n"
            << "herald_http_route_requests_total{route=\"metrics\"} " << routeCounts[3] << "\n"
            << "herald_http_route_requests_total{route=\"options\"} " << routeCounts[4] << "\n"
            << "herald_http_route_requests_total{route=\"unknown\"} " << routeCounts[5] << "\n";
    }

    /// @brief Writes Prometheus prefix-cache and speculation counters (`REQ-018-03`).
    /// @param[in,out] out Target output stream.
    /// @param[in] rt Lock-free runner telemetry snapshot.
    /// @throws std::bad_alloc if stream buffering fails.
    void appendPrometheusCacheAndSpecMetrics(std::ostringstream& out, const herald::runner::RunnerTelemetry& rt)
    {
        out << "# HELP herald_prefix_cache_hits_total Prefix state cache hits.\n"
            << "# TYPE herald_prefix_cache_hits_total counter\n"
            << "herald_prefix_cache_hits_total " << rt.prefixCacheHits << "\n"
            << "# HELP herald_prefix_cache_misses_total Prefix state cache misses.\n"
            << "# TYPE herald_prefix_cache_misses_total counter\n"
            << "herald_prefix_cache_misses_total " << rt.prefixCacheMisses << "\n"
            << "# HELP herald_prefix_cache_tokens_reused_total Prompt tokens skipped via prefix cache hits.\n"
            << "# TYPE herald_prefix_cache_tokens_reused_total counter\n"
            << "herald_prefix_cache_tokens_reused_total " << rt.prefixCacheTokensReused << "\n"
            << "# HELP herald_prefix_cache_entries Resident prefix cache snapshots.\n"
            << "# TYPE herald_prefix_cache_entries gauge\n"
            << "herald_prefix_cache_entries " << rt.prefixCacheEntries << "\n"
            << "# HELP herald_prefix_cache_bytes Resident prefix cache packed bytes.\n"
            << "# TYPE herald_prefix_cache_bytes gauge\n"
            << "herald_prefix_cache_bytes " << rt.prefixCacheBytes << "\n"
            << "# HELP herald_mtp_drafts_proposed_total Cumulative MTP speculative drafts proposed.\n"
            << "# TYPE herald_mtp_drafts_proposed_total counter\n"
            << "herald_mtp_drafts_proposed_total " << rt.mtpDraftsProposedTotal << "\n"
            << "# HELP herald_mtp_drafts_accepted_total Cumulative MTP speculative drafts accepted.\n"
            << "# TYPE herald_mtp_drafts_accepted_total counter\n"
            << "herald_mtp_drafts_accepted_total " << rt.mtpDraftsAcceptedTotal << "\n"
            << "# HELP herald_spec_drafts_proposed_total Cumulative draftless speculative drafts proposed.\n"
            << "# TYPE herald_spec_drafts_proposed_total counter\n"
            << "herald_spec_drafts_proposed_total " << rt.specDraftsProposedTotal << "\n"
            << "# HELP herald_spec_drafts_accepted_total Cumulative draftless speculative drafts accepted.\n"
            << "# TYPE herald_spec_drafts_accepted_total counter\n"
            << "herald_spec_drafts_accepted_total " << rt.specDraftsAcceptedTotal << "\n"
            << "# HELP herald_spec_drafts_examined_total Cumulative draftless speculative drafts examined.\n"
            << "# TYPE herald_spec_drafts_examined_total counter\n"
            << "herald_spec_drafts_examined_total " << rt.specDraftsExaminedTotal << "\n";
    }

    /// @brief Writes Prometheus runner admission, cache, and speculation metrics (`REQ-018-03`).
    /// @param[in,out] out Target output stream.
    /// @param[in] rt Lock-free runner telemetry snapshot.
    /// @throws std::bad_alloc if stream buffering fails.
    void appendPrometheusRunnerMetrics(std::ostringstream& out, const herald::runner::RunnerTelemetry& rt)
    {
        out << "# HELP herald_admission_in_flight Active runner execution slots held.\n"
            << "# TYPE herald_admission_in_flight gauge\n"
            << "herald_admission_in_flight " << rt.admission.inFlight << "\n"
            << "# HELP herald_admission_queued Callers currently waiting in the FIFO admission queue.\n"
            << "# TYPE herald_admission_queued gauge\n"
            << "herald_admission_queued " << rt.admission.queued << "\n"
            << "# HELP herald_admission_admitted_total Requests admitted by admission path.\n"
            << "# TYPE herald_admission_admitted_total counter\n"
            << "herald_admission_admitted_total{path=\"immediate\"} " << rt.admission.admittedImmediate << "\n"
            << "herald_admission_admitted_total{path=\"queued\"} " << rt.admission.admittedQueued << "\n"
            << "# HELP herald_admission_rejected_total Requests rejected by the admission queue.\n"
            << "# TYPE herald_admission_rejected_total counter\n"
            << "herald_admission_rejected_total{reason=\"queue_full\"} " << rt.admission.rejectedQueueFull << "\n"
            << "herald_admission_rejected_total{reason=\"timeout\"} " << rt.admission.rejectedTimeout << "\n"
            << "herald_admission_rejected_total{reason=\"shutdown\"} " << rt.admission.rejectedShutdown << "\n";
        appendPrometheusCacheAndSpecMetrics(out, rt);
    }

    /// @brief Increments the matching HTTP status counter (`REQ-018-03`).
    /// @param[in] status Completed HTTP status code.
    /// @param[in,out] c Array of eight status counters `[200, 204, 400, 401, 404, 405, 429, 500]`.
    /// @throws None (noexcept).
    void incrementStatusCounter(http::StatusCode status, const std::array<std::atomic<std::uint64_t>*, 8>& c) noexcept
    {
        static constexpr std::array<http::StatusCode, 8> codes {
            http::StatusCode::Ok,
            http::StatusCode::NoContent,
            http::StatusCode::BadRequest,
            http::StatusCode::Unauthorized,
            http::StatusCode::NotFound,
            http::StatusCode::MethodNotAllowed,
            http::StatusCode::TooManyRequests,
            http::StatusCode::InternalServerError,
        };
        for (std::size_t i = 0; i < codes.size(); ++i) {
            if (codes[i] == status) {
                c[i]->fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }

    /// @brief Increments the matching HTTP route counter (`REQ-018-03`).
    /// @param[in] route Matched route label.
    /// @param[in,out] c Array of six route counters.
    /// @throws None (noexcept).
    void incrementRouteCounter(std::string_view route, const std::array<std::atomic<std::uint64_t>*, 6>& c) noexcept
    {
        static constexpr std::array<std::string_view, 5> labels {
            "chat_completions", "models", "health", "metrics", "options"
        };
        for (std::size_t i = 0; i < labels.size(); ++i) {
            if (labels[i] == route) {
                c[i]->fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        c[5]->fetch_add(1, std::memory_order_relaxed);
    }

    /// @brief Executes `ParseJSON`, `ValidateSchema`, `ValidateParams`, and `Dispatch` transitions (`REQ-004-02`).
    /// @param[in] handler Request handler.
    /// @param[in,out] runner Model runner for admission slot acquisition.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if parsing or validation allocates.
    void stepValidationState(
        const herald::protocol::RequestHandler& handler,
        herald::runner::ModelRunner& runner,
        RequestContext& ctx)
    {
        if (ctx.state == herald::types::RequestState::ParseJSON) {
            std::expected<json::Value, herald::types::APIError> res = handler.parseJson(ctx.httpReq.body);
            if (!res) {
                ctx.fail(std::move(res.error()), "ParseJSON");
                return;
            }
            ctx.jsonRoot = std::move(*res);
            ctx.state    = herald::types::RequestState::ValidateSchema;
            return;
        }
        if (ctx.state == herald::types::RequestState::ValidateSchema) {
            std::expected<void, herald::types::APIError> res = handler.validateSchema(ctx.jsonRoot);
            if (!res) {
                ctx.fail(std::move(res.error()), "ValidateSchema");
            } else {
                ctx.state = herald::types::RequestState::ValidateParams;
            }
            return;
        }
        if (ctx.state == herald::types::RequestState::ValidateParams) {
            std::expected<herald::types::ChatCompletionRequest, herald::types::APIError> res = handler.validateParams(ctx.jsonRoot);
            if (!res) {
                ctx.fail(std::move(res.error()), "ValidateParams");
                return;
            }
            ctx.chatReq = std::move(*res);
            ctx.state   = herald::types::RequestState::Dispatch;
            return;
        }
        if (!runner.tryAcquireSlot()) {
            ctx.fail(herald::types::makeApiError(http::StatusCode::TooManyRequests, "Server capacity exhausted; retry later", "rate_limit_error", "rate_limit_exceeded"), "Dispatch");
            return;
        }
        ctx.slotHeld = true;
        ctx.state    = herald::types::RequestState::Generate;
    }

    /// @brief Emits the structured JSON access log when configured (`REQ-018-03`).
    /// @param[in] config Server configuration.
    /// @param[in] ctx Completed request context.
    /// @param[in] durationUs Elapsed request duration in microseconds.
    /// @param[in,out] logMutex Mutex guarding `std::clog`.
    /// @throws std::bad_alloc if formatting JSON fails.
    void maybeEmitAccessLog(const ServerConfig& config, const RequestContext& ctx, std::uint64_t durationUs, std::mutex& logMutex)
    {
        const bool isError = static_cast<int>(static_cast<std::uint16_t>(ctx.finalStatus)) >= 400;
        if (!config.logRequests && !config.accessLogSink && !(config.logErrors && isError)) {
            return;
        }
        const std::expected<std::string, json::SerializeErrorCode> serialisedLog = buildAccessLogJson(ctx, durationUs);
        if (!serialisedLog) {
            return;
        }
        if (config.accessLogSink) {
            config.accessLogSink(*serialisedLog);
        } else {
            std::lock_guard<std::mutex> lock(logMutex);
            std::clog << *serialisedLog << '\n'
                      << std::flush;
        }
    }

    /// @brief Bundled immutable dependencies passed to `stepRequestState` (`REQ-001-01`).
    struct StateMachineDeps {
        const herald::protocol::RequestHandler* handler { nullptr }; ///< Protocol validator.
        const herald::protocol::ResponseSerializer* serializer { nullptr }; ///< JSON serialiser.
        herald::runner::ModelRunner* runner { nullptr }; ///< Model runner.
        const ServerConfig* config { nullptr }; ///< Server configuration.
        const std::function<std::string()>* metricsFn { nullptr }; ///< Prometheus metrics callback.
        std::uint64_t startedAt { 0 }; ///< Server start timestamp.
    };

    /// @brief Advances the 13-state `RequestState` machine by one step (`HeraldBehavior.sysml`).
    /// @param[in] d Bundled server dependencies.
    /// @param[in,out] ctx Active request context.
    /// @throws std::bad_alloc if any step allocates response/error buffers.
    void stepRequestState(const StateMachineDeps& d, RequestContext& ctx)
    {
        if (ctx.state == herald::types::RequestState::Init) {
            ctx.state = herald::types::RequestState::ParseHTTP;
        } else if (ctx.state == herald::types::RequestState::ParseHTTP) {
            stepParseHttp(*d.handler, *d.serializer, *d.metricsFn, ctx);
        } else if (ctx.state == herald::types::RequestState::ValidateAuth) {
            stepValidateAuth(*d.handler, *d.serializer, *d.config, d.startedAt, ctx);
        } else if (ctx.state == herald::types::RequestState::Generate) {
            stepGenerate(*d.runner, *d.serializer, ctx);
        } else if (ctx.state == herald::types::RequestState::Serialize) {
            stepSerialize(*d.serializer, ctx);
        } else if ((ctx.state == herald::types::RequestState::EncodeSSE) || (ctx.state == herald::types::RequestState::SendResponse)) {
            stepSendResponse(*d.runner, ctx);
        } else if (ctx.state == herald::types::RequestState::SendError) {
            stepSendError(*d.serializer, *d.runner, ctx);
        } else if (ctx.state != herald::types::RequestState::Done) {
            stepValidationState(*d.handler, *d.runner, ctx);
        } else {
            // Terminal Done state requires no further state-machine transitions.
        }
    }

} // namespace

void InferenceServer::recordTelemetry(const TelemetryEvent& event) noexcept
{
    incrementStatusCounter(event.status, { &m_status200, &m_status204, &m_status400, &m_status401, &m_status404, &m_status405, &m_status429, &m_status500 });
    incrementRouteCounter(event.route, { &m_routeChat, &m_routeModels, &m_routeHealth, &m_routeMetrics, &m_routeOptions, &m_routeUnknown });
    this->m_requestDurationUsTotal.fetch_add(event.durationUs, std::memory_order_relaxed);
    m_requestDurationCount.fetch_add(1, std::memory_order_relaxed);
    if (event.ttftUs) {
        m_ttftUsTotal.fetch_add(*event.ttftUs, std::memory_order_relaxed);
        m_ttftCount.fetch_add(1, std::memory_order_relaxed);
    }
    if (event.promptTokens > 0) {
        m_promptTokensTotal.fetch_add(event.promptTokens, std::memory_order_relaxed);
    }
    if (event.completionTokens > 0) {
        m_completionTokensTotal.fetch_add(event.completionTokens, std::memory_order_relaxed);
    }
}

std::string InferenceServer::renderPrometheusMetrics() const
{
    const std::uint64_t nowSecs              = nowEpochSeconds();
    const std::uint64_t uptime               = (nowSecs >= m_startedAt) ? (nowSecs - m_startedAt) : 0ULL;
    const herald::runner::RunnerTelemetry rt = m_modelRunner.telemetrySnapshot();
    const double reqDurSum                   = static_cast<double>(m_requestDurationUsTotal.load(std::memory_order_relaxed)) / 1e6;
    const double ttftSum                     = static_cast<double>(m_ttftUsTotal.load(std::memory_order_relaxed)) / 1e6;
    const std::array<std::uint64_t, 8> statuses {
        m_status200.load(std::memory_order_relaxed),
        m_status204.load(std::memory_order_relaxed),
        m_status400.load(std::memory_order_relaxed),
        m_status401.load(std::memory_order_relaxed),
        m_status404.load(std::memory_order_relaxed),
        m_status405.load(std::memory_order_relaxed),
        m_status429.load(std::memory_order_relaxed),
        m_status500.load(std::memory_order_relaxed),
    };
    const std::array<std::uint64_t, 6> routes {
        m_routeChat.load(std::memory_order_relaxed),
        m_routeModels.load(std::memory_order_relaxed),
        m_routeHealth.load(std::memory_order_relaxed),
        m_routeMetrics.load(std::memory_order_relaxed),
        m_routeOptions.load(std::memory_order_relaxed),
        m_routeUnknown.load(std::memory_order_relaxed),
    };
    std::ostringstream out;
    out << "# HELP herald_up Server process availability.\n# TYPE herald_up gauge\nherald_up 1\n"
        << "# HELP herald_uptime_seconds Seconds since server startup.\n# TYPE herald_uptime_seconds gauge\n"
        << "herald_uptime_seconds " << uptime << "\n"
        << "# HELP herald_http_requests_in_flight Currently executing HTTP requests.\n# TYPE herald_http_requests_in_flight gauge\n"
        << "herald_http_requests_in_flight " << m_activeRequests.load(std::memory_order_relaxed) << "\n";
    appendPrometheusHttpCounters(out, statuses, routes);
    out << "# HELP herald_request_duration_seconds Total request latency in seconds.\n# TYPE herald_request_duration_seconds summary\n"
        << "herald_request_duration_seconds_sum " << reqDurSum << "\n"
        << "herald_request_duration_seconds_count " << m_requestDurationCount.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_prompt_tokens_total Cumulative prompt tokens processed.\n# TYPE herald_prompt_tokens_total counter\n"
        << "herald_prompt_tokens_total " << m_promptTokensTotal.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_completion_tokens_total Cumulative completion tokens generated.\n# TYPE herald_completion_tokens_total counter\n"
        << "herald_completion_tokens_total " << m_completionTokensTotal.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_ttft_seconds Time to first token in seconds.\n# TYPE herald_ttft_seconds summary\n"
        << "herald_ttft_seconds_sum " << ttftSum << "\n"
        << "herald_ttft_seconds_count " << m_ttftCount.load(std::memory_order_relaxed) << "\n";
    appendPrometheusRunnerMetrics(out, rt);
    return out.str();
}

InferenceServer::InferenceServer(herald::runner::ModelRunner& modelRunner, ServerConfig config)
    : m_modelRunner(modelRunner)
    , m_config(std::move(config))
    , m_startedAt(nowEpochSeconds())
{
}

HandledResponse InferenceServer::handleRawRequest(std::string_view rawHttp)
{
    return this->handleRawRequestWithSink(rawHttp, { });
}

HandledResponse InferenceServer::handleRawRequest(std::string_view rawHttp, const WireSink& sink)
{
    if (!sink) {
        return this->handleRawRequestWithSink(rawHttp, { });
    }
    return this->handleRawRequestWithSink(rawHttp, [&sink](std::string_view bytes) {
        sink(bytes);
        return true;
    });
}

HandledResponse InferenceServer::handleRawRequestWithSink(
    std::string_view rawHttp,
    const FallibleWireSink& sink,
    bool allowKeepAlive)
{
    ActiveRequestGuard activeGuard(m_activeRequests);
    RequestContext ctx;
    ctx.reqStart       = std::chrono::steady_clock::now();
    ctx.rawHttp        = rawHttp;
    ctx.sink           = &sink;
    ctx.allowKeepAlive = allowKeepAlive;
    ctx.completionId   = "chatcmpl-" + std::to_string(m_requestCounter.fetch_add(1, std::memory_order_relaxed) + 1);
    ctx.created        = nowEpochSeconds();
    configureCors(m_config, ctx);
    const std::function<std::string()> metricsFn = [this]() { return renderPrometheusMetrics(); };
    const StateMachineDeps deps {
        .handler    = &m_requestHandler,
        .serializer = &m_serializer,
        .runner     = &m_modelRunner,
        .config     = &m_config,
        .metricsFn  = &metricsFn,
        .startedAt  = m_startedAt
    };

    // Exhaustive 13-state loop mirroring HandleChatCompletion (HeraldBehavior.sysml / HeraldServer.tla).
    while (ctx.state != herald::types::RequestState::Done) {
        stepRequestState(deps, ctx);
    }

    const std::uint64_t durationUs = elapsedUs(ctx.reqStart);
    recordTelemetry(TelemetryEvent { .status = ctx.finalStatus, .route = ctx.matchedRouteLabel, .durationUs = durationUs, .ttftUs = ctx.ttftUs, .promptTokens = ctx.logPromptTokens, .completionTokens = ctx.logCompletionTokens });
    maybeEmitAccessLog(m_config, ctx, durationUs, m_logMutex);
    return HandledResponse {
        .status = ctx.finalStatus, .wireBytes = std::move(ctx.wireBytes), .finalState = ctx.state, .headersCommitted = ctx.headersSent, .doneEmitted = ctx.doneEmitted, .keepAlive = ctx.keepAliveResp
    };
}

} // namespace herald::server
