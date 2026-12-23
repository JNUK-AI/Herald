// REQ-001-02, REQ-002-01, REQ-003-02, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-01, REQ-010, REQ-011.
#include "herald/InferenceServer.hpp"

#include "http/ResponseWriter.hpp"
#include "sse/SSEEncoder.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

namespace Herald {

namespace {

    /// @brief Returns the current Unix epoch timestamp in seconds.
    /// @return Non-negative epoch seconds.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint64_t nowEpochSeconds() noexcept
    {
        const auto now = std::chrono::system_clock::now();
        const auto secs = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
        return secs > 0 ? static_cast<std::uint64_t>(secs) : 0;
    }

    /// @brief Produces a bounded, printable-ASCII single-line preview for diagnostic logs (`REQ-004-01`, `REQ-018-03`).
    /// @param[in] text Input byte slice.
    /// @param[in] maxBytes Maximum bytes included before truncation.
    /// @param[in] stopAtNewline Stops at the first CR/LF when `true` (used for HTTP request lines).
    /// @return Scrubbed printable preview string.
    /// @throws std::bad_alloc if allocation fails.
    [[nodiscard]] std::string makeLogPreview(std::string_view text, std::size_t maxBytes, bool stopAtNewline = false)
    {
        if (stopAtNewline) {
            const auto eol = text.find_first_of("\r\n");
            if (eol != std::string_view::npos)
                text = text.substr(0, eol);
        }
        const std::size_t n = std::min(text.size(), maxBytes);
        std::string out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            out.push_back((c >= 0x20U && c <= 0x7EU) ? static_cast<char>(c) : '.');
        }
        return out;
    }

    /// @brief RAII scope guard decrementing an atomic in-flight request counter (`REQ-018-03`).
    class ActiveRequestGuard {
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

        ActiveRequestGuard(const ActiveRequestGuard&) = delete;
        ActiveRequestGuard& operator=(const ActiveRequestGuard&) = delete;

    private:
        std::atomic<std::uint64_t>& m_counter; ///< Tracked active request counter.
    };

    /// @brief Maps an `EndpointRoute` to its canonical Prometheus label (`REQ-018-03`).
    /// @param[in] route Matched endpoint route.
    /// @return Static lowercase route label.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view routeLabel(EndpointRoute route) noexcept
    {
        switch (route) {
        case EndpointRoute::ChatCompletions:
            return "chat_completions";
        case EndpointRoute::Models:
            return "models";
        case EndpointRoute::Health:
            return "health";
        case EndpointRoute::Metrics:
            return "metrics";
        case EndpointRoute::OptionsPreflight:
            return "options";
        }
        return "unknown";
    }

} // namespace

void InferenceServer::recordTelemetry(
    Http::StatusCode status,
    std::string_view route,
    std::uint64_t durationUs,
    std::optional<std::uint64_t> ttftUs,
    std::uint64_t promptTokens,
    std::uint64_t completionTokens) noexcept
{
    switch (status) {
    case Http::StatusCode::Ok:
        m_status200.fetch_add(1, std::memory_order_relaxed);
        break;
    case Http::StatusCode::NoContent:
        m_status204.fetch_add(1, std::memory_order_relaxed);
        break;
    case Http::StatusCode::BadRequest:
        m_status400.fetch_add(1, std::memory_order_relaxed);
        break;
    case Http::StatusCode::Unauthorized:
        m_status401.fetch_add(1, std::memory_order_relaxed);
        break;
    case Http::StatusCode::NotFound:
        m_status404.fetch_add(1, std::memory_order_relaxed);
        break;
    case Http::StatusCode::MethodNotAllowed:
        m_status405.fetch_add(1, std::memory_order_relaxed);
        break;
    case Http::StatusCode::TooManyRequests:
        m_status429.fetch_add(1, std::memory_order_relaxed);
        break;
    case Http::StatusCode::InternalServerError:
        m_status500.fetch_add(1, std::memory_order_relaxed);
        break;
    }

    if (route == "chat_completions")
        m_routeChat.fetch_add(1, std::memory_order_relaxed);
    else if (route == "models")
        m_routeModels.fetch_add(1, std::memory_order_relaxed);
    else if (route == "health")
        m_routeHealth.fetch_add(1, std::memory_order_relaxed);
    else if (route == "metrics")
        m_routeMetrics.fetch_add(1, std::memory_order_relaxed);
    else if (route == "options")
        m_routeOptions.fetch_add(1, std::memory_order_relaxed);
    else
        m_routeUnknown.fetch_add(1, std::memory_order_relaxed);

    m_requestDurationUsTotal.fetch_add(durationUs, std::memory_order_relaxed);
    m_requestDurationCount.fetch_add(1, std::memory_order_relaxed);
    if (ttftUs) {
        m_ttftUsTotal.fetch_add(*ttftUs, std::memory_order_relaxed);
        m_ttftCount.fetch_add(1, std::memory_order_relaxed);
    }
    if (promptTokens > 0)
        m_promptTokensTotal.fetch_add(promptTokens, std::memory_order_relaxed);
    if (completionTokens > 0)
        m_completionTokensTotal.fetch_add(completionTokens, std::memory_order_relaxed);
}

std::string InferenceServer::renderPrometheusMetrics() const
{
    const auto nowSecs = nowEpochSeconds();
    const auto uptime = (nowSecs >= m_startedAt) ? (nowSecs - m_startedAt) : 0ULL;
    const RunnerTelemetry rt = m_modelRunner.telemetrySnapshot();
    const double reqDurSum = static_cast<double>(m_requestDurationUsTotal.load(std::memory_order_relaxed)) / 1e6;
    const double ttftSum = static_cast<double>(m_ttftUsTotal.load(std::memory_order_relaxed)) / 1e6;

    std::ostringstream out;
    out << "# HELP herald_up Server process availability.\n"
        << "# TYPE herald_up gauge\n"
        << "herald_up 1\n"
        << "# HELP herald_uptime_seconds Seconds since server startup.\n"
        << "# TYPE herald_uptime_seconds gauge\n"
        << "herald_uptime_seconds " << uptime << "\n"
        << "# HELP herald_http_requests_in_flight Currently executing HTTP requests.\n"
        << "# TYPE herald_http_requests_in_flight gauge\n"
        << "herald_http_requests_in_flight " << m_activeRequests.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_http_requests_total Completed HTTP requests by status code.\n"
        << "# TYPE herald_http_requests_total counter\n"
        << "herald_http_requests_total{status=\"200\"} " << m_status200.load(std::memory_order_relaxed) << "\n"
        << "herald_http_requests_total{status=\"204\"} " << m_status204.load(std::memory_order_relaxed) << "\n"
        << "herald_http_requests_total{status=\"400\"} " << m_status400.load(std::memory_order_relaxed) << "\n"
        << "herald_http_requests_total{status=\"401\"} " << m_status401.load(std::memory_order_relaxed) << "\n"
        << "herald_http_requests_total{status=\"404\"} " << m_status404.load(std::memory_order_relaxed) << "\n"
        << "herald_http_requests_total{status=\"405\"} " << m_status405.load(std::memory_order_relaxed) << "\n"
        << "herald_http_requests_total{status=\"429\"} " << m_status429.load(std::memory_order_relaxed) << "\n"
        << "herald_http_requests_total{status=\"500\"} " << m_status500.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_http_route_requests_total Completed HTTP requests by matched route.\n"
        << "# TYPE herald_http_route_requests_total counter\n"
        << "herald_http_route_requests_total{route=\"chat_completions\"} " << m_routeChat.load(std::memory_order_relaxed) << "\n"
        << "herald_http_route_requests_total{route=\"models\"} " << m_routeModels.load(std::memory_order_relaxed) << "\n"
        << "herald_http_route_requests_total{route=\"health\"} " << m_routeHealth.load(std::memory_order_relaxed) << "\n"
        << "herald_http_route_requests_total{route=\"metrics\"} " << m_routeMetrics.load(std::memory_order_relaxed) << "\n"
        << "herald_http_route_requests_total{route=\"options\"} " << m_routeOptions.load(std::memory_order_relaxed) << "\n"
        << "herald_http_route_requests_total{route=\"unknown\"} " << m_routeUnknown.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_request_duration_seconds Total request latency in seconds.\n"
        << "# TYPE herald_request_duration_seconds summary\n"
        << "herald_request_duration_seconds_sum " << reqDurSum << "\n"
        << "herald_request_duration_seconds_count " << m_requestDurationCount.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_prompt_tokens_total Cumulative prompt tokens processed.\n"
        << "# TYPE herald_prompt_tokens_total counter\n"
        << "herald_prompt_tokens_total " << m_promptTokensTotal.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_completion_tokens_total Cumulative completion tokens generated.\n"
        << "# TYPE herald_completion_tokens_total counter\n"
        << "herald_completion_tokens_total " << m_completionTokensTotal.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_ttft_seconds Time to first token in seconds.\n"
        << "# TYPE herald_ttft_seconds summary\n"
        << "herald_ttft_seconds_sum " << ttftSum << "\n"
        << "herald_ttft_seconds_count " << m_ttftCount.load(std::memory_order_relaxed) << "\n"
        << "# HELP herald_admission_in_flight Active runner execution slots held.\n"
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
        << "herald_admission_rejected_total{reason=\"shutdown\"} " << rt.admission.rejectedShutdown << "\n"
        << "# HELP herald_prefix_cache_hits_total Prefix state cache hits.\n"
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
    return out.str();
}

InferenceServer::InferenceServer(ModelRunner& modelRunner, ServerConfig config)
    : m_modelRunner(modelRunner)
    , m_config(std::move(config))
    , m_startedAt(nowEpochSeconds())
{
}

HandledResponse InferenceServer::handleRawRequest(std::string_view rawHttp)
{
    return handleRawRequestWithSink(rawHttp, { });
}

HandledResponse InferenceServer::handleRawRequest(std::string_view rawHttp, const WireSink& sink)
{
    if (!sink)
        return handleRawRequestWithSink(rawHttp, { });
    return handleRawRequestWithSink(rawHttp, [&sink](std::string_view bytes) {
        sink(bytes);
        return true;
    });
}

HandledResponse InferenceServer::handleRawRequestWithSink(
    std::string_view rawHttp,
    const FallibleWireSink& sink,
    bool allowKeepAlive)
{
    RequestState state = RequestState::Init;
    Http::ResponseWriter writer;
    SSE::StreamEncoder sseEncoder;
    ActiveRequestGuard activeGuard(m_activeRequests);
    const auto reqStart = std::chrono::steady_clock::now();

    Http::Request httpReq;
    EndpointRoute route = EndpointRoute::ChatCompletions;
    Json::Value jsonRoot;
    ChatCompletionRequest chatReq;
    ModelRunner::GenerationOutput genOut;
    APIError currentError;
    std::string responseBody;
    std::string responseContentType { "application/json" };
    std::string wireBytes;
    bool slotHeld = false;
    bool headersSent = false;
    bool doneEmitted = false;
    bool streamedIncrementally = false;
    bool sinkBroken = false;
    bool parsedHttpOk = false;
    bool isPreflight = false;
    bool keepAliveResp = false;
    std::string_view matchedRouteLabel { "unknown" };
    std::optional<std::uint64_t> ttftUs { };
    std::optional<std::uint64_t> logPrefillUs { };
    std::optional<std::uint64_t> logDecodeUs { };
    std::uint64_t logPromptTokens = 0;
    std::uint64_t logCachedTokens = 0;
    std::uint64_t logCompletionTokens = 0;
    Http::StatusCode finalStatus = Http::StatusCode::Ok;
    std::string_view errorStage { };

    std::vector<Http::Header> corsHeaders;
    std::vector<Http::Header> preflightHeaders;
    const bool corsEnabled = m_config.corsOrigin.has_value()
        && !m_config.corsOrigin->empty()
        && m_config.corsOrigin->find_first_of("\r\n") == std::string::npos;
    if (corsEnabled) {
        corsHeaders.push_back(Http::Header {
            .name = "Access-Control-Allow-Origin",
            .value = *m_config.corsOrigin });
        preflightHeaders.push_back(Http::Header {
            .name = "Access-Control-Allow-Origin",
            .value = *m_config.corsOrigin });
        preflightHeaders.push_back(Http::Header {
            .name = "Access-Control-Allow-Methods",
            .value = "GET, POST, OPTIONS" });
        preflightHeaders.push_back(Http::Header {
            .name = "Access-Control-Allow-Headers",
            .value = "Authorization, Content-Type" });
        preflightHeaders.push_back(Http::Header {
            .name = "Access-Control-Max-Age",
            .value = "86400" });
    }

    const auto emitWire = [&](std::string_view bytes) {
        if (sink) {
            if (!sinkBroken && !sink(bytes))
                sinkBroken = true;
        } else {
            wireBytes.append(bytes);
        }
    };

    const std::uint64_t reqSeq = m_requestCounter.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string completionId = "chatcmpl-" + std::to_string(reqSeq);
    const std::uint64_t created = nowEpochSeconds();

    // Exhaustive 13-state loop mirroring HandleChatCompletion (HeraldBehavior.sysml / HeraldServer.tla).
    while (state != RequestState::Done) {
        switch (state) {
        case RequestState::Init:
            state = RequestState::ParseHTTP;
            break;

        case RequestState::ParseHTTP: {
            auto res = m_requestHandler.parseAndRouteHttp(rawHttp, corsEnabled);
            if (!res) {
                currentError = std::move(res.error());
                errorStage = "ParseHTTP";
                state = RequestState::SendError;
            } else {
                parsedHttpOk = true;
                route = res->route;
                matchedRouteLabel = routeLabel(route);
                httpReq = std::move(res->request);
                if (route == EndpointRoute::OptionsPreflight) {
                    // RFC 9110 §9.3.7 / REQ-017-02: answer CORS preflight immediately with 204 No Content.
                    isPreflight = true;
                    finalStatus = Http::StatusCode::NoContent;
                    state = RequestState::SendResponse;
                } else if (route == EndpointRoute::Metrics) {
                    // REQ-018-03: expose unauthenticated Prometheus metrics in text exposition format 0.0.4.
                    responseContentType = "text/plain; version=0.0.4; charset=utf-8";
                    responseBody = renderPrometheusMetrics();
                    finalStatus = Http::StatusCode::Ok;
                    state = RequestState::SendResponse;
                } else if (route == EndpointRoute::Health) {
                    // REQ-012-02 / ParseHTTP_Health: liveness probe bypasses auth and JSON parsing.
                    auto healthJson = m_serializer.serializeHealth(HealthResponse { .status = "ok" });
                    if (!healthJson) {
                        currentError = std::move(healthJson.error());
                        errorStage = "Serialize";
                        state = RequestState::SendError;
                    } else {
                        responseBody = std::move(*healthJson);
                        finalStatus = Http::StatusCode::Ok;
                        state = RequestState::SendResponse;
                    }
                } else {
                    state = RequestState::ValidateAuth;
                }
            }
            break;
        }

        case RequestState::ValidateAuth: {
            const std::optional<std::string_view> expected = m_config.bearerToken
                ? std::optional<std::string_view>(*m_config.bearerToken)
                : std::nullopt;
            if (auto res = m_requestHandler.validateAuth(httpReq, expected); !res) {
                currentError = std::move(res.error());
                errorStage = "ValidateAuth";
                state = RequestState::SendError;
            } else if (route == EndpointRoute::Models) {
                // REQ-012-02 / ValidateAuth_AcceptModels: authenticated GET /v1/models returns OpenAI list.
                ModelsListResponse listResp;
                listResp.data.push_back(ModelInfo {
                    .id = m_config.modelId,
                    .object = "model",
                    .created = m_startedAt,
                    .ownedBy = "herald" });
                auto modelsJson = m_serializer.serializeModelsList(listResp);
                if (!modelsJson) {
                    currentError = std::move(modelsJson.error());
                    errorStage = "Serialize";
                    state = RequestState::SendError;
                } else {
                    responseBody = std::move(*modelsJson);
                    finalStatus = Http::StatusCode::Ok;
                    state = RequestState::SendResponse;
                }
            } else {
                state = RequestState::ParseJSON;
            }
            break;
        }

        case RequestState::ParseJSON: {
            auto res = m_requestHandler.parseJson(httpReq.body);
            if (!res) {
                currentError = std::move(res.error());
                errorStage = "ParseJSON";
                state = RequestState::SendError;
            } else {
                jsonRoot = std::move(*res);
                state = RequestState::ValidateSchema;
            }
            break;
        }

        case RequestState::ValidateSchema: {
            if (auto res = m_requestHandler.validateSchema(jsonRoot); !res) {
                currentError = std::move(res.error());
                errorStage = "ValidateSchema";
                state = RequestState::SendError;
            } else {
                state = RequestState::ValidateParams;
            }
            break;
        }

        case RequestState::ValidateParams: {
            auto res = m_requestHandler.validateParams(jsonRoot);
            if (!res) {
                currentError = std::move(res.error());
                errorStage = "ValidateParams";
                state = RequestState::SendError;
            } else {
                chatReq = std::move(*res);
                state = RequestState::Dispatch;
            }
            break;
        }

        case RequestState::Dispatch: {
            // RFC 6585 §4 / Dispatch_RateLimit: reject before model execution when capacity is exhausted.
            if (!m_modelRunner.tryAcquireSlot()) {
                currentError = makeApiError(
                    Http::StatusCode::TooManyRequests,
                    "Server capacity exhausted; retry later",
                    "rate_limit_error",
                    "rate_limit_exceeded");
                errorStage = "Dispatch";
                state = RequestState::SendError;
            } else {
                slotHeld = true;
                state = RequestState::Generate;
            }
            break;
        }

        case RequestState::Generate: {
            if (!chatReq.stream) {
                auto res = m_modelRunner.generate(chatReq);
                if (!res) {
                    // RFC 9112 §6 / NoErrorAfterSSECommitInv: SendError is only reachable pre-commit.
                    currentError = std::move(res.error());
                    errorStage = "Generate";
                    state = RequestState::SendError;
                } else {
                    genOut = std::move(*res);
                    logPromptTokens = genOut.usage.promptTokens;
                    logCachedTokens = genOut.usage.cachedTokens;
                    logCompletionTokens = genOut.usage.completionTokens;
                    logPrefillUs = genOut.usage.prefillUs;
                    logDecodeUs = genOut.usage.decodeUs;
                    state = RequestState::Serialize;
                }
                break;
            }

            // True incremental SSE streaming (REQ-003-02, REQ-013-01): commit headers on first token or tool_call event.
            bool firstDelta = true;
            std::uint64_t nextToolIdx = 0;
            bool emittedToolCall = false;
            FinishReason finalReason = FinishReason::Stop;
            auto res = m_modelRunner.generateStreaming(chatReq, [&](const TokenEvent& ev) {
                if (!headersSent) {
                    auto sseHeaders = writer.commitEventStreamHeaders(corsHeaders);
                    if (!sseHeaders) {
                        currentError = makeApiError(
                            Http::StatusCode::InternalServerError,
                            std::string(Http::describeWriteError(sseHeaders.error())),
                            "server_error",
                            "sse_commit_failed");
                        return false;
                    }
                    emitWire(*sseHeaders);
                    headersSent = true;
                    finalStatus = Http::StatusCode::Ok;
                    streamedIncrementally = true;
                    if (!ttftUs) {
                        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - reqStart)
                                                 .count();
                        ttftUs = elapsed > 0 ? static_cast<std::uint64_t>(elapsed) : 0ULL;
                    }
                }

                if (ev.isFinal) {
                    if (ev.finishReason)
                        finalReason = *ev.finishReason;
                    return true;
                }

                ChoiceDelta delta;
                delta.index = 0;
                delta.role = firstDelta ? std::optional<MessageRole>(MessageRole::Assistant) : std::nullopt;
                if (ev.isReasoning) {
                    delta.reasoningContent = ev.text;
                } else if (ev.toolCall) {
                    emittedToolCall = true;
                    delta.toolCalls.push_back(ToolCallDelta {
                        .index = nextToolIdx++,
                        .id = ev.toolCall->id,
                        .type = ev.toolCall->type,
                        .functionName = ev.toolCall->function.name,
                        .functionArguments = ev.toolCall->function.arguments });
                } else {
                    delta.content = ev.text;
                }
                const ChatCompletionChunk chunk {
                    .id = completionId,
                    .object = "chat.completion.chunk",
                    .created = created,
                    .model = chatReq.model,
                    .choices = { std::move(delta) }
                };
                firstDelta = false;
                if (auto json = m_serializer.serializeChunk(chunk)) {
                    if (auto frame = sseEncoder.encodeChunk(*json)) {
                        if (auto out = writer.writeStreamChunk(*frame))
                            emitWire(*out);
                    }
                }
                // Stop generating tokens immediately if the client socket disconnected.
                return !sinkBroken;
            });

            if (!res && !headersSent) {
                if (currentError.message.empty())
                    currentError = std::move(res.error());
                errorStage = "Generate";
                state = RequestState::SendError;
                break;
            }
            if (res.has_value()) {
                logPromptTokens = res->promptTokens;
                logCachedTokens = res->cachedTokens;
                logCompletionTokens = res->completionTokens;
                logPrefillUs = res->prefillUs;
                logDecodeUs = res->decodeUs;
            }

            if (!headersSent) {
                auto sseHeaders = writer.commitEventStreamHeaders(corsHeaders);
                if (!sseHeaders) {
                    currentError = makeApiError(
                        Http::StatusCode::InternalServerError,
                        std::string(Http::describeWriteError(sseHeaders.error())),
                        "server_error",
                        "sse_commit_failed");
                    errorStage = "Generate";
                    state = RequestState::SendError;
                    break;
                }
                emitWire(*sseHeaders);
                headersSent = true;
                finalStatus = Http::StatusCode::Ok;
                streamedIncrementally = true;
            }

            if (streamedIncrementally) {
                if (emittedToolCall && finalReason == FinishReason::Stop)
                    finalReason = FinishReason::ToolCalls;
                const ChatCompletionChunk finalChunk {
                    .id = completionId,
                    .object = "chat.completion.chunk",
                    .created = created,
                    .model = chatReq.model,
                    .choices = {
                        ChoiceDelta {
                            .index = 0,
                            .role = firstDelta ? std::optional<MessageRole>(MessageRole::Assistant) : std::nullopt,
                            .content = std::nullopt,
                            .toolCalls = { },
                            .finishReason = finalReason } }
                };
                const std::string fallbackFinal = R"({"id":")" + completionId + R"(","object":"chat.completion.chunk","created":)"
                    + std::to_string(created) + R"(,"model":")" + chatReq.model
                    + R"(","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})";
                const auto finalJson = m_serializer.serializeChunk(finalChunk);
                const std::string_view finalPayload = finalJson ? std::string_view(*finalJson) : std::string_view(fallbackFinal);
                if (chatReq.streamIncludeUsage && res.has_value()) {
                    // REQ-012-02 / EncodeSSE_Finish: emit finish chunk, then trailing choices: [] usage chunk + [DONE].
                    if (auto frame = sseEncoder.encodeChunk(finalPayload)) {
                        if (auto out = writer.writeStreamChunk(*frame))
                            emitWire(*out);
                    }
                    const ChatCompletionChunk usageChunk {
                        .id = completionId,
                        .object = "chat.completion.chunk",
                        .created = created,
                        .model = chatReq.model,
                        .choices = { },
                        .usage = *res
                    };
                    if (auto usageJson = m_serializer.serializeChunk(usageChunk)) {
                        if (auto finished = sseEncoder.finishWithFinalChunk(*usageJson)) {
                            if (auto out = writer.writeStreamChunk(*finished))
                                emitWire(*out);
                            doneEmitted = sseEncoder.doneEmitted();
                        }
                    }
                } else if (auto finished = sseEncoder.finishWithFinalChunk(finalPayload)) {
                    if (auto out = writer.writeStreamChunk(*finished))
                        emitWire(*out);
                    doneEmitted = sseEncoder.doneEmitted();
                }
                state = RequestState::SendResponse;
            } else {
                state = RequestState::EncodeSSE;
            }
            break;
        }

        case RequestState::Serialize: {
            std::string fullContent;
            std::string fullReasoning;
            std::vector<ToolCall> toolCalls;
            FinishReason finishReason = FinishReason::Stop;
            for (const auto& ev : genOut.events) {
                if (ev.isReasoning)
                    fullReasoning.append(ev.text);
                else if (ev.toolCall)
                    toolCalls.push_back(*ev.toolCall);
                else
                    fullContent.append(ev.text);
                if (ev.isFinal && ev.finishReason)
                    finishReason = *ev.finishReason;
            }

            ChatMessage assistantMsg;
            assistantMsg.role = MessageRole::Assistant;
            if (!fullReasoning.empty())
                assistantMsg.reasoningContent = std::move(fullReasoning);
            if (!toolCalls.empty()) {
                if (finishReason == FinishReason::Stop)
                    finishReason = FinishReason::ToolCalls;
                const auto firstNonWs = fullContent.find_first_not_of(" \t\r\n");
                if (firstNonWs == std::string::npos) {
                    assistantMsg.contentIsNull = true;
                    fullContent.clear();
                }
                assistantMsg.toolCalls = std::move(toolCalls);
            }
            assistantMsg.content = std::move(fullContent);

            const ChatCompletionResponse resp {
                .id = completionId,
                .object = "chat.completion",
                .created = created,
                .model = chatReq.model,
                .choices = {
                    Choice {
                        .index = 0,
                        .message = std::move(assistantMsg),
                        .finishReason = finishReason } },
                .usage = genOut.usage
            };

            auto serialized = m_serializer.serializeResponse(resp);
            if (!serialized) {
                currentError = std::move(serialized.error());
                errorStage = "Serialize";
                state = RequestState::SendError;
            } else {
                responseBody = std::move(*serialized);
                finalStatus = Http::StatusCode::Ok;
                state = RequestState::SendResponse;
            }
            break;
        }

        case RequestState::EncodeSSE: {
            // Once headersSent == true, SendError is unreachable (NoErrorAfterSSECommitInv).
            bool firstDelta = true;
            std::uint64_t nextToolIdx = 0;
            bool emittedToolCall = false;
            FinishReason finalReason = FinishReason::Stop;
            for (const auto& ev : genOut.events) {
                if (ev.isFinal) {
                    if (ev.finishReason)
                        finalReason = *ev.finishReason;
                    continue;
                }
                ChoiceDelta delta;
                delta.index = 0;
                delta.role = firstDelta ? std::optional<MessageRole>(MessageRole::Assistant) : std::nullopt;
                if (ev.isReasoning) {
                    delta.reasoningContent = ev.text;
                } else if (ev.toolCall) {
                    emittedToolCall = true;
                    delta.toolCalls.push_back(ToolCallDelta {
                        .index = nextToolIdx++,
                        .id = ev.toolCall->id,
                        .type = ev.toolCall->type,
                        .functionName = ev.toolCall->function.name,
                        .functionArguments = ev.toolCall->function.arguments });
                } else {
                    delta.content = ev.text;
                }
                const ChatCompletionChunk chunk {
                    .id = completionId,
                    .object = "chat.completion.chunk",
                    .created = created,
                    .model = chatReq.model,
                    .choices = { std::move(delta) }
                };
                firstDelta = false;
                if (auto json = m_serializer.serializeChunk(chunk)) {
                    if (auto frame = sseEncoder.encodeChunk(*json)) {
                        if (auto out = writer.writeStreamChunk(*frame))
                            wireBytes.append(*out);
                    }
                }
            }

            if (emittedToolCall && finalReason == FinishReason::Stop)
                finalReason = FinishReason::ToolCalls;

            const ChatCompletionChunk finalChunk {
                .id = completionId,
                .object = "chat.completion.chunk",
                .created = created,
                .model = chatReq.model,
                .choices = {
                    ChoiceDelta {
                        .index = 0,
                        .role = firstDelta ? std::optional<MessageRole>(MessageRole::Assistant) : std::nullopt,
                        .content = std::nullopt,
                        .toolCalls = { },
                        .finishReason = finalReason } }
            };
            const std::string fallbackFinal = R"({"id":")" + completionId + R"(","object":"chat.completion.chunk","created":)"
                + std::to_string(created) + R"(,"model":")" + chatReq.model
                + R"(","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})";
            const auto finalJson = m_serializer.serializeChunk(finalChunk);
            const std::string_view finalPayload = finalJson ? std::string_view(*finalJson) : std::string_view(fallbackFinal);
            if (chatReq.streamIncludeUsage) {
                if (auto frame = sseEncoder.encodeChunk(finalPayload)) {
                    if (auto out = writer.writeStreamChunk(*frame))
                        wireBytes.append(*out);
                }
                const ChatCompletionChunk usageChunk {
                    .id = completionId,
                    .object = "chat.completion.chunk",
                    .created = created,
                    .model = chatReq.model,
                    .choices = { },
                    .usage = genOut.usage
                };
                if (auto usageJson = m_serializer.serializeChunk(usageChunk)) {
                    if (auto finished = sseEncoder.finishWithFinalChunk(*usageJson)) {
                        if (auto out = writer.writeStreamChunk(*finished))
                            wireBytes.append(*out);
                        doneEmitted = sseEncoder.doneEmitted();
                    }
                }
            } else if (auto finished = sseEncoder.finishWithFinalChunk(finalPayload)) {
                if (auto out = writer.writeStreamChunk(*finished))
                    wireBytes.append(*out);
                doneEmitted = sseEncoder.doneEmitted();
            }
            state = RequestState::SendResponse;
            break;
        }

        case RequestState::SendResponse: {
            if (headersSent) {
                (void)writer.closeStream();
            } else if (isPreflight) {
                const bool useKeepAlive = allowKeepAlive && parsedHttpOk && Http::wantsKeepAlive(httpReq);
                auto written = writer.writeResponse(Http::StatusCode::NoContent, "", "", preflightHeaders, useKeepAlive);
                if (written) {
                    emitWire(*written);
                    headersSent = writer.headersCommitted();
                    keepAliveResp = useKeepAlive;
                }
            } else {
                const bool useKeepAlive = allowKeepAlive && parsedHttpOk && Http::wantsKeepAlive(httpReq);
                auto written = writer.writeResponse(Http::StatusCode::Ok, responseContentType, responseBody, corsHeaders, useKeepAlive);
                if (written) {
                    emitWire(*written);
                    headersSent = writer.headersCommitted();
                    keepAliveResp = useKeepAlive;
                }
            }
            if (slotHeld) {
                m_modelRunner.releaseSlot();
                slotHeld = false;
            }
            state = RequestState::Done;
            break;
        }

        case RequestState::SendError: {
            finalStatus = currentError.httpStatus;
            const std::string errBody = m_serializer.serializeError(currentError);
            const bool useKeepAlive = allowKeepAlive && parsedHttpOk && Http::wantsKeepAlive(httpReq);
            auto written = writer.writeResponse(finalStatus, "application/json", errBody, corsHeaders, useKeepAlive);
            if (written) {
                emitWire(*written);
                headersSent = writer.headersCommitted();
                keepAliveResp = useKeepAlive;
            }
            if (slotHeld) {
                m_modelRunner.releaseSlot();
                slotHeld = false;
            }
            state = RequestState::Done;
            break;
        }

        case RequestState::Done:
            break;
        }
    }

    const auto rawDurationUs = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - reqStart)
                                   .count();
    const std::uint64_t durationUs = rawDurationUs > 0 ? static_cast<std::uint64_t>(rawDurationUs) : 0ULL;
    recordTelemetry(finalStatus, matchedRouteLabel, durationUs, ttftUs, logPromptTokens, logCompletionTokens);

    const bool isError = static_cast<std::uint16_t>(finalStatus) >= 400;
    if (m_config.logRequests || m_config.accessLogSink || (m_config.logErrors && isError)) {
        const double durationMs = static_cast<double>(durationUs) / 1000.0;
        const double durationSec = static_cast<double>(durationUs) / 1e6;
        // REQ-018-03: compute prefill TPS over uncached prompt tokens using runner prefill duration when reported.
        const std::uint64_t uncachedPromptTokens = (logPromptTokens > logCachedTokens)
            ? (logPromptTokens - logCachedTokens)
            : 0ULL;
        double prefillTokPerSec = 0.0;
        if (logPrefillUs.has_value()) {
            if (*logPrefillUs > 0 && uncachedPromptTokens > 0)
                prefillTokPerSec = static_cast<double>(uncachedPromptTokens) / (static_cast<double>(*logPrefillUs) / 1e6);
        } else if (ttftUs && *ttftUs > 0 && uncachedPromptTokens > 0) {
            prefillTokPerSec = static_cast<double>(uncachedPromptTokens) / (static_cast<double>(*ttftUs) / 1e6);
        }
        // REQ-018-03: prefer runner-measured decode duration so streaming parser buffering cannot inflate decode TPS.
        double decodeTokPerSec = 0.0;
        if (logDecodeUs.has_value()) {
            if (*logDecodeUs > 0 && logCompletionTokens > 0) {
                const std::uint64_t decodeTokens = (logCompletionTokens > 1) ? (logCompletionTokens - 1) : logCompletionTokens;
                decodeTokPerSec = static_cast<double>(decodeTokens) / (static_cast<double>(*logDecodeUs) / 1e6);
            }
        } else if (ttftUs && durationUs > *ttftUs && logCompletionTokens > 0) {
            const std::uint64_t decodeTokens = (logCompletionTokens > 1) ? (logCompletionTokens - 1) : logCompletionTokens;
            decodeTokPerSec = static_cast<double>(decodeTokens) / (static_cast<double>(durationUs - *ttftUs) / 1e6);
        } else if (logCompletionTokens > 0 && durationSec > 0.0) {
            decodeTokPerSec = static_cast<double>(logCompletionTokens) / durationSec;
        }
        std::string_view logPath = "/";
        if (parsedHttpOk) {
            logPath = httpReq.target;
            if (const std::size_t qpos = logPath.find('?'); qpos != std::string_view::npos)
                logPath = logPath.substr(0, qpos);
        }
        Json::Value::Object logObj;
        logObj.emplace_back("ts", Json::Value(static_cast<std::int64_t>(nowEpochSeconds())));
        logObj.emplace_back("method", Json::Value(parsedHttpOk ? Http::methodName(httpReq.method) : std::string_view("INVALID")));
        logObj.emplace_back("path", Json::Value(logPath));
        logObj.emplace_back("status", Json::Value(static_cast<std::int64_t>(static_cast<std::uint16_t>(finalStatus))));
        logObj.emplace_back("stream", Json::Value(chatReq.stream));
        logObj.emplace_back("duration_ms", Json::Value(std::isfinite(durationMs) ? durationMs : 0.0));
        if (ttftUs)
            logObj.emplace_back("ttft_ms", Json::Value(static_cast<double>(*ttftUs) / 1000.0));
        else
            logObj.emplace_back("ttft_ms", Json::Value(nullptr));
        if (logPrefillUs)
            logObj.emplace_back("prefill_ms", Json::Value(static_cast<double>(*logPrefillUs) / 1000.0));
        else
            logObj.emplace_back("prefill_ms", Json::Value(nullptr));
        if (logDecodeUs)
            logObj.emplace_back("decode_ms", Json::Value(static_cast<double>(*logDecodeUs) / 1000.0));
        else
            logObj.emplace_back("decode_ms", Json::Value(nullptr));
        logObj.emplace_back("prompt_tokens", Json::Value(static_cast<std::int64_t>(logPromptTokens)));
        logObj.emplace_back("cached_tokens", Json::Value(static_cast<std::int64_t>(logCachedTokens)));
        logObj.emplace_back("completion_tokens", Json::Value(static_cast<std::int64_t>(logCompletionTokens)));
        logObj.emplace_back("prefill_tokens_per_sec", Json::Value(std::isfinite(prefillTokPerSec) ? prefillTokPerSec : 0.0));
        logObj.emplace_back("decode_tokens_per_sec", Json::Value(std::isfinite(decodeTokPerSec) ? decodeTokPerSec : 0.0));
        logObj.emplace_back("tokens_per_sec", Json::Value(std::isfinite(decodeTokPerSec) ? decodeTokPerSec : 0.0));
        if (isError) {
            // REQ-004-01, REQ-018-03: include structured diagnostic context on all 4xx/5xx responses.
            logObj.emplace_back("error_stage", Json::Value(errorStage));
            logObj.emplace_back("error_type", Json::Value(currentError.type));
            if (currentError.code)
                logObj.emplace_back("error_code", Json::Value(*currentError.code));
            if (currentError.param)
                logObj.emplace_back("error_param", Json::Value(*currentError.param));
            logObj.emplace_back("error_message", Json::Value(currentError.message));
            if (!parsedHttpOk) {
                logObj.emplace_back("raw_bytes", Json::Value(static_cast<std::int64_t>(rawHttp.size())));
                logObj.emplace_back("request_line_preview", Json::Value(makeLogPreview(rawHttp, 160, true)));
            } else if (errorStage == "ParseJSON" || errorStage == "ValidateSchema" || errorStage == "ValidateParams") {
                logObj.emplace_back("body_bytes", Json::Value(static_cast<std::int64_t>(httpReq.body.size())));
                if (errorStage == "ParseJSON")
                    logObj.emplace_back("body_preview", Json::Value(makeLogPreview(httpReq.body, 200, false)));
                if (jsonRoot.isObject() && (errorStage == "ValidateSchema" || errorStage == "ValidateParams")) {
                    Json::Value::Array keys;
                    keys.reserve(jsonRoot.asObject().size());
                    for (const auto& [k, v] : jsonRoot.asObject()) {
                        (void)v;
                        keys.emplace_back(k);
                    }
                    logObj.emplace_back("request_keys", Json::Value(std::move(keys)));
                }
            }
        }
        if (auto serializedLog = Json::serialize(Json::Value(std::move(logObj)))) {
            if (m_config.accessLogSink) {
                m_config.accessLogSink(*serializedLog);
            } else {
                std::lock_guard<std::mutex> lock(m_logMutex);
                std::clog << *serializedLog << '\n'
                          << std::flush;
            }
        }
    }

    return HandledResponse {
        .status = finalStatus,
        .wireBytes = std::move(wireBytes),
        .finalState = state,
        .headersCommitted = headersSent,
        .doneEmitted = doneEmitted,
        .keepAlive = keepAliveResp
    };
}

} // namespace Herald
