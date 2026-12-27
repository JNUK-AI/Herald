// REQ-001-02, REQ-002-02, REQ-003-02, REQ-004-01, REQ-005-02, REQ-006-01, REQ-012-02, REQ-016-03, REQ-017-02, REQ-018-03.
#include "ResponseStream.hpp"

namespace herald::server {

namespace {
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
