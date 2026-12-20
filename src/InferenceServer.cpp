// REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006, REQ-007, REQ-010, REQ-011.
#include "herald/InferenceServer.hpp"

#include "http/ResponseWriter.hpp"
#include "sse/SSEEncoder.hpp"

#include <chrono>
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

} // namespace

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

    Http::Request httpReq;
    EndpointRoute route = EndpointRoute::ChatCompletions;
    Json::Value jsonRoot;
    ChatCompletionRequest chatReq;
    ModelRunner::GenerationOutput genOut;
    APIError currentError;
    std::string responseBody;
    std::string wireBytes;
    bool slotHeld = false;
    bool headersSent = false;
    bool doneEmitted = false;
    bool streamedIncrementally = false;
    bool sinkBroken = false;
    bool parsedHttpOk = false;
    bool isPreflight = false;
    bool keepAliveResp = false;
    Http::StatusCode finalStatus = Http::StatusCode::Ok;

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
                state = RequestState::SendError;
            } else {
                parsedHttpOk = true;
                route = res->route;
                httpReq = std::move(res->request);
                if (route == EndpointRoute::OptionsPreflight) {
                    // RFC 9110 §9.3.7 / REQ-017: answer CORS preflight immediately with 204 No Content.
                    isPreflight = true;
                    finalStatus = Http::StatusCode::NoContent;
                    state = RequestState::SendResponse;
                } else if (route == EndpointRoute::Health) {
                    // REQ-012 / ParseHTTP_Health: liveness probe bypasses auth and JSON parsing.
                    auto healthJson = m_serializer.serializeHealth(HealthResponse { .status = "ok" });
                    if (!healthJson) {
                        currentError = std::move(healthJson.error());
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
                state = RequestState::SendError;
            } else if (route == EndpointRoute::Models) {
                // REQ-012 / ValidateAuth_AcceptModels: authenticated GET /v1/models returns OpenAI list.
                ModelsListResponse listResp;
                listResp.data.push_back(ModelInfo {
                    .id = m_config.modelId,
                    .object = "model",
                    .created = m_startedAt,
                    .ownedBy = "herald" });
                auto modelsJson = m_serializer.serializeModelsList(listResp);
                if (!modelsJson) {
                    currentError = std::move(modelsJson.error());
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
                    state = RequestState::SendError;
                } else {
                    genOut = std::move(*res);
                    state = RequestState::Serialize;
                }
                break;
            }

            // True incremental SSE streaming (REQ-003, REQ-013): commit headers on first token or tool_call event.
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
                state = RequestState::SendError;
                break;
            }

            if (!headersSent) {
                auto sseHeaders = writer.commitEventStreamHeaders(corsHeaders);
                if (!sseHeaders) {
                    currentError = makeApiError(
                        Http::StatusCode::InternalServerError,
                        std::string(Http::describeWriteError(sseHeaders.error())),
                        "server_error",
                        "sse_commit_failed");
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
                    // REQ-012 / EncodeSSE_Finish: emit finish chunk, then trailing choices: [] usage chunk + [DONE].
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
                auto written = writer.writeResponse(Http::StatusCode::Ok, "application/json", responseBody, corsHeaders, useKeepAlive);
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
