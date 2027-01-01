#pragma once

#include "herald/protocol/RequestHandler.hpp"
#include "herald/protocol/ResponseSerializer.hpp"
#include "herald/runner/EmbeddingRunner.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "herald/types/Types.hpp"
#include "http/Types.hpp"

#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace herald::server {

/// @brief Runtime configuration for `InferenceServer` (`REQ-001-02`, `REQ-004-01`, `REQ-017-02`, `REQ-018-03`).
/// @satisfies REQ-001-02
struct ServerConfig {
    /// @brief Optional callback receiving one compact JSON access log line per completed request (`REQ-018-03`).
    using AccessLogSink = std::function<void(std::string_view)>;

    std::optional<std::string> bearerToken { }; ///< Optional expected `Authorization: Bearer` token.
    std::string modelId { "qwen3.5-4b-q4_k_m" }; ///< Default model identifier echoed in responses.
    bool chatEnabled { true }; ///< Enables `POST /v1/chat/completions` when `true` (`REQ-025-04`).
    std::string embedModelId { }; ///< Model identifier advertised for `POST /v1/embeddings` (`REQ-025-04`).
    std::optional<std::string> corsOrigin { }; ///< Optional `Access-Control-Allow-Origin` value enabling CORS (`REQ-017-02`).
    bool logRequests { false }; ///< Emits one structured JSON access log line per request to `std::clog` (`REQ-018-03`).
    bool logErrors { false }; ///< Emits structured JSON error diagnostics to `std::clog` on HTTP 4xx/5xx responses (`REQ-004-01`, `REQ-018-03`).
    AccessLogSink accessLogSink { }; ///< Optional sink overriding `std::clog` for testing (`REQ-018-03`).
};

/// @brief Outcome of handling a single raw HTTP/1.1 request (`HeraldServer.tla`, `TerminalCleanInv`).
/// @satisfies REQ-001-02
struct HandledResponse {
    http::StatusCode status { http::StatusCode::Ok }; ///< Final HTTP status code (`200/204/400/401/404/405/429/500`).
    std::string wireBytes; ///< Complete serialized HTTP/1.1 wire bytes.
    herald::types::RequestState finalState { herald::types::RequestState::Done }; ///< Final `HandleChatCompletion` state (always `Done`).
    bool headersCommitted { false }; ///< `true` once response headers were committed.
    bool doneEmitted { false }; ///< `true` iff SSE `data: [DONE]\n\n` was emitted (`REQ-003-02`).
    bool keepAlive { false }; ///< `true` when the transport may keep the TCP connection open (`REQ-017-02`).
};

/// @brief Top-level `InferenceServer` executing the 13-state `HandleChatCompletion` state machine (`REQ-001-02`..`REQ-011`).
/// @details Composes `RequestHandler`, `ResponseSerializer`, `ModelRunner`, `http::ResponseWriter`,
///          and `sse::StreamEncoder`. Enforces `NoErrorAfterSSECommitInv`, `REQ005_UsageAccountingInv`,
///          and `TerminalCleanInv` structurally via an exhaustive `switch` with no `default:`.
/// @satisfies REQ-001-02
class InferenceServer {
public:
    /// @brief Optional incremental sink receiving serialized HTTP/SSE wire chunks as they are produced (`REQ-003-02`).
    using WireSink = std::function<void(std::string_view)>;

    /// @brief Fallible incremental sink returning `false` when the peer disconnects (`REQ-003-02`, `REQ-008`).
    using FallibleWireSink = std::function<bool(std::string_view)>;

    /// @brief Constructs an `InferenceServer` bound to `modelRunner` and `config`.
    /// @param[in,out] modelRunner Non-owning reference to the chat inference backend.
    /// @param[in] config Optional Bearer auth token, model identifiers, and telemetry flags.
    /// @param[in,out] embedRunner Optional non-owning embedding backend (`REQ-025-04`).
    /// @throws std::bad_alloc if copying `config` strings fails.
    InferenceServer(
        herald::runner::ModelRunner& modelRunner,
        ServerConfig config                          = { },
        herald::runner::EmbeddingRunner* embedRunner = nullptr);

    /// @brief Processes one raw HTTP/1.1 request through all 13 states of `HandleChatCompletion`.
    /// @param[in] rawHttp Complete raw HTTP/1.1 request bytes.
    /// @return `HandledResponse` terminating in `RequestState::Done` (`TerminalCleanInv`).
    /// @throws std::bad_alloc if building response buffers fails.
    [[nodiscard]] HandledResponse handleRawRequest(std::string_view rawHttp);

    /// @brief Processes one raw HTTP/1.1 request, streaming SSE frames incrementally to `sink` (`REQ-003-02`).
    /// @param[in] rawHttp Complete raw HTTP/1.1 request bytes.
    /// @param[in] sink Optional callback receiving headers and SSE frames immediately as tokens arrive.
    /// @return `HandledResponse` terminating in `RequestState::Done` (`TerminalCleanInv`).
    /// @throws std::bad_alloc if building response buffers fails.
    [[nodiscard]] HandledResponse handleRawRequest(std::string_view rawHttp, const WireSink& sink);

    /// @brief Processes one raw HTTP/1.1 request with a disconnect-aware `FallibleWireSink` (`REQ-003-02`, `REQ-008`, `REQ-017-02`).
    /// @details Stops token generation early when `sink` returns `false`, while still completing
    ///          the state machine and releasing the execution slot (`TerminalCleanInv`).
    /// @param[in] rawHttp Complete raw HTTP/1.1 request bytes.
    /// @param[in] sink Optional fallible callback returning `false` on transport write failure.
    /// @param[in] allowKeepAlive Permits `Connection: keep-alive` on non-streaming responses when `true`.
    /// @return `HandledResponse` terminating in `RequestState::Done` (`TerminalCleanInv`).
    /// @throws std::bad_alloc if building response buffers fails.
    [[nodiscard]] HandledResponse handleRawRequestWithSink(
        std::string_view rawHttp,
        const FallibleWireSink& sink,
        bool allowKeepAlive = false);

    /// @brief Cancels and wakes any requests waiting in the runner admission queues (`REQ-014-01`, `REQ-025-04`).
    /// @throws None (noexcept).
    void cancelPendingRequests() noexcept
    {
        this->m_modelRunner.cancelQueuedSlots();
        if (m_embeddingRunner != nullptr) {
            m_embeddingRunner->cancelQueuedSlots();
        }
    }

    /// @brief Renders all server and runner metrics in Prometheus text exposition format 0.0.4 (`REQ-018-03`).
    /// @return Formatted Prometheus metrics payload.
    /// @throws std::bad_alloc if string construction fails.
    [[nodiscard]] std::string renderPrometheusMetrics() const;

private:
    /// @brief Compact telemetry payload passed to `recordTelemetry` (`REQ-018-03`).
    /// @satisfies REQ-018-03
    struct TelemetryEvent {
        http::StatusCode status { http::StatusCode::Ok }; ///< Final HTTP status code.
        std::string_view route; ///< Matched route label.
        std::uint64_t durationUs { 0 }; ///< Total request wall-clock duration in microseconds.
        std::optional<std::uint64_t> ttftUs { }; ///< Optional time-to-first-token duration in microseconds.
        std::uint64_t promptTokens { 0 }; ///< Prompt token count recorded for chat completions.
        std::uint64_t completionTokens { 0 }; ///< Completion token count recorded for chat completions.
    };

    /// @brief Records status, route, token, and latency telemetry counters after a request completes (`REQ-018-03`).
    /// @param[in] event Completed request telemetry event.
    /// @throws None (noexcept).
    void recordTelemetry(const TelemetryEvent& event) noexcept;

    herald::protocol::RequestHandler m_requestHandler { }; ///< HTTP/auth/JSON/schema/params handler.
    herald::protocol::ResponseSerializer m_serializer { }; ///< Non-streaming, chunk, and error JSON serializer.
    herald::runner::ModelRunner& m_modelRunner; ///< Injected model execution backend.
    herald::runner::EmbeddingRunner* m_embeddingRunner { nullptr }; ///< Optional injected embedding backend (`REQ-025-04`).
    ServerConfig m_config; ///< Server runtime configuration.
    std::uint64_t m_startedAt { 0 }; ///< Unix epoch seconds captured at startup for `/v1/models` and uptime (`REQ-012-02`, `REQ-018-03`).
    std::atomic<std::uint64_t> m_requestCounter { 0 }; ///< Monotonic atomic counter used for completion IDs.

    mutable std::mutex m_logMutex; ///< Serializes access log writes to `std::clog` (`REQ-018-03`).
    std::atomic<std::uint64_t> m_activeRequests { 0 }; ///< Current in-flight HTTP requests (`REQ-018-03`).
    std::atomic<std::uint64_t> m_status200 { 0 }; ///< Count of HTTP `200` responses.
    std::atomic<std::uint64_t> m_status204 { 0 }; ///< Count of HTTP `204` responses.
    std::atomic<std::uint64_t> m_status400 { 0 }; ///< Count of HTTP `400` responses.
    std::atomic<std::uint64_t> m_status401 { 0 }; ///< Count of HTTP `401` responses.
    std::atomic<std::uint64_t> m_status404 { 0 }; ///< Count of HTTP `404` responses.
    std::atomic<std::uint64_t> m_status405 { 0 }; ///< Count of HTTP `405` responses.
    std::atomic<std::uint64_t> m_status429 { 0 }; ///< Count of HTTP `429` responses.
    std::atomic<std::uint64_t> m_status500 { 0 }; ///< Count of HTTP `500` responses.
    std::atomic<std::uint64_t> m_routeChat { 0 }; ///< Count of `/v1/chat/completions` requests.
    std::atomic<std::uint64_t> m_routeEmbeddings { 0 }; ///< Count of `/v1/embeddings` requests (`REQ-025-04`).
    std::atomic<std::uint64_t> m_routeModels { 0 }; ///< Count of `/v1/models` requests.
    std::atomic<std::uint64_t> m_routeHealth { 0 }; ///< Count of `/health` requests.
    std::atomic<std::uint64_t> m_routeMetrics { 0 }; ///< Count of `/metrics` requests.
    std::atomic<std::uint64_t> m_routeOptions { 0 }; ///< Count of `OPTIONS` preflight requests.
    std::atomic<std::uint64_t> m_routeUnknown { 0 }; ///< Count of unmatched/malformed route requests.
    std::atomic<std::uint64_t> m_promptTokensTotal { 0 }; ///< Cumulative prompt tokens served.
    std::atomic<std::uint64_t> m_completionTokensTotal { 0 }; ///< Cumulative completion tokens served.
    std::atomic<std::uint64_t> m_requestDurationUsTotal { 0 }; ///< Cumulative request latency in microseconds.
    std::atomic<std::uint64_t> m_requestDurationCount { 0 }; ///< Total timed requests.
    std::atomic<std::uint64_t> m_ttftUsTotal { 0 }; ///< Cumulative TTFT in microseconds.
    std::atomic<std::uint64_t> m_ttftCount { 0 }; ///< Total requests with recorded TTFT.
};

} // namespace herald::server
