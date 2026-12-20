#pragma once

#include "herald/ModelRunner.hpp"
#include "herald/RequestHandler.hpp"
#include "herald/ResponseSerializer.hpp"
#include "herald/Types.hpp"
#include "http/Types.hpp"

#include <atomic>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace Herald {

/// @brief Runtime configuration for `InferenceServer` (`REQ-001`, `REQ-004`).
struct ServerConfig {
    std::optional<std::string> bearerToken { }; ///< Optional expected `Authorization: Bearer` token.
    std::string modelId { "qwen3.5-4b-q4_k_m" }; ///< Default model identifier echoed in responses.
    std::optional<std::string> corsOrigin { }; ///< Optional `Access-Control-Allow-Origin` value enabling CORS (`REQ-017`).
};

/// @brief Outcome of handling a single raw HTTP/1.1 request (`HeraldServer.tla`, `TerminalCleanInv`).
struct HandledResponse {
    Http::StatusCode status { Http::StatusCode::Ok }; ///< Final HTTP status code (`200/204/400/401/404/405/429/500`).
    std::string wireBytes; ///< Complete serialized HTTP/1.1 wire bytes.
    RequestState finalState { RequestState::Done }; ///< Final `HandleChatCompletion` state (always `Done`).
    bool headersCommitted { false }; ///< `true` once response headers were committed.
    bool doneEmitted { false }; ///< `true` iff SSE `data: [DONE]\n\n` was emitted (`REQ-003`).
    bool keepAlive { false }; ///< `true` when the transport may keep the TCP connection open (`REQ-017`).
};

/// @brief Top-level `InferenceServer` executing the 13-state `HandleChatCompletion` state machine (`REQ-001`..`REQ-011`).
/// @details Composes `RequestHandler`, `ResponseSerializer`, `ModelRunner`, `Http::ResponseWriter`,
///          and `SSE::StreamEncoder`. Enforces `NoErrorAfterSSECommitInv`, `REQ005_UsageAccountingInv`,
///          and `TerminalCleanInv` structurally via an exhaustive `switch` with no `default:`.
class InferenceServer {
public:
    /// @brief Optional incremental sink receiving serialized HTTP/SSE wire chunks as they are produced (`REQ-003`).
    using WireSink = std::function<void(std::string_view)>;

    /// @brief Fallible incremental sink returning `false` when the peer disconnects (`REQ-003`, `REQ-008`).
    using FallibleWireSink = std::function<bool(std::string_view)>;

    /// @brief Constructs an `InferenceServer` bound to `modelRunner` and `config`.
    /// @param[in,out] modelRunner Non-owning reference to the inference backend.
    /// @param[in] config Optional Bearer auth token and model identifier.
    /// @throws std::bad_alloc if copying `config` strings fails.
    InferenceServer(ModelRunner& modelRunner, ServerConfig config = { });

    /// @brief Processes one raw HTTP/1.1 request through all 13 states of `HandleChatCompletion`.
    /// @param[in] rawHttp Complete raw HTTP/1.1 request bytes.
    /// @return `HandledResponse` terminating in `RequestState::Done` (`TerminalCleanInv`).
    /// @throws std::bad_alloc if building response buffers fails.
    [[nodiscard]] HandledResponse handleRawRequest(std::string_view rawHttp);

    /// @brief Processes one raw HTTP/1.1 request, streaming SSE frames incrementally to `sink` (`REQ-003`).
    /// @param[in] rawHttp Complete raw HTTP/1.1 request bytes.
    /// @param[in] sink Optional callback receiving headers and SSE frames immediately as tokens arrive.
    /// @return `HandledResponse` terminating in `RequestState::Done` (`TerminalCleanInv`).
    /// @throws std::bad_alloc if building response buffers fails.
    [[nodiscard]] HandledResponse handleRawRequest(std::string_view rawHttp, const WireSink& sink);

    /// @brief Processes one raw HTTP/1.1 request with a disconnect-aware `FallibleWireSink` (`REQ-003`, `REQ-008`, `REQ-017`).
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

    /// @brief Cancels and wakes any requests waiting in the runner's admission queue (`REQ-014`).
    /// @throws None (noexcept).
    void cancelPendingRequests() noexcept { m_modelRunner.cancelQueuedSlots(); }

private:
    RequestHandler m_requestHandler { }; ///< HTTP/auth/JSON/schema/params handler.
    ResponseSerializer m_serializer { }; ///< Non-streaming, chunk, and error JSON serializer.
    ModelRunner& m_modelRunner; ///< Injected model execution backend.
    ServerConfig m_config; ///< Server runtime configuration.
    std::uint64_t m_startedAt { 0 }; ///< Unix epoch seconds captured at startup for `/v1/models` (`REQ-012`).
    std::atomic<std::uint64_t> m_requestCounter { 0 }; ///< Monotonic atomic counter used for completion IDs.
};

} // namespace Herald
