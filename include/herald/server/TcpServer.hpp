#pragma once

// REQ-001-03, REQ-003-03, REQ-004-01, REQ-007-01, REQ-008.
#include "herald/server/InferenceServer.hpp"
#include "http/Parser.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace herald::server {

/// @brief Runtime configuration for the hardened POSIX.1-2024 `TcpServer` (`REQ-001-03`, `REQ-004-01`, `REQ-008`).
/// @satisfies REQ-001-03
struct TcpServerConfig {
    std::string host { "127.0.0.1" }; ///< IPv4 bind address.
    std::uint16_t port { 8080 }; ///< TCP listen port (`0` requests an ephemeral OS-assigned port).
    std::size_t maxConnections { 16 }; ///< Fixed worker thread count serving concurrent client sockets.
    std::size_t maxQueuedConnections { 64 }; ///< Maximum pending accepted sockets before immediate `429`.
    std::size_t maxHeaderBytes { http::maxHeaderBytes }; ///< Maximum HTTP/1.1 header section bytes (`REQ-001-03`).
    std::size_t maxBodyBytes { http::maxBodyBytes }; ///< Maximum HTTP/1.1 request body bytes (`REQ-001-03`).
    int readTimeoutMs { 30000 }; ///< Per-socket `SO_RCVTIMEO` and `SO_SNDTIMEO` timeout in milliseconds.
    std::size_t maxKeepAliveRequests { 64 }; ///< Maximum sequential HTTP/1.1 requests per TCP connection (`REQ-017-01`).
    int keepAliveTimeoutMs { 5000 }; ///< Idle wait timeout between keep-alive requests in milliseconds (`REQ-017-01`).
    int listenBacklog { 64 }; ///< Kernel `listen()` backlog depth.
};

namespace detail {

    /// @brief Bound listener socket and shutdown self-pipe descriptor bundle (`REQ-001-03`).
    /// @satisfies REQ-001-03
    struct SocketHandles {
        int listenFd { -1 }; ///< Bound and listening TCP socket descriptor.
        std::uint16_t boundPort { 0 }; ///< Actual bound host-byte-order port.
        int wakeReadFd { -1 }; ///< Non-blocking read end of the shutdown self-pipe.
        int wakeWriteFd { -1 }; ///< Non-blocking write end of the shutdown self-pipe.
    };

    /// @brief Opens and binds listener socket and wake pipe descriptors (`REQ-001-03`, `REQ-008`).
    /// @param[in,out] config Validated and clamped TCP server configuration.
    /// @return Descriptor bundle on success, or descriptive POSIX error string.
    /// @throws std::bad_alloc if constructing error strings fails.
    /// @satisfies REQ-001-03
    [[nodiscard]] std::expected<SocketHandles, std::string> openSocketHandles(TcpServerConfig& config);

} // namespace detail

/// @brief Concurrent, disconnect-safe POSIX.1-2024 HTTP/1.1 TCP server (`REQ-001-03`, `REQ-003-03`, `REQ-004-01`, `REQ-007-01`, `REQ-008`).
/// @details Uses `http::inspectRequestFraming` to read requests cleanly across arbitrary TCP segment
///          boundaries, dispatches sockets to a bounded worker pool so overload yields immediate
///          HTTP `429 Too Many Requests` instead of stalling in the listen backlog, writes with
///          `MSG_NOSIGNAL` so mid-stream SSE disconnects cannot crash the process, and exposes an
///          async-signal-safe `requestStop()` backed by a non-blocking self-pipe.
/// @satisfies REQ-001-03
class TcpServer {
private:
    /// @brief Private pass-key restricting `std::make_unique<TcpServer>` to `TcpServer::bind`.
    /// @satisfies REQ-001-03
    struct PassKey { };

    /// @brief Internal descriptor bundle alias.
    using SocketHandles = detail::SocketHandles;

public:
    /// @brief Creates, binds, and begins listening on a TCP socket (`REQ-001-03`, `REQ-008`).
    /// @param[in,out] server Non-owning reference to the `InferenceServer` handling HTTP requests.
    /// @param[in] config Listener, timeout, and concurrency configuration.
    /// @return Owned `TcpServer` ready for `serve()`, or an error diagnostic string.
    /// @throws std::bad_alloc if allocating the server instance or copying `config` fails.
    [[nodiscard]] static std::expected<std::unique_ptr<TcpServer>, std::string> bind(
        InferenceServer& server,
        TcpServerConfig config = { })
    {
        std::expected<SocketHandles, std::string> handles = detail::openSocketHandles(config);
        if (!handles) {
            return std::unexpected(handles.error());
        }
        return std::make_unique<TcpServer>(PassKey { }, server, std::move(config), *handles);
    }

    /// @brief Pass-key constructor invoked exclusively by `TcpServer::bind` via `std::make_unique`.
    /// @param[in] key Private construction token.
    /// @param[in,out] server Non-owning `InferenceServer` reference.
    /// @param[in] config Validated server configuration.
    /// @param[in] handles Bound listener and self-pipe descriptors.
    /// @throws None (noexcept).
    TcpServer(
        PassKey key,
        InferenceServer& server,
        TcpServerConfig config,
        SocketHandles handles) noexcept;

    /// @brief Requests shutdown, joins worker threads, and closes listener/pipe descriptors.
    /// @throws None (noexcept).
    ~TcpServer() noexcept;

    /// @brief Deleted copy constructor (owns OS file descriptors and worker threads).
    TcpServer(const TcpServer&) = delete;
    /// @brief Deleted copy assignment operator (owns OS file descriptors and worker threads).
    TcpServer& operator=(const TcpServer&) = delete;
    /// @brief Deleted move constructor (self-pipe and workers hold `this`).
    TcpServer(TcpServer&&) = delete;
    /// @brief Deleted move assignment operator (self-pipe and workers hold `this`).
    TcpServer& operator=(TcpServer&&) = delete;

    /// @brief Returns the actual bound TCP port (useful when `config.port == 0`).
    /// @return Host-byte-order TCP port number.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint16_t boundPort() const noexcept { return m_boundPort; }

    /// @brief Accepts and dispatches connections until `requestStop()` is called, then drains workers.
    /// @throws std::system_error if worker thread creation fails; std::bad_alloc on vector allocation.
    void serve();

    /// @brief Signals `serve()` to exit cleanly without blocking (async-signal-safe).
    /// @details Writes one wake byte to the non-blocking self-pipe so `::poll()` returns immediately
    ///          from a `SIGINT`/`SIGTERM` handler (`POSIX.1-2024`).
    /// @throws None (noexcept).
    void requestStop() noexcept;

private:
    /// @brief Accepts one pending socket or returns immediately if shutdown/unrelated event fired.
    /// @param[in] listenRevents `pollfd::revents` reported for the listening socket.
    /// @param[in] wakeRevents `pollfd::revents` reported for the shutdown self-pipe.
    /// @return `true` when the accept loop should terminate.
    /// @throws None (noexcept).
    [[nodiscard]] bool processPollEvents(short listenRevents, short wakeRevents) noexcept;

    /// @brief Closes and discards any queued client descriptors (`REQ-001-03`).
    /// @throws None (noexcept).
    void clearPendingFds() noexcept;

    /// @brief Joins all worker threads after waking pending admission waiters (`REQ-014-03`).
    /// @throws None (noexcept).
    void stopWorkers() noexcept;

    /// @brief Worker thread loop popping accepted client descriptors from the bounded queue.
    /// @throws None (noexcept).
    void workerLoop() noexcept;

    /// @brief Reads one complete HTTP/1.1 request, invokes `InferenceServer`, and closes `clientFd`.
    /// @param[in] clientFd Connected client socket descriptor (always closed before returning).
    /// @throws None (noexcept).
    void handleClient(int clientFd) noexcept;

    InferenceServer& m_server; ///< Request state machine handler.
    TcpServerConfig m_config; ///< Immutable listener/pool configuration.
    int m_listenFd { -1 }; ///< Listening TCP socket descriptor.
    std::uint16_t m_boundPort { 0 }; ///< Actual bound host-byte-order port.
    int m_wakeReadFd { -1 }; ///< Read end of the shutdown self-pipe.
    int m_wakeWriteFd { -1 }; ///< Write end of the shutdown self-pipe.
    std::atomic<bool> m_stopRequested { false }; ///< Async-signal-safe shutdown flag.
    std::mutex m_queueMutex; ///< Guards `m_pendingFds` and `m_shuttingDown`.
    std::condition_variable m_queueCv; ///< Wakes workers on queued sockets or shutdown.
    std::deque<int> m_pendingFds; ///< Bounded FIFO queue of accepted client descriptors.
    bool m_shuttingDown { false }; ///< True once `serve()` stops accepting new connections.
    std::vector<std::thread> m_workers; ///< Fixed worker thread pool.
};

} // namespace herald::server
