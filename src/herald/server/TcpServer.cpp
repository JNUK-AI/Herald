// REQ-001-03, REQ-003-03, REQ-004-01, REQ-007-01, REQ-008.
#include "herald/server/TcpServer.hpp"

#include "http/ResponseWriter.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <utility>

namespace herald::server {

namespace {

    /// @brief RAII wrapper closing a POSIX file descriptor on scope exit (`REQ-008`).
    class UniqueFd final {
    public:
        /// @brief Takes ownership of `fd`.
        /// @param[in] fd POSIX file descriptor, or `-1` for empty.
        /// @throws None (noexcept).
        explicit UniqueFd(int fd = -1) noexcept
            : m_fd(fd)
        {
        }

        /// @brief Closes the owned descriptor if valid.
        /// @throws None (noexcept).
        ~UniqueFd() noexcept
        {
            if (m_fd >= 0) {
                ::close(m_fd);
            }
        }

        UniqueFd(const UniqueFd&)            = delete;
        UniqueFd& operator=(const UniqueFd&) = delete;
        UniqueFd(UniqueFd&&)                 = delete;
        UniqueFd& operator=(UniqueFd&&)      = delete;

        /// @brief Returns the underlying descriptor without releasing ownership.
        /// @return Raw file descriptor or `-1`.
        /// @throws None (noexcept).
        [[nodiscard]] int get() const noexcept { return m_fd; }

        /// @brief Releases ownership and returns the raw descriptor.
        /// @return Raw file descriptor or `-1`.
        /// @throws None (noexcept).
        [[nodiscard]] int release() noexcept
        {
            const int fd = m_fd;
            m_fd         = -1;
            return fd;
        }

    private:
        int m_fd { -1 }; ///< Owned POSIX file descriptor.
    };

    /// @brief Sets `O_NONBLOCK` and `O_CLOEXEC` flags on a pipe descriptor (`POSIX.1-2024`).
    /// @param[in] fd Pipe file descriptor.
    /// @return `true` on success, `false` on `fcntl` failure.
    /// @throws None (noexcept).
    [[nodiscard]] bool setNonBlockCloExec(int fd) noexcept
    {
        const int flags = ::fcntl(fd, F_GETFL, 0);
        if ((flags < 0) || (::fcntl(fd, F_SETFL, static_cast<int>(static_cast<unsigned int>(flags) | static_cast<unsigned int>(O_NONBLOCK))) < 0)) {
            return false;
        }
        const int fdFlags = ::fcntl(fd, F_GETFD, 0);
        if ((fdFlags < 0) || (::fcntl(fd, F_SETFD, static_cast<int>(static_cast<unsigned int>(fdFlags) | static_cast<unsigned int>(FD_CLOEXEC))) < 0)) {
            return false;
        }
        return true;
    }

    /// @brief Configures `SO_RCVTIMEO` and `SO_SNDTIMEO` on a connected socket (`REQ-008`).
    /// @param[in] fd Connected socket descriptor.
    /// @param[in] timeoutMs Timeout in milliseconds (clamped to `>= 1`).
    /// @throws None (noexcept).
    void setSocketTimeouts(int fd, int timeoutMs) noexcept
    {
        const int clamped = std::max(1, timeoutMs);
        timeval tv { };
        tv.tv_sec  = clamped / 1000;
        tv.tv_usec = static_cast<suseconds_t>((clamped % 1000) * 1000);
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, static_cast<unsigned int>(sizeof(tv)));
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, static_cast<unsigned int>(sizeof(tv)));
    }

    /// @brief Transmits all bytes over `fd` using `MSG_NOSIGNAL` to survive peer disconnects (`REQ-003-03`).
    /// @param[in] fd Connected client socket descriptor.
    /// @param[in] data Serialized HTTP/1.1 or SSE bytes.
    /// @return `true` if all bytes were written, `false` on disconnect or write error.
    /// @throws None (noexcept).
    [[nodiscard]] bool sendAll(int fd, std::string_view data) noexcept
    {
        int sendFlags = 0;
#ifdef MSG_NOSIGNAL
        sendFlags = MSG_NOSIGNAL;
#endif
        std::size_t sent = 0;
        while (sent < data.size()) {
            const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, sendFlags);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                return false;
            }
            sent += static_cast<std::size_t>(n);
        }
        return true;
    }

    /// @brief Emits an immediate HTTP `429 Too Many Requests` JSON envelope when the accept queue is full (`REQ-004-01`).
    /// @param[in] clientFd Connected client socket descriptor.
    /// @throws None (noexcept).
    void sendQueueFull429(int clientFd) noexcept
    {
        try {
            http::ResponseWriter writer;
            constexpr std::string_view body                             = R"({"error":{"message":"Server connection queue full; retry later","type":"rate_limit_error","code":"rate_limit_exceeded"}})";
            const std::expected<std::string, http::WriteErrorCode> wire = writer.writeResponse(http::StatusCode::TooManyRequests, "application/json", body);
            if (wire) {
                (void)sendAll(clientFd, *wire);
            }
        } catch (...) {
            // Best-effort overload rejection; never abort the accept loop.
        }
    }

    /// @brief Creates and binds a listening IPv4 TCP socket, returning the fd and bound port (`REQ-001-03`).
    /// @param[in] config Listener host, port, and backlog configuration.
    /// @return Pair of owned listening fd and host-byte-order bound port, or diagnostic error string.
    /// @throws std::bad_alloc if formatting error diagnostics fails.
    [[nodiscard]] std::expected<std::pair<int, std::uint16_t>, std::string> createListenSocket(const TcpServerConfig& config)
    {
        UniqueFd listenFd(::socket(AF_INET, SOCK_STREAM, 0));
        if (listenFd.get() < 0) {
            return std::unexpected("Failed to create TCP socket");
        }
        const int reuse = 1;
        (void)::setsockopt(listenFd.get(), SOL_SOCKET, SO_REUSEADDR, &reuse, static_cast<unsigned int>(sizeof(reuse)));

        sockaddr_in addr { };
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(config.port);
        if (::inet_pton(AF_INET, config.host.c_str(), &addr.sin_addr) != 1) {
            return std::unexpected("Invalid bind address: " + config.host);
        }
        const sockaddr* const bindAddr = static_cast<const sockaddr*>(static_cast<const void*>(&addr));
        if (::bind(listenFd.get(), bindAddr, static_cast<unsigned int>(sizeof(addr))) != 0) {
            return std::unexpected("Failed to bind " + config.host + ':' + std::to_string(static_cast<int>(config.port)));
        }
        if (::listen(listenFd.get(), config.listenBacklog) != 0) {
            return std::unexpected("Failed to listen on TCP socket");
        }
        sockaddr_in actual { };
        socklen_t actualLen        = static_cast<unsigned int>(sizeof(actual));
        sockaddr* const actualAddr = static_cast<sockaddr*>(static_cast<void*>(&actual));
        if (::getsockname(listenFd.get(), actualAddr, &actualLen) != 0) {
            return std::unexpected("Failed to query bound TCP port");
        }
        return std::pair<int, std::uint16_t> { listenFd.release(), ntohs(actual.sin_port) };
    }

    /// @brief Creates a non-blocking, close-on-exec shutdown self-pipe (`POSIX.1-2024`).
    /// @return Pair of `{readFd, writeFd}`, or diagnostic error string.
    /// @throws std::bad_alloc if constructing an error string fails.
    [[nodiscard]] std::expected<std::pair<int, int>, std::string> createWakePipe()
    {
        int pipeFds[2] { -1, -1 };
        if (::pipe(pipeFds) != 0) {
            return std::unexpected("Failed to create shutdown self-pipe");
        }
        UniqueFd wakeRead(pipeFds[0]);
        UniqueFd wakeWrite(pipeFds[1]);
        if (!setNonBlockCloExec(wakeRead.get()) || !setNonBlockCloExec(wakeWrite.get())) {
            return std::unexpected("Failed to configure shutdown self-pipe");
        }
        return std::pair<int, int> { wakeRead.release(), wakeWrite.release() };
    }

    /// @brief Checks whether accumulated bytes satisfy framing completion or require more data (`REQ-001-03`).
    /// @param[in,out] raw Persistent read buffer.
    /// @param[in] maxHeaders Maximum permitted header section bytes.
    /// @param[in] maxBody Maximum permitted request body bytes.
    /// @param[in,out] reservedForBody Tracks whether `raw` was already reserved for body size.
    /// @return `RequestFraming` when complete/invalid, or `std::nullopt` when more bytes are needed.
    /// @throws std::bad_alloc if reserving `raw` fails.
    [[nodiscard]] std::optional<http::RequestFraming> checkFramingProgress(
        std::string& raw,
        std::size_t maxHeaders,
        std::size_t maxBody,
        bool& reservedForBody)
    {
        const http::RequestFraming framing = http::inspectRequestFraming(raw, maxHeaders, maxBody);
        if ((framing.status == http::FramingStatus::Complete) || (framing.status == http::FramingStatus::Invalid)) {
            return framing;
        }
        if ((framing.status == http::FramingStatus::NeedMoreBody) && !reservedForBody && (framing.expectedTotalBytes > 0)) {
            raw.reserve(std::min(framing.expectedTotalBytes, maxHeaders + 4 + maxBody));
            reservedForBody = true;
        }
        return std::nullopt;
    }

    /// @brief Reads bytes from `fd` into `raw` until one HTTP/1.1 request is complete or invalid (`REQ-001-03`, `REQ-017-01`).
    /// @param[in] fd Connected client socket descriptor.
    /// @param[in,out] raw Persistent read buffer (retains pipelined bytes across keep-alive requests).
    /// @param[in] maxHeaders Maximum permitted header section bytes.
    /// @param[in] maxBody Maximum permitted request body bytes.
    /// @param[in] stopRequested Shutdown flag observed between reads.
    /// @return `RequestFraming` for the next request, or `std::nullopt` if peer closed/timed out with 0 bytes.
    /// @throws std::bad_alloc if growing `raw` fails.
    [[nodiscard]] std::optional<http::RequestFraming> readNextHttpRequest(
        int fd,
        std::string& raw,
        std::size_t maxHeaders,
        std::size_t maxBody,
        const std::atomic<bool>& stopRequested)
    {
        bool reservedForBody = false;
        if (!raw.empty()) {
            const std::optional<http::RequestFraming> done = checkFramingProgress(raw, maxHeaders, maxBody, reservedForBody);
            if (done.has_value()) {
                return done;
            }
        }
        std::array<char, 16384> chunk { };
        while (!stopRequested.load(std::memory_order_acquire)) {
            const ssize_t n = ::recv(fd, chunk.data(), chunk.size(), 0);
            if ((n < 0) && (errno == EINTR)) {
                continue;
            }
            if (n <= 0) {
                return raw.empty() ? std::nullopt : std::optional<http::RequestFraming>(http::inspectRequestFraming(raw, maxHeaders, maxBody));
            }
            raw.append(chunk.data(), static_cast<std::size_t>(n));
            const std::optional<http::RequestFraming> done = checkFramingProgress(raw, maxHeaders, maxBody, reservedForBody);
            if (done.has_value()) {
                return done;
            }
        }
        return raw.empty() ? std::nullopt : std::optional<http::RequestFraming>(http::inspectRequestFraming(raw, maxHeaders, maxBody));
    }

    /// @brief Waits up to `timeoutMs` for `fd` to become readable, waking promptly on `stopRequested` (`REQ-017-01`).
    /// @param[in] fd Connected socket descriptor.
    /// @param[in] timeoutMs Maximum idle wait in milliseconds.
    /// @param[in] stopRequested Shutdown flag checked every 50 ms slice.
    /// @return `true` if `fd` is readable before timeout/shutdown, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool waitReadableInterruptible(
        int fd,
        int timeoutMs,
        const std::atomic<bool>& stopRequested) noexcept
    {
        int remaining = std::max(0, timeoutMs);
        while ((remaining > 0) && !stopRequested.load(std::memory_order_acquire)) {
            const int slice = std::min(remaining, 50);

            pollfd pfd { .fd = fd, .events = POLLIN, .revents = 0 };

            const int rc = ::poll(&pfd, 1, slice);
            if (rc > 0) {
                const unsigned int mask = static_cast<unsigned int>(POLLIN) | static_cast<unsigned int>(POLLHUP) | static_cast<unsigned int>(POLLERR);
                return (static_cast<unsigned int>(pfd.revents) & mask) != 0U;
            }
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            remaining -= slice;
        }
        return false;
    }

    /// @brief Checks without blocking whether the peer socket reported an error or hangup (`REQ-003-03`).
    /// @details Intentionally ignores `POLLRDHUP`/half-close so clients that call `shutdown(SHUT_WR)`
    ///          after sending an HTTP request can still read the complete SSE response.
    /// @param[in] fd Connected client socket descriptor.
    /// @return `true` if `POLLERR` or `POLLHUP` is asserted.
    /// @throws None (noexcept).
    [[nodiscard]] bool isSocketErrorOrHangup(int fd) noexcept
    {
        struct pollfd pfd {
            .fd      = fd,
            .events  = POLLERR | POLLHUP,
            .revents = 0
        };
        const int rc          = ::poll(&pfd, 1, 0);
        const auto revents    = static_cast<unsigned int>(pfd.revents);
        const auto hangupMask = static_cast<unsigned int>(POLLERR | POLLHUP);
        return (rc > 0) && ((revents & hangupMask) != 0U);
    }

    /// @brief Writes one HTTP/SSE wire chunk when the peer socket remains healthy (`REQ-003-03`).
    /// @details Does not suppress writes during graceful server stop so shutdown-woken waiters
    ///          still receive their HTTP `429 Too Many Requests` envelope (`REQ-014-03`).
    /// @param[in] fd Connected client socket descriptor.
    /// @param[in] chunk Serialised wire bytes to transmit.
    /// @param[in,out] writeOk Cumulative transport health flag.
    /// @return `true` if transmission succeeded.
    /// @throws None (noexcept).
    [[nodiscard]] bool writeClientChunk(int fd, std::string_view chunk, bool& writeOk) noexcept
    {
        if (isSocketErrorOrHangup(fd)) {
            writeOk = false;
            return false;
        }
        writeOk = sendAll(fd, chunk) && writeOk;
        return writeOk;
    }

} // namespace

TcpServer::TcpServer(
    PassKey,
    InferenceServer& server,
    TcpServerConfig config,
    SocketHandles handles) noexcept
    : m_server(server)
    , m_config(std::move(config))
{
    m_listenFd    = handles.listenFd;
    m_boundPort   = handles.boundPort;
    m_wakeReadFd  = handles.wakeReadFd;
    m_wakeWriteFd = handles.wakeWriteFd;
}

void TcpServer::clearPendingFds() noexcept
{
    std::lock_guard<std::mutex> lock(m_queueMutex);
    while (!m_pendingFds.empty()) {
        ::close(m_pendingFds.front());
        this->m_pendingFds.pop_front();
    }
}

TcpServer::~TcpServer() noexcept
{
    requestStop();
    stopWorkers();
    clearPendingFds();
    if (m_listenFd >= 0) {
        ::close(m_listenFd);
        m_listenFd = -1;
    }
    if (m_wakeReadFd >= 0) {
        ::close(m_wakeReadFd);
        m_wakeReadFd = -1;
    }
    if (m_wakeWriteFd >= 0) {
        ::close(m_wakeWriteFd);
        m_wakeWriteFd = -1;
    }
}

void TcpServer::stopWorkers() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_shuttingDown = true;
    }
    m_queueCv.notify_all();
    // REQ-014-03: wake any worker threads blocked in ModelRunner's FIFO admission queue before join().
    m_server.cancelPendingRequests();
    for (std::thread& worker : m_workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    m_workers.clear();
}

std::expected<detail::SocketHandles, std::string> detail::openSocketHandles(TcpServerConfig& config)
{
    if (config.maxConnections == 0) {
        config.maxConnections = 1;
    }
    if (config.maxQueuedConnections == 0) {
        config.maxQueuedConnections = 1;
    }
    if (config.listenBacklog <= 0) {
        config.listenBacklog = 16;
    }

    const std::expected<std::pair<int, std::uint16_t>, std::string> listenRes = createListenSocket(config);
    if (!listenRes) {
        return std::unexpected(listenRes.error());
    }
    UniqueFd listenGuard(listenRes->first);

    const std::expected<std::pair<int, int>, std::string> pipeRes = createWakePipe();
    if (!pipeRes) {
        return std::unexpected(pipeRes.error());
    }
    UniqueFd readGuard(pipeRes->first);
    UniqueFd writeGuard(pipeRes->second);

    return detail::SocketHandles {
        .listenFd    = listenGuard.release(),
        .boundPort   = listenRes->second,
        .wakeReadFd  = readGuard.release(),
        .wakeWriteFd = writeGuard.release()
    };
}

void TcpServer::requestStop() noexcept
{
    this->m_stopRequested.store(true, std::memory_order_release);
    if (m_wakeWriteFd >= 0) {
        const char wakeByte   = 'x';
        const ssize_t ignored = ::write(m_wakeWriteFd, &wakeByte, 1);
        (void)ignored;
    }
}

bool TcpServer::processPollEvents(short listenRevents, short wakeRevents) noexcept
{
    if ((static_cast<unsigned int>(wakeRevents) & static_cast<unsigned int>(POLLIN)) != 0U) {
        std::array<char, 64> drain { };
        while (::read(this->m_wakeReadFd, drain.data(), drain.size()) > 0) { }
        if (m_stopRequested.load(std::memory_order_acquire)) {
            return true;
        }
    }
    if ((static_cast<unsigned int>(listenRevents) & static_cast<unsigned int>(POLLIN)) == 0U) {
        return false;
    }
    const int clientFd = ::accept(m_listenFd, nullptr, nullptr);
    if (clientFd < 0) {
        return false;
    }
    bool queued = false;
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        if (!m_shuttingDown && (m_pendingFds.size() < m_config.maxQueuedConnections)) {
            m_pendingFds.push_back(clientFd);
            queued = true;
        }
    }
    if (queued) {
        m_queueCv.notify_one();
    } else {
        // RFC 6585 §4: reject immediately when connection queue is saturated.
        setSocketTimeouts(clientFd, m_config.readTimeoutMs);
        sendQueueFull429(clientFd);
        ::close(clientFd);
    }
    return false;
}

void TcpServer::serve()
{
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_shuttingDown = false;
    }
    m_workers.reserve(m_config.maxConnections);
    for (std::size_t i = 0; i < m_config.maxConnections; ++i) {
        m_workers.emplace_back([this]() noexcept { workerLoop(); });
    }

    std::array<pollfd, 2> fds {
        pollfd { .fd = m_listenFd, .events = POLLIN, .revents = 0 },
        pollfd { .fd = m_wakeReadFd, .events = POLLIN, .revents = 0 }
    };
    while (!m_stopRequested.load(std::memory_order_acquire)) {
        fds[0].revents  = 0;
        fds[1].revents  = 0;
        const int ready = ::poll(fds.data(), fds.size(), -1);
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (processPollEvents(fds[0].revents, fds[1].revents)) {
            break;
        }
    }
    stopWorkers();
}

void TcpServer::workerLoop() noexcept
{
    for (;;) {
        int clientFd = -1;
        {
            std::unique_lock<std::mutex> lock(m_queueMutex);
            m_queueCv.wait(lock, [this]() noexcept {
                return m_shuttingDown || !m_pendingFds.empty();
            });
            if (m_pendingFds.empty()) {
                if (m_shuttingDown) {
                    return;
                }
                continue;
            }
            clientFd = m_pendingFds.front();
            m_pendingFds.pop_front();
        }
        this->handleClient(clientFd);
    }
}

void TcpServer::handleClient(int clientFd) noexcept
{
    UniqueFd guard(clientFd);
    try {
        const int fd = guard.get();
        setSocketTimeouts(fd, this->m_config.readTimeoutMs);
        const std::size_t maxReqs = std::max<std::size_t>(1, m_config.maxKeepAliveRequests);
        std::string rxBuffer;
        for (std::size_t reqIdx = 0; reqIdx < maxReqs; ++reqIdx) {
            if ((reqIdx > 0) && rxBuffer.empty() && !waitReadableInterruptible(fd, m_config.keepAliveTimeoutMs, m_stopRequested)) {
                break;
            }
            const std::optional<http::RequestFraming> framing = readNextHttpRequest(
                fd, rxBuffer, m_config.maxHeaderBytes, m_config.maxBodyBytes, m_stopRequested);
            if (!framing) {
                break;
            }
            bool writeOk    = true;
            const auto sink = [fd, &writeOk](std::string_view chunk) noexcept {
                return writeClientChunk(fd, chunk, writeOk);
            };
            if (framing->status != http::FramingStatus::Complete) {
                (void)m_server.handleRawRequestWithSink(rxBuffer, sink, false);
                break;
            }
            const bool keepAlive          = (reqIdx + 1 < maxReqs) && !m_stopRequested.load(std::memory_order_acquire);
            const HandledResponse handled = m_server.handleRawRequestWithSink(
                std::string_view(rxBuffer.data(), framing->expectedTotalBytes), sink, keepAlive);
            rxBuffer.erase(0, framing->expectedTotalBytes);
            if (!writeOk || !handled.keepAlive) {
                break;
            }
        }
    } catch (...) {
        // Prevent uncaught exceptions from terminating worker threads.
    }
}

} // namespace herald::server
