// REQ-003, REQ-004, REQ-007, REQ-010, REQ-011 / HTTP-003.
#include "http/ResponseWriter.hpp"

#include <utility>

namespace Http {

namespace {

    /// @brief Validates that an extra response header name is a non-empty RFC 9110 `tchar` token.
    /// @param[in] name Header field name.
    /// @return `true` if valid, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isValidHeaderName(std::string_view name) noexcept
    {
        if (name.empty())
            return false;
        for (const char raw : name) {
            const auto ch = static_cast<unsigned char>(raw);
            if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'))
                continue;
            switch (ch) {
            case '!':
            case '#':
            case '$':
            case '%':
            case '&':
            case '\'':
            case '*':
            case '+':
            case '-':
            case '.':
            case '^':
            case '_':
            case '`':
            case '|':
            case '~':
                continue;
            default:
                return false;
            }
        }
        return true;
    }

    /// @brief Validates and appends `extraHeaders` to an HTTP response header buffer.
    /// @param[in,out] out Serialized response buffer.
    /// @param[in] extraHeaders Headers to validate and emit.
    /// @return `true` on success, `false` if any header name/value is invalid.
    /// @throws std::bad_alloc if growing `out` fails.
    [[nodiscard]] bool appendValidatedHeaders(std::string& out, std::span<const Header> extraHeaders)
    {
        for (const auto& header : extraHeaders) {
            if (!isValidHeaderName(header.name) || header.value.find_first_of("\r\n") != std::string_view::npos)
                return false;
            out.append(header.name);
            out.append(": ");
            out.append(header.value);
            out.append("\r\n");
        }
        return true;
    }

} // namespace

std::expected<std::string, WriteErrorCode> ResponseWriter::writeResponse(
    StatusCode status,
    std::string_view contentType,
    std::string_view body,
    std::span<const Header> extraHeaders,
    bool keepAlive)
{
    // RFC 9112 §6 / NoErrorAfterSSECommitInv / HTTP-003: forbid writing a status response
    // once headers have been committed or the writer has been closed.
    if (m_state == WriterState::Committed)
        return std::unexpected(WriteErrorCode::AlreadyCommitted);
    if (m_state == WriterState::Closed)
        return std::unexpected(WriteErrorCode::AlreadyClosed);

    if (contentType.find_first_of("\r\n") != std::string_view::npos)
        return std::unexpected(WriteErrorCode::InvalidHeaderValue);

    std::string out;
    out.append("HTTP/1.1 ");
    out.append(std::to_string(static_cast<std::uint16_t>(status)));
    out.push_back(' ');
    out.append(reasonPhrase(status));
    out.append("\r\n");
    if (status != StatusCode::NoContent) {
        out.append("Content-Type: ");
        out.append(contentType);
        out.append("\r\nContent-Length: ");
        out.append(std::to_string(body.size()));
        out.append("\r\n");
    } else if (!contentType.empty()) {
        out.append("Content-Type: ");
        out.append(contentType);
        out.append("\r\n");
    }
    if (!appendValidatedHeaders(out, extraHeaders))
        return std::unexpected(WriteErrorCode::InvalidHeaderValue);
    out.append(keepAlive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n");
    if (status != StatusCode::NoContent)
        out.append(body);

    m_state = WriterState::Closed;
    m_headersCommitted = true;
    m_committedStatus = status;
    return out;
}

std::expected<std::string, WriteErrorCode> ResponseWriter::commitEventStreamHeaders(
    std::span<const Header> extraHeaders)
{
    // HttpResponseCommit.tla (CommitStreamHeaders) / StreamAlways200Inv:
    // commit HTTP 200 text/event-stream irreversibly before any SSE chunk is written.
    if (m_state == WriterState::Committed)
        return std::unexpected(WriteErrorCode::AlreadyCommitted);
    if (m_state == WriterState::Closed)
        return std::unexpected(WriteErrorCode::AlreadyClosed);

    std::string out(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n");
    if (!appendValidatedHeaders(out, extraHeaders))
        return std::unexpected(WriteErrorCode::InvalidHeaderValue);
    out.append("Connection: close\r\n\r\n");

    m_state = WriterState::Committed;
    m_headersCommitted = true;
    m_committedStatus = StatusCode::Ok;
    return out;
}

std::expected<std::string_view, WriteErrorCode> ResponseWriter::writeStreamChunk(std::string_view chunk) const noexcept
{
    if (m_state == WriterState::Open)
        return std::unexpected(WriteErrorCode::NotCommitted);
    if (m_state == WriterState::Closed)
        return std::unexpected(WriteErrorCode::AlreadyClosed);
    return chunk;
}

std::expected<void, WriteErrorCode> ResponseWriter::closeStream() noexcept
{
    if (m_state == WriterState::Open)
        return std::unexpected(WriteErrorCode::NotCommitted);
    if (m_state == WriterState::Closed)
        return std::unexpected(WriteErrorCode::AlreadyClosed);
    m_state = WriterState::Closed;
    return { };
}

std::string_view describeWriteError(WriteErrorCode code) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (code) {
    case WriteErrorCode::AlreadyCommitted:
        return "HTTP response headers have already been committed";
    case WriteErrorCode::NotCommitted:
        return "HTTP response headers have not yet been committed";
    case WriteErrorCode::AlreadyClosed:
        return "HTTP response writer is already closed";
    case WriteErrorCode::InvalidHeaderValue:
        return "HTTP header value must not contain CR or LF characters";
    }
    std::unreachable();
}

} // namespace Http
