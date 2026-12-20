// REQ-003, REQ-004, REQ-007, REQ-010, REQ-011 / HTTP-003.
#include "http/ResponseWriter.hpp"

#include <utility>

namespace Http {

std::expected<std::string, WriteErrorCode> ResponseWriter::writeResponse(
    StatusCode status,
    std::string_view contentType,
    std::string_view body)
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
    out.append("\r\nContent-Type: ");
    out.append(contentType);
    out.append("\r\nContent-Length: ");
    out.append(std::to_string(body.size()));
    out.append("\r\nConnection: close\r\n\r\n");
    out.append(body);

    m_state = WriterState::Closed;
    m_headersCommitted = true;
    m_committedStatus = status;
    return out;
}

std::expected<std::string, WriteErrorCode> ResponseWriter::commitEventStreamHeaders()
{
    // HttpResponseCommit.tla (CommitStreamHeaders) / StreamAlways200Inv:
    // commit HTTP 200 text/event-stream irreversibly before any SSE chunk is written.
    if (m_state == WriterState::Committed)
        return std::unexpected(WriteErrorCode::AlreadyCommitted);
    if (m_state == WriterState::Closed)
        return std::unexpected(WriteErrorCode::AlreadyClosed);

    m_state = WriterState::Committed;
    m_headersCommitted = true;
    m_committedStatus = StatusCode::Ok;

    return std::string(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n");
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
