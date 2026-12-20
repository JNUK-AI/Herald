// REQ-001, REQ-004, REQ-007, REQ-010, REQ-011 / HTTP-001, HTTP-003.
#include "http/Types.hpp"

#include <utility>

namespace Http {

namespace {

    /// @brief Lowercases a single ASCII byte without consulting the global C locale.
    /// @details Used for HTTP header field name and Bearer scheme comparisons (`RFC 9110 §5.1`).
    /// @param[in] ch Input byte.
    /// @return Lowercase ASCII byte if `ch` is in `A..Z`, otherwise `ch`.
    /// @throws None (noexcept).
    [[nodiscard]] unsigned char toLowerAscii(unsigned char ch) noexcept
    {
        if (ch >= 'A' && ch <= 'Z')
            return static_cast<unsigned char>(ch + ('a' - 'A'));
        return ch;
    }

} // namespace

bool equalsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept
{
    if (lhs.size() != rhs.size())
        return false;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (toLowerAscii(static_cast<unsigned char>(lhs[i])) != toLowerAscii(static_cast<unsigned char>(rhs[i])))
            return false;
    }
    return true;
}

std::optional<std::string_view> Request::findHeader(std::string_view name) const noexcept
{
    for (const auto& header : headers) {
        if (equalsIgnoreCaseAscii(header.name, name))
            return header.value;
    }
    return std::nullopt;
}

Method parseMethod(std::string_view token) noexcept
{
    if (token == "GET")
        return Method::Get;
    if (token == "POST")
        return Method::Post;
    if (token == "PUT")
        return Method::Put;
    if (token == "DELETE")
        return Method::Delete;
    if (token == "OPTIONS")
        return Method::Options;
    return Method::Other;
}

std::string_view methodName(Method method) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (method) {
    case Method::Get:
        return "GET";
    case Method::Post:
        return "POST";
    case Method::Put:
        return "PUT";
    case Method::Delete:
        return "DELETE";
    case Method::Options:
        return "OPTIONS";
    case Method::Other:
        return "OTHER";
    }
    std::unreachable();
}

std::string_view reasonPhrase(StatusCode status) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (status) {
    case StatusCode::Ok:
        return "OK";
    case StatusCode::NoContent:
        return "No Content";
    case StatusCode::BadRequest:
        return "Bad Request";
    case StatusCode::Unauthorized:
        return "Unauthorized";
    case StatusCode::NotFound:
        return "Not Found";
    case StatusCode::MethodNotAllowed:
        return "Method Not Allowed";
    case StatusCode::TooManyRequests:
        return "Too Many Requests";
    case StatusCode::InternalServerError:
        return "Internal Server Error";
    }
    std::unreachable();
}

bool wantsKeepAlive(const Request& request) noexcept
{
    if (request.version != "HTTP/1.1")
        return false;
    for (const auto& header : request.headers) {
        if (!equalsIgnoreCaseAscii(header.name, "Connection"))
            continue;
        std::string_view rem = header.value;
        while (!rem.empty()) {
            const std::size_t comma = rem.find(',');
            std::string_view tok = (comma == std::string_view::npos) ? rem : rem.substr(0, comma);
            while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t'))
                tok.remove_prefix(1);
            while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t'))
                tok.remove_suffix(1);
            if (equalsIgnoreCaseAscii(tok, "close"))
                return false;
            if (comma == std::string_view::npos)
                break;
            rem.remove_prefix(comma + 1);
        }
    }
    return true;
}

} // namespace Http
