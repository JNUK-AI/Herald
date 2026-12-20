// REQ-001, REQ-004, REQ-007, REQ-010, REQ-011 / HTTP-001, HTTP-002.
#include "http/Parser.hpp"

#include <charconv>
#include <limits>
#include <optional>
#include <system_error>
#include <utility>

namespace Http {

namespace {

    /// @brief Trims leading and trailing optional whitespace (`SP` / `HTAB`, `RFC 9110 §5.6.3`).
    /// @details Preserves internal whitespace inside header field values.
    /// @param[in] value Raw header field value slice.
    /// @return Trimmed view.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view trimOws(std::string_view value) noexcept
    {
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
            value.remove_prefix(1);
        while (!value.empty() && (value.back() == ' ' || value.back() == '\t'))
            value.remove_suffix(1);
        return value;
    }

    /// @brief Validates whether `ch` is an RFC 9110 §5.6.2 HTTP `tchar` token character.
    /// @details Used for request method tokens and header field names.
    /// @param[in] ch Input byte.
    /// @return `true` if `ch` is a valid `tchar`, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isTokenChar(unsigned char ch) noexcept
    {
        if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'))
            return true;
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
            return true;
        default:
            return false;
        }
    }

    /// @brief Checks whether a string is a non-empty RFC 9110 §5.6.2 `token`.
    /// @details Rejects empty strings and any byte failing `isTokenChar`.
    /// @param[in] value Candidate token view.
    /// @return `true` if valid token, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isValidToken(std::string_view value) noexcept
    {
        if (value.empty())
            return false;
        for (const char ch : value) {
            if (!isTokenChar(static_cast<unsigned char>(ch)))
                return false;
        }
        return true;
    }

    /// @brief Checks whether a Bearer token conforms to `RFC 6750 §2.1` `b64token` syntax.
    /// @details Allows `[A-Za-z0-9\-._~+/]+` followed by zero or more trailing `=` padding characters.
    /// @param[in] token Candidate Bearer token.
    /// @return `true` if valid `b64token`, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isValidB64Token(std::string_view token) noexcept
    {
        if (token.empty())
            return false;
        bool seenPadding = false;
        bool seenBodyChar = false;
        for (const char rawCh : token) {
            const unsigned char ch = static_cast<unsigned char>(rawCh);
            if (ch == '=') {
                if (!seenBodyChar)
                    return false;
                seenPadding = true;
                continue;
            }
            if (seenPadding)
                return false;
            const bool isAlphaNum = (ch >= '0' && ch <= '9')
                || (ch >= 'a' && ch <= 'z')
                || (ch >= 'A' && ch <= 'Z');
            const bool isPunct = ch == '-' || ch == '.' || ch == '_' || ch == '~' || ch == '+' || ch == '/';
            if (!isAlphaNum && !isPunct)
                return false;
            seenBodyChar = true;
        }
        return seenBodyChar;
    }

    /// @brief Parses a non-negative decimal `Content-Length` value (`RFC 9112 §6.3`).
    /// @details Rejects leading signs, whitespace, non-digits, and `std::size_t` overflow.
    /// @param[in] value Trimmed `Content-Length` header value.
    /// @return Parsed byte count, or `std::nullopt` if invalid.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::size_t> parseContentLength(std::string_view value) noexcept
    {
        if (value.empty())
            return std::nullopt;
        for (const char ch : value) {
            if (ch < '0' || ch > '9')
                return std::nullopt;
        }
        std::size_t length = 0;
        const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), length);
        if (ec != std::errc { } || ptr != value.data() + value.size())
            return std::nullopt;
        return length;
    }

    /// @brief Maximum permitted length of a single chunk-size line (`RFC 9112 §7.1.1`).
    constexpr std::size_t maxChunkSizeLineBytes { 64 };

    /// @brief Maximum permitted aggregate length of optional chunked trailers (`RFC 9112 §7.1.2`).
    constexpr std::size_t maxTrailerBytes { 4096 };

    /// @brief Result of scanning/decoding a `Transfer-Encoding: chunked` body (`RFC 9112 §7.1`).
    struct ChunkScanResult {
        FramingStatus status { FramingStatus::NeedMoreBody }; ///< Scan status (`NeedMoreBody`, `Complete`, or `Invalid`).
        std::size_t consumedBytes { 0 }; ///< Total wire bytes consumed when `Complete`.
        std::optional<ParseErrorCode> error { std::nullopt }; ///< Populated iff `status == Invalid`.
    };

    /// @brief Parses a hex chunk-size token (ignoring optional `;chunk-ext`).
    /// @param[in] line Chunk-size line excluding trailing CRLF.
    /// @return Parsed chunk byte count, or `std::nullopt` if malformed or overflowing `std::size_t`.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::size_t> parseChunkSizeLine(std::string_view line) noexcept
    {
        if (line.empty() || line.size() > maxChunkSizeLineBytes || line.find_first_of("\r\n") != std::string_view::npos)
            return std::nullopt;
        const std::size_t semi = line.find(';');
        std::string_view hexPart = (semi == std::string_view::npos) ? line : trimOws(line.substr(0, semi));
        if (hexPart.empty())
            return std::nullopt;
        std::size_t value = 0;
        for (const char raw : hexPart) {
            const auto ch = static_cast<unsigned char>(raw);
            std::size_t digit = 0;
            if (ch >= '0' && ch <= '9')
                digit = static_cast<std::size_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f')
                digit = static_cast<std::size_t>(10 + (ch - 'a'));
            else if (ch >= 'A' && ch <= 'F')
                digit = static_cast<std::size_t>(10 + (ch - 'A'));
            else
                return std::nullopt;
            if (value > (std::numeric_limits<std::size_t>::max() - digit) / 16)
                return std::nullopt;
            value = value * 16 + digit;
        }
        return value;
    }

    /// @brief Scans and optionally decodes a `Transfer-Encoding: chunked` body (`RFC 9112 §7.1`, `HTTP-005`).
    /// @details Shared by both `inspectRequestFraming()` (`decodedOut == nullptr`) and `parseRequest()`
    ///          so framing status and error codes are guaranteed identical (`fuzz_http`).
    /// @param[in] bodyView Raw wire bytes starting immediately after `\r\n\r\n`.
    /// @param[in] maxBody Maximum permitted cumulative decoded body bytes.
    /// @param[out] decodedOut Optional output string receiving decoded payload bytes.
    /// @return `ChunkScanResult` indicating completeness, consumed bytes, or error.
    /// @throws std::bad_alloc if appending to `decodedOut` fails.
    [[nodiscard]] ChunkScanResult scanChunkedBody(
        std::string_view bodyView,
        std::size_t maxBody,
        std::string* decodedOut) noexcept(false)
    {
        std::size_t pos = 0;
        std::size_t decodedBytes = 0;

        for (;;) {
            const std::size_t lineEnd = bodyView.find("\r\n", pos);
            if (lineEnd == std::string_view::npos) {
                if (bodyView.size() - pos > maxChunkSizeLineBytes) {
                    return ChunkScanResult {
                        .status = FramingStatus::Invalid,
                        .consumedBytes = 0,
                        .error = ParseErrorCode::MalformedChunkedBody
                    };
                }
                return ChunkScanResult {
                    .status = FramingStatus::NeedMoreBody,
                    .consumedBytes = 0,
                    .error = std::nullopt
                };
            }

            const auto chunkSize = parseChunkSizeLine(bodyView.substr(pos, lineEnd - pos));
            if (!chunkSize) {
                return ChunkScanResult {
                    .status = FramingStatus::Invalid,
                    .consumedBytes = 0,
                    .error = ParseErrorCode::MalformedChunkedBody
                };
            }

            pos = lineEnd + 2;
            if (*chunkSize == 0)
                break;

            if (*chunkSize > maxBody || decodedBytes > maxBody - *chunkSize) {
                return ChunkScanResult {
                    .status = FramingStatus::Invalid,
                    .consumedBytes = 0,
                    .error = ParseErrorCode::BodyTooLarge
                };
            }

            if (bodyView.size() - pos < *chunkSize + 2) {
                return ChunkScanResult {
                    .status = FramingStatus::NeedMoreBody,
                    .consumedBytes = 0,
                    .error = std::nullopt
                };
            }

            if (bodyView[pos + *chunkSize] != '\r' || bodyView[pos + *chunkSize + 1] != '\n') {
                return ChunkScanResult {
                    .status = FramingStatus::Invalid,
                    .consumedBytes = 0,
                    .error = ParseErrorCode::MalformedChunkedBody
                };
            }

            if (decodedOut)
                decodedOut->append(bodyView.data() + pos, *chunkSize);
            decodedBytes += *chunkSize;
            pos += *chunkSize + 2;
        }

        // Optional RFC 9112 §7.1.2 trailer header section terminated by an empty CRLF line.
        const std::size_t trailerStart = pos;
        for (;;) {
            const std::size_t lineEnd = bodyView.find("\r\n", pos);
            if (lineEnd == std::string_view::npos) {
                if (bodyView.size() - trailerStart > maxTrailerBytes) {
                    return ChunkScanResult {
                        .status = FramingStatus::Invalid,
                        .consumedBytes = 0,
                        .error = ParseErrorCode::MalformedChunkedBody
                    };
                }
                return ChunkScanResult {
                    .status = FramingStatus::NeedMoreBody,
                    .consumedBytes = 0,
                    .error = std::nullopt
                };
            }
            if (lineEnd - trailerStart > maxTrailerBytes) {
                return ChunkScanResult {
                    .status = FramingStatus::Invalid,
                    .consumedBytes = 0,
                    .error = ParseErrorCode::MalformedChunkedBody
                };
            }
            const std::string_view trailerLine = bodyView.substr(pos, lineEnd - pos);
            pos = lineEnd + 2;
            if (trailerLine.empty())
                break;
            if (trailerLine.find_first_of("\r\n") != std::string_view::npos) {
                return ChunkScanResult {
                    .status = FramingStatus::Invalid,
                    .consumedBytes = 0,
                    .error = ParseErrorCode::MalformedChunkedBody
                };
            }
            const std::size_t colon = trailerLine.find(':');
            if (colon == std::string_view::npos || colon == 0 || !isValidToken(trailerLine.substr(0, colon))) {
                return ChunkScanResult {
                    .status = FramingStatus::Invalid,
                    .consumedBytes = 0,
                    .error = ParseErrorCode::MalformedChunkedBody
                };
            }
        }

        return ChunkScanResult {
            .status = FramingStatus::Complete,
            .consumedBytes = pos,
            .error = std::nullopt
        };
    }

} // namespace

RequestFraming inspectRequestFraming(
    std::string_view raw,
    std::size_t maxHeaders,
    std::size_t maxBody) noexcept
{
    const std::size_t headerEnd = raw.find("\r\n\r\n");
    if (headerEnd == std::string_view::npos) {
        if (raw.size() > maxHeaders) {
            return RequestFraming {
                .status = FramingStatus::Invalid,
                .expectedTotalBytes = 0,
                .error = ParseErrorCode::HeaderSectionTooLarge
            };
        }
        return RequestFraming { };
    }

    if (headerEnd > maxHeaders) {
        return RequestFraming {
            .status = FramingStatus::Invalid,
            .expectedTotalBytes = 0,
            .error = ParseErrorCode::HeaderSectionTooLarge
        };
    }

    const std::string_view head = raw.substr(0, headerEnd);
    const std::size_t firstLineEnd = head.find("\r\n");
    const std::string_view requestLine = (firstLineEnd == std::string_view::npos) ? head : head.substr(0, firstLineEnd);

    // Request line: METHOD SP request-target SP HTTP-version (RFC 9112 §3).
    const std::size_t sp1 = requestLine.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) {
        return RequestFraming {
            .status = FramingStatus::Invalid,
            .expectedTotalBytes = 0,
            .error = ParseErrorCode::MalformedRequestLine
        };
    }
    const std::size_t sp2 = requestLine.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || sp2 == sp1 + 1
        || requestLine.find(' ', sp2 + 1) != std::string_view::npos) {
        return RequestFraming {
            .status = FramingStatus::Invalid,
            .expectedTotalBytes = 0,
            .error = ParseErrorCode::MalformedRequestLine
        };
    }

    const std::string_view methodToken = requestLine.substr(0, sp1);
    const std::string_view targetToken = requestLine.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view versionToken = requestLine.substr(sp2 + 1);
    if (!isValidToken(methodToken) || targetToken.empty()) {
        return RequestFraming {
            .status = FramingStatus::Invalid,
            .expectedTotalBytes = 0,
            .error = ParseErrorCode::MalformedRequestLine
        };
    }
    if (versionToken != "HTTP/1.1") {
        return RequestFraming {
            .status = FramingStatus::Invalid,
            .expectedTotalBytes = 0,
            .error = ParseErrorCode::UnsupportedHttpVersion
        };
    }

    std::optional<std::size_t> contentLength;
    bool isChunked = false;
    if (firstLineEnd != std::string_view::npos) {
        std::size_t pos = firstLineEnd + 2;
        while (pos < head.size()) {
            const std::size_t lineEnd = head.find("\r\n", pos);
            const std::string_view line = (lineEnd == std::string_view::npos)
                ? head.substr(pos)
                : head.substr(pos, lineEnd - pos);

            if (line.find_first_of("\r\n") != std::string_view::npos) {
                return RequestFraming {
                    .status = FramingStatus::Invalid,
                    .expectedTotalBytes = 0,
                    .error = ParseErrorCode::MalformedHeader
                };
            }

            const std::size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0) {
                return RequestFraming {
                    .status = FramingStatus::Invalid,
                    .expectedTotalBytes = 0,
                    .error = ParseErrorCode::MalformedHeader
                };
            }

            const std::string_view name = line.substr(0, colon);
            if (!isValidToken(name)) {
                return RequestFraming {
                    .status = FramingStatus::Invalid,
                    .expectedTotalBytes = 0,
                    .error = ParseErrorCode::MalformedHeader
                };
            }

            const std::string_view value = trimOws(line.substr(colon + 1));
            if (equalsIgnoreCaseAscii(name, "Transfer-Encoding")) {
                // RFC 9112 §6.3: reject duplicate TE, non-chunked codings, or TE combined with Content-Length.
                if (isChunked || contentLength.has_value() || !equalsIgnoreCaseAscii(value, "chunked")) {
                    return RequestFraming {
                        .status = FramingStatus::Invalid,
                        .expectedTotalBytes = 0,
                        .error = ParseErrorCode::UnsupportedTransferEncoding
                    };
                }
                isChunked = true;
            }

            if (equalsIgnoreCaseAscii(name, "Content-Length")) {
                if (isChunked) {
                    return RequestFraming {
                        .status = FramingStatus::Invalid,
                        .expectedTotalBytes = 0,
                        .error = ParseErrorCode::UnsupportedTransferEncoding
                    };
                }
                const auto parsedLen = parseContentLength(value);
                if (!parsedLen) {
                    return RequestFraming {
                        .status = FramingStatus::Invalid,
                        .expectedTotalBytes = 0,
                        .error = ParseErrorCode::InvalidContentLength
                    };
                }
                if (contentLength && *contentLength != *parsedLen) {
                    return RequestFraming {
                        .status = FramingStatus::Invalid,
                        .expectedTotalBytes = 0,
                        .error = ParseErrorCode::ConflictingContentLength
                    };
                }
                contentLength = *parsedLen;
            }

            if (lineEnd == std::string_view::npos)
                break;
            pos = lineEnd + 2;
        }
    }

    const std::size_t bodyStart = headerEnd + 4;
    if (isChunked) {
        const ChunkScanResult scan = scanChunkedBody(raw.substr(bodyStart), maxBody, nullptr);
        if (scan.status == FramingStatus::Invalid) {
            return RequestFraming {
                .status = FramingStatus::Invalid,
                .expectedTotalBytes = 0,
                .error = scan.error
            };
        }
        if (scan.status == FramingStatus::NeedMoreBody) {
            return RequestFraming {
                .status = FramingStatus::NeedMoreBody,
                .expectedTotalBytes = 0,
                .error = std::nullopt
            };
        }
        return RequestFraming {
            .status = FramingStatus::Complete,
            .expectedTotalBytes = bodyStart + scan.consumedBytes,
            .error = std::nullopt
        };
    }

    const std::size_t bodyLen = contentLength.value_or(0);
    if (bodyLen > maxBody) {
        return RequestFraming {
            .status = FramingStatus::Invalid,
            .expectedTotalBytes = 0,
            .error = ParseErrorCode::BodyTooLarge
        };
    }

    if (bodyLen > std::numeric_limits<std::size_t>::max() - bodyStart) {
        return RequestFraming {
            .status = FramingStatus::Invalid,
            .expectedTotalBytes = 0,
            .error = ParseErrorCode::BodyTooLarge
        };
    }

    const std::size_t totalBytes = bodyStart + bodyLen;
    if (raw.size() < totalBytes) {
        return RequestFraming {
            .status = FramingStatus::NeedMoreBody,
            .expectedTotalBytes = totalBytes,
            .error = std::nullopt
        };
    }

    return RequestFraming {
        .status = FramingStatus::Complete,
        .expectedTotalBytes = totalBytes,
        .error = std::nullopt
    };
}

std::expected<Request, ParseErrorCode> parseRequest(
    std::string_view raw,
    std::size_t maxHeaders,
    std::size_t maxBody)
{
    const std::size_t headerEnd = raw.find("\r\n\r\n");
    if (headerEnd == std::string_view::npos) {
        if (raw.size() > maxHeaders)
            return std::unexpected(ParseErrorCode::HeaderSectionTooLarge);
        return std::unexpected(ParseErrorCode::Incomplete);
    }

    if (headerEnd > maxHeaders)
        return std::unexpected(ParseErrorCode::HeaderSectionTooLarge);

    const std::string_view head = raw.substr(0, headerEnd);
    const std::size_t firstLineEnd = head.find("\r\n");
    const std::string_view requestLine = (firstLineEnd == std::string_view::npos) ? head : head.substr(0, firstLineEnd);

    // Request line: METHOD SP request-target SP HTTP-version (RFC 9112 §3).
    const std::size_t sp1 = requestLine.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0)
        return std::unexpected(ParseErrorCode::MalformedRequestLine);
    const std::size_t sp2 = requestLine.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || sp2 == sp1 + 1)
        return std::unexpected(ParseErrorCode::MalformedRequestLine);
    if (requestLine.find(' ', sp2 + 1) != std::string_view::npos)
        return std::unexpected(ParseErrorCode::MalformedRequestLine);

    const std::string_view methodToken = requestLine.substr(0, sp1);
    const std::string_view targetToken = requestLine.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view versionToken = requestLine.substr(sp2 + 1);

    if (!isValidToken(methodToken) || targetToken.empty())
        return std::unexpected(ParseErrorCode::MalformedRequestLine);
    if (versionToken != "HTTP/1.1")
        return std::unexpected(ParseErrorCode::UnsupportedHttpVersion);

    Request req;
    req.method = parseMethod(methodToken);
    req.target = std::string(targetToken);
    req.version = std::string(versionToken);

    std::optional<std::size_t> contentLength;
    bool isChunked = false;
    if (firstLineEnd != std::string_view::npos) {
        std::size_t pos = firstLineEnd + 2;
        while (pos < head.size()) {
            const std::size_t lineEnd = head.find("\r\n", pos);
            const std::string_view line = (lineEnd == std::string_view::npos)
                ? head.substr(pos)
                : head.substr(pos, lineEnd - pos);

            // Reject bare CR or LF inside a header line (RFC 9112 §2.2).
            if (line.find_first_of("\r\n") != std::string_view::npos)
                return std::unexpected(ParseErrorCode::MalformedHeader);

            const std::size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0)
                return std::unexpected(ParseErrorCode::MalformedHeader);

            const std::string_view name = line.substr(0, colon);
            if (!isValidToken(name))
                return std::unexpected(ParseErrorCode::MalformedHeader);

            const std::string_view value = trimOws(line.substr(colon + 1));

            if (equalsIgnoreCaseAscii(name, "Transfer-Encoding")) {
                if (isChunked || contentLength.has_value() || !equalsIgnoreCaseAscii(value, "chunked"))
                    return std::unexpected(ParseErrorCode::UnsupportedTransferEncoding);
                isChunked = true;
            }

            if (equalsIgnoreCaseAscii(name, "Content-Length")) {
                if (isChunked)
                    return std::unexpected(ParseErrorCode::UnsupportedTransferEncoding);
                const auto parsedLen = parseContentLength(value);
                if (!parsedLen)
                    return std::unexpected(ParseErrorCode::InvalidContentLength);
                if (contentLength && *contentLength != *parsedLen)
                    return std::unexpected(ParseErrorCode::ConflictingContentLength);
                contentLength = *parsedLen;
            }

            req.headers.push_back(Header {
                .name = std::string(name),
                .value = std::string(value) });

            if (lineEnd == std::string_view::npos)
                break;
            pos = lineEnd + 2;
        }
    }

    const std::size_t bodyStart = headerEnd + 4;
    if (isChunked) {
        std::string decoded;
        const ChunkScanResult scan = scanChunkedBody(raw.substr(bodyStart), maxBody, &decoded);
        if (scan.status == FramingStatus::Invalid)
            return std::unexpected(scan.error.value_or(ParseErrorCode::MalformedChunkedBody));
        if (scan.status == FramingStatus::NeedMoreBody)
            return std::unexpected(ParseErrorCode::Incomplete);
        req.body = std::move(decoded);
        return req;
    }

    const std::size_t bodyLen = contentLength.value_or(0);
    if (bodyLen > maxBody)
        return std::unexpected(ParseErrorCode::BodyTooLarge);

    if (raw.size() - bodyStart < bodyLen)
        return std::unexpected(ParseErrorCode::Incomplete);

    req.body = std::string(raw.substr(bodyStart, bodyLen));
    return req;
}

std::expected<std::string_view, BearerErrorCode> extractBearerToken(const Request& request) noexcept
{
    const auto authHeader = request.findHeader("Authorization");
    if (!authHeader)
        return std::unexpected(BearerErrorCode::MissingHeader);

    const std::size_t space = authHeader->find(' ');
    if (space == std::string_view::npos)
        return std::unexpected(BearerErrorCode::InvalidScheme);

    const std::string_view scheme = authHeader->substr(0, space);
    if (!equalsIgnoreCaseAscii(scheme, "Bearer"))
        return std::unexpected(BearerErrorCode::InvalidScheme);

    const std::string_view token = trimOws(authHeader->substr(space + 1));
    if (token.empty())
        return std::unexpected(BearerErrorCode::EmptyToken);
    if (!isValidB64Token(token))
        return std::unexpected(BearerErrorCode::InvalidTokenCharacter);

    return token;
}

std::string_view describeParseError(ParseErrorCode code) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (code) {
    case ParseErrorCode::Incomplete:
        return "Incomplete HTTP/1.1 request";
    case ParseErrorCode::MalformedRequestLine:
        return "Malformed HTTP/1.1 request line";
    case ParseErrorCode::UnsupportedHttpVersion:
        return "Unsupported HTTP version (expected HTTP/1.1)";
    case ParseErrorCode::MalformedHeader:
        return "Malformed HTTP header field";
    case ParseErrorCode::HeaderSectionTooLarge:
        return "HTTP header section exceeded maximum size";
    case ParseErrorCode::InvalidContentLength:
        return "Invalid Content-Length header value";
    case ParseErrorCode::ConflictingContentLength:
        return "Conflicting duplicate Content-Length headers";
    case ParseErrorCode::BodyTooLarge:
        return "HTTP request body exceeded maximum size";
    case ParseErrorCode::UnsupportedTransferEncoding:
        return "Unsupported Transfer-Encoding or combined Transfer-Encoding/Content-Length";
    case ParseErrorCode::MalformedChunkedBody:
        return "Malformed Transfer-Encoding: chunked request body";
    }
    std::unreachable();
}

std::string_view describeBearerError(BearerErrorCode code) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (code) {
    case BearerErrorCode::MissingHeader:
        return "Missing Authorization header";
    case BearerErrorCode::InvalidScheme:
        return "Authorization scheme must be Bearer";
    case BearerErrorCode::EmptyToken:
        return "Bearer token must not be empty";
    case BearerErrorCode::InvalidTokenCharacter:
        return "Bearer token contains invalid RFC 6750 characters";
    }
    std::unreachable();
}

} // namespace Http
