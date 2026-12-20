#include "json/Serializer.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <system_error>
#include <utility>

namespace Json {

namespace {

    /// @brief Escapes and appends a UTF-8 string as a quoted RFC 8259 §7 JSON string.
    /// @details Escapes `"`, `\`, `\b`, `\f`, `\n`, `\r`, `\t`, and any other byte `< 0x20` as
    ///          `\u00XX` so serialized output is guaranteed single-line for SSE framing (`REQ-003`).
    /// @param[in] text Raw UTF-8 string bytes.
    /// @param[in,out] out Destination JSON buffer.
    /// @throws std::bad_alloc if buffer growth fails.
    void appendEscapedString(std::string_view text, std::string& out)
    {
        static constexpr std::string_view hexDigits { "0123456789abcdef" };
        out.push_back('"');
        for (const char ch : text) {
            const unsigned char byte = static_cast<unsigned char>(ch);
            switch (byte) {
            case '"':
                out.append("\\\"");
                break;
            case '\\':
                out.append("\\\\");
                break;
            case '\b':
                out.append("\\b");
                break;
            case '\f':
                out.append("\\f");
                break;
            case '\n':
                out.append("\\n");
                break;
            case '\r':
                out.append("\\r");
                break;
            case '\t':
                out.append("\\t");
                break;
            default:
                if (byte < 0x20U) {
                    out.append("\\u00");
                    out.push_back(hexDigits[(byte >> 4) & 0x0FU]);
                    out.push_back(hexDigits[byte & 0x0FU]);
                } else {
                    out.push_back(ch);
                }
                break;
            }
        }
        out.push_back('"');
    }

    /// @brief Recursively serializes `value` into compact single-line RFC 8259 JSON (`JSON-002`).
    /// @details Rejects non-finite floating-point numbers and nesting depths exceeding `maxDepth`.
    /// @param[in] value JSON value to write.
    /// @param[in] depth Current container nesting depth.
    /// @param[in] maxDepth Maximum permitted nesting depth.
    /// @param[in,out] out Destination JSON buffer.
    /// @return Empty expected on success, or `SerializeErrorCode` on failure.
    /// @throws std::bad_alloc if buffer growth fails.
    [[nodiscard]] std::expected<void, SerializeErrorCode> writeValue(
        const Value& value,
        std::size_t depth,
        std::size_t maxDepth,
        std::string& out)
    {
        switch (value.kind()) {
        case ValueKind::Null:
            out.append("null");
            return { };
        case ValueKind::Boolean:
            out.append(value.asBool() ? "true" : "false");
            return { };
        case ValueKind::Integer: {
            std::array<char, 32> buf { };
            const auto [ptr, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), value.asInt64());
            if (ec != std::errc { })
                return std::unexpected(SerializeErrorCode::NonFiniteNumber);
            out.append(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
            return { };
        }
        case ValueKind::Number: {
            const double num = value.asNumber();
            // RFC 8259 §6: NaN and Infinity are not valid JSON numbers.
            if (!std::isfinite(num))
                return std::unexpected(SerializeErrorCode::NonFiniteNumber);
            std::array<char, 64> buf { };
            const auto [ptr, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), num);
            if (ec != std::errc { })
                return std::unexpected(SerializeErrorCode::NonFiniteNumber);
            out.append(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
            return { };
        }
        case ValueKind::String:
            appendEscapedString(value.asString(), out);
            return { };
        case ValueKind::Array: {
            if (depth >= maxDepth)
                return std::unexpected(SerializeErrorCode::MaxDepthExceeded);
            out.push_back('[');
            const auto& arr = value.asArray();
            for (std::size_t i = 0; i < arr.size(); ++i) {
                if (i > 0)
                    out.push_back(',');
                auto res = writeValue(arr[i], depth + 1, maxDepth, out);
                if (!res)
                    return res;
            }
            out.push_back(']');
            return { };
        }
        case ValueKind::Object: {
            if (depth >= maxDepth)
                return std::unexpected(SerializeErrorCode::MaxDepthExceeded);
            out.push_back('{');
            const auto& obj = value.asObject();
            for (std::size_t i = 0; i < obj.size(); ++i) {
                if (i > 0)
                    out.push_back(',');
                appendEscapedString(obj[i].first, out);
                out.push_back(':');
                auto res = writeValue(obj[i].second, depth + 1, maxDepth, out);
                if (!res)
                    return res;
            }
            out.push_back('}');
            return { };
        }
        }
        std::unreachable();
    }

} // namespace

std::expected<std::string, SerializeErrorCode> serialize(const Value& value, std::size_t maxDepth)
{
    std::string out;
    auto res = writeValue(value, 0, maxDepth, out);
    if (!res)
        return std::unexpected(res.error());
    return out;
}

std::string_view describeSerializeError(SerializeErrorCode code) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (code) {
    case SerializeErrorCode::NonFiniteNumber:
        return "Non-finite floating-point value cannot be serialized as JSON";
    case SerializeErrorCode::MaxDepthExceeded:
        return "JSON nesting depth exceeded maximum limit";
    }
    std::unreachable();
}

} // namespace Json
