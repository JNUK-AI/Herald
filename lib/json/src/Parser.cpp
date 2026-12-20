// REQ-001, REQ-004, REQ-007, REQ-010, REQ-011 / JSON-001.
#include "json/Parser.hpp"

#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

namespace Json {

namespace {

    /// @brief Encodes a Unicode scalar value as UTF-8 bytes and appends it to `out` (`RFC 8259 §7`).
    /// @details Handles 1-byte ASCII through 4-byte supplementary plane code points (U+10000..U+10FFFF).
    /// @param[in] codePoint Unicode scalar value in `[0, 0x10FFFF]`.
    /// @param[in,out] out Destination UTF-8 string buffer.
    /// @throws std::bad_alloc if appending exceeds capacity.
    void appendUtf8(std::uint32_t codePoint, std::string& out)
    {
        if (codePoint <= 0x7FU) {
            out.push_back(static_cast<char>(codePoint));
        } else if (codePoint <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (codePoint >> 6)));
            out.push_back(static_cast<char>(0x80U | (codePoint & 0x3FU)));
        } else if (codePoint <= 0xFFFFU) {
            out.push_back(static_cast<char>(0xE0U | (codePoint >> 12)));
            out.push_back(static_cast<char>(0x80U | ((codePoint >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (codePoint & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (codePoint >> 18)));
            out.push_back(static_cast<char>(0x80U | ((codePoint >> 12) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((codePoint >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (codePoint & 0x3FU)));
        }
    }

    /// @brief Recursive-descent RFC 8259 JSON parser state (`JSON-001`, `DepthBoundedInv`).
    /// @details Tracks input slice, current byte offset, and nesting depth bound without exceptions.
    class Parser {
    public:
        /// @brief Constructs a parser over `input` bounded by `maxDepth`.
        /// @details Does not copy `input`; caller must keep the backing buffer alive during parsing.
        /// @param[in] input UTF-8 JSON source view.
        /// @param[in] maxDepth Maximum permitted array/object nesting depth.
        /// @throws None (noexcept).
        Parser(std::string_view input, std::size_t maxDepth) noexcept
            : m_input(input)
            , m_maxDepth(maxDepth)
        {
        }

        /// @brief Parses a complete JSON document and rejects trailing non-whitespace tokens.
        /// @details Enforces `JSON-001` (`~trailing_tokens`) per `RFC 8259 §2`.
        /// @return Parsed `Value` or `ParseError`.
        /// @throws std::bad_alloc if constructing strings or containers fails.
        [[nodiscard]] std::expected<Value, ParseError> parseDocument()
        {
            skipWhitespace();
            if (m_pos >= m_input.size())
                return fail(ParseErrorCode::UnexpectedEndOfInput);

            auto value = parseValue(0);
            if (!value)
                return std::unexpected(value.error());

            skipWhitespace();
            if (m_pos != m_input.size())
                return fail(ParseErrorCode::TrailingContent);

            return value;
        }

    private:
        /// @brief Constructs an unexpected `ParseError` at the current offset.
        /// @details Uses `m_pos` unless an explicit offset is supplied.
        /// @param[in] code Error category.
        /// @param[in] offset Optional byte offset override.
        /// @return Unexpected `ParseError`.
        /// @throws None (noexcept).
        [[nodiscard]] std::unexpected<ParseError> fail(ParseErrorCode code) const noexcept
        {
            return std::unexpected(ParseError { .code = code, .offset = m_pos });
        }

        /// @brief Consumes RFC 8259 §2 insignificant whitespace (`0x20`, `0x09`, `0x0A`, `0x0D`).
        /// @details Intentionally excludes non-RFC whitespace such as vertical tab or NBSP.
        /// @throws None (noexcept).
        void skipWhitespace() noexcept
        {
            while (m_pos < m_input.size()) {
                const char ch = m_input[m_pos];
                if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r')
                    ++m_pos;
                else
                    break;
            }
        }

        /// @brief Parses a single JSON value at recursion `depth`.
        /// @details Dispatches strictly on the first RFC 8259 grammar character.
        /// @param[in] depth Current container nesting depth.
        /// @return Parsed `Value` or `ParseError`.
        /// @throws std::bad_alloc if allocation fails.
        [[nodiscard]] std::expected<Value, ParseError> parseValue(std::size_t depth)
        {
            skipWhitespace();
            if (m_pos >= m_input.size())
                return fail(ParseErrorCode::UnexpectedEndOfInput);

            const char ch = m_input[m_pos];
            switch (ch) {
            case 'n':
                return parseLiteral("null", Value(nullptr));
            case 't':
                return parseLiteral("true", Value(true));
            case 'f':
                return parseLiteral("false", Value(false));
            case '"': {
                auto str = parseString();
                if (!str)
                    return std::unexpected(str.error());
                return Value(std::move(*str));
            }
            case '[':
                return parseArray(depth);
            case '{':
                return parseObject(depth);
            default:
                if (ch == '-' || (ch >= '0' && ch <= '9'))
                    return parseNumber();
                return fail(ParseErrorCode::UnexpectedCharacter);
            }
        }

        /// @brief Matches an exact JSON literal (`null`, `true`, or `false`).
        /// @details Rejects truncated or mismatched characters (`RFC 8259 §3`).
        /// @param[in] expected Expected literal token.
        /// @param[in] value Resulting JSON value on match.
        /// @return `value` on match, or `ParseErrorCode::InvalidLiteral`.
        /// @throws None (noexcept).
        [[nodiscard]] std::expected<Value, ParseError> parseLiteral(std::string_view expected, Value value) noexcept
        {
            if (m_input.substr(m_pos, expected.size()) != expected)
                return fail(ParseErrorCode::InvalidLiteral);
            m_pos += expected.size();
            return value;
        }

        /// @brief Parses a 4-digit hexadecimal escape sequence (`\uXXXX`).
        /// @details Assumes the caller has already consumed `\u`.
        /// @return 16-bit code unit on success, or `ParseErrorCode::InvalidStringEscape`.
        /// @throws None (noexcept).
        [[nodiscard]] std::expected<std::uint16_t, ParseError> parseHex4() noexcept
        {
            if (m_pos + 4 > m_input.size())
                return fail(ParseErrorCode::InvalidStringEscape);

            std::uint16_t value = 0;
            for (int i = 0; i < 4; ++i) {
                const char ch = m_input[m_pos + static_cast<std::size_t>(i)];
                std::uint16_t digit = 0;
                if (ch >= '0' && ch <= '9')
                    digit = static_cast<std::uint16_t>(ch - '0');
                else if (ch >= 'a' && ch <= 'f')
                    digit = static_cast<std::uint16_t>(10 + ch - 'a');
                else if (ch >= 'A' && ch <= 'F')
                    digit = static_cast<std::uint16_t>(10 + ch - 'A');
                else
                    return fail(ParseErrorCode::InvalidStringEscape);
                value = static_cast<std::uint16_t>((value << 4) | digit);
            }
            m_pos += 4;
            return value;
        }

        /// @brief Parses an RFC 8259 §7 JSON string including escapes and UTF-16 surrogates.
        /// @details Rejects unescaped control bytes `< 0x20` and unpaired surrogates.
        /// @return Decoded UTF-8 string, or `ParseError`.
        /// @throws std::bad_alloc if string growth fails.
        [[nodiscard]] std::expected<std::string, ParseError> parseString()
        {
            ++m_pos; // Skip opening quote.
            std::string result;

            while (m_pos < m_input.size()) {
                const unsigned char ch = static_cast<unsigned char>(m_input[m_pos]);
                if (ch == '"') {
                    ++m_pos;
                    return result;
                }
                // RFC 8259 §7: control characters U+0000..U+001F must be escaped.
                if (ch < 0x20U)
                    return fail(ParseErrorCode::UnescapedControlCharacter);

                if (ch != '\\') {
                    result.push_back(static_cast<char>(ch));
                    ++m_pos;
                    continue;
                }

                ++m_pos; // Skip backslash.
                if (m_pos >= m_input.size())
                    return fail(ParseErrorCode::UnexpectedEndOfInput);

                const char esc = m_input[m_pos++];
                switch (esc) {
                case '"':
                    result.push_back('"');
                    break;
                case '\\':
                    result.push_back('\\');
                    break;
                case '/':
                    result.push_back('/');
                    break;
                case 'b':
                    result.push_back('\b');
                    break;
                case 'f':
                    result.push_back('\f');
                    break;
                case 'n':
                    result.push_back('\n');
                    break;
                case 'r':
                    result.push_back('\r');
                    break;
                case 't':
                    result.push_back('\t');
                    break;
                case 'u': {
                    auto first = parseHex4();
                    if (!first)
                        return std::unexpected(first.error());

                    if (*first >= 0xD800U && *first <= 0xDBFFU) {
                        // High surrogate must be immediately followed by a low surrogate (\uDC00..\uDFFF).
                        if (m_pos + 2 > m_input.size() || m_input[m_pos] != '\\' || m_input[m_pos + 1] != 'u')
                            return fail(ParseErrorCode::InvalidUtf16Surrogate);
                        m_pos += 2;
                        auto second = parseHex4();
                        if (!second)
                            return std::unexpected(second.error());
                        if (*second < 0xDC00U || *second > 0xDFFFU)
                            return fail(ParseErrorCode::InvalidUtf16Surrogate);
                        const std::uint32_t codePoint = 0x10000U
                            + ((static_cast<std::uint32_t>(*first - 0xD800U) << 10)
                                | static_cast<std::uint32_t>(*second - 0xDC00U));
                        appendUtf8(codePoint, result);
                    } else if (*first >= 0xDC00U && *first <= 0xDFFFU) {
                        return fail(ParseErrorCode::InvalidUtf16Surrogate);
                    } else {
                        appendUtf8(*first, result);
                    }
                    break;
                }
                default:
                    return fail(ParseErrorCode::InvalidStringEscape);
                }
            }
            return fail(ParseErrorCode::UnexpectedEndOfInput);
        }

        /// @brief Parses a strict RFC 8259 §6 number token into `Integer` or `Number`.
        /// @details Rejects leading zeros, leading `+`, trailing dots, and empty exponents.
        /// @return Numeric `Value` or `ParseErrorCode::InvalidNumber`.
        /// @throws None (noexcept).
        [[nodiscard]] std::expected<Value, ParseError> parseNumber() noexcept
        {
            const std::size_t start = m_pos;
            if (m_pos < m_input.size() && m_input[m_pos] == '-')
                ++m_pos;

            if (m_pos >= m_input.size())
                return fail(ParseErrorCode::InvalidNumber);

            if (m_input[m_pos] == '0') {
                ++m_pos;
                // RFC 8259 §6: leading zeros are forbidden.
                if (m_pos < m_input.size() && m_input[m_pos] >= '0' && m_input[m_pos] <= '9')
                    return fail(ParseErrorCode::InvalidNumber);
            } else if (m_input[m_pos] >= '1' && m_input[m_pos] <= '9') {
                while (m_pos < m_input.size() && m_input[m_pos] >= '0' && m_input[m_pos] <= '9')
                    ++m_pos;
            } else {
                return fail(ParseErrorCode::InvalidNumber);
            }

            bool isFloat = false;
            if (m_pos < m_input.size() && m_input[m_pos] == '.') {
                isFloat = true;
                ++m_pos;
                if (m_pos >= m_input.size() || m_input[m_pos] < '0' || m_input[m_pos] > '9')
                    return fail(ParseErrorCode::InvalidNumber);
                while (m_pos < m_input.size() && m_input[m_pos] >= '0' && m_input[m_pos] <= '9')
                    ++m_pos;
            }

            if (m_pos < m_input.size() && (m_input[m_pos] == 'e' || m_input[m_pos] == 'E')) {
                isFloat = true;
                ++m_pos;
                if (m_pos < m_input.size() && (m_input[m_pos] == '+' || m_input[m_pos] == '-'))
                    ++m_pos;
                if (m_pos >= m_input.size() || m_input[m_pos] < '0' || m_input[m_pos] > '9')
                    return fail(ParseErrorCode::InvalidNumber);
                while (m_pos < m_input.size() && m_input[m_pos] >= '0' && m_input[m_pos] <= '9')
                    ++m_pos;
            }

            const char* begin = m_input.data() + start;
            const char* end = m_input.data() + m_pos;

            if (!isFloat) {
                std::int64_t intVal = 0;
                const auto [ptr, ec] = std::from_chars(begin, end, intVal);
                if (ec == std::errc { } && ptr == end)
                    return Value(intVal);
            }

            double dblVal = 0.0;
            const auto [ptr, ec] = std::from_chars(begin, end, dblVal);
            if (ec != std::errc { } || ptr != end || !std::isfinite(dblVal))
                return fail(ParseErrorCode::InvalidNumber);
            return Value(dblVal);
        }

        /// @brief Parses a JSON array (`RFC 8259 §5`) enforcing `m_maxDepth`.
        /// @details Rejects trailing commas and unclosed brackets.
        /// @param[in] depth Current container nesting depth.
        /// @return Parsed `Value` holding `Value::Array`, or `ParseError`.
        /// @throws std::bad_alloc if vector growth fails.
        [[nodiscard]] std::expected<Value, ParseError> parseArray(std::size_t depth)
        {
            if (depth >= m_maxDepth)
                return fail(ParseErrorCode::MaxDepthExceeded);

            ++m_pos; // Skip '['.
            Value::Array items;
            skipWhitespace();
            if (m_pos >= m_input.size())
                return fail(ParseErrorCode::UnexpectedEndOfInput);
            if (m_input[m_pos] == ']') {
                ++m_pos;
                return Value(std::move(items));
            }

            while (true) {
                auto elem = parseValue(depth + 1);
                if (!elem)
                    return std::unexpected(elem.error());
                items.push_back(std::move(*elem));

                skipWhitespace();
                if (m_pos >= m_input.size())
                    return fail(ParseErrorCode::UnexpectedEndOfInput);
                if (m_input[m_pos] == ']') {
                    ++m_pos;
                    return Value(std::move(items));
                }
                if (m_input[m_pos] != ',')
                    return fail(ParseErrorCode::UnexpectedCharacter);
                ++m_pos; // Skip ','.
            }
        }

        /// @brief Parses a JSON object (`RFC 8259 §4`) enforcing `m_maxDepth`.
        /// @details Duplicate keys are resolved with last-wins semantics via `Value::find`.
        /// @param[in] depth Current container nesting depth.
        /// @return Parsed `Value` holding `Value::Object`, or `ParseError`.
        /// @throws std::bad_alloc if vector/string growth fails.
        [[nodiscard]] std::expected<Value, ParseError> parseObject(std::size_t depth)
        {
            if (depth >= m_maxDepth)
                return fail(ParseErrorCode::MaxDepthExceeded);

            ++m_pos; // Skip '{'.
            Value::Object members;
            skipWhitespace();
            if (m_pos >= m_input.size())
                return fail(ParseErrorCode::UnexpectedEndOfInput);
            if (m_input[m_pos] == '}') {
                ++m_pos;
                return Value(std::move(members));
            }

            while (true) {
                skipWhitespace();
                if (m_pos >= m_input.size())
                    return fail(ParseErrorCode::UnexpectedEndOfInput);
                if (m_input[m_pos] != '"')
                    return fail(ParseErrorCode::UnexpectedCharacter);

                auto key = parseString();
                if (!key)
                    return std::unexpected(key.error());

                skipWhitespace();
                if (m_pos >= m_input.size())
                    return fail(ParseErrorCode::UnexpectedEndOfInput);
                if (m_input[m_pos] != ':')
                    return fail(ParseErrorCode::UnexpectedCharacter);
                ++m_pos; // Skip ':'.

                auto val = parseValue(depth + 1);
                if (!val)
                    return std::unexpected(val.error());

                // Last-wins replacement preserves insertion order without accumulating duplicate entries.
                bool replaced = false;
                for (auto& [existingKey, existingVal] : members) {
                    if (existingKey == *key) {
                        existingVal = std::move(*val);
                        replaced = true;
                        break;
                    }
                }
                if (!replaced)
                    members.emplace_back(std::move(*key), std::move(*val));

                skipWhitespace();
                if (m_pos >= m_input.size())
                    return fail(ParseErrorCode::UnexpectedEndOfInput);
                if (m_input[m_pos] == '}') {
                    ++m_pos;
                    return Value(std::move(members));
                }
                if (m_input[m_pos] != ',')
                    return fail(ParseErrorCode::UnexpectedCharacter);
                ++m_pos; // Skip ','.
            }
        }

        std::string_view m_input; ///< Source JSON text view.
        std::size_t m_pos { 0 }; ///< Current byte offset within `m_input`.
        std::size_t m_maxDepth; ///< Maximum permitted nesting depth (`DepthBoundedInv`).
    };

} // namespace

std::expected<Value, ParseError> parse(std::string_view input, std::size_t maxDepth)
{
    Parser parser(input, maxDepth);
    return parser.parseDocument();
}

std::string_view describeParseError(ParseErrorCode code) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (code) {
    case ParseErrorCode::UnexpectedEndOfInput:
        return "Unexpected end of JSON input";
    case ParseErrorCode::UnexpectedCharacter:
        return "Unexpected character in JSON input";
    case ParseErrorCode::InvalidLiteral:
        return "Invalid JSON literal";
    case ParseErrorCode::InvalidNumber:
        return "Invalid JSON number";
    case ParseErrorCode::InvalidStringEscape:
        return "Invalid escape sequence in JSON string";
    case ParseErrorCode::UnescapedControlCharacter:
        return "Unescaped control character in JSON string";
    case ParseErrorCode::InvalidUtf16Surrogate:
        return "Invalid UTF-16 surrogate pair in JSON string";
    case ParseErrorCode::TrailingContent:
        return "Trailing content after root JSON value";
    case ParseErrorCode::MaxDepthExceeded:
        return "JSON nesting depth exceeded maximum limit";
    }
    std::unreachable();
}

} // namespace Json
