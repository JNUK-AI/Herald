#include "json/Parser.hpp"
#include "json/Schema.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>

/// @brief Minimal standalone test helpers for `lib/json` (`REQ-007`, `REQ-010`, `REQ-011`).
/// @details Uses only the C++23 standard library (`ISO/IEC 14882:2024`) with zero third-party
///          testing frameworks.
namespace {

/// @brief Verifies a boolean test condition and aborts with diagnostics on failure.
/// @details Reports the failed assertion label to `std::cerr` and exits with `EXIT_FAILURE`.
/// @param[in] condition Predicate expected to evaluate to `true`.
/// @param[in] label Descriptive assertion label.
/// @throws None (terminates process on failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Tests RFC 8259 parsing across all value kinds, escapes, surrogates, and numbers (`JSON-001`).
/// @details Verifies valid parses, duplicate-key last-wins behavior, and equality semantics.
/// @throws None (aborts via `expect` on failure).
void testParseValid()
{
    const auto nullVal = Json::parse("  null \t\r\n");
    expect(nullVal.has_value() && nullVal->isNull(), "parse null");

    const auto trueVal = Json::parse("true");
    expect(trueVal.has_value() && trueVal->isBool() && trueVal->asBool(), "parse true");

    const auto falseVal = Json::parse("false");
    expect(falseVal.has_value() && falseVal->isBool() && !falseVal->asBool(), "parse false");

    const auto intVal = Json::parse("-42");
    expect(intVal.has_value() && intVal->kind() == Json::ValueKind::Integer && intVal->asInt64() == -42, "parse integer");

    const auto floatVal = Json::parse("3.14e+1");
    expect(floatVal.has_value() && floatVal->isNumber() && std::abs(floatVal->asNumber() - 31.4) < 1e-9, "parse exponent number");

    const auto strVal = Json::parse(R"("a\"b\\c\/d\b\f\n\r\t\u0041\uD83D\uDE00")");
    expect(strVal.has_value() && strVal->isString(), "parse escaped string with surrogate pair");
    expect(strVal->asString() == "a\"b\\c/d\b\f\n\r\tA\xF0\x9F\x98\x80", "decoded UTF-8 escapes match");

    const auto objA = Json::parse(R"({"a":1,"b":[true,null,2.0],"a":3})");
    const auto objB = Json::parse(R"({"b":[true,null,2],"a":3.0})");
    expect(objA.has_value() && objB.has_value(), "parse objects");
    expect(*objA == *objB, "Draft-07 numeric equality and unordered object equality");
    expect(objA->find("a")->asInt64() == 3, "duplicate key last-wins");
    expect(!(Json::Value(true) == Json::Value(std::int64_t { 1 })), "bool does not equal integer 1");
}

/// @brief Tests rejection of every RFC 8259 parse error category (`JSON-001`).
/// @details Covers EOF, unexpected chars, invalid literals/numbers/escapes/surrogates, control chars,
///          trailing content, and nesting depth limits (`DepthBoundedInv`).
/// @throws None (aborts via `expect` on failure).
void testParseErrors()
{
    const auto eof = Json::parse("   ");
    expect(!eof.has_value() && eof.error().code == Json::ParseErrorCode::UnexpectedEndOfInput, "reject empty/whitespace");

    const auto unexp = Json::parse("{bad}");
    expect(!unexp.has_value() && unexp.error().code == Json::ParseErrorCode::UnexpectedCharacter, "reject unquoted key");

    const auto badLit = Json::parse("tru");
    expect(!badLit.has_value() && badLit.error().code == Json::ParseErrorCode::InvalidLiteral, "reject truncated literal");

    const auto leadZero = Json::parse("01");
    expect(!leadZero.has_value() && leadZero.error().code == Json::ParseErrorCode::InvalidNumber, "reject leading zero");

    const auto leadPlus = Json::parse("+1");
    expect(!leadPlus.has_value() && leadPlus.error().code == Json::ParseErrorCode::UnexpectedCharacter, "reject leading plus");

    const auto badDot = Json::parse("1.");
    expect(!badDot.has_value() && badDot.error().code == Json::ParseErrorCode::InvalidNumber, "reject trailing decimal point");

    const auto badEsc = Json::parse(R"("\x41")");
    expect(!badEsc.has_value() && badEsc.error().code == Json::ParseErrorCode::InvalidStringEscape, "reject unknown escape");

    const auto ctrl = Json::parse("\"a\nb\"");
    expect(!ctrl.has_value() && ctrl.error().code == Json::ParseErrorCode::UnescapedControlCharacter, "reject unescaped LF");

    const auto loneHigh = Json::parse(R"("\uD83D")");
    expect(!loneHigh.has_value() && loneHigh.error().code == Json::ParseErrorCode::InvalidUtf16Surrogate, "reject unpaired high surrogate");

    const auto loneLow = Json::parse(R"("\uDC00")");
    expect(!loneLow.has_value() && loneLow.error().code == Json::ParseErrorCode::InvalidUtf16Surrogate, "reject unpaired low surrogate");

    const auto trailing = Json::parse("true false");
    expect(!trailing.has_value() && trailing.error().code == Json::ParseErrorCode::TrailingContent, "reject trailing content");

    const auto deep = Json::parse("[[[1]]]", 2);
    expect(!deep.has_value() && deep.error().code == Json::ParseErrorCode::MaxDepthExceeded, "reject nesting past maxDepth");

    expect(!Json::describeParseError(Json::ParseErrorCode::TrailingContent).empty(), "describeParseError non-empty");
}

/// @brief Tests compact single-line serialization, escaping, round-trip, and errors (`JSON-002`).
/// @details Confirms serialized output never contains raw CR or LF (`REQ-003`) and rejects `NaN`/`Inf`.
/// @throws None (aborts via `expect` on failure).
void testSerialize()
{
    const auto parsed = Json::parse(R"({ "msg": "line1\nline2\r\t\"\\\u0001", "n": 42, "ok": true })");
    expect(parsed.has_value(), "parse fixture for serialize");

    const auto compact = Json::serialize(*parsed);
    expect(compact.has_value(), "serialize succeeds");
    expect(compact->find_first_of("\r\n") == std::string::npos, "serialized output is single-line");
    expect(*compact == R"({"msg":"line1\nline2\r\t\"\\\u0001","n":42,"ok":true})", "compact deterministic escaping");

    const auto roundTrip = Json::parse(*compact);
    expect(roundTrip.has_value() && *roundTrip == *parsed, "round-trip parse(serialize(v)) == v");

    const auto nanRes = Json::serialize(Json::Value(std::numeric_limits<double>::quiet_NaN()));
    expect(!nanRes.has_value() && nanRes.error() == Json::SerializeErrorCode::NonFiniteNumber, "reject NaN");

    const auto infRes = Json::serialize(Json::Value(std::numeric_limits<double>::infinity()));
    expect(!infRes.has_value() && infRes.error() == Json::SerializeErrorCode::NonFiniteNumber, "reject Infinity");

    const auto deep = Json::parse("[[[1]]]");
    expect(deep.has_value(), "parse nested array for serialize depth test");
    const auto deepSer = Json::serialize(*deep, 2);
    expect(!deepSer.has_value() && deepSer.error() == Json::SerializeErrorCode::MaxDepthExceeded, "serialize rejects depth overflow");

    expect(!Json::describeSerializeError(Json::SerializeErrorCode::NonFiniteNumber).empty(), "describeSerializeError non-empty");
}

/// @brief Tests all 13 Herald-scoped Draft-07 validation keywords (`JSON-003`).
/// @details Covers `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`,
///          `maxItems`, `minLength` (UTF-8 code points), `minimum`, `maximum`, `const`, `enum`, `anyOf`.
/// @throws None (aborts via `expect` on failure).
void testSchemaValidation()
{
    const auto reqSchema = Json::parse(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["model", "messages"],
        "properties": {
            "model": { "type": "string", "minLength": 1 },
            "messages": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["role", "content"],
                    "properties": {
                        "role": { "type": "string", "enum": ["system", "user", "assistant", "tool"] },
                        "content": { "type": "string" }
                    }
                }
            },
            "stream": { "type": "boolean" },
            "max_tokens": { "anyOf": [{ "type": "integer", "minimum": 1 }, { "type": "null" }] },
            "temperature": { "anyOf": [{ "type": "number", "minimum": 0, "maximum": 2 }, { "type": "null" }] },
            "stop": {
                "anyOf": [
                    { "type": "string" },
                    { "type": "array", "minItems": 1, "maxItems": 4, "items": { "type": "string" } },
                    { "type": "null" }
                ]
            }
        }
    })");
    expect(reqSchema.has_value(), "parse request schema");

    const auto validReq = Json::parse(R"({
        "model": "qwen3.5-4b",
        "messages": [{ "role": "user", "content": "Hello" }],
        "stream": false,
        "max_tokens": 16,
        "temperature": 0.7,
        "stop": ["END"]
    })");
    expect(validReq.has_value(), "parse valid request");
    expect(Json::validate(*validReq, *reqSchema).has_value(), "valid request passes Draft-07 schema");

    // additionalProperties: false
    const auto extraProp = Json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"extra":1})");
    const auto extraRes = Json::validate(*extraProp, *reqSchema);
    expect(!extraRes.has_value() && extraRes.error().code == Json::ValidationErrorCode::AdditionalPropertyNotAllowed,
        "reject additional property");

    // required
    const auto missing = Json::parse(R"({"model":"m"})");
    const auto missRes = Json::validate(*missing, *reqSchema);
    expect(!missRes.has_value() && missRes.error().code == Json::ValidationErrorCode::MissingRequiredProperty,
        "reject missing required property");

    // bool is not integer/number
    const auto boolAsInt = Json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":true})");
    const auto boolRes = Json::validate(*boolAsInt, *reqSchema);
    expect(!boolRes.has_value() && boolRes.error().code == Json::ValidationErrorCode::AnyOfMismatch,
        "reject boolean for integer|null anyOf");

    // minimum / maximum
    const auto badTemp = Json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":2.5})");
    const auto tempRes = Json::validate(*badTemp, *reqSchema);
    expect(!tempRes.has_value() && tempRes.error().code == Json::ValidationErrorCode::AnyOfMismatch,
        "reject temperature > 2");

    // minItems / maxItems
    const auto tooManyStops = Json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stop":["a","b","c","d","e"]})");
    expect(!Json::validate(*tooManyStops, *reqSchema).has_value(), "reject stop array > 4 items");

    // enum
    const auto badRole = Json::parse(R"({"model":"m","messages":[{"role":"admin","content":"hi"}]})");
    const auto roleRes = Json::validate(*badRole, *reqSchema);
    expect(!roleRes.has_value() && roleRes.error().code == Json::ValidationErrorCode::EnumMismatch,
        "reject invalid role enum");

    // const & minLength (UTF-8 code points)
    const auto constSchema = Json::parse(R"({"type":"string","const":"chat.completion"})");
    expect(Json::validate(Json::Value("chat.completion"), *constSchema).has_value(), "const matches");
    const auto badConst = Json::validate(Json::Value("other"), *constSchema);
    expect(!badConst.has_value() && badConst.error().code == Json::ValidationErrorCode::ConstMismatch, "const rejects mismatch");

    const auto utf8LenSchema = Json::parse(R"({"type":"string","minLength":2})");
    expect(!Json::validate(Json::Value("\xF0\x9F\x98\x80"), *utf8LenSchema).has_value(),
        "4-byte UTF-8 emoji counts as 1 code point for minLength");
    expect(Json::validate(Json::Value("\xF0\x9F\x98\x80\xF0\x9F\x98\x80"), *utf8LenSchema).has_value(),
        "two 4-byte UTF-8 emojis satisfy minLength 2");

    const auto numSchema = Json::parse(R"({"type":"number","minimum":0,"maximum":1})");
    const auto lowRes = Json::validate(Json::Value(-0.1), *numSchema);
    expect(!lowRes.has_value() && lowRes.error().code == Json::ValidationErrorCode::MinimumViolation, "minimum violation");
    const auto highRes = Json::validate(Json::Value(1.1), *numSchema);
    expect(!highRes.has_value() && highRes.error().code == Json::ValidationErrorCode::MaximumViolation, "maximum violation");

    expect(!Json::describeValidationError(Json::ValidationErrorCode::EnumMismatch).empty(), "describeValidationError non-empty");
}

} // namespace

/// @brief Entry point for standalone `lib/json` unit tests (`REQ-001`, `REQ-002`, `REQ-004`, `REQ-005`, `REQ-006`, `REQ-007`, `REQ-010`, `REQ-011`).
/// @details Runs RFC 8259 parsing, error, serialization, and Draft-07 subset validation tests.
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testParseValid();
    testParseErrors();
    testSerialize();
    testSchemaValidation();
    std::cout << "json_tests PASSED\n";
    return EXIT_SUCCESS;
}
