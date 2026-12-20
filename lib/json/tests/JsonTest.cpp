#include "json/Constraint.hpp"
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
    expect(boolRes.error().detail.find("got 'boolean'") != std::string::npos
            && boolRes.error().detail.find("closest failure") != std::string::npos,
        "anyOf diagnostic names nested type mismatch");

    // minimum / maximum
    const auto badTemp = Json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":2.5})");
    const auto tempRes = Json::validate(*badTemp, *reqSchema);
    expect(!tempRes.has_value() && tempRes.error().code == Json::ValidationErrorCode::AnyOfMismatch,
        "reject temperature > 2");
    expect(tempRes.error().detail.find("exceeds schema 'maximum'") != std::string::npos,
        "anyOf diagnostic preserves nested maximum violation");

    // minItems / maxItems
    const auto tooManyStops = Json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stop":["a","b","c","d","e"]})");
    expect(!Json::validate(*tooManyStops, *reqSchema).has_value(), "reject stop array > 4 items");

    // enum
    const auto badRole = Json::parse(R"({"model":"m","messages":[{"role":"admin","content":"hi"}]})");
    const auto roleRes = Json::validate(*badRole, *reqSchema);
    expect(!roleRes.has_value() && roleRes.error().code == Json::ValidationErrorCode::EnumMismatch,
        "reject invalid role enum");
    expect(roleRes.error().detail.find("'admin'") != std::string::npos,
        "enum diagnostic includes offending value");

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
    expect(lowRes.error().detail.find("less than schema 'minimum'") != std::string::npos, "minimum diagnostic includes bound");
    const auto highRes = Json::validate(Json::Value(1.1), *numSchema);
    expect(!highRes.has_value() && highRes.error().code == Json::ValidationErrorCode::MaximumViolation, "maximum violation");
    expect(highRes.error().detail.find("exceeds schema 'maximum'") != std::string::npos, "maximum diagnostic includes bound");

    expect(!Json::describeValidationError(Json::ValidationErrorCode::EnumMismatch).empty(), "describeValidationError non-empty");
}

} // namespace

/// @brief Entry point for standalone `lib/json` unit tests (`REQ-001`, `REQ-002`, `REQ-004`, `REQ-005`, `REQ-006`, `REQ-007`, `REQ-010`, `REQ-011`).
/// @details Runs RFC 8259 parsing, error, serialization, and Draft-07 subset validation tests.
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
/// @brief Verifies byte-level mask parity between `allowedFirstBytes()` and `canFeed()`.
/// @param[in] constraint Active constraint state to probe across all 256 byte values.
/// @param[in] label Descriptive assertion label.
/// @throws None.
void expectMaskParity(const Json::JsonConstraint& constraint, std::string_view label)
{
    const auto mask = constraint.allowedFirstBytes();
    for (std::size_t b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        const bool maskBit = (mask[b >> 6] & (std::uint64_t { 1 } << (b & 63U))) != 0;
        const bool feedOk = constraint.canFeed(std::string_view(&ch, 1));
        expect(maskBit == feedOk, label);
    }
}

/// @brief Feeds `input` byte-by-byte, verifying every byte is accepted and final completeness matches.
/// @param[in,out] constraint Constraint under test.
/// @param[in] input Full candidate JSON string.
/// @param[in] shouldComplete Expected `isComplete()` value at end of `input`.
/// @param[in] label Descriptive assertion label.
/// @throws None.
void expectAccepts(Json::JsonConstraint& constraint, std::string_view input, bool shouldComplete, std::string_view label)
{
    constraint.reset();
    for (std::size_t i = 0; i < input.size(); ++i) {
        const std::string_view slice = input.substr(i, 1);
        expect(constraint.canFeed(slice), label);
        expect(constraint.feed(slice), label);
    }
    expect(constraint.isComplete() == shouldComplete, label);
}

/// @brief Verifies `JsonConstraint::jsonObject()`, `fromSchema()`, and Draft-07 parity (`REQ-015`, `JSON-005`).
/// @throws None.
void testConstraints()
{
    // 1. Generic jsonObject() accepting nested structures, escapes, and split UTF-8.
    auto obj = Json::JsonConstraint::jsonObject();
    expect(!obj.isComplete(), "empty jsonObject not complete");
    expectMaskParity(obj, "jsonObject initial mask parity");
    expect(!obj.canFeed("prose"), "jsonObject rejects leading prose");
    expect(!obj.canFeed("[1,2]"), "jsonObject rejects top-level array");

    const std::string nested = R"({"msg":"hi\n\"🌍\"\u0041","arr":[1,-2.5,true,false,null,{}],"n":0})";
    expectAccepts(obj, nested, true, "jsonObject accepts nested JSON");
    const auto parsedNested = Json::parse(nested);
    expect(parsedNested.has_value(), "accepted nested JSON parses");
    expectMaskParity(obj, "jsonObject post-complete mask parity");
    expect(!obj.canFeed("x"), "jsonObject rejects trailing token");

    // Incomplete prefix must fail isComplete().
    expectAccepts(obj, R"({"a":1)", false, "jsonObject incomplete");

    // 2. Closed strict object schema with required, string/num/enum/bool/array/nullable.
    const auto schemaVal = Json::parse(R"({
        "$defs": {
            "status": { "type": "string", "enum": ["ok", "warn"] }
        },
        "type": "object",
        "additionalProperties": false,
        "required": ["name", "age", "status"],
        "properties": {
            "name": { "type": "string", "minLength": 2, "maxLength": 8 },
            "age": { "type": "integer", "minimum": 0, "maximum": 120 },
            "score": { "type": "number", "minimum": -1.5, "maximum": 100.0 },
            "status": { "$ref": "#/$defs/status" },
            "active": { "type": "boolean" },
            "tag": { "const": "v1" },
            "note": { "anyOf": [{ "type": "string" }, { "type": "null" }] },
            "nums": { "type": "array", "minItems": 1, "maxItems": 2, "items": { "type": "integer" } }
        }
    })");
    expect(schemaVal.has_value(), "constraint test schema parses");
    auto compiled = Json::JsonConstraint::fromSchema(*schemaVal);
    expect(compiled.has_value(), "constraint schema compiles");

    const std::string goodDoc = R"({"name":"Ada","age":36,"score":-1.25,"status":"ok","active":true,"tag":"v1","note":null,"nums":[1,2]})";
    expectAccepts(*compiled, goodDoc, true, "schema accepts valid doc");
    const auto goodParsed = Json::parse(goodDoc);
    expect(goodParsed.has_value(), "schema output parses");
    expect(Json::validate(*goodParsed, *schemaVal).has_value(), "schema output passes Draft-07 validate");

    // Reject missing required, unknown prop, out-of-range int, bad enum, too short string, > maxItems.
    compiled->reset();
    expect(!compiled->canFeed(R"({"name":"Ada"})") || !([&]() {
        auto c = *compiled;
        const bool fed = c.feed(R"({"name":"Ada"})");
        return fed && c.isComplete();
    })(),
        "schema rejects incomplete required set");
    compiled->reset();
    expect(!compiled->canFeed(R"({"extra":1})"), "schema rejects additional property");
    compiled->reset();
    expect(!compiled->canFeed(R"({"name":"A")"), "schema rejects string shorter than minLength");
    compiled->reset();
    expect(!compiled->canFeed(R"({"age":-1})"), "schema rejects negative integer when minimum=0");
    compiled->reset();
    expect(!compiled->canFeed(R"({"age":121})"), "schema rejects integer > maximum");
    compiled->reset();
    expect(!compiled->canFeed(R"({"age":1.5})"), "schema rejects float for integer");
    compiled->reset();
    expect(!compiled->canFeed(R"({"status":"bad"})"), "schema rejects invalid enum");
    compiled->reset();
    expect(!compiled->canFeed(R"({"nums":[1,2,3]})"), "schema rejects array > maxItems");
    compiled->reset();
    expect(!compiled->canFeed(R"({"nums":[]})"), "schema rejects array < minItems");
    compiled->reset();
    expectMaskParity(*compiled, "compiled schema initial mask parity");

    // Open object with typed additionalProperties.
    const auto openSchema = Json::parse(R"({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "additionalProperties": { "type": "boolean" }
    })");
    expect(openSchema.has_value(), "open schema parses");
    auto openC = Json::JsonConstraint::fromSchema(*openSchema);
    expect(openC.has_value(), "open schema compiles");
    expectAccepts(*openC, R"({"a":1,"b":true,"c":false})", true, "open schema accepts typed extra keys");
    openC->reset();
    expect(!openC->canFeed(R"({"a":1,"a":2})"), "open schema rejects duplicate declared key");
    openC->reset();
    expect(!openC->canFeed(R"({"extra":"nope"})"), "open schema rejects wrong additionalProperties type");

    // Error diagnostics & describeConstraintError.
    expect(!Json::describeConstraintError(Json::ConstraintErrorCode::InvalidSchema).empty(), "describe InvalidSchema");
    expect(!Json::describeConstraintError(Json::ConstraintErrorCode::UnsupportedSchema).empty(), "describe UnsupportedSchema");
    expect(!Json::describeConstraintError(Json::ConstraintErrorCode::MaxDepthExceeded).empty(), "describe MaxDepthExceeded");

    const auto badType = Json::parse(R"({"type":"bogus"})");
    expect(!Json::JsonConstraint::fromSchema(*badType).has_value(), "reject bogus type");
    const auto badRange = Json::parse(R"({"type":"integer","minimum":5,"maximum":1})");
    expect(!Json::JsonConstraint::fromSchema(*badRange).has_value(), "reject min > max");
    const auto badEnum = Json::parse(R"({"enum":[]})");
    expect(!Json::JsonConstraint::fromSchema(*badEnum).has_value(), "reject empty enum");
    const auto badRef = Json::parse(R"({"$ref":"#/$defs/missing"})");
    expect(!Json::JsonConstraint::fromSchema(*badRef).has_value(), "reject missing $ref");
    const auto deepSchema = Json::parse(R"({"type":"array","items":{"type":"array","items":{"type":"integer"}}})");
    expect(!Json::JsonConstraint::fromSchema(*deepSchema, 1).has_value(), "reject schema exceeding maxDepth");

    // Root-level integer bounds, type array shorthand, and copy/move operations.
    const auto intSchema = Json::parse(R"({"type":"integer","minimum":10,"maximum":20})");
    expect(intSchema.has_value(), "root int schema parses");
    auto intC = Json::JsonConstraint::fromSchema(*intSchema);
    expect(intC.has_value(), "root int schema compiles");
    expect(!intC->canFeed("0"), "root int rejects 0 below minimum 10");
    expectAccepts(*intC, "15", true, "root int accepts 15 and completes immediately");

    auto copyC(*intC);
    copyC = *intC;
    auto moveC(std::move(copyC));
    moveC = std::move(*intC);
    expect(moveC.isComplete(), "copy/move preserves complete state");

    const auto typeArrSchema = Json::parse(R"({"type":["string","null"]})");
    expect(typeArrSchema.has_value(), "type array schema parses");
    auto typeArrC = Json::JsonConstraint::fromSchema(*typeArrSchema);
    expect(typeArrC.has_value(), "type array schema compiles");
    expectAccepts(*typeArrC, "null", true, "type array accepts null");
    expectAccepts(*typeArrC, R"("hi")", true, "type array accepts string");
    typeArrC->reset();
    expect(!typeArrC->canFeed("123"), "type array rejects integer");
}

int main()
{
    testParseValid();
    testParseErrors();
    testSerialize();
    testSchemaValidation();
    testConstraints();
    std::cout << "json_tests PASSED\n";
    return EXIT_SUCCESS;
}
