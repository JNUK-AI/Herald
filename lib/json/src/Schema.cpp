// REQ-001, REQ-002, REQ-004, REQ-005, REQ-006, REQ-007, REQ-010, REQ-011 / JSON-003.
#include "json/Schema.hpp"

#include <optional>
#include <string>
#include <utility>

namespace Json {

namespace {

    /// @brief Counts Unicode code points in a UTF-8 string for Draft-07 `minLength` (`JSON-003`).
    /// @details Continuation bytes (`0b10xxxxxx`) are skipped so multi-byte UTF-8 characters count
    ///          as one code point per JSON Schema Draft-07 §6.3.2.
    /// @param[in] text UTF-8 string view.
    /// @return Number of Unicode code points in `text`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t countUtf8CodePoints(std::string_view text) noexcept
    {
        std::size_t count = 0;
        for (const char ch : text) {
            const unsigned char byte = static_cast<unsigned char>(ch);
            if ((byte & 0xC0U) != 0x80U)
                ++count;
        }
        return count;
    }

    /// @brief Constructs an unexpected `ValidationError` value.
    /// @details Keeps error construction consistent across all 13 keyword checks.
    /// @param[in] code Violation category.
    /// @param[in] path JSON path of the failing node.
    /// @param[in] detail Human-readable explanation.
    /// @return Unexpected `ValidationError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] std::unexpected<ValidationError> makeError(
        ValidationErrorCode code,
        std::string_view path,
        std::string detail)
    {
        return std::unexpected(ValidationError {
            .code = code,
            .path = std::string(path),
            .detail = std::move(detail) });
    }

    /// @brief Checks whether `instance` matches a single Draft-07 `type` keyword string.
    /// @details Enforces strict separation between `boolean`, `integer`, and `number` (`JSON-003`).
    /// @param[in] instance JSON instance value.
    /// @param[in] typeName Schema type name (`null`, `boolean`, `integer`, `number`, `string`, `array`, `object`).
    /// @return Expected boolean match, or `InvalidSchema` if `typeName` is unrecognized.
    /// @throws std::bad_alloc if constructing the error detail fails.
    [[nodiscard]] std::expected<bool, ValidationError> matchesTypeName(
        const Value& instance,
        std::string_view typeName,
        std::string_view path)
    {
        if (typeName == "null")
            return instance.isNull();
        if (typeName == "boolean")
            return instance.isBool();
        if (typeName == "integer")
            return instance.isInteger();
        if (typeName == "number")
            return instance.isNumber();
        if (typeName == "string")
            return instance.isString();
        if (typeName == "array")
            return instance.isArray();
        if (typeName == "object")
            return instance.isObject();
        return makeError(ValidationErrorCode::InvalidSchema, path, "Unknown schema type '" + std::string(typeName) + "'");
    }

    /// @brief Returns a human-readable JSON type name for diagnostic messages (`JSON-003`).
    /// @param[in] value JSON value to classify.
    /// @return Static type name string.
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view valueTypeName(const Value& value) noexcept
    {
        if (value.isNull())
            return "null";
        if (value.isBool())
            return "boolean";
        if (value.isInteger())
            return "integer";
        if (value.isNumber())
            return "number";
        if (value.isString())
            return "string";
        if (value.isArray())
            return "array";
        return "object";
    }

    /// @brief Formats a compact diagnostic preview for scalar JSON values (`JSON-003`).
    /// @param[in] value Scalar or container value.
    /// @return Quoted string or scalar literal, or type name for containers.
    /// @throws std::bad_alloc if string construction fails.
    [[nodiscard]] std::string describeValuePreview(const Value& value)
    {
        if (value.isString())
            return "'" + value.asString() + "'";
        if (value.isNull())
            return "null";
        if (value.isBool())
            return value.asBool() ? "true" : "false";
        if (value.isNumber())
            return std::to_string(value.asNumber());
        return std::string(valueTypeName(value));
    }

    /// @brief Recursively validates `instance` against `schema` using Herald's 13 Draft-07 keywords.
    /// @details Keywords checked: `type`, `properties`, `required`, `additionalProperties`, `items`,
    ///          `minItems`, `maxItems`, `minLength`, `minimum`, `maximum`, `const`, `enum`, `anyOf`.
    /// @param[in] instance JSON value under test.
    /// @param[in] schema Draft-07 schema object.
    /// @param[in] path Current JSON path for diagnostics.
    /// @param[in] depth Current recursion depth.
    /// @param[in] maxDepth Maximum permitted recursion depth.
    /// @return Empty expected on success, or `ValidationError` on first failure.
    /// @throws std::bad_alloc if constructing paths or details fails.
    [[nodiscard]] std::expected<void, ValidationError> validateNode(
        const Value& instance,
        const Value& schema,
        std::string_view path,
        std::size_t depth,
        std::size_t maxDepth)
    {
        if (depth > maxDepth)
            return makeError(ValidationErrorCode::MaxDepthExceeded, path, "Schema validation depth exceeded maximum limit");

        if (!schema.isObject())
            return makeError(ValidationErrorCode::InvalidSchema, path, "Schema must be a JSON object");

        // Keyword: type
        if (const auto* typeNode = schema.find("type")) {
            if (!typeNode->isString())
                return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'type' must be a string");
            auto matched = matchesTypeName(instance, typeNode->asString(), path);
            if (!matched)
                return std::unexpected(matched.error());
            if (!*matched) {
                return makeError(
                    ValidationErrorCode::TypeMismatch,
                    path,
                    "Expected type '" + typeNode->asString() + "', got '" + std::string(valueTypeName(instance)) + "'");
            }
        }

        // Keyword: const
        if (const auto* constNode = schema.find("const")) {
            if (!(instance == *constNode))
                return makeError(ValidationErrorCode::ConstMismatch, path, "Value does not match schema 'const'");
        }

        // Keyword: enum
        if (const auto* enumNode = schema.find("enum")) {
            if (!enumNode->isArray())
                return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'enum' must be an array");
            bool found = false;
            for (const auto& candidate : enumNode->asArray()) {
                if (instance == candidate) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                return makeError(
                    ValidationErrorCode::EnumMismatch,
                    path,
                    "Value " + describeValuePreview(instance) + " is not in schema 'enum'");
            }
        }

        // Keyword: anyOf
        if (const auto* anyOfNode = schema.find("anyOf")) {
            if (!anyOfNode->isArray() || anyOfNode->asArray().empty())
                return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'anyOf' must be a non-empty array");
            bool anyMatched = false;
            std::optional<ValidationError> bestErr;
            for (const auto& branch : anyOfNode->asArray()) {
                auto res = validateNode(instance, branch, path, depth + 1, maxDepth);
                if (res.has_value()) {
                    anyMatched = true;
                    break;
                }
                const auto& err = res.error();
                const bool isNullBranch = (err.detail.find("Expected type 'null'") == 0);
                if (!bestErr) {
                    bestErr = err;
                } else {
                    const bool bestIsNullBranch = (bestErr->detail.find("Expected type 'null'") == 0);
                    if (err.path.size() > bestErr->path.size()
                        || (err.path.size() == bestErr->path.size() && bestIsNullBranch && !isNullBranch)) {
                        bestErr = err;
                    }
                }
            }
            if (!anyMatched) {
                if (bestErr) {
                    return makeError(
                        ValidationErrorCode::AnyOfMismatch,
                        path,
                        "Value did not match any 'anyOf' branch (closest failure at "
                            + bestErr->path + ": " + bestErr->detail + ")");
                }
                return makeError(ValidationErrorCode::AnyOfMismatch, path, "Value did not match any 'anyOf' branch");
            }
        }

        // Numeric keywords: minimum, maximum
        if (instance.isNumber()) {
            const double value = instance.asNumber();
            if (const auto* minNode = schema.find("minimum")) {
                if (!minNode->isNumber())
                    return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'minimum' must be a number");
                if (value < minNode->asNumber()) {
                    return makeError(
                        ValidationErrorCode::MinimumViolation,
                        path,
                        "Value " + std::to_string(value) + " is less than schema 'minimum' " + std::to_string(minNode->asNumber()));
                }
            }
            if (const auto* maxNode = schema.find("maximum")) {
                if (!maxNode->isNumber())
                    return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'maximum' must be a number");
                if (value > maxNode->asNumber()) {
                    return makeError(
                        ValidationErrorCode::MaximumViolation,
                        path,
                        "Value " + std::to_string(value) + " exceeds schema 'maximum' " + std::to_string(maxNode->asNumber()));
                }
            }
        }

        // String keyword: minLength
        if (instance.isString()) {
            if (const auto* minLenNode = schema.find("minLength")) {
                if (!minLenNode->isInteger() || minLenNode->asNumber() < 0.0)
                    return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'minLength' must be a non-negative integer");
                const auto requiredLen = static_cast<std::size_t>(minLenNode->asNumber());
                if (countUtf8CodePoints(instance.asString()) < requiredLen)
                    return makeError(ValidationErrorCode::MinLengthViolation, path, "String is shorter than schema 'minLength'");
            }
        }

        // Array keywords: minItems, maxItems, items
        if (instance.isArray()) {
            const auto& arr = instance.asArray();
            if (const auto* minItemsNode = schema.find("minItems")) {
                if (!minItemsNode->isInteger() || minItemsNode->asNumber() < 0.0)
                    return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'minItems' must be a non-negative integer");
                if (arr.size() < static_cast<std::size_t>(minItemsNode->asNumber()))
                    return makeError(ValidationErrorCode::MinItemsViolation, path, "Array has fewer items than schema 'minItems'");
            }
            if (const auto* maxItemsNode = schema.find("maxItems")) {
                if (!maxItemsNode->isInteger() || maxItemsNode->asNumber() < 0.0)
                    return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'maxItems' must be a non-negative integer");
                if (arr.size() > static_cast<std::size_t>(maxItemsNode->asNumber()))
                    return makeError(ValidationErrorCode::MaxItemsViolation, path, "Array has more items than schema 'maxItems'");
            }
            if (const auto* itemsNode = schema.find("items")) {
                for (std::size_t i = 0; i < arr.size(); ++i) {
                    std::string elemPath(path);
                    elemPath.push_back('[');
                    elemPath.append(std::to_string(i));
                    elemPath.push_back(']');
                    auto res = validateNode(arr[i], *itemsNode, elemPath, depth + 1, maxDepth);
                    if (!res)
                        return res;
                }
            }
        }

        // Object keywords: required, properties, additionalProperties
        if (instance.isObject()) {
            if (const auto* requiredNode = schema.find("required")) {
                if (!requiredNode->isArray())
                    return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'required' must be an array");
                for (const auto& reqItem : requiredNode->asArray()) {
                    if (!reqItem.isString())
                        return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'required' entries must be strings");
                    if (!instance.find(reqItem.asString())) {
                        std::string propPath(path);
                        propPath.push_back('.');
                        propPath.append(reqItem.asString());
                        return makeError(ValidationErrorCode::MissingRequiredProperty, propPath, "Missing required property '" + reqItem.asString() + "'");
                    }
                }
            }

            const Value* propertiesNode = schema.find("properties");
            if (propertiesNode && !propertiesNode->isObject())
                return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'properties' must be an object");

            const Value* additionalNode = schema.find("additionalProperties");
            if (additionalNode && !additionalNode->isBool() && !additionalNode->isObject())
                return makeError(ValidationErrorCode::InvalidSchema, path, "Schema 'additionalProperties' must be a boolean or schema object");

            for (const auto& [key, val] : instance.asObject()) {
                std::string propPath(path);
                propPath.push_back('.');
                propPath.append(key);

                if (const Value* propSchema = propertiesNode ? propertiesNode->find(key) : nullptr) {
                    auto res = validateNode(val, *propSchema, propPath, depth + 1, maxDepth);
                    if (!res)
                        return res;
                } else if (additionalNode) {
                    if (additionalNode->isBool() && !additionalNode->asBool())
                        return makeError(ValidationErrorCode::AdditionalPropertyNotAllowed, propPath, "Additional property '" + key + "' is not allowed");
                    if (additionalNode->isObject()) {
                        auto res = validateNode(val, *additionalNode, propPath, depth + 1, maxDepth);
                        if (!res)
                            return res;
                    }
                }
            }
        }

        return { };
    }

} // namespace

std::expected<void, ValidationError> validate(const Value& instance, const Value& schema, std::size_t maxDepth)
{
    return validateNode(instance, schema, "$", 0, maxDepth);
}

std::string_view describeValidationError(ValidationErrorCode code) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (code) {
    case ValidationErrorCode::InvalidSchema:
        return "Schema definition is invalid";
    case ValidationErrorCode::TypeMismatch:
        return "Instance value type does not match schema";
    case ValidationErrorCode::MissingRequiredProperty:
        return "Required object property is missing";
    case ValidationErrorCode::AdditionalPropertyNotAllowed:
        return "Additional object property is not allowed";
    case ValidationErrorCode::ConstMismatch:
        return "Instance value does not match schema const";
    case ValidationErrorCode::EnumMismatch:
        return "Instance value does not match schema enum";
    case ValidationErrorCode::MinimumViolation:
        return "Numeric value is below schema minimum";
    case ValidationErrorCode::MaximumViolation:
        return "Numeric value exceeds schema maximum";
    case ValidationErrorCode::MinLengthViolation:
        return "String length is below schema minLength";
    case ValidationErrorCode::MinItemsViolation:
        return "Array length is below schema minItems";
    case ValidationErrorCode::MaxItemsViolation:
        return "Array length exceeds schema maxItems";
    case ValidationErrorCode::AnyOfMismatch:
        return "Instance value did not match any anyOf branch";
    case ValidationErrorCode::MaxDepthExceeded:
        return "Schema validation recursion depth exceeded maximum limit";
    }
    std::unreachable();
}

} // namespace Json
