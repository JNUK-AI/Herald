#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

/// @brief Reusable, project-agnostic RFC 8259 JSON codec and Draft-07 subset validator.
/// @details Isolated under `lib/json/` per `REQ-010` with zero dependencies on Herald headers
///          and zero third-party C/C++ libraries (`REQ-007`, `ISO/IEC 14882:2024`). Formal model
///          and requirements reside in `lib/json/model/` (`REQ-011`, `JSON-001`..`JSON-004`),
///          scoped strictly to Herald's `REQ-001`, `REQ-002`, `REQ-004`, `REQ-005`, and `REQ-006`.
namespace Json {

/// @brief Discriminant identifying the active alternative held by a `Value` (`JSON-001`).
/// @details Mirrors `JsonTypes::JsonValueKind` in `lib/json/model/JsonModel.sysml` and the
///          value categories defined by `RFC 8259 §3` (`REQ-001`, `REQ-002`, `REQ-004`).
enum class ValueKind : std::uint8_t {
    Null, ///< JSON `null` literal (`RFC 8259 §3`).
    Boolean, ///< JSON `true` or `false` literal (`RFC 8259 §3`).
    Integer, ///< Exact 64-bit signed integer representation (`RFC 8259 §6`).
    Number, ///< IEEE-754 double-precision floating-point number (`RFC 8259 §6`).
    String, ///< UTF-8 string value (`RFC 8259 §7`).
    Array, ///< Ordered sequence of JSON values (`RFC 8259 §5`).
    Object ///< Insertion-ordered sequence of key-value pairs (`RFC 8259 §4`).
};

/// @brief Dynamically typed value representing any RFC 8259 JSON value (`REQ-001`, `JSON-001`).
/// @details Stores values in a `std::variant` with insertion-order-preserving objects so
///          serialization is deterministic (`JSON-002`). Equality implements JSON Schema
///          Draft-07 semantics: numeric `Integer` and `Number` compare by value, `Boolean`
///          never equals numeric values, and `Object` compares as an unordered map.
class Value {
public:
    /// @brief Ordered sequence of JSON values (`RFC 8259 §5`).
    using Array = std::vector<Value>;

    /// @brief Insertion-ordered sequence of member name/value pairs (`RFC 8259 §4`).
    using Object = std::vector<std::pair<std::string, Value>>;

    /// @brief Storage variant backing a JSON `Value`.
    using Storage = std::variant<std::nullptr_t, bool, std::int64_t, double, std::string, Array, Object>;

    /// @brief Constructs a JSON `null` value.
    /// @details Initializes the variant to `std::nullptr_t` (`RFC 8259 §3`).
    /// @throws None (noexcept).
    Value() noexcept = default;

    /// @brief Constructs a JSON `null` value from `std::nullptr_t`.
    /// @details Exists so callers can pass `nullptr` explicitly in initializer lists.
    /// @param[in] value Null literal.
    /// @throws None (noexcept).
    Value(std::nullptr_t value) noexcept;

    /// @brief Constructs a JSON boolean value.
    /// @details Stored distinctly from numeric types so Draft-07 never conflates `bool` with
    ///          `integer` or `number` (`JSON-003`).
    /// @param[in] value Boolean value.
    /// @throws None (noexcept).
    Value(bool value) noexcept;

    /// @brief Constructs a JSON integer value.
    /// @details Preserves exact 64-bit signed precision for token counts and IDs (`REQ-005`).
    /// @param[in] value Signed 64-bit integer.
    /// @throws None (noexcept).
    Value(std::int64_t value) noexcept;

    /// @brief Constructs a JSON floating-point number value.
    /// @details Non-finite values are accepted in memory and rejected at serialization time (`JSON-002`).
    /// @param[in] value IEEE-754 double value.
    /// @throws None (noexcept).
    Value(double value) noexcept;

    /// @brief Constructs a JSON string value by moving a `std::string`.
    /// @details Preserves UTF-8 bytes verbatim (`RFC 8259 §7`).
    /// @param[in] value UTF-8 string value.
    /// @throws None (noexcept).
    Value(std::string value) noexcept;

    /// @brief Constructs a JSON string value from a `std::string_view`.
    /// @details Copies the view contents into internal storage (`RFC 8259 §7`).
    /// @param[in] value UTF-8 string view.
    /// @throws std::bad_alloc if string allocation fails.
    explicit Value(std::string_view value);

    /// @brief Constructs a JSON string value from a null-terminated C string.
    /// @details Copies the characters into internal storage (`RFC 8259 §7`).
    /// @param[in] value Null-terminated UTF-8 string pointer (must not be null).
    /// @throws std::bad_alloc if string allocation fails.
    Value(const char* value);

    /// @brief Constructs a JSON array value by moving an `Array`.
    /// @details Preserves element order (`RFC 8259 §5`).
    /// @param[in] value Array storage to move.
    /// @throws None (noexcept).
    Value(Array value) noexcept;

    /// @brief Constructs a JSON object value by moving an `Object`.
    /// @details Preserves insertion order for deterministic serialization (`RFC 8259 §4`).
    /// @param[in] value Object member storage to move.
    /// @throws None (noexcept).
    Value(Object value) noexcept;

    /// @brief Returns the active `ValueKind` discriminant.
    /// @details Exhaustively maps the variant index to `ValueKind` (`ISO/IEC 14882:2024`).
    /// @return Active `ValueKind`.
    /// @throws None (noexcept).
    [[nodiscard]] ValueKind kind() const noexcept;

    /// @brief Checks whether this value is JSON `null`.
    /// @details Equivalent to `kind() == ValueKind::Null`.
    /// @return `true` if `null`, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isNull() const noexcept;

    /// @brief Checks whether this value is a JSON boolean.
    /// @details Equivalent to `kind() == ValueKind::Boolean`.
    /// @return `true` if boolean, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isBool() const noexcept;

    /// @brief Checks whether this value satisfies Draft-07 `type: "integer"` (`JSON-003`).
    /// @details Returns `true` for `ValueKind::Integer`, or for finite `ValueKind::Number`
    ///          values with zero fractional part (`std::trunc(d) == d`).
    /// @return `true` if integer-valued, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isInteger() const noexcept;

    /// @brief Checks whether this value satisfies Draft-07 `type: "number"` (`JSON-003`).
    /// @details Returns `true` for `Integer` or `Number`, never for `Boolean`.
    /// @return `true` if numeric, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isNumber() const noexcept;

    /// @brief Checks whether this value is a JSON string.
    /// @details Equivalent to `kind() == ValueKind::String`.
    /// @return `true` if string, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isString() const noexcept;

    /// @brief Checks whether this value is a JSON array.
    /// @details Equivalent to `kind() == ValueKind::Array`.
    /// @return `true` if array, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isArray() const noexcept;

    /// @brief Checks whether this value is a JSON object.
    /// @details Equivalent to `kind() == ValueKind::Object`.
    /// @return `true` if object, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isObject() const noexcept;

    /// @brief Returns the stored boolean value.
    /// @details Precondition: `isBool()` is `true`.
    /// @return Stored `bool`.
    /// @throws std::bad_variant_access if not a boolean.
    [[nodiscard]] bool asBool() const;

    /// @brief Returns the stored signed 64-bit integer value.
    /// @details Precondition: `kind() == ValueKind::Integer`.
    /// @return Stored `std::int64_t`.
    /// @throws std::bad_variant_access if not an `Integer`.
    [[nodiscard]] std::int64_t asInt64() const;

    /// @brief Returns the numeric value converted to `double`.
    /// @details Precondition: `isNumber()` is `true`. Works for both `Integer` and `Number`.
    /// @return Numeric value as `double`.
    /// @throws std::bad_variant_access if not numeric.
    [[nodiscard]] double asNumber() const;

    /// @brief Returns a const reference to the stored UTF-8 string.
    /// @details Precondition: `isString()` is `true`.
    /// @return Const reference to the stored `std::string`.
    /// @throws std::bad_variant_access if not a string.
    [[nodiscard]] const std::string& asString() const;

    /// @brief Returns a const reference to the stored array.
    /// @details Precondition: `isArray()` is `true`.
    /// @return Const reference to the stored `Array`.
    /// @throws std::bad_variant_access if not an array.
    [[nodiscard]] const Array& asArray() const;

    /// @brief Returns a const reference to the stored object.
    /// @details Precondition: `isObject()` is `true`.
    /// @return Const reference to the stored `Object`.
    /// @throws std::bad_variant_access if not an object.
    [[nodiscard]] const Object& asObject() const;

    /// @brief Looks up a member by key in a JSON object (`RFC 8259 §4`).
    /// @details Searches in reverse order so the last entry wins if duplicates were constructed.
    ///          Returns `nullptr` if this value is not an object or the key is absent.
    /// @param[in] key Member name to search for.
    /// @return Pointer to the matching `Value`, or `nullptr` if not found.
    /// @throws None (noexcept).
    [[nodiscard]] const Value* find(std::string_view key) const noexcept;

    /// @brief Compares two JSON values using RFC 8259 / JSON Schema Draft-07 equality.
    /// @details `Integer` and `Number` compare numerically (e.g., `1 == 1.0`), `Boolean` never
    ///          equals numeric values, and `Object` compares as an unordered key-value map.
    /// @param[in] lhs Left-hand value.
    /// @param[in] rhs Right-hand value.
    /// @return `true` if equal under Draft-07 semantics, otherwise `false`.
    /// @throws None (noexcept).
    friend bool operator==(const Value& lhs, const Value& rhs) noexcept;

private:
    Storage m_storage { nullptr }; ///< Underlying variant holding the active JSON value.
};

} // namespace Json
