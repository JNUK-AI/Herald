// REQ-001, REQ-002, REQ-004, REQ-005, REQ-006, REQ-007, REQ-010, REQ-011 / JSON-001.
#include "json/Value.hpp"

#include <cmath>
#include <unordered_map>
#include <utility>

namespace Json {

Value::Value(std::nullptr_t value) noexcept
    : m_storage(value)
{
}

Value::Value(bool value) noexcept
    : m_storage(value)
{
}

Value::Value(std::int64_t value) noexcept
    : m_storage(value)
{
}

Value::Value(double value) noexcept
    : m_storage(value)
{
}

Value::Value(std::string value) noexcept
    : m_storage(std::move(value))
{
}

Value::Value(std::string_view value)
    : m_storage(std::string(value))
{
}

Value::Value(const char* value)
    : m_storage(std::string(value))
{
}

Value::Value(Array value) noexcept
    : m_storage(std::move(value))
{
}

Value::Value(Object value) noexcept
    : m_storage(std::move(value))
{
}

ValueKind Value::kind() const noexcept
{
    switch (m_storage.index()) {
    case 0:
        return ValueKind::Null;
    case 1:
        return ValueKind::Boolean;
    case 2:
        return ValueKind::Integer;
    case 3:
        return ValueKind::Number;
    case 4:
        return ValueKind::String;
    case 5:
        return ValueKind::Array;
    case 6:
        return ValueKind::Object;
    default:
        std::unreachable();
    }
}

bool Value::isNull() const noexcept
{
    return std::holds_alternative<std::nullptr_t>(m_storage);
}

bool Value::isBool() const noexcept
{
    return std::holds_alternative<bool>(m_storage);
}

bool Value::isInteger() const noexcept
{
    if (std::holds_alternative<std::int64_t>(m_storage))
        return true;
    if (const auto* num = std::get_if<double>(&m_storage))
        return std::isfinite(*num) && std::trunc(*num) == *num;
    return false;
}

bool Value::isNumber() const noexcept
{
    // Draft-07 §6.1.1: boolean is strictly distinct from numeric types.
    return std::holds_alternative<std::int64_t>(m_storage) || std::holds_alternative<double>(m_storage);
}

bool Value::isString() const noexcept
{
    return std::holds_alternative<std::string>(m_storage);
}

bool Value::isArray() const noexcept
{
    return std::holds_alternative<Array>(m_storage);
}

bool Value::isObject() const noexcept
{
    return std::holds_alternative<Object>(m_storage);
}

bool Value::asBool() const
{
    return std::get<bool>(m_storage);
}

std::int64_t Value::asInt64() const
{
    return std::get<std::int64_t>(m_storage);
}

double Value::asNumber() const
{
    if (const auto* intVal = std::get_if<std::int64_t>(&m_storage))
        return static_cast<double>(*intVal);
    return std::get<double>(m_storage);
}

const std::string& Value::asString() const
{
    return std::get<std::string>(m_storage);
}

const Value::Array& Value::asArray() const
{
    return std::get<Array>(m_storage);
}

const Value::Object& Value::asObject() const
{
    return std::get<Object>(m_storage);
}

const Value* Value::find(std::string_view key) const noexcept
{
    const auto* obj = std::get_if<Object>(&m_storage);
    if (!obj)
        return nullptr;

    // Reverse scan gives last-wins semantics for duplicate keys (RFC 8259 §4).
    for (auto it = obj->rbegin(); it != obj->rend(); ++it) {
        if (it->first == key)
            return &it->second;
    }
    return nullptr;
}

bool operator==(const Value& lhs, const Value& rhs) noexcept
{
    // Draft-07 equality: integers and doubles compare by numeric value; booleans never match numbers.
    if (lhs.isNumber() && rhs.isNumber()) {
        if (lhs.kind() == ValueKind::Integer && rhs.kind() == ValueKind::Integer)
            return lhs.asInt64() == rhs.asInt64();
        return lhs.asNumber() == rhs.asNumber();
    }

    if (lhs.kind() != rhs.kind())
        return false;

    switch (lhs.kind()) {
    case ValueKind::Null:
        return true;
    case ValueKind::Boolean:
        return lhs.asBool() == rhs.asBool();
    case ValueKind::Integer:
        return lhs.asInt64() == rhs.asInt64();
    case ValueKind::Number:
        return lhs.asNumber() == rhs.asNumber();
    case ValueKind::String:
        return lhs.asString() == rhs.asString();
    case ValueKind::Array:
        return lhs.asArray() == rhs.asArray();
    case ValueKind::Object: {
        // RFC 8259 §4: object member order is insignificant for equality; last duplicate wins.
        std::unordered_map<std::string_view, const Value*> leftMap;
        std::unordered_map<std::string_view, const Value*> rightMap;
        for (const auto& [k, v] : lhs.asObject())
            leftMap[k] = &v;
        for (const auto& [k, v] : rhs.asObject())
            rightMap[k] = &v;
        if (leftMap.size() != rightMap.size())
            return false;
        for (const auto& [k, v] : leftMap) {
            const auto it = rightMap.find(k);
            if (it == rightMap.end() || !(*v == *it->second))
                return false;
        }
        return true;
    }
    }
    std::unreachable();
}

} // namespace Json
