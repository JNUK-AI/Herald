#pragma once

#include "json/Constraint.hpp"
#include "json/Schema.hpp"

#include <algorithm>
#include <initializer_list>
#include <string_view>
#include <vector>

namespace herald::protocol {

/// @brief Check the strict subset before the permissive schema compiler runs.
/// @details REQ-015-01 rejects Draft-07 assertions that the grammar would ignore.
/// @satisfies REQ-015-01
class StrictSchema {
public:
    /// @brief Check a closed object root and its nested definitions.
    /// @details REQ-015-01 requires an object even when a union can produce one.
    /// @param[in] schema Candidate root schema.
    /// @return True for supported strict schemas.
    /// @throws std::bad_alloc on validation failure allocation.
    [[nodiscard]] static bool accepts(const json::Value& schema)
    {
        const json::Value* type = schema.find("type");
        if ((type == nullptr) || !type->isString() || (type->asString() != "object")) {
            return false;
        }
        std::vector<const json::Value*> pending { &schema };
        const json::Value* defs = schema.find("$defs");
        if (defs != nullptr) {
            if (!defs->isObject()) {
                return false;
            }
            for (const json::Value::Object::value_type& entry : defs->asObject()) {
                // REQ-015-01. A reference must consume a typed value before another reference.
                if (!entry.second.isObject() || (entry.second.find("type") == nullptr)) {
                    return false;
                }
                pending.push_back(&entry.second);
            }
        }
        while (!pending.empty()) {
            const json::Value* current = pending.back();
            pending.pop_back();
            if (!node(*current, pending, current == &schema)) {
                return false;
            }
        }
        return true;
    }

private:
    /// @brief Restrict assertions to one compiler path per node.
    /// @details REQ-015-01 permits annotations on all Draft-07 nodes.
    /// @param[in] schema Current node.
    /// @param[in] keys Assertions consumed by this path.
    /// @return True if every keyword has a defined meaning.
    /// @throws None (noexcept).
    static bool only(const json::Value& schema, std::initializer_list<std::string_view> keys) noexcept
    {
        for (const auto& [key, value] : schema.asObject()) {
            if ((key == "description") || (key == "title")) {
                if (!value.isString()) {
                    return false;
                }
                continue;
            }
            if ((key != "$defs") && (std::find(keys.begin(), keys.end(), key) == keys.end())) {
                return false;
            }
        }
        return true;
    }

    /// @brief Check the two object member lists.
    /// @details REQ-015-01 requires both lists even for an empty object.
    /// @param[in] props Property map.
    /// @param[in] names Required names.
    /// @return True when both lists have the expected shape.
    /// @throws None (noexcept).
    static bool validLists(const json::Value* props, const json::Value* names) noexcept
    {
        return (props != nullptr) && props->isObject() && (names != nullptr) && names->isArray();
    }

    /// @brief Check a closed object and all required keys.
    /// @details REQ-015-01 excludes missing and duplicate required names.
    /// @param[in] schema Object node.
    /// @param[in,out] pending Child schemas to check.
    /// @return True when each property has a supported schema.
    /// @throws std::bad_alloc on validation failure allocation.
    static bool object(const json::Value& schema, std::vector<const json::Value*>& pending)
    {
        const json::Value* props = schema.find("properties");
        const json::Value* names = schema.find("required");
        const json::Value* extra = schema.find("additionalProperties");
        if ((extra == nullptr) || !extra->isBool() || extra->asBool() || !validLists(props, names)) {
            return false;
        }
        if ((props->asObject().size() > 64) || (names->asArray().size() != props->asObject().size())) {
            return false;
        }
        for (const auto& [key, child] : props->asObject()) {
            const bool listed = std::ranges::any_of(names->asArray(), [&](const json::Value& name) { return name.isString() && (name.asString() == key); });
            pending.push_back(&child);
            if (!listed) {
                return false;
            }
        }
        return only(schema, { "type", "properties", "required", "additionalProperties" });
    }

    /// @brief Identify a base type with an optional null alternative.
    /// @details REQ-015-01 keeps nullable objects subject to closure checks.
    /// @param[in] type Draft-07 type declaration.
    /// @return Base name or an empty view for unsupported unions.
    /// @throws None (noexcept).
    static std::string_view base(const json::Value& type) noexcept
    {
        if (type.isString()) {
            return type.asString();
        }
        if (!type.isArray() || (type.asArray().size() != 2)) {
            return { };
        }
        const json::Value::Array& pair = type.asArray();
        if (!pair[0].isString() || !pair[1].isString()) {
            return { };
        }
        if (pair[0].asString() == "null") {
            return pair[1].asString();
        }
        return pair[1].asString() == "null" ? pair[0].asString() : std::string_view { };
    }

    /// @brief Check scalar alternatives before literal compilation.
    /// @details REQ-015-01 prevents literals from overriding type assertions.
    /// @param[in] schema Literal schema.
    /// @return True if each alternative matches the declared type.
    /// @throws std::bad_alloc on diagnostic allocation.
    static bool literals(const json::Value& schema)
    {
        const json::Value* values = schema.find("enum");
        if (values == nullptr) {
            return only(schema, { "type", "const" }) && json::validate(*schema.find("const"), schema).has_value();
        }
        if (!only(schema, { "type", "enum" }) || !values->isArray() || (values->asArray().size() > 64)) {
            return false;
        }
        return std::ranges::all_of(values->asArray(), [&](const json::Value& value) { return json::validate(value, schema).has_value(); });
    }

    /// @brief Select assertions for a typed node.
    /// @details REQ-015-01 recursively checks array item constraints.
    /// @param[in] schema Typed node.
    /// @param[in,out] pending Child schemas to check.
    /// @return True if the grammar supports the assertions.
    /// @throws std::bad_alloc on diagnostic allocation.
    static bool typed(const json::Value& schema, std::vector<const json::Value*>& pending)
    {
        const std::string_view type = base(*schema.find("type"));
        if (type == "object") {
            return object(schema, pending);
        }
        if (type == "array") {
            const json::Value* items = schema.find("items");
            pending.push_back(items);
            return (items != nullptr) && only(schema, { "type", "items", "minItems", "maxItems" });
        }
        if ((schema.find("const") != nullptr) || (schema.find("enum") != nullptr)) {
            return literals(schema);
        }
        if ((type == "integer") || (type == "number")) {
            return only(schema, { "type", "minimum", "maximum" });
        }
        return !type.empty() && only(schema, { "type" });
    }

    /// @brief Check nested definitions and alternative schemas.
    /// @details REQ-015-01 leaves reference resolution to the bounded Draft-07 compiler.
    /// @param[in] schema Current schema.
    /// @param[in,out] pending Child schemas to check.
    /// @param[in] root Whether definitions may occur here.
    /// @return True for a supported grammar node.
    /// @throws std::bad_alloc on diagnostic allocation.
    static bool node(const json::Value& schema, std::vector<const json::Value*>& pending, bool root)
    {
        if (!schema.isObject() || (!root && (schema.find("$defs") != nullptr))) {
            return false;
        }
        if (schema.find("type") != nullptr) {
            return typed(schema, pending);
        }
        const json::Value* branches = schema.find("anyOf");
        if (branches == nullptr) {
            return (schema.find("$ref") != nullptr) && only(schema, { "$ref" });
        }
        if (!branches->isArray() || !only(schema, { "anyOf" })) {
            return false;
        }
        for (const json::Value& branch : branches->asArray()) {
            pending.push_back(&branch);
        }
        return true;
    }
};

} // namespace herald::protocol
