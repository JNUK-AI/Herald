// REQ-007, REQ-010, REQ-011, REQ-015 / JSON-005.
#include "json/Constraint.hpp"

#include "json/Serializer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>

namespace Json {

namespace {

    /// @brief Maximum live deterministic PDA branches retained across `anyOf`/`oneOf` forks.
    constexpr std::size_t maxLiveBranches = 16;

    /// @brief Maximum consecutive whitespace bytes permitted between JSON tokens.
    constexpr std::size_t maxConsecutiveWs = 8;

    /// @brief Maximum byte length of a single JSON number token during decoding.
    constexpr std::size_t maxNumberBytes = 32;

    /// @brief Maximum declared properties in a closed object (`additionalProperties: false`).
    constexpr std::size_t maxClosedObjectProps = 64;

    /// @brief Reports whether `ch` is an RFC 8259 §2 insignificant whitespace byte.
    /// @param[in] ch Candidate byte.
    /// @return `true` for space, tab, LF, or CR.
    /// @throws None (noexcept).
    [[nodiscard]] bool isJsonWs(unsigned char ch) noexcept
    {
        return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
    }

    /// @brief Reports whether `ch` is an ASCII decimal digit.
    /// @param[in] ch Candidate byte.
    /// @return `true` for `'0'`..`'9'`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isAsciiDigit(unsigned char ch) noexcept
    {
        return ch >= '0' && ch <= '9';
    }

    /// @brief Reports whether `ch` is an ASCII hexadecimal digit.
    /// @param[in] ch Candidate byte.
    /// @return `true` for `'0'`..`'9'`, `'a'`..`'f'`, `'A'`..`'F'`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isHexDigit(unsigned char ch) noexcept
    {
        return isAsciiDigit(ch) || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
    }

    /// @brief Reports whether `ch` is a valid JSON value terminator delimiter.
    /// @param[in] ch Candidate byte.
    /// @return `true` for `,`, `]`, `}`, or whitespace.
    /// @throws None (noexcept).
    [[nodiscard]] bool isValueTerminator(unsigned char ch) noexcept
    {
        return isJsonWs(ch) || ch == ',' || ch == ']' || ch == '}';
    }

    /// @brief Parses a complete RFC 8259 number literal into a double.
    /// @param[in] text Number literal bytes.
    /// @return Parsed finite double value, or `std::nullopt` on error.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<double> parseNumberValue(std::string_view text) noexcept
    {
        double value = 0.0;
        const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (ec != std::errc { } || ptr != text.data() + text.size() || !std::isfinite(value))
            return std::nullopt;
        return value;
    }

    /// @brief Decodes a JSON string key body (including escape sequences) for property lookup.
    /// @param[in] raw Raw key content bytes inside quotes.
    /// @param[out] out Decoded UTF-8 key string.
    /// @return `true` if decoded cleanly, `false` on malformed escape.
    /// @throws std::bad_alloc if growing `out` fails.
    [[nodiscard]] bool decodeKeyEscapes(std::string_view raw, std::string& out)
    {
        out.clear();
        out.reserve(raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] != '\\') {
                out.push_back(raw[i]);
                continue;
            }
            if (i + 1 >= raw.size())
                return false;
            const char esc = raw[++i];
            switch (esc) {
            case '"':
            case '\\':
            case '/':
                out.push_back(esc);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u':
                if (i + 4 >= raw.size())
                    return false;
                out.append("\\u");
                out.append(raw.substr(i + 1, 4));
                i += 4;
                break;
            default:
                return false;
            }
        }
        return true;
    }

    /// @brief Identifier indexing a compiled `SchemaNode`.
    using NodeId = std::uint32_t;

    /// @brief Sentinel representing an absent `NodeId`.
    constexpr NodeId invalidNode = std::numeric_limits<NodeId>::max();

    /// @brief Production kind of a compiled `SchemaNode`.
    enum class NodeKind : std::uint8_t {
        Any, ///< Any RFC 8259 value (`null`, `bool`, `number`, `string`, `array`, `object`).
        Literals, ///< Exact match against one of `literals` (`const`, `enum`, `null`, `true`/`false`).
        String, ///< RFC 8259 string with optional `minLength`/`maxLength` code-point bounds.
        Number, ///< RFC 8259 number or integer with optional `minimum`/`maximum` bounds.
        Array, ///< RFC 8259 array with item schema and `minItems`/`maxItems` bounds.
        Object, ///< RFC 8259 object with property schemas, `requiredMask`, and `additionalProperties`.
        AnyOf ///< Union branching across `branches` node IDs.
    };

    /// @brief Declared property descriptor stored inside an object `SchemaNode`.
    struct CompiledProperty {
        std::string key; ///< Decoded property name.
        std::string keyJson; ///< Compact JSON-quoted property name literal (e.g., `"name"`).
        NodeId schemaNode { invalidNode }; ///< Schema node validating this property's value.
    };

    /// @brief Immutable compiled node representing one JSON Schema production.
    struct SchemaNode {
        NodeKind kind { NodeKind::Any }; ///< Production kind.
        std::vector<std::string> literals { }; ///< Allowed serialized JSON literals (`Literals`).
        std::size_t minLen { 0 }; ///< Minimum UTF-8 code points (`String`) or items (`Array`).
        std::optional<std::size_t> maxLen { }; ///< Maximum UTF-8 code points (`String`) or items (`Array`).
        bool integerOnly { false }; ///< Forbids `.`, `e`, `E` when `true` (`Number`).
        std::optional<double> minimum { }; ///< Inclusive numeric lower bound (`Number`).
        std::optional<double> maximum { }; ///< Inclusive numeric upper bound (`Number`).
        NodeId itemNode { invalidNode }; ///< Element schema for `Array` (defaults to `Any`).
        std::vector<CompiledProperty> properties { }; ///< Declared object properties (`Object`).
        std::uint64_t requiredMask { 0 }; ///< Bitmask of required properties (`Object`).
        std::uint64_t allPropsMask { 0 }; ///< Bitmask of all declared properties (`Object`).
        bool allowAdditional { true }; ///< Permits undeclared object properties (`Object`).
        NodeId additionalNode { invalidNode }; ///< Schema for undeclared properties (`Object`).
        std::vector<NodeId> branches { }; ///< Alternative node IDs (`AnyOf`).
    };

    /// @brief Compiles a JSON Schema Draft-07 document into an immutable `CompiledSchema`.
    class SchemaCompiler {
    public:
        /// @brief Constructs a compiler rooted at `rootDoc` for resolving local `$ref` targets.
        /// @param[in] rootDoc Top-level schema document.
        /// @param[in] maxDepth Maximum compilation and `$ref` recursion depth.
        /// @throws None (noexcept).
        SchemaCompiler(const Value& rootDoc, std::size_t maxDepth) noexcept
            : m_rootDoc(rootDoc)
            , m_maxDepth(maxDepth)
        {
        }

        /// @brief Compiles `schema` into a node graph and returns the root `NodeId`.
        /// @param[in] schema Parsed schema object.
        /// @param[out] out Compiled schema storage.
        /// @return Root node ID on success, or `ConstraintError` on invalid/unsupported schema.
        /// @throws std::bad_alloc if appending nodes fails.
        [[nodiscard]] std::expected<NodeId, ConstraintError> compile(
            const Value& schema,
            std::vector<SchemaNode>& out)
        {
            return compileNode(schema, 0, out);
        }

    private:
        /// @brief Resolves a local `#/$defs/<name>` or `#/definitions/<name>` reference.
        /// @param[in] ref Reference string.
        /// @return Pointer to referenced schema object, or `nullptr` if missing/unsupported.
        /// @throws None (noexcept).
        [[nodiscard]] const Value* resolveLocalRef(std::string_view ref) const noexcept
        {
            constexpr std::string_view defsPrefix = "#/$defs/";
            constexpr std::string_view legacyPrefix = "#/definitions/";
            const Value* container = nullptr;
            std::string_view name;
            if (ref.starts_with(defsPrefix)) {
                container = m_rootDoc.find("$defs");
                name = ref.substr(defsPrefix.size());
            } else if (ref.starts_with(legacyPrefix)) {
                container = m_rootDoc.find("definitions");
                name = ref.substr(legacyPrefix.size());
            } else {
                return nullptr;
            }
            if (!container || !container->isObject() || name.empty())
                return nullptr;
            return container->find(name);
        }

        /// @brief Adds a `SchemaNode` to `out` and returns its `NodeId`.
        /// @param[in] node Node value to store.
        /// @param[out] out Destination node table.
        /// @return Assigned `NodeId`.
        /// @throws std::bad_alloc if vector growth fails.
        [[nodiscard]] static NodeId pushNode(SchemaNode node, std::vector<SchemaNode>& out)
        {
            const auto id = static_cast<NodeId>(out.size());
            out.push_back(std::move(node));
            return id;
        }

        /// @brief Compiles a primitive JSON type name into a `SchemaNode`.
        /// @param[in] typeName One of RFC/Draft-07 type names.
        /// @param[in] schema Full schema object supplying bounds/children.
        /// @param[in] depth Current compilation depth.
        /// @param[out] out Node storage.
        /// @return Compiled `NodeId`, or `ConstraintError`.
        /// @throws std::bad_alloc if vector growth fails.
        [[nodiscard]] std::expected<NodeId, ConstraintError> compileSingleType(
            std::string_view typeName,
            const Value& schema,
            std::size_t depth,
            std::vector<SchemaNode>& out)
        {
            if (typeName == "null") {
                SchemaNode node;
                node.kind = NodeKind::Literals;
                node.literals.emplace_back("null");
                return pushNode(std::move(node), out);
            }
            if (typeName == "boolean") {
                SchemaNode node;
                node.kind = NodeKind::Literals;
                node.literals.emplace_back("true");
                node.literals.emplace_back("false");
                return pushNode(std::move(node), out);
            }
            if (typeName == "string") {
                SchemaNode node;
                node.kind = NodeKind::String;
                if (const auto* minN = schema.find("minLength")) {
                    if (!minN->isInteger() || minN->asNumber() < 0.0)
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "minLength must be a non-negative integer" });
                    node.minLen = static_cast<std::size_t>(minN->asNumber());
                }
                if (const auto* maxN = schema.find("maxLength")) {
                    if (!maxN->isInteger() || maxN->asNumber() < 0.0)
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "maxLength must be a non-negative integer" });
                    node.maxLen = static_cast<std::size_t>(maxN->asNumber());
                }
                if (node.maxLen && node.minLen > *node.maxLen)
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "minLength exceeds maxLength" });
                return pushNode(std::move(node), out);
            }
            if (typeName == "integer" || typeName == "number") {
                SchemaNode node;
                node.kind = NodeKind::Number;
                node.integerOnly = (typeName == "integer");
                if (const auto* minN = schema.find("minimum")) {
                    if (!minN->isNumber() || !std::isfinite(minN->asNumber()))
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "minimum must be a finite number" });
                    node.minimum = minN->asNumber();
                }
                if (const auto* maxN = schema.find("maximum")) {
                    if (!maxN->isNumber() || !std::isfinite(maxN->asNumber()))
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "maximum must be a finite number" });
                    node.maximum = maxN->asNumber();
                }
                if (node.minimum && node.maximum && *node.minimum > *node.maximum)
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "minimum exceeds maximum" });
                return pushNode(std::move(node), out);
            }
            if (typeName == "array") {
                SchemaNode node;
                node.kind = NodeKind::Array;
                if (const auto* minN = schema.find("minItems")) {
                    if (!minN->isInteger() || minN->asNumber() < 0.0)
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "minItems must be a non-negative integer" });
                    node.minLen = static_cast<std::size_t>(minN->asNumber());
                }
                if (const auto* maxN = schema.find("maxItems")) {
                    if (!maxN->isInteger() || maxN->asNumber() < 0.0)
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "maxItems must be a non-negative integer" });
                    node.maxLen = static_cast<std::size_t>(maxN->asNumber());
                }
                if (node.maxLen && node.minLen > *node.maxLen)
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "minItems exceeds maxItems" });
                if (const auto* itemsN = schema.find("items")) {
                    auto compiledItem = compileNode(*itemsN, depth + 1, out);
                    if (!compiledItem)
                        return std::unexpected(compiledItem.error());
                    node.itemNode = *compiledItem;
                } else {
                    node.itemNode = pushNode(SchemaNode { .kind = NodeKind::Any }, out);
                }
                return pushNode(std::move(node), out);
            }
            if (typeName == "object") {
                SchemaNode node;
                node.kind = NodeKind::Object;
                if (const auto* addlN = schema.find("additionalProperties")) {
                    if (addlN->isBool()) {
                        node.allowAdditional = addlN->asBool();
                        if (node.allowAdditional)
                            node.additionalNode = pushNode(SchemaNode { .kind = NodeKind::Any }, out);
                    } else if (addlN->isObject()) {
                        node.allowAdditional = true;
                        auto compiledAddl = compileNode(*addlN, depth + 1, out);
                        if (!compiledAddl)
                            return std::unexpected(compiledAddl.error());
                        node.additionalNode = *compiledAddl;
                    } else {
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "additionalProperties must be boolean or object" });
                    }
                } else {
                    node.allowAdditional = true;
                    node.additionalNode = pushNode(SchemaNode { .kind = NodeKind::Any }, out);
                }

                if (const auto* propsN = schema.find("properties")) {
                    if (!propsN->isObject())
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "properties must be an object" });
                    const auto& obj = propsN->asObject();
                    if (!node.allowAdditional && obj.size() > maxClosedObjectProps)
                        return std::unexpected(ConstraintError { ConstraintErrorCode::UnsupportedSchema, "Closed object exceeds 64 properties limit" });
                    for (const auto& [k, v] : obj) {
                        auto propNode = compileNode(v, depth + 1, out);
                        if (!propNode)
                            return std::unexpected(propNode.error());
                        auto keySer = Json::serialize(Value(k));
                        if (!keySer)
                            return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "Failed to serialize property key" });
                        const std::size_t idx = node.properties.size();
                        if (idx < maxClosedObjectProps)
                            node.allPropsMask |= (std::uint64_t { 1 } << idx);
                        node.properties.push_back(CompiledProperty {
                            .key = k,
                            .keyJson = std::move(*keySer),
                            .schemaNode = *propNode });
                    }
                }

                if (const auto* reqN = schema.find("required")) {
                    if (!reqN->isArray())
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "required must be an array" });
                    for (const auto& entry : reqN->asArray()) {
                        if (!entry.isString())
                            return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "required entries must be strings" });
                        const std::string& reqKey = entry.asString();
                        std::size_t foundIdx = node.properties.size();
                        for (std::size_t i = 0; i < node.properties.size(); ++i) {
                            if (node.properties[i].key == reqKey) {
                                foundIdx = i;
                                break;
                            }
                        }
                        if (foundIdx == node.properties.size()) {
                            if (!node.allowAdditional)
                                return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "required property '" + reqKey + "' missing with additionalProperties: false" });
                            continue;
                        }
                        if (foundIdx < maxClosedObjectProps)
                            node.requiredMask |= (std::uint64_t { 1 } << foundIdx);
                    }
                }
                return pushNode(std::move(node), out);
            }
            return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "Unknown schema type '" + std::string(typeName) + "'" });
        }

        /// @brief Compiles an arbitrary schema object recursively with cycle/depth checks.
        /// @param[in] schema Parsed schema value.
        /// @param[in] depth Current nesting depth.
        /// @param[out] out Compiled node table.
        /// @return Assigned `NodeId`, or `ConstraintError`.
        /// @throws std::bad_alloc if vector growth fails.
        [[nodiscard]] std::expected<NodeId, ConstraintError> compileNode(
            const Value& schema,
            std::size_t depth,
            std::vector<SchemaNode>& out)
        {
            if (depth > m_maxDepth)
                return std::unexpected(ConstraintError { ConstraintErrorCode::MaxDepthExceeded, "Schema nesting or $ref depth exceeded limit" });
            if (!schema.isObject())
                return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "Schema must be a JSON object" });

            if (const auto* refN = schema.find("$ref")) {
                if (!refN->isString())
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "$ref must be a string" });
                const std::string& refStr = refN->asString();
                if (auto it = m_refCache.find(refStr); it != m_refCache.end())
                    return it->second;
                const Value* target = resolveLocalRef(refStr);
                if (!target)
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "Unresolved local $ref '" + refStr + "'" });
                // Guard cyclic $ref by reserving a placeholder slot before recursing.
                const NodeId placeholder = pushNode(SchemaNode { .kind = NodeKind::Any }, out);
                m_refCache.emplace(refStr, placeholder);
                auto compiled = compileNode(*target, depth + 1, out);
                if (!compiled)
                    return std::unexpected(compiled.error());
                out[placeholder] = out[*compiled];
                return placeholder;
            }

            if (const auto* constN = schema.find("const")) {
                auto ser = Json::serialize(*constN);
                if (!ser)
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "Failed to serialize const value" });
                SchemaNode node;
                node.kind = NodeKind::Literals;
                node.literals.push_back(std::move(*ser));
                return pushNode(std::move(node), out);
            }

            if (const auto* enumN = schema.find("enum")) {
                if (!enumN->isArray() || enumN->asArray().empty())
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "enum must be a non-empty array" });
                SchemaNode node;
                node.kind = NodeKind::Literals;
                for (const auto& entry : enumN->asArray()) {
                    auto ser = Json::serialize(entry);
                    if (!ser)
                        return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "Failed to serialize enum value" });
                    node.literals.push_back(std::move(*ser));
                }
                return pushNode(std::move(node), out);
            }

            const Value* unionN = schema.find("anyOf");
            if (!unionN)
                unionN = schema.find("oneOf");
            if (unionN) {
                if (!unionN->isArray() || unionN->asArray().empty())
                    return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "anyOf/oneOf must be a non-empty array" });
                SchemaNode node;
                node.kind = NodeKind::AnyOf;
                for (const auto& branch : unionN->asArray()) {
                    auto compiledBranch = compileNode(branch, depth + 1, out);
                    if (!compiledBranch)
                        return std::unexpected(compiledBranch.error());
                    node.branches.push_back(*compiledBranch);
                }
                return pushNode(std::move(node), out);
            }

            if (const auto* typeN = schema.find("type")) {
                if (typeN->isString())
                    return compileSingleType(typeN->asString(), schema, depth, out);
                if (typeN->isArray() && !typeN->asArray().empty()) {
                    SchemaNode unionNode;
                    unionNode.kind = NodeKind::AnyOf;
                    for (const auto& tEntry : typeN->asArray()) {
                        if (!tEntry.isString())
                            return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "type array entries must be strings" });
                        auto compiledType = compileSingleType(tEntry.asString(), schema, depth, out);
                        if (!compiledType)
                            return std::unexpected(compiledType.error());
                        unionNode.branches.push_back(*compiledType);
                    }
                    return pushNode(std::move(unionNode), out);
                }
                return std::unexpected(ConstraintError { ConstraintErrorCode::InvalidSchema, "type must be a string or non-empty string array" });
            }

            if (schema.find("properties") || schema.find("required") || schema.find("additionalProperties"))
                return compileSingleType("object", schema, depth, out);
            if (schema.find("items") || schema.find("minItems") || schema.find("maxItems"))
                return compileSingleType("array", schema, depth, out);

            return pushNode(SchemaNode { .kind = NodeKind::Any }, out);
        }

        const Value& m_rootDoc; ///< Root document for local `$ref` lookup.
        std::size_t m_maxDepth { 32 }; ///< Maximum compilation depth.
        std::unordered_map<std::string, NodeId> m_refCache; ///< Resolved local `$ref` cache.
    };

    /// @brief Sub-state of a string frame tracking UTF-8 and escape sequences.
    enum class StrPhase : std::uint8_t {
        ExpectOpen, ///< Waiting for opening `"`.
        Body, ///< Inside string content.
        Escape, ///< Immediately after `\`.
        UnicodeHex ///< Reading 4 hexadecimal digits after `\u`.
    };

    /// @brief Sub-state of a number frame following RFC 8259 §6.
    enum class NumPhase : std::uint8_t {
        Start, ///< Initial byte (`-`, `0`, or `1`..`9`).
        AfterMinus, ///< After leading `-` (`0` or `1`..`9`).
        Zero, ///< After leading `0` (cannot take more integer digits).
        IntDigits, ///< Reading integer digits.
        Dot, ///< Immediately after `.` (must read digit).
        FracDigits, ///< Reading fractional digits.
        ExpSign, ///< Immediately after `e`/`E` (optional sign or digit).
        ExpFirstDigit, ///< Immediately after exponent sign (must read digit).
        ExpDigits ///< Reading exponent digits.
    };

    /// @brief Sub-state of an array frame.
    enum class ArrPhase : std::uint8_t {
        ExpectOpen, ///< Waiting for `[`.
        FirstOrClose, ///< Waiting for first element or `]`.
        AfterItem, ///< Waiting for `,` or `]`.
        ExpectItem ///< Immediately after `,`; must start next element.
    };

    /// @brief Sub-state of an object frame.
    enum class ObjPhase : std::uint8_t {
        ExpectOpen, ///< Waiting for `{`.
        FirstOrClose, ///< Waiting for first key or `}`.
        AfterValue, ///< Waiting for `,` or `}`.
        ExpectKey, ///< Immediately after `,`; must start next key.
        KeyLiteral, ///< Matching a declared property key literal byte-by-byte.
        KeyBodyStr, ///< Inside an arbitrary key string.
        KeyEscape, ///< Escape inside an arbitrary key string.
        KeyUnicodeHex, ///< `\uXXXX` inside an arbitrary key string.
        ExpectColon, ///< Waiting for `:` after key.
        ExpectValue ///< Waiting for value start after `:`.
    };

    /// @brief Frame kind stored on a deterministic PDA branch stack.
    enum class FrameKind : std::uint8_t {
        Any, ///< Dispatching any RFC 8259 value.
        Literal, ///< Matching one of `node.literals`.
        String, ///< Matching a JSON string.
        Number, ///< Matching a JSON number or integer.
        Array, ///< Matching a JSON array.
        Object ///< Matching a JSON object.
    };

} // namespace

/// @brief Immutable compiled schema graph owned by `JsonConstraint`.
struct JsonConstraint::CompiledSchema {
    std::vector<SchemaNode> nodes; ///< Flat node table indexed by `NodeId`.
    NodeId rootNode { 0 }; ///< Root schema production node ID.
};

/// @brief Active grammar frame on a PDA branch stack.
struct JsonConstraint::Frame {
    FrameKind kind { FrameKind::Any }; ///< Frame production kind.
    NodeId nodeId { invalidNode }; ///< Associated compiled `SchemaNode` ID (`invalidNode` for generic `Any`).
    std::size_t pos { 0 }; ///< Byte offset for `Literal` or `KeyLiteral`.
    std::uint64_t litMask { 0 }; ///< Candidate mask for `Literal` or declared property key match.
    std::string keyBuf { }; ///< Accumulated raw key bytes for open objects or matched literal text.
    std::uint32_t codePoints { 0 }; ///< Decoded code-point count for `String`.
    std::uint8_t utf8Rem { 0 }; ///< Remaining UTF-8 continuation bytes expected.
    std::uint8_t hexRem { 0 }; ///< Remaining `\uXXXX` hex digits expected.
    StrPhase strPhase { StrPhase::ExpectOpen }; ///< Active sub-state for `String`.
    NumPhase numPhase { NumPhase::Start }; ///< Active sub-state for `Number`.
    std::string numBuf { }; ///< Accumulated number bytes for bounds checking.
    ArrPhase arrPhase { ArrPhase::ExpectOpen }; ///< Active sub-state for `Array`.
    std::size_t itemCount { 0 }; ///< Emitted item count for `Array`.
    ObjPhase objPhase { ObjPhase::ExpectOpen }; ///< Active sub-state for `Object`.
    std::uint64_t seenMask { 0 }; ///< Bitmask of emitted declared properties for `Object`.
    std::size_t activePropIdx { 0 }; ///< Property index selected for the current object value.
};

/// @brief Single deterministic PDA branch state.
struct JsonConstraint::PdaState {
    std::vector<Frame> stack; ///< Active frame stack (back is top of stack).
    std::uint8_t wsCount { 0 }; ///< Consecutive insignificant whitespace bytes emitted.
    bool done { false }; ///< `true` once the root value completed with an empty stack.
};

namespace {

    /// @brief Creates an initial frame for a compiled `SchemaNode` (or generic `Any`).
    /// @param[in] nodeId Node ID to instantiate.
    /// @param[in] schema Compiled schema graph.
    /// @param[out] outStates Destination branch list expanded on `AnyOf`.
    /// @param[in] base Base state to clone for `AnyOf` branches.
    /// @throws std::bad_alloc if cloning branches fails.
    void pushNodeStates(
        NodeId nodeId,
        const JsonConstraint::CompiledSchema& schema,
        const std::vector<JsonConstraint::Frame>& prefixStack,
        std::uint8_t wsCount,
        std::size_t maxDepth,
        std::vector<JsonConstraint::PdaState>& outStates);

    /// @brief Reports whether a `Number` prefix still permits at least one valid number in `[min, max]`.
    /// @param[in] buf Current number prefix bytes.
    /// @param[in] node Compiled number schema node.
    /// @return `true` if valid continuation may exist, `false` to prune.
    /// @throws None (noexcept).
    [[nodiscard]] bool isNumberPrefixFeasible(std::string_view buf, const SchemaNode& node) noexcept
    {
        if (buf.empty())
            return true;
        const bool isNeg = (buf.front() == '-');
        if (isNeg && node.minimum && *node.minimum >= 0.0)
            return false;
        if (!isNeg && node.maximum && *node.maximum < 0.0)
            return false;

        // Check only when there is no exponent/dot yet for exact monotonic integer prefix bounds.
        if (buf.find_first_of(".eE") != std::string_view::npos)
            return true;
        if (buf == "-")
            return true;

        if (const auto val = parseNumberValue(buf)) {
            if (!isNeg && node.maximum && *val > *node.maximum)
                return false;
            if (isNeg && node.minimum && *val < *node.minimum)
                return false;
        }
        return true;
    }

    /// @brief Checks whether a finished `Number` literal satisfies schema bounds.
    /// @param[in] frame Completed number frame.
    /// @param[in] node Compiled number schema node.
    /// @return `true` if syntactically complete and within `[minimum, maximum]`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isNumberComplete(const JsonConstraint::Frame& frame, const SchemaNode& node) noexcept
    {
        if (frame.numPhase != NumPhase::Zero && frame.numPhase != NumPhase::IntDigits
            && frame.numPhase != NumPhase::FracDigits && frame.numPhase != NumPhase::ExpDigits) {
            return false;
        }
        const auto val = parseNumberValue(frame.numBuf);
        if (!val)
            return false;
        if (node.minimum && *val < *node.minimum)
            return false;
        if (node.maximum && *val > *node.maximum)
            return false;
        return true;
    }

    /// @brief Marks `state` complete if its stack is now empty, popping any finished container frames.
    /// @param[in,out] state PDA branch whose top frame just finished.
    /// @throws None (noexcept).
    void finishTopFrame(JsonConstraint::PdaState& state) noexcept
    {
        state.stack.pop_back();
        if (state.stack.empty()) {
            state.done = true;
            return;
        }
        auto& parent = state.stack.back();
        if (parent.kind == FrameKind::Array) {
            ++parent.itemCount;
            parent.arrPhase = ArrPhase::AfterItem;
        } else if (parent.kind == FrameKind::Object) {
            parent.objPhase = ObjPhase::AfterValue;
        }
    }

    /// @brief Advances a single byte through `state` and pushes all surviving successor states into `nextOut`.
    /// @param[in] state Current PDA branch.
    /// @param[in] schema Compiled schema graph.
    /// @param[in] maxDepth Maximum allowed runtime stack depth.
    /// @param[in] byte Input byte to consume.
    /// @param[out] nextOut Surviving successor states.
    /// @throws std::bad_alloc if appending successor states fails.
    void stepBranchByte(
        const JsonConstraint::PdaState& state,
        const JsonConstraint::CompiledSchema& schema,
        std::size_t maxDepth,
        unsigned char byte,
        std::vector<JsonConstraint::PdaState>& nextOut)
    {
        if (nextOut.size() >= maxLiveBranches)
            return;

        if (state.done) {
            if (isJsonWs(byte) && state.wsCount < maxConsecutiveWs) {
                auto copy = state;
                ++copy.wsCount;
                nextOut.push_back(std::move(copy));
            }
            return;
        }
        if (state.stack.empty())
            return;

        const auto& top = state.stack.back();

        // Handle leading whitespace before any value token starts.
        const bool expectingValueStart = (top.kind == FrameKind::Any)
            || (top.kind == FrameKind::Literal && top.pos == 0)
            || (top.kind == FrameKind::String && top.strPhase == StrPhase::ExpectOpen)
            || (top.kind == FrameKind::Number && top.numPhase == NumPhase::Start)
            || (top.kind == FrameKind::Array && (top.arrPhase == ArrPhase::ExpectOpen || top.arrPhase == ArrPhase::FirstOrClose || top.arrPhase == ArrPhase::AfterItem || top.arrPhase == ArrPhase::ExpectItem))
            || (top.kind == FrameKind::Object && (top.objPhase == ObjPhase::ExpectOpen || top.objPhase == ObjPhase::FirstOrClose || top.objPhase == ObjPhase::AfterValue || top.objPhase == ObjPhase::ExpectKey || top.objPhase == ObjPhase::ExpectColon || top.objPhase == ObjPhase::ExpectValue));

        if (isJsonWs(byte) && expectingValueStart) {
            if (state.wsCount < maxConsecutiveWs) {
                auto copy = state;
                ++copy.wsCount;
                nextOut.push_back(std::move(copy));
            }
            return;
        }

        const SchemaNode* nodePtr = (top.nodeId != invalidNode && top.nodeId < schema.nodes.size())
            ? &schema.nodes[top.nodeId]
            : nullptr;

        switch (top.kind) {
        case FrameKind::Any: {
            auto prefix = state.stack;
            prefix.pop_back();
            JsonConstraint::Frame nextFrame;
            if (byte == '{') {
                nextFrame.kind = FrameKind::Object;
                nextFrame.objPhase = ObjPhase::FirstOrClose;
            } else if (byte == '[') {
                nextFrame.kind = FrameKind::Array;
                nextFrame.arrPhase = ArrPhase::FirstOrClose;
            } else if (byte == '"') {
                nextFrame.kind = FrameKind::String;
                nextFrame.strPhase = StrPhase::Body;
            } else if (byte == 't' || byte == 'f' || byte == 'n') {
                // Delegate directly to a tiny literal check via synthesized state.
                JsonConstraint::PdaState litState;
                litState.stack = std::move(prefix);
                litState.wsCount = 0;
                nextFrame.kind = FrameKind::Literal;
                nextFrame.nodeId = invalidNode;
                nextFrame.pos = 1;
                nextFrame.keyBuf.push_back(static_cast<char>(byte));
                litState.stack.push_back(std::move(nextFrame));
                nextOut.push_back(std::move(litState));
                return;
            } else if (byte == '-' || isAsciiDigit(byte)) {
                nextFrame.kind = FrameKind::Number;
                nextFrame.numBuf.push_back(static_cast<char>(byte));
                nextFrame.numPhase = (byte == '-') ? NumPhase::AfterMinus : (byte == '0' ? NumPhase::Zero : NumPhase::IntDigits);
            } else {
                return;
            }
            if (prefix.size() >= maxDepth)
                return;
            JsonConstraint::PdaState copy;
            copy.stack = std::move(prefix);
            copy.wsCount = 0;
            copy.stack.push_back(std::move(nextFrame));
            nextOut.push_back(std::move(copy));
            return;
        }

        case FrameKind::Literal: {
            // Generic Any literal (null / true / false).
            if (!nodePtr) {
                static constexpr std::array<std::string_view, 3> kAnyLits { "null", "true", "false" };
                for (std::string_view lit : kAnyLits) {
                    if (lit.size() > top.pos && lit.starts_with(top.keyBuf)
                        && static_cast<unsigned char>(lit[top.pos]) == byte) {
                        auto copy = state;
                        copy.wsCount = 0;
                        copy.stack.back().keyBuf.push_back(static_cast<char>(byte));
                        copy.stack.back().pos = top.pos + 1;
                        if (copy.stack.back().pos == lit.size())
                            finishTopFrame(copy);
                        nextOut.push_back(std::move(copy));
                        return;
                    }
                }
                return;
            }
            std::uint64_t nextMask = 0;
            bool completed = false;
            const std::size_t count = std::min<std::size_t>(nodePtr->literals.size(), 64);
            for (std::size_t i = 0; i < count; ++i) {
                const bool active = (top.pos == 0) || ((top.litMask & (std::uint64_t { 1 } << i)) != 0);
                if (!active)
                    continue;
                const auto& lit = nodePtr->literals[i];
                if (top.pos < lit.size() && static_cast<unsigned char>(lit[top.pos]) == byte) {
                    if (top.pos + 1 == lit.size())
                        completed = true;
                    else
                        nextMask |= (std::uint64_t { 1 } << i);
                }
            }
            if (completed) {
                auto copy = state;
                copy.wsCount = 0;
                finishTopFrame(copy);
                nextOut.push_back(std::move(copy));
            } else if (nextMask != 0) {
                auto copy = state;
                copy.wsCount = 0;
                copy.stack.back().pos = top.pos + 1;
                copy.stack.back().litMask = nextMask;
                nextOut.push_back(std::move(copy));
            }
            return;
        }

        case FrameKind::String: {
            const std::size_t minLen = nodePtr ? nodePtr->minLen : 0;
            const std::optional<std::size_t> maxLen = nodePtr ? nodePtr->maxLen : std::nullopt;
            if (top.strPhase == StrPhase::ExpectOpen) {
                if (byte != '"')
                    return;
                auto copy = state;
                copy.wsCount = 0;
                copy.stack.back().strPhase = StrPhase::Body;
                nextOut.push_back(std::move(copy));
                return;
            }
            if (top.strPhase == StrPhase::Escape) {
                if (byte == 'u') {
                    auto copy = state;
                    copy.stack.back().strPhase = StrPhase::UnicodeHex;
                    copy.stack.back().hexRem = 4;
                    nextOut.push_back(std::move(copy));
                    return;
                }
                if (byte == '"' || byte == '\\' || byte == '/' || byte == 'b'
                    || byte == 'f' || byte == 'n' || byte == 'r' || byte == 't') {
                    auto copy = state;
                    copy.stack.back().strPhase = StrPhase::Body;
                    ++copy.stack.back().codePoints;
                    nextOut.push_back(std::move(copy));
                }
                return;
            }
            if (top.strPhase == StrPhase::UnicodeHex) {
                if (!isHexDigit(byte))
                    return;
                auto copy = state;
                auto& f = copy.stack.back();
                if (--f.hexRem == 0) {
                    f.strPhase = StrPhase::Body;
                    ++f.codePoints;
                }
                nextOut.push_back(std::move(copy));
                return;
            }
            // Body phase.
            if (top.utf8Rem > 0) {
                if ((byte & 0xC0U) != 0x80U)
                    return;
                auto copy = state;
                if (--copy.stack.back().utf8Rem == 0)
                    ++copy.stack.back().codePoints;
                nextOut.push_back(std::move(copy));
                return;
            }
            if (byte == '"') {
                if (top.codePoints < minLen)
                    return;
                auto copy = state;
                copy.wsCount = 0;
                finishTopFrame(copy);
                nextOut.push_back(std::move(copy));
                return;
            }
            if (maxLen && top.codePoints >= *maxLen)
                return;
            if (byte == '\\') {
                auto copy = state;
                copy.stack.back().strPhase = StrPhase::Escape;
                nextOut.push_back(std::move(copy));
                return;
            }
            if (byte < 0x20U)
                return;
            if (byte < 0x80U) {
                auto copy = state;
                ++copy.stack.back().codePoints;
                nextOut.push_back(std::move(copy));
                return;
            }
            std::uint8_t rem = 0;
            if ((byte & 0xE0U) == 0xC0U && byte >= 0xC2U)
                rem = 1;
            else if ((byte & 0xF0U) == 0xE0U)
                rem = 2;
            else if ((byte & 0xF8U) == 0xF0U && byte <= 0xF4U)
                rem = 3;
            else
                return;
            auto copy = state;
            copy.stack.back().utf8Rem = rem;
            nextOut.push_back(std::move(copy));
            return;
        }

        case FrameKind::Number: {
            const SchemaNode dummyNum { .kind = NodeKind::Number };
            const SchemaNode& numNode = nodePtr ? *nodePtr : dummyNum;

            // A delimiter terminates the number and must be re-consumed by the parent frame.
            if (isValueTerminator(byte)) {
                if (!isNumberComplete(top, numNode))
                    return;
                auto popped = state;
                popped.wsCount = 0;
                finishTopFrame(popped);
                if (isJsonWs(byte)) {
                    nextOut.push_back(std::move(popped));
                    return;
                }
                stepBranchByte(popped, schema, maxDepth, byte, nextOut);
                return;
            }

            if (top.numBuf.size() >= maxNumberBytes)
                return;

            NumPhase nextPhase = top.numPhase;
            switch (top.numPhase) {
            case NumPhase::Start:
                if (byte == '-')
                    nextPhase = NumPhase::AfterMinus;
                else if (byte == '0')
                    nextPhase = NumPhase::Zero;
                else if (byte >= '1' && byte <= '9')
                    nextPhase = NumPhase::IntDigits;
                else
                    return;
                break;
            case NumPhase::AfterMinus:
                if (byte == '0')
                    nextPhase = NumPhase::Zero;
                else if (byte >= '1' && byte <= '9')
                    nextPhase = NumPhase::IntDigits;
                else
                    return;
                break;
            case NumPhase::Zero:
                if (!numNode.integerOnly && byte == '.')
                    nextPhase = NumPhase::Dot;
                else if (!numNode.integerOnly && (byte == 'e' || byte == 'E'))
                    nextPhase = NumPhase::ExpSign;
                else
                    return;
                break;
            case NumPhase::IntDigits:
                if (isAsciiDigit(byte))
                    nextPhase = NumPhase::IntDigits;
                else if (!numNode.integerOnly && byte == '.')
                    nextPhase = NumPhase::Dot;
                else if (!numNode.integerOnly && (byte == 'e' || byte == 'E'))
                    nextPhase = NumPhase::ExpSign;
                else
                    return;
                break;
            case NumPhase::Dot:
                if (isAsciiDigit(byte))
                    nextPhase = NumPhase::FracDigits;
                else
                    return;
                break;
            case NumPhase::FracDigits:
                if (isAsciiDigit(byte))
                    nextPhase = NumPhase::FracDigits;
                else if (byte == 'e' || byte == 'E')
                    nextPhase = NumPhase::ExpSign;
                else
                    return;
                break;
            case NumPhase::ExpSign:
                if (byte == '+' || byte == '-')
                    nextPhase = NumPhase::ExpFirstDigit;
                else if (isAsciiDigit(byte))
                    nextPhase = NumPhase::ExpDigits;
                else
                    return;
                break;
            case NumPhase::ExpFirstDigit:
                if (isAsciiDigit(byte))
                    nextPhase = NumPhase::ExpDigits;
                else
                    return;
                break;
            case NumPhase::ExpDigits:
                if (isAsciiDigit(byte))
                    nextPhase = NumPhase::ExpDigits;
                else
                    return;
                break;
            }

            auto copy = state;
            copy.wsCount = 0;
            copy.stack.back().numPhase = nextPhase;
            copy.stack.back().numBuf.push_back(static_cast<char>(byte));
            if (!isNumberPrefixFeasible(copy.stack.back().numBuf, numNode))
                return;
            if (numNode.integerOnly && nextPhase == NumPhase::Zero && !isNumberComplete(copy.stack.back(), numNode))
                return;
            nextOut.push_back(std::move(copy));
            return;
        }

        case FrameKind::Array: {
            const std::size_t minItems = nodePtr ? nodePtr->minLen : 0;
            const std::optional<std::size_t> maxItems = nodePtr ? nodePtr->maxLen : std::nullopt;
            const NodeId itemNode = nodePtr ? nodePtr->itemNode : invalidNode;
            if (top.arrPhase == ArrPhase::ExpectOpen) {
                if (byte != '[')
                    return;
                auto copy = state;
                copy.wsCount = 0;
                copy.stack.back().arrPhase = ArrPhase::FirstOrClose;
                nextOut.push_back(std::move(copy));
                return;
            }
            if (top.arrPhase == ArrPhase::AfterItem) {
                if (byte == ']') {
                    if (top.itemCount < minItems)
                        return;
                    auto copy = state;
                    copy.wsCount = 0;
                    finishTopFrame(copy);
                    nextOut.push_back(std::move(copy));
                    return;
                }
                if (byte == ',') {
                    if (maxItems && top.itemCount >= *maxItems)
                        return;
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().arrPhase = ArrPhase::ExpectItem;
                    nextOut.push_back(std::move(copy));
                }
                return;
            }
            if (top.arrPhase == ArrPhase::FirstOrClose && byte == ']') {
                if (minItems > 0)
                    return;
                auto copy = state;
                copy.wsCount = 0;
                finishTopFrame(copy);
                nextOut.push_back(std::move(copy));
                return;
            }
            if (maxItems && top.itemCount >= *maxItems)
                return;
            if (state.stack.size() >= maxDepth)
                return;
            std::vector<JsonConstraint::PdaState> spawned;
            pushNodeStates(itemNode, schema, state.stack, 0, maxDepth, spawned);
            for (const auto& s : spawned)
                stepBranchByte(s, schema, maxDepth, byte, nextOut);
            return;
        }

        case FrameKind::Object: {
            const bool allowAddl = nodePtr ? nodePtr->allowAdditional : true;
            const std::uint64_t reqMask = nodePtr ? nodePtr->requiredMask : 0;
            const std::uint64_t allMask = nodePtr ? nodePtr->allPropsMask : 0;
            const bool hasRemainingDeclared = nodePtr && ((top.seenMask & allMask) != allMask);

            switch (top.objPhase) {
            case ObjPhase::ExpectOpen:
                if (byte != '{')
                    return;
                {
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().objPhase = ObjPhase::FirstOrClose;
                    nextOut.push_back(std::move(copy));
                }
                return;

            case ObjPhase::AfterValue:
                if (byte == '}') {
                    if ((top.seenMask & reqMask) != reqMask)
                        return;
                    auto copy = state;
                    copy.wsCount = 0;
                    finishTopFrame(copy);
                    nextOut.push_back(std::move(copy));
                    return;
                }
                if (byte == ',') {
                    if (!allowAddl && !hasRemainingDeclared)
                        return;
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().objPhase = ObjPhase::ExpectKey;
                    nextOut.push_back(std::move(copy));
                }
                return;

            case ObjPhase::FirstOrClose:
                if (byte == '}') {
                    if (reqMask != 0)
                        return;
                    auto copy = state;
                    copy.wsCount = 0;
                    finishTopFrame(copy);
                    nextOut.push_back(std::move(copy));
                    return;
                }
                [[fallthrough]];

            case ObjPhase::ExpectKey:
                if (byte != '"')
                    return;
                if (!allowAddl && nodePtr) {
                    std::uint64_t matchMask = 0;
                    for (std::size_t i = 0; i < nodePtr->properties.size(); ++i) {
                        if ((top.seenMask & (std::uint64_t { 1 } << i)) != 0)
                            continue;
                        if (nodePtr->properties[i].keyJson.size() > 1)
                            matchMask |= (std::uint64_t { 1 } << i);
                    }
                    if (matchMask == 0)
                        return;
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().objPhase = ObjPhase::KeyLiteral;
                    copy.stack.back().pos = 1;
                    copy.stack.back().litMask = matchMask;
                    nextOut.push_back(std::move(copy));
                    return;
                }
                {
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().objPhase = ObjPhase::KeyBodyStr;
                    copy.stack.back().keyBuf.clear();
                    copy.stack.back().utf8Rem = 0;
                    nextOut.push_back(std::move(copy));
                }
                return;

            case ObjPhase::KeyLiteral: {
                if (!nodePtr)
                    return;
                std::uint64_t nextMask = 0;
                std::optional<std::size_t> completedIdx;
                for (std::size_t i = 0; i < nodePtr->properties.size(); ++i) {
                    if ((top.litMask & (std::uint64_t { 1 } << i)) == 0)
                        continue;
                    const auto& keyJson = nodePtr->properties[i].keyJson;
                    if (top.pos < keyJson.size() && static_cast<unsigned char>(keyJson[top.pos]) == byte) {
                        if (top.pos + 1 == keyJson.size())
                            completedIdx = i;
                        else
                            nextMask |= (std::uint64_t { 1 } << i);
                    }
                }
                if (completedIdx) {
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().objPhase = ObjPhase::ExpectColon;
                    copy.stack.back().activePropIdx = *completedIdx;
                    copy.stack.back().seenMask |= (std::uint64_t { 1 } << *completedIdx);
                    nextOut.push_back(std::move(copy));
                } else if (nextMask != 0) {
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().pos = top.pos + 1;
                    copy.stack.back().litMask = nextMask;
                    nextOut.push_back(std::move(copy));
                }
                return;
            }

            case ObjPhase::KeyEscape:
                if (byte == 'u') {
                    auto copy = state;
                    copy.stack.back().keyBuf.push_back('u');
                    copy.stack.back().objPhase = ObjPhase::KeyUnicodeHex;
                    copy.stack.back().hexRem = 4;
                    nextOut.push_back(std::move(copy));
                    return;
                }
                if (byte == '"' || byte == '\\' || byte == '/' || byte == 'b'
                    || byte == 'f' || byte == 'n' || byte == 'r' || byte == 't') {
                    auto copy = state;
                    copy.stack.back().keyBuf.push_back(static_cast<char>(byte));
                    copy.stack.back().objPhase = ObjPhase::KeyBodyStr;
                    nextOut.push_back(std::move(copy));
                }
                return;

            case ObjPhase::KeyUnicodeHex:
                if (!isHexDigit(byte))
                    return;
                {
                    auto copy = state;
                    auto& f = copy.stack.back();
                    f.keyBuf.push_back(static_cast<char>(byte));
                    if (--f.hexRem == 0)
                        f.objPhase = ObjPhase::KeyBodyStr;
                    nextOut.push_back(std::move(copy));
                }
                return;

            case ObjPhase::KeyBodyStr: {
                if (top.utf8Rem > 0) {
                    if ((byte & 0xC0U) != 0x80U)
                        return;
                    auto copy = state;
                    copy.stack.back().keyBuf.push_back(static_cast<char>(byte));
                    --copy.stack.back().utf8Rem;
                    nextOut.push_back(std::move(copy));
                    return;
                }
                if (byte == '"') {
                    std::size_t propIdx = nodePtr ? nodePtr->properties.size() : 0;
                    if (nodePtr && !nodePtr->properties.empty()) {
                        std::string decoded;
                        if (!decodeKeyEscapes(top.keyBuf, decoded))
                            return;
                        for (std::size_t i = 0; i < nodePtr->properties.size(); ++i) {
                            if (nodePtr->properties[i].key == decoded) {
                                if (i < maxClosedObjectProps && (top.seenMask & (std::uint64_t { 1 } << i)) != 0)
                                    return; // Duplicate declared key forbidden.
                                propIdx = i;
                                break;
                            }
                        }
                    }
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().objPhase = ObjPhase::ExpectColon;
                    copy.stack.back().activePropIdx = propIdx;
                    if (nodePtr && propIdx < nodePtr->properties.size() && propIdx < maxClosedObjectProps)
                        copy.stack.back().seenMask |= (std::uint64_t { 1 } << propIdx);
                    nextOut.push_back(std::move(copy));
                    return;
                }
                if (byte == '\\') {
                    auto copy = state;
                    copy.stack.back().keyBuf.push_back('\\');
                    copy.stack.back().objPhase = ObjPhase::KeyEscape;
                    nextOut.push_back(std::move(copy));
                    return;
                }
                if (byte < 0x20U)
                    return;
                if (byte < 0x80U) {
                    auto copy = state;
                    copy.stack.back().keyBuf.push_back(static_cast<char>(byte));
                    nextOut.push_back(std::move(copy));
                    return;
                }
                std::uint8_t rem = 0;
                if ((byte & 0xE0U) == 0xC0U && byte >= 0xC2U)
                    rem = 1;
                else if ((byte & 0xF0U) == 0xE0U)
                    rem = 2;
                else if ((byte & 0xF8U) == 0xF0U && byte <= 0xF4U)
                    rem = 3;
                else
                    return;
                auto copy = state;
                copy.stack.back().keyBuf.push_back(static_cast<char>(byte));
                copy.stack.back().utf8Rem = rem;
                nextOut.push_back(std::move(copy));
                return;
            }

            case ObjPhase::ExpectColon:
                if (byte != ':')
                    return;
                {
                    auto copy = state;
                    copy.wsCount = 0;
                    copy.stack.back().objPhase = ObjPhase::ExpectValue;
                    nextOut.push_back(std::move(copy));
                }
                return;

            case ObjPhase::ExpectValue: {
                if (state.stack.size() >= maxDepth)
                    return;
                NodeId valNode = invalidNode;
                if (nodePtr) {
                    if (top.activePropIdx < nodePtr->properties.size())
                        valNode = nodePtr->properties[top.activePropIdx].schemaNode;
                    else
                        valNode = nodePtr->additionalNode;
                }
                std::vector<JsonConstraint::PdaState> spawned;
                pushNodeStates(valNode, schema, state.stack, 0, maxDepth, spawned);
                for (const auto& s : spawned)
                    stepBranchByte(s, schema, maxDepth, byte, nextOut);
                return;
            }
            }
        }
        }
    }

    void pushNodeStates(
        NodeId nodeId,
        const JsonConstraint::CompiledSchema& schema,
        const std::vector<JsonConstraint::Frame>& prefixStack,
        std::uint8_t wsCount,
        std::size_t maxDepth,
        std::vector<JsonConstraint::PdaState>& outStates)
    {
        if (outStates.size() >= maxLiveBranches || prefixStack.size() >= maxDepth)
            return;
        if (nodeId == invalidNode || nodeId >= schema.nodes.size()) {
            JsonConstraint::PdaState st;
            st.stack = prefixStack;
            st.wsCount = wsCount;
            st.stack.push_back(JsonConstraint::Frame { .kind = FrameKind::Any, .nodeId = invalidNode });
            outStates.push_back(std::move(st));
            return;
        }
        const auto& node = schema.nodes[nodeId];
        switch (node.kind) {
        case NodeKind::AnyOf:
            for (NodeId branchId : node.branches)
                pushNodeStates(branchId, schema, prefixStack, wsCount, maxDepth, outStates);
            return;
        case NodeKind::Any:
            outStates.push_back(JsonConstraint::PdaState {
                .stack = prefixStack,
                .wsCount = wsCount,
                .done = false });
            outStates.back().stack.push_back(JsonConstraint::Frame { .kind = FrameKind::Any, .nodeId = nodeId });
            return;
        case NodeKind::Literals:
            outStates.push_back(JsonConstraint::PdaState {
                .stack = prefixStack,
                .wsCount = wsCount,
                .done = false });
            outStates.back().stack.push_back(JsonConstraint::Frame { .kind = FrameKind::Literal, .nodeId = nodeId });
            return;
        case NodeKind::String:
            outStates.push_back(JsonConstraint::PdaState {
                .stack = prefixStack,
                .wsCount = wsCount,
                .done = false });
            outStates.back().stack.push_back(JsonConstraint::Frame { .kind = FrameKind::String, .nodeId = nodeId });
            return;
        case NodeKind::Number:
            outStates.push_back(JsonConstraint::PdaState {
                .stack = prefixStack,
                .wsCount = wsCount,
                .done = false });
            outStates.back().stack.push_back(JsonConstraint::Frame { .kind = FrameKind::Number, .nodeId = nodeId });
            return;
        case NodeKind::Array:
            outStates.push_back(JsonConstraint::PdaState {
                .stack = prefixStack,
                .wsCount = wsCount,
                .done = false });
            outStates.back().stack.push_back(JsonConstraint::Frame { .kind = FrameKind::Array, .nodeId = nodeId });
            return;
        case NodeKind::Object:
            outStates.push_back(JsonConstraint::PdaState {
                .stack = prefixStack,
                .wsCount = wsCount,
                .done = false });
            outStates.back().stack.push_back(JsonConstraint::Frame { .kind = FrameKind::Object, .nodeId = nodeId });
            return;
        }
    }

} // namespace

std::string_view describeConstraintError(ConstraintErrorCode code) noexcept
{
    switch (code) {
    case ConstraintErrorCode::InvalidSchema:
        return "Invalid JSON Schema definition for constrained decoding";
    case ConstraintErrorCode::UnsupportedSchema:
        return "JSON Schema exceeds bounded constrained decoding limits";
    case ConstraintErrorCode::MaxDepthExceeded:
        return "JSON Schema nesting or $ref depth exceeded limit";
    }
    return "Unknown JSON Schema constraint error";
}

JsonConstraint::JsonConstraint(std::shared_ptr<const CompiledSchema> schema, std::size_t maxDepth)
    : m_schema(std::move(schema))
    , m_maxDepth(std::max<std::size_t>(1, maxDepth))
{
    reset();
}

JsonConstraint::~JsonConstraint() noexcept = default;
JsonConstraint::JsonConstraint(const JsonConstraint&) = default;
JsonConstraint& JsonConstraint::operator=(const JsonConstraint&) = default;
JsonConstraint::JsonConstraint(JsonConstraint&&) noexcept = default;
JsonConstraint& JsonConstraint::operator=(JsonConstraint&&) noexcept = default;

JsonConstraint JsonConstraint::jsonObject(std::size_t maxDepth)
{
    auto compiled = std::make_shared<CompiledSchema>();
    SchemaNode root;
    root.kind = NodeKind::Object;
    root.allowAdditional = true;
    root.additionalNode = invalidNode;
    compiled->rootNode = 0;
    compiled->nodes.push_back(std::move(root));
    return JsonConstraint(std::move(compiled), maxDepth);
}

std::expected<JsonConstraint, ConstraintError> JsonConstraint::fromSchema(
    const Value& schema,
    std::size_t maxDepth)
{
    auto compiled = std::make_shared<CompiledSchema>();
    SchemaCompiler compiler(schema, maxDepth);
    auto rootId = compiler.compile(schema, compiled->nodes);
    if (!rootId)
        return std::unexpected(rootId.error());
    compiled->rootNode = *rootId;
    return JsonConstraint(std::move(compiled), maxDepth);
}

void JsonConstraint::reset()
{
    m_states.clear();
    const std::vector<Frame> empty;
    pushNodeStates(m_schema->rootNode, *m_schema, empty, 0, m_maxDepth, m_states);
}

bool JsonConstraint::canFeed(std::string_view bytes) const
{
    if (bytes.empty())
        return !m_states.empty();
    std::vector<PdaState> current = m_states;
    std::vector<PdaState> next;
    for (const char raw : bytes) {
        next.clear();
        const auto byte = static_cast<unsigned char>(raw);
        for (const auto& st : current) {
            stepBranchByte(st, *m_schema, m_maxDepth, byte, next);
            if (next.size() >= maxLiveBranches)
                break;
        }
        if (next.empty())
            return false;
        current.swap(next);
    }
    return !current.empty();
}

bool JsonConstraint::feed(std::string_view bytes)
{
    if (bytes.empty())
        return !m_states.empty();
    std::vector<PdaState> current = m_states;
    std::vector<PdaState> next;
    for (const char raw : bytes) {
        next.clear();
        const auto byte = static_cast<unsigned char>(raw);
        for (const auto& st : current) {
            stepBranchByte(st, *m_schema, m_maxDepth, byte, next);
            if (next.size() >= maxLiveBranches)
                break;
        }
        if (next.empty())
            return false;
        current.swap(next);
    }
    m_states.swap(current);
    return true;
}

bool JsonConstraint::isComplete() const noexcept
{
    for (const auto& st : m_states) {
        if (st.done)
            return true;
        if (st.stack.size() == 1 && st.stack.back().kind == FrameKind::Number) {
            const auto& f = st.stack.back();
            const SchemaNode dummyNum { .kind = NodeKind::Number };
            const SchemaNode& numNode = (f.nodeId != invalidNode && f.nodeId < m_schema->nodes.size())
                ? m_schema->nodes[f.nodeId]
                : dummyNum;
            if (isNumberComplete(f, numNode))
                return true;
        }
    }
    return false;
}

std::array<std::uint64_t, 4> JsonConstraint::allowedFirstBytes() const
{
    std::array<std::uint64_t, 4> mask { };
    std::vector<PdaState> probe;
    probe.reserve(maxLiveBranches);
    for (std::size_t b = 0; b < 256; ++b) {
        probe.clear();
        const auto byte = static_cast<unsigned char>(b);
        bool ok = false;
        for (const auto& st : m_states) {
            stepBranchByte(st, *m_schema, m_maxDepth, byte, probe);
            if (!probe.empty()) {
                ok = true;
                break;
            }
        }
        if (ok)
            mask[b >> 6] |= (std::uint64_t { 1 } << (b & 63U));
    }
    return mask;
}

} // namespace Json
