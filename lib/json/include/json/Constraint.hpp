#pragma once

// REQ-007, REQ-010, REQ-011, REQ-015 / JSON-005.
#include "json/Value.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace Json {

/// @brief Recoverable compilation error codes returned by `JsonConstraint::fromSchema` (`REQ-015`, `JSON-005`).
enum class ConstraintErrorCode : std::uint8_t {
    InvalidSchema, ///< Schema contains malformed keywords, bounds, types, or references.
    UnsupportedSchema, ///< Schema exceeds bounded compilation limits (e.g., closed object > 64 properties).
    MaxDepthExceeded ///< Schema nesting or `$ref` expansion exceeded `maxDepth`.
};

/// @brief Diagnostic describing why a JSON Schema failed to compile into a `JsonConstraint` (`JSON-005`).
struct ConstraintError {
    ConstraintErrorCode code { ConstraintErrorCode::InvalidSchema }; ///< Category of compilation error.
    std::string detail; ///< Human-readable diagnostic explanation.
};

/// @brief Converts a `ConstraintErrorCode` enumerator to a human-readable string.
/// @details Uses an exhaustive `switch` without `default:` (`-Werror=switch`, `ISO/IEC 14882:2024`).
/// @param[in] code Error code to describe.
/// @return Static string view describing the compilation error.
/// @throws None (noexcept).
[[nodiscard]] std::string_view describeConstraintError(ConstraintErrorCode code) noexcept;

/// @brief Byte-level incremental RFC 8259 and Draft-07 schema pushdown automaton (`REQ-015`, `JSON-005`).
/// @details Maintains a bounded set of deterministic PDA branches compiled from a JSON Schema
///          Draft-07 document. Supports token-level constrained decoding via `canFeed()`, `feed()`,
///          `isComplete()`, and O(1) first-byte pruning via `allowedFirstBytes()`.
///          Pure C++23 with zero third-party or Herald back-dependencies (`REQ-007`, `REQ-010`).
class JsonConstraint {
public:
    /// @brief Default maximum nesting depth permitted during compilation and decoding.
    static constexpr std::size_t defaultMaxDepth = 32;

    /// @brief Constructs a constraint matching any valid RFC 8259 JSON object (`{ ... }`).
    /// @param[in] maxDepth Maximum nesting depth permitted during decoding.
    /// @return Compiled `JsonConstraint` anchored at an open JSON object root.
    /// @throws std::bad_alloc if internal tables fail to allocate.
    [[nodiscard]] static JsonConstraint jsonObject(std::size_t maxDepth = defaultMaxDepth);

    /// @brief Compiles a Draft-07 JSON Schema into a `JsonConstraint` (`REQ-015`, `JSON-005`).
    /// @details Supports `type`, `properties`, `required`, `additionalProperties`, `items`,
    ///          `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum`, `const`,
    ///          `enum`, `anyOf`, `oneOf`, and local `$defs`/`definitions` `$ref` resolution.
    /// @param[in] schema Parsed JSON Schema Draft-07 object.
    /// @param[in] maxDepth Maximum nesting and `$ref` recursion depth.
    /// @return Compiled `JsonConstraint`, or `ConstraintError` if invalid or unsupported.
    /// @throws std::bad_alloc if allocating compiled schema nodes fails.
    [[nodiscard]] static std::expected<JsonConstraint, ConstraintError> fromSchema(
        const Value& schema,
        std::size_t maxDepth = defaultMaxDepth);

    /// @brief Reports whether feeding `bytes` leaves at least one live PDA branch without mutating state.
    /// @param[in] bytes Candidate UTF-8 byte sequence (e.g., decoded token text).
    /// @return `true` if `bytes` is a valid continuation prefix, otherwise `false`.
    /// @throws std::bad_alloc if cloning active PDA branches fails.
    [[nodiscard]] bool canFeed(std::string_view bytes) const;

    /// @brief Advances the active PDA state set by `bytes`.
    /// @details If feeding `bytes` would kill every active branch, leaves the constraint state
    ///          unchanged and returns `false`.
    /// @param[in] bytes Accepted UTF-8 byte sequence.
    /// @return `true` if state advanced cleanly, `false` if rejected.
    /// @throws std::bad_alloc if cloning active PDA branches fails.
    [[nodiscard]] bool feed(std::string_view bytes);

    /// @brief Reports whether at least one active branch has completed the root value with empty stack.
    /// @details Used to gate EOS/stop token emission (`EosSoundnessInv` in `JsonConstraint.tla`).
    /// @return `true` if the generated prefix is a complete, schema-conforming JSON document.
    /// @throws None (noexcept).
    [[nodiscard]] bool isComplete() const noexcept;

    /// @brief Computes a 256-bit mask of bytes `b` for which feeding the single byte `b` stays alive.
    /// @details Bit `b` resides at word `b >> 6`, position `b & 63`. Enables fast vocabulary
    ///          pruning before invoking `canFeed()` on full token strings.
    /// @return Four 64-bit words forming the 256-bit allowed-first-byte mask.
    /// @throws std::bad_alloc if probing active PDA branches fails.
    [[nodiscard]] std::array<std::uint64_t, 4> allowedFirstBytes() const;

    /// @brief Resets the constraint back to its initial root state.
    /// @throws std::bad_alloc if restoring initial branch storage fails.
    void reset();

    /// @brief Opaque compiled schema representation owned via `std::shared_ptr`.
    struct CompiledSchema;

    /// @brief Opaque active grammar frame stored on a PDA branch stack.
    struct Frame;

    /// @brief Opaque deterministic PDA branch state.
    struct PdaState;

    /// @brief Destroys the constraint and its active PDA branches.
    /// @throws None (noexcept).
    ~JsonConstraint() noexcept;

    /// @brief Copy-constructs a constraint sharing the immutable compiled schema.
    /// @param[in] other Source constraint to copy.
    /// @throws std::bad_alloc if cloning active PDA branches fails.
    JsonConstraint(const JsonConstraint& other);

    /// @brief Copy-assigns a constraint sharing the immutable compiled schema.
    /// @param[in] other Source constraint to copy.
    /// @return Reference to `*this`.
    /// @throws std::bad_alloc if cloning active PDA branches fails.
    JsonConstraint& operator=(const JsonConstraint& other);

    /// @brief Move-constructs a constraint.
    /// @param[in,out] other Source constraint moved from.
    /// @throws None (noexcept).
    JsonConstraint(JsonConstraint&& other) noexcept;

    /// @brief Move-assigns a constraint.
    /// @param[in,out] other Source constraint moved from.
    /// @return Reference to `*this`.
    /// @throws None (noexcept).
    JsonConstraint& operator=(JsonConstraint&& other) noexcept;

private:
    /// @brief Constructs a constraint from a compiled schema and depth limit.
    /// @param[in] schema Immutable compiled schema graph.
    /// @param[in] maxDepth Maximum runtime nesting depth.
    /// @throws std::bad_alloc if initial state vector allocation fails.
    JsonConstraint(std::shared_ptr<const CompiledSchema> schema, std::size_t maxDepth);

    std::shared_ptr<const CompiledSchema> m_schema; ///< Immutable compiled schema graph.
    std::size_t m_maxDepth { defaultMaxDepth }; ///< Maximum runtime nesting depth.
    std::vector<PdaState> m_states; ///< Active live deterministic PDA branches.
};

} // namespace Json
