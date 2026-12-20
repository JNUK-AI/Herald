#pragma once

#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/Types.hpp"

#include <atomic>
#include <cstddef>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Herald {

/// @brief Abstract inference backend corresponding to `ModelRunner` in `model/sysml/HeraldBlocks.sysml` (`REQ-005`, `REQ-006`, `REQ-008`, `REQ-009`).
/// @details Isolates GGUF v3 loading, KV/recurrent state management, and AMD `gfx1200` execution
///          behind a narrow interface so HTTP/JSON/SSE logic remains unit-testable without GPU hardware.
class ModelRunner {
public:
    /// @brief Result emitted by `ModelRunner::generate`.
    struct GenerationOutput {
        std::vector<TokenEvent> events; ///< Ordered token events ending with `isFinal == true`.
        TokenUsage usage; ///< Validated token accounting (`REQ-005`).
    };

    /// @brief Callback invoked for each generated token event during incremental streaming (`REQ-003`).
    /// @details Returns `true` to continue generation or `false` to stop early.
    using TokenCallback = std::function<bool(const TokenEvent&)>;

    /// @brief Virtual destructor for polymorphic cleanup.
    virtual ~ModelRunner() = default;

    /// @brief Attempts to acquire an execution capacity slot (`Dispatch`, `RFC 6585 §4`, `429`).
    /// @return `true` if capacity is available, otherwise `false` (`429 Too Many Requests`).
    /// @throws None (noexcept).
    [[nodiscard]] virtual bool tryAcquireSlot() noexcept = 0;

    /// @brief Releases a previously acquired execution capacity slot.
    /// @throws None (noexcept).
    virtual void releaseSlot() noexcept = 0;

    /// @brief Runs generation for a validated `ChatCompletionRequest` (`Generate`, `REQ-005`, `REQ-006`).
    /// @param[in] request Validated chat completion request.
    /// @return `GenerationOutput` on success, or pre-commit `APIError` (`500`).
    /// @throws std::bad_alloc if allocating token events fails.
    [[nodiscard]] virtual std::expected<GenerationOutput, APIError> generate(
        const ChatCompletionRequest& request) = 0;

    /// @brief Runs incremental token-by-token generation invoking `onToken` as each token arrives (`REQ-003`).
    /// @details Default implementation delegates to `generate()` and replays events to `onToken`.
    ///          Hardware backends override this to stream SSE chunks before generation finishes.
    /// @param[in] request Validated chat completion request.
    /// @param[in] onToken Callback invoked per `TokenEvent` (ending with `isFinal == true`).
    /// @return Validated `TokenUsage` on success, or pre-commit `APIError`.
    /// @throws std::bad_alloc if allocating token events fails.
    [[nodiscard]] virtual std::expected<TokenUsage, APIError> generateStreaming(
        const ChatCompletionRequest& request,
        const TokenCallback& onToken)
    {
        auto out = generate(request);
        if (!out)
            return std::unexpected(out.error());
        if (onToken) {
            for (const auto& ev : out->events) {
                if (!onToken(ev))
                    break;
            }
        }
        return out->usage;
    }
};

/// @brief Deterministic reference `ModelRunner` supporting GGUF v3 metadata inspection (`REQ-005`, `REQ-006`, `REQ-009`).
/// @details Provides deterministic token generation for protocol verification tests, configurable
///          concurrency limiting (`429`), optional simulated pre-commit failure (`500`), and real
///          read-only GGUF v3 file mapping via `lib/gguf`.
class DeterministicModelRunner final : public ModelRunner {
public:
    /// @brief Constructs a `DeterministicModelRunner`.
    /// @param[in] maxConcurrent Maximum simultaneous in-flight requests (`>= 1`).
    /// @param[in] replyText Default deterministic assistant reply text.
    /// @throws std::bad_alloc if copying `replyText` fails.
    explicit DeterministicModelRunner(
        std::size_t maxConcurrent = 4,
        std::string replyText = "Hello from Herald.");

    /// @brief Maps and validates a GGUF v3 model file via `lib/gguf` (`REQ-009`).
    /// @param[in] path Path to a GGUF v3 file (e.g., `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`).
    /// @return Empty expected on success, or `500` `APIError` on load/parse failure.
    /// @throws std::bad_alloc if path or metadata copying fails.
    [[nodiscard]] std::expected<void, APIError> loadGgufMetadata(std::string_view path);

    /// @brief Configures whether `generate()` simulates a pre-commit HTTP `500` failure.
    /// @param[in] shouldFail If `true`, `generate()` returns `500 Internal Server Error`.
    /// @throws None (noexcept).
    void setSimulateFailure(bool shouldFail) noexcept { m_simulateFailure = shouldFail; }

    /// @brief Returns the loaded GGUF architecture string, if a model file was loaded.
    /// @return Architecture name view or `std::nullopt`.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::string_view> loadedArchitecture() const noexcept;

    /// @brief Returns the number of tensors parsed from the loaded GGUF v3 file, or `0`.
    /// @return Tensor count.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t loadedTensorCount() const noexcept;

    /// @brief Attempts to acquire an active request slot (`RFC 6585 §4`).
    /// @return `true` if `m_inFlight < m_maxConcurrent`, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool tryAcquireSlot() noexcept override;

    /// @brief Releases an active request slot.
    /// @throws None (noexcept).
    void releaseSlot() noexcept override;

    /// @brief Deterministically generates token events honoring `maxTokens` and `stop` (`REQ-005`, `REQ-006`).
    /// @param[in] request Validated chat completion request.
    /// @return `GenerationOutput` or `500` `APIError` when failure simulation is enabled.
    /// @throws std::bad_alloc if allocating token events fails.
    [[nodiscard]] std::expected<GenerationOutput, APIError> generate(
        const ChatCompletionRequest& request) override;

private:
    std::size_t m_maxConcurrent { 4 }; ///< Maximum concurrent active requests (`429` bound).
    std::atomic<std::size_t> m_inFlight { 0 }; ///< Currently active request count.
    std::string m_replyText; ///< Deterministic assistant reply string.
    bool m_simulateFailure { false }; ///< When `true`, forces pre-commit `500`.
    std::optional<Gguf::MappedFile> m_mappedFile { }; ///< Optional mapped GGUF v3 file (`REQ-009`).
    std::optional<Gguf::FileView> m_ggufView { }; ///< Parsed GGUF v3 view over `m_mappedFile`.
};

} // namespace Herald
