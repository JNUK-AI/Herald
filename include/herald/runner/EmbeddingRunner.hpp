#pragma once

#include "herald/runner/ModelRunner.hpp"
#include "herald/types/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

namespace herald::runner {

/// @brief Abstract inference backend for `POST /v1/embeddings` (`REQ-025-04`, `REQ-025-05`).
/// @details Isolates GGUF v3 embedding execution and admission control behind a narrow interface
///          so HTTP, schema, and serialisation logic remain testable without model weights.
/// @satisfies REQ-025-04
class EmbeddingRunner {
public:
    /// @brief Result emitted by `EmbeddingRunner::embed`.
    /// @satisfies REQ-025-04
    struct EmbeddingOutput {
        std::vector<std::vector<float>> embeddings; ///< L2-normalised embedding vectors aligned to input order.
        herald::types::EmbeddingUsage usage; ///< Token accounting (`totalTokens == promptTokens`).
    };

    /// @brief Default constructor for polymorphic base `EmbeddingRunner`.
    EmbeddingRunner() = default;
    /// @brief Deleted copy constructor (polymorphic interface).
    EmbeddingRunner(const EmbeddingRunner&) = delete;
    /// @brief Deleted copy assignment operator (polymorphic interface).
    EmbeddingRunner& operator=(const EmbeddingRunner&) = delete;
    /// @brief Deleted move constructor (polymorphic interface).
    EmbeddingRunner(EmbeddingRunner&&) = delete;
    /// @brief Deleted move assignment operator (polymorphic interface).
    EmbeddingRunner& operator=(EmbeddingRunner&&) = delete;
    /// @brief Virtual destructor for polymorphic cleanup.
    virtual ~EmbeddingRunner() = default;

    /// @brief Attempts to acquire an execution capacity slot (`RFC 6585 §4`, `429`).
    /// @return `true` when capacity is available, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual bool tryAcquireSlot() noexcept = 0;

    /// @brief Releases a previously acquired execution capacity slot.
    /// @throws None (noexcept).
    virtual void releaseSlot() noexcept = 0;

    /// @brief Cancels and wakes any callers waiting in the admission queue during shutdown (`REQ-014-01`).
    /// @throws None (noexcept).
    virtual void cancelQueuedSlots() noexcept { }

    /// @brief Returns the full embedding vector dimension emitted when `dimensions` is omitted.
    /// @return Positive embedding hidden dimension.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::size_t embeddingDim() const noexcept = 0;

    /// @brief Returns the maximum accepted token count per input sequence.
    /// @return Positive context token limit.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::size_t maxContextTokens() const noexcept = 0;

    /// @brief Computes L2-normalised embeddings for a validated `EmbeddingRequest` (`REQ-025-04`).
    /// @param[in] request Validated embedding request carrying text or token-ID inputs.
    /// @return `EmbeddingOutput` on success, or pre-commit `APIError` (`400`/`500`).
    /// @throws std::bad_alloc if allocating output vectors fails.
    [[nodiscard]] virtual std::expected<EmbeddingOutput, herald::types::APIError> embed(
        const herald::types::EmbeddingRequest& request) = 0;
};

/// @brief Deterministic reference `EmbeddingRunner` for protocol and schema verification (`REQ-025-04`).
/// @details Produces repeatable unit-norm vectors derived from input bytes or token IDs, honours
///          Matryoshka `dimensions` truncation before L2 re-normalisation, enforces bounds, and
///          supports admission-queue saturation (`429`) and simulated failures (`500`).
/// @satisfies REQ-025-04
class DeterministicEmbeddingRunner final : public EmbeddingRunner {
public:
    /// @brief Constructs a `DeterministicEmbeddingRunner`.
    /// @param[in] dim Full output embedding width (`>= 1`).
    /// @param[in] maxContext Maximum tokens permitted per sequence (`>= 1`).
    /// @param[in] vocabSize Upper exclusive bound for token IDs (`>= 1`).
    /// @param[in] maxConcurrent Maximum simultaneous in-flight requests (`>= 1`).
    /// @throws std::bad_alloc if reserving queue storage fails.
    explicit DeterministicEmbeddingRunner(
        std::size_t dim           = 8,
        std::size_t maxContext    = 512,
        std::size_t vocabSize     = 1024,
        std::size_t maxConcurrent = 4);

    /// @brief Wakes queued waiters before destruction (`REQ-014-01`).
    /// @throws None (noexcept).
    ~DeterministicEmbeddingRunner() noexcept override;

    /// @brief Deleted copy constructor (owns admission mutex and condition variable).
    DeterministicEmbeddingRunner(const DeterministicEmbeddingRunner&) = delete;
    /// @brief Deleted copy assignment operator (owns admission mutex and condition variable).
    DeterministicEmbeddingRunner& operator=(const DeterministicEmbeddingRunner&) = delete;
    /// @brief Deleted move constructor (owns admission mutex and condition variable).
    DeterministicEmbeddingRunner(DeterministicEmbeddingRunner&&) = delete;
    /// @brief Deleted move assignment operator (owns admission mutex and condition variable).
    DeterministicEmbeddingRunner& operator=(DeterministicEmbeddingRunner&&) = delete;

    /// @brief Enables or disables simulated pre-commit HTTP `500` failures.
    /// @param[in] shouldFail When `true`, `embed()` returns `500 Internal Server Error`.
    /// @throws None (noexcept).
    void setSimulateFailure(bool shouldFail) noexcept { m_simulateFailure = shouldFail; }

    /// @copydoc EmbeddingRunner::tryAcquireSlot
    [[nodiscard]] bool tryAcquireSlot() noexcept override;

    /// @copydoc EmbeddingRunner::releaseSlot
    void releaseSlot() noexcept override;

    /// @copydoc EmbeddingRunner::cancelQueuedSlots
    void cancelQueuedSlots() noexcept override;

    /// @copydoc EmbeddingRunner::embeddingDim
    [[nodiscard]] std::size_t embeddingDim() const noexcept override { return m_dim; }

    /// @copydoc EmbeddingRunner::maxContextTokens
    [[nodiscard]] std::size_t maxContextTokens() const noexcept override { return m_maxContext; }

    /// @copydoc EmbeddingRunner::embed
    [[nodiscard]] std::expected<EmbeddingOutput, herald::types::APIError> embed(
        const herald::types::EmbeddingRequest& request) override;

private:
    std::size_t m_dim { 8 }; ///< Full output embedding dimension.
    std::size_t m_maxContext { 512 }; ///< Maximum token count per input sequence.
    std::size_t m_vocabSize { 1024 }; ///< Exclusive token ID upper bound.
    AdmissionQueue m_admission; ///< Bounded FIFO request admission queue.
    bool m_simulateFailure { false }; ///< Forces pre-commit `500` when `true`.
};

} // namespace herald::runner
