#pragma once

#include "compute/Backend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/types/Types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace herald::runner {

/// @brief Releases a `compute::Backend` device buffer and resets its handle (`REQ-008`).
/// @details Centralises `compute::Backend::free` so runner translation units avoid repeating
///          the HAL deallocation call across every error path and destructor.
/// @param[in,out] backend Active compute backend owning the buffer.
/// @param[in,out] id Buffer identifier to release; reset to `compute::invalidBufferId`.
/// @throws None (noexcept).
/// @satisfies REQ-008
inline void releaseComputeBuffer(compute::Backend& backend, compute::BufferId& id) noexcept
{
    if (id != compute::invalidBufferId) {
        // misra-cpp23-exempt: MISRA-M23-004 (compute-hal-buffer-free) - compute::Backend HAL virtual method
        (void)backend.free(id);
        id = compute::invalidBufferId;
    }
}

/// @brief Releases a `compute::Backend` device buffer passed by value (`REQ-008`).
/// @param[in,out] backend Active compute backend owning the buffer.
/// @param[in] id Buffer identifier to release if valid.
/// @throws None (noexcept).
/// @satisfies REQ-008
inline void releaseComputeBufferId(compute::Backend& backend, compute::BufferId id) noexcept
{
    compute::BufferId localId = id;
    releaseComputeBuffer(backend, localId);
}

/// @brief Diagnostics snapshot summarizing bounded FIFO admission queue behavior (`REQ-014-01`).
/// @satisfies REQ-014-01
struct AdmissionStats {
    std::uint64_t admittedImmediate { 0 }; ///< Requests admitted without waiting in the FIFO queue.
    std::uint64_t admittedQueued { 0 }; ///< Requests admitted after waiting in the FIFO queue.
    std::uint64_t rejectedQueueFull { 0 }; ///< Requests rejected immediately with `429` (queue full or disabled).
    std::uint64_t rejectedTimeout { 0 }; ///< Requests rejected with `429` after exceeding `queueTimeoutMs`.
    std::uint64_t rejectedShutdown { 0 }; ///< Waiters woken and rejected because the server is shutting down.
    std::size_t inFlight { 0 }; ///< Current number of active execution slots held.
    std::size_t queued { 0 }; ///< Current number of callers waiting in the FIFO queue.
};

/// @brief Lock-free snapshot of runner operational telemetry for `GET /metrics` (`REQ-018-02`).
/// @satisfies REQ-018-02
struct RunnerTelemetry {
    AdmissionStats admission { }; ///< Bounded FIFO admission queue counters (`REQ-014-01`).
    std::uint64_t prefixCacheHits { 0 }; ///< Cumulative prefix cache hits (`REQ-009`).
    std::uint64_t prefixCacheMisses { 0 }; ///< Cumulative prefix cache misses (`REQ-009`).
    std::uint64_t prefixCacheTokensReused { 0 }; ///< Cumulative prompt tokens skipped via prefix cache (`REQ-009`).
    std::size_t prefixCacheEntries { 0 }; ///< Resident prefix snapshots in host memory.
    std::size_t prefixCacheBytes { 0 }; ///< Resident packed bytes in prefix cache.
    std::uint64_t mtpDraftsProposedTotal { 0 }; ///< Cumulative MTP draft tokens proposed (`REQ-009`).
    std::uint64_t mtpDraftsAcceptedTotal { 0 }; ///< Cumulative MTP draft tokens accepted (`REQ-009`).
    std::uint64_t specDraftsProposedTotal { 0 }; ///< Cumulative draftless speculative tokens proposed (`REQ-020-01`).
    std::uint64_t specDraftsAcceptedTotal { 0 }; ///< Cumulative draftless speculative tokens accepted (`REQ-020-01`).
    std::uint64_t specDraftsExaminedTotal { 0 }; ///< Cumulative draftless speculative tokens compared (`REQ-020-01`).
};

/// @brief Diagnostics summarizing MTP speculative draft acceptance for the most recent request (`REQ-009`, `REQ-019-01`).
/// @satisfies REQ-018-02
struct MtpStats {
    std::uint64_t draftsProposed { 0 }; ///< Total speculative draft tokens proposed.
    std::uint64_t draftsAccepted { 0 }; ///< Total speculative draft tokens accepted by the trunk verifier.
};

/// @brief Zero-allocation bounded FIFO slot admission queue (`REQ-004-01`, `REQ-008`, `REQ-014-01`).
/// @details Uses a monotonic ticket sequence and pre-reserved backing storage so `acquire()`
///          performs zero heap allocations and wakes waiters promptly on `release()` or `shutdown()`
///          (`ISO/IEC 14882:2024 [thread.condition]`, `RFC 6585 §4`, `POSIX.1-2024`).
/// @satisfies REQ-014-01
class AdmissionQueue {
public:
    /// @brief Default-constructs an unconfigured admission queue (`configure()` must be called before use).
    /// @throws None (noexcept).
    AdmissionQueue() noexcept = default;

    /// @brief Constructs a bounded FIFO admission queue.
    /// @param[in] maxConcurrent Maximum simultaneous active slots (clamped to `>= 1`).
    /// @param[in] maxQueued Maximum queued waiters before immediate `429` (`0` disables queueing).
    /// @param[in] queueTimeoutMs Maximum wait time in milliseconds (`0` disables waiting).
    /// @throws std::bad_alloc if pre-reserving `m_waitQueue` fails.
    AdmissionQueue(std::size_t maxConcurrent, std::size_t maxQueued, std::uint64_t queueTimeoutMs);

    /// @brief Configures queue concurrency, depth, and wait timeout before serving traffic (`REQ-014-01`).
    /// @param[in] maxConcurrent Maximum simultaneous active slots (clamped to `>= 1`).
    /// @param[in] maxQueued Maximum queued waiters before immediate `429` (`0` disables queueing).
    /// @param[in] queueTimeoutMs Maximum wait time in milliseconds (`0` disables waiting).
    /// @throws std::bad_alloc if pre-reserving `m_waitQueue` fails.
    void configure(std::size_t maxConcurrent, std::size_t maxQueued, std::uint64_t queueTimeoutMs);

    /// @brief Attempts to acquire an execution slot, waiting in FIFO order if queued (`REQ-014-01`).
    /// @return `true` when a slot is acquired, or `false` on full queue, timeout, or shutdown.
    /// @throws None (noexcept).
    [[nodiscard]] bool acquire() noexcept;

    /// @brief Releases one active execution slot and wakes queued waiters (`REQ-014-01`).
    /// @throws None (noexcept).
    void release() noexcept;

    /// @brief Marks the queue as shutting down and wakes all queued waiters immediately (`REQ-014-01`).
    /// @throws None (noexcept).
    void shutdown() noexcept;

    /// @brief Returns a thread-safe snapshot of admission queue counters (`REQ-014-01`).
    /// @return Current `AdmissionStats`.
    /// @throws None (noexcept).
    [[nodiscard]] AdmissionStats stats() const noexcept;

private:
    std::size_t m_maxConcurrent { 1 }; ///< Maximum active slots (`>= 1`).
    std::size_t m_maxQueued { 0 }; ///< Maximum queued waiters (`0` disables queueing).
    std::uint64_t m_queueTimeoutMs { 0 }; ///< Per-waiter timeout in milliseconds.
    mutable std::mutex m_mutex; ///< Guards queue state and statistics.
    std::condition_variable m_cv; ///< Signals slot release or shutdown wakeup.
    std::size_t m_inFlight { 0 }; ///< Currently active slots.
    std::uint64_t m_nextTicket { 1 }; ///< Monotonic FIFO ticket generator.
    std::vector<std::uint64_t> m_waitQueue; ///< Pre-reserved FIFO ticket queue (zero runtime alloc).
    bool m_shuttingDown { false }; ///< Set by `shutdown()` to reject/wake all waiters.
    AdmissionStats m_stats { }; ///< Cumulative admission and rejection counters.
};

/// @brief Abstract inference backend corresponding to `ModelRunner` in `model/sysml/HeraldBlocks.sysml` (`REQ-005-01`, `REQ-006-02`, `REQ-008`, `REQ-009`).
/// @details Isolates GGUF v3 loading, KV/recurrent state management, and AMD `gfx1200` execution
///          behind a narrow interface so HTTP/JSON/SSE logic remains unit-testable without GPU hardware.
/// @satisfies REQ-014-02
class ModelRunner {
public:
    /// @brief Result emitted by `ModelRunner::generate`.
    /// @satisfies REQ-006-02
    struct GenerationOutput {
        std::vector<herald::types::TokenEvent> events; ///< Ordered token events ending with `isFinal == true`.
        herald::types::TokenUsage usage; ///< Validated token accounting (`REQ-005-01`).
    };

    /// @brief Callback invoked for each generated token event during incremental streaming (`REQ-003-01`).
    /// @details Returns `true` to continue generation or `false` to stop early.
    using TokenCallback = std::function<bool(const herald::types::TokenEvent&)>;

    /// @brief Default constructor for polymorphic base `ModelRunner`.
    ModelRunner() = default;
    /// @brief Deleted copy constructor (polymorphic interface).
    ModelRunner(const ModelRunner&) = delete;
    /// @brief Deleted copy assignment operator (polymorphic interface).
    ModelRunner& operator=(const ModelRunner&) = delete;
    /// @brief Deleted move constructor (polymorphic interface).
    ModelRunner(ModelRunner&&) = delete;
    /// @brief Deleted move assignment operator (polymorphic interface).
    ModelRunner& operator=(ModelRunner&&) = delete;
    /// @brief Virtual destructor for polymorphic cleanup.
    virtual ~ModelRunner() = default;

    /// @brief Attempts to acquire an execution capacity slot (`Dispatch`, `RFC 6585 §4`, `429`).
    /// @return `true` if capacity is available, otherwise `false` (`429 Too Many Requests`).
    /// @throws None (noexcept).
    [[nodiscard]] virtual bool tryAcquireSlot() noexcept = 0;

    /// @brief Releases a previously acquired execution capacity slot.
    /// @throws None (noexcept).
    virtual void releaseSlot() noexcept = 0;

    /// @brief Cancels and wakes any callers waiting in the admission queue during shutdown (`REQ-014-01`).
    /// @throws None (noexcept).
    virtual void cancelQueuedSlots() noexcept { }

    /// @brief Returns a lock-free operational telemetry snapshot (`REQ-018-02`).
    /// @return `RunnerTelemetry` counters suitable for Prometheus exposition.
    /// @throws None (noexcept).
    [[nodiscard]] virtual RunnerTelemetry telemetrySnapshot() const noexcept { return { }; }

    /// @brief Runs generation for a validated `ChatCompletionRequest` (`Generate`, `REQ-005-01`, `REQ-006-02`).
    /// @param[in] request Validated chat completion request.
    /// @return `GenerationOutput` on success, or pre-commit `APIError` (`500`).
    /// @throws std::bad_alloc if allocating token events fails.
    [[nodiscard]] virtual std::expected<GenerationOutput, herald::types::APIError> generate(
        const herald::types::ChatCompletionRequest& request) = 0;

    /// @brief Runs incremental token-by-token generation invoking `onToken` as each token arrives (`REQ-003-01`).
    /// @details Default implementation delegates to `generate()` and replays events to `onToken`.
    ///          Hardware backends override this to stream SSE chunks before generation finishes.
    /// @param[in] request Validated chat completion request.
    /// @param[in] onToken Callback invoked per `TokenEvent` (ending with `isFinal == true`).
    /// @return Validated `TokenUsage` on success, or pre-commit `APIError`.
    /// @throws std::bad_alloc if allocating token events fails.
    [[nodiscard]] virtual std::expected<herald::types::TokenUsage, herald::types::APIError> generateStreaming(
        const herald::types::ChatCompletionRequest& request,
        const TokenCallback& onToken)
    {
        std::expected<GenerationOutput, herald::types::APIError> out = generate(request);
        if (!out) {
            return std::unexpected(out.error());
        }
        if (onToken) {
            for (const herald::types::TokenEvent& ev : out->events) {
                if (!onToken(ev)) {
                    break;
                }
            }
        }
        return out->usage;
    }
};

/// @brief Deterministic reference `ModelRunner` supporting GGUF v3 metadata inspection (`REQ-005-01`, `REQ-006-02`, `REQ-009`).
/// @details Provides deterministic token generation for protocol verification tests, configurable
///          concurrency limiting (`429`), optional simulated pre-commit failure (`500`), and real
///          read-only GGUF v3 file mapping via `lib/gguf`.
/// @satisfies REQ-014-02
class DeterministicModelRunner final : public ModelRunner {
public:
    /// @brief Constructs a `DeterministicModelRunner`.
    /// @param[in] maxConcurrent Maximum simultaneous in-flight requests (`>= 1`).
    /// @param[in] replyText Default deterministic assistant reply text.
    /// @param[in] maxQueued Maximum queued waiters before immediate `429` (`0` disables queueing).
    /// @param[in] queueTimeoutMs Maximum FIFO wait time in milliseconds (`0` disables waiting).
    /// @throws std::bad_alloc if copying `replyText` or reserving queue storage fails.
    explicit DeterministicModelRunner(
        std::size_t maxConcurrent    = 4,
        std::string replyText        = "Hello from Herald.",
        std::size_t maxQueued        = 0,
        std::uint64_t queueTimeoutMs = 0);

    /// @brief Wakes any queued waiters before releasing resources (`REQ-014-01`).
    /// @throws None (noexcept).
    ~DeterministicModelRunner() noexcept override;

    /// @brief Deleted copy constructor (owns admission mutex and condition variable).
    DeterministicModelRunner(const DeterministicModelRunner&) = delete;
    /// @brief Deleted copy assignment operator (owns admission mutex and condition variable).
    DeterministicModelRunner& operator=(const DeterministicModelRunner&) = delete;
    /// @brief Deleted move constructor (owns admission mutex and condition variable).
    DeterministicModelRunner(DeterministicModelRunner&&) = delete;
    /// @brief Deleted move assignment operator (owns admission mutex and condition variable).
    DeterministicModelRunner& operator=(DeterministicModelRunner&&) = delete;

    /// @brief Maps and validates a GGUF v3 model file via `lib/gguf` (`REQ-009`).
    /// @param[in] path Path to a GGUF v3 file (e.g., `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`).
    /// @return Empty expected on success, or `500` `APIError` on load/parse failure.
    /// @throws std::bad_alloc if path or metadata copying fails.
    [[nodiscard]] std::expected<void, herald::types::APIError> loadGgufMetadata(std::string_view path);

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

    /// @brief Cancels and wakes any callers waiting in the FIFO admission queue (`REQ-014-01`).
    /// @throws None (noexcept).
    void cancelQueuedSlots() noexcept override;

    /// @brief Returns current admission queue counters (`REQ-014-01`).
    /// @return `AdmissionStats` snapshot.
    /// @throws None (noexcept).
    [[nodiscard]] AdmissionStats admissionStats() const noexcept;

    /// @copydoc ModelRunner::telemetrySnapshot
    [[nodiscard]] RunnerTelemetry telemetrySnapshot() const noexcept override;

    /// @brief Deterministically generates token events honoring `maxTokens` and `stop` (`REQ-005-01`, `REQ-006-02`).
    /// @param[in] request Validated chat completion request.
    /// @return `GenerationOutput` or `500` `APIError` when failure simulation is enabled.
    /// @throws std::bad_alloc if allocating token events fails.
    [[nodiscard]] std::expected<GenerationOutput, herald::types::APIError> generate(
        const herald::types::ChatCompletionRequest& request) override;

private:
    AdmissionQueue m_admission; ///< Bounded FIFO request admission queue (`REQ-014-01`).
    std::string m_replyText; ///< Deterministic assistant reply string.
    bool m_simulateFailure { false }; ///< When `true`, forces pre-commit `500`.
    std::optional<gguf::MappedFile> m_mappedFile { }; ///< Optional mapped GGUF v3 file (`REQ-009`).
    std::optional<gguf::FileView> m_ggufView { }; ///< Parsed GGUF v3 view over `m_mappedFile`.
};

/// @brief Resolves a GGUF model file or directory path to its primary GGUF shard (`REQ-023-05`).
/// @details Passes non-directory paths through unchanged. For directories, scans top-level entries
///          and immediate subdirectories for `.gguf` files while excluding `mmproj*` projector
///          sidecars and secondary shards (`-00002-of-*`, etc.).
/// @param[in] inputPath File or directory path supplied by the user or CLI.
/// @return Resolved primary GGUF path on success, or pre-commit `APIError` when none or multiple match.
/// @throws std::bad_alloc if path collection fails.
/// @satisfies REQ-023-05
[[nodiscard]] std::expected<std::string, herald::types::APIError> resolveModelPath(std::string_view inputPath);

} // namespace herald::runner
