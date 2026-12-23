// REQ-005-01, REQ-006-02, REQ-007-01, REQ-008, REQ-009.
#include "herald/ModelRunner.hpp"
#include "herald/ToolCalling.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <utility>

namespace Herald {

namespace {

    /// @brief Splits text into whitespace-delimited pseudo-tokens for deterministic testing.
    /// @param[in] text Input reply string.
    /// @return Ordered vector of token pieces preserving spacing.
    /// @throws std::bad_alloc if string or vector allocation fails.
    [[nodiscard]] std::vector<std::string> splitPseudoTokens(const std::string& text)
    {
        std::vector<std::string> tokens;
        std::istringstream stream(text);
        std::string word;
        bool first = true;
        while (stream >> word) {
            if (!first)
                tokens.push_back(" " + word);
            else
                tokens.push_back(std::move(word));
            first = false;
        }
        return tokens;
    }

} // namespace

AdmissionQueue::AdmissionQueue(std::size_t maxConcurrent, std::size_t maxQueued, std::uint64_t queueTimeoutMs)
    : m_maxConcurrent(std::max<std::size_t>(1, maxConcurrent))
    , m_maxQueued(maxQueued)
    , m_queueTimeoutMs(queueTimeoutMs)
{
    m_waitQueue.reserve(m_maxQueued);
}

bool AdmissionQueue::acquire() noexcept
{
    std::unique_lock<std::mutex> lock(m_mutex);
    if (m_shuttingDown) {
        ++m_stats.rejectedShutdown;
        return false;
    }

    // Fast path: admit immediately only when no earlier ticket is already waiting (strict FIFO).
    if (m_inFlight < m_maxConcurrent && m_waitQueue.empty()) {
        ++m_inFlight;
        ++m_stats.admittedImmediate;
        return true;
    }

    if (m_maxQueued == 0 || m_queueTimeoutMs == 0 || m_waitQueue.size() >= m_maxQueued) {
        ++m_stats.rejectedQueueFull;
        return false;
    }

    const std::uint64_t ticket = m_nextTicket++;
    m_waitQueue.push_back(ticket);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(m_queueTimeoutMs);

    const bool ready = m_cv.wait_until(lock, deadline, [&]() noexcept {
        return m_shuttingDown
            || (m_inFlight < m_maxConcurrent && !m_waitQueue.empty() && m_waitQueue.front() == ticket);
    });

    if (ready && !m_shuttingDown && m_inFlight < m_maxConcurrent
        && !m_waitQueue.empty() && m_waitQueue.front() == ticket) {
        m_waitQueue.erase(m_waitQueue.begin());
        ++m_inFlight;
        ++m_stats.admittedQueued;
        m_cv.notify_all();
        return true;
    }

    if (const auto it = std::find(m_waitQueue.begin(), m_waitQueue.end(), ticket); it != m_waitQueue.end())
        m_waitQueue.erase(it);
    if (m_shuttingDown)
        ++m_stats.rejectedShutdown;
    else
        ++m_stats.rejectedTimeout;
    m_cv.notify_all();
    return false;
}

void AdmissionQueue::release() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_inFlight > 0)
            --m_inFlight;
    }
    m_cv.notify_all();
}

void AdmissionQueue::shutdown() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_shuttingDown = true;
    }
    m_cv.notify_all();
}

AdmissionStats AdmissionQueue::stats() const noexcept
{
    std::lock_guard<std::mutex> lock(m_mutex);
    AdmissionStats snapshot = m_stats;
    snapshot.inFlight = m_inFlight;
    snapshot.queued = m_waitQueue.size();
    return snapshot;
}

DeterministicModelRunner::DeterministicModelRunner(
    std::size_t maxConcurrent,
    std::string replyText,
    std::size_t maxQueued,
    std::uint64_t queueTimeoutMs)
    : m_admission(maxConcurrent, maxQueued, queueTimeoutMs)
    , m_replyText(std::move(replyText))
{
}

DeterministicModelRunner::~DeterministicModelRunner() noexcept
{
    m_admission.shutdown();
}

std::expected<void, APIError> DeterministicModelRunner::loadGgufMetadata(std::string_view path)
{
    auto mapped = Gguf::MappedFile::openReadOnly(path);
    if (!mapped) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            std::string(Gguf::describeError(mapped.error())),
            "server_error",
            "model_load_failed"));
    }

    auto view = Gguf::FileView::parse(mapped->bytes());
    if (!view) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            std::string(Gguf::describeError(view.error())),
            "server_error",
            "model_parse_failed"));
    }

    m_mappedFile = std::move(*mapped);
    m_ggufView = std::move(*view);
    return { };
}

std::optional<std::string_view> DeterministicModelRunner::loadedArchitecture() const noexcept
{
    if (!m_ggufView)
        return std::nullopt;
    return m_ggufView->getString("general.architecture");
}

std::size_t DeterministicModelRunner::loadedTensorCount() const noexcept
{
    if (!m_ggufView)
        return 0;
    return m_ggufView->tensors().size();
}

bool DeterministicModelRunner::tryAcquireSlot() noexcept
{
    return m_admission.acquire();
}

void DeterministicModelRunner::releaseSlot() noexcept
{
    m_admission.release();
}

void DeterministicModelRunner::cancelQueuedSlots() noexcept
{
    m_admission.shutdown();
}

AdmissionStats DeterministicModelRunner::admissionStats() const noexcept
{
    return m_admission.stats();
}

RunnerTelemetry DeterministicModelRunner::telemetrySnapshot() const noexcept
{
    return RunnerTelemetry { .admission = m_admission.stats() };
}

std::expected<ModelRunner::GenerationOutput, APIError> DeterministicModelRunner::generate(
    const ChatCompletionRequest& request)
{
    if (m_simulateFailure) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            "Simulated pre-commit model execution failure",
            "server_error",
            "model_failure"));
    }

    std::uint64_t promptTokens = 0;
    for (const auto& msg : request.messages)
        promptTokens += splitPseudoTokens(msg.content).size();

    const bool jsonMode = (request.responseFormat.type == ResponseFormatType::JsonObject
        || request.responseFormat.type == ResponseFormatType::JsonSchema);
    const auto fullTokens = jsonMode
        ? std::vector<std::string> { R"({"ok":true})" }
        : splitPseudoTokens(m_replyText);
    const std::uint64_t limit = request.maxTokens.value_or(static_cast<std::uint64_t>(fullTokens.size()));

    GenerationOutput output;
    std::string accumulated;
    FinishReason reason = FinishReason::Stop;
    std::uint64_t completionTokens = 0;

    const bool toolsActive = !request.tools.empty() && request.toolChoiceMode != ToolChoiceMode::None;
    StreamingThinkingParser thinkingParser(false);
    std::optional<StreamingToolCallParser> toolParser;
    if (toolsActive)
        toolParser.emplace(request.tools, "det");

    for (const auto& tok : fullTokens) {
        if (completionTokens >= limit) {
            reason = FinishReason::Length;
            break;
        }

        std::string piece = tok;
        accumulated.append(piece);

        bool hitStop = false;
        for (const auto& stopSeq : request.stop) {
            if (!stopSeq.empty()) {
                if (const std::size_t pos = accumulated.find(stopSeq); pos != std::string::npos) {
                    const std::size_t keep = accumulated.size() - pos;
                    if (keep <= piece.size())
                        piece.resize(piece.size() - keep);
                    hitStop = true;
                    break;
                }
            }
        }

        ++completionTokens;
        if (!piece.empty()) {
            for (auto& thinkEv : thinkingParser.feed(piece)) {
                if (!thinkEv.isReasoning && toolParser) {
                    for (auto& tcEv : toolParser->feed(thinkEv.text))
                        output.events.push_back(std::move(tcEv));
                } else {
                    output.events.push_back(std::move(thinkEv));
                }
            }
        }
        if (hitStop) {
            reason = FinishReason::Stop;
            break;
        }
    }

    for (auto& thinkEv : thinkingParser.flush()) {
        if (!thinkEv.isReasoning && toolParser) {
            for (auto& tcEv : toolParser->feed(thinkEv.text))
                output.events.push_back(std::move(tcEv));
        } else {
            output.events.push_back(std::move(thinkEv));
        }
    }

    if (toolParser) {
        for (auto& ev : toolParser->flush())
            output.events.push_back(std::move(ev));
        if (toolParser->emittedToolCalls() > 0 && reason == FinishReason::Stop)
            reason = FinishReason::ToolCalls;
    }

    output.events.push_back(TokenEvent { .text = "", .isFinal = true, .finishReason = reason });

    // REQ-005-01: always construct TokenUsage through checked makeTokenUsage().
    const auto usage = makeTokenUsage(promptTokens, completionTokens);
    if (!usage) {
        return std::unexpected(makeApiError(
            usage.error(),
            "Token usage overflow",
            "server_error",
            "usage_overflow"));
    }
    output.usage = *usage;
    return output;
}

} // namespace Herald
