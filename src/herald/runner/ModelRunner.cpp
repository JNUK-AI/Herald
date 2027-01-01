// REQ-005-01, REQ-006-02, REQ-007-01, REQ-008, REQ-009.
#include "herald/runner/ModelRunner.hpp"
#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <sstream>
#include <utility>

namespace herald::runner {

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
            if (!first) {
                tokens.push_back(" " + word);
            } else {
                tokens.push_back(std::move(word));
            }
            first = false;
        }
        return tokens;
    }

    /// @brief Trims the earliest matching stop sequence from `piece` (`REQ-006-02`).
    /// @param[in] accumulated Full text generated so far including `piece`.
    /// @param[in] stopSequences Configured stop strings.
    /// @param[in,out] piece Current token piece truncated when a stop sequence matches.
    /// @return `true` if a stop sequence matched.
    /// @throws None (noexcept).
    [[nodiscard]] bool trimAtStopSequence(
        std::string_view accumulated,
        const std::vector<std::string>& stopSequences,
        std::string& piece) noexcept
    {
        for (const std::string& stopSeq : stopSequences) {
            if (stopSeq.empty()) {
                continue;
            }
            const std::size_t pos = accumulated.find(stopSeq);
            if (pos == std::string_view::npos) {
                continue;
            }
            const std::size_t keep = accumulated.size() - pos;
            if (keep <= piece.size()) {
                piece.resize(piece.size() - keep);
            }
            return true;
        }
        return false;
    }

    /// @brief Routes parsed thinking events through `toolParser` when active (`REQ-013-01`, `REQ-016-01`).
    /// @param[in] events Thinking-parser output events.
    /// @param[in,out] toolParser Optional streaming XML tool-call parser.
    /// @param[in,out] out Destination event vector.
    /// @throws std::bad_alloc if appending events allocates.
    void forwardThinkingEvents(
        std::vector<herald::types::TokenEvent> events,
        std::optional<herald::types::StreamingToolCallParser>& toolParser,
        std::vector<herald::types::TokenEvent>& out)
    {
        for (herald::types::TokenEvent& thinkEv : events) {
            if (!thinkEv.isReasoning && toolParser.has_value()) {
                for (herald::types::TokenEvent& tcEv : toolParser->feed(thinkEv.text)) {
                    out.push_back(std::move(tcEv));
                }
            } else {
                out.push_back(std::move(thinkEv));
            }
        }
    }

    /// @brief Runs the deterministic pseudo-token loop and flushes streaming parsers (`REQ-006-02`).
    /// @param[in] fullTokens Token sequence to emit.
    /// @param[in] request Original validated request (stop sequences, tools, limits).
    /// @param[in,out] output Destination generation output event buffer.
    /// @return Pair of `{completionTokens, finishReason}`.
    /// @throws std::bad_alloc if appending strings or events allocates.
    [[nodiscard]] std::pair<std::uint64_t, herald::types::FinishReason> emitDeterministicTokens(
        const std::vector<std::string>& fullTokens,
        const herald::types::ChatCompletionRequest& request,
        ModelRunner::GenerationOutput& output)
    {
        const std::uint64_t limit = request.maxTokens.value_or(static_cast<std::uint64_t>(fullTokens.size()));
        const bool toolsActive    = !request.tools.empty() && (request.toolChoiceMode != herald::types::ToolChoiceMode::None);
        herald::types::StreamingThinkingParser thinkingParser(false, toolsActive);
        std::optional<herald::types::StreamingToolCallParser> toolParser;
        if (toolsActive) {
            toolParser.emplace(request.tools, "det");
        }
        std::string accumulated;
        herald::types::FinishReason reason = herald::types::FinishReason::Stop;
        std::uint64_t completionTokens     = 0;
        for (const std::string& tok : fullTokens) {
            if (completionTokens >= limit) {
                reason = herald::types::FinishReason::Length;
                break;
            }
            std::string piece = tok;
            accumulated.append(piece);
            const bool hitStop = trimAtStopSequence(accumulated, request.stop, piece);
            ++completionTokens;
            if (!piece.empty()) {
                forwardThinkingEvents(thinkingParser.feed(piece), toolParser, output.events);
            }
            if (hitStop) {
                reason = herald::types::FinishReason::Stop;
                break;
            }
        }
        forwardThinkingEvents(thinkingParser.flush(), toolParser, output.events);
        if (toolParser) {
            for (herald::types::TokenEvent& ev : toolParser->flush()) {
                output.events.push_back(std::move(ev));
            }
            if ((toolParser->emittedToolCalls() > 0) && (reason == herald::types::FinishReason::Stop)) {
                reason = herald::types::FinishReason::ToolCalls;
            }
        }
        return std::pair<std::uint64_t, herald::types::FinishReason> { completionTokens, reason };
    }

    /// @brief Removes a queued ticket and records shutdown or timeout rejection statistics.
    /// @param[in,out] waitQueue FIFO ticket queue.
    /// @param[in] ticket Ticket identifier to remove.
    /// @param[in] shuttingDown Whether shutdown triggered the wake-up.
    /// @param[in,out] stats Admission statistics updated in place.
    /// @throws None (noexcept).
    void recordQueueExit(
        std::vector<std::uint64_t>& waitQueue,
        std::uint64_t ticket,
        bool shuttingDown,
        AdmissionStats& stats) noexcept
    {
        const std::vector<std::uint64_t>::iterator it = std::find(waitQueue.begin(), waitQueue.end(), ticket);
        if (it != waitQueue.end()) {
            waitQueue.erase(it);
        }
        if (shuttingDown) {
            ++stats.rejectedShutdown;
        } else {
            ++stats.rejectedTimeout;
        }
    }

    /// @brief Reports whether an incoming waiter must be rejected without entering the queue (`REQ-014-01`).
    /// @param[in] maxQueued Maximum permitted queued waiters (`0` disables queueing).
    /// @param[in] queueTimeoutMs Wait timeout in milliseconds (`0` disables waiting).
    /// @param[in] queuedCount Current queued waiter count.
    /// @return `true` when queueing is disabled or full.
    /// @throws None (noexcept).
    [[nodiscard]] bool shouldRejectQueueFull(
        std::size_t maxQueued,
        std::uint64_t queueTimeoutMs,
        std::size_t queuedCount) noexcept
    {
        return (maxQueued == 0) || (queueTimeoutMs == 0) || (queuedCount >= maxQueued);
    }

} // namespace

AdmissionQueue::AdmissionQueue(std::size_t maxConcurrent, std::size_t maxQueued, std::uint64_t queueTimeoutMs)
{
    configure(maxConcurrent, maxQueued, queueTimeoutMs);
}

void AdmissionQueue::configure(std::size_t maxConcurrent, std::size_t maxQueued, std::uint64_t queueTimeoutMs)
{
    m_maxConcurrent  = std::max<std::size_t>(1, maxConcurrent);
    m_maxQueued      = maxQueued;
    m_queueTimeoutMs = queueTimeoutMs;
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
    if ((m_inFlight < m_maxConcurrent) && m_waitQueue.empty()) {
        ++m_inFlight;
        ++m_stats.admittedImmediate;
        return true;
    }
    if (shouldRejectQueueFull(m_maxQueued, m_queueTimeoutMs, m_waitQueue.size())) {
        ++m_stats.rejectedQueueFull;
        return false;
    }
    const std::uint64_t ticket = m_nextTicket++;
    m_waitQueue.push_back(ticket);
    const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(m_queueTimeoutMs);
    const auto canAdmit                                  = [&]() noexcept {
        return !m_shuttingDown && (m_inFlight < m_maxConcurrent) && !m_waitQueue.empty() && (m_waitQueue.front() == ticket);
    };
    const bool ready = m_cv.wait_until(lock, deadline, [&]() noexcept {
        return m_shuttingDown || (canAdmit());
    });
    if (ready && (canAdmit())) {
        m_waitQueue.erase(m_waitQueue.begin());
        ++m_inFlight;
        ++m_stats.admittedQueued;
        m_cv.notify_all();
        return true;
    }
    recordQueueExit(m_waitQueue, ticket, m_shuttingDown, m_stats);
    m_cv.notify_all();
    return false;
}

void AdmissionQueue::release() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_inFlight > 0) {
            --m_inFlight;
        }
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
    snapshot.inFlight       = m_inFlight;
    snapshot.queued         = m_waitQueue.size();
    return snapshot;
}

DeterministicModelRunner::DeterministicModelRunner(
    std::size_t maxConcurrent,
    std::string replyText,
    std::size_t maxQueued,
    std::uint64_t queueTimeoutMs)
{
    m_admission.configure(maxConcurrent, maxQueued, queueTimeoutMs);
    m_replyText = std::move(replyText);
}

DeterministicModelRunner::~DeterministicModelRunner() noexcept
{
    m_admission.shutdown();
}

std::expected<void, herald::types::APIError> DeterministicModelRunner::loadGgufMetadata(std::string_view path)
{
    std::expected<gguf::MappedFile, gguf::ErrorCode> mapped = gguf::MappedFile::openReadOnly(path);
    if (!mapped) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::InternalServerError,
            std::string(gguf::describeError(mapped.error())),
            "server_error",
            "model_load_failed"));
    }

    std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(mapped->bytes());
    if (!view) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::InternalServerError,
            std::string(gguf::describeError(view.error())),
            "server_error",
            "model_parse_failed"));
    }

    this->m_mappedFile.emplace(std::move(*mapped));
    this->m_ggufView.emplace(std::move(*view));
    return { };
}

std::optional<std::string_view> DeterministicModelRunner::loadedArchitecture() const noexcept
{
    if (!m_ggufView) {
        return std::nullopt;
    }
    return m_ggufView->getString("general.architecture");
}

std::size_t DeterministicModelRunner::loadedTensorCount() const noexcept
{
    if (!m_ggufView) {
        return 0;
    }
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

std::expected<ModelRunner::GenerationOutput, herald::types::APIError> DeterministicModelRunner::generate(
    const herald::types::ChatCompletionRequest& request)
{
    if (m_simulateFailure) {
        return std::unexpected(herald::types::makeApiError(
            http::StatusCode::InternalServerError,
            "Simulated pre-commit model execution failure",
            "server_error",
            "model_failure"));
    }

    std::uint64_t promptTokens = 0;
    for (const herald::types::ChatMessage& msg : request.messages) {
        promptTokens += splitPseudoTokens(msg.content).size();
    }
    const bool jsonMode                       = ((request.responseFormat.type == herald::types::ResponseFormatType::JsonObject)
        || (request.responseFormat.type == herald::types::ResponseFormatType::JsonSchema));
    const std::vector<std::string> fullTokens = jsonMode
        ? std::vector<std::string> { R"({"ok":true})" }
        : splitPseudoTokens(m_replyText);

    // REQ-015-02. A deterministic fixture must also satisfy the requested grammar.
    if (request.responseFormat.strict) {
        std::optional<json::JsonConstraint> grammar = request.responseFormat.grammar;
        if (!grammar || !grammar->feed(fullTokens.front()) || !grammar->isComplete()) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::InternalServerError, "Fixture cannot satisfy schema", "server_error", "decode_error"));
        }
    }
    GenerationOutput output;
    const std::pair<std::uint64_t, herald::types::FinishReason> emitted = emitDeterministicTokens(fullTokens, request, output);
    output.events.push_back(herald::types::TokenEvent { .text = "", .isFinal = true, .finishReason = emitted.second });

    // REQ-005-01: always construct TokenUsage through checked makeTokenUsage().
    const std::expected<herald::types::TokenUsage, http::StatusCode> usage = herald::types::makeTokenUsage(promptTokens, emitted.first);
    if (!usage) {
        return std::unexpected(herald::types::makeApiError(usage.error(), "Token usage overflow", "server_error", "usage_overflow"));
    }
    output.usage = *usage;
    return output;
}

namespace {

    /// @brief Returns lowercase ASCII copy of `text` (`REQ-023-05`).
    /// @param[in] text Input filename view.
    /// @return Lowercase string.
    /// @throws std::bad_alloc if string allocation fails.
    [[nodiscard]] std::string toLowerAscii(std::string_view text)
    {
        std::string out(text);
        for (char& ch : out) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return out;
    }

    /// @brief Reports whether a lowercase GGUF filename is a secondary split shard (`REQ-023-05`).
    /// @param[in] lower Lowercase filename without directory prefix.
    /// @return `true` when filename ends with `-NNNNN-of-MMMMM.gguf` and `NNNNN != 00001`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isSecondaryShardName(std::string_view lower) noexcept
    {
        const std::size_t ofPos = lower.rfind("-of-");
        if ((ofPos == std::string_view::npos) || (ofPos < 6U)) {
            return false;
        }
        const std::string_view idx = lower.substr(ofPos - 5U, 5U);
        if (lower[ofPos - 6U] != '-') {
            return false;
        }
        for (const char ch : idx) {
            if ((ch < '0') || (ch > '9')) {
                return false;
            }
        }
        return idx != "00001";
    }

    /// @brief Collects primary `.gguf` model files directly inside `dir` (`REQ-023-05`).
    /// @param[in] dir Directory to scan non-recursively.
    /// @param[out] out Vector receiving sorted primary shard paths.
    /// @throws std::bad_alloc if path allocation fails.
    void collectPrimaryGgufInDir(const std::filesystem::path& dir, std::vector<std::string>& out)
    {
        std::error_code ec;
        for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(dir, ec)) {
            if ((ec.value() != 0) || (!entry.is_regular_file(ec))) {
                continue;
            }
            const std::string lower = toLowerAscii(entry.path().filename().string());
            if (!lower.ends_with(".gguf")) {
                continue;
            }
            if (lower.starts_with("mmproj") || (lower.find("-mmproj") != std::string::npos) || isSecondaryShardName(lower)) {
                continue;
            }
            out.push_back(entry.path().string());
        }
        std::sort(out.begin(), out.end());
    }

    /// @brief Picks a unique primary model path from `candidates`, or returns a descriptive error (`REQ-023-05`).
    /// @param[in] candidates Sorted matching primary GGUF paths.
    /// @return Unique path on success, or pre-commit `APIError`.
    /// @throws std::bad_alloc if error message allocation fails.
    [[nodiscard]] std::expected<std::string, herald::types::APIError> pickUniqueModel(
        const std::vector<std::string>& candidates)
    {
        if (candidates.size() == 1U) {
            return candidates.front();
        }
        if (candidates.empty()) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::InternalServerError, "No primary GGUF model found in directory", "server_error", "model_not_found"));
        }
        return std::unexpected(herald::types::makeApiError(http::StatusCode::InternalServerError, "Multiple GGUF models found in directory; specify a quantisation subdirectory or file", "server_error", "ambiguous_model_path"));
    }

} // namespace

/// @satisfies REQ-023-05
std::expected<std::string, herald::types::APIError> resolveModelPath(std::string_view inputPath)
{
    if (inputPath.empty()) {
        return std::unexpected(herald::types::makeApiError(http::StatusCode::InternalServerError, "Model path is empty", "server_error", "invalid_model_path"));
    }
    const std::filesystem::path root(inputPath);
    std::error_code ec;
    if ((!std::filesystem::is_directory(root, ec)) || (ec.value() != 0)) {
        return std::string(inputPath);
    }
    std::vector<std::string> candidates;
    collectPrimaryGgufInDir(root, candidates);
    if (!candidates.empty()) {
        return pickUniqueModel(candidates);
    }
    std::vector<std::filesystem::path> subdirs;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(root, ec)) {
        if ((ec.value() == 0) && entry.is_directory(ec)) {
            subdirs.push_back(entry.path());
        }
    }
    std::sort(subdirs.begin(), subdirs.end());
    for (const std::filesystem::path& sub : subdirs) {
        collectPrimaryGgufInDir(sub, candidates);
    }
    std::sort(candidates.begin(), candidates.end());
    return pickUniqueModel(candidates);
}

} // namespace herald::runner
