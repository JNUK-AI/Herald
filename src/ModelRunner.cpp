// REQ-005, REQ-006, REQ-007, REQ-008, REQ-009.
#include "herald/ModelRunner.hpp"
#include "herald/ToolCalling.hpp"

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

DeterministicModelRunner::DeterministicModelRunner(std::size_t maxConcurrent, std::string replyText)
    : m_maxConcurrent(maxConcurrent)
    , m_replyText(std::move(replyText))
{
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
    std::size_t current = m_inFlight.load(std::memory_order_relaxed);
    while (current < m_maxConcurrent) {
        if (m_inFlight.compare_exchange_weak(
                current,
                current + 1,
                std::memory_order_acquire,
                std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

void DeterministicModelRunner::releaseSlot() noexcept
{
    m_inFlight.fetch_sub(1, std::memory_order_release);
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

    const auto fullTokens = splitPseudoTokens(m_replyText);
    const std::uint64_t limit = request.maxTokens.value_or(static_cast<std::uint64_t>(fullTokens.size()));

    GenerationOutput output;
    std::string accumulated;
    FinishReason reason = FinishReason::Stop;
    std::uint64_t completionTokens = 0;

    const bool toolsActive = !request.tools.empty() && request.toolChoiceMode != ToolChoiceMode::None;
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
            if (toolParser) {
                for (auto& ev : toolParser->feed(piece))
                    output.events.push_back(std::move(ev));
            } else {
                output.events.push_back(TokenEvent { .text = std::move(piece), .isFinal = false, .finishReason = std::nullopt });
            }
        }
        if (hitStop) {
            reason = FinishReason::Stop;
            break;
        }
    }

    if (toolParser) {
        for (auto& ev : toolParser->flush())
            output.events.push_back(std::move(ev));
        if (toolParser->emittedToolCalls() > 0 && reason == FinishReason::Stop)
            reason = FinishReason::ToolCalls;
    }

    output.events.push_back(TokenEvent { .text = "", .isFinal = true, .finishReason = reason });

    // REQ-005: always construct TokenUsage through checked makeTokenUsage().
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
