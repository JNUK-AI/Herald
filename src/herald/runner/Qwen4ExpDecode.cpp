// REQ-019-07, REQ-005-04, REQ-013-05, REQ-016-05, REQ-018-05.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace herald::runner {

namespace {

    using LogitPair     = std::pair<float, std::uint32_t>;
    using LogitPairVec  = std::vector<LogitPair>;
    using DistEntry     = std::pair<std::uint32_t, double>;
    using TokenProbList = std::vector<DistEntry>;

    /// @brief ChatML turn-start sentinel used for incremental BPE boundary caching (`REQ-019-07`).
    constexpr std::string_view kChatTurnStartTag { "<|im_start|>" };

    /// @brief Collects sorted `<|im_start|>` offsets plus EOF for `fullPrompt` (`REQ-019-07`).
    /// @param[in] fullPrompt Formatted ChatML prompt text.
    /// @return Monotonic exclusive byte end offsets covering `fullPrompt`.
    /// @throws std::bad_alloc if vector growth fails.
    [[nodiscard]] std::vector<std::size_t> collectChatTurnBoundaries(std::string_view fullPrompt)
    {
        std::vector<std::size_t> offsets;
        std::size_t pos = fullPrompt.find(kChatTurnStartTag, 0U);
        while (pos != std::string_view::npos) {
            if (pos > 0U) {
                offsets.push_back(pos);
            }
            pos = fullPrompt.find(kChatTurnStartTag, pos + kChatTurnStartTag.size());
        }
        if (!fullPrompt.empty() && (offsets.empty() || (offsets.back() != fullPrompt.size()))) {
            offsets.push_back(fullPrompt.size());
        }
        return offsets;
    }

    /// @brief Computes byte length of the longest common prefix of `a` and `b` (`REQ-019-07`).
    /// @param[in] a First string view.
    /// @param[in] b Second string view.
    /// @return Byte count where `a` and `b` match.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t longestCommonPrefixLen(std::string_view a, std::string_view b) noexcept
    {
        const std::size_t limit = std::min(a.size(), b.size());
        std::size_t idx         = 0U;
        while ((idx < limit) && (a[idx] == b[idx])) {
            ++idx;
        }
        return idx;
    }

    /// @brief Compares two validated `NgramConfig` structs for exact equality (`REQ-020-02`).
    /// @param[in] lhs Left-hand configuration.
    /// @param[in] rhs Right-hand configuration.
    /// @return `true` if all fields match identically.
    /// @throws None (noexcept).
    [[nodiscard]] bool sameNgramConfig(const speculative::NgramConfig& lhs, const speculative::NgramConfig& rhs) noexcept
    {
        return (lhs.kind == rhs.kind) && (lhs.n == rhs.n) && (lhs.m == rhs.m) && (lhs.minHits == rhs.minHits) && (lhs.specK == rhs.specK);
    }

    /// @brief PRNG and greedy flag shared across deterministic speculative verifiers (`REQ-020-02`, `REQ-021-02`).
    struct DeterministicSpecState {
        std::mt19937_64 rng; ///< Per-request PRNG for stochastic Leviathan verification.
        bool isGreedy { true }; ///< `true` when request temperature is non-positive.
    };

    /// @brief Checks whether a decoded empty-filtered token is a structural control tag (`REQ-013-05`, `REQ-016-05`).
    /// @param[in] raw Unfiltered token text.
    /// @return `true` for `<think>`, `</think>`, `<tool_call>`, or `</tool_call>`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isControlDelimiter(std::string_view raw) noexcept
    {
        return (raw == "<think>") || (raw == "</think>") || (raw == "<tool_call>") || (raw == "</tool_call>");
    }

    /// @brief Computes elapsed microseconds since `start`, clamped to non-negative (`REQ-018-05`).
    /// @param[in] start Monotonic start timestamp.
    /// @return Elapsed duration in microseconds.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint64_t elapsedUs(std::chrono::steady_clock::time_point start) noexcept
    {
        const std::chrono::microseconds::rep raw = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start)
                                                       .count();
        return raw > 0 ? static_cast<std::uint64_t>(raw) : 0ULL;
    }

    /// @brief Compares two `(score, tokenId)` pairs descending by score, ascending by ID (`REQ-019-07`).
    /// @param[in] a First candidate.
    /// @param[in] b Second candidate.
    /// @return `true` if `a` ranks before `b`.
    /// @throws None (noexcept).
    [[nodiscard]] bool rankLogitPairDesc(const LogitPair& a, const LogitPair& b) noexcept
    {
        if ((std::abs(a.first - b.first) > 0.0F) || ((std::isnan(a.first) && !std::isnan(b.first)) || (!std::isnan(a.first) && std::isnan(b.first)))) {
            const bool an = std::isnan(a.first);
            const bool bn = std::isnan(b.first);
            if (an || bn) {
                return !an && bn;
            }
            return a.first > b.first;
        }
        return a.second < b.second;
    }

    /// @brief Samples a token ID from a normalized probability distribution (`REQ-019-07`).
    /// @param[in] dist Non-empty `(tokenId, prob)` list.
    /// @param[in,out] rng PRNG state.
    /// @return Sampled token ID.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint32_t sampleFromDistribution(const TokenProbList& dist, std::mt19937_64& rng) noexcept
    {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        double r = u(rng);
        for (const DistEntry& entry : dist) {
            r -= entry.second;
            if (r <= 0.0) {
                return entry.first;
            }
        }
        return dist.back().first;
    }

    /// @brief Looks up the probability assigned to `id` in `dist` (`REQ-019-07`).
    /// @param[in] dist Candidate distribution.
    /// @param[in] id Token ID.
    /// @return Associated probability, or `0.0` if absent.
    /// @throws None (noexcept).
    [[nodiscard]] double lookupDistProb(const TokenProbList& dist, std::uint32_t id) noexcept
    {
        for (const DistEntry& entry : dist) {
            if (entry.first == id) {
                return entry.second;
            }
        }
        return 0.0;
    }

    /// @brief Computes Leviathan residual resampling distribution `max(0, p - q)` (`REQ-019-07`).
    /// @param[in] targetDist Target trunk distribution.
    /// @param[in] draftDist Draft MTP distribution.
    /// @param[in,out] rng PRNG state.
    /// @return Resampled bonus token ID.
    /// @throws std::bad_alloc if residual buffer allocation fails.
    [[nodiscard]] std::uint32_t resampleMtpResidual(
        const TokenProbList& targetDist,
        const TokenProbList& draftDist,
        std::mt19937_64& rng)
    {
        TokenProbList residual;
        residual.reserve(targetDist.size());
        double sumRes = 0.0;
        for (const DistEntry& entry : targetDist) {
            const double diff = std::max(0.0, entry.second - lookupDistProb(draftDist, entry.first));
            if (diff > 0.0) {
                residual.emplace_back(entry.first, diff);
                sumRes += diff;
            }
        }
        if (sumRes <= 0.0) {
            return sampleFromDistribution(targetDist, rng);
        }
        for (DistEntry& entry : residual) {
            entry.second /= sumRes;
        }
        return sampleFromDistribution(residual, rng);
    }

    /// @brief Applies softmax, min-P, and top-P truncation to sorted logit candidates (`REQ-019-07`).
    /// @param[in] cand Sorted `(scaledLogit, tokenId)` list.
    /// @param[in] minP Min-P filter threshold.
    /// @param[in] topP Nucleus cumulative probability limit.
    /// @return Normalized probability vector truncated to `cut`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::vector<double> computeTruncatedProbs(const LogitPairVec& cand, double minP, double topP)
    {
        const float maxS = cand.front().first;
        std::vector<double> probs(cand.size());
        double total = 0.0;
        for (std::size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(cand[i].first - maxS));
            total += probs[i];
        }
        for (double& p : probs) {
            p /= total;
        }
        if ((minP > 0.0) && !probs.empty()) {
            const double threshold = minP * probs[0];
            std::size_t keep       = 1;
            while ((keep < probs.size()) && (probs[keep] >= threshold)) {
                ++keep;
            }
            probs.resize(keep);
            const double minTotal = std::accumulate(probs.begin(), probs.end(), 0.0);
            for (double& p : probs) {
                p /= (minTotal > 0.0) ? minTotal : 1.0;
            }
        }
        double cum      = 0.0;
        std::size_t cut = probs.size();
        for (std::size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= topP) {
                cut = i + 1;
                break;
            }
        }
        probs.resize(cut);
        return probs;
    }

    /// @brief Parsed numeric sampling settings for a decode request (`REQ-019-07`).
    struct SamplingSettings {
        float temperature { 0.7F };
        double topP { 0.95 };
        double minP { 0.0 };
        std::size_t topK { 20 };
        float presencePenalty { 0.0F };
        float repPenalty { 1.0F };
        bool hasPenalties { false };
    };

    /// @brief Extracts `SamplingSettings` from a chat request (`REQ-019-07`).
    /// @param[in] req Active chat completion request.
    /// @param[in] hasSeen `true` when `uniqueSeenIds` is non-empty.
    /// @return Populated `SamplingSettings`.
    /// @throws None (noexcept).
    [[nodiscard]] SamplingSettings extractSampling(const herald::types::ChatCompletionRequest& req, bool hasSeen) noexcept
    {
        const float pres = static_cast<float>(req.presencePenalty.value_or(0.0));
        const float rep  = static_cast<float>(req.repetitionPenalty.value_or(1.0));
        return SamplingSettings {
            .temperature     = static_cast<float>(req.temperature.value_or(0.7)),
            .topP            = req.topP.value_or(0.95),
            .minP            = req.minP.value_or(0.0),
            .topK            = req.topK.value_or(20),
            .presencePenalty = pres,
            .repPenalty      = rep,
            .hasPenalties    = hasSeen && ((std::abs(pres) > 1e-6F) || (std::abs(rep - 1.0F) > 1e-6F))
        };
    }

    /// @brief Matches and trims any configured stop sequence from `emit` (`REQ-019-07`).
    /// @param[in] stops Request stop sequences.
    /// @param[in] fullText Accumulated raw generated text.
    /// @param[in,out] emit Newly decoded token slice trimmed in-place on hit.
    /// @return `true` if a stop sequence matched.
    /// @throws None (noexcept).
    [[nodiscard]] bool matchStopSequences(
        const std::vector<std::string>& stops,
        const std::string& fullText,
        std::string& emit) noexcept
    {
        for (const std::string& seq : stops) {
            if (seq.empty()) {
                continue;
            }
            const std::size_t tailLen = emit.size() + seq.size();
            const std::size_t start   = (fullText.size() > tailLen) ? (fullText.size() - tailLen) : 0U;
            const std::size_t found   = fullText.find(seq, start);
            if (found != std::string::npos) {
                const std::size_t trim = fullText.size() - found;
                emit.resize(trim <= emit.size() ? (emit.size() - trim) : 0);
                return true;
            }
        }
        return false;
    }

    /// @brief Dispatches one thinking event through an optional tool parser to `onToken` (`REQ-013-05`, `REQ-016-05`).
    /// @param[in] tev Thinking parser output event.
    /// @param[in] onToken Streaming callback.
    /// @param[in,out] toolParser Optional tool-call parser.
    /// @param[in,out] emittedStreamEvent Set to `true` once any event is delivered to `onToken`.
    /// @param[out] forwardedAny Set to `true` when at least one wire event was forwarded.
    /// @return `false` if downstream consumer cancelled the stream.
    /// @throws std::bad_alloc if tool parser buffers grow.
    [[nodiscard]] bool routeThinkingEvent(
        const herald::types::TokenEvent& tev,
        const ModelRunner::TokenCallback& onToken,
        std::optional<herald::types::StreamingToolCallParser>& toolParser,
        bool& emittedStreamEvent,
        bool& forwardedAny)
    {
        if (!tev.isReasoning && toolParser.has_value()) {
            for (const herald::types::TokenEvent& ev : toolParser->feed(tev.text)) {
                if (onToken != nullptr) {
                    emittedStreamEvent = true;
                    forwardedAny       = true;
                    if (!onToken(ev)) {
                        return false;
                    }
                }
            }
            return true;
        }
        if (onToken == nullptr) {
            return true;
        }
        emittedStreamEvent = true;
        forwardedAny       = true;
        return onToken(tev);
    }

    /// @brief Computes micro-chunk size for 2-GPU pipelined prefill (`REQ-008`, `REQ-019-07`).
    /// @param[in] spanLen Contiguous prompt span length.
    /// @param[in] maxChunk Maximum configured chunk size.
    /// @return 64-aligned chunk size in `[min(128, maxChunk), maxChunk]`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t computePipeChunkLen(std::size_t spanLen, std::size_t maxChunk) noexcept
    {
        if (spanLen > maxChunk * 2) {
            return maxChunk;
        }
        const std::size_t alignedQuarter = (((spanLen + 3) / 4) + 63) & ~std::size_t { 63 };
        return std::min(maxChunk, std::max<std::size_t>(128, alignedQuarter));
    }

    /// @brief Selected speculative or standard decode mode (`REQ-019-07`).
    enum class Q4DecodeMode : std::uint8_t {
        Standard,
        Dflash,
        Mtp,
        Draftless
    };

    /// @brief Chooses the active decode loop mode (`REQ-019-07`).
    /// @param[in] draftlessOn `true` if draftless speculation is eligible.
    /// @param[in] dflashOn `true` if DFlash2 greedy speculation is eligible.
    /// @param[in] mtpOn `true` if native MTP speculation is eligible.
    /// @param[in] maxNew Maximum new tokens allowed.
    /// @return Selected `Q4DecodeMode`.
    /// @throws None (noexcept).
    [[nodiscard]] Q4DecodeMode chooseDecodeMode(bool draftlessOn, bool dflashOn, bool mtpOn, std::uint64_t maxNew) noexcept
    {
        if (maxNew <= 1) {
            return Q4DecodeMode::Standard;
        }
        if (draftlessOn) {
            return Q4DecodeMode::Draftless;
        }
        if (dflashOn) {
            return Q4DecodeMode::Dflash;
        }
        return mtpOn ? Q4DecodeMode::Mtp : Q4DecodeMode::Standard;
    }

    /// @brief Checks whether a decode loop may continue (`REQ-019-07`).
    /// @param[in] stopFlags Pair `(cancelled, hitStop)`.
    /// @param[in] genCount Tokens emitted so far.
    /// @param[in] maxNew Maximum tokens allowed.
    /// @param[in] pos Current KV position.
    /// @param[in] maxCtx Context window size.
    /// @return `true` when another step is allowed.
    /// @throws None (noexcept).
    [[nodiscard]] bool canContinueDecode(
        std::pair<bool, bool> stopFlags,
        std::size_t genCount,
        std::uint64_t maxNew,
        std::size_t pos,
        std::size_t maxCtx) noexcept
    {
        return !stopFlags.first && !stopFlags.second && (genCount < maxNew) && (pos < maxCtx);
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing sampling and streaming decode (`REQ-019-07`).
struct DecodeOps {
    using DeviceSlot     = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights   = Qwen4ExpModelRunner::LayerWeights;
    using PrefixSnapshot = Qwen4ExpModelRunner::PrefixSnapshot;

    /// @brief Mutable state threaded across prefill and decode for one request (`REQ-019-07`).
    struct SessionCtx {
        const herald::types::ChatCompletionRequest* request { nullptr };
        const ModelRunner::TokenCallback* onToken { nullptr };
        std::vector<std::uint32_t> promptIds;
        std::vector<std::uint32_t> generated;
        std::unordered_set<std::uint32_t> uniqueSeenSet;
        std::vector<std::uint32_t> uniqueSeenIds;
        std::vector<std::uint32_t> evalSeen;
        std::optional<herald::types::StreamingToolCallParser> toolParser;
        herald::types::StreamingThinkingParser thinkParser { false };
        std::string fullText;
        std::optional<std::chrono::steady_clock::time_point> decodeStart;
        std::size_t startPos { 0 };
        std::size_t pos { 0 };
        std::uint64_t maxNew { 0 };
        std::uint64_t prefillUs { 0 };
        herald::types::FinishReason reason { herald::types::FinishReason::Length };
        bool cancelled { false };
        bool hitStop { false };
        bool hasPenaltiesReq { false };
        bool emittedStreamEvent { false };
        std::size_t silentBufferedTokens { 0 };
    };

    /// @brief Finds the largest cached ChatML boundary valid for `fullPrompt` within `lcp` (`REQ-019-07`).
    [[nodiscard]] static Qwen4ExpModelRunner::PromptTokenBoundary findReusableChatBoundary(
        const Qwen4ExpModelRunner& runner,
        std::string_view fullPrompt,
        std::size_t lcp) noexcept
    {
        Qwen4ExpModelRunner::PromptTokenBoundary best { };
        for (const Qwen4ExpModelRunner::PromptTokenBoundary& b : runner.m_cachedPromptBoundaries) {
            if (b.charOffset > lcp) {
                break;
            }
            const bool validEnd = (b.charOffset == fullPrompt.size()) || fullPrompt.substr(b.charOffset).starts_with(kChatTurnStartTag);
            if (validEnd && (b.tokenOffset <= runner.m_cachedPromptIds.size())) {
                best = b;
            }
        }
        return best;
    }

    /// @brief Incrementally tokenises `fullPrompt`, reusing cached ChatML turn prefixes (`REQ-019-07`).
    [[nodiscard]] static std::vector<std::uint32_t> encodePromptIncremental(
        Qwen4ExpModelRunner& runner,
        std::string_view fullPrompt)
    {
        if (fullPrompt.empty()) {
            runner.m_cachedPromptText.clear();
            runner.m_cachedPromptIds.clear();
            runner.m_cachedPromptBoundaries.clear();
            return { };
        }
        const std::size_t lcp                                 = longestCommonPrefixLen(fullPrompt, runner.m_cachedPromptText);
        const Qwen4ExpModelRunner::PromptTokenBoundary reused = findReusableChatBoundary(runner, fullPrompt, lcp);
        std::vector<std::uint32_t> ids;
        std::vector<Qwen4ExpModelRunner::PromptTokenBoundary> boundaries;
        if (reused.charOffset > 0U) {
            ids.assign(runner.m_cachedPromptIds.begin(), runner.m_cachedPromptIds.begin() + static_cast<std::ptrdiff_t>(reused.tokenOffset));
            for (const Qwen4ExpModelRunner::PromptTokenBoundary& b : runner.m_cachedPromptBoundaries) {
                if (b.charOffset <= reused.charOffset) {
                    boundaries.push_back(b);
                }
            }
        }
        const std::vector<std::size_t> offsets = collectChatTurnBoundaries(fullPrompt);
        std::size_t cursor                     = reused.charOffset;
        for (const std::size_t endOff : offsets) {
            if (endOff <= cursor) {
                continue;
            }
            const std::vector<std::uint32_t> seg = runner.m_tokenizer.encode(fullPrompt.substr(cursor, endOff - cursor));
            ids.insert(ids.end(), seg.begin(), seg.end());
            boundaries.push_back(Qwen4ExpModelRunner::PromptTokenBoundary { .charOffset = endOff, .tokenOffset = ids.size() });
            cursor = endOff;
        }
        runner.m_cachedPromptText.assign(fullPrompt);
        runner.m_cachedPromptIds        = ids;
        runner.m_cachedPromptBoundaries = std::move(boundaries);
        return ids;
    }

    /// @brief Resolves a character prefix boundary to its cached token count (`REQ-019-07`).
    [[nodiscard]] static std::size_t resolveBoundaryTokenOffset(
        const Qwen4ExpModelRunner& runner,
        std::string_view fullPrompt,
        std::size_t targetChars)
    {
        if (targetChars == 0U) {
            return 0U;
        }
        const std::vector<Qwen4ExpModelRunner::PromptTokenBoundary>& b                 = runner.m_cachedPromptBoundaries;
        const std::vector<Qwen4ExpModelRunner::PromptTokenBoundary>::const_iterator it = std::lower_bound(b.begin(), b.end(), targetChars, [](const Qwen4ExpModelRunner::PromptTokenBoundary& entry, std::size_t offset) noexcept {
            return entry.charOffset < offset;
        });
        if ((it != b.end()) && (it->charOffset == targetChars)) {
            return it->tokenOffset;
        }
        return runner.m_tokenizer.encode(fullPrompt.substr(0U, targetChars)).size();
    }

    /// @brief Reuses or re-seeds the runner's cached incremental `NgramProposer` (`REQ-020-02`).
    [[nodiscard]] static speculative::NgramProposer& syncCachedProposer(
        Qwen4ExpModelRunner& runner,
        const speculative::NgramConfig& specCfg,
        std::span<const std::uint32_t> promptIds)
    {
        const bool canReuse = runner.m_cachedProposer.has_value()
            && sameNgramConfig(runner.m_cachedProposer->config(), specCfg)
            && (runner.m_cachedProposerTokens.size() <= promptIds.size())
            && std::equal(runner.m_cachedProposerTokens.begin(), runner.m_cachedProposerTokens.end(), promptIds.begin());
        if (canReuse) {
            const std::size_t prefixLen = runner.m_cachedProposerTokens.size();
            if (prefixLen < promptIds.size()) {
                const std::span<const std::uint32_t> delta = promptIds.subspan(prefixLen);
                runner.m_cachedProposer->observe(delta);
                runner.m_cachedProposerTokens.insert(runner.m_cachedProposerTokens.end(), delta.begin(), delta.end());
            }
            return *runner.m_cachedProposer;
        }
        runner.m_cachedProposer.emplace(speculative::NgramProposer::seeded(specCfg, promptIds));
        runner.m_cachedProposerTokens.assign(promptIds.begin(), promptIds.end());
        return *runner.m_cachedProposer;
    }

    /// @brief Observes committed tokens in the cached proposer and mirrors `m_cachedProposerTokens` (`REQ-020-02`).
    static void observeProposerTokens(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens)
    {
        if (tokens.empty() || !runner.m_cachedProposer.has_value()) {
            return;
        }
        runner.m_cachedProposer->observe(tokens);
        runner.m_cachedProposerTokens.insert(runner.m_cachedProposerTokens.end(), tokens.begin(), tokens.end());
    }

    /// @brief Samples a token under greedy or stochastic point-mass speculation (`REQ-020-02`, `REQ-021-02`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> samplePointSpecToken(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DeterministicSpecState& spec,
        std::span<const std::uint32_t> seen,
        std::size_t stepIndex)
    {
        if (spec.isGreedy) {
            return runner.sampleNextToken(*ctx.request, seen, stepIndex);
        }
        TokenProbList dist;
        const std::expected<void, herald::types::APIError> ok = runner.buildSamplingDistribution(*ctx.request, seen, dist);
        if (!ok.has_value()) {
            return std::unexpected(ok.error());
        }
        return sampleFromDistribution(dist, spec.rng);
    }

    /// @brief Checks one deterministic draft slot under greedy or exact Leviathan point-mass rules (`REQ-020-02`, `REQ-021-02`).
    [[nodiscard]] static std::expected<std::optional<std::uint32_t>, herald::types::APIError> checkDeterministicDraftSlot(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DeterministicSpecState& spec,
        std::optional<std::uint32_t> draftTok,
        std::size_t stepIndex)
    {
        if (spec.isGreedy) {
            const std::expected<std::uint32_t, herald::types::APIError> tid = runner.sampleNextToken(*ctx.request, ctx.evalSeen, stepIndex);
            if (!tid.has_value()) {
                return std::unexpected(tid.error());
            }
            return (draftTok.has_value() && (*tid == *draftTok)) ? std::optional<std::uint32_t> { } : std::optional<std::uint32_t> { *tid };
        }
        TokenProbList targetDist;
        const std::expected<void, herald::types::APIError> ok = runner.buildSamplingDistribution(*ctx.request, ctx.evalSeen, targetDist);
        if (!ok.has_value()) {
            return std::unexpected(ok.error());
        }
        if (!draftTok.has_value()) {
            return std::optional<std::uint32_t> { sampleFromDistribution(targetDist, spec.rng) };
        }
        const double pDraft = lookupDistProb(targetDist, *draftTok);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (u(spec.rng) < pDraft) {
            return std::optional<std::uint32_t> { };
        }
        const TokenProbList pointDraft { { *draftTok, 1.0 } };
        return std::optional<std::uint32_t> { resampleMtpResidual(targetDist, pointDraft, spec.rng) };
    }

    /// @brief Uploads unseen token IDs and invokes `applyTokenPenalties` on one device (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> applyPenaltiesOne(
        DeviceSlot& dev,
        std::pair<std::size_t, std::size_t> shardRange,
        std::span<const std::uint32_t> seenIds,
        const SamplingSettings& cfg) noexcept
    {
        if (!cfg.hasPenalties) {
            return { };
        }
        if (seenIds.size() > dev.seenTokensCap) {
            const std::size_t newCap                                       = std::max<std::size_t>(1024, std::max(seenIds.size(), dev.seenTokensCap * 2));
            const std::expected<compute::BufferId, compute::ErrorCode> buf = dev.backend->allocate(newCap * sizeof(std::uint32_t));
            if (!buf) {
                return std::unexpected(detail::runnerError("Failed to allocate seen-token buffer", "alloc_failed"));
            }
            detail::releaseComputeBuffer(*dev.backend, dev.bufSeenTokens);
            dev.bufSeenTokens.value = buf->value;
            dev.seenTokensCap       = newCap;
            dev.uploadedSeenCount   = 0;
        }
        if (dev.uploadedSeenCount < seenIds.size()) {
            const std::span<const std::uint32_t> delta            = seenIds.subspan(dev.uploadedSeenCount);
            const std::expected<void, herald::types::APIError> up = detail::wrapCompute(dev.backend->upload(dev.bufSeenTokens, std::as_bytes(delta), dev.uploadedSeenCount * sizeof(std::uint32_t)));
            if (!up) {
                return up;
            }
            dev.uploadedSeenCount = seenIds.size();
        }
        return detail::wrapCompute(dev.backend->applyTokenPenalties({ dev.bufLogits, shardRange.first, dev.bufSeenTokens, seenIds.size(), cfg.repPenalty, cfg.presencePenalty, shardRange.second }));
    }

    /// @brief Computes greedy argmax across PP or TP devices (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> selectGreedyToken(Qwen4ExpModelRunner& runner)
    {
        if (!runner.m_tensorParallel) {
            DeviceSlot& dev                                      = runner.m_devices[runner.m_outputDeviceIdx];
            const std::expected<void, herald::types::APIError> a = detail::wrapCompute(dev.backend->argmax(dev.bufArgmaxVal, dev.bufArgmaxIdx, dev.bufLogits, runner.m_config.vocabSize));
            if (!a) {
                return std::unexpected(a.error());
            }
            std::uint32_t bestId                                 = 0;
            const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev.backend->download(dev.bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1))));
            return d ? std::expected<std::uint32_t, herald::types::APIError>(bestId) : std::unexpected(d.error());
        }
        std::vector<float> vals(runner.m_tpSize, -std::numeric_limits<float>::infinity());
        std::vector<std::uint32_t> idxs(runner.m_tpSize, 0);
        const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                       = runner.m_devices[r];
            const std::expected<void, herald::types::APIError> a2 = detail::wrapCompute(dev.backend->argmax(dev.bufArgmaxVal, dev.bufArgmaxIdx, dev.bufLogits, runner.m_lmHeadShards[r].rows));
            if (!a2) {
                return a2;
            }
            const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(dev.backend->download(dev.bufArgmaxVal, std::as_writable_bytes(std::span(&vals[r], 1))));
            if (!dv) {
                return dv;
            }
            return detail::wrapCompute(dev.backend->download(dev.bufArgmaxIdx, std::as_writable_bytes(std::span(&idxs[r], 1))));
        });
        if (!ok) {
            return std::unexpected(ok.error());
        }
        std::uint32_t bestId = static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[0]) + idxs[0];
        float bestVal        = vals[0];
        for (std::size_t r = 1; r < runner.m_tpSize; ++r) {
            const std::uint32_t candId = static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[r]) + idxs[r];
            if ((vals[r] > bestVal) || ((std::abs(vals[r] - bestVal) <= 0.0F) && (candId < bestId))) {
                bestVal = vals[r];
                bestId  = candId;
            }
        }
        return bestId;
    }

    /// @brief Gathers top-K candidates from device(s) scaled by `effTemp` (`REQ-019-07`).
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherTopKCandidates(
        Qwen4ExpModelRunner& runner,
        std::size_t topK,
        float effTemp)
    {
        const std::size_t k = std::min<std::size_t>(topK, runner.m_config.vocabSize);
        if (!runner.m_tensorParallel) {
            DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
            std::array<float, 256> vals { };
            std::array<std::uint32_t, 256> ids { };
            const std::expected<void, herald::types::APIError> t2 = detail::wrapCompute(outDev.backend->topKSelect(outDev.bufTopKVals, outDev.bufTopKIds, outDev.bufLogits, runner.m_config.vocabSize, k));
            if (!t2) {
                return std::unexpected(t2.error());
            }
            const std::expected<void, herald::types::APIError> dv2 = detail::wrapCompute(outDev.backend->download(outDev.bufTopKVals, std::as_writable_bytes(std::span(vals.data(), k))));
            if (!dv2) {
                return std::unexpected(dv2.error());
            }
            const std::expected<void, herald::types::APIError> di = detail::wrapCompute(outDev.backend->download(outDev.bufTopKIds, std::as_writable_bytes(std::span(ids.data(), k))));
            if (!di) {
                return std::unexpected(di.error());
            }
            LogitPairVec cand;
            cand.reserve(k);
            for (std::size_t i = 0; i < k; ++i) {
                cand.emplace_back(vals[i] / effTemp, ids[i]);
            }
            return cand;
        }
        return gatherTopKTp(runner, k, effTemp);
    }

    /// @brief Gathers top-K candidates across TP shards and merges (`REQ-019-07`).
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherTopKTp(
        Qwen4ExpModelRunner& runner,
        std::size_t k,
        float effTemp)
    {
        std::vector<std::vector<float>> shardVals(runner.m_tpSize);
        std::vector<std::vector<std::uint32_t>> shardIds(runner.m_tpSize);
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            const std::size_t localK = std::min<std::size_t>(k, runner.m_lmHeadShards[r].rows);
            shardVals[r].resize(localK);
            shardIds[r].resize(localK);
        }
        const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                       = runner.m_devices[r];
            const std::expected<void, herald::types::APIError> t2 = detail::wrapCompute(dev.backend->topKSelect(dev.bufTopKVals, dev.bufTopKIds, dev.bufLogits, runner.m_lmHeadShards[r].rows, shardVals[r].size()));
            if (!t2) {
                return t2;
            }
            const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(dev.backend->download(dev.bufTopKVals, std::as_writable_bytes(std::span(shardVals[r]))));
            if (!dv) {
                return dv;
            }
            return detail::wrapCompute(dev.backend->download(dev.bufTopKIds, std::as_writable_bytes(std::span(shardIds[r]))));
        });
        if (!ok) {
            return std::unexpected(ok.error());
        }
        LogitPairVec cand;
        cand.reserve(runner.m_tpSize * k);
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            const std::uint32_t off = static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[r]);
            for (std::size_t i = 0; i < shardVals[r].size(); ++i) {
                cand.emplace_back(shardVals[r][i], off + shardIds[r][i]);
            }
        }
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k), cand.end(), rankLogitPairDesc);
        cand.resize(k);
        for (LogitPair& p : cand) {
            p.first /= effTemp;
        }
        return cand;
    }

    /// @brief Downloads full vocabulary logits and sorts top candidates (`REQ-019-07`).
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherFullVocabCandidates(
        Qwen4ExpModelRunner& runner,
        std::size_t topK,
        float effTemp)
    {
        std::vector<float> logits(runner.m_config.vocabSize);
        if (!runner.m_tensorParallel) {
            DeviceSlot& outDev                                   = runner.m_devices[runner.m_outputDeviceIdx];
            const std::expected<void, herald::types::APIError> d = detail::wrapCompute(outDev.backend->download(outDev.bufLogits, std::as_writable_bytes(std::span(logits))));
            if (!d) {
                return std::unexpected(d.error());
            }
        } else {
            const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) {
                return detail::wrapCompute(runner.m_devices[r].backend->download(runner.m_devices[r].bufLogits, std::as_writable_bytes(std::span<float>(logits.data() + runner.m_lmHeadRowOffsets[r], runner.m_lmHeadShards[r].rows))));
            });
            if (!ok) {
                return std::unexpected(ok.error());
            }
        }
        LogitPairVec cand;
        cand.reserve(logits.size());
        for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(logits.size()); ++i) {
            cand.emplace_back(logits[i] / effTemp, i);
        }
        const std::size_t keep = std::min<std::size_t>(topK > 0 ? topK : cand.size(), cand.size());
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(), rankLogitPairDesc);
        cand.resize(keep);
        return cand;
    }

    /// @brief Gathers candidates (on-device top-K or host fallback) (`REQ-019-07`).
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherCandidates(
        Qwen4ExpModelRunner& runner,
        const SamplingSettings& cfg,
        float effTemp)
    {
        if ((cfg.topK >= 1) && (cfg.topK <= 256)) {
            return gatherTopKCandidates(runner, cfg.topK, effTemp);
        }
        return gatherFullVocabCandidates(runner, cfg.topK, effTemp);
    }

    /// @brief Searches `m_prefixCache` for the longest strict prefix of `promptIds` (`REQ-019-07`).
    [[nodiscard]] static std::pair<std::size_t, std::size_t> findLongestCachedPrefix(
        const Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> promptIds) noexcept
    {
        std::size_t bestLen = 0;
        std::size_t bestIdx = runner.m_prefixCache.size();
        for (std::size_t i = 0; i < runner.m_prefixCache.size(); ++i) {
            const std::vector<std::uint32_t>& toks = runner.m_prefixCache[i].tokens;
            if ((toks.size() > bestLen) && (toks.size() < promptIds.size()) && std::equal(toks.begin(), toks.end(), promptIds.begin())) {
                bestLen = toks.size();
                bestIdx = i;
            }
        }
        return { bestIdx, bestLen };
    }

    /// @brief Restores the longest prefix cache hit or live continuation (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> resolvePrefix(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> promptIds)
    {
        if ((runner.m_options.prefixCacheSlots == 0) || (promptIds.size() <= 1)) {
            runner.resetState();
            return 0U;
        }
        const std::pair<std::size_t, std::size_t> best = findLongestCachedPrefix(runner, promptIds);
        const bool livePrefix                          = !runner.m_mtpActive && !runner.m_liveTokens.empty() && (runner.m_liveTokens.size() < promptIds.size())
            && std::equal(runner.m_liveTokens.begin(), runner.m_liveTokens.end(), promptIds.begin());
        if (livePrefix && (runner.m_liveTokens.size() >= best.second)) {
            runner.m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
            runner.m_prefixCacheTokensReusedAtomic.fetch_add(runner.m_liveTokens.size(), std::memory_order_relaxed);
            return runner.m_liveTokens.size();
        }
        if (best.first >= runner.m_prefixCache.size()) {
            runner.resetState();
            runner.m_prefixCacheMissesAtomic.fetch_add(1, std::memory_order_relaxed);
            return 0U;
        }
        return restoreMatchedSnapshot(runner, best.first, best.second);
    }

    /// @brief Restores matched snapshot index `bestIdx` with append-only skip when valid (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> restoreMatchedSnapshot(
        Qwen4ExpModelRunner& runner,
        std::size_t bestIdx,
        std::size_t bestLen)
    {
        PrefixSnapshot& best = runner.m_prefixCache[bestIdx];
        best.lastUsedTick    = ++runner.m_prefixCacheTick;
        if (runner.m_liveTokens != best.tokens) {
            const bool skip = !runner.m_liveTokens.empty() && (best.tokens.size() <= runner.m_liveTokens.size())
                && std::equal(best.tokens.begin(), best.tokens.end(), runner.m_liveTokens.begin());
            const std::expected<void, herald::types::APIError> ok = runner.restorePrefixSnapshot(best, skip);
            if (!ok) {
                runner.m_liveTokens.clear();
                return std::unexpected(ok.error());
            }
        }
        runner.m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
        runner.m_prefixCacheTokensReusedAtomic.fetch_add(bestLen, std::memory_order_relaxed);
        return bestLen;
    }

    /// @brief Returns `true` when all DFlash2 target layers reside on GPU 1 (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static bool dflashTargetsOnGpu1(const Qwen4ExpModelRunner& runner) noexcept
    {
        if (runner.m_dflash == nullptr) {
            return true;
        }
        return std::all_of(runner.m_dflash->config().targetLayers.begin(), runner.m_dflash->config().targetLayers.end(), [&](std::uint32_t tl) noexcept {
            return (tl < runner.m_layers.size()) && (runner.m_layers[tl].deviceIdx == 1);
        });
    }

    /// @brief Returns `true` when 2-GPU pipeline topology and layer counts are eligible (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static bool is2GpuPipelineTopology(const Qwen4ExpModelRunner& runner) noexcept
    {
        return !runner.m_tensorParallel && (runner.m_devices.size() == 2) && (runner.m_outputDeviceIdx == 1)
            && (runner.m_perDeviceLayerCounts[0] > 0) && (runner.m_perDeviceLayerCounts[1] > 0);
    }

    /// @brief Returns `true` when `layer` is valid for 2-GPU pipelined prefill (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static bool isPipeLayerValid(const LayerWeights& layer, std::size_t il, std::size_t ppSplit) noexcept
    {
        const bool badSplit = (layer.deviceIdx == 0) && (ppSplit != il);
        const bool badPle   = layer.hasPle && (layer.pleConvRingDev == compute::invalidBufferId);
        return !badSplit && (layer.deviceIdx <= 1) && layer.moeOnDevice && !badPle;
    }

    /// @brief Computes `(eligible, ppSplit)` for 2-GPU chunk-pipelined prefill (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static std::pair<bool, std::size_t> check2GpuPipeline(const Qwen4ExpModelRunner& runner) noexcept
    {
        if (!is2GpuPipelineTopology(runner)) {
            return { false, 0 };
        }
        std::size_t ppSplit = 0;
        for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
            const LayerWeights& layer = runner.m_layers[il];
            if (!isPipeLayerValid(layer, il, ppSplit)) {
                return { false, 0 };
            }
            ppSplit += (layer.deviceIdx == 0) ? 1U : 0U;
        }
        return dflashTargetsOnGpu1(runner) ? std::pair<bool, std::size_t> { true, ppSplit } : std::pair<bool, std::size_t> { false, 0 };
    }

    /// @brief Micro-chunk descriptor for 2-GPU pipelined prefill (`REQ-019-07`).
    struct PipeChunk {
        std::size_t pos { 0 };
        std::size_t len { 0 };
        bool isLast { false };
    };

    /// @brief Executes one overlapped 2-GPU pipelined prefill span (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> run2GpuPipeSpan(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::pair<std::size_t, std::size_t> span,
        std::pair<std::size_t, std::size_t> splitChunk)
    {
        std::vector<PipeChunk> chunks;
        for (std::size_t p = span.first; p < span.second; p += splitChunk.second) {
            const std::size_t n = std::min(splitChunk.second, span.second - p);
            chunks.push_back(PipeChunk { .pos = p, .len = n, .isLast = (p + n == ctx.promptIds.size()) });
        }
        const std::expected<void, herald::types::APIError> kv = runner.ensureKvCapacity(span.second);
        if (!kv) {
            runner.m_liveTokens.clear();
            return kv;
        }
        for (std::size_t d = 0; d < 2; ++d) {
            const bool needsPle                                   = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) { return (layer.deviceIdx == d) && layer.hasPle; });
            const std::expected<void, herald::types::APIError> bb = runner.ensureBatchBuffers(runner.m_devices[d], needsPle);
            if (!bb) {
                runner.m_liveTokens.clear();
                return bb;
            }
        }
        return drive2GpuPipeChunks(runner, ctx, chunks, splitChunk);
    }

    /// @brief Joins an active stage-1 thread and checks stage results (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> joinAndCheckPipeStages(
        Qwen4ExpModelRunner& runner,
        std::thread& s1Thread,
        const std::expected<void, herald::types::APIError>& s1Res,
        const std::expected<void, herald::types::APIError>& s0Res)
    {
        if (s1Thread.joinable()) {
            s1Thread.join();
        }
        if (!s1Res.has_value() || !s0Res.has_value()) {
            runner.m_liveTokens.clear();
            return s1Res.has_value() ? s0Res : s1Res;
        }
        return { };
    }

    /// @brief Overlaps stage 0 and stage 1 threads across `chunks` (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> drive2GpuPipeChunks(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        const std::vector<PipeChunk>& chunks,
        std::pair<std::size_t, std::size_t> splitChunk)
    {
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        std::array<std::vector<float>, 2> handoff;
        handoff[0].resize(splitChunk.second * hcDim);
        handoff[1].resize(splitChunk.second * hcDim);
        std::expected<void, herald::types::APIError> s1Res;
        std::thread s1Thread;
        PipeChunk prev { };
        bool hasPrev = false;
        for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
            if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
                (void)joinAndCheckPipeStages(runner, s1Thread, s1Res, { });
                return std::unexpected(detail::runnerError("Generation aborted due to server shutdown", "server_shutdown"));
            }
            const PipeChunk ch = chunks[ci];
            const std::span<const std::uint32_t> toks(ctx.promptIds.data() + ch.pos, ch.len);
            const std::span<const std::uint32_t> prior(ctx.promptIds.data(), ch.pos);
            const std::expected<void, herald::types::APIError> s0Res = runner.runPrefillLayerRange(Qwen4ExpModelRunner::PrefillRangeArgs { 0, 0, splitChunk.first, toks, ch.pos, true, false, false, handoff[ci & 1], prior });
            const std::expected<void, herald::types::APIError> chk   = joinAndCheckPipeStages(runner, s1Thread, s1Res, s0Res);
            if (!chk.has_value()) {
                return chk;
            }
            if ((runner.m_dflash != nullptr) && hasPrev) {
                const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(prev.len, prev.pos);
                if (!fl.has_value()) {
                    runner.m_liveTokens.clear();
                    return fl;
                }
            }
            prev     = ch;
            hasPrev  = true;
            s1Thread = std::thread([&runner, ci, ch, toks, prior, &handoff, &s1Res]() {
                s1Res = runner.runPrefillLayerRange(Qwen4ExpModelRunner::PrefillRangeArgs { 1, runner.m_layers.size() - runner.m_perDeviceLayerCounts[1], runner.m_layers.size(), toks, ch.pos, false, true, ch.isLast, handoff[ci & 1], prior });
            });
        }
        const std::expected<void, herald::types::APIError> fin = joinAndCheckPipeStages(runner, s1Thread, s1Res, { });
        if (!fin.has_value()) {
            return fin;
        }
        return ((runner.m_dflash != nullptr) && hasPrev) ? runner.flushDflashTap(prev.len, prev.pos) : std::expected<void, herald::types::APIError> { };
    }

    /// @brief Advances prompt prefill by one pipelined span or single chunk (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> advancePrefillSpan(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::pair<bool, std::size_t> pipe,
        std::pair<std::size_t, std::size_t> curSpanEnd,
        std::size_t maxChunk)
    {
        const std::size_t cur       = curSpanEnd.first;
        const std::size_t spanEnd   = curSpanEnd.second;
        const std::size_t pipeChunk = computePipeChunkLen(spanEnd - cur, maxChunk);
        if (pipe.first && ((spanEnd - cur) >= 256) && ((spanEnd - cur) > pipeChunk)) {
            const std::expected<void, herald::types::APIError> pr = run2GpuPipeSpan(runner, ctx, { cur, spanEnd }, { pipe.second, pipeChunk });
            if (!pr.has_value()) {
                return std::unexpected(pr.error());
            }
            for (std::size_t p = cur; p < spanEnd; ++p) {
                runner.m_tokHistory.push_back(ctx.promptIds[p]);
                runner.m_liveTokens.push_back(ctx.promptIds[p]);
            }
            return spanEnd;
        }
        const std::size_t end                                 = std::min(cur + maxChunk, spanEnd);
        const std::expected<void, herald::types::APIError> ch = runSinglePrefillChunk(runner, ctx, cur, end);
        return ch.has_value() ? std::expected<std::size_t, herald::types::APIError>(end) : std::unexpected(ch.error());
    }

    /// @brief Runs prompt prefill as one unbroken span with a single end-of-prefill snapshot (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runPromptPrefill(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::pair<std::size_t, std::size_t> checkpoints)
    {
        (void)checkpoints;
        const std::size_t maxChunk              = std::clamp<std::size_t>(runner.m_options.maxPrefillBatch, 1, Qwen4ExpModelRunner::kMaxPrefillBatch);
        const std::pair<bool, std::size_t> pipe = check2GpuPipeline(runner);
        const bool cacheOn                      = (runner.m_options.prefixCacheSlots > 0);
        std::size_t cur                         = ctx.startPos;
        while (cur < ctx.promptIds.size()) {
            if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
                return std::unexpected(detail::runnerError("Generation aborted due to server shutdown", "server_shutdown"));
            }
            const std::expected<std::size_t, herald::types::APIError> nextCur = advancePrefillSpan(runner, ctx, pipe, { cur, ctx.promptIds.size() }, maxChunk);
            if (!nextCur.has_value()) {
                return std::unexpected(nextCur.error());
            }
            cur = *nextCur;
        }
        return cacheOn ? runner.capturePrefixSnapshot(ctx.promptIds) : std::expected<void, herald::types::APIError> { };
    }

    /// @brief Runs one standard prefill chunk `[cur, end)` and flushes DFlash tap (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSinglePrefillChunk(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::size_t cur,
        std::size_t end)
    {
        const bool isLast = (end == ctx.promptIds.size());
        const std::span<const std::uint32_t> chunk(ctx.promptIds.data() + cur, end - cur);
        const std::expected<void, herald::types::APIError> res = (chunk.size() > 1)
            ? runner.forwardPrefillBatch(chunk, cur, isLast)
            : runner.forwardToken(chunk[0], cur, isLast);
        if (!res) {
            runner.m_liveTokens.clear();
            return res;
        }
        if (runner.m_dflash) {
            const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(chunk.size(), cur);
            if (!fl) {
                runner.m_liveTokens.clear();
                return fl;
            }
        }
        for (const std::uint32_t tok : chunk) {
            runner.m_liveTokens.push_back(tok);
        }
        return { };
    }

    /// @brief Emits an initial header-flush sentinel or periodic SSE keep-alive while output is buffered (`REQ-003-02`, `REQ-003-03`).
    static void emitEmptySentinelOrKeepAlive(SessionCtx& ctx, bool forwardedAny)
    {
        if (forwardedAny) {
            ctx.silentBufferedTokens = 0U;
            return;
        }
        ++ctx.silentBufferedTokens;
        if (ctx.cancelled || (ctx.onToken == nullptr) || (*ctx.onToken == nullptr)) {
            return;
        }
        if (!ctx.emittedStreamEvent) {
            ctx.emittedStreamEvent   = true;
            ctx.silentBufferedTokens = 0U;
            const herald::types::TokenEvent sentinel;
            if (!(*ctx.onToken)(sentinel)) {
                ctx.cancelled = true;
            }
            return;
        }
        if (ctx.silentBufferedTokens >= 32U) {
            ctx.silentBufferedTokens = 0U;
            const herald::types::TokenEvent keepAlive;
            if (!(*ctx.onToken)(keepAlive)) {
                ctx.cancelled = true;
            }
        }
    }

    /// @brief Decodes and emits one generated token through stop/thinking/tool parsers (`REQ-013-05`, `REQ-016-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitToken(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::uint32_t tokId)
    {
        if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
            ctx.cancelled = true;
            ctx.hitStop   = true;
            return { };
        }
        if (runner.m_tokenizer.isStopToken(tokId)) {
            ctx.hitStop = true;
            ctx.reason  = herald::types::FinishReason::Stop;
            return { };
        }
        std::expected<std::string, tokenizer::ErrorCode> piece = runner.m_tokenizer.decodeToken(tokId, true);
        if (!piece) {
            return std::unexpected(detail::runnerError("Failed to decode token", "decode_error"));
        }
        if (piece->empty()) {
            const std::expected<std::string, tokenizer::ErrorCode> raw = runner.m_tokenizer.decodeToken(tokId, false);
            if (raw.has_value() && isControlDelimiter(*raw)) {
                piece = *raw;
            }
        }
        ctx.generated.push_back(tokId);
        if (ctx.uniqueSeenSet.insert(tokId).second) {
            ctx.uniqueSeenIds.push_back(tokId);
        }
        std::string emit = *piece;
        ctx.fullText.append(emit);
        if (matchStopSequences(ctx.request->stop, ctx.fullText, emit)) {
            ctx.hitStop = true;
            ctx.reason  = herald::types::FinishReason::Stop;
        }
        bool forwardedAny = false;
        for (const herald::types::TokenEvent& tev : ctx.thinkParser.feed(emit)) {
            if (!routeThinkingEvent(tev, *ctx.onToken, ctx.toolParser, ctx.emittedStreamEvent, forwardedAny)) {
                ctx.cancelled = true;
                break;
            }
        }
        emitEmptySentinelOrKeepAlive(ctx, forwardedAny);
        return { };
    }

    /// @brief Appends `tok` to `ctx.evalSeen` when not yet tracked (`REQ-019-07`).
    static void appendEvalUnique(SessionCtx& ctx, std::size_t baseCommitted, std::uint32_t tok)
    {
        if (ctx.uniqueSeenSet.contains(tok)) {
            return;
        }
        for (std::size_t i = baseCommitted; i < ctx.evalSeen.size(); ++i) {
            if (ctx.evalSeen[i] == tok) {
                return;
            }
        }
        ctx.evalSeen.push_back(tok);
    }

    /// @brief Resets `uploadedSeenCount` down to `baseCommitted` when penalties are active (`REQ-019-07`).
    static void resetSeenUploads(Qwen4ExpModelRunner& runner, const SessionCtx& ctx, std::size_t baseCommitted) noexcept
    {
        if (!ctx.hasPenaltiesReq) {
            return;
        }
        for (std::size_t i = 0; i < runner.m_devices.size(); ++i) {
            runner.m_devices[i].uploadedSeenCount = std::min(runner.m_devices[i].uploadedSeenCount, baseCommitted);
        }
    }

    /// @brief Copies verification logit slice `s` into `bufLogits` across PP or TP devices (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> copyVerifyLogitSlice(
        Qwen4ExpModelRunner& runner,
        const SessionCtx& ctx,
        std::size_t s,
        std::size_t baseCommitted) noexcept
    {
        if (!runner.m_tensorParallel) {
            DeviceSlot& outDev                                    = runner.m_devices[runner.m_outputDeviceIdx];
            const std::expected<void, herald::types::APIError> cp = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufLogits, outDev.bufVerifyLogits, s * runner.m_config.vocabSize, runner.m_config.vocabSize));
            if (ctx.hasPenaltiesReq) {
                outDev.uploadedSeenCount = std::min(outDev.uploadedSeenCount, baseCommitted);
            }
            return cp;
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                       = runner.m_devices[r];
            const std::size_t rows                                = runner.m_lmHeadShards[r].rows;
            const std::expected<void, herald::types::APIError> cp = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufLogits, dev.bufVerifyLogits, s * rows, rows));
            if (ctx.hasPenaltiesReq) {
                dev.uploadedSeenCount = std::min(dev.uploadedSeenCount, baseCommitted);
            }
            return cp;
        });
    }

    /// @brief Copies hidden buffer into `bufMtpBatchH` across PP or TP devices (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> copyHiddenToBatchH(
        Qwen4ExpModelRunner& runner,
        bool fromLast,
        std::size_t count) noexcept
    {
        const std::size_t bytes = count * static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
        if (!runner.m_tensorParallel) {
            DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
            return detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpBatchH, fromLast ? outDev.bufMtpLastHidden : outDev.bufBatchResHc, bytes));
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            return detail::wrapCompute(dev.backend->copyBuffer(dev.bufMtpBatchH, fromLast ? dev.bufMtpLastHidden : dev.bufBatchResHc, bytes));
        });
    }

    /// @brief Runs standard autoregressive decode loop (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runStandardLoop(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx)
    {
        for (std::uint64_t step = 0; (step < ctx.maxNew) && !ctx.cancelled && !ctx.hitStop; ++step) {
            if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
                ctx.cancelled = true;
                ctx.hitStop   = true;
                break;
            }
            const std::expected<std::uint32_t, herald::types::APIError> nextId = runner.sampleNextToken(*ctx.request, ctx.uniqueSeenIds, ctx.generated.size());
            if (!nextId) {
                return std::unexpected(nextId.error());
            }
            const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, *nextId);
            if (!em) {
                return em;
            }
            if (!ctx.hitStop && !ctx.cancelled && (step + 1 < ctx.maxNew) && (ctx.pos < runner.m_options.maxContextTokens)) {
                ctx.decodeStart                                       = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
                const std::expected<void, herald::types::APIError> fw = runner.forwardToken(*nextId, ctx.pos++, true);
                if (!fw) {
                    runner.m_liveTokens.clear();
                    return fw;
                }
                runner.m_liveTokens.push_back(*nextId);
            }
        }
        return { };
    }

    /// @brief Advances one single token during fallback in speculative loops (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepOneWithOptionalTap(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::uint32_t anchor,
        bool flushTap,
        DeterministicSpecState* spec = nullptr)
    {
        const std::expected<void, herald::types::APIError> fw = runner.forwardToken(anchor, ctx.pos, true);
        if (!fw) {
            runner.m_liveTokens.clear();
            return std::unexpected(fw.error());
        }
        if (flushTap) {
            const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(1, ctx.pos);
            if (!fl) {
                runner.m_liveTokens.clear();
                return std::unexpected(fl.error());
            }
        }
        runner.m_liveTokens.push_back(anchor);
        ++ctx.pos;
        if (spec != nullptr) {
            return samplePointSpecToken(runner, ctx, *spec, ctx.uniqueSeenIds, ctx.generated.size());
        }
        return runner.sampleNextToken(*ctx.request, ctx.uniqueSeenIds, ctx.generated.size());
    }

    /// @brief Mutable state for DFlash2 speculative drafting and Leviathan verification (`REQ-021-02`).
    struct DflashLoopState {
        DeterministicSpecState spec;
        std::vector<DFlash2SlotDist> draftDists;
        std::size_t adaptiveMaxDrafts { 0 };
        std::size_t blkCap { 0 };
        std::size_t lowGainStreak { 0 };
        std::size_t blocksObserved { 0 };
        std::size_t cooldownLeft { 0 };
        std::size_t cooldownSpan { 8U };
        std::size_t lastAccepted { 0 };
        std::size_t lastProposed { 0 };
        double emaSingleUs { 26000.0 };
        double emaDflashTokUs { 22000.0 };
        bool hasSingleSample { false };
    };

    /// @brief Updates the measured single-token step latency EMA for the DFlash2 circuit-breaker (`REQ-021-02`).
    static void recordSingleDflashTiming(DflashLoopState& st, double stepUs) noexcept
    {
        st.emaSingleUs     = st.hasSingleSample ? (0.75 * st.emaSingleUs + 0.25 * stepUs) : stepUs;
        st.hasSingleSample = true;
    }

    /// @brief Keeps Sparse-MoE DFlash2 drafts within the `batch <= 4` Wave32 `matmat_small` sweet spot (`REQ-021-02`).
    static void updateDflashDraftCap(DflashLoopState& st, std::pair<std::size_t, std::size_t> accProp) noexcept
    {
        (void)accProp;
        st.adaptiveMaxDrafts = std::min<std::size_t>(st.blkCap, 3U);
    }

    /// @brief Updates DFlash2 throughput EMA and trips an adaptive cooldown on sustained slowdown (`REQ-021-02`).
    static void recordDflashBlockOutcome(
        DflashLoopState& st,
        std::pair<std::size_t, std::size_t> accProp,
        double blockUs,
        bool isSparseMoe) noexcept
    {
        if (!isSparseMoe || (accProp.second == 0U)) {
            return;
        }
        const double tokUs = blockUs / static_cast<double>(accProp.first + 1U);
        st.emaDflashTokUs  = 0.70 * st.emaDflashTokUs + 0.30 * tokUs;
        ++st.blocksObserved;
        updateDflashDraftCap(st, accProp);
        if (!st.hasSingleSample || (st.blocksObserved < 3U)) {
            return;
        }
        if ((accProp.first > 0U) && ((st.emaDflashTokUs * 100.0) <= (st.emaSingleUs * 102.0))) {
            st.lowGainStreak = 0U;
            return;
        }
        ++st.lowGainStreak;
        if (st.lowGainStreak >= 2U) {
            st.cooldownLeft  = 96U;
            st.lowGainStreak = 0U;
        }
    }

    /// @brief Reduces per-rank argmax candidates into global greedy token IDs per slot (`REQ-019-06`, `REQ-021-02`).
    static void reduceTpVerifyGreedyIds(
        const Qwen4ExpModelRunner& runner,
        std::size_t slotCount,
        const std::vector<std::vector<float>>& rankVals,
        const std::vector<std::vector<std::uint32_t>>& rankIds,
        std::vector<std::uint32_t>& outIds)
    {
        outIds.resize(slotCount);
        for (std::size_t s = 0U; s < slotCount; ++s) {
            float bestVal         = rankVals[0][s];
            std::uint32_t bestIdx = rankIds[0][s] + static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[0]);
            for (std::size_t r = 1U; r < runner.m_tpSize; ++r) {
                const std::uint32_t gid = rankIds[r][s] + static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[r]);
                const bool tiedLower    = !(rankVals[r][s] < bestVal) && !(rankVals[r][s] > bestVal) && (gid < bestIdx);
                if ((rankVals[r][s] > bestVal) || tiedLower) {
                    bestVal = rankVals[r][s];
                    bestIdx = gid;
                }
            }
            outIds[s] = bestIdx;
        }
    }

    /// @brief Computes per-slot argmax on one device using `argmaxBatch` with per-slot fallback (`REQ-021-02`).
    [[nodiscard]] static bool runVerifyArgmaxOnDevice(
        DeviceSlot& dev,
        std::size_t vocabLen,
        std::size_t slotCount) noexcept
    {
        const std::expected<void, compute::ErrorCode> batchRes = dev.backend->argmaxBatch({ dev.bufVerifyTopKVals, dev.bufVerifyTopKIds, dev.bufVerifyLogits, vocabLen, slotCount });
        if (batchRes.has_value()) {
            return true;
        }
        if (batchRes.error() != compute::ErrorCode::NotSupported) {
            return false;
        }
        for (std::size_t s = 0U; s < slotCount; ++s) {
            const bool kOk = dev.backend->copyFloatSlice(dev.bufLogits, dev.bufVerifyLogits, s * vocabLen, vocabLen).has_value()
                && dev.backend->argmax(dev.bufArgmaxVal, dev.bufArgmaxIdx, dev.bufLogits, vocabLen).has_value()
                && dev.backend->copyBuffer(dev.bufVerifyTopKVals, dev.bufArgmaxVal, sizeof(float), s * sizeof(float), 0U).has_value()
                && dev.backend->copyBuffer(dev.bufVerifyTopKIds, dev.bufArgmaxIdx, sizeof(std::uint32_t), s * sizeof(std::uint32_t), 0U).has_value();
            if (!kOk) {
                return false;
            }
        }
        return true;
    }

    /// @brief Computes per-slot top-K on one device using `topKSelectBatch` with per-slot fallback (`REQ-021-02`).
    [[nodiscard]] static bool runVerifyTopKOnDevice(
        DeviceSlot& dev,
        std::size_t vocabLen,
        std::pair<std::size_t, std::size_t> kAndStride,
        std::size_t slotCount) noexcept
    {
        const std::size_t kRank  = kAndStride.first;
        const std::size_t stride = kAndStride.second;
        if (kRank == stride) {
            const std::expected<void, compute::ErrorCode> batchRes = dev.backend->topKSelectBatch({ dev.bufVerifyTopKVals, dev.bufVerifyTopKIds, dev.bufVerifyLogits, vocabLen, kRank, slotCount });
            if (batchRes.has_value()) {
                return true;
            }
            if (batchRes.error() != compute::ErrorCode::NotSupported) {
                return false;
            }
        }
        for (std::size_t s = 0U; s < slotCount; ++s) {
            const bool kOk = dev.backend->copyFloatSlice(dev.bufLogits, dev.bufVerifyLogits, s * vocabLen, vocabLen).has_value()
                && dev.backend->topKSelect(dev.bufTopKVals, dev.bufTopKIds, dev.bufLogits, vocabLen, kRank).has_value()
                && dev.backend->copyBuffer(dev.bufVerifyTopKVals, dev.bufTopKVals, kRank * sizeof(float), s * stride * sizeof(float), 0U).has_value()
                && dev.backend->copyBuffer(dev.bufVerifyTopKIds, dev.bufTopKIds, kRank * sizeof(std::uint32_t), s * stride * sizeof(std::uint32_t), 0U).has_value();
            if (!kOk) {
                return false;
            }
        }
        return true;
    }

    /// @brief Prefetches greedy argmax IDs across TP ranks in one parallel download (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyGreedyTp(
        Qwen4ExpModelRunner& runner,
        std::size_t slotCount,
        std::vector<std::uint32_t>& outIds)
    {
        std::vector<std::vector<float>> rankVals(runner.m_tpSize, std::vector<float>(slotCount));
        std::vector<std::vector<std::uint32_t>> rankIds(runner.m_tpSize, std::vector<std::uint32_t>(slotCount));
        const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            if (!runVerifyArgmaxOnDevice(dev, runner.m_lmHeadShards[r].rows, slotCount)) {
                return std::unexpected(detail::runnerError("Failed to batch TP verify argmax", "argmax_failed"));
            }
            (void)dev.backend->flush();
            const bool dlOk = dev.backend->download(dev.bufVerifyTopKVals, std::as_writable_bytes(std::span(rankVals[r]))).has_value()
                && dev.backend->download(dev.bufVerifyTopKIds, std::as_writable_bytes(std::span(rankIds[r]))).has_value();
            return dlOk ? std::expected<void, herald::types::APIError> { } : std::unexpected(detail::runnerError("Failed to download TP verify argmax", "download_failed"));
        });
        if (!ok) {
            return std::unexpected(ok.error());
        }
        reduceTpVerifyGreedyIds(runner, slotCount, rankVals, rankIds, outIds);
        return true;
    }

    /// @brief Prefetches greedy argmax IDs for all verify slots in one blocking download (`REQ-021-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyGreedyPp(
        Qwen4ExpModelRunner& runner,
        const SessionCtx& ctx,
        std::size_t slotCount,
        std::vector<std::uint32_t>& outIds)
    {
        if (ctx.hasPenaltiesReq) {
            return false;
        }
        if (runner.m_tensorParallel) {
            return prefetchVerifyGreedyTp(runner, slotCount, outIds);
        }
        DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
        if (!runVerifyArgmaxOnDevice(outDev, runner.m_config.vocabSize, slotCount)) {
            return std::unexpected(detail::runnerError("Failed to batch verify argmax", "argmax_failed"));
        }
        (void)outDev.backend->flush();
        outIds.resize(slotCount);
        const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(outDev.backend->download(outDev.bufVerifyTopKIds, std::as_writable_bytes(std::span(outIds))));
        return dl ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(dl.error());
    }

    /// @brief Builds normalised per-slot probability distributions from downloaded top-K arrays (`REQ-021-02`).
    static void buildPrefetchedTopKDists(
        const SamplingSettings& cfg,
        std::size_t slotCount,
        std::size_t k,
        std::pair<std::span<const float>, std::span<const std::uint32_t>> raw,
        std::vector<TokenProbList>& outDists)
    {
        const float effTemp = std::max(cfg.temperature, 1e-6F);
        outDists.assign(slotCount, { });
        for (std::size_t s = 0U; s < slotCount; ++s) {
            LogitPairVec cand;
            cand.reserve(k);
            for (std::size_t i = 0U; i < k; ++i) {
                cand.emplace_back(raw.first[s * k + i] / effTemp, raw.second[s * k + i]);
            }
            const std::vector<double> probs = computeTruncatedProbs(cand, cfg.minP, cfg.topP);
            const double renorm             = std::accumulate(probs.begin(), probs.end(), 0.0);
            outDists[s].reserve(probs.size());
            for (std::size_t i = 0U; i < probs.size(); ++i) {
                outDists[s].emplace_back(cand[i].second, (renorm > 0.0) ? (probs[i] / renorm) : (1.0 / static_cast<double>(probs.size())));
            }
        }
    }

    /// @brief Merges per-rank top-K verify candidates into global sorted top-K per slot (`REQ-019-06`, `REQ-021-02`).
    static void mergeTpVerifyTopK(
        const Qwen4ExpModelRunner& runner,
        const SamplingSettings& cfg,
        std::pair<std::size_t, std::size_t> slotK,
        const std::pair<std::vector<std::vector<float>>, std::vector<std::vector<std::uint32_t>>>& perRank,
        std::vector<TokenProbList>& outDists)
    {
        const std::size_t slotCount = slotK.first;
        const std::size_t k         = slotK.second;
        std::vector<float> mergedVals(slotCount * k);
        std::vector<std::uint32_t> mergedIds(slotCount * k);
        for (std::size_t s = 0U; s < slotCount; ++s) {
            LogitPairVec all;
            all.reserve(runner.m_tpSize * k);
            for (std::size_t r = 0U; r < runner.m_tpSize; ++r) {
                const auto rowOff = static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[r]);
                for (std::size_t i = 0U; i < k; ++i) {
                    all.emplace_back(perRank.first[r][s * k + i], perRank.second[r][s * k + i] + rowOff);
                }
            }
            std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(), [](const auto& a, const auto& b) noexcept {
                return (a.first > b.first) || ((a.first == b.first) && (a.second < b.second));
            });
            for (std::size_t i = 0U; i < k; ++i) {
                mergedVals[s * k + i] = all[i].first;
                mergedIds[s * k + i]  = all[i].second;
            }
        }
        buildPrefetchedTopKDists(cfg, slotCount, k, { mergedVals, mergedIds }, outDists);
    }

    /// @brief Prefetches top-K target distributions across TP ranks (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyTopKTp(
        Qwen4ExpModelRunner& runner,
        const SamplingSettings& cfg,
        std::size_t slotCount,
        std::vector<TokenProbList>& outDists)
    {
        const std::size_t k = std::min<std::size_t>(cfg.topK, runner.m_config.vocabSize);
        std::pair<std::vector<std::vector<float>>, std::vector<std::vector<std::uint32_t>>> perRank;
        perRank.first.assign(runner.m_tpSize, std::vector<float>(slotCount * k));
        perRank.second.assign(runner.m_tpSize, std::vector<std::uint32_t>(slotCount * k));
        const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev         = runner.m_devices[r];
            const std::size_t vPart = runner.m_lmHeadShards[r].rows;
            const std::size_t kRank = std::min<std::size_t>(k, vPart);
            if (!runVerifyTopKOnDevice(dev, vPart, { kRank, k }, slotCount)) {
                return std::unexpected(detail::runnerError("Failed to batch TP verify top-K", "topk_failed"));
            }
            (void)dev.backend->flush();
            const bool dlOk = dev.backend->download(dev.bufVerifyTopKVals, std::as_writable_bytes(std::span(perRank.first[r]))).has_value()
                && dev.backend->download(dev.bufVerifyTopKIds, std::as_writable_bytes(std::span(perRank.second[r]))).has_value();
            return dlOk ? std::expected<void, herald::types::APIError> { } : std::unexpected(detail::runnerError("Failed to read TP verify top-K", "download_failed"));
        });
        if (!ok) {
            return std::unexpected(ok.error());
        }
        mergeTpVerifyTopK(runner, cfg, { slotCount, k }, perRank, outDists);
        return true;
    }

    /// @brief Prefetches top-K target distributions for all PP verify slots in two downloads (`REQ-021-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyTopKPp(
        Qwen4ExpModelRunner& runner,
        const SessionCtx& ctx,
        std::size_t slotCount,
        std::vector<TokenProbList>& outDists)
    {
        const SamplingSettings cfg = extractSampling(*ctx.request, !ctx.uniqueSeenIds.empty());
        if (ctx.hasPenaltiesReq || (cfg.topK < 1U) || (cfg.topK > 256U)) {
            return false;
        }
        if (runner.m_tensorParallel) {
            return prefetchVerifyTopKTp(runner, cfg, slotCount, outDists);
        }
        DeviceSlot& outDev      = runner.m_devices[runner.m_outputDeviceIdx];
        const std::size_t vocab = runner.m_config.vocabSize;
        const std::size_t k     = std::min<std::size_t>(cfg.topK, vocab);
        if (!runVerifyTopKOnDevice(outDev, vocab, { k, k }, slotCount)) {
            return std::unexpected(detail::runnerError("Failed to batch verify top-K", "topk_failed"));
        }
        (void)outDev.backend->flush();
        std::vector<float> vals(slotCount * k);
        std::vector<std::uint32_t> ids(slotCount * k);
        const bool dlOk = outDev.backend->download(outDev.bufVerifyTopKVals, std::as_writable_bytes(std::span(vals))).has_value()
            && outDev.backend->download(outDev.bufVerifyTopKIds, std::as_writable_bytes(std::span(ids))).has_value();
        if (!dlOk) {
            return std::unexpected(detail::runnerError("Failed to read batched verify top-K", "download_failed"));
        }
        buildPrefetchedTopKDists(cfg, slotCount, k, { vals, ids }, outDists);
        return true;
    }

    /// @brief Pre-fetched per-slot target candidates for batched DFlash2 verification (`REQ-021-02`).
    struct VerifyPrefetch {
        std::vector<std::uint32_t> greedyIds;
        std::vector<TokenProbList> targetDists;
        bool hasGreedy { false };
        bool hasDists { false };
    };

    /// @brief Slot indices and optional draft token for `checkDflashDraftSlot` (`REQ-021-02`, `CC-002`).
    struct DflashSlotQuery {
        std::size_t slot { 0 };
        std::size_t slotOff { 0 };
        std::optional<std::uint32_t> draftTok;
    };

    /// @brief Runs exact lossless point-mass target verification for deterministic DFlash2 drafts (`REQ-021-02`).
    [[nodiscard]] static std::optional<std::uint32_t> acceptOrResampleDflashSlot(
        DflashLoopState& st,
        const TokenProbList& targetDist,
        const DflashSlotQuery& q)
    {
        // Draw once from p_target: accepts d w.p. p(d), and on mismatch emits x ~ norm(max(0, p - delta_d)).
        const std::uint32_t sampled = sampleFromDistribution(targetDist, st.spec.rng);
        if (q.draftTok.has_value() && (sampled == *q.draftTok)) {
            return std::nullopt;
        }
        return sampled;
    }

    /// @brief Evaluates one DFlash2 verify slot using exact greedy or Leviathan `p(x)/q(x)` rules (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::optional<std::uint32_t>, herald::types::APIError> checkDflashDraftSlot(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DflashLoopState& st,
        const VerifyPrefetch& pf,
        const DflashSlotQuery& q)
    {
        if (st.spec.isGreedy) {
            std::uint32_t tid = 0U;
            if (pf.hasGreedy) {
                tid = pf.greedyIds[q.slot];
            } else {
                const std::expected<std::uint32_t, herald::types::APIError> sampled = runner.sampleNextToken(*ctx.request, ctx.evalSeen, ctx.generated.size() + q.slot);
                if (!sampled.has_value()) {
                    return std::unexpected(sampled.error());
                }
                tid = *sampled;
            }
            return (q.draftTok.has_value() && (tid == *q.draftTok)) ? std::optional<std::uint32_t> { } : std::optional<std::uint32_t> { tid };
        }
        TokenProbList localDist;
        const TokenProbList* targetPtr = nullptr;
        if (pf.hasDists) {
            targetPtr = &pf.targetDists[q.slot];
        } else {
            const std::expected<void, herald::types::APIError> ok = runner.buildSamplingDistribution(*ctx.request, ctx.evalSeen, localDist);
            if (!ok.has_value()) {
                return std::unexpected(ok.error());
            }
            targetPtr = &localDist;
        }
        return acceptOrResampleDflashSlot(st, *targetPtr, q);
    }

    /// @brief Advances a single target token with feature tap and emits it (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepAndEmitSingleDflash(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DflashLoopState& st,
        std::uint32_t anchor)
    {
        const std::expected<std::uint32_t, herald::types::APIError> nx = stepOneWithOptionalTap(runner, ctx, anchor, true, &st.spec);
        if (!nx.has_value()) {
            return std::unexpected(nx.error());
        }
        const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, *nx);
        return em.has_value() ? std::expected<std::uint32_t, herald::types::APIError>(*nx) : std::unexpected(em.error());
    }

    /// @brief Builds the `DFlash2DraftRequest` metadata for the current block iteration (`REQ-021-02`).
    [[nodiscard]] static DFlash2DraftRequest buildDflashDraftRequest(
        const Qwen4ExpModelRunner& runner,
        const SessionCtx& ctx,
        const DFlash2TokEmbdView& tokView,
        std::pair<std::uint32_t, std::size_t> anchorAndMaxD) noexcept
    {
        const float reqTemp = static_cast<float>(ctx.request->temperature.value_or(0.7));

        const Qwen4ExpModelRunner::DeviceWeight& lmW = runner.m_tensorParallel ? runner.m_dflashLmHead : runner.m_lmHead;
        return DFlash2DraftRequest {
            .anchorToken      = anchorAndMaxD.first,
            .absPos           = ctx.pos,
            .tokEmbd          = &tokView,
            .lmHeadId         = lmW.id,
            .lmHeadType       = lmW.type,
            .vocabSize        = runner.m_config.vocabSize,
            .pMin             = runner.m_options.mtpPMin,
            .tailPMin         = 0.0,
            .maxDrafts        = anchorAndMaxD.second,
            .sample           = false,
            .temperature      = reqTemp,
            .rng              = nullptr,
            .outDistributions = nullptr,
        };
    }

    /// @brief Runs one single-token DFlash2 bypass step while keeping the feature tap warm (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepDflashCooldown(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DflashLoopState& st,
        std::uint32_t anchor)
    {
        --st.cooldownLeft;
        const std::chrono::steady_clock::time_point t0                 = std::chrono::steady_clock::now();
        const std::expected<std::uint32_t, herald::types::APIError> nx = stepAndEmitSingleDflash(runner, ctx, st, anchor);
        if (nx.has_value()) {
            recordSingleDflashTiming(st, static_cast<double>(elapsedUs(t0)));
        }
        return nx;
    }

    /// @brief Drafts and verifies one DFlash2 block iteration returning the new anchor (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepDflashBlock(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        const DFlash2TokEmbdView& tokView,
        DflashLoopState& st,
        std::uint32_t anchor)
    {
        const std::uint64_t remGen = ctx.maxNew - ctx.generated.size();
        const std::size_t remCtx   = runner.m_options.maxContextTokens - ctx.pos;
        if ((remGen <= 1) || (remCtx <= 1)) {
            return stepAndEmitSingleDflash(runner, ctx, st, anchor);
        }
        if (st.cooldownLeft > 0U) {
            return stepDflashCooldown(runner, ctx, st, anchor);
        }
        const std::chrono::steady_clock::time_point blockStart                          = std::chrono::steady_clock::now();
        const bool isSparseMoe                                                          = (runner.m_config.expertCount >= 64U);
        const std::size_t cap                                                           = isSparseMoe ? std::min(st.adaptiveMaxDrafts, st.blkCap) : st.blkCap;
        const std::size_t maxD                                                          = std::min<std::size_t>({ cap, static_cast<std::size_t>(remGen - 1), remCtx - 1 });
        DFlash2DraftRequest req                                                         = buildDflashDraftRequest(runner, ctx, tokView, { anchor, maxD });
        req.rng                                                                         = &st.spec.rng;
        req.outDistributions                                                            = nullptr;
        const std::expected<std::vector<std::uint32_t>, herald::types::APIError> drafts = (maxD > 0) ? runner.m_dflash->draftBlock(req) : std::expected<std::vector<std::uint32_t>, herald::types::APIError>(std::vector<std::uint32_t> { });
        if (!drafts.has_value()) {
            runner.m_liveTokens.clear();
            return std::unexpected(drafts.error());
        }
        if (drafts->empty()) {
            return stepAndEmitSingleDflash(runner, ctx, st, anchor);
        }
        const std::expected<std::uint32_t, herald::types::APIError> ver = verifyDflashBlock(runner, ctx, st, anchor, *drafts);
        if (ver.has_value()) {
            recordDflashBlockOutcome(st, { st.lastAccepted, st.lastProposed }, static_cast<double>(elapsedUs(blockStart)), isSparseMoe);
        }
        return ver;
    }

    /// @brief Runs DFlash2 parallel block-diffusion speculative decode loop (`REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDflashLoop(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        bool isGreedy)
    {
        DflashLoopState st;
        st.spec.isGreedy = isGreedy;
        st.spec.rng.seed(ctx.request->seed.has_value() ? static_cast<std::uint64_t>(*ctx.request->seed) : runner.m_rng());
        st.blkCap            = (runner.m_dflash->config().blockSize > 1U) ? static_cast<std::size_t>(runner.m_dflash->config().blockSize - 1U) : 0U;
        st.adaptiveMaxDrafts = (runner.m_config.expertCount >= 64U) ? std::min<std::size_t>(3U, st.blkCap) : st.blkCap;
        if ((runner.m_config.expertCount >= 64U) && (ctx.maxNew > 2U)) {
            // Seed B=1 latency baseline at the active context length so the circuit breaker can calibrate.
            st.cooldownLeft = 2U;
        }

        const DFlash2TokEmbdView tokView { .data = runner.m_tokEmbd.data, .type = runner.m_tokEmbd.type, .rowBytes = runner.m_tokEmbd.rowBytes, .cols = runner.m_tokEmbd.ne0, .vocabSize = runner.m_config.vocabSize };

        const std::expected<std::uint32_t, herald::types::APIError> t0 = samplePointSpecToken(runner, ctx, st.spec, ctx.uniqueSeenIds, 0);
        if (!t0.has_value()) {
            return std::unexpected(t0.error());
        }
        std::uint32_t anchor                                   = *t0;
        const std::expected<void, herald::types::APIError> em2 = emitToken(runner, ctx, anchor);
        if (!em2.has_value()) {
            return em2;
        }
        while (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
                ctx.cancelled = true;
                ctx.hitStop   = true;
                break;
            }
            ctx.decodeStart                                                   = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
            const std::expected<std::uint32_t, herald::types::APIError> nextA = stepDflashBlock(runner, ctx, tokView, st, anchor);
            if (!nextA.has_value()) {
                return std::unexpected(nextA.error());
            }
            anchor = *nextA;
        }
        return { };
    }

    /// @brief Verifies a drafted DFlash2 block in sub-batches up to `kMaxSpecBatch` (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> verifyDflashBlock(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DflashLoopState& st,
        std::uint32_t curAnchor,
        const std::vector<std::uint32_t>& drafts)
    {
        std::size_t offset        = 0;
        std::size_t totalAccepted = 0;
        std::size_t totalProposed = 0;
        std::uint32_t nextAnchor  = curAnchor;
        while ((offset < drafts.size()) && canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            const std::uint64_t remGen = ctx.maxNew - ctx.generated.size();
            const std::size_t remCtx   = runner.m_options.maxContextTokens - ctx.pos;
            if ((remGen <= 1) || (remCtx <= 1)) {
                break;
            }
            const std::size_t sub                                                                  = std::min<std::size_t>({ drafts.size() - offset, Qwen4ExpModelRunner::kMaxSpecBatch - 1, static_cast<std::size_t>(remGen - 1), remCtx - 1 });
            const std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> vr = verifyDflashSubBatch(runner, ctx, st, { curAnchor, offset }, std::span<const std::uint32_t>(drafts.data() + offset, sub));
            if (!vr) {
                return std::unexpected(vr.error());
            }
            totalAccepted += vr->first;
            totalProposed += sub;
            nextAnchor = vr->second;
            if ((vr->first == sub) && ((offset + sub) < drafts.size()) && (nextAnchor == drafts[offset + sub])) {
                curAnchor = nextAnchor;
                offset += sub + 1;
                continue;
            }
            break;
        }
        st.lastAccepted = totalAccepted;
        st.lastProposed = totalProposed;
        return nextAnchor;
    }

    /// @brief Populates batched greedy or top-K verify prefetch buffers (`REQ-021-02`).
    [[nodiscard]] static std::expected<VerifyPrefetch, herald::types::APIError> populateDflashVerifyPrefetch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        bool isGreedy,
        std::size_t slotCount)
    {
        VerifyPrefetch pf;
        if (isGreedy) {
            const std::expected<bool, herald::types::APIError> pg = prefetchVerifyGreedyPp(runner, ctx, slotCount, pf.greedyIds);
            if (!pg) {
                return std::unexpected(pg.error());
            }
            pf.hasGreedy = *pg;
            return pf;
        }
        const std::expected<bool, herald::types::APIError> pd = prefetchVerifyTopKPp(runner, ctx, slotCount, pf.targetDists);
        if (!pd) {
            return std::unexpected(pd.error());
        }
        pf.hasDists = *pd;
        return pf;
    }

    /// @brief Scores all drafted DFlash2 verify slots and returns `{accepted, bonus}` (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> scoreDflashSubBatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DflashLoopState& st,
        std::size_t slotOff,
        std::span<const std::uint32_t> subDrafts)
    {
        const std::size_t base = ctx.uniqueSeenIds.size();
        ctx.evalSeen.assign(ctx.uniqueSeenIds.begin(), ctx.uniqueSeenIds.end());
        const std::expected<VerifyPrefetch, herald::types::APIError> pfRes = populateDflashVerifyPrefetch(runner, ctx, st.spec.isGreedy, subDrafts.size() + 1U);
        if (!pfRes) {
            return std::unexpected(pfRes.error());
        }
        const VerifyPrefetch& pf = *pfRes;
        const bool needSlice     = !(st.spec.isGreedy ? pf.hasGreedy : pf.hasDists);
        std::size_t accepted     = 0;
        std::uint32_t bonus      = 0;
        for (std::size_t s = 0; s <= subDrafts.size(); ++s) {
            if (s > 0) {
                appendEvalUnique(ctx, base, subDrafts[s - 1]);
            }
            if (needSlice) {
                const std::expected<void, herald::types::APIError> cp = copyVerifyLogitSlice(runner, ctx, s, base);
                if (!cp) {
                    return std::unexpected(cp.error());
                }
            }
            const std::optional<std::uint32_t> draftOpt                                    = (s < subDrafts.size()) ? std::optional<std::uint32_t> { subDrafts[s] } : std::nullopt;
            const std::expected<std::optional<std::uint32_t>, herald::types::APIError> chk = checkDflashDraftSlot(runner, ctx, st, pf, DflashSlotQuery { s, slotOff, draftOpt });
            if (!chk.has_value()) {
                return std::unexpected(chk.error());
            }
            if (chk->has_value()) {
                bonus = **chk;
                break;
            }
            if ((s < subDrafts.size()) && runner.m_tokenizer.isStopToken(subDrafts[s])) {
                bonus = subDrafts[s];
                break;
            }
            ++accepted;
        }
        resetSeenUploads(runner, ctx, base);
        return std::pair<std::size_t, std::uint32_t> { accepted, bonus };
    }

    /// @brief Runs one DFlash2 verify sub-batch and commits accepted tokens + tap (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> verifyDflashSubBatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DflashLoopState& st,
        std::pair<std::uint32_t, std::size_t> anchorAndOff,
        std::span<const std::uint32_t> subDrafts)
    {
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> verifyIds { };
        verifyIds[0] = anchorAndOff.first;
        std::copy_n(subDrafts.data(), subDrafts.size(), verifyIds.data() + 1);
        runner.m_lastMtpStats.draftsProposed += subDrafts.size();
        runner.m_mtpDraftsProposedTotal.fetch_add(subDrafts.size(), std::memory_order_relaxed);
        const std::expected<void, herald::types::APIError> fw2 = runner.forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), subDrafts.size() + 1), ctx.pos);
        if (!fw2) {
            runner.m_liveTokens.clear();
            return std::unexpected(fw2.error());
        }
        const std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> sc = scoreDflashSubBatch(runner, ctx, st, anchorAndOff.second, subDrafts);
        if (!sc.has_value()) {
            return sc;
        }
        const std::expected<void, herald::types::APIError> c = commitDflashSubBatch(runner, ctx, verifyIds, { sc->first, subDrafts.size() }, sc->second);
        if (!c) {
            return std::unexpected(c.error());
        }
        return *sc;
    }

    /// @brief Emits accepted DFlash2 drafts and bonus token within active decode budget (`REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitDflashAccepted(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
        std::size_t accepted,
        std::uint32_t bonus)
    {
        for (std::size_t s = 0; (s < accepted) && canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens); ++s) {
            const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, verifyIds[s + 1]);
            if (!em.has_value()) {
                return em;
            }
        }
        if (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            return emitToken(runner, ctx, bonus);
        }
        return { };
    }

    /// @brief Emits accepted DFlash2 drafts, bonus token, rolls back, and flushes tap (`REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitDflashSubBatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
        std::pair<std::size_t, std::size_t> accSub,
        std::uint32_t bonus)
    {
        runner.m_lastMtpStats.draftsAccepted += accSub.first;
        runner.m_mtpDraftsAcceptedTotal.fetch_add(accSub.first, std::memory_order_relaxed);
        const std::expected<void, herald::types::APIError> em = emitDflashAccepted(runner, ctx, verifyIds, accSub.first, bonus);
        if (!em.has_value()) {
            return em;
        }
        if (accSub.first < accSub.second) {
            const std::expected<void, herald::types::APIError> rb = runner.restoreSpecStep(accSub.first, accSub.second + 1);
            if (!rb.has_value()) {
                runner.m_liveTokens.clear();
                return rb;
            }
        }
        const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(accSub.first + 1, ctx.pos);
        if (!fl.has_value()) {
            runner.m_liveTokens.clear();
            return fl;
        }
        ctx.pos += (accSub.first + 1);
        for (std::size_t s = 0; s <= accSub.first; ++s) {
            runner.m_liveTokens.push_back(verifyIds[s]);
        }
        return { };
    }

    /// @brief Samples a draft or initial token under greedy or stochastic mode (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> sampleMtpOrBuildDist(
        Qwen4ExpModelRunner& runner,
        const herald::types::ChatCompletionRequest& req,
        std::span<const std::uint32_t> seen,
        std::pair<bool, std::size_t> greedyStep,
        std::pair<TokenProbList*, std::mt19937_64*> distRng)
    {
        if (greedyStep.first) {
            return runner.sampleNextToken(req, seen, greedyStep.second);
        }
        const std::expected<void, herald::types::APIError> ok = runner.buildSamplingDistribution(req, seen, *distRng.first);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        return sampleFromDistribution(*distRng.first, *distRng.second);
    }

    /// @brief Verifies drafted MTP tokens (greedy or Leviathan resampling) (`REQ-019-07`).
    struct MtpVerifyState {
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> drafts { };
        std::array<TokenProbList, Qwen4ExpModelRunner::kMaxSpecBatch> draftDists;
        std::vector<std::uint32_t> pendingTokens;
        std::mt19937_64 specRng;
        std::size_t mtpPos { 0 };
        bool isGreedy { true };
    };

    /// @brief Evaluates one greedy or stochastic MTP draft verification slot (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::optional<std::uint32_t>, herald::types::APIError> checkOneMtpDraft(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        std::size_t s,
        std::size_t draftCount)
    {
        if (st.isGreedy) {
            const std::expected<std::uint32_t, herald::types::APIError> tid = runner.sampleNextToken(*ctx.request, ctx.evalSeen, ctx.generated.size() + s);
            if (!tid.has_value()) {
                return std::unexpected(tid.error());
            }
            return ((s < draftCount) && (*tid == st.drafts[s])) ? std::optional<std::uint32_t> { } : std::optional<std::uint32_t> { *tid };
        }
        TokenProbList targetDist;
        const std::expected<void, herald::types::APIError> d = runner.buildSamplingDistribution(*ctx.request, ctx.evalSeen, targetDist);
        if (!d.has_value()) {
            return std::unexpected(d.error());
        }
        if (s == draftCount) {
            return std::optional<std::uint32_t> { sampleFromDistribution(targetDist, st.specRng) };
        }
        const double pD = lookupDistProb(targetDist, st.drafts[s]);
        const double qD = lookupDistProb(st.draftDists[s], st.drafts[s]);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if ((qD > 0.0) && (u(st.specRng) * qD < pD)) {
            return std::optional<std::uint32_t> { };
        }
        return std::optional<std::uint32_t> { resampleMtpResidual(targetDist, st.draftDists[s], st.specRng) };
    }

    /// @brief Verifies drafted MTP tokens (greedy or Leviathan resampling) (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> verifyMtpDrafts(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        std::size_t draftCount)
    {
        const std::size_t base = ctx.uniqueSeenIds.size();
        ctx.evalSeen.assign(ctx.uniqueSeenIds.begin(), ctx.uniqueSeenIds.end());
        std::size_t accepted = 0;
        std::uint32_t bonus  = 0;
        for (std::size_t s = 0; s <= draftCount; ++s) {
            if (s > 0) {
                appendEvalUnique(ctx, base, st.drafts[s - 1]);
            }
            const std::expected<void, herald::types::APIError> cp2 = copyVerifyLogitSlice(runner, ctx, s, base);
            if (!cp2.has_value()) {
                return std::unexpected(cp2.error());
            }
            const std::expected<std::optional<std::uint32_t>, herald::types::APIError> chk = checkOneMtpDraft(runner, ctx, st, s, draftCount);
            if (!chk.has_value()) {
                return std::unexpected(chk.error());
            }
            if (chk->has_value()) {
                bonus = **chk;
                break;
            }
            if ((s < draftCount) && runner.m_tokenizer.isStopToken(st.drafts[s])) {
                bonus = st.drafts[s];
                break;
            }
            ++accepted;
        }
        resetSeenUploads(runner, ctx, base);
        return std::pair<std::size_t, std::uint32_t> { accepted, bonus };
    }

    /// @brief Drafts `draftCount` MTP tokens into `st.drafts` (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> draftMtpStep(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        std::size_t draftCount)
    {
        const std::size_t base = ctx.uniqueSeenIds.size();
        ctx.evalSeen.assign(ctx.uniqueSeenIds.begin(), ctx.uniqueSeenIds.end());
        const std::expected<void, herald::types::APIError> f2 = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { st.pendingTokens, true, false, st.mtpPos, st.mtpPos + 1, true });
        if (!f2) {
            runner.m_liveTokens.clear();
            return f2;
        }
        st.mtpPos += st.pendingTokens.size();
        const std::expected<std::uint32_t, herald::types::APIError> d0 = sampleMtpOrBuildDist(runner, *ctx.request, ctx.evalSeen, { st.isGreedy, ctx.generated.size() }, { &st.draftDists[0], &st.specRng });
        if (!d0) {
            return std::unexpected(d0.error());
        }
        st.drafts[0] = *d0;
        for (std::size_t k = 1; k < draftCount; ++k) {
            const std::expected<void, herald::types::APIError> f = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&st.drafts[k - 1], 1), false, true, st.mtpPos + k - 1, st.mtpPos + k, true });
            if (!f) {
                runner.m_liveTokens.clear();
                return f;
            }
            appendEvalUnique(ctx, base, st.drafts[k - 1]);
            resetSeenUploads(runner, ctx, base);
            const std::expected<std::uint32_t, herald::types::APIError> dk = sampleMtpOrBuildDist(runner, *ctx.request, ctx.evalSeen, { st.isGreedy, ctx.generated.size() + k }, { &st.draftDists[k], &st.specRng });
            if (!dk) {
                return std::unexpected(dk.error());
            }
            st.drafts[k] = *dk;
        }
        resetSeenUploads(runner, ctx, base);
        return { };
    }

    /// @brief Runs native Qwen4 `blk.40` MTP speculative decode loop (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpLoop(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        bool isGreedy)
    {
        MtpVerifyState st;
        st.isGreedy = isGreedy;
        st.specRng.seed(ctx.request->seed ? static_cast<std::uint64_t>(*ctx.request->seed) : runner.m_rng());
        TokenProbList dist0;
        const std::expected<std::uint32_t, herald::types::APIError> t0 = sampleMtpOrBuildDist(runner, *ctx.request, ctx.uniqueSeenIds, { isGreedy, 0 }, { &dist0, &st.specRng });
        if (!t0) {
            return std::unexpected(t0.error());
        }
        const std::expected<void, herald::types::APIError> em2 = emitToken(runner, ctx, *t0);
        if (!em2) {
            return em2;
        }
        st.mtpPos = ctx.promptIds.size() - 1;
        st.pendingTokens.push_back(*t0);
        const std::expected<void, herald::types::APIError> cp = copyHiddenToBatchH(runner, true, 1);
        if (!cp) {
            return cp;
        }
        const std::size_t cfgDrafts = std::clamp<std::size_t>(runner.m_options.mtpDraftTokens, 1, Qwen4ExpModelRunner::kMaxSpecBatch - 1);
        while (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
                ctx.cancelled = true;
                ctx.hitStop   = true;
                break;
            }
            ctx.decodeStart            = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
            const std::uint64_t remGen = ctx.maxNew - ctx.generated.size();
            const std::size_t remCtx   = runner.m_options.maxContextTokens - ctx.pos;
            if ((remGen <= 1) || (remCtx <= 1)) {
                const std::expected<std::uint32_t, herald::types::APIError> nx = stepOneWithOptionalTap(runner, ctx, st.pendingTokens.back(), false);
                return nx ? emitToken(runner, ctx, *nx) : std::unexpected(nx.error());
            }
            const std::size_t draftCount                           = std::min<std::size_t>({ cfgDrafts, static_cast<std::size_t>(remGen - 1), remCtx - 1, Qwen4ExpModelRunner::kMaxSpecBatch - 1 });
            const std::expected<void, herald::types::APIError> cyc = runMtpCycle(runner, ctx, st, draftCount);
            if (!cyc) {
                return cyc;
            }
        }
        return { };
    }

    /// @brief Bundled arguments for `commitMtpCycle` (`REQ-019-07`, `CC-002`).
    struct MtpCommitArgs {
        const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds; ///< Input + drafted IDs.
        std::pair<std::size_t, std::size_t> accDraft; ///< `{accepted, draftCount}`.
        std::uint32_t bonus { 0 }; ///< Resampled/bonus token ID.
    };

    /// @brief Emits accepted MTP tokens and bonus token within active decode budget (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitMtpAccepted(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        std::size_t accepted,
        std::uint32_t bonus)
    {
        for (std::size_t s = 0; (s < accepted) && canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens); ++s) {
            st.pendingTokens.push_back(st.drafts[s]);
            const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, st.drafts[s]);
            if (!em.has_value()) {
                return em;
            }
        }
        if (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            st.pendingTokens.push_back(bonus);
            return emitToken(runner, ctx, bonus);
        }
        return { };
    }

    /// @brief Runs one MTP draft + verify + commit cycle (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpCycle(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        std::size_t draftCount)
    {
        const std::expected<void, herald::types::APIError> dr2 = draftMtpStep(runner, ctx, st, draftCount);
        if (!dr2.has_value()) {
            return dr2;
        }
        runner.m_lastMtpStats.draftsProposed += draftCount;
        runner.m_mtpDraftsProposedTotal.fetch_add(draftCount, std::memory_order_relaxed);
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> verifyIds { };
        verifyIds[0] = st.pendingTokens.back();
        std::copy_n(st.drafts.data(), draftCount, verifyIds.data() + 1);
        const std::expected<void, herald::types::APIError> fw = runner.forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), draftCount + 1), ctx.pos);
        if (!fw.has_value()) {
            runner.m_liveTokens.clear();
            return fw;
        }
        const std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> vr = verifyMtpDrafts(runner, ctx, st, draftCount);
        if (!vr.has_value()) {
            return std::unexpected(vr.error());
        }
        runner.m_lastMtpStats.draftsAccepted += vr->first;
        runner.m_mtpDraftsAcceptedTotal.fetch_add(vr->first, std::memory_order_relaxed);
        return commitMtpCycle(runner, ctx, st, MtpCommitArgs { verifyIds, { vr->first, draftCount }, vr->second });
    }

    /// @brief Emits accepted MTP tokens + bonus, rolls back, and syncs hidden buffer (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitMtpCycle(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        const MtpCommitArgs& args)
    {
        st.pendingTokens.clear();
        const std::expected<void, herald::types::APIError> em = emitMtpAccepted(runner, ctx, st, args.accDraft.first, args.bonus);
        if (!em.has_value()) {
            return em;
        }
        if (args.accDraft.first < args.accDraft.second) {
            const std::expected<void, herald::types::APIError> rb = runner.restoreSpecStep(args.accDraft.first, args.accDraft.second + 1);
            if (!rb.has_value()) {
                runner.m_liveTokens.clear();
                return rb;
            }
        }
        ctx.pos += (args.accDraft.first + 1);
        for (std::size_t s = 0; s <= args.accDraft.first; ++s) {
            runner.m_liveTokens.push_back(args.verifyIds[s]);
        }
        return st.pendingTokens.empty() ? std::expected<void, herald::types::APIError> { } : copyHiddenToBatchH(runner, false, args.accDraft.first + 1);
    }

    /// @brief Returns validated draftless config clamped for sparse-MoE models (`REQ-020-02`).
    [[nodiscard]] static speculative::NgramConfig resolveDraftlessConfig(const Qwen4ExpModelRunner& runner) noexcept
    {
        speculative::NgramConfig cfg = runner.m_options.specConfig.validated();
        if ((runner.m_config.expertCount >= 64U) && (cfg.kind == speculative::NgramKind::Sam) && (cfg.n <= speculative::defaultSamKeyLength)) {
            cfg.n = 6U;
        }
        return cfg;
    }

    /// @brief Computes bounded draftless speculative proposal length (`REQ-020-02`).
    [[nodiscard]] static std::size_t computeDraftlessKReq(
        const Qwen4ExpModelRunner& runner,
        const SessionCtx& ctx,
        const speculative::NgramConfig& specCfg) noexcept
    {
        const std::size_t remCtx = (runner.m_options.maxContextTokens > ctx.pos + 1) ? (runner.m_options.maxContextTokens - ctx.pos - 1) : 0;
        const std::size_t remGen = (ctx.maxNew > ctx.generated.size() + 1) ? static_cast<std::size_t>(ctx.maxNew - ctx.generated.size() - 1) : 0;
        return std::min<std::size_t>(specCfg.specK - 1, std::min(remGen, remCtx));
    }

    /// @brief Runs draftless SAM/PLD/n-gram speculative decode loop with greedy or Leviathan verification (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDraftlessLoop(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        bool isGreedy)
    {
        DeterministicSpecState spec;
        spec.isGreedy = isGreedy;
        spec.rng.seed(ctx.request->seed.has_value() ? static_cast<std::uint64_t>(*ctx.request->seed) : runner.m_rng());
        const speculative::NgramConfig specCfg = resolveDraftlessConfig(runner);
        speculative::NgramProposer& proposer   = syncCachedProposer(runner, specCfg, ctx.promptIds);
        std::optional<std::uint32_t> pendingTok;
        while (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
                ctx.cancelled = true;
                ctx.hitStop   = true;
                break;
            }
            const std::expected<std::uint32_t, herald::types::APIError> t0Res = pendingTok ? std::expected<std::uint32_t, herald::types::APIError>(*pendingTok) : samplePointSpecToken(runner, ctx, spec, ctx.uniqueSeenIds, ctx.generated.size());
            pendingTok.reset();
            if (!t0Res) {
                return std::unexpected(t0Res.error());
            }
            const std::uint32_t t0 = *t0Res;
            if (runner.m_tokenizer.isStopToken(t0)) {
                ctx.reason = herald::types::FinishReason::Stop;
                break;
            }
            observeProposerTokens(runner, std::span(&t0, 1));
            const std::size_t kReq                    = computeDraftlessKReq(runner, ctx, specCfg);
            const std::vector<std::uint32_t> proposal = (kReq > 0) ? proposer.propose(kReq) : std::vector<std::uint32_t> { };
            if (proposal.empty()) {
                const std::expected<void, herald::types::APIError> s = emitAndStepDraftlessMiss(runner, ctx, t0);
                if (!s) {
                    return s;
                }
                continue;
            }
            const std::expected<std::uint32_t, herald::types::APIError> corr = verifyDraftlessBatch(runner, ctx, spec, t0, proposal);
            if (!corr) {
                return std::unexpected(corr.error());
            }
            pendingTok = *corr;
        }
        return { };
    }

    /// @brief Emits `t0` and advances trunk on a draftless proposer miss (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitAndStepDraftlessMiss(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::uint32_t t0)
    {
        const std::expected<void, herald::types::APIError> em2 = emitToken(runner, ctx, t0);
        if (!em2) {
            return em2;
        }
        if (!canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            return { };
        }
        ctx.decodeStart                                       = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        const std::expected<void, herald::types::APIError> fw = runner.forwardToken(t0, ctx.pos++, true);
        if (!fw) {
            runner.m_liveTokens.clear();
            return fw;
        }
        runner.m_liveTokens.push_back(t0);
        return { };
    }

    /// @brief Verifies a draftless proposal batch and commits accepted prefix (`REQ-020-02`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> verifyDraftlessBatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        DeterministicSpecState& spec,
        std::uint32_t t0,
        const std::vector<std::uint32_t>& proposal)
    {
        const std::size_t kVer = proposal.size();
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> verifyIds { };
        verifyIds[0] = t0;
        std::copy_n(proposal.data(), kVer, verifyIds.data() + 1);
        ctx.decodeStart                                        = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        const std::expected<void, herald::types::APIError> fw2 = runner.forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), kVer + 1), ctx.pos);
        if (!fw2) {
            runner.m_liveTokens.clear();
            return std::unexpected(fw2.error());
        }
        const std::size_t base = ctx.uniqueSeenIds.size();
        ctx.evalSeen.assign(ctx.uniqueSeenIds.begin(), ctx.uniqueSeenIds.end());
        std::size_t accepted   = 0;
        std::uint32_t nextCorr = 0;
        for (std::size_t s = 0; s <= kVer; ++s) {
            appendEvalUnique(ctx, base, verifyIds[s]);
            const std::expected<void, herald::types::APIError> cp = copyVerifyLogitSlice(runner, ctx, s, base);
            if (!cp) {
                return std::unexpected(cp.error());
            }
            const std::optional<std::uint32_t> draftOpt                                    = (s < kVer) ? std::optional<std::uint32_t> { verifyIds[s + 1] } : std::nullopt;
            const std::expected<std::optional<std::uint32_t>, herald::types::APIError> chk = checkDeterministicDraftSlot(runner, ctx, spec, draftOpt, ctx.generated.size() + s + 1);
            if (!chk.has_value()) {
                return std::unexpected(chk.error());
            }
            if (!chk->has_value()) {
                if ((s < kVer) && runner.m_tokenizer.isStopToken(verifyIds[s + 1])) {
                    nextCorr = verifyIds[s + 1];
                    break;
                }
                accepted = s + 1;
                continue;
            }
            nextCorr = **chk;
            break;
        }
        resetSeenUploads(runner, ctx, base);
        const std::expected<void, herald::types::APIError> c = commitDraftlessBatch(runner, ctx, verifyIds, { accepted, kVer });
        if (!c) {
            return std::unexpected(c.error());
        }
        return nextCorr;
    }

    /// @brief Records draftless stats, rolls back, observes accepted drafts, and emits tokens (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitDraftlessBatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
        std::pair<std::size_t, std::size_t> accVer)
    {
        const std::size_t examined = std::min(accVer.first + 1, accVer.second);
        if (runner.m_cachedProposer.has_value()) {
            runner.m_cachedProposer->recordAccept(accVer.first, examined);
        }
        runner.m_lastSpecStats.proposed += accVer.second;
        runner.m_lastSpecStats.accepted += accVer.first;
        runner.m_lastSpecStats.examined += examined;
        runner.m_specDraftsProposedTotal.fetch_add(accVer.second, std::memory_order_relaxed);
        runner.m_specDraftsAcceptedTotal.fetch_add(accVer.first, std::memory_order_relaxed);
        runner.m_specDraftsExaminedTotal.fetch_add(examined, std::memory_order_relaxed);
        if (accVer.first < accVer.second) {
            const std::expected<void, herald::types::APIError> rb = runner.restoreSpecStep(accVer.first, accVer.second + 1);
            if (!rb) {
                runner.m_liveTokens.clear();
                return rb;
            }
        }
        ctx.pos += (accVer.first + 1);
        for (std::size_t s = 0; s <= accVer.first; ++s) {
            runner.m_liveTokens.push_back(verifyIds[s]);
        }
        if (accVer.first > 0) {
            observeProposerTokens(runner, std::span<const std::uint32_t>(verifyIds.data() + 1, accVer.first));
        }
        for (std::size_t s = 0; (s <= accVer.first) && !ctx.cancelled && !ctx.hitStop && (ctx.generated.size() < ctx.maxNew); ++s) {
            const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, verifyIds[s]);
            if (!em) {
                return em;
            }
        }
        return { };
    }

    /// @brief Flushes thinking and tool parsers and emits the terminal event (`REQ-013-05`, `REQ-016-05`).
    static void flushAndFinish(SessionCtx& ctx)
    {
        if (!ctx.cancelled) {
            bool forwardedAny = false;
            for (const herald::types::TokenEvent& tev : ctx.thinkParser.flush()) {
                if (!routeThinkingEvent(tev, *ctx.onToken, ctx.toolParser, ctx.emittedStreamEvent, forwardedAny)) {
                    ctx.cancelled = true;
                    break;
                }
            }
        }
        if (!ctx.cancelled && ctx.toolParser.has_value()) {
            for (const herald::types::TokenEvent& ev : ctx.toolParser->flush()) {
                if ((*ctx.onToken != nullptr) && !(*ctx.onToken)(ev)) {
                    ctx.cancelled = true;
                    break;
                }
            }
            if ((ctx.toolParser->emittedToolCalls() > 0) && (ctx.reason == herald::types::FinishReason::Stop)) {
                ctx.reason = herald::types::FinishReason::ToolCalls;
            }
        }
        if (*ctx.onToken) {
            (void)(*ctx.onToken)(herald::types::TokenEvent { .text = { }, .isFinal = true, .finishReason = ctx.reason });
        }
    }

    /// @brief Resolves prefix cache, runs prefill, and initializes decode session state (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> prepareDecodeSession(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        const herald::types::FormattedChatPrompt& formatted)
    {
        const std::chrono::steady_clock::time_point prefillStart           = std::chrono::steady_clock::now();
        const std::expected<std::size_t, herald::types::APIError> startPos = resolvePrefix(runner, ctx.promptIds);
        if (!startPos) {
            return std::unexpected(startPos.error());
        }
        ctx.startPos                                          = *startPos;
        const std::size_t sysEnd                              = resolveBoundaryTokenOffset(runner, formatted.fullPrompt, formatted.systemPrefixChars);
        const std::size_t histEnd                             = resolveBoundaryTokenOffset(runner, formatted.fullPrompt, formatted.historyPrefixChars);
        const std::expected<void, herald::types::APIError> pf = runPromptPrefill(runner, ctx, { sysEnd, histEnd });
        if (!pf) {
            return pf;
        }
        ctx.prefillUs = elapsedUs(prefillStart);
        ctx.generated.reserve(static_cast<std::size_t>(ctx.maxNew));
        for (DeviceSlot& dev : runner.m_devices) {
            dev.uploadedSeenCount = 0;
        }
        ctx.pos                                             = ctx.promptIds.size();
        const herald::types::ChatCompletionRequest& request = *ctx.request;
        const bool toolsActive                              = !request.tools.empty() && (request.toolChoiceMode != herald::types::ToolChoiceMode::None);
        if (toolsActive) {
            ctx.toolParser.emplace(request.tools, "q4_" + std::to_string(request.seed ? static_cast<std::uint64_t>(*request.seed) : (runner.m_nextToolCallBatchId.fetch_add(1, std::memory_order_relaxed) + 1)));
        }
        ctx.hasPenaltiesReq    = (std::abs(request.presencePenalty.value_or(0.0)) > 1e-6) || (std::abs(request.repetitionPenalty.value_or(1.0) - 1.0) > 1e-6);
        runner.m_lastSpecStats = { };
        runner.m_lastMtpStats  = { };
        return { };
    }

    /// @brief Runs the chosen decode loop mode for `ctx` (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDecodeDispatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx)
    {
        const float reqTemp    = static_cast<float>(ctx.request->temperature.value_or(0.7));
        const bool isGreedy    = (reqTemp <= 0.0F);
        const bool dflashOn    = runner.dflashActive();
        const bool draftlessOn = runner.m_options.specConfig.enabled() && !dflashOn;
        const bool mtpOn       = runner.m_mtpActive && runner.m_mtp.has_value() && !draftlessOn && !dflashOn;
        switch (chooseDecodeMode(draftlessOn, dflashOn, mtpOn, ctx.maxNew)) {
        case Q4DecodeMode::Draftless:
            return runDraftlessLoop(runner, ctx, isGreedy);
        case Q4DecodeMode::Dflash:
            return runDflashLoop(runner, ctx, isGreedy);
        case Q4DecodeMode::Mtp:
            return runMtpLoop(runner, ctx, isGreedy);
        case Q4DecodeMode::Standard:
            return runStandardLoop(runner, ctx);
        default:
            return runStandardLoop(runner, ctx);
        }
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::applySamplingPenalties(
    const herald::types::ChatCompletionRequest& request,
    std::span<const std::uint32_t> seenIds) noexcept
{
    const SamplingSettings cfg = extractSampling(request, !seenIds.empty());
    if (!cfg.hasPenalties) {
        return { };
    }
    if (!m_tensorParallel) {
        return DecodeOps::applyPenaltiesOne(m_devices[m_outputDeviceIdx], { m_config.vocabSize, 0 }, seenIds, cfg);
    }
    return this->parallelDevices([&](std::size_t r) {
        return DecodeOps::applyPenaltiesOne(m_devices[r], { m_lmHeadShards[r].rows, m_lmHeadRowOffsets[r] }, seenIds, cfg);
    });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::buildSamplingDistribution(
    const herald::types::ChatCompletionRequest& request,
    std::span<const std::uint32_t> uniqueSeenIds,
    TokenProbList& outDist)
{
    outDist.clear();
    const SamplingSettings cfg                             = extractSampling(request, !uniqueSeenIds.empty());
    const std::expected<void, herald::types::APIError> pen = applySamplingPenalties(request, uniqueSeenIds);
    if (!pen) {
        return pen;
    }
    const std::expected<LogitPairVec, herald::types::APIError> cand = DecodeOps::gatherCandidates(*this, cfg, std::max(cfg.temperature, 1e-6F));
    if (!cand) {
        return std::unexpected(cand.error());
    }
    const std::vector<double> probs = computeTruncatedProbs(*cand, cfg.minP, cfg.topP);
    const double renorm             = std::accumulate(probs.begin(), probs.end(), 0.0);
    outDist.reserve(probs.size());
    for (std::size_t i = 0; i < probs.size(); ++i) {
        outDist.emplace_back((*cand)[i].second, renorm > 0.0 ? (probs[i] / renorm) : (1.0 / static_cast<double>(probs.size())));
    }
    return { };
}

std::expected<std::uint32_t, herald::types::APIError> Qwen4ExpModelRunner::sampleNextToken(
    const herald::types::ChatCompletionRequest& request,
    std::span<const std::uint32_t> uniqueSeenIds,
    std::size_t stepIndex)
{
    const SamplingSettings cfg                             = extractSampling(request, !uniqueSeenIds.empty());
    const std::expected<void, herald::types::APIError> pen = applySamplingPenalties(request, uniqueSeenIds);
    if (!pen) {
        return std::unexpected(pen.error());
    }
    if (cfg.temperature <= 0.0F) {
        return DecodeOps::selectGreedyToken(*this);
    }
    const std::expected<LogitPairVec, herald::types::APIError> cand = DecodeOps::gatherCandidates(*this, cfg, cfg.temperature);
    if (!cand) {
        return std::unexpected(cand.error());
    }
    const std::vector<double> probs = computeTruncatedProbs(*cand, cfg.minP, cfg.topP);
    const double renorm             = std::accumulate(probs.begin(), probs.end(), 0.0);
    std::mt19937_64 localRng;
    if (request.seed) {
        localRng.seed(static_cast<std::uint64_t>(*request.seed) + stepIndex);
    }
    std::uniform_real_distribution<double> dist(0.0, renorm);
    const double target = dist(request.seed ? localRng : m_rng);
    double run          = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        run += probs[i];
        if (run >= target) {
            return (*cand)[i].second;
        }
    }
    return (*cand)[probs.size() - 1].second;
}

std::expected<ModelRunner::GenerationOutput, herald::types::APIError> Qwen4ExpModelRunner::generate(
    const herald::types::ChatCompletionRequest& request)
{
    GenerationOutput out;
    const std::expected<herald::types::TokenUsage, herald::types::APIError> res = generateStreaming(request, [&](const herald::types::TokenEvent& ev) {
        out.events.push_back(ev);
        return true;
    });
    if (!res) {
        return std::unexpected(res.error());
    }
    out.usage = *res;
    return out;
}

std::expected<herald::types::TokenUsage, herald::types::APIError> Qwen4ExpModelRunner::generateStreaming(
    const herald::types::ChatCompletionRequest& request,
    const TokenCallback& onToken)
{
    std::lock_guard<std::mutex> lock(m_execMutex);
    const herald::types::FormattedChatPrompt formatted = herald::types::formatQwen4ChatPrompt(request, request.enableThinking.value_or(m_options.enableThinking));
    DecodeOps::SessionCtx ctx;
    ctx.request     = &request;
    ctx.onToken     = &onToken;
    ctx.promptIds   = DecodeOps::encodePromptIncremental(*this, formatted.fullPrompt);
    ctx.thinkParser = herald::types::StreamingThinkingParser(formatted.startsInThinking);
    if (ctx.promptIds.empty() || (ctx.promptIds.size() >= m_options.maxContextTokens)) {
        return std::unexpected(ctx.promptIds.empty() ? detail::runnerError("Encoded prompt is empty", "empty_prompt") : herald::types::makeApiError(http::StatusCode::BadRequest, "Prompt exceeds max context length", "invalid_request_error", "context_length_exceeded"));
    }
    const std::uint64_t remCtx                               = static_cast<std::uint64_t>(m_options.maxContextTokens - ctx.promptIds.size());
    const std::uint64_t defaultCap                           = (m_options.defaultMaxTokens > 0U) ? std::min<std::uint64_t>(m_options.defaultMaxTokens, remCtx) : remCtx;
    ctx.maxNew                                               = request.maxTokens ? std::min<std::uint64_t>(*request.maxTokens, remCtx) : defaultCap;
    const std::expected<void, herald::types::APIError> prep2 = DecodeOps::prepareDecodeSession(*this, ctx, formatted);
    if (!prep2) {
        return std::unexpected(prep2.error());
    }
    const std::expected<void, herald::types::APIError> dec = DecodeOps::runDecodeDispatch(*this, ctx);
    if (!dec) {
        return std::unexpected(dec.error());
    }
    const std::uint64_t decodeUs = ctx.decodeStart ? elapsedUs(*ctx.decodeStart) : 0ULL;
    DecodeOps::flushAndFinish(ctx);
    const std::expected<herald::types::TokenUsage, http::StatusCode> usage = herald::types::makeTokenUsage(ctx.promptIds.size(), ctx.generated.size(), static_cast<std::uint64_t>(ctx.startPos), ctx.prefillUs, decodeUs);
    return usage ? std::expected<herald::types::TokenUsage, herald::types::APIError>(*usage) : std::unexpected(detail::runnerError("Token usage overflow", "usage_overflow"));
}

} // namespace herald::runner
