#pragma once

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

using LogitPair     = std::pair<float, std::uint32_t>;
using LogitPairVec  = std::vector<LogitPair>;
using DistEntry     = std::pair<std::uint32_t, double>;
using TokenProbList = std::vector<DistEntry>;

/// @brief ChatML turn-start sentinel used for incremental BPE boundary caching (`REQ-019-07`).
inline constexpr std::string_view kChatTurnStartTag { "<|im_start|>" };

/// @brief Collects sorted `<|im_start|>` offsets plus EOF for `fullPrompt` (`REQ-019-07`).
/// @param[in] fullPrompt Formatted ChatML prompt text.
/// @return Monotonic exclusive byte end offsets covering `fullPrompt`.
/// @throws std::bad_alloc if vector growth fails.
/// @satisfies REQ-019-14
[[nodiscard]] inline std::vector<std::size_t> collectChatTurnBoundaries(std::string_view fullPrompt)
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
/// @satisfies REQ-019-14
[[nodiscard]] inline std::size_t longestCommonPrefixLen(std::string_view a, std::string_view b) noexcept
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
/// @satisfies REQ-020-02
[[nodiscard]] inline bool sameNgramConfig(const speculative::NgramConfig& lhs, const speculative::NgramConfig& rhs) noexcept
{
    return (lhs.kind == rhs.kind) && (lhs.n == rhs.n) && (lhs.m == rhs.m) && (lhs.minHits == rhs.minHits) && (lhs.specK == rhs.specK);
}

/// @brief PRNG and greedy flag shared across deterministic speculative verifiers (`REQ-020-02`, `REQ-021-02`).
/// @satisfies REQ-020-02
struct DeterministicSpecState {
    std::mt19937_64 rng; ///< Per-request PRNG for stochastic Leviathan verification.
    bool isGreedy { true }; ///< `true` when request temperature is non-positive.
};
/// @brief Checks whether a decoded empty-filtered token is a structural control tag (`REQ-013-05`, `REQ-016-05`).
/// @param[in] raw Unfiltered token text.
/// @return `true` for `<think>`, `</think>`, `<tool_call>`, or `</tool_call>`.
/// @throws None (noexcept).
/// @satisfies REQ-013-05
[[nodiscard]] inline bool isControlDelimiter(std::string_view raw) noexcept
{
    return (raw == "<think>") || (raw == "</think>") || (raw == "<tool_call>") || (raw == "</tool_call>");
}

/// @brief Computes elapsed microseconds since `start`, clamped to non-negative (`REQ-018-05`).
/// @param[in] start Monotonic start timestamp.
/// @return Elapsed duration in microseconds.
/// @throws None (noexcept).
/// @satisfies REQ-018-05
[[nodiscard]] inline std::uint64_t elapsedUs(std::chrono::steady_clock::time_point start) noexcept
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
/// @satisfies REQ-019-12
[[nodiscard]] inline bool rankLogitPairDesc(const LogitPair& a, const LogitPair& b) noexcept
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
/// @satisfies REQ-019-12
[[nodiscard]] inline std::uint32_t sampleFromDistribution(const TokenProbList& dist, std::mt19937_64& rng) noexcept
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
/// @satisfies REQ-019-12
[[nodiscard]] inline double lookupDistProb(const TokenProbList& dist, std::uint32_t id) noexcept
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
/// @satisfies REQ-019-12
[[nodiscard]] inline std::uint32_t resampleMtpResidual(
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
/// @satisfies REQ-019-12
[[nodiscard]] inline std::vector<double> computeTruncatedProbs(const LogitPairVec& cand, double minP, double topP)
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
/// @satisfies REQ-019-07
struct SamplingSettings {
    float temperature { 0.7F }; ///< Logit temperature.
    double topP { 0.95 }; ///< Nucleus mass.
    double minP { 0.0 }; ///< Relative probability threshold.
    std::size_t topK { 20 }; ///< Candidate limit.
    float presencePenalty { 0.0F }; ///< Presence penalty.
    float repPenalty { 1.0F }; ///< Repetition penalty.
    bool hasPenalties { false }; ///< Whether penalties apply.
};
/// @brief Extracts `SamplingSettings` from a chat request (`REQ-019-07`).
/// @param[in] req Active chat completion request.
/// @param[in] hasSeen `true` when `uniqueSeenIds` is non-empty.
/// @return Populated `SamplingSettings`.
/// @throws None (noexcept).
/// @satisfies REQ-019-12
[[nodiscard]] inline SamplingSettings extractSampling(const herald::types::ChatCompletionRequest& req, bool hasSeen) noexcept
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
/// @satisfies REQ-019-07
[[nodiscard]] inline bool matchStopSequences(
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
/// @satisfies REQ-016-05
[[nodiscard]] inline bool routeThinkingEvent(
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

/// @brief Computes micro-chunk size for 2-GPU pipelined prefill (`REQ-008`, `REQ-019-07`, `REQ-019-38`).
/// @param[in] spanLen Contiguous prompt span length.
/// @param[in] maxChunk Maximum configured chunk size.
/// @param[in] hasColdMoe True when any layer holds cold host-pinned experts.
/// @return 64-aligned chunk size in `[min(128, maxChunk), maxChunk]`.
/// @throws None (noexcept).
/// @satisfies REQ-019-05
/// @satisfies REQ-019-38
[[nodiscard]] inline std::size_t computePipeChunkLen(std::size_t spanLen, std::size_t maxChunk, bool hasColdMoe = false) noexcept
{
    // REQ-019-38: keep max-size chunks when cold host-pinned experts incur PCIe staging cost per chunk.
    if (hasColdMoe || (spanLen > maxChunk * 2)) {
        return maxChunk;
    }
    const std::size_t alignedQuarter = (((spanLen + 3) / 4) + 63) & ~std::size_t { 63 };
    return std::min(maxChunk, std::max<std::size_t>(128, alignedQuarter));
}

/// @brief Selected speculative or standard decode mode (`REQ-019-07`).
/// @satisfies REQ-019-07
enum class Q4DecodeMode : std::uint8_t {
    Standard, ///< Single token.
    Dflash, ///< DFlash drafter.
    Mtp, ///< Multi-token prediction.
    Draftless ///< Draftless speculation.
};
/// @brief Chooses the active decode loop mode (`REQ-019-07`).
/// @param[in] draftlessOn `true` if draftless speculation is eligible.
/// @param[in] dflashOn `true` if DFlash2 greedy speculation is eligible.
/// @param[in] mtpOn `true` if native MTP speculation is eligible.
/// @param[in] maxNew Maximum new tokens allowed.
/// @return Selected `Q4DecodeMode`.
/// @throws None (noexcept).
/// @satisfies REQ-019-07
[[nodiscard]] inline Q4DecodeMode chooseDecodeMode(bool draftlessOn, bool dflashOn, bool mtpOn, std::uint64_t maxNew) noexcept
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
/// @satisfies REQ-019-07
[[nodiscard]] inline bool canContinueDecode(
    std::pair<bool, bool> stopFlags,
    std::size_t genCount,
    std::uint64_t maxNew,
    std::size_t pos,
    std::size_t maxCtx) noexcept
{
    return !stopFlags.first && !stopFlags.second && (genCount < maxNew) && (pos < maxCtx);
}

} // namespace herald::runner
