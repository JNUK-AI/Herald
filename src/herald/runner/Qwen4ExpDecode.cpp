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

    using LogitPair = std::pair<float, std::uint32_t>;
    using LogitPairVec = std::vector<LogitPair>;
    using DistEntry = std::pair<std::uint32_t, double>;
    using TokenProbList = std::vector<DistEntry>;

    /// @brief Checks whether a decoded empty-filtered token is a structural control tag (`REQ-013-05`, `REQ-016-05`).
    /// @param[in] raw Unfiltered token text.
    /// @return `true` for `<think>`, `</think>`, `<tool_call>`, or `</tool_call>`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isControlDelimiter(std::string_view raw) noexcept
    {
        return raw == "<think>" || raw == "</think>" || raw == "<tool_call>" || raw == "</tool_call>";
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
        if (a.first != b.first) {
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
        if (minP > 0.0 && !probs.empty()) {
            const double threshold = minP * probs[0];
            std::size_t keep = 1;
            while (keep < probs.size() && probs[keep] >= threshold) {
                ++keep;
            }
            probs.resize(keep);
            const double minTotal = std::accumulate(probs.begin(), probs.end(), 0.0);
            for (double& p : probs) {
                p /= (minTotal > 0.0) ? minTotal : 1.0;
            }
        }
        double cum = 0.0;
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
        const float rep = static_cast<float>(req.repetitionPenalty.value_or(1.0));
        return SamplingSettings {
            .temperature = static_cast<float>(req.temperature.value_or(0.7)),
            .topP = req.topP.value_or(0.95),
            .minP = req.minP.value_or(0.0),
            .topK = req.topK.value_or(20),
            .presencePenalty = pres,
            .repPenalty = rep,
            .hasPenalties = hasSeen && (pres != 0.0F || std::abs(rep - 1.0F) > 1e-6F)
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
            const std::size_t found = fullText.find(seq);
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
    /// @return `false` if downstream consumer cancelled the stream.
    /// @throws std::bad_alloc if tool parser buffers grow.
    [[nodiscard]] bool routeThinkingEvent(
        const herald::types::TokenEvent& tev,
        const ModelRunner::TokenCallback& onToken,
        std::optional<herald::types::StreamingToolCallParser>& toolParser)
    {
        if (!tev.isReasoning && toolParser) {
            for (const herald::types::TokenEvent& ev : toolParser->feed(tev.text)) {
                if (onToken && !onToken(ev)) {
                    return false;
                }
            }
            return true;
        }
        return !onToken || onToken(tev);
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

    /// @brief Returns the next mid-prompt prefix snapshot checkpoint boundary (`REQ-019-07`).
    /// @param[in] cur Current prompt cursor.
    /// @param[in] promptSize Total prompt length.
    /// @param[in] checkpoints Pair `(sysEnd, histEnd)`.
    /// @param[in] cacheEnabled Whether prefix caching is enabled.
    /// @return Exclusive span end index.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t nextPrefillSpanEnd(
        std::size_t cur,
        std::size_t promptSize,
        std::pair<std::size_t, std::size_t> checkpoints,
        bool cacheEnabled) noexcept
    {
        std::size_t spanEnd = promptSize;
        if (!cacheEnabled) {
            return spanEnd;
        }
        if (checkpoints.first >= 256 && checkpoints.first > cur && checkpoints.first < spanEnd) {
            spanEnd = checkpoints.first;
        }
        if (checkpoints.second >= 512 && checkpoints.second > checkpoints.first && checkpoints.second > cur && checkpoints.second < spanEnd) {
            spanEnd = checkpoints.second;
        }
        return spanEnd;
    }

    /// @brief Checks whether `cur` matches a mid-prompt prefix cache checkpoint (`REQ-019-07`).
    /// @param[in] cur Current token cursor.
    /// @param[in] promptSize Total prompt length.
    /// @param[in] checkpoints Pair `(sysEnd, histEnd)`.
    /// @return `true` if a snapshot should be captured at `cur`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isSnapshotCheckpoint(
        std::size_t cur,
        std::size_t promptSize,
        std::pair<std::size_t, std::size_t> checkpoints) noexcept
    {
        if (cur >= promptSize) {
            return false;
        }
        const bool hitSys = (checkpoints.first >= 256 && cur == checkpoints.first);
        const bool hitHist = (checkpoints.second >= 512 && checkpoints.second > checkpoints.first && cur == checkpoints.second);
        return hitSys || hitHist;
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
        return !stopFlags.first && !stopFlags.second && genCount < maxNew && pos < maxCtx;
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing sampling and streaming decode (`REQ-019-07`).
struct DecodeOps {
    using DeviceSlot = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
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
    };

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
            const std::size_t newCap = std::max<std::size_t>(1024, std::max(seenIds.size(), dev.seenTokensCap * 2));
            const std::expected<Compute::BufferId, Compute::ErrorCode> buf = dev.backend->allocate(newCap * sizeof(std::uint32_t));
            if (!buf) {
                return std::unexpected(detail::runnerError("Failed to allocate seen-token buffer", "alloc_failed"));
            }
            detail::releaseComputeBuffer(*dev.backend, dev.bufSeenTokens);
            dev.bufSeenTokens.value = buf->value;
            dev.seenTokensCap = newCap;
            dev.uploadedSeenCount = 0;
        }
        if (dev.uploadedSeenCount < seenIds.size()) {
            const std::span<const std::uint32_t> delta = seenIds.subspan(dev.uploadedSeenCount);
            if (const std::expected<void, herald::types::APIError> up = detail::wrapCompute(dev.backend->upload(dev.bufSeenTokens, std::as_bytes(delta), dev.uploadedSeenCount * sizeof(std::uint32_t))); !up) {
                return up;
            }
            dev.uploadedSeenCount = seenIds.size();
        }
        return detail::wrapCompute(dev.backend->applyTokenPenalties(dev.bufLogits, shardRange.first, dev.bufSeenTokens, seenIds.size(), cfg.repPenalty, cfg.presencePenalty, shardRange.second));
    }

    /// @brief Computes greedy argmax across PP or TP devices (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> selectGreedyToken(Qwen4ExpModelRunner& runner)
    {
        if (!runner.m_tensorParallel) {
            DeviceSlot& dev = runner.m_devices[runner.m_outputDeviceIdx];
            if (const std::expected<void, herald::types::APIError> a = detail::wrapCompute(dev.backend->argmax(dev.bufArgmaxVal, dev.bufArgmaxIdx, dev.bufLogits, runner.m_config.vocabSize)); !a) {
                return std::unexpected(a.error());
            }
            std::uint32_t bestId = 0;
            const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev.backend->download(dev.bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1))));
            return d ? std::expected<std::uint32_t, herald::types::APIError>(bestId) : std::unexpected(d.error());
        }
        std::vector<float> vals(runner.m_tpSize, -std::numeric_limits<float>::infinity());
        std::vector<std::uint32_t> idxs(runner.m_tpSize, 0);
        if (const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                if (const std::expected<void, herald::types::APIError> a = detail::wrapCompute(dev.backend->argmax(dev.bufArgmaxVal, dev.bufArgmaxIdx, dev.bufLogits, runner.m_lmHeadShards[r].rows)); !a) {
                    return a;
                }
                if (const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(dev.backend->download(dev.bufArgmaxVal, std::as_writable_bytes(std::span(&vals[r], 1)))); !dv) {
                    return dv;
                }
                return detail::wrapCompute(dev.backend->download(dev.bufArgmaxIdx, std::as_writable_bytes(std::span(&idxs[r], 1))));
            });
            !ok) {
            return std::unexpected(ok.error());
        }
        std::uint32_t bestId = static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[0]) + idxs[0];
        float bestVal = vals[0];
        for (std::size_t r = 1; r < runner.m_tpSize; ++r) {
            const std::uint32_t candId = static_cast<std::uint32_t>(runner.m_lmHeadRowOffsets[r]) + idxs[r];
            if (vals[r] > bestVal || (vals[r] == bestVal && candId < bestId)) {
                bestVal = vals[r];
                bestId = candId;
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
            if (const std::expected<void, herald::types::APIError> t = detail::wrapCompute(outDev.backend->topKSelect(outDev.bufTopKVals, outDev.bufTopKIds, outDev.bufLogits, runner.m_config.vocabSize, k)); !t) {
                return std::unexpected(t.error());
            }
            if (const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(outDev.backend->download(outDev.bufTopKVals, std::as_writable_bytes(std::span(vals.data(), k)))); !dv) {
                return std::unexpected(dv.error());
            }
            if (const std::expected<void, herald::types::APIError> di = detail::wrapCompute(outDev.backend->download(outDev.bufTopKIds, std::as_writable_bytes(std::span(ids.data(), k)))); !di) {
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
        if (const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                if (const std::expected<void, herald::types::APIError> t = detail::wrapCompute(dev.backend->topKSelect(dev.bufTopKVals, dev.bufTopKIds, dev.bufLogits, runner.m_lmHeadShards[r].rows, shardVals[r].size())); !t) {
                    return t;
                }
                if (const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(dev.backend->download(dev.bufTopKVals, std::as_writable_bytes(std::span(shardVals[r])))); !dv) {
                    return dv;
                }
                return detail::wrapCompute(dev.backend->download(dev.bufTopKIds, std::as_writable_bytes(std::span(shardIds[r]))));
            });
            !ok) {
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
            DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
            if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(outDev.backend->download(outDev.bufLogits, std::as_writable_bytes(std::span(logits)))); !d) {
                return std::unexpected(d.error());
            }
        } else if (const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) {
                       return detail::wrapCompute(runner.m_devices[r].backend->download(runner.m_devices[r].bufLogits, std::as_writable_bytes(std::span<float>(logits.data() + runner.m_lmHeadRowOffsets[r], runner.m_lmHeadShards[r].rows))));
                   });
            !ok) {
            return std::unexpected(ok.error());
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
        if (cfg.topK >= 1 && cfg.topK <= 256) {
            return gatherTopKCandidates(runner, cfg.topK, effTemp);
        }
        return gatherFullVocabCandidates(runner, cfg.topK, effTemp);
    }

    /// @brief Restores the longest prefix cache hit or live continuation (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> resolvePrefix(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> promptIds)
    {
        if (runner.m_dflash || runner.m_options.prefixCacheSlots == 0 || promptIds.size() <= 1) {
            runner.resetState();
            return 0U;
        }
        std::size_t bestLen = 0;
        std::size_t bestIdx = runner.m_prefixCache.size();
        for (std::size_t i = 0; i < runner.m_prefixCache.size(); ++i) {
            const std::size_t len = runner.m_prefixCache[i].tokens.size();
            if (len > bestLen && len < promptIds.size() && std::equal(runner.m_prefixCache[i].tokens.begin(), runner.m_prefixCache[i].tokens.end(), promptIds.begin())) {
                bestLen = len;
                bestIdx = i;
            }
        }
        const bool livePrefix = !runner.m_mtpActive && !runner.m_liveTokens.empty() && runner.m_liveTokens.size() < promptIds.size()
            && std::equal(runner.m_liveTokens.begin(), runner.m_liveTokens.end(), promptIds.begin());
        if (livePrefix && runner.m_liveTokens.size() >= bestLen) {
            runner.m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
            runner.m_prefixCacheTokensReusedAtomic.fetch_add(runner.m_liveTokens.size(), std::memory_order_relaxed);
            return runner.m_liveTokens.size();
        }
        if (bestIdx >= runner.m_prefixCache.size()) {
            runner.resetState();
            runner.m_prefixCacheMissesAtomic.fetch_add(1, std::memory_order_relaxed);
            return 0U;
        }
        return restoreMatchedSnapshot(runner, bestIdx, bestLen);
    }

    /// @brief Restores matched snapshot index `bestIdx` with append-only skip when valid (`REQ-019-07`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> restoreMatchedSnapshot(
        Qwen4ExpModelRunner& runner,
        std::size_t bestIdx,
        std::size_t bestLen)
    {
        PrefixSnapshot& best = runner.m_prefixCache[bestIdx];
        best.lastUsedTick = ++runner.m_prefixCacheTick;
        if (runner.m_liveTokens != best.tokens) {
            const bool skip = !runner.m_liveTokens.empty() && best.tokens.size() <= runner.m_liveTokens.size()
                && std::equal(best.tokens.begin(), best.tokens.end(), runner.m_liveTokens.begin());
            if (const std::expected<void, herald::types::APIError> ok = runner.restorePrefixSnapshot(best, skip); !ok) {
                runner.m_liveTokens.clear();
                return std::unexpected(ok.error());
            }
        }
        runner.m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
        runner.m_prefixCacheTokensReusedAtomic.fetch_add(bestLen, std::memory_order_relaxed);
        return bestLen;
    }

    /// @brief Computes `(eligible, ppSplit)` for 2-GPU chunk-pipelined prefill (`REQ-008`, `REQ-019-07`).
    [[nodiscard]] static std::pair<bool, std::size_t> check2GpuPipeline(const Qwen4ExpModelRunner& runner) noexcept
    {
        if (runner.m_tensorParallel || runner.m_devices.size() != 2 || runner.m_outputDeviceIdx != 1
            || runner.m_perDeviceLayerCounts[0] == 0 || runner.m_perDeviceLayerCounts[1] == 0) {
            return { false, 0 };
        }
        std::size_t ppSplit = 0;
        for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
            const LayerWeights& l = runner.m_layers[il];
            if (l.deviceIdx == 0 && ppSplit != il) {
                return { false, 0 };
            }
            if (l.deviceIdx > 1 || !l.moeOnDevice || (l.hasPle && l.pleConvRingDev == Compute::invalidBufferId)) {
                return { false, 0 };
            }
            ppSplit += (l.deviceIdx == 0) ? 1U : 0U;
        }
        if (runner.m_dflash) {
            for (const std::uint32_t tl : runner.m_dflash->config().targetLayers) {
                if (tl >= runner.m_layers.size() || runner.m_layers[tl].deviceIdx != 1) {
                    return { false, 0 };
                }
            }
        }
        return { true, ppSplit };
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
        if (const std::expected<void, herald::types::APIError> kv = runner.ensureKvCapacity(span.second); !kv) {
            runner.m_liveTokens.clear();
            return kv;
        }
        for (std::size_t d = 0; d < 2; ++d) {
            const bool needsPle = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& l) { return l.deviceIdx == d && l.hasPle; });
            if (const std::expected<void, herald::types::APIError> bb = runner.ensureBatchBuffers(runner.m_devices[d], needsPle); !bb) {
                runner.m_liveTokens.clear();
                return bb;
            }
        }
        return drive2GpuPipeChunks(runner, ctx, chunks, splitChunk);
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
            const PipeChunk ch = chunks[ci];
            const std::span<const std::uint32_t> toks(ctx.promptIds.data() + ch.pos, ch.len);
            const std::span<const std::uint32_t> prior(ctx.promptIds.data(), ch.pos);
            const std::expected<void, herald::types::APIError> s0Res = runner.runPrefillLayerRange(Qwen4ExpModelRunner::PrefillRangeArgs { 0, 0, splitChunk.first, toks, ch.pos, true, false, false, handoff[ci & 1], prior });
            if (s1Thread.joinable()) {
                s1Thread.join();
            }
            if (!s1Res || !s0Res) {
                runner.m_liveTokens.clear();
                return s1Res ? s0Res : s1Res;
            }
            if (runner.m_dflash && hasPrev) {
                if (const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(prev.len, prev.pos); !fl) {
                    runner.m_liveTokens.clear();
                    return fl;
                }
            }
            prev = ch;
            hasPrev = true;
            s1Thread = std::thread([&runner, ci, ch, toks, prior, &handoff, &s1Res]() {
                s1Res = runner.runPrefillLayerRange(Qwen4ExpModelRunner::PrefillRangeArgs { 1, runner.m_layers.size() - runner.m_perDeviceLayerCounts[1], runner.m_layers.size(), toks, ch.pos, false, true, ch.isLast, handoff[ci & 1], prior });
            });
        }
        if (s1Thread.joinable()) {
            s1Thread.join();
        }
        if (!s1Res) {
            runner.m_liveTokens.clear();
            return s1Res;
        }
        return (runner.m_dflash && hasPrev) ? runner.flushDflashTap(prev.len, prev.pos) : std::expected<void, herald::types::APIError> { };
    }

    /// @brief Runs prompt prefill across checkpoints using 2-GPU pipelining or single chunking (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runPromptPrefill(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::pair<std::size_t, std::size_t> checkpoints)
    {
        const std::size_t maxChunk = std::clamp<std::size_t>(runner.m_options.maxPrefillBatch, 1, Qwen4ExpModelRunner::kMaxPrefillBatch);
        const std::pair<bool, std::size_t> pipe = check2GpuPipeline(runner);
        const bool cacheOn = runner.m_options.prefixCacheSlots > 0;
        std::size_t cur = ctx.startPos;
        while (cur < ctx.promptIds.size()) {
            const std::size_t spanEnd = nextPrefillSpanEnd(cur, ctx.promptIds.size(), checkpoints, cacheOn);
            const std::size_t pipeChunk = computePipeChunkLen(spanEnd - cur, maxChunk);
            if (pipe.first && (spanEnd - cur) >= 256 && (spanEnd - cur) > pipeChunk) {
                if (const std::expected<void, herald::types::APIError> pr = run2GpuPipeSpan(runner, ctx, { cur, spanEnd }, { pipe.second, pipeChunk }); !pr) {
                    return pr;
                }
                for (std::size_t p = cur; p < spanEnd; ++p) {
                    runner.m_tokHistory.push_back(ctx.promptIds[p]);
                    runner.m_liveTokens.push_back(ctx.promptIds[p]);
                }
                cur = spanEnd;
            } else {
                const std::size_t end = std::min(cur + maxChunk, spanEnd);
                if (const std::expected<void, herald::types::APIError> ch = runSinglePrefillChunk(runner, ctx, cur, end); !ch) {
                    return ch;
                }
                cur = end;
            }
            if (!runner.m_dflash && cacheOn && isSnapshotCheckpoint(cur, ctx.promptIds.size(), checkpoints)) {
                if (const std::expected<void, herald::types::APIError> cp = runner.capturePrefixSnapshot(std::span<const std::uint32_t>(ctx.promptIds.data(), cur)); !cp) {
                    return cp;
                }
            }
        }
        return (!runner.m_dflash && cacheOn) ? runner.capturePrefixSnapshot(ctx.promptIds) : std::expected<void, herald::types::APIError> { };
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
            if (const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(chunk.size(), cur); !fl) {
                runner.m_liveTokens.clear();
                return fl;
            }
        }
        for (const std::uint32_t tok : chunk) {
            runner.m_liveTokens.push_back(tok);
        }
        return { };
    }

    /// @brief Decodes and emits one generated token through stop/thinking/tool parsers (`REQ-013-05`, `REQ-016-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitToken(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::uint32_t tokId)
    {
        if (runner.m_tokenizer.isStopToken(tokId)) {
            ctx.hitStop = true;
            ctx.reason = herald::types::FinishReason::Stop;
            return { };
        }
        std::expected<std::string, Tokenizer::ErrorCode> piece = runner.m_tokenizer.decodeToken(tokId, true);
        if (!piece) {
            return std::unexpected(detail::runnerError("Failed to decode token", "decode_error"));
        }
        if (piece->empty()) {
            const std::expected<std::string, Tokenizer::ErrorCode> raw = runner.m_tokenizer.decodeToken(tokId, false);
            if (raw && isControlDelimiter(*raw)) {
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
            ctx.reason = herald::types::FinishReason::Stop;
        }
        for (const herald::types::TokenEvent& tev : ctx.thinkParser.feed(emit)) {
            if (!routeThinkingEvent(tev, *ctx.onToken, ctx.toolParser)) {
                ctx.cancelled = true;
                break;
            }
        }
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
            DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
            const std::expected<void, herald::types::APIError> cp = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufLogits, outDev.bufVerifyLogits, s * runner.m_config.vocabSize, runner.m_config.vocabSize));
            if (ctx.hasPenaltiesReq) {
                outDev.uploadedSeenCount = std::min(outDev.uploadedSeenCount, baseCommitted);
            }
            return cp;
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            const std::size_t rows = runner.m_lmHeadShards[r].rows;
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
        for (std::uint64_t step = 0; step < ctx.maxNew && !ctx.cancelled && !ctx.hitStop; ++step) {
            const std::expected<std::uint32_t, herald::types::APIError> nextId = runner.sampleNextToken(*ctx.request, ctx.uniqueSeenIds, ctx.generated.size());
            if (!nextId) {
                return std::unexpected(nextId.error());
            }
            if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, *nextId); !em) {
                return em;
            }
            if (!ctx.hitStop && !ctx.cancelled && step + 1 < ctx.maxNew && ctx.pos < runner.m_options.maxContextTokens) {
                ctx.decodeStart = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
                if (const std::expected<void, herald::types::APIError> fw = runner.forwardToken(*nextId, ctx.pos++, true); !fw) {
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
        bool flushTap)
    {
        if (const std::expected<void, herald::types::APIError> fw = runner.forwardToken(anchor, ctx.pos, true); !fw) {
            runner.m_liveTokens.clear();
            return std::unexpected(fw.error());
        }
        if (flushTap) {
            if (const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(1, ctx.pos); !fl) {
                runner.m_liveTokens.clear();
                return std::unexpected(fl.error());
            }
        }
        runner.m_liveTokens.push_back(anchor);
        ++ctx.pos;
        return runner.sampleNextToken(*ctx.request, ctx.uniqueSeenIds, ctx.generated.size());
    }

    /// @brief Runs DFlash2 parallel block-diffusion speculative decode loop (`REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDflashLoop(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx)
    {
        const DFlash2TokEmbdView tokView { .data = runner.m_tokEmbd.data, .type = runner.m_tokEmbd.type, .rowBytes = runner.m_tokEmbd.rowBytes, .cols = runner.m_tokEmbd.ne0, .vocabSize = runner.m_config.vocabSize };
        const std::expected<std::uint32_t, herald::types::APIError> t0 = runner.sampleNextToken(*ctx.request, ctx.uniqueSeenIds, 0);
        if (!t0) {
            return std::unexpected(t0.error());
        }
        std::uint32_t anchor = *t0;
        if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, anchor); !em) {
            return em;
        }
        while (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            ctx.decodeStart = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
            const std::uint64_t remGen = ctx.maxNew - ctx.generated.size();
            const std::size_t remCtx = runner.m_options.maxContextTokens - ctx.pos;
            if (remGen <= 1 || remCtx <= 1) {
                const std::expected<std::uint32_t, herald::types::APIError> nx = stepOneWithOptionalTap(runner, ctx, anchor, true);
                return nx ? emitToken(runner, ctx, *nx) : std::unexpected(nx.error());
            }
            const std::size_t maxD = std::min<std::size_t>({ runner.m_dflash->config().blockSize > 1 ? static_cast<std::size_t>(runner.m_dflash->config().blockSize - 1) : 0ULL, static_cast<std::size_t>(remGen - 1), remCtx - 1 });
            const DFlash2DraftRequest req { .anchorToken = anchor, .absPos = ctx.pos, .tokEmbd = &tokView, .lmHeadId = runner.m_lmHead.id, .lmHeadType = runner.m_lmHead.type, .vocabSize = runner.m_config.vocabSize, .pMin = runner.m_options.mtpPMin, .maxDrafts = maxD };
            const std::expected<std::vector<std::uint32_t>, herald::types::APIError> drafts = (maxD > 0) ? runner.m_dflash->draftBlock(req) : std::expected<std::vector<std::uint32_t>, herald::types::APIError>(std::vector<std::uint32_t> { });
            if (!drafts) {
                runner.m_liveTokens.clear();
                return std::unexpected(drafts.error());
            }
            const std::expected<std::uint32_t, herald::types::APIError> nextA = drafts->empty() ? stepOneWithOptionalTap(runner, ctx, anchor, true) : verifyDflashBlock(runner, ctx, anchor, *drafts);
            if (!nextA) {
                return std::unexpected(nextA.error());
            }
            anchor = *nextA;
            if (drafts->empty()) {
                if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, anchor); !em) {
                    return em;
                }
            }
        }
        return { };
    }

    /// @brief Verifies a drafted DFlash2 block in sub-batches up to `kMaxSpecBatch` (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> verifyDflashBlock(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::uint32_t curAnchor,
        const std::vector<std::uint32_t>& drafts)
    {
        std::size_t offset = 0;
        std::uint32_t nextAnchor = curAnchor;
        while (offset < drafts.size() && canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            const std::uint64_t remGen = ctx.maxNew - ctx.generated.size();
            const std::size_t remCtx = runner.m_options.maxContextTokens - ctx.pos;
            if (remGen <= 1 || remCtx <= 1) {
                break;
            }
            const std::size_t sub = std::min<std::size_t>({ drafts.size() - offset, Qwen4ExpModelRunner::kMaxSpecBatch - 1, static_cast<std::size_t>(remGen - 1), remCtx - 1 });
            const std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> vr = verifyDflashSubBatch(runner, ctx, curAnchor, std::span<const std::uint32_t>(drafts.data() + offset, sub));
            if (!vr) {
                return std::unexpected(vr.error());
            }
            nextAnchor = vr->second;
            if (vr->first == sub && (offset + sub) < drafts.size() && nextAnchor == drafts[offset + sub]) {
                curAnchor = nextAnchor;
                offset += sub + 1;
                continue;
            }
            break;
        }
        return nextAnchor;
    }

    /// @brief Runs one DFlash2 verify sub-batch and commits accepted tokens + tap (`REQ-021-02`).
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> verifyDflashSubBatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        std::uint32_t anchor,
        std::span<const std::uint32_t> subDrafts)
    {
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> verifyIds { };
        verifyIds[0] = anchor;
        std::copy_n(subDrafts.data(), subDrafts.size(), verifyIds.data() + 1);
        runner.m_lastMtpStats.draftsProposed += subDrafts.size();
        runner.m_mtpDraftsProposedTotal.fetch_add(subDrafts.size(), std::memory_order_relaxed);
        if (const std::expected<void, herald::types::APIError> fw = runner.forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), subDrafts.size() + 1), ctx.pos); !fw) {
            runner.m_liveTokens.clear();
            return std::unexpected(fw.error());
        }
        const std::size_t base = ctx.uniqueSeenIds.size();
        ctx.evalSeen.assign(ctx.uniqueSeenIds.begin(), ctx.uniqueSeenIds.end());
        std::size_t accepted = 0;
        std::uint32_t bonus = 0;
        for (std::size_t s = 0; s <= subDrafts.size(); ++s) {
            if (s > 0) {
                appendEvalUnique(ctx, base, subDrafts[s - 1]);
            }
            if (const std::expected<void, herald::types::APIError> cp = copyVerifyLogitSlice(runner, ctx, s, base); !cp) {
                return std::unexpected(cp.error());
            }
            const std::expected<std::uint32_t, herald::types::APIError> tid = runner.sampleNextToken(*ctx.request, ctx.evalSeen, ctx.generated.size() + s);
            if (!tid) {
                return std::unexpected(tid.error());
            }
            if (s < subDrafts.size() && *tid == subDrafts[s]) {
                ++accepted;
                continue;
            }
            bonus = *tid;
            break;
        }
        resetSeenUploads(runner, ctx, base);
        if (const std::expected<void, herald::types::APIError> c = commitDflashSubBatch(runner, ctx, verifyIds, { accepted, subDrafts.size() }, bonus); !c) {
            return std::unexpected(c.error());
        }
        return std::pair<std::size_t, std::uint32_t> { accepted, bonus };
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
        for (std::size_t s = 0; s < accSub.first && !ctx.cancelled && !ctx.hitStop && ctx.generated.size() < ctx.maxNew; ++s) {
            if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, verifyIds[s + 1]); !em) {
                return em;
            }
        }
        if (!ctx.cancelled && !ctx.hitStop && ctx.generated.size() < ctx.maxNew) {
            if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, bonus); !em) {
                return em;
            }
        }
        if (accSub.first < accSub.second) {
            if (const std::expected<void, herald::types::APIError> rb = runner.restoreSpecStep(accSub.first, accSub.second + 1); !rb) {
                runner.m_liveTokens.clear();
                return rb;
            }
        }
        if (const std::expected<void, herald::types::APIError> fl = runner.flushDflashTap(accSub.first + 1, ctx.pos); !fl) {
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
        if (const std::expected<void, herald::types::APIError> ok = runner.buildSamplingDistribution(req, seen, *distRng.first); !ok) {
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

    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> verifyMtpDrafts(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        std::size_t draftCount)
    {
        const std::size_t base = ctx.uniqueSeenIds.size();
        ctx.evalSeen.assign(ctx.uniqueSeenIds.begin(), ctx.uniqueSeenIds.end());
        TokenProbList targetDist;
        std::size_t accepted = 0;
        std::uint32_t bonus = 0;
        for (std::size_t s = 0; s <= draftCount; ++s) {
            if (s > 0) {
                appendEvalUnique(ctx, base, st.drafts[s - 1]);
            }
            if (const std::expected<void, herald::types::APIError> cp = copyVerifyLogitSlice(runner, ctx, s, base); !cp) {
                return std::unexpected(cp.error());
            }
            if (st.isGreedy) {
                const std::expected<std::uint32_t, herald::types::APIError> tid = runner.sampleNextToken(*ctx.request, ctx.evalSeen, ctx.generated.size() + s);
                if (!tid) {
                    return std::unexpected(tid.error());
                }
                if (s < draftCount && *tid == st.drafts[s]) {
                    ++accepted;
                    continue;
                }
                bonus = *tid;
                break;
            }
            if (const std::expected<void, herald::types::APIError> d = runner.buildSamplingDistribution(*ctx.request, ctx.evalSeen, targetDist); !d) {
                return std::unexpected(d.error());
            }
            if (s == draftCount) {
                bonus = sampleFromDistribution(targetDist, st.specRng);
                break;
            }
            const double pD = lookupDistProb(targetDist, st.drafts[s]);
            const double qD = lookupDistProb(st.draftDists[s], st.drafts[s]);
            std::uniform_real_distribution<double> u(0.0, 1.0);
            if (qD > 0.0 && u(st.specRng) * qD < pD) {
                ++accepted;
                continue;
            }
            bonus = resampleMtpResidual(targetDist, st.draftDists[s], st.specRng);
            break;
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
        if (const std::expected<void, herald::types::APIError> f = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { st.pendingTokens, true, false, st.mtpPos, st.mtpPos + 1, true }); !f) {
            runner.m_liveTokens.clear();
            return f;
        }
        st.mtpPos += st.pendingTokens.size();
        const std::expected<std::uint32_t, herald::types::APIError> d0 = sampleMtpOrBuildDist(runner, *ctx.request, ctx.evalSeen, { st.isGreedy, ctx.generated.size() }, { &st.draftDists[0], &st.specRng });
        if (!d0) {
            return std::unexpected(d0.error());
        }
        st.drafts[0] = *d0;
        for (std::size_t k = 1; k < draftCount; ++k) {
            if (const std::expected<void, herald::types::APIError> f = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&st.drafts[k - 1], 1), false, true, st.mtpPos + k - 1, st.mtpPos + k, true }); !f) {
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
        if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, *t0); !em) {
            return em;
        }
        st.mtpPos = ctx.promptIds.size() - 1;
        st.pendingTokens.push_back(*t0);
        if (const std::expected<void, herald::types::APIError> cp = copyHiddenToBatchH(runner, true, 1); !cp) {
            return cp;
        }
        const std::size_t cfgDrafts = std::clamp<std::size_t>(runner.m_options.mtpDraftTokens, 1, Qwen4ExpModelRunner::kMaxSpecBatch - 1);
        while (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            ctx.decodeStart = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
            const std::uint64_t remGen = ctx.maxNew - ctx.generated.size();
            const std::size_t remCtx = runner.m_options.maxContextTokens - ctx.pos;
            if (remGen <= 1 || remCtx <= 1) {
                const std::expected<std::uint32_t, herald::types::APIError> nx = stepOneWithOptionalTap(runner, ctx, st.pendingTokens.back(), false);
                return nx ? emitToken(runner, ctx, *nx) : std::unexpected(nx.error());
            }
            const std::size_t draftCount = std::min<std::size_t>({ cfgDrafts, static_cast<std::size_t>(remGen - 1), remCtx - 1, Qwen4ExpModelRunner::kMaxSpecBatch - 1 });
            if (const std::expected<void, herald::types::APIError> cyc = runMtpCycle(runner, ctx, st, draftCount); !cyc) {
                return cyc;
            }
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
        if (const std::expected<void, herald::types::APIError> dr = draftMtpStep(runner, ctx, st, draftCount); !dr) {
            return dr;
        }
        runner.m_lastMtpStats.draftsProposed += draftCount;
        runner.m_mtpDraftsProposedTotal.fetch_add(draftCount, std::memory_order_relaxed);
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> verifyIds { };
        verifyIds[0] = st.pendingTokens.back();
        std::copy_n(st.drafts.data(), draftCount, verifyIds.data() + 1);
        if (const std::expected<void, herald::types::APIError> fw = runner.forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), draftCount + 1), ctx.pos); !fw) {
            runner.m_liveTokens.clear();
            return fw;
        }
        const std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> vr = verifyMtpDrafts(runner, ctx, st, draftCount);
        if (!vr) {
            return std::unexpected(vr.error());
        }
        runner.m_lastMtpStats.draftsAccepted += vr->first;
        runner.m_mtpDraftsAcceptedTotal.fetch_add(vr->first, std::memory_order_relaxed);
        return commitMtpCycle(runner, ctx, st, verifyIds, { vr->first, draftCount }, vr->second);
    }

    /// @brief Emits accepted MTP tokens + bonus, rolls back, and syncs hidden buffer (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitMtpCycle(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        MtpVerifyState& st,
        const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
        std::pair<std::size_t, std::size_t> accDraft,
        std::uint32_t bonus)
    {
        st.pendingTokens.clear();
        for (std::size_t s = 0; s < accDraft.first && !ctx.cancelled && !ctx.hitStop && ctx.generated.size() < ctx.maxNew; ++s) {
            st.pendingTokens.push_back(st.drafts[s]);
            if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, st.drafts[s]); !em) {
                return em;
            }
        }
        if (!ctx.cancelled && !ctx.hitStop && ctx.generated.size() < ctx.maxNew) {
            st.pendingTokens.push_back(bonus);
            if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, bonus); !em) {
                return em;
            }
        }
        if (accDraft.first < accDraft.second) {
            if (const std::expected<void, herald::types::APIError> rb = runner.restoreSpecStep(accDraft.first, accDraft.second + 1); !rb) {
                runner.m_liveTokens.clear();
                return rb;
            }
        }
        ctx.pos += (accDraft.first + 1);
        for (std::size_t s = 0; s <= accDraft.first; ++s) {
            runner.m_liveTokens.push_back(verifyIds[s]);
        }
        return st.pendingTokens.empty() ? std::expected<void, herald::types::APIError> { } : copyHiddenToBatchH(runner, false, accDraft.first + 1);
    }

    /// @brief Runs draftless SAM/PLD/n-gram greedy speculative decode loop (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDraftlessLoop(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx)
    {
        const Speculative::NgramConfig specCfg = runner.m_options.specConfig.validated();
        Speculative::NgramProposer proposer = Speculative::NgramProposer::seeded(specCfg, ctx.promptIds);
        std::optional<std::uint32_t> pendingTok;
        while (canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            const std::expected<std::uint32_t, herald::types::APIError> t0Res = pendingTok ? std::expected<std::uint32_t, herald::types::APIError>(*pendingTok) : runner.sampleNextToken(*ctx.request, ctx.uniqueSeenIds, ctx.generated.size());
            pendingTok.reset();
            if (!t0Res) {
                return std::unexpected(t0Res.error());
            }
            const std::uint32_t t0 = *t0Res;
            if (runner.m_tokenizer.isStopToken(t0)) {
                ctx.reason = herald::types::FinishReason::Stop;
                break;
            }
            proposer.observe(std::span(&t0, 1));
            const std::size_t remCtx = (runner.m_options.maxContextTokens > ctx.pos + 1) ? (runner.m_options.maxContextTokens - ctx.pos - 1) : 0;
            const std::size_t remGen = (ctx.maxNew > ctx.generated.size() + 1) ? static_cast<std::size_t>(ctx.maxNew - ctx.generated.size() - 1) : 0;
            const std::size_t kReq = std::min<std::size_t>(specCfg.specK - 1, std::min(remGen, remCtx));
            const std::vector<std::uint32_t> proposal = (kReq > 0) ? proposer.propose(kReq) : std::vector<std::uint32_t> { };
            if (proposal.empty()) {
                if (const std::expected<void, herald::types::APIError> s = emitAndStepDraftlessMiss(runner, ctx, t0); !s) {
                    return s;
                }
                continue;
            }
            const std::expected<std::uint32_t, herald::types::APIError> corr = verifyDraftlessBatch(runner, ctx, t0, proposal, proposer);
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
        if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, t0); !em) {
            return em;
        }
        if (!canContinueDecode({ ctx.cancelled, ctx.hitStop }, ctx.generated.size(), ctx.maxNew, ctx.pos, runner.m_options.maxContextTokens)) {
            return { };
        }
        ctx.decodeStart = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        if (const std::expected<void, herald::types::APIError> fw = runner.forwardToken(t0, ctx.pos++, true); !fw) {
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
        std::uint32_t t0,
        const std::vector<std::uint32_t>& proposal,
        Speculative::NgramProposer& proposer)
    {
        const std::size_t kVer = proposal.size();
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> verifyIds { };
        verifyIds[0] = t0;
        std::copy_n(proposal.data(), kVer, verifyIds.data() + 1);
        ctx.decodeStart = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        if (const std::expected<void, herald::types::APIError> fw = runner.forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), kVer + 1), ctx.pos); !fw) {
            runner.m_liveTokens.clear();
            return std::unexpected(fw.error());
        }
        const std::size_t base = ctx.uniqueSeenIds.size();
        ctx.evalSeen.assign(ctx.uniqueSeenIds.begin(), ctx.uniqueSeenIds.end());
        std::size_t accepted = 0;
        std::uint32_t nextCorr = 0;
        for (std::size_t s = 0; s <= kVer; ++s) {
            appendEvalUnique(ctx, base, verifyIds[s]);
            if (const std::expected<void, herald::types::APIError> cp = copyVerifyLogitSlice(runner, ctx, s, base); !cp) {
                return std::unexpected(cp.error());
            }
            const std::expected<std::uint32_t, herald::types::APIError> tok = runner.sampleNextToken(*ctx.request, ctx.evalSeen, ctx.generated.size() + s + 1);
            if (!tok) {
                return std::unexpected(tok.error());
            }
            if (s < kVer && *tok == verifyIds[s + 1]) {
                accepted = s + 1;
                continue;
            }
            nextCorr = *tok;
            break;
        }
        resetSeenUploads(runner, ctx, base);
        if (const std::expected<void, herald::types::APIError> c = commitDraftlessBatch(runner, ctx, verifyIds, { accepted, kVer }, proposer); !c) {
            return std::unexpected(c.error());
        }
        return nextCorr;
    }

    /// @brief Records draftless stats, rolls back, observes accepted drafts, and emits tokens (`REQ-020-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitDraftlessBatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx,
        const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
        std::pair<std::size_t, std::size_t> accVer,
        Speculative::NgramProposer& proposer)
    {
        const std::size_t examined = std::min(accVer.first + 1, accVer.second);
        proposer.recordAccept(accVer.first, examined);
        runner.m_lastSpecStats.proposed += accVer.second;
        runner.m_lastSpecStats.accepted += accVer.first;
        runner.m_lastSpecStats.examined += examined;
        runner.m_specDraftsProposedTotal.fetch_add(accVer.second, std::memory_order_relaxed);
        runner.m_specDraftsAcceptedTotal.fetch_add(accVer.first, std::memory_order_relaxed);
        runner.m_specDraftsExaminedTotal.fetch_add(examined, std::memory_order_relaxed);
        if (accVer.first < accVer.second) {
            if (const std::expected<void, herald::types::APIError> rb = runner.restoreSpecStep(accVer.first, accVer.second + 1); !rb) {
                runner.m_liveTokens.clear();
                return rb;
            }
        }
        ctx.pos += (accVer.first + 1);
        for (std::size_t s = 0; s <= accVer.first; ++s) {
            runner.m_liveTokens.push_back(verifyIds[s]);
        }
        if (accVer.first > 0) {
            proposer.observe(std::span<const std::uint32_t>(verifyIds.data() + 1, accVer.first));
        }
        for (std::size_t s = 0; s <= accVer.first && !ctx.cancelled && !ctx.hitStop && ctx.generated.size() < ctx.maxNew; ++s) {
            if (const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, verifyIds[s]); !em) {
                return em;
            }
        }
        return { };
    }

    /// @brief Flushes thinking and tool parsers and emits the terminal event (`REQ-013-05`, `REQ-016-05`).
    static void flushAndFinish(SessionCtx& ctx)
    {
        if (!ctx.cancelled) {
            for (const herald::types::TokenEvent& tev : ctx.thinkParser.flush()) {
                if (!routeThinkingEvent(tev, *ctx.onToken, ctx.toolParser)) {
                    ctx.cancelled = true;
                    break;
                }
            }
        }
        if (!ctx.cancelled && ctx.toolParser) {
            for (const herald::types::TokenEvent& ev : ctx.toolParser->flush()) {
                if (*ctx.onToken && !(*ctx.onToken)(ev)) {
                    ctx.cancelled = true;
                    break;
                }
            }
            if (ctx.toolParser->emittedToolCalls() > 0 && ctx.reason == herald::types::FinishReason::Stop) {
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
        const std::chrono::steady_clock::time_point prefillStart = std::chrono::steady_clock::now();
        const std::expected<std::size_t, herald::types::APIError> startPos = resolvePrefix(runner, ctx.promptIds);
        if (!startPos) {
            return std::unexpected(startPos.error());
        }
        ctx.startPos = *startPos;
        const std::size_t sysEnd = formatted.systemPrefixChars > 0 ? runner.m_tokenizer.encode(std::string_view(formatted.fullPrompt).substr(0, formatted.systemPrefixChars)).size() : 0;
        const std::size_t histEnd = formatted.historyPrefixChars > 0 ? runner.m_tokenizer.encode(std::string_view(formatted.fullPrompt).substr(0, formatted.historyPrefixChars)).size() : 0;
        if (const std::expected<void, herald::types::APIError> pf = runPromptPrefill(runner, ctx, { sysEnd, histEnd }); !pf) {
            return pf;
        }
        ctx.prefillUs = elapsedUs(prefillStart);
        ctx.generated.reserve(static_cast<std::size_t>(ctx.maxNew));
        for (DeviceSlot& dev : runner.m_devices) {
            dev.uploadedSeenCount = 0;
        }
        ctx.pos = ctx.promptIds.size();
        const herald::types::ChatCompletionRequest& request = *ctx.request;
        const bool toolsActive = !request.tools.empty() && request.toolChoiceMode != herald::types::ToolChoiceMode::None;
        if (toolsActive) {
            ctx.toolParser.emplace(request.tools, "q4_" + std::to_string(request.seed ? static_cast<std::uint64_t>(*request.seed) : (runner.m_nextToolCallBatchId.fetch_add(1, std::memory_order_relaxed) + 1)));
        }
        ctx.hasPenaltiesReq = (request.presencePenalty.value_or(0.0) != 0.0) || (std::abs(request.repetitionPenalty.value_or(1.0) - 1.0) > 1e-6);
        runner.m_lastSpecStats = { };
        runner.m_lastMtpStats = { };
        return { };
    }

    /// @brief Runs the chosen decode loop mode for `ctx` (`REQ-019-07`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDecodeDispatch(
        Qwen4ExpModelRunner& runner,
        SessionCtx& ctx)
    {
        const float reqTemp = static_cast<float>(ctx.request->temperature.value_or(0.7));
        const bool draftlessOn = runner.m_options.specConfig.enabled() && Speculative::supportsDraftless(reqTemp, false);
        const bool dflashOn = runner.dflashActive() && (reqTemp <= 0.0F) && !draftlessOn;
        const bool mtpOn = runner.m_mtpActive && runner.m_mtp && !draftlessOn && !dflashOn;
        switch (chooseDecodeMode(draftlessOn, dflashOn, mtpOn, ctx.maxNew)) {
        case Q4DecodeMode::Draftless:
            return runDraftlessLoop(runner, ctx);
        case Q4DecodeMode::Dflash:
            return runDflashLoop(runner, ctx);
        case Q4DecodeMode::Mtp:
            return runMtpLoop(runner, ctx, reqTemp <= 0.0F);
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
    return parallelDevices([&](std::size_t r) {
        return DecodeOps::applyPenaltiesOne(m_devices[r], { m_lmHeadShards[r].rows, m_lmHeadRowOffsets[r] }, seenIds, cfg);
    });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::buildSamplingDistribution(
    const herald::types::ChatCompletionRequest& request,
    std::span<const std::uint32_t> uniqueSeenIds,
    TokenProbList& outDist)
{
    outDist.clear();
    const SamplingSettings cfg = extractSampling(request, !uniqueSeenIds.empty());
    if (const std::expected<void, herald::types::APIError> pen = applySamplingPenalties(request, uniqueSeenIds); !pen) {
        return pen;
    }
    const std::expected<LogitPairVec, herald::types::APIError> cand = DecodeOps::gatherCandidates(*this, cfg, std::max(cfg.temperature, 1e-6F));
    if (!cand) {
        return std::unexpected(cand.error());
    }
    const std::vector<double> probs = computeTruncatedProbs(*cand, cfg.minP, cfg.topP);
    const double renorm = std::accumulate(probs.begin(), probs.end(), 0.0);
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
    const SamplingSettings cfg = extractSampling(request, !uniqueSeenIds.empty());
    if (const std::expected<void, herald::types::APIError> pen = applySamplingPenalties(request, uniqueSeenIds); !pen) {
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
    const double renorm = std::accumulate(probs.begin(), probs.end(), 0.0);
    std::mt19937_64 localRng;
    if (request.seed) {
        localRng.seed(static_cast<std::uint64_t>(*request.seed) + stepIndex);
    }
    std::uniform_real_distribution<double> dist(0.0, renorm);
    const double target = dist(request.seed ? localRng : m_rng);
    double run = 0.0;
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
    ctx.request = &request;
    ctx.onToken = &onToken;
    ctx.promptIds = m_tokenizer.encode(formatted.fullPrompt);
    ctx.thinkParser = herald::types::StreamingThinkingParser(formatted.startsInThinking);
    if (ctx.promptIds.empty() || ctx.promptIds.size() >= m_options.maxContextTokens) {
        return std::unexpected(ctx.promptIds.empty() ? detail::runnerError("Encoded prompt is empty", "empty_prompt") : herald::types::makeApiError(Http::StatusCode::BadRequest, "Prompt exceeds max context length", "invalid_request_error", "context_length_exceeded"));
    }
    const std::uint64_t remCtx = static_cast<std::uint64_t>(m_options.maxContextTokens - ctx.promptIds.size());
    ctx.maxNew = request.maxTokens ? std::min<std::uint64_t>(*request.maxTokens, remCtx) : remCtx;
    if (const std::expected<void, herald::types::APIError> prep = DecodeOps::prepareDecodeSession(*this, ctx, formatted); !prep) {
        return std::unexpected(prep.error());
    }
    if (const std::expected<void, herald::types::APIError> dec = DecodeOps::runDecodeDispatch(*this, ctx); !dec) {
        return std::unexpected(dec.error());
    }
    const std::uint64_t decodeUs = ctx.decodeStart ? elapsedUs(*ctx.decodeStart) : 0ULL;
    DecodeOps::flushAndFinish(ctx);
    const std::expected<herald::types::TokenUsage, Http::StatusCode> usage = herald::types::makeTokenUsage(ctx.promptIds.size(), ctx.generated.size(), static_cast<std::uint64_t>(ctx.startPos), ctx.prefillUs, decodeUs);
    return usage ? std::expected<herald::types::TokenUsage, herald::types::APIError>(*usage) : std::unexpected(detail::runnerError("Token usage overflow", "usage_overflow"));
}

} // namespace herald::runner
