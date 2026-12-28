// REQ-019-07, REQ-005-04, REQ-013-05, REQ-016-05, REQ-018-05.
#include "DecodeOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Finds the largest cached ChatML boundary valid for `fullPrompt` within `lcp` (`REQ-019-07`).
auto DecodeOps::findReusableChatBoundary(
    const Qwen4ExpModelRunner& runner,
    std::string_view fullPrompt,
    std::size_t lcp) noexcept -> Qwen4ExpModelRunner::PromptTokenBoundary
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
auto DecodeOps::encodePromptIncremental(
    Qwen4ExpModelRunner& runner,
    std::string_view fullPrompt) -> std::vector<std::uint32_t>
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

/// @brief Reuses or re-seeds the runner's cached incremental `NgramProposer` (`REQ-020-02`).
auto DecodeOps::syncCachedProposer(
    Qwen4ExpModelRunner& runner,
    const speculative::NgramConfig& specCfg,
    std::span<const std::uint32_t> promptIds) -> speculative::NgramProposer&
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
auto DecodeOps::observeProposerTokens(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens) -> void
{
    if (tokens.empty() || !runner.m_cachedProposer.has_value()) {
        return;
    }
    runner.m_cachedProposer->observe(tokens);
    runner.m_cachedProposerTokens.insert(runner.m_cachedProposerTokens.end(), tokens.begin(), tokens.end());
}

/// @brief Samples a token under greedy or stochastic point-mass speculation (`REQ-020-02`, `REQ-021-02`).
auto DecodeOps::samplePointSpecToken(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DeterministicSpecState& spec,
    std::span<const std::uint32_t> seen,
    std::size_t stepIndex) -> std::expected<std::uint32_t, herald::types::APIError>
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
auto DecodeOps::checkDeterministicDraftSlot(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DeterministicSpecState& spec,
    std::optional<std::uint32_t> draftTok,
    std::size_t stepIndex) -> std::expected<std::optional<std::uint32_t>, herald::types::APIError>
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
auto DecodeOps::applyPenaltiesOne(
    DeviceSlot& dev,
    std::pair<std::size_t, std::size_t> shardRange,
    std::span<const std::uint32_t> seenIds,
    const SamplingSettings& cfg) noexcept -> std::expected<void, herald::types::APIError>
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

/// @brief Reduce two disjoint vocabulary partitions to one global token.
/// @details REQ-019-17 uses the in-order queues (OpenCL 1.2 §5.13) and reads only two scores and the winning index.
/// @param[in,out] out Device with the lower token indices.
/// @param[in,out] peer Device with the higher token indices.
/// @param[in] cut Number of rows on the output device.
/// @return Global token index or the first backend or range error.
/// @throws std::bad_alloc if error construction fails.
auto DecodeOps::selectPartitionWinner(DeviceSlot& out, DeviceSlot& peer, std::size_t cut) -> std::expected<std::uint32_t, herald::types::APIError>
{
    const std::size_t rows                                   = peer.tailLogits.size();
    const std::expected<void, herald::types::APIError> local = detail::wrapCompute(out.backend->argmax(out.bufArgmaxVal, out.bufArgmaxIdx, out.bufLogits, cut));
    if (!local) {
        return std::unexpected(local.error());
    }
    // Submit the larger reduction before the blocking peer read flushes the other queue.
    const std::expected<void, herald::types::APIError> submit = detail::wrapCompute(out.backend->flush());
    if (!submit) {
        return std::unexpected(submit.error());
    }
    const std::expected<void, herald::types::APIError> remote = detail::wrapCompute(peer.backend->argmax(peer.bufArgmaxVal, peer.bufArgmaxIdx, peer.bufLogits, rows));
    if (!remote) {
        return std::unexpected(remote.error());
    }
    float peerScore                                         = 0.0F;
    float localScore                                        = 0.0F;
    const std::expected<void, herald::types::APIError> tail = detail::wrapCompute(peer.backend->download(peer.bufArgmaxVal, std::as_writable_bytes(std::span(&peerScore, 1))));
    if (!tail) {
        return std::unexpected(tail.error());
    }
    const std::expected<void, herald::types::APIError> head = detail::wrapCompute(out.backend->download(out.bufArgmaxVal, std::as_writable_bytes(std::span(&localScore, 1))));
    if (!head) {
        return std::unexpected(head.error());
    }
    // REQ-019-17. The first partition owns every lower token index on a tie.
    const bool usePeer                                      = peerScore > localScore;
    DeviceSlot& winner                                      = usePeer ? peer : out;
    std::uint32_t index                                     = 0;
    const std::expected<void, herald::types::APIError> read = detail::wrapCompute(winner.backend->download(winner.bufArgmaxIdx, std::as_writable_bytes(std::span(&index, 1))));
    if (!read) {
        return std::unexpected(read.error());
    }
    if (index >= (usePeer ? rows : cut)) {
        return std::unexpected(detail::runnerError("Invalid partition token index", "invalid_token"));
    }
    return static_cast<std::uint32_t>((usePeer ? cut : 0U) + index);
}

/// @brief Computes greedy argmax across PP or TP devices (`REQ-019-07`).
auto DecodeOps::selectGreedyToken(Qwen4ExpModelRunner& runner) -> std::expected<std::uint32_t, herald::types::APIError>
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

/// @brief Download a bounded set of raw scores and global token indices.
/// @details REQ-019-20 rejects indices outside the selected partition before adding its offset.
/// @param[in,out] device Source device after local selection.
/// @param[in] rows Number of local vocabulary rows.
/// @param[in] offset First global token index.
/// @param[out] pairs Storage for the selected rows.
/// @return Success or the first transfer or range error.
/// @throws std::bad_alloc if error construction fails.
/// @satisfies REQ-019-20
static auto readPartition(DecodeOps::DeviceSlot& device, std::size_t rows, std::size_t offset, std::span<LogitPair> pairs) -> std::expected<void, herald::types::APIError>
{
    std::array<float, 256> scores { };
    std::array<std::uint32_t, 256> ids { };
    const std::expected<void, herald::types::APIError> values = detail::wrapCompute(device.backend->download(device.bufTopKVals, std::as_writable_bytes(std::span(scores).first(pairs.size()))));
    if (!values) {
        return values;
    }
    const std::expected<void, herald::types::APIError> indices = detail::wrapCompute(device.backend->download(device.bufTopKIds, std::as_writable_bytes(std::span(ids).first(pairs.size()))));
    if (!indices) {
        return indices;
    }
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        if (ids[i] >= rows) {
            return std::unexpected(detail::runnerError("Invalid partition candidate", "invalid_token"));
        }
        pairs[i] = { scores[i], static_cast<std::uint32_t>(offset + ids[i]) };
    }
    return { };
}

/// @brief Check both row ranges and the bounded selection size.
/// @details REQ-019-20 keeps every global candidate index representable.
/// @param[in] cut Number of lower rows.
/// @param[in] rows Number of upper rows.
/// @param[in] k Requested candidate count.
/// @param[in] temperature Sampling temperature.
/// @return True for a valid selection.
/// @throws None (noexcept).
/// @satisfies REQ-019-20
static bool validPartitionSelection(std::size_t cut, std::size_t rows, std::size_t k, float temperature) noexcept
{
    constexpr std::size_t limit = std::numeric_limits<std::uint32_t>::max();
    return (cut > 0U) && (rows > 0U) && (cut <= limit) && (rows <= limit - cut) && (k > 0U) && (k <= 256U) && (temperature > 0.0F);
}

/// @brief Merge bounded candidates from two disjoint vocabulary ranges.
/// @details REQ-019-20 ranks raw logits before scaling and resolves ties by global token index.
/// @param[in,out] out Device holding the lower token indices.
/// @param[in,out] peer Device holding the remaining token indices.
/// @param[in] cut Number of rows on the output device.
/// @param[in] k Requested candidate count from one to 256.
/// @param[in] temperature Positive sampling temperature.
/// @return Ranked candidates or the first selection or transfer error.
/// @throws std::bad_alloc if candidate allocation fails.
/// @satisfies REQ-019-20
auto DecodeOps::gatherPartitionTopK(DeviceSlot& out, DeviceSlot& peer, std::size_t cut, std::size_t k, float temperature) -> std::expected<LogitPairVec, herald::types::APIError>
{
    const std::size_t rows = peer.tailLogits.size();
    if (!validPartitionSelection(cut, rows, k, temperature)) {
        return std::unexpected(detail::runnerError("Invalid partition selection", "invalid_parameter"));
    }
    const std::size_t headCount = std::min(k, cut);
    const std::size_t tailCount = std::min(k, rows);
    // REQ-019-20. Submit the larger reduction before waiting for either device.
    const std::expected<void, herald::types::APIError> head = detail::wrapCompute(out.backend->topKSelect(out.bufTopKVals, out.bufTopKIds, out.bufLogits, cut, headCount));
    if (!head) {
        return std::unexpected(head.error());
    }
    const std::expected<void, herald::types::APIError> submit = detail::wrapCompute(out.backend->flush());
    if (!submit) {
        return std::unexpected(submit.error());
    }
    const std::expected<void, herald::types::APIError> tail = detail::wrapCompute(peer.backend->topKSelect(peer.bufTopKVals, peer.bufTopKIds, peer.bufLogits, rows, tailCount));
    if (!tail) {
        return std::unexpected(tail.error());
    }
    std::array<LogitPair, 256> high { };
    std::array<LogitPair, 256> low { };
    const std::span<LogitPair> upper                             = std::span(high).first(tailCount);
    const std::span<LogitPair> lower                             = std::span(low).first(headCount);
    const std::expected<void, herald::types::APIError> upperRead = readPartition(peer, rows, cut, upper);
    if (!upperRead) {
        return std::unexpected(upperRead.error());
    }
    const std::expected<void, herald::types::APIError> lowerRead = readPartition(out, cut, 0, lower);
    if (!lowerRead) {
        return std::unexpected(lowerRead.error());
    }
    LogitPairVec merged(headCount + tailCount);
    std::merge(lower.begin(), lower.end(), upper.begin(), upper.end(), merged.begin(), rankLogitPairDesc);
    merged.resize(std::min(k, cut + rows));
    for (LogitPair& candidate : merged) {
        candidate.first /= temperature;
    }
    return merged;
}

/// @brief Gathers top-K candidates from device(s) scaled by `effTemp` (`REQ-019-07`).
auto DecodeOps::gatherTopKCandidates(
    Qwen4ExpModelRunner& runner,
    std::size_t topK,
    float effTemp) -> std::expected<LogitPairVec, herald::types::APIError>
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
auto DecodeOps::gatherTopKTp(
    Qwen4ExpModelRunner& runner,
    std::size_t k,
    float effTemp) -> std::expected<LogitPairVec, herald::types::APIError>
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

/// @brief Retain the highest scoring grammar continuations.
/// @details REQ-015-02 applies the grammar before top-k so rare mandatory tokens remain reachable.
/// @param[in] runner Model with the active tokenizer.
/// @param[in,out] candidates Full vocabulary sorted and compacted in place.
/// @param[in] keep Maximum number of legal tokens.
/// @param[in] constraint Current Draft-07 grammar state.
/// @throws std::bad_alloc on token or grammar state allocation.
void DecodeOps::filterStrict(Qwen4ExpModelRunner& runner, LogitPairVec& candidates, std::size_t keep, const json::JsonConstraint& constraint)
{
    std::sort(candidates.begin(), candidates.end(), rankLogitPairDesc);
    std::size_t count = 0;
    for (const LogitPair& candidate : candidates) {
        if (runner.m_tokenizer.isStopToken(candidate.second) || !std::isfinite(candidate.first)) {
            continue;
        }
        const std::expected<std::string, tokenizer::ErrorCode> piece = runner.m_tokenizer.decodeToken(candidate.second, true);
        if (piece.has_value() && !piece->empty() && constraint.canFeed(*piece)) {
            candidates[count++] = candidate;
            if (count == keep) {
                break;
            }
        }
    }
    candidates.resize(count);
}

/// @brief Downloads full vocabulary logits and sorts top candidates (`REQ-019-07`).
auto DecodeOps::gatherFullVocabCandidates(
    Qwen4ExpModelRunner& runner,
    std::size_t topK,
    float effTemp, const json::JsonConstraint* constraint) -> std::expected<LogitPairVec, herald::types::APIError>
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
    if (constraint != nullptr) {
        filterStrict(runner, cand, keep, *constraint);
        if (cand.empty()) {
            return std::unexpected(detail::runnerError("No legal response token", "decode_error"));
        }
    } else {
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(), rankLogitPairDesc);
        cand.resize(keep);
    }
    return cand;
}

/// @brief Gathers candidates (on-device top-K or host fallback) (`REQ-019-07`).
auto DecodeOps::gatherCandidates(
    Qwen4ExpModelRunner& runner,
    const SamplingSettings& cfg,
    float effTemp, const json::JsonConstraint* constraint) -> std::expected<LogitPairVec, herald::types::APIError>
{
    if (constraint != nullptr) {
        const bool greedy = effTemp <= 0.0F;
        return gatherFullVocabCandidates(runner, greedy ? 1U : cfg.topK, greedy ? 1.0F : effTemp, constraint);
    }
    if ((cfg.topK >= 1) && (cfg.topK <= 256)) {
        return gatherTopKCandidates(runner, cfg.topK, effTemp);
    }
    return gatherFullVocabCandidates(runner, cfg.topK, effTemp);
}

/// @brief Searches `m_prefixCache` for the longest strict prefix of `promptIds` (`REQ-019-07`).
auto DecodeOps::findLongestCachedPrefix(
    const Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> promptIds) noexcept -> std::pair<std::size_t, std::size_t>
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
auto DecodeOps::resolvePrefix(
    Qwen4ExpModelRunner& runner,
    std::span<const std::uint32_t> promptIds) -> std::expected<std::size_t, herald::types::APIError>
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
/// @endcond

} // namespace herald::runner
