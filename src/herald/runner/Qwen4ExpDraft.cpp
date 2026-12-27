// REQ-019-07, REQ-005-04, REQ-013-05, REQ-016-05, REQ-018-05.
#include "DecodeOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Updates the measured single-token step latency EMA for the DFlash2 circuit-breaker (`REQ-021-02`).
auto DecodeOps::recordSingleDflashTiming(DflashLoopState& st, double stepUs) noexcept -> void
{
    st.emaSingleUs     = st.hasSingleSample ? (0.75 * st.emaSingleUs + 0.25 * stepUs) : stepUs;
    st.hasSingleSample = true;
}

/// @brief Keeps Sparse-MoE DFlash2 drafts within the `batch <= 4` Wave32 `matmat_small` sweet spot (`REQ-021-02`).
auto DecodeOps::updateDflashDraftCap(DflashLoopState& st, std::pair<std::size_t, std::size_t> accProp) noexcept -> void
{
    (void)accProp;
    st.adaptiveMaxDrafts = std::min<std::size_t>(st.blkCap, 3U);
}

/// @brief Updates DFlash2 throughput EMA and trips an adaptive cooldown on sustained slowdown (`REQ-021-02`).
auto DecodeOps::recordDflashBlockOutcome(
    DflashLoopState& st,
    std::pair<std::size_t, std::size_t> accProp,
    double blockUs,
    bool isSparseMoe) noexcept -> void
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
auto DecodeOps::reduceTpVerifyGreedyIds(
    const Qwen4ExpModelRunner& runner,
    std::size_t slotCount,
    const std::vector<std::vector<float>>& rankVals,
    const std::vector<std::vector<std::uint32_t>>& rankIds,
    std::vector<std::uint32_t>& outIds) -> void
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
auto DecodeOps::runVerifyArgmaxOnDevice(
    DeviceSlot& dev,
    std::size_t vocabLen,
    std::size_t slotCount) noexcept -> bool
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
auto DecodeOps::runVerifyTopKOnDevice(
    DeviceSlot& dev,
    std::size_t vocabLen,
    std::pair<std::size_t, std::size_t> kAndStride,
    std::size_t slotCount) noexcept -> bool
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
auto DecodeOps::prefetchVerifyGreedyTp(
    Qwen4ExpModelRunner& runner,
    std::size_t slotCount,
    std::vector<std::uint32_t>& outIds) -> std::expected<bool, herald::types::APIError>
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
auto DecodeOps::prefetchVerifyGreedyPp(
    Qwen4ExpModelRunner& runner,
    const SessionCtx& ctx,
    std::size_t slotCount,
    std::vector<std::uint32_t>& outIds) -> std::expected<bool, herald::types::APIError>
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
auto DecodeOps::buildPrefetchedTopKDists(
    const SamplingSettings& cfg,
    std::size_t slotCount,
    std::size_t k,
    std::pair<std::span<const float>, std::span<const std::uint32_t>> raw,
    std::vector<TokenProbList>& outDists) -> void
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
auto DecodeOps::mergeTpVerifyTopK(
    const Qwen4ExpModelRunner& runner,
    const SamplingSettings& cfg,
    std::pair<std::size_t, std::size_t> slotK,
    const std::pair<std::vector<std::vector<float>>, std::vector<std::vector<std::uint32_t>>>& perRank,
    std::vector<TokenProbList>& outDists) -> void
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
auto DecodeOps::prefetchVerifyTopKTp(
    Qwen4ExpModelRunner& runner,
    const SamplingSettings& cfg,
    std::size_t slotCount,
    std::vector<TokenProbList>& outDists) -> std::expected<bool, herald::types::APIError>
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
auto DecodeOps::prefetchVerifyTopKPp(
    Qwen4ExpModelRunner& runner,
    const SessionCtx& ctx,
    std::size_t slotCount,
    std::vector<TokenProbList>& outDists) -> std::expected<bool, herald::types::APIError>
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

/// @brief Runs exact lossless point-mass target verification for deterministic DFlash2 drafts (`REQ-021-02`).
auto DecodeOps::acceptOrResampleDflashSlot(
    DflashLoopState& st,
    const TokenProbList& targetDist,
    const DflashSlotQuery& q) -> std::optional<std::uint32_t>
{
    // Draw once from p_target: accepts d w.p. p(d), and on mismatch emits x ~ norm(max(0, p - delta_d)).
    const std::uint32_t sampled = sampleFromDistribution(targetDist, st.spec.rng);
    if (q.draftTok.has_value() && (sampled == *q.draftTok)) {
        return std::nullopt;
    }
    return sampled;
}

/// @brief Evaluates one DFlash2 verify slot using exact greedy or Leviathan `p(x)/q(x)` rules (`REQ-021-02`).
auto DecodeOps::checkDflashDraftSlot(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DflashLoopState& st,
    const VerifyPrefetch& pf,
    const DflashSlotQuery& q) -> std::expected<std::optional<std::uint32_t>, herald::types::APIError>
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
auto DecodeOps::stepAndEmitSingleDflash(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DflashLoopState& st,
    std::uint32_t anchor) -> std::expected<std::uint32_t, herald::types::APIError>
{
    const std::expected<std::uint32_t, herald::types::APIError> nx = stepOneWithOptionalTap(runner, ctx, anchor, true, &st.spec);
    if (!nx.has_value()) {
        return std::unexpected(nx.error());
    }
    const std::expected<void, herald::types::APIError> em = emitToken(runner, ctx, *nx);
    return em.has_value() ? std::expected<std::uint32_t, herald::types::APIError>(*nx) : std::unexpected(em.error());
}

/// @brief Builds the `DFlash2DraftRequest` metadata for the current block iteration (`REQ-021-02`).
auto DecodeOps::buildDflashDraftRequest(
    const Qwen4ExpModelRunner& runner,
    const SessionCtx& ctx,
    const DFlash2TokEmbdView& tokView,
    std::pair<std::uint32_t, std::size_t> anchorAndMaxD) noexcept -> DFlash2DraftRequest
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
auto DecodeOps::stepDflashCooldown(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DflashLoopState& st,
    std::uint32_t anchor) -> std::expected<std::uint32_t, herald::types::APIError>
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
auto DecodeOps::stepDflashBlock(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    const DFlash2TokEmbdView& tokView,
    DflashLoopState& st,
    std::uint32_t anchor) -> std::expected<std::uint32_t, herald::types::APIError>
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
auto DecodeOps::runDflashLoop(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    bool isGreedy) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::verifyDflashBlock(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DflashLoopState& st,
    std::uint32_t curAnchor,
    const std::vector<std::uint32_t>& drafts) -> std::expected<std::uint32_t, herald::types::APIError>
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
auto DecodeOps::populateDflashVerifyPrefetch(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    bool isGreedy,
    std::size_t slotCount) -> std::expected<VerifyPrefetch, herald::types::APIError>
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
auto DecodeOps::scoreDflashSubBatch(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DflashLoopState& st,
    std::size_t slotOff,
    std::span<const std::uint32_t> subDrafts) -> std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError>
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
auto DecodeOps::verifyDflashSubBatch(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DflashLoopState& st,
    std::pair<std::uint32_t, std::size_t> anchorAndOff,
    std::span<const std::uint32_t> subDrafts) -> std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError>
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
/// @endcond

} // namespace herald::runner
