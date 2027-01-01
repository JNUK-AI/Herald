// REQ-019-07, REQ-005-04, REQ-013-05, REQ-016-05, REQ-018-05, REQ-019-43.
#include "DecodeOps.hpp"

#include "StrictOutput.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Restores matched snapshot index `bestIdx` with append-only skip when valid (`REQ-019-07`).
auto DecodeOps::restoreMatchedSnapshot(
    Qwen4ExpModelRunner& runner,
    std::size_t bestIdx,
    std::size_t bestLen) -> std::expected<std::size_t, herald::types::APIError>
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
auto DecodeOps::dflashTargetsOnGpu1(const Qwen4ExpModelRunner& runner) noexcept -> bool
{
    if (runner.m_dflash == nullptr) {
        return true;
    }
    return std::all_of(runner.m_dflash->config().targetLayers.begin(), runner.m_dflash->config().targetLayers.end(), [&](std::uint32_t tl) noexcept {
        return (tl < runner.m_layers.size()) && (runner.m_layers[tl].deviceIdx == 1);
    });
}

/// @brief Returns `true` when 2-GPU pipeline topology and layer counts are eligible (`REQ-008`, `REQ-019-07`).
auto DecodeOps::is2GpuPipelineTopology(const Qwen4ExpModelRunner& runner) noexcept -> bool
{
    return !runner.m_tensorParallel && (runner.m_devices.size() == 2) && (runner.m_outputDeviceIdx == 1)
        && (runner.m_perDeviceLayerCounts[0] > 0) && (runner.m_perDeviceLayerCounts[1] > 0);
}

/// @brief Returns `true` when `layer` is valid for 2-GPU pipelined prefill (`REQ-008`, `REQ-019-07`).
auto DecodeOps::isPipeLayerValid(const LayerWeights& layer, std::size_t il, std::size_t ppSplit) noexcept -> bool
{
    const bool badSplit = (layer.deviceIdx == 0) && (ppSplit != il);
    const bool badPle   = layer.hasPle && (layer.pleConvRingDev == compute::invalidBufferId);
    return !badSplit && (layer.deviceIdx <= 1) && layer.moeOnDevice && !badPle;
}

/// @brief Computes `(eligible, ppSplit)` for 2-GPU chunk-pipelined prefill (`REQ-008`, `REQ-019-07`).
auto DecodeOps::check2GpuPipeline(const Qwen4ExpModelRunner& runner) noexcept -> std::pair<bool, std::size_t>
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

/// @brief Executes one overlapped 2-GPU pipelined prefill span (`REQ-008`, `REQ-019-07`).
auto DecodeOps::run2GpuPipeSpan(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::pair<std::size_t, std::size_t> span,
    std::pair<std::size_t, std::size_t> splitChunk) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::joinAndCheckPipeStages(
    Qwen4ExpModelRunner& runner,
    std::thread& s1Thread,
    const std::expected<void, herald::types::APIError>& s1Res,
    const std::expected<void, herald::types::APIError>& s0Res) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::drive2GpuPipeChunks(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    const std::vector<PipeChunk>& chunks,
    std::pair<std::size_t, std::size_t> splitChunk) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::advancePrefillSpan(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::pair<bool, std::size_t> pipe,
    std::pair<std::size_t, std::size_t> curSpanEnd,
    std::size_t maxChunk) -> std::expected<std::size_t, herald::types::APIError>
{
    const std::size_t cur       = curSpanEnd.first;
    const std::size_t spanEnd   = curSpanEnd.second;
    const bool hasColdMoe       = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [](const LayerWeights& layer) noexcept {
        return layer.moeOnDevice && (layer.coldExpertCount > 0U);
    });
    const std::size_t pipeChunk = computePipeChunkLen(spanEnd - cur, maxChunk, hasColdMoe);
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

/// @brief Resolves a ChatML byte boundary offset to its token count from cached boundaries (`REQ-019-43`).
/// @satisfies REQ-019-43
auto DecodeOps::lookupBoundaryTokens(const Qwen4ExpModelRunner& runner, std::size_t charOffset) noexcept -> std::size_t
{
    if (charOffset == 0U) {
        return 0U;
    }
    for (const Qwen4ExpModelRunner::PromptTokenBoundary& b : runner.m_cachedPromptBoundaries) {
        if (b.charOffset == charOffset) {
            return b.tokenOffset;
        }
    }
    return 0U;
}

/// @brief Prefills prompt tokens across `[curLimit.first, curLimit.second)` (`REQ-019-43`).
/// @satisfies REQ-019-43
auto DecodeOps::prefillToLimit(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::pair<bool, std::size_t> pipe,
    std::pair<std::size_t, std::size_t> curLimit,
    std::size_t maxChunk) -> std::expected<void, herald::types::APIError>
{
    std::size_t cur = curLimit.first;
    while (cur < curLimit.second) {
        if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
            return std::unexpected(detail::runnerError("Generation aborted due to server shutdown", "server_shutdown"));
        }
        const std::expected<std::size_t, herald::types::APIError> nextCur = advancePrefillSpan(runner, ctx, pipe, { cur, curLimit.second }, maxChunk);
        if (!nextCur.has_value()) {
            return std::unexpected(nextCur.error());
        }
        cur = *nextCur;
    }
    return { };
}

/// @brief Prefills to `boundary` and captures a prefix snapshot when strictly inside the prompt (`REQ-019-43`).
/// @satisfies REQ-019-43
auto DecodeOps::captureBoundaryIfNeeded(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::pair<bool, std::size_t> pipe,
    std::pair<std::size_t, std::size_t> curAndMax,
    std::pair<std::size_t, bool> boundaryAndSys) -> std::expected<std::size_t, herald::types::APIError>
{
    if ((boundaryAndSys.first <= curAndMax.first) || (boundaryAndSys.first >= ctx.promptIds.size())) {
        return curAndMax.first;
    }
    const std::expected<void, herald::types::APIError> pf = prefillToLimit(runner, ctx, pipe, { curAndMax.first, boundaryAndSys.first }, curAndMax.second);
    if (!pf.has_value()) {
        return std::unexpected(pf.error());
    }
    const std::expected<void, herald::types::APIError> snap = runner.capturePrefixSnapshot(std::span<const std::uint32_t>(ctx.promptIds.data(), boundaryAndSys.first), boundaryAndSys.second);
    if (!snap.has_value()) {
        return std::unexpected(snap.error());
    }
    return boundaryAndSys.first;
}

/// @brief Runs prompt prefill capturing system, history, and optional final prefix snapshots (`REQ-019-07`, `REQ-019-43`).
auto DecodeOps::runPromptPrefill(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    const std::size_t maxChunk              = std::clamp<std::size_t>(runner.m_options.maxPrefillBatch, 1, Qwen4ExpModelRunner::kMaxPrefillBatch);
    const std::pair<bool, std::size_t> pipe = check2GpuPipeline(runner);
    const bool cacheOn                      = (runner.m_options.prefixCacheSlots > 0);
    std::size_t cur                         = ctx.startPos;
    if (cacheOn && (runner.m_options.prefixCacheSlots >= 2U)) {
        const std::expected<std::size_t, herald::types::APIError> next = captureBoundaryIfNeeded(runner, ctx, pipe, { cur, maxChunk }, { ctx.systemPrefixToks, true });
        if (!next.has_value()) {
            return std::unexpected(next.error());
        }
        cur = *next;
    }
    if (cacheOn) {
        const std::expected<std::size_t, herald::types::APIError> next = captureBoundaryIfNeeded(runner, ctx, pipe, { cur, maxChunk }, { ctx.historyPrefixToks, false });
        if (!next.has_value()) {
            return std::unexpected(next.error());
        }
        cur = *next;
    }
    const std::expected<void, herald::types::APIError> tail = prefillToLimit(runner, ctx, pipe, { cur, ctx.promptIds.size() }, maxChunk);
    if (!tail.has_value()) {
        return tail;
    }
    const bool captureEnd = cacheOn && ((ctx.historyPrefixToks == 0U) || (ctx.promptIds.size() > ctx.historyPrefixToks + 16U));
    return captureEnd ? runner.capturePrefixSnapshot(ctx.promptIds, false) : std::expected<void, herald::types::APIError> { };
}

/// @brief Runs one standard prefill chunk `[cur, end)` and flushes DFlash tap (`REQ-019-07`).
auto DecodeOps::runSinglePrefillChunk(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::size_t cur,
    std::size_t end) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::emitEmptySentinelOrKeepAlive(SessionCtx& ctx, bool forwardedAny) -> void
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
auto DecodeOps::emitToken(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::uint32_t tokId) -> std::expected<void, herald::types::APIError>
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
    // REQ-019-21. Only active penalties consume the distinct-token history.
    ctx.trackPenalty(tokId);
    if (ctx.constraint) {
        return emitStrictContent(*ctx.constraint, ctx.fullText, *piece, *ctx.onToken, StrictFinish { ctx.reason, ctx.cancelled, ctx.hitStop });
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
auto DecodeOps::appendEvalUnique(SessionCtx& ctx, std::size_t baseCommitted, std::uint32_t tok) -> void
{
    if (!ctx.hasPenaltiesReq || ctx.uniqueSeenSet.contains(tok)) {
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
auto DecodeOps::resetSeenUploads(Qwen4ExpModelRunner& runner, const SessionCtx& ctx, std::size_t baseCommitted) noexcept -> void
{
    if (!ctx.hasPenaltiesReq) {
        return;
    }
    for (std::size_t i = 0; i < runner.m_devices.size(); ++i) {
        runner.m_devices[i].uploadedSeenCount = std::min(runner.m_devices[i].uploadedSeenCount, baseCommitted);
    }
}

/// @brief Copies verification logit slice `s` into `bufLogits` across PP or TP devices (`REQ-019-07`).
auto DecodeOps::copyVerifyLogitSlice(
    Qwen4ExpModelRunner& runner,
    const SessionCtx& ctx,
    std::size_t s,
    std::size_t baseCommitted) noexcept -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::copyHiddenToBatchH(
    Qwen4ExpModelRunner& runner,
    bool fromLast,
    std::size_t count) noexcept -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::runStandardLoop(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    for (std::uint64_t step = 0; (step < ctx.maxNew) && !ctx.cancelled && !ctx.hitStop; ++step) {
        if (runner.m_shutdownRequested.load(std::memory_order_relaxed)) {
            ctx.cancelled = true;
            ctx.hitStop   = true;
            break;
        }
        const std::expected<std::uint32_t, herald::types::APIError> nextId = runner.sampleNextToken(*ctx.request, ctx.uniqueSeenIds, ctx.generated.size(), ctx.activeGrammar());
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
auto DecodeOps::stepOneWithOptionalTap(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::uint32_t anchor,
    bool flushTap,
    DeterministicSpecState* spec) -> std::expected<std::uint32_t, herald::types::APIError>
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
/// @endcond

} // namespace herald::runner
