// REQ-019-07, REQ-005-04, REQ-013-05, REQ-016-05, REQ-018-05.
#include "DecodeOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Resolves prefix cache, runs prefill, and initializes decode session state (`REQ-019-07`).
auto DecodeOps::prepareDecodeSession(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    ctx.constraint = ctx.request->responseFormat.grammar;
    if (ctx.request->responseFormat.strict && !ctx.constraint) {
        return std::unexpected(detail::runnerError("Missing strict response grammar", "invalid_schema"));
    }
    const std::chrono::steady_clock::time_point prefillStart           = std::chrono::steady_clock::now();
    const std::expected<std::size_t, herald::types::APIError> startPos = resolvePrefix(runner, ctx.promptIds);
    if (!startPos) {
        return std::unexpected(startPos.error());
    }
    ctx.startPos = *startPos;
    // REQ-019-43: system and history checkpoints are resolved from m_cachedPromptBoundaries without re-encoding.
    const std::expected<void, herald::types::APIError> pf = runPromptPrefill(runner, ctx);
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
    // REQ-019-21. Use the same float thresholds as the sampler once a token has been seen.
    ctx.hasPenaltiesReq    = extractSampling(request, true).hasPenalties;
    runner.m_lastSpecStats = { };
    runner.m_lastMtpStats  = { };
    return { };
}

/// @brief Runs the chosen decode loop mode for `ctx` (`REQ-019-07`).
auto DecodeOps::runDecodeDispatch(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx) -> std::expected<void, herald::types::APIError>
{
    // REQ-015-02. Speculative verification has no per-draft grammar state.
    if (ctx.constraint) {
        return runStandardLoop(runner, ctx);
    }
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
/// @endcond

/// @brief Format the effective Qwen4Exp placement after model loading.
/// @details REQ-019-08 uses the same eligibility check as the Qwen4-35B-A3B prefill loop.
/// @return Startup summary with unknown memory marked explicitly.
/// @throws std::bad_alloc if formatting exhausts host memory.
std::string Qwen4ExpModelRunner::placementSummary() const
{
    // REQ-019-08: short uncached spans can still execute serially.
    const bool pipeline     = DecodeOps::check2GpuPipeline(*this).first;
    const std::size_t limit = std::clamp<std::size_t>(m_options.maxPrefillBatch, 1U, kMaxPrefillBatch);
    std::string result      = "device_moe_layers=" + std::to_string(m_gpuMoeLayerCount) + "/" + std::to_string(m_config.numLayers);
    // Pinned experts remain addressable by OpenCL but fetch weights over PCIe.
    const std::ptrdiff_t pinned = std::count_if(m_layers.begin(), m_layers.end(), [](const LayerWeights& layer) noexcept {
        return layer.coldExpertCount > 0U;
    });
    result += " peer_vocab_rows=" + std::to_string(m_devices.front().tailLogits.size());
    result += " pinned_moe_layers=" + std::to_string(pinned);
    result += " ubatch_limit=" + std::to_string(limit) + " max_context=" + std::to_string(m_options.maxContextTokens);
    result += pipeline ? " prefill_pipeline=eligible" : " prefill_pipeline=ineligible";
    if (!pipeline) {
        if (!DecodeOps::is2GpuPipelineTopology(*this)) {
            result += " reason=topology";
        } else if (!DecodeOps::dflashTargetsOnGpu1(*this)) {
            result += " reason=dflash_targets";
        } else {
            result += " reason=layer_placement";
        }
    }
    for (std::size_t d = 0; d < m_devices.size(); ++d) {
        const std::size_t freeBytes = m_devices[d].backend->deviceTopology().freeMemBytes;
        result += " device[" + std::to_string(d) + "]=" + std::to_string(m_perDeviceLayerCounts[d]);
        result += m_tensorParallel ? " shards" : " layers";
        result += " free_vram_mib=" + (freeBytes > 0U ? std::to_string(freeBytes / (1024U * 1024U)) : "unknown");
    }
    return result;
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::prepareSamplingLogits(
    const herald::types::ChatCompletionRequest& request,
    std::span<const std::uint32_t> seenIds) noexcept
{
    const SamplingSettings cfg = extractSampling(request, !seenIds.empty());
    // REQ-019-18. Restore all rows for penalties, grammar filtering and full vocabulary sampling.
    DeviceSlot& peer = m_devices.front();
    if (!peer.tailLogits.empty()) {
        DeviceSlot& out = m_devices[m_outputDeviceIdx];
        const std::span<float> tail(peer.tailLogits);
        const std::expected<void, herald::types::APIError> read = detail::wrapCompute(peer.backend->download(peer.bufLogits, std::as_writable_bytes(tail)));
        if (!read) {
            return read;
        }
        const std::expected<void, herald::types::APIError> copy = detail::wrapCompute(out.backend->upload(out.bufLogits, std::as_bytes(tail), m_lmHead.rows * sizeof(float)));
        if (!copy) {
            return copy;
        }
    }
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
    const std::expected<void, herald::types::APIError> pen = prepareSamplingLogits(request, uniqueSeenIds);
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

/// @brief Sample from the retained legal vocabulary.
/// @details REQ-015-02 preserves seeded sampling after grammar filtering.
/// @param[in] cand Ranked legal candidates.
/// @param[in] cfg Sampling settings.
/// @param[in] request Request with optional seed.
/// @param[in] stepIndex Generated token count.
/// @param[in,out] rng Default random source.
/// @return Selected token identifier.
/// @throws std::bad_alloc on probability allocation.
/// @satisfies REQ-015-02
static std::uint32_t drawCandidate(const LogitPairVec& cand, const SamplingSettings& cfg, const herald::types::ChatCompletionRequest& request, std::size_t stepIndex, std::mt19937_64& rng)
{
    const std::vector<double> probs = computeTruncatedProbs(cand, cfg.minP, cfg.topP);
    const double renorm             = std::accumulate(probs.begin(), probs.end(), 0.0);
    std::uniform_real_distribution<double> dist(0.0, renorm);
    const double target = [&] {
        if (!request.seed) {
            return dist(rng);
        }
        // REQ-019-07. Seed only the per-step stream and leave the shared generator untouched.
        std::mt19937_64 localRng(static_cast<std::uint64_t>(*request.seed) + stepIndex);
        return dist(localRng);
    }();
    double run = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        run += probs[i];
        if (run >= target) {
            return cand[i].second;
        }
    }
    return cand[probs.size() - 1].second;
}

/// @brief Check whether independent partition reductions preserve sampling semantics.
/// @details REQ-019-18 retains the complete gather for grammar filtering and active penalties.
/// @param[in] cfg Effective sampling settings.
/// @param[in] constraint Optional grammar.
/// @return True when local maxima or bounded candidates suffice.
/// @throws None (noexcept).
/// @satisfies REQ-019-20
static bool canReducePartitions(const SamplingSettings& cfg, const json::JsonConstraint* constraint) noexcept
{
    return (constraint == nullptr) && !cfg.hasPenalties && ((cfg.temperature <= 0.0F) || ((cfg.topK >= 1U) && (cfg.topK <= 256U)));
}

std::expected<std::uint32_t, herald::types::APIError> Qwen4ExpModelRunner::sampleNextToken(
    const herald::types::ChatCompletionRequest& request,
    std::span<const std::uint32_t> uniqueSeenIds,
    std::size_t stepIndex, const json::JsonConstraint* constraint)
{
    const SamplingSettings cfg = extractSampling(request, !uniqueSeenIds.empty());
    if (!m_devices.front().tailLogits.empty() && canReducePartitions(cfg, constraint)) {
        DeviceSlot& out  = m_devices[m_outputDeviceIdx];
        DeviceSlot& peer = m_devices.front();
        if (cfg.temperature <= 0.0F) {
            return DecodeOps::selectPartitionWinner(out, peer, m_lmHead.rows);
        }
        // REQ-019-20. A row below local rank k cannot enter the global first k.
        const std::expected<LogitPairVec, herald::types::APIError> candidates = DecodeOps::gatherPartitionTopK(out, peer, m_lmHead.rows, cfg.topK, cfg.temperature);
        if (!candidates) {
            return std::unexpected(candidates.error());
        }
        return drawCandidate(*candidates, cfg, request, stepIndex, m_rng);
    }
    const std::expected<void, herald::types::APIError> pen = prepareSamplingLogits(request, uniqueSeenIds);
    if (!pen) {
        return std::unexpected(pen.error());
    }
    const bool greedy = cfg.temperature <= 0.0F;
    if (greedy && (constraint == nullptr)) {
        return DecodeOps::selectGreedyToken(*this);
    }
    const std::expected<LogitPairVec, herald::types::APIError> cand = DecodeOps::gatherCandidates(*this, cfg, cfg.temperature, constraint);
    if (!cand) {
        return std::unexpected(cand.error());
    }
    if (greedy) {
        return cand->front().second;
    }
    return drawCandidate(*cand, cfg, request, stepIndex, m_rng);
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
    const bool enableThinking                          = request.enableThinking.value_or(m_options.enableThinking);
    const bool toolsActive                             = !request.tools.empty() && (request.toolChoiceMode != herald::types::ToolChoiceMode::None);
    const herald::types::FormattedChatPrompt formatted = m_config.usesQwen38ChatTemplate
        ? herald::types::formatQwen38ChatPrompt(request, enableThinking)
        : herald::types::formatQwen4ChatPrompt(request, enableThinking);
    DecodeOps::SessionCtx ctx;
    ctx.request           = &request;
    ctx.onToken           = &onToken;
    ctx.promptIds         = DecodeOps::encodePromptIncremental(*this, formatted.fullPrompt);
    ctx.systemPrefixToks  = DecodeOps::lookupBoundaryTokens(*this, formatted.systemPrefixChars);
    ctx.historyPrefixToks = DecodeOps::lookupBoundaryTokens(*this, formatted.historyPrefixChars);
    ctx.thinkParser       = herald::types::StreamingThinkingParser(formatted.startsInThinking, toolsActive);
    if (ctx.promptIds.empty() || (ctx.promptIds.size() >= m_options.maxContextTokens)) {
        return std::unexpected(ctx.promptIds.empty() ? detail::runnerError("Encoded prompt is empty", "empty_prompt") : herald::types::makeApiError(http::StatusCode::BadRequest, "Prompt exceeds max context length", "invalid_request_error", "context_length_exceeded"));
    }
    const std::uint64_t remCtx                               = static_cast<std::uint64_t>(m_options.maxContextTokens - ctx.promptIds.size());
    const std::uint64_t defaultCap                           = (m_options.defaultMaxTokens > 0U) ? std::min<std::uint64_t>(m_options.defaultMaxTokens, remCtx) : remCtx;
    ctx.maxNew                                               = request.maxTokens ? std::min<std::uint64_t>(*request.maxTokens, remCtx) : defaultCap;
    const std::expected<void, herald::types::APIError> prep2 = DecodeOps::prepareDecodeSession(*this, ctx);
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
