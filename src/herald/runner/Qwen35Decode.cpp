// REQ-005-03, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-04.
#include "Qwen35DecodeUtils.hpp"

namespace herald::runner {

std::expected<std::uint32_t, herald::types::APIError> Qwen35ModelRunner::verifyDraftlessProposal(
    GenerateCtx& ctx,
    std::uint32_t t0,
    const std::vector<std::uint32_t>& proposal,
    speculative::NgramProposer& proposer)
{
    const std::size_t kVer                                 = proposal.size();
    std::array<std::uint32_t, maxMtpDrafts + 1> verifyIds  = buildVerifyTokenArray<maxMtpDrafts + 1>(t0, proposal);
    ctx.decodeStart                                        = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
    const std::expected<void, herald::types::APIError> vOk = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), kVer + 1), ctx.pos);
    if (!vOk) {
        return std::unexpected(vOk.error());
    }
    std::size_t accepted   = 0;
    std::uint32_t nextCorr = 0;
    for (std::size_t s = 0; s <= kVer; ++s) {
        if (!m_backend->copyFloatSlice(m_bufLogits, m_bufVerifyLogits, s * m_config.vocabSize, m_config.vocabSize)) {
            return std::unexpected(runnerError("Verify logit slice failed"));
        }
        const std::expected<std::uint32_t, herald::types::APIError> tId = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, std::span<const std::uint32_t>(verifyIds.data(), s + 1), ctx.rng);
        if (!tId) {
            return std::unexpected(tId.error());
        }
        if (isVerifiedDraftMatch(s, kVer, *tId, proposal)) {
            ++accepted;
            continue;
        }
        nextCorr = *tId;
        break;
    }
    const std::pair<speculative::ProposerStats, std::size_t> updated = recordProposerStats(m_lastSpecStats, proposer, kVer, accepted);
    m_lastSpecStats                                                  = updated.first;
    m_specDraftsProposedTotal.fetch_add(kVer, std::memory_order_relaxed);
    m_specDraftsAcceptedTotal.fetch_add(accepted, std::memory_order_relaxed);
    m_specDraftsExaminedTotal.fetch_add(updated.second, std::memory_order_relaxed);
    if ((accepted < kVer) && !restoreRecurrentSnapshot(accepted)) {
        return std::unexpected(runnerError("Failed to restore speculative snapshot"));
    }
    ctx.pos += (accepted + 1);
    observeAcceptedDrafts(proposer, proposal, accepted);
    for (std::size_t s = 0; (s <= accepted) && hasEmitBudget(ctx.stopLoop, ctx.completionTokens, ctx.maxGen); ++s) {
        const std::expected<void, herald::types::APIError> ok = emitDecodedToken(ctx, verifyIds[s]);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return nextCorr;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runDraftlessDecodeLoop(GenerateCtx& ctx)
{
    const speculative::NgramConfig specCfg = m_options.specConfig.validated();
    speculative::NgramProposer proposer    = speculative::NgramProposer::seeded(specCfg, ctx.promptIds);
    std::optional<std::uint32_t> pendingTok;
    while (canRunLoopStep(ctx.stopLoop, ctx.completionTokens, ctx.maxGen, ctx.pos, m_options.maxContextTokens)) {
        if (checkLoopShutdown(m_shutdownRequested, ctx.cancelled, ctx.stopLoop)) {
            break;
        }
        std::uint32_t t0 = 0;
        if (pendingTok) {
            t0 = *pendingTok;
            pendingTok.reset();
        } else {
            const std::expected<std::uint32_t, herald::types::APIError> s = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, { }, ctx.rng);
            if (!s) {
                return std::unexpected(s.error());
            }
            t0 = *s;
        }
        if (m_tokenizer->isStopToken(t0)) {
            ctx.reason = herald::types::FinishReason::Stop;
            break;
        }
        proposer.observe(std::span(&t0, 1));
        const std::size_t kReq                    = computeSpecDraftRequest(m_options.maxContextTokens, ctx.pos, ctx.maxGen, ctx.completionTokens, specCfg.specK);
        const std::vector<std::uint32_t> proposal = proposeIfPositive(proposer, kReq);
        if (!proposal.empty()) {
            const std::expected<std::uint32_t, herald::types::APIError> corr = verifyDraftlessProposal(ctx, t0, proposal, proposer);
            if (!corr) {
                return std::unexpected(corr.error());
            }
            pendingTok = *corr;
            continue;
        }
        const std::expected<void, herald::types::APIError> ok2 = emitDecodedToken(ctx, t0);
        if (!ok2) {
            return std::unexpected(ok2.error());
        }
        if (!canRunLoopStep(ctx.stopLoop, ctx.completionTokens, ctx.maxGen, ctx.pos, m_options.maxContextTokens)) {
            continue;
        }
        ctx.decodeStart                                       = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        const std::expected<void, herald::types::APIError> ok = forwardToken(t0, ctx.pos++, true);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runStandardDecodeLoop(GenerateCtx& ctx)
{
    for (std::uint64_t step = 0; (step < ctx.maxGen) && (ctx.pos < m_options.maxContextTokens); ++step) {
        if (m_shutdownRequested.load(std::memory_order_relaxed)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
            break;
        }
        const json::JsonConstraint* activeConstraint                        = (ctx.jsonConstraint.has_value() && ctx.constraintActive) ? &(*ctx.jsonConstraint) : nullptr;
        const std::expected<std::uint32_t, herald::types::APIError> sampled = sampleNextTokenOnDevice(ctx.sampling, ctx.seenTokens, { }, ctx.rng, activeConstraint);
        if (!sampled) {
            return std::unexpected(sampled.error());
        }
        const std::expected<void, herald::types::APIError> ok2 = emitDecodedToken(ctx, *sampled);
        if (!ok2) {
            return std::unexpected(ok2.error());
        }
        if (ctx.stopLoop) {
            break;
        }
        if ((step + 1 < ctx.maxGen) && (ctx.pos < m_options.maxContextTokens)) {
            ctx.decodeStart                                       = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
            const std::expected<void, herald::types::APIError> ok = forwardToken(*sampled, ctx.pos++, true);
            if (!ok) {
                return std::unexpected(ok.error());
            }
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::draftMtpTokens(
    GenerateCtx& ctx,
    const std::vector<std::uint32_t>& pendingTokens,
    std::size_t draftCount,
    DraftTokenArray& drafts,
    DraftDistArray& draftDists)
{
    const std::expected<void, herald::types::APIError> ok2 = forwardMtpBatch(pendingTokens, m_bufMtpBH, ctx.mtpPos, ctx.mtpPos + 1, true);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    ctx.mtpPos += pendingTokens.size();
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    for (std::size_t k = 0; k < draftCount; ++k) {
        if (k > 0) {
            if (!m_backend->copyBuffer(m_bufMtpHidden, m_bufNorm, hiddenBytes)
                || !forwardMtpToken(drafts[k - 1], m_bufMtpHidden, ctx.mtpPos + k - 1, ctx.mtpPos + k, true)) {
                return std::unexpected(runnerError("MTP chained draft failed"));
            }
        }
        const std::span<const std::uint32_t> extraSeen(drafts.data(), k);
        if (ctx.isGreedy) {
            const std::expected<std::uint32_t, herald::types::APIError> dk = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, extraSeen, ctx.rng);
            if (!dk) {
                return std::unexpected(dk.error());
            }
            drafts[k] = *dk;
        } else {
            const std::expected<void, herald::types::APIError> ok = buildSamplingDistribution(ctx.sampling, ctx.seenTokens, extraSeen, draftDists[k]);
            if (!ok) {
                return std::unexpected(ok.error());
            }
            drafts[k] = sampleFromDist(draftDists[k], ctx.rng);
        }
    }
    return { };
}

std::expected<Qwen35ModelRunner::VerifyResult, herald::types::APIError> Qwen35ModelRunner::verifyMtpDrafts(
    GenerateCtx& ctx,
    std::size_t draftCount,
    const DraftTokenArray& drafts,
    const DraftDistArray& draftDists)
{
    TokenProbList targetDist;
    std::size_t accepted     = 0;
    std::uint32_t bonusToken = 0;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (std::size_t s = 0; s <= draftCount; ++s) {
        if (!this->m_backend->copyFloatSlice(m_bufLogits, m_bufVerifyLogits, s * m_config.vocabSize, m_config.vocabSize)) {
            return std::unexpected(runnerError("MTP verify logit slice failed"));
        }
        const std::span<const std::uint32_t> extraSeen(drafts.data(), s);
        if (ctx.isGreedy) {
            const std::expected<std::uint32_t, herald::types::APIError> tId = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, extraSeen, ctx.rng);
            if (!tId) {
                return std::unexpected(tId.error());
            }
            if ((s < draftCount) && (*tId == drafts[s])) {
                ++accepted;
                continue;
            }
            bonusToken = *tId;
            break;
        }
        const std::expected<void, herald::types::APIError> ok = buildSamplingDistribution(ctx.sampling, ctx.seenTokens, extraSeen, targetDist);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        if (s == draftCount) {
            bonusToken = sampleFromDist(targetDist, ctx.rng);
            break;
        }
        const double qD = lookupProb(draftDists[s], drafts[s]);
        if ((qD > 0.0) && (u(ctx.rng) * qD < lookupProb(targetDist, drafts[s]))) {
            ++accepted;
            continue;
        }
        bonusToken = resampleResidual(targetDist, draftDists[s], ctx.rng);
        break;
    }
    return VerifyResult { accepted, bonusToken };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runMtpVerifyCycle(
    GenerateCtx& ctx,
    std::size_t draftCount,
    std::vector<std::uint32_t>& pendingTokens)
{
    DraftTokenArray drafts { };
    DraftDistArray draftDists;
    const std::expected<void, herald::types::APIError> ok3 = draftMtpTokens(ctx, pendingTokens, draftCount, drafts, draftDists);
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    m_lastMtpStats.draftsProposed += draftCount;
    m_mtpDraftsProposedTotal.fetch_add(draftCount, std::memory_order_relaxed);
    std::array<std::uint32_t, maxMtpDrafts + 1> verifyIds { };
    verifyIds[0] = pendingTokens.back();
    std::copy_n(drafts.data(), draftCount, verifyIds.data() + 1);
    const std::expected<void, herald::types::APIError> ok2 = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), draftCount + 1), ctx.pos);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::expected<VerifyResult, herald::types::APIError> vr = verifyMtpDrafts(ctx, draftCount, drafts, draftDists);
    if (!vr) {
        return std::unexpected(vr.error());
    }
    const std::size_t accepted = vr->first;
    this->m_lastMtpStats.draftsAccepted += accepted;
    this->m_mtpDraftsAcceptedTotal.fetch_add(accepted, std::memory_order_relaxed);
    pendingTokens.clear();
    for (std::size_t s = 0; (s < accepted) && hasEmitBudget(ctx.stopLoop, ctx.completionTokens, ctx.maxGen); ++s) {
        pendingTokens.push_back(drafts[s]);
        const std::expected<void, herald::types::APIError> ok = emitDecodedToken(ctx, drafts[s]);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    if (hasEmitBudget(ctx.stopLoop, ctx.completionTokens, ctx.maxGen)) {
        pendingTokens.push_back(vr->second);
        const std::expected<void, herald::types::APIError> ok = emitDecodedToken(ctx, vr->second);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    if ((accepted < draftCount) && !restoreRecurrentSnapshot(accepted)) {
        return std::unexpected(runnerError("MTP snapshot rollback failed"));
    }
    ctx.pos += (accepted + 1);
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    return syncMtpHiddenIfPending(*m_backend, !pendingTokens.empty(), m_bufMtpBH, m_bufBNorm, (accepted + 1) * hiddenBytes) ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("MTP hidden batch sync failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runMtpDecodeLoop(GenerateCtx& ctx)
{
    const std::expected<std::uint32_t, herald::types::APIError> firstTok = sampleNextTokenOnDevice(ctx.sampling, ctx.seenTokens, { }, ctx.rng);
    if (!firstTok) {
        return std::unexpected(firstTok.error());
    }
    const std::expected<void, herald::types::APIError> ok2 = emitDecodedToken(ctx, *firstTok);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    std::vector<std::uint32_t> pendingTokens { *firstTok };
    if (!m_backend->copyBuffer(m_bufMtpBH, m_bufMtpLastHidden, hiddenBytes)) {
        return std::unexpected(runnerError("MTP hidden copy failed"));
    }
    while (!ctx.stopLoop && (ctx.completionTokens < ctx.maxGen) && (ctx.pos < m_options.maxContextTokens)) {
        if (checkLoopShutdown(m_shutdownRequested, ctx.cancelled, ctx.stopLoop)) {
            break;
        }
        ctx.decodeStart              = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        const std::size_t draftCount = computeMtpDraftCount(m_options.maxContextTokens, ctx.pos, ctx.maxGen - ctx.completionTokens, m_mtpDraftCount);
        if (draftCount == 0) {
            if (!forwardToken(pendingTokens.back(), ctx.pos++, true)) {
                return std::unexpected(runnerError("MTP tail token failed"));
            }
            const std::expected<std::uint32_t, herald::types::APIError> sampled = sampleNextTokenOnDevice(ctx.sampling, ctx.seenTokens, { }, ctx.rng);
            return sampled ? emitDecodedToken(ctx, *sampled) : std::unexpected(sampled.error());
        }
        const std::expected<void, herald::types::APIError> ok = runMtpVerifyCycle(ctx, draftCount, pendingTokens);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return { };
}

void Qwen35ModelRunner::flushDecodeParsers(GenerateCtx& ctx) const
{
    if (!ctx.cancelled && (*ctx.onToken != nullptr)) {
        dispatchThinkingEvents(ctx, ctx.thinkingParser.flush());
    }
    if (ctx.toolParser.has_value() && !ctx.cancelled) {
        if (*ctx.onToken) {
            for (const herald::types::TokenEvent& ev : ctx.toolParser->flush()) {
                if (!(*ctx.onToken)(ev)) {
                    ctx.cancelled = true;
                    break;
                }
            }
        }
        if ((ctx.toolParser->emittedToolCalls() > 0) && (ctx.reason == herald::types::FinishReason::Stop)) {
            ctx.reason = herald::types::FinishReason::ToolCalls;
        }
    }
    if (!ctx.cancelled && (*ctx.onToken != nullptr)) {
        (void)(*ctx.onToken)(herald::types::TokenEvent { .text = "", .isFinal = true, .finishReason = ctx.reason });
    }
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::configureDecodeContext(GenerateCtx& ctx, bool effectiveThinking)
{
    const herald::types::ChatCompletionRequest& request = *ctx.request;
    const std::uint64_t remCtx                          = (m_options.maxContextTokens > ctx.promptIds.size()) ? static_cast<std::uint64_t>(m_options.maxContextTokens - ctx.promptIds.size()) : 1ULL;
    const std::uint64_t defaultCap                      = (m_options.defaultMaxTokens > 0U) ? std::min<std::uint64_t>(m_options.defaultMaxTokens, remCtx) : remCtx;
    ctx.maxGen                                          = request.maxTokens ? std::min<std::uint64_t>(*request.maxTokens, remCtx) : defaultCap;
    ctx.sampling                                        = SamplingParams { .temperature = request.temperature.value_or(0.0), .topP = request.topP.value_or(1.0), .minP = request.minP.value_or(0.0), .topK = request.topK, .presencePenalty = request.presencePenalty.value_or(0.0), .repetitionPenalty = request.repetitionPenalty.value_or(1.0) };
    ctx.greedySampling                                  = SamplingParams { .temperature = 0.0, .topP = 1.0, .minP = 0.0, .topK = ctx.sampling.topK, .presencePenalty = ctx.sampling.presencePenalty, .repetitionPenalty = ctx.sampling.repetitionPenalty };
    ctx.isGreedy                                        = (ctx.sampling.temperature <= 1e-6);
    ctx.rng.seed(request.seed ? static_cast<std::uint64_t>(*request.seed) : m_options.seed.value_or(0x486572616C64ULL));
    const bool toolsActive = !request.tools.empty() && (request.toolChoiceMode != herald::types::ToolChoiceMode::None);
    if (toolsActive) {
        ctx.toolParser.emplace(request.tools, std::to_string(request.seed ? static_cast<std::uint64_t>(*request.seed) : (m_nextToolCallBatchId.fetch_add(1, std::memory_order_relaxed) + 1)));
    }
    return initGenerateConstraint(ctx, toolsActive, effectiveThinking);
}

std::expected<ModelRunner::GenerationOutput, herald::types::APIError> Qwen35ModelRunner::generate(
    const herald::types::ChatCompletionRequest& request)
{
    GenerationOutput output;
    const std::expected<herald::types::TokenUsage, herald::types::APIError> usage = generateStreaming(request, [&](const herald::types::TokenEvent& ev) {
        output.events.push_back(ev);
        return true;
    });
    if (!usage) {
        return std::unexpected(usage.error());
    }
    output.usage = *usage;
    return output;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runActiveDecodeMode(GenerateCtx& ctx)
{
    const bool draftlessAllowed = m_options.specConfig.enabled() && speculative::supportsDraftless(static_cast<float>(ctx.sampling.temperature), ctx.jsonConstraint.has_value());
    const DecodeMode mode       = selectDecodeMode(m_mtp.loaded, ctx.jsonConstraint.has_value(), ctx.maxGen, draftlessAllowed);
    switch (mode) {
    case DecodeMode::Draftless:
        return this->runDraftlessDecodeLoop(ctx);
    case DecodeMode::Mtp:
        return runMtpDecodeLoop(ctx);
    case DecodeMode::Standard:
        return runStandardDecodeLoop(ctx);
    default:
        return runStandardDecodeLoop(ctx);
    }
}

std::expected<herald::types::TokenUsage, herald::types::APIError> Qwen35ModelRunner::generateStreaming(
    const herald::types::ChatCompletionRequest& request,
    const TokenCallback& onToken)
{
    std::lock_guard<std::mutex> lock(m_execMutex);
    const bool effectiveThinking                       = !request.responseFormat.strict && request.enableThinking.value_or(m_options.enableThinking);
    const bool toolsActive                             = !request.tools.empty() && (request.toolChoiceMode != herald::types::ToolChoiceMode::None);
    const herald::types::FormattedChatPrompt formatted = herald::types::formatQwen35ChatPrompt(request, effectiveThinking);
    GenerateCtx ctx;
    ctx.request        = &request;
    ctx.onToken        = &onToken;
    ctx.promptIds      = m_tokenizer->encode(formatted.fullPrompt);
    ctx.thinkingParser = herald::types::StreamingThinkingParser(formatted.startsInThinking, toolsActive);
    if (isPromptLengthInvalid(ctx.promptIds.size(), m_options.maxContextTokens)) {
        return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Prompt token count exceeds configured context window", "invalid_request_error", "context_length_exceeded"));
    }
    const std::chrono::steady_clock::time_point prefillStart         = std::chrono::steady_clock::now();
    m_lastMtpStats                                                   = MtpStats { };
    m_lastSpecStats                                                  = { };
    const std::expected<std::size_t, herald::types::APIError> offset = restoreOrResetPrefix(ctx);
    if (!offset) {
        return std::unexpected(offset.error());
    }
    if (!runPrefillLoop(ctx, *offset, buildPrefixCheckpoints(formatted, ctx.promptIds))) {
        return std::unexpected(runnerError("Prefill execution failed"));
    }
    ctx.prefillUs                                          = elapsedUsSince(prefillStart);
    const std::expected<void, herald::types::APIError> ok2 = configureDecodeContext(ctx, effectiveThinking);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::expected<void, herald::types::APIError> dec = runActiveDecodeMode(ctx);
    if (!dec) {
        return std::unexpected(dec.error());
    }
    const std::uint64_t decodeUs = ctx.decodeStart ? elapsedUsSince(*ctx.decodeStart) : 0ULL;
    flushDecodeParsers(ctx);
    const std::expected<herald::types::TokenUsage, http::StatusCode> usage = herald::types::makeTokenUsage(static_cast<std::uint64_t>(ctx.promptIds.size()), ctx.completionTokens, ctx.cachedPromptTokens, ctx.prefillUs, decodeUs);
    return usage ? std::expected<herald::types::TokenUsage, herald::types::APIError>(*usage) : std::unexpected(runnerError("Token usage accounting overflow", "usage_overflow"));
}

} // namespace herald::runner
