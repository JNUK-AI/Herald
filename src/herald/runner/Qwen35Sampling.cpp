// REQ-005-03, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-04.
#include "Qwen35DecodeUtils.hpp"

#include "StrictOutput.hpp"

namespace herald::runner {

void Qwen35ModelRunner::ensureVocabPiecesCached()
{
    if (!m_vocabPieces.empty() || !m_tokenizer) {
        return;
    }
    const std::size_t vocab = m_config.vocabSize;
    m_vocabPieces.resize(vocab);
    m_vocabFlags.assign(vocab, 0);
    m_thinkCloseTokenId = m_tokenizer->findTokenId("</think>");
    for (std::uint32_t id = 0; id < vocab; ++id) {
        if (m_tokenizer->isStopToken(id)) {
            m_vocabFlags[id] |= 1U;
            continue;
        }
        const std::expected<std::string, tokenizer::ErrorCode> skipped = m_tokenizer->decodeToken(id, true);
        if (!skipped || skipped->empty()) {
            m_vocabFlags[id] |= 2U;
            continue;
        }
        m_vocabPieces[id] = *skipped;
    }
}

bool Qwen35ModelRunner::isTokenAllowedByConstraint(std::uint32_t id, const json::JsonConstraint* constraint) const noexcept
{
    if (!(constraint != nullptr)) {
        return true;
    }
    const std::uint8_t flags = m_vocabFlags[id];
    if ((flags & 1U) != 0) {
        return constraint->isComplete();
    }
    if ((flags & 2U) != 0) {
        return false;
    }
    return !m_vocabPieces[id].empty() && constraint->canFeed(m_vocabPieces[id]);
}

std::expected<bool, herald::types::APIError> Qwen35ModelRunner::applyPenaltiesOnDevice(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen)
{
    const std::vector<std::uint32_t> uniqueIds = collectUniqueSeenIds(seenTokens, extraSeen);
    if (uniqueIds.empty()) {
        return false;
    }
    if (uniqueIds.size() > m_seenTokensCap) {
        const std::size_t newCap                                          = std::max<std::size_t>(1024, std::max(uniqueIds.size(), m_seenTokensCap * 2));
        const std::expected<compute::BufferId, compute::ErrorCode> newBuf = m_backend->allocate(newCap * sizeof(std::uint32_t));
        if (!newBuf) {
            return std::unexpected(runnerError("Failed to allocate seen-token buffer", "alloc_failed"));
        }
        releaseComputeBuffer(*m_backend, m_bufSeenTokens);
        m_bufSeenTokens.value = newBuf->value;
        m_seenTokensCap       = newCap;
    }
    if (!m_backend->upload(m_bufSeenTokens, std::as_bytes(std::span(uniqueIds)))
        || !m_backend->applyTokenPenalties({ m_bufLogits, m_config.vocabSize, m_bufSeenTokens, uniqueIds.size(), static_cast<float>(params.repetitionPenalty), static_cast<float>(params.presencePenalty) })) {
        return std::unexpected(runnerError("Failed to apply token penalties on-device"));
    }
    return true;
}

std::expected<bool, herald::types::APIError> Qwen35ModelRunner::selectUnconstrainedFast(
    std::size_t targetCap,
    bool isGreedy,
    std::vector<SampleCandidate>& outCandidates)
{
    const std::size_t vocab = m_config.vocabSize;
    if (isGreedy) {
        std::uint32_t bestId = 0;
        if (!this->m_backend->argmax(m_bufArgmaxVal, m_bufArgmaxIdx, m_bufLogits, vocab)
            || !m_backend->download(m_bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1)))) {
            return std::unexpected(runnerError("Failed to execute on-device argmax"));
        }
        outCandidates.push_back(SampleCandidate { .logit = 0.0F, .id = bestId });
        return true;
    }
    if (targetCap > 256U) {
        return false;
    }
    std::array<float, 256> topVals { };
    std::array<std::uint32_t, 256> topIds { };
    if (!m_backend->topKSelect(m_bufTopVals, m_bufTopIds, m_bufLogits, vocab, targetCap)
        || !m_backend->download(m_bufTopVals, std::as_writable_bytes(std::span(topVals.data(), targetCap)))
        || !m_backend->download(m_bufTopIds, std::as_writable_bytes(std::span(topIds.data(), targetCap)))) {
        return std::unexpected(runnerError("Failed to execute on-device top-K select"));
    }
    outCandidates.reserve(targetCap);
    for (std::size_t i = 0; i < targetCap; ++i) {
        outCandidates.push_back(SampleCandidate { .logit = topVals[i], .id = topIds[i] });
    }
    return true;
}

std::expected<bool, herald::types::APIError> Qwen35ModelRunner::selectFilteredTier1(
    const CandidateSelectCtx& ctx,
    std::vector<SampleCandidate>& outCandidates)
{
    constexpr std::size_t maxFiltered = 512;
    const float margin                = computeTier1FilterMargin(ctx.params->temperature, ctx.params->presencePenalty, ctx.isGreedy, ctx.hasPenalty, ctx.constraint != nullptr);
    std::uint32_t count               = 0;
    if (!this->m_backend->filterLogitsAbove({ m_bufTopVals, m_bufTopIds, m_bufTopCount, m_bufLogits, m_bufArgmaxVal, m_config.vocabSize, margin, maxFiltered })
        || !m_backend->download(m_bufTopCount, std::as_writable_bytes(std::span(&count, 1)))) {
        return std::unexpected(runnerError("Failed to filter logits on-device"));
    }
    std::array<float, maxFiltered> vals { };
    std::array<std::uint32_t, maxFiltered> ids { };
    if ((count == 0) || (count > maxFiltered)) {
        return false;
    }
    if (!downloadFilteredPair(*m_backend, { m_bufTopVals, m_bufTopIds }, std::span(vals.data(), count), std::span(ids.data(), count))) {
        return std::unexpected(runnerError("Failed to download filtered logit candidates"));
    }
    const float penVal = static_cast<float>(ctx.params->presencePenalty);
    for (std::size_t i = 0; i < count; ++i) {
        const float pen = (ctx.hasPenalty && isSeenToken(ids[i], *ctx.seenTokens, ctx.extraSeen)) ? penVal : 0.0F;
        outCandidates.push_back(SampleCandidate { .logit = vals[i] - pen, .id = ids[i] });
    }
    sortCandidatesDesc(outCandidates, 0);
    if (!(ctx.constraint != nullptr)) {
        outCandidates.resize(std::min(outCandidates.size(), ctx.targetCap));
        return true;
    }
    return filterVectorInPlace(outCandidates, ctx.targetCap, [&](const SampleCandidate& c) { return isTokenAllowedByConstraint(c.id, ctx.constraint); });
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::selectFullVocabHost(
    const CandidateSelectCtx& ctx,
    std::vector<SampleCandidate>& outCandidates)
{
    const std::size_t vocab = m_config.vocabSize;
    std::vector<float> logits(vocab, 0.0F);
    if (!this->m_backend->download(m_bufLogits, std::as_writable_bytes(std::span(logits)))) {
        return std::unexpected(runnerError("Failed to download fallback logits"));
    }
    const bool applyHostPen      = needsHostPenalty(ctx.penaltiesApplied, ctx.hasRepPenalty, ctx.hasPenalty);
    const HostConstraintState cs = buildHostConstraintState(ctx.constraint);
    for (std::size_t i = 0; i < vocab; ++i) {
        const std::uint32_t id = static_cast<std::uint32_t>(i);
        if ((ctx.constraint != nullptr) && !hostTokenAllowed(m_vocabFlags[id], m_vocabPieces[id], cs.mask, cs.canStop, *ctx.constraint)) {
            continue;
        }
        const float val = (applyHostPen && isSeenToken(id, *ctx.seenTokens, ctx.extraSeen))
            ? applyHostLogitPenalty(logits[i], ctx.params->repetitionPenalty, ctx.params->presencePenalty, ctx.hasRepPenalty, ctx.hasPenalty)
            : logits[i];
        outCandidates.push_back(SampleCandidate { .logit = val, .id = id });
    }
    if (outCandidates.empty() && (ctx.constraint != nullptr)) {
        return std::unexpected(runnerError("No legal response token"));
    }
    if (outCandidates.empty()) {
        const std::optional<std::uint32_t> eosId = m_tokenizer ? m_tokenizer->eosTokenId() : std::nullopt;
        const std::uint32_t fallbackId           = pickEmptyVocabFallback(logits, cs.canStop, eosId);
        outCandidates.push_back(SampleCandidate { .logit = logits[fallbackId], .id = fallbackId });
        return { };
    }
    sortCandidatesDesc(outCandidates, ctx.targetCap);
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::extractPenalizedCandidates(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen,
    std::vector<SampleCandidate>& outCandidates,
    const json::JsonConstraint* constraint)
{
    outCandidates.clear();
    if (m_config.vocabSize == 0) {
        return std::unexpected(runnerError("Vocabulary size is zero", "invalid_vocab"));
    }
    const RawPenaltyConfig raw { params.temperature, params.presencePenalty, params.repetitionPenalty, params.topK };
    const CandidateQueryFlags q = buildCandidateQueryFlags(raw, hasAnySeenToken(seenTokens, extraSeen), m_config.vocabSize);
    CandidateSelectCtx ctx {
        .params = &params, .seenTokens = &seenTokens, .extraSeen = extraSeen, .constraint = constraint, .targetCap = q.targetCap, .hasPenalty = q.hasPenalty, .hasRepPenalty = q.hasRepPenalty, .isGreedy = q.isGreedy, .penaltiesApplied = false
    };
    if (shouldApplyDevicePenalties(constraint != nullptr, q.hasPenalty, q.hasRepPenalty)) {
        const std::expected<bool, herald::types::APIError> app = applyPenaltiesOnDevice(params, seenTokens, extraSeen);
        if (!app) {
            return std::unexpected(app.error());
        }
        ctx.penaltiesApplied = *app;
    }
    if (!(constraint != nullptr)) {
        const std::expected<bool, herald::types::APIError> fast = selectUnconstrainedFast(q.targetCap, q.isGreedy, outCandidates);
        if (!fast) {
            return std::unexpected(fast.error());
        }
        if (*fast) {
            return { };
        }
    }
    if (!m_backend->argmax(m_bufArgmaxVal, m_bufArgmaxIdx, m_bufLogits, m_config.vocabSize)) {
        return std::unexpected(runnerError("Failed to compute argmax prior to filtering"));
    }
    if (canRunFilteredTier1(q.hasRepPenalty, ctx.penaltiesApplied, params.topK)) {
        const std::expected<bool, herald::types::APIError> t1 = selectFilteredTier1(ctx, outCandidates);
        if (!t1) {
            return std::unexpected(t1.error());
        }
        if (*t1) {
            return { };
        }
    }
    return selectFullVocabHost(ctx, outCandidates);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::buildSamplingDistribution(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen,
    TokenProbList& distOut,
    const json::JsonConstraint* constraint)
{
    distOut.clear();
    std::vector<SampleCandidate> candidates;
    const std::expected<void, herald::types::APIError> ok = extractPenalizedCandidates(params, seenTokens, extraSeen, candidates, constraint);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if ((params.temperature <= 1e-6) || (candidates.size() == 1)) {
        distOut.emplace_back(candidates[0].id, 1.0);
        return { };
    }
    const float invTemp  = 1.0F / static_cast<float>(params.temperature);
    const float maxLogit = candidates[0].logit * invTemp;
    double total         = 0.0;
    distOut.reserve(candidates.size());
    for (const SampleCandidate& c : candidates) {
        const double p = static_cast<double>(std::exp(c.logit * invTemp - maxLogit));
        distOut.emplace_back(c.id, p);
        total += p;
    }
    for (std::pair<std::uint32_t, double>& entry : distOut) {
        entry.second /= total;
    }
    applyMinPTruncation(params.minP, distOut);
    applyTopPTruncation(params.topP, distOut);
    return { };
}

std::expected<std::uint32_t, herald::types::APIError> Qwen35ModelRunner::sampleNextTokenOnDevice(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen,
    std::mt19937_64& rng,
    const json::JsonConstraint* constraint)
{
    TokenProbList dist;
    const std::expected<void, herald::types::APIError> ok = this->buildSamplingDistribution(params, seenTokens, extraSeen, dist, constraint);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return (dist.size() == 1) ? dist[0].first : sampleFromDist(dist, rng);
}

bool Qwen35ModelRunner::tryAcquireSlot() noexcept
{
    return m_admission.acquire();
}

void Qwen35ModelRunner::releaseSlot() noexcept
{
    m_admission.release();
}

void Qwen35ModelRunner::cancelQueuedSlots() noexcept
{
    // Signal active prefill/decode loops to exit promptly before waking queued waiters (REQ-014-03).
    m_shutdownRequested.store(true, std::memory_order_release);
    m_admission.shutdown();
}

AdmissionStats Qwen35ModelRunner::admissionStats() const noexcept
{
    return m_admission.stats();
}

RunnerTelemetry Qwen35ModelRunner::telemetrySnapshot() const noexcept
{
    return RunnerTelemetry {
        .admission               = m_admission.stats(),
        .prefixCacheHits         = m_prefixCacheHitsAtomic.load(std::memory_order_relaxed),
        .prefixCacheMisses       = m_prefixCacheMissesAtomic.load(std::memory_order_relaxed),
        .prefixCacheTokensReused = m_prefixCacheTokensReusedAtomic.load(std::memory_order_relaxed),
        .prefixCacheEntries      = m_prefixCacheEntriesAtomic.load(std::memory_order_relaxed),
        .prefixCacheBytes        = m_prefixCacheBytesAtomic.load(std::memory_order_relaxed),
        .mtpDraftsProposedTotal  = m_mtpDraftsProposedTotal.load(std::memory_order_relaxed),
        .mtpDraftsAcceptedTotal  = m_mtpDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsProposedTotal = m_specDraftsProposedTotal.load(std::memory_order_relaxed),
        .specDraftsAcceptedTotal = m_specDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsExaminedTotal = m_specDraftsExaminedTotal.load(std::memory_order_relaxed)
    };
}

std::vector<std::size_t> Qwen35ModelRunner::buildPrefixCheckpoints(
    const herald::types::FormattedChatPrompt& formatted,
    std::span<const std::uint32_t> promptIds) const
{
    std::vector<std::size_t> checkpoints;
    if ((m_options.prefixCacheSlots == 0) || (promptIds.size() < 2)) {
        return checkpoints;
    }
    const std::string_view promptView(formatted.fullPrompt);
    if (formatted.systemPrefixChars > 0) {
        const std::vector<std::uint32_t> sysIds = m_tokenizer->encode(promptView.substr(0, formatted.systemPrefixChars));
        if (isStrictPrefix(sysIds, promptIds)) {
            checkpoints.push_back(sysIds.size());
        }
    }
    std::size_t historyPrefixLen = 0;
    if (formatted.historyPrefixChars > 0) {
        const std::vector<std::uint32_t> histIds = m_tokenizer->encode(promptView.substr(0, formatted.historyPrefixChars));
        if (isStrictPrefix(histIds, promptIds)) {
            historyPrefixLen = histIds.size();
            checkpoints.push_back(historyPrefixLen);
        }
    }
    const std::size_t endCkpt = promptIds.size() - 1;
    if ((historyPrefixLen == 0) || (endCkpt > historyPrefixLen + 16)) {
        checkpoints.push_back(endCkpt);
    }
    std::sort(checkpoints.begin(), checkpoints.end());
    checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
    return checkpoints;
}

std::expected<std::size_t, herald::types::APIError> Qwen35ModelRunner::restoreOrResetPrefix(GenerateCtx& ctx)
{
    PrefixSnapshot* bestSnap = nullptr;
    if (m_options.prefixCacheSlots > 0) {
        for (PrefixSnapshot& entry : m_prefixCache) {
            if (isStrictPrefix(entry.tokens, ctx.promptIds) && (!(bestSnap != nullptr) || (entry.tokens.size() > bestSnap->tokens.size()))) {
                bestSnap = &entry;
            }
        }
    }
    if (!(bestSnap != nullptr)) {
        const std::expected<void, herald::types::APIError> ok = resetStates();
        if (!ok) {
            return std::unexpected(ok.error());
        }
        ++m_prefixCacheStats.misses;
        m_prefixCacheMissesAtomic.fetch_add(1, std::memory_order_relaxed);
        return 0U;
    }
    const std::expected<void, herald::types::APIError> ok2 = restorePrefixSnapshot(*bestSnap);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    bestSnap->lastUsedTick   = ++m_prefixCacheTick;
    const std::size_t offset = bestSnap->tokens.size();
    ctx.pos                  = offset;
    ctx.mtpPos               = offset - 1;
    ctx.cachedPromptTokens   = static_cast<std::uint64_t>(offset);
    ++m_prefixCacheStats.hits;
    m_prefixCacheStats.tokensReused += offset;
    m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
    m_prefixCacheTokensReusedAtomic.fetch_add(offset, std::memory_order_relaxed);
    return offset;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::prefillSingleStep(
    GenerateCtx& ctx,
    std::size_t offset,
    bool isLast)
{
    const std::size_t hiddenBytes                         = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    const std::expected<void, herald::types::APIError> ok = forwardToken(ctx.promptIds[offset], ctx.pos, isLast || m_mtp.loaded);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if (!m_mtp.loaded) {
        return { };
    }
    if (offset > 0) {
        const std::size_t curMtp = ctx.mtpPos++;
        if (!forwardMtpToken(ctx.promptIds[offset], m_bufMtpLastHidden, curMtp, curMtp + 1, false)) {
            return std::unexpected(runnerError("MTP prefill token step failed"));
        }
    }
    if (!m_backend->copyBuffer(m_bufMtpLastHidden, m_bufNorm, hiddenBytes)) {
        return std::unexpected(runnerError("MTP hidden state copy failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::prefillBatchStep(
    GenerateCtx& ctx,
    std::size_t offset,
    std::size_t chunk,
    bool isLast)
{
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    const std::span<const std::uint32_t> slice(ctx.promptIds.data() + offset, chunk);
    const std::expected<void, herald::types::APIError> ok = forwardBatch(slice, ctx.pos, isLast, m_mtp.loaded);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if (!m_mtp.loaded) {
        return { };
    }
    if (offset > 0) {
        const std::size_t curMtp = ctx.mtpPos++;
        if (!forwardMtpToken(ctx.promptIds[offset], m_bufMtpLastHidden, curMtp, curMtp + 1, false)) {
            return std::unexpected(runnerError("MTP prefill bridge token failed"));
        }
    }
    if (!m_backend->copyBuffer(m_bufMtpLastHidden, m_bufBNorm, hiddenBytes, 0, (chunk - 1) * hiddenBytes)
        || !forwardMtpBatch(slice.subspan(1), m_bufBNorm, ctx.mtpPos, ctx.mtpPos + 1, false)) {
        return std::unexpected(runnerError("MTP prefill batch step failed"));
    }
    ctx.mtpPos += (chunk - 1);
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runPrefillLoop(
    GenerateCtx& ctx,
    std::size_t offset,
    std::span<const std::size_t> checkpoints)
{
    std::size_t cpIdx = 0;
    while ((cpIdx < checkpoints.size()) && (checkpoints[cpIdx] <= offset)) {
        ++cpIdx;
    }
    while (offset < ctx.promptIds.size()) {
        if (m_shutdownRequested.load(std::memory_order_relaxed)) {
            return std::unexpected(runnerError("Generation aborted due to server shutdown", "server_shutdown"));
        }
        const std::size_t nextCp                              = (cpIdx < checkpoints.size()) ? checkpoints[cpIdx] : 0;
        const std::size_t chunk                               = clampPrefillChunk(offset, std::min(ctx.promptIds.size() - offset, maxPrefillBatch), nextCp);
        const bool hitCheckpoint                              = ((nextCp > offset) && (offset + chunk == nextCp));
        const bool isLast                                     = (offset + chunk == ctx.promptIds.size());
        const std::expected<void, herald::types::APIError> ok = (chunk == 1)
            ? prefillSingleStep(ctx, offset, isLast)
            : prefillBatchStep(ctx, offset, chunk, isLast);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        offset += chunk;
        ctx.pos += chunk;
        if (hitCheckpoint) {
            const std::expected<void, herald::types::APIError> snap = capturePrefixSnapshot(std::span<const std::uint32_t>(ctx.promptIds.data(), offset));
            if (!snap) {
                return std::unexpected(snap.error());
            }
            ++cpIdx;
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::initGenerateConstraint(
    GenerateCtx& ctx,
    bool toolsActive,
    bool effectiveThinking)
{
    if (ctx.request->responseFormat.strict && (!ctx.request->responseFormat.grammar || toolsActive)) {
        return std::unexpected(runnerError("Missing strict response grammar"));
    }
    if (toolsActive || (ctx.request->responseFormat.type == herald::types::ResponseFormatType::Text)) {
        return { };
    }
    ensureVocabPiecesCached();
    if (ctx.request->responseFormat.grammar) {
        ctx.jsonConstraint = ctx.request->responseFormat.grammar;
    } else if ((ctx.request->responseFormat.type == herald::types::ResponseFormatType::JsonObject) || !ctx.request->responseFormat.schemaJson) {
        ctx.jsonConstraint.emplace(json::JsonConstraint::jsonObject());
    } else {
        const std::expected<json::Value, json::ParseError> parsed = json::parse(*ctx.request->responseFormat.schemaJson);
        if (!parsed) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Failed to parse response_format schema", "invalid_request_error", "invalid_schema", "response_format"));
        }
        std::expected<json::JsonConstraint, json::ConstraintError> compiled = json::JsonConstraint::fromSchema(*parsed);
        if (!compiled) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Invalid response_format schema: " + compiled.error().detail, "invalid_request_error", "invalid_schema", "response_format"));
        }
        ctx.jsonConstraint.emplace(std::move(*compiled));
    }
    ctx.constraintActive = !effectiveThinking;
    return { };
}

void Qwen35ModelRunner::dispatchThinkingEvents(
    GenerateCtx& ctx,
    const std::vector<herald::types::TokenEvent>& thinkingEvents) const
{
    if (!*ctx.onToken) {
        return;
    }
    bool forwardedAny = false;
    for (const herald::types::TokenEvent& tev : thinkingEvents) {
        if (!emitOneEvent(tev, *ctx.onToken, ctx.toolParser, forwardedAny)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
            return;
        }
        if (forwardedAny) {
            ctx.emittedStreamEvent   = true;
            ctx.silentBufferedTokens = 0U;
        }
    }
    if (forwardedAny) {
        return;
    }
    ++ctx.silentBufferedTokens;
    // Periodically emit an SSE keep-alive probe while `<tool_call>` buffers so peer disconnects abort promptly (REQ-003-03).
    if (ctx.emittedStreamEvent && (ctx.silentBufferedTokens >= 32U)) {
        ctx.silentBufferedTokens = 0U;
        const herald::types::TokenEvent keepAlive { .text = { } };
        if (!(*ctx.onToken)(keepAlive)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
        }
    }
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::emitDecodedToken(GenerateCtx& ctx, std::uint32_t nextId)
{
    if (checkLoopShutdown(m_shutdownRequested, ctx.cancelled, ctx.stopLoop)) {
        return { };
    }
    ++ctx.completionTokens;
    ctx.seenTokens.insert(nextId);
    if (m_tokenizer->isStopToken(nextId)) {
        ctx.reason   = herald::types::FinishReason::Stop;
        ctx.stopLoop = true;
        return { };
    }
    const std::expected<std::string, std::string> piece = decodeTokenPreservingTags(*m_tokenizer, nextId);
    if (!piece) {
        return std::unexpected(runnerError(piece.error()));
    }
    if (ctx.request->responseFormat.strict) {
        return emitStrictContent(*ctx.jsonConstraint, ctx.accumulated, *piece, *ctx.onToken, StrictFinish { ctx.reason, ctx.cancelled, ctx.stopLoop });
    }
    std::string emit = *piece;
    ctx.accumulated.append(emit);
    const bool hitStop                                          = matchAndTrimStopSeq(ctx.request->stop, ctx.accumulated, emit);
    const std::vector<herald::types::TokenEvent> thinkingEvents = ctx.thinkingParser.feed(emit);
    feedJsonConstraintEvents(ctx.jsonConstraint, ctx.constraintActive, ctx.thinkingParser.thinkingEnded(), *piece, thinkingEvents);
    dispatchThinkingEvents(ctx, thinkingEvents);
    // REQ-003-02: Emit one empty sentinel event if the first decoded token was buffered (e.g. `<tool_call>`).
    if (!ctx.cancelled && !ctx.emittedStreamEvent && (ctx.onToken != nullptr) && (*ctx.onToken != nullptr)) {
        ctx.emittedStreamEvent = true;
        const herald::types::TokenEvent sentinel { .text = { } };
        if (!(*ctx.onToken)(sentinel)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
        }
    }
    if (hitStop) {
        ctx.reason   = herald::types::FinishReason::Stop;
        ctx.stopLoop = true;
    }
    return { };
}

} // namespace herald::runner
