// REQ-019-07, REQ-005-04, REQ-013-05, REQ-016-05, REQ-018-05.
#include "DecodeOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Emits accepted DFlash2 drafts and bonus token within active decode budget (`REQ-021-02`).
auto DecodeOps::emitDflashAccepted(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
    std::size_t accepted,
    std::uint32_t bonus) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::commitDflashSubBatch(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
    std::pair<std::size_t, std::size_t> accSub,
    std::uint32_t bonus) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::sampleMtpOrBuildDist(
    Qwen4ExpModelRunner& runner,
    const herald::types::ChatCompletionRequest& req,
    std::span<const std::uint32_t> seen,
    std::pair<bool, std::size_t> greedyStep,
    std::pair<TokenProbList*, std::mt19937_64*> distRng) -> std::expected<std::uint32_t, herald::types::APIError>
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

/// @brief Evaluates one greedy or stochastic MTP draft verification slot (`REQ-019-07`).
auto DecodeOps::checkOneMtpDraft(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    MtpVerifyState& st,
    std::size_t s,
    std::size_t draftCount) -> std::expected<std::optional<std::uint32_t>, herald::types::APIError>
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
auto DecodeOps::verifyMtpDrafts(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    MtpVerifyState& st,
    std::size_t draftCount) -> std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError>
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
auto DecodeOps::draftMtpStep(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    MtpVerifyState& st,
    std::size_t draftCount) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::runMtpLoop(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    bool isGreedy) -> std::expected<void, herald::types::APIError>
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

/// @brief Emits accepted MTP tokens and bonus token within active decode budget (`REQ-019-07`).
auto DecodeOps::emitMtpAccepted(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    MtpVerifyState& st,
    std::size_t accepted,
    std::uint32_t bonus) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::runMtpCycle(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    MtpVerifyState& st,
    std::size_t draftCount) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::commitMtpCycle(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    MtpVerifyState& st,
    const MtpCommitArgs& args) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::resolveDraftlessConfig(const Qwen4ExpModelRunner& runner) noexcept -> speculative::NgramConfig
{
    speculative::NgramConfig cfg = runner.m_options.specConfig.validated();
    if ((runner.m_config.expertCount >= 64U) && (cfg.kind == speculative::NgramKind::Sam) && (cfg.n <= speculative::defaultSamKeyLength)) {
        cfg.n = 6U;
    }
    return cfg;
}

/// @brief Computes bounded draftless speculative proposal length (`REQ-020-02`).
auto DecodeOps::computeDraftlessKReq(
    const Qwen4ExpModelRunner& runner,
    const SessionCtx& ctx,
    const speculative::NgramConfig& specCfg) noexcept -> std::size_t
{
    const std::size_t remCtx = (runner.m_options.maxContextTokens > ctx.pos + 1) ? (runner.m_options.maxContextTokens - ctx.pos - 1) : 0;
    const std::size_t remGen = (ctx.maxNew > ctx.generated.size() + 1) ? static_cast<std::size_t>(ctx.maxNew - ctx.generated.size() - 1) : 0;
    return std::min<std::size_t>(specCfg.specK - 1, std::min(remGen, remCtx));
}

/// @brief Runs draftless SAM/PLD/n-gram speculative decode loop with greedy or Leviathan verification (`REQ-020-02`).
auto DecodeOps::runDraftlessLoop(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    bool isGreedy) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::emitAndStepDraftlessMiss(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    std::uint32_t t0) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::verifyDraftlessBatch(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    DeterministicSpecState& spec,
    std::uint32_t t0,
    const std::vector<std::uint32_t>& proposal) -> std::expected<std::uint32_t, herald::types::APIError>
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
auto DecodeOps::commitDraftlessBatch(
    Qwen4ExpModelRunner& runner,
    SessionCtx& ctx,
    const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds,
    std::pair<std::size_t, std::size_t> accVer) -> std::expected<void, herald::types::APIError>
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
auto DecodeOps::flushAndFinish(SessionCtx& ctx) -> void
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
/// @endcond

} // namespace herald::runner
