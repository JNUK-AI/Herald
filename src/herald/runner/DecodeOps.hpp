#pragma once

// REQ-019-07, REQ-005-04, REQ-013-05, REQ-016-05, REQ-018-05.
#include "Qwen4ExpDecodeUtils.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Friend helper struct decomposing sampling and streaming decode (`REQ-019-07`).
struct DecodeOps {
    using DeviceSlot     = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights   = Qwen4ExpModelRunner::LayerWeights;
    using PrefixSnapshot = Qwen4ExpModelRunner::PrefixSnapshot;

    /// @brief Mutable state threaded across prefill and decode for one request (`REQ-019-07`).
    struct SessionCtx {
        /// @brief Record the first occurrence of a token for active penalties.
        /// @details REQ-019-21 leaves generated tokens and the prefix cache independent of penalty tracking.
        /// @param[in] token Generated token identifier.
        /// @throws std::bad_alloc if the history grows.
        /// @satisfies REQ-019-21
        void trackPenalty(std::uint32_t token)
        {
            if (hasPenaltiesReq && uniqueSeenSet.insert(token).second) {
                uniqueSeenIds.push_back(token);
            }
        }

        /// @brief Access the active strict grammar.
        /// @details REQ-015-02 leaves unconstrained sampling unchanged.
        /// @return Session grammar or null.
        /// @throws None (noexcept).
        [[nodiscard]] const json::JsonConstraint* activeGrammar() const noexcept
        {
            return constraint ? &*constraint : nullptr;
        }

        std::optional<json::JsonConstraint> constraint; ///< Per-request REQ-015-02 grammar state.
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
        std::size_t systemPrefixToks { 0 };
        std::size_t historyPrefixToks { 0 };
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
    [[nodiscard]] static Qwen4ExpModelRunner::PromptTokenBoundary findReusableChatBoundary(const Qwen4ExpModelRunner& runner, std::string_view fullPrompt, std::size_t lcp) noexcept;
    [[nodiscard]] static std::vector<std::uint32_t> encodePromptIncremental(Qwen4ExpModelRunner& runner, std::string_view fullPrompt);
    [[nodiscard]] static speculative::NgramProposer& syncCachedProposer(Qwen4ExpModelRunner& runner, const speculative::NgramConfig& specCfg, std::span<const std::uint32_t> promptIds);

    static void observeProposerTokens(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> tokens);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> samplePointSpecToken(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DeterministicSpecState& spec, std::span<const std::uint32_t> seen, std::size_t stepIndex);
    [[nodiscard]] static std::expected<std::optional<std::uint32_t>, herald::types::APIError> checkDeterministicDraftSlot(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DeterministicSpecState& spec, std::optional<std::uint32_t> draftTok, std::size_t stepIndex);
    [[nodiscard]] static std::expected<void, herald::types::APIError> applyPenaltiesOne(DeviceSlot& dev, std::pair<std::size_t, std::size_t> shardRange, std::span<const std::uint32_t> seenIds, const SamplingSettings& cfg) noexcept;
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
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherPartitionTopK(DeviceSlot& out, DeviceSlot& peer, std::size_t cut, std::size_t k, float temperature);
    /// @brief Reduce two disjoint vocabulary partitions to one global token.
    /// @details REQ-019-17 uses the in-order queues (OpenCL 1.2 §5.13) and reads only two scores and the winning index.
    /// @param[in,out] out Device with the lower token indices.
    /// @param[in,out] peer Device with the higher token indices.
    /// @param[in] cut Number of rows on the output device.
    /// @return Global token index or the first backend or range error.
    /// @throws std::bad_alloc if error construction fails.
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> selectPartitionWinner(DeviceSlot& out, DeviceSlot& peer, std::size_t cut);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> selectGreedyToken(Qwen4ExpModelRunner& runner);
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherTopKCandidates(Qwen4ExpModelRunner& runner, std::size_t topK, float effTemp);
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherTopKTp(Qwen4ExpModelRunner& runner, std::size_t k, float effTemp);
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherFullVocabCandidates(Qwen4ExpModelRunner& runner, std::size_t topK, float effTemp, const json::JsonConstraint* constraint = nullptr);
    static void filterStrict(Qwen4ExpModelRunner& runner, LogitPairVec& candidates, std::size_t keep, const json::JsonConstraint& constraint);
    [[nodiscard]] static std::expected<LogitPairVec, herald::types::APIError> gatherCandidates(Qwen4ExpModelRunner& runner, const SamplingSettings& cfg, float effTemp, const json::JsonConstraint* constraint = nullptr);
    [[nodiscard]] static std::pair<std::size_t, std::size_t> findLongestCachedPrefix(const Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> promptIds) noexcept;
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> resolvePrefix(Qwen4ExpModelRunner& runner, std::span<const std::uint32_t> promptIds);
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> restoreMatchedSnapshot(Qwen4ExpModelRunner& runner, std::size_t bestIdx, std::size_t bestLen);
    [[nodiscard]] static bool dflashTargetsOnGpu1(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static bool is2GpuPipelineTopology(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static bool isPipeLayerValid(const LayerWeights& layer, std::size_t il, std::size_t ppSplit) noexcept;
    [[nodiscard]] static std::pair<bool, std::size_t> check2GpuPipeline(const Qwen4ExpModelRunner& runner) noexcept;

    /// @brief Micro-chunk descriptor for 2-GPU pipelined prefill (`REQ-019-07`).
    struct PipeChunk {
        std::size_t pos { 0 };
        std::size_t len { 0 };
        bool isLast { false };
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> run2GpuPipeSpan(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::pair<std::size_t, std::size_t> span, std::pair<std::size_t, std::size_t> splitChunk);
    [[nodiscard]] static std::expected<void, herald::types::APIError> joinAndCheckPipeStages(Qwen4ExpModelRunner& runner, std::thread& s1Thread, const std::expected<void, herald::types::APIError>& s1Res, const std::expected<void, herald::types::APIError>& s0Res);
    [[nodiscard]] static std::expected<void, herald::types::APIError> drive2GpuPipeChunks(Qwen4ExpModelRunner& runner, SessionCtx& ctx, const std::vector<PipeChunk>& chunks, std::pair<std::size_t, std::size_t> splitChunk);
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> advancePrefillSpan(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::pair<bool, std::size_t> pipe, std::pair<std::size_t, std::size_t> curSpanEnd, std::size_t maxChunk);
    [[nodiscard]] static std::size_t lookupBoundaryTokens(const Qwen4ExpModelRunner& runner, std::size_t charOffset) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> prefillToLimit(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::pair<bool, std::size_t> pipe, std::pair<std::size_t, std::size_t> curLimit, std::size_t maxChunk);
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> captureBoundaryIfNeeded(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::pair<bool, std::size_t> pipe, std::pair<std::size_t, std::size_t> curAndMax, std::pair<std::size_t, bool> boundaryAndSys);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runPromptPrefill(Qwen4ExpModelRunner& runner, SessionCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSinglePrefillChunk(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::size_t cur, std::size_t end);

    static void emitEmptySentinelOrKeepAlive(SessionCtx& ctx, bool forwardedAny);
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitToken(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::uint32_t tokId);

    static void appendEvalUnique(SessionCtx& ctx, std::size_t baseCommitted, std::uint32_t tok);

    static void resetSeenUploads(Qwen4ExpModelRunner& runner, const SessionCtx& ctx, std::size_t baseCommitted) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> copyVerifyLogitSlice(Qwen4ExpModelRunner& runner, const SessionCtx& ctx, std::size_t s, std::size_t baseCommitted) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> copyHiddenToBatchH(Qwen4ExpModelRunner& runner, bool fromLast, std::size_t count) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runStandardLoop(Qwen4ExpModelRunner& runner, SessionCtx& ctx);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepOneWithOptionalTap(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::uint32_t anchor, bool flushTap, DeterministicSpecState* spec = nullptr);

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

    static void recordSingleDflashTiming(DflashLoopState& st, double stepUs) noexcept;

    static void updateDflashDraftCap(DflashLoopState& st, std::pair<std::size_t, std::size_t> accProp) noexcept;

    static void recordDflashBlockOutcome(DflashLoopState& st, std::pair<std::size_t, std::size_t> accProp, double blockUs, bool isSparseMoe) noexcept;

    static void reduceTpVerifyGreedyIds(const Qwen4ExpModelRunner& runner, std::size_t slotCount, const std::vector<std::vector<float>>& rankVals, const std::vector<std::vector<std::uint32_t>>& rankIds, std::vector<std::uint32_t>& outIds);
    [[nodiscard]] static bool runVerifyArgmaxOnDevice(DeviceSlot& dev, std::size_t vocabLen, std::size_t slotCount) noexcept;
    [[nodiscard]] static bool runVerifyTopKOnDevice(DeviceSlot& dev, std::size_t vocabLen, std::pair<std::size_t, std::size_t> kAndStride, std::size_t slotCount) noexcept;
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyGreedyTp(Qwen4ExpModelRunner& runner, std::size_t slotCount, std::vector<std::uint32_t>& outIds);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyGreedyPp(Qwen4ExpModelRunner& runner, const SessionCtx& ctx, std::size_t slotCount, std::vector<std::uint32_t>& outIds);

    static void buildPrefetchedTopKDists(const SamplingSettings& cfg, std::size_t slotCount, std::size_t k, std::pair<std::span<const float>, std::span<const std::uint32_t>> raw, std::vector<TokenProbList>& outDists);

    static void mergeTpVerifyTopK(const Qwen4ExpModelRunner& runner, const SamplingSettings& cfg, std::pair<std::size_t, std::size_t> slotK, const std::pair<std::vector<std::vector<float>>, std::vector<std::vector<std::uint32_t>>>& perRank, std::vector<TokenProbList>& outDists);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyTopKTp(Qwen4ExpModelRunner& runner, const SamplingSettings& cfg, std::size_t slotCount, std::vector<TokenProbList>& outDists);
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prefetchVerifyTopKPp(Qwen4ExpModelRunner& runner, const SessionCtx& ctx, std::size_t slotCount, std::vector<TokenProbList>& outDists);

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
    [[nodiscard]] static std::optional<std::uint32_t> acceptOrResampleDflashSlot(DflashLoopState& st, const TokenProbList& targetDist, const DflashSlotQuery& q);
    [[nodiscard]] static std::expected<std::optional<std::uint32_t>, herald::types::APIError> checkDflashDraftSlot(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DflashLoopState& st, const VerifyPrefetch& pf, const DflashSlotQuery& q);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepAndEmitSingleDflash(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DflashLoopState& st, std::uint32_t anchor);
    [[nodiscard]] static DFlash2DraftRequest buildDflashDraftRequest(const Qwen4ExpModelRunner& runner, const SessionCtx& ctx, const DFlash2TokEmbdView& tokView, std::pair<std::uint32_t, std::size_t> anchorAndMaxD) noexcept;
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepDflashCooldown(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DflashLoopState& st, std::uint32_t anchor);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> stepDflashBlock(Qwen4ExpModelRunner& runner, SessionCtx& ctx, const DFlash2TokEmbdView& tokView, DflashLoopState& st, std::uint32_t anchor);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDflashLoop(Qwen4ExpModelRunner& runner, SessionCtx& ctx, bool isGreedy);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> verifyDflashBlock(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DflashLoopState& st, std::uint32_t curAnchor, const std::vector<std::uint32_t>& drafts);
    [[nodiscard]] static std::expected<VerifyPrefetch, herald::types::APIError> populateDflashVerifyPrefetch(Qwen4ExpModelRunner& runner, SessionCtx& ctx, bool isGreedy, std::size_t slotCount);
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> scoreDflashSubBatch(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DflashLoopState& st, std::size_t slotOff, std::span<const std::uint32_t> subDrafts);
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> verifyDflashSubBatch(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DflashLoopState& st, std::pair<std::uint32_t, std::size_t> anchorAndOff, std::span<const std::uint32_t> subDrafts);
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitDflashAccepted(Qwen4ExpModelRunner& runner, SessionCtx& ctx, const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds, std::size_t accepted, std::uint32_t bonus);
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitDflashSubBatch(Qwen4ExpModelRunner& runner, SessionCtx& ctx, const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds, std::pair<std::size_t, std::size_t> accSub, std::uint32_t bonus);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> sampleMtpOrBuildDist(Qwen4ExpModelRunner& runner, const herald::types::ChatCompletionRequest& req, std::span<const std::uint32_t> seen, std::pair<bool, std::size_t> greedyStep, std::pair<TokenProbList*, std::mt19937_64*> distRng);

    /// @brief Verifies drafted MTP tokens (greedy or Leviathan resampling) (`REQ-019-07`).
    struct MtpVerifyState {
        std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch> drafts { };
        std::array<TokenProbList, Qwen4ExpModelRunner::kMaxSpecBatch> draftDists;
        std::vector<std::uint32_t> pendingTokens;
        std::mt19937_64 specRng;
        std::size_t mtpPos { 0 };
        bool isGreedy { true };
    };
    [[nodiscard]] static std::expected<std::optional<std::uint32_t>, herald::types::APIError> checkOneMtpDraft(Qwen4ExpModelRunner& runner, SessionCtx& ctx, MtpVerifyState& st, std::size_t s, std::size_t draftCount);
    [[nodiscard]] static std::expected<std::pair<std::size_t, std::uint32_t>, herald::types::APIError> verifyMtpDrafts(Qwen4ExpModelRunner& runner, SessionCtx& ctx, MtpVerifyState& st, std::size_t draftCount);
    [[nodiscard]] static std::expected<void, herald::types::APIError> draftMtpStep(Qwen4ExpModelRunner& runner, SessionCtx& ctx, MtpVerifyState& st, std::size_t draftCount);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpLoop(Qwen4ExpModelRunner& runner, SessionCtx& ctx, bool isGreedy);

    /// @brief Bundled arguments for `commitMtpCycle` (`REQ-019-07`, `CC-002`).
    struct MtpCommitArgs {
        const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds; ///< Input + drafted IDs.
        std::pair<std::size_t, std::size_t> accDraft; ///< `{accepted, draftCount}`.
        std::uint32_t bonus { 0 }; ///< Resampled/bonus token ID.
    };
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitMtpAccepted(Qwen4ExpModelRunner& runner, SessionCtx& ctx, MtpVerifyState& st, std::size_t accepted, std::uint32_t bonus);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMtpCycle(Qwen4ExpModelRunner& runner, SessionCtx& ctx, MtpVerifyState& st, std::size_t draftCount);
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitMtpCycle(Qwen4ExpModelRunner& runner, SessionCtx& ctx, MtpVerifyState& st, const MtpCommitArgs& args);
    [[nodiscard]] static speculative::NgramConfig resolveDraftlessConfig(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::size_t computeDraftlessKReq(const Qwen4ExpModelRunner& runner, const SessionCtx& ctx, const speculative::NgramConfig& specCfg) noexcept;
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDraftlessLoop(Qwen4ExpModelRunner& runner, SessionCtx& ctx, bool isGreedy);
    [[nodiscard]] static std::expected<void, herald::types::APIError> emitAndStepDraftlessMiss(Qwen4ExpModelRunner& runner, SessionCtx& ctx, std::uint32_t t0);
    [[nodiscard]] static std::expected<std::uint32_t, herald::types::APIError> verifyDraftlessBatch(Qwen4ExpModelRunner& runner, SessionCtx& ctx, DeterministicSpecState& spec, std::uint32_t t0, const std::vector<std::uint32_t>& proposal);
    [[nodiscard]] static std::expected<void, herald::types::APIError> commitDraftlessBatch(Qwen4ExpModelRunner& runner, SessionCtx& ctx, const std::array<std::uint32_t, Qwen4ExpModelRunner::kMaxSpecBatch>& verifyIds, std::pair<std::size_t, std::size_t> accVer);

    static void flushAndFinish(SessionCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> prepareDecodeSession(Qwen4ExpModelRunner& runner, SessionCtx& ctx);
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDecodeDispatch(Qwen4ExpModelRunner& runner, SessionCtx& ctx);
};
/// @endcond

} // namespace herald::runner
