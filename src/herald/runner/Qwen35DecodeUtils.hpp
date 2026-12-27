#pragma once

// REQ-005-03, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-04.
#include "Qwen35Quantisation.hpp"

namespace herald::runner {

/// @brief Dispatches one decoded event batch through `toolParser` (when active) and `onToken`.
/// @param[in] tev Thinking parser event.
/// @param[in] onToken Streaming callback.
/// @param[in,out] toolParser Optional tool-call XML parser.
/// @param[in,out] forwardedAny Set when a token reaches the callback.
/// @return `false` if downstream cancelled the stream.
/// @throws std::bad_alloc if tool parser allocates.
/// @satisfies REQ-013-04
[[nodiscard]] inline bool emitOneEvent(
    const herald::types::TokenEvent& tev,
    const ModelRunner::TokenCallback& onToken,
    std::optional<herald::types::StreamingToolCallParser>& toolParser,
    bool& forwardedAny)
{
    if (!tev.isReasoning && toolParser.has_value()) {
        for (const herald::types::TokenEvent& ev : toolParser->feed(tev.text)) {
            forwardedAny = true;
            if (!onToken(ev)) {
                return false;
            }
        }
        return true;
    }
    forwardedAny = true;
    return onToken(tev);
}

/// @brief Checks whether a token piece is a preserved control tag.
/// @param[in] raw Unfiltered decoded token text.
/// @return `true` for `<think>`, `</think>`, `<tool_call>`, or `</tool_call>`.
/// @throws None (noexcept).
/// @satisfies REQ-013-04
[[nodiscard]] inline bool isControlTagPiece(std::string_view raw) noexcept
{
    return (raw == "<think>") || (raw == "</think>") || (raw == "<tool_call>") || (raw == "</tool_call>");
}

/// @brief Clamps a prefill chunk length against the next checkpoint boundary (`REQ-009`).
/// @param[in] offset Current token offset.
/// @param[in] maxChunk Remaining tokens bounded by `maxPrefillBatch`.
/// @param[in] nextCp Next checkpoint offset (`0` if none).
/// @return Clamped chunk length.
/// @throws None (noexcept).
/// @satisfies REQ-024-06
[[nodiscard]] inline std::size_t clampPrefillChunk(std::size_t offset, std::size_t maxChunk, std::size_t nextCp) noexcept
{
    return ((nextCp > offset) && (offset + maxChunk > nextCp)) ? (nextCp - offset) : maxChunk;
}

/// @brief Decodes one token ID preserving `<think>` and `<tool_call>` control tags (`REQ-009`).
/// @param[in] tok Active BPE tokenizer.
/// @param[in] tokenId Token ID to decode.
/// @return Decoded token text, or error string on failure.
/// @throws std::bad_alloc if string allocation fails.
/// @satisfies REQ-013-04
[[nodiscard]] inline std::expected<std::string, std::string> decodeTokenPreservingTags(
    const tokenizer::BpeTokenizer& tok,
    std::uint32_t tokenId)
{
    std::expected<std::string, tokenizer::ErrorCode> piece = tok.decodeToken(tokenId, true);
    if (!piece) {
        return std::unexpected(std::string(tokenizer::describeError(piece.error())));
    }
    if (piece->empty()) {
        const std::expected<std::string, tokenizer::ErrorCode> raw = tok.decodeToken(tokenId, false);
        if (raw.has_value() && isControlTagPiece(*raw)) {
            return *raw;
        }
    }
    return *piece;
}

/// @brief Returns `true` and marks cancellation flags when shutdown was requested (`REQ-014-03`).
/// @param[in] flag Runner shutdown atomic flag.
/// @param[out] cancelled Stream cancellation flag.
/// @param[out] stopLoop Decode loop stop flag.
/// @return `true` when caller should abort immediately.
/// @throws None (noexcept).
/// @satisfies REQ-014-03
[[nodiscard]] inline bool checkLoopShutdown(
    const std::atomic<bool>& flag,
    bool& cancelled,
    bool& stopLoop) noexcept
{
    if (!flag.load(std::memory_order_relaxed)) {
        return false;
    }
    cancelled = true;
    stopLoop  = true;
    return true;
}

/// @brief Computes bounded MTP draft count for the next verification cycle (`REQ-009`).
/// @param[in] maxCtx Configured context window length.
/// @param[in] pos Current KV cache position.
/// @param[in] remGen Remaining generation budget (`>= 1`).
/// @param[in] maxDrafts Configured draft ceiling.
/// @return Draft count in `[0, maxDrafts]`.
/// @throws None (noexcept).
/// @satisfies REQ-024-05
[[nodiscard]] inline std::size_t computeMtpDraftCount(
    std::size_t maxCtx,
    std::size_t pos,
    std::uint64_t remGen,
    std::size_t maxDrafts) noexcept
{
    const std::size_t remCtx = (maxCtx > pos + 1U) ? (maxCtx - pos - 1U) : 0U;
    const std::size_t genLim = (remGen > 1U) ? static_cast<std::size_t>(remGen - 1U) : 0U;
    return std::min<std::size_t>(maxDrafts, std::min<std::size_t>(genLim, remCtx));
}

/// @brief Uploads raw prefix cache bytes when non-empty (`REQ-009`).
/// @param[in,out] backend Compute backend owning `dst`.
/// @param[in] bytes Raw serialized cache bytes.
/// @param[in] dst Target backend buffer.
/// @return `true` if empty or upload succeeds.
/// @throws None (noexcept).
/// @satisfies REQ-024-02
[[nodiscard]] inline bool uploadRawPrefixBytes(
    compute::Backend& backend,
    const std::vector<std::byte>& bytes,
    compute::BufferId dst) noexcept
{
    return bytes.empty() || backend.upload(dst, std::span<const std::byte>(bytes)).has_value();
}

/// @brief Packed snapshot layout and decoding workspace.
/// @satisfies REQ-024-02
struct PrefixUnpackArgs {
    std::size_t elementCount { 0 }; ///< Unpacked scalar count.
    const std::vector<std::byte>* bytes { nullptr }; ///< Encoded prefix data.
    herald::types::PrefixCachePrecision precision { herald::types::PrefixCachePrecision::F16 }; ///< Stored representation.
    std::vector<float>* scratch { nullptr }; ///< Temporary float buffer.
};

/// @brief Unpacks and uploads a packed float prefix buffer when non-empty (`REQ-009`).
/// @param[in,out] backend Compute backend.
/// @param[in] dst Target buffer.
/// @param[in] args Encoded snapshot and workspace.
/// @return `true` if empty or upload succeeds.
/// @throws std::bad_alloc if `scratch` fails to grow.
/// @satisfies REQ-024-02
[[nodiscard]] inline bool uploadPackedPrefixFloats(
    compute::Backend& backend,
    compute::BufferId dst,
    const PrefixUnpackArgs& args)
{
    if ((args.elementCount == 0) || !(args.bytes != nullptr)) {
        return true;
    }
    unpackFloatBuffer(args.elementCount, *args.bytes, args.precision, *args.scratch);
    return backend.upload(dst, std::as_bytes(std::span(*args.scratch))).has_value();
}

/// @brief Resolves the norm buffer to fuse at the end of a prefill batch layer (`REQ-009`).
/// @param[in] hasNextLayer `true` when another trunk layer follows.
/// @param[in] needFinalNorm `true` when final logits or all norms are requested.
/// @param[in] nextNorm Next layer's attention norm buffer.
/// @param[in] outputNorm Model output norm buffer.
/// @return Buffer handle to fuse, or `invalidBufferId`.
/// @throws None (noexcept).
/// @satisfies REQ-024-06
[[nodiscard]] inline compute::BufferId resolveBatchNextNormId(
    bool hasNextLayer,
    bool needFinalNorm,
    compute::BufferId nextNorm,
    compute::BufferId outputNorm) noexcept
{
    if (hasNextLayer) {
        return nextNorm;
    }
    return needFinalNorm ? outputNorm : compute::invalidBufferId;
}

/// @brief First layer normalisation inputs.
/// @satisfies REQ-024-06
struct InitBatchNormArgs {
    compute::BufferId normOut { compute::invalidBufferId }; ///< Normalised activations.
    compute::BufferId xIn { compute::invalidBufferId }; ///< Input activations.
    compute::BufferId firstNorm { compute::invalidBufferId }; ///< Normalisation weights.
    std::uint32_t hidden { 0 }; ///< Hidden width.
    std::size_t batch { 0 }; ///< Prompt token count.
};

/// @brief Computes the initial RMSNorm gate for a batch pass when layers exist (`REQ-009`).
/// @param[in,out] backend Compute backend.
/// @param[in] args Batch dimensions and buffers.
/// @param[in] eps Normalisation epsilon.
/// @return `true` if no layers exist or RMSNorm succeeds.
/// @throws None (noexcept).
/// @satisfies REQ-024-06
[[nodiscard]] inline bool runInitBatchNorm(compute::Backend& backend, const InitBatchNormArgs& args, float eps) noexcept
{
    if (args.firstNorm == compute::invalidBufferId) {
        return true;
    }
    return backend.rmsNormBatch({ args.normOut, args.xIn, args.firstNorm, args.hidden, args.batch, eps }).has_value();
}

/// @brief Computes the GPU logit filter margin for tier-1 sampling (`REQ-009`).
/// @param[in] temperature Active sampling temperature.
/// @param[in] presencePenalty Active presence penalty.
/// @param[in] isGreedy `true` for greedy decoding.
/// @param[in] hasPenalty `true` when presence penalty is active.
/// @param[in] hasConstraint `true` when JSON constraint filtering is active.
/// @return Logit delta margin below argmax.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
[[nodiscard]] inline float computeTier1FilterMargin(
    double temperature,
    double presencePenalty,
    bool isGreedy,
    bool hasPenalty,
    bool hasConstraint) noexcept
{
    const float tempMargin = isGreedy ? 0.0F : (16.0F * static_cast<float>(temperature));
    const float penMargin  = hasPenalty ? (static_cast<float>(std::abs(presencePenalty)) + 1e-3F) : 0.0F;
    const float total      = tempMargin + penMargin;
    return hasConstraint ? std::max(total, 16.0F) : total;
}

/// @brief Downloads filtered candidate value and ID arrays from the backend (`REQ-009`).
/// @param[in,out] backend Compute backend.
/// @param[in] bufs Device values and token indices.
/// @param[out] vals Destination float span.
/// @param[out] ids Destination ID span.
/// @return `true` when both downloads succeed.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
[[nodiscard]] inline bool downloadFilteredPair(
    compute::Backend& backend,
    std::pair<compute::BufferId, compute::BufferId> bufs,
    std::span<float> vals,
    std::span<std::uint32_t> ids) noexcept
{
    return backend.download(bufs.first, std::as_writable_bytes(vals)).has_value()
        && backend.download(bufs.second, std::as_writable_bytes(ids)).has_value();
}

/// @brief Picks the fallback token ID when constrained host filtering yields zero candidates (`REQ-009`).
/// @param[in] logits Full vocabulary logit vector.
/// @param[in] canStop `true` if the active constraint permits EOS.
/// @param[in] eosId Optional EOS token ID.
/// @return Selected fallback token ID.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
[[nodiscard]] inline std::uint32_t pickEmptyVocabFallback(
    const std::vector<float>& logits,
    bool canStop,
    std::optional<std::uint32_t> eosId) noexcept
{
    if (canStop && eosId.has_value()) {
        return *eosId;
    }
    return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

/// @brief Computes whether tier-1 filtered sampling is eligible (`REQ-009`).
/// @param[in] hasRepPenalty `true` when repetition penalty is active.
/// @param[in] penaltiesApplied `true` when penalties were applied on-device.
/// @param[in] topK Optional top-K limit.
/// @return `true` when tier-1 filtering may run.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
[[nodiscard]] inline bool canRunFilteredTier1(bool hasRepPenalty, bool penaltiesApplied, std::optional<std::size_t> topK) noexcept
{
    if (hasRepPenalty && !penaltiesApplied) {
        return false;
    }
    return topK.value_or(0U) <= 512U;
}

/// @brief Checks whether a greedy or sampling loop still has remaining token budget (`REQ-009`).
/// @param[in] stopLoop Loop termination flag.
/// @param[in] completionTokens Tokens generated so far.
/// @param[in] maxGen Maximum tokens allowed.
/// @return `true` when another token may be emitted.
/// @throws None (noexcept).
/// @satisfies REQ-024-07
[[nodiscard]] inline bool hasEmitBudget(bool stopLoop, std::uint64_t completionTokens, std::uint64_t maxGen) noexcept
{
    return !stopLoop && (completionTokens < maxGen);
}

/// @brief Computes the remaining draftless speculation count for the current step (`REQ-009`).
/// @param[in] maxContext Maximum context window.
/// @param[in] pos Current KV position.
/// @param[in] maxGen Maximum tokens allowed.
/// @param[in] completionTokens Tokens emitted so far.
/// @param[in] specK Configured speculation window size.
/// @return Clamped draft request count.
/// @throws None (noexcept).
/// @satisfies REQ-024-05
[[nodiscard]] inline std::size_t computeSpecDraftRequest(
    std::size_t maxContext,
    std::size_t pos,
    std::uint64_t maxGen,
    std::uint64_t completionTokens,
    std::size_t specK) noexcept
{
    const std::size_t remCtx    = (maxContext > pos + 1) ? (maxContext - pos - 1) : 0;
    const std::size_t remGen    = (maxGen > completionTokens + 1) ? static_cast<std::size_t>(maxGen - completionTokens - 1) : 0;
    const std::size_t maxDrafts = (specK > 1) ? (specK - 1) : 0;
    return std::min(maxDrafts, std::min(remGen, remCtx));
}

/// @brief Feeds post-thinking events into a JSON grammar constraint (`REQ-009`).
/// @param[in,out] constraint Optional active grammar constraint.
/// @param[in,out] active Whether constraint feeding is active.
/// @param[in] thinkingEnded Whether `</think>` has been observed.
/// @param[in] rawPiece Raw decoded token text.
/// @param[in] events Emitted thinking parser events.
/// @throws std::bad_alloc if constraint buffers grow.
/// @satisfies REQ-015-02
inline void feedJsonConstraintEvents(
    std::optional<json::JsonConstraint>& constraint,
    bool& active,
    bool thinkingEnded,
    std::string_view rawPiece,
    const std::vector<herald::types::TokenEvent>& events)
{
    if (!constraint) {
        return;
    }
    if (active) {
        (void)constraint->feed(rawPiece);
        return;
    }
    if (!thinkingEnded) {
        return;
    }
    active = true;
    for (const herald::types::TokenEvent& tev : events) {
        if (!tev.isReasoning && !tev.text.empty()) {
            (void)constraint->feed(tev.text);
        }
    }
}

/// @brief Selected decode loop strategy for `generateStreaming` (`REQ-009`).
/// @satisfies REQ-020-01
enum class DecodeMode : std::uint8_t {
    Standard,
    Mtp,
    Draftless
};

/// @brief Chooses the decode strategy from runner and request state (`REQ-009`).
/// @param[in] mtpLoaded `true` when MTP head weights are loaded.
/// @param[in] hasConstraint `true` when JSON constraint decoding is active.
/// @param[in] maxGen Maximum generation length.
/// @param[in] draftlessEnabled `true` when draftless speculation is enabled for this request.
/// @return Selected `DecodeMode`.
/// @throws None (noexcept).
/// @satisfies REQ-024-07
[[nodiscard]] inline DecodeMode selectDecodeMode(bool mtpLoaded, bool hasConstraint, std::uint64_t maxGen, bool draftlessEnabled) noexcept
{
    if (mtpLoaded && !hasConstraint && (maxGen > 0)) {
        return DecodeMode::Mtp;
    }
    if (draftlessEnabled && (maxGen > 1)) {
        return DecodeMode::Draftless;
    }
    return DecodeMode::Standard;
}

/// @brief Returns `a` when `cond` is `true`, otherwise `b` (`REQ-009`).
/// @param[in] cond Selection predicate.
/// @param[in] a Value when `true`.
/// @param[in] b Value when `false`.
/// @return Selected `BufferId`.
/// @throws None (noexcept).
/// @satisfies REQ-024-06
[[nodiscard]] inline compute::BufferId pickBufferId(bool cond, compute::BufferId a, compute::BufferId b) noexcept
{
    return cond ? a : b;
}

/// @brief Returns `true` when either boolean flag is set (`REQ-009`).
/// @param[in] a First flag.
/// @param[in] b Second flag.
/// @return Logical disjunction.
/// @throws None (noexcept).
/// @satisfies REQ-024-07
[[nodiscard]] inline bool eitherFlag(bool a, bool b) noexcept
{
    return a || b;
}

/// @brief Precomputed constraint mask state for host-side vocabulary filtering (`REQ-009`).
/// @satisfies REQ-015-02
struct HostConstraintState {
    std::array<std::uint64_t, 4> mask { }; ///< Allowed first-byte bitmask.
    bool canStop { false }; ///< `true` when the constraint accepts completion.
};

/// @brief Builds `HostConstraintState` from an optional constraint pointer (`REQ-009`).
/// @param[in] constraint Optional JSON grammar constraint.
/// @return Populated `HostConstraintState`.
/// @throws None (noexcept).
/// @satisfies REQ-015-02
[[nodiscard]] inline HostConstraintState buildHostConstraintState(const json::JsonConstraint* constraint) noexcept
{
    if (!(constraint != nullptr)) {
        return HostConstraintState { };
    }
    return HostConstraintState { .mask = constraint->allowedFirstBytes(), .canStop = constraint->isComplete() };
}

/// @brief Returns `true` when host-side logit penalties must be applied (`REQ-009`).
/// @param[in] penaltiesApplied `true` if penalties already ran on-device.
/// @param[in] hasRepPenalty `true` when repetition penalty is active.
/// @param[in] hasPenalty `true` when presence penalty is active.
/// @return `true` when host penalty application is required.
/// @throws None (noexcept).
/// @satisfies REQ-024-04
[[nodiscard]] inline bool needsHostPenalty(bool penaltiesApplied, bool hasRepPenalty, bool hasPenalty) noexcept
{
    return !penaltiesApplied && (hasRepPenalty || hasPenalty);
}

/// @brief Derived sampling flags and candidate cap for `extractPenalizedCandidates` (`REQ-009`).
/// @satisfies REQ-024-04
struct CandidateQueryFlags {
    std::size_t targetCap { 1 }; ///< Maximum retained candidates.
    bool hasPenalty { false }; ///< Presence penalty active.
    bool hasRepPenalty { false }; ///< Repetition penalty active.
    bool isGreedy { true }; ///< Greedy decoding active.
};

/// @brief Requested token sampling parameters.
/// @satisfies REQ-024-04
struct RawPenaltyConfig {
    double temperature { 0.0 }; ///< Sampling temperature.
    double presencePenalty { 0.0 }; ///< Presence penalty.
    double repetitionPenalty { 1.0 }; ///< Repetition penalty.
    std::optional<std::size_t> topK { std::nullopt }; ///< Optional candidate limit.
};

/// @brief Computes derived candidate query flags from request parameters (`REQ-009`).
/// @param[in] raw Sampling parameters.
/// @param[in] hasAnySeen Whether token history exists.
/// @param[in] vocabSize Vocabulary size.
/// @return Populated `CandidateQueryFlags`.
/// @throws None (noexcept).
/// @satisfies REQ-024-04
[[nodiscard]] inline CandidateQueryFlags buildCandidateQueryFlags(
    const RawPenaltyConfig& raw,
    bool hasAnySeen,
    std::size_t vocabSize) noexcept
{
    const bool isGreedy         = (raw.temperature <= 1e-6);
    const std::size_t targetCap = isGreedy ? 1U : std::min<std::size_t>(vocabSize, raw.topK.value_or(256U));
    return CandidateQueryFlags {
        .targetCap     = targetCap,
        .hasPenalty    = hasAnySeen && (std::abs(raw.presencePenalty) > 1e-6),
        .hasRepPenalty = hasAnySeen && (std::abs(raw.repetitionPenalty - 1.0) > 1e-6),
        .isGreedy      = isGreedy
    };
}

/// @brief Checks whether a verify step matches the draft proposal (`REQ-009`).
/// @param[in] step Current verify index.
/// @param[in] draftCount Number of draft tokens.
/// @param[in] sampledId Verified target token ID.
/// @param[in] proposal Draft token sequence.
/// @return `true` when this draft token is accepted.
/// @throws None (noexcept).
/// @satisfies REQ-024-05
[[nodiscard]] inline bool isVerifiedDraftMatch(
    std::size_t step,
    std::size_t draftCount,
    std::uint32_t sampledId,
    const std::vector<std::uint32_t>& proposal) noexcept
{
    return (step < draftCount) && (sampledId == proposal[step]);
}

/// @brief Checks whether the draftless loop can execute another step (`REQ-009`).
/// @param[in] stopLoop Loop termination flag.
/// @param[in] completionTokens Tokens emitted so far.
/// @param[in] maxGen Maximum generation length.
/// @param[in] pos Current KV position.
/// @param[in] maxContext Context window limit.
/// @return `true` when another step is permitted.
/// @throws None (noexcept).
/// @satisfies REQ-024-07
[[nodiscard]] inline bool canRunLoopStep(
    bool stopLoop,
    std::uint64_t completionTokens,
    std::uint64_t maxGen,
    std::size_t pos,
    std::size_t maxContext) noexcept
{
    return !stopLoop && (completionTokens < maxGen) && (pos < maxContext);
}

/// @brief Proposes draftless tokens only when `kReq > 0` (`REQ-009`).
/// @param[in,out] proposer Active n-gram proposer.
/// @param[in] kReq Requested draft count.
/// @return Proposed token vector (empty if `kReq == 0`).
/// @throws std::bad_alloc if vector growth fails.
/// @satisfies REQ-024-05
[[nodiscard]] inline std::vector<std::uint32_t> proposeIfPositive(speculative::NgramProposer& proposer, std::size_t kReq)
{
    return (kReq > 0) ? proposer.propose(kReq) : std::vector<std::uint32_t> { };
}

/// @brief Copies pending MTP hidden states to `dst` when tokens remain (`REQ-009`).
/// @param[in,out] backend Compute backend.
/// @param[in] hasPending `true` when `pendingTokens` is non-empty.
/// @param[in] dst Destination buffer.
/// @param[in] src Source buffer.
/// @param[in] bytes Byte count to copy.
/// @return `true` when skipped or copy succeeds.
/// @throws None (noexcept).
/// @satisfies REQ-024-05
[[nodiscard]] inline bool syncMtpHiddenIfPending(
    compute::Backend& backend,
    bool hasPending,
    compute::BufferId dst,
    compute::BufferId src,
    std::size_t bytes) noexcept
{
    return !hasPending || backend.copyBuffer(dst, src, bytes).has_value();
}

/// @brief Updates draftless speculation counters after verification (`REQ-009`, `REQ-018-04`).
/// @param[in] prev Previous stats record.
/// @param[in,out] proposer N-gram proposer receiving acceptance feedback.
/// @param[in] proposed Count of proposed drafts.
/// @param[in] accepted Count of accepted drafts.
/// @return Pair of updated stats record and examined draft count.
/// @throws None (noexcept).
/// @satisfies REQ-024-05
[[nodiscard]] inline std::pair<speculative::ProposerStats, std::size_t> recordProposerStats(
    const speculative::ProposerStats& prev,
    speculative::NgramProposer& proposer,
    std::size_t proposed,
    std::size_t accepted) noexcept
{
    const std::size_t examined = std::min(accepted + 1, proposed);
    proposer.recordAccept(accepted, examined);
    speculative::ProposerStats next = prev;
    next.proposed += proposed;
    next.accepted += accepted;
    next.examined += examined;
    return { next, examined };
}

/// @brief Filters `items` in-place keeping at most `cap` items satisfying `pred` (`REQ-009`).
/// @tparam T Element type.
/// @tparam Pred Callable accepting `const T&` and returning `bool`.
/// @param[in,out] items Candidate vector to filter in-place.
/// @param[in] cap Maximum items to keep.
/// @param[in] pred Acceptance predicate.
/// @return `true` if at least one item remains.
/// @throws None (noexcept if `pred` does not throw).
/// @satisfies REQ-024-03
template <typename T, typename Pred>
[[nodiscard]] inline bool filterVectorInPlace(std::vector<T>& items, std::size_t cap, Pred&& pred) noexcept
{
    std::size_t writeIdx = 0;
    for (std::size_t readIdx = 0; (readIdx < items.size()) && (writeIdx < cap); ++readIdx) {
        if (pred(items[readIdx])) {
            items[writeIdx++] = items[readIdx];
        }
    }
    items.resize(writeIdx);
    return writeIdx > 0;
}

/// @brief Returns `true` when either seen token container is non-empty (`REQ-009`).
/// @param[in] seenTokens Distinct emitted token set.
/// @param[in] extraSeen Extra draft token IDs.
/// @return Logical disjunction of non-emptiness.
/// @throws None (noexcept).
/// @satisfies REQ-024-04
[[nodiscard]] inline bool hasAnySeenToken(
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen) noexcept
{
    return !seenTokens.empty() || !extraSeen.empty();
}

/// @brief Returns `true` when device-side penalty kernels should run (`REQ-009`).
/// @param[in] hasConstraint `true` when JSON constraint decoding is active.
/// @param[in] hasPenalty `true` when presence penalty is active.
/// @param[in] hasRepPenalty `true` when repetition penalty is active.
/// @return `true` when unconstrained penalties are requested.
/// @throws None (noexcept).
/// @satisfies REQ-024-04
[[nodiscard]] inline bool shouldApplyDevicePenalties(bool hasConstraint, bool hasPenalty, bool hasRepPenalty) noexcept
{
    return !hasConstraint && (hasPenalty || hasRepPenalty);
}

/// @brief Packs `[t0, proposal...]` into a fixed verification token buffer (`REQ-009`).
/// @tparam N Maximum buffer size.
/// @param[in] t0 Root verified token ID.
/// @param[in] proposal Proposed draft tokens.
/// @return Populated fixed-size array.
/// @throws None (noexcept).
/// @satisfies REQ-024-05
template <std::size_t N>
[[nodiscard]] inline std::array<std::uint32_t, N> buildVerifyTokenArray(
    std::uint32_t t0,
    const std::vector<std::uint32_t>& proposal) noexcept
{
    std::array<std::uint32_t, N> verifyIds { };
    verifyIds[0] = t0;
    std::copy_n(proposal.data(), proposal.size(), verifyIds.data() + 1);
    return verifyIds;
}

/// @brief Observes accepted draft tokens into the proposer when non-zero (`REQ-009`).
/// @param[in,out] proposer Active n-gram proposer.
/// @param[in] proposal Draft token sequence.
/// @param[in] accepted Count of accepted tokens.
/// @throws None (noexcept).
/// @satisfies REQ-024-05
inline void observeAcceptedDrafts(
    speculative::NgramProposer& proposer,
    const std::vector<std::uint32_t>& proposal,
    std::size_t accepted) noexcept
{
    if (accepted > 0) {
        proposer.observe(std::span<const std::uint32_t>(proposal.data(), accepted));
    }
}

/// @brief Returns `true` when a prompt token length falls outside the context window (`REQ-009`).
/// @param[in] promptSize Prompt token count.
/// @param[in] maxContext Configured context window size.
/// @return `true` when the prompt is empty or meets/exceeds `maxContext`.
/// @throws None (noexcept).
/// @satisfies REQ-024-06
[[nodiscard]] inline bool isPromptLengthInvalid(std::size_t promptSize, std::size_t maxContext) noexcept
{
    return (promptSize == 0) || (promptSize >= maxContext);
}

} // namespace herald::runner
