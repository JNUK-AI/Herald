#pragma once

#include "compute/Backend.hpp"
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "herald/types/ToolCalling.hpp"
#include "speculative/NgramProposer.hpp"
#include "tokenizer/BpeTokenizer.hpp"
#include "json/Constraint.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace herald::runner {

/// @brief Architectural hyperparameters parsed from a Qwen3.5 GGUF v3 header (`REQ-009`).
/// @satisfies REQ-009
struct Qwen35Config {
    std::uint32_t numLayers { 0 }; ///< Active trunk decoder blocks (excludes MTP/NextN tail layers).
    std::uint32_t numMtpLayers { 0 }; ///< Multi-Token Prediction auxiliary layers (`qwen35.nextn_predict_layers`).
    std::uint32_t hiddenDim { 0 }; ///< Residual stream width (`qwen35.embedding_length`).
    std::uint32_t ffnDim { 0 }; ///< SwiGLU intermediate width (`qwen35.feed_forward_length`).
    std::uint32_t numQHeads { 0 }; ///< Full-attention query head count (`qwen35.attention.head_count`).
    std::uint32_t numKVHeads { 0 }; ///< Full-attention key/value head count (`qwen35.attention.head_count_kv`).
    std::uint32_t headDim { 0 }; ///< Full-attention per-head width (`qwen35.attention.key_length`).
    std::uint32_t ropeDim { 0 }; ///< Leading rotated dimensions per head (`qwen35.rope.dimension_count`).
    float ropeFreqBase { 10000000.0F }; ///< RoPE frequency base (`qwen35.rope.freq_base`).
    float rmsEps { 1e-6F }; ///< RMSNorm / L2Norm stability epsilon (`qwen35.attention.layer_norm_rms_epsilon`).
    std::uint32_t fullAttnInterval { 4 }; ///< Interval placing full GQA layers (`(l + 1) % interval == 0`).
    std::uint32_t ssmConvKernel { 4 }; ///< Causal depthwise conv1d kernel size (`qwen35.ssm.conv_kernel`).
    std::uint32_t ssmStateSize { 128 }; ///< Per-head DeltaNet state dimension (`qwen35.ssm.state_size`).
    std::uint32_t ssmGroupCount { 16 }; ///< DeltaNet key/query head count (`qwen35.ssm.group_count`).
    std::uint32_t ssmTimeStepRank { 32 }; ///< DeltaNet value/state head count (`qwen35.ssm.time_step_rank`).
    std::uint32_t ssmInnerSize { 4096 }; ///< DeltaNet inner value width (`qwen35.ssm.inner_size`).
    std::uint32_t vocabSize { 0 }; ///< Vocabulary row count derived from `token_embd.weight`.
    std::uint32_t contextLength { 0 }; ///< Native training context length from GGUF metadata (`0` if unspecified).
};

/// @brief Runtime options configuring `Qwen35ModelRunner` (`REQ-005-03`, `REQ-006-01`, `REQ-008`, `REQ-009`).
/// @satisfies REQ-009
struct Qwen35RunnerOptions {
    std::size_t maxConcurrent { 1 }; ///< Maximum simultaneous requests (`429` bound).
    std::size_t maxQueued { 8 }; ///< Maximum queued waiters before immediate `429` (`REQ-014-02`).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum FIFO queue wait time in milliseconds (`REQ-014-02`).
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache sequence length allocated per full-attn layer.
    std::size_t defaultMaxTokens { 16384 }; ///< Default completion token cap when `max_tokens` is omitted (`0` = remaining context, `REQ-019-02`).
    bool enableThinking { false }; ///< Leaves `<think>\n` open when `true`; closes empty block when `false`.
    bool enableMtp { true }; ///< Enables Multi-Token Prediction speculative decoding when weights exist (`REQ-009`).
    std::size_t mtpDraftTokens { 2 }; ///< Speculative tokens drafted per verification step (`[1, 3]`).
    speculative::NgramConfig specConfig { }; ///< Optional draftless SAM/PLD or n-gram speculative decoding (`REQ-020-01`).
    std::size_t prefixCacheSlots { 4 }; ///< Maximum cached prefix snapshots (`0` disables prefix caching).
    herald::types::PrefixCachePrecision prefixCachePrecision { herald::types::PrefixCachePrecision::F16 }; ///< Quantization format for cached prefix snapshots.
    compute::KvCacheType kvCacheType { compute::KvCacheType::F16 }; ///< Active on-device KV cache storage format (`F16`, `Q8_0`, `Q4_0`, `F32`).
    std::optional<std::uint64_t> seed { std::nullopt }; ///< Optional deterministic PRNG seed for sampling.
};

/// @brief Diagnostics summarizing host prefix state cache usage and reuse (`REQ-009`).
/// @satisfies REQ-018-04
struct PrefixCacheStats {
    std::uint64_t hits { 0 }; ///< Number of requests that restored a cached prefix snapshot.
    std::uint64_t misses { 0 }; ///< Number of requests that prefilled cold from token 0.
    std::uint64_t tokensReused { 0 }; ///< Cumulative prompt tokens skipped via prefix cache hits.
    std::size_t cachedEntries { 0 }; ///< Number of snapshots currently resident in host RAM.
    std::size_t cachedBytes { 0 }; ///< Total packed byte footprint of resident snapshots.
};

/// @brief Host and device storage for Qwen3.5 inference (REQ-009).
/// @satisfies REQ-009
class Qwen35State {
protected:
    /// @brief Uploaded weight tensor descriptor bound to a backend buffer handle.
    /// @satisfies REQ-009
    struct WeightTensor {
        compute::BufferId id { compute::invalidBufferId }; ///< Allocated backend buffer handle.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Storage format (`F32`, `Q4_K`, `Q5_K`, `Q6_K`).
        std::size_t rows { 0 }; ///< Matrix row count (output dimension).
        std::size_t cols { 0 }; ///< Matrix column count (input dimension).
    };

    /// @brief Weights and mutable state buffers for one trunk decoder layer (`0..numLayers-1`).
    /// @satisfies REQ-009
    struct LayerData {
        bool isRecurrent { false }; ///< `true` for Gated DeltaNet; `false` for full GQA attention.
        WeightTensor attnNorm; ///< Pre-attention RMSNorm weights `[hiddenDim]`.
        WeightTensor postAttnNorm; ///< Pre-FFN RMSNorm weights `[hiddenDim]`.
        WeightTensor ffnGate; ///< SwiGLU gate projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnUp; ///< SwiGLU up projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnDown; ///< SwiGLU down projection `[hiddenDim, ffnDim]`.

        // Gated DeltaNet tensors (populated when `isRecurrent == true`).
        WeightTensor attnQkv; ///< Fused QKV projection `[convDim, hiddenDim]`.
        WeightTensor attnGate; ///< Output gate projection `[innerSize, hiddenDim]`.
        WeightTensor ssmAlpha; ///< Decay gate projection `[timeStepRank, hiddenDim]`.
        WeightTensor ssmBeta; ///< Update step projection `[timeStepRank, hiddenDim]`.
        WeightTensor ssmConv1d; ///< Causal conv1d weights `[convDim, convKernel]`.
        WeightTensor ssmDtBias; ///< Time-step bias `[timeStepRank]`.
        WeightTensor ssmA; ///< `-exp(A_log)` factors `[timeStepRank]`.
        WeightTensor ssmNorm; ///< Per-head DeltaNet output RMSNorm `[stateSize]`.
        WeightTensor ssmOut; ///< DeltaNet output projection `[hiddenDim, innerSize]`.
        compute::BufferId convState { compute::invalidBufferId }; ///< Mutable on-device conv1d rolling window `[convDim * (convKernel - 1)]`.
        compute::BufferId ssmState { compute::invalidBufferId }; ///< Mutable on-device recurrent state `[timeStepRank * stateSize * stateSize]`.
        std::array<compute::BufferId, 3> convStateSnaps { compute::invalidBufferId, compute::invalidBufferId, compute::invalidBufferId }; ///< MTP rollback snapshots for `convState`.
        std::array<compute::BufferId, 3> ssmStateSnaps { compute::invalidBufferId, compute::invalidBufferId, compute::invalidBufferId }; ///< MTP rollback snapshots for `ssmState`.

        // Full GQA gated attention tensors (populated when `isRecurrent == false`).
        WeightTensor attnQ; ///< Double-width interleaved Q+gate projection `[numQHeads * headDim * 2, hiddenDim]`.
        WeightTensor attnK; ///< Key projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnV; ///< Value projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnQNorm; ///< Per-head query RMSNorm `[headDim]`.
        WeightTensor attnKNorm; ///< Per-head key RMSNorm `[headDim]`.
        WeightTensor attnOutput; ///< Attention output projection `[hiddenDim, numQHeads * headDim]`.
        compute::BufferId kCache { compute::invalidBufferId }; ///< KV cache keys `[maxContextTokens, numKVHeads, headDim]`.
        compute::BufferId vCache { compute::invalidBufferId }; ///< KV cache values `[maxContextTokens, numKVHeads, headDim]`.
    };

    /// @brief Weights and KV cache for the Qwen3.5 NextN/MTP speculative draft layer (`blk.<numLayers>`, `REQ-009`).
    /// @satisfies REQ-009
    struct MtpLayerData {
        bool loaded { false }; ///< `true` when MTP tensors and caches are initialized.
        WeightTensor enorm; ///< Pre-projection embedding RMSNorm `[hiddenDim]`.
        WeightTensor hnorm; ///< Pre-projection hidden-state RMSNorm `[hiddenDim]`.
        WeightTensor ehProj; ///< Fusion projection `[hiddenDim, 2 * hiddenDim]` (`Q8_0` on Qwen3.5-4B).
        WeightTensor sharedHeadNorm; ///< Final RMSNorm before tied LM head `[hiddenDim]`.
        WeightTensor attnNorm; ///< Pre-attention RMSNorm `[hiddenDim]`.
        WeightTensor attnQ; ///< Interleaved Q+gate projection `[numQHeads * headDim * 2, hiddenDim]`.
        WeightTensor attnK; ///< Key projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnV; ///< Value projection `[numKVHeads * headDim, hiddenDim]`.
        WeightTensor attnQNorm; ///< Per-head query RMSNorm `[headDim]`.
        WeightTensor attnKNorm; ///< Per-head key RMSNorm `[headDim]`.
        WeightTensor attnOutput; ///< Attention output projection `[hiddenDim, numQHeads * headDim]`.
        WeightTensor postAttnNorm; ///< Pre-FFN RMSNorm `[hiddenDim]`.
        WeightTensor ffnGate; ///< SwiGLU gate projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnUp; ///< SwiGLU up projection `[ffnDim, hiddenDim]`.
        WeightTensor ffnDown; ///< SwiGLU down projection `[hiddenDim, ffnDim]`.
        compute::BufferId kCache { compute::invalidBufferId }; ///< MTP KV cache keys `[maxContextTokens, numKVHeads, headDim]`.
        compute::BufferId vCache { compute::invalidBufferId }; ///< MTP KV cache values `[maxContextTokens, numKVHeads, headDim]`.
    };

    /// @brief Bundled trunk layer tensor dimensions (`REQ-009`).
    /// @satisfies REQ-009
    struct LayerDims {
        std::size_t convDim { 0 }; ///< DeltaNet conv1d width.
        std::size_t valDim { 0 }; ///< DeltaNet inner value width.
        std::size_t qFullDim { 0 }; ///< Full-attn interleaved Q+gate width.
        std::size_t qDim { 0 }; ///< Full-attn query width.
        std::size_t kvDim { 0 }; ///< Full-attn key/value width.
        std::size_t kvRowBytes { 0 }; ///< Encoded byte width per KV row.
    };

    /// @brief Per-request sampling hyperparameters derived from `ChatCompletionRequest` (`REQ-004-01`, `REQ-009`).
    /// @satisfies REQ-015-02
    struct SamplingParams {
        double temperature { 0.0 }; ///< Sampling temperature (`0.0` = greedy argmax).
        double topP { 1.0 }; ///< Nucleus probability threshold in `[0.0, 1.0]`.
        double minP { 0.0 }; ///< Minimum relative probability threshold in `[0.0, 1.0]`.
        std::optional<std::uint64_t> topK { }; ///< Optional top-K candidate cap (`>= 1`).
        double presencePenalty { 0.0 }; ///< Optional additive presence penalty in `[-2.0, 2.0]`.
        double repetitionPenalty { 1.0 }; ///< Multiplicative repetition penalty in `[0.01, 10.0]`.
    };

    /// @brief Ranked candidate logit pair retained during sampling (`REQ-009`).
    /// @satisfies REQ-015-02
    struct SampleCandidate {
        float logit { 0.0F }; ///< Penalized or raw logit value for token `id`.
        std::uint32_t id { 0 }; ///< Vocabulary token index.
    };

    /// @brief Bundled candidate selection context (`REQ-009`, `REQ-015-02`).
    /// @satisfies REQ-015-02
    struct CandidateSelectCtx {
        const SamplingParams* params { nullptr }; ///< Active sampling parameters.
        const std::unordered_set<std::uint32_t>* seenTokens { nullptr }; ///< Emitted token set.
        std::span<const std::uint32_t> extraSeen { }; ///< Speculative draft prefix.
        const json::JsonConstraint* constraint { nullptr }; ///< Optional JSON constraint.
        std::size_t targetCap { 1 }; ///< Candidate retention limit.
        bool hasPenalty { false }; ///< Presence penalty active.
        bool hasRepPenalty { false }; ///< Repetition penalty active.
        bool isGreedy { true }; ///< Greedy decoding active.
        bool penaltiesApplied { false }; ///< On-device penalties already applied.
    };

    /// @brief Mutable state carried across helper stages of `generateStreaming()` (`REQ-009`).
    /// @satisfies REQ-005-03
    struct GenerateCtx {
        const herald::types::ChatCompletionRequest* request { nullptr }; ///< Active request.
        const ModelRunner::TokenCallback* onToken { nullptr }; ///< Optional streaming callback.
        std::vector<std::uint32_t> promptIds; ///< Tokenised prompt IDs.
        std::size_t pos { 0 }; ///< Active KV sequence position.
        std::size_t mtpPos { 0 }; ///< Active MTP KV cache position.
        std::uint64_t cachedPromptTokens { 0 }; ///< Reused prefix token count.
        std::uint64_t prefillUs { 0 }; ///< Measured prefill latency in microseconds.
        std::uint64_t maxGen { 0 }; ///< Maximum completion tokens.
        std::uint64_t completionTokens { 0 }; ///< Generated tokens emitted so far.
        SamplingParams sampling { }; ///< Active sampling hyperparameters.
        SamplingParams greedySampling { }; ///< Greedy counterpart for draft verification.
        bool isGreedy { true }; ///< `true` when temperature <= `1e-6`.
        std::unordered_set<std::uint32_t> seenTokens; ///< Distinct emitted tokens.
        std::mt19937_64 rng; ///< Per-request PRNG.
        std::string accumulated; ///< Accumulated text for stop sequence matching.
        herald::types::FinishReason reason { herald::types::FinishReason::Length }; ///< Active finish reason.
        bool cancelled { false }; ///< Set when `onToken` returns `false`.
        bool stopLoop { false }; ///< Set on stop token, stop sequence, or cancellation.
        bool emittedStreamEvent { false }; ///< `true` once at least one SSE token event was emitted.
        std::size_t silentBufferedTokens { 0 }; ///< Consecutive decoded tokens producing zero wire events (`REQ-003-03`).
        bool constraintActive { false }; ///< `true` once thinking ends or is disabled.
        std::optional<herald::types::StreamingToolCallParser> toolParser; ///< Optional tool-call XML parser.
        std::optional<json::JsonConstraint> jsonConstraint; ///< Optional JSON Schema constraint.
        herald::types::StreamingThinkingParser thinkingParser { false }; ///< Reasoning tag parser.
        std::optional<std::chrono::steady_clock::time_point> decodeStart; ///< Start of decode clock.
    };

    /// @brief Alias for normalized `(tokenId, probability)` candidate distributions (`REQ-009`).
    using TokenProbList = std::vector<std::pair<std::uint32_t, double>>;

    /// @brief Alias for up to three drafted speculative token IDs (`REQ-009`).
    using DraftTokenArray = std::array<std::uint32_t, 3>;

    /// @brief Alias for up to three per-draft probability distributions (`REQ-009`).
    using DraftDistArray = std::array<TokenProbList, 3>;

    /// @brief Alias for `(acceptedCount, bonusOrCorrectionToken)` verification result (`REQ-009`).
    using VerifyResult = std::pair<std::size_t, std::uint32_t>;

    WeightTensor m_tokenEmbd; ///< On-device `token_embd.weight` (aliases `m_lmHead` when tied).
    WeightTensor m_lmHead; ///< Explicit `output.weight` or tied `token_embd.weight`.
    WeightTensor m_outputNorm; ///< Final RMSNorm `[hiddenDim]`.
    std::vector<LayerData> m_layers; ///< Trunk decoder layers (`0..numLayers-1`).
    MtpLayerData m_mtp { }; ///< Optional Qwen3.5 NextN/MTP draft layer (`blk.<numLayers>`).
    std::size_t m_mtpDraftCount { 1 }; ///< Active clamped draft count in `[1, maxMtpDrafts]`.
    MtpStats m_lastMtpStats { }; ///< Draft acceptance counters from the last request.

    // Reusable scratch buffers shared across layers during forwardToken().
    compute::BufferId m_bufX { compute::invalidBufferId }; ///< Residual stream `[hiddenDim]`.
    compute::BufferId m_bufNorm { compute::invalidBufferId }; ///< Normalized hidden state `[hiddenDim]`.
    compute::BufferId m_bufProj { compute::invalidBufferId }; ///< Layer output projection `[hiddenDim]`.
    compute::BufferId m_bufFfnGate { compute::invalidBufferId }; ///< FFN gate `[ffnDim]`.
    compute::BufferId m_bufFfnUp { compute::invalidBufferId }; ///< FFN up `[ffnDim]`.
    compute::BufferId m_bufQkv { compute::invalidBufferId }; ///< DeltaNet QKV projection `[convDim]`.
    compute::BufferId m_bufConvOut { compute::invalidBufferId }; ///< DeltaNet conv1d+SiLU output `[convDim]`.
    compute::BufferId m_bufZGate { compute::invalidBufferId }; ///< DeltaNet output gate `[innerSize]`.
    compute::BufferId m_bufAlpha { compute::invalidBufferId }; ///< DeltaNet alpha `[timeStepRank]`.
    compute::BufferId m_bufBeta { compute::invalidBufferId }; ///< DeltaNet beta `[timeStepRank]`.
    compute::BufferId m_bufDecay { compute::invalidBufferId }; ///< DeltaNet decay `[timeStepRank]`.
    compute::BufferId m_bufGdnQ { compute::invalidBufferId }; ///< Tiled DeltaNet Q `[innerSize]`.
    compute::BufferId m_bufGdnK { compute::invalidBufferId }; ///< Tiled DeltaNet K `[innerSize]`.
    compute::BufferId m_bufGdnV { compute::invalidBufferId }; ///< DeltaNet V `[innerSize]`.
    compute::BufferId m_bufGdnOut { compute::invalidBufferId }; ///< DeltaNet output `[innerSize]`.
    compute::BufferId m_bufQFull { compute::invalidBufferId }; ///< Full-attn double-width Q+gate `[numQHeads * headDim * 2]`.
    compute::BufferId m_bufQ { compute::invalidBufferId }; ///< Full-attn Q `[numQHeads * headDim]`.
    compute::BufferId m_bufQGate { compute::invalidBufferId }; ///< Full-attn output gate `[numQHeads * headDim]`.
    compute::BufferId m_bufK { compute::invalidBufferId }; ///< Full-attn K `[numKVHeads * headDim]`.
    compute::BufferId m_bufV { compute::invalidBufferId }; ///< Full-attn V `[numKVHeads * headDim]`.
    compute::BufferId m_bufAttnOut { compute::invalidBufferId }; ///< Full-attn output `[numQHeads * headDim]`.
    compute::BufferId m_bufLogits { compute::invalidBufferId }; ///< LM head output logits `[vocabSize]`.

    // On-device logit reduction scratch buffers (avoids 1 MB/tok PCIe download).
    compute::BufferId m_bufArgmaxVal { compute::invalidBufferId }; ///< Max logit scalar `[1]`.
    compute::BufferId m_bufArgmaxIdx { compute::invalidBufferId }; ///< Argmax token ID scalar `[1]`.
    compute::BufferId m_bufTopVals { compute::invalidBufferId }; ///< Filtered candidate logits `[512]`.
    compute::BufferId m_bufTopIds { compute::invalidBufferId }; ///< Filtered candidate IDs `[512]`.
    compute::BufferId m_bufTopCount { compute::invalidBufferId }; ///< Filtered match count `[1]`.
    compute::BufferId m_bufSeenTokens { compute::invalidBufferId }; ///< Unique generated token IDs for on-device penalties (`REQ-009`).
    std::size_t m_seenTokensCap { 0 }; ///< Capacity of `m_bufSeenTokens` in `std::uint32_t` entries.

    // Reusable batched prefill scratch buffers (`maxPrefillBatch = 128`).
    static constexpr std::size_t maxPrefillBatch { 128 }; ///< Maximum prompt chunk size for GEMM prefill.
    static constexpr std::size_t maxMtpDrafts { 3 }; ///< Maximum speculative draft tokens per verify step.
    compute::BufferId m_bufTokenIds { compute::invalidBufferId }; ///< Uploaded batch token IDs `[128]`.
    compute::BufferId m_bufBX { compute::invalidBufferId }; ///< Batched residual stream `[B * hiddenDim]`.
    compute::BufferId m_bufBNorm { compute::invalidBufferId }; ///< Batched normalized hidden `[B * hiddenDim]`.
    compute::BufferId m_bufBProj { compute::invalidBufferId }; ///< Batched output projection `[B * hiddenDim]`.
    compute::BufferId m_bufBFfnGate { compute::invalidBufferId }; ///< Batched FFN gate `[B * ffnDim]`.
    compute::BufferId m_bufBFfnUp { compute::invalidBufferId }; ///< Batched FFN up `[B * ffnDim]`.
    compute::BufferId m_bufBQkv { compute::invalidBufferId }; ///< Batched DeltaNet QKV `[B * convDim]`.
    compute::BufferId m_bufBConvOut { compute::invalidBufferId }; ///< Batched DeltaNet conv1d output `[B * convDim]`.
    compute::BufferId m_bufBZGate { compute::invalidBufferId }; ///< Batched DeltaNet output gate `[B * innerSize]`.
    compute::BufferId m_bufBAlpha { compute::invalidBufferId }; ///< Batched DeltaNet alpha `[B * timeStepRank]`.
    compute::BufferId m_bufBBeta { compute::invalidBufferId }; ///< Batched DeltaNet beta `[B * timeStepRank]`.
    compute::BufferId m_bufBDecay { compute::invalidBufferId }; ///< Batched DeltaNet decay `[B * timeStepRank]`.
    compute::BufferId m_bufBGdnQ { compute::invalidBufferId }; ///< Batched tiled DeltaNet Q `[B * innerSize]`.
    compute::BufferId m_bufBGdnK { compute::invalidBufferId }; ///< Batched tiled DeltaNet K `[B * innerSize]`.
    compute::BufferId m_bufBGdnV { compute::invalidBufferId }; ///< Batched DeltaNet V `[B * innerSize]`.
    compute::BufferId m_bufBGdnOut { compute::invalidBufferId }; ///< Batched DeltaNet output `[B * innerSize]`.
    compute::BufferId m_bufBQFull { compute::invalidBufferId }; ///< Batched full-attn Q+gate `[B * numQHeads * headDim * 2]`.
    compute::BufferId m_bufBQ { compute::invalidBufferId }; ///< Batched full-attn Q `[B * numQHeads * headDim]`.
    compute::BufferId m_bufBQGate { compute::invalidBufferId }; ///< Batched full-attn gate `[B * numQHeads * headDim]`.
    compute::BufferId m_bufBK { compute::invalidBufferId }; ///< Batched full-attn K `[B * numKVHeads * headDim]`.
    compute::BufferId m_bufBV { compute::invalidBufferId }; ///< Batched full-attn V `[B * numKVHeads * headDim]`.
    compute::BufferId m_bufBAttnOut { compute::invalidBufferId }; ///< Batched full-attn output `[B * numQHeads * headDim]`.

    /// @brief Host-packed tensor payload stored inside a `PrefixSnapshot` (`REQ-009`, `GGUF-003`).
    /// @satisfies REQ-009
    struct PackedTensor {
        std::size_t elementCount { 0 }; ///< Logical float count before tail zero-padding.
        std::vector<std::byte> bytes; ///< Packed bytes encoded with `m_options.prefixCachePrecision`.
    };

    /// @brief Complete host snapshot of trunk recurrent, KV, and optional MTP state after a prompt prefix (`REQ-009`).
    /// @satisfies REQ-018-04
    struct PrefixSnapshot {
        std::vector<std::uint32_t> tokens; ///< Exact prompt token prefix corresponding to this snapshot.
        std::uint64_t lastUsedTick { 0 }; ///< Monotonic LRU access tick.
        std::vector<PackedTensor> convStates; ///< Packed `convState` per recurrent layer.
        std::vector<PackedTensor> ssmStates; ///< Packed `ssmState` per recurrent layer.
        std::vector<PackedTensor> kCaches; ///< Packed `kCache[0..S)` per full-attention layer.
        std::vector<PackedTensor> vCaches; ///< Packed `vCache[0..S)` per full-attention layer.
        PackedTensor mtpKCache; ///< Packed `m_mtp.kCache[0..S-1)` when MTP is loaded.
        PackedTensor mtpVCache; ///< Packed `m_mtp.vCache[0..S-1)` when MTP is loaded.
        PackedTensor mtpLastHidden; ///< Packed `m_bufMtpLastHidden` (`h_{S-1}`) when MTP is loaded.
        std::size_t totalBytes { 0 }; ///< Sum of packed tensor byte sizes.
    };

    std::vector<PrefixSnapshot> m_prefixCache; ///< Bounded LRU cache of host-packed prefix snapshots.
    std::uint64_t m_prefixCacheTick { 0 }; ///< Monotonic LRU counter.
    PrefixCacheStats m_prefixCacheStats { }; ///< Cumulative cache hit/miss and footprint stats.

    std::atomic<std::uint64_t> m_prefixCacheHitsAtomic { 0 }; ///< Lock-free prefix hit counter (`REQ-018-04`).
    std::atomic<std::uint64_t> m_prefixCacheMissesAtomic { 0 }; ///< Lock-free prefix miss counter (`REQ-018-04`).
    std::atomic<std::uint64_t> m_prefixCacheTokensReusedAtomic { 0 }; ///< Lock-free reused token counter (`REQ-018-04`).
    std::atomic<std::size_t> m_prefixCacheEntriesAtomic { 0 }; ///< Lock-free cache entry gauge (`REQ-018-04`).
    std::atomic<std::size_t> m_prefixCacheBytesAtomic { 0 }; ///< Lock-free cache byte gauge (`REQ-018-04`).
    std::atomic<std::uint64_t> m_mtpDraftsProposedTotal { 0 }; ///< Lock-free cumulative MTP proposed drafts (`REQ-018-04`).
    std::atomic<std::uint64_t> m_mtpDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative MTP accepted drafts (`REQ-018-04`).
    speculative::ProposerStats m_lastSpecStats { }; ///< Draftless speculative counters from the last request (`REQ-020-01`).
    std::atomic<std::uint64_t> m_specDraftsProposedTotal { 0 }; ///< Lock-free cumulative draftless proposed drafts (`REQ-018-04`, `REQ-020-01`).
    std::atomic<std::uint64_t> m_specDraftsAcceptedTotal { 0 }; ///< Lock-free cumulative draftless accepted drafts (`REQ-018-04`, `REQ-020-01`).
    std::atomic<std::uint64_t> m_specDraftsExaminedTotal { 0 }; ///< Lock-free cumulative draftless examined drafts (`REQ-018-04`, `REQ-020-01`).
    std::atomic<std::uint64_t> m_nextToolCallBatchId { 0 }; ///< Monotonic counter ensuring unique multi-turn tool call IDs (`REQ-013-04`).
    std::atomic<bool> m_shutdownRequested { false }; ///< Cooperative cancellation flag raised on server shutdown (`REQ-014-03`).

    std::vector<std::string> m_vocabPieces; ///< Lazily decoded raw byte strings per token ID (`REQ-015-02`).
    std::vector<std::uint8_t> m_vocabFlags; ///< Per-token flags: bit 0 = stop token, bit 1 = special/control (`REQ-015-02`).
    std::optional<std::uint32_t> m_thinkCloseTokenId { }; ///< Cached token ID for `</think>` (`REQ-015-02`).

    // Optional MTP speculative decoding scratch buffers (`m_mtp.loaded == true`).
    compute::BufferId m_bufMtpLastHidden { compute::invalidBufferId }; ///< Saved last trunk hidden state across prefill chunks `[hiddenDim]`.
    compute::BufferId m_bufMtpHidden { compute::invalidBufferId }; ///< Running MTP hidden state for chained drafts `[hiddenDim]`.
    compute::BufferId m_bufMtpEmb { compute::invalidBufferId }; ///< Single-token MTP embedding scratch `[hiddenDim]`.
    compute::BufferId m_bufMtpConcat { compute::invalidBufferId }; ///< Single-token `[enorm(e), hnorm(h)]` `[2 * hiddenDim]`.
    compute::BufferId m_bufMtpBEmb { compute::invalidBufferId }; ///< Batched MTP embedding scratch `[B * hiddenDim]`.
    compute::BufferId m_bufMtpBConcat { compute::invalidBufferId }; ///< Batched `[enorm(e), hnorm(h)]` `[B * 2 * hiddenDim]`.
    compute::BufferId m_bufMtpBH { compute::invalidBufferId }; ///< Pending teacher-forced trunk hidden states `[(maxMtpDrafts + 2) * hiddenDim]`.
    compute::BufferId m_bufVerifyLogits { compute::invalidBufferId }; ///< Verification logits `[(maxMtpDrafts + 1) * vocabSize]`.
};

} // namespace herald::runner
