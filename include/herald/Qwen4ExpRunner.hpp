#pragma once

#include "compute/Backend.hpp"
#include "gguf/ShardedFile.hpp"
#include "herald/ModelRunner.hpp"
#include "tokenizer/BpeTokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace Herald {

/// @brief Architectural hyperparameters parsed from a `qwen4exp` GGUF v3 header (`REQ-019`).
struct Qwen4ExpConfig {
    std::uint32_t numLayers { 0 }; ///< Active trunk decoder blocks (excludes MTP/NextN tail layer).
    std::uint32_t numMtpLayers { 0 }; ///< Auxiliary NextN/MTP layers (`qwen4exp.nextn_predict_layers`).
    std::uint32_t hiddenDim { 0 }; ///< Per-stream residual width (`qwen4exp.embedding_length`).
    std::uint32_t hcCount { 0 }; ///< Parallel Hyper-Connection residual streams (`qwen4exp.hyper_connection.count`).
    std::uint32_t hcLowRank { 0 }; ///< Hyper-Connection bottleneck width (`qwen4exp.hyper_connection.low_rank`).
    std::uint32_t numQHeads { 0 }; ///< Full-attention query head count (`qwen4exp.attention.head_count`).
    std::uint32_t numKVHeads { 0 }; ///< Full-attention key/value head count (`qwen4exp.attention.head_count_kv`).
    std::uint32_t headDim { 0 }; ///< Full-attention per-head width (`qwen4exp.attention.key_length`).
    std::uint32_t ropeDim { 0 }; ///< Leading rotated dimensions per head (`qwen4exp.rope.dimension_count`).
    float ropeFreqBase { 10000000.0F }; ///< RoPE frequency base (`qwen4exp.rope.freq_base`).
    float rmsEps { 1e-6F }; ///< RMSNorm / L2Norm stability epsilon.
    std::uint32_t ssmConvKernel { 4 }; ///< Gated DeltaNet causal conv1d kernel size.
    std::uint32_t ssmStateSize { 128 }; ///< Per-head DeltaNet state dimension.
    std::uint32_t ssmGroupCount { 16 }; ///< DeltaNet key/query head count.
    std::uint32_t ssmTimeStepRank { 32 }; ///< DeltaNet value/state head count.
    std::uint32_t ssmInnerSize { 4096 }; ///< DeltaNet inner value width.
    std::uint32_t expertCount { 0 }; ///< Total routed experts per MoE layer.
    std::uint32_t expertUsedCount { 0 }; ///< Active top-K experts selected per token.
    std::uint32_t expertFfnDim { 0 }; ///< Per-expert SwiGLU intermediate width.
    std::uint32_t sharedExpertFfnDim { 0 }; ///< Shared expert SwiGLU intermediate width.
    std::uint32_t pleNgramSize { 0 }; ///< PLE n-gram order (`0` if PLE absent).
    std::uint32_t pleHeadsPerNgram { 0 }; ///< PLE hash heads per n-gram order.
    std::uint32_t pleConvKernel { 0 }; ///< PLE dilated depthwise conv1d kernel width.
    std::uint32_t pleEmbedDim { 0 }; ///< Per-head embedding dimension in `per_layer_token_embd.weight`.
    std::uint32_t pleEosTokenId { 0 }; ///< EOS token ID used to reset the PLE n-gram window.
    std::uint32_t vocabSize { 0 }; ///< Vocabulary row count derived from `token_embd.weight`.
    std::uint32_t contextLength { 0 }; ///< Native context length from GGUF metadata.
    std::uint32_t indexerTopK { 0 }; ///< QSA sparse indexer token budget.
    std::uint32_t indexerCompressRatio { 0 }; ///< QSA key block pooling ratio.
    std::vector<bool> recurrentLayers; ///< Per-layer flag: `true` for Gated DeltaNet, `false` for full attention.
    std::vector<bool> pleLayers; ///< Per-layer flag: `true` where PLE n-gram injection executes.
    std::vector<std::uint64_t> pleMultipliers; ///< Hash multipliers `[pleNgramSize]`.
    std::vector<std::uint64_t> pleHeadOffsets; ///< Row offsets into `per_layer_token_embd.weight`.
    std::vector<std::uint64_t> pleHeadVocabSizes; ///< Per-head prime table sizes.
};

/// @brief Runtime options configuring `Qwen4ExpModelRunner` (`REQ-005`, `REQ-006`, `REQ-008`, `REQ-019`).
struct Qwen4ExpRunnerOptions {
    std::size_t maxConcurrent { 1 }; ///< Maximum simultaneous requests (`429` bound).
    std::size_t maxQueued { 8 }; ///< Maximum queued waiters before immediate `429` (`REQ-014`).
    std::uint64_t queueTimeoutMs { 30000 }; ///< Maximum FIFO queue wait time in milliseconds (`REQ-014`).
    std::size_t maxContextTokens { 2048 }; ///< Maximum KV cache sequence length allocated per full-attn layer.
    bool enableThinking { false }; ///< Leaves `<think>` open when `true`; closes `<think></think>` when `false`.
    Compute::KvCacheType kvCacheType { Compute::KvCacheType::F16 }; ///< Active KV cache format (`F16`, `Q8_0`, `Q4_0`, `F32`).
    std::size_t moeThreads { 8 }; ///< Worker threads executing top-K MoE experts in parallel (`[1, 16]`).
    std::optional<std::uint64_t> seed { std::nullopt }; ///< Optional deterministic PRNG seed for sampling.
};

/// @brief Multi-shard `qwen4exp` `ModelRunner` with Hyper-Connections, PLE n-gram table, and Sparse MoE (`REQ-019`).
/// @details Keeps dense weights (`~2.95 GB`) on the supplied `Compute::Backend` (e.g., OpenCL `gfx1200`)
///          and executes 256-expert MoE FFNs and `IQ4_NL` PLE lookups directly from zero-copy POSIX
///          `mmap` shard views on the host CPU thread pool.
class Qwen4ExpModelRunner final : public ModelRunner {
public:
    /// @brief Opens a single-file or multi-shard `qwen4exp` GGUF v3 model from disk (`REQ-019`, `GGUF-005`).
    /// @param[in] firstShardPath Path to the model file or shard `00001-of-MMMMM.gguf`.
    /// @param[in] backend Shared compute backend executing dense tensor operations.
    /// @param[in] options Optional runtime limits and formatting flags.
    /// @return Owned `Qwen4ExpModelRunner`, or pre-commit `500` `APIError` on load/validation failure.
    /// @throws std::bad_alloc if internal tables or scratch buffers fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> loadFromFile(
        std::string_view firstShardPath,
        std::shared_ptr<Compute::Backend> backend,
        Qwen4ExpRunnerOptions options = { });

    /// @brief Loads a `qwen4exp` model from a single in-memory GGUF v3 buffer (used by synthetic tests).
    /// @param[in] buffer Read-only GGUF v3 byte span kept alive by the caller.
    /// @param[in] backend Shared compute backend executing dense tensor operations.
    /// @param[in] options Optional runtime limits and formatting flags.
    /// @return Owned `Qwen4ExpModelRunner`, or pre-commit `500` `APIError` on parse/validation failure.
    /// @throws std::bad_alloc if internal tables or scratch buffers fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> loadFromBuffer(
        std::span<const std::byte> buffer,
        std::shared_ptr<Compute::Backend> backend,
        Qwen4ExpRunnerOptions options = { });

    /// @brief Stops the MoE worker pool and frees all backend buffers deterministically (`OCL-003`).
    /// @throws None (noexcept).
    ~Qwen4ExpModelRunner() noexcept override;

    /// @brief Deleted copy constructor (runner owns unique backend buffers and worker threads).
    Qwen4ExpModelRunner(const Qwen4ExpModelRunner&) = delete;
    /// @brief Deleted copy assignment operator.
    Qwen4ExpModelRunner& operator=(const Qwen4ExpModelRunner&) = delete;
    /// @brief Deleted move constructor.
    Qwen4ExpModelRunner(Qwen4ExpModelRunner&&) = delete;
    /// @brief Deleted move assignment operator.
    Qwen4ExpModelRunner& operator=(Qwen4ExpModelRunner&&) = delete;

    /// @brief Returns parsed `qwen4exp` hyperparameters.
    /// @return Const reference to `Qwen4ExpConfig`.
    /// @throws None (noexcept).
    [[nodiscard]] const Qwen4ExpConfig& config() const noexcept { return m_config; }

    /// @brief Returns the number of loaded GGUF shard files (`GGUF-005`).
    /// @return Loaded shard count (`>= 1`).
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t shardCount() const noexcept { return m_model ? m_model->shardCount() : 0; }

    /// @copydoc ModelRunner::tryAcquireSlot
    [[nodiscard]] bool tryAcquireSlot() noexcept override;

    /// @copydoc ModelRunner::releaseSlot
    void releaseSlot() noexcept override;

    /// @copydoc ModelRunner::cancelQueuedSlots
    void cancelQueuedSlots() noexcept override;

    /// @copydoc ModelRunner::telemetrySnapshot
    [[nodiscard]] RunnerTelemetry telemetrySnapshot() const noexcept override;

    /// @copydoc ModelRunner::generate
    [[nodiscard]] std::expected<GenerationOutput, APIError> generate(
        const ChatCompletionRequest& request) override;

    /// @copydoc ModelRunner::generateStreaming
    [[nodiscard]] std::expected<TokenUsage, APIError> generateStreaming(
        const ChatCompletionRequest& request,
        const TokenCallback& onToken) override;

private:
    /// @brief Descriptor for a dense weight matrix uploaded to `Compute::Backend`.
    struct DeviceWeight {
        Compute::BufferId id { Compute::invalidBufferId }; ///< Backend buffer handle.
        Gguf::TensorType type { Gguf::TensorType::F32 }; ///< Uploaded quantization format (`F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
        std::size_t rows { 0 }; ///< Output row count (`ne[1]`).
        std::size_t cols { 0 }; ///< Inner dimension (`ne[0]`).
    };

    /// @brief Non-owning host `mmap` reference to a quantized 2D/3D tensor.
    struct HostTensor {
        const std::byte* data { nullptr }; ///< Pointer into owning shard mapping.
        Gguf::TensorType type { Gguf::TensorType::F32 }; ///< Quantization format.
        std::size_t ne0 { 0 }; ///< Innermost extent.
        std::size_t ne1 { 0 }; ///< Middle extent (rows per expert or vocab size).
        std::size_t ne2 { 0 }; ///< Outer extent (expert count, or `1` for 2D).
        std::size_t rowBytes { 0 }; ///< Encoded byte length of one `ne0`-element row.
    };

    /// @brief All weights and persistent state owned by one `qwen4exp` trunk layer.
    struct LayerWeights {
        bool isRecurrent { false }; ///< `true` for Gated DeltaNet, `false` for full GQA/QSA attention.
        bool hasPle { false }; ///< `true` when this layer injects PLE n-gram features.

        // Hyper-Connection parameters (attention and FFN mixers).
        std::vector<float> hcAttnNorm; ///< Grouped RMSNorm gamma `[hcCount * hiddenDim]`.
        DeviceWeight hcAttnDownInject; ///< Merged `[hcLowRank + hcCount, hcDim]` matrix.
        DeviceWeight hcAttnUp; ///< `[hcDim, hcLowRank]` matrix.
        std::vector<float> hcFfnNorm; ///< Grouped RMSNorm gamma `[hcCount * hiddenDim]`.
        DeviceWeight hcFfnDownInject; ///< Merged `[hcLowRank + hcCount, hcDim]` matrix.
        DeviceWeight hcFfnUp; ///< `[hcDim, hcLowRank]` matrix.

        // Optional PLE layer weights (layer 1 on Qwen4-35B-A3B).
        DeviceWeight pleKey; ///< `F32` (converted from `BF16`) `[hcDim, pleTotalDim]`.
        DeviceWeight pleValue; ///< `F32` (converted from `BF16`) `[hiddenDim, pleTotalDim]`.
        std::vector<float> pleNormKey; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleNormQuery; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleNormConv; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleConv1d; ///< Dilated depthwise kernel `[hcDim * kernelSize]`, `F32`.
        std::vector<float> pleConvHistory; ///< Circular/shifted conv history `[histLen * hcDim]`.

        // Recurrent Gated DeltaNet weights & state.
        DeviceWeight attnQkvGate; ///< Fused `[qkv + z, hiddenDim]`.
        DeviceWeight ssmBetaAlpha; ///< Fused `[2 * numVHeads, hiddenDim]`.
        DeviceWeight ssmConv1d; ///< Causal conv1d weights.
        DeviceWeight ssmDtBias; ///< Per-head softplus bias.
        DeviceWeight ssmA; ///< Per-head negative log-decay multiplier.
        DeviceWeight ssmNorm; ///< Per-head RMSNorm gamma (`[stateDim]`).
        DeviceWeight ssmOut; ///< Output projection `[hiddenDim, innerSize]`.
        Compute::BufferId convState { Compute::invalidBufferId }; ///< Device conv1d history buffer.
        Compute::BufferId ssmState { Compute::invalidBufferId }; ///< Device recurrent DeltaNet state buffer.

        // Full attention weights & KV cache.
        DeviceWeight attnQ; ///< `[numQHeads * headDim * 2, hiddenDim]`.
        DeviceWeight attnK; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnV; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnOutput; ///< `[hiddenDim, numQHeads * headDim]`.
        DeviceWeight attnQNorm; ///< Per-head Q RMSNorm gamma.
        DeviceWeight attnKNorm; ///< Per-head K RMSNorm gamma.
        Compute::BufferId kCache { Compute::invalidBufferId }; ///< Device key cache.
        Compute::BufferId vCache { Compute::invalidBufferId }; ///< Device value cache.

        // Sparse MoE router & zero-copy mmap expert tensors + device shared expert.
        std::vector<float> routerWeight; ///< Host `F32` `[expertCount * hiddenDim]`.
        std::vector<float> sharedGateWeight; ///< Host `F32` `[hiddenDim]`.
        HostTensor gateExps; ///< Zero-copy `[hiddenDim, expertFfnDim, expertCount]`.
        HostTensor upExps; ///< Zero-copy `[hiddenDim, expertFfnDim, expertCount]`.
        HostTensor downExps; ///< Zero-copy `[expertFfnDim, hiddenDim, expertCount]`.
        DeviceWeight gateShexp; ///< Device shared expert gate `[expertFfnDim, hiddenDim]`.
        DeviceWeight upShexp; ///< Device shared expert up `[expertFfnDim, hiddenDim]`.
        DeviceWeight downShexp; ///< Device shared expert down `[hiddenDim, expertFfnDim]`.
    };

    /// @brief Persistent lightweight thread pool executing top-K MoE experts in parallel (`REQ-019`).
    class ExpertPool {
    public:
        /// @brief Spawns `threadCount` worker threads (0 runs inline on caller).
        /// @param[in] threadCount Number of background worker threads.
        /// @throws std::system_error if OS thread creation fails.
        explicit ExpertPool(std::size_t threadCount);

        /// @brief Signals shutdown and joins all worker threads.
        /// @throws None (noexcept).
        ~ExpertPool() noexcept;

        /// @brief Executes `task(i)` for `i in [0, count)` across workers and waits for completion.
        /// @param[in] count Number of independent tasks.
        /// @param[in] task Callable invoked with each task index.
        /// @throws None (assumes `task` does not throw).
        void parallelFor(std::size_t count, const std::function<void(std::size_t)>& task) noexcept;

    private:
        std::vector<std::thread> m_workers; ///< Background worker threads.
        std::mutex m_mutex; ///< Protects work item publication.
        std::condition_variable m_cvWork; ///< Wakes workers when a batch arrives.
        std::condition_variable m_cvDone; ///< Wakes caller when a batch completes.
        const std::function<void(std::size_t)>* m_task { nullptr }; ///< Active batch callable.
        std::size_t m_count { 0 }; ///< Active batch task count.
        std::atomic<std::size_t> m_next { 0 }; ///< Next unclaimed task index.
        std::size_t m_remaining { 0 }; ///< Active tasks not yet finished.
        std::uint64_t m_generation { 0 }; ///< Monotonic batch generation counter.
        bool m_stop { false }; ///< Shutdown flag.
    };

    /// @brief Private constructor; use `loadFromFile()` or `loadFromBuffer()`.
    /// @param[in] model Owning `ShardedModel`.
    /// @param[in] tokenizer Loaded BPE tokenizer.
    /// @param[in] backend Shared compute backend.
    /// @param[in] config Parsed hyperparameters.
    /// @param[in] options Runtime options.
    Qwen4ExpModelRunner(
        std::unique_ptr<Gguf::ShardedModel> model,
        Tokenizer::BpeTokenizer tokenizer,
        std::shared_ptr<Compute::Backend> backend,
        Qwen4ExpConfig config,
        Qwen4ExpRunnerOptions options);

    /// @brief Parses configuration, allocates backend buffers, and loads all weights.
    /// @param[in] model Opened `ShardedModel`.
    /// @param[in] backend Shared compute backend.
    /// @param[in] options Runtime options.
    /// @return Initialized `Qwen4ExpModelRunner`, or pre-commit `500` `APIError`.
    /// @throws std::bad_alloc if allocations fail.
    [[nodiscard]] static std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> initialize(
        std::unique_ptr<Gguf::ShardedModel> model,
        std::shared_ptr<Compute::Backend> backend,
        Qwen4ExpRunnerOptions options);

    /// @brief Releases all allocated backend buffers.
    /// @throws None (noexcept).
    void releaseBuffers() noexcept;

    /// @brief Resets all KV caches, DeltaNet states, PLE conv history, and token history.
    /// @throws None (noexcept).
    void resetState() noexcept;

    /// @brief Dispatches a matrix-vector product on `Compute::Backend` according to `w.type`.
    /// @param[out] dst Output device buffer `[w.rows]`.
    /// @param[in] w Uploaded device weight descriptor.
    /// @param[in] vec Input device buffer `[w.cols]`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> matVec(
        Compute::BufferId dst,
        const DeviceWeight& w,
        Compute::BufferId vec) noexcept;

    /// @brief Runs one single-token forward step updating all states and writing logits to `m_bufLogits`.
    /// @param[in] tokenId Input token ID.
    /// @param[in] position Sequence position index.
    /// @param[in] computeLogits When `true`, executes output HC mix and LM head projection.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if host scratch buffers fail to resize.
    [[nodiscard]] std::expected<void, APIError> forwardToken(
        std::uint32_t tokenId,
        std::size_t position,
        bool computeLogits);

    /// @brief Executes Hyper-Connection mix (`grouped RMSNorm -> down/inject -> SiLU -> up -> sigmoid -> mean`).
    /// @param[in] resHc Current multi-stream residual `[hcCount * hiddenDim]`.
    /// @param[in] normWeight Grouped RMSNorm gamma `[hcCount * hiddenDim]`.
    /// @param[in] downInject Down+inject matrix (or down-only when `injectOut == nullptr`).
    /// @param[in] up Up-projection matrix `[hcDim, hcLowRank]`.
    /// @param[out] mixedOut Output mixed vector `[hiddenDim]` on host.
    /// @param[out] injectOut Optional output inject logits `[hcCount]` on host.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> runHcMix(
        const std::vector<float>& resHc,
        const std::vector<float>& normWeight,
        const DeviceWeight& downInject,
        const DeviceWeight& up,
        std::vector<float>& mixedOut,
        std::vector<float>* injectOut);

    /// @brief Executes the PLE n-gram lookup, gating, and dilated depthwise conv1d on `resHc`.
    /// @param[in,out] resHc Multi-stream residual `[hcCount * hiddenDim]`.
    /// @param[in,out] layer Layer owning PLE weights and conv history.
    /// @param[in] tokenId Current input token ID.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> runPleLayer(
        std::vector<float>& resHc,
        LayerWeights& layer,
        std::uint32_t tokenId);

    /// @brief Executes Sparse MoE (top-K host experts + device shared expert) on `mixedIn`.
    /// @param[in] layer Layer owning router, mmap experts, and shared expert.
    /// @param[in] mixedIn Mixed input vector `[hiddenDim]`.
    /// @param[out] ffnOut Combined MoE + gated shared expert output `[hiddenDim]`.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, APIError> runMoeFfn(
        const LayerWeights& layer,
        const std::vector<float>& mixedIn,
        std::vector<float>& ffnOut);

    /// @brief Samples the next token ID from `m_bufLogits` using request sampling controls.
    /// @param[in] request Active request parameters.
    /// @param[in] generatedTokens Tokens emitted so far (for `presence_penalty`).
    /// @return Sampled token ID on success, or `500` `APIError`.
    /// @throws std::bad_alloc if candidate buffer growth fails.
    [[nodiscard]] std::expected<std::uint32_t, APIError> sampleNextToken(
        const ChatCompletionRequest& request,
        std::span<const std::uint32_t> generatedTokens);

    std::unique_ptr<Gguf::ShardedModel> m_model; ///< Owned multi-shard GGUF v3 mappings.
    Tokenizer::BpeTokenizer m_tokenizer; ///< Loaded GPT-2 BPE tokenizer.
    std::shared_ptr<Compute::Backend> m_backend; ///< Shared compute backend for dense ops.
    Qwen4ExpConfig m_config; ///< Parsed hyperparameters.
    Qwen4ExpRunnerOptions m_options; ///< Runtime options.
    AdmissionQueue m_admission; ///< Bounded FIFO request admission queue (`REQ-014`).
    std::mutex m_execMutex; ///< Serializes access to mutable device/host model state.
    std::mt19937_64 m_rng; ///< Sampling PRNG.
    ExpertPool m_expertPool; ///< Persistent thread pool for parallel top-K MoE execution.

    // Model-level tensors.
    HostTensor m_tokEmbd; ///< Zero-copy `token_embd.weight`.
    HostTensor m_pleTable; ///< Zero-copy shard-2 `per_layer_token_embd.weight`.
    std::vector<float> m_outputHcNorm; ///< Final HC mixer norm gamma `[hcDim]`.
    DeviceWeight m_outputHcDown; ///< Final HC down projection `[hcLowRank, hcDim]`.
    DeviceWeight m_outputHcUp; ///< Final HC up projection `[hcDim, hcLowRank]`.
    DeviceWeight m_lmHead; ///< Output projection `[vocabSize, hiddenDim]`.
    std::vector<LayerWeights> m_layers; ///< Trunk layers `[0..numLayers)`.

    // Device scratch buffers.
    Compute::BufferId m_bufHcIn { Compute::invalidBufferId }; ///< Uploaded grouped-normed HC input `[hcDim]`.
    Compute::BufferId m_bufHcLo { Compute::invalidBufferId }; ///< HC low-rank (+ inject) output `[hcLowRank + hcCount]`.
    Compute::BufferId m_bufHcGate { Compute::invalidBufferId }; ///< HC gate output `[hcDim]`.
    Compute::BufferId m_bufMixed { Compute::invalidBufferId }; ///< Mixed vector `[hiddenDim]`.
    Compute::BufferId m_bufBlockOut { Compute::invalidBufferId }; ///< Sublayer output `[hiddenDim]`.
    Compute::BufferId m_bufQkvGate { Compute::invalidBufferId }; ///< Recurrent fused QKV+Z `[8192 + 4096]`.
    Compute::BufferId m_bufQkv { Compute::invalidBufferId }; ///< Recurrent QKV slice `[8192]`.
    Compute::BufferId m_bufZGate { Compute::invalidBufferId }; ///< Recurrent Z gate slice `[4096]`.
    Compute::BufferId m_bufBetaAlpha { Compute::invalidBufferId }; ///< Recurrent fused beta+alpha `[64]`.
    Compute::BufferId m_bufBetaRaw { Compute::invalidBufferId }; ///< Recurrent beta slice `[32]`.
    Compute::BufferId m_bufAlphaRaw { Compute::invalidBufferId }; ///< Recurrent alpha slice `[32]`.
    Compute::BufferId m_bufConvOut { Compute::invalidBufferId }; ///< Recurrent conv1d output `[8192]`.
    Compute::BufferId m_bufGdnQ { Compute::invalidBufferId }; ///< DeltaNet Q `[4096]`.
    Compute::BufferId m_bufGdnK { Compute::invalidBufferId }; ///< DeltaNet K `[4096]`.
    Compute::BufferId m_bufGdnV { Compute::invalidBufferId }; ///< DeltaNet V `[4096]`.
    Compute::BufferId m_bufDecay { Compute::invalidBufferId }; ///< DeltaNet decay `[32]`.
    Compute::BufferId m_bufBeta { Compute::invalidBufferId }; ///< DeltaNet beta `[32]`.
    Compute::BufferId m_bufGdnOut { Compute::invalidBufferId }; ///< DeltaNet output `[4096]`.
    Compute::BufferId m_bufQFull { Compute::invalidBufferId }; ///< Full-attn Q+gate `[numQHeads * headDim * 2]`.
    Compute::BufferId m_bufQ { Compute::invalidBufferId }; ///< Full-attn Q `[numQHeads * headDim]`.
    Compute::BufferId m_bufQGate { Compute::invalidBufferId }; ///< Full-attn gate `[numQHeads * headDim]`.
    Compute::BufferId m_bufK { Compute::invalidBufferId }; ///< Full-attn K `[kvDim]`.
    Compute::BufferId m_bufV { Compute::invalidBufferId }; ///< Full-attn V `[kvDim]`.
    Compute::BufferId m_bufAttnOut { Compute::invalidBufferId }; ///< Full-attn output `[numQHeads * headDim]`.
    Compute::BufferId m_bufShGate { Compute::invalidBufferId }; ///< Shared expert gate `[expertFfnDim]`.
    Compute::BufferId m_bufShUp { Compute::invalidBufferId }; ///< Shared expert up `[expertFfnDim]`.
    Compute::BufferId m_bufPleEmb { Compute::invalidBufferId }; ///< PLE gathered embedding `[pleTotalDim]`.
    Compute::BufferId m_bufPleKey { Compute::invalidBufferId }; ///< PLE key output `[hcDim]`.
    Compute::BufferId m_bufPleVal { Compute::invalidBufferId }; ///< PLE value output `[hiddenDim]`.
    Compute::BufferId m_bufLogits { Compute::invalidBufferId }; ///< LM head output logits `[vocabSize]`.
    Compute::BufferId m_bufArgmaxVal { Compute::invalidBufferId }; ///< On-device argmax value `[1]`.
    Compute::BufferId m_bufArgmaxIdx { Compute::invalidBufferId }; ///< On-device argmax index `[1]`.

    // Host scratch buffers (reused across tokens for zero per-token allocation).
    std::vector<float> m_hResHc; ///< Multi-stream residual `[hcDim]`.
    std::vector<float> m_hXn; ///< Grouped-normed HC input `[hcDim]`.
    std::vector<float> m_hLoInject; ///< HC down+inject output `[hcLowRank + hcCount]`.
    std::vector<float> m_hGate; ///< HC up gate output `[hcDim]`.
    std::vector<float> m_hMixed; ///< Mixed hidden vector `[hiddenDim]`.
    std::vector<float> m_hBlockOut; ///< Sublayer output `[hiddenDim]`.
    std::vector<float> m_hInject; ///< HC inject weights `[hcCount]`.
    std::vector<float> m_hRouterLogits; ///< MoE router logits `[expertCount]`.
    std::vector<float> m_hMoeOut; ///< MoE output accumulator `[hiddenDim]`.
    std::vector<float> m_hShOut; ///< Shared expert output `[hiddenDim]`.
    std::vector<float> m_hPleEmb; ///< Gathered PLE n-gram embedding `[pleTotalDim]`.
    std::vector<float> m_hPleKey; ///< PLE projected key `[hcDim]`.
    std::vector<float> m_hPleVal; ///< PLE projected value `[hiddenDim]`.
    std::vector<float> m_hPleQNorm; ///< PLE normed query `[hcDim]`.
    std::vector<float> m_hPleGated; ///< PLE gated value `[hcDim]`.
    std::vector<float> m_hPleConvIn; ///< PLE normed conv input `[hcDim]`.
    std::vector<std::vector<float>> m_hExpOut; ///< Per-active-expert output buffers `[expertUsedCount][hiddenDim]`.
    std::vector<std::vector<float>> m_hExpInter; ///< Per-active-expert SwiGLU buffers `[expertUsedCount][expertFfnDim]`.
    std::vector<std::uint32_t> m_tokHistory; ///< Recent token IDs for PLE n-gram context.
};

} // namespace Herald
