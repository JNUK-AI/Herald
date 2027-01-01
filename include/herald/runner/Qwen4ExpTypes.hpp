#pragma once

#include "herald/runner/Qwen4ExpConfig.hpp"

namespace herald::runner {

/// @brief Shared device, weight and cache descriptors for Qwen4Exp (REQ-019-01).
/// @satisfies REQ-019-01
class Qwen4ExpTypes {
protected:
    /// @brief Maximum prompt token chunk processed in one batched prefill pass (`REQ-008`, `REQ-019-01`).
    static constexpr std::size_t kMaxPrefillBatch = 2048;

    /// @brief Maximum candidate window verified in one speculative forward pass (`REQ-020-02`, `REQ-021-02`).
    static constexpr std::size_t kMaxSpecBatch = 8;

    /// @brief Returns a speculative snapshot buffer array initialized to `invalidBufferId`.
    /// @return Array of `kMaxSpecBatch - 1` invalid buffer handles.
    /// @throws None (noexcept).
    static constexpr std::array<compute::BufferId, kMaxSpecBatch - 1> makeInvalidSnaps() noexcept
    {
        std::array<compute::BufferId, kMaxSpecBatch - 1> arr { };
        arr.fill(compute::invalidBufferId);
        return arr;
    }

    /// @brief Descriptor for a dense weight matrix uploaded to `compute::Backend`.
    /// @satisfies REQ-008
    struct DeviceWeight {
        compute::BufferId id { compute::invalidBufferId }; ///< Backend buffer handle.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Uploaded quantization format (`F32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
        std::size_t rows { 0 }; ///< Output row count (`ne[1]`).
        std::size_t cols { 0 }; ///< Inner dimension (`ne[0]`).
    };

    /// @brief Non-owning host `mmap` reference to a quantized 2D/3D tensor.
    /// @satisfies REQ-008
    struct HostTensor {
        const std::byte* data { nullptr }; ///< Pointer into owning shard mapping.
        gguf::TensorType type { gguf::TensorType::F32 }; ///< Quantization format.
        std::size_t ne0 { 0 }; ///< Innermost extent.
        std::size_t ne1 { 0 }; ///< Middle extent (rows per expert or vocab size).
        std::size_t ne2 { 0 }; ///< Outer extent (expert count, or `1` for 2D).
        std::size_t rowBytes { 0 }; ///< Encoded byte length of one `ne0`-element row.
    };

    /// @brief Per-rank tensor-parallel weights and states for one layer (`REQ-008`, `REQ-019-01`).
    /// @satisfies REQ-019-06
    struct LayerShard {
        std::size_t deviceIdx { 0 }; ///< Owning device slot index in `m_devices`.
        compute::BufferId hcAttnNormDev { compute::invalidBufferId }; ///< Replicated `hc_attn_norm`.
        std::size_t hcAttnNormElems { 0 }; ///< Element count of `hcAttnNormDev`.
        DeviceWeight hcAttnDownInject; ///< Replicated `hc_attn_down_inject`.
        DeviceWeight hcAttnUp; ///< Replicated `hc_attn_up`.
        compute::BufferId hcFfnNormDev { compute::invalidBufferId }; ///< Replicated `hc_ffn_norm`.
        std::size_t hcFfnNormElems { 0 }; ///< Element count of `hcFfnNormDev`.
        DeviceWeight hcFfnDownInject; ///< Replicated `hc_ffn_down_inject`.
        DeviceWeight hcFfnUp; ///< Replicated `hc_ffn_up`.
        DeviceWeight attnQkvGate; ///< Fused sharded DeltaNet `[Q_loc, K_loc, V_cyc, Z_cyc]`.
        DeviceWeight attnQkv; ///< Unfused sharded DeltaNet `[Q_loc, K_loc, V_cyc]` (`REQ-019-33`).
        DeviceWeight attnGate; ///< Unfused sharded DeltaNet `[Z_cyc]` (`REQ-019-33`).
        DeviceWeight ssmBetaAlpha; ///< Sharded DeltaNet `[beta_cyc, alpha_cyc]`.
        DeviceWeight ssmConv1d; ///< Sharded DeltaNet conv1d weights `[localConvDim * kernel]`.
        DeviceWeight ssmDtBias; ///< Sharded DeltaNet `dt_bias [localValHeads]`.
        DeviceWeight ssmA; ///< Sharded DeltaNet `ssm_a [localValHeads]`.
        DeviceWeight ssmNorm; ///< Replicated per-head RMSNorm `[stateDim]`.
        DeviceWeight ssmOut; ///< Column-sharded DeltaNet output `[hiddenDim, localValDim]`.
        compute::BufferId convState { compute::invalidBufferId }; ///< Sharded conv1d history.
        compute::BufferId ssmState { compute::invalidBufferId }; ///< Sharded DeltaNet state.
        std::array<compute::BufferId, kMaxSpecBatch - 1> convStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `convState` (`REQ-020-02`, `REQ-021-02`).
        std::array<compute::BufferId, kMaxSpecBatch - 1> ssmStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `ssmState` (`REQ-020-02`, `REQ-021-02`).
        DeviceWeight attnQ; ///< Row-sharded Q+gate `[localQDim * 2, hiddenDim]`.
        DeviceWeight attnK; ///< Row-sharded K `[localKvDim, hiddenDim]`.
        DeviceWeight attnV; ///< Row-sharded V `[localKvDim, hiddenDim]`.
        DeviceWeight attnOutput; ///< Column-sharded O `[hiddenDim, localQDim]`.
        DeviceWeight attnQNorm; ///< Replicated Q norm `[headDim]`.
        DeviceWeight attnKNorm; ///< Replicated K norm `[headDim]`.
        compute::BufferId kCache { compute::invalidBufferId }; ///< Sharded key cache.
        compute::BufferId vCache { compute::invalidBufferId }; ///< Sharded value cache.
        std::size_t kvCapacity { 0 }; ///< Currently allocated token capacity of `kCache`/`vCache` (`--kv-grow`).
        bool hasQsa { false }; ///< `true` when QSA sparse indexer weights & caches are active on this shard (`REQ-019-01`).
        DeviceWeight indexKProj; ///< Replicated QSA `indexer.k_proj` `[idxDim, hiddenDim]` (device-native precision).
        DeviceWeight indexQProj; ///< Replicated QSA `indexer.q_proj` `[idxHeads * idxDim, hiddenDim]` (device-native precision).
        DeviceWeight indexKNorm; ///< Replicated QSA `indexer.k_norm` `[idxDim]` (`F32`).
        DeviceWeight indexQNorm; ///< Replicated QSA `indexer.q_norm` `[idxDim]` (`F32`).
        compute::BufferId idxKRawRing { compute::invalidBufferId }; ///< Raw QSA key ring `[16, idxDim]` (`F32`).
        compute::BufferId idxKPoolCache { compute::invalidBufferId }; ///< Pooled QSA key cache `[maxPools, idxDim]` (`F16`).
        bool moeOnDevice { false }; ///< `true` when this rank's MoE expert shard is in VRAM.
        DeviceWeight routerWeightDev; ///< Replicated router `[expertCount, hiddenDim]`.
        DeviceWeight sharedGateWeightDev; ///< Replicated shared gate `[1, hiddenDim]`.
        compute::BufferId gateExpsDev { compute::invalidBufferId }; ///< Row-sharded 3D gate experts.
        compute::BufferId upExpsDev { compute::invalidBufferId }; ///< Row-sharded 3D up experts.
        compute::BufferId downExpsDev { compute::invalidBufferId }; ///< Column-sharded 3D down experts.
        DeviceWeight gateShexp; ///< Row-sharded shared expert gate `[localShFfn, hiddenDim]`.
        DeviceWeight upShexp; ///< Row-sharded shared expert up `[localShFfn, hiddenDim]`.
        DeviceWeight downShexp; ///< Column-sharded shared expert down `[hiddenDim, localShFfn]`.
    };

    /// @brief All weights and persistent state owned by one `qwen4exp` trunk layer.
    /// @satisfies REQ-019-01
    struct LayerWeights {
        std::size_t deviceIdx { 0 }; ///< Index into `m_devices` owning this layer's device tensors and states (`REQ-008`, `REQ-019-01`).
        bool isRecurrent { false }; ///< `true` for Gated DeltaNet, `false` for full GQA/QSA attention.
        bool hasPle { false }; ///< `true` when this layer injects PLE n-gram features.
        std::vector<LayerShard> shards; ///< Populated with `tpSize` shards when `m_tensorParallel` is active.

        // Hyper-Connection parameters (attention and FFN mixers).
        std::vector<float> hcAttnNorm; ///< Grouped RMSNorm gamma `[hiddenDim]` (or `[hcDim]`).
        compute::BufferId hcAttnNormDev { compute::invalidBufferId }; ///< Device copy of `hcAttnNorm`.
        std::size_t hcAttnNormElems { 0 }; ///< Logical element count of `hcAttnNorm`.
        DeviceWeight hcAttnDownInject; ///< Merged `[hcLowRank + hcCount, hcDim]` matrix.
        DeviceWeight hcAttnUp; ///< `[hcDim, hcLowRank]` matrix.
        std::vector<float> hcFfnNorm; ///< Grouped RMSNorm gamma `[hiddenDim]` (or `[hcDim]`).
        compute::BufferId hcFfnNormDev { compute::invalidBufferId }; ///< Device copy of `hcFfnNorm`.
        std::size_t hcFfnNormElems { 0 }; ///< Logical element count of `hcFfnNorm`.
        DeviceWeight hcFfnDownInject; ///< Merged `[hcLowRank + hcCount, hcDim]` matrix.
        DeviceWeight hcFfnUp; ///< `[hcDim, hcLowRank]` matrix.

        // Optional PLE layer weights (layer 1 on Qwen4-35B-A3B).
        DeviceWeight pleKey; ///< Device-native precision (converted from `BF16`) `[hcDim, pleTotalDim]`.
        DeviceWeight pleValue; ///< Device-native precision (converted from `BF16`) `[hiddenDim, pleTotalDim]`.
        std::vector<float> pleNormKey; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleNormQuery; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleNormConv; ///< Grouped RMSNorm gamma `[hcDim]`.
        std::vector<float> pleConv1d; ///< Dilated depthwise kernel `[hcDim * kernelSize]`, `F32`.
        compute::BufferId pleNormKeyDev { compute::invalidBufferId }; ///< Device copy of `pleNormKey` (`REQ-019-01`).
        compute::BufferId pleNormQueryDev { compute::invalidBufferId }; ///< Device copy of `pleNormQuery` (`REQ-019-01`).
        compute::BufferId pleNormConvDev { compute::invalidBufferId }; ///< Device copy of `pleNormConv` (`REQ-019-01`).
        compute::BufferId pleConv1dDev { compute::invalidBufferId }; ///< Device copy of `pleConv1d` (`REQ-019-01`).
        compute::BufferId pleConvRingDev { compute::invalidBufferId }; ///< Circular device conv1d ring `[histLen * hcDim]`.
        compute::BufferId pleConvRingPrevDev { compute::invalidBufferId }; ///< Pre-verify backup ring for on-device rollback (`REQ-020-02`, `REQ-021-02`).
        std::size_t pleHistLen { 0 }; ///< Logical circular ring length `(convKernel - 1) * ngramSize`.
        std::size_t pleRingHead { 0 }; ///< Ring index pointing to the oldest history frame.
        std::size_t pleVerifySavedHead { 0 }; ///< Saved `pleRingHead` prior to speculative verify batch (`REQ-020-02`, `REQ-021-02`).
        bool pleRingOnDevice { false }; ///< `true` when `pleConvRingDev` holds the canonical PLE history.
        std::vector<float> pleConvHistory; ///< Circular/shifted conv history `[histLen * hcDim]`.
        std::array<std::vector<float>, kMaxSpecBatch - 1> pleConvHistorySnaps; ///< Speculative rollback snapshots for `pleConvHistory` (`REQ-020-02`, `REQ-021-02`).

        // Recurrent Gated DeltaNet weights & state.
        DeviceWeight attnQkvGate; ///< Fused `[qkv + z, hiddenDim]`.
        DeviceWeight attnQkv; ///< Unfused `[qkv, hiddenDim]` when `attn_qkv_gate.weight` is absent (`REQ-019-33`).
        DeviceWeight attnGate; ///< Unfused `[z, hiddenDim]` when `attn_qkv_gate.weight` is absent (`REQ-019-33`).
        DeviceWeight ssmBetaAlpha; ///< Fused `[2 * numVHeads, hiddenDim]`.
        DeviceWeight ssmConv1d; ///< Causal conv1d weights.
        DeviceWeight ssmDtBias; ///< Per-head softplus bias.
        DeviceWeight ssmA; ///< Per-head negative log-decay multiplier.
        DeviceWeight ssmNorm; ///< Per-head RMSNorm gamma (`[stateDim]`).
        DeviceWeight ssmOut; ///< Output projection `[hiddenDim, innerSize]`.
        compute::BufferId convState { compute::invalidBufferId }; ///< Device conv1d history buffer.
        compute::BufferId ssmState { compute::invalidBufferId }; ///< Device recurrent DeltaNet state buffer.
        std::array<compute::BufferId, kMaxSpecBatch - 1> convStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `convState` (`REQ-020-02`, `REQ-021-02`).
        std::array<compute::BufferId, kMaxSpecBatch - 1> ssmStateSnaps { makeInvalidSnaps() }; ///< Speculative rollback snapshots for `ssmState` (`REQ-020-02`, `REQ-021-02`).

        // Full attention weights & KV cache.
        DeviceWeight attnQ; ///< `[numQHeads * headDim * 2, hiddenDim]`.
        DeviceWeight attnK; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnV; ///< `[kvDim, hiddenDim]`.
        DeviceWeight attnOutput; ///< `[hiddenDim, numQHeads * headDim]`.
        DeviceWeight attnQNorm; ///< Per-head Q RMSNorm gamma.
        DeviceWeight attnKNorm; ///< Per-head K RMSNorm gamma.
        compute::BufferId kCache { compute::invalidBufferId }; ///< Device key cache.
        compute::BufferId vCache { compute::invalidBufferId }; ///< Device value cache.
        std::size_t kvCapacity { 0 }; ///< Currently allocated token capacity of `kCache`/`vCache` (`--kv-grow`).
        bool kvInHost { false }; ///< `true` when `kCache`/`vCache` live in `PinnedHostZeroCopy` (`--kv-streaming`).
        bool hasQsa { false }; ///< `true` when QSA sparse indexer weights & caches are active on this layer (`REQ-019-01`).
        DeviceWeight indexKProj; ///< QSA `indexer.k_proj` `[idxDim, hiddenDim]` (`F32`).
        DeviceWeight indexQProj; ///< QSA `indexer.q_proj` `[idxHeads * idxDim, hiddenDim]` (`F32`).
        DeviceWeight indexKNorm; ///< QSA `indexer.k_norm` `[idxDim]` (`F32`).
        DeviceWeight indexQNorm; ///< QSA `indexer.q_norm` `[idxDim]` (`F32`).
        compute::BufferId idxKRawRing { compute::invalidBufferId }; ///< Raw QSA key ring `[16, idxDim]` (`F32`).
        compute::BufferId idxKPoolCache { compute::invalidBufferId }; ///< Pooled QSA key cache `[maxPools, idxDim]` (`F16`).

        // Sparse MoE router & zero-copy mmap expert tensors + optional GPU offload + device shared expert.
        bool moeOnDevice { false }; ///< `true` when routed expert tensors live in backend VRAM (`REQ-008`, `REQ-019-01`).
        std::vector<float> routerWeight; ///< Host `F32` `[expertCount * hiddenDim]`.
        std::vector<float> sharedGateWeight; ///< Host `F32` `[hiddenDim]`.
        DeviceWeight routerWeightDev; ///< Device `F32` router weights `[expertCount, hiddenDim]` when `moeOnDevice`.
        DeviceWeight sharedGateWeightDev; ///< Device `F32` shared gate `[1, hiddenDim]` when `moeOnDevice`.
        HostTensor gateExps; ///< Zero-copy `[hiddenDim, expertFfnDim, expertCount]`.
        HostTensor upExps; ///< Zero-copy `[hiddenDim, expertFfnDim, expertCount]`.
        HostTensor downExps; ///< Zero-copy `[expertFfnDim, hiddenDim, expertCount]`.
        compute::BufferId gateExpsDev { compute::invalidBufferId }; ///< Device 3D hot gate experts when `moeOnDevice`.
        compute::BufferId upExpsDev { compute::invalidBufferId }; ///< Device 3D hot up experts when `moeOnDevice`.
        compute::BufferId downExpsDev { compute::invalidBufferId }; ///< Device 3D hot down experts when `moeOnDevice`.
        compute::BufferId gateExpsHost { compute::invalidBufferId }; ///< Pinned-host zero-copy cold gate experts (`REQ-008`, `REQ-019-01`).
        compute::BufferId upExpsHost { compute::invalidBufferId }; ///< Pinned-host zero-copy cold up experts (`REQ-008`, `REQ-019-01`).
        compute::BufferId downExpsHost { compute::invalidBufferId }; ///< Pinned-host zero-copy cold down experts (`REQ-008`, `REQ-019-01`).
        compute::BufferId expertRemapDev { compute::invalidBufferId }; ///< Device `int32_t[expertCount]` hot/cold remap (`invalidBufferId` when all in VRAM).
        std::size_t vramExpertCount { 0 }; ///< Number of experts resident in `DeviceLocal` VRAM.
        std::size_t coldExpertCount { 0 }; ///< Number of experts resident in `PinnedHostZeroCopy` RAM.
        DeviceWeight gateShexp; ///< Device shared expert gate `[expertFfnDim, hiddenDim]`.
        DeviceWeight upShexp; ///< Device shared expert up `[expertFfnDim, hiddenDim]`.
        DeviceWeight downShexp; ///< Device shared expert down `[hiddenDim, expertFfnDim]`.
    };

    /// @brief Persistent lightweight thread pool executing top-K MoE experts in parallel (`REQ-019-01`).
    /// @satisfies REQ-019-03
    class ExpertPool {
    public:
        /// @brief Spawns `threadCount` worker threads (0 runs inline on caller).
        /// @param[in] threadCount Number of background worker threads.
        /// @throws std::system_error if OS thread creation fails.
        explicit ExpertPool(std::size_t threadCount)
        {
            startWorkers(threadCount);
        }

        /// @brief Signals shutdown and joins all worker threads.
        /// @throws None (noexcept).
        ~ExpertPool() noexcept { shutdown(); }

        /// @brief Deleted copy constructor (owns worker threads and synchronization primitives).
        ExpertPool(const ExpertPool&) = delete;
        /// @brief Deleted copy assignment operator.
        ExpertPool& operator=(const ExpertPool&) = delete;
        /// @brief Deleted move constructor.
        ExpertPool(ExpertPool&&) = delete;
        /// @brief Deleted move assignment operator.
        ExpertPool& operator=(ExpertPool&&) = delete;

        /// @brief Executes `task(i)` for `i in [0, count)` across workers and waits for completion.
        /// @param[in] count Number of independent tasks.
        /// @param[in] task Callable invoked with each task index.
        /// @throws None (assumes `task` does not throw).
        void parallelFor(std::size_t count, const std::function<void(std::size_t)>& task) noexcept;

    private:
        /// @brief Spawns `threadCount` background worker threads.
        /// @param[in] threadCount Number of threads to launch.
        /// @throws std::system_error if OS thread creation fails.
        void startWorkers(std::size_t threadCount);

        /// @brief Signals worker shutdown and joins all threads.
        /// @throws None (noexcept).
        void shutdown() noexcept;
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

    /// @brief Compute backend handle and per-device scratch buffers for pipeline parallelism (`REQ-008`, `REQ-019-01`).
    /// @satisfies REQ-008
    struct DeviceSlot {
        std::shared_ptr<compute::Backend> backend; ///< Owned compute backend handle for this device.
        compute::BufferId bufResHc { compute::invalidBufferId }; ///< Resident multi-stream residual `[hcDim]`.
        compute::BufferId bufHcIn { compute::invalidBufferId }; ///< Grouped-normed HC input `[hcDim]`.
        compute::BufferId bufHcLo { compute::invalidBufferId }; ///< HC low-rank (+ inject) output `[hcLowRank + hcCount]`.
        compute::BufferId bufHcGate { compute::invalidBufferId }; ///< HC gate output `[hcDim]`.
        compute::BufferId bufMixed { compute::invalidBufferId }; ///< Mixed vector `[hiddenDim]`.
        compute::BufferId bufBlockOut { compute::invalidBufferId }; ///< Sublayer output `[hiddenDim]`.
        compute::BufferId bufRouterLogits { compute::invalidBufferId }; ///< Device router logits `[expertCount]`.
        compute::BufferId bufExpIds { compute::invalidBufferId }; ///< Device top-K expert IDs `[topK]` uint32.
        compute::BufferId bufExpWeights { compute::invalidBufferId }; ///< Device top-K normalized weights `[topK]` float.
        compute::BufferId bufShGateScalar { compute::invalidBufferId }; ///< Device shared expert gate logit `[1]`.
        compute::BufferId bufMoeGate { compute::invalidBufferId }; ///< Device active expert gate projections `[topK * expertFfnDim]`.
        compute::BufferId bufMoeUp { compute::invalidBufferId }; ///< Device active expert up projections `[topK * expertFfnDim]`.
        compute::BufferId bufMoeOut { compute::invalidBufferId }; ///< Device active expert outputs `[topK * hiddenDim]`.
        compute::BufferId bufQkvGate { compute::invalidBufferId }; ///< Recurrent fused QKV+Z `[8192 + 4096]`.
        compute::BufferId bufQkv { compute::invalidBufferId }; ///< Recurrent QKV slice `[8192]`.
        compute::BufferId bufZGate { compute::invalidBufferId }; ///< Recurrent Z gate slice `[4096]`.
        compute::BufferId bufBetaAlpha { compute::invalidBufferId }; ///< Recurrent fused beta+alpha `[64]`.
        compute::BufferId bufBetaRaw { compute::invalidBufferId }; ///< Recurrent beta slice `[32]`.
        compute::BufferId bufAlphaRaw { compute::invalidBufferId }; ///< Recurrent alpha slice `[32]`.
        compute::BufferId bufConvOut { compute::invalidBufferId }; ///< Recurrent conv1d output `[8192]`.
        compute::BufferId bufGdnQ { compute::invalidBufferId }; ///< DeltaNet Q `[4096]`.
        compute::BufferId bufGdnK { compute::invalidBufferId }; ///< DeltaNet K `[4096]`.
        compute::BufferId bufGdnV { compute::invalidBufferId }; ///< DeltaNet V `[4096]`.
        compute::BufferId bufDecay { compute::invalidBufferId }; ///< DeltaNet decay `[32]`.
        compute::BufferId bufBeta { compute::invalidBufferId }; ///< DeltaNet beta `[32]`.
        compute::BufferId bufGdnOut { compute::invalidBufferId }; ///< DeltaNet output `[4096]`.
        compute::BufferId bufQFull { compute::invalidBufferId }; ///< Full-attn Q+gate `[numQHeads * headDim * 2]`.
        compute::BufferId bufQ { compute::invalidBufferId }; ///< Full-attn Q `[numQHeads * headDim]`.
        compute::BufferId bufQGate { compute::invalidBufferId }; ///< Full-attn gate `[numQHeads * headDim]`.
        compute::BufferId bufK { compute::invalidBufferId }; ///< Full-attn K `[kvDim]`.
        compute::BufferId bufV { compute::invalidBufferId }; ///< Full-attn V `[kvDim]`.
        compute::BufferId bufAttnOut { compute::invalidBufferId }; ///< Full-attn output `[numQHeads * headDim]`.
        compute::BufferId bufShGate { compute::invalidBufferId }; ///< Shared expert gate `[expertFfnDim]`.
        compute::BufferId bufShUp { compute::invalidBufferId }; ///< Shared expert up `[expertFfnDim]`.
        compute::BufferId bufPleEmb { compute::invalidBufferId }; ///< PLE gathered embedding `[pleTotalDim]`.
        compute::BufferId bufPleKey { compute::invalidBufferId }; ///< PLE key output `[hcDim]`.
        compute::BufferId bufPleVal { compute::invalidBufferId }; ///< PLE value output `[hiddenDim]`.
        compute::BufferId bufPleGated { compute::invalidBufferId }; ///< On-device PLE gated value `[hcDim]`.
        compute::BufferId bufPleConvIn { compute::invalidBufferId }; ///< On-device PLE grouped-normed conv input `[hcDim]`.
        DeviceWeight vocabularyTail; ///< Final contiguous vocabulary rows owned by the first pipeline device.
        std::vector<float> tailLogits; ///< Host staging for the peer projection, empty with one output partition.
        compute::BufferId bufLogits { compute::invalidBufferId }; ///< Local rows, with space for the gathered vocabulary on the pipeline output device.
        compute::BufferId bufArgmaxVal { compute::invalidBufferId }; ///< On-device argmax value `[1]` for this vocabulary partition.
        compute::BufferId bufArgmaxIdx { compute::invalidBufferId }; ///< On-device argmax index `[1]` for this vocabulary partition.
        compute::BufferId bufTopKVals { compute::invalidBufferId }; ///< On-device top-K candidate values `[256]` (output/TP devices).
        compute::BufferId bufTopKIds { compute::invalidBufferId }; ///< On-device top-K candidate IDs `[256]` (output/TP devices).
        compute::BufferId bufSeenTokens { compute::invalidBufferId }; ///< Unique generated token IDs for on-device penalties.
        std::size_t seenTokensCap { 0 }; ///< Capacity of `bufSeenTokens` in `std::uint32_t` entries.
        std::size_t uploadedSeenCount { 0 }; ///< Number of unique seen IDs already uploaded for the active request.

        // Lazily allocated batched prefill scratch buffers (`kMaxPrefillBatch = 512`, REQ-008, REQ-019-01).
        bool batchAllocated { false }; ///< `true` once batched prefill buffers are allocated on this device.
        compute::BufferId bufBatchResHc { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchHcIn { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchHcLo { compute::invalidBufferId }; ///< `[B, hcLowRank + hcCount]`.
        compute::BufferId bufBatchHcLoOnly { compute::invalidBufferId }; ///< Tightly packed `[B, hcLowRank]` slice for `hc_*_up`.
        compute::BufferId bufBatchHcGate { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchMixed { compute::invalidBufferId }; ///< `[B, hiddenDim]`.
        compute::BufferId bufBatchBlockOut { compute::invalidBufferId }; ///< `[B, hiddenDim]`.
        compute::BufferId bufBatchRouterLogits { compute::invalidBufferId }; ///< `[B, expertCount]`.
        compute::BufferId bufBatchExpIds { compute::invalidBufferId }; ///< `[B, topK]` uint32.
        compute::BufferId bufBatchExpOffsets { compute::invalidBufferId }; ///< CSR expert offsets `[expertCount + 1]` uint32.
        compute::BufferId bufBatchSortedSlots { compute::invalidBufferId }; ///< CSR sorted active slots `[B * topK]` uint32.
        compute::BufferId bufBatchExpWeights { compute::invalidBufferId }; ///< `[B, topK]` float.
        compute::BufferId bufBatchShGateScalar { compute::invalidBufferId }; ///< `[B]` float.
        compute::BufferId bufBatchMoeGate { compute::invalidBufferId }; ///< `[B * topK, expertFfnDim]`.
        compute::BufferId bufBatchMoeUp { compute::invalidBufferId }; ///< `[B * topK, expertFfnDim]`.
        compute::BufferId bufBatchMoeOut { compute::invalidBufferId }; ///< `[B * topK, hiddenDim]`.
        compute::BufferId bufBatchQkvGate { compute::invalidBufferId }; ///< `[B, convDim + valDim]`.
        compute::BufferId bufBatchQkv { compute::invalidBufferId }; ///< `[B, convDim]`.
        compute::BufferId bufBatchZGate { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchBetaAlpha { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank * 2]`.
        compute::BufferId bufBatchBetaRaw { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchAlphaRaw { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchConvOut { compute::invalidBufferId }; ///< `[B, convDim]`.
        compute::BufferId bufBatchGdnQ { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchGdnK { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchGdnV { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchDecay { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchBeta { compute::invalidBufferId }; ///< `[B, ssmTimeStepRank]`.
        compute::BufferId bufBatchGdnOut { compute::invalidBufferId }; ///< `[B, valDim]`.
        compute::BufferId bufBatchQFull { compute::invalidBufferId }; ///< `[B, qDim * 2]`.
        compute::BufferId bufBatchQ { compute::invalidBufferId }; ///< `[B, qDim]`.
        compute::BufferId bufBatchQGate { compute::invalidBufferId }; ///< `[B, qDim]`.
        compute::BufferId bufBatchK { compute::invalidBufferId }; ///< `[B, kvDim]`.
        compute::BufferId bufBatchV { compute::invalidBufferId }; ///< `[B, kvDim]`.
        compute::BufferId bufBatchAttnOut { compute::invalidBufferId }; ///< `[B, qDim]`.
        compute::BufferId bufBatchShGate { compute::invalidBufferId }; ///< `[B, sharedExpertFfnDim]`.
        compute::BufferId bufBatchShUp { compute::invalidBufferId }; ///< `[B, sharedExpertFfnDim]`.
        compute::BufferId bufBatchPleEmb { compute::invalidBufferId }; ///< `[B, pleTotalDim]`.
        std::vector<float> hBatchPleEmb; ///< Reusable per-device host staging for batched PLE pre-upload (`REQ-008`, `REQ-019-01`).
        compute::BufferId bufBatchPleKey { compute::invalidBufferId }; ///< `[B, hcDim]`.
        compute::BufferId bufBatchPleVal { compute::invalidBufferId }; ///< `[B, hiddenDim]`.
        compute::BufferId bufBatchPleGated { compute::invalidBufferId }; ///< On-device batched PLE gated value `[B, hcDim]`.
        compute::BufferId bufBatchPleConvIn { compute::invalidBufferId }; ///< On-device batched PLE conv input `[B, hcDim]`.
        compute::BufferId bufBatchAllReduceF16 { compute::invalidBufferId }; ///< Packed FP16 staging `[B * hiddenDim]` for TP All-Reduce (`REQ-008`, `REQ-019-01`).
        compute::BufferId bufSsmSnapF16 { compute::invalidBufferId }; ///< Reusable on-GPU FP16 snapshot scratch for `ssmState` (`REQ-019-01`).
        std::size_t ssmSnapF16Elems { 0 }; ///< Capacity of `bufSsmSnapF16` in `uint16_t` elements.
        compute::BufferId bufVerifyLogits { compute::invalidBufferId }; ///< Batched verification logits `[kMaxSpecBatch * shardVocab]` (`REQ-020-02`).
        compute::BufferId bufVerifyTopKVals { compute::invalidBufferId }; ///< Batched verify top-K logit values `[kMaxSpecBatch * 256]` (`REQ-020-02`).
        compute::BufferId bufVerifyTopKIds { compute::invalidBufferId }; ///< Batched verify top-K/argmax IDs `[kMaxSpecBatch * 256]` (`REQ-020-02`).

        // REQ-019-16. Each ring slot can have a different capacity as packed block sizes change.
        std::array<compute::BufferId, 2> stageGate { compute::invalidBufferId, compute::invalidBufferId }; ///< Ping-pong VRAM gate staging slots.
        std::array<compute::BufferId, 2> stageUp { compute::invalidBufferId, compute::invalidBufferId }; ///< Ping-pong VRAM up staging slots.
        std::array<compute::BufferId, 2> stageDown { compute::invalidBufferId, compute::invalidBufferId }; ///< Ping-pong VRAM down staging slots.

        // Native Qwen4 MTP (`blk.40`) scratch buffers (allocated only when `m_mtpActive`, REQ-019-01).
        compute::BufferId bufMtpLastHidden { compute::invalidBufferId }; ///< Latest trunk `res_hc` `[hcDim]` carried across chunks & snapshots.
        compute::BufferId bufMtpChainHidden { compute::invalidBufferId }; ///< MTP output `res_hc` `[hcDim]` for chained draft steps.
        compute::BufferId bufMtpBatchH { compute::invalidBufferId }; ///< Pending decode hidden states `[kMaxSpecBatch, hcDim]`.
        compute::BufferId bufMtpENorm { compute::invalidBufferId }; ///< Single-token MTP embedding norm scratch `[hiddenDim]`.
        compute::BufferId bufMtpEhIn { compute::invalidBufferId }; ///< Single-token MTP `[e_norm; h_norm]` concat `[hcCount * 2 * hiddenDim]`.
        compute::BufferId bufBatchMtpENorm { compute::invalidBufferId }; ///< Batched MTP embedding norm scratch `[B, hiddenDim]`.
        compute::BufferId bufBatchMtpEhIn { compute::invalidBufferId }; ///< Batched MTP `[e_norm; h_norm]` concat `[B, hcCount * 2 * hiddenDim]`.
        compute::BufferId bufDflashMeanTmp { compute::invalidBufferId }; ///< Scratch `[maxBatch, hiddenDim]` for DFlash2 tap (`REQ-021-02`).
        compute::BufferId bufDflashConcat { compute::invalidBufferId }; ///< Concatenated `[maxBatch, nTarget * hiddenDim]` (`REQ-021-02`).
        std::size_t dflashBufBatchCap { 0 }; ///< Allocated batch capacity of DFlash2 tap buffers.

        // QSA sparse indexer scratch buffers (allocated only when `m_qsaActive`, REQ-019-01).
        compute::BufferId bufIdxKRaw { compute::invalidBufferId }; ///< Single-token raw indexer key `[idxDim]`.
        compute::BufferId bufIdxQ { compute::invalidBufferId }; ///< Single-token indexer query `[idxHeads * idxDim]`.
        compute::BufferId bufQsaSelIdx { compute::invalidBufferId }; ///< Single-token selected KV indices `[maxSelected]`.
        compute::BufferId bufQsaSelCnt { compute::invalidBufferId }; ///< Single-token selected KV count `[1]`.
        compute::BufferId bufBatchIdxKRaw { compute::invalidBufferId }; ///< Batched raw indexer keys `[B, idxDim]`.
        compute::BufferId bufBatchIdxQ { compute::invalidBufferId }; ///< Batched indexer queries `[B, idxHeads * idxDim]`.
        compute::BufferId bufBatchQsaSelIdx { compute::invalidBufferId }; ///< Batched selected KV indices `[B, maxSelected]`.
        compute::BufferId bufBatchQsaSelCnt { compute::invalidBufferId }; ///< Batched selected KV counts `[B]`.
    };

    /// @brief Native Qwen4 NextN/MTP (`blk.<numLayers>`) head weights and decoder block (`REQ-019-01`).
    /// @satisfies REQ-019-07
    struct MtpBlock {
        std::size_t eNormElems { 0 }; ///< Element count of `nextn.enorm`.
        std::size_t hNormElems { 0 }; ///< Element count of `nextn.hnorm`.
        std::size_t hcHeadNormElems { 0 }; ///< Element count of `nextn.hc_head_norm`.
        compute::BufferId eNormDev { compute::invalidBufferId }; ///< PP `nextn.enorm` `[hiddenDim]`.
        compute::BufferId hNormDev { compute::invalidBufferId }; ///< PP `nextn.hnorm` `[hcDim]` or `[hiddenDim]`.
        DeviceWeight ehProj; ///< PP `nextn.eh_proj` `[hiddenDim, 2 * hiddenDim]`.
        compute::BufferId hcHeadNormDev { compute::invalidBufferId }; ///< PP `nextn.hc_head_norm`.
        DeviceWeight hcHeadDown; ///< PP `nextn.hc_head_down` `[hcLowRank, hcDim]`.
        DeviceWeight hcHeadUp; ///< PP `nextn.hc_head_up` `[hcDim, hcLowRank]`.
        std::vector<compute::BufferId> eNormShards; ///< TP replicated `nextn.enorm` per rank.
        std::vector<compute::BufferId> hNormShards; ///< TP replicated `nextn.hnorm` per rank.
        std::vector<DeviceWeight> ehProjShards; ///< TP replicated `nextn.eh_proj` per rank.
        std::vector<compute::BufferId> hcHeadNormShards; ///< TP replicated `nextn.hc_head_norm` per rank.
        std::vector<DeviceWeight> hcHeadDownShards; ///< TP replicated `nextn.hc_head_down` per rank.
        std::vector<DeviceWeight> hcHeadUpShards; ///< TP replicated `nextn.hc_head_up` per rank.
        LayerWeights layer; ///< Full-attention + Sparse MoE decoder block (`isRecurrent = false`, `hasPle = false`).
    };

    /// @brief Parameter bundle passed to the `Qwen4ExpModelRunner` constructor (`REQ-019-01`).
    /// @satisfies REQ-019-01
    struct Qwen4ExpInitArgs {
        std::unique_ptr<gguf::ShardedModel> model; ///< Owning `ShardedModel`.
        tokenizer::BpeTokenizer tokenizer; ///< Loaded BPE tokenizer.
        std::vector<std::shared_ptr<compute::Backend>> backends; ///< Ordered compute backend handles.
        Qwen4ExpConfig config; ///< Parsed hyperparameters.
        Qwen4ExpRunnerOptions options; ///< Runtime options.
    };

    /// @brief Probability distribution list alias avoiding parser comma inflation (`REQ-019-07`).
    using TokenProbList = std::vector<std::pair<std::uint32_t, double>>;

    /// @brief Weight bundle for Hyper-Connection stream mixing (`REQ-019-04`, `REQ-019-05`).
    /// @satisfies REQ-019-04
    struct HcMixWeights {
        compute::BufferId normWeightDev { compute::invalidBufferId }; ///< Device grouped RMSNorm gamma buffer.
        std::size_t normElems { 0 }; ///< Element count of `normWeightDev`.
        const DeviceWeight* downInject { nullptr }; ///< Down+inject matrix `[hcLowRank + hcCount, hcDim]`.
        const DeviceWeight* up { nullptr }; ///< Up-projection matrix `[hcDim, hcLowRank]`.
    };

    /// @brief Argument bundle for `runPrefillLayerRange` (`REQ-019-05`).
    /// @satisfies REQ-019-05
    struct PrefillRangeArgs {
        std::size_t devIdx { 0 }; ///< Device slot index owning `[layerBegin, layerEnd)`.
        std::size_t layerBegin { 0 }; ///< Inclusive starting layer index.
        std::size_t layerEnd { 0 }; ///< Exclusive ending layer index.
        std::span<const std::uint32_t> tokens; ///< Token batch for this chunk.
        std::size_t startPos { 0 }; ///< Starting KV sequence position.
        bool isFirstStage { false }; ///< If `true`, embeds `tokens` into `hostResidual` and uploads.
        bool isLastStage { false }; ///< If `true`, downloads final hidden or computes logits/MTP.
        bool computeLogits { false }; ///< If `true` and `isLastStage`, computes logits for last token.
        std::span<float> hostResidual; ///< Caller-owned handoff buffer `[batch * hcDim]`.
        std::span<const std::uint32_t> priorHistory; ///< Read-only token history prior to `tokens[0]`.
    };

    /// @brief Argument bundle for `runMtpForward` (`REQ-019-01`, `REQ-020-02`).
    /// @satisfies REQ-019-07
    struct MtpForwardArgs {
        std::span<const std::uint32_t> tokens; ///< Input token slice (`1 <= tokens.size() <= kMaxPrefillBatch`).
        bool useBatchH { false }; ///< When `true`, reads `dev.bufMtpBatchH`.
        bool useChainH { false }; ///< When `true` and `batch == 1`, reads `dev.bufMtpChainHidden`.
        std::size_t kvPosStart { 0 }; ///< Starting KV cache slot index.
        std::size_t ropePosStart { 0 }; ///< Starting RoPE position index (`kvPosStart + 1`).
        bool computeLogits { false }; ///< When `true`, computes logits for the last token into `bufLogits`.
    };

    /// @brief Host-packed recurrent/PLE/KV snapshot for `Qwen4ExpModelRunner` prefix reuse (`REQ-018-05`, `REQ-019-01`).
    /// @satisfies REQ-019-03
    struct PrefixSnapshot {
        std::vector<std::uint32_t> tokens; ///< Exact prompt token prefix corresponding to this snapshot.
        std::uint64_t lastUsedTick { 0 }; ///< Monotonic LRU access tick.
        std::vector<std::vector<std::byte>> convStates; ///< Raw `convState` bytes per recurrent layer.
        std::vector<std::vector<std::byte>> ssmStates; ///< Packed `ssmState` bytes per recurrent layer.
        std::vector<std::vector<float>> pleConvHistories; ///< PLE conv1d ring history per PLE layer.
        std::vector<std::uint32_t> tokHistory; ///< Token ID history for PLE n-gram hashing.
        std::vector<std::vector<std::byte>> kCaches; ///< Raw `kCache[0..S*kvRowBytes)` per full-attn layer.
        std::vector<std::vector<std::byte>> vCaches; ///< Raw `vCache[0..S*kvRowBytes)` per full-attn layer.
        std::vector<std::vector<std::byte>> mtpKCaches; ///< Raw MTP `kCache[0..(S-1)*kvRowBytes)` (`1` in PP, `tpSize` in TP, `REQ-019-01`).
        std::vector<std::vector<std::byte>> mtpVCaches; ///< Raw MTP `vCache[0..(S-1)*kvRowBytes)` (`1` in PP, `tpSize` in TP, `REQ-019-01`).
        std::vector<float> mtpLastHidden; ///< Last trunk `res_hc` `[hcDim]` captured at snapshot end (`REQ-019-01`).
        std::vector<std::vector<std::byte>> qsaRawRings; ///< QSA `idxKRawRing` bytes per QSA layer/shard (`REQ-019-01`).
        std::vector<std::vector<std::byte>> qsaPoolCaches; ///< QSA `idxKPoolCache` bytes per QSA layer/shard (`REQ-019-01`).
        std::optional<DFlash2Drafter::Snapshot> dflashSnap; ///< Optional DFlash2 sliding-window KV snapshot (`REQ-021-02`).
        std::size_t totalBytes { 0 }; ///< Total resident host bytes for this snapshot.
        bool isSystemCheckpoint { false }; ///< Prevents conversation extension from overwriting a cached system prefix (`REQ-019-43`).
    };

    /// @brief Character-to-token boundary marker at a ChatML `<|im_start|>` delimiter (`REQ-019-07`).
    /// @satisfies REQ-019-03
    struct PromptTokenBoundary {
        std::size_t charOffset { 0 }; ///< UTF-8 byte offset in `m_cachedPromptText`.
        std::size_t tokenOffset { 0 }; ///< Corresponding token count in `m_cachedPromptIds`.
    };
};

} // namespace herald::runner
