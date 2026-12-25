// REQ-019-05, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace herald::runner {

namespace {

    using PosBatch    = std::pair<std::size_t, std::size_t>;
    using DimPair     = std::pair<std::size_t, std::size_t>;
    using TopKIds     = std::array<std::size_t, 16>;
    using TopKWeights = std::array<float, 16>;

    /// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-05`).
    /// @param[in] gateType Gate tensor quantization type.
    /// @param[in] upType Up tensor quantization type.
    /// @return `true` when `gateType == upType` and matches `Q4_K`, `Q5_K`, or `IQ4_XS`.
    /// @throws None (noexcept).
    [[nodiscard]] bool supportsFusedMoeSwiGluBatch(gguf::TensorType gateType, gguf::TensorType upType) noexcept
    {
        if (gateType != upType) {
            return false;
        }
        return (gateType == gguf::TensorType::Q4_K)
            || (gateType == gguf::TensorType::Q5_K)
            || (gateType == gguf::TensorType::IQ4_XS)
            || (gateType == gguf::TensorType::IQ2_XXS)
            || (gateType == gguf::TensorType::IQ2_XS)
            || (gateType == gguf::TensorType::IQ2_S)
            || (gateType == gguf::TensorType::IQ3_XXS)
            || (gateType == gguf::TensorType::IQ3_S)
            || (gateType == gguf::TensorType::IQ1_M);
    }

    /// @brief Descriptor for batched `matMat` kernel dispatch (`REQ-019-05`).
    struct MatMatCall {
        compute::BufferId dst { compute::invalidBufferId };
        compute::BufferId id { compute::invalidBufferId };
        gguf::TensorType type { gguf::TensorType::F32 };
        std::size_t rows { 0 };
        std::size_t cols { 0 };
        compute::BufferId mat { compute::invalidBufferId };
        std::size_t batch { 0 };
    };

    /// @brief Dispatches `F32`/`F16`/`Q8_0` `matMat` kernels (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] call Matrix-matrix call descriptor.
    /// @return Compute backend result, or `NotSupported`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, compute::ErrorCode> dispatchMatMatBase(
        compute::Backend& backend,
        const MatMatCall& call) noexcept
    {
        switch (call.type) {
        case gguf::TensorType::F32:
            return backend.matMatF32({ call.dst, call.id, call.mat, call.rows, call.cols, call.batch });
        case gguf::TensorType::F16:
            return backend.matMatF16({ call.dst, call.id, call.mat, call.rows, call.cols, call.batch });
        case gguf::TensorType::Q8_0:
            return backend.matMatQ80({ call.dst, call.id, call.mat, call.rows, call.cols, call.batch });
        default:
            return std::unexpected(compute::ErrorCode::NotSupported);
        }
    }

    /// @brief Dispatches `Q4_K`/`Q5_K`/`Q6_K` `matMat` kernels (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] call Matrix-matrix call descriptor.
    /// @return Compute backend result, or `NotSupported`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, compute::ErrorCode> dispatchMatMatKQuant(
        compute::Backend& backend,
        const MatMatCall& call) noexcept
    {
        switch (call.type) {
        case gguf::TensorType::Q4_K:
            return backend.matMatQ4K({ call.dst, call.id, call.mat, call.rows, call.cols, call.batch });
        case gguf::TensorType::Q5_K:
            return backend.matMatQ5K({ call.dst, call.id, call.mat, call.rows, call.cols, call.batch });
        case gguf::TensorType::Q6_K:
            return backend.matMatQ6K({ call.dst, call.id, call.mat, call.rows, call.cols, call.batch });
        case gguf::TensorType::IQ4_XS:
            return backend.matMatIQ4XS({ call.dst, call.id, call.mat, call.rows, call.cols, call.batch });
        default:
            return std::unexpected(compute::ErrorCode::NotSupported);
        }
    }

    /// @brief Allocates a float32 backend buffer when `out` is currently invalid (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] elems Element count.
    /// @param[in,out] out Target handle.
    /// @return `true` if already valid or allocation succeeds.
    /// @throws None (noexcept).
    [[nodiscard]] bool allocF32IfInvalid(compute::Backend& backend, std::size_t elems, compute::BufferId& out) noexcept
    {
        if (out != compute::invalidBufferId) {
            return true;
        }
        const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
        if (!id) {
            return false;
        }
        out.value = id->value;
        return true;
    }

    /// @brief Allocates a raw-byte backend buffer when `out` is currently invalid (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] byteCount Requested size in bytes.
    /// @param[in,out] out Target handle.
    /// @return `true` if already valid or allocation succeeds.
    /// @throws None (noexcept).
    [[nodiscard]] bool allocBytesIfInvalid(compute::Backend& backend, std::size_t byteCount, compute::BufferId& out) noexcept
    {
        if (out != compute::invalidBufferId) {
            return true;
        }
        const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(byteCount);
        if (!id) {
            return false;
        }
        out.value = id->value;
        return true;
    }

    /// @brief Builds the causal PLE n-gram window ending at `tokIdx` (`REQ-019-05`).
    /// @param[in] priorHistory Prior token history.
    /// @param[in] tokens Current batch token span.
    /// @param[in] tokIdx Index into `tokens`.
    /// @param[in] nGram Configured n-gram order.
    /// @param[in] eos EOS token ID resetting the window.
    /// @return Fixed context buffer filled with token IDs or `eos`.
    /// @throws None (noexcept).
    [[nodiscard]] std::array<std::uint64_t, 8> buildBatchPleContext(
        std::span<const std::uint32_t> priorHistory,
        std::span<const std::uint32_t> tokens,
        std::size_t tokIdx,
        std::size_t nGram,
        std::uint64_t eos) noexcept
    {
        std::array<std::uint64_t, 8> ctx { };
        ctx[0]                      = tokens[tokIdx];
        bool cut                    = false;
        const std::size_t totalPrev = priorHistory.size() + tokIdx;
        for (std::size_t s = 1; (s < nGram) && (s < ctx.size()); ++s) {
            if (cut || (s > totalPrev)) {
                cut    = true;
                ctx[s] = eos;
                continue;
            }
            const std::size_t absIdx = totalPrev - s;
            std::uint32_t prev       = static_cast<std::uint32_t>(eos);
            if (absIdx < priorHistory.size()) {
                prev = priorHistory[absIdx];
            } else if ((absIdx >= priorHistory.size()) && ((absIdx - priorHistory.size()) < tokens.size())) {
                prev = tokens[absIdx - priorHistory.size()];
            } else {
                // Keep prev at 0 (no boundary cut) when absIdx precedes the history window.
            }
            cut    = (prev == eos);
            ctx[s] = cut ? eos : prev;
        }
        return ctx;
    }

    /// @brief Selects top-K experts and normalizes their weights (`REQ-019-05`).
    /// @param[in,out] probs Router probabilities (clobbered to `-1.0F`).
    /// @param[in] count Expert count.
    /// @param[in] topK Number of experts to pick.
    /// @param[out] topIds Selected expert indices.
    /// @param[out] topWeights Normalized weights.
    /// @throws None (noexcept).
    void selectTopKBatch(
        std::vector<float>& probs,
        std::size_t count,
        std::size_t topK,
        TopKIds& topIds,
        TopKWeights& topWeights) noexcept
    {
        float topSum = 0.0F;
        for (std::size_t k = 0; k < topK; ++k) {
            std::size_t bestIdx = 0;
            float bestProb      = -1.0F;
            for (std::size_t e = 0; e < count; ++e) {
                if (probs[e] > bestProb) {
                    bestProb = probs[e];
                    bestIdx  = e;
                }
            }
            topIds[k]     = bestIdx;
            topWeights[k] = bestProb;
            topSum += bestProb;
            probs[bestIdx] = -1.0F;
        }
        const float invTop = (topSum > 0.0F) ? (1.0F / topSum) : 0.0F;
        for (std::size_t k = 0; k < topK; ++k) {
            topWeights[k] *= invTop;
        }
    }

    /// @brief Ensures one cold-expert staging slot has at least `bytes` capacity (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in,out] slot Buffer handle in the 2-slot ring.
    /// @param[in,out] cap Capacity tracker.
    /// @param[in] bytes Required byte count.
    /// @throws None (noexcept).
    void ensureStagingSlot(compute::Backend& backend, compute::BufferId& slot, std::size_t& cap, std::size_t bytes) noexcept
    {
        if (slot != compute::invalidBufferId && (cap >= bytes)) {
            return;
        }
        detail::releaseComputeBuffer(backend, slot);
        const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(bytes);
        if (id) {
            slot.value = id->value;
            cap        = bytes;
        }
    }

    /// @brief Applies softmax in-place over `logits[0..count)` (`REQ-019-05`).
    /// @param[in,out] logits Raw logits overwritten with probabilities.
    /// @param[in] count Number of experts.
    /// @throws None (noexcept).
    void softmaxBatchInPlace(std::vector<float>& logits, std::size_t count) noexcept
    {
        float maxLogit = -std::numeric_limits<float>::infinity();
        for (std::size_t e = 0; e < count; ++e) {
            maxLogit = std::max(maxLogit, logits[e]);
        }
        float sumExp = 0.0F;
        for (std::size_t e = 0; e < count; ++e) {
            logits[e] = std::exp(logits[e] - maxLogit);
            sumExp += logits[e];
        }
        const float inv = 1.0F / sumExp;
        for (std::size_t e = 0; e < count; ++e) {
            logits[e] *= inv;
        }
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing batched prefill execution (`REQ-019-05`).
struct BatchOps {
    using DeviceSlot   = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using PleKeyVal    = std::pair<float*, const float*>;

    /// @brief Buffer triplet for host CPU MoE fallback (`REQ-019-05`).
    struct HostMoeTokenBufs {
        const float* mixed { nullptr }; ///< Mixed hidden vector `[hiddenDim]`.
        const float* shOut { nullptr }; ///< Shared expert output `[hiddenDim]`.
        float* blkOut { nullptr }; ///< Output accumulator `[hiddenDim]`.
    };

    /// @brief Derived buffer dimensions for `ensureBatchBuffers` (`REQ-019-05`).
    struct BatchBufDims {
        std::size_t batchCap { 1 };
        std::size_t hcDim { 0 };
        std::size_t effSsmV { 0 };
        std::size_t effQHeads { 0 };
        std::size_t effKvHeads { 0 };
        std::size_t effExpFfn { 0 };
        std::size_t effShFfn { 0 };
        std::size_t convDim { 0 };
        std::size_t valDim { 0 };
        std::size_t qDim { 0 };
        std::size_t kvDim { 0 };
        std::size_t pleTotalDim { 0 };
    };

    /// @brief Computes `BatchBufDims` from runner geometry (`REQ-019-05`).
    [[nodiscard]] static BatchBufDims computeBatchDims(const Qwen4ExpModelRunner& runner) noexcept
    {
        const Qwen4ExpConfig& c  = runner.m_config;
        const std::size_t effG   = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(c.ssmGroupCount);
        const std::size_t effV   = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(c.ssmTimeStepRank);
        const std::size_t effQ   = runner.m_tensorParallel ? runner.m_tpLocalQHeads : static_cast<std::size_t>(c.numQHeads);
        const std::size_t effKv  = runner.m_tensorParallel ? runner.m_tpLocalKVHeads : static_cast<std::size_t>(c.numKVHeads);
        const std::size_t valDim = effV * c.ssmStateSize;
        return BatchBufDims {
            .batchCap    = std::clamp<std::size_t>(std::max(runner.m_options.maxPrefillBatch, Qwen4ExpModelRunner::kMaxSpecBatch), 1, Qwen4ExpModelRunner::kMaxPrefillBatch),
            .hcDim       = static_cast<std::size_t>(c.hcCount) * c.hiddenDim,
            .effSsmV     = effV,
            .effQHeads   = effQ,
            .effKvHeads  = effKv,
            .effExpFfn   = runner.m_tensorParallel ? runner.m_tpLocalExpFfn : static_cast<std::size_t>(c.expertFfnDim),
            .effShFfn    = runner.m_tensorParallel ? runner.m_tpLocalShFfn : static_cast<std::size_t>(c.sharedExpertFfnDim),
            .convDim     = effG * c.ssmStateSize * 2 + valDim,
            .valDim      = valDim,
            .qDim        = effQ * c.headDim,
            .kvDim       = effKv * c.headDim,
            .pleTotalDim = c.pleHeadOffsets.size() * c.pleEmbedDim
        };
    }

    /// @brief Allocates a table of `(elemCount, targetBuf)` F32 batch scratch buffers (`REQ-019-05`).
    template <std::size_t N>
    [[nodiscard]] static bool allocF32Table(compute::Backend& bk, const std::array<std::pair<std::size_t, compute::BufferId*>, N>& specs) noexcept
    {
        return std::all_of(specs.begin(), specs.end(), [&bk](const std::pair<std::size_t, compute::BufferId*>& s) noexcept {
            return allocF32IfInvalid(bk, s.first, *s.second);
        });
    }

    /// @brief Returns `true` when any device MoE layer on `dev` requires unfused `bufBatchMoeUp` (`REQ-019-05`).
    [[nodiscard]] static bool deviceNeedsBatchMoeUp(const Qwen4ExpModelRunner& runner, const DeviceSlot& dev) noexcept
    {
        const auto needsUnfused = [](const LayerWeights& layer) noexcept {
            return !supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type);
        };
        if (runner.m_tensorParallel) {
            return std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) noexcept {
                if (!needsUnfused(layer)) {
                    return false;
                }
                return std::any_of(layer.shards.begin(), layer.shards.end(), [&](const Qwen4ExpModelRunner::LayerShard& sh) noexcept {
                    return sh.moeOnDevice ? (&runner.m_devices[sh.deviceIdx] == &dev) : false;
                });
            });
        }
        const bool trunkNeeds = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) noexcept {
            if (!layer.moeOnDevice) {
                return false;
            }
            return (&runner.m_devices[layer.deviceIdx] == &dev) ? needsUnfused(layer) : false;
        });
        if (trunkNeeds) {
            return true;
        }
        if (!runner.m_mtpActive || !runner.m_mtp.has_value()) {
            return false;
        }
        return runner.m_mtp->layer.moeOnDevice ? needsUnfused(runner.m_mtp->layer) : false;
    }

    /// @brief Allocates core Hyper-Connection and MoE batch scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocCoreBatchBufs(const Qwen4ExpConfig& c, DeviceSlot& dev, const BatchBufDims& d, bool needsMoeUp) noexcept
    {
        const std::size_t b    = d.batchCap;
        const std::size_t topK = c.expertUsedCount;
        const std::array<std::pair<std::size_t, compute::BufferId*>, 14> specs { {
            { b * d.hcDim, &dev.bufBatchResHc },
            { b * d.hcDim, &dev.bufBatchHcIn },
            { b * (c.hcLowRank + c.hcCount), &dev.bufBatchHcLo },
            { b * c.hcLowRank, &dev.bufBatchHcLoOnly },
            { b * d.hcDim, &dev.bufBatchHcGate },
            { b * c.hiddenDim, &dev.bufBatchMixed },
            { b * c.hiddenDim, &dev.bufBatchBlockOut },
            { b * c.expertCount, &dev.bufBatchRouterLogits },
            { b * topK, &dev.bufBatchExpWeights },
            { b, &dev.bufBatchShGateScalar },
            { b * topK * d.effExpFfn, &dev.bufBatchMoeGate },
            { b * topK * c.hiddenDim, &dev.bufBatchMoeOut },
            { b * d.effShFfn, &dev.bufBatchShGate },
            { b * d.effShFfn, &dev.bufBatchShUp },
        } };
        return allocF32Table(*dev.backend, specs) && (!needsMoeUp || allocF32IfInvalid(*dev.backend, b * topK * d.effExpFfn, dev.bufBatchMoeUp));
    }

    /// @brief Allocates recurrent and full-attention batch scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocLayerBatchBufs(DeviceSlot& dev, const BatchBufDims& d) noexcept
    {
        const std::size_t b = d.batchCap;
        const std::array<std::pair<std::size_t, compute::BufferId*>, 15> specs { {
            { b * (d.convDim + d.valDim), &dev.bufBatchQkvGate },
            { b * d.effSsmV * 2, &dev.bufBatchBetaAlpha },
            { b * d.convDim, &dev.bufBatchConvOut },
            { b * d.valDim, &dev.bufBatchGdnQ },
            { b * d.valDim, &dev.bufBatchGdnK },
            { b * d.valDim, &dev.bufBatchGdnV },
            { b * d.effSsmV, &dev.bufBatchDecay },
            { b * d.effSsmV, &dev.bufBatchBeta },
            { b * d.valDim, &dev.bufBatchGdnOut },
            { b * d.qDim * 2, &dev.bufBatchQFull },
            { b * d.qDim, &dev.bufBatchQ },
            { b * d.qDim, &dev.bufBatchQGate },
            { b * d.kvDim, &dev.bufBatchK },
            { b * d.kvDim, &dev.bufBatchV },
            { b * d.qDim, &dev.bufBatchAttnOut },
        } };
        return allocF32Table(*dev.backend, specs);
    }

    /// @brief Allocates routing index byte buffers for batched MoE (`REQ-019-05`).
    [[nodiscard]] static bool allocBatchIndexBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, std::size_t b) noexcept
    {
        const std::size_t topK = c.expertUsedCount;
        return allocBytesIfInvalid(bk, b * topK * sizeof(std::uint32_t), dev.bufBatchExpIds)
            && allocBytesIfInvalid(bk, (c.expertCount + 1) * sizeof(std::uint32_t), dev.bufBatchExpOffsets)
            && allocBytesIfInvalid(bk, b * topK * sizeof(std::uint32_t), dev.bufBatchSortedSlots);
    }

    /// @brief Allocates index, TP All-Reduce, PLE, MTP, and QSA auxiliary batch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocAuxBatchBufs(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const BatchBufDims& d, bool needsPle) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t b     = d.batchCap;
        compute::Backend& bk    = *dev.backend;
        const bool tpOk         = !runner.m_tensorParallel || allocBytesIfInvalid(bk, b * c.hiddenDim * sizeof(std::uint16_t), dev.bufBatchAllReduceF16);
        const bool pleOk        = !(needsPle && (d.pleTotalDim > 0)) || allocPleBatchBufs(c, bk, dev, d);
        const bool mtpOk        = !runner.m_mtpActive || (allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchMtpENorm) && allocF32IfInvalid(bk, b * d.hcDim * 2, dev.bufBatchMtpEhIn));
        const bool qsaOk        = !runner.m_qsaActive || allocQsaBatchBufs(c, bk, dev, b);
        return tpOk && allocBatchIndexBufs(c, bk, dev, b) && pleOk && mtpOk && qsaOk;
    }

    /// @brief Allocates optional batched PLE scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocPleBatchBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, const BatchBufDims& d) noexcept
    {
        const std::size_t b = d.batchCap;
        return allocF32IfInvalid(bk, b * d.pleTotalDim, dev.bufBatchPleEmb)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleKey)
            && allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchPleVal)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleGated)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleConvIn);
    }

    /// @brief Allocates optional QSA indexer scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocQsaBatchBufs(const Qwen4ExpConfig& c, compute::Backend& bk, DeviceSlot& dev, std::size_t b) noexcept
    {
        if ((c.indexerHeadCount == 0) || (c.indexerKeyLength == 0) || (c.indexerCompressRatio == 0) || (c.indexerTopK == 0)) {
            return true;
        }
        const std::size_t idxDim   = c.indexerKeyLength;
        const std::size_t idxHeads = c.indexerHeadCount;
        const std::size_t maxSel   = (c.indexerTopK / c.indexerCompressRatio) * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
        return allocF32IfInvalid(bk, idxDim, dev.bufIdxKRaw)
            && allocF32IfInvalid(bk, idxHeads * idxDim, dev.bufIdxQ)
            && allocF32IfInvalid(bk, b * idxDim, dev.bufBatchIdxKRaw)
            && allocF32IfInvalid(bk, b * idxHeads * idxDim, dev.bufBatchIdxQ)
            && allocBytesIfInvalid(bk, maxSel * sizeof(std::uint32_t), dev.bufQsaSelIdx)
            && allocBytesIfInvalid(bk, sizeof(std::uint32_t), dev.bufQsaSelCnt)
            && allocBytesIfInvalid(bk, b * maxSel * sizeof(std::uint32_t), dev.bufBatchQsaSelIdx)
            && allocBytesIfInvalid(bk, b * sizeof(std::uint32_t), dev.bufBatchQsaSelCnt);
    }

    /// @brief Gathers and dequantizes PLE n-gram rows for token index `t` (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> gatherPleRow(
        const Qwen4ExpModelRunner& runner,
        const std::array<std::uint64_t, 8>& ctx,
        float* embOut) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        for (std::size_t n = 2; n <= c.pleNgramSize; ++n) {
            std::uint64_t mixed = ctx[0] * c.pleMultipliers[0];
            for (std::size_t j = 1; j < n; ++j) {
                mixed ^= ctx[j] * c.pleMultipliers[j];
            }
            const std::size_t baseHead = (n - 2) * c.pleHeadsPerNgram;
            for (std::size_t g = 0; g < c.pleHeadsPerNgram; ++g) {
                const std::size_t hi    = baseHead + g;
                const std::uint64_t row = (mixed % c.pleHeadVocabSizes[hi]) + c.pleHeadOffsets[hi];
                if (row >= runner.m_pleTable.ne1) {
                    return std::unexpected(detail::runnerError("PLE row index out of range", "invalid_ple_row"));
                }
                if (!runner.dequantizePleRow(row, c.pleEmbedDim, embOut + hi * c.pleEmbedDim)) {
                    return std::unexpected(detail::runnerError("Unsupported or unreadable PLE table row", "unsupported_type"));
                }
            }
        }
        return { };
    }

    /// @brief Applies one token's host PLE gating and dilated conv1d update (`REQ-019-05`).
    static void applyPleBatchHostStep(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        float* resHc,
        const PleKeyVal& keyVal) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t hc    = c.hcCount;
        const std::size_t h     = c.hiddenDim;
        const std::size_t hcDim = hc * h;
        const detail::GroupedNormShape shape { hc, h, c.rmsEps };
        float* pleKey = keyVal.first;
        detail::groupedRmsNorm(pleKey, layer.pleNormKey, shape, pleKey);
        detail::groupedRmsNorm(resHc, layer.pleNormQuery, shape, runner.m_hPleQNorm.data());
        const float scale = 1.0F / std::sqrt(static_cast<float>(h));
        for (std::size_t s = 0; s < hc; ++s) {
            float dot = 0.0F;
            for (std::size_t d = 0; d < h; ++d) {
                dot += pleKey[s * h + d] * runner.m_hPleQNorm[s * h + d];
            }
            const float mag  = std::sqrt(std::max(std::abs(dot * scale), 1e-6F));
            const float sgn  = (dot > 0.0F) ? 1.0F : ((dot < 0.0F) ? -1.0F : 0.0F);
            const float gate = detail::sigmoid(sgn * mag);
            for (std::size_t d = 0; d < h; ++d) {
                runner.m_hPleGated[s * h + d] = keyVal.second[d] * gate;
            }
        }
        detail::groupedRmsNorm(runner.m_hPleGated.data(), layer.pleNormConv, shape, runner.m_hPleConvIn.data());
        const std::size_t kern    = c.pleConvKernel;
        const std::size_t dil     = c.pleNgramSize;
        const std::size_t histLen = (kern - 1) * dil;
        for (std::size_t ch = 0; ch < hcDim; ++ch) {
            float acc = layer.pleConv1d[ch * kern + (kern - 1)] * runner.m_hPleConvIn[ch];
            for (std::size_t k = 0; k + 1 < kern; ++k) {
                acc += layer.pleConv1d[ch * kern + k] * layer.pleConvHistory[(k * dil) * hcDim + ch];
            }
            resHc[ch] += runner.m_hPleGated[ch] + detail::silu(acc);
        }
        if (histLen > 1) {
            std::memmove(layer.pleConvHistory.data(), layer.pleConvHistory.data() + hcDim, (histLen - 1) * hcDim * sizeof(float));
        }
        std::memcpy(layer.pleConvHistory.data() + (histLen - 1) * hcDim, runner.m_hPleConvIn.data(), hcDim * sizeof(float));
    }

    /// @brief Runs GPU grouped routed MoE projections (`batch >= 2 && !useTiered`) (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeGroupedDevice(
        const Qwen4ExpConfig& c,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t active) noexcept
    {
        const std::expected<void, herald::types::APIError> s = detail::wrapCompute(dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, c.expertCount));
        if (!s) {
            return s;
        }
        if (supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type)) {
            const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeGroupedFusedSwiGlu({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
            if (!f) {
                return f;
            }
        } else {
            const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
            if (!g) {
                return g;
            }
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * c.expertFfnDim));
            if (!sm) {
                return sm;
            }
        }
        return detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.hiddenDim, c.expertFfnDim, c.expertCount, active, 1 }));
    }

    /// @brief Runs GPU tiered or non-grouped routed MoE projections (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDirectDevice(
        const Qwen4ExpConfig& c,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t active,
        bool useTiered) noexcept
    {
        const bool canFuse                                    = supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type);
        const std::expected<void, herald::types::APIError> gu = canFuse
            ? (useTiered
                      ? detail::wrapCompute(dev.backend->moeFusedSwiGluTiered({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, c.expertUsedCount }))
                      : detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, c.expertUsedCount })))
            : runMoeDirectUnfused(c, dev, layer, active, useTiered);
        if (!gu) {
            return gu;
        }
        return useTiered
            ? detail::wrapCompute(dev.backend->moeMatVecTiered({ dev.bufBatchMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, c.expertFfnDim, active, true, 1 }))
            : detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, c.expertFfnDim, active, true, 1 }));
    }

    /// @brief Runs unfused gate, up, and `siluMul` direct MoE projections (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDirectUnfused(
        const Qwen4ExpConfig& c,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t active,
        bool useTiered) noexcept
    {
        const std::expected<void, compute::ErrorCode> g = useTiered
            ? dev.backend->moeMatVecTiered({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount })
            : dev.backend->moeMatVec({ dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount });
        if (!g) {
            return detail::wrapCompute(g);
        }
        const std::expected<void, compute::ErrorCode> u = useTiered
            ? dev.backend->moeMatVecTiered({ dev.bufBatchMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount })
            : dev.backend->moeMatVec({ dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount });
        if (!u) {
            return detail::wrapCompute(u);
        }
        return detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * c.expertFfnDim));
    }

    /// @brief Runs GPU batched Sparse MoE and gated shared expert (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeBatchDevice(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c                               = runner.m_config;
        const std::size_t active                              = batch * c.expertUsedCount;
        const std::expected<void, herald::types::APIError> r2 = runner.matMat(dev, dev.bufBatchRouterLogits, layer.routerWeightDev, dev.bufBatchMixed, batch);
        if (!r2) {
            return r2;
        }
        const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, c.expertCount, c.expertUsedCount, batch }));
        if (!tk2) {
            return tk2;
        }
        const bool useTiered                                  = (layer.expertRemapDev != compute::invalidBufferId);
        const bool useGrouped                                 = (batch >= 2U) && !useTiered;
        const std::expected<void, herald::types::APIError> ex = useGrouped
            ? runMoeGroupedDevice(c, dev, layer, active)
            : runMoeDirectDevice(c, dev, layer, active, useTiered);
        if (!ex) {
            return ex;
        }
        const std::expected<void, herald::types::APIError> sh2 = runSharedExpertBatch(runner, dev, layer, batch);
        if (!sh2) {
            return sh2;
        }
        const std::expected<void, herald::types::APIError> sg = runner.matMat(dev, dev.bufBatchShGateScalar, layer.sharedGateWeightDev, dev.bufBatchMixed, batch);
        if (!sg) {
            return sg;
        }
        return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, c.hiddenDim, c.expertUsedCount, batch }));
    }

    /// @brief Runs batched GPU shared expert (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertBatch(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t batch) noexcept
    {
        const std::expected<void, herald::types::APIError> g2 = runner.matMat(dev, dev.bufBatchShGate, layer.gateShexp, dev.bufBatchMixed, batch);
        if (!g2) {
            return g2;
        }
        const std::expected<void, herald::types::APIError> u2 = runner.matMat(dev, dev.bufBatchShUp, layer.upShexp, dev.bufBatchMixed, batch);
        if (!u2) {
            return u2;
        }
        const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * runner.m_config.sharedExpertFfnDim));
        if (!sm) {
            return sm;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, layer.downShexp, dev.bufBatchShGate, batch);
    }

    /// @brief Combines shared expert and weighted routed expert outputs on host (`REQ-019-05`).
    static void combineHostMoeOutputs(
        const Qwen4ExpModelRunner& runner,
        const LayerWeights& layer,
        const HostMoeTokenBufs& bufs,
        const TopKWeights& topWeights) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        float shDot             = 0.0F;
        for (std::size_t d = 0; d < c.hiddenDim; ++d) {
            shDot += layer.sharedGateWeight[d] * bufs.mixed[d];
        }
        const float shScale = detail::sigmoid(shDot);
        for (std::size_t d = 0; d < c.hiddenDim; ++d) {
            float acc = bufs.shOut[d] * shScale;
            for (std::size_t k = 0; k < c.expertUsedCount; ++k) {
                acc += runner.m_hExpOut[k][d] * topWeights[k];
            }
            bufs.blkOut[d] = acc;
        }
    }

    /// @brief Computes one token's host CPU MoE output in batched fallback (`REQ-019-05`).
    static void runHostMoeToken(
        Qwen4ExpModelRunner& runner,
        const LayerWeights& layer,
        const float* mixed,
        const float* shOut,
        float* blkOut) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        for (std::size_t e = 0; e < c.expertCount; ++e) {
            const float* w = layer.routerWeight.data() + e * c.hiddenDim;
            float dot      = 0.0F;
            for (std::size_t d = 0; d < c.hiddenDim; ++d) {
                dot += w[d] * mixed[d];
            }
            runner.m_hRouterLogits[e] = dot;
        }
        softmaxBatchInPlace(runner.m_hRouterLogits, c.expertCount);
        TopKIds topIds { };
        TopKWeights topWeights { };
        selectTopKBatch(runner.m_hRouterLogits, c.expertCount, c.expertUsedCount, topIds, topWeights);
        runner.m_expertPool.parallelFor(c.expertUsedCount, [&](std::size_t k) {
            const std::size_t e    = topIds[k];
            const std::byte* gBase = layer.gateExps.data + e * c.expertFfnDim * layer.gateExps.rowBytes;
            const std::byte* uBase = layer.upExps.data + e * c.expertFfnDim * layer.upExps.rowBytes;
            const std::byte* dBase = layer.downExps.data + e * c.hiddenDim * layer.downExps.rowBytes;
            float* inter           = runner.m_hExpInter[k].data();
            float* out             = runner.m_hExpOut[k].data();
            for (std::size_t r = 0; r < c.expertFfnDim; ++r) {
                const float g = compute::dotQuantizedRow(gBase + r * layer.gateExps.rowBytes, layer.gateExps.type, mixed, c.hiddenDim);
                const float u = compute::dotQuantizedRow(uBase + r * layer.upExps.rowBytes, layer.upExps.type, mixed, c.hiddenDim);
                inter[r]      = detail::silu(g) * u;
            }
            for (std::size_t r = 0; r < c.hiddenDim; ++r) {
                out[r] = compute::dotQuantizedRow(dBase + r * layer.downExps.rowBytes, layer.downExps.type, inter, c.expertFfnDim);
            }
        });
        combineHostMoeOutputs(runner, layer, HostMoeTokenBufs { mixed, shOut, blkOut }, topWeights);
    }

    /// @brief Runs batched QKV/beta/alpha projections for recurrent layers (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectBatchRecurrent(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t batch) noexcept
    {
        const std::expected<void, herald::types::APIError> ok1 = runner.matMat(dev, dev.bufBatchQkvGate, layer.attnQkvGate, dev.bufBatchMixed, batch);
        if (!ok1) {
            return ok1;
        }
        return runner.matMat(dev, dev.bufBatchBetaAlpha, layer.ssmBetaAlpha, dev.bufBatchMixed, batch);
    }

    /// @brief Runs batched recurrent Gated DeltaNet sublayer (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchRecurrent(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c                                 = runner.m_config;
        const std::size_t valDim                                = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t convDim                               = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim;
        const std::size_t qkvGateStride                         = convDim + valDim;
        const std::expected<void, herald::types::APIError> proj = projectBatchRecurrent(runner, dev, layer, batch);
        if (!proj) {
            return proj;
        }
        // REQ-019-05: strided views eliminate four copyFloatSliceBatch launches per DeltaNet layer.
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatch({ dev.bufBatchConvOut, layer.convState, dev.bufBatchQkvGate, layer.ssmConv1d.id, convDim, c.ssmConvKernel, batch, qkvGateStride, 0 }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, layer.ssmDtBias.id, layer.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, batch, c.ssmTimeStepRank * 2, c.ssmTimeStepRank, 0 }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatch({ dev.bufBatchGdnOut, layer.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, c.ssmTimeStepRank, c.ssmStateSize, batch }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchQkvGate, layer.ssmNorm.id, batch * c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, convDim, qkvGateStride, c.ssmTimeStepRank }));
        if (!ok2) {
            return ok2;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, layer.ssmOut, dev.bufBatchGdnOut, batch);
    }

    /// @brief Runs batched QSA sparse or dense attention core (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttnCore(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        if (!layer.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
        }
        const std::size_t cr                                   = c.indexerCompressRatio;
        const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
        const std::expected<void, herald::types::APIError> ok6 = runner.matMat(dev, dev.bufBatchIdxKRaw, layer.indexKProj, dev.bufBatchMixed, posBatch.second);
        if (!ok6) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ layer.idxKPoolCache, layer.idxKRawRing, dev.bufBatchIdxKRaw, layer.indexKNorm.id, posBatch.first, posBatch.second, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        if (posBatch.first + posBatch.second <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType }));
        }
        const std::expected<void, herald::types::APIError> ok4 = runner.matMat(dev, dev.bufBatchIdxQ, layer.indexQProj, dev.bufBatchMixed, posBatch.second);
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufBatchIdxQ, dev.bufBatchIdxQ, layer.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, layer.idxKPoolCache, posBatch.first, posBatch.second, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
        if (!ok2) {
            return ok2;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse({ dev.bufBatchAttnOut, dev.bufBatchQ, layer.kCache, layer.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, c.numQHeads, c.numKVHeads, c.headDim, posBatch.second, attnScale, runner.m_options.kvCacheType }));
    }

    /// @brief Runs batched full GQA/QSA attention sublayer (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttention(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::expected<void, herald::types::APIError> ok9 = runner.matMat(dev, dev.bufBatchQFull, layer.attnQ, dev.bufBatchMixed, posBatch.second);
        if (!ok9) {
            return ok9;
        }
        const std::expected<void, herald::types::APIError> ok8 = runner.matMat(dev, dev.bufBatchK, layer.attnK, dev.bufBatchMixed, posBatch.second);
        if (!ok8) {
            return ok8;
        }
        const std::expected<void, herald::types::APIError> ok7 = runner.matMat(dev, dev.bufBatchV, layer.attnV, dev.bufBatchMixed, posBatch.second);
        if (!ok7) {
            return ok7;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, layer.attnQNorm.id, c.numQHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ layer.kCache, layer.vCache, dev.bufBatchK, dev.bufBatchV, layer.attnKNorm.id, c.numKVHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps, runner.m_options.kvCacheType }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = runBatchAttnCore(runner, dev, layer, posBatch);
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, posBatch.second * c.numQHeads * c.headDim));
        if (!ok2) {
            return ok2;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, layer.attnOutput, dev.bufBatchAttnOut, posBatch.second);
    }

    /// @brief Returns `true` when cold-only MoE staging is eligible for `layer` (`REQ-019-05`).
    [[nodiscard]] static bool canStageColdMoe(const DeviceSlot& dev, const LayerWeights& layer, std::size_t batch) noexcept
    {
        return (batch >= 32) && layer.moeOnDevice && (layer.coldExpertCount > 0)
            && (layer.vramExpertCount == 0) && (dev.backend->info().kind != compute::BackendKind::CpuReference);
    }

    /// @brief Stages cold-only experts via async SDMA ring when profitable (`REQ-019-05`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryRunStagedColdMoe(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        DimPair ilBatch)
    {
        if (!canStageColdMoe(dev, layer, ilBatch.second)) {
            return false;
        }
        const std::expected<std::size_t, compute::ErrorCode> gB = dev.backend->bufferSize(layer.gateExpsHost);
        const std::expected<std::size_t, compute::ErrorCode> uB = dev.backend->bufferSize(layer.upExpsHost);
        const std::expected<std::size_t, compute::ErrorCode> dB = dev.backend->bufferSize(layer.downExpsHost);
        if (!gB.has_value() || !uB.has_value() || !dB.has_value()) {
            return false;
        }
        const std::size_t ri = ilBatch.first & 1U;
        ensureStagingSlot(*dev.backend, dev.stageGate[ri], dev.stageGateBytes, *gB);
        ensureStagingSlot(*dev.backend, dev.stageUp[ri], dev.stageUpBytes, *uB);
        ensureStagingSlot(*dev.backend, dev.stageDown[ri], dev.stageDownBytes, *dB);
        const bool ready = (dev.stageGate[ri] != compute::invalidBufferId) && (dev.stageUp[ri] != compute::invalidBufferId) && (dev.stageDown[ri] != compute::invalidBufferId);
        if (!ready) {
            return false;
        }
        const std::expected<void, herald::types::APIError> res = dispatchStagedMoeSwap(runner, dev, layer, { *gB, *uB, *dB }, ilBatch);
        return res.has_value() ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(res.error());
    }

    /// @brief Copies cold experts into ring slot, runs `runMoeFfnBatch`, and restores handles (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> dispatchStagedMoeSwap(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        const std::array<std::size_t, 3>& sizes,
        DimPair ilBatch)
    {
        const std::size_t ri                                         = ilBatch.first & 1U;
        const std::expected<compute::FenceId, compute::ErrorCode> f0 = dev.backend->copyBufferAsyncOnTransferQueue({ dev.stageGate[ri], layer.gateExpsHost, 0, 0, sizes[0] });
        const std::expected<compute::FenceId, compute::ErrorCode> f1 = dev.backend->copyBufferAsyncOnTransferQueue({ dev.stageUp[ri], layer.upExpsHost, 0, 0, sizes[1] });
        const std::expected<compute::FenceId, compute::ErrorCode> f2 = dev.backend->copyBufferAsyncOnTransferQueue({ dev.stageDown[ri], layer.downExpsHost, 0, 0, sizes[2] });
        if (f0) {
            (void)dev.backend->enqueueComputeWait(*f0);
        }
        if (f1) {
            (void)dev.backend->enqueueComputeWait(*f1);
        }
        if (f2) {
            (void)dev.backend->enqueueComputeWait(*f2);
        }
        const std::array<compute::BufferId, 4> orig { layer.gateExpsDev, layer.upExpsDev, layer.downExpsDev, layer.expertRemapDev };
        layer.gateExpsDev.value                                   = dev.stageGate[ri].value;
        layer.upExpsDev.value                                     = dev.stageUp[ri].value;
        layer.downExpsDev.value                                   = dev.stageDown[ri].value;
        layer.expertRemapDev.value                                = compute::invalidBufferId.value;
        const std::expected<void, herald::types::APIError> moeRes = runner.runMoeFfnBatch(dev, layer, ilBatch.second);
        layer.gateExpsDev.value                                   = orig[0].value;
        layer.upExpsDev.value                                     = orig[1].value;
        layer.downExpsDev.value                                   = orig[2].value;
        layer.expertRemapDev.value                                = orig[3].value;
        if (f0) {
            dev.backend->releaseFence(*f0);
        }
        if (f1) {
            dev.backend->releaseFence(*f1);
        }
        if (f2) {
            dev.backend->releaseFence(*f2);
        }
        return moeRes;
    }

    /// @brief Finds the unique PLE layer in `[begin, end)` eligible for pre-upload (`REQ-019-05`).
    [[nodiscard]] static std::size_t findPreUploadPle(
        const std::vector<LayerWeights>& layers,
        DimPair range,
        std::size_t targetDev) noexcept
    {
        std::size_t match = range.second;
        for (std::size_t il = range.first; il < range.second; ++il) {
            const LayerWeights& layer = layers[il];
            if (layer.hasPle && layer.pleConvRingDev != compute::invalidBufferId && (layer.deviceIdx == targetDev)) {
                if (match != range.second) {
                    return range.second;
                }
                match = il;
            }
        }
        return match;
    }

    /// @brief Bundled arguments for `runBatchPleIfPresent` (`REQ-019-05`, `CC-002`).
    struct PleBatchArgs {
        std::span<const std::uint32_t> tokens; ///< Current batch token IDs.
        std::span<const std::uint32_t> prior; ///< Prior history token IDs.
        bool preUp { false }; ///< Whether PLE rows are pre-uploaded.
    };

    /// @brief Runs optional PLE batch layer on device or host fallback (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchPleIfPresent(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        const PleBatchArgs& args)
    {
        if (layer.pleConvRingDev != compute::invalidBufferId) {
            return runner.runPleLayerBatchDevice(dev, layer, args.tokens, args.prior, args.preUp);
        }
        const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!d2) {
            return d2;
        }
        const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatch(dev, runner.m_hBatchResHc, layer, args.tokens);
        if (!p) {
            return p;
        }
        return detail::wrapCompute(dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    }

    /// @brief Executes one batched layer step (PLE + HC + Attn/GDN + FFN + fuse) (`REQ-019-05`).
    struct BatchLayerCtx {
        std::span<const std::uint32_t> tokens;
        std::span<const std::uint32_t> prior;
        std::size_t startPos { 0 };
        std::size_t prePle { 0 };
        std::size_t layerEnd { 0 };
        bool allowStagedMoe { false };
        bool normReady { false };
    };

    [[nodiscard]] static std::expected<void, herald::types::APIError> runOneBatchLayer(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        BatchLayerCtx& ctx)
    {
        LayerWeights& layer     = runner.m_layers[il];
        DeviceSlot& dev         = runner.m_devices[layer.deviceIdx];
        const std::size_t batch = ctx.tokens.size();
        if ((runner.m_dflash != nullptr) && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0)) {
            const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufBatchResHc, batch);
            if (!t) {
                return t;
            }
        }
        if (layer.hasPle) {
            const std::expected<void, herald::types::APIError> p = runBatchPleIfPresent(runner, dev, layer, PleBatchArgs { ctx.tokens, ctx.prior, il == ctx.prePle });
            if (!p) {
                return p;
            }
            ctx.normReady = false;
        }
        const std::expected<void, herald::types::APIError> h = ctx.normReady
            ? runner.runHcMixPostNormBatch(dev, layer.hcAttnDownInject, layer.hcAttnUp, batch)
            : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { layer.hcAttnNormDev, layer.hcAttnNormElems, &layer.hcAttnDownInject, &layer.hcAttnUp }, batch);
        if (!h) {
            return h;
        }
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? runBatchRecurrent(runner, dev, layer, batch)
            : runBatchAttention(runner, dev, layer, { ctx.startPos, batch });
        if (!sub) {
            return sub;
        }
        return runBatchLayerFfnAndFuse(runner, dev, il, ctx);
    }

    /// @brief Runs batched FFN and fuses residual + next layer norm (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchLayerFfnAndFuse(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t il,
        BatchLayerCtx& ctx)
    {
        LayerWeights& layer                                    = runner.m_layers[il];
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::size_t batch                                = ctx.tokens.size();
        const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
        if (!rn2) {
            return rn2;
        }
        const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormBatch(dev, layer.hcFfnDownInject, layer.hcFfnUp, batch);
        if (!fm) {
            return fm;
        }
        bool moeDone = false;
        if (ctx.allowStagedMoe) {
            const std::expected<bool, herald::types::APIError> st = tryRunStagedColdMoe(runner, dev, layer, { il, batch });
            if (!st) {
                return std::unexpected(st.error());
            }
            moeDone = *st;
        }
        if (!moeDone) {
            const std::expected<void, herald::types::APIError> moe = runner.runMoeFfnBatch(dev, layer, batch);
            if (!moe) {
                return moe;
            }
        }
        const bool fuseNext = ((il + 1 < ctx.layerEnd) && (runner.m_layers[il + 1].deviceIdx == layer.deviceIdx) && !runner.m_layers[il + 1].hasPle);
        ctx.normReady       = fuseNext;
        return fuseNext
            ? detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, runner.m_layers[il + 1].hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_layers[il + 1].hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }))
            : detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
    }

    /// @brief Advances MTP hidden-state carry after a prefill batch (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> carryBatchMtpState(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& outDev,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos)
    {
        if (!runner.m_mtpActive || !runner.m_mtp.has_value()) {
            return { };
        }
        const std::size_t batch                               = tokens.size();
        const std::size_t hcDim                               = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        const std::size_t lastOff                             = (batch - 1) * hcDim;
        const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufMtpChainHidden, outDev.bufBatchResHc, lastOff, hcDim));
        if (!cs) {
            return cs;
        }
        if (startPos > 0) {
            const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(0, 1), false, false, startPos - 1, startPos, false });
            if (!m) {
                return m;
            }
        }
        if (batch > 1) {
            const std::size_t ropeBase                           = (startPos == 0) ? 1 : (startPos + 1);
            const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(1), false, false, startPos, ropeBase, false });
            if (!m) {
                return m;
            }
        }
        return detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcDim * sizeof(float)));
    }

    /// @brief Finalizes batched prefill logits and MTP hidden state carry (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeBatchOutput(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& outDev,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        std::pair<bool, bool> flags)
    {
        if (flags.first) {
            const std::size_t hcDim   = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
            const std::size_t lastOff = (tokens.size() - 1) * hcDim;
            if (flags.second) {
                const std::expected<void, herald::types::APIError> sl = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufResHc, outDev.bufBatchResHc, lastOff, hcDim));
                if (!sl) {
                    return sl;
                }
            }
            const std::expected<void, herald::types::APIError> hm2 = runner.runHcMixDevice(outDev, runner.m_outputHcNormDev, runner.m_outputHcNormElems, runner.m_outputHcDown, runner.m_outputHcUp);
            if (!hm2) {
                return hm2;
            }
            const std::expected<void, herald::types::APIError> lm = runner.matVec(outDev, outDev.bufLogits, runner.m_lmHead, outDev.bufMixed);
            if (!lm) {
                return lm;
            }
        }
        return carryBatchMtpState(runner, outDev, tokens, startPos);
    }

    /// @brief Embeds `tokens` into `dst` tiled across `hcCount` streams (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedInto(
        const Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::span<float> dst) noexcept
    {
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t hcDim  = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            if (tokens[t] >= runner.m_config.vocabSize) {
                return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
            }
            float* row              = dst.data() + t * hcDim;
            const std::byte* embRow = runner.m_tokEmbd.data + static_cast<std::size_t>(tokens[t]) * runner.m_tokEmbd.rowBytes;
            if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, row)) {
                return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
            }
            for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
                std::memcpy(row + s * hidden, row, hidden * sizeof(float));
            }
        }
        return { };
    }

    /// @brief Transfers prefill residual from `srcDev` to output device (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferToOutputDevice(
        Qwen4ExpModelRunner& runner,
        std::size_t srcDev,
        std::size_t batch,
        bool computeLogits)
    {
        DeviceSlot& outDev      = runner.m_devices[runner.m_outputDeviceIdx];
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        if (runner.m_mtpActive) {
            runner.m_hBatchResHc.resize(batch * hcDim);
            const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
            if (!d) {
                return d;
            }
            return detail::wrapCompute(outDev.backend->upload(outDev.bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
        }
        if (!computeLogits) {
            return { };
        }
        const std::size_t lastOff                             = (batch - 1) * hcDim;
        const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hResHc)), lastOff * sizeof(float)));
        if (!d2) {
            return d2;
        }
        return detail::wrapCompute(outDev.backend->upload(outDev.bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
    }

    /// @brief Pre-uploads the unique PLE embedding table slice before layer 0 (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> preUploadPleIfUnique(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::span<const std::uint32_t> tokens,
        std::span<const std::uint32_t> prior,
        std::size_t prePle)
    {
        if (prePle >= runner.m_layers.size()) {
            return { };
        }
        const std::expected<void, herald::types::APIError> p = runner.preparePleEmbeddingBatchHost(tokens, prior, dev.hBatchPleEmb);
        if (!p) {
            return p;
        }
        return detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(dev.hBatchPleEmb))));
    }

    /// @brief Uploads host PLE embeddings, projects key/value on device, and downloads them (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectAndDownloadPleBatch(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::span<const std::uint32_t> tokens)
    {
        const std::size_t batch       = tokens.size();
        const std::size_t hcDim       = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        const std::size_t pleTotalDim = runner.m_config.pleHeadOffsets.size() * runner.m_config.pleEmbedDim;
        runner.m_hBatchPleEmb.resize(batch * pleTotalDim);
        runner.m_hBatchPleKey.resize(batch * hcDim);
        runner.m_hBatchPleVal.resize(batch * runner.m_config.hiddenDim);
        const std::expected<void, herald::types::APIError> p2 = runner.preparePleEmbeddingBatchHost(tokens, runner.m_tokHistory, runner.m_hBatchPleEmb);
        if (!p2) {
            return p2;
        }
        const std::expected<void, herald::types::APIError> u2 = detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(runner.m_hBatchPleEmb))));
        if (!u2) {
            return u2;
        }
        const std::expected<void, herald::types::APIError> k2 = runner.matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch);
        if (!k2) {
            return k2;
        }
        const std::expected<void, herald::types::APIError> v2 = runner.matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch);
        if (!v2) {
            return v2;
        }
        const std::expected<void, herald::types::APIError> dk = detail::wrapCompute(dev.backend->download(dev.bufBatchPleKey, std::as_writable_bytes(std::span(runner.m_hBatchPleKey))));
        if (!dk) {
            return dk;
        }
        return detail::wrapCompute(dev.backend->download(dev.bufBatchPleVal, std::as_writable_bytes(std::span(runner.m_hBatchPleVal))));
    }

    /// @brief Ensures batched prefill scratch buffers exist on every active device (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> ensureAllDeviceBatchBuffers(Qwen4ExpModelRunner& runner) noexcept
    {
        for (std::size_t d = 0; d < runner.m_devices.size(); ++d) {
            if (runner.m_perDeviceLayerCounts[d] == 0) {
                continue;
            }
            const bool needsPle                                   = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& layer) {
                return (layer.deviceIdx == d) && layer.hasPle;
            });
            const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[d], needsPle);
            if (!ok) {
                return ok;
            }
        }
        return { };
    }

    /// @brief Transfers batched residual between pipeline stages (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> handoffBatchDevice(
        Qwen4ExpModelRunner& runner,
        std::size_t srcDev,
        std::size_t dstDev) noexcept
    {
        const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!d) {
            return d;
        }
        return detail::wrapCompute(runner.m_devices[dstDev].backend->upload(runner.m_devices[dstDev].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
    }

    /// @brief Executes all trunk layers across pipeline stages, returning final device index (`REQ-019-05`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> runAllBatchLayers(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        std::size_t curDev,
        std::size_t prePle)
    {
        BatchLayerCtx ctx { .tokens = tokens, .prior = runner.m_tokHistory, .startPos = startPos, .prePle = prePle, .layerEnd = runner.m_layers.size(), .allowStagedMoe = true, .normReady = false };
        std::size_t onCur = 0;
        for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
            if (runner.m_layers[il].deviceIdx != curDev) {
                const std::expected<void, herald::types::APIError> h = handoffBatchDevice(runner, curDev, runner.m_layers[il].deviceIdx);
                if (!h) {
                    return std::unexpected(h.error());
                }
                curDev        = runner.m_layers[il].deviceIdx;
                ctx.normReady = false;
                onCur         = 0;
            }
            const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx);
            if (!st) {
                return std::unexpected(st.error());
            }
            if ((onCur == 0) || ((onCur % 4) == 0)) {
                (void)runner.m_devices[curDev].backend->flush();
            }
            ++onCur;
        }
        return curDev;
    }

    /// @brief Embeds tokens, uploads residual, runs all trunk layers, and updates token history (`REQ-019-05`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> prepareAndRunBatchLayers(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos)
    {
        const std::size_t batch                                = tokens.size();
        const std::expected<void, herald::types::APIError> eb2 = ensureAllDeviceBatchBuffers(runner);
        if (!eb2) {
            return std::unexpected(eb2.error());
        }
        runner.m_hBatchResHc.resize(batch * runner.m_config.hcCount * runner.m_config.hiddenDim);
        const std::expected<void, herald::types::APIError> em2 = embedInto(runner, tokens, runner.m_hBatchResHc);
        if (!em2) {
            return std::unexpected(em2.error());
        }
        const std::size_t initDev                              = runner.m_layers.empty() ? runner.m_outputDeviceIdx : runner.m_layers[0].deviceIdx;
        const std::expected<void, herald::types::APIError> up2 = detail::wrapCompute(runner.m_devices[initDev].backend->upload(runner.m_devices[initDev].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
        if (!up2) {
            return std::unexpected(up2.error());
        }
        const std::size_t prePle                              = findPreUploadPle(runner.m_layers, { 0, runner.m_layers.size() }, initDev);
        const std::expected<void, herald::types::APIError> pu = preUploadPleIfUnique(runner, runner.m_devices[initDev], tokens, runner.m_tokHistory, prePle);
        if (!pu) {
            return std::unexpected(pu.error());
        }
        const std::expected<std::size_t, herald::types::APIError> finalDev = runAllBatchLayers(runner, tokens, startPos, initDev, prePle);
        if (!finalDev) {
            return std::unexpected(finalDev.error());
        }
        for (const std::uint32_t tok : tokens) {
            runner.m_tokHistory.push_back(tok);
        }
        return *finalDev;
    }

    /// @brief Executes a single-device contiguous layer range loop (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchLayerLoop(
        Qwen4ExpModelRunner& runner,
        std::size_t layerBegin,
        BatchLayerCtx& ctx,
        DeviceSlot& dev)
    {
        for (std::size_t il = layerBegin; il < ctx.layerEnd; ++il) {
            const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx);
            if (!st) {
                return st;
            }
            if ((il == layerBegin) || (((il - layerBegin) % 4) == 0)) {
                (void)dev.backend->flush();
            }
        }
        return { };
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::matMat(
    DeviceSlot& dev,
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId mat,
    std::size_t batch) const noexcept
{
    if (batch == 1) {
        return matVec(dev, dst, w, mat);
    }
    const MatMatCall call { dst, w.id, w.type, w.rows, w.cols, mat, batch };
    std::expected<void, compute::ErrorCode> res = dispatchMatMatBase(*dev.backend, call);
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        res = dispatchMatMatKQuant(*dev.backend, call);
    }
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        return std::unexpected(detail::runnerError("Unsupported device matMat weight type", "unsupported_type"));
    }
    return detail::wrapCompute(res, "matmat_failed");
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::ensureBatchBuffers(
    DeviceSlot& dev,
    bool needsPle) const noexcept
{
    if (dev.batchAllocated) {
        return { };
    }
    const BatchOps::BatchBufDims dims = BatchOps::computeBatchDims(*this);
    const bool needsMoeUp             = BatchOps::deviceNeedsBatchMoeUp(*this, dev);
    if (!BatchOps::allocCoreBatchBufs(m_config, dev, dims, needsMoeUp)
        || !BatchOps::allocLayerBatchBufs(dev, dims)
        || !BatchOps::allocAuxBatchBufs(*this, dev, dims, needsPle)) {
        return std::unexpected(detail::runnerError("Failed to allocate batched prefill scratch buffers", "alloc_failed"));
    }
    dev.batchAllocated = true;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixPostNormBatch(
    DeviceSlot& dev,
    const DeviceWeight& downInject,
    const DeviceWeight& up,
    std::size_t batch) const noexcept
{
    const std::expected<void, herald::types::APIError> ok2 = this->matMat(dev, dev.bufBatchHcLo, downInject, dev.bufBatchHcIn, batch);
    if (!ok2) {
        return ok2;
    }
    if ((up.type == gguf::TensorType::Q8_0) && ((m_config.hcLowRank % 32U) == 0U)) {
        const std::expected<void, compute::ErrorCode> fr = dev.backend->hcUpCombineQ80(
            { dev.bufBatchMixed, dev.bufBatchHcIn, up.id, dev.bufBatchHcLo, m_config.hcCount, m_config.hiddenDim, m_config.hcLowRank, batch });
        if (fr.has_value()) {
            return { };
        }
        if (fr.error() != compute::ErrorCode::NotSupported) {
            return detail::wrapCompute(fr);
        }
    }
    const std::expected<void, herald::types::APIError> act2 = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufBatchHcLo, m_config.hcLowRank, m_config.hcCount, batch, dev.bufBatchHcLoOnly));
    if (!act2) {
        return act2;
    }
    const std::expected<void, herald::types::APIError> u = matMat(dev, dev.bufBatchHcGate, up, dev.bufBatchHcLoOnly, batch);
    if (!u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->hcCombineStreams({ dev.bufBatchMixed, dev.bufBatchHcIn, dev.bufBatchHcGate, m_config.hcCount, m_config.hiddenDim, batch }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixBatch(
    DeviceSlot& dev,
    const HcMixWeights& weights,
    std::size_t batch) const noexcept
{
    const std::size_t hc                                 = m_config.hcCount;
    const std::size_t h                                  = m_config.hiddenDim;
    const bool broadcast                                 = (weights.normElems == h);
    const std::expected<void, herald::types::APIError> n = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufBatchHcIn, dev.bufBatchResHc, weights.normWeightDev, batch * hc, h, broadcast, m_config.rmsEps, hc }));
    if (!n) {
        return n;
    }
    return this->runHcMixPostNormBatch(dev, *weights.downInject, *weights.up, batch);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::syncPleRingToHost(DeviceSlot& dev, LayerWeights& layer) const
{
    if (!layer.pleRingOnDevice || (layer.pleConvRingDev == compute::invalidBufferId) || (layer.pleHistLen == 0)) {
        return { };
    }
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    std::vector<float> raw(layer.pleHistLen * hcDim);
    const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev.backend->download(layer.pleConvRingDev, std::as_writable_bytes(std::span(raw))));
    if (!d) {
        return d;
    }
    layer.pleConvHistory.resize(layer.pleHistLen * hcDim);
    for (std::size_t k = 0; k < layer.pleHistLen; ++k) {
        const std::size_t phys = (layer.pleRingHead + k) % layer.pleHistLen;
        std::memcpy(layer.pleConvHistory.data() + k * hcDim, raw.data() + phys * hcDim, hcDim * sizeof(float));
    }
    layer.pleRingOnDevice = false;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::syncPleRingToDevice(DeviceSlot& dev, LayerWeights& layer) const noexcept
{
    if (layer.pleRingOnDevice || (layer.pleConvRingDev == compute::invalidBufferId) || (layer.pleHistLen == 0)) {
        return { };
    }
    const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(layer.pleConvRingDev, std::as_bytes(std::span(layer.pleConvHistory))));
    if (!u) {
        return u;
    }
    layer.pleRingHead     = 0;
    layer.pleRingOnDevice = true;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::preparePleEmbeddingHost(std::uint32_t tokenId) noexcept
{
    const std::span<const std::uint32_t> tokSpan(&tokenId, 1);
    const std::array<std::uint64_t, 8> ctx = buildBatchPleContext(m_tokHistory, tokSpan, 0, m_config.pleNgramSize, m_config.pleEosTokenId);
    return BatchOps::gatherPleRow(*this, ctx, m_hPleEmb.data());
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayerDevice(
    DeviceSlot& dev,
    LayerWeights& layer,
    std::uint32_t tokenId,
    bool pleEmbPreUploaded)
{
    const std::expected<void, herald::types::APIError> s2 = syncPleRingToDevice(dev, layer);
    if (!s2) {
        return s2;
    }
    if (!pleEmbPreUploaded) {
        const std::expected<void, herald::types::APIError> p2 = preparePleEmbeddingHost(tokenId);
        if (!p2) {
            return p2;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb))));
        if (!u) {
            return u;
        }
    }
    const std::size_t hc                                  = m_config.hcCount;
    const std::size_t h                                   = m_config.hiddenDim;
    const std::expected<void, herald::types::APIError> k2 = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb);
    if (!k2) {
        return k2;
    }
    const std::expected<void, herald::types::APIError> v2 = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb);
    if (!v2) {
        return v2;
    }
    const std::expected<void, herald::types::APIError> ng2 = detail::wrapCompute(dev.backend->pleNormGate({ dev.bufPleGated, dev.bufResHc, dev.bufPleKey, dev.bufPleVal, layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, 1, m_config.rmsEps }));
    if (!ng2) {
        return ng2;
    }
    const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufPleConvIn, dev.bufPleGated, layer.pleNormConvDev, hc, h, false, m_config.rmsEps, hc }));
    if (!rn2) {
        return rn2;
    }
    const std::expected<void, herald::types::APIError> cv = detail::wrapCompute(dev.backend->pleCircularConv1dAdd({ dev.bufResHc, dev.bufPleGated, dev.bufPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev, hc * h, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, 1 }));
    if (!cv) {
        return cv;
    }
    layer.pleRingHead = (layer.pleRingHead + 1) % layer.pleHistLen;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::preparePleEmbeddingBatchHost(
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> priorHistory,
    std::vector<float>& outEmb)
{
    const std::size_t batch       = tokens.size();
    const std::size_t pleTotalDim = m_config.pleHeadOffsets.size() * m_config.pleEmbedDim;
    if ((batch == 0) || (pleTotalDim == 0)) {
        return { };
    }
    outEmb.resize(batch * pleTotalDim);
    std::atomic<bool> failed { false };
    std::expected<void, herald::types::APIError> firstErr;
    const std::function<void(std::size_t)> fillRow = [&](std::size_t t) {
        const std::array<std::uint64_t, 8> ctx               = buildBatchPleContext(priorHistory, tokens, t, m_config.pleNgramSize, m_config.pleEosTokenId);
        const std::expected<void, herald::types::APIError> r = BatchOps::gatherPleRow(*this, ctx, outEmb.data() + t * pleTotalDim);
        if (!r && !failed.exchange(true, std::memory_order_relaxed)) {
            firstErr = std::unexpected(r.error());
        }
    };
    constexpr std::size_t kMinPleParallelPread = 2U;
    constexpr std::size_t kMinPleParallelMmap  = 32U;
    const std::size_t minParallel              = m_pleUsePread ? kMinPleParallelPread : kMinPleParallelMmap;
    if (batch >= minParallel) {
        m_expertPool.parallelFor(batch, fillRow);
    } else {
        for (std::size_t t = 0; t < batch; ++t) {
            fillRow(t);
        }
    }
    return failed.load(std::memory_order_relaxed) ? firstErr : std::expected<void, herald::types::APIError> { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayerBatchDevice(
    DeviceSlot& dev,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> priorHistory,
    bool pleEmbPreUploaded)
{
    const std::size_t batch                               = tokens.size();
    const std::expected<void, herald::types::APIError> s2 = syncPleRingToDevice(dev, layer);
    if (!s2) {
        return s2;
    }
    if (!pleEmbPreUploaded) {
        const std::expected<void, herald::types::APIError> p2 = preparePleEmbeddingBatchHost(tokens, priorHistory, dev.hBatchPleEmb);
        if (!p2) {
            return p2;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(dev.hBatchPleEmb))));
        if (!u) {
            return u;
        }
    }
    const std::size_t hc                                  = m_config.hcCount;
    const std::size_t h                                   = m_config.hiddenDim;
    const std::expected<void, herald::types::APIError> k2 = matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch);
    if (!k2) {
        return k2;
    }
    const std::expected<void, herald::types::APIError> v2 = matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch);
    if (!v2) {
        return v2;
    }
    const std::expected<void, herald::types::APIError> ng2 = detail::wrapCompute(dev.backend->pleNormGate({ dev.bufBatchPleGated, dev.bufBatchResHc, dev.bufBatchPleKey, dev.bufBatchPleVal, layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, batch, m_config.rmsEps }));
    if (!ng2) {
        return ng2;
    }
    const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufBatchPleConvIn, dev.bufBatchPleGated, layer.pleNormConvDev, batch * hc, h, false, m_config.rmsEps, hc }));
    if (!rn2) {
        return rn2;
    }
    const std::expected<void, herald::types::APIError> cv = detail::wrapCompute(dev.backend->pleCircularConv1dAdd({ dev.bufBatchResHc, dev.bufBatchPleGated, dev.bufBatchPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev, hc * h, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, batch }));
    if (!cv) {
        return cv;
    }
    layer.pleRingHead = (layer.pleRingHead + batch) % layer.pleHistLen;
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayerBatch(
    DeviceSlot& dev,
    std::vector<float>& resHcBatch,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    bool captureSnaps)
{
    if (layer.pleRingOnDevice) {
        const std::expected<void, herald::types::APIError> s = syncPleRingToHost(dev, layer);
        if (!s) {
            return s;
        }
    }
    const std::expected<void, herald::types::APIError> pr = BatchOps::projectAndDownloadPleBatch(*this, dev, layer, tokens);
    if (!pr) {
        return pr;
    }
    const std::size_t batch = tokens.size();
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    for (std::size_t t = 0; t < batch; ++t) {
        BatchOps::applyPleBatchHostStep(*this, layer, resHcBatch.data() + t * hcDim, { m_hBatchPleKey.data() + t * hcDim, m_hBatchPleVal.data() + t * m_config.hiddenDim });
        if (captureSnaps && (t + 1 < batch) && (t < layer.pleConvHistorySnaps.size())) {
            layer.pleConvHistorySnaps[t] = layer.pleConvHistory;
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfnBatch(
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t batch)
{
    if (layer.moeOnDevice) {
        return BatchOps::runMoeBatchDevice(*this, dev, layer, batch);
    }
    const std::expected<void, herald::types::APIError> sh2 = BatchOps::runSharedExpertBatch(*this, dev, layer, batch);
    if (!sh2) {
        return sh2;
    }
    const std::size_t hidden = m_config.hiddenDim;
    m_hBatchMixed.resize(batch * hidden);
    m_hBatchBlockOut.resize(batch * hidden);
    m_hBatchShOut.resize(batch * hidden);
    const std::expected<void, herald::types::APIError> dm2 = detail::wrapCompute(dev.backend->download(dev.bufBatchMixed, std::as_writable_bytes(std::span(m_hBatchMixed))));
    if (!dm2) {
        return dm2;
    }
    const std::expected<void, herald::types::APIError> ds = detail::wrapCompute(dev.backend->download(dev.bufBatchBlockOut, std::as_writable_bytes(std::span(m_hBatchShOut))));
    if (!ds) {
        return ds;
    }
    for (std::size_t t = 0; t < batch; ++t) {
        BatchOps::runHostMoeToken(*this, layer, m_hBatchMixed.data() + t * hidden, m_hBatchShOut.data() + t * hidden, m_hBatchBlockOut.data() + t * hidden);
    }
    return detail::wrapCompute(dev.backend->upload(dev.bufBatchBlockOut, std::as_bytes(std::span(m_hBatchBlockOut))));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardPrefillBatch(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    if (m_tensorParallel) {
        return forwardPrefillBatchTp(tokens, startPos, computeLogits);
    }
    const std::size_t batch = tokens.size();
    if ((batch == 0) || (batch > kMaxPrefillBatch)) {
        return std::unexpected(detail::runnerError("Invalid prefill batch size", "invalid_batch"));
    }
    const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(startPos + batch);
    if (!kv) {
        return kv;
    }
    if (batch == 1) {
        return forwardToken(tokens[0], startPos, computeLogits);
    }
    const std::expected<std::size_t, herald::types::APIError> finalDev = BatchOps::prepareAndRunBatchLayers(*this, tokens, startPos);
    if (!finalDev) {
        return std::unexpected(finalDev.error());
    }
    if (!computeLogits && !m_mtpActive) {
        return { };
    }
    if (*finalDev != m_outputDeviceIdx) {
        const std::expected<void, herald::types::APIError> tr = BatchOps::transferToOutputDevice(*this, *finalDev, batch, computeLogits);
        if (!tr) {
            return tr;
        }
    }
    return BatchOps::finalizeBatchOutput(*this, m_devices[m_outputDeviceIdx], tokens, startPos, { computeLogits, (*finalDev == m_outputDeviceIdx) || m_mtpActive });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPrefillLayerRange(const PrefillRangeArgs& args)
{
    const std::size_t batch = args.tokens.size();
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    DeviceSlot& dev         = m_devices[args.devIdx];
    if (args.isFirstStage) {
        const std::expected<void, herald::types::APIError> em = BatchOps::embedInto(*this, args.tokens, args.hostResidual);
        if (!em) {
            return em;
        }
    }
    const std::expected<void, herald::types::APIError> up2 = detail::wrapCompute(m_devices[args.devIdx].backend->upload(dev.bufBatchResHc, std::as_bytes(args.hostResidual.subspan(0, batch * hcDim))));
    if (!up2) {
        return up2;
    }
    const std::size_t prePle                               = args.isFirstStage ? BatchOps::findPreUploadPle(m_layers, { args.layerBegin, args.layerEnd }, args.devIdx) : args.layerEnd;
    const std::expected<void, herald::types::APIError> pu2 = BatchOps::preUploadPleIfUnique(*this, dev, args.tokens, args.priorHistory, prePle);
    if (!pu2) {
        return pu2;
    }
    BatchOps::BatchLayerCtx ctx { .tokens = args.tokens, .prior = args.priorHistory, .startPos = args.startPos, .prePle = prePle, .layerEnd = args.layerEnd, .allowStagedMoe = false, .normReady = false };
    const std::expected<void, herald::types::APIError> lp = BatchOps::runBatchLayerLoop(*this, args.layerBegin, ctx, dev);
    if (!lp) {
        return lp;
    }
    if (!args.isLastStage) {
        return detail::wrapCompute(m_devices[args.devIdx].backend->download(dev.bufBatchResHc, std::as_writable_bytes(args.hostResidual.subspan(0, batch * hcDim))));
    }
    if (!args.computeLogits && !m_mtpActive) {
        return { };
    }
    return BatchOps::finalizeBatchOutput(*this, dev, args.tokens, args.startPos, { args.computeLogits, true });
}

} // namespace herald::runner
