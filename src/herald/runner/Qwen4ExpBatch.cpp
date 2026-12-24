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

    using PosBatch = std::pair<std::size_t, std::size_t>;
    using DimPair = std::pair<std::size_t, std::size_t>;
    using TopKIds = std::array<std::size_t, 16>;
    using TopKWeights = std::array<float, 16>;

    /// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-05`).
    /// @param[in] gateType Gate tensor quantization type.
    /// @param[in] upType Up tensor quantization type.
    /// @return `true` when `gateType == upType` and matches `Q4_K`, `Q5_K`, or `IQ4_XS`.
    /// @throws None (noexcept).
    [[nodiscard]] bool supportsFusedMoeSwiGluBatch(Gguf::TensorType gateType, Gguf::TensorType upType) noexcept
    {
        if (gateType != upType) {
            return false;
        }
        return gateType == Gguf::TensorType::Q4_K
            || gateType == Gguf::TensorType::Q5_K
            || gateType == Gguf::TensorType::IQ4_XS;
    }

    /// @brief Descriptor for batched `matMat` kernel dispatch (`REQ-019-05`).
    struct MatMatCall {
        Compute::BufferId dst { Compute::invalidBufferId };
        Compute::BufferId id { Compute::invalidBufferId };
        Gguf::TensorType type { Gguf::TensorType::F32 };
        std::size_t rows { 0 };
        std::size_t cols { 0 };
        Compute::BufferId mat { Compute::invalidBufferId };
        std::size_t batch { 0 };
    };

    /// @brief Dispatches `F32`/`F16`/`Q8_0` `matMat` kernels (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] call Matrix-matrix call descriptor.
    /// @return Compute backend result, or `NotSupported`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, Compute::ErrorCode> dispatchMatMatBase(
        Compute::Backend& backend,
        const MatMatCall& call) noexcept
    {
        switch (call.type) {
        case Gguf::TensorType::F32:
            return backend.matMatF32(call.dst, call.id, call.mat, call.rows, call.cols, call.batch);
        case Gguf::TensorType::F16:
            return backend.matMatF16(call.dst, call.id, call.mat, call.rows, call.cols, call.batch);
        case Gguf::TensorType::Q8_0:
            return backend.matMatQ80(call.dst, call.id, call.mat, call.rows, call.cols, call.batch);
        default:
            return std::unexpected(Compute::ErrorCode::NotSupported);
        }
    }

    /// @brief Dispatches `Q4_K`/`Q5_K`/`Q6_K` `matMat` kernels (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] call Matrix-matrix call descriptor.
    /// @return Compute backend result, or `NotSupported`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, Compute::ErrorCode> dispatchMatMatKQuant(
        Compute::Backend& backend,
        const MatMatCall& call) noexcept
    {
        switch (call.type) {
        case Gguf::TensorType::Q4_K:
            return backend.matMatQ4K(call.dst, call.id, call.mat, call.rows, call.cols, call.batch);
        case Gguf::TensorType::Q5_K:
            return backend.matMatQ5K(call.dst, call.id, call.mat, call.rows, call.cols, call.batch);
        case Gguf::TensorType::Q6_K:
            return backend.matMatQ6K(call.dst, call.id, call.mat, call.rows, call.cols, call.batch);
        default:
            return std::unexpected(Compute::ErrorCode::NotSupported);
        }
    }

    /// @brief Allocates a float32 backend buffer when `out` is currently invalid (`REQ-019-05`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] elems Element count.
    /// @param[in,out] out Target handle.
    /// @return `true` if already valid or allocation succeeds.
    /// @throws None (noexcept).
    [[nodiscard]] bool allocF32IfInvalid(Compute::Backend& backend, std::size_t elems, Compute::BufferId& out) noexcept
    {
        if (out != Compute::invalidBufferId) {
            return true;
        }
        const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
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
    [[nodiscard]] bool allocBytesIfInvalid(Compute::Backend& backend, std::size_t byteCount, Compute::BufferId& out) noexcept
    {
        if (out != Compute::invalidBufferId) {
            return true;
        }
        const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(byteCount);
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
        ctx[0] = tokens[tokIdx];
        bool cut = false;
        const std::size_t totalPrev = priorHistory.size() + tokIdx;
        for (std::size_t s = 1; s < nGram && s < ctx.size(); ++s) {
            if (cut || s > totalPrev) {
                cut = true;
                ctx[s] = eos;
                continue;
            }
            const std::size_t absIdx = totalPrev - s;
            std::uint32_t prev = static_cast<std::uint32_t>(eos);
            if (absIdx < priorHistory.size()) {
                prev = priorHistory[absIdx];
            } else if (absIdx >= priorHistory.size() && (absIdx - priorHistory.size()) < tokens.size()) {
                prev = tokens[absIdx - priorHistory.size()];
            }
            cut = (prev == eos);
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
            float bestProb = -1.0F;
            for (std::size_t e = 0; e < count; ++e) {
                if (probs[e] > bestProb) {
                    bestProb = probs[e];
                    bestIdx = e;
                }
            }
            topIds[k] = bestIdx;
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
    void ensureStagingSlot(Compute::Backend& backend, Compute::BufferId& slot, std::size_t& cap, std::size_t bytes) noexcept
    {
        if (slot != Compute::invalidBufferId && cap >= bytes) {
            return;
        }
        detail::releaseComputeBuffer(backend, slot);
        const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(bytes);
        if (id) {
            slot.value = id->value;
            cap = bytes;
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
    using DeviceSlot = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using PleKeyVal = std::pair<float*, const float*>;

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
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t effG = runner.m_tensorParallel ? runner.m_tpLocalSsmG : static_cast<std::size_t>(c.ssmGroupCount);
        const std::size_t effV = runner.m_tensorParallel ? runner.m_tpLocalSsmV : static_cast<std::size_t>(c.ssmTimeStepRank);
        const std::size_t effQ = runner.m_tensorParallel ? runner.m_tpLocalQHeads : static_cast<std::size_t>(c.numQHeads);
        const std::size_t effKv = runner.m_tensorParallel ? runner.m_tpLocalKVHeads : static_cast<std::size_t>(c.numKVHeads);
        const std::size_t valDim = effV * c.ssmStateSize;
        return BatchBufDims {
            .batchCap = std::clamp<std::size_t>(std::max(runner.m_options.maxPrefillBatch, Qwen4ExpModelRunner::kMaxSpecBatch), 1, Qwen4ExpModelRunner::kMaxPrefillBatch),
            .hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim,
            .effSsmV = effV,
            .effQHeads = effQ,
            .effKvHeads = effKv,
            .effExpFfn = runner.m_tensorParallel ? runner.m_tpLocalExpFfn : static_cast<std::size_t>(c.expertFfnDim),
            .effShFfn = runner.m_tensorParallel ? runner.m_tpLocalShFfn : static_cast<std::size_t>(c.sharedExpertFfnDim),
            .convDim = effG * c.ssmStateSize * 2 + valDim,
            .valDim = valDim,
            .qDim = effQ * c.headDim,
            .kvDim = effKv * c.headDim,
            .pleTotalDim = c.pleHeadOffsets.size() * c.pleEmbedDim
        };
    }

    /// @brief Allocates core Hyper-Connection and MoE batch scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocCoreBatchBufs(const Qwen4ExpConfig& c, DeviceSlot& dev, const BatchBufDims& d) noexcept
    {
        const std::size_t b = d.batchCap;
        const std::size_t topK = c.expertUsedCount;
        Compute::Backend& bk = *dev.backend;
        return allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchResHc)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchHcIn)
            && allocF32IfInvalid(bk, b * (c.hcLowRank + c.hcCount), dev.bufBatchHcLo)
            && allocF32IfInvalid(bk, b * c.hcLowRank, dev.bufBatchHcLoOnly)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchHcGate)
            && allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchMixed)
            && allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchBlockOut)
            && allocF32IfInvalid(bk, b * c.expertCount, dev.bufBatchRouterLogits)
            && allocF32IfInvalid(bk, b * topK, dev.bufBatchExpWeights)
            && allocF32IfInvalid(bk, b, dev.bufBatchShGateScalar)
            && allocF32IfInvalid(bk, b * topK * d.effExpFfn, dev.bufBatchMoeGate)
            && allocF32IfInvalid(bk, b * topK * d.effExpFfn, dev.bufBatchMoeUp)
            && allocF32IfInvalid(bk, b * topK * c.hiddenDim, dev.bufBatchMoeOut)
            && allocF32IfInvalid(bk, b * d.effShFfn, dev.bufBatchShGate)
            && allocF32IfInvalid(bk, b * d.effShFfn, dev.bufBatchShUp);
    }

    /// @brief Allocates recurrent and full-attention batch scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocLayerBatchBufs(DeviceSlot& dev, const BatchBufDims& d) noexcept
    {
        const std::size_t b = d.batchCap;
        Compute::Backend& bk = *dev.backend;
        return allocF32IfInvalid(bk, b * (d.convDim + d.valDim), dev.bufBatchQkvGate)
            && allocF32IfInvalid(bk, b * d.convDim, dev.bufBatchQkv)
            && allocF32IfInvalid(bk, b * d.valDim, dev.bufBatchZGate)
            && allocF32IfInvalid(bk, b * d.effSsmV * 2, dev.bufBatchBetaAlpha)
            && allocF32IfInvalid(bk, b * d.effSsmV, dev.bufBatchBetaRaw)
            && allocF32IfInvalid(bk, b * d.effSsmV, dev.bufBatchAlphaRaw)
            && allocF32IfInvalid(bk, b * d.convDim, dev.bufBatchConvOut)
            && allocF32IfInvalid(bk, b * d.valDim, dev.bufBatchGdnQ)
            && allocF32IfInvalid(bk, b * d.valDim, dev.bufBatchGdnK)
            && allocF32IfInvalid(bk, b * d.valDim, dev.bufBatchGdnV)
            && allocF32IfInvalid(bk, b * d.effSsmV, dev.bufBatchDecay)
            && allocF32IfInvalid(bk, b * d.effSsmV, dev.bufBatchBeta)
            && allocF32IfInvalid(bk, b * d.valDim, dev.bufBatchGdnOut)
            && allocF32IfInvalid(bk, b * d.qDim * 2, dev.bufBatchQFull)
            && allocF32IfInvalid(bk, b * d.qDim, dev.bufBatchQ)
            && allocF32IfInvalid(bk, b * d.qDim, dev.bufBatchQGate)
            && allocF32IfInvalid(bk, b * d.kvDim, dev.bufBatchK)
            && allocF32IfInvalid(bk, b * d.kvDim, dev.bufBatchV)
            && allocF32IfInvalid(bk, b * d.qDim, dev.bufBatchAttnOut);
    }

    /// @brief Allocates index, TP All-Reduce, PLE, MTP, and QSA auxiliary batch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocAuxBatchBufs(const Qwen4ExpModelRunner& runner, DeviceSlot& dev, const BatchBufDims& d, bool needsPle) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t b = d.batchCap;
        const std::size_t topK = c.expertUsedCount;
        Compute::Backend& bk = *dev.backend;
        if (runner.m_tensorParallel && !allocBytesIfInvalid(bk, b * c.hiddenDim * sizeof(std::uint16_t), dev.bufBatchAllReduceF16)) {
            return false;
        }
        if (!allocBytesIfInvalid(bk, b * topK * sizeof(std::uint32_t), dev.bufBatchExpIds)
            || !allocBytesIfInvalid(bk, (c.expertCount + 1) * sizeof(std::uint32_t), dev.bufBatchExpOffsets)
            || !allocBytesIfInvalid(bk, b * topK * sizeof(std::uint32_t), dev.bufBatchSortedSlots)) {
            return false;
        }
        if (needsPle && d.pleTotalDim > 0 && !allocPleBatchBufs(c, bk, dev, d)) {
            return false;
        }
        if (runner.m_mtpActive && (!allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchMtpENorm) || !allocF32IfInvalid(bk, b * d.hcDim * 2, dev.bufBatchMtpEhIn))) {
            return false;
        }
        return !runner.m_qsaActive || allocQsaBatchBufs(c, bk, dev, b);
    }

    /// @brief Allocates optional batched PLE scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocPleBatchBufs(const Qwen4ExpConfig& c, Compute::Backend& bk, DeviceSlot& dev, const BatchBufDims& d) noexcept
    {
        const std::size_t b = d.batchCap;
        return allocF32IfInvalid(bk, b * d.pleTotalDim, dev.bufBatchPleEmb)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleKey)
            && allocF32IfInvalid(bk, b * c.hiddenDim, dev.bufBatchPleVal)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleGated)
            && allocF32IfInvalid(bk, b * d.hcDim, dev.bufBatchPleConvIn);
    }

    /// @brief Allocates optional QSA indexer scratch buffers (`REQ-019-05`).
    [[nodiscard]] static bool allocQsaBatchBufs(const Qwen4ExpConfig& c, Compute::Backend& bk, DeviceSlot& dev, std::size_t b) noexcept
    {
        if (c.indexerHeadCount == 0 || c.indexerKeyLength == 0 || c.indexerCompressRatio == 0 || c.indexerTopK == 0) {
            return true;
        }
        const std::size_t idxDim = c.indexerKeyLength;
        const std::size_t idxHeads = c.indexerHeadCount;
        const std::size_t maxSel = (c.indexerTopK / c.indexerCompressRatio) * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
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
                const std::size_t hi = baseHead + g;
                const std::uint64_t row = (mixed % c.pleHeadVocabSizes[hi]) + c.pleHeadOffsets[hi];
                if (row >= runner.m_pleTable.ne1) {
                    return std::unexpected(detail::runnerError("PLE row index out of range", "invalid_ple_row"));
                }
                const std::byte* ptr = runner.m_pleTable.data + static_cast<std::size_t>(row) * runner.m_pleTable.rowBytes;
                if (!detail::dequantizeRow(ptr, runner.m_pleTable.type, c.pleEmbedDim, embOut + hi * c.pleEmbedDim)) {
                    return std::unexpected(detail::runnerError("Unsupported PLE table format", "unsupported_type"));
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
        const std::size_t hc = c.hcCount;
        const std::size_t h = c.hiddenDim;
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
            const float mag = std::sqrt(std::max(std::abs(dot * scale), 1e-6F));
            const float sgn = (dot > 0.0F) ? 1.0F : ((dot < 0.0F) ? -1.0F : 0.0F);
            const float gate = detail::sigmoid(sgn * mag);
            for (std::size_t d = 0; d < h; ++d) {
                runner.m_hPleGated[s * h + d] = keyVal.second[d] * gate;
            }
        }
        detail::groupedRmsNorm(runner.m_hPleGated.data(), layer.pleNormConv, shape, runner.m_hPleConvIn.data());
        const std::size_t kern = c.pleConvKernel;
        const std::size_t dil = c.pleNgramSize;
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
        if (const std::expected<void, herald::types::APIError> s = detail::wrapCompute(dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, c.expertCount)); !s) {
            return s;
        }
        if (supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type)) {
            if (const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeGroupedFusedSwiGlu(dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount)); !f) {
                return f;
            }
        } else {
            if (const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeGroupedMatMul(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount)); !g) {
                return g;
            }
            if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeGroupedMatMul(dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.expertFfnDim, c.hiddenDim, c.expertCount, active, c.expertUsedCount)); !u) {
                return u;
            }
            if (const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * c.expertFfnDim)); !sm) {
                return sm;
            }
        }
        return detail::wrapCompute(dev.backend->moeGroupedMatMul(dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.hiddenDim, c.expertFfnDim, c.expertCount, active, 1));
    }

    /// @brief Runs GPU tiered or non-grouped routed MoE projections (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDirectDevice(
        const Qwen4ExpConfig& c,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t active,
        bool useTiered) noexcept
    {
        const bool canFuse = supportsFusedMoeSwiGluBatch(layer.gateExps.type, layer.upExps.type);
        const std::expected<void, herald::types::APIError> gu = canFuse
            ? (useTiered
                      ? detail::wrapCompute(dev.backend->moeFusedSwiGluTiered(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, c.expertUsedCount))
                      : detail::wrapCompute(dev.backend->moeFusedSwiGlu(dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, c.expertUsedCount)))
            : runMoeDirectUnfused(c, dev, layer, active, useTiered);
        if (!gu) {
            return gu;
        }
        return useTiered
            ? detail::wrapCompute(dev.backend->moeMatVecTiered(dev.bufBatchMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, c.expertFfnDim, active, true, 1))
            : detail::wrapCompute(dev.backend->moeMatVec(dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, c.expertFfnDim, active, true, 1));
    }

    /// @brief Runs unfused gate, up, and `siluMul` direct MoE projections (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDirectUnfused(
        const Qwen4ExpConfig& c,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t active,
        bool useTiered) noexcept
    {
        const std::expected<void, Compute::ErrorCode> g = useTiered
            ? dev.backend->moeMatVecTiered(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount)
            : dev.backend->moeMatVec(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount);
        if (!g) {
            return detail::wrapCompute(g);
        }
        const std::expected<void, Compute::ErrorCode> u = useTiered
            ? dev.backend->moeMatVecTiered(dev.bufBatchMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount)
            : dev.backend->moeMatVec(dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, c.expertFfnDim, c.hiddenDim, active, false, c.expertUsedCount);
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
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t active = batch * c.expertUsedCount;
        if (const std::expected<void, herald::types::APIError> r = runner.matMat(dev, dev.bufBatchRouterLogits, layer.routerWeightDev, dev.bufBatchMixed, batch); !r) {
            return r;
        }
        if (const std::expected<void, herald::types::APIError> tk = detail::wrapCompute(dev.backend->moeTopKRouter(dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, c.expertCount, c.expertUsedCount, batch)); !tk) {
            return tk;
        }
        const bool useTiered = (layer.expertRemapDev != Compute::invalidBufferId);
        const std::expected<void, herald::types::APIError> ex = (batch >= 2 && !useTiered)
            ? runMoeGroupedDevice(c, dev, layer, active)
            : runMoeDirectDevice(c, dev, layer, active, useTiered);
        if (!ex) {
            return ex;
        }
        if (const std::expected<void, herald::types::APIError> sh = runSharedExpertBatch(runner, dev, layer, batch); !sh) {
            return sh;
        }
        if (const std::expected<void, herald::types::APIError> sg = runner.matMat(dev, dev.bufBatchShGateScalar, layer.sharedGateWeightDev, dev.bufBatchMixed, batch); !sg) {
            return sg;
        }
        return detail::wrapCompute(dev.backend->moeWeightedCombine(dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, c.hiddenDim, c.expertUsedCount, batch));
    }

    /// @brief Runs batched GPU shared expert (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertBatch(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t batch) noexcept
    {
        if (const std::expected<void, herald::types::APIError> g = runner.matMat(dev, dev.bufBatchShGate, layer.gateShexp, dev.bufBatchMixed, batch); !g) {
            return g;
        }
        if (const std::expected<void, herald::types::APIError> u = runner.matMat(dev, dev.bufBatchShUp, layer.upShexp, dev.bufBatchMixed, batch); !u) {
            return u;
        }
        if (const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * runner.m_config.sharedExpertFfnDim)); !sm) {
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
        float shDot = 0.0F;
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
            float dot = 0.0F;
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
            const std::size_t e = topIds[k];
            const std::byte* gBase = layer.gateExps.data + e * c.expertFfnDim * layer.gateExps.rowBytes;
            const std::byte* uBase = layer.upExps.data + e * c.expertFfnDim * layer.upExps.rowBytes;
            const std::byte* dBase = layer.downExps.data + e * c.hiddenDim * layer.downExps.rowBytes;
            float* inter = runner.m_hExpInter[k].data();
            float* out = runner.m_hExpOut[k].data();
            for (std::size_t r = 0; r < c.expertFfnDim; ++r) {
                const float g = Compute::dotQuantizedRow(gBase + r * layer.gateExps.rowBytes, layer.gateExps.type, mixed, c.hiddenDim);
                const float u = Compute::dotQuantizedRow(uBase + r * layer.upExps.rowBytes, layer.upExps.type, mixed, c.hiddenDim);
                inter[r] = detail::silu(g) * u;
            }
            for (std::size_t r = 0; r < c.hiddenDim; ++r) {
                out[r] = Compute::dotQuantizedRow(dBase + r * layer.downExps.rowBytes, layer.downExps.type, inter, c.expertFfnDim);
            }
        });
        combineHostMoeOutputs(runner, layer, HostMoeTokenBufs { mixed, shOut, blkOut }, topWeights);
    }

    /// @brief Runs batched recurrent Gated DeltaNet sublayer (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchRecurrent(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t valDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t convDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim;
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchQkvGate, l.attnQkvGate, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, convDim + valDim, 0, convDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, convDim + valDim, convDim, valDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchBetaAlpha, l.ssmBetaAlpha, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, c.ssmTimeStepRank * 2, 0, c.ssmTimeStepRank, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, c.ssmTimeStepRank * 2, c.ssmTimeStepRank, c.ssmTimeStepRank, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->causalConv1dSiluBatch(dev.bufBatchConvOut, l.convState, dev.bufBatchQkv, l.ssmConv1d.id, convDim, c.ssmConvKernel, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->deltaNetPrepareBatch(dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, l.ssmDtBias.id, l.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->gatedDeltaNetBatch(dev.bufBatchGdnOut, l.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, c.ssmTimeStepRank, c.ssmStateSize, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, l.ssmNorm.id, batch * c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps)); !ok) {
            return ok;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, l.ssmOut, dev.bufBatchGdnOut, batch);
    }

    /// @brief Runs batched QSA sparse or dense attention core (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttnCore(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        if (!l.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, c.numQHeads, c.numKVHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType));
        }
        const std::size_t cr = c.indexerCompressRatio;
        const std::size_t maxSel = (c.indexerTopK / cr) * cr + (cr - 1);
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchIdxKRaw, l.indexKProj, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys(l.idxKPoolCache, l.idxKRawRing, dev.bufBatchIdxKRaw, l.indexKNorm.id, posBatch.first, posBatch.second, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps)); !ok) {
            return ok;
        }
        if (posBatch.first + posBatch.second <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, c.numQHeads, c.numKVHeads, c.headDim, posBatch.first, posBatch.second, attnScale, runner.m_options.kvCacheType));
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchIdxQ, l.indexQProj, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, l.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, l.idxKPoolCache, posBatch.first, posBatch.second, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK)); !ok) {
            return ok;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, c.numQHeads, c.numKVHeads, c.headDim, posBatch.second, attnScale, runner.m_options.kvCacheType));
    }

    /// @brief Runs batched full GQA/QSA attention sublayer (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttention(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        PosBatch posBatch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchQFull, l.attnQ, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchK, l.attnK, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchV, l.attnV, dev.bufBatchMixed, posBatch.second); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, posBatch.second * c.numQHeads, c.headDim)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, l.attnQNorm.id, c.numQHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->kNormRopeKvStore(l.kCache, l.vCache, dev.bufBatchK, dev.bufBatchV, l.attnKNorm.id, c.numKVHeads, c.headDim, posBatch.first, c.ropeFreqBase, c.ropeDim, posBatch.second, c.rmsEps, runner.m_options.kvCacheType)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runBatchAttnCore(runner, dev, l, posBatch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, posBatch.second * c.numQHeads * c.headDim)); !ok) {
            return ok;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, l.attnOutput, dev.bufBatchAttnOut, posBatch.second);
    }

    /// @brief Stages cold-only experts via async SDMA ring when profitable (`REQ-019-05`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryRunStagedColdMoe(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        DimPair ilBatch)
    {
        if (ilBatch.second < 32 || !l.moeOnDevice || l.coldExpertCount == 0 || l.vramExpertCount != 0 || dev.backend->info().kind == Compute::BackendKind::CpuReference) {
            return false;
        }
        const std::expected<std::size_t, Compute::ErrorCode> gB = dev.backend->bufferSize(l.gateExpsHost);
        const std::expected<std::size_t, Compute::ErrorCode> uB = dev.backend->bufferSize(l.upExpsHost);
        const std::expected<std::size_t, Compute::ErrorCode> dB = dev.backend->bufferSize(l.downExpsHost);
        if (!gB || !uB || !dB) {
            return false;
        }
        const std::size_t ri = ilBatch.first & 1U;
        ensureStagingSlot(*dev.backend, dev.stageGate[ri], dev.stageGateBytes, *gB);
        ensureStagingSlot(*dev.backend, dev.stageUp[ri], dev.stageUpBytes, *uB);
        ensureStagingSlot(*dev.backend, dev.stageDown[ri], dev.stageDownBytes, *dB);
        if (dev.stageGate[ri] == Compute::invalidBufferId || dev.stageUp[ri] == Compute::invalidBufferId || dev.stageDown[ri] == Compute::invalidBufferId) {
            return false;
        }
        const std::expected<void, herald::types::APIError> res = dispatchStagedMoeSwap(runner, dev, l, { *gB, *uB, *dB }, ilBatch);
        return res ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(res.error());
    }

    /// @brief Copies cold experts into ring slot, runs `runMoeFfnBatch`, and restores handles (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> dispatchStagedMoeSwap(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        const std::array<std::size_t, 3>& sizes,
        DimPair ilBatch)
    {
        const std::size_t ri = ilBatch.first & 1U;
        const std::expected<Compute::FenceId, Compute::ErrorCode> f0 = dev.backend->copyBufferAsyncOnTransferQueue(dev.stageGate[ri], l.gateExpsHost, 0, 0, sizes[0]);
        const std::expected<Compute::FenceId, Compute::ErrorCode> f1 = dev.backend->copyBufferAsyncOnTransferQueue(dev.stageUp[ri], l.upExpsHost, 0, 0, sizes[1]);
        const std::expected<Compute::FenceId, Compute::ErrorCode> f2 = dev.backend->copyBufferAsyncOnTransferQueue(dev.stageDown[ri], l.downExpsHost, 0, 0, sizes[2]);
        if (f0) {
            (void)dev.backend->enqueueComputeWait(*f0);
        }
        if (f1) {
            (void)dev.backend->enqueueComputeWait(*f1);
        }
        if (f2) {
            (void)dev.backend->enqueueComputeWait(*f2);
        }
        const std::array<Compute::BufferId, 4> orig { l.gateExpsDev, l.upExpsDev, l.downExpsDev, l.expertRemapDev };
        l.gateExpsDev.value = dev.stageGate[ri].value;
        l.upExpsDev.value = dev.stageUp[ri].value;
        l.downExpsDev.value = dev.stageDown[ri].value;
        l.expertRemapDev.value = Compute::invalidBufferId.value;
        const std::expected<void, herald::types::APIError> moeRes = runner.runMoeFfnBatch(dev, l, ilBatch.second);
        l.gateExpsDev.value = orig[0].value;
        l.upExpsDev.value = orig[1].value;
        l.downExpsDev.value = orig[2].value;
        l.expertRemapDev.value = orig[3].value;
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
            const LayerWeights& l = layers[il];
            if (l.hasPle && l.pleConvRingDev != Compute::invalidBufferId && l.deviceIdx == targetDev) {
                if (match != range.second) {
                    return range.second;
                }
                match = il;
            }
        }
        return match;
    }

    /// @brief Runs optional PLE batch layer on device or host fallback (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchPleIfPresent(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        std::span<const std::uint32_t> tokens,
        std::span<const std::uint32_t> prior,
        bool preUp)
    {
        if (l.pleConvRingDev != Compute::invalidBufferId) {
            return runner.runPleLayerBatchDevice(dev, l, tokens, prior, preUp);
        }
        if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc)))); !d) {
            return d;
        }
        if (const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatch(dev, runner.m_hBatchResHc, l, tokens); !p) {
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
        LayerWeights& l = runner.m_layers[il];
        DeviceSlot& dev = runner.m_devices[l.deviceIdx];
        const std::size_t batch = ctx.tokens.size();
        if (runner.m_dflash && il < runner.m_dflashLayerSlot.size() && runner.m_dflashLayerSlot[il] >= 0) {
            if (const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufBatchResHc, batch); !t) {
                return t;
            }
        }
        if (l.hasPle) {
            if (const std::expected<void, herald::types::APIError> p = runBatchPleIfPresent(runner, dev, l, ctx.tokens, ctx.prior, il == ctx.prePle); !p) {
                return p;
            }
            ctx.normReady = false;
        }
        const std::expected<void, herald::types::APIError> h = ctx.normReady
            ? runner.runHcMixPostNormBatch(dev, l.hcAttnDownInject, l.hcAttnUp, batch)
            : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { l.hcAttnNormDev, l.hcAttnNormElems, &l.hcAttnDownInject, &l.hcAttnUp }, batch);
        if (!h) {
            return h;
        }
        const std::expected<void, herald::types::APIError> sub = l.isRecurrent
            ? runBatchRecurrent(runner, dev, l, batch)
            : runBatchAttention(runner, dev, l, { ctx.startPos, batch });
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
        LayerWeights& l = runner.m_layers[il];
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = ctx.tokens.size();
        if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, l.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, l.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch)); !rn) {
            return rn;
        }
        if (const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormBatch(dev, l.hcFfnDownInject, l.hcFfnUp, batch); !fm) {
            return fm;
        }
        bool moeDone = false;
        if (ctx.allowStagedMoe) {
            const std::expected<bool, herald::types::APIError> st = tryRunStagedColdMoe(runner, dev, l, { il, batch });
            if (!st) {
                return std::unexpected(st.error());
            }
            moeDone = *st;
        }
        if (!moeDone) {
            if (const std::expected<void, herald::types::APIError> moe = runner.runMoeFfnBatch(dev, l, batch); !moe) {
                return moe;
            }
        }
        const bool fuseNext = (il + 1 < ctx.layerEnd && runner.m_layers[il + 1].deviceIdx == l.deviceIdx && !runner.m_layers[il + 1].hasPle);
        ctx.normReady = fuseNext;
        return fuseNext
            ? detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, runner.m_layers[il + 1].hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_layers[il + 1].hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch))
            : detail::wrapCompute(dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch));
    }

    /// @brief Finalizes batched prefill logits and MTP hidden state carry (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeBatchOutput(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& outDev,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        std::pair<bool, bool> flags)
    {
        const std::size_t batch = tokens.size();
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        const std::size_t lastOff = (batch - 1) * hcDim;
        if (flags.first) {
            if (flags.second) {
                if (const std::expected<void, herald::types::APIError> sl = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufResHc, outDev.bufBatchResHc, lastOff, hcDim)); !sl) {
                    return sl;
                }
            }
            if (const std::expected<void, herald::types::APIError> hm = runner.runHcMixDevice(outDev, runner.m_outputHcNormDev, runner.m_outputHcNormElems, runner.m_outputHcDown, runner.m_outputHcUp); !hm) {
                return hm;
            }
            if (const std::expected<void, herald::types::APIError> lm = runner.matVec(outDev, outDev.bufLogits, runner.m_lmHead, outDev.bufMixed); !lm) {
                return lm;
            }
        }
        if (!runner.m_mtpActive || !runner.m_mtp) {
            return { };
        }
        if (const std::expected<void, herald::types::APIError> cs = detail::wrapCompute(outDev.backend->copyFloatSlice(outDev.bufMtpChainHidden, outDev.bufBatchResHc, lastOff, hcDim)); !cs) {
            return cs;
        }
        if (startPos > 0) {
            if (const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(0, 1), false, false, startPos - 1, startPos, false }); !m) {
                return m;
            }
        }
        if (batch > 1) {
            const std::size_t ropeBase = (startPos == 0) ? 1 : (startPos + 1);
            if (const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(1), false, false, startPos, ropeBase, false }); !m) {
                return m;
            }
        }
        return detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcDim * sizeof(float)));
    }

    /// @brief Embeds `tokens` into `dst` tiled across `hcCount` streams (`REQ-019-05`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> embedInto(
        const Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::span<float> dst) noexcept
    {
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            if (tokens[t] >= runner.m_config.vocabSize) {
                return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
            }
            float* row = dst.data() + t * hcDim;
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
        DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        if (runner.m_mtpActive) {
            runner.m_hBatchResHc.resize(batch * hcDim);
            if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc)))); !d) {
                return d;
            }
            return detail::wrapCompute(outDev.backend->upload(outDev.bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc))));
        }
        if (!computeLogits) {
            return { };
        }
        const std::size_t lastOff = (batch - 1) * hcDim;
        if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hResHc)), lastOff * sizeof(float))); !d) {
            return d;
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
        if (const std::expected<void, herald::types::APIError> p = runner.preparePleEmbeddingBatchHost(tokens, prior, dev.hBatchPleEmb); !p) {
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
        const std::size_t batch = tokens.size();
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        const std::size_t pleTotalDim = runner.m_config.pleHeadOffsets.size() * runner.m_config.pleEmbedDim;
        runner.m_hBatchPleEmb.resize(batch * pleTotalDim);
        runner.m_hBatchPleKey.resize(batch * hcDim);
        runner.m_hBatchPleVal.resize(batch * runner.m_config.hiddenDim);
        if (const std::expected<void, herald::types::APIError> p = runner.preparePleEmbeddingBatchHost(tokens, runner.m_tokHistory, runner.m_hBatchPleEmb); !p) {
            return p;
        }
        if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(runner.m_hBatchPleEmb)))); !u) {
            return u;
        }
        if (const std::expected<void, herald::types::APIError> k = runner.matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch); !k) {
            return k;
        }
        if (const std::expected<void, herald::types::APIError> v = runner.matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch); !v) {
            return v;
        }
        if (const std::expected<void, herald::types::APIError> dk = detail::wrapCompute(dev.backend->download(dev.bufBatchPleKey, std::as_writable_bytes(std::span(runner.m_hBatchPleKey)))); !dk) {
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
            const bool needsPle = std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [&](const LayerWeights& l) {
                return l.deviceIdx == d && l.hasPle;
            });
            if (const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[d], needsPle); !ok) {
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
        if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc)))); !d) {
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
                if (const std::expected<void, herald::types::APIError> h = handoffBatchDevice(runner, curDev, runner.m_layers[il].deviceIdx); !h) {
                    return std::unexpected(h.error());
                }
                curDev = runner.m_layers[il].deviceIdx;
                ctx.normReady = false;
                onCur = 0;
            }
            if (const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx); !st) {
                return std::unexpected(st.error());
            }
            if (onCur == 0 || (onCur % 4) == 0) {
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
        const std::size_t batch = tokens.size();
        if (const std::expected<void, herald::types::APIError> eb = ensureAllDeviceBatchBuffers(runner); !eb) {
            return std::unexpected(eb.error());
        }
        runner.m_hBatchResHc.resize(batch * runner.m_config.hcCount * runner.m_config.hiddenDim);
        if (const std::expected<void, herald::types::APIError> em = embedInto(runner, tokens, runner.m_hBatchResHc); !em) {
            return std::unexpected(em.error());
        }
        const std::size_t initDev = runner.m_layers.empty() ? runner.m_outputDeviceIdx : runner.m_layers[0].deviceIdx;
        if (const std::expected<void, herald::types::APIError> up = detail::wrapCompute(runner.m_devices[initDev].backend->upload(runner.m_devices[initDev].bufBatchResHc, std::as_bytes(std::span(runner.m_hBatchResHc)))); !up) {
            return std::unexpected(up.error());
        }
        const std::size_t prePle = findPreUploadPle(runner.m_layers, { 0, runner.m_layers.size() }, initDev);
        if (const std::expected<void, herald::types::APIError> pu = preUploadPleIfUnique(runner, runner.m_devices[initDev], tokens, runner.m_tokHistory, prePle); !pu) {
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
            if (const std::expected<void, herald::types::APIError> st = runOneBatchLayer(runner, il, ctx); !st) {
                return st;
            }
            if (il == layerBegin || ((il - layerBegin) % 4) == 0) {
                (void)dev.backend->flush();
            }
        }
        return { };
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::matMat(
    DeviceSlot& dev,
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId mat,
    std::size_t batch) const noexcept
{
    if (batch == 1) {
        return matVec(dev, dst, w, mat);
    }
    const MatMatCall call { dst, w.id, w.type, w.rows, w.cols, mat, batch };
    std::expected<void, Compute::ErrorCode> res = dispatchMatMatBase(*dev.backend, call);
    if (!res && res.error() == Compute::ErrorCode::NotSupported) {
        res = dispatchMatMatKQuant(*dev.backend, call);
    }
    if (!res && res.error() == Compute::ErrorCode::NotSupported) {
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
    if (!BatchOps::allocCoreBatchBufs(m_config, dev, dims)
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
    std::size_t batch) noexcept
{
    if (const std::expected<void, herald::types::APIError> ok = matMat(dev, dev.bufBatchHcLo, downInject, dev.bufBatchHcIn, batch); !ok) {
        return ok;
    }
    if (const std::expected<void, herald::types::APIError> act = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufBatchHcLo, m_config.hcLowRank, m_config.hcCount, batch, dev.bufBatchHcLoOnly)); !act) {
        return act;
    }
    if (const std::expected<void, herald::types::APIError> u = matMat(dev, dev.bufBatchHcGate, up, dev.bufBatchHcLoOnly, batch); !u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->hcCombineStreams(dev.bufBatchMixed, dev.bufBatchHcIn, dev.bufBatchHcGate, m_config.hcCount, m_config.hiddenDim, batch));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixBatch(
    DeviceSlot& dev,
    const HcMixWeights& weights,
    std::size_t batch) noexcept
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const bool broadcast = (weights.normElems == h);
    if (const std::expected<void, herald::types::APIError> n = detail::wrapCompute(dev.backend->groupedRmsNorm(dev.bufBatchHcIn, dev.bufBatchResHc, weights.normWeightDev, batch * hc, h, broadcast, m_config.rmsEps, hc)); !n) {
        return n;
    }
    return runHcMixPostNormBatch(dev, *weights.downInject, *weights.up, batch);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::syncPleRingToHost(DeviceSlot& dev, LayerWeights& layer) const
{
    if (!layer.pleRingOnDevice || layer.pleConvRingDev == Compute::invalidBufferId || layer.pleHistLen == 0) {
        return { };
    }
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    std::vector<float> raw(layer.pleHistLen * hcDim);
    if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev.backend->download(layer.pleConvRingDev, std::as_writable_bytes(std::span(raw)))); !d) {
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
    if (layer.pleRingOnDevice || layer.pleConvRingDev == Compute::invalidBufferId || layer.pleHistLen == 0) {
        return { };
    }
    if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(layer.pleConvRingDev, std::as_bytes(std::span(layer.pleConvHistory)))); !u) {
        return u;
    }
    layer.pleRingHead = 0;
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
    if (const std::expected<void, herald::types::APIError> s = syncPleRingToDevice(dev, layer); !s) {
        return s;
    }
    if (!pleEmbPreUploaded) {
        if (const std::expected<void, herald::types::APIError> p = preparePleEmbeddingHost(tokenId); !p) {
            return p;
        }
        if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb)))); !u) {
            return u;
        }
    }
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    if (const std::expected<void, herald::types::APIError> k = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb); !k) {
        return k;
    }
    if (const std::expected<void, herald::types::APIError> v = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb); !v) {
        return v;
    }
    if (const std::expected<void, herald::types::APIError> ng = detail::wrapCompute(dev.backend->pleNormGate(dev.bufPleGated, dev.bufResHc, dev.bufPleKey, dev.bufPleVal, layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, 1, m_config.rmsEps)); !ng) {
        return ng;
    }
    if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->groupedRmsNorm(dev.bufPleConvIn, dev.bufPleGated, layer.pleNormConvDev, hc, h, false, m_config.rmsEps, hc)); !rn) {
        return rn;
    }
    if (const std::expected<void, herald::types::APIError> cv = detail::wrapCompute(dev.backend->pleCircularConv1dAdd(dev.bufResHc, dev.bufPleGated, dev.bufPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev, hc * h, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, 1)); !cv) {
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
    const std::size_t batch = tokens.size();
    const std::size_t pleTotalDim = m_config.pleHeadOffsets.size() * m_config.pleEmbedDim;
    if (batch == 0 || pleTotalDim == 0) {
        return { };
    }
    outEmb.resize(batch * pleTotalDim);
    std::atomic<bool> failed { false };
    std::expected<void, herald::types::APIError> firstErr;
    const std::function<void(std::size_t)> fillRow = [&](std::size_t t) {
        const std::array<std::uint64_t, 8> ctx = buildBatchPleContext(priorHistory, tokens, t, m_config.pleNgramSize, m_config.pleEosTokenId);
        const std::expected<void, herald::types::APIError> r = BatchOps::gatherPleRow(*this, ctx, outEmb.data() + t * pleTotalDim);
        if (!r && !failed.exchange(true, std::memory_order_relaxed)) {
            firstErr = std::unexpected(r.error());
        }
    };
    if (batch >= 32) {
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
    const std::size_t batch = tokens.size();
    if (const std::expected<void, herald::types::APIError> s = syncPleRingToDevice(dev, layer); !s) {
        return s;
    }
    if (!pleEmbPreUploaded) {
        if (const std::expected<void, herald::types::APIError> p = preparePleEmbeddingBatchHost(tokens, priorHistory, dev.hBatchPleEmb); !p) {
            return p;
        }
        if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(dev.hBatchPleEmb)))); !u) {
            return u;
        }
    }
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    if (const std::expected<void, herald::types::APIError> k = matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch); !k) {
        return k;
    }
    if (const std::expected<void, herald::types::APIError> v = matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch); !v) {
        return v;
    }
    if (const std::expected<void, herald::types::APIError> ng = detail::wrapCompute(dev.backend->pleNormGate(dev.bufBatchPleGated, dev.bufBatchResHc, dev.bufBatchPleKey, dev.bufBatchPleVal, layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, batch, m_config.rmsEps)); !ng) {
        return ng;
    }
    if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->groupedRmsNorm(dev.bufBatchPleConvIn, dev.bufBatchPleGated, layer.pleNormConvDev, batch * hc, h, false, m_config.rmsEps, hc)); !rn) {
        return rn;
    }
    if (const std::expected<void, herald::types::APIError> cv = detail::wrapCompute(dev.backend->pleCircularConv1dAdd(dev.bufBatchResHc, dev.bufBatchPleGated, dev.bufBatchPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev, hc * h, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, batch)); !cv) {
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
        if (const std::expected<void, herald::types::APIError> s = syncPleRingToHost(dev, layer); !s) {
            return s;
        }
    }
    if (const std::expected<void, herald::types::APIError> pr = BatchOps::projectAndDownloadPleBatch(*this, dev, layer, tokens); !pr) {
        return pr;
    }
    const std::size_t batch = tokens.size();
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    for (std::size_t t = 0; t < batch; ++t) {
        BatchOps::applyPleBatchHostStep(*this, layer, resHcBatch.data() + t * hcDim, { m_hBatchPleKey.data() + t * hcDim, m_hBatchPleVal.data() + t * m_config.hiddenDim });
        if (captureSnaps && t + 1 < batch && t < layer.pleConvHistorySnaps.size()) {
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
    if (const std::expected<void, herald::types::APIError> sh = BatchOps::runSharedExpertBatch(*this, dev, layer, batch); !sh) {
        return sh;
    }
    const std::size_t hidden = m_config.hiddenDim;
    m_hBatchMixed.resize(batch * hidden);
    m_hBatchBlockOut.resize(batch * hidden);
    m_hBatchShOut.resize(batch * hidden);
    if (const std::expected<void, herald::types::APIError> dm = detail::wrapCompute(dev.backend->download(dev.bufBatchMixed, std::as_writable_bytes(std::span(m_hBatchMixed)))); !dm) {
        return dm;
    }
    if (const std::expected<void, herald::types::APIError> ds = detail::wrapCompute(dev.backend->download(dev.bufBatchBlockOut, std::as_writable_bytes(std::span(m_hBatchShOut)))); !ds) {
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
    if (batch == 0 || batch > kMaxPrefillBatch) {
        return std::unexpected(detail::runnerError("Invalid prefill batch size", "invalid_batch"));
    }
    if (const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(startPos + batch); !kv) {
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
        if (const std::expected<void, herald::types::APIError> tr = BatchOps::transferToOutputDevice(*this, *finalDev, batch, computeLogits); !tr) {
            return tr;
        }
    }
    return BatchOps::finalizeBatchOutput(*this, m_devices[m_outputDeviceIdx], tokens, startPos, { computeLogits, *finalDev == m_outputDeviceIdx || m_mtpActive });
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPrefillLayerRange(const PrefillRangeArgs& args)
{
    const std::size_t batch = args.tokens.size();
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    DeviceSlot& dev = m_devices[args.devIdx];
    if (args.isFirstStage) {
        if (const std::expected<void, herald::types::APIError> em = BatchOps::embedInto(*this, args.tokens, args.hostResidual); !em) {
            return em;
        }
    }
    if (const std::expected<void, herald::types::APIError> up = detail::wrapCompute(m_devices[args.devIdx].backend->upload(dev.bufBatchResHc, std::as_bytes(args.hostResidual.subspan(0, batch * hcDim)))); !up) {
        return up;
    }
    const std::size_t prePle = args.isFirstStage ? BatchOps::findPreUploadPle(m_layers, { args.layerBegin, args.layerEnd }, args.devIdx) : args.layerEnd;
    if (const std::expected<void, herald::types::APIError> pu = BatchOps::preUploadPleIfUnique(*this, dev, args.tokens, args.priorHistory, prePle); !pu) {
        return pu;
    }
    BatchOps::BatchLayerCtx ctx { .tokens = args.tokens, .prior = args.priorHistory, .startPos = args.startPos, .prePle = prePle, .layerEnd = args.layerEnd, .allowStagedMoe = false, .normReady = false };
    if (const std::expected<void, herald::types::APIError> lp = BatchOps::runBatchLayerLoop(*this, args.layerBegin, ctx, dev); !lp) {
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
