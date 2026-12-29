#pragma once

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

using PosBatch    = std::pair<std::size_t, std::size_t>;
using DimPair     = std::pair<std::size_t, std::size_t>;
using TopKIds     = std::array<std::size_t, 16>;
using TopKWeights = std::array<float, 16>;

/// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-05`).
/// @param[in] gateType Gate tensor quantization type.
/// @param[in] upType Up tensor quantization type.
/// @return `true` when `gateType == upType` and matches `Q4_K`, `Q5_K`, or `IQ4_XS`.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
[[nodiscard]] inline bool supportsFusedMoeSwiGluBatch(gguf::TensorType gateType, gguf::TensorType upType) noexcept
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
/// @satisfies REQ-019-05
struct MatMatCall {
    compute::BufferId dst { compute::invalidBufferId }; ///< Output buffer.
    compute::BufferId id { compute::invalidBufferId }; ///< Weight buffer.
    gguf::TensorType type { gguf::TensorType::F32 }; ///< Weight encoding.
    std::size_t rows { 0 }; ///< Output rows.
    std::size_t cols { 0 }; ///< Input columns.
    compute::BufferId mat { compute::invalidBufferId }; ///< Input matrix.
    std::size_t batch { 0 }; ///< Token count.
};
/// @brief Dispatches `F32`/`F16`/`Q8_0` `matMat` kernels (`REQ-019-05`).
/// @param[in,out] backend Compute backend.
/// @param[in] call Matrix-matrix call descriptor.
/// @return Compute backend result, or `NotSupported`.
/// @throws None (noexcept).
/// @satisfies REQ-019-11
[[nodiscard]] inline std::expected<void, compute::ErrorCode> dispatchMatMatBase(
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
/// @satisfies REQ-019-11
[[nodiscard]] inline std::expected<void, compute::ErrorCode> dispatchMatMatKQuant(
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
/// @satisfies REQ-019-05
[[nodiscard]] inline bool allocF32IfInvalid(compute::Backend& backend, std::size_t elems, compute::BufferId& out) noexcept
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
/// @satisfies REQ-019-05
[[nodiscard]] inline bool allocBytesIfInvalid(compute::Backend& backend, std::size_t byteCount, compute::BufferId& out) noexcept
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
/// @satisfies REQ-019-05
[[nodiscard]] inline std::array<std::uint64_t, 8> buildBatchPleContext(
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

/// @brief One-based source indices for REQ-019-32. Zero requires an independent gather.
using PleSources = std::array<std::uint16_t, 1024>;

/// @brief Find repeated embedding contexts within a bounded batch.
/// @details REQ-019-32 uses the full Qwen4 embedding history to resolve collisions.
/// @param[in] prior Token history before this batch.
/// @param[in] tokens Current batch in input order.
/// @param[in] nGram Context width in tokens.
/// @param[in] eos Token that resets the context.
/// @return Direct gather sources or all zeroes for unsupported dimensions.
/// @throws None (noexcept).
/// @satisfies REQ-019-32
[[nodiscard]] inline PleSources planPleReuse(std::span<const std::uint32_t> prior, std::span<const std::uint32_t> tokens, std::size_t nGram, std::uint64_t eos) noexcept
{
    PleSources sources { };
    if ((tokens.size() > sources.size()) || (nGram > 8U) || (nGram == 0U)) {
        return sources;
    }
    PleSources buckets { };
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::array<std::uint64_t, 8> context = buildBatchPleContext(prior, tokens, i, nGram, eos);
        std::uint64_t hash                         = 0;
        for (const std::uint64_t value : context) {
            hash = (hash * 131U) ^ value;
        }
        // REQ-019-32. Only an independent gather can own a bucket, so copies never form chains.
        std::uint16_t& first = buckets[hash % buckets.size()];
        if (first == 0U) {
            first = static_cast<std::uint16_t>(i + 1U);
        } else if (buildBatchPleContext(prior, tokens, first - 1U, nGram, eos) == context) {
            sources[i] = first;
        } else {
            // REQ-019-32. A collision needs its own gather and leaves the original source intact.
        }
    }
    return sources;
}

/// @brief Copy completed embedding rows after the worker barrier.
/// @details REQ-019-32 preserves each token position for the Qwen4 recurrent updates.
/// @param[in] sources Direct gather indices from planPleReuse.
/// @param[in] width Number of floats per embedding.
/// @param[in,out] rows Batch storage with successful gathers.
/// @throws None (noexcept).
/// @satisfies REQ-019-32
inline void copyPleRows(const PleSources& sources, std::size_t width, std::span<float> rows) noexcept
{
    for (std::size_t i = 0; i < sources.size(); ++i) {
        if (sources[i] != 0U) {
            std::copy_n(rows.data() + (sources[i] - 1U) * width, width, rows.data() + i * width);
        }
    }
}

/// @brief Selects top-K experts and normalizes their weights (`REQ-019-05`).
/// @param[in,out] probs Router probabilities (clobbered to `-1.0F`).
/// @param[in] count Expert count.
/// @param[in] topK Number of experts to pick.
/// @param[out] topIds Selected expert indices.
/// @param[out] topWeights Normalized weights.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
inline void selectTopKBatch(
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

/// @brief Reserve the selected expert slot or leave an invalid handle for fallback.
/// @details REQ-019-16. A larger allocation in the other slot cannot establish this buffer's capacity.
/// @param[in,out] backend Compute backend that owns the allocation.
/// @param[in,out] slot Handle for this layer's ring position.
/// @param[in] bytes Required packed weight extent in bytes.
/// @throws None (noexcept).
/// @satisfies REQ-019-16
inline void ensureStagingSlot(compute::Backend& backend, compute::BufferId& slot, std::size_t bytes) noexcept
{
    if ((slot != compute::invalidBufferId) && (backend.bufferSize(slot).value_or(0U) >= bytes)) {
        return;
    }
    detail::releaseComputeBuffer(backend, slot);
    slot = backend.allocate(bytes).value_or(compute::invalidBufferId);
}

/// @brief Enqueue the gate, up and down copies in compute order.
/// @details REQ-019-16. OpenCL 1.2 §5.1 orders each overwrite after earlier readers on the same in-order queue.
///          A failed copy prevents the caller from installing any staged handle.
/// @param[in,out] backend Backend that owns both sets of buffers.
/// @param[in] slots Destination ring slots for this layer.
/// @param[in] weights Source buffers in pinned host memory.
/// @param[in] sizes Packed byte count for each source.
/// @return Success after all copies enqueue, or the first transfer error.
/// @throws None (noexcept).
/// @satisfies REQ-019-16
[[nodiscard]] inline std::expected<void, compute::ErrorCode> copyStagedExperts(compute::Backend& backend,
    const std::array<compute::BufferId, 3>& slots, const std::array<compute::BufferId, 3>& weights,
    const std::array<std::size_t, 3>& sizes) noexcept
{
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const std::expected<void, compute::ErrorCode> copied = backend.copyBuffer(slots[i], weights[i], sizes[i]);
        if (!copied) {
            return copied;
        }
    }
    return { };
}

/// @brief Applies softmax in-place over `logits[0..count)` (`REQ-019-05`).
/// @param[in,out] logits Raw logits overwritten with probabilities.
/// @param[in] count Number of experts.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
inline void softmaxBatchInPlace(std::vector<float>& logits, std::size_t count) noexcept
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

} // namespace herald::runner
