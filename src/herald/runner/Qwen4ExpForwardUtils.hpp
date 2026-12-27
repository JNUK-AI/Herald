#pragma once

// REQ-019-04, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
#include "gguf/Quant.hpp"
#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace herald::runner {

using DimPair     = std::pair<std::size_t, std::size_t>;
using TopKIds     = std::array<std::size_t, 16>;
using TopKWeights = std::array<float, 16>;

/// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-04`).
/// @param[in] gateType Gate tensor quantization type.
/// @param[in] upType Up tensor quantization type.
/// @return `true` if `gateType == upType` and matches `Q4_K`, `Q5_K`, or `IQ4_XS`.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
[[nodiscard]] inline bool supportsFusedMoeSwiGlu(gguf::TensorType gateType, gguf::TensorType upType) noexcept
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

/// @brief Builds the causal PLE n-gram context window ending at `tokenId` (`REQ-019-04`).
/// @param[in] history Preceding token history.
/// @param[in] tokenId Current token ID.
/// @param[in] nGram Configured n-gram order.
/// @param[in] eos EOS token ID resetting the window.
/// @return Fixed context buffer filled with token IDs or `eos`.
/// @throws None (noexcept).
/// @satisfies REQ-019-11
[[nodiscard]] inline std::array<std::uint64_t, 8> buildPleContext(
    const std::vector<std::uint32_t>& history,
    std::uint32_t tokenId,
    std::size_t nGram,
    std::uint64_t eos) noexcept
{
    std::array<std::uint64_t, 8> ctx { };
    ctx[0]   = tokenId;
    bool cut = false;
    for (std::size_t s = 1; (s < nGram) && (s < ctx.size()); ++s) {
        const bool outOfBounds   = cut || (s > history.size());
        const std::uint32_t prev = outOfBounds ? static_cast<std::uint32_t>(eos) : history[history.size() - s];
        cut                      = outOfBounds || (prev == eos);
        ctx[s]                   = cut ? eos : prev;
    }
    return ctx;
}

/// @brief Dispatches a floating-point or legacy quantized `matVec` kernel (`REQ-019-04`).
/// @param[in,out] backend Compute backend.
/// @param[in] dst Output device buffer.
/// @param[in] id Weight buffer handle.
/// @param[in] type Quantization type.
/// @param[in] dims Pair of `(rows, cols)`.
/// @param[in] vec Input activation buffer.
/// @return Backend status or `NotSupported`.
/// @throws None (noexcept).
/// @satisfies REQ-019-04
struct MatVecCall {
    compute::BufferId dst { compute::invalidBufferId }; ///< Output buffer.
    compute::BufferId id { compute::invalidBufferId }; ///< Weight buffer.
    gguf::TensorType type { gguf::TensorType::F32 }; ///< Weight encoding.
    std::size_t rows { 0 }; ///< Output rows.
    std::size_t cols { 0 }; ///< Input columns.
    compute::BufferId vec { compute::invalidBufferId }; ///< Input vector.
};
/// @brief Dispatches `F32`/`F16`/`Q8_0` `matVec` variants (`REQ-019-04`).
/// @param[in,out] backend Compute backend.
/// @param[in] call Matrix-vector descriptor.
/// @return Compute backend result, or `NotSupported` if `call.type` is not handled here.
/// @throws None (noexcept).
/// @satisfies REQ-019-11
[[nodiscard]] inline std::expected<void, compute::ErrorCode> dispatchMatVecBase(
    compute::Backend& backend,
    const MatVecCall& call) noexcept
{
    switch (call.type) {
    case gguf::TensorType::F32:
        return backend.matVecF32(call.dst, call.id, call.vec, call.rows, call.cols);
    case gguf::TensorType::F16:
        return backend.matVecF16(call.dst, call.id, call.vec, call.rows, call.cols);
    case gguf::TensorType::Q8_0:
        return backend.matVecQ80(call.dst, call.id, call.vec, call.rows, call.cols);
    default:
        return std::unexpected(compute::ErrorCode::NotSupported);
    }
}

/// @brief Dispatches `Q4_K`/`Q5_K`/`Q6_K` `matVec` variants (`REQ-019-04`).
/// @param[in,out] backend Compute backend.
/// @param[in] call Matrix-vector descriptor.
/// @return Compute backend result, or `NotSupported` if `call.type` is unsupported.
/// @throws None (noexcept).
/// @satisfies REQ-019-11
[[nodiscard]] inline std::expected<void, compute::ErrorCode> dispatchMatVecKQuant(
    compute::Backend& backend,
    const MatVecCall& call) noexcept
{
    switch (call.type) {
    case gguf::TensorType::Q4_K:
        return backend.matVecQ4K(call.dst, call.id, call.vec, call.rows, call.cols);
    case gguf::TensorType::Q5_K:
        return backend.matVecQ5K(call.dst, call.id, call.vec, call.rows, call.cols);
    case gguf::TensorType::Q6_K:
        return backend.matVecQ6K(call.dst, call.id, call.vec, call.rows, call.cols);
    case gguf::TensorType::IQ4_XS:
        return backend.matVecIQ4XS(call.dst, call.id, call.vec, call.rows, call.cols);
    default:
        return std::unexpected(compute::ErrorCode::NotSupported);
    }
}

/// @brief Computes normalized softmax probabilities over `logits` (`REQ-019-04`).
/// @param[in,out] logits Raw logits overwritten in-place with probabilities.
/// @param[in] count Number of experts.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
inline void softmaxInPlace(std::vector<float>& logits, std::size_t count) noexcept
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
    const float invSum = 1.0F / sumExp;
    for (std::size_t e = 0; e < count; ++e) {
        logits[e] *= invSum;
    }
}

/// @brief Selects top-K experts and normalizes their weights (`REQ-019-04`).
/// @param[in,out] probs Expert probabilities (clobbered to `-1.0F` as picked).
/// @param[in] count Total experts.
/// @param[in] topK Experts to select (`<= 16`).
/// @param[out] topIds Selected expert indices.
/// @param[out] topWeights Normalized weights.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
inline void selectTopKExperts(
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

/// @brief Host expert weight layout.
/// @satisfies REQ-019-04
struct HostExpertSlice {
    const std::byte* gBase { nullptr }; ///< Gate base address.
    const std::byte* uBase { nullptr }; ///< Up projection base address.
    const std::byte* dBase { nullptr }; ///< Down projection base address.
    std::size_t gRowBytes { 0 }; ///< Gate row stride in bytes.
    std::size_t uRowBytes { 0 }; ///< Up projection row stride in bytes.
    std::size_t dRowBytes { 0 }; ///< Down projection row stride in bytes.
    gguf::TensorType gType { gguf::TensorType::F32 }; ///< Gate weight encoding.
    gguf::TensorType uType { gguf::TensorType::F32 }; ///< Up projection weight encoding.
    gguf::TensorType dType { gguf::TensorType::F32 }; ///< Down projection weight encoding.
};

/// @brief Computes one expert's SwiGLU output on the host (`REQ-019-04`).
/// @param[in] ex Expert weights.
/// @param[in] dims Hidden and intermediate widths.
/// @param[in] mixed Input activations.
/// @param[out] inter Intermediate activations.
/// @param[out] out Expert result.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
inline void runOneHostExpert(
    const HostExpertSlice& ex,
    DimPair dims,
    const float* mixed,
    float* inter,
    float* out) noexcept
{
    const std::size_t hidden = dims.first;
    const std::size_t ff     = dims.second;
    for (std::size_t r = 0; r < ff; ++r) {
        const float g = compute::dotQuantizedRow(ex.gBase + r * ex.gRowBytes, ex.gType, mixed, hidden);
        const float u = compute::dotQuantizedRow(ex.uBase + r * ex.uRowBytes, ex.uType, mixed, hidden);
        inter[r]      = detail::silu(g) * u;
    }
    for (std::size_t r = 0; r < hidden; ++r) {
        out[r] = compute::dotQuantizedRow(ex.dBase + r * ex.dRowBytes, ex.dType, inter, ff);
    }
}

/// @brief Applies sigmoid gating to host PLE key/query pairs (`REQ-019-04`).
/// @param[in] key Normed PLE key `[hc * h]`.
/// @param[in] query Normed PLE query `[hc * h]`.
/// @param[in] val Projected PLE value `[h]`.
/// @param[in] dims Pair `(hc, h)`.
/// @param[out] gated Output gated tensor `[hc * h]`.
/// @throws None (noexcept).
/// @satisfies REQ-019-11
inline void gatePleHost(
    const std::vector<float>& key,
    const std::vector<float>& query,
    const std::vector<float>& val,
    DimPair dims,
    std::vector<float>& gated) noexcept
{
    const std::size_t hc = dims.first;
    const std::size_t h  = dims.second;
    const float scale    = 1.0F / std::sqrt(static_cast<float>(h));
    for (std::size_t s = 0; s < hc; ++s) {
        const std::size_t base = s * h;
        float dot              = 0.0F;
        for (std::size_t d = 0; d < h; ++d) {
            dot += key[base + d] * query[base + d];
        }
        dot *= scale;
        const float mag  = std::sqrt(std::max(std::abs(dot), 1e-6F));
        const float sgn  = (dot > 0.0F) ? 1.0F : ((dot < 0.0F) ? -1.0F : 0.0F);
        const float gate = detail::sigmoid(sgn * mag);
        for (std::size_t d = 0; d < h; ++d) {
            gated[base + d] = val[d] * gate;
        }
    }
}

/// @brief PLE convolution inputs and history.
/// @satisfies REQ-019-04
struct PleConvArgs {
    const std::vector<float>* conv1d { nullptr }; ///< Convolution weights.
    std::vector<float>* history { nullptr }; ///< Prior activations.
    const std::vector<float>* convIn { nullptr }; ///< Convolution input.
    const std::vector<float>* gated { nullptr }; ///< Gated activations.
    std::size_t kern { 0 }; ///< Kernel width.
    std::size_t dil { 0 }; ///< Dilation factor.
};

/// @brief Applies dilated depthwise PLE conv1d and shifts the history ring (`REQ-019-04`).
/// @param[in] args Convolution parameters and history.
/// @param[in,out] resHc Residual activations.
/// @throws None (noexcept).
/// @satisfies REQ-019-11
inline void applyPleConvAndShift(const PleConvArgs& args, std::vector<float>& resHc) noexcept
{
    const std::size_t hcDim   = resHc.size();
    const std::size_t histLen = (args.kern - 1) * args.dil;
    for (std::size_t c = 0; c < hcDim; ++c) {
        float acc = (*args.conv1d)[c * args.kern + (args.kern - 1)] * (*args.convIn)[c];
        for (std::size_t k = 0; k + 1 < args.kern; ++k) {
            acc += (*args.conv1d)[c * args.kern + k] * (*args.history)[k * args.dil * hcDim + c];
        }
        resHc[c] += (*args.gated)[c] + detail::silu(acc);
    }
    if (histLen > 1) {
        std::memmove(args.history->data(), args.history->data() + hcDim, (histLen - 1) * hcDim * sizeof(float));
    }
    std::memcpy(args.history->data() + (histLen - 1) * hcDim, args.convIn->data(), hcDim * sizeof(float));
}

} // namespace herald::runner
