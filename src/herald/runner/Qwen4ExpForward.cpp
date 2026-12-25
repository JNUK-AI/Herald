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

namespace {

    using DimPair     = std::pair<std::size_t, std::size_t>;
    using TopKIds     = std::array<std::size_t, 16>;
    using TopKWeights = std::array<float, 16>;

    /// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-04`).
    /// @param[in] gateType Gate tensor quantization type.
    /// @param[in] upType Up tensor quantization type.
    /// @return `true` if `gateType == upType` and matches `Q4_K`, `Q5_K`, or `IQ4_XS`.
    /// @throws None (noexcept).
    [[nodiscard]] bool supportsFusedMoeSwiGlu(gguf::TensorType gateType, gguf::TensorType upType) noexcept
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
    [[nodiscard]] std::array<std::uint64_t, 8> buildPleContext(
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
    struct MatVecCall {
        compute::BufferId dst { compute::invalidBufferId };
        compute::BufferId id { compute::invalidBufferId };
        gguf::TensorType type { gguf::TensorType::F32 };
        std::size_t rows { 0 };
        std::size_t cols { 0 };
        compute::BufferId vec { compute::invalidBufferId };
    };

    /// @brief Dispatches `F32`/`F16`/`Q8_0` `matVec` variants (`REQ-019-04`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] call Matrix-vector descriptor.
    /// @return Compute backend result, or `NotSupported` if `call.type` is not handled here.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, compute::ErrorCode> dispatchMatVecBase(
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
    [[nodiscard]] std::expected<void, compute::ErrorCode> dispatchMatVecKQuant(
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
    void softmaxInPlace(std::vector<float>& logits, std::size_t count) noexcept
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
    void selectTopKExperts(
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

    /// @brief Computes one expert's SwiGLU output on the host (`REQ-019-04`).
    /// @param[in] weights Quantized gate/up/down base pointers and row metadata.
    /// @param[in] hidden Hidden dimension size.
    /// @param[in] ff Intermediate dimension size.
    /// @param[in] mixed Host input activation `[hidden]`.
    /// @param[out] inter Scratch buffer `[ff]`.
    /// @param[out] out Output buffer `[hidden]`.
    /// @throws None (noexcept).
    struct HostExpertSlice {
        const std::byte* gBase { nullptr };
        const std::byte* uBase { nullptr };
        const std::byte* dBase { nullptr };
        std::size_t gRowBytes { 0 };
        std::size_t uRowBytes { 0 };
        std::size_t dRowBytes { 0 };
        gguf::TensorType gType { gguf::TensorType::F32 };
        gguf::TensorType uType { gguf::TensorType::F32 };
        gguf::TensorType dType { gguf::TensorType::F32 };
    };

    void runOneHostExpert(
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
    void gatePleHost(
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

    /// @brief Applies dilated depthwise PLE conv1d and shifts the history ring (`REQ-019-04`).
    /// @param[in] conv1d Conv weights `[hcDim * kern]`.
    /// @param[in,out] history History buffer `[histLen * hcDim]`.
    /// @param[in] convIn Current normalized conv input `[hcDim]`.
    /// @param[in] gated Current gated value `[hcDim]`.
    /// @param[in] shape Pair `(kern, dil)`.
    /// @param[in,out] resHc Multi-stream residual `[hcDim]`.
    /// @throws None (noexcept).
    struct PleConvArgs {
        const std::vector<float>* conv1d { nullptr };
        std::vector<float>* history { nullptr };
        const std::vector<float>* convIn { nullptr };
        const std::vector<float>* gated { nullptr };
        std::size_t kern { 0 };
        std::size_t dil { 0 };
    };

    void applyPleConvAndShift(const PleConvArgs& args, std::vector<float>& resHc) noexcept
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

} // namespace

/// @cond INTERNAL
/// @brief Friend helper namespace struct decomposing single-token forward execution (`REQ-019-04`).
struct ForwardOps {
    using DeviceSlot   = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using DeviceWeight = Qwen4ExpModelRunner::DeviceWeight;

    /// @brief Looks up and dequantizes PLE n-gram rows into `runner.m_hPleEmb` (`REQ-019-04`).
    /// @param[in,out] runner Target runner instance.
    /// @param[in] tokenId Current token ID.
    /// @return Empty expected on success, or `APIError`.
    /// @throws std::bad_alloc if error formatting allocates.
    [[nodiscard]] static std::expected<void, herald::types::APIError> lookupPleRows(
        Qwen4ExpModelRunner& runner,
        std::uint32_t tokenId)
    {
        const std::size_t nGram                = runner.m_config.pleNgramSize;
        const std::size_t perGram              = runner.m_config.pleHeadsPerNgram;
        const std::size_t headDim              = runner.m_config.pleEmbedDim;
        const std::array<std::uint64_t, 8> ctx = buildPleContext(runner.m_tokHistory, tokenId, nGram, runner.m_config.pleEosTokenId);
        for (std::size_t n = 2; n <= nGram; ++n) {
            std::uint64_t mixed = ctx[0] * runner.m_config.pleMultipliers[0];
            for (std::size_t j = 1; j < n; ++j) {
                mixed ^= ctx[j] * runner.m_config.pleMultipliers[j];
            }
            const std::size_t baseHead = (n - 2) * perGram;
            for (std::size_t g = 0; g < perGram; ++g) {
                const std::size_t hi    = baseHead + g;
                const std::uint64_t row = (mixed % runner.m_config.pleHeadVocabSizes[hi]) + runner.m_config.pleHeadOffsets[hi];
                if (row >= runner.m_pleTable.ne1) {
                    return std::unexpected(detail::runnerError("PLE row index out of range", "invalid_ple_row"));
                }
                if (!runner.dequantizePleRow(row, headDim, runner.m_hPleEmb.data() + hi * headDim)) {
                    return std::unexpected(detail::runnerError("Unsupported or unreadable PLE table row", "unsupported_type"));
                }
            }
        }
        return { };
    }

    /// @brief Runs fused or fallback device SwiGLU for the routed MoE experts (`REQ-019-04`).
    /// @param[in] runner Owning runner.
    /// @param[in,out] dev Owning device slot.
    /// @param[in] layer Owning layer.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeExperts(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer) noexcept
    {
        const std::size_t topK                          = runner.m_config.expertUsedCount;
        const std::size_t hidden                        = runner.m_config.hiddenDim;
        const std::size_t ff                            = runner.m_config.expertFfnDim;
        const bool useTiered                            = (layer.expertRemapDev != compute::invalidBufferId);
        const bool canFuse                              = supportsFusedMoeSwiGlu(layer.gateExps.type, layer.upExps.type);
        std::expected<void, herald::types::APIError> ok = canFuse
            ? runDeviceMoeFused(dev, layer, useTiered, runner.m_config)
            : runDeviceMoeUnfused(dev, layer, useTiered, runner.m_config);
        if (!ok) {
            return ok;
        }
        return useTiered
            ? detail::wrapCompute(dev.backend->moeMatVecTiered({ dev.bufMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true }))
            : detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true }));
    }

    /// @brief Runs fused `moeFusedSwiGlu` (tiered or resident) (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeFused(
        DeviceSlot& dev,
        const LayerWeights& layer,
        bool useTiered,
        const Qwen4ExpConfig& cfg) noexcept
    {
        return useTiered
            ? detail::wrapCompute(dev.backend->moeFusedSwiGluTiered({ dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, cfg.expertFfnDim, cfg.hiddenDim, cfg.expertUsedCount }))
            : detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, cfg.expertFfnDim, cfg.hiddenDim, cfg.expertUsedCount }));
    }

    /// @brief Runs unfused gate, up, and `siluMul` MoE projections (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeUnfused(
        DeviceSlot& dev,
        const LayerWeights& layer,
        bool useTiered,
        const Qwen4ExpConfig& cfg) noexcept
    {
        const std::size_t ff                            = cfg.expertFfnDim;
        const std::size_t hidden                        = cfg.hiddenDim;
        const std::size_t topK                          = cfg.expertUsedCount;
        const std::expected<void, compute::ErrorCode> g = useTiered
            ? dev.backend->moeMatVecTiered({ dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false })
            : dev.backend->moeMatVec({ dev.bufMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false });
        if (!g) {
            return detail::wrapCompute(g);
        }
        const std::expected<void, compute::ErrorCode> u = useTiered
            ? dev.backend->moeMatVecTiered({ dev.bufMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false })
            : dev.backend->moeMatVec({ dev.bufMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false });
        if (!u) {
            return detail::wrapCompute(u);
        }
        return detail::wrapCompute(dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * ff));
    }

    /// @brief Dispatches a fused shared-expert SwiGLU kernel matching `type` (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, compute::ErrorCode> dispatchFusedSwiGlu(
        compute::Backend& backend,
        gguf::TensorType type,
        const compute::FusedSwiGluParams& params) noexcept
    {
        const bool kAligned = (params.cols % 256) == 0;
        if ((type == gguf::TensorType::Q8_0) && ((params.cols % 32) == 0)) {
            return backend.fusedSwiGluQ80(params);
        }
        if (kAligned && (type == gguf::TensorType::Q4_K)) {
            return backend.fusedSwiGluQ4K(params);
        }
        if (kAligned && (type == gguf::TensorType::Q5_K)) {
            return backend.fusedSwiGluQ5K(params);
        }
        if (kAligned && (type == gguf::TensorType::Q6_K)) {
            return backend.fusedSwiGluQ6K(params);
        }
        return std::unexpected(compute::ErrorCode::NotSupported);
    }

    /// @brief Dispatches fused shared-expert SwiGLU when supported (`REQ-019-04`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryFusedSharedSwiGlu(
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t sharedFf,
        std::size_t hidden) noexcept
    {
        if ((layer.gateShexp.type != layer.upShexp.type) || (layer.gateShexp.cols != hidden)) {
            return false;
        }
        const compute::FusedSwiGluParams params { dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, sharedFf, hidden };
        const std::expected<void, compute::ErrorCode> fr = dispatchFusedSwiGlu(*dev.backend, layer.gateShexp.type, params);
        if (fr.has_value()) {
            return true;
        }
        if (fr.error() == compute::ErrorCode::NotSupported) {
            return false;
        }
        return std::unexpected(detail::runnerError(std::string(compute::describeError(fr.error()))));
    }

    /// @brief Runs full on-device Sparse MoE and gated shared expert (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDevice(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer) noexcept
    {
        const std::size_t nExp                                = runner.m_config.expertCount;
        const std::size_t topK                                = runner.m_config.expertUsedCount;
        const std::size_t hidden                              = runner.m_config.hiddenDim;
        const std::size_t shFf                                = runner.m_config.sharedExpertFfnDim;
        const std::expected<void, herald::types::APIError> r2 = runner.matVec(dev, dev.bufRouterLogits, layer.routerWeightDev, dev.bufMixed);
        if (!r2) {
            return r2;
        }
        const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, nExp, topK }));
        if (!tk2) {
            return tk2;
        }
        const std::expected<void, herald::types::APIError> ex2 = runDeviceMoeExperts(runner, dev, layer);
        if (!ex2) {
            return ex2;
        }
        const std::expected<bool, herald::types::APIError> fused = tryFusedSharedSwiGlu(dev, layer, shFf, hidden);
        if (!fused) {
            return std::unexpected(fused.error());
        }
        if (!*fused) {
            const std::expected<void, herald::types::APIError> s = runSharedExpertUnfused(runner, dev, layer, shFf);
            if (!s) {
                return s;
            }
        }
        const std::expected<void, herald::types::APIError> d2 = runner.matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate);
        if (!d2) {
            return d2;
        }
        const std::expected<void, herald::types::APIError> sg = runner.matVec(dev, dev.bufShGateScalar, layer.sharedGateWeightDev, dev.bufMixed);
        if (!sg) {
            return sg;
        }
        return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, hidden, topK }));
    }

    /// @brief Runs unfused shared expert gate, up, and `siluMul` (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertUnfused(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t shFf) noexcept
    {
        const std::expected<void, herald::types::APIError> g2 = runner.matVec(dev, dev.bufShGate, layer.gateShexp, dev.bufMixed);
        if (!g2) {
            return g2;
        }
        const std::expected<void, herald::types::APIError> u = runner.matVec(dev, dev.bufShUp, layer.upShexp, dev.bufMixed);
        if (!u) {
            return u;
        }
        return detail::wrapCompute(dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, shFf));
    }

    /// @brief Runs hybrid host CPU MoE fallback overlapped with GPU shared expert (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeHostFallback(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer)
    {
        const std::size_t nExp                                = runner.m_config.expertCount;
        const std::size_t topK                                = runner.m_config.expertUsedCount;
        const std::size_t hidden                              = runner.m_config.hiddenDim;
        const std::size_t ff                                  = runner.m_config.expertFfnDim;
        const std::expected<void, herald::types::APIError> s2 = runSharedExpertUnfused(runner, dev, layer, runner.m_config.sharedExpertFfnDim);
        if (!s2) {
            return s2;
        }
        const std::expected<void, herald::types::APIError> d2 = runner.matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate);
        if (!d2) {
            return d2;
        }
        const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(dev.backend->download(dev.bufMixed, std::as_writable_bytes(std::span(runner.m_hMixed))));
        if (!dl) {
            return dl;
        }
        for (std::size_t e = 0; e < nExp; ++e) {
            const float* w = layer.routerWeight.data() + e * hidden;
            float dot      = 0.0F;
            for (std::size_t idx = 0; idx < hidden; ++idx) {
                dot += w[idx] * runner.m_hMixed[idx];
            }
            runner.m_hRouterLogits[e] = dot;
        }
        softmaxInPlace(runner.m_hRouterLogits, nExp);
        std::array<std::size_t, 16> topIds { };
        std::array<float, 16> topWeights { };
        selectTopKExperts(runner.m_hRouterLogits, nExp, topK, topIds, topWeights);
        dispatchHostExperts(runner, layer, topIds, topK, { hidden, ff });
        return combineHostMoeAndShared(runner, dev, layer, topWeights, topK);
    }

    /// @brief Dispatches selected experts across `m_expertPool` (`REQ-019-04`).
    static void dispatchHostExperts(
        Qwen4ExpModelRunner& runner,
        const LayerWeights& layer,
        const TopKIds& topIds,
        std::size_t topK,
        DimPair dims) noexcept
    {
        const std::size_t hidden = dims.first;
        const std::size_t ff     = dims.second;
        runner.m_expertPool.parallelFor(topK, [&](std::size_t k) {
            const std::size_t e = topIds[k];
            const HostExpertSlice ex {
                layer.gateExps.data + e * ff * layer.gateExps.rowBytes,
                layer.upExps.data + e * ff * layer.upExps.rowBytes,
                layer.downExps.data + e * hidden * layer.downExps.rowBytes,
                layer.gateExps.rowBytes,
                layer.upExps.rowBytes,
                layer.downExps.rowBytes,
                layer.gateExps.type,
                layer.upExps.type,
                layer.downExps.type
            };
            runOneHostExpert(ex, dims, runner.m_hMixed.data(), runner.m_hExpInter[k].data(), runner.m_hExpOut[k].data());
        });
    }

    /// @brief Combines host expert outputs with the gated GPU shared expert output (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> combineHostMoeAndShared(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const std::array<float, 16>& topWeights,
        std::size_t topK) noexcept
    {
        const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(dev.backend->download(dev.bufBlockOut, std::as_writable_bytes(std::span(runner.m_hShOut))));
        if (!dl) {
            return dl;
        }
        const std::size_t hidden = runner.m_config.hiddenDim;
        float shDot              = 0.0F;
        for (std::size_t d = 0; d < hidden; ++d) {
            shDot += layer.sharedGateWeight[d] * runner.m_hMixed[d];
        }
        const float shScale = detail::sigmoid(shDot);
        for (std::size_t d = 0; d < hidden; ++d) {
            float acc = runner.m_hShOut[d] * shScale;
            for (std::size_t k = 0; k < topK; ++k) {
                acc += runner.m_hExpOut[k][d] * topWeights[k];
            }
            runner.m_hBlockOut[d] = acc;
        }
        return detail::wrapCompute(dev.backend->upload(dev.bufBlockOut, std::as_bytes(std::span(runner.m_hBlockOut))));
    }

    /// @brief Finds the unique PLE layer eligible for pre-upload before layer 0 (`REQ-019-04`).
    [[nodiscard]] static std::size_t findPreUploadedPleLayer(
        const std::vector<LayerWeights>& layers,
        std::size_t curDev) noexcept
    {
        std::size_t match = layers.size();
        for (std::size_t il = 0; il < layers.size(); ++il) {
            const LayerWeights& layer = layers[il];
            if (layer.hasPle && layer.pleConvRingDev != compute::invalidBufferId && (layer.deviceIdx == curDev)) {
                if (match != layers.size()) {
                    return layers.size();
                }
                match = il;
            }
        }
        return match;
    }

    /// @brief Runs single-token recurrent Gated DeltaNet sublayer (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runRecurrentSublayer(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer) noexcept
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::size_t keyDim                               = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
        const std::size_t valDim                               = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t convDim                              = keyDim * 2 + valDim;
        const std::expected<void, herald::types::APIError> ok7 = runner.matVec(dev, dev.bufQkvGate, layer.attnQkvGate, dev.bufMixed);
        if (!ok7) {
            return ok7;
        }
        const std::expected<void, herald::types::APIError> ok6 = runner.matVec(dev, dev.bufBetaAlpha, layer.ssmBetaAlpha, dev.bufMixed);
        if (!ok6) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSilu({ dev.bufConvOut, layer.convState, dev.bufQkvGate, layer.ssmConv1d.id, convDim, c.ssmConvKernel }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepare({ dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, layer.ssmDtBias.id, layer.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, c.ssmTimeStepRank }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetStep({ dev.bufGdnOut, layer.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, c.ssmTimeStepRank, c.ssmStateSize }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufGdnOut, dev.bufGdnOut, dev.bufQkvGate, layer.ssmNorm.id, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, convDim }));
        if (!ok2) {
            return ok2;
        }
        return runner.matVec(dev, dev.bufBlockOut, layer.ssmOut, dev.bufGdnOut);
    }

    /// @brief Runs QSA sparse or dense attention core for one full-attention layer (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionCore(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        std::size_t position,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        if (!layer.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
        }
        const std::size_t idxDim                               = c.indexerKeyLength;
        const std::size_t idxHeads                             = c.indexerHeadCount;
        const std::size_t cr                                   = c.indexerCompressRatio;
        const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
        const std::expected<void, herald::types::APIError> ok6 = runner.matVec(dev, dev.bufIdxKRaw, layer.indexKProj, dev.bufMixed);
        if (!ok6) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ layer.idxKPoolCache, layer.idxKRawRing, dev.bufIdxKRaw, layer.indexKNorm.id, position, 1, idxDim, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        if (position + 1 <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
        }
        const std::expected<void, herald::types::APIError> ok4 = runner.matVec(dev, dev.bufIdxQ, layer.indexQProj, dev.bufMixed);
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufIdxQ, dev.bufIdxQ, layer.indexQNorm.id, idxHeads, idxDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, layer.idxKPoolCache, position, 1, idxHeads, idxDim, cr, c.indexerTopK }));
        if (!ok2) {
            return ok2;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionSparse({ dev.bufAttnOut, dev.bufQ, layer.kCache, layer.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, c.numQHeads, c.numKVHeads, c.headDim, maxSel, attnScale, runner.m_options.kvCacheType }));
    }

    /// @brief Runs single-token full GQA/QSA attention sublayer (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionSublayer(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        std::size_t position,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::size_t qDim                                 = static_cast<std::size_t>(c.numQHeads) * c.headDim;
        const std::expected<void, herald::types::APIError> ok9 = runner.matVec(dev, dev.bufQFull, layer.attnQ, dev.bufMixed);
        if (!ok9) {
            return ok9;
        }
        const std::expected<void, herald::types::APIError> ok8 = runner.matVec(dev, dev.bufK, layer.attnK, dev.bufMixed);
        if (!ok8) {
            return ok8;
        }
        const std::expected<void, herald::types::APIError> ok7 = runner.matVec(dev, dev.bufV, layer.attnV, dev.bufMixed);
        if (!ok7) {
            return ok7;
        }
        // REQ-008 / REQ-019-04: fused split + per-head RMSNorm + NeoX RoPE avoids global Q round-trip.
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufQ, dev.bufQGate, dev.bufQFull, layer.attnQNorm.id, c.numQHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ layer.kCache, layer.vCache, dev.bufK, dev.bufV, layer.attnKNorm.id, c.numKVHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps, runner.m_options.kvCacheType }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = runAttentionCore(runner, dev, layer, position, attnScale);
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, qDim));
        if (!ok2) {
            return ok2;
        }
        return runner.matVec(dev, dev.bufBlockOut, layer.attnOutput, dev.bufAttnOut);
    }

    /// @brief Injects FFN residual and fuses next norm when staying on device (`REQ-019-04`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> injectResidualAndMaybeNorm(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t il,
        std::size_t curDev,
        bool computeLogits) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const bool hasNextSame  = (il + 1 < runner.m_layers.size())
            && (runner.m_layers[il + 1].deviceIdx == curDev)
            && !runner.m_layers[il + 1].hasPle;
        if (hasNextSame) {
            const LayerWeights& next                              = runner.m_layers[il + 1];
            const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, next.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, next.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
            return ok ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(ok.error());
        }
        const bool fuseOut = (il + 1 == runner.m_layers.size()) && computeLogits && (curDev == runner.m_outputDeviceIdx);
        if (fuseOut) {
            const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, runner.m_outputHcNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_outputHcNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
            return ok ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(ok.error());
        }
        const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
        return ok ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(ok.error());
    }

    /// @brief Moves `bufResHc` between two device slots across a pipeline boundary (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferResidual(
        Qwen4ExpModelRunner& runner,
        std::size_t srcDev,
        std::size_t dstDev) noexcept
    {
        const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
        if (!dl) {
            return dl;
        }
        return detail::wrapCompute(runner.m_devices[dstDev].backend->upload(runner.m_devices[dstDev].bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
    }

    /// @brief Runs optional PLE step on device or host fallback (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runLayerPleIfPresent(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& layer,
        std::uint32_t tokenId,
        bool preUploaded)
    {
        if (layer.pleConvRingDev != compute::invalidBufferId) {
            return runner.runPleLayerDevice(dev, layer, tokenId, preUploaded);
        }
        const std::expected<void, herald::types::APIError> dl2 = detail::wrapCompute(dev.backend->download(dev.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
        if (!dl2) {
            return dl2;
        }
        const std::expected<void, herald::types::APIError> p = runner.runPleLayer(dev, runner.m_hResHc, layer, tokenId);
        if (!p) {
            return p;
        }
        return detail::wrapCompute(dev.backend->upload(dev.bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
    }

    /// @brief Runs optional DFlash2 tap and PLE injection before a single-token layer (`REQ-019-04`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> prepareSingleLayer(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t il,
        std::uint32_t tokenId,
        std::pair<bool, bool> preUpAndNorm)
    {
        LayerWeights& layer = runner.m_layers[il];
        if ((runner.m_dflash != nullptr) && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0)) {
            const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufResHc, 1);
            if (!t) {
                return std::unexpected(t.error());
            }
        }
        if (layer.hasPle) {
            const std::expected<void, herald::types::APIError> p = runLayerPleIfPresent(runner, dev, layer, tokenId, preUpAndNorm.first);
            if (!p) {
                return std::unexpected(p.error());
            }
            return false;
        }
        return preUpAndNorm.second;
    }

    /// @brief Executes one trunk layer during single-token forward pass (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSingleLayerStep(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::uint32_t tokenId,
        std::size_t position,
        std::pair<std::size_t, std::size_t>& statePair)
    {
        LayerWeights& layer                                          = runner.m_layers[il];
        DeviceSlot& dev                                              = runner.m_devices[layer.deviceIdx];
        const std::expected<bool, herald::types::APIError> normReady = prepareSingleLayer(runner, dev, il, tokenId, { il == statePair.second, (statePair.first & 1U) != 0U });
        if (!normReady.has_value()) {
            return std::unexpected(normReady.error());
        }
        const std::expected<void, herald::types::APIError> mix = *normReady
            ? runner.runHcMixPostNormDevice(dev, layer.hcAttnDownInject, layer.hcAttnUp)
            : runner.runHcMixDevice(dev, layer.hcAttnNormDev, layer.hcAttnNormElems, layer.hcAttnDownInject, layer.hcAttnUp);
        if (!mix) {
            return mix;
        }
        const float attnScale                                  = 1.0F / std::sqrt(static_cast<float>(runner.m_config.headDim));
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? runRecurrentSublayer(runner, dev, layer)
            : runAttentionSublayer(runner, dev, layer, position, attnScale);
        if (!sub) {
            return sub;
        }
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, layer.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, layer.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
        if (!rn2) {
            return rn2;
        }
        const std::expected<void, herald::types::APIError> fm2 = runner.runHcMixPostNormDevice(dev, layer.hcFfnDownInject, layer.hcFfnUp);
        if (!fm2) {
            return fm2;
        }
        const std::expected<void, herald::types::APIError> moe = runner.runMoeFfn(dev, layer);
        if (!moe) {
            return moe;
        }
        const std::expected<bool, herald::types::APIError> nextNorm = injectResidualAndMaybeNorm(runner, dev, il, layer.deviceIdx, (statePair.first & 2U) != 0U);
        if (!nextNorm.has_value()) {
            return std::unexpected(nextNorm.error());
        }
        statePair.first = (statePair.first & ~1ULL) | (*nextNorm ? 1ULL : 0ULL);
        return { };
    }

    /// @brief Embeds `tokenId`, uploads to `curDev`, and optionally pre-uploads PLE row (`REQ-019-04`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> embedAndUploadToken(
        Qwen4ExpModelRunner& runner,
        std::uint32_t tokenId,
        std::size_t curDev)
    {
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::byte* embRow  = runner.m_tokEmbd.data + static_cast<std::size_t>(tokenId) * runner.m_tokEmbd.rowBytes;
        if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, runner.m_hResHc.data())) {
            return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
        }
        for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
            std::memcpy(runner.m_hResHc.data() + s * hidden, runner.m_hResHc.data(), hidden * sizeof(float));
        }
        const std::expected<void, herald::types::APIError> up = detail::wrapCompute(runner.m_devices[curDev].backend->upload(runner.m_devices[curDev].bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
        if (!up) {
            return std::unexpected(up.error());
        }
        const std::size_t prePle = findPreUploadedPleLayer(runner.m_layers, curDev);
        if (prePle < runner.m_layers.size()) {
            const std::expected<void, herald::types::APIError> p2 = runner.preparePleEmbeddingHost(tokenId);
            if (!p2) {
                return std::unexpected(p2.error());
            }
            const std::expected<void, herald::types::APIError> pu = detail::wrapCompute(runner.m_devices[curDev].backend->upload(runner.m_devices[curDev].bufPleEmb, std::as_bytes(std::span(runner.m_hPleEmb))));
            if (!pu) {
                return std::unexpected(pu.error());
            }
        }
        return prePle;
    }

    /// @brief Runs all trunk layers for single-token forward pass (`REQ-019-04`).
    [[nodiscard]] static std::expected<std::pair<std::size_t, bool>, herald::types::APIError> runAllSingleLayers(
        Qwen4ExpModelRunner& runner,
        std::uint32_t tokenId,
        std::size_t position,
        std::size_t curDev,
        std::pair<std::size_t, std::size_t>& statePair)
    {
        std::size_t layersOnCurDev = 0;
        for (std::size_t il = 0; il < runner.m_layers.size(); ++il) {
            if (runner.m_layers[il].deviceIdx != curDev) {
                const std::expected<void, herald::types::APIError> tr = transferResidual(runner, curDev, runner.m_layers[il].deviceIdx);
                if (!tr) {
                    return std::unexpected(tr.error());
                }
                curDev = runner.m_layers[il].deviceIdx;
                statePair.first &= ~1ULL;
                layersOnCurDev = 0;
            }
            const std::expected<void, herald::types::APIError> st = runSingleLayerStep(runner, il, tokenId, position, statePair);
            if (!st) {
                return std::unexpected(st.error());
            }
            if (layersOnCurDev == 3U) {
                (void)runner.m_devices[curDev].backend->flush();
            }
            ++layersOnCurDev;
        }
        return std::pair<std::size_t, bool> { curDev, (statePair.first & 1ULL) != 0ULL };
    }

    /// @brief Computes output logits and updates MTP hidden carry buffer (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeForwardOutput(
        Qwen4ExpModelRunner& runner,
        std::uint32_t tokenId,
        std::size_t position,
        bool computeLogits,
        bool normReady)
    {
        DeviceSlot& outDev = runner.m_devices[runner.m_outputDeviceIdx];
        if (computeLogits) {
            const std::expected<void, herald::types::APIError> mix = normReady
                ? runner.runHcMixPostNormDevice(outDev, runner.m_outputHcDown, runner.m_outputHcUp)
                : runner.runHcMixDevice(outDev, runner.m_outputHcNormDev, runner.m_outputHcNormElems, runner.m_outputHcDown, runner.m_outputHcUp);
            if (!mix) {
                return mix;
            }
            const std::expected<void, herald::types::APIError> lm = runner.matVec(outDev, outDev.bufLogits, runner.m_lmHead, outDev.bufMixed);
            if (!lm) {
                return lm;
            }
        }
        if (!runner.m_mtpActive || !runner.m_mtp) {
            return { };
        }
        const std::size_t hcBytes                             = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
        const std::expected<void, herald::types::APIError> c0 = detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpChainHidden, outDev.bufResHc, hcBytes));
        if (!c0) {
            return c0;
        }
        if (position > 0) {
            const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&tokenId, 1), false, false, position - 1, position, false });
            if (!m) {
                return m;
            }
        }
        return detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcBytes));
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::matVec(
    DeviceSlot& dev,
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId vec) const noexcept
{
    const MatVecCall call { dst, w.id, w.type, w.rows, w.cols, vec };
    std::expected<void, compute::ErrorCode> res = dispatchMatVecBase(*dev.backend, call);
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        res = dispatchMatVecKQuant(*dev.backend, call);
    }
    if (!res && (res.error() == compute::ErrorCode::NotSupported)) {
        return std::unexpected(detail::runnerError("Unsupported device matVec weight type", "unsupported_type"));
    }
    return detail::wrapCompute(res, "matvec_failed");
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixPostNormDevice(
    DeviceSlot& dev,
    const DeviceWeight& downInject,
    const DeviceWeight& up) const noexcept
{
    const std::size_t hc                                   = m_config.hcCount;
    const std::size_t h                                    = m_config.hiddenDim;
    const std::size_t loDim                                = m_config.hcLowRank;
    const std::expected<void, herald::types::APIError> ok2 = this->matVec(dev, dev.bufHcLo, downInject, dev.bufHcIn);
    if (!ok2) {
        return ok2;
    }
    if ((up.type == gguf::TensorType::Q8_0) && ((loDim % 32) == 0)) {
        const std::expected<void, compute::ErrorCode> fr = dev.backend->hcUpCombineQ80({ dev.bufMixed, dev.bufHcIn, up.id, dev.bufHcLo, hc, h, loDim, 1 });
        if (fr) {
            return { };
        }
        if (fr.error() != compute::ErrorCode::NotSupported) {
            return detail::wrapCompute(fr);
        }
    }
    const std::expected<void, herald::types::APIError> act2 = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufHcLo, loDim, hc));
    if (!act2) {
        return act2;
    }
    const std::expected<void, herald::types::APIError> u = matVec(dev, dev.bufHcGate, up, dev.bufHcLo);
    if (!u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->hcCombineStreams({ dev.bufMixed, dev.bufHcIn, dev.bufHcGate, hc, h }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixDevice(
    DeviceSlot& dev,
    compute::BufferId normWeightDev,
    std::size_t normElems,
    const DeviceWeight& downInject,
    const DeviceWeight& up) const noexcept
{
    const std::size_t hc                                 = m_config.hcCount;
    const std::size_t h                                  = m_config.hiddenDim;
    const bool broadcast                                 = (normElems == h);
    const std::expected<void, herald::types::APIError> n = detail::wrapCompute(dev.backend->groupedRmsNorm({ dev.bufHcIn, dev.bufResHc, normWeightDev, hc, h, broadcast, m_config.rmsEps }));
    if (!n) {
        return n;
    }
    return this->runHcMixPostNormDevice(dev, downInject, up);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayer(
    DeviceSlot& dev,
    std::vector<float>& resHc,
    LayerWeights& layer,
    std::uint32_t tokenId)
{
    const std::expected<void, herald::types::APIError> ok2 = ForwardOps::lookupPleRows(*this, tokenId);
    if (!ok2) {
        return ok2;
    }
    const std::expected<void, herald::types::APIError> up2 = detail::wrapCompute(dev.backend->upload(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb))));
    if (!up2) {
        return up2;
    }
    const std::expected<void, herald::types::APIError> k2 = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb);
    if (!k2) {
        return k2;
    }
    const std::expected<void, herald::types::APIError> v2 = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb);
    if (!v2) {
        return v2;
    }
    const std::expected<void, herald::types::APIError> dk2 = detail::wrapCompute(dev.backend->download(dev.bufPleKey, std::as_writable_bytes(std::span(m_hPleKey))));
    if (!dk2) {
        return dk2;
    }
    const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(dev.backend->download(dev.bufPleVal, std::as_writable_bytes(std::span(m_hPleVal))));
    if (!dv) {
        return dv;
    }
    const detail::GroupedNormShape shape { m_config.hcCount, m_config.hiddenDim, m_config.rmsEps };
    detail::groupedRmsNorm(m_hPleKey.data(), layer.pleNormKey, shape, m_hPleKey.data());
    detail::groupedRmsNorm(resHc.data(), layer.pleNormQuery, shape, m_hPleQNorm.data());
    gatePleHost(m_hPleKey, m_hPleQNorm, m_hPleVal, { shape.groups, shape.groupSize }, m_hPleGated);
    detail::groupedRmsNorm(m_hPleGated.data(), layer.pleNormConv, shape, m_hPleConvIn.data());
    const PleConvArgs convArgs { &layer.pleConv1d, &layer.pleConvHistory, &m_hPleConvIn, &m_hPleGated, m_config.pleConvKernel, m_config.pleNgramSize };
    applyPleConvAndShift(convArgs, resHc);
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfn(
    DeviceSlot& dev,
    const LayerWeights& layer)
{
    if (layer.moeOnDevice) {
        return ForwardOps::runMoeDevice(*this, dev, layer);
    }
    m_hRouterLogits.assign(m_config.expertCount, 0.0F);
    return ForwardOps::runMoeHostFallback(*this, dev, layer);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    if (m_tensorParallel) {
        return forwardTokenTp(tokenId, position, computeLogits);
    }
    if (tokenId >= m_config.vocabSize) {
        return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
    }
    const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(position + 1);
    if (!kv) {
        return kv;
    }
    const std::size_t initDev                                        = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    const std::expected<std::size_t, herald::types::APIError> prePle = ForwardOps::embedAndUploadToken(*this, tokenId, initDev);
    if (!prePle) {
        return std::unexpected(prePle.error());
    }
    std::pair<std::size_t, std::size_t> statePair { computeLogits ? 2ULL : 0ULL, *prePle };
    const std::expected<std::pair<std::size_t, bool>, herald::types::APIError> res = ForwardOps::runAllSingleLayers(*this, tokenId, position, initDev, statePair);
    if (!res) {
        return std::unexpected(res.error());
    }
    m_tokHistory.push_back(tokenId);
    if (!computeLogits && !m_mtpActive) {
        return { };
    }
    bool normReady = res->second;
    if (res->first != m_outputDeviceIdx) {
        const std::expected<void, herald::types::APIError> tr = ForwardOps::transferResidual(*this, res->first, m_outputDeviceIdx);
        if (!tr) {
            return tr;
        }
        normReady = false;
    }
    return ForwardOps::finalizeForwardOutput(*this, tokenId, position, computeLogits, normReady);
}

} // namespace herald::runner
