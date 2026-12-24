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

    using DimPair = std::pair<std::size_t, std::size_t>;
    using TopKIds = std::array<std::size_t, 16>;
    using TopKWeights = std::array<float, 16>;

    /// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-04`).
    /// @param[in] gateType Gate tensor quantization type.
    /// @param[in] upType Up tensor quantization type.
    /// @return `true` if `gateType == upType` and matches `Q4_K`, `Q5_K`, or `IQ4_XS`.
    /// @throws None (noexcept).
    [[nodiscard]] bool supportsFusedMoeSwiGlu(Gguf::TensorType gateType, Gguf::TensorType upType) noexcept
    {
        if (gateType != upType) {
            return false;
        }
        return gateType == Gguf::TensorType::Q4_K
            || gateType == Gguf::TensorType::Q5_K
            || gateType == Gguf::TensorType::IQ4_XS;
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
        ctx[0] = tokenId;
        bool cut = false;
        for (std::size_t s = 1; s < nGram && s < ctx.size(); ++s) {
            const bool outOfBounds = cut || s > history.size();
            const std::uint32_t prev = outOfBounds ? static_cast<std::uint32_t>(eos) : history[history.size() - s];
            cut = outOfBounds || (prev == eos);
            ctx[s] = cut ? eos : prev;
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
        Compute::BufferId dst { Compute::invalidBufferId };
        Compute::BufferId id { Compute::invalidBufferId };
        Gguf::TensorType type { Gguf::TensorType::F32 };
        std::size_t rows { 0 };
        std::size_t cols { 0 };
        Compute::BufferId vec { Compute::invalidBufferId };
    };

    /// @brief Dispatches `F32`/`F16`/`Q8_0` `matVec` variants (`REQ-019-04`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] call Matrix-vector descriptor.
    /// @return Compute backend result, or `NotSupported` if `call.type` is not handled here.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, Compute::ErrorCode> dispatchMatVecBase(
        Compute::Backend& backend,
        const MatVecCall& call) noexcept
    {
        switch (call.type) {
        case Gguf::TensorType::F32:
            return backend.matVecF32(call.dst, call.id, call.vec, call.rows, call.cols);
        case Gguf::TensorType::F16:
            return backend.matVecF16(call.dst, call.id, call.vec, call.rows, call.cols);
        case Gguf::TensorType::Q8_0:
            return backend.matVecQ80(call.dst, call.id, call.vec, call.rows, call.cols);
        default:
            return std::unexpected(Compute::ErrorCode::NotSupported);
        }
    }

    /// @brief Dispatches `Q4_K`/`Q5_K`/`Q6_K` `matVec` variants (`REQ-019-04`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] call Matrix-vector descriptor.
    /// @return Compute backend result, or `NotSupported` if `call.type` is unsupported.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, Compute::ErrorCode> dispatchMatVecKQuant(
        Compute::Backend& backend,
        const MatVecCall& call) noexcept
    {
        switch (call.type) {
        case Gguf::TensorType::Q4_K:
            return backend.matVecQ4K(call.dst, call.id, call.vec, call.rows, call.cols);
        case Gguf::TensorType::Q5_K:
            return backend.matVecQ5K(call.dst, call.id, call.vec, call.rows, call.cols);
        case Gguf::TensorType::Q6_K:
            return backend.matVecQ6K(call.dst, call.id, call.vec, call.rows, call.cols);
        default:
            return std::unexpected(Compute::ErrorCode::NotSupported);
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
        Gguf::TensorType gType { Gguf::TensorType::F32 };
        Gguf::TensorType uType { Gguf::TensorType::F32 };
        Gguf::TensorType dType { Gguf::TensorType::F32 };
    };

    void runOneHostExpert(
        const HostExpertSlice& ex,
        DimPair dims,
        const float* mixed,
        float* inter,
        float* out) noexcept
    {
        const std::size_t hidden = dims.first;
        const std::size_t ff = dims.second;
        for (std::size_t r = 0; r < ff; ++r) {
            const float g = Compute::dotQuantizedRow(ex.gBase + r * ex.gRowBytes, ex.gType, mixed, hidden);
            const float u = Compute::dotQuantizedRow(ex.uBase + r * ex.uRowBytes, ex.uType, mixed, hidden);
            inter[r] = detail::silu(g) * u;
        }
        for (std::size_t r = 0; r < hidden; ++r) {
            out[r] = Compute::dotQuantizedRow(ex.dBase + r * ex.dRowBytes, ex.dType, inter, ff);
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
        const std::size_t h = dims.second;
        const float scale = 1.0F / std::sqrt(static_cast<float>(h));
        for (std::size_t s = 0; s < hc; ++s) {
            const std::size_t base = s * h;
            float dot = 0.0F;
            for (std::size_t d = 0; d < h; ++d) {
                dot += key[base + d] * query[base + d];
            }
            dot *= scale;
            const float mag = std::sqrt(std::max(std::abs(dot), 1e-6F));
            const float sgn = (dot > 0.0F) ? 1.0F : ((dot < 0.0F) ? -1.0F : 0.0F);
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
        const std::size_t hcDim = resHc.size();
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
    using DeviceSlot = Qwen4ExpModelRunner::DeviceSlot;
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
        const std::size_t nGram = runner.m_config.pleNgramSize;
        const std::size_t perGram = runner.m_config.pleHeadsPerNgram;
        const std::size_t headDim = runner.m_config.pleEmbedDim;
        const std::array<std::uint64_t, 8> ctx = buildPleContext(runner.m_tokHistory, tokenId, nGram, runner.m_config.pleEosTokenId);
        for (std::size_t n = 2; n <= nGram; ++n) {
            std::uint64_t mixed = ctx[0] * runner.m_config.pleMultipliers[0];
            for (std::size_t j = 1; j < n; ++j) {
                mixed ^= ctx[j] * runner.m_config.pleMultipliers[j];
            }
            const std::size_t baseHead = (n - 2) * perGram;
            for (std::size_t g = 0; g < perGram; ++g) {
                const std::size_t hi = baseHead + g;
                const std::uint64_t row = (mixed % runner.m_config.pleHeadVocabSizes[hi]) + runner.m_config.pleHeadOffsets[hi];
                if (row >= runner.m_pleTable.ne1) {
                    return std::unexpected(detail::runnerError("PLE row index out of range", "invalid_ple_row"));
                }
                const std::byte* rowPtr = runner.m_pleTable.data + static_cast<std::size_t>(row) * runner.m_pleTable.rowBytes;
                if (!detail::dequantizeRow(rowPtr, runner.m_pleTable.type, headDim, runner.m_hPleEmb.data() + hi * headDim)) {
                    return std::unexpected(detail::runnerError("Unsupported PLE table format", "unsupported_type"));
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
        const std::size_t topK = runner.m_config.expertUsedCount;
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t ff = runner.m_config.expertFfnDim;
        const bool useTiered = (layer.expertRemapDev != Compute::invalidBufferId);
        const bool canFuse = supportsFusedMoeSwiGlu(layer.gateExps.type, layer.upExps.type);
        std::expected<void, herald::types::APIError> ok = canFuse
            ? runDeviceMoeFused(dev, layer, useTiered, runner.m_config)
            : runDeviceMoeUnfused(dev, layer, useTiered, runner.m_config);
        if (!ok) {
            return ok;
        }
        return useTiered
            ? detail::wrapCompute(dev.backend->moeMatVecTiered(dev.bufMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true))
            : detail::wrapCompute(dev.backend->moeMatVec(dev.bufMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true));
    }

    /// @brief Runs fused `moeFusedSwiGlu` (tiered or resident) (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeFused(
        DeviceSlot& dev,
        const LayerWeights& layer,
        bool useTiered,
        const Qwen4ExpConfig& cfg) noexcept
    {
        return useTiered
            ? detail::wrapCompute(dev.backend->moeFusedSwiGluTiered(dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, cfg.expertFfnDim, cfg.hiddenDim, cfg.expertUsedCount))
            : detail::wrapCompute(dev.backend->moeFusedSwiGlu(dev.bufMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, cfg.expertFfnDim, cfg.hiddenDim, cfg.expertUsedCount));
    }

    /// @brief Runs unfused gate, up, and `siluMul` MoE projections (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runDeviceMoeUnfused(
        DeviceSlot& dev,
        const LayerWeights& layer,
        bool useTiered,
        const Qwen4ExpConfig& cfg) noexcept
    {
        const std::size_t ff = cfg.expertFfnDim;
        const std::size_t hidden = cfg.hiddenDim;
        const std::size_t topK = cfg.expertUsedCount;
        const std::expected<void, Compute::ErrorCode> g = useTiered
            ? dev.backend->moeMatVecTiered(dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false)
            : dev.backend->moeMatVec(dev.bufMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false);
        if (!g) {
            return detail::wrapCompute(g);
        }
        const std::expected<void, Compute::ErrorCode> u = useTiered
            ? dev.backend->moeMatVecTiered(dev.bufMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false)
            : dev.backend->moeMatVec(dev.bufMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false);
        if (!u) {
            return detail::wrapCompute(u);
        }
        return detail::wrapCompute(dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * ff));
    }

    /// @brief Dispatches fused shared-expert SwiGLU when supported (`REQ-019-04`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryFusedSharedSwiGlu(
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t sharedFf,
        std::size_t hidden) noexcept
    {
        if (layer.gateShexp.type != layer.upShexp.type || layer.gateShexp.cols != hidden) {
            return false;
        }
        std::expected<void, Compute::ErrorCode> fr = std::unexpected(Compute::ErrorCode::NotSupported);
        const bool kAligned = (hidden % 256) == 0;
        if (layer.gateShexp.type == Gguf::TensorType::Q8_0 && (hidden % 32) == 0) {
            fr = dev.backend->fusedSwiGluQ80(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, sharedFf, hidden);
        } else if (kAligned && layer.gateShexp.type == Gguf::TensorType::Q4_K) {
            fr = dev.backend->fusedSwiGluQ4K(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, sharedFf, hidden);
        } else if (kAligned && layer.gateShexp.type == Gguf::TensorType::Q5_K) {
            fr = dev.backend->fusedSwiGluQ5K(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, sharedFf, hidden);
        } else if (kAligned && layer.gateShexp.type == Gguf::TensorType::Q6_K) {
            fr = dev.backend->fusedSwiGluQ6K(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, sharedFf, hidden);
        }
        if (fr) {
            return true;
        }
        if (fr.error() == Compute::ErrorCode::NotSupported) {
            return false;
        }
        return std::unexpected(detail::runnerError(std::string(Compute::describeError(fr.error()))));
    }

    /// @brief Runs full on-device Sparse MoE and gated shared expert (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runMoeDevice(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer) noexcept
    {
        const std::size_t nExp = runner.m_config.expertCount;
        const std::size_t topK = runner.m_config.expertUsedCount;
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t shFf = runner.m_config.sharedExpertFfnDim;
        if (const std::expected<void, herald::types::APIError> r = runner.matVec(dev, dev.bufRouterLogits, layer.routerWeightDev, dev.bufMixed); !r) {
            return r;
        }
        if (const std::expected<void, herald::types::APIError> tk = detail::wrapCompute(dev.backend->moeTopKRouter(dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, nExp, topK)); !tk) {
            return tk;
        }
        if (const std::expected<void, herald::types::APIError> ex = runDeviceMoeExperts(runner, dev, layer); !ex) {
            return ex;
        }
        const std::expected<bool, herald::types::APIError> fused = tryFusedSharedSwiGlu(dev, layer, shFf, hidden);
        if (!fused) {
            return std::unexpected(fused.error());
        }
        if (!*fused) {
            if (const std::expected<void, herald::types::APIError> s = runSharedExpertUnfused(runner, dev, layer, shFf); !s) {
                return s;
            }
        }
        if (const std::expected<void, herald::types::APIError> d = runner.matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate); !d) {
            return d;
        }
        if (const std::expected<void, herald::types::APIError> sg = runner.matVec(dev, dev.bufShGateScalar, layer.sharedGateWeightDev, dev.bufMixed); !sg) {
            return sg;
        }
        return detail::wrapCompute(dev.backend->moeWeightedCombine(dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, hidden, topK));
    }

    /// @brief Runs unfused shared expert gate, up, and `siluMul` (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertUnfused(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        std::size_t shFf) noexcept
    {
        if (const std::expected<void, herald::types::APIError> g = runner.matVec(dev, dev.bufShGate, layer.gateShexp, dev.bufMixed); !g) {
            return g;
        }
        if (const std::expected<void, herald::types::APIError> u = runner.matVec(dev, dev.bufShUp, layer.upShexp, dev.bufMixed); !u) {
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
        const std::size_t nExp = runner.m_config.expertCount;
        const std::size_t topK = runner.m_config.expertUsedCount;
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t ff = runner.m_config.expertFfnDim;
        if (const std::expected<void, herald::types::APIError> s = runSharedExpertUnfused(runner, dev, layer, runner.m_config.sharedExpertFfnDim); !s) {
            return s;
        }
        if (const std::expected<void, herald::types::APIError> d = runner.matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate); !d) {
            return d;
        }
        if (const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(dev.backend->download(dev.bufMixed, std::as_writable_bytes(std::span(runner.m_hMixed)))); !dl) {
            return dl;
        }
        for (std::size_t e = 0; e < nExp; ++e) {
            const float* w = layer.routerWeight.data() + e * hidden;
            float dot = 0.0F;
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
        const std::size_t ff = dims.second;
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
        if (const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(dev.backend->download(dev.bufBlockOut, std::as_writable_bytes(std::span(runner.m_hShOut)))); !dl) {
            return dl;
        }
        const std::size_t hidden = runner.m_config.hiddenDim;
        float shDot = 0.0F;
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
            const LayerWeights& l = layers[il];
            if (l.hasPle && l.pleConvRingDev != Compute::invalidBufferId && l.deviceIdx == curDev) {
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
        LayerWeights& l) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t keyDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
        const std::size_t valDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t convDim = keyDim * 2 + valDim;
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufQkvGate, l.attnQkvGate, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufBetaAlpha, l.ssmBetaAlpha, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->causalConv1dSilu(dev.bufConvOut, l.convState, dev.bufQkvGate, l.ssmConv1d.id, convDim, c.ssmConvKernel)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->deltaNetPrepare(dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, l.ssmDtBias.id, l.ssmA.id, c.ssmGroupCount, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, c.ssmTimeStepRank)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->gatedDeltaNetStep(dev.bufGdnOut, l.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, c.ssmTimeStepRank, c.ssmStateSize)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul(dev.bufGdnOut, dev.bufGdnOut, dev.bufQkvGate, l.ssmNorm.id, c.ssmTimeStepRank, c.ssmStateSize, c.rmsEps, convDim)); !ok) {
            return ok;
        }
        return runner.matVec(dev, dev.bufBlockOut, l.ssmOut, dev.bufGdnOut);
    }

    /// @brief Runs QSA sparse or dense attention core for one full-attention layer (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionCore(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        std::size_t position,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        if (!l.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, l.kCache, l.vCache, c.numQHeads, c.numKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType));
        }
        const std::size_t idxDim = c.indexerKeyLength;
        const std::size_t idxHeads = c.indexerHeadCount;
        const std::size_t cr = c.indexerCompressRatio;
        const std::size_t maxSel = (c.indexerTopK / cr) * cr + (cr - 1);
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufIdxKRaw, l.indexKProj, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys(l.idxKPoolCache, l.idxKRawRing, dev.bufIdxKRaw, l.indexKNorm.id, position, 1, idxDim, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps)); !ok) {
            return ok;
        }
        if (position + 1 <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, l.kCache, l.vCache, c.numQHeads, c.numKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType));
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufIdxQ, l.indexQProj, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufIdxQ, dev.bufIdxQ, l.indexQNorm.id, idxHeads, idxDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK(dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, l.idxKPoolCache, position, 1, idxHeads, idxDim, cr, c.indexerTopK)); !ok) {
            return ok;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionSparse(dev.bufAttnOut, dev.bufQ, l.kCache, l.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, c.numQHeads, c.numKVHeads, c.headDim, maxSel, attnScale, runner.m_options.kvCacheType));
    }

    /// @brief Runs single-token full GQA/QSA attention sublayer (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionSublayer(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        std::size_t position,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t qDim = static_cast<std::size_t>(c.numQHeads) * c.headDim;
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufQFull, l.attnQ, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufK, l.attnK, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufV, l.attnV, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->splitInterleaved(dev.bufQ, dev.bufQGate, dev.bufQFull, c.numQHeads, c.headDim)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufQ, dev.bufQ, l.attnQNorm.id, c.numQHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->kNormRopeKvStore(l.kCache, l.vCache, dev.bufK, dev.bufV, l.attnKNorm.id, c.numKVHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps, runner.m_options.kvCacheType)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runAttentionCore(runner, dev, l, position, attnScale); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, qDim)); !ok) {
            return ok;
        }
        return runner.matVec(dev, dev.bufBlockOut, l.attnOutput, dev.bufAttnOut);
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
        const bool hasNextSame = (il + 1 < runner.m_layers.size())
            && (runner.m_layers[il + 1].deviceIdx == curDev)
            && !runner.m_layers[il + 1].hasPle;
        if (hasNextSame) {
            const LayerWeights& next = runner.m_layers[il + 1];
            const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, next.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, next.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount));
            return ok ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(ok.error());
        }
        const bool fuseOut = (il + 1 == runner.m_layers.size()) && computeLogits && (curDev == runner.m_outputDeviceIdx);
        if (fuseOut) {
            const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, runner.m_outputHcNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_outputHcNormElems == c.hiddenDim, c.rmsEps, c.hcCount));
            return ok ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(ok.error());
        }
        const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim));
        return ok ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(ok.error());
    }

    /// @brief Moves `bufResHc` between two device slots across a pipeline boundary (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> transferResidual(
        Qwen4ExpModelRunner& runner,
        std::size_t srcDev,
        std::size_t dstDev) noexcept
    {
        if (const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(runner.m_devices[srcDev].backend->download(runner.m_devices[srcDev].bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc)))); !dl) {
            return dl;
        }
        return detail::wrapCompute(runner.m_devices[dstDev].backend->upload(runner.m_devices[dstDev].bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
    }

    /// @brief Runs optional PLE step on device or host fallback (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runLayerPleIfPresent(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerWeights& l,
        std::uint32_t tokenId,
        bool preUploaded)
    {
        if (l.pleConvRingDev != Compute::invalidBufferId) {
            return runner.runPleLayerDevice(dev, l, tokenId, preUploaded);
        }
        if (const std::expected<void, herald::types::APIError> dl = detail::wrapCompute(dev.backend->download(dev.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc)))); !dl) {
            return dl;
        }
        if (const std::expected<void, herald::types::APIError> p = runner.runPleLayer(dev, runner.m_hResHc, l, tokenId); !p) {
            return p;
        }
        return detail::wrapCompute(dev.backend->upload(dev.bufResHc, std::as_bytes(std::span(runner.m_hResHc))));
    }

    /// @brief Executes one trunk layer during single-token forward pass (`REQ-019-04`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSingleLayerStep(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::uint32_t tokenId,
        std::size_t position,
        std::pair<std::size_t, std::size_t>& statePair)
    {
        LayerWeights& l = runner.m_layers[il];
        const bool preUp = (il == statePair.second);
        const bool computeLogits = (statePair.first & 2U) != 0U;
        bool normReady = (statePair.first & 1U) != 0U;
        DeviceSlot& dev = runner.m_devices[l.deviceIdx];
        if (runner.m_dflash && il < runner.m_dflashLayerSlot.size() && runner.m_dflashLayerSlot[il] >= 0) {
            if (const std::expected<void, herald::types::APIError> t = runner.tapDflashLayer(dev, il, dev.bufResHc, 1); !t) {
                return t;
            }
        }
        if (l.hasPle) {
            if (const std::expected<void, herald::types::APIError> p = runLayerPleIfPresent(runner, dev, l, tokenId, preUp); !p) {
                return p;
            }
            normReady = false;
        }
        const std::expected<void, herald::types::APIError> mix = normReady
            ? runner.runHcMixPostNormDevice(dev, l.hcAttnDownInject, l.hcAttnUp)
            : runner.runHcMixDevice(dev, l.hcAttnNormDev, l.hcAttnNormElems, l.hcAttnDownInject, l.hcAttnUp);
        if (!mix) {
            return mix;
        }
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(runner.m_config.headDim));
        const std::expected<void, herald::types::APIError> sub = l.isRecurrent
            ? runRecurrentSublayer(runner, dev, l)
            : runAttentionSublayer(runner, dev, l, position, attnScale);
        if (!sub) {
            return sub;
        }
        const Qwen4ExpConfig& c = runner.m_config;
        if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, l.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, l.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount)); !rn) {
            return rn;
        }
        if (const std::expected<void, herald::types::APIError> fm = runner.runHcMixPostNormDevice(dev, l.hcFfnDownInject, l.hcFfnUp); !fm) {
            return fm;
        }
        if (const std::expected<void, herald::types::APIError> moe = runner.runMoeFfn(dev, l); !moe) {
            return moe;
        }
        const std::expected<bool, herald::types::APIError> nextNorm = injectResidualAndMaybeNorm(runner, dev, il, l.deviceIdx, computeLogits);
        if (!nextNorm) {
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
        const std::byte* embRow = runner.m_tokEmbd.data + static_cast<std::size_t>(tokenId) * runner.m_tokEmbd.rowBytes;
        if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, runner.m_hResHc.data())) {
            return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
        }
        for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
            std::memcpy(runner.m_hResHc.data() + s * hidden, runner.m_hResHc.data(), hidden * sizeof(float));
        }
        if (const std::expected<void, herald::types::APIError> up = detail::wrapCompute(runner.m_devices[curDev].backend->upload(runner.m_devices[curDev].bufResHc, std::as_bytes(std::span(runner.m_hResHc)))); !up) {
            return std::unexpected(up.error());
        }
        const std::size_t prePle = findPreUploadedPleLayer(runner.m_layers, curDev);
        if (prePle < runner.m_layers.size()) {
            if (const std::expected<void, herald::types::APIError> p = runner.preparePleEmbeddingHost(tokenId); !p) {
                return std::unexpected(p.error());
            }
            if (const std::expected<void, herald::types::APIError> pu = detail::wrapCompute(runner.m_devices[curDev].backend->upload(runner.m_devices[curDev].bufPleEmb, std::as_bytes(std::span(runner.m_hPleEmb)))); !pu) {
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
                if (const std::expected<void, herald::types::APIError> tr = transferResidual(runner, curDev, runner.m_layers[il].deviceIdx); !tr) {
                    return std::unexpected(tr.error());
                }
                curDev = runner.m_layers[il].deviceIdx;
                statePair.first &= ~1ULL;
                layersOnCurDev = 0;
            }
            if (const std::expected<void, herald::types::APIError> st = runSingleLayerStep(runner, il, tokenId, position, statePair); !st) {
                return std::unexpected(st.error());
            }
            if (layersOnCurDev == 0 || (layersOnCurDev % 4) == 0) {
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
            if (const std::expected<void, herald::types::APIError> lm = runner.matVec(outDev, outDev.bufLogits, runner.m_lmHead, outDev.bufMixed); !lm) {
                return lm;
            }
        }
        if (!runner.m_mtpActive || !runner.m_mtp) {
            return { };
        }
        const std::size_t hcBytes = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
        if (const std::expected<void, herald::types::APIError> c0 = detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpChainHidden, outDev.bufResHc, hcBytes)); !c0) {
            return c0;
        }
        if (position > 0) {
            if (const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&tokenId, 1), false, false, position - 1, position, false }); !m) {
                return m;
            }
        }
        return detail::wrapCompute(outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcBytes));
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::matVec(
    DeviceSlot& dev,
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId vec) const noexcept
{
    const MatVecCall call { dst, w.id, w.type, w.rows, w.cols, vec };
    std::expected<void, Compute::ErrorCode> res = dispatchMatVecBase(*dev.backend, call);
    if (!res && res.error() == Compute::ErrorCode::NotSupported) {
        res = dispatchMatVecKQuant(*dev.backend, call);
    }
    if (!res && res.error() == Compute::ErrorCode::NotSupported) {
        return std::unexpected(detail::runnerError("Unsupported device matVec weight type", "unsupported_type"));
    }
    return detail::wrapCompute(res, "matvec_failed");
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixPostNormDevice(
    DeviceSlot& dev,
    const DeviceWeight& downInject,
    const DeviceWeight& up) noexcept
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t loDim = m_config.hcLowRank;
    if (const std::expected<void, herald::types::APIError> ok = matVec(dev, dev.bufHcLo, downInject, dev.bufHcIn); !ok) {
        return ok;
    }
    if (up.type == Gguf::TensorType::Q8_0 && (loDim % 32) == 0) {
        const std::expected<void, Compute::ErrorCode> fr = dev.backend->hcUpCombineQ80(dev.bufMixed, dev.bufHcIn, up.id, dev.bufHcLo, hc, h, loDim, 1);
        if (fr) {
            return { };
        }
        if (fr.error() != Compute::ErrorCode::NotSupported) {
            return detail::wrapCompute(fr);
        }
    }
    if (const std::expected<void, herald::types::APIError> act = detail::wrapCompute(dev.backend->hcActivateLo(dev.bufHcLo, loDim, hc)); !act) {
        return act;
    }
    if (const std::expected<void, herald::types::APIError> u = matVec(dev, dev.bufHcGate, up, dev.bufHcLo); !u) {
        return u;
    }
    return detail::wrapCompute(dev.backend->hcCombineStreams(dev.bufMixed, dev.bufHcIn, dev.bufHcGate, hc, h));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runHcMixDevice(
    DeviceSlot& dev,
    Compute::BufferId normWeightDev,
    std::size_t normElems,
    const DeviceWeight& downInject,
    const DeviceWeight& up) noexcept
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const bool broadcast = (normElems == h);
    if (const std::expected<void, herald::types::APIError> n = detail::wrapCompute(dev.backend->groupedRmsNorm(dev.bufHcIn, dev.bufResHc, normWeightDev, hc, h, broadcast, m_config.rmsEps)); !n) {
        return n;
    }
    return runHcMixPostNormDevice(dev, downInject, up);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runPleLayer(
    DeviceSlot& dev,
    std::vector<float>& resHc,
    LayerWeights& layer,
    std::uint32_t tokenId)
{
    if (const std::expected<void, herald::types::APIError> ok = ForwardOps::lookupPleRows(*this, tokenId); !ok) {
        return ok;
    }
    if (const std::expected<void, herald::types::APIError> up = detail::wrapCompute(dev.backend->upload(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb)))); !up) {
        return up;
    }
    if (const std::expected<void, herald::types::APIError> k = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb); !k) {
        return k;
    }
    if (const std::expected<void, herald::types::APIError> v = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb); !v) {
        return v;
    }
    if (const std::expected<void, herald::types::APIError> dk = detail::wrapCompute(dev.backend->download(dev.bufPleKey, std::as_writable_bytes(std::span(m_hPleKey)))); !dk) {
        return dk;
    }
    if (const std::expected<void, herald::types::APIError> dv = detail::wrapCompute(dev.backend->download(dev.bufPleVal, std::as_writable_bytes(std::span(m_hPleVal)))); !dv) {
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
    if (const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(position + 1); !kv) {
        return kv;
    }
    const std::size_t initDev = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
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
        if (const std::expected<void, herald::types::APIError> tr = ForwardOps::transferResidual(*this, res->first, m_outputDeviceIdx); !tr) {
            return tr;
        }
        normReady = false;
    }
    return ForwardOps::finalizeForwardOutput(*this, tokenId, position, computeLogits, normReady);
}

} // namespace herald::runner
