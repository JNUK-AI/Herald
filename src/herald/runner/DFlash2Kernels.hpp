#pragma once

// REQ-007-01, REQ-008, REQ-019-01, REQ-021-01.
#include "herald/runner/DFlash2Drafter.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace herald::runner {

/// @brief Builds a pre-commit HTTP 500 `APIError` for `DFlash2Drafter` failures (`REQ-004-01`, `REQ-021-01`).
/// @param[in] message Human-readable error message.
/// @param[in] code Machine-readable error code.
/// @return Populated `APIError`.
/// @throws std::bad_alloc if string copying fails.
/// @satisfies REQ-004-01
[[nodiscard]] inline herald::types::APIError dflashError(std::string message, std::string code = "dflash2_error")
{
    return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
}

/// @brief Converts a `compute::ErrorCode` into a pre-commit `APIError` (`REQ-021-01`).
/// @param[in] err Compute backend error code.
/// @return Populated `APIError`.
/// @throws std::bad_alloc if string copying fails.
/// @satisfies REQ-004-01
[[nodiscard]] inline herald::types::APIError dflashComputeError(compute::ErrorCode err)
{
    return dflashError(std::string(compute::describeError(err)));
}

/// @brief Dequantizes FP16 or BF16 elements into `out` (`REQ-021-02`).
/// @param[in] src Source raw bytes.
/// @param[in] isF16 `true` for IEEE FP16, `false` for BF16.
/// @param[in] count Element count.
/// @param[out] out Destination float buffer.
/// @throws None (noexcept).
/// @satisfies REQ-021-04
inline void dequantizeHalfDflash(const std::byte* src, bool isF16, std::size_t count, float* out) noexcept
{
    for (std::size_t i = 0; i < count; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, src + i * 2U, sizeof(bits));
        out[i] = isF16 ? gguf::fp16ToFloat32(bits) : gguf::bf16ToFloat32(bits);
    }
}

/// @brief Dequantizes block-quantized tensors for DFlash2 (`REQ-021-02`).
/// @tparam Block Quantized block struct.
/// @tparam ElemCount Elements per block.
/// @tparam Decoder Per-block decode callable.
/// @param[in] src Source raw bytes.
/// @param[in] count Total element count.
/// @param[in] blockBytes Encoded byte size per block.
/// @param[out] out Destination float buffer.
/// @param[in] decode Per-block decoder.
/// @throws None (noexcept).
/// @satisfies REQ-021-04
template <typename Block, std::size_t ElemCount, typename Decoder>
inline void dequantizeBlocksDflash(const std::byte* src, std::size_t count, std::size_t blockBytes, float* out, Decoder decode) noexcept
{
    for (std::size_t b = 0; b < count / ElemCount; ++b) {
        Block blk { };
        std::memcpy(&blk, src + b * blockBytes, sizeof(blk));
        decode(blk, std::span<float, ElemCount>(out + b * ElemCount, ElemCount));
    }
}

/// @brief Dequantizes a GGUF tensor row into FP32 (`REQ-021-02`).
/// @param[in] src Source tensor bytes.
/// @param[in] type GGUF tensor quantization format.
/// @param[in] count Element count.
/// @param[out] out Destination float buffer.
/// @return `true` when `type` is supported, else `false`.
/// @throws None (noexcept).
/// @satisfies REQ-021-04
[[nodiscard]] inline bool dequantizeRowDflash(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
{
    switch (type) {
    case gguf::TensorType::F32:
        std::memcpy(out, src, count * sizeof(float));
        return true;
    case gguf::TensorType::F16:
        dequantizeHalfDflash(src, true, count, out);
        return true;
    case gguf::TensorType::BF16:
        dequantizeHalfDflash(src, false, count, out);
        return true;
    case gguf::TensorType::Q8_0:
        dequantizeBlocksDflash<gguf::BlockQ80, gguf::q80BlockElements>(src, count, gguf::q80BlockBytes, out, gguf::dequantizeQ80);
        return true;
    case gguf::TensorType::Q4_K:
        dequantizeBlocksDflash<gguf::BlockQ4K, gguf::superBlockElements>(src, count, gguf::q4KBlockBytes, out, gguf::dequantizeQ4K);
        return true;
    case gguf::TensorType::Q5_K:
        dequantizeBlocksDflash<gguf::BlockQ5K, gguf::superBlockElements>(src, count, gguf::q5KBlockBytes, out, gguf::dequantizeQ5K);
        return true;
    case gguf::TensorType::Q6_K:
        dequantizeBlocksDflash<gguf::BlockQ6K, gguf::superBlockElements>(src, count, gguf::q6KBlockBytes, out, gguf::dequantizeQ6K);
        return true;
    case gguf::TensorType::IQ4_XS:
        dequantizeBlocksDflash<gguf::BlockIQ4XS, gguf::iq4XsBlockElements>(src, count, gguf::iq4XsBlockBytes, out, gguf::dequantizeIQ4XS);
        return true;
    default:
        return false;
    }
}

/// @brief Returns `true` for formats supported directly by device `matMat` kernels.
/// @param[in] t Tensor quantisation format.
/// @return `true` if native device kernel exists.
/// @throws None (noexcept).
/// @satisfies REQ-021-04
[[nodiscard]] inline bool isNativeMatType(gguf::TensorType t) noexcept
{
    return (t == gguf::TensorType::F32) || (t == gguf::TensorType::F16) || (t == gguf::TensorType::Q8_0)
        || (t == gguf::TensorType::Q4_K) || (t == gguf::TensorType::Q5_K) || (t == gguf::TensorType::Q6_K)
        || (t == gguf::TensorType::IQ4_XS);
}

/// @brief Allocates and uploads a raw byte span to a compute backend (`REQ-021-01`).
/// @param[in,out] backend Active compute backend.
/// @param[in] bytes Source host bytes.
/// @return Device buffer handle, or `APIError`.
/// @throws std::bad_alloc if error formatting fails.
/// @satisfies REQ-021-06
[[nodiscard]] inline std::expected<compute::BufferId, herald::types::APIError> uploadDeviceBytes(
    compute::Backend& backend,
    std::span<const std::byte> bytes)
{
    const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(bytes.size());
    if (!id) {
        return std::unexpected(dflashError("DFlash2 device alloc failed", "alloc_failed"));
    }
    if (!backend.upload(*id, bytes)) {
        releaseComputeBufferId(backend, *id);
        return std::unexpected(dflashError("DFlash2 device upload failed", "upload_failed"));
    }
    return *id;
}

/// @brief Parses `dflash.target_layers` from unsigned or signed integer metadata arrays (`REQ-021-01`).
/// @param[in] view Parsed GGUF v3 file view.
/// @return Target layer indices, or `APIError`.
/// @throws std::bad_alloc if vector allocation fails.
/// @satisfies REQ-021-04
[[nodiscard]] inline std::expected<std::vector<std::uint32_t>, herald::types::APIError> parseTargetLayers(const gguf::FileView& view)
{
    const std::vector<std::uint32_t>* const tLayers = view.getUInt32Array("dflash.target_layers");
    if ((tLayers != nullptr) && !tLayers->empty()) {
        return *tLayers;
    }
    const std::vector<std::int32_t>* const iLayers = view.getInt32Array("dflash.target_layers");
    if (!(iLayers != nullptr) || iLayers->empty()) {
        return std::unexpected(dflashError("Missing dflash.target_layers metadata array", "invalid_metadata"));
    }
    std::vector<std::uint32_t> out;
    out.reserve(iLayers->size());
    for (const std::int32_t idx : *iLayers) {
        if (idx < 0) {
            return std::unexpected(dflashError("Negative index in dflash.target_layers", "invalid_metadata"));
        }
        out.push_back(static_cast<std::uint32_t>(idx));
    }
    return out;
}

/// @brief Parses `DFlash2Config` from a validated `dflash` GGUF v3 file view (`REQ-021-01`).
/// @brief Returns `true` when core DFlash2 dimensions satisfy architectural constraints (`REQ-021-01`).
/// @param[in] c Populated DFlash2 configuration.
/// @return `true` if valid, `false` otherwise.
/// @throws None (noexcept).
/// @satisfies REQ-021-04
[[nodiscard]] inline bool isValidDFlash2Config(const DFlash2Config& c) noexcept
{
    return (c.numLayers > 0) && (c.blockSize >= 2) && (c.hiddenDim > 0)
        && (c.convGroupSize > 0) && ((c.hiddenDim % c.convGroupSize) == 0)
        && (c.selectorRank > 0) && (c.selectorTopK > 0);
}

/// @param[in] view Parsed GGUF v3 view.
/// @return Populated `DFlash2Config` or `APIError`.
/// @throws std::bad_alloc if vector allocation fails.
/// @satisfies REQ-021-04
[[nodiscard]] inline std::expected<DFlash2Config, herald::types::APIError> parseDFlash2Config(const gguf::FileView& view)
{
    const std::optional<std::string_view> arch = view.getString("general.architecture");
    if (!arch.has_value() || (*arch != "dflash")) {
        return std::unexpected(dflashError("Expected general.architecture == 'dflash'", "invalid_arch"));
    }
    const std::optional<std::uint32_t> nLayers = view.getUInt32("dflash.block_count");
    const std::optional<std::uint32_t> hidden  = view.getUInt32("dflash.embedding_length");
    const std::optional<std::uint32_t> ffn     = view.getUInt32("dflash.feed_forward_length");
    const std::optional<std::uint32_t> qHeads  = view.getUInt32("dflash.attention.head_count");
    const std::optional<std::uint32_t> kvHeads = view.getUInt32("dflash.attention.head_count_kv");
    if (!nLayers.has_value() || !hidden.has_value() || !ffn.has_value() || !qHeads.has_value() || !kvHeads.has_value()) {
        return std::unexpected(dflashError("Missing required dflash metadata fields", "invalid_metadata"));
    }
    DFlash2Config c;
    c.numLayers                                                               = *nLayers;
    c.hiddenDim                                                               = *hidden;
    c.ffnDim                                                                  = *ffn;
    c.numQHeads                                                               = *qHeads;
    c.numKVHeads                                                              = *kvHeads;
    c.blockSize                                                               = view.getUInt32("dflash.block_size").value_or(8U);
    c.headDim                                                                 = view.getUInt32("dflash.attention.key_length").value_or(c.hiddenDim / std::max(c.numQHeads, 1U));
    c.ropeDim                                                                 = view.getUInt32("dflash.rope.dimension_count").value_or(c.headDim);
    c.ropeFreqBase                                                            = view.getFloat32("dflash.rope.freq_base").value_or(10000000.0F);
    c.rmsEps                                                                  = view.getFloat32("dflash.attention.layer_norm_rms_epsilon").value_or(1e-6F);
    c.convKernelSize                                                          = view.getUInt32("dflash.conv_kernel_size").value_or(2U);
    c.convGroupSize                                                           = view.getUInt32("dflash.conv_group_size").value_or(16U);
    c.selectorRank                                                            = view.getUInt32("dflash.selector_rank").value_or(0U);
    c.selectorTopK                                                            = view.getUInt32("dflash.selector_top_k").value_or(0U);
    c.logitScale                                                              = view.getFloat32("dflash.logit_scale").value_or(1.0F);
    c.embeddingScale                                                          = view.getFloat32("dflash.embedding_scale").value_or(0.0F);
    c.attentionScale                                                          = view.getFloat32("dflash.attention.scale").value_or(0.0F);
    c.finalLogitSoftcapping                                                   = view.getFloat32("dflash.final_logit_softcapping").value_or(0.0F);
    c.slidingWindow                                                           = view.getUInt32("dflash.attention.sliding_window").value_or(0U);
    c.contextLength                                                           = view.getUInt32("dflash.context_length").value_or(131074U);
    c.causalAttn                                                              = view.getBool("dflash.attention.causal").value_or(false);
    c.maskTokenId                                                             = view.getUInt32("tokenizer.ggml.mask_token_id").value_or(0U);
    std::expected<std::vector<std::uint32_t>, herald::types::APIError> layers = parseTargetLayers(view);
    if (!layers.has_value()) {
        return std::unexpected(layers.error());
    }
    c.targetLayers = std::move(*layers);
    return isValidDFlash2Config(c) ? std::expected<DFlash2Config, herald::types::APIError>(std::move(c))
                                   : std::unexpected(dflashError("Invalid DFlash2 configuration dimensions", "invalid_metadata"));
}

/// @brief Allocates a float32 device buffer of `elems` elements (`REQ-021-01`).
/// @param[in,out] backend Active compute backend.
/// @param[in] elems Element count.
/// @return Allocated buffer ID, or `compute::invalidBufferId` on failure.
/// @throws None (noexcept).
/// @satisfies REQ-021-06
[[nodiscard]] inline compute::BufferId allocF32Buf(compute::Backend& backend, std::size_t elems) noexcept
{
    const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
    return id ? *id : compute::invalidBufferId;
}

/// @brief Releases `buf` when it holds a valid allocated buffer handle (`REQ-021-01`).
/// @param[in,out] backend Compute backend owning the buffer.
/// @param[in] buf Expected allocation result.
/// @throws None (noexcept).
/// @satisfies REQ-021-06
inline void releaseExpectedBuffer(
    compute::Backend& backend,
    const std::expected<compute::BufferId, compute::ErrorCode>& buf) noexcept
{
    if (buf.has_value()) {
        releaseComputeBufferId(backend, *buf);
    }
}

/// @brief Dispatches single-vector `matVec` for supported tensor formats (`REQ-021-01`).
/// @param[in,out] backend Compute backend.
/// @param[in] dst Output buffer `[rows]`.
/// @param[in] weight Weight buffer and tensor encoding.
/// @param[in] dims Row and column counts.
/// @param[in] vec Input vector.
/// @return Empty expected on success, or `APIError`.
/// @throws None (noexcept).
/// @satisfies REQ-021-06
[[nodiscard]] inline std::expected<void, herald::types::APIError> dispatchDflashMatVec(
    compute::Backend& backend,
    compute::BufferId dst,
    std::pair<compute::BufferId, gguf::TensorType> weight,
    std::array<std::size_t, 2> dims,
    compute::BufferId vec) noexcept
{
    std::expected<void, compute::ErrorCode> res;
    switch (weight.second) {
    case gguf::TensorType::F32:
        res = backend.matVecF32(dst, weight.first, vec, dims[0], dims[1]);
        break;
    case gguf::TensorType::F16:
        res = backend.matVecF16(dst, weight.first, vec, dims[0], dims[1]);
        break;
    case gguf::TensorType::Q8_0:
        res = backend.matVecQ80(dst, weight.first, vec, dims[0], dims[1]);
        break;
    case gguf::TensorType::Q4_K:
        res = backend.matVecQ4K(dst, weight.first, vec, dims[0], dims[1]);
        break;
    case gguf::TensorType::Q5_K:
        res = backend.matVecQ5K(dst, weight.first, vec, dims[0], dims[1]);
        break;
    case gguf::TensorType::Q6_K:
        res = backend.matVecQ6K(dst, weight.first, vec, dims[0], dims[1]);
        break;
    case gguf::TensorType::IQ4_XS:
        res = backend.matVecIQ4XS(dst, weight.first, vec, dims[0], dims[1]);
        break;
    default:
        return std::unexpected(dflashError("Unsupported DFlash2 matVec type", "unsupported_type"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(dflashComputeError(res.error()));
}

/// @brief Dispatches batched `matMat` for supported tensor formats (`REQ-021-01`).
/// @param[in,out] backend Compute backend.
/// @param[in] dst Output buffer `[batch, rows]`.
/// @param[in] weight `{weightId, type}` pair.
/// @param[in] dims `{rows, cols, batch}`.
/// @param[in] mat Input matrix buffer.
/// @return Empty expected on success, or `APIError`.
/// @throws None (noexcept).
/// @satisfies REQ-021-06
[[nodiscard]] inline std::expected<void, herald::types::APIError> dispatchDflashMatMat(
    compute::Backend& backend,
    compute::BufferId dst,
    std::pair<compute::BufferId, gguf::TensorType> weight,
    std::array<std::size_t, 3> dims,
    compute::BufferId mat) noexcept
{
    std::expected<void, compute::ErrorCode> res;
    switch (weight.second) {
    case gguf::TensorType::F32:
        res = backend.matMatF32({ dst, weight.first, mat, dims[0], dims[1], dims[2] });
        break;
    case gguf::TensorType::F16:
        res = backend.matMatF16({ dst, weight.first, mat, dims[0], dims[1], dims[2] });
        break;
    case gguf::TensorType::Q8_0:
        res = backend.matMatQ80({ dst, weight.first, mat, dims[0], dims[1], dims[2] });
        break;
    case gguf::TensorType::Q4_K:
        res = backend.matMatQ4K({ dst, weight.first, mat, dims[0], dims[1], dims[2] });
        break;
    case gguf::TensorType::Q5_K:
        res = backend.matMatQ5K({ dst, weight.first, mat, dims[0], dims[1], dims[2] });
        break;
    case gguf::TensorType::Q6_K:
        res = backend.matMatQ6K({ dst, weight.first, mat, dims[0], dims[1], dims[2] });
        break;
    case gguf::TensorType::IQ4_XS:
        res = backend.matMatIQ4XS({ dst, weight.first, mat, dims[0], dims[1], dims[2] });
        break;
    default:
        return std::unexpected(dflashError("Unsupported DFlash2 matMat type", "unsupported_type"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(dflashComputeError(res.error()));
}

/// @brief Scores one candidate token against the gated selector predecessor/successor lattice (`REQ-021-01`).
/// @param[in] succTable Host successor table descriptor.
/// @param[in] cid Candidate token ID.
/// @param[in] predVec Gated predecessor vector `[rank]`.
/// @param[in,out] succVec Scratch successor vector `[rank]`.
/// @param[in] baseScore Scaled base logit.
/// @return Combined candidate score, or `std::nullopt` if out of bounds or unsupported.
/// @throws None (noexcept).
/// @satisfies REQ-021-05
[[nodiscard]] inline std::optional<float> scoreCandidatePair(
    const std::tuple<const std::byte*, gguf::TensorType, std::size_t, std::size_t>& succTable,
    std::uint32_t cid,
    std::span<const float> predVec,
    std::span<float> succVec,
    float baseScore) noexcept
{
    const std::byte* const data = std::get<0>(succTable);
    const gguf::TensorType type = std::get<1>(succTable);
    const std::size_t rowBytes  = std::get<2>(succTable);
    const std::size_t rows      = std::get<3>(succTable);
    if ((cid >= rows) || !dequantizeRowDflash(data + static_cast<std::size_t>(cid) * rowBytes, type, predVec.size(), succVec.data())) {
        return std::nullopt;
    }
    float pair = 0.0F;
    for (std::size_t r = 0; r < predVec.size(); ++r) {
        pair += predVec[r] * succVec[r];
    }
    return baseScore + pair;
}

/// @brief Computes softmax probabilities over candidate scores scaled by `effTemp` (`REQ-021-01`).
/// @param[in] scores Candidate scores for one draft slot.
/// @param[in] bestScore Maximum score in `scores`.
/// @param[in] effTemp Effective sampling temperature (`> 0`).
/// @param[out] outProbs Output unnormalised weights `exp((s - best) / effTemp)`.
/// @return Sum of exponentials across `scores`.
/// @throws None (noexcept).
/// @satisfies REQ-021-05
[[nodiscard]] inline double computeDflashSlotWeights(
    std::span<const float> scores,
    float bestScore,
    float effTemp,
    std::span<double> outProbs) noexcept
{
    const double invTemp = 1.0 / static_cast<double>(std::max(effTemp, 1e-5F));
    double sumExp        = 0.0;
    for (std::size_t k = 0; k < scores.size(); ++k) {
        const double w = std::exp(static_cast<double>(scores[k] - bestScore) * invTemp);
        outProbs[k]    = w;
        sumExp += w;
    }
    return sumExp;
}

/// @brief Samples a candidate index deterministically in ascending token-ID order (`REQ-021-01`).
/// @param[in] slotIds Candidate token IDs.
/// @param[in] probs Normalised candidate probabilities summing to `1.0`.
/// @param[in] bestIdx Fallback argmax index on floating-point rounding overshoot.
/// @param[in,out] rng Caller PRNG.
/// @return Chosen candidate index in `[0, slotIds.size())`.
/// @throws std::bad_alloc if index ordering vector fails to allocate.
/// @satisfies REQ-021-05
[[nodiscard]] inline std::size_t sampleDflashCandidateIdx(
    std::span<const std::uint32_t> slotIds,
    std::span<const double> probs,
    std::size_t bestIdx,
    std::mt19937_64& rng)
{
    std::vector<std::size_t> order(slotIds.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
        order[k] = k;
    }
    std::sort(order.begin(), order.end(), [slotIds](std::size_t a, std::size_t b) noexcept {
        return slotIds[a] < slotIds[b];
    });
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const std::size_t k : order) {
        u -= probs[k];
        if (u < 0.0) {
            return k;
        }
    }
    return bestIdx;
}

/// @brief Appends a normalised `DFlash2SlotDist` for one sampled slot (`REQ-021-01`).
/// @param[in] slotIds Candidate token IDs.
/// @param[in] probs Normalised candidate probabilities.
/// @param[out] outDistributions Destination vector of per-slot distributions.
/// @throws std::bad_alloc if vector allocation fails.
/// @satisfies REQ-021-05
inline void recordDflashSlotDist(
    std::span<const std::uint32_t> slotIds,
    std::span<const double> probs,
    std::vector<DFlash2SlotDist>& outDistributions)
{
    DFlash2SlotDist dist;
    dist.reserve(slotIds.size());
    for (std::size_t k = 0; k < slotIds.size(); ++k) {
        dist.emplace_back(slotIds[k], probs[k]);
    }
    outDistributions.push_back(std::move(dist));
}

/// @brief Picks the greedy or stochastically sampled candidate index for one slot (`REQ-021-01`).
/// @param[in] slotIds Candidate token IDs.
/// @param[in] scores Candidate scores matching `slotIds`.
/// @param[in] best Maximum `(score, index)` pair.
/// @param[in] request Bundled draft request controlling sampling and `pMin`.
/// @param[in] effPMin Effective probability floor applied to this slot.
/// @return Selected token ID, or `std::nullopt` when pruned by `effPMin`.
/// @throws std::bad_alloc if probability or distribution vectors fail to allocate.
/// @satisfies REQ-021-05
[[nodiscard]] inline std::optional<std::uint32_t> finalizeDflashSlotChoice(
    std::span<const std::uint32_t> slotIds,
    std::span<const float> scores,
    std::pair<float, std::size_t> best,
    const DFlash2DraftRequest& request,
    double effPMin)
{
    const bool doSample = request.sample && (request.rng != nullptr) && (request.temperature > 0.0F);
    const float effTemp = doSample ? std::max(request.temperature, 1e-5F) : 1.0F;
    std::vector<double> probs(slotIds.size());
    const double sumExp = computeDflashSlotWeights(scores, best.first, effTemp, probs);
    if ((effPMin > 0.0) && (sumExp > 0.0) && ((1.0 / sumExp) < effPMin)) {
        return std::nullopt;
    }
    if (!doSample) {
        return slotIds[best.second];
    }
    for (double& p : probs) {
        p /= sumExp;
    }
    const std::size_t chosen = sampleDflashCandidateIdx(slotIds, probs, best.second, *request.rng);
    if (request.outDistributions != nullptr) {
        recordDflashSlotDist(slotIds, probs, *request.outDistributions);
    }
    return slotIds[chosen];
}

/// @brief Binds a host mmap selector table tensor view (`REQ-021-01`).
/// @param[in] view Parsed GGUF file view.
/// @param[in] name Tensor name.
/// @param[out] data Output raw pointer.
/// @param[out] meta `{type, rowBytes, cols, rows}` output tuple.
/// @return `true` on success.
/// @throws None (noexcept).
/// @satisfies REQ-021-04
[[nodiscard]] inline bool bindDflashHostTable(
    const gguf::FileView& view,
    std::string_view name,
    const std::byte*& data,
    std::tuple<gguf::TensorType, std::size_t, std::size_t, std::size_t>& meta) noexcept
{
    const gguf::TensorInfo* const ref = view.findTensor(name);
    if ((ref == nullptr) || (ref->dimensionCount < 2)) {
        return false;
    }
    const std::size_t cols                                   = static_cast<std::size_t>(ref->dimensions[0]);
    const std::size_t rows                                   = static_cast<std::size_t>(ref->dimensions[1]);
    const std::expected<std::uint64_t, gguf::ErrorCode> rowB = gguf::computeTensorByteSize(ref->type, std::array<std::uint64_t, 1> { cols });
    if (!rowB || (rows == 0)) {
        return false;
    }
    data = view.tensorData(*ref).data();
    meta = { ref->type, static_cast<std::size_t>(*rowB), cols, rows };
    return true;
}

} // namespace herald::runner
