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

namespace {

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `DFlash2Drafter` failures (`REQ-004-01`, `REQ-021-01`).
    /// @param[in] message Human-readable error message.
    /// @param[in] code Machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] herald::types::APIError dflashError(std::string message, std::string code = "dflash2_error")
    {
        return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Converts a `compute::ErrorCode` into a pre-commit `APIError` (`REQ-021-01`).
    /// @param[in] err Compute backend error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] herald::types::APIError computeErr(compute::ErrorCode err)
    {
        return dflashError(std::string(compute::describeError(err)));
    }

    /// @brief Dequantises one row of `F32`, `F16`, `BF16`, `Q8_0`, or K-quant bytes into `out` floats (`GGUF-003`).
    /// @param[in] src Raw encoded row bytes.
    /// @param[in] type GGUF tensor type.
    /// @param[in] count Number of logical elements in the row.
    /// @param[out] out Destination float array of length `count`.
    /// @return `true` if `type` is supported.
    /// @throws None (noexcept).
    /// @brief Dequantizes FP16 or BF16 elements into `out` (`REQ-021-02`).
    /// @param[in] src Source raw bytes.
    /// @param[in] isF16 `true` for IEEE FP16, `false` for BF16.
    /// @param[in] count Element count.
    /// @param[out] out Destination float buffer.
    /// @throws None (noexcept).
    void dequantizeHalfDflash(const std::byte* src, bool isF16, std::size_t count, float* out) noexcept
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
    template <typename Block, std::size_t ElemCount, typename Decoder>
    void dequantizeBlocksDflash(const std::byte* src, std::size_t count, std::size_t blockBytes, float* out, Decoder decode) noexcept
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
    [[nodiscard]] bool dequantizeRowDflash(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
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
    [[nodiscard]] bool isNativeMatType(gguf::TensorType t) noexcept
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
    [[nodiscard]] std::expected<compute::BufferId, herald::types::APIError> uploadDeviceBytes(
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
    [[nodiscard]] std::expected<std::vector<std::uint32_t>, herald::types::APIError> parseTargetLayers(const gguf::FileView& view)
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
    [[nodiscard]] bool isValidDFlash2Config(const DFlash2Config& c) noexcept
    {
        return (c.numLayers > 0) && (c.blockSize >= 2) && (c.hiddenDim > 0)
            && (c.convGroupSize > 0) && ((c.hiddenDim % c.convGroupSize) == 0)
            && (c.selectorRank > 0) && (c.selectorTopK > 0);
    }

    /// @param[in] view Parsed GGUF v3 view.
    /// @return Populated `DFlash2Config` or `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::expected<DFlash2Config, herald::types::APIError> parseDFlash2Config(const gguf::FileView& view)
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
    [[nodiscard]] compute::BufferId allocF32Buf(compute::Backend& backend, std::size_t elems) noexcept
    {
        const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
        return id ? *id : compute::invalidBufferId;
    }

    /// @brief Releases `buf` when it holds a valid allocated buffer handle (`REQ-021-01`).
    /// @param[in,out] backend Compute backend owning the buffer.
    /// @param[in] buf Expected allocation result.
    /// @throws None (noexcept).
    void releaseExpectedBuffer(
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
    /// @param[in] id Weight buffer handle.
    /// @param[in] type Quantization type.
    /// @param[in] dims `{rows, cols, 0}` paired with input vector.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> dispatchDflashMatVec(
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
        return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error()));
    }

    /// @brief Dispatches batched `matMat` for supported tensor formats (`REQ-021-01`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] dst Output buffer `[batch, rows]`.
    /// @param[in] weight `{weightId, type}` pair.
    /// @param[in] dims `{rows, cols, batch}`.
    /// @param[in] mat Input matrix buffer.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> dispatchDflashMatMat(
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
        return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error()));
    }

    /// @brief Scores one candidate token against the gated selector predecessor/successor lattice (`REQ-021-01`).
    /// @param[in] succTable Host successor table descriptor.
    /// @param[in] cid Candidate token ID.
    /// @param[in] predVec Gated predecessor vector `[rank]`.
    /// @param[in,out] succVec Scratch successor vector `[rank]`.
    /// @param[in] baseScore Scaled base logit.
    /// @return Combined candidate score, or `std::nullopt` if out of bounds or unsupported.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<float> scoreCandidatePair(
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
    [[nodiscard]] double computeDflashSlotWeights(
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
    [[nodiscard]] std::size_t sampleDflashCandidateIdx(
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
    void recordDflashSlotDist(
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
    [[nodiscard]] std::optional<std::uint32_t> finalizeDflashSlotChoice(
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
    [[nodiscard]] bool bindDflashHostTable(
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

} // namespace

DFlash2Drafter::~DFlash2Drafter() noexcept
{
    releaseBuffers();
}

void DFlash2Drafter::releaseScratchBuffers() noexcept
{
    compute::Backend& b = *m_backend;
    const std::array<compute::BufferId*, 24> bufs {
        &m_bufX, &m_bufNorm, &m_bufConvDyn, &m_bufConvOut, &m_bufQ, &m_bufK, &m_bufV,
        &m_bufAttnOut, &m_bufProjOut, &m_bufFfnGate, &m_bufFfnUp, &m_bufSelGate,
        &m_bufLogits, &m_bufSlotLogits, &m_bufTopKVals, &m_bufTopKIds,
        &m_bufBatchTopKVals, &m_bufBatchTopKIds, &m_bufKvCompact, &m_bufDraftHidden,
        &m_bufInjG, &m_bufInjK, &m_bufInjV, &m_bufTailConcat
    };
    for (compute::BufferId* const id : bufs) {
        releaseComputeBuffer(b, *id);
    }
    m_injectCap       = 0;
    m_compactCapBytes = 0;
}

void DFlash2Drafter::releaseBuffers() noexcept
{
    if (!m_backend) {
        return;
    }
    compute::Backend& b = *m_backend;
    releaseComputeBuffer(b, m_fc.id);
    releaseComputeBuffer(b, m_encOutputNorm);
    releaseComputeBuffer(b, m_outputNorm);
    releaseComputeBuffer(b, m_selectorHidden.id);
    for (LayerWeights& layer : m_layers) {
        const std::array<compute::BufferId*, 17> layerBufs {
            &layer.attnNorm, &layer.attnConvBase, &layer.attnConvProj.id, &layer.attnQ.id, &layer.attnK.id, &layer.attnV.id,
            &layer.attnOutput.id, &layer.attnQNorm, &layer.attnKNorm, &layer.ffnNorm, &layer.ffnConvBase, &layer.ffnConvProj.id,
            &layer.ffnGate.id, &layer.ffnUp.id, &layer.ffnDown.id, &layer.kCache, &layer.vCache
        };
        for (compute::BufferId* const id : layerBufs) {
            releaseComputeBuffer(b, *id);
        }
    }
    this->m_layers.clear();
    this->releaseScratchBuffers();
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromFile(
    std::string_view path,
    std::shared_ptr<compute::Backend> backend,
    std::size_t maxContextTokens)
{
    std::expected<gguf::MappedFile, gguf::ErrorCode> mapped = gguf::MappedFile::openReadOnly(path);
    if (!mapped) {
        return std::unexpected(dflashError("Failed to mmap DFlash2 model: " + std::string(path), "mmap_failed"));
    }
    const std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(mapped->bytes());
    if (!view) {
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 header", "parse_failed"));
    }
    std::expected<void, herald::types::APIError> ok = this->initializeFromView(*view, std::move(backend), maxContextTokens);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    m_mappedFile = std::make_unique<gguf::MappedFile>(std::move(*mapped));
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<compute::Backend> backend,
    std::size_t maxContextTokens)
{
    const std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(buffer);
    if (!view) {
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 buffer", "parse_failed"));
    }
    return this->initializeFromView(*view, std::move(backend), maxContextTokens);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::uploadF32Tensor(
    const gguf::FileView& view,
    std::string_view name,
    compute::BufferId& out) const
{
    const gguf::TensorInfo* const ref = view.findTensor(name);
    if (ref == nullptr) {
        return std::unexpected(dflashError("Missing DFlash2 tensor: " + std::string(name), "missing_tensor"));
    }
    const std::span<const std::byte> data = view.tensorData(*ref);
    std::size_t elems                     = 1;
    for (std::uint32_t d = 0; d < ref->dimensionCount; ++d) {
        elems *= static_cast<std::size_t>(ref->dimensions[d]);
    }
    std::vector<float> tmp(elems);
    if (!dequantizeRowDflash(data.data(), ref->type, elems, tmp.data())) {
        return std::unexpected(dflashError("Unsupported DFlash2 F32 tensor: " + std::string(name), "unsupported_type"));
    }
    const std::expected<compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, std::as_bytes(std::span(tmp)));
    if (!id) {
        return std::unexpected(id.error());
    }
    out = *id;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::uploadMatrixTensor(
    const gguf::FileView& view,
    std::string_view name,
    DeviceWeight& out) const
{
    const gguf::TensorInfo* const ref = view.findTensor(name);
    if ((ref == nullptr) || (ref->dimensionCount < 2)) {
        return std::unexpected(dflashError("Missing DFlash2 matrix: " + std::string(name), "missing_tensor"));
    }
    const std::span<const std::byte> data = view.tensorData(*ref);
    const std::size_t cols                = static_cast<std::size_t>(ref->dimensions[0]);
    const std::size_t rows                = static_cast<std::size_t>(ref->dimensions[1]);
    if (isNativeMatType(ref->type)) {
        const std::expected<compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, data);
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = ref->type, .rows = rows, .cols = cols };
        return { };
    }
    std::vector<float> tmp(rows * cols);
    if (!dequantizeRowDflash(data.data(), ref->type, rows * cols, tmp.data())) {
        return std::unexpected(dflashError("Unsupported DFlash2 matrix: " + std::string(name), "unsupported_type"));
    }
    const std::expected<compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, std::as_bytes(std::span(tmp)));
    if (!id) {
        return std::unexpected(id.error());
    }
    out = DeviceWeight { .id = *id, .type = gguf::TensorType::F32, .rows = rows, .cols = cols };
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::loadSingleLayerTensors(
    const gguf::FileView& view,
    const std::string& prefix,
    LayerWeights& layer) const
{
    const std::array<std::pair<std::string_view, compute::BufferId*>, 5> f32Specs { {
        { "attn_norm.weight", &layer.attnNorm },
        { "attn_conv_base", &layer.attnConvBase },
        { "attn_q_norm.weight", &layer.attnQNorm },
        { "attn_k_norm.weight", &layer.attnKNorm },
        { "ffn_norm.weight", &layer.ffnNorm },
    } };
    for (const std::pair<std::string_view, compute::BufferId*>& spec : f32Specs) {
        const std::expected<void, herald::types::APIError> ok = uploadF32Tensor(view, prefix + std::string(spec.first), *spec.second);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    const std::expected<void, herald::types::APIError> ok2 = uploadF32Tensor(view, prefix + "ffn_conv_base", layer.ffnConvBase);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::array<std::pair<std::string_view, DeviceWeight*>, 9> matSpecs { {
        { "attn_conv_proj.weight", &layer.attnConvProj },
        { "attn_q.weight", &layer.attnQ },
        { "attn_k.weight", &layer.attnK },
        { "attn_v.weight", &layer.attnV },
        { "attn_output.weight", &layer.attnOutput },
        { "ffn_conv_proj.weight", &layer.ffnConvProj },
        { "ffn_gate.weight", &layer.ffnGate },
        { "ffn_up.weight", &layer.ffnUp },
        { "ffn_down.weight", &layer.ffnDown },
    } };
    for (const std::pair<std::string_view, DeviceWeight*>& spec : matSpecs) {
        const std::expected<void, herald::types::APIError> ok = uploadMatrixTensor(view, prefix + std::string(spec.first), *spec.second);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::loadLayerWeights(
    const gguf::FileView& view,
    std::size_t kvRowBytes)
{
    m_layers.resize(m_config.numLayers);
    for (std::uint32_t i = 0; i < m_config.numLayers; ++i) {
        LayerWeights& layer                                   = m_layers[i];
        const std::expected<void, herald::types::APIError> ok = loadSingleLayerTensors(view, "blk." + std::to_string(i) + ".", layer);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        const std::expected<compute::BufferId, compute::ErrorCode> kc = this->m_backend->allocate(m_kvCap * kvRowBytes);
        const std::expected<compute::BufferId, compute::ErrorCode> vc = m_backend->allocate(m_kvCap * kvRowBytes);
        if (!kc || !vc) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 KV cache", "alloc_failed"));
        }
        layer.kCache = *kc;
        layer.vCache = *vc;
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::allocateScratchBuffers(
    std::size_t qDim,
    std::size_t kvDim) noexcept
{
    compute::Backend& b          = *m_backend;
    const DFlash2Config& c       = m_config;
    const std::size_t block      = c.blockSize;
    const std::size_t convDynDim = 2ULL * c.convKernelSize * (c.hiddenDim / c.convGroupSize);
    const std::size_t draftRows  = block - 1;
    const std::array<std::pair<compute::BufferId*, std::size_t>, 17> specs { {
        { &m_bufX, block * c.hiddenDim },
        { &m_bufNorm, block * c.hiddenDim },
        { &m_bufConvDyn, block * convDynDim },
        { &m_bufConvOut, block * c.hiddenDim },
        { &m_bufQ, block * qDim },
        { &m_bufK, block * kvDim },
        { &m_bufV, block * kvDim },
        { &m_bufAttnOut, block * qDim },
        { &m_bufProjOut, block * c.hiddenDim },
        { &m_bufFfnGate, block * c.ffnDim },
        { &m_bufFfnUp, block * c.ffnDim },
        { &m_bufSelGate, draftRows * c.selectorRank },
        { &m_bufLogits, draftRows * m_selectorPred.rows },
        { &m_bufSlotLogits, m_selectorPred.rows },
        { &m_bufTopKVals, 256 },
        { &m_bufBatchTopKVals, draftRows * 256 },
        { &m_bufDraftHidden, draftRows * c.hiddenDim },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : specs) {
        s.first->value = allocF32Buf(b, s.second).value;
        if (*s.first == compute::invalidBufferId) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 scratch buffers", "alloc_failed"));
        }
    }
    const std::expected<compute::BufferId, compute::ErrorCode> topKIds  = b.allocate(256 * sizeof(std::uint32_t));
    const std::expected<compute::BufferId, compute::ErrorCode> batchIds = b.allocate(draftRows * 256 * sizeof(std::uint32_t));
    if (!topKIds || !batchIds) {
        releaseExpectedBuffer(b, topKIds);
        releaseExpectedBuffer(b, batchIds);
        return std::unexpected(dflashError("Failed to allocate DFlash2 scratch buffers", "alloc_failed"));
    }
    m_bufTopKIds.value      = topKIds->value;
    m_bufBatchTopKIds.value = batchIds->value;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromView(
    const gguf::FileView& view,
    std::shared_ptr<compute::Backend> backend,
    std::size_t maxContextTokens)
{
    if (!backend) {
        return std::unexpected(dflashError("DFlash2 backend must not be null", "null_backend"));
    }
    std::expected<DFlash2Config, herald::types::APIError> cfg = parseDFlash2Config(view);
    if (!cfg) {
        return std::unexpected(cfg.error());
    }
    m_backend = std::move(backend);
    m_config  = std::move(*cfg);
    std::tuple<gguf::TensorType, std::size_t, std::size_t, std::size_t> predMeta { };
    std::tuple<gguf::TensorType, std::size_t, std::size_t, std::size_t> succMeta { };
    const bool weightsOk = uploadMatrixTensor(view, "fc.weight", m_fc).has_value()
        && uploadF32Tensor(view, "enc.output_norm.weight", m_encOutputNorm).has_value()
        && uploadF32Tensor(view, "output_norm.weight", m_outputNorm).has_value()
        && uploadMatrixTensor(view, "selector_hidden.weight", m_selectorHidden).has_value()
        && bindDflashHostTable(view, "selector_predecessor.weight", m_selectorPred.data, predMeta)
        && bindDflashHostTable(view, "selector_successor.weight", m_selectorSucc.data, succMeta);
    if (!weightsOk) {
        return std::unexpected(dflashError("Failed to load DFlash2 header tensors", "missing_tensor"));
    }
    std::tie(m_selectorPred.type, m_selectorPred.rowBytes, m_selectorPred.cols, m_selectorPred.rows) = predMeta;
    std::tie(m_selectorSucc.type, m_selectorSucc.rowBytes, m_selectorSucc.cols, m_selectorSucc.rows) = succMeta;
    const std::size_t kvDim                                                                          = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t qDim                                                                           = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t winLimit                                                                       = (m_config.slidingWindow > 0U)
        ? static_cast<std::size_t>(m_config.slidingWindow)
        : std::max<std::size_t>(maxContextTokens, 1U);
    m_maxKvCap                                                                                       = winLimit + m_config.blockSize;
    m_kvCap                                                                                          = (m_config.slidingWindow > 0U) ? m_maxKvCap : std::min<std::size_t>(m_maxKvCap, 4096U + m_config.blockSize);
    const std::expected<void, herald::types::APIError> ok                                            = loadLayerWeights(view, compute::kvCacheRowBytes(compute::KvCacheType::F16, kvDim));
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return allocateScratchBuffers(qDim, kvDim);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::matMat(
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId mat,
    std::size_t batch) const noexcept
{
    return matMatRaw(dst, w, mat, batch);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::matMatRaw(
    compute::BufferId dst,
    const DeviceWeight& w,
    compute::BufferId mat,
    std::size_t batch) const noexcept
{
    if (batch == 1) {
        return dispatchDflashMatVec(*m_backend, dst, { w.id, w.type }, { w.rows, w.cols }, mat);
    }
    return dispatchDflashMatMat(*m_backend, dst, { w.id, w.type }, { w.rows, w.cols, batch }, mat);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureInjectScratch(std::size_t batch) noexcept
{
    if (batch <= m_injectCap) {
        return { };
    }
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    releaseComputeBuffer(*m_backend, m_bufInjG);
    releaseComputeBuffer(*m_backend, m_bufInjK);
    releaseComputeBuffer(*m_backend, m_bufInjV);
    const std::expected<compute::BufferId, compute::ErrorCode> g = m_backend->allocate(batch * m_config.hiddenDim * sizeof(float));
    const std::expected<compute::BufferId, compute::ErrorCode> k = m_backend->allocate(batch * kvDim * sizeof(float));
    const std::expected<compute::BufferId, compute::ErrorCode> v = m_backend->allocate(batch * kvDim * sizeof(float));
    if (!g || !k || !v) {
        if (g) {
            releaseComputeBufferId(*m_backend, *g);
        }
        if (k) {
            releaseComputeBufferId(*m_backend, *k);
        }
        if (v) {
            releaseComputeBufferId(*m_backend, *v);
        }
        m_injectCap = 0;
        return std::unexpected(dflashError("Failed to allocate DFlash2 inject scratch", "alloc_failed"));
    }
    m_bufInjG   = *g;
    m_bufInjK   = *k;
    m_bufInjV   = *v;
    m_injectCap = batch;
    return { };
}

std::expected<DFlash2Drafter::Snapshot, herald::types::APIError> DFlash2Drafter::captureSnapshot() const
{
    Snapshot snap;
    snap.kvLen                 = m_kvLen;
    snap.kvStartPos            = m_kvStartPos;
    const std::size_t rowBytes = compute::kvCacheRowBytes(
        compute::KvCacheType::F16, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    const std::size_t bytes = m_kvLen * rowBytes;
    snap.kCaches.reserve(m_layers.size());
    snap.vCaches.reserve(m_layers.size());
    for (const LayerWeights& layer : m_layers) {
        std::vector<std::byte> kRaw(bytes);
        std::vector<std::byte> vRaw(bytes);
        if (bytes > 0U) {
            if (!m_backend->download(layer.kCache, kRaw) || !m_backend->download(layer.vCache, vRaw)) {
                return std::unexpected(dflashError("Failed to capture DFlash2 KV snapshot", "download_failed"));
            }
        }
        snap.kCaches.push_back(std::move(kRaw));
        snap.vCaches.push_back(std::move(vRaw));
    }
    return snap;
}

std::expected<void, herald::types::APIError> DFlash2Drafter::restoreSnapshot(const Snapshot& snap) noexcept
{
    if ((snap.kCaches.size() != m_layers.size()) || (snap.vCaches.size() != m_layers.size())) {
        return std::unexpected(dflashError("DFlash2 snapshot layer count mismatch", "snapshot_mismatch"));
    }
    if ((snap.kvLen + m_config.blockSize) > m_kvCap) {
        const std::expected<void, herald::types::APIError> gr = growKvCaches(snap.kvLen + m_config.blockSize);
        if (!gr) {
            return gr;
        }
    }
    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        if (!snap.kCaches[i].empty()) {
            if (!m_backend->upload(m_layers[i].kCache, snap.kCaches[i])
                || !m_backend->upload(m_layers[i].vCache, snap.vCaches[i])) {
                return std::unexpected(dflashError("Failed to restore DFlash2 KV snapshot", "upload_failed"));
            }
        }
    }
    m_kvLen      = snap.kvLen;
    m_kvStartPos = snap.kvStartPos;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::growKvCaches(std::size_t neededCap) noexcept
{
    if (neededCap <= m_kvCap) {
        return { };
    }
    const std::size_t target = std::min(m_maxKvCap, std::max(neededCap, m_kvCap * 2U));
    if (target <= m_kvCap) {
        return std::unexpected(dflashError("DFlash2 KV capacity exceeded", "kv_cap_exceeded"));
    }
    const std::size_t rowBytes = compute::kvCacheRowBytes(
        compute::KvCacheType::F16, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    const std::size_t newBytes  = target * rowBytes;
    const std::size_t copyBytes = m_kvLen * rowBytes;
    for (LayerWeights& layer : m_layers) {
        const std::expected<compute::BufferId, compute::ErrorCode> nk = m_backend->allocate(newBytes);
        const std::expected<compute::BufferId, compute::ErrorCode> nv = m_backend->allocate(newBytes);
        if (!nk || !nv) {
            releaseExpectedBuffer(*m_backend, nk);
            releaseExpectedBuffer(*m_backend, nv);
            return std::unexpected(dflashError("Failed to grow DFlash2 KV cache", "alloc_failed"));
        }
        const bool cpOk = (copyBytes == 0U)
            || (m_backend->copyBuffer(*nk, layer.kCache, copyBytes, 0U, 0U).has_value()
                && m_backend->copyBuffer(*nv, layer.vCache, copyBytes, 0U, 0U).has_value());
        if (!cpOk) {
            releaseComputeBufferId(*m_backend, *nk);
            releaseComputeBufferId(*m_backend, *nv);
            return std::unexpected(dflashError("Failed to copy DFlash2 KV cache during growth", "copy_failed"));
        }
        releaseComputeBuffer(*m_backend, layer.kCache);
        releaseComputeBuffer(*m_backend, layer.vCache);
        layer.kCache = *nk;
        layer.vCache = *nv;
    }
    m_kvCap = target;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureCompactBuffer(std::size_t keepBytes) noexcept
{
    if (keepBytes <= m_compactCapBytes) {
        return { };
    }
    releaseComputeBuffer(*m_backend, m_bufKvCompact);
    const std::expected<compute::BufferId, compute::ErrorCode> buf = m_backend->allocate(keepBytes);
    if (!buf) {
        m_compactCapBytes = 0U;
        return std::unexpected(dflashError("Failed to allocate DFlash2 KV compact scratch", "alloc_failed"));
    }
    m_bufKvCompact    = *buf;
    m_compactCapBytes = keepBytes;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::compactKvCaches(std::size_t incoming) noexcept
{
    constexpr std::size_t kKvCompactSlack = 128U;
    const std::size_t reserve             = incoming + m_config.blockSize;
    const std::size_t maxKeep             = (m_kvCap > reserve) ? (m_kvCap - reserve) : 0U;
    const std::size_t slack               = ((incoming < kKvCompactSlack) && (maxKeep > kKvCompactSlack)) ? kKvCompactSlack : 0U;
    const std::size_t keep                = std::min(m_kvLen, maxKeep - slack);
    const std::size_t drop                = m_kvLen - keep;
    if (keep == 0U) {
        m_kvLen = 0U;
        m_kvStartPos += drop;
        return { };
    }
    const std::size_t rowBytes = compute::kvCacheRowBytes(
        compute::KvCacheType::F16, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    const std::size_t keepB                               = keep * rowBytes;
    const std::size_t dropB                               = drop * rowBytes;
    const std::expected<void, herald::types::APIError> cb = ensureCompactBuffer(keepB);
    if (!cb) {
        return cb;
    }
    for (LayerWeights& layer : m_layers) {
        const bool ok = m_backend->copyBuffer(m_bufKvCompact, layer.kCache, keepB, 0, dropB).has_value()
            && m_backend->copyBuffer(layer.kCache, m_bufKvCompact, keepB, 0, 0).has_value()
            && m_backend->copyBuffer(m_bufKvCompact, layer.vCache, keepB, 0, dropB).has_value()
            && m_backend->copyBuffer(layer.vCache, m_bufKvCompact, keepB, 0, 0).has_value();
        if (!ok) {
            return std::unexpected(dflashError("DFlash2 KV compact failed", "kv_compact_failed"));
        }
    }
    m_kvLen = keep;
    m_kvStartPos += drop;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureKvSpace(std::size_t incoming) noexcept
{
    const std::size_t needed = m_kvLen + incoming + m_config.blockSize;
    if (needed <= m_kvCap) {
        return { };
    }
    if ((m_kvCap < m_maxKvCap) && (incoming + m_config.blockSize <= m_maxKvCap)) {
        const std::expected<void, herald::types::APIError> gr = growKvCaches(std::min(needed, m_maxKvCap));
        if (!gr) {
            return gr;
        }
        if (needed <= m_kvCap) {
            return { };
        }
    }
    return compactKvCaches(incoming);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::sliceTailFeatures(
    compute::BufferId& concatFeaturesDev,
    std::size_t& count,
    std::size_t& startPos) noexcept
{
    const std::size_t maxSlots = m_maxKvCap - m_config.blockSize;
    const std::size_t keepTail = (m_config.slidingWindow > 0U) ? std::min<std::size_t>(m_config.slidingWindow, maxSlots) : maxSlots;
    if ((keepTail == 0U) || (m_fc.cols == 0U)) {
        m_kvLen      = 0;
        m_kvStartPos = startPos + count;
        count        = 0U;
        return { };
    }
    if (m_bufTailConcat == compute::invalidBufferId) {
        const std::expected<compute::BufferId, compute::ErrorCode> tb = m_backend->allocate(keepTail * m_fc.cols * sizeof(float));
        if (!tb) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 tail slice buffer", "alloc_failed"));
        }
        m_bufTailConcat.value = tb->value;
    }
    const std::size_t skipRows = count - keepTail;
    if (!m_backend->copyFloatSlice(m_bufTailConcat, concatFeaturesDev, skipRows * m_fc.cols, keepTail * m_fc.cols).has_value()) {
        return std::unexpected(dflashError("Failed to slice DFlash2 tail features", "compute_failed"));
    }
    m_kvLen           = 0U;
    m_kvStartPos      = startPos + skipRows;
    concatFeaturesDev = m_bufTailConcat;
    count             = keepTail;
    startPos += skipRows;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::encodeTargetFeatures(
    compute::BufferId concatFeaturesDev,
    std::size_t count) noexcept
{
    const std::expected<void, herald::types::APIError> kvOk = this->ensureKvSpace(count);
    if (!kvOk) {
        return std::unexpected(kvOk.error());
    }
    const std::expected<void, herald::types::APIError> scOk = this->ensureInjectScratch(count);
    if (!scOk) {
        return std::unexpected(scOk.error());
    }
    const std::expected<void, herald::types::APIError> fcOk = this->matMat(m_bufInjG, m_fc, concatFeaturesDev, count);
    if (!fcOk) {
        return std::unexpected(fcOk.error());
    }
    const std::expected<void, compute::ErrorCode> normOk = m_backend->rmsNormBatch({ m_bufInjG, m_bufInjG, m_encOutputNorm, m_config.hiddenDim, count, m_config.rmsEps });
    if (!normOk) {
        return std::unexpected(computeErr(normOk.error()));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::injectLayerKv(
    LayerWeights& layer,
    std::size_t count,
    std::size_t startPos) noexcept
{
    const DFlash2Config& c                                 = m_config;
    const std::size_t kvDim                                = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const std::expected<void, herald::types::APIError> kOk = matMat(m_bufInjK, layer.attnK, m_bufInjG, count);
    if (!kOk) {
        return std::unexpected(kOk.error());
    }
    const std::expected<void, herald::types::APIError> vOk = matMat(m_bufInjV, layer.attnV, m_bufInjG, count);
    if (!vOk) {
        return std::unexpected(vOk.error());
    }
    const bool kvOk = m_backend->headRmsNormRope({ m_bufInjK, m_bufInjK, layer.attnKNorm, c.numKVHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, count, c.rmsEps }).has_value()
        && m_backend->kvCacheAppendBatch({ layer.kCache, layer.vCache, m_bufInjK, m_bufInjV, m_kvLen, kvDim, count, compute::KvCacheType::F16 }).has_value();
    if (!kvOk) {
        return std::unexpected(dflashError("Failed to inject DFlash2 layer KV", "compute_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::injectTargetFeatures(
    compute::BufferId concatFeaturesDev,
    std::size_t count,
    std::size_t startPos) noexcept
{
    if (count == 0) {
        return { };
    }
    if (count >= m_maxKvCap) {
        if (m_kvCap < m_maxKvCap) {
            const std::expected<void, herald::types::APIError> gr = growKvCaches(m_maxKvCap);
            if (!gr) {
                return gr;
            }
        }
        const std::expected<void, herald::types::APIError> sl = sliceTailFeatures(concatFeaturesDev, count, startPos);
        if (!sl || (count == 0U)) {
            return sl;
        }
    }
    const std::expected<void, herald::types::APIError> encOk = encodeTargetFeatures(concatFeaturesDev, count);
    if (!encOk) {
        return std::unexpected(encOk.error());
    }
    for (LayerWeights& layer : m_layers) {
        const std::expected<void, herald::types::APIError> layOk = injectLayerKv(layer, count, startPos);
        if (!layOk) {
            return std::unexpected(layOk.error());
        }
    }
    m_kvLen += count;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttnQkv(
    const LayerWeights& layer,
    std::size_t activeBlock)
{
    const DFlash2Config& c = m_config;
    const bool ok          = this->m_backend->rmsNormBatch({ m_bufNorm, m_bufX, layer.attnNorm, c.hiddenDim, activeBlock, c.rmsEps }).has_value()
        && matMat(m_bufConvDyn, layer.attnConvProj, m_bufNorm, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufNorm, m_bufConvDyn, layer.attnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 0 }).has_value()
        && matMat(m_bufQ, layer.attnQ, m_bufConvOut, activeBlock).has_value()
        && matMat(m_bufK, layer.attnK, m_bufConvOut, activeBlock).has_value()
        && matMat(m_bufV, layer.attnV, m_bufConvOut, activeBlock).has_value();
    if (!ok) {
        return std::unexpected(dflashError("DFlash2 attention QKV projection failed", "proj_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttnCore(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale,
    std::size_t activeBlock)
{
    const DFlash2Config& c  = m_config;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const bool ok           = this->m_backend->headRmsNormRope({ m_bufQ, m_bufQ, layer.attnQNorm, c.numQHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, activeBlock, c.rmsEps }).has_value()
        && m_backend->headRmsNormRope({ m_bufK, m_bufK, layer.attnKNorm, c.numKVHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, activeBlock, c.rmsEps }).has_value()
        && m_backend->kvCacheAppendBatch({ layer.kCache, layer.vCache, m_bufK, m_bufV, m_kvLen, kvDim, activeBlock, compute::KvCacheType::F16 }).has_value()
        && m_backend->gqaAttentionBatch({ m_bufAttnOut, m_bufQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, m_kvLen, activeBlock, attnScale, compute::KvCacheType::F16, c.causalAttn }).has_value()
        && matMat(m_bufProjOut, layer.attnOutput, m_bufAttnOut, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufProjOut, m_bufConvDyn, layer.attnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 1 }).has_value()
        && m_backend->add(m_bufX, m_bufX, m_bufConvOut, activeBlock * c.hiddenDim).has_value();
    if (!ok) {
        return std::unexpected(dflashError("DFlash2 attention block failed", "attn_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttention(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale,
    std::size_t activeBlock)
{
    const std::expected<void, herald::types::APIError> ok = this->runDraftAttnQkv(layer, activeBlock);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return runDraftAttnCore(layer, absPos, attnScale, activeBlock);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::downloadDraftReadout(
    std::size_t nDraft,
    std::size_t topK,
    DraftBatchReadout& out)
{
    (void)m_backend->flush();
    out.topK = topK;
    out.gates.resize(nDraft * m_config.selectorRank);
    out.topVals.resize(nDraft * topK);
    out.topIds.resize(nDraft * topK);
    const bool dlOk = m_backend->download(m_bufSelGate, std::as_writable_bytes(std::span(out.gates))).has_value()
        && m_backend->download(m_bufBatchTopKVals, std::as_writable_bytes(std::span(out.topVals))).has_value()
        && m_backend->download(m_bufBatchTopKIds, std::as_writable_bytes(std::span(out.topIds))).has_value();
    if (!dlOk) {
        return std::unexpected(dflashError("Failed to read DFlash2 draft candidates", "download_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::computeAndReadDraftCandidates(
    const DFlash2DraftRequest& request,
    std::size_t nDraft,
    std::size_t activeBlock,
    DraftBatchReadout& out)
{
    const DFlash2Config& c = m_config;
    const std::size_t topK = std::min<std::size_t>(c.selectorTopK, std::min<std::size_t>(request.vocabSize, 256U));

    const DeviceWeight lmHead { .id = request.lmHeadId, .type = request.lmHeadType, .rows = request.vocabSize, .cols = c.hiddenDim };

    bool ok = this->m_backend->rmsNormBatch({ m_bufX, m_bufX, m_outputNorm, c.hiddenDim, activeBlock, c.rmsEps }).has_value()
        && m_backend->copyFloatSlice(m_bufDraftHidden, m_bufX, c.hiddenDim, nDraft * c.hiddenDim).has_value()
        && matMatRaw(m_bufLogits, lmHead, m_bufDraftHidden, nDraft).has_value()
        && matMat(m_bufSelGate, m_selectorHidden, m_bufDraftHidden, nDraft).has_value();
    if (ok) {
        const std::expected<void, compute::ErrorCode> batchTopK = m_backend->topKSelectBatch({ m_bufBatchTopKVals, m_bufBatchTopKIds, m_bufLogits, request.vocabSize, topK, nDraft });
        if (!batchTopK.has_value()) {
            ok = (batchTopK.error() == compute::ErrorCode::NotSupported);
            for (std::size_t slot = 0; ok && (slot < nDraft); ++slot) {
                ok = m_backend->copyFloatSlice(m_bufSlotLogits, m_bufLogits, slot * request.vocabSize, request.vocabSize).has_value()
                    && m_backend->topKSelect(m_bufTopKVals, m_bufTopKIds, m_bufSlotLogits, request.vocabSize, topK).has_value()
                    && m_backend->copyBuffer(m_bufBatchTopKVals, m_bufTopKVals, topK * sizeof(float), slot * topK * sizeof(float), 0).has_value()
                    && m_backend->copyBuffer(m_bufBatchTopKIds, m_bufTopKIds, topK * sizeof(std::uint32_t), slot * topK * sizeof(std::uint32_t), 0).has_value();
            }
        }
    }
    if (!ok) {
        return std::unexpected(dflashError("Failed to compute DFlash2 draft logits", "draft_logits_failed"));
    }
    return downloadDraftReadout(nDraft, topK, out);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftFfn(
    const LayerWeights& layer,
    std::size_t activeBlock)
{
    const DFlash2Config& c = m_config;
    const bool ffnOk       = this->m_backend->rmsNormBatch({ m_bufNorm, m_bufX, layer.ffnNorm, c.hiddenDim, activeBlock, c.rmsEps }).has_value()
        && matMat(m_bufConvDyn, layer.ffnConvProj, m_bufNorm, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufNorm, m_bufConvDyn, layer.ffnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 0 }).has_value()
        && matMat(m_bufFfnGate, layer.ffnGate, m_bufConvOut, activeBlock).has_value()
        && matMat(m_bufFfnUp, layer.ffnUp, m_bufConvOut, activeBlock).has_value()
        && m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, activeBlock * c.ffnDim).has_value()
        && matMat(m_bufProjOut, layer.ffnDown, m_bufFfnGate, activeBlock).has_value()
        && m_backend->dflash2DynamicConv({ m_bufConvOut, m_bufProjOut, m_bufConvDyn, layer.ffnConvBase, c.hiddenDim, activeBlock, c.convKernelSize, c.convGroupSize, 1 }).has_value()
        && m_backend->add(m_bufX, m_bufX, m_bufConvOut, activeBlock * c.hiddenDim).has_value();
    if (!ffnOk) {
        return std::unexpected(dflashError("DFlash2 FFN block failed", "ffn_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftLayer(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale,
    std::size_t activeBlock)
{
    const std::expected<void, herald::types::APIError> ok = this->runDraftAttention(layer, absPos, attnScale, activeBlock);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return runDraftFfn(layer, activeBlock);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::prepareDraftEmbeddings(
    const DFlash2DraftRequest& request,
    std::size_t activeBlock)
{
    const DFlash2Config& c            = m_config;
    const DFlash2TokEmbdView& tokEmbd = *request.tokEmbd;
    if ((request.anchorToken >= tokEmbd.vocabSize) || (c.maskTokenId >= tokEmbd.vocabSize)) {
        return std::unexpected(dflashError("DFlash2 token ID out of range", "invalid_token"));
    }
    m_hDraftEmb.resize(activeBlock * c.hiddenDim);
    std::vector<float>& embHost = m_hDraftEmb;
    std::vector<float> maskEmb(c.hiddenDim);
    if (!dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(request.anchorToken) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, embHost.data())
        || !dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(c.maskTokenId) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, maskEmb.data())) {
        return std::unexpected(dflashError("Unsupported target token embedding format", "unsupported_type"));
    }
    for (std::size_t t = 1; t < activeBlock; ++t) {
        std::memcpy(embHost.data() + t * c.hiddenDim, maskEmb.data(), c.hiddenDim * sizeof(float));
    }
    if (std::abs(c.embeddingScale) > 0.0F) {
        for (float& val : embHost) {
            val *= c.embeddingScale;
        }
    }
    if (!this->m_backend->uploadAsync(m_bufX, std::as_bytes(std::span(embHost)))) {
        return std::unexpected(dflashError("Failed to upload DFlash2 block embeddings", "upload_failed"));
    }
    return { };
}

std::expected<std::optional<std::uint32_t>, herald::types::APIError> DFlash2Drafter::selectDraftTokenHost(
    std::size_t slot,
    std::uint32_t prevTok,
    const DraftBatchReadout& readout,
    const DFlash2DraftRequest& request)
{
    const DFlash2Config& c = m_config;
    const std::size_t topK = readout.topK;
    const std::size_t rank = c.selectorRank;
    const float* gateRow   = readout.gates.data() + slot * rank;
    const std::span<const float> slotVals(readout.topVals.data() + slot * topK, topK);
    const std::span<const std::uint32_t> slotIds(readout.topIds.data() + slot * topK, topK);
    std::vector<float> predVec(rank);
    if ((prevTok >= m_selectorPred.rows)
        || !dequantizeRowDflash(m_selectorPred.data + static_cast<std::size_t>(prevTok) * m_selectorPred.rowBytes, m_selectorPred.type, rank, predVec.data())) {
        return std::unexpected(dflashError("Failed to decode DFlash2 predecessor row", "unsupported_type"));
    }
    for (std::size_t r = 0; r < rank; ++r) {
        predVec[r] *= gateRow[r];
    }
    const std::tuple<const std::byte*, gguf::TensorType, std::size_t, std::size_t> succMeta { m_selectorSucc.data, m_selectorSucc.type, m_selectorSucc.rowBytes, m_selectorSucc.rows };
    std::vector<float> succVec(rank);
    std::vector<float> scores(topK);
    std::size_t bestIdx = 0;
    float bestScore     = -std::numeric_limits<float>::infinity();
    for (std::size_t k = 0; k < topK; ++k) {
        float baseUnary = slotVals[k] * c.logitScale;
        if (c.finalLogitSoftcapping > 0.0F) {
            baseUnary = c.finalLogitSoftcapping * std::tanh(baseUnary / c.finalLogitSoftcapping);
        }
        const std::optional<float> sc = scoreCandidatePair(succMeta, slotIds[k], predVec, succVec, baseUnary);
        if (!sc) {
            return std::unexpected(dflashError("Failed to score DFlash2 candidate", "unsupported_type"));
        }
        scores[k] = *sc;
        if (*sc > bestScore) {
            bestScore = *sc;
            bestIdx   = k;
        }
    }
    const double effPMin = (slot == 0U) ? request.pMin : std::max(request.pMin, request.tailPMin);
    return finalizeDflashSlotChoice(slotIds, scores, { bestScore, bestIdx }, request, effPMin);
}

std::expected<std::vector<std::uint32_t>, herald::types::APIError> DFlash2Drafter::collectSelectedDrafts(
    std::size_t nDraft,
    const DraftBatchReadout& readout,
    const DFlash2DraftRequest& request)
{
    std::vector<std::uint32_t> drafts;
    std::uint32_t prevTok = request.anchorToken;
    for (std::size_t slot = 0; slot < nDraft; ++slot) {
        const std::expected<std::optional<std::uint32_t>, herald::types::APIError> sel = selectDraftTokenHost(slot, prevTok, readout, request);
        if (!sel) {
            return std::unexpected(sel.error());
        }
        if (!*sel) {
            break;
        }
        prevTok = **sel;
        drafts.push_back(prevTok);
    }
    return drafts;
}

std::expected<std::vector<std::uint32_t>, herald::types::APIError> DFlash2Drafter::draftBlock(
    const DFlash2DraftRequest& request)
{
    if (request.outDistributions != nullptr) {
        request.outDistributions->clear();
    }
    const DFlash2Config& c   = m_config;
    const std::size_t nDraft = std::min<std::size_t>(request.maxDrafts, c.blockSize - 1);
    if (nDraft == 0) {
        return std::vector<std::uint32_t> { };
    }
    if ((m_kvLen + nDraft + 1U) > m_kvCap) {
        if ((m_kvCap >= m_maxKvCap) || !growKvCaches(m_kvLen + nDraft + 1U).has_value()) {
            return std::vector<std::uint32_t> { };
        }
    }
    const std::size_t activeBlock                          = nDraft + 1U;
    const std::expected<void, herald::types::APIError> ok3 = prepareDraftEmbeddings(request, activeBlock);
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    const float attnScale = (c.attentionScale > 0.0F) ? c.attentionScale : (1.0F / std::sqrt(static_cast<float>(c.headDim)));
    for (std::size_t li = 0; li < m_layers.size(); ++li) {
        const std::expected<void, herald::types::APIError> ok = this->runDraftLayer(m_layers[li], request.absPos, attnScale, activeBlock);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    DraftBatchReadout readout;
    const std::expected<void, herald::types::APIError> ok2 = computeAndReadDraftCandidates(request, nDraft, activeBlock, readout);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    return collectSelectedDrafts(nDraft, readout, request);
}

} // namespace herald::runner
