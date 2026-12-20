// REQ-005, REQ-006, REQ-007, REQ-008, REQ-009, REQ-014, REQ-016, REQ-018, REQ-019.
#include "herald/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"
#include "herald/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>

namespace Herald {

namespace {

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `Qwen4ExpModelRunner` failures (`REQ-004`).
    /// @param[in] message Human-readable error message.
    /// @param[in] code Optional machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] APIError runnerError(std::string message, std::string code = "qwen4exp_error")
    {
        return makeApiError(Http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Computes `1 / (1 + exp(-x))`.
    /// @param[in] x Scalar logit.
    /// @return Sigmoid probability in `[0, 1]`.
    /// @throws None (noexcept).
    [[nodiscard]] inline float sigmoid(float x) noexcept
    {
        return 1.0F / (1.0F + std::exp(-x));
    }

    /// @brief Computes `x * sigmoid(x)`.
    /// @param[in] x Scalar activation.
    /// @return SiLU output.
    /// @throws None (noexcept).
    [[nodiscard]] inline float silu(float x) noexcept
    {
        return x / (1.0F + std::exp(-x));
    }

    /// @brief Unpacks 6-bit scale and minimum for `Q4_K`/`Q5_K` sub-block `j` (`GGUF v3`).
    /// @param[in] j Sub-block index in `[0, 7]`.
    /// @param[in] scales Packed 12-byte scale table.
    /// @param[out] sc Out scale value.
    /// @param[out] m Out min value.
    /// @throws None (noexcept).
    inline void unpackScaleMinK4(int j, const std::uint8_t scales[12], std::uint8_t& sc, std::uint8_t& m) noexcept
    {
        if (j < 4) {
            sc = static_cast<std::uint8_t>(scales[j] & 63U);
            m = static_cast<std::uint8_t>(scales[j + 4] & 63U);
        } else {
            sc = static_cast<std::uint8_t>((scales[j + 4] & 0x0FU) | ((scales[j - 4] >> 6) << 4));
            m = static_cast<std::uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
        }
    }

    /// @brief Converts raw bytes of a quantized tensor row into `out` floats (`REQ-019`, `GGUF-003`).
    /// @param[in] src Pointer to the encoded row bytes.
    /// @param[in] type Quantization/element format.
    /// @param[in] count Number of logical elements in the row.
    /// @param[out] out Output float span of length `count`.
    /// @return `true` if `type` is supported, `false` otherwise.
    /// @throws None (noexcept).
    [[nodiscard]] bool dequantizeRow(const std::byte* src, Gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        switch (type) {
        case Gguf::TensorType::F32:
            std::memcpy(out, src, count * sizeof(float));
            return true;
        case Gguf::TensorType::F16:
            for (std::size_t i = 0; i < count; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, src + i * 2, sizeof(bits));
                out[i] = Gguf::fp16ToFloat32(bits);
            }
            return true;
        case Gguf::TensorType::BF16:
            for (std::size_t i = 0; i < count; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, src + i * 2, sizeof(bits));
                out[i] = Gguf::bf16ToFloat32(bits);
            }
            return true;
        case Gguf::TensorType::Q8_0: {
            const std::size_t blocks = count / Gguf::q80BlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ80 blk { };
                std::memcpy(&blk, src + b * Gguf::q80BlockBytes, sizeof(blk));
                Gguf::dequantizeQ80(blk, std::span<float, Gguf::q80BlockElements>(out + b * 32, 32));
            }
            return true;
        }
        case Gguf::TensorType::IQ4_NL: {
            const std::size_t blocks = count / Gguf::iq4NlBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockIQ4NL blk { };
                std::memcpy(&blk, src + b * Gguf::iq4NlBlockBytes, sizeof(blk));
                Gguf::dequantizeIQ4NL(blk, std::span<float, Gguf::iq4NlBlockElements>(out + b * 32, 32));
            }
            return true;
        }
        case Gguf::TensorType::IQ4_XS: {
            const std::size_t blocks = count / Gguf::iq4XsBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockIQ4XS blk { };
                std::memcpy(&blk, src + b * Gguf::iq4XsBlockBytes, sizeof(blk));
                Gguf::dequantizeIQ4XS(blk, std::span<float, Gguf::iq4XsBlockElements>(out + b * 256, 256));
            }
            return true;
        }
        case Gguf::TensorType::Q4_K: {
            const std::size_t blocks = count / Gguf::superBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ4K blk { };
                std::memcpy(&blk, src + b * Gguf::q4KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ4K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        }
        case Gguf::TensorType::Q5_K: {
            const std::size_t blocks = count / Gguf::superBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ5K blk { };
                std::memcpy(&blk, src + b * Gguf::q5KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ5K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        }
        case Gguf::TensorType::Q6_K: {
            const std::size_t blocks = count / Gguf::superBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ6K blk { };
                std::memcpy(&blk, src + b * Gguf::q6KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ6K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        }
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q8_K:
            return false;
        }
        return false;
    }

    /// @brief Computes a direct fused dot product between an encoded GGUF row and an FP32 vector (`REQ-019`).
    /// @details Avoids allocating or writing temporary dequantized weight buffers on the MoE hot path.
    /// @param[in] src Pointer to encoded row bytes.
    /// @param[in] type Quantization/element format.
    /// @param[in] vec Input FP32 activation vector.
    /// @param[in] count Inner dimension length.
    /// @return Dot product scalar.
    /// @throws None (noexcept).
    [[nodiscard]] float dotEncodedRow(const std::byte* src, Gguf::TensorType type, const float* vec, std::size_t count) noexcept
    {
        float acc = 0.0F;
        switch (type) {
        case Gguf::TensorType::F32: {
            for (std::size_t i = 0; i < count; ++i) {
                float w = 0.0F;
                std::memcpy(&w, src + i * 4, 4);
                acc += w * vec[i];
            }
            return acc;
        }
        case Gguf::TensorType::F16: {
            for (std::size_t i = 0; i < count; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, src + i * 2, 2);
                acc += Gguf::fp16ToFloat32(bits) * vec[i];
            }
            return acc;
        }
        case Gguf::TensorType::BF16: {
            for (std::size_t i = 0; i < count; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, src + i * 2, 2);
                acc += Gguf::bf16ToFloat32(bits) * vec[i];
            }
            return acc;
        }
        case Gguf::TensorType::Q8_0: {
            const std::size_t blocks = count / 32;
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto* blk = src + b * Gguf::q80BlockBytes;
                std::uint16_t dBits = 0;
                std::memcpy(&dBits, blk, 2);
                const float d = Gguf::fp16ToFloat32(dBits);
                const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
                const float* v = vec + b * 32;
                float bsum = 0.0F;
                for (std::size_t i = 0; i < 32; ++i)
                    bsum += static_cast<float>(qs[i]) * v[i];
                acc += d * bsum;
            }
            return acc;
        }
        case Gguf::TensorType::IQ4_XS: {
            const std::size_t blocks = count / 256;
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto* blk = src + b * Gguf::iq4XsBlockBytes;
                std::uint16_t dBits = 0;
                std::uint16_t sh = 0;
                std::memcpy(&dBits, blk, 2);
                std::memcpy(&sh, blk + 2, 2);
                const float d = Gguf::fp16ToFloat32(dBits);
                const auto* sl = reinterpret_cast<const std::uint8_t*>(blk + 4);
                const auto* qs = reinterpret_cast<const std::uint8_t*>(blk + 8);
                for (std::size_t ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0x0FU) | (((sh >> (2 * ib)) & 3U) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    const auto* qsub = qs + ib * 16;
                    const float* v = vec + b * 256 + ib * 32;
                    float bsum = 0.0F;
                    for (std::size_t j = 0; j < 16; ++j) {
                        const std::uint8_t q = qsub[j];
                        bsum += static_cast<float>(Gguf::iq4NlValues[q & 0x0FU]) * v[j];
                        bsum += static_cast<float>(Gguf::iq4NlValues[q >> 4]) * v[j + 16];
                    }
                    acc += dl * bsum;
                }
            }
            return acc;
        }
        case Gguf::TensorType::Q4_K: {
            const std::size_t blocks = count / 256;
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto* blk = src + b * Gguf::q4KBlockBytes;
                std::uint16_t dBits = 0, dmBits = 0;
                std::memcpy(&dBits, blk, 2);
                std::memcpy(&dmBits, blk + 2, 2);
                const float d = Gguf::fp16ToFloat32(dBits);
                const float dmin = Gguf::fp16ToFloat32(dmBits);
                const auto* scales = reinterpret_cast<const std::uint8_t*>(blk + 4);
                const auto* q = reinterpret_cast<const std::uint8_t*>(blk + 16);
                for (int j = 0; j < 4; ++j) {
                    std::uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    unpackScaleMinK4(j * 2, scales, sc0, m0);
                    unpackScaleMinK4(j * 2 + 1, scales, sc1, m1);
                    const float d0 = d * static_cast<float>(sc0);
                    const float mn0 = dmin * static_cast<float>(m0);
                    const float d1 = d * static_cast<float>(sc1);
                    const float mn1 = dmin * static_cast<float>(m1);
                    const auto* qsub = q + j * 32;
                    const float* v = vec + b * 256 + j * 64;
                    float s0 = 0.0F, vs0 = 0.0F, s1 = 0.0F, vs1 = 0.0F;
                    for (std::size_t l = 0; l < 32; ++l) {
                        const std::uint8_t qv = qsub[l];
                        s0 += static_cast<float>(qv & 0x0FU) * v[l];
                        vs0 += v[l];
                        s1 += static_cast<float>(qv >> 4) * v[l + 32];
                        vs1 += v[l + 32];
                    }
                    acc += d0 * s0 - mn0 * vs0 + d1 * s1 - mn1 * vs1;
                }
            }
            return acc;
        }
        case Gguf::TensorType::Q5_K: {
            const std::size_t blocks = count / 256;
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto* blk = src + b * Gguf::q5KBlockBytes;
                std::uint16_t dBits = 0, dmBits = 0;
                std::memcpy(&dBits, blk, 2);
                std::memcpy(&dmBits, blk + 2, 2);
                const float d = Gguf::fp16ToFloat32(dBits);
                const float dmin = Gguf::fp16ToFloat32(dmBits);
                const auto* scales = reinterpret_cast<const std::uint8_t*>(blk + 4);
                const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 16);
                const auto* ql = reinterpret_cast<const std::uint8_t*>(blk + 48);
                for (int j = 0; j < 4; ++j) {
                    std::uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    unpackScaleMinK4(j * 2, scales, sc0, m0);
                    unpackScaleMinK4(j * 2 + 1, scales, sc1, m1);
                    const float d0 = d * static_cast<float>(sc0);
                    const float mn0 = dmin * static_cast<float>(m0);
                    const float d1 = d * static_cast<float>(sc1);
                    const float mn1 = dmin * static_cast<float>(m1);
                    const auto* qsub = ql + j * 32;
                    const float* v = vec + b * 256 + j * 64;
                    const std::uint8_t u1 = static_cast<std::uint8_t>(1U << (j * 2));
                    const std::uint8_t u2 = static_cast<std::uint8_t>(1U << (j * 2 + 1));
                    float s0 = 0.0F, vs0 = 0.0F, s1 = 0.0F, vs1 = 0.0F;
                    for (std::size_t l = 0; l < 32; ++l) {
                        const std::uint8_t qv = qsub[l];
                        const std::uint8_t q0 = static_cast<std::uint8_t>((qv & 0x0FU) | ((qh[l] & u1) ? 16U : 0U));
                        const std::uint8_t q1 = static_cast<std::uint8_t>((qv >> 4) | ((qh[l] & u2) ? 16U : 0U));
                        s0 += static_cast<float>(q0) * v[l];
                        vs0 += v[l];
                        s1 += static_cast<float>(q1) * v[l + 32];
                        vs1 += v[l + 32];
                    }
                    acc += d0 * s0 - mn0 * vs0 + d1 * s1 - mn1 * vs1;
                }
            }
            return acc;
        }
        case Gguf::TensorType::Q6_K: {
            const std::size_t blocks = count / 256;
            for (std::size_t b = 0; b < blocks; ++b) {
                const auto* blk = src + b * Gguf::q6KBlockBytes;
                const auto* ql = reinterpret_cast<const std::uint8_t*>(blk);
                const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 128);
                const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
                std::uint16_t dBits = 0;
                std::memcpy(&dBits, blk + 208, 2);
                const float d = Gguf::fp16ToFloat32(dBits);
                for (std::size_t n = 0; n < 2; ++n) {
                    const float* v = vec + b * 256 + n * 128;
                    for (std::size_t l = 0; l < 32; ++l) {
                        const std::size_t is = l / 16;
                        const int q1 = static_cast<int>((ql[n * 64 + l] & 0x0FU) | (((qh[n * 32 + l] >> 0) & 3U) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[n * 64 + 32 + l] & 0x0FU) | (((qh[n * 32 + l] >> 2) & 3U) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3U) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[n * 64 + 32 + l] >> 4) | (((qh[n * 32 + l] >> 6) & 3U) << 4)) - 32;
                        acc += d * static_cast<float>(sc[n * 8 + is + 0]) * static_cast<float>(q1) * v[l];
                        acc += d * static_cast<float>(sc[n * 8 + is + 2]) * static_cast<float>(q2) * v[l + 32];
                        acc += d * static_cast<float>(sc[n * 8 + is + 4]) * static_cast<float>(q3) * v[l + 64];
                        acc += d * static_cast<float>(sc[n * 8 + is + 6]) * static_cast<float>(q4) * v[l + 96];
                    }
                }
            }
            return acc;
        }
        case Gguf::TensorType::IQ4_NL:
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q8_K:
            return 0.0F;
        }
        return 0.0F;
    }

    /// @brief Computes grouped RMSNorm over `groups` independent vectors of length `groupSize` (`REQ-019`).
    /// @param[in] x Input buffer `[groups * groupSize]`.
    /// @param[in] w Per-element folded RMSNorm gamma `[groups * groupSize]`.
    /// @param[in] groups Number of Hyper-Connection streams (`hcCount`).
    /// @param[in] groupSize Elements per stream (`hiddenDim`).
    /// @param[in] eps Stability epsilon.
    /// @param[out] out Output buffer `[groups * groupSize]`.
    /// @throws None (noexcept).
    void groupedRmsNorm(
        const float* x,
        std::span<const float> w,
        std::size_t groups,
        std::size_t groupSize,
        float eps,
        float* out) noexcept
    {
        const bool broadcast = (w.size() == groupSize);
        for (std::size_t g = 0; g < groups; ++g) {
            const std::size_t base = g * groupSize;
            float sumSq = 0.0F;
            for (std::size_t i = 0; i < groupSize; ++i)
                sumSq += x[base + i] * x[base + i];
            const float inv = 1.0F / std::sqrt(sumSq / static_cast<float>(groupSize) + eps);
            for (std::size_t i = 0; i < groupSize; ++i)
                out[base + i] = x[base + i] * inv * w[broadcast ? i : (base + i)];
        }
    }

    /// @brief Parses `qwen4exp.*` metadata hyperparameters from shard 0 (`REQ-019`).
    /// @param[in] view Primary `Gguf::FileView`.
    /// @return Populated `Qwen4ExpConfig`, or `500` `APIError`.
    /// @throws std::bad_alloc if vector copies fail.
    [[nodiscard]] std::expected<Qwen4ExpConfig, APIError> parseConfig(const Gguf::FileView& view)
    {
        const auto arch = view.getString("general.architecture");
        if (!arch || *arch != "qwen4exp")
            return std::unexpected(runnerError("Expected general.architecture == 'qwen4exp'", "invalid_architecture"));

        Qwen4ExpConfig cfg;
        const auto blockCount = view.getUInt32("qwen4exp.block_count");
        cfg.numMtpLayers = view.getUInt32("qwen4exp.nextn_predict_layers").value_or(0U);
        const auto embd = view.getUInt32("qwen4exp.embedding_length");
        const auto hcCount = view.getUInt32("qwen4exp.hyper_connection.count");
        const auto hcLow = view.getUInt32("qwen4exp.hyper_connection.low_rank");
        const auto qHeads = view.getUInt32("qwen4exp.attention.head_count");
        const auto kvHeads = view.getUInt32("qwen4exp.attention.head_count_kv");
        const auto headDim = view.getUInt32("qwen4exp.attention.key_length");
        const auto experts = view.getUInt32("qwen4exp.expert_count");
        const auto expertsUsed = view.getUInt32("qwen4exp.expert_used_count");
        const auto expFf = view.getUInt32("qwen4exp.expert_feed_forward_length");
        if (!blockCount || !embd || !hcCount || !hcLow || !qHeads || !kvHeads || !headDim || !experts || !expertsUsed || !expFf)
            return std::unexpected(runnerError("Missing required qwen4exp metadata keys", "invalid_metadata"));
        if (*blockCount <= cfg.numMtpLayers || *hcCount <= 1 || *expertsUsed == 0 || *expertsUsed > *experts)
            return std::unexpected(runnerError("Invalid qwen4exp dimension metadata", "invalid_metadata"));

        cfg.numLayers = *blockCount - cfg.numMtpLayers;
        cfg.hiddenDim = *embd;
        cfg.hcCount = *hcCount;
        cfg.hcLowRank = *hcLow;
        cfg.numQHeads = *qHeads;
        cfg.numKVHeads = *kvHeads;
        cfg.headDim = *headDim;
        cfg.ropeDim = view.getUInt32("qwen4exp.rope.dimension_count").value_or(cfg.headDim);
        cfg.ropeFreqBase = view.getFloat32("qwen4exp.rope.freq_base").value_or(10000000.0F);
        cfg.rmsEps = view.getFloat32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(1e-6F);
        cfg.ssmConvKernel = view.getUInt32("qwen4exp.ssm.conv_kernel").value_or(4U);
        cfg.ssmStateSize = view.getUInt32("qwen4exp.ssm.state_size").value_or(128U);
        cfg.ssmGroupCount = view.getUInt32("qwen4exp.ssm.group_count").value_or(16U);
        cfg.ssmTimeStepRank = view.getUInt32("qwen4exp.ssm.time_step_rank").value_or(32U);
        cfg.ssmInnerSize = view.getUInt32("qwen4exp.ssm.inner_size").value_or(4096U);
        cfg.expertCount = *experts;
        cfg.expertUsedCount = *expertsUsed;
        cfg.expertFfnDim = *expFf;
        cfg.sharedExpertFfnDim = view.getUInt32("qwen4exp.expert_shared_feed_forward_length").value_or(*expFf);
        cfg.contextLength = view.getUInt32("qwen4exp.context_length").value_or(2048U);
        cfg.indexerTopK = view.getUInt32("qwen4exp.attention.indexer.top_k").value_or(0U);

        cfg.recurrentLayers.assign(cfg.numLayers, false);
        if (const auto* recArr = view.getBoolArray("qwen4exp.attention.recurrent_layers"); recArr && recArr->size() >= cfg.numLayers) {
            for (std::uint32_t i = 0; i < cfg.numLayers; ++i)
                cfg.recurrentLayers[i] = (*recArr)[i];
        } else {
            const std::uint32_t interval = view.getUInt32("qwen4exp.full_attention_interval").value_or(4U);
            for (std::uint32_t i = 0; i < cfg.numLayers; ++i)
                cfg.recurrentLayers[i] = ((i + 1U) % interval) != 0U;
        }

        cfg.pleLayers.assign(cfg.numLayers, false);
        bool hasAnyPle = false;
        // GGUF exports qwen4exp.ple.layers as ARR<I32>; accept U32 as a fallback (REQ-019).
        if (const auto* pleIdxI32 = view.getInt32Array("qwen4exp.ple.layers"); pleIdxI32 && !pleIdxI32->empty()) {
            for (const std::int32_t il : *pleIdxI32) {
                if (il >= 0 && static_cast<std::uint32_t>(il) < cfg.numLayers) {
                    cfg.pleLayers[static_cast<std::size_t>(il)] = true;
                    hasAnyPle = true;
                }
            }
        } else if (const auto* pleIdxU32 = view.getUInt32Array("qwen4exp.ple.layers"); pleIdxU32 && !pleIdxU32->empty()) {
            for (const std::uint32_t il : *pleIdxU32) {
                if (il < cfg.numLayers) {
                    cfg.pleLayers[il] = true;
                    hasAnyPle = true;
                }
            }
        }

        if (hasAnyPle) {
            cfg.pleNgramSize = view.getUInt32("qwen4exp.ple.ngram_size").value_or(3U);
            cfg.pleHeadsPerNgram = view.getUInt32("qwen4exp.ple.heads_per_ngram").value_or(8U);
            cfg.pleConvKernel = view.getUInt32("qwen4exp.ple.conv_kernel").value_or(4U);
            cfg.pleEmbedDim = view.getUInt32("qwen4exp.embedding_length_per_layer_input").value_or(128U);
            cfg.pleEosTokenId = view.getUInt32("qwen4exp.ple.eos_token_id").value_or(0U);

            auto loadU64OrI64 = [&](std::string_view key, std::vector<std::uint64_t>& dst) {
                if (const auto* uArr = view.getUInt64Array(key)) {
                    dst = *uArr;
                } else if (const auto* iArr = view.getInt64Array(key)) {
                    dst.clear();
                    dst.reserve(iArr->size());
                    for (const std::int64_t v : *iArr) {
                        if (v < 0)
                            return false;
                        dst.push_back(static_cast<std::uint64_t>(v));
                    }
                }
                return true;
            };
            if (!loadU64OrI64("qwen4exp.ple.layer_multipliers", cfg.pleMultipliers)
                || !loadU64OrI64("qwen4exp.ple.head_offsets", cfg.pleHeadOffsets)
                || !loadU64OrI64("qwen4exp.ple.head_vocab_sizes", cfg.pleHeadVocabSizes)) {
                return std::unexpected(runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
            }

            if (cfg.pleNgramSize < 2U || cfg.pleConvKernel < 1U || cfg.pleHeadsPerNgram < 1U || cfg.pleEmbedDim < 1U)
                return std::unexpected(runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
            const std::size_t expectedHeads = static_cast<std::size_t>(cfg.pleNgramSize - 1U) * cfg.pleHeadsPerNgram;
            if (cfg.pleMultipliers.size() < cfg.pleNgramSize
                || cfg.pleHeadOffsets.size() < expectedHeads
                || cfg.pleHeadVocabSizes.size() < expectedHeads) {
                return std::unexpected(runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
            }
            for (std::size_t hi = 0; hi < expectedHeads; ++hi) {
                if (cfg.pleHeadVocabSizes[hi] == 0U)
                    return std::unexpected(runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
            }
        }
        return cfg;
    }

} // namespace

Qwen4ExpModelRunner::ExpertPool::ExpertPool(std::size_t threadCount)
{
    m_workers.reserve(threadCount);
    for (std::size_t w = 0; w < threadCount; ++w) {
        m_workers.emplace_back([this]() {
            std::uint64_t seenGen = 0;
            for (;;) {
                const std::function<void(std::size_t)>* task = nullptr;
                std::size_t count = 0;
                {
                    std::unique_lock lock(m_mutex);
                    m_cvWork.wait(lock, [&]() { return m_stop || m_generation != seenGen; });
                    if (m_stop)
                        return;
                    seenGen = m_generation;
                    task = m_task;
                    count = m_count;
                }
                for (;;) {
                    const std::size_t idx = m_next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= count)
                        break;
                    (*task)(idx);
                    std::lock_guard lock(m_mutex);
                    if (--m_remaining == 0)
                        m_cvDone.notify_one();
                }
            }
        });
    }
}

Qwen4ExpModelRunner::ExpertPool::~ExpertPool() noexcept
{
    {
        std::lock_guard lock(m_mutex);
        m_stop = true;
    }
    m_cvWork.notify_all();
    for (auto& t : m_workers) {
        if (t.joinable())
            t.join();
    }
}

void Qwen4ExpModelRunner::ExpertPool::parallelFor(std::size_t count, const std::function<void(std::size_t)>& task) noexcept
{
    if (count == 0)
        return;
    if (m_workers.empty() || count == 1) {
        for (std::size_t i = 0; i < count; ++i)
            task(i);
        return;
    }
    {
        std::lock_guard lock(m_mutex);
        m_task = &task;
        m_count = count;
        m_next.store(0, std::memory_order_relaxed);
        m_remaining = count;
        ++m_generation;
    }
    m_cvWork.notify_all();
    std::unique_lock lock(m_mutex);
    m_cvDone.wait(lock, [&]() { return m_remaining == 0; });
}

Qwen4ExpModelRunner::Qwen4ExpModelRunner(
    std::unique_ptr<Gguf::ShardedModel> model,
    Tokenizer::BpeTokenizer tokenizer,
    std::shared_ptr<Compute::Backend> backend,
    Qwen4ExpConfig config,
    Qwen4ExpRunnerOptions options)
    : m_model(std::move(model))
    , m_tokenizer(std::move(tokenizer))
    , m_backend(std::move(backend))
    , m_config(std::move(config))
    , m_options(options)
    , m_admission(options.maxConcurrent, options.maxQueued, options.queueTimeoutMs)
    , m_rng(options.seed.value_or(0x484552414C443451ULL))
    , m_expertPool(std::min<std::size_t>(std::max<std::size_t>(options.moeThreads, 1), 16))
{
}

Qwen4ExpModelRunner::~Qwen4ExpModelRunner() noexcept
{
    m_admission.shutdown();
    releaseBuffers();
}

void Qwen4ExpModelRunner::releaseBuffers() noexcept
{
    if (!m_backend)
        return;
    auto freeBuf = [&](Compute::BufferId& id) {
        if (id != Compute::invalidBufferId) {
            (void)m_backend->free(id);
            id = Compute::invalidBufferId;
        }
    };
    freeBuf(m_outputHcDown.id);
    freeBuf(m_outputHcUp.id);
    freeBuf(m_lmHead.id);
    for (auto& l : m_layers) {
        freeBuf(l.hcAttnDownInject.id);
        freeBuf(l.hcAttnUp.id);
        freeBuf(l.hcFfnDownInject.id);
        freeBuf(l.hcFfnUp.id);
        freeBuf(l.pleKey.id);
        freeBuf(l.pleValue.id);
        freeBuf(l.attnQkvGate.id);
        freeBuf(l.ssmBetaAlpha.id);
        freeBuf(l.ssmConv1d.id);
        freeBuf(l.ssmDtBias.id);
        freeBuf(l.ssmA.id);
        freeBuf(l.ssmNorm.id);
        freeBuf(l.ssmOut.id);
        freeBuf(l.convState);
        freeBuf(l.ssmState);
        freeBuf(l.attnQ.id);
        freeBuf(l.attnK.id);
        freeBuf(l.attnV.id);
        freeBuf(l.attnOutput.id);
        freeBuf(l.attnQNorm.id);
        freeBuf(l.attnKNorm.id);
        freeBuf(l.kCache);
        freeBuf(l.vCache);
        freeBuf(l.gateShexp.id);
        freeBuf(l.upShexp.id);
        freeBuf(l.downShexp.id);
    }
    freeBuf(m_bufHcIn);
    freeBuf(m_bufHcLo);
    freeBuf(m_bufHcGate);
    freeBuf(m_bufMixed);
    freeBuf(m_bufBlockOut);
    freeBuf(m_bufQkvGate);
    freeBuf(m_bufQkv);
    freeBuf(m_bufZGate);
    freeBuf(m_bufBetaAlpha);
    freeBuf(m_bufBetaRaw);
    freeBuf(m_bufAlphaRaw);
    freeBuf(m_bufConvOut);
    freeBuf(m_bufGdnQ);
    freeBuf(m_bufGdnK);
    freeBuf(m_bufGdnV);
    freeBuf(m_bufDecay);
    freeBuf(m_bufBeta);
    freeBuf(m_bufGdnOut);
    freeBuf(m_bufQFull);
    freeBuf(m_bufQ);
    freeBuf(m_bufQGate);
    freeBuf(m_bufK);
    freeBuf(m_bufV);
    freeBuf(m_bufAttnOut);
    freeBuf(m_bufShGate);
    freeBuf(m_bufShUp);
    freeBuf(m_bufPleEmb);
    freeBuf(m_bufPleKey);
    freeBuf(m_bufPleVal);
    freeBuf(m_bufLogits);
    freeBuf(m_bufArgmaxVal);
    freeBuf(m_bufArgmaxIdx);
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::loadFromFile(
    std::string_view firstShardPath,
    std::shared_ptr<Compute::Backend> backend,
    Qwen4ExpRunnerOptions options)
{
    auto sharded = Gguf::ShardedModel::open(firstShardPath);
    if (!sharded)
        return std::unexpected(runnerError(std::string(Gguf::describeError(sharded.error())), "gguf_load_failed"));
    return initialize(std::make_unique<Gguf::ShardedModel>(std::move(*sharded)), std::move(backend), options);
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::loadFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<Compute::Backend> backend,
    Qwen4ExpRunnerOptions options)
{
    auto sharded = Gguf::ShardedModel::fromSingleBuffer(buffer);
    if (!sharded)
        return std::unexpected(runnerError(std::string(Gguf::describeError(sharded.error())), "gguf_parse_failed"));
    return initialize(std::make_unique<Gguf::ShardedModel>(std::move(*sharded)), std::move(backend), options);
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::initialize(
    std::unique_ptr<Gguf::ShardedModel> model,
    std::shared_ptr<Compute::Backend> backend,
    Qwen4ExpRunnerOptions options)
{
    if (!backend)
        return std::unexpected(runnerError("Compute backend is null", "null_backend"));
    if (options.maxContextTokens == 0)
        return std::unexpected(runnerError("maxContextTokens must be >= 1", "invalid_max_context"));

    auto cfg = parseConfig(model->primaryMetadata());
    if (!cfg)
        return std::unexpected(cfg.error());

    auto tok = Tokenizer::BpeTokenizer::fromGguf(model->primaryMetadata());
    if (!tok)
        return std::unexpected(runnerError(std::string(Tokenizer::describeError(tok.error())), "tokenizer_load_failed"));

    const auto embRef = model->findTensor("token_embd.weight");
    if (!embRef || embRef->info->dimensionCount != 2)
        return std::unexpected(runnerError("Missing or invalid token_embd.weight", "missing_tensor"));
    cfg->vocabSize = static_cast<std::uint32_t>(embRef->info->dimensions[1]);

    auto runner = std::unique_ptr<Qwen4ExpModelRunner>(
        new Qwen4ExpModelRunner(std::move(model), std::move(*tok), std::move(backend), std::move(*cfg), options));

    auto bindHost = [&](std::string_view name, HostTensor& out, bool required) -> std::expected<void, APIError> {
        const auto ref = runner->m_model->findTensor(name);
        if (!ref) {
            if (!required)
                return { };
            return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        out.data = ref->data.data();
        out.type = ref->info->type;
        out.ne0 = static_cast<std::size_t>(ref->info->dimensions[0]);
        out.ne1 = ref->info->dimensionCount >= 2 ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        out.ne2 = ref->info->dimensionCount >= 3 ? static_cast<std::size_t>(ref->info->dimensions[2]) : 1;
        const auto bSz = Gguf::computeTensorByteSize(out.type, std::array<std::uint64_t, 1> { out.ne0 });
        if (!bSz)
            return std::unexpected(runnerError("Invalid row size for tensor: " + std::string(name), "invalid_tensor"));
        out.rowBytes = static_cast<std::size_t>(*bSz);
        return { };
    };

    auto loadHostF32 = [&](std::string_view name, std::vector<float>& out, bool required = true) -> std::expected<void, APIError> {
        const auto ref = runner->m_model->findTensor(name);
        if (!ref) {
            if (!required)
                return { };
            return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t elems = static_cast<std::size_t>(ref->info->elementCount());
        out.resize(elems);
        if (!dequantizeRow(ref->data.data(), ref->info->type, elems, out.data()))
            return std::unexpected(runnerError("Unsupported host tensor type: " + std::string(name), "unsupported_type"));
        return { };
    };

    auto uploadDevice = [&](std::string_view name, DeviceWeight& out, bool forceF32 = false) -> std::expected<void, APIError> {
        const auto ref = runner->m_model->findTensor(name);
        if (!ref)
            return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows = ref->info->dimensionCount >= 2 ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        const bool nativeQuant = !forceF32 && (ref->info->type == Gguf::TensorType::F32 || ref->info->type == Gguf::TensorType::Q8_0 || ref->info->type == Gguf::TensorType::Q4_K || ref->info->type == Gguf::TensorType::Q5_K || ref->info->type == Gguf::TensorType::Q6_K);
        if (nativeQuant) {
            auto id = runner->m_backend->allocate(ref->data.size());
            if (!id)
                return std::unexpected(runnerError(std::string(Compute::describeError(id.error())), "alloc_failed"));
            if (auto ok = runner->m_backend->upload(*id, ref->data); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "upload_failed"));
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = cols };
            return { };
        }
        // Convert BF16 / F16 (or forced F32 vectors) once at load time to device F32.
        const std::size_t elems = static_cast<std::size_t>(ref->info->elementCount());
        std::vector<float> tmp(elems);
        if (!dequantizeRow(ref->data.data(), ref->info->type, elems, tmp.data()))
            return std::unexpected(runnerError("Unsupported device tensor type: " + std::string(name), "unsupported_type"));
        auto id = runner->m_backend->allocate(elems * sizeof(float));
        if (!id)
            return std::unexpected(runnerError(std::string(Compute::describeError(id.error())), "alloc_failed"));
        if (auto ok = runner->m_backend->upload(*id, std::as_bytes(std::span(tmp))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "upload_failed"));
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = rows, .cols = cols };
        return { };
    };

    auto allocF32 = [&](std::size_t elems, Compute::BufferId& out) -> bool {
        auto id = runner->m_backend->allocate(elems * sizeof(float));
        if (!id)
            return false;
        out = *id;
        return true;
    };

    if (auto ok = bindHost("token_embd.weight", runner->m_tokEmbd, true); !ok)
        return std::unexpected(ok.error());
    if (auto ok = loadHostF32("output_hc_norm.weight", runner->m_outputHcNorm); !ok)
        return std::unexpected(ok.error());
    if (auto ok = uploadDevice("output_hc_down.weight", runner->m_outputHcDown); !ok)
        return std::unexpected(ok.error());
    if (auto ok = uploadDevice("output_hc_up.weight", runner->m_outputHcUp); !ok)
        return std::unexpected(ok.error());
    if (runner->m_model->findTensor("output.weight")) {
        if (auto ok = uploadDevice("output.weight", runner->m_lmHead); !ok)
            return std::unexpected(ok.error());
    } else if (auto ok = uploadDevice("token_embd.weight", runner->m_lmHead); !ok) {
        return std::unexpected(ok.error());
    }

    const Qwen4ExpConfig& c = runner->m_config;
    const std::size_t hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
    const std::size_t keyDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(c.numQHeads) * c.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const std::size_t kvRowBytes = Compute::kvCacheRowBytes(options.kvCacheType, kvDim);
    if (kvRowBytes == 0)
        return std::unexpected(runnerError("Invalid KV cache type", "invalid_kv_cache_type"));

    const bool hasAnyPle = std::any_of(c.pleLayers.begin(), c.pleLayers.end(), [](bool v) { return v; });
    const std::size_t pleTotalDim = static_cast<std::size_t>(c.pleHeadOffsets.size()) * c.pleEmbedDim;
    if (hasAnyPle) {
        if (auto ok = bindHost("per_layer_token_embd.weight", runner->m_pleTable, true); !ok)
            return std::unexpected(ok.error());
    }

    runner->m_layers.resize(c.numLayers);
    for (std::uint32_t i = 0; i < c.numLayers; ++i) {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        LayerWeights& l = runner->m_layers[i];
        l.isRecurrent = c.recurrentLayers[i];
        l.hasPle = c.pleLayers[i];

        if (auto ok = loadHostF32(pfx + "hc_attn_norm.weight", l.hcAttnNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDevice(pfx + "hc_attn_down_inject.weight", l.hcAttnDownInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDevice(pfx + "hc_attn_up.weight", l.hcAttnUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = loadHostF32(pfx + "hc_ffn_norm.weight", l.hcFfnNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDevice(pfx + "hc_ffn_down_inject.weight", l.hcFfnDownInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDevice(pfx + "hc_ffn_up.weight", l.hcFfnUp); !ok)
            return std::unexpected(ok.error());

        if (l.hasPle) {
            if (auto ok = uploadDevice(pfx + "ple_key.weight", l.pleKey, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "ple_value.weight", l.pleValue, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(pfx + "ple_norm_key.weight", l.pleNormKey); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(pfx + "ple_norm_query.weight", l.pleNormQuery); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(pfx + "ple_norm_conv.weight", l.pleNormConv); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(pfx + "ple_conv1d.weight", l.pleConv1d); !ok)
                return std::unexpected(ok.error());
            const std::size_t histLen = static_cast<std::size_t>(c.pleConvKernel - 1) * c.pleNgramSize;
            l.pleConvHistory.assign(histLen * hcDim, 0.0F);
        }

        if (l.isRecurrent) {
            if (auto ok = uploadDevice(pfx + "attn_qkv_gate.weight", l.attnQkvGate); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "ssm_beta_alpha.weight", l.ssmBetaAlpha); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "ssm_conv1d.weight", l.ssmConv1d, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "ssm_dt.bias", l.ssmDtBias, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "ssm_a", l.ssmA, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "ssm_norm.weight", l.ssmNorm, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "ssm_out.weight", l.ssmOut); !ok)
                return std::unexpected(ok.error());
            if (!allocF32(convDim * (c.ssmConvKernel - 1), l.convState)
                || !allocF32(static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize, l.ssmState)) {
                return std::unexpected(runnerError("Failed to allocate DeltaNet state buffers", "alloc_failed"));
            }
        } else {
            if (auto ok = uploadDevice(pfx + "attn_q.weight", l.attnQ); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "attn_k.weight", l.attnK); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "attn_v.weight", l.attnV); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "attn_output.weight", l.attnOutput); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "attn_q_norm.weight", l.attnQNorm, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDevice(pfx + "attn_k_norm.weight", l.attnKNorm, true); !ok)
                return std::unexpected(ok.error());
            auto kc = runner->m_backend->allocate(options.maxContextTokens * kvRowBytes);
            auto vc = runner->m_backend->allocate(options.maxContextTokens * kvRowBytes);
            if (!kc || !vc)
                return std::unexpected(runnerError("Failed to allocate KV cache", "alloc_failed"));
            l.kCache = *kc;
            l.vCache = *vc;
        }

        if (auto ok = loadHostF32(pfx + "ffn_gate_inp.weight", l.routerWeight); !ok)
            return std::unexpected(ok.error());
        if (auto ok = loadHostF32(pfx + "ffn_gate_inp_shexp.weight", l.sharedGateWeight); !ok)
            return std::unexpected(ok.error());
        if (auto ok = bindHost(pfx + "ffn_gate_exps.weight", l.gateExps, true); !ok)
            return std::unexpected(ok.error());
        if (auto ok = bindHost(pfx + "ffn_up_exps.weight", l.upExps, true); !ok)
            return std::unexpected(ok.error());
        if (auto ok = bindHost(pfx + "ffn_down_exps.weight", l.downExps, true); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDevice(pfx + "ffn_gate_shexp.weight", l.gateShexp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDevice(pfx + "ffn_up_shexp.weight", l.upShexp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDevice(pfx + "ffn_down_shexp.weight", l.downShexp); !ok)
            return std::unexpected(ok.error());
    }

    if (!allocF32(hcDim, runner->m_bufHcIn)
        || !allocF32(c.hcLowRank + c.hcCount, runner->m_bufHcLo)
        || !allocF32(hcDim, runner->m_bufHcGate)
        || !allocF32(c.hiddenDim, runner->m_bufMixed)
        || !allocF32(c.hiddenDim, runner->m_bufBlockOut)
        || !allocF32(convDim + valDim, runner->m_bufQkvGate)
        || !allocF32(convDim, runner->m_bufQkv)
        || !allocF32(valDim, runner->m_bufZGate)
        || !allocF32(c.ssmTimeStepRank * 2, runner->m_bufBetaAlpha)
        || !allocF32(c.ssmTimeStepRank, runner->m_bufBetaRaw)
        || !allocF32(c.ssmTimeStepRank, runner->m_bufAlphaRaw)
        || !allocF32(convDim, runner->m_bufConvOut)
        || !allocF32(valDim, runner->m_bufGdnQ)
        || !allocF32(valDim, runner->m_bufGdnK)
        || !allocF32(valDim, runner->m_bufGdnV)
        || !allocF32(c.ssmTimeStepRank, runner->m_bufDecay)
        || !allocF32(c.ssmTimeStepRank, runner->m_bufBeta)
        || !allocF32(valDim, runner->m_bufGdnOut)
        || !allocF32(qDim * 2, runner->m_bufQFull)
        || !allocF32(qDim, runner->m_bufQ)
        || !allocF32(qDim, runner->m_bufQGate)
        || !allocF32(kvDim, runner->m_bufK)
        || !allocF32(kvDim, runner->m_bufV)
        || !allocF32(qDim, runner->m_bufAttnOut)
        || !allocF32(c.sharedExpertFfnDim, runner->m_bufShGate)
        || !allocF32(c.sharedExpertFfnDim, runner->m_bufShUp)
        || !allocF32(c.vocabSize, runner->m_bufLogits)
        || !allocF32(1, runner->m_bufArgmaxVal)) {
        return std::unexpected(runnerError("Failed to allocate device scratch buffers", "alloc_failed"));
    }
    auto idxBuf = runner->m_backend->allocate(sizeof(std::uint32_t));
    if (!idxBuf)
        return std::unexpected(runnerError("Failed to allocate argmax index buffer", "alloc_failed"));
    runner->m_bufArgmaxIdx = *idxBuf;
    if (hasAnyPle && pleTotalDim > 0) {
        if (!allocF32(pleTotalDim, runner->m_bufPleEmb)
            || !allocF32(hcDim, runner->m_bufPleKey)
            || !allocF32(c.hiddenDim, runner->m_bufPleVal)) {
            return std::unexpected(runnerError("Failed to allocate PLE scratch buffers", "alloc_failed"));
        }
    }

    runner->m_hResHc.resize(hcDim);
    runner->m_hXn.resize(hcDim);
    runner->m_hLoInject.resize(c.hcLowRank + c.hcCount);
    runner->m_hGate.resize(hcDim);
    runner->m_hMixed.resize(c.hiddenDim);
    runner->m_hBlockOut.resize(c.hiddenDim);
    runner->m_hInject.resize(c.hcCount);
    runner->m_hRouterLogits.resize(c.expertCount);
    runner->m_hMoeOut.resize(c.hiddenDim);
    runner->m_hShOut.resize(c.hiddenDim);
    if (hasAnyPle && pleTotalDim > 0) {
        runner->m_hPleEmb.resize(pleTotalDim);
        runner->m_hPleKey.resize(hcDim);
        runner->m_hPleVal.resize(c.hiddenDim);
        runner->m_hPleQNorm.resize(hcDim);
        runner->m_hPleGated.resize(hcDim);
        runner->m_hPleConvIn.resize(hcDim);
    }
    runner->m_hExpOut.assign(c.expertUsedCount, std::vector<float>(c.hiddenDim));
    runner->m_hExpInter.assign(c.expertUsedCount, std::vector<float>(c.expertFfnDim));
    return runner;
}

bool Qwen4ExpModelRunner::tryAcquireSlot() noexcept
{
    return m_admission.acquire();
}

void Qwen4ExpModelRunner::releaseSlot() noexcept
{
    m_admission.release();
}

void Qwen4ExpModelRunner::cancelQueuedSlots() noexcept
{
    m_admission.shutdown();
}

RunnerTelemetry Qwen4ExpModelRunner::telemetrySnapshot() const noexcept
{
    return RunnerTelemetry { .admission = m_admission.stats() };
}

void Qwen4ExpModelRunner::resetState() noexcept
{
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convBytes = convDim * (m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    std::vector<std::byte> zeros(std::max(convBytes, ssmBytes), std::byte { 0 });
    for (auto& l : m_layers) {
        if (l.isRecurrent) {
            (void)m_backend->upload(l.convState, std::span<const std::byte>(zeros.data(), convBytes));
            (void)m_backend->upload(l.ssmState, std::span<const std::byte>(zeros.data(), ssmBytes));
        }
        if (l.hasPle)
            std::fill(l.pleConvHistory.begin(), l.pleConvHistory.end(), 0.0F);
    }
    m_tokHistory.clear();
}

std::expected<void, APIError> Qwen4ExpModelRunner::matVec(
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId vec) noexcept
{
    std::expected<void, Compute::ErrorCode> res;
    switch (w.type) {
    case Gguf::TensorType::F32:
        res = m_backend->matVecF32(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q8_0:
        res = m_backend->matVecQ80(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q4_K:
        res = m_backend->matVecQ4K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q5_K:
        res = m_backend->matVecQ5K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q6_K:
        res = m_backend->matVecQ6K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
    case Gguf::TensorType::IQ4_XS:
    case Gguf::TensorType::BF16:
        return std::unexpected(runnerError("Unsupported device matVec weight type", "unsupported_type"));
    }
    if (!res)
        return std::unexpected(runnerError(std::string(Compute::describeError(res.error())), "matvec_failed"));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runHcMix(
    const std::vector<float>& resHc,
    const std::vector<float>& normWeight,
    const DeviceWeight& downInject,
    const DeviceWeight& up,
    std::vector<float>& mixedOut,
    std::vector<float>* injectOut)
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t loDim = m_config.hcLowRank;
    const float invHc = 1.0F / static_cast<float>(hc);

    groupedRmsNorm(resHc.data(), normWeight, hc, h, m_config.rmsEps, m_hXn.data());
    if (auto ok = m_backend->upload(m_bufHcIn, std::as_bytes(std::span(m_hXn))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufHcLo, downInject, m_bufHcIn); !ok)
        return std::unexpected(ok.error());
    const std::size_t outLen = injectOut ? (loDim + hc) : loDim;
    if (auto ok = m_backend->download(m_bufHcLo, std::as_writable_bytes(std::span(m_hLoInject.data(), outLen))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    for (std::size_t i = 0; i < loDim; ++i)
        m_hLoInject[i] = silu(m_hLoInject[i] * invHc);
    if (injectOut) {
        for (std::size_t s = 0; s < hc; ++s)
            (*injectOut)[s] = m_hLoInject[loDim + s] * invHc;
    }

    if (auto ok = m_backend->upload(m_bufHcLo, std::as_bytes(std::span(m_hLoInject.data(), loDim))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufHcGate, up, m_bufHcLo); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->download(m_bufHcGate, std::as_writable_bytes(std::span(m_hGate))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    std::fill(mixedOut.begin(), mixedOut.end(), 0.0F);
    for (std::size_t s = 0; s < hc; ++s) {
        const std::size_t base = s * h;
        for (std::size_t d = 0; d < h; ++d)
            mixedOut[d] += m_hXn[base + d] * sigmoid(m_hGate[base + d]);
    }
    for (std::size_t d = 0; d < h; ++d)
        mixedOut[d] *= invHc;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runPleLayer(
    std::vector<float>& resHc,
    LayerWeights& layer,
    std::uint32_t tokenId)
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t hcDim = hc * h;
    const std::size_t nGram = m_config.pleNgramSize;
    const std::size_t perGram = m_config.pleHeadsPerNgram;
    const std::size_t headDim = m_config.pleEmbedDim;
    const std::uint64_t eos = m_config.pleEosTokenId;

    std::array<std::uint64_t, 8> ctx { };
    ctx[0] = tokenId;
    bool cut = false;
    for (std::size_t s = 1; s < nGram && s < ctx.size(); ++s) {
        if (cut || s > m_tokHistory.size()) {
            cut = true;
            ctx[s] = eos;
        } else {
            const std::uint32_t prev = m_tokHistory[m_tokHistory.size() - s];
            if (prev == eos) {
                cut = true;
                ctx[s] = eos;
            } else {
                ctx[s] = prev;
            }
        }
    }

    for (std::size_t n = 2; n <= nGram; ++n) {
        std::uint64_t mixed = ctx[0] * m_config.pleMultipliers[0];
        for (std::size_t j = 1; j < n; ++j)
            mixed ^= ctx[j] * m_config.pleMultipliers[j];
        const std::size_t baseHead = (n - 2) * perGram;
        for (std::size_t g = 0; g < perGram; ++g) {
            const std::size_t hi = baseHead + g;
            const std::uint64_t row = (mixed % m_config.pleHeadVocabSizes[hi]) + m_config.pleHeadOffsets[hi];
            if (row >= m_pleTable.ne1)
                return std::unexpected(runnerError("PLE row index out of range", "invalid_ple_row"));
            const std::byte* rowPtr = m_pleTable.data + static_cast<std::size_t>(row) * m_pleTable.rowBytes;
            if (!dequantizeRow(rowPtr, m_pleTable.type, headDim, m_hPleEmb.data() + hi * headDim))
                return std::unexpected(runnerError("Unsupported PLE table format", "unsupported_type"));
        }
    }

    if (auto ok = m_backend->upload(m_bufPleEmb, std::as_bytes(std::span(m_hPleEmb))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufPleKey, layer.pleKey, m_bufPleEmb); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(m_bufPleVal, layer.pleValue, m_bufPleEmb); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->download(m_bufPleKey, std::as_writable_bytes(std::span(m_hPleKey))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = m_backend->download(m_bufPleVal, std::as_writable_bytes(std::span(m_hPleVal))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    groupedRmsNorm(m_hPleKey.data(), layer.pleNormKey, hc, h, m_config.rmsEps, m_hPleKey.data());
    groupedRmsNorm(resHc.data(), layer.pleNormQuery, hc, h, m_config.rmsEps, m_hPleQNorm.data());

    const float scale = 1.0F / std::sqrt(static_cast<float>(h));
    for (std::size_t s = 0; s < hc; ++s) {
        const std::size_t base = s * h;
        float dot = 0.0F;
        for (std::size_t d = 0; d < h; ++d)
            dot += m_hPleKey[base + d] * m_hPleQNorm[base + d];
        dot *= scale;
        const float mag = std::sqrt(std::max(std::abs(dot), 1e-6F));
        const float sgn = (dot > 0.0F) ? 1.0F : ((dot < 0.0F) ? -1.0F : 0.0F);
        const float gate = sigmoid(sgn * mag);
        for (std::size_t d = 0; d < h; ++d)
            m_hPleGated[base + d] = m_hPleVal[d] * gate;
    }

    groupedRmsNorm(m_hPleGated.data(), layer.pleNormConv, hc, h, m_config.rmsEps, m_hPleConvIn.data());

    const std::size_t kern = m_config.pleConvKernel;
    const std::size_t dil = m_config.pleNgramSize;
    const std::size_t histLen = (kern - 1) * dil;
    for (std::size_t c = 0; c < hcDim; ++c) {
        float acc = layer.pleConv1d[c * kern + (kern - 1)] * m_hPleConvIn[c];
        for (std::size_t k = 0; k + 1 < kern; ++k) {
            const std::size_t histIdx = k * dil;
            acc += layer.pleConv1d[c * kern + k] * layer.pleConvHistory[histIdx * hcDim + c];
        }
        resHc[c] += m_hPleGated[c] + silu(acc);
    }

    // Shift PLE conv history left by 1 token slot and append current normalized frame.
    if (histLen > 1) {
        std::memmove(
            layer.pleConvHistory.data(),
            layer.pleConvHistory.data() + hcDim,
            (histLen - 1) * hcDim * sizeof(float));
    }
    std::memcpy(
        layer.pleConvHistory.data() + (histLen - 1) * hcDim,
        m_hPleConvIn.data(),
        hcDim * sizeof(float));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runMoeFfn(
    const LayerWeights& layer,
    const std::vector<float>& mixedIn,
    std::vector<float>& ffnOut)
{
    const std::size_t nExp = m_config.expertCount;
    const std::size_t topK = m_config.expertUsedCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t ff = m_config.expertFfnDim;

    // 1. Router logits -> softmax -> top-K selection -> renormalization.
    float maxLogit = -std::numeric_limits<float>::infinity();
    for (std::size_t e = 0; e < nExp; ++e) {
        const float* w = layer.routerWeight.data() + e * hidden;
        float dot = 0.0F;
        for (std::size_t d = 0; d < hidden; ++d)
            dot += w[d] * mixedIn[d];
        m_hRouterLogits[e] = dot;
        maxLogit = std::max(maxLogit, dot);
    }
    float sumExp = 0.0F;
    for (std::size_t e = 0; e < nExp; ++e) {
        const float v = std::exp(m_hRouterLogits[e] - maxLogit);
        m_hRouterLogits[e] = v;
        sumExp += v;
    }
    const float invSum = 1.0F / sumExp;
    for (std::size_t e = 0; e < nExp; ++e)
        m_hRouterLogits[e] *= invSum;

    std::array<std::size_t, 16> topIds { };
    std::array<float, 16> topWeights { };
    float topSum = 0.0F;
    for (std::size_t k = 0; k < topK; ++k) {
        std::size_t bestIdx = 0;
        float bestProb = -1.0F;
        for (std::size_t e = 0; e < nExp; ++e) {
            if (m_hRouterLogits[e] > bestProb) {
                bestProb = m_hRouterLogits[e];
                bestIdx = e;
            }
        }
        topIds[k] = bestIdx;
        topWeights[k] = bestProb;
        topSum += bestProb;
        m_hRouterLogits[bestIdx] = -1.0F;
    }
    const float invTop = (topSum > 0.0F) ? (1.0F / topSum) : 0.0F;
    for (std::size_t k = 0; k < topK; ++k)
        topWeights[k] *= invTop;

    // 2. Run top-K routed experts in parallel directly from zero-copy mmap shard pages.
    m_expertPool.parallelFor(topK, [&](std::size_t k) {
        const std::size_t e = topIds[k];
        const std::byte* gBase = layer.gateExps.data + e * ff * layer.gateExps.rowBytes;
        const std::byte* uBase = layer.upExps.data + e * ff * layer.upExps.rowBytes;
        const std::byte* dBase = layer.downExps.data + e * hidden * layer.downExps.rowBytes;
        float* inter = m_hExpInter[k].data();
        float* out = m_hExpOut[k].data();
        for (std::size_t r = 0; r < ff; ++r) {
            const float g = dotEncodedRow(gBase + r * layer.gateExps.rowBytes, layer.gateExps.type, mixedIn.data(), hidden);
            const float u = dotEncodedRow(uBase + r * layer.upExps.rowBytes, layer.upExps.type, mixedIn.data(), hidden);
            inter[r] = silu(g) * u;
        }
        for (std::size_t r = 0; r < hidden; ++r)
            out[r] = dotEncodedRow(dBase + r * layer.downExps.rowBytes, layer.downExps.type, inter, ff);
    });

    // 3. Shared expert on Compute::Backend (overlaps cleanly after host MoE).
    if (auto ok = m_backend->upload(m_bufMixed, std::as_bytes(std::span(mixedIn))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufShGate, layer.gateShexp, m_bufMixed); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(m_bufShUp, layer.upShexp, m_bufMixed); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->siluMul(m_bufShGate, m_bufShGate, m_bufShUp, m_config.sharedExpertFfnDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(m_bufBlockOut, layer.downShexp, m_bufShGate); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->download(m_bufBlockOut, std::as_writable_bytes(std::span(m_hShOut))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    float shDot = 0.0F;
    for (std::size_t d = 0; d < hidden; ++d)
        shDot += layer.sharedGateWeight[d] * mixedIn[d];
    const float shScale = sigmoid(shDot);

    for (std::size_t d = 0; d < hidden; ++d) {
        float acc = m_hShOut[d] * shScale;
        for (std::size_t k = 0; k < topK; ++k)
            acc += m_hExpOut[k][d] * topWeights[k];
        ffnOut[d] = acc;
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    if (tokenId >= m_config.vocabSize)
        return std::unexpected(runnerError("Token ID out of range", "invalid_token"));

    // Tile the single token embedding across all `hcCount` Hyper-Connection residual streams.
    const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tokenId) * m_tokEmbd.rowBytes;
    if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, m_hResHc.data()))
        return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
    for (std::size_t s = 1; s < hc; ++s)
        std::memcpy(m_hResHc.data() + s * hidden, m_hResHc.data(), hidden * sizeof(float));

    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.hasPle) {
            if (auto ok = runPleLayer(m_hResHc, l, tokenId); !ok)
                return std::unexpected(ok.error());
        }

        if (auto ok = runHcMix(m_hResHc, l.hcAttnNorm, l.hcAttnDownInject, l.hcAttnUp, m_hMixed, &m_hInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->upload(m_bufMixed, std::as_bytes(std::span(m_hMixed))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

        if (l.isRecurrent) {
            if (auto ok = matVec(m_bufQkvGate, l.attnQkvGate, m_bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = m_backend->copyFloatSlice(m_bufQkv, m_bufQkvGate, 0, convDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->copyFloatSlice(m_bufZGate, m_bufQkvGate, convDim, valDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matVec(m_bufBetaAlpha, l.ssmBetaAlpha, m_bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = m_backend->copyFloatSlice(m_bufBetaRaw, m_bufBetaAlpha, 0, m_config.ssmTimeStepRank); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->copyFloatSlice(m_bufAlphaRaw, m_bufBetaAlpha, m_config.ssmTimeStepRank, m_config.ssmTimeStepRank); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->causalConv1dSilu(m_bufConvOut, l.convState, m_bufQkv, l.ssmConv1d.id, convDim, m_config.ssmConvKernel); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->deltaNetPrepare(
                    m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta,
                    m_bufConvOut, m_bufAlphaRaw, m_bufBetaRaw, l.ssmDtBias.id, l.ssmA.id,
                    m_config.ssmGroupCount, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->gatedDeltaNetStep(
                    m_bufGdnOut, l.ssmState, m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta,
                    m_config.ssmTimeStepRank, m_config.ssmStateSize);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            // qwen4exp uses sigmoid output gating on GDN (unlike Qwen3.5's SiLU output gate).
            if (auto ok = m_backend->headRmsNorm(m_bufGdnOut, m_bufGdnOut, l.ssmNorm.id, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->sigmoidMul(m_bufGdnOut, m_bufGdnOut, m_bufZGate, valDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matVec(m_bufBlockOut, l.ssmOut, m_bufGdnOut); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = matVec(m_bufQFull, l.attnQ, m_bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufK, l.attnK, m_bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(m_bufV, l.attnV, m_bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = m_backend->splitInterleaved(m_bufQ, m_bufQGate, m_bufQFull, m_config.numQHeads, m_config.headDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufQ, m_bufQ, l.attnQNorm.id, m_config.numQHeads, m_config.headDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->headRmsNorm(m_bufK, m_bufK, l.attnKNorm.id, m_config.numKVHeads, m_config.headDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->rope(m_bufQ, m_bufQ, m_config.numQHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->rope(m_bufK, m_bufK, m_config.numKVHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->kvCacheAppend(l.kCache, l.vCache, m_bufK, m_bufV, position, kvDim, m_options.kvCacheType); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = m_backend->gqaAttention(
                    m_bufAttnOut, m_bufQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads,
                    m_config.headDim, position + 1, attnScale, m_options.kvCacheType);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_backend->sigmoidMul(m_bufAttnOut, m_bufAttnOut, m_bufQGate, qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matVec(m_bufBlockOut, l.attnOutput, m_bufAttnOut); !ok)
                return std::unexpected(ok.error());
        }

        if (auto ok = m_backend->download(m_bufBlockOut, std::as_writable_bytes(std::span(m_hBlockOut))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        for (std::size_t s = 0; s < hc; ++s) {
            const float w = 2.0F * sigmoid(m_hInject[s]);
            const std::size_t base = s * hidden;
            for (std::size_t d = 0; d < hidden; ++d)
                m_hResHc[base + d] += w * m_hBlockOut[d];
        }

        if (auto ok = runHcMix(m_hResHc, l.hcFfnNorm, l.hcFfnDownInject, l.hcFfnUp, m_hMixed, &m_hInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = runMoeFfn(l, m_hMixed, m_hBlockOut); !ok)
            return std::unexpected(ok.error());
        for (std::size_t s = 0; s < hc; ++s) {
            const float w = 2.0F * sigmoid(m_hInject[s]);
            const std::size_t base = s * hidden;
            for (std::size_t d = 0; d < hidden; ++d)
                m_hResHc[base + d] += w * m_hBlockOut[d];
        }
    }

    m_tokHistory.push_back(tokenId);
    if (!computeLogits)
        return { };

    if (auto ok = runHcMix(m_hResHc, m_outputHcNorm, m_outputHcDown, m_outputHcUp, m_hMixed, nullptr); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->upload(m_bufMixed, std::as_bytes(std::span(m_hMixed))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return matVec(m_bufLogits, m_lmHead, m_bufMixed);
}

std::expected<std::uint32_t, APIError> Qwen4ExpModelRunner::sampleNextToken(
    const ChatCompletionRequest& request,
    std::span<const std::uint32_t> generatedTokens)
{
    const float temperature = static_cast<float>(request.temperature.value_or(0.7));
    const double topP = request.topP.value_or(0.95);
    const double minP = request.minP.value_or(0.0);
    const std::size_t topK = request.topK.value_or(20);
    const float presencePenalty = static_cast<float>(request.presencePenalty.value_or(0.0));
    const float repPenalty = static_cast<float>(request.repetitionPenalty.value_or(1.0));
    const bool hasRepPenalty = std::abs(repPenalty - 1.0F) > 1e-6F;

    if (temperature <= 0.0F && presencePenalty == 0.0F && !hasRepPenalty) {
        if (auto ok = m_backend->argmax(m_bufArgmaxVal, m_bufArgmaxIdx, m_bufLogits, m_config.vocabSize); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        std::uint32_t bestId = 0;
        if (auto ok = m_backend->download(m_bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        return bestId;
    }

    std::vector<float> logits(m_config.vocabSize);
    if (auto ok = m_backend->download(m_bufLogits, std::as_writable_bytes(std::span(logits))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if ((presencePenalty != 0.0F || hasRepPenalty) && !generatedTokens.empty()) {
        std::unordered_set<std::uint32_t> seen(generatedTokens.begin(), generatedTokens.end());
        for (const std::uint32_t id : seen) {
            if (id < logits.size()) {
                if (hasRepPenalty)
                    logits[id] = (logits[id] > 0.0F) ? (logits[id] / repPenalty) : (logits[id] * repPenalty);
                if (presencePenalty != 0.0F)
                    logits[id] -= presencePenalty;
            }
        }
    }
    if (temperature <= 0.0F) {
        return static_cast<std::uint32_t>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    std::vector<std::pair<float, std::uint32_t>> cand;
    cand.reserve(logits.size());
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(logits.size()); ++i)
        cand.emplace_back(logits[i] / temperature, i);
    const std::size_t keep = std::min<std::size_t>(topK > 0 ? topK : cand.size(), cand.size());
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(keep);

    const float maxS = cand.front().first;
    std::vector<double> probs(cand.size());
    double total = 0.0;
    for (std::size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - maxS));
        total += probs[i];
    }
    for (double& p : probs)
        p /= total;

    if (minP > 0.0 && !probs.empty()) {
        const double threshold = minP * probs[0];
        std::size_t minPKeep = 1;
        for (std::size_t i = 1; i < probs.size(); ++i) {
            if (probs[i] >= threshold)
                minPKeep = i + 1;
            else
                break;
        }
        probs.resize(minPKeep);
        const double minPTotal = std::accumulate(probs.begin(), probs.end(), 0.0);
        if (minPTotal > 0.0) {
            for (double& p : probs)
                p /= minPTotal;
        }
    }

    double cum = 0.0;
    std::size_t cut = probs.size();
    for (std::size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (cum >= topP) {
            cut = i + 1;
            break;
        }
    }
    probs.resize(cut);
    const double renorm = std::accumulate(probs.begin(), probs.end(), 0.0);
    std::mt19937_64 localRng;
    std::mt19937_64& rng = request.seed ? (localRng.seed(static_cast<std::uint64_t>(*request.seed) + generatedTokens.size()), localRng) : m_rng;
    std::uniform_real_distribution<double> dist(0.0, renorm);
    const double target = dist(rng);
    double run = 0.0;
    for (std::size_t i = 0; i < cut; ++i) {
        run += probs[i];
        if (run >= target)
            return cand[i].second;
    }
    return cand[cut - 1].second;
}

std::expected<ModelRunner::GenerationOutput, APIError> Qwen4ExpModelRunner::generate(
    const ChatCompletionRequest& request)
{
    GenerationOutput out;
    auto res = generateStreaming(request, [&](const TokenEvent& ev) {
        out.events.push_back(ev);
        return true;
    });
    if (!res)
        return std::unexpected(res.error());
    out.usage = *res;
    return out;
}

std::expected<TokenUsage, APIError> Qwen4ExpModelRunner::generateStreaming(
    const ChatCompletionRequest& request,
    const TokenCallback& onToken)
{
    std::lock_guard lock(m_execMutex);

    const bool thinking = request.enableThinking.value_or(m_options.enableThinking);
    const FormattedChatPrompt formatted = formatQwen4ChatPrompt(request, thinking);
    const std::vector<std::uint32_t> promptIds = m_tokenizer.encode(formatted.fullPrompt);
    if (promptIds.empty())
        return std::unexpected(runnerError("Encoded prompt is empty", "empty_prompt"));
    if (promptIds.size() >= m_options.maxContextTokens)
        return std::unexpected(makeApiError(Http::StatusCode::BadRequest, "Prompt exceeds max context length", "invalid_request_error", "context_length_exceeded"));

    const std::uint64_t maxNew = std::min<std::uint64_t>(
        request.maxTokens.value_or(256),
        static_cast<std::uint64_t>(m_options.maxContextTokens - promptIds.size()));

    resetState();
    for (std::size_t i = 0; i < promptIds.size(); ++i) {
        const bool isLast = (i + 1 == promptIds.size());
        if (auto ok = forwardToken(promptIds[i], i, isLast); !ok)
            return std::unexpected(ok.error());
    }

    std::vector<std::uint32_t> generated;
    generated.reserve(static_cast<std::size_t>(maxNew));
    FinishReason reason = FinishReason::Length;
    std::size_t pos = promptIds.size();
    const bool toolsActive = !request.tools.empty() && request.toolChoiceMode != ToolChoiceMode::None;
    std::optional<StreamingToolCallParser> toolParser;
    if (toolsActive)
        toolParser.emplace(request.tools, "q4_" + std::to_string(request.seed.value_or(0)));
    StreamingThinkingParser thinkParser(thinking);
    std::string fullText;
    bool cancelled = false;
    bool hitStop = false;

    for (std::uint64_t step = 0; step < maxNew && !cancelled && !hitStop; ++step) {
        auto nextId = sampleNextToken(request, generated);
        if (!nextId)
            return std::unexpected(nextId.error());
        if (m_tokenizer.isStopToken(*nextId)) {
            reason = FinishReason::Stop;
            break;
        }
        auto piece = m_tokenizer.decodeToken(*nextId, true);
        if (!piece)
            return std::unexpected(runnerError("Failed to decode token", "decode_error"));
        if (piece->empty()) {
            // Qwen4 marks <think>, </think>, <tool_call>, and </tool_call> as token_type=3 (CONTROL).
            // Preserve those structural delimiters so parsers separate reasoning and tool calls cleanly (REQ-013, REQ-016, REQ-019).
            if (const auto raw = m_tokenizer.decodeToken(*nextId, false); raw
                && (*raw == "<think>" || *raw == "</think>" || *raw == "<tool_call>" || *raw == "</tool_call>")) {
                piece = *raw;
            }
        }
        generated.push_back(*nextId);

        std::string emit = *piece;
        fullText.append(emit);
        for (const auto& stopSeq : request.stop) {
            if (!stopSeq.empty()) {
                if (const std::size_t found = fullText.find(stopSeq); found != std::string::npos) {
                    const std::size_t trim = fullText.size() - found;
                    if (trim <= emit.size())
                        emit.resize(emit.size() - trim);
                    hitStop = true;
                    reason = FinishReason::Stop;
                    break;
                }
            }
        }

        for (auto& tev : thinkParser.feed(emit)) {
            if (!tev.isReasoning && toolParser) {
                for (auto& ev : toolParser->feed(tev.text)) {
                    if (onToken && !onToken(ev)) {
                        cancelled = true;
                        break;
                    }
                }
            } else if (onToken && !onToken(tev)) {
                cancelled = true;
            }
            if (cancelled)
                break;
        }

        if (!cancelled && !hitStop && step + 1 < maxNew && pos < m_options.maxContextTokens) {
            if (auto ok = forwardToken(*nextId, pos++, true); !ok)
                return std::unexpected(ok.error());
        }
    }

    if (!cancelled) {
        for (auto& tev : thinkParser.flush()) {
            if (!tev.isReasoning && toolParser) {
                for (auto& ev : toolParser->feed(tev.text)) {
                    if (onToken && !onToken(ev)) {
                        cancelled = true;
                        break;
                    }
                }
            } else if (onToken && !onToken(tev)) {
                cancelled = true;
            }
            if (cancelled)
                break;
        }
    }
    if (!cancelled && toolParser) {
        for (auto& ev : toolParser->flush()) {
            if (onToken && !onToken(ev)) {
                cancelled = true;
                break;
            }
        }
        if (toolParser->emittedToolCalls() > 0 && reason == FinishReason::Stop)
            reason = FinishReason::ToolCalls;
    }
    if (onToken)
        (void)onToken(TokenEvent { .text = { }, .isFinal = true, .finishReason = reason });

    const auto usage = makeTokenUsage(promptIds.size(), generated.size());
    if (!usage)
        return std::unexpected(runnerError("Token usage overflow", "usage_overflow"));
    return *usage;
}

} // namespace Herald
