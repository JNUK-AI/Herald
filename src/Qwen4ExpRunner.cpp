// REQ-005-04, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-014-01, REQ-016-05, REQ-018-05, REQ-019-01.
#include "herald/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
#include "gguf/Quant.hpp"
#include "herald/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>

namespace Herald {

namespace {

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `Qwen4ExpModelRunner` failures (`REQ-004-01`).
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

    /// @brief Computes `floor(amount * weight / totalWeight)` without integer overflow (`REQ-008`, `REQ-019-01`).
    /// @details Uses `long double` scaling so multi-GiB VRAM budgets multiplied by multi-GiB
    ///          model footprints never wrap modulo `2^64` (`ISO/IEC 14882:2024 [basic.fundamental]`).
    /// @param[in] weight Numerator share weight for the target device.
    /// @param[in] totalWeight Denominator total weight across all eligible devices.
    /// @param[in] amount Total byte amount to apportion.
    /// @return Clamped share in `[0, amount]`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t proportionalShare(std::size_t weight, std::size_t totalWeight, std::size_t amount) noexcept
    {
        if (totalWeight == 0 || weight == 0 || amount == 0)
            return 0;
        if (weight >= totalWeight)
            return amount;
        const long double ratio = static_cast<long double>(weight) / static_cast<long double>(totalWeight);
        const long double scaled = ratio * static_cast<long double>(amount);
        if (scaled <= 0.0L)
            return 0;
        const long double maxAmount = static_cast<long double>(amount);
        if (scaled >= maxAmount)
            return amount;
        return static_cast<std::size_t>(scaled);
    }

    /// @brief Converts raw bytes of a quantized tensor row into `out` floats (`REQ-019-01`, `GGUF-003`).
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

    /// @brief Computes grouped RMSNorm over `groups` independent vectors of length `groupSize` (`REQ-019-01`).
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

    /// @brief Parses `qwen4exp.*` metadata hyperparameters from shard 0 (`REQ-019-01`).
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
        cfg.indexerHeadCount = view.getUInt32("qwen4exp.attention.indexer.head_count").value_or(0U);
        cfg.indexerKeyLength = view.getUInt32("qwen4exp.attention.indexer.key_length").value_or(0U);
        cfg.indexerTopK = view.getUInt32("qwen4exp.attention.indexer.top_k").value_or(0U);
        if (const auto* crI32 = view.getInt32Array("qwen4exp.attention.compress_ratios"); crI32 && !crI32->empty()) {
            cfg.indexerCompressRatios.reserve(crI32->size());
            for (const std::int32_t v : *crI32) {
                const auto u = v > 0 ? static_cast<std::uint32_t>(v) : 0U;
                cfg.indexerCompressRatios.push_back(u);
                if (u > 0 && cfg.indexerCompressRatio == 0)
                    cfg.indexerCompressRatio = u;
            }
        } else if (const auto* crU32 = view.getUInt32Array("qwen4exp.attention.compress_ratios"); crU32 && !crU32->empty()) {
            cfg.indexerCompressRatios = *crU32;
            for (const std::uint32_t u : *crU32) {
                if (u > 0 && cfg.indexerCompressRatio == 0)
                    cfg.indexerCompressRatio = u;
            }
        }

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
        // GGUF exports qwen4exp.ple.layers as ARR<I32>; accept U32 as a fallback (REQ-019-01).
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

PipelineLayerPlan planPipelineLayerPlacement(
    std::span<const std::size_t> deviceBudgets,
    std::span<const std::size_t> denseBytes,
    std::span<const std::size_t> moeBytes,
    const std::vector<bool>& moeSupported,
    std::size_t outputBytes,
    std::size_t targetGpuMoeLayers,
    bool explicitMoeCount)
{
    PipelineLayerPlan plan;
    const std::size_t numDevices = deviceBudgets.size();
    const std::size_t numLayers = denseBytes.size();
    if (numDevices == 0 || numLayers == 0)
        return plan;

    plan.layerDevice.assign(numLayers, 0);
    plan.wantMoeOnDevice.assign(numLayers, false);

    std::size_t totalBudget = 0;
    for (std::size_t b : deviceBudgets)
        totalBudget += b;

    if (numDevices == 1) {
        plan.outputDeviceIdx = 0;
        std::size_t used = outputBytes;
        for (std::size_t i = 0; i < numLayers; ++i)
            used += denseBytes[i];
        std::size_t moeCount = 0;
        for (std::size_t i = 0; i < numLayers && moeCount < targetGpuMoeLayers; ++i) {
            if (!moeSupported[i])
                continue;
            if (!explicitMoeCount && deviceBudgets[0] > 0 && used + moeBytes[i] > deviceBudgets[0])
                break;
            plan.wantMoeOnDevice[i] = true;
            used += moeBytes[i];
            ++moeCount;
        }
        return plan;
    }

    if (totalBudget == 0) {
        // Multi-device CPU/synthetic backends: balanced contiguous split.
        for (std::size_t i = 0; i < numLayers; ++i) {
            plan.layerDevice[i] = (i * numDevices) / numLayers;
            if (i < targetGpuMoeLayers && moeSupported[i])
                plan.wantMoeOnDevice[i] = true;
        }
        plan.outputDeviceIdx = plan.layerDevice.back();
        return plan;
    }

    std::size_t totalDense = outputBytes;
    std::size_t totalTargetMoe = 0;
    for (std::size_t i = 0; i < numLayers; ++i) {
        totalDense += denseBytes[i];
        if (i < targetGpuMoeLayers && moeSupported[i])
            totalTargetMoe += moeBytes[i];
    }

    if (totalDense + totalTargetMoe <= totalBudget) {
        // Full model + target MoE layers fit across combined GPU VRAM:
        // balance proportionally to each GPU's free VRAM (reserving outputBytes on the last GPU)
        // so neither card sits near 100% capacity where KV growth triggers amdgpu GTT eviction.
        const std::size_t totalLayerBytes = (totalDense - outputBytes) + totalTargetMoe;
        std::vector<std::size_t> effBudget(deviceBudgets.begin(), deviceBudgets.end());
        const std::size_t lastIdx = numDevices - 1;
        effBudget[lastIdx] = effBudget[lastIdx] > outputBytes ? (effBudget[lastIdx] - outputBytes) : 0;
        std::size_t effTotal = 0;
        for (std::size_t d = 0; d < numDevices; ++d)
            effTotal += effBudget[d];
        if (effTotal == 0)
            effTotal = 1;

        std::vector<std::size_t> used(numDevices, 0);
        std::size_t curDev = 0;
        for (std::size_t i = 0; i < numLayers; ++i) {
            const bool loadMoe = (i < targetGpuMoeLayers && moeSupported[i]);
            const std::size_t need = denseBytes[i] + (loadMoe ? moeBytes[i] : 0);
            // Re-evaluate proportionalShare inside the loop so 3+ GPUs always compare against curDev's share.
            while (curDev + 1 < numDevices && used[curDev] > 0
                && (used[curDev] + need > effBudget[curDev]
                    || used[curDev] + (need / 2) > proportionalShare(effBudget[curDev], effTotal, totalLayerBytes))) {
                ++curDev;
            }
            plan.layerDevice[i] = curDev;
            used[curDev] += need;
            plan.wantMoeOnDevice[i] = loadMoe;
        }
        plan.outputDeviceIdx = plan.layerDevice.back();
        return plan;
    }

    // Exceeds combined VRAM: partition dense layers proportionally, then fill MoE per device.
    std::vector<std::size_t> used(numDevices, 0);
    std::size_t curDev = 0;
    for (std::size_t i = 0; i < numLayers; ++i) {
        while (curDev + 1 < numDevices && used[curDev] > 0
            && used[curDev] + denseBytes[i] > proportionalShare(deviceBudgets[curDev], totalBudget, totalDense)) {
            ++curDev;
        }
        plan.layerDevice[i] = curDev;
        used[curDev] += denseBytes[i];
    }
    plan.outputDeviceIdx = plan.layerDevice.back();
    used[plan.outputDeviceIdx] += outputBytes;
    std::size_t moeCount = 0;
    for (std::size_t i = 0; i < numLayers && moeCount < targetGpuMoeLayers; ++i) {
        if (!moeSupported[i])
            continue;
        const std::size_t d = plan.layerDevice[i];
        if (used[d] + moeBytes[i] <= deviceBudgets[d]) {
            plan.wantMoeOnDevice[i] = true;
            used[d] += moeBytes[i];
            ++moeCount;
        }
    }
    return plan;
}

Compute::MemoryTier selectKvCacheTier(
    bool kvStreaming,
    bool isCpuBackend,
    std::size_t freeVramBytes,
    std::size_t tempPeakLayerKvBytes,
    std::size_t safetyReserveBytes) noexcept
{
    // REQ-008, REQ-019-01: Keep KV caches in DeviceLocal GDDR6 whenever CPU execution is active,
    // streaming overflow is disabled, free-VRAM telemetry is unavailable (0), or the temporary
    // peak fits in VRAM while preserving safetyReserveBytes headroom.
    if (isCpuBackend || !kvStreaming || freeVramBytes == 0)
        return Compute::MemoryTier::DeviceLocal;
    if (tempPeakLayerKvBytes <= freeVramBytes && (freeVramBytes - tempPeakLayerKvBytes) >= safetyReserveBytes)
        return Compute::MemoryTier::DeviceLocal;
    return Compute::MemoryTier::PinnedHostZeroCopy;
}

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
    std::vector<std::shared_ptr<Compute::Backend>> backends,
    Qwen4ExpConfig config,
    Qwen4ExpRunnerOptions options)
    : m_model(std::move(model))
    , m_tokenizer(std::move(tokenizer))
    , m_config(std::move(config))
    , m_options(options)
    , m_admission(options.maxConcurrent, options.maxQueued, options.queueTimeoutMs)
    , m_rng(options.seed.value_or(0x484552414C443451ULL))
    , m_expertPool(std::min<std::size_t>(
          std::max<std::size_t>(options.moeThreads == 0 ? std::thread::hardware_concurrency() : options.moeThreads, 1),
          16))
{
    m_devices.reserve(backends.size());
    for (auto& b : backends) {
        DeviceSlot slot;
        slot.backend = std::move(b);
        m_devices.push_back(std::move(slot));
    }
    m_perDeviceLayerCounts.assign(m_devices.size(), 0);
}

Qwen4ExpModelRunner::~Qwen4ExpModelRunner() noexcept
{
    m_admission.shutdown();
    m_tpStop.store(true, std::memory_order_release);
    for (auto& t : m_tpWorkers) {
        if (t.joinable())
            t.join();
    }
    releaseBuffers();
}

void Qwen4ExpModelRunner::releaseBuffers() noexcept
{
    auto freeBuf = [](Compute::Backend& backend, Compute::BufferId& id) {
        if (id != Compute::invalidBufferId) {
            (void)backend.free(id);
            id = Compute::invalidBufferId;
        }
    };
    if (m_tensorParallel) {
        for (std::size_t r = 0; r < m_devices.size(); ++r) {
            if (!m_devices[r].backend)
                continue;
            auto& b = *m_devices[r].backend;
            if (r < m_outputHcNormShards.size())
                freeBuf(b, m_outputHcNormShards[r]);
            if (r < m_outputHcDownShards.size())
                freeBuf(b, m_outputHcDownShards[r].id);
            if (r < m_outputHcUpShards.size())
                freeBuf(b, m_outputHcUpShards[r].id);
            if (r < m_lmHeadShards.size())
                freeBuf(b, m_lmHeadShards[r].id);
        }
        for (auto& l : m_layers) {
            if (!m_devices.empty() && m_devices[0].backend) {
                freeBuf(*m_devices[0].backend, l.pleKey.id);
                freeBuf(*m_devices[0].backend, l.pleValue.id);
            }
            for (auto& sh : l.shards) {
                if (sh.deviceIdx >= m_devices.size() || !m_devices[sh.deviceIdx].backend)
                    continue;
                auto& b = *m_devices[sh.deviceIdx].backend;
                freeBuf(b, sh.hcAttnNormDev);
                freeBuf(b, sh.hcAttnDownInject.id);
                freeBuf(b, sh.hcAttnUp.id);
                freeBuf(b, sh.hcFfnNormDev);
                freeBuf(b, sh.hcFfnDownInject.id);
                freeBuf(b, sh.hcFfnUp.id);
                freeBuf(b, sh.attnQkvGate.id);
                freeBuf(b, sh.ssmBetaAlpha.id);
                freeBuf(b, sh.ssmConv1d.id);
                freeBuf(b, sh.ssmDtBias.id);
                freeBuf(b, sh.ssmA.id);
                freeBuf(b, sh.ssmNorm.id);
                freeBuf(b, sh.ssmOut.id);
                freeBuf(b, sh.convState);
                freeBuf(b, sh.ssmState);
                for (auto& snap : sh.convStateSnaps)
                    freeBuf(b, snap);
                for (auto& snap : sh.ssmStateSnaps)
                    freeBuf(b, snap);
                freeBuf(b, sh.attnQ.id);
                freeBuf(b, sh.attnK.id);
                freeBuf(b, sh.attnV.id);
                freeBuf(b, sh.attnOutput.id);
                freeBuf(b, sh.attnQNorm.id);
                freeBuf(b, sh.attnKNorm.id);
                freeBuf(b, sh.kCache);
                freeBuf(b, sh.vCache);
                freeBuf(b, sh.indexKProj.id);
                freeBuf(b, sh.indexQProj.id);
                freeBuf(b, sh.indexKNorm.id);
                freeBuf(b, sh.indexQNorm.id);
                freeBuf(b, sh.idxKRawRing);
                freeBuf(b, sh.idxKPoolCache);
                freeBuf(b, sh.routerWeightDev.id);
                freeBuf(b, sh.sharedGateWeightDev.id);
                freeBuf(b, sh.gateExpsDev);
                freeBuf(b, sh.upExpsDev);
                freeBuf(b, sh.downExpsDev);
                freeBuf(b, sh.gateShexp.id);
                freeBuf(b, sh.upShexp.id);
                freeBuf(b, sh.downShexp.id);
            }
        }
    } else if (m_outputDeviceIdx < m_devices.size() && m_devices[m_outputDeviceIdx].backend) {
        auto& outB = *m_devices[m_outputDeviceIdx].backend;
        freeBuf(outB, m_outputHcNormDev);
        freeBuf(outB, m_outputHcDown.id);
        freeBuf(outB, m_outputHcUp.id);
        freeBuf(outB, m_lmHead.id);
    }
    for (auto& l : m_layers) {
        if (l.deviceIdx >= m_devices.size() || !m_devices[l.deviceIdx].backend)
            continue;
        auto& b = *m_devices[l.deviceIdx].backend;
        freeBuf(b, l.hcAttnNormDev);
        freeBuf(b, l.hcAttnDownInject.id);
        freeBuf(b, l.hcAttnUp.id);
        freeBuf(b, l.hcFfnNormDev);
        freeBuf(b, l.hcFfnDownInject.id);
        freeBuf(b, l.hcFfnUp.id);
        freeBuf(b, l.pleKey.id);
        freeBuf(b, l.pleValue.id);
        freeBuf(b, l.pleNormKeyDev);
        freeBuf(b, l.pleNormQueryDev);
        freeBuf(b, l.pleNormConvDev);
        freeBuf(b, l.pleConv1dDev);
        freeBuf(b, l.pleConvRingDev);
        freeBuf(b, l.attnQkvGate.id);
        freeBuf(b, l.ssmBetaAlpha.id);
        freeBuf(b, l.ssmConv1d.id);
        freeBuf(b, l.ssmDtBias.id);
        freeBuf(b, l.ssmA.id);
        freeBuf(b, l.ssmNorm.id);
        freeBuf(b, l.ssmOut.id);
        freeBuf(b, l.convState);
        freeBuf(b, l.ssmState);
        for (auto& snap : l.convStateSnaps)
            freeBuf(b, snap);
        for (auto& snap : l.ssmStateSnaps)
            freeBuf(b, snap);
        freeBuf(b, l.attnQ.id);
        freeBuf(b, l.attnK.id);
        freeBuf(b, l.attnV.id);
        freeBuf(b, l.attnOutput.id);
        freeBuf(b, l.attnQNorm.id);
        freeBuf(b, l.attnKNorm.id);
        freeBuf(b, l.kCache);
        freeBuf(b, l.vCache);
        freeBuf(b, l.indexKProj.id);
        freeBuf(b, l.indexQProj.id);
        freeBuf(b, l.indexKNorm.id);
        freeBuf(b, l.indexQNorm.id);
        freeBuf(b, l.idxKRawRing);
        freeBuf(b, l.idxKPoolCache);
        freeBuf(b, l.routerWeightDev.id);
        freeBuf(b, l.sharedGateWeightDev.id);
        if (l.gateExpsHost != l.gateExpsDev)
            freeBuf(b, l.gateExpsHost);
        if (l.upExpsHost != l.upExpsDev)
            freeBuf(b, l.upExpsHost);
        if (l.downExpsHost != l.downExpsDev)
            freeBuf(b, l.downExpsHost);
        freeBuf(b, l.gateExpsDev);
        freeBuf(b, l.upExpsDev);
        freeBuf(b, l.downExpsDev);
        freeBuf(b, l.expertRemapDev);
        freeBuf(b, l.gateShexp.id);
        freeBuf(b, l.upShexp.id);
        freeBuf(b, l.downShexp.id);
    }
    if (m_mtp) {
        if (m_tensorParallel) {
            for (std::size_t r = 0; r < m_devices.size(); ++r) {
                if (!m_devices[r].backend)
                    continue;
                auto& b = *m_devices[r].backend;
                if (r < m_mtp->eNormShards.size())
                    freeBuf(b, m_mtp->eNormShards[r]);
                if (r < m_mtp->hNormShards.size())
                    freeBuf(b, m_mtp->hNormShards[r]);
                if (r < m_mtp->ehProjShards.size())
                    freeBuf(b, m_mtp->ehProjShards[r].id);
                if (r < m_mtp->hcHeadNormShards.size())
                    freeBuf(b, m_mtp->hcHeadNormShards[r]);
                if (r < m_mtp->hcHeadDownShards.size())
                    freeBuf(b, m_mtp->hcHeadDownShards[r].id);
                if (r < m_mtp->hcHeadUpShards.size())
                    freeBuf(b, m_mtp->hcHeadUpShards[r].id);
            }
            for (auto& sh : m_mtp->layer.shards) {
                if (sh.deviceIdx >= m_devices.size() || !m_devices[sh.deviceIdx].backend)
                    continue;
                auto& b = *m_devices[sh.deviceIdx].backend;
                freeBuf(b, sh.hcAttnNormDev);
                freeBuf(b, sh.hcAttnDownInject.id);
                freeBuf(b, sh.hcAttnUp.id);
                freeBuf(b, sh.hcFfnNormDev);
                freeBuf(b, sh.hcFfnDownInject.id);
                freeBuf(b, sh.hcFfnUp.id);
                freeBuf(b, sh.attnQ.id);
                freeBuf(b, sh.attnK.id);
                freeBuf(b, sh.attnV.id);
                freeBuf(b, sh.attnOutput.id);
                freeBuf(b, sh.attnQNorm.id);
                freeBuf(b, sh.attnKNorm.id);
                freeBuf(b, sh.kCache);
                freeBuf(b, sh.vCache);
                freeBuf(b, sh.indexKProj.id);
                freeBuf(b, sh.indexQProj.id);
                freeBuf(b, sh.indexKNorm.id);
                freeBuf(b, sh.indexQNorm.id);
                freeBuf(b, sh.idxKRawRing);
                freeBuf(b, sh.idxKPoolCache);
                freeBuf(b, sh.routerWeightDev.id);
                freeBuf(b, sh.sharedGateWeightDev.id);
                freeBuf(b, sh.gateExpsDev);
                freeBuf(b, sh.upExpsDev);
                freeBuf(b, sh.downExpsDev);
                freeBuf(b, sh.gateShexp.id);
                freeBuf(b, sh.upShexp.id);
                freeBuf(b, sh.downShexp.id);
            }
        } else if (m_mtp->layer.deviceIdx < m_devices.size() && m_devices[m_mtp->layer.deviceIdx].backend) {
            auto& b = *m_devices[m_mtp->layer.deviceIdx].backend;
            freeBuf(b, m_mtp->eNormDev);
            freeBuf(b, m_mtp->hNormDev);
            freeBuf(b, m_mtp->ehProj.id);
            freeBuf(b, m_mtp->hcHeadNormDev);
            freeBuf(b, m_mtp->hcHeadDown.id);
            freeBuf(b, m_mtp->hcHeadUp.id);
            auto& l = m_mtp->layer;
            freeBuf(b, l.hcAttnNormDev);
            freeBuf(b, l.hcAttnDownInject.id);
            freeBuf(b, l.hcAttnUp.id);
            freeBuf(b, l.hcFfnNormDev);
            freeBuf(b, l.hcFfnDownInject.id);
            freeBuf(b, l.hcFfnUp.id);
            freeBuf(b, l.attnQ.id);
            freeBuf(b, l.attnK.id);
            freeBuf(b, l.attnV.id);
            freeBuf(b, l.attnOutput.id);
            freeBuf(b, l.attnQNorm.id);
            freeBuf(b, l.attnKNorm.id);
            freeBuf(b, l.kCache);
            freeBuf(b, l.vCache);
            freeBuf(b, l.routerWeightDev.id);
            freeBuf(b, l.sharedGateWeightDev.id);
            freeBuf(b, l.gateExpsDev);
            freeBuf(b, l.upExpsDev);
            freeBuf(b, l.downExpsDev);
            freeBuf(b, l.gateShexp.id);
            freeBuf(b, l.upShexp.id);
            freeBuf(b, l.downShexp.id);
        }
        m_mtp.reset();
    }
    m_dflash.reset();
    for (auto& d : m_devices) {
        if (!d.backend)
            continue;
        auto& b = *d.backend;
        freeBuf(b, d.bufResHc);
        freeBuf(b, d.bufHcIn);
        freeBuf(b, d.bufHcLo);
        freeBuf(b, d.bufHcGate);
        freeBuf(b, d.bufMixed);
        freeBuf(b, d.bufBlockOut);
        freeBuf(b, d.bufRouterLogits);
        freeBuf(b, d.bufExpIds);
        freeBuf(b, d.bufExpWeights);
        freeBuf(b, d.bufShGateScalar);
        freeBuf(b, d.bufMoeGate);
        freeBuf(b, d.bufMoeUp);
        freeBuf(b, d.bufMoeOut);
        freeBuf(b, d.bufQkvGate);
        freeBuf(b, d.bufQkv);
        freeBuf(b, d.bufZGate);
        freeBuf(b, d.bufBetaAlpha);
        freeBuf(b, d.bufBetaRaw);
        freeBuf(b, d.bufAlphaRaw);
        freeBuf(b, d.bufConvOut);
        freeBuf(b, d.bufGdnQ);
        freeBuf(b, d.bufGdnK);
        freeBuf(b, d.bufGdnV);
        freeBuf(b, d.bufDecay);
        freeBuf(b, d.bufBeta);
        freeBuf(b, d.bufGdnOut);
        freeBuf(b, d.bufQFull);
        freeBuf(b, d.bufQ);
        freeBuf(b, d.bufQGate);
        freeBuf(b, d.bufK);
        freeBuf(b, d.bufV);
        freeBuf(b, d.bufAttnOut);
        freeBuf(b, d.bufShGate);
        freeBuf(b, d.bufShUp);
        freeBuf(b, d.bufPleEmb);
        freeBuf(b, d.bufPleKey);
        freeBuf(b, d.bufPleVal);
        freeBuf(b, d.bufPleGated);
        freeBuf(b, d.bufPleConvIn);
        freeBuf(b, d.bufLogits);
        freeBuf(b, d.bufArgmaxVal);
        freeBuf(b, d.bufArgmaxIdx);
        freeBuf(b, d.bufTopKVals);
        freeBuf(b, d.bufTopKIds);
        freeBuf(b, d.bufVerifyLogits);
        freeBuf(b, d.bufSeenTokens);
        d.seenTokensCap = 0;
        d.uploadedSeenCount = 0;
        freeBuf(b, d.bufBatchResHc);
        freeBuf(b, d.bufBatchHcIn);
        freeBuf(b, d.bufBatchHcLo);
        freeBuf(b, d.bufBatchHcLoOnly);
        freeBuf(b, d.bufBatchHcGate);
        freeBuf(b, d.bufBatchMixed);
        freeBuf(b, d.bufBatchBlockOut);
        freeBuf(b, d.bufBatchRouterLogits);
        freeBuf(b, d.bufBatchExpIds);
        freeBuf(b, d.bufBatchExpOffsets);
        freeBuf(b, d.bufBatchSortedSlots);
        freeBuf(b, d.bufBatchExpWeights);
        freeBuf(b, d.bufBatchShGateScalar);
        freeBuf(b, d.bufBatchMoeGate);
        freeBuf(b, d.bufBatchMoeUp);
        freeBuf(b, d.bufBatchMoeOut);
        freeBuf(b, d.bufBatchQkvGate);
        freeBuf(b, d.bufBatchQkv);
        freeBuf(b, d.bufBatchZGate);
        freeBuf(b, d.bufBatchBetaAlpha);
        freeBuf(b, d.bufBatchBetaRaw);
        freeBuf(b, d.bufBatchAlphaRaw);
        freeBuf(b, d.bufBatchConvOut);
        freeBuf(b, d.bufBatchGdnQ);
        freeBuf(b, d.bufBatchGdnK);
        freeBuf(b, d.bufBatchGdnV);
        freeBuf(b, d.bufBatchDecay);
        freeBuf(b, d.bufBatchBeta);
        freeBuf(b, d.bufBatchGdnOut);
        freeBuf(b, d.bufBatchQFull);
        freeBuf(b, d.bufBatchQ);
        freeBuf(b, d.bufBatchQGate);
        freeBuf(b, d.bufBatchK);
        freeBuf(b, d.bufBatchV);
        freeBuf(b, d.bufBatchAttnOut);
        freeBuf(b, d.bufBatchShGate);
        freeBuf(b, d.bufBatchShUp);
        freeBuf(b, d.bufBatchPleEmb);
        freeBuf(b, d.bufBatchPleKey);
        freeBuf(b, d.bufBatchPleVal);
        freeBuf(b, d.bufBatchPleGated);
        freeBuf(b, d.bufBatchPleConvIn);
        freeBuf(b, d.bufBatchAllReduceF16);
        freeBuf(b, d.bufSsmSnapF16);
        for (int s = 0; s < 2; ++s) {
            freeBuf(b, d.stageGate[s]);
            freeBuf(b, d.stageUp[s]);
            freeBuf(b, d.stageDown[s]);
        }
        freeBuf(b, d.bufMtpLastHidden);
        freeBuf(b, d.bufMtpChainHidden);
        freeBuf(b, d.bufMtpBatchH);
        freeBuf(b, d.bufMtpENorm);
        freeBuf(b, d.bufMtpEhIn);
        freeBuf(b, d.bufBatchMtpENorm);
        freeBuf(b, d.bufBatchMtpEhIn);
        freeBuf(b, d.bufIdxKRaw);
        freeBuf(b, d.bufIdxQ);
        freeBuf(b, d.bufQsaSelIdx);
        freeBuf(b, d.bufQsaSelCnt);
        freeBuf(b, d.bufBatchIdxKRaw);
        freeBuf(b, d.bufBatchIdxQ);
        freeBuf(b, d.bufBatchQsaSelIdx);
        freeBuf(b, d.bufBatchQsaSelCnt);
        freeBuf(b, d.bufDflashMeanTmp);
        freeBuf(b, d.bufDflashConcat);
        d.dflashBufBatchCap = 0;
        d.batchAllocated = false;
    }
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::loadFromFile(
    std::string_view firstShardPath,
    std::shared_ptr<Compute::Backend> backend,
    Qwen4ExpRunnerOptions options)
{
    return loadFromFile(firstShardPath, std::vector<std::shared_ptr<Compute::Backend>> { std::move(backend) }, options);
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::loadFromFile(
    std::string_view firstShardPath,
    std::vector<std::shared_ptr<Compute::Backend>> backends,
    Qwen4ExpRunnerOptions options)
{
    auto sharded = Gguf::ShardedModel::open(firstShardPath);
    if (!sharded)
        return std::unexpected(runnerError(std::string(Gguf::describeError(sharded.error())), "gguf_load_failed"));
    return initialize(std::make_unique<Gguf::ShardedModel>(std::move(*sharded)), std::move(backends), options);
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::loadFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<Compute::Backend> backend,
    Qwen4ExpRunnerOptions options)
{
    return loadFromBuffer(buffer, std::vector<std::shared_ptr<Compute::Backend>> { std::move(backend) }, options);
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::loadFromBuffer(
    std::span<const std::byte> buffer,
    std::vector<std::shared_ptr<Compute::Backend>> backends,
    Qwen4ExpRunnerOptions options)
{
    auto sharded = Gguf::ShardedModel::fromSingleBuffer(buffer);
    if (!sharded)
        return std::unexpected(runnerError(std::string(Gguf::describeError(sharded.error())), "gguf_parse_failed"));
    return initialize(std::make_unique<Gguf::ShardedModel>(std::move(*sharded)), std::move(backends), options);
}

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, APIError> Qwen4ExpModelRunner::initialize(
    std::unique_ptr<Gguf::ShardedModel> model,
    std::vector<std::shared_ptr<Compute::Backend>> backends,
    Qwen4ExpRunnerOptions options)
{
    if (backends.empty())
        return std::unexpected(runnerError("Compute backend list is empty", "empty_backends"));
    for (const auto& b : backends) {
        if (!b)
            return std::unexpected(runnerError("Compute backend is null", "null_backend"));
    }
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
        new Qwen4ExpModelRunner(std::move(model), std::move(*tok), std::move(backends), std::move(*cfg), options));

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

    auto isNativeQuant = [](Gguf::TensorType t) noexcept {
        return t == Gguf::TensorType::F32 || t == Gguf::TensorType::Q8_0 || t == Gguf::TensorType::Q4_K
            || t == Gguf::TensorType::Q5_K || t == Gguf::TensorType::Q6_K;
    };

    auto isGpuMoeSupportedType = [](Gguf::TensorType t) noexcept {
        return t == Gguf::TensorType::F32 || t == Gguf::TensorType::Q4_K || t == Gguf::TensorType::Q5_K
            || t == Gguf::TensorType::Q6_K || t == Gguf::TensorType::Q8_0 || t == Gguf::TensorType::IQ4_XS;
    };

    auto tensorDeviceBytes = [&](std::string_view name, bool forceF32 = false) -> std::size_t {
        const auto ref = runner->m_model->findTensor(name);
        if (!ref)
            return 0;
        if (!forceF32 && isNativeQuant(ref->info->type))
            return ref->data.size();
        return static_cast<std::size_t>(ref->info->elementCount()) * sizeof(float);
    };

    auto uploadDeviceOn = [&](Compute::Backend& backend, std::string_view name, DeviceWeight& out, bool forceF32 = false) -> std::expected<void, APIError> {
        const auto ref = runner->m_model->findTensor(name);
        if (!ref)
            return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows = ref->info->dimensionCount >= 2 ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        if (!forceF32 && isNativeQuant(ref->info->type)) {
            auto id = backend.allocate(ref->data.size());
            if (!id)
                return std::unexpected(runnerError(std::string(Compute::describeError(id.error())), "alloc_failed"));
            if (auto ok = backend.upload(*id, ref->data); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "upload_failed"));
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = cols };
            return { };
        }
        // Phase 4: Store 2D BF16/F16 projection matrices natively in device F16 on GPU backends,
        // halving VRAM footprint and bandwidth (1D norms/scales/biases stay F32).
        const std::size_t elems = static_cast<std::size_t>(ref->info->elementCount());
        if (!forceF32
            && backend.info().kind != Compute::BackendKind::CpuReference
            && ref->info->dimensionCount >= 2
            && (ref->info->type == Gguf::TensorType::F16 || ref->info->type == Gguf::TensorType::BF16)) {
            std::vector<std::uint16_t> f16Data(elems);
            if (ref->info->type == Gguf::TensorType::F16) {
                std::memcpy(f16Data.data(), ref->data.data(), elems * sizeof(std::uint16_t));
            } else {
                std::vector<float> tmp(elems);
                if (!dequantizeRow(ref->data.data(), ref->info->type, elems, tmp.data()))
                    return std::unexpected(runnerError("Unsupported device tensor type: " + std::string(name), "unsupported_type"));
                for (std::size_t i = 0; i < elems; ++i)
                    f16Data[i] = Gguf::float32ToFp16(tmp[i]);
            }
            auto id = backend.allocate(elems * sizeof(std::uint16_t));
            if (!id)
                return std::unexpected(runnerError(std::string(Compute::describeError(id.error())), "alloc_failed"));
            if (auto ok = backend.upload(*id, std::as_bytes(std::span(f16Data))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "upload_failed"));
            out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F16, .rows = rows, .cols = cols };
            return { };
        }
        // Convert BF16 / F16 (or forced F32 vectors) once at load time to device F32.
        std::vector<float> tmp(elems);
        if (!dequantizeRow(ref->data.data(), ref->info->type, elems, tmp.data()))
            return std::unexpected(runnerError("Unsupported device tensor type: " + std::string(name), "unsupported_type"));
        auto id = backend.allocate(elems * sizeof(float));
        if (!id)
            return std::unexpected(runnerError(std::string(Compute::describeError(id.error())), "alloc_failed"));
        if (auto ok = backend.upload(*id, std::as_bytes(std::span(tmp))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "upload_failed"));
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = rows, .cols = cols };
        return { };
    };

    auto allocF32On = [](Compute::Backend& backend, std::size_t elems, Compute::BufferId& out) -> bool {
        auto id = backend.allocate(elems * sizeof(float));
        if (!id)
            return false;
        out = *id;
        return true;
    };

    auto uploadF32VecOn = [](Compute::Backend& backend, const std::vector<float>& src, Compute::BufferId& out) -> bool {
        auto id = backend.allocate(src.size() * sizeof(float));
        if (!id)
            return false;
        if (!backend.upload(*id, std::as_bytes(std::span(src)))) {
            (void)backend.free(*id);
            return false;
        }
        out = *id;
        return true;
    };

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

    const bool hasOutputWeight = runner->m_model->findTensor("output.weight").has_value();
    const std::size_t lmHeadNameBytes = hasOutputWeight
        ? tensorDeviceBytes("output.weight")
        : tensorDeviceBytes("token_embd.weight");
    const std::size_t outputBytes = tensorDeviceBytes("output_hc_norm.weight", true)
        + tensorDeviceBytes("output_hc_down.weight")
        + tensorDeviceBytes("output_hc_up.weight")
        + lmHeadNameBytes
        + (64ULL * 1024ULL * 1024ULL);

    // Measure exact per-layer dense and MoE VRAM footprint before placing layers across devices (REQ-008, REQ-019-01).
    std::vector<std::size_t> denseBytes(c.numLayers, 0);
    std::vector<std::size_t> moeBytes(c.numLayers, 0);
    std::vector<bool> moeSupported(c.numLayers, false);
    for (std::uint32_t i = 0; i < c.numLayers; ++i) {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        std::size_t d = tensorDeviceBytes(pfx + "hc_attn_norm.weight", true)
            + tensorDeviceBytes(pfx + "hc_attn_down_inject.weight")
            + tensorDeviceBytes(pfx + "hc_attn_up.weight")
            + tensorDeviceBytes(pfx + "hc_ffn_norm.weight", true)
            + tensorDeviceBytes(pfx + "hc_ffn_down_inject.weight")
            + tensorDeviceBytes(pfx + "hc_ffn_up.weight")
            + tensorDeviceBytes(pfx + "ffn_gate_shexp.weight")
            + tensorDeviceBytes(pfx + "ffn_up_shexp.weight")
            + tensorDeviceBytes(pfx + "ffn_down_shexp.weight");
        if (c.pleLayers[i]) {
            d += tensorDeviceBytes(pfx + "ple_key.weight", true)
                + tensorDeviceBytes(pfx + "ple_value.weight", true);
        }
        if (c.recurrentLayers[i]) {
            d += tensorDeviceBytes(pfx + "attn_qkv_gate.weight")
                + tensorDeviceBytes(pfx + "ssm_beta_alpha.weight")
                + tensorDeviceBytes(pfx + "ssm_conv1d.weight", true)
                + tensorDeviceBytes(pfx + "ssm_dt.bias", true)
                + tensorDeviceBytes(pfx + "ssm_a", true)
                + tensorDeviceBytes(pfx + "ssm_norm.weight", true)
                + tensorDeviceBytes(pfx + "ssm_out.weight")
                + convDim * (c.ssmConvKernel - 1) * sizeof(float)
                + static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize * sizeof(float);
        } else {
            d += tensorDeviceBytes(pfx + "attn_q.weight")
                + tensorDeviceBytes(pfx + "attn_k.weight")
                + tensorDeviceBytes(pfx + "attn_v.weight")
                + tensorDeviceBytes(pfx + "attn_output.weight")
                + tensorDeviceBytes(pfx + "attn_q_norm.weight", true)
                + tensorDeviceBytes(pfx + "attn_k_norm.weight", true)
                + 2ULL * options.maxContextTokens * kvRowBytes;
        }
        denseBytes[i] = d;

        const auto gRef = runner->m_model->findTensor(pfx + "ffn_gate_exps.weight");
        const auto uRef = runner->m_model->findTensor(pfx + "ffn_up_exps.weight");
        const auto dRef = runner->m_model->findTensor(pfx + "ffn_down_exps.weight");
        const auto rRef = runner->m_model->findTensor(pfx + "ffn_gate_inp.weight");
        const auto sRef = runner->m_model->findTensor(pfx + "ffn_gate_inp_shexp.weight");
        if (gRef && uRef && dRef && rRef && sRef
            && isGpuMoeSupportedType(gRef->info->type)
            && isGpuMoeSupportedType(uRef->info->type)
            && isGpuMoeSupportedType(dRef->info->type)) {
            moeSupported[i] = true;
            moeBytes[i] = gRef->data.size() + uRef->data.size() + dRef->data.size()
                + (static_cast<std::size_t>(rRef->info->elementCount())
                      + static_cast<std::size_t>(sRef->info->elementCount()))
                    * sizeof(float);
        }
    }

    auto quantBlockSize = [](Gguf::TensorType t) noexcept -> std::size_t {
        switch (t) {
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q4_K:
        case Gguf::TensorType::Q5_K:
        case Gguf::TensorType::Q6_K:
        case Gguf::TensorType::Q8_K:
        case Gguf::TensorType::IQ4_XS:
            return 256;
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_0:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::IQ4_NL:
            return 32;
        case Gguf::TensorType::F32:
        case Gguf::TensorType::F16:
        case Gguf::TensorType::BF16:
            return 1;
        }
        return 0;
    };

    const std::size_t numDevices = runner->m_devices.size();
    const bool useTp = options.tensorParallel && numDevices >= 2;
    if (useTp) {
        const std::size_t tp = numDevices;
        if (c.numQHeads == 0 || (c.numQHeads % tp) != 0
            || c.numKVHeads == 0 || (c.numKVHeads % tp) != 0
            || c.ssmGroupCount == 0 || (c.ssmGroupCount % tp) != 0
            || c.ssmTimeStepRank == 0 || (c.ssmTimeStepRank % tp) != 0
            || (c.ssmTimeStepRank % c.ssmGroupCount) != 0
            || c.expertFfnDim == 0 || (c.expertFfnDim % tp) != 0
            || c.sharedExpertFfnDim == 0 || (c.sharedExpertFfnDim % tp) != 0) {
            return std::unexpected(runnerError("Model dimensions are not evenly divisible by TP world size", "invalid_tp_shape"));
        }

        const std::size_t localQHeads = c.numQHeads / tp;
        const std::size_t localKVHeads = c.numKVHeads / tp;
        const std::size_t localSsmG = c.ssmGroupCount / tp;
        const std::size_t localSsmV = c.ssmTimeStepRank / tp;
        const std::size_t ssmRatio = c.ssmTimeStepRank / c.ssmGroupCount;
        const std::size_t localFf = c.expertFfnDim / tp;
        const std::size_t localShFfn = c.sharedExpertFfnDim / tp;
        const std::size_t localQDim = localQHeads * c.headDim;
        const std::size_t localKvDim = localKVHeads * c.headDim;
        const std::size_t localKeyDim = localSsmG * c.ssmStateSize;
        const std::size_t localValDim = localSsmV * c.ssmStateSize;
        const std::size_t localConvDim = localKeyDim * 2 + localValDim;
        const std::size_t localKvRowBytes = Compute::kvCacheRowBytes(options.kvCacheType, localKvDim);
        if (localKvRowBytes == 0)
            return std::unexpected(runnerError("Invalid KV cache type for TP", "invalid_kv_cache_type"));

        auto uploadBytesOn = [](Compute::Backend& backend, std::span<const std::byte> bytes) -> std::expected<Compute::BufferId, APIError> {
            auto id = backend.allocate(bytes.size());
            if (!id)
                return std::unexpected(runnerError(std::string(Compute::describeError(id.error())), "alloc_failed"));
            if (auto ok = backend.upload(*id, bytes); !ok) {
                (void)backend.free(*id);
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error())), "upload_failed"));
            }
            return *id;
        };

        auto sliceRowSpan = [&](const Gguf::TensorRef& ref, std::size_t rowOffset, std::size_t rowCount, std::vector<std::byte>& tmp, Gguf::TensorType& outType) -> std::expected<std::span<const std::byte>, APIError> {
            const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
            const auto rowBytesOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
            if (!rowBytesOpt)
                return std::unexpected(runnerError("Invalid row byte size during TP shard", "invalid_tensor"));
            const std::size_t rowBytes = static_cast<std::size_t>(*rowBytesOpt);
            if (isNativeQuant(ref.info->type)) {
                outType = ref.info->type;
                return ref.data.subspan(rowOffset * rowBytes, rowCount * rowBytes);
            }
            std::vector<float> f32(rowCount * cols);
            if (!dequantizeRow(ref.data.data() + rowOffset * rowBytes, ref.info->type, rowCount * cols, f32.data()))
                return std::unexpected(runnerError("Unsupported tensor type during TP row shard", "unsupported_type"));
            tmp.resize(f32.size() * sizeof(float));
            std::memcpy(tmp.data(), f32.data(), tmp.size());
            outType = Gguf::TensorType::F32;
            return std::span<const std::byte>(tmp);
        };

        auto uploadRowSliceOn = [&](Compute::Backend& backend, std::string_view name, std::size_t rowOffset, std::size_t rowCount, DeviceWeight& out) -> std::expected<void, APIError> {
            const auto ref = runner->m_model->findTensor(name);
            if (!ref)
                return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
            const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
            std::vector<std::byte> tmp;
            Gguf::TensorType outType = ref->info->type;
            auto span = sliceRowSpan(*ref, rowOffset, rowCount, tmp, outType);
            if (!span)
                return std::unexpected(span.error());
            auto id = uploadBytesOn(backend, *span);
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = outType, .rows = rowCount, .cols = cols };
            return { };
        };

        auto uploadColSliceOn = [&](Compute::Backend& backend, std::string_view name, std::size_t colOffset, std::size_t colCount, DeviceWeight& out) -> std::expected<void, APIError> {
            const auto ref = runner->m_model->findTensor(name);
            if (!ref)
                return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
            const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
            const std::size_t rows = ref->info->dimensionCount >= 2 ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
            const std::size_t qBlk = quantBlockSize(ref->info->type);
            if (qBlk == 0 || (colOffset % qBlk) != 0 || (colCount % qBlk) != 0 || (cols % qBlk) != 0)
                return std::unexpected(runnerError("Unaligned TP column slice: " + std::string(name), "unaligned_tp_slice"));
            const auto srcRowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
            const auto offByteOpt = (colOffset == 0)
                ? std::expected<std::uint64_t, Gguf::ErrorCode> { 0 }
                : Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { colOffset });
            const auto dstRowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { colCount });
            if (!srcRowOpt || !offByteOpt || !dstRowOpt)
                return std::unexpected(runnerError("Invalid column slice byte size", "invalid_tensor"));
            const std::size_t srcRowB = static_cast<std::size_t>(*srcRowOpt);
            const std::size_t offB = static_cast<std::size_t>(*offByteOpt);
            const std::size_t dstRowB = static_cast<std::size_t>(*dstRowOpt);
            std::vector<std::byte> packed(rows * dstRowB);
            for (std::size_t r = 0; r < rows; ++r)
                std::memcpy(packed.data() + r * dstRowB, ref->data.data() + r * srcRowB + offB, dstRowB);
            if (isNativeQuant(ref->info->type)) {
                auto id = uploadBytesOn(backend, packed);
                if (!id)
                    return std::unexpected(id.error());
                out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = colCount };
                return { };
            }
            std::vector<float> tmp(rows * colCount);
            if (!dequantizeRow(packed.data(), ref->info->type, tmp.size(), tmp.data()))
                return std::unexpected(runnerError("Unsupported tensor type during TP col shard", "unsupported_type"));
            auto id = uploadBytesOn(backend, std::as_bytes(std::span(tmp)));
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = rows, .cols = colCount };
            return { };
        };

        // Cyclic head sharding for DeltaNet preserves lvh % localSsmG == lkh identically with zero kernel changes.
        auto uploadDeltaNetQkvGateShardOn = [&](Compute::Backend& backend, std::string_view name, std::size_t rank, DeviceWeight& out) -> std::expected<void, APIError> {
            const auto ref = runner->m_model->findTensor(name);
            if (!ref)
                return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
            const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
            const auto rowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
            if (!rowOpt || !isNativeQuant(ref->info->type))
                return std::unexpected(runnerError("Unsupported DeltaNet qkv_gate type for TP", "unsupported_type"));
            const std::size_t rowB = static_cast<std::size_t>(*rowOpt);
            const std::size_t sd = c.ssmStateSize;
            const std::size_t fullKeyDim = static_cast<std::size_t>(c.ssmGroupCount) * sd;
            const std::size_t fullValDim = static_cast<std::size_t>(c.ssmTimeStepRank) * sd;
            const std::size_t outRows = localConvDim + localValDim;
            std::vector<std::byte> packed(outRows * rowB);
            std::size_t dstR = 0;
            auto copyRows = [&](std::size_t srcStart, std::size_t count) {
                std::memcpy(packed.data() + dstR * rowB, ref->data.data() + srcStart * rowB, count * rowB);
                dstR += count;
            };
            copyRows(rank * localKeyDim, localKeyDim); // Q
            copyRows(fullKeyDim + rank * localKeyDim, localKeyDim); // K
            for (std::size_t rep = 0; rep < ssmRatio; ++rep)
                copyRows(fullKeyDim * 2 + (rep * c.ssmGroupCount + rank * localSsmG) * sd, localKeyDim); // V
            for (std::size_t rep = 0; rep < ssmRatio; ++rep)
                copyRows(fullKeyDim * 2 + fullValDim + (rep * c.ssmGroupCount + rank * localSsmG) * sd, localKeyDim); // Z
            auto id = uploadBytesOn(backend, packed);
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = outRows, .cols = cols };
            return { };
        };

        auto uploadDeltaNetBetaAlphaShardOn = [&](Compute::Backend& backend, std::string_view name, std::size_t rank, DeviceWeight& out) -> std::expected<void, APIError> {
            const auto ref = runner->m_model->findTensor(name);
            if (!ref)
                return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
            const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
            const auto rowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
            if (!rowOpt || !isNativeQuant(ref->info->type))
                return std::unexpected(runnerError("Unsupported DeltaNet beta_alpha type for TP", "unsupported_type"));
            const std::size_t rowB = static_cast<std::size_t>(*rowOpt);
            std::vector<std::byte> packed(localSsmV * 2 * rowB);
            std::size_t dstR = 0;
            for (std::size_t rep = 0; rep < ssmRatio; ++rep) {
                std::memcpy(packed.data() + dstR * rowB, ref->data.data() + (rep * c.ssmGroupCount + rank * localSsmG) * rowB, localSsmG * rowB);
                dstR += localSsmG;
            }
            for (std::size_t rep = 0; rep < ssmRatio; ++rep) {
                std::memcpy(packed.data() + dstR * rowB, ref->data.data() + (c.ssmTimeStepRank + rep * c.ssmGroupCount + rank * localSsmG) * rowB, localSsmG * rowB);
                dstR += localSsmG;
            }
            auto id = uploadBytesOn(backend, packed);
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = localSsmV * 2, .cols = cols };
            return { };
        };

        auto uploadDeltaNetConv1dShardOn = [&](Compute::Backend& backend, std::string_view name, std::size_t rank, DeviceWeight& out) -> std::expected<void, APIError> {
            std::vector<float> full;
            if (auto ok = loadHostF32(name, full); !ok)
                return std::unexpected(ok.error());
            const std::size_t k = c.ssmConvKernel;
            const std::size_t sd = c.ssmStateSize;
            const std::size_t fullKeyDim = static_cast<std::size_t>(c.ssmGroupCount) * sd;
            std::vector<float> packed(localConvDim * k);
            std::size_t dstC = 0;
            auto copyCh = [&](std::size_t srcC, std::size_t count) {
                std::memcpy(packed.data() + dstC * k, full.data() + srcC * k, count * k * sizeof(float));
                dstC += count;
            };
            copyCh(rank * localKeyDim, localKeyDim);
            copyCh(fullKeyDim + rank * localKeyDim, localKeyDim);
            for (std::size_t rep = 0; rep < ssmRatio; ++rep)
                copyCh(fullKeyDim * 2 + (rep * c.ssmGroupCount + rank * localSsmG) * sd, localKeyDim);
            auto id = uploadBytesOn(backend, std::as_bytes(std::span(packed)));
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = localConvDim, .cols = k };
            return { };
        };

        auto uploadDeltaNetVecShardOn = [&](Compute::Backend& backend, std::string_view name, std::size_t rank, DeviceWeight& out) -> std::expected<void, APIError> {
            std::vector<float> full;
            if (auto ok = loadHostF32(name, full); !ok)
                return std::unexpected(ok.error());
            std::vector<float> packed(localSsmV);
            std::size_t dstI = 0;
            for (std::size_t rep = 0; rep < ssmRatio; ++rep) {
                std::memcpy(packed.data() + dstI, full.data() + rep * c.ssmGroupCount + rank * localSsmG, localSsmG * sizeof(float));
                dstI += localSsmG;
            }
            auto id = uploadBytesOn(backend, std::as_bytes(std::span(packed)));
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = 1, .cols = localSsmV };
            return { };
        };

        auto uploadDeltaNetSsmOutShardOn = [&](Compute::Backend& backend, std::string_view name, std::size_t rank, DeviceWeight& out) -> std::expected<void, APIError> {
            const auto ref = runner->m_model->findTensor(name);
            if (!ref)
                return std::unexpected(runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
            const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
            const std::size_t rows = static_cast<std::size_t>(ref->info->dimensions[1]);
            const std::size_t qBlk = quantBlockSize(ref->info->type);
            if (qBlk == 0 || (localKeyDim % qBlk) != 0 || (cols % qBlk) != 0 || !isNativeQuant(ref->info->type))
                return std::unexpected(runnerError("Unaligned DeltaNet ssm_out for TP", "unaligned_tp_slice"));
            const auto srcRowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
            const auto segOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { localKeyDim });
            if (!srcRowOpt || !segOpt)
                return std::unexpected(runnerError("Invalid ssm_out byte size for TP", "invalid_tensor"));
            const std::size_t srcRowB = static_cast<std::size_t>(*srcRowOpt);
            const std::size_t segB = static_cast<std::size_t>(*segOpt);
            const std::size_t dstRowB = segB * ssmRatio;
            std::vector<std::byte> packed(rows * dstRowB);
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t rep = 0; rep < ssmRatio; ++rep) {
                    const std::size_t colOff = (rep * c.ssmGroupCount + rank * localSsmG) * c.ssmStateSize;
                    const std::size_t offB = (colOff == 0)
                        ? 0
                        : static_cast<std::size_t>(*Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { colOff }));
                    std::memcpy(packed.data() + r * dstRowB + rep * segB, ref->data.data() + r * srcRowB + offB, segB);
                }
            }
            auto id = uploadBytesOn(backend, packed);
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = localValDim };
            return { };
        };

        auto uploadMoe3DRowShardOn = [&](Compute::Backend& backend, const Gguf::TensorRef& ref, std::size_t rowOffset, std::size_t rowCount, Compute::BufferId& outId) -> std::expected<void, APIError> {
            const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
            const std::size_t fullRows = static_cast<std::size_t>(ref.info->dimensions[1]);
            const std::size_t nExp = static_cast<std::size_t>(ref.info->dimensions[2]);
            const auto rowOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
            if (!rowOpt)
                return std::unexpected(runnerError("Invalid MoE 3D row size", "invalid_tensor"));
            const std::size_t rowB = static_cast<std::size_t>(*rowOpt);
            const std::size_t srcExpB = fullRows * rowB;
            const std::size_t dstExpB = rowCount * rowB;
            std::vector<std::byte> packed(nExp * dstExpB);
            for (std::size_t e = 0; e < nExp; ++e)
                std::memcpy(packed.data() + e * dstExpB, ref.data.data() + e * srcExpB + rowOffset * rowB, dstExpB);
            auto id = uploadBytesOn(backend, packed);
            if (!id)
                return std::unexpected(id.error());
            outId = *id;
            return { };
        };

        auto uploadMoe3DColShardOn = [&](Compute::Backend& backend, const Gguf::TensorRef& ref, std::size_t colOffset, std::size_t colCount, Compute::BufferId& outId) -> std::expected<void, APIError> {
            const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
            const std::size_t rows = static_cast<std::size_t>(ref.info->dimensions[1]);
            const std::size_t nExp = static_cast<std::size_t>(ref.info->dimensions[2]);
            const std::size_t qBlk = quantBlockSize(ref.info->type);
            if (qBlk == 0 || (colOffset % qBlk) != 0 || (colCount % qBlk) != 0 || (cols % qBlk) != 0)
                return std::unexpected(runnerError("Unaligned MoE down_exps column shard for TP", "unaligned_tp_slice"));
            const auto srcRowOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
            const auto offOpt = (colOffset == 0)
                ? std::expected<std::uint64_t, Gguf::ErrorCode> { 0 }
                : Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { colOffset });
            const auto dstRowOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { colCount });
            if (!srcRowOpt || !offOpt || !dstRowOpt)
                return std::unexpected(runnerError("Invalid MoE 3D column size", "invalid_tensor"));
            const std::size_t srcRowB = static_cast<std::size_t>(*srcRowOpt);
            const std::size_t offB = static_cast<std::size_t>(*offOpt);
            const std::size_t dstRowB = static_cast<std::size_t>(*dstRowOpt);
            const std::size_t totalRows = nExp * rows;
            std::vector<std::byte> packed(totalRows * dstRowB);
            for (std::size_t r = 0; r < totalRows; ++r)
                std::memcpy(packed.data() + r * dstRowB, ref.data.data() + r * srcRowB + offB, dstRowB);
            auto id = uploadBytesOn(backend, packed);
            if (!id)
                return std::unexpected(id.error());
            outId = *id;
            return { };
        };

        runner->m_tensorParallel = true;
        runner->m_tpSize = tp;
        runner->m_tpLocalQHeads = localQHeads;
        runner->m_tpLocalKVHeads = localKVHeads;
        runner->m_tpLocalSsmG = localSsmG;
        runner->m_tpLocalSsmV = localSsmV;
        runner->m_tpLocalExpFfn = localFf;
        runner->m_tpLocalShFfn = localShFfn;
        runner->m_outputDeviceIdx = 0;

        if (auto ok = bindHost("token_embd.weight", runner->m_tokEmbd, true); !ok)
            return std::unexpected(ok.error());
        const bool hasAnyPle = std::any_of(c.pleLayers.begin(), c.pleLayers.end(), [](bool v) { return v; });
        const std::size_t pleTotalDim = static_cast<std::size_t>(c.pleHeadOffsets.size()) * c.pleEmbedDim;
        if (hasAnyPle) {
            if (auto ok = bindHost("per_layer_token_embd.weight", runner->m_pleTable, true); !ok)
                return std::unexpected(ok.error());
        }

        // Load replicated output HC + row-sharded LM head across all TP ranks.
        if (auto ok = loadHostF32("output_hc_norm.weight", runner->m_outputHcNorm); !ok)
            return std::unexpected(ok.error());
        runner->m_outputHcNormElems = runner->m_outputHcNorm.size();
        runner->m_outputHcNormShards.assign(tp, Compute::invalidBufferId);
        runner->m_outputHcDownShards.resize(tp);
        runner->m_outputHcUpShards.resize(tp);
        runner->m_lmHeadShards.resize(tp);
        runner->m_lmHeadRowOffsets.resize(tp);
        const std::string_view lmHeadName = hasOutputWeight ? "output.weight" : "token_embd.weight";
        const std::size_t baseVocab = c.vocabSize / tp;
        const std::size_t remVocab = c.vocabSize % tp;
        std::size_t vOff = 0;
        for (std::size_t r = 0; r < tp; ++r) {
            auto& devB = *runner->m_devices[r].backend;
            const std::size_t vCount = baseVocab + (r < remVocab ? 1 : 0);
            runner->m_lmHeadRowOffsets[r] = vOff;
            if (!uploadF32VecOn(devB, runner->m_outputHcNorm, runner->m_outputHcNormShards[r]))
                return std::unexpected(runnerError("Failed to upload TP output_hc_norm", "upload_failed"));
            if (auto ok = uploadDeviceOn(devB, "output_hc_down.weight", runner->m_outputHcDownShards[r]); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, "output_hc_up.weight", runner->m_outputHcUpShards[r]); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadRowSliceOn(devB, lmHeadName, vOff, vCount, runner->m_lmHeadShards[r]); !ok)
                return std::unexpected(ok.error());
            vOff += vCount;
        }

        // REQ-008: Compute per-GPU VRAM budget using sysfs freeMemBytes when available.
        std::size_t minGpuBudget = std::numeric_limits<std::size_t>::max();
        bool anyGpu = false;
        for (std::size_t r = 0; r < tp; ++r) {
            const auto& b = *runner->m_devices[r].backend;
            const auto topo = b.deviceTopology();
            if (b.info().kind != Compute::BackendKind::CpuReference && b.deviceGlobalMemBytes() > 0) {
                anyGpu = true;
                constexpr std::size_t safetyGuard = 512ULL * 1024ULL * 1024ULL;
                const std::size_t estScratch = 512ULL * 1024ULL * 1024ULL;
                const std::size_t baseMem = topo.freeMemBytes > 0 ? topo.freeMemBytes : b.deviceGlobalMemBytes();
                const std::size_t reserve = safetyGuard + estScratch;
                const std::size_t avail = baseMem > reserve ? (baseMem - reserve) : 0;
                minGpuBudget = std::min(minGpuBudget, avail);
            }
        }
        std::size_t perRankUsed = outputBytes;
        for (std::uint32_t i = 0; i < c.numLayers; ++i)
            perRankUsed += denseBytes[i];
        const std::size_t targetMoe = options.gpuMoeLayers.has_value()
            ? std::min<std::size_t>(*options.gpuMoeLayers, c.numLayers)
            : (anyGpu ? c.numLayers : 0);

        runner->m_layers.resize(c.numLayers);
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            const std::string pfx = "blk." + std::to_string(i) + ".";
            LayerWeights& l = runner->m_layers[i];
            l.deviceIdx = 0;
            l.isRecurrent = c.recurrentLayers[i];
            l.hasPle = c.pleLayers[i];
            l.shards.resize(tp);

            if (auto ok = loadHostF32(pfx + "hc_attn_norm.weight", l.hcAttnNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(pfx + "hc_ffn_norm.weight", l.hcFfnNorm); !ok)
                return std::unexpected(ok.error());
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

            if (l.hasPle) {
                auto& pleB = *runner->m_devices[0].backend;
                if (auto ok = uploadDeviceOn(pleB, pfx + "ple_key.weight", l.pleKey, true); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(pleB, pfx + "ple_value.weight", l.pleValue, true); !ok)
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

            const std::size_t shardMoeNeed = moeBytes[i] / tp;
            const bool loadMoe = moeSupported[i]
                && runner->m_gpuMoeLayerCount < targetMoe
                && (!anyGpu || options.gpuMoeLayers.has_value() || perRankUsed + shardMoeNeed <= minGpuBudget);

            const auto gRef = loadMoe ? runner->m_model->findTensor(pfx + "ffn_gate_exps.weight") : std::nullopt;
            const auto uRef = loadMoe ? runner->m_model->findTensor(pfx + "ffn_up_exps.weight") : std::nullopt;
            const auto dRef = loadMoe ? runner->m_model->findTensor(pfx + "ffn_down_exps.weight") : std::nullopt;

            for (std::size_t r = 0; r < tp; ++r) {
                LayerShard& sh = l.shards[r];
                sh.deviceIdx = r;
                auto& devB = *runner->m_devices[r].backend;
                ++runner->m_perDeviceLayerCounts[r];

                if (!uploadF32VecOn(devB, l.hcAttnNorm, sh.hcAttnNormDev))
                    return std::unexpected(runnerError("Failed to upload TP hc_attn_norm", "upload_failed"));
                sh.hcAttnNormElems = l.hcAttnNorm.size();
                if (auto ok = uploadDeviceOn(devB, pfx + "hc_attn_down_inject.weight", sh.hcAttnDownInject); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, pfx + "hc_attn_up.weight", sh.hcAttnUp); !ok)
                    return std::unexpected(ok.error());
                if (!uploadF32VecOn(devB, l.hcFfnNorm, sh.hcFfnNormDev))
                    return std::unexpected(runnerError("Failed to upload TP hc_ffn_norm", "upload_failed"));
                sh.hcFfnNormElems = l.hcFfnNorm.size();
                if (auto ok = uploadDeviceOn(devB, pfx + "hc_ffn_down_inject.weight", sh.hcFfnDownInject); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, pfx + "hc_ffn_up.weight", sh.hcFfnUp); !ok)
                    return std::unexpected(ok.error());

                if (l.isRecurrent) {
                    if (auto ok = uploadDeltaNetQkvGateShardOn(devB, pfx + "attn_qkv_gate.weight", r, sh.attnQkvGate); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeltaNetBetaAlphaShardOn(devB, pfx + "ssm_beta_alpha.weight", r, sh.ssmBetaAlpha); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeltaNetConv1dShardOn(devB, pfx + "ssm_conv1d.weight", r, sh.ssmConv1d); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeltaNetVecShardOn(devB, pfx + "ssm_dt.bias", r, sh.ssmDtBias); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeltaNetVecShardOn(devB, pfx + "ssm_a", r, sh.ssmA); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeviceOn(devB, pfx + "ssm_norm.weight", sh.ssmNorm, true); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeltaNetSsmOutShardOn(devB, pfx + "ssm_out.weight", r, sh.ssmOut); !ok)
                        return std::unexpected(ok.error());
                    if (!allocF32On(devB, localConvDim * (c.ssmConvKernel - 1), sh.convState)
                        || !allocF32On(devB, localSsmV * c.ssmStateSize * c.ssmStateSize, sh.ssmState)) {
                        return std::unexpected(runnerError("Failed to allocate TP DeltaNet state buffers", "alloc_failed"));
                    }
                } else {
                    if (auto ok = uploadRowSliceOn(devB, pfx + "attn_q.weight", r * localQDim * 2, localQDim * 2, sh.attnQ); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadRowSliceOn(devB, pfx + "attn_k.weight", r * localKvDim, localKvDim, sh.attnK); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadRowSliceOn(devB, pfx + "attn_v.weight", r * localKvDim, localKvDim, sh.attnV); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadColSliceOn(devB, pfx + "attn_output.weight", r * localQDim, localQDim, sh.attnOutput); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeviceOn(devB, pfx + "attn_q_norm.weight", sh.attnQNorm, true); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadDeviceOn(devB, pfx + "attn_k_norm.weight", sh.attnKNorm, true); !ok)
                        return std::unexpected(ok.error());
                    auto kc = devB.allocate(options.maxContextTokens * localKvRowBytes);
                    auto vc = devB.allocate(options.maxContextTokens * localKvRowBytes);
                    if (!kc || !vc)
                        return std::unexpected(runnerError("Failed to allocate TP KV cache", "alloc_failed"));
                    sh.kCache = *kc;
                    sh.vCache = *vc;
                    const std::uint32_t layerCr = (i < c.indexerCompressRatios.size()) ? c.indexerCompressRatios[i] : c.indexerCompressRatio;
                    if (options.enableQsa && c.indexerHeadCount > 0 && c.indexerKeyLength > 0 && c.indexerTopK > 0 && layerCr > 0
                        && runner->m_model->findTensor(pfx + "indexer.k_proj.weight").has_value()
                        && runner->m_model->findTensor(pfx + "indexer.q_proj.weight").has_value()
                        && runner->m_model->findTensor(pfx + "indexer.k_norm.weight").has_value()
                        && runner->m_model->findTensor(pfx + "indexer.q_norm.weight").has_value()) {
                        if (auto ok = uploadDeviceOn(devB, pfx + "indexer.k_proj.weight", sh.indexKProj, true); !ok)
                            return std::unexpected(ok.error());
                        if (auto ok = uploadDeviceOn(devB, pfx + "indexer.q_proj.weight", sh.indexQProj, true); !ok)
                            return std::unexpected(ok.error());
                        if (auto ok = uploadDeviceOn(devB, pfx + "indexer.k_norm.weight", sh.indexKNorm, true); !ok)
                            return std::unexpected(ok.error());
                        if (auto ok = uploadDeviceOn(devB, pfx + "indexer.q_norm.weight", sh.indexQNorm, true); !ok)
                            return std::unexpected(ok.error());
                        const std::size_t maxPools = options.maxContextTokens / layerCr + 1;
                        auto ringBuf = devB.allocate(16ULL * c.indexerKeyLength * sizeof(float));
                        auto poolBuf = devB.allocate(maxPools * c.indexerKeyLength * sizeof(std::uint16_t));
                        if (!ringBuf || !poolBuf)
                            return std::unexpected(runnerError("Failed to allocate TP QSA indexer caches", "alloc_failed"));
                        sh.idxKRawRing = *ringBuf;
                        sh.idxKPoolCache = *poolBuf;
                        sh.hasQsa = true;
                        l.hasQsa = true;
                        runner->m_qsaActive = true;
                    }
                }

                if (auto ok = uploadRowSliceOn(devB, pfx + "ffn_gate_shexp.weight", r * localShFfn, localShFfn, sh.gateShexp); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadRowSliceOn(devB, pfx + "ffn_up_shexp.weight", r * localShFfn, localShFfn, sh.upShexp); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadColSliceOn(devB, pfx + "ffn_down_shexp.weight", r * localShFfn, localShFfn, sh.downShexp); !ok)
                    return std::unexpected(ok.error());

                if (loadMoe && gRef && uRef && dRef) {
                    if (auto ok = uploadMoe3DRowShardOn(devB, *gRef, r * localFf, localFf, sh.gateExpsDev); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadMoe3DRowShardOn(devB, *uRef, r * localFf, localFf, sh.upExpsDev); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadMoe3DColShardOn(devB, *dRef, r * localFf, localFf, sh.downExpsDev); !ok)
                        return std::unexpected(ok.error());
                    if (!uploadF32VecOn(devB, l.routerWeight, sh.routerWeightDev.id)
                        || !uploadF32VecOn(devB, l.sharedGateWeight, sh.sharedGateWeightDev.id)) {
                        return std::unexpected(runnerError("Failed to upload TP MoE router weights", "upload_failed"));
                    }
                    sh.routerWeightDev.type = Gguf::TensorType::F32;
                    sh.routerWeightDev.rows = c.expertCount;
                    sh.routerWeightDev.cols = c.hiddenDim;
                    sh.sharedGateWeightDev.type = Gguf::TensorType::F32;
                    sh.sharedGateWeightDev.rows = 1;
                    sh.sharedGateWeightDev.cols = c.hiddenDim;
                    sh.moeOnDevice = true;
                }
            }
            if (loadMoe && gRef && uRef && dRef) {
                ++runner->m_gpuMoeLayerCount;
                perRankUsed += shardMoeNeed;
            }
        }

        // Allocate sharded per-device scratch buffers on every TP rank.
        for (std::size_t r = 0; r < tp; ++r) {
            DeviceSlot& slot = runner->m_devices[r];
            auto& devB = *slot.backend;
            const std::size_t vCount = runner->m_lmHeadShards[r].rows;
            if (!allocF32On(devB, hcDim, slot.bufResHc)
                || !allocF32On(devB, hcDim, slot.bufHcIn)
                || !allocF32On(devB, c.hcLowRank + c.hcCount, slot.bufHcLo)
                || !allocF32On(devB, hcDim, slot.bufHcGate)
                || !allocF32On(devB, c.hiddenDim, slot.bufMixed)
                || !allocF32On(devB, c.hiddenDim, slot.bufBlockOut)
                || !allocF32On(devB, c.expertCount, slot.bufRouterLogits)
                || !allocF32On(devB, c.expertUsedCount, slot.bufExpWeights)
                || !allocF32On(devB, 1, slot.bufShGateScalar)
                || !allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * localFf, slot.bufMoeGate)
                || !allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * localFf, slot.bufMoeUp)
                || !allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * c.hiddenDim, slot.bufMoeOut)
                || !allocF32On(devB, localConvDim + localValDim, slot.bufQkvGate)
                || !allocF32On(devB, localConvDim, slot.bufQkv)
                || !allocF32On(devB, localValDim, slot.bufZGate)
                || !allocF32On(devB, localSsmV * 2, slot.bufBetaAlpha)
                || !allocF32On(devB, localSsmV, slot.bufBetaRaw)
                || !allocF32On(devB, localSsmV, slot.bufAlphaRaw)
                || !allocF32On(devB, localConvDim, slot.bufConvOut)
                || !allocF32On(devB, localValDim, slot.bufGdnQ)
                || !allocF32On(devB, localValDim, slot.bufGdnK)
                || !allocF32On(devB, localValDim, slot.bufGdnV)
                || !allocF32On(devB, localSsmV, slot.bufDecay)
                || !allocF32On(devB, localSsmV, slot.bufBeta)
                || !allocF32On(devB, localValDim, slot.bufGdnOut)
                || !allocF32On(devB, localQDim * 2, slot.bufQFull)
                || !allocF32On(devB, localQDim, slot.bufQ)
                || !allocF32On(devB, localQDim, slot.bufQGate)
                || !allocF32On(devB, localKvDim, slot.bufK)
                || !allocF32On(devB, localKvDim, slot.bufV)
                || !allocF32On(devB, localQDim, slot.bufAttnOut)
                || !allocF32On(devB, localShFfn, slot.bufShGate)
                || !allocF32On(devB, localShFfn, slot.bufShUp)
                || !allocF32On(devB, vCount, slot.bufLogits)
                || !allocF32On(devB, 1, slot.bufArgmaxVal)
                || !allocF32On(devB, 256, slot.bufTopKVals)) {
                return std::unexpected(runnerError("Failed to allocate TP device scratch buffers", "alloc_failed"));
            }
            auto expIdsBuf = devB.allocate(static_cast<std::size_t>(c.expertUsedCount) * sizeof(std::uint32_t));
            auto idxBuf = devB.allocate(sizeof(std::uint32_t));
            auto topKIdsBuf = devB.allocate(256 * sizeof(std::uint32_t));
            if (!expIdsBuf || !idxBuf || !topKIdsBuf)
                return std::unexpected(runnerError("Failed to allocate TP index buffers", "alloc_failed"));
            slot.bufExpIds = *expIdsBuf;
            slot.bufArgmaxIdx = *idxBuf;
            slot.bufTopKIds = *topKIdsBuf;
            if (r == 0 && hasAnyPle && pleTotalDim > 0) {
                if (!allocF32On(devB, pleTotalDim, slot.bufPleEmb)
                    || !allocF32On(devB, hcDim, slot.bufPleKey)
                    || !allocF32On(devB, c.hiddenDim, slot.bufPleVal)) {
                    return std::unexpected(runnerError("Failed to allocate TP PLE scratch buffers", "alloc_failed"));
                }
            }
        }

        if (runner->m_qsaActive && c.indexerHeadCount > 0 && c.indexerKeyLength > 0 && c.indexerCompressRatio > 0 && c.indexerTopK > 0) {
            const std::size_t idxDim = c.indexerKeyLength;
            const std::size_t idxHeads = c.indexerHeadCount;
            const std::size_t topPools = c.indexerTopK / c.indexerCompressRatio;
            const std::size_t maxSel = topPools * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
            for (std::size_t r = 0; r < tp; ++r) {
                DeviceSlot& slot = runner->m_devices[r];
                auto& devB = *slot.backend;
                if (!allocF32On(devB, idxDim, slot.bufIdxKRaw)
                    || !allocF32On(devB, idxHeads * idxDim, slot.bufIdxQ)) {
                    return std::unexpected(runnerError("Failed to allocate TP QSA scratch buffers", "alloc_failed"));
                }
                auto si = devB.allocate(maxSel * sizeof(std::uint32_t));
                auto sc = devB.allocate(sizeof(std::uint32_t));
                if (!si || !sc)
                    return std::unexpected(runnerError("Failed to allocate TP QSA index scratch buffers", "alloc_failed"));
                slot.bufQsaSelIdx = *si;
                slot.bufQsaSelCnt = *sc;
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
        runner->m_hTpPartials.assign(tp, std::vector<float>(c.hiddenDim));
        runner->m_hTpPartialsF16.assign(tp, std::vector<std::uint16_t>(c.hiddenDim));
        runner->m_tpResults.assign(tp, std::expected<void, APIError> { });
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

        // Optionally load native Qwen4 NextN/MTP (`blk.<numLayers>`) sharded across TP ranks (REQ-019-01).
        const std::string mtpPfx = "blk." + std::to_string(c.numLayers) + ".";
        const auto mtpGRef = runner->m_model->findTensor(mtpPfx + "ffn_gate_exps.weight");
        const auto mtpURef = runner->m_model->findTensor(mtpPfx + "ffn_up_exps.weight");
        const auto mtpDRef = runner->m_model->findTensor(mtpPfx + "ffn_down_exps.weight");
        const bool mtpMoeSupported = mtpGRef && mtpURef && mtpDRef
            && isGpuMoeSupportedType(mtpGRef->info->type)
            && isGpuMoeSupportedType(mtpURef->info->type)
            && isGpuMoeSupportedType(mtpDRef->info->type);
        const std::size_t mtpShardMoeNeed = mtpMoeSupported
            ? ((mtpGRef->data.size() + mtpURef->data.size() + mtpDRef->data.size()) / tp)
            : 0;
        // TP mode requires device-resident MoE shards; skip MTP cleanly if VRAM cannot fit blk.40 experts.
        const bool loadMtpMoe = mtpMoeSupported
            && (!anyGpu || perRankUsed + mtpShardMoeNeed <= minGpuBudget);
        if (!options.dflashModelPath.empty())
            return std::unexpected(runnerError("DFlash2 is not supported in tensor-parallel mode", "unsupported_mode"));
        const bool hasMtpTensors = options.enableMtp && options.dflashModelPath.empty() && c.numMtpLayers >= 1 && loadMtpMoe
            && runner->m_model->findTensor(mtpPfx + "nextn.enorm.weight").has_value()
            && runner->m_model->findTensor(mtpPfx + "nextn.hnorm.weight").has_value()
            && runner->m_model->findTensor(mtpPfx + "nextn.eh_proj.weight").has_value()
            && runner->m_model->findTensor(mtpPfx + "nextn.hc_head_norm.weight").has_value()
            && runner->m_model->findTensor(mtpPfx + "nextn.hc_head_down.weight").has_value()
            && runner->m_model->findTensor(mtpPfx + "nextn.hc_head_up.weight").has_value()
            && runner->m_model->findTensor(mtpPfx + "attn_q.weight").has_value()
            && runner->m_model->findTensor(mtpPfx + "ffn_gate_exps.weight").has_value();
        if (hasMtpTensors) {
            MtpBlock mtp;
            std::vector<float> eNormHost, hNormHost, hcHeadNormHost;
            if (auto ok = loadHostF32(mtpPfx + "nextn.enorm.weight", eNormHost); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(mtpPfx + "nextn.hnorm.weight", hNormHost); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(mtpPfx + "nextn.hc_head_norm.weight", hcHeadNormHost); !ok)
                return std::unexpected(ok.error());
            mtp.eNormElems = eNormHost.size();
            mtp.hNormElems = hNormHost.size();
            mtp.hcHeadNormElems = hcHeadNormHost.size();
            mtp.eNormShards.assign(tp, Compute::invalidBufferId);
            mtp.hNormShards.assign(tp, Compute::invalidBufferId);
            mtp.ehProjShards.resize(tp);
            mtp.hcHeadNormShards.assign(tp, Compute::invalidBufferId);
            mtp.hcHeadDownShards.resize(tp);
            mtp.hcHeadUpShards.resize(tp);
            mtp.layer.deviceIdx = 0;
            mtp.layer.isRecurrent = false;
            mtp.layer.hasPle = false;
            mtp.layer.shards.resize(tp);

            if (auto ok = loadHostF32(mtpPfx + "hc_attn_norm.weight", mtp.layer.hcAttnNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(mtpPfx + "hc_ffn_norm.weight", mtp.layer.hcFfnNorm); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(mtpPfx + "ffn_gate_inp.weight", mtp.layer.routerWeight); !ok)
                return std::unexpected(ok.error());
            if (auto ok = loadHostF32(mtpPfx + "ffn_gate_inp_shexp.weight", mtp.layer.sharedGateWeight); !ok)
                return std::unexpected(ok.error());
            if (auto ok = bindHost(mtpPfx + "ffn_gate_exps.weight", mtp.layer.gateExps, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = bindHost(mtpPfx + "ffn_up_exps.weight", mtp.layer.upExps, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = bindHost(mtpPfx + "ffn_down_exps.weight", mtp.layer.downExps, true); !ok)
                return std::unexpected(ok.error());

            const auto& gRef = mtpGRef;
            const auto& uRef = mtpURef;
            const auto& dRef = mtpDRef;

            for (std::size_t r = 0; r < tp; ++r) {
                auto& devB = *runner->m_devices[r].backend;
                if (!uploadF32VecOn(devB, eNormHost, mtp.eNormShards[r])
                    || !uploadF32VecOn(devB, hNormHost, mtp.hNormShards[r])
                    || !uploadF32VecOn(devB, hcHeadNormHost, mtp.hcHeadNormShards[r])) {
                    return std::unexpected(runnerError("Failed to upload TP MTP norm weights", "upload_failed"));
                }
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "nextn.eh_proj.weight", mtp.ehProjShards[r]); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "nextn.hc_head_down.weight", mtp.hcHeadDownShards[r]); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "nextn.hc_head_up.weight", mtp.hcHeadUpShards[r]); !ok)
                    return std::unexpected(ok.error());

                LayerShard& sh = mtp.layer.shards[r];
                sh.deviceIdx = r;
                if (!uploadF32VecOn(devB, mtp.layer.hcAttnNorm, sh.hcAttnNormDev))
                    return std::unexpected(runnerError("Failed to upload TP MTP hc_attn_norm", "upload_failed"));
                sh.hcAttnNormElems = mtp.layer.hcAttnNorm.size();
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "hc_attn_down_inject.weight", sh.hcAttnDownInject); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "hc_attn_up.weight", sh.hcAttnUp); !ok)
                    return std::unexpected(ok.error());
                if (!uploadF32VecOn(devB, mtp.layer.hcFfnNorm, sh.hcFfnNormDev))
                    return std::unexpected(runnerError("Failed to upload TP MTP hc_ffn_norm", "upload_failed"));
                sh.hcFfnNormElems = mtp.layer.hcFfnNorm.size();
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "hc_ffn_down_inject.weight", sh.hcFfnDownInject); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "hc_ffn_up.weight", sh.hcFfnUp); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadRowSliceOn(devB, mtpPfx + "attn_q.weight", r * localQDim * 2, localQDim * 2, sh.attnQ); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadRowSliceOn(devB, mtpPfx + "attn_k.weight", r * localKvDim, localKvDim, sh.attnK); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadRowSliceOn(devB, mtpPfx + "attn_v.weight", r * localKvDim, localKvDim, sh.attnV); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadColSliceOn(devB, mtpPfx + "attn_output.weight", r * localQDim, localQDim, sh.attnOutput); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "attn_q_norm.weight", sh.attnQNorm, true); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, mtpPfx + "attn_k_norm.weight", sh.attnKNorm, true); !ok)
                    return std::unexpected(ok.error());
                auto kc = devB.allocate(options.maxContextTokens * localKvRowBytes);
                auto vc = devB.allocate(options.maxContextTokens * localKvRowBytes);
                if (!kc || !vc)
                    return std::unexpected(runnerError("Failed to allocate TP MTP KV cache", "alloc_failed"));
                sh.kCache = *kc;
                sh.vCache = *vc;
                if (auto ok = uploadRowSliceOn(devB, mtpPfx + "ffn_gate_shexp.weight", r * localShFfn, localShFfn, sh.gateShexp); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadRowSliceOn(devB, mtpPfx + "ffn_up_shexp.weight", r * localShFfn, localShFfn, sh.upShexp); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadColSliceOn(devB, mtpPfx + "ffn_down_shexp.weight", r * localShFfn, localShFfn, sh.downShexp); !ok)
                    return std::unexpected(ok.error());
                if (loadMtpMoe && gRef && uRef && dRef) {
                    if (auto ok = uploadMoe3DRowShardOn(devB, *gRef, r * localFf, localFf, sh.gateExpsDev); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadMoe3DRowShardOn(devB, *uRef, r * localFf, localFf, sh.upExpsDev); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = uploadMoe3DColShardOn(devB, *dRef, r * localFf, localFf, sh.downExpsDev); !ok)
                        return std::unexpected(ok.error());
                    if (!uploadF32VecOn(devB, mtp.layer.routerWeight, sh.routerWeightDev.id)
                        || !uploadF32VecOn(devB, mtp.layer.sharedGateWeight, sh.sharedGateWeightDev.id)) {
                        return std::unexpected(runnerError("Failed to upload TP MTP router weights", "upload_failed"));
                    }
                    sh.routerWeightDev = DeviceWeight { .id = sh.routerWeightDev.id, .type = Gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
                    sh.sharedGateWeightDev = DeviceWeight { .id = sh.sharedGateWeightDev.id, .type = Gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
                    sh.moeOnDevice = true;
                }
                DeviceSlot& slot = runner->m_devices[r];
                if (!allocF32On(devB, hcDim, slot.bufMtpLastHidden)
                    || !allocF32On(devB, hcDim, slot.bufMtpChainHidden)
                    || !allocF32On(devB, kMaxSpecBatch * hcDim, slot.bufMtpBatchH)
                    || !allocF32On(devB, c.hiddenDim, slot.bufMtpENorm)
                    || !allocF32On(devB, hcDim * 2, slot.bufMtpEhIn)) {
                    return std::unexpected(runnerError("Failed to allocate TP MTP scratch buffers", "alloc_failed"));
                }
            }
            runner->m_mtp = std::move(mtp);
            runner->m_mtpActive = true;
        }

        // Spawn persistent spin-yield workers for TP ranks 1..N-1 (main thread drives rank 0).
        runner->m_tpWorkers.reserve(tp - 1);
        for (std::size_t r = 1; r < tp; ++r) {
            runner->m_tpWorkers.emplace_back([raw = runner.get(), r]() {
                std::uint64_t seen = 0;
                for (;;) {
                    while (!raw->m_tpStop.load(std::memory_order_acquire)
                        && raw->m_tpGen.load(std::memory_order_acquire) == seen) {
                        std::this_thread::yield();
                    }
                    if (raw->m_tpStop.load(std::memory_order_acquire))
                        return;
                    seen = raw->m_tpGen.load(std::memory_order_acquire);
                    raw->m_tpResults[r] = (*raw->m_tpTask)(r);
                    raw->m_tpPending.fetch_sub(1, std::memory_order_release);
                }
            });
        }
        return runner;
    }

    // REQ-008: Exact free-VRAM accounting using sysfs mem_info_vram_* when available,
    // subtracting KV/state, prefill/spec scratch, and a 512 MiB safety guard.
    std::vector<std::size_t> budget(numDevices, 0);
    std::size_t totalBudget = 0;
    const std::size_t estKvBytesPerLayer = Compute::kvCacheRowBytes(options.kvCacheType, static_cast<std::size_t>(c.numKVHeads) * c.headDim)
        * std::min<std::size_t>(options.maxContextTokens, 8192) * 2ULL;
    const std::size_t estQsaLayers = [&]() noexcept {
        std::size_t q = 0;
        for (bool rec : c.recurrentLayers) {
            if (!rec)
                ++q;
        }
        return q;
    }();
    const std::size_t estRecLayers = c.numLayers - estQsaLayers;
    const std::size_t estKvTotal = estQsaLayers * estKvBytesPerLayer;
    const std::size_t estStateTotal = estRecLayers * (2ULL * 1024ULL * 1024ULL);
    const std::size_t estScratchPerGpu = 512ULL * 1024ULL * 1024ULL;
    const std::size_t estSafetyGuard = 512ULL * 1024ULL * 1024ULL;
    for (std::size_t d = 0; d < numDevices; ++d) {
        const auto& b = *runner->m_devices[d].backend;
        const auto topo = b.deviceTopology();
        const std::size_t totalGlobalMem = b.deviceGlobalMemBytes();
        const bool isGpu = (b.info().kind != Compute::BackendKind::CpuReference);
        if (isGpu && totalGlobalMem > 0) {
            const std::size_t baseFree = topo.freeMemBytes > 0
                ? topo.freeMemBytes
                : (totalGlobalMem > (d == 0 && numDevices > 1 ? 2600ULL * 1024ULL * 1024ULL : 0ULL)
                          ? totalGlobalMem - (d == 0 && numDevices > 1 ? 2600ULL * 1024ULL * 1024ULL : 0ULL)
                          : 0ULL);
            const std::size_t estKvShare = (estKvTotal + estStateTotal) / numDevices;
            const std::size_t reserve = estKvShare + estScratchPerGpu + estSafetyGuard;
            budget[d] = baseFree > reserve ? (baseFree - reserve) : 0;
            totalBudget += budget[d];
        }
    }

    std::size_t targetGpuMoeLayers = 0;
    if (options.gpuMoeLayers.has_value())
        targetGpuMoeLayers = std::min<std::size_t>(*options.gpuMoeLayers, c.numLayers);
    else if (totalBudget > 0)
        targetGpuMoeLayers = c.numLayers;

    const bool explicitMoeCount = options.gpuMoeLayers.has_value();
    const auto placement = planPipelineLayerPlacement(
        budget, denseBytes, moeBytes, moeSupported, outputBytes, targetGpuMoeLayers, explicitMoeCount);
    const std::vector<std::size_t>& layerDevice = placement.layerDevice;
    const std::vector<bool>& wantMoeOnDevice = placement.wantMoeOnDevice;
    runner->m_outputDeviceIdx = placement.outputDeviceIdx;

    // Load host embeddings and output-device model-level tensors.
    if (auto ok = bindHost("token_embd.weight", runner->m_tokEmbd, true); !ok)
        return std::unexpected(ok.error());
    auto& outBackend = *runner->m_devices[runner->m_outputDeviceIdx].backend;
    if (auto ok = loadHostF32("output_hc_norm.weight", runner->m_outputHcNorm); !ok)
        return std::unexpected(ok.error());
    if (!uploadF32VecOn(outBackend, runner->m_outputHcNorm, runner->m_outputHcNormDev))
        return std::unexpected(runnerError("Failed to upload output_hc_norm.weight", "upload_failed"));
    runner->m_outputHcNormElems = runner->m_outputHcNorm.size();
    if (auto ok = uploadDeviceOn(outBackend, "output_hc_down.weight", runner->m_outputHcDown); !ok)
        return std::unexpected(ok.error());
    if (auto ok = uploadDeviceOn(outBackend, "output_hc_up.weight", runner->m_outputHcUp); !ok)
        return std::unexpected(ok.error());
    if (hasOutputWeight) {
        if (auto ok = uploadDeviceOn(outBackend, "output.weight", runner->m_lmHead); !ok)
            return std::unexpected(ok.error());
    } else if (auto ok = uploadDeviceOn(outBackend, "token_embd.weight", runner->m_lmHead); !ok) {
        return std::unexpected(ok.error());
    }

    const bool hasAnyPle = std::any_of(c.pleLayers.begin(), c.pleLayers.end(), [](bool v) { return v; });
    const std::size_t pleTotalDim = static_cast<std::size_t>(c.pleHeadOffsets.size()) * c.pleEmbedDim;
    if (hasAnyPle) {
        if (auto ok = bindHost("per_layer_token_embd.weight", runner->m_pleTable, true); !ok)
            return std::unexpected(ok.error());
    }

    std::vector<bool> deviceHasPle(numDevices, false);
    runner->m_layers.resize(c.numLayers);
    for (std::uint32_t i = 0; i < c.numLayers; ++i) {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        LayerWeights& l = runner->m_layers[i];
        l.deviceIdx = layerDevice[i];
        l.isRecurrent = c.recurrentLayers[i];
        l.hasPle = c.pleLayers[i];
        if (l.hasPle)
            deviceHasPle[l.deviceIdx] = true;
        ++runner->m_perDeviceLayerCounts[l.deviceIdx];
        auto& devB = *runner->m_devices[l.deviceIdx].backend;

        if (auto ok = loadHostF32(pfx + "hc_attn_norm.weight", l.hcAttnNorm); !ok)
            return std::unexpected(ok.error());
        if (!uploadF32VecOn(devB, l.hcAttnNorm, l.hcAttnNormDev))
            return std::unexpected(runnerError("Failed to upload hc_attn_norm.weight", "upload_failed"));
        l.hcAttnNormElems = l.hcAttnNorm.size();
        if (auto ok = uploadDeviceOn(devB, pfx + "hc_attn_down_inject.weight", l.hcAttnDownInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(devB, pfx + "hc_attn_up.weight", l.hcAttnUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = loadHostF32(pfx + "hc_ffn_norm.weight", l.hcFfnNorm); !ok)
            return std::unexpected(ok.error());
        if (!uploadF32VecOn(devB, l.hcFfnNorm, l.hcFfnNormDev))
            return std::unexpected(runnerError("Failed to upload hc_ffn_norm.weight", "upload_failed"));
        l.hcFfnNormElems = l.hcFfnNorm.size();
        if (auto ok = uploadDeviceOn(devB, pfx + "hc_ffn_down_inject.weight", l.hcFfnDownInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(devB, pfx + "hc_ffn_up.weight", l.hcFfnUp); !ok)
            return std::unexpected(ok.error());

        if (l.hasPle) {
            if (auto ok = uploadDeviceOn(devB, pfx + "ple_key.weight", l.pleKey, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "ple_value.weight", l.pleValue, true); !ok)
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
            l.pleHistLen = histLen;
            l.pleRingHead = 0;
            l.pleConvHistory.assign(histLen * hcDim, 0.0F);
            if (!uploadF32VecOn(devB, l.pleNormKey, l.pleNormKeyDev)
                || !uploadF32VecOn(devB, l.pleNormQuery, l.pleNormQueryDev)
                || !uploadF32VecOn(devB, l.pleNormConv, l.pleNormConvDev)
                || !uploadF32VecOn(devB, l.pleConv1d, l.pleConv1dDev)
                || !uploadF32VecOn(devB, l.pleConvHistory, l.pleConvRingDev)) {
                return std::unexpected(runnerError("Failed to upload on-device PLE tensors", "upload_failed"));
            }
            l.pleRingOnDevice = true;
        }

        if (l.isRecurrent) {
            if (auto ok = uploadDeviceOn(devB, pfx + "attn_qkv_gate.weight", l.attnQkvGate); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "ssm_beta_alpha.weight", l.ssmBetaAlpha); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "ssm_conv1d.weight", l.ssmConv1d, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "ssm_dt.bias", l.ssmDtBias, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "ssm_a", l.ssmA, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "ssm_norm.weight", l.ssmNorm, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "ssm_out.weight", l.ssmOut); !ok)
                return std::unexpected(ok.error());
            if (!allocF32On(devB, convDim * (c.ssmConvKernel - 1), l.convState)
                || !allocF32On(devB, static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize, l.ssmState)) {
                return std::unexpected(runnerError("Failed to allocate DeltaNet state buffers", "alloc_failed"));
            }
        } else {
            if (auto ok = uploadDeviceOn(devB, pfx + "attn_q.weight", l.attnQ); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "attn_k.weight", l.attnK); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "attn_v.weight", l.attnV); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "attn_output.weight", l.attnOutput); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "attn_q_norm.weight", l.attnQNorm, true); !ok)
                return std::unexpected(ok.error());
            if (auto ok = uploadDeviceOn(devB, pfx + "attn_k_norm.weight", l.attnKNorm, true); !ok)
                return std::unexpected(ok.error());
            const std::size_t growStep = std::max<std::size_t>(1, options.kvGrowStep);
            const std::size_t initKvCap = options.kvGrow
                ? std::min<std::size_t>(options.maxContextTokens, growStep)
                : options.maxContextTokens;
            auto kc = devB.allocate(initKvCap * kvRowBytes);
            auto vc = devB.allocate(initKvCap * kvRowBytes);
            if (!kc || !vc)
                return std::unexpected(runnerError("Failed to allocate KV cache", "alloc_failed"));
            l.kCache = *kc;
            l.vCache = *vc;
            l.kvCapacity = initKvCap;
            l.kvInHost = false;
            const std::uint32_t layerCr = (i < c.indexerCompressRatios.size()) ? c.indexerCompressRatios[i] : c.indexerCompressRatio;
            if (options.enableQsa && c.indexerHeadCount > 0 && c.indexerKeyLength > 0 && c.indexerTopK > 0 && layerCr > 0
                && runner->m_model->findTensor(pfx + "indexer.k_proj.weight").has_value()
                && runner->m_model->findTensor(pfx + "indexer.q_proj.weight").has_value()
                && runner->m_model->findTensor(pfx + "indexer.k_norm.weight").has_value()
                && runner->m_model->findTensor(pfx + "indexer.q_norm.weight").has_value()) {
                if (auto ok = uploadDeviceOn(devB, pfx + "indexer.k_proj.weight", l.indexKProj, true); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, pfx + "indexer.q_proj.weight", l.indexQProj, true); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, pfx + "indexer.k_norm.weight", l.indexKNorm, true); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = uploadDeviceOn(devB, pfx + "indexer.q_norm.weight", l.indexQNorm, true); !ok)
                    return std::unexpected(ok.error());
                const std::size_t maxPools = options.maxContextTokens / layerCr + 1;
                auto ringBuf = devB.allocate(16ULL * c.indexerKeyLength * sizeof(float));
                auto poolBuf = devB.allocate(maxPools * c.indexerKeyLength * sizeof(std::uint16_t));
                if (!ringBuf || !poolBuf)
                    return std::unexpected(runnerError("Failed to allocate QSA indexer caches", "alloc_failed"));
                l.idxKRawRing = *ringBuf;
                l.idxKPoolCache = *poolBuf;
                l.hasQsa = true;
                runner->m_qsaActive = true;
            }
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
        if (auto ok = uploadDeviceOn(devB, pfx + "ffn_gate_shexp.weight", l.gateShexp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(devB, pfx + "ffn_up_shexp.weight", l.upShexp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(devB, pfx + "ffn_down_shexp.weight", l.downShexp); !ok)
            return std::unexpected(ok.error());

        if (wantMoeOnDevice[i]) {
            const auto gRef = runner->m_model->findTensor(pfx + "ffn_gate_exps.weight");
            const auto uRef = runner->m_model->findTensor(pfx + "ffn_up_exps.weight");
            const auto dRef = runner->m_model->findTensor(pfx + "ffn_down_exps.weight");
            if (!gRef || !uRef || !dRef)
                continue;
            auto gId = devB.allocate(gRef->data.size());
            auto uId = devB.allocate(uRef->data.size());
            auto dId = devB.allocate(dRef->data.size());
            if (!gId || !uId || !dId) {
                if (gId)
                    (void)devB.free(*gId);
                if (uId)
                    (void)devB.free(*uId);
                if (dId)
                    (void)devB.free(*dId);
                if (!explicitMoeCount)
                    continue;
                return std::unexpected(runnerError("Failed to allocate GPU MoE layer tensors", "alloc_failed"));
            }
            if (!devB.upload(*gId, gRef->data)
                || !devB.upload(*uId, uRef->data)
                || !devB.upload(*dId, dRef->data)
                || !uploadF32VecOn(devB, l.routerWeight, l.routerWeightDev.id)
                || !uploadF32VecOn(devB, l.sharedGateWeight, l.sharedGateWeightDev.id)) {
                (void)devB.free(*gId);
                (void)devB.free(*uId);
                (void)devB.free(*dId);
                if (l.routerWeightDev.id != Compute::invalidBufferId) {
                    (void)devB.free(l.routerWeightDev.id);
                    l.routerWeightDev.id = Compute::invalidBufferId;
                }
                if (!explicitMoeCount)
                    continue;
                return std::unexpected(runnerError("Failed to upload GPU MoE layer tensors", "upload_failed"));
            }
            l.gateExpsDev = *gId;
            l.upExpsDev = *uId;
            l.downExpsDev = *dId;
            l.routerWeightDev.type = Gguf::TensorType::F32;
            l.routerWeightDev.rows = c.expertCount;
            l.routerWeightDev.cols = c.hiddenDim;
            l.sharedGateWeightDev.type = Gguf::TensorType::F32;
            l.sharedGateWeightDev.rows = 1;
            l.sharedGateWeightDev.cols = c.hiddenDim;
            l.vramExpertCount = c.expertCount;
            l.coldExpertCount = 0;
            l.moeOnDevice = true;
            ++runner->m_gpuMoeLayerCount;
        } else if (moeSupported[i] && devB.info().kind != Compute::BackendKind::CpuReference) {
            // REQ-008, REQ-019-01: PinnedHostZeroCopy fallback for overflow trunk layers eliminates
            // stop-the-world CPU fallback while keeping PCIe reads limited to active experts.
            const auto gRef = runner->m_model->findTensor(pfx + "ffn_gate_exps.weight");
            const auto uRef = runner->m_model->findTensor(pfx + "ffn_up_exps.weight");
            const auto dRef = runner->m_model->findTensor(pfx + "ffn_down_exps.weight");
            if (gRef && uRef && dRef) {
                auto gId = devB.allocateTiered(gRef->data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
                auto uId = devB.allocateTiered(uRef->data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
                auto dId = devB.allocateTiered(dRef->data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
                std::vector<std::int32_t> remapHost(c.expertCount, 0);
                for (std::uint32_t e = 0; e < c.expertCount; ++e)
                    remapHost[e] = -static_cast<std::int32_t>(e) - 1;
                auto rmId = devB.allocate(remapHost.size() * sizeof(std::int32_t));
                if (gId && uId && dId && rmId
                    && devB.upload(*gId, gRef->data)
                    && devB.upload(*uId, uRef->data)
                    && devB.upload(*dId, dRef->data)
                    && devB.upload(*rmId, std::as_bytes(std::span(remapHost)))
                    && uploadF32VecOn(devB, l.routerWeight, l.routerWeightDev.id)
                    && uploadF32VecOn(devB, l.sharedGateWeight, l.sharedGateWeightDev.id)) {
                    l.gateExpsDev = *gId;
                    l.upExpsDev = *uId;
                    l.downExpsDev = *dId;
                    l.gateExpsHost = *gId;
                    l.upExpsHost = *uId;
                    l.downExpsHost = *dId;
                    l.expertRemapDev = *rmId;
                    l.vramExpertCount = 0;
                    l.coldExpertCount = c.expertCount;
                    l.routerWeightDev = DeviceWeight { .id = l.routerWeightDev.id, .type = Gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
                    l.sharedGateWeightDev = DeviceWeight { .id = l.sharedGateWeightDev.id, .type = Gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
                    l.moeOnDevice = true;
                } else {
                    if (gId)
                        (void)devB.free(*gId);
                    if (uId)
                        (void)devB.free(*uId);
                    if (dId)
                        (void)devB.free(*dId);
                    if (rmId)
                        (void)devB.free(*rmId);
                    if (l.routerWeightDev.id != Compute::invalidBufferId) {
                        (void)devB.free(l.routerWeightDev.id);
                        l.routerWeightDev.id = Compute::invalidBufferId;
                    }
                    if (l.sharedGateWeightDev.id != Compute::invalidBufferId) {
                        (void)devB.free(l.sharedGateWeightDev.id);
                        l.sharedGateWeightDev.id = Compute::invalidBufferId;
                    }
                }
            }
        }
    }

    // Allocate per-device scratch buffers on each active device slot.
    for (std::size_t d = 0; d < numDevices; ++d) {
        const bool isOut = (d == runner->m_outputDeviceIdx);
        if (runner->m_perDeviceLayerCounts[d] == 0 && !isOut)
            continue;
        DeviceSlot& slot = runner->m_devices[d];
        auto& devB = *slot.backend;
        if (!allocF32On(devB, hcDim, slot.bufResHc)
            || !allocF32On(devB, hcDim, slot.bufHcIn)
            || !allocF32On(devB, c.hcLowRank + c.hcCount, slot.bufHcLo)
            || !allocF32On(devB, hcDim, slot.bufHcGate)
            || !allocF32On(devB, c.hiddenDim, slot.bufMixed)
            || !allocF32On(devB, c.hiddenDim, slot.bufBlockOut)) {
            return std::unexpected(runnerError("Failed to allocate device HC scratch buffers", "alloc_failed"));
        }
        if (runner->m_perDeviceLayerCounts[d] > 0) {
            if (!allocF32On(devB, c.expertCount, slot.bufRouterLogits)
                || !allocF32On(devB, c.expertUsedCount, slot.bufExpWeights)
                || !allocF32On(devB, 1, slot.bufShGateScalar)
                || !allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * c.expertFfnDim, slot.bufMoeGate)
                || !allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * c.expertFfnDim, slot.bufMoeUp)
                || !allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * c.hiddenDim, slot.bufMoeOut)
                || !allocF32On(devB, convDim + valDim, slot.bufQkvGate)
                || !allocF32On(devB, convDim, slot.bufQkv)
                || !allocF32On(devB, valDim, slot.bufZGate)
                || !allocF32On(devB, c.ssmTimeStepRank * 2, slot.bufBetaAlpha)
                || !allocF32On(devB, c.ssmTimeStepRank, slot.bufBetaRaw)
                || !allocF32On(devB, c.ssmTimeStepRank, slot.bufAlphaRaw)
                || !allocF32On(devB, convDim, slot.bufConvOut)
                || !allocF32On(devB, valDim, slot.bufGdnQ)
                || !allocF32On(devB, valDim, slot.bufGdnK)
                || !allocF32On(devB, valDim, slot.bufGdnV)
                || !allocF32On(devB, c.ssmTimeStepRank, slot.bufDecay)
                || !allocF32On(devB, c.ssmTimeStepRank, slot.bufBeta)
                || !allocF32On(devB, valDim, slot.bufGdnOut)
                || !allocF32On(devB, qDim * 2, slot.bufQFull)
                || !allocF32On(devB, qDim, slot.bufQ)
                || !allocF32On(devB, qDim, slot.bufQGate)
                || !allocF32On(devB, kvDim, slot.bufK)
                || !allocF32On(devB, kvDim, slot.bufV)
                || !allocF32On(devB, qDim, slot.bufAttnOut)
                || !allocF32On(devB, c.sharedExpertFfnDim, slot.bufShGate)
                || !allocF32On(devB, c.sharedExpertFfnDim, slot.bufShUp)) {
                return std::unexpected(runnerError("Failed to allocate device layer scratch buffers", "alloc_failed"));
            }
            auto expIdsBuf = devB.allocate(static_cast<std::size_t>(c.expertUsedCount) * sizeof(std::uint32_t));
            if (!expIdsBuf)
                return std::unexpected(runnerError("Failed to allocate expert index buffer", "alloc_failed"));
            slot.bufExpIds = *expIdsBuf;
            if (deviceHasPle[d] && pleTotalDim > 0) {
                if (!allocF32On(devB, pleTotalDim, slot.bufPleEmb)
                    || !allocF32On(devB, hcDim, slot.bufPleKey)
                    || !allocF32On(devB, c.hiddenDim, slot.bufPleVal)
                    || !allocF32On(devB, hcDim, slot.bufPleGated)
                    || !allocF32On(devB, hcDim, slot.bufPleConvIn)) {
                    return std::unexpected(runnerError("Failed to allocate PLE scratch buffers", "alloc_failed"));
                }
            }
        }
        if (isOut) {
            if (!allocF32On(devB, c.vocabSize, slot.bufLogits)
                || !allocF32On(devB, 1, slot.bufArgmaxVal)
                || !allocF32On(devB, 256, slot.bufTopKVals)) {
                return std::unexpected(runnerError("Failed to allocate output logit buffers", "alloc_failed"));
            }
            auto idxBuf = devB.allocate(sizeof(std::uint32_t));
            auto topKIdsBuf = devB.allocate(256 * sizeof(std::uint32_t));
            if (!idxBuf || !topKIdsBuf)
                return std::unexpected(runnerError("Failed to allocate sampling index buffers", "alloc_failed"));
            slot.bufArgmaxIdx = *idxBuf;
            slot.bufTopKIds = *topKIdsBuf;
        }
    }

    // Optionally load native Qwen4 NextN/MTP (`blk.<numLayers>`) on output device in PP mode (REQ-019-01).
    const std::string mtpPfx = "blk." + std::to_string(c.numLayers) + ".";
    const bool hasMtpTensors = options.enableMtp && options.dflashModelPath.empty() && c.numMtpLayers >= 1
        && runner->m_model->findTensor(mtpPfx + "nextn.enorm.weight").has_value()
        && runner->m_model->findTensor(mtpPfx + "nextn.hnorm.weight").has_value()
        && runner->m_model->findTensor(mtpPfx + "nextn.eh_proj.weight").has_value()
        && runner->m_model->findTensor(mtpPfx + "nextn.hc_head_norm.weight").has_value()
        && runner->m_model->findTensor(mtpPfx + "nextn.hc_head_down.weight").has_value()
        && runner->m_model->findTensor(mtpPfx + "nextn.hc_head_up.weight").has_value()
        && runner->m_model->findTensor(mtpPfx + "attn_q.weight").has_value()
        && runner->m_model->findTensor(mtpPfx + "ffn_gate_exps.weight").has_value();
    if (hasMtpTensors) {
        MtpBlock mtp;
        std::vector<float> eNormHost, hNormHost, hcHeadNormHost;
        if (auto ok = loadHostF32(mtpPfx + "nextn.enorm.weight", eNormHost); !ok)
            return std::unexpected(ok.error());
        if (auto ok = loadHostF32(mtpPfx + "nextn.hnorm.weight", hNormHost); !ok)
            return std::unexpected(ok.error());
        if (auto ok = loadHostF32(mtpPfx + "nextn.hc_head_norm.weight", hcHeadNormHost); !ok)
            return std::unexpected(ok.error());
        mtp.eNormElems = eNormHost.size();
        mtp.hNormElems = hNormHost.size();
        mtp.hcHeadNormElems = hcHeadNormHost.size();
        if (!uploadF32VecOn(outBackend, eNormHost, mtp.eNormDev)
            || !uploadF32VecOn(outBackend, hNormHost, mtp.hNormDev)
            || !uploadF32VecOn(outBackend, hcHeadNormHost, mtp.hcHeadNormDev)) {
            return std::unexpected(runnerError("Failed to upload MTP norm weights", "upload_failed"));
        }
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "nextn.eh_proj.weight", mtp.ehProj); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "nextn.hc_head_down.weight", mtp.hcHeadDown); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "nextn.hc_head_up.weight", mtp.hcHeadUp); !ok)
            return std::unexpected(ok.error());

        LayerWeights& l = mtp.layer;
        l.deviceIdx = runner->m_outputDeviceIdx;
        l.isRecurrent = false;
        l.hasPle = false;
        if (auto ok = loadHostF32(mtpPfx + "hc_attn_norm.weight", l.hcAttnNorm); !ok)
            return std::unexpected(ok.error());
        if (!uploadF32VecOn(outBackend, l.hcAttnNorm, l.hcAttnNormDev))
            return std::unexpected(runnerError("Failed to upload MTP hc_attn_norm", "upload_failed"));
        l.hcAttnNormElems = l.hcAttnNorm.size();
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "hc_attn_down_inject.weight", l.hcAttnDownInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "hc_attn_up.weight", l.hcAttnUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = loadHostF32(mtpPfx + "hc_ffn_norm.weight", l.hcFfnNorm); !ok)
            return std::unexpected(ok.error());
        if (!uploadF32VecOn(outBackend, l.hcFfnNorm, l.hcFfnNormDev))
            return std::unexpected(runnerError("Failed to upload MTP hc_ffn_norm", "upload_failed"));
        l.hcFfnNormElems = l.hcFfnNorm.size();
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "hc_ffn_down_inject.weight", l.hcFfnDownInject); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "hc_ffn_up.weight", l.hcFfnUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "attn_q.weight", l.attnQ); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "attn_k.weight", l.attnK); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "attn_v.weight", l.attnV); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "attn_output.weight", l.attnOutput); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "attn_q_norm.weight", l.attnQNorm, true); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "attn_k_norm.weight", l.attnKNorm, true); !ok)
            return std::unexpected(ok.error());
        auto kc = outBackend.allocate(options.maxContextTokens * kvRowBytes);
        auto vc = outBackend.allocate(options.maxContextTokens * kvRowBytes);
        if (!kc || !vc)
            return std::unexpected(runnerError("Failed to allocate MTP KV cache", "alloc_failed"));
        l.kCache = *kc;
        l.vCache = *vc;
        if (auto ok = loadHostF32(mtpPfx + "ffn_gate_inp.weight", l.routerWeight); !ok)
            return std::unexpected(ok.error());
        if (auto ok = loadHostF32(mtpPfx + "ffn_gate_inp_shexp.weight", l.sharedGateWeight); !ok)
            return std::unexpected(ok.error());
        if (auto ok = bindHost(mtpPfx + "ffn_gate_exps.weight", l.gateExps, true); !ok)
            return std::unexpected(ok.error());
        if (auto ok = bindHost(mtpPfx + "ffn_up_exps.weight", l.upExps, true); !ok)
            return std::unexpected(ok.error());
        if (auto ok = bindHost(mtpPfx + "ffn_down_exps.weight", l.downExps, true); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "ffn_gate_shexp.weight", l.gateShexp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "ffn_up_shexp.weight", l.upShexp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadDeviceOn(outBackend, mtpPfx + "ffn_down_shexp.weight", l.downShexp); !ok)
            return std::unexpected(ok.error());

        const auto gRef = runner->m_model->findTensor(mtpPfx + "ffn_gate_exps.weight");
        const auto uRef = runner->m_model->findTensor(mtpPfx + "ffn_up_exps.weight");
        const auto dRef = runner->m_model->findTensor(mtpPfx + "ffn_down_exps.weight");
        // REQ-008, REQ-019-01: Place blk.40 MTP routed experts in DeviceLocal VRAM when headroom
        // permits so prefill runs on RDNA4 WMMA cores; fall back to PinnedHostZeroCopy on tight VRAM.
        if (gRef && uRef && dRef
            && isGpuMoeSupportedType(gRef->info->type)
            && isGpuMoeSupportedType(uRef->info->type)
            && isGpuMoeSupportedType(dRef->info->type)) {
            bool usePinnedTiered = false;
            auto gId = outBackend.allocate(gRef->data.size());
            auto uId = gId ? outBackend.allocate(uRef->data.size()) : std::expected<Compute::BufferId, Compute::ErrorCode>(std::unexpected(Compute::ErrorCode::BackendFailure));
            auto dId = (gId && uId) ? outBackend.allocate(dRef->data.size()) : std::expected<Compute::BufferId, Compute::ErrorCode>(std::unexpected(Compute::ErrorCode::BackendFailure));
            if ((!gId || !uId || !dId) && outBackend.info().kind != Compute::BackendKind::CpuReference) {
                if (gId)
                    (void)outBackend.free(*gId);
                if (uId)
                    (void)outBackend.free(*uId);
                if (dId)
                    (void)outBackend.free(*dId);
                usePinnedTiered = true;
                gId = outBackend.allocateTiered(gRef->data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
                uId = outBackend.allocateTiered(uRef->data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
                dId = outBackend.allocateTiered(dRef->data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
            }
            std::vector<std::int32_t> remapHost;
            std::expected<Compute::BufferId, Compute::ErrorCode> rmId = Compute::invalidBufferId;
            if (usePinnedTiered) {
                remapHost.resize(c.expertCount, 0);
                for (std::uint32_t e = 0; e < c.expertCount; ++e)
                    remapHost[e] = -static_cast<std::int32_t>(e) - 1;
                rmId = outBackend.allocate(remapHost.size() * sizeof(std::int32_t));
            }
            if (gId && uId && dId && (!usePinnedTiered || rmId)
                && outBackend.upload(*gId, gRef->data)
                && outBackend.upload(*uId, uRef->data)
                && outBackend.upload(*dId, dRef->data)
                && (!usePinnedTiered || outBackend.upload(*rmId, std::as_bytes(std::span(remapHost))))
                && uploadF32VecOn(outBackend, l.routerWeight, l.routerWeightDev.id)
                && uploadF32VecOn(outBackend, l.sharedGateWeight, l.sharedGateWeightDev.id)) {
                l.gateExpsDev = *gId;
                l.upExpsDev = *uId;
                l.downExpsDev = *dId;
                if (usePinnedTiered) {
                    l.gateExpsHost = *gId;
                    l.upExpsHost = *uId;
                    l.downExpsHost = *dId;
                    l.expertRemapDev = *rmId;
                    l.vramExpertCount = 0;
                    l.coldExpertCount = c.expertCount;
                } else {
                    l.vramExpertCount = c.expertCount;
                    l.coldExpertCount = 0;
                }
                l.routerWeightDev = DeviceWeight { .id = l.routerWeightDev.id, .type = Gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
                l.sharedGateWeightDev = DeviceWeight { .id = l.sharedGateWeightDev.id, .type = Gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
                l.moeOnDevice = true;
            } else {
                if (gId)
                    (void)outBackend.free(*gId);
                if (uId)
                    (void)outBackend.free(*uId);
                if (dId)
                    (void)outBackend.free(*dId);
                if (usePinnedTiered && rmId)
                    (void)outBackend.free(*rmId);
                if (l.routerWeightDev.id != Compute::invalidBufferId) {
                    (void)outBackend.free(l.routerWeightDev.id);
                    l.routerWeightDev.id = Compute::invalidBufferId;
                }
                if (l.sharedGateWeightDev.id != Compute::invalidBufferId) {
                    (void)outBackend.free(l.sharedGateWeightDev.id);
                    l.sharedGateWeightDev.id = Compute::invalidBufferId;
                }
            }
        }
        DeviceSlot& outSlot = runner->m_devices[runner->m_outputDeviceIdx];
        if (!allocF32On(outBackend, hcDim, outSlot.bufMtpLastHidden)
            || !allocF32On(outBackend, hcDim, outSlot.bufMtpChainHidden)
            || !allocF32On(outBackend, kMaxSpecBatch * hcDim, outSlot.bufMtpBatchH)
            || !allocF32On(outBackend, c.hiddenDim, outSlot.bufMtpENorm)
            || !allocF32On(outBackend, hcDim * 2, outSlot.bufMtpEhIn)) {
            return std::unexpected(runnerError("Failed to allocate MTP scratch buffers", "alloc_failed"));
        }
        runner->m_mtp = std::move(mtp);
        runner->m_mtpActive = true;
    }

    // Optionally load RadixArk DFlash2 parallel block-diffusion drafter on output device (REQ-021-02).
    if (!options.dflashModelPath.empty()) {
        auto dflash = DFlash2Drafter::loadFromFile(
            options.dflashModelPath,
            runner->m_devices[runner->m_outputDeviceIdx].backend);
        if (!dflash)
            return std::unexpected(dflash.error());
        const DFlash2Config& dc = (*dflash)->config();
        if (dc.hiddenDim != c.hiddenDim)
            return std::unexpected(runnerError("DFlash2 hiddenDim does not match target model", "invalid_dflash_config"));
        if (dc.targetLayers.empty())
            return std::unexpected(runnerError("DFlash2 target_layers is empty", "invalid_dflash_config"));
        runner->m_dflashLayerSlot.assign(c.numLayers, -1);
        for (std::size_t slotIdx = 0; slotIdx < dc.targetLayers.size(); ++slotIdx) {
            const std::uint32_t tl = dc.targetLayers[slotIdx];
            if (tl >= c.numLayers)
                return std::unexpected(runnerError("DFlash2 target_layer index out of range", "invalid_dflash_config"));
            runner->m_dflashLayerSlot[tl] = static_cast<int>(slotIdx);
        }
        runner->m_dflash = std::move(*dflash);
    }

    if (runner->m_qsaActive && c.indexerHeadCount > 0 && c.indexerKeyLength > 0 && c.indexerCompressRatio > 0 && c.indexerTopK > 0) {
        const std::size_t idxDim = c.indexerKeyLength;
        const std::size_t idxHeads = c.indexerHeadCount;
        const std::size_t topPools = c.indexerTopK / c.indexerCompressRatio;
        const std::size_t maxSel = topPools * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
        for (std::size_t d = 0; d < numDevices; ++d) {
            if (runner->m_perDeviceLayerCounts[d] == 0)
                continue;
            DeviceSlot& slot = runner->m_devices[d];
            auto& devB = *slot.backend;
            if (!allocF32On(devB, idxDim, slot.bufIdxKRaw)
                || !allocF32On(devB, idxHeads * idxDim, slot.bufIdxQ)) {
                return std::unexpected(runnerError("Failed to allocate QSA scratch buffers", "alloc_failed"));
            }
            auto si = devB.allocate(maxSel * sizeof(std::uint32_t));
            auto sc = devB.allocate(sizeof(std::uint32_t));
            if (!si || !sc)
                return std::unexpected(runnerError("Failed to allocate QSA index scratch buffers", "alloc_failed"));
            slot.bufQsaSelIdx = *si;
            slot.bufQsaSelCnt = *sc;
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
    return RunnerTelemetry {
        .admission = m_admission.stats(),
        .prefixCacheHits = m_prefixCacheHitsAtomic.load(std::memory_order_relaxed),
        .prefixCacheMisses = m_prefixCacheMissesAtomic.load(std::memory_order_relaxed),
        .prefixCacheTokensReused = m_prefixCacheTokensReusedAtomic.load(std::memory_order_relaxed),
        .prefixCacheEntries = m_prefixCacheEntriesAtomic.load(std::memory_order_relaxed),
        .prefixCacheBytes = m_prefixCacheBytesAtomic.load(std::memory_order_relaxed),
        .mtpDraftsProposedTotal = m_mtpDraftsProposedTotal.load(std::memory_order_relaxed),
        .mtpDraftsAcceptedTotal = m_mtpDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsProposedTotal = m_specDraftsProposedTotal.load(std::memory_order_relaxed),
        .specDraftsAcceptedTotal = m_specDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsExaminedTotal = m_specDraftsExaminedTotal.load(std::memory_order_relaxed)
    };
}

void Qwen4ExpModelRunner::resetState() noexcept
{
    const std::size_t qsaRingBytes = m_qsaActive ? (16ULL * m_config.indexerKeyLength * sizeof(float)) : 0;
    if (m_tensorParallel) {
        const std::size_t localKeyDim = m_tpLocalSsmG * m_config.ssmStateSize;
        const std::size_t localValDim = m_tpLocalSsmV * m_config.ssmStateSize;
        const std::size_t localConvDim = localKeyDim * 2 + localValDim;
        const std::size_t convBytes = localConvDim * (m_config.ssmConvKernel - 1) * sizeof(float);
        const std::size_t ssmBytes = m_tpLocalSsmV * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
        std::vector<std::byte> zeros(std::max({ convBytes, ssmBytes, qsaRingBytes }), std::byte { 0 });
        for (auto& l : m_layers) {
            if (l.isRecurrent) {
                for (auto& sh : l.shards) {
                    auto& b = *m_devices[sh.deviceIdx].backend;
                    (void)b.upload(sh.convState, std::span<const std::byte>(zeros.data(), convBytes));
                    (void)b.upload(sh.ssmState, std::span<const std::byte>(zeros.data(), ssmBytes));
                }
            } else if (l.hasQsa) {
                for (auto& sh : l.shards) {
                    if (sh.hasQsa)
                        (void)m_devices[sh.deviceIdx].backend->upload(sh.idxKRawRing, std::span<const std::byte>(zeros.data(), qsaRingBytes));
                }
            }
            if (l.hasPle)
                std::fill(l.pleConvHistory.begin(), l.pleConvHistory.end(), 0.0F);
        }
        m_tokHistory.clear();
        m_liveTokens.clear();
        return;
    }
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convBytes = convDim * (m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    std::vector<std::byte> zeros(std::max({ convBytes, ssmBytes, qsaRingBytes }), std::byte { 0 });
    for (auto& l : m_layers) {
        auto& b = *m_devices[l.deviceIdx].backend;
        if (l.isRecurrent) {
            (void)b.upload(l.convState, std::span<const std::byte>(zeros.data(), convBytes));
            (void)b.upload(l.ssmState, std::span<const std::byte>(zeros.data(), ssmBytes));
        } else if (l.hasQsa) {
            (void)b.upload(l.idxKRawRing, std::span<const std::byte>(zeros.data(), qsaRingBytes));
        }
        if (l.hasPle) {
            std::fill(l.pleConvHistory.begin(), l.pleConvHistory.end(), 0.0F);
            l.pleRingHead = 0;
            if (l.pleConvRingDev != Compute::invalidBufferId) {
                const std::size_t ringBytes = l.pleConvHistory.size() * sizeof(float);
                std::vector<std::byte> ringZeros(ringBytes, std::byte { 0 });
                (void)b.upload(l.pleConvRingDev, ringZeros);
                l.pleRingOnDevice = true;
            } else {
                l.pleRingOnDevice = false;
            }
        }
    }
    m_tokHistory.clear();
    m_liveTokens.clear();
    if (m_dflash)
        m_dflash->reset();
}

std::expected<void, APIError> Qwen4ExpModelRunner::ensureDflashTapBuffers(
    DeviceSlot& dev,
    std::size_t batch) noexcept
{
    if (!m_dflash || batch == 0)
        return { };
    if (batch <= dev.dflashBufBatchCap)
        return { };
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t nTarget = m_dflash->config().targetLayers.size();
    const bool isOutDev = (&dev == &m_devices[m_outputDeviceIdx]);
    auto releaseBuf = [](Compute::Backend& backend, Compute::BufferId& id) noexcept {
        if (id != Compute::invalidBufferId) {
            (void)backend.free(id);
            id = Compute::invalidBufferId;
        }
    };
    releaseBuf(*dev.backend, dev.bufDflashMeanTmp);
    if (isOutDev)
        releaseBuf(*dev.backend, dev.bufDflashConcat);
    auto meanId = dev.backend->allocate(batch * hidden * sizeof(float));
    if (!meanId) {
        dev.dflashBufBatchCap = 0;
        return std::unexpected(runnerError("Failed to allocate DFlash2 mean tap buffer", "alloc_failed"));
    }
    dev.bufDflashMeanTmp = *meanId;
    if (isOutDev) {
        auto concatId = dev.backend->allocate(batch * nTarget * hidden * sizeof(float));
        if (!concatId) {
            releaseBuf(*dev.backend, dev.bufDflashMeanTmp);
            dev.dflashBufBatchCap = 0;
            return std::unexpected(runnerError("Failed to allocate DFlash2 concat tap buffer", "alloc_failed"));
        }
        dev.bufDflashConcat = *concatId;
    }
    dev.dflashBufBatchCap = batch;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::tapDflashLayer(
    DeviceSlot& dev,
    std::size_t il,
    Compute::BufferId resHcBuf,
    std::size_t batch)
{
    if (!m_dflash || il >= m_dflashLayerSlot.size())
        return { };
    const int slot = m_dflashLayerSlot[il];
    if (slot < 0)
        return { };
    if (auto ok = ensureDflashTapBuffers(dev, batch); !ok)
        return ok;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t nTarget = m_dflash->config().targetLayers.size();
    if (auto ok = dev.backend->hcStreamMean(dev.bufDflashMeanTmp, resHcBuf, m_config.hcCount, hidden, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    const std::size_t meanElems = batch * hidden;
    const std::size_t concatElems = batch * nTarget * hidden;
    if (m_dflashMeanHost.size() < meanElems)
        m_dflashMeanHost.resize(meanElems);
    if (m_dflashTapHost.size() < concatElems)
        m_dflashTapHost.resize(concatElems);
    if (!dev.backend->download(dev.bufDflashMeanTmp, std::as_writable_bytes(std::span<float>(m_dflashMeanHost.data(), meanElems))))
        return std::unexpected(runnerError("Failed to download DFlash2 mean tap", "download_failed"));
    const std::size_t slotOff = static_cast<std::size_t>(slot) * hidden;
    const std::size_t rowStride = nTarget * hidden;
    for (std::size_t t = 0; t < batch; ++t) {
        std::memcpy(
            m_dflashTapHost.data() + t * rowStride + slotOff,
            m_dflashMeanHost.data() + t * hidden,
            hidden * sizeof(float));
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::flushDflashTap(
    std::size_t count,
    std::size_t startPos) noexcept
{
    if (!m_dflash || count == 0)
        return { };
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t nTarget = m_dflash->config().targetLayers.size();
    const std::size_t elems = count * nTarget * hidden;
    if (elems > m_dflashTapHost.size())
        return std::unexpected(runnerError("DFlash2 tap buffer underflow", "dflash_tap_underflow"));
    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
    if (auto ok = ensureDflashTapBuffers(outDev, count); !ok)
        return ok;
    if (!outDev.backend->upload(outDev.bufDflashConcat, std::as_bytes(std::span<const float>(m_dflashTapHost.data(), elems))))
        return std::unexpected(runnerError("Failed to upload DFlash2 concat tap", "upload_failed"));
    return m_dflash->injectTargetFeatures(outDev.bufDflashConcat, count, startPos);
}

std::expected<void, APIError> Qwen4ExpModelRunner::capturePrefixSnapshot(std::span<const std::uint32_t> prefixTokens)
{
    if (m_options.prefixCacheSlots == 0 || prefixTokens.empty())
        return { };

    auto existing = std::find_if(m_prefixCache.begin(), m_prefixCache.end(), [&](const PrefixSnapshot& s) {
        return s.tokens.size() == prefixTokens.size()
            && std::equal(s.tokens.begin(), s.tokens.end(), prefixTokens.begin());
    });
    if (existing != m_prefixCache.end()) {
        existing->lastUsedTick = ++m_prefixCacheTick;
        return { };
    }

    const std::size_t seqLen = prefixTokens.size();
    const std::size_t effSsmG = m_tensorParallel ? m_tpLocalSsmG : static_cast<std::size_t>(m_config.ssmGroupCount);
    const std::size_t effSsmV = m_tensorParallel ? m_tpLocalSsmV : static_cast<std::size_t>(m_config.ssmTimeStepRank);
    const std::size_t effKvHeads = m_tensorParallel ? m_tpLocalKVHeads : static_cast<std::size_t>(m_config.numKVHeads);
    const std::size_t keyDim = effSsmG * m_config.ssmStateSize;
    const std::size_t valDim = effSsmV * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convBytes = convDim * (m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmElems = effSsmV * m_config.ssmStateSize * m_config.ssmStateSize;
    const std::size_t kvDim = effKvHeads * m_config.headDim;
    const std::size_t kvRowBytes = Compute::kvCacheRowBytes(m_options.kvCacheType, kvDim);
    const std::size_t kvBytes = seqLen * kvRowBytes;

    // REQ-019-01: Find the longest strict-prefix snapshot to download only append-only KV/QSA deltas.
    PrefixSnapshot* parent = nullptr;
    std::size_t parentLen = 0;
    for (auto& s : m_prefixCache) {
        const std::size_t len = s.tokens.size();
        if (len > parentLen && len < seqLen
            && std::equal(s.tokens.begin(), s.tokens.end(), prefixTokens.begin())) {
            parent = &s;
            parentLen = len;
        }
    }
    const bool useParent = (parent != nullptr);
    // Extend long conversation-tip snapshots in-place to avoid duplicating hundreds of MiB of KV history.
    const bool extendInPlace = useParent
        && (parentLen >= 4096ULL || (m_prefixCache.size() >= m_options.prefixCacheSlots && parentLen >= 256ULL));

    const std::size_t oldKvBytes = useParent ? (parentLen * kvRowBytes) : 0;
    const std::size_t deltaKvBytes = kvBytes - oldKvBytes;

    std::vector<std::vector<std::byte>> newConvStates;
    std::vector<std::vector<std::byte>> newSsmStates;
    std::vector<std::vector<float>> newPleHistories;
    std::vector<std::vector<std::byte>> newKCaches;
    std::vector<std::vector<std::byte>> newVCaches;
    std::vector<std::vector<std::byte>> newQsaRawRings;
    std::vector<std::vector<std::byte>> newQsaPoolCaches;
    std::vector<std::vector<std::byte>> newMtpKCaches;
    std::vector<std::vector<std::byte>> newMtpVCaches;
    std::vector<float> newMtpLastHidden;

    const bool packF16 = (m_options.prefixCachePrecision != PrefixCachePrecision::F32);
    std::vector<float> ssmTmp;

    auto captureOne = [&](const Compute::Backend& b, bool isRecurrent, Compute::BufferId convSt, Compute::BufferId ssmSt, Compute::BufferId kC, Compute::BufferId vC) -> std::expected<void, APIError> {
        if (isRecurrent) {
            std::vector<std::byte> conv(convBytes);
            if (auto ok = b.download(convSt, conv); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            newConvStates.push_back(std::move(conv));

            if (packF16) {
                // Convert ssmState F32->F16 on-GPU (<0.25 ms on gfx1200), halving D2H payload
                // and eliminating millions of scalar CPU float32ToFp16 calls (REQ-019-01).
                std::vector<std::byte> packed(ssmElems * sizeof(std::uint16_t));
                DeviceSlot* snapDev = nullptr;
                for (auto& ds : m_devices) {
                    if (ds.backend.get() == &b) {
                        snapDev = &ds;
                        break;
                    }
                }
                bool gpuPacked = false;
                if (snapDev && b.info().kind != Compute::BackendKind::CpuReference) {
                    if (snapDev->bufSsmSnapF16 == Compute::invalidBufferId || snapDev->ssmSnapF16Elems < ssmElems) {
                        if (snapDev->bufSsmSnapF16 != Compute::invalidBufferId)
                            (void)snapDev->backend->free(snapDev->bufSsmSnapF16);
                        auto id = snapDev->backend->allocate(ssmElems * sizeof(std::uint16_t));
                        if (id) {
                            snapDev->bufSsmSnapF16 = *id;
                            snapDev->ssmSnapF16Elems = ssmElems;
                        }
                    }
                    if (snapDev->bufSsmSnapF16 != Compute::invalidBufferId) {
                        auto cRes = snapDev->backend->f32ToF16(snapDev->bufSsmSnapF16, ssmSt, ssmElems);
                        if (cRes && snapDev->backend->download(snapDev->bufSsmSnapF16, packed))
                            gpuPacked = true;
                    }
                }
                if (!gpuPacked) {
                    if (ssmTmp.size() < ssmElems)
                        ssmTmp.resize(ssmElems);
                    if (auto ok = b.download(ssmSt, std::as_writable_bytes(std::span(ssmTmp))); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    for (std::size_t i = 0; i < ssmElems; ++i) {
                        const std::uint16_t h = Gguf::float32ToFp16(ssmTmp[i]);
                        std::memcpy(packed.data() + i * 2, &h, 2);
                    }
                }
                newSsmStates.push_back(std::move(packed));
            } else {
                std::vector<std::byte> raw(ssmElems * sizeof(float));
                if (auto ok = b.download(ssmSt, raw); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                newSsmStates.push_back(std::move(raw));
            }
        } else {
            std::vector<std::byte> kRaw(deltaKvBytes);
            std::vector<std::byte> vRaw(deltaKvBytes);
            if (deltaKvBytes > 0) {
                if (auto ok = b.download(kC, kRaw, oldKvBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = b.download(vC, vRaw, oldKvBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            newKCaches.push_back(std::move(kRaw));
            newVCaches.push_back(std::move(vRaw));
        }
        return { };
    };

    for (auto& l : m_layers) {
        if (m_tensorParallel) {
            for (const auto& sh : l.shards) {
                if (auto ok = captureOne(*m_devices[sh.deviceIdx].backend, l.isRecurrent, sh.convState, sh.ssmState, sh.kCache, sh.vCache); !ok)
                    return std::unexpected(ok.error());
            }
        } else {
            if (auto ok = captureOne(*m_devices[l.deviceIdx].backend, l.isRecurrent, l.convState, l.ssmState, l.kCache, l.vCache); !ok)
                return std::unexpected(ok.error());
        }
        if (l.hasPle) {
            if (l.pleRingOnDevice) {
                if (auto ok = syncPleRingToHost(m_devices[l.deviceIdx], l); !ok)
                    return std::unexpected(ok.error());
            }
            newPleHistories.push_back(l.pleConvHistory);
        }
        if (l.hasQsa && m_config.indexerCompressRatio > 0) {
            const std::size_t ringBytes = 16ULL * m_config.indexerKeyLength * sizeof(float);
            const std::size_t oldPoolBytes = useParent
                ? ((parentLen / m_config.indexerCompressRatio) * m_config.indexerKeyLength * sizeof(std::uint16_t))
                : 0;
            const std::size_t poolBytes = (seqLen / m_config.indexerCompressRatio) * m_config.indexerKeyLength * sizeof(std::uint16_t);
            const std::size_t deltaPoolBytes = poolBytes - oldPoolBytes;
            auto capQsa = [&](const Compute::Backend& b, Compute::BufferId ring, Compute::BufferId pool) -> std::expected<void, APIError> {
                std::vector<std::byte> rBuf(ringBytes);
                std::vector<std::byte> pBuf(deltaPoolBytes);
                if (auto ok = b.download(ring, rBuf); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (deltaPoolBytes > 0) {
                    if (auto ok = b.download(pool, pBuf, oldPoolBytes); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
                newQsaRawRings.push_back(std::move(rBuf));
                newQsaPoolCaches.push_back(std::move(pBuf));
                return { };
            };
            if (m_tensorParallel) {
                for (const auto& sh : l.shards) {
                    if (sh.hasQsa) {
                        if (auto ok = capQsa(*m_devices[sh.deviceIdx].backend, sh.idxKRawRing, sh.idxKPoolCache); !ok)
                            return std::unexpected(ok.error());
                    }
                }
            } else if (auto ok = capQsa(*m_devices[l.deviceIdx].backend, l.idxKRawRing, l.idxKPoolCache); !ok) {
                return std::unexpected(ok.error());
            }
        }
    }
    if (m_mtpActive && m_mtp) {
        const std::size_t oldMtpKvBytes = (useParent && parentLen > 1) ? ((parentLen - 1) * kvRowBytes) : 0;
        const std::size_t mtpKvBytes = (seqLen > 1) ? ((seqLen - 1) * kvRowBytes) : 0;
        const std::size_t deltaMtpKvBytes = mtpKvBytes - oldMtpKvBytes;
        if (m_tensorParallel) {
            for (const auto& sh : m_mtp->layer.shards) {
                auto& b = *m_devices[sh.deviceIdx].backend;
                std::vector<std::byte> kRaw(deltaMtpKvBytes);
                std::vector<std::byte> vRaw(deltaMtpKvBytes);
                if (deltaMtpKvBytes > 0) {
                    if (auto ok = b.download(sh.kCache, kRaw, oldMtpKvBytes); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = b.download(sh.vCache, vRaw, oldMtpKvBytes); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
                newMtpKCaches.push_back(std::move(kRaw));
                newMtpVCaches.push_back(std::move(vRaw));
            }
        } else {
            auto& b = *m_devices[m_mtp->layer.deviceIdx].backend;
            std::vector<std::byte> kRaw(deltaMtpKvBytes);
            std::vector<std::byte> vRaw(deltaMtpKvBytes);
            if (deltaMtpKvBytes > 0) {
                if (auto ok = b.download(m_mtp->layer.kCache, kRaw, oldMtpKvBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = b.download(m_mtp->layer.vCache, vRaw, oldMtpKvBytes); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            newMtpKCaches.push_back(std::move(kRaw));
            newMtpVCaches.push_back(std::move(vRaw));
        }
        const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
        newMtpLastHidden.resize(hcDim);
        DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
        if (auto ok = outDev.backend->download(outDev.bufMtpLastHidden, std::as_writable_bytes(std::span(newMtpLastHidden))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    auto computeSnapBytes = [](const PrefixSnapshot& s) noexcept -> std::size_t {
        std::size_t bytes = s.tokens.size() * sizeof(std::uint32_t)
            + s.tokHistory.size() * sizeof(std::uint32_t)
            + s.mtpLastHidden.size() * sizeof(float);
        for (const auto& v : s.convStates)
            bytes += v.size();
        for (const auto& v : s.ssmStates)
            bytes += v.size();
        for (const auto& v : s.pleConvHistories)
            bytes += v.size() * sizeof(float);
        for (const auto& v : s.kCaches)
            bytes += v.size();
        for (const auto& v : s.vCaches)
            bytes += v.size();
        for (const auto& v : s.qsaRawRings)
            bytes += v.size();
        for (const auto& v : s.qsaPoolCaches)
            bytes += v.size();
        for (const auto& v : s.mtpKCaches)
            bytes += v.size();
        for (const auto& v : s.mtpVCaches)
            bytes += v.size();
        return bytes;
    };

    // Commit downloaded state only after every transfer succeeds so parent remains valid on error.
    if (extendInPlace) {
        parent->tokens.assign(prefixTokens.begin(), prefixTokens.end());
        parent->lastUsedTick = ++m_prefixCacheTick;
        parent->tokHistory = m_tokHistory;
        parent->convStates = std::move(newConvStates);
        parent->ssmStates = std::move(newSsmStates);
        parent->pleConvHistories = std::move(newPleHistories);
        parent->qsaRawRings = std::move(newQsaRawRings);
        parent->mtpLastHidden = std::move(newMtpLastHidden);
        for (std::size_t i = 0; i < parent->kCaches.size() && i < newKCaches.size(); ++i) {
            if (!newKCaches[i].empty())
                parent->kCaches[i].insert(parent->kCaches[i].end(), newKCaches[i].begin(), newKCaches[i].end());
            if (!newVCaches[i].empty())
                parent->vCaches[i].insert(parent->vCaches[i].end(), newVCaches[i].begin(), newVCaches[i].end());
        }
        for (std::size_t i = 0; i < parent->qsaPoolCaches.size() && i < newQsaPoolCaches.size(); ++i) {
            if (!newQsaPoolCaches[i].empty())
                parent->qsaPoolCaches[i].insert(parent->qsaPoolCaches[i].end(), newQsaPoolCaches[i].begin(), newQsaPoolCaches[i].end());
        }
        for (std::size_t i = 0; i < parent->mtpKCaches.size() && i < newMtpKCaches.size(); ++i) {
            if (!newMtpKCaches[i].empty())
                parent->mtpKCaches[i].insert(parent->mtpKCaches[i].end(), newMtpKCaches[i].begin(), newMtpKCaches[i].end());
            if (!newMtpVCaches[i].empty())
                parent->mtpVCaches[i].insert(parent->mtpVCaches[i].end(), newMtpVCaches[i].begin(), newMtpVCaches[i].end());
        }
        parent->totalBytes = computeSnapBytes(*parent);
    } else {
        PrefixSnapshot snap;
        snap.tokens.assign(prefixTokens.begin(), prefixTokens.end());
        snap.lastUsedTick = ++m_prefixCacheTick;
        snap.tokHistory = m_tokHistory;
        snap.convStates = std::move(newConvStates);
        snap.ssmStates = std::move(newSsmStates);
        snap.pleConvHistories = std::move(newPleHistories);
        snap.qsaRawRings = std::move(newQsaRawRings);
        snap.mtpLastHidden = std::move(newMtpLastHidden);
        if (useParent) {
            snap.kCaches.reserve(parent->kCaches.size());
            snap.vCaches.reserve(parent->vCaches.size());
            for (std::size_t i = 0; i < parent->kCaches.size() && i < newKCaches.size(); ++i) {
                std::vector<std::byte> kFull;
                kFull.reserve(parent->kCaches[i].size() + newKCaches[i].size());
                kFull.insert(kFull.end(), parent->kCaches[i].begin(), parent->kCaches[i].end());
                kFull.insert(kFull.end(), newKCaches[i].begin(), newKCaches[i].end());
                snap.kCaches.push_back(std::move(kFull));

                std::vector<std::byte> vFull;
                vFull.reserve(parent->vCaches[i].size() + newVCaches[i].size());
                vFull.insert(vFull.end(), parent->vCaches[i].begin(), parent->vCaches[i].end());
                vFull.insert(vFull.end(), newVCaches[i].begin(), newVCaches[i].end());
                snap.vCaches.push_back(std::move(vFull));
            }
            snap.qsaPoolCaches.reserve(parent->qsaPoolCaches.size());
            for (std::size_t i = 0; i < parent->qsaPoolCaches.size() && i < newQsaPoolCaches.size(); ++i) {
                std::vector<std::byte> pFull;
                pFull.reserve(parent->qsaPoolCaches[i].size() + newQsaPoolCaches[i].size());
                pFull.insert(pFull.end(), parent->qsaPoolCaches[i].begin(), parent->qsaPoolCaches[i].end());
                pFull.insert(pFull.end(), newQsaPoolCaches[i].begin(), newQsaPoolCaches[i].end());
                snap.qsaPoolCaches.push_back(std::move(pFull));
            }
            snap.mtpKCaches.reserve(parent->mtpKCaches.size());
            snap.mtpVCaches.reserve(parent->mtpVCaches.size());
            for (std::size_t i = 0; i < parent->mtpKCaches.size() && i < newMtpKCaches.size(); ++i) {
                std::vector<std::byte> mkFull;
                mkFull.reserve(parent->mtpKCaches[i].size() + newMtpKCaches[i].size());
                mkFull.insert(mkFull.end(), parent->mtpKCaches[i].begin(), parent->mtpKCaches[i].end());
                mkFull.insert(mkFull.end(), newMtpKCaches[i].begin(), newMtpKCaches[i].end());
                snap.mtpKCaches.push_back(std::move(mkFull));

                std::vector<std::byte> mvFull;
                mvFull.reserve(parent->mtpVCaches[i].size() + newMtpVCaches[i].size());
                mvFull.insert(mvFull.end(), parent->mtpVCaches[i].begin(), parent->mtpVCaches[i].end());
                mvFull.insert(mvFull.end(), newMtpVCaches[i].begin(), newMtpVCaches[i].end());
                snap.mtpVCaches.push_back(std::move(mvFull));
            }
        } else {
            snap.kCaches = std::move(newKCaches);
            snap.vCaches = std::move(newVCaches);
            snap.qsaPoolCaches = std::move(newQsaPoolCaches);
            snap.mtpKCaches = std::move(newMtpKCaches);
            snap.mtpVCaches = std::move(newMtpVCaches);
        }
        snap.totalBytes = computeSnapBytes(snap);
        if (m_prefixCache.size() >= m_options.prefixCacheSlots) {
            auto lru = std::min_element(m_prefixCache.begin(), m_prefixCache.end(), [](const PrefixSnapshot& a, const PrefixSnapshot& b) {
                return a.lastUsedTick < b.lastUsedTick;
            });
            if (lru != m_prefixCache.end())
                m_prefixCache.erase(lru);
        }
        m_prefixCache.push_back(std::move(snap));
    }

    std::size_t totalBytes = 0;
    for (const auto& s : m_prefixCache)
        totalBytes += s.totalBytes;
    m_prefixCacheEntriesAtomic.store(m_prefixCache.size(), std::memory_order_relaxed);
    m_prefixCacheBytesAtomic.store(totalBytes, std::memory_order_relaxed);
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::restorePrefixSnapshot(
    const PrefixSnapshot& snap,
    bool skipAppendOnlyCaches)
{
    if (auto ok = ensureKvCapacity(snap.tokens.size()); !ok)
        return std::unexpected(ok.error());

    const std::size_t effSsmV = m_tensorParallel ? m_tpLocalSsmV : static_cast<std::size_t>(m_config.ssmTimeStepRank);
    const std::size_t ssmElems = effSsmV * m_config.ssmStateSize * m_config.ssmStateSize;
    const bool packF16 = (m_options.prefixCachePrecision != PrefixCachePrecision::F32);
    std::vector<float> ssmTmp;

    std::size_t recIdx = 0;
    std::size_t attnIdx = 0;
    std::size_t pleIdx = 0;
    auto restoreOne = [&](Compute::Backend& b, bool isRecurrent, Compute::BufferId convSt, Compute::BufferId ssmSt, Compute::BufferId kC, Compute::BufferId vC) -> std::expected<void, APIError> {
        if (isRecurrent) {
            if (auto ok = b.upload(convSt, snap.convStates[recIdx]); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (packF16) {
                const auto& packed = snap.ssmStates[recIdx];
                // REQ-019-01: Unpack ssmState F16->F32 on-GPU to eliminate single-threaded CPU loops.
                DeviceSlot* snapDev = nullptr;
                for (auto& ds : m_devices) {
                    if (ds.backend.get() == &b) {
                        snapDev = &ds;
                        break;
                    }
                }
                bool gpuUnpacked = false;
                if (snapDev && b.info().kind != Compute::BackendKind::CpuReference) {
                    if (snapDev->bufSsmSnapF16 == Compute::invalidBufferId || snapDev->ssmSnapF16Elems < ssmElems) {
                        if (snapDev->bufSsmSnapF16 != Compute::invalidBufferId)
                            (void)snapDev->backend->free(snapDev->bufSsmSnapF16);
                        auto id = snapDev->backend->allocate(ssmElems * sizeof(std::uint16_t));
                        if (id) {
                            snapDev->bufSsmSnapF16 = *id;
                            snapDev->ssmSnapF16Elems = ssmElems;
                        }
                    }
                    if (snapDev->bufSsmSnapF16 != Compute::invalidBufferId
                        && snapDev->backend->upload(snapDev->bufSsmSnapF16, packed)
                        && snapDev->backend->f16ToF32(ssmSt, snapDev->bufSsmSnapF16, ssmElems)) {
                        gpuUnpacked = true;
                    }
                }
                if (!gpuUnpacked) {
                    if (ssmTmp.size() < ssmElems)
                        ssmTmp.resize(ssmElems);
                    for (std::size_t i = 0; i < ssmElems; ++i) {
                        std::uint16_t h = 0;
                        std::memcpy(&h, packed.data() + i * 2, 2);
                        ssmTmp[i] = Gguf::fp16ToFloat32(h);
                    }
                    if (auto ok = b.upload(ssmSt, std::as_bytes(std::span(ssmTmp))); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
            } else {
                if (auto ok = b.upload(ssmSt, snap.ssmStates[recIdx]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            ++recIdx;
        } else {
            // PrefixCacheSync.tla (AppendOnlyKvPrefixSoundnessInv): skip append-only KV upload when
            // snap.tokens is already a prefix of m_liveTokens.
            if (!skipAppendOnlyCaches && !snap.kCaches[attnIdx].empty()) {
                if (auto ok = b.upload(kC, snap.kCaches[attnIdx]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = b.upload(vC, snap.vCaches[attnIdx]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            ++attnIdx;
        }
        return { };
    };
    for (auto& l : m_layers) {
        if (m_tensorParallel) {
            for (auto& sh : l.shards) {
                if (auto ok = restoreOne(*m_devices[sh.deviceIdx].backend, l.isRecurrent, sh.convState, sh.ssmState, sh.kCache, sh.vCache); !ok)
                    return std::unexpected(ok.error());
            }
        } else {
            if (auto ok = restoreOne(*m_devices[l.deviceIdx].backend, l.isRecurrent, l.convState, l.ssmState, l.kCache, l.vCache); !ok)
                return std::unexpected(ok.error());
        }
        if (l.hasPle) {
            l.pleConvHistory = snap.pleConvHistories[pleIdx++];
            l.pleRingOnDevice = false;
            l.pleRingHead = 0;
        }
    }
    if (m_qsaActive && !snap.qsaRawRings.empty()) {
        std::size_t qIdx = 0;
        for (auto& l : m_layers) {
            if (!l.hasQsa)
                continue;
            if (m_tensorParallel) {
                for (auto& sh : l.shards) {
                    if (sh.hasQsa && qIdx < snap.qsaRawRings.size()) {
                        auto& b = *m_devices[sh.deviceIdx].backend;
                        if (auto ok = b.upload(sh.idxKRawRing, snap.qsaRawRings[qIdx]); !ok)
                            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                        if (!skipAppendOnlyCaches && !snap.qsaPoolCaches[qIdx].empty()) {
                            if (auto ok = b.upload(sh.idxKPoolCache, snap.qsaPoolCaches[qIdx]); !ok)
                                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                        }
                        ++qIdx;
                    }
                }
            } else if (qIdx < snap.qsaRawRings.size()) {
                auto& b = *m_devices[l.deviceIdx].backend;
                if (auto ok = b.upload(l.idxKRawRing, snap.qsaRawRings[qIdx]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (!skipAppendOnlyCaches && !snap.qsaPoolCaches[qIdx].empty()) {
                    if (auto ok = b.upload(l.idxKPoolCache, snap.qsaPoolCaches[qIdx]); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
                ++qIdx;
            }
        }
    }
    if (m_mtpActive && m_mtp && !snap.mtpLastHidden.empty()) {
        if (m_tensorParallel) {
            for (std::size_t r = 0; r < m_mtp->layer.shards.size() && r < snap.mtpKCaches.size(); ++r) {
                auto& sh = m_mtp->layer.shards[r];
                auto& b = *m_devices[sh.deviceIdx].backend;
                if (!skipAppendOnlyCaches && !snap.mtpKCaches[r].empty()) {
                    if (auto ok = b.upload(sh.kCache, snap.mtpKCaches[r]); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = b.upload(sh.vCache, snap.mtpVCaches[r]); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
                if (auto ok = b.upload(m_devices[sh.deviceIdx].bufMtpLastHidden, std::as_bytes(std::span(snap.mtpLastHidden))); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
        } else if (!snap.mtpKCaches.empty()) {
            auto& b = *m_devices[m_mtp->layer.deviceIdx].backend;
            if (!skipAppendOnlyCaches && !snap.mtpKCaches[0].empty()) {
                if (auto ok = b.upload(m_mtp->layer.kCache, snap.mtpKCaches[0]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = b.upload(m_mtp->layer.vCache, snap.mtpVCaches[0]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = m_devices[m_outputDeviceIdx].backend->upload(m_devices[m_outputDeviceIdx].bufMtpLastHidden, std::as_bytes(std::span(snap.mtpLastHidden))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
    }
    m_tokHistory = snap.tokHistory;
    m_liveTokens = snap.tokens;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::matVec(
    DeviceSlot& dev,
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId vec) noexcept
{
    std::expected<void, Compute::ErrorCode> res;
    switch (w.type) {
    case Gguf::TensorType::F32:
        res = dev.backend->matVecF32(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q8_0:
        res = dev.backend->matVecQ80(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q4_K:
        res = dev.backend->matVecQ4K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q5_K:
        res = dev.backend->matVecQ5K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::Q6_K:
        res = dev.backend->matVecQ6K(dst, w.id, vec, w.rows, w.cols);
        break;
    case Gguf::TensorType::F16:
        res = dev.backend->matVecF16(dst, w.id, vec, w.rows, w.cols);
        break;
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

std::expected<void, APIError> Qwen4ExpModelRunner::runHcMixPostNormDevice(
    DeviceSlot& dev,
    const DeviceWeight& downInject,
    const DeviceWeight& up) noexcept
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t loDim = m_config.hcLowRank;

    if (auto ok = matVec(dev, dev.bufHcLo, downInject, dev.bufHcIn); !ok)
        return std::unexpected(ok.error());
    // Fuse hcActivateLo + Q8_0 hc_*_up + hcCombineStreams into one zero-barrier Wave32 dispatch when supported (REQ-008, REQ-019-01).
    if (up.type == Gguf::TensorType::Q8_0 && (loDim % 32) == 0) {
        auto fr = dev.backend->hcUpCombineQ80(dev.bufMixed, dev.bufHcIn, up.id, dev.bufHcLo, hc, h, loDim, 1);
        if (fr)
            return { };
        if (fr.error() != Compute::ErrorCode::NotSupported)
            return std::unexpected(runnerError(std::string(Compute::describeError(fr.error()))));
    }
    if (auto ok = dev.backend->hcActivateLo(dev.bufHcLo, loDim, hc); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(dev, dev.bufHcGate, up, dev.bufHcLo); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->hcCombineStreams(dev.bufMixed, dev.bufHcIn, dev.bufHcGate, hc, h); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runHcMixDevice(
    DeviceSlot& dev,
    Compute::BufferId normWeightDev,
    std::size_t normElems,
    const DeviceWeight& downInject,
    const DeviceWeight& up) noexcept
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const bool broadcast = (normElems == h);

    if (auto ok = dev.backend->groupedRmsNorm(dev.bufHcIn, dev.bufResHc, normWeightDev, hc, h, broadcast, m_config.rmsEps); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return runHcMixPostNormDevice(dev, downInject, up);
}

std::expected<void, APIError> Qwen4ExpModelRunner::runPleLayer(
    DeviceSlot& dev,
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

    if (auto ok = dev.backend->upload(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->download(dev.bufPleKey, std::as_writable_bytes(std::span(m_hPleKey))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = dev.backend->download(dev.bufPleVal, std::as_writable_bytes(std::span(m_hPleVal))); !ok)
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
    DeviceSlot& dev,
    const LayerWeights& layer)
{
    const std::size_t nExp = m_config.expertCount;
    const std::size_t topK = m_config.expertUsedCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t ff = m_config.expertFfnDim;

    if (layer.moeOnDevice) {
        // 100% async GPU Sparse MoE + gated shared expert path (0 host↔device syncs, REQ-008, REQ-019-01).
        if (auto ok = matVec(dev, dev.bufRouterLogits, layer.routerWeightDev, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->moeTopKRouter(dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, nExp, topK); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        const bool canFuseSwiGlu = (layer.gateExps.type == layer.upExps.type)
            && (layer.gateExps.type == Gguf::TensorType::Q4_K
                || layer.gateExps.type == Gguf::TensorType::Q5_K
                || layer.gateExps.type == Gguf::TensorType::IQ4_XS);
        const bool useTiered = (layer.expertRemapDev != Compute::invalidBufferId);
        if (canFuseSwiGlu) {
            // Single fused Wave32 gate+up+SwiGLU dispatch reusing activation loads (REQ-008, REQ-019-01).
            if (useTiered) {
                if (auto ok = dev.backend->moeFusedSwiGluTiered(dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            } else {
                if (auto ok = dev.backend->moeFusedSwiGlu(dev.bufMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
        } else {
            if (useTiered) {
                if (auto ok = dev.backend->moeMatVecTiered(dev.bufMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->moeMatVecTiered(dev.bufMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            } else {
                if (auto ok = dev.backend->moeMatVec(dev.bufMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->moeMatVec(dev.bufMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * ff); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (useTiered) {
            if (auto ok = dev.backend->moeMatVecTiered(dev.bufMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else {
            if (auto ok = dev.backend->moeMatVec(dev.bufMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        bool shFused = false;
        if (layer.gateShexp.type == layer.upShexp.type && layer.gateShexp.cols == hidden) {
            std::expected<void, Compute::ErrorCode> fr = std::unexpected(Compute::ErrorCode::NotSupported);
            if (layer.gateShexp.type == Gguf::TensorType::Q8_0 && (hidden % 32) == 0)
                fr = dev.backend->fusedSwiGluQ80(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, m_config.sharedExpertFfnDim, hidden);
            else if ((hidden % 256) == 0 && layer.gateShexp.type == Gguf::TensorType::Q4_K)
                fr = dev.backend->fusedSwiGluQ4K(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, m_config.sharedExpertFfnDim, hidden);
            else if ((hidden % 256) == 0 && layer.gateShexp.type == Gguf::TensorType::Q5_K)
                fr = dev.backend->fusedSwiGluQ5K(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, m_config.sharedExpertFfnDim, hidden);
            else if ((hidden % 256) == 0 && layer.gateShexp.type == Gguf::TensorType::Q6_K)
                fr = dev.backend->fusedSwiGluQ6K(dev.bufShGate, layer.gateShexp.id, layer.upShexp.id, dev.bufMixed, m_config.sharedExpertFfnDim, hidden);
            if (fr)
                shFused = true;
            else if (fr.error() != Compute::ErrorCode::NotSupported)
                return std::unexpected(runnerError(std::string(Compute::describeError(fr.error()))));
        }
        if (!shFused) {
            if (auto ok = matVec(dev, dev.bufShGate, layer.gateShexp, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(dev, dev.bufShUp, layer.upShexp, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, m_config.sharedExpertFfnDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matVec(dev, dev.bufShGateScalar, layer.sharedGateWeightDev, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->moeWeightedCombine(dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, hidden, topK); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        return { };
    }

    // Hybrid CPU MoE fallback overlapped with async GPU shared expert.
    if (auto ok = matVec(dev, dev.bufShGate, layer.gateShexp, dev.bufMixed); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(dev, dev.bufShUp, layer.upShexp, dev.bufMixed); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, m_config.sharedExpertFfnDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matVec(dev, dev.bufBlockOut, layer.downShexp, dev.bufShGate); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->download(dev.bufMixed, std::as_writable_bytes(std::span(m_hMixed))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    float maxLogit = -std::numeric_limits<float>::infinity();
    for (std::size_t e = 0; e < nExp; ++e) {
        const float* w = layer.routerWeight.data() + e * hidden;
        float dot = 0.0F;
        for (std::size_t d = 0; d < hidden; ++d)
            dot += w[d] * m_hMixed[d];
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

    m_expertPool.parallelFor(topK, [&](std::size_t k) {
        const std::size_t e = topIds[k];
        const std::byte* gBase = layer.gateExps.data + e * ff * layer.gateExps.rowBytes;
        const std::byte* uBase = layer.upExps.data + e * ff * layer.upExps.rowBytes;
        const std::byte* dBase = layer.downExps.data + e * hidden * layer.downExps.rowBytes;
        float* inter = m_hExpInter[k].data();
        float* out = m_hExpOut[k].data();
        for (std::size_t r = 0; r < ff; ++r) {
            const float g = Compute::dotQuantizedRow(gBase + r * layer.gateExps.rowBytes, layer.gateExps.type, m_hMixed.data(), hidden);
            const float u = Compute::dotQuantizedRow(uBase + r * layer.upExps.rowBytes, layer.upExps.type, m_hMixed.data(), hidden);
            inter[r] = silu(g) * u;
        }
        for (std::size_t r = 0; r < hidden; ++r)
            out[r] = Compute::dotQuantizedRow(dBase + r * layer.downExps.rowBytes, layer.downExps.type, inter, ff);
    });

    if (auto ok = dev.backend->download(dev.bufBlockOut, std::as_writable_bytes(std::span(m_hShOut))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    float shDot = 0.0F;
    for (std::size_t d = 0; d < hidden; ++d)
        shDot += layer.sharedGateWeight[d] * m_hMixed[d];
    const float shScale = sigmoid(shDot);

    for (std::size_t d = 0; d < hidden; ++d) {
        float acc = m_hShOut[d] * shScale;
        for (std::size_t k = 0; k < topK; ++k)
            acc += m_hExpOut[k][d] * topWeights[k];
        m_hBlockOut[d] = acc;
    }
    if (auto ok = dev.backend->upload(dev.bufBlockOut, std::as_bytes(std::span(m_hBlockOut))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    if (m_tensorParallel)
        return forwardTokenTp(tokenId, position, computeLogits);
    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    if (tokenId >= m_config.vocabSize)
        return std::unexpected(runnerError("Token ID out of range", "invalid_token"));
    if (auto ok = ensureKvCapacity(position + 1); !ok)
        return std::unexpected(ok.error());

    // Tile the single token embedding across all `hcCount` Hyper-Connection residual streams and upload once.
    const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tokenId) * m_tokEmbd.rowBytes;
    if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, m_hResHc.data()))
        return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
    for (std::size_t s = 1; s < hc; ++s)
        std::memcpy(m_hResHc.data() + s * hidden, m_hResHc.data(), hidden * sizeof(float));

    std::size_t curDev = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    // Pre-upload Layer-1 PLE embedding before layer 0 so GPU0 never stalls on a mid-queue CL_TRUE write (REQ-008, REQ-019-01).
    std::size_t preUploadedPleLayer = m_layers.size();
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const LayerWeights& l = m_layers[il];
        if (l.hasPle && l.pleConvRingDev != Compute::invalidBufferId && l.deviceIdx == curDev) {
            if (preUploadedPleLayer != m_layers.size()) {
                preUploadedPleLayer = m_layers.size();
                break;
            }
            preUploadedPleLayer = il;
        }
    }
    if (preUploadedPleLayer < m_layers.size()) {
        if (auto ok = preparePleEmbeddingHost(tokenId); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufPleEmb, std::as_bytes(std::span(m_hPleEmb))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    bool normReady = false;
    std::size_t layersOnCurDev = 0;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.deviceIdx != curDev) {
            // Single 32 KiB residual transfer at pipeline-parallel device boundary (REQ-008, REQ-019-01).
            if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufResHc, std::as_writable_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            curDev = l.deviceIdx;
            if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
            layersOnCurDev = 0;
        }
        DeviceSlot& dev = m_devices[curDev];

        if (m_dflash && il < m_dflashLayerSlot.size() && m_dflashLayerSlot[il] >= 0) {
            if (auto ok = tapDflashLayer(dev, il, dev.bufResHc, 1); !ok)
                return std::unexpected(ok.error());
        }

        if (l.hasPle) {
            if (l.pleConvRingDev != Compute::invalidBufferId) {
                if (auto ok = runPleLayerDevice(dev, l, tokenId, il == preUploadedPleLayer); !ok)
                    return std::unexpected(ok.error());
            } else {
                if (auto ok = dev.backend->download(dev.bufResHc, std::as_writable_bytes(std::span(m_hResHc))); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = runPleLayer(dev, m_hResHc, l, tokenId); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = dev.backend->upload(dev.bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            normReady = false;
        }

        if (normReady) {
            if (auto ok = runHcMixPostNormDevice(dev, l.hcAttnDownInject, l.hcAttnUp); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = runHcMixDevice(dev, l.hcAttnNormDev, l.hcAttnNormElems, l.hcAttnDownInject, l.hcAttnUp); !ok)
                return std::unexpected(ok.error());
        }

        if (l.isRecurrent) {
            if (auto ok = matVec(dev, dev.bufQkvGate, l.attnQkvGate, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(dev, dev.bufBetaAlpha, l.ssmBetaAlpha, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            // Zero-copy slice reads directly from bufQkvGate[0..convDim) and bufBetaAlpha[0/ssmTimeStepRank].
            if (auto ok = dev.backend->causalConv1dSilu(dev.bufConvOut, l.convState, dev.bufQkvGate, l.ssmConv1d.id, convDim, m_config.ssmConvKernel); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->deltaNetPrepare(
                    dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta,
                    dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, l.ssmDtBias.id, l.ssmA.id,
                    m_config.ssmGroupCount, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps,
                    m_config.ssmTimeStepRank);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->gatedDeltaNetStep(
                    dev.bufGdnOut, l.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta,
                    m_config.ssmTimeStepRank, m_config.ssmStateSize);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            // qwen4exp uses sigmoid output gating on GDN (unlike Qwen3.5's SiLU output gate); read z-gate at offset convDim.
            if (auto ok = dev.backend->headRmsNormSigmoidMul(dev.bufGdnOut, dev.bufGdnOut, dev.bufQkvGate, l.ssmNorm.id, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps, convDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matVec(dev, dev.bufBlockOut, l.ssmOut, dev.bufGdnOut); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = matVec(dev, dev.bufQFull, l.attnQ, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(dev, dev.bufK, l.attnK, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matVec(dev, dev.bufV, l.attnV, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->splitInterleaved(dev.bufQ, dev.bufQGate, dev.bufQFull, m_config.numQHeads, m_config.headDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->headRmsNormRope(dev.bufQ, dev.bufQ, l.attnQNorm.id, m_config.numQHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim, 1, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->kNormRopeKvStore(l.kCache, l.vCache, dev.bufK, dev.bufV, l.attnKNorm.id, m_config.numKVHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim, 1, eps, m_options.kvCacheType); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (l.hasQsa) {
                const std::size_t idxDim = m_config.indexerKeyLength;
                const std::size_t idxHeads = m_config.indexerHeadCount;
                const std::size_t cr = m_config.indexerCompressRatio;
                const std::size_t topPools = m_config.indexerTopK / cr;
                const std::size_t maxSel = topPools * cr + (cr - 1);
                if (auto ok = matVec(dev, dev.bufIdxKRaw, l.indexKProj, dev.bufMixed); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = dev.backend->qsaAppendAndPoolKeys(l.idxKPoolCache, l.idxKRawRing, dev.bufIdxKRaw, l.indexKNorm.id, position, 1, idxDim, cr, 0, m_config.ropeFreqBase, m_config.ropeDim, eps); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (position + 1 > m_config.indexerTopK) {
                    if (auto ok = matVec(dev, dev.bufIdxQ, l.indexQProj, dev.bufMixed); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = dev.backend->headRmsNormRope(dev.bufIdxQ, dev.bufIdxQ, l.indexQNorm.id, idxHeads, idxDim, position, m_config.ropeFreqBase, m_config.ropeDim, 1, eps); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->qsaScoreAndSelectTopK(dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, l.idxKPoolCache, position, 1, idxHeads, idxDim, cr, m_config.indexerTopK); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->gqaAttentionSparse(dev.bufAttnOut, dev.bufQ, l.kCache, l.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, maxSel, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                } else {
                    if (auto ok = dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, position + 1, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
            } else if (auto ok = dev.backend->gqaAttention(
                           dev.bufAttnOut, dev.bufQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads,
                           m_config.headDim, position + 1, attnScale, m_options.kvCacheType);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matVec(dev, dev.bufBlockOut, l.attnOutput, dev.bufAttnOut); !ok)
                return std::unexpected(ok.error());
        }

        // Fuse residual inject with the next FFN Hyper-Connection grouped RMSNorm (REQ-008, REQ-019-01).
        if (auto ok = dev.backend->hcResidualInjectAndNorm(
                dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, l.hcFfnNormDev,
                m_config.hcLowRank, hc, hidden, l.hcFfnNormElems == hidden, eps, hc);
            !ok) {
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = runHcMixPostNormDevice(dev, l.hcFfnDownInject, l.hcFfnUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = runMoeFfn(dev, l); !ok)
            return std::unexpected(ok.error());

        if (il + 1 < m_layers.size() && m_layers[il + 1].deviceIdx == curDev && !m_layers[il + 1].hasPle) {
            const LayerWeights& next = m_layers[il + 1];
            if (auto ok = dev.backend->hcResidualInjectAndNorm(
                    dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, next.hcAttnNormDev,
                    m_config.hcLowRank, hc, hidden, next.hcAttnNormElems == hidden, eps, hc);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            normReady = true;
        } else if (il + 1 == m_layers.size() && computeLogits && curDev == m_outputDeviceIdx) {
            if (auto ok = dev.backend->hcResidualInjectAndNorm(
                    dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, m_outputHcNormDev,
                    m_config.hcLowRank, hc, hidden, m_outputHcNormElems == hidden, eps, hc);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            normReady = true;
        } else {
            if (auto ok = dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, m_config.hcLowRank, hc, hidden); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
        }
        if (layersOnCurDev == 0 || (layersOnCurDev % 4) == 0)
            (void)dev.backend->flush();
        ++layersOnCurDev;
    }

    m_tokHistory.push_back(tokenId);
    if (!computeLogits && !m_mtpActive)
        return { };

    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
    if (curDev != m_outputDeviceIdx) {
        if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufResHc, std::as_writable_bytes(std::span(m_hResHc))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = outDev.backend->upload(outDev.bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        normReady = false;
    }
    if (computeLogits) {
        if (normReady) {
            if (auto ok = runHcMixPostNormDevice(outDev, m_outputHcDown, m_outputHcUp); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = runHcMixDevice(outDev, m_outputHcNormDev, m_outputHcNormElems, m_outputHcDown, m_outputHcUp); !ok)
                return std::unexpected(ok.error());
        }
        if (auto ok = matVec(outDev, outDev.bufLogits, m_lmHead, outDev.bufMixed); !ok)
            return std::unexpected(ok.error());
    }
    if (m_mtpActive && m_mtp) {
        const std::size_t hcDim = hc * hidden;
        if (auto ok = outDev.backend->copyBuffer(outDev.bufMtpChainHidden, outDev.bufResHc, hcDim * sizeof(float)); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (position > 0) {
            if (auto ok = runMtpForward(std::span(&tokenId, 1), false, false, position - 1, position, false); !ok)
                return std::unexpected(ok.error());
        }
        if (auto ok = outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcDim * sizeof(float)); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::matMat(
    DeviceSlot& dev,
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId mat,
    std::size_t batch) noexcept
{
    if (batch == 1)
        return matVec(dev, dst, w, mat);
    std::expected<void, Compute::ErrorCode> res;
    switch (w.type) {
    case Gguf::TensorType::F32:
        res = dev.backend->matMatF32(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q8_0:
        res = dev.backend->matMatQ80(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q4_K:
        res = dev.backend->matMatQ4K(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q5_K:
        res = dev.backend->matMatQ5K(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::Q6_K:
        res = dev.backend->matMatQ6K(dst, w.id, mat, w.rows, w.cols, batch);
        break;
    case Gguf::TensorType::F16:
        res = dev.backend->matMatF16(dst, w.id, mat, w.rows, w.cols, batch);
        break;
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
        return std::unexpected(runnerError("Unsupported device matMat weight type", "unsupported_type"));
    }
    if (!res)
        return std::unexpected(runnerError(std::string(Compute::describeError(res.error())), "matmat_failed"));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::ensureBatchBuffers(
    DeviceSlot& dev,
    bool needsPle) noexcept
{
    if (dev.batchAllocated)
        return { };
    const Qwen4ExpConfig& c = m_config;
    // Ensure batch scratch covers both prefill chunks and speculative verify windows (REQ-020-02, REQ-021-02).
    const std::size_t B = std::clamp<std::size_t>(std::max(m_options.maxPrefillBatch, kMaxSpecBatch), 1, kMaxPrefillBatch);
    const std::size_t hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
    const std::size_t effSsmG = m_tensorParallel ? m_tpLocalSsmG : static_cast<std::size_t>(c.ssmGroupCount);
    const std::size_t effSsmV = m_tensorParallel ? m_tpLocalSsmV : static_cast<std::size_t>(c.ssmTimeStepRank);
    const std::size_t effQHeads = m_tensorParallel ? m_tpLocalQHeads : static_cast<std::size_t>(c.numQHeads);
    const std::size_t effKvHeads = m_tensorParallel ? m_tpLocalKVHeads : static_cast<std::size_t>(c.numKVHeads);
    const std::size_t effExpFfn = m_tensorParallel ? m_tpLocalExpFfn : static_cast<std::size_t>(c.expertFfnDim);
    const std::size_t effShFfn = m_tensorParallel ? m_tpLocalShFfn : static_cast<std::size_t>(c.sharedExpertFfnDim);
    const std::size_t keyDim = effSsmG * c.ssmStateSize;
    const std::size_t valDim = effSsmV * c.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = effQHeads * c.headDim;
    const std::size_t kvDim = effKvHeads * c.headDim;
    const std::size_t pleTotalDim = static_cast<std::size_t>(c.pleHeadOffsets.size()) * c.pleEmbedDim;
    const std::size_t topK = c.expertUsedCount;

    auto allocF32 = [&](std::size_t elems, Compute::BufferId& out) -> bool {
        if (out != Compute::invalidBufferId)
            return true;
        auto id = dev.backend->allocate(elems * sizeof(float));
        if (!id)
            return false;
        out = *id;
        return true;
    };

    if (!allocF32(B * hcDim, dev.bufBatchResHc)
        || !allocF32(B * hcDim, dev.bufBatchHcIn)
        || !allocF32(B * (c.hcLowRank + c.hcCount), dev.bufBatchHcLo)
        || !allocF32(B * c.hcLowRank, dev.bufBatchHcLoOnly)
        || !allocF32(B * hcDim, dev.bufBatchHcGate)
        || !allocF32(B * c.hiddenDim, dev.bufBatchMixed)
        || !allocF32(B * c.hiddenDim, dev.bufBatchBlockOut)
        || !allocF32(B * c.expertCount, dev.bufBatchRouterLogits)
        || !allocF32(B * topK, dev.bufBatchExpWeights)
        || !allocF32(B, dev.bufBatchShGateScalar)
        || !allocF32(B * topK * effExpFfn, dev.bufBatchMoeGate)
        || !allocF32(B * topK * effExpFfn, dev.bufBatchMoeUp)
        || !allocF32(B * topK * c.hiddenDim, dev.bufBatchMoeOut)
        || !allocF32(B * (convDim + valDim), dev.bufBatchQkvGate)
        || !allocF32(B * convDim, dev.bufBatchQkv)
        || !allocF32(B * valDim, dev.bufBatchZGate)
        || !allocF32(B * effSsmV * 2, dev.bufBatchBetaAlpha)
        || !allocF32(B * effSsmV, dev.bufBatchBetaRaw)
        || !allocF32(B * effSsmV, dev.bufBatchAlphaRaw)
        || !allocF32(B * convDim, dev.bufBatchConvOut)
        || !allocF32(B * valDim, dev.bufBatchGdnQ)
        || !allocF32(B * valDim, dev.bufBatchGdnK)
        || !allocF32(B * valDim, dev.bufBatchGdnV)
        || !allocF32(B * effSsmV, dev.bufBatchDecay)
        || !allocF32(B * effSsmV, dev.bufBatchBeta)
        || !allocF32(B * valDim, dev.bufBatchGdnOut)
        || !allocF32(B * qDim * 2, dev.bufBatchQFull)
        || !allocF32(B * qDim, dev.bufBatchQ)
        || !allocF32(B * qDim, dev.bufBatchQGate)
        || !allocF32(B * kvDim, dev.bufBatchK)
        || !allocF32(B * kvDim, dev.bufBatchV)
        || !allocF32(B * qDim, dev.bufBatchAttnOut)
        || !allocF32(B * effShFfn, dev.bufBatchShGate)
        || !allocF32(B * effShFfn, dev.bufBatchShUp)) {
        return std::unexpected(runnerError("Failed to allocate batched prefill scratch buffers", "alloc_failed"));
    }
    if (m_tensorParallel && dev.bufBatchAllReduceF16 == Compute::invalidBufferId) {
        auto id = dev.backend->allocate(B * c.hiddenDim * sizeof(std::uint16_t));
        if (!id)
            return std::unexpected(runnerError("Failed to allocate TP FP16 All-Reduce buffer", "alloc_failed"));
        dev.bufBatchAllReduceF16 = *id;
    }
    if (dev.bufBatchExpIds == Compute::invalidBufferId) {
        auto id = dev.backend->allocate(B * topK * sizeof(std::uint32_t));
        if (!id)
            return std::unexpected(runnerError("Failed to allocate batched expert index buffer", "alloc_failed"));
        dev.bufBatchExpIds = *id;
    }
    if (dev.bufBatchExpOffsets == Compute::invalidBufferId) {
        auto id = dev.backend->allocate((c.expertCount + 1) * sizeof(std::uint32_t));
        if (!id)
            return std::unexpected(runnerError("Failed to allocate batched expert offset buffer", "alloc_failed"));
        dev.bufBatchExpOffsets = *id;
    }
    if (dev.bufBatchSortedSlots == Compute::invalidBufferId) {
        auto id = dev.backend->allocate(B * topK * sizeof(std::uint32_t));
        if (!id)
            return std::unexpected(runnerError("Failed to allocate batched sorted slot buffer", "alloc_failed"));
        dev.bufBatchSortedSlots = *id;
    }
    if (needsPle && pleTotalDim > 0) {
        if (!allocF32(B * pleTotalDim, dev.bufBatchPleEmb)
            || !allocF32(B * hcDim, dev.bufBatchPleKey)
            || !allocF32(B * c.hiddenDim, dev.bufBatchPleVal)
            || !allocF32(B * hcDim, dev.bufBatchPleGated)
            || !allocF32(B * hcDim, dev.bufBatchPleConvIn)) {
            return std::unexpected(runnerError("Failed to allocate batched PLE scratch buffers", "alloc_failed"));
        }
    }
    if (m_mtpActive) {
        if (!allocF32(B * c.hiddenDim, dev.bufBatchMtpENorm)
            || !allocF32(B * hcDim * 2, dev.bufBatchMtpEhIn)) {
            return std::unexpected(runnerError("Failed to allocate batched MTP scratch buffers", "alloc_failed"));
        }
    }
    if (m_qsaActive && c.indexerHeadCount > 0 && c.indexerKeyLength > 0 && c.indexerCompressRatio > 0 && c.indexerTopK > 0) {
        const std::size_t idxDim = c.indexerKeyLength;
        const std::size_t idxHeads = c.indexerHeadCount;
        const std::size_t topPools = c.indexerTopK / c.indexerCompressRatio;
        const std::size_t maxSel = topPools * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
        if (!allocF32(idxDim, dev.bufIdxKRaw)
            || !allocF32(idxHeads * idxDim, dev.bufIdxQ)
            || !allocF32(B * idxDim, dev.bufBatchIdxKRaw)
            || !allocF32(B * idxHeads * idxDim, dev.bufBatchIdxQ)) {
            return std::unexpected(runnerError("Failed to allocate QSA float scratch buffers", "alloc_failed"));
        }
        if (dev.bufQsaSelIdx == Compute::invalidBufferId) {
            auto si = dev.backend->allocate(maxSel * sizeof(std::uint32_t));
            auto sc = dev.backend->allocate(sizeof(std::uint32_t));
            if (!si || !sc)
                return std::unexpected(runnerError("Failed to allocate QSA index scratch buffers", "alloc_failed"));
            dev.bufQsaSelIdx = *si;
            dev.bufQsaSelCnt = *sc;
        }
        if (dev.bufBatchQsaSelIdx == Compute::invalidBufferId) {
            auto bsi = dev.backend->allocate(B * maxSel * sizeof(std::uint32_t));
            auto bsc = dev.backend->allocate(B * sizeof(std::uint32_t));
            if (!bsi || !bsc)
                return std::unexpected(runnerError("Failed to allocate batched QSA index scratch buffers", "alloc_failed"));
            dev.bufBatchQsaSelIdx = *bsi;
            dev.bufBatchQsaSelCnt = *bsc;
        }
    }
    dev.batchAllocated = true;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runHcMixPostNormBatch(
    DeviceSlot& dev,
    const DeviceWeight& downInject,
    const DeviceWeight& up,
    std::size_t batch) noexcept
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t loDim = m_config.hcLowRank;

    if (auto ok = matMat(dev, dev.bufBatchHcLo, downInject, dev.bufBatchHcIn, batch); !ok)
        return std::unexpected(ok.error());
    // Write activated [batch, loDim] slice directly to bufBatchHcLoOnly (eliminates copy dispatch).
    if (auto ok = dev.backend->hcActivateLo(dev.bufBatchHcLo, loDim, hc, batch, dev.bufBatchHcLoOnly); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(dev, dev.bufBatchHcGate, up, dev.bufBatchHcLoOnly, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->hcCombineStreams(dev.bufBatchMixed, dev.bufBatchHcIn, dev.bufBatchHcGate, hc, h, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runHcMixBatch(
    DeviceSlot& dev,
    Compute::BufferId normWeightDev,
    std::size_t normElems,
    const DeviceWeight& downInject,
    const DeviceWeight& up,
    std::size_t batch) noexcept
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const bool broadcast = (normElems == h);

    if (auto ok = dev.backend->groupedRmsNorm(dev.bufBatchHcIn, dev.bufBatchResHc, normWeightDev, batch * hc, h, broadcast, m_config.rmsEps, hc); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return runHcMixPostNormBatch(dev, downInject, up, batch);
}

std::expected<void, APIError> Qwen4ExpModelRunner::syncPleRingToHost(DeviceSlot& dev, LayerWeights& layer)
{
    if (!layer.pleRingOnDevice || layer.pleConvRingDev == Compute::invalidBufferId || layer.pleHistLen == 0)
        return { };
    const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
    const std::size_t histLen = layer.pleHistLen;
    std::vector<float> raw(histLen * hcDim);
    if (auto ok = dev.backend->download(layer.pleConvRingDev, std::as_writable_bytes(std::span(raw))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    layer.pleConvHistory.resize(histLen * hcDim);
    for (std::size_t k = 0; k < histLen; ++k) {
        const std::size_t phys = (layer.pleRingHead + k) % histLen;
        std::memcpy(layer.pleConvHistory.data() + k * hcDim, raw.data() + phys * hcDim, hcDim * sizeof(float));
    }
    layer.pleRingOnDevice = false;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::syncPleRingToDevice(DeviceSlot& dev, LayerWeights& layer) noexcept
{
    if (layer.pleRingOnDevice || layer.pleConvRingDev == Compute::invalidBufferId || layer.pleHistLen == 0)
        return { };
    if (auto ok = dev.backend->upload(layer.pleConvRingDev, std::as_bytes(std::span(layer.pleConvHistory))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    layer.pleRingHead = 0;
    layer.pleRingOnDevice = true;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::preparePleEmbeddingHost(std::uint32_t tokenId) noexcept
{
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
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runPleLayerDevice(
    DeviceSlot& dev,
    LayerWeights& layer,
    std::uint32_t tokenId,
    bool pleEmbPreUploaded)
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t hcDim = hc * h;

    if (auto ok = syncPleRingToDevice(dev, layer); !ok)
        return std::unexpected(ok.error());

    if (!pleEmbPreUploaded) {
        if (auto ok = preparePleEmbeddingHost(tokenId); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->upload(dev.bufPleEmb, std::as_bytes(std::span(m_hPleEmb))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = matVec(dev, dev.bufPleKey, layer.pleKey, dev.bufPleEmb); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(dev, dev.bufPleVal, layer.pleValue, dev.bufPleEmb); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->pleNormGate(
            dev.bufPleGated, dev.bufResHc, dev.bufPleKey, dev.bufPleVal,
            layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, 1, m_config.rmsEps);
        !ok) {
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = dev.backend->groupedRmsNorm(dev.bufPleConvIn, dev.bufPleGated, layer.pleNormConvDev, hc, h, false, m_config.rmsEps, hc); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = dev.backend->pleCircularConv1dAdd(
            dev.bufResHc, dev.bufPleGated, dev.bufPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev,
            hcDim, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, 1);
        !ok) {
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    layer.pleRingHead = (layer.pleRingHead + 1) % layer.pleHistLen;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::preparePleEmbeddingBatchHost(
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> priorHistory,
    std::vector<float>& outEmb)
{
    const std::size_t batch = tokens.size();
    const std::size_t nGram = m_config.pleNgramSize;
    const std::size_t perGram = m_config.pleHeadsPerNgram;
    const std::size_t headDim = m_config.pleEmbedDim;
    const std::size_t pleTotalDim = m_config.pleHeadOffsets.size() * headDim;
    const std::uint64_t eos = m_config.pleEosTokenId;

    if (batch == 0 || pleTotalDim == 0)
        return { };
    outEmb.resize(batch * pleTotalDim);

    std::atomic<bool> outOfRange { false };
    std::atomic<bool> badType { false };
    auto fillRow = [&](std::size_t t) {
        std::array<std::uint64_t, 8> ctx { };
        ctx[0] = tokens[t];
        bool cut = false;
        const std::size_t totalPrev = priorHistory.size() + t;
        for (std::size_t s = 1; s < nGram && s < ctx.size(); ++s) {
            if (cut || s > totalPrev) {
                cut = true;
                ctx[s] = eos;
            } else {
                const std::size_t absIdx = totalPrev - s;
                const std::uint32_t prev = (absIdx < priorHistory.size())
                    ? priorHistory[absIdx]
                    : tokens[absIdx - priorHistory.size()];
                if (prev == eos) {
                    cut = true;
                    ctx[s] = eos;
                } else {
                    ctx[s] = prev;
                }
            }
        }
        float* embOut = outEmb.data() + t * pleTotalDim;
        for (std::size_t n = 2; n <= nGram; ++n) {
            std::uint64_t mixed = ctx[0] * m_config.pleMultipliers[0];
            for (std::size_t j = 1; j < n; ++j)
                mixed ^= ctx[j] * m_config.pleMultipliers[j];
            const std::size_t baseHead = (n - 2) * perGram;
            for (std::size_t g = 0; g < perGram; ++g) {
                const std::size_t hi = baseHead + g;
                const std::uint64_t row = (mixed % m_config.pleHeadVocabSizes[hi]) + m_config.pleHeadOffsets[hi];
                if (row >= m_pleTable.ne1) {
                    outOfRange.store(true, std::memory_order_relaxed);
                    return;
                }
                const std::byte* rowPtr = m_pleTable.data + static_cast<std::size_t>(row) * m_pleTable.rowBytes;
                if (!dequantizeRow(rowPtr, m_pleTable.type, headDim, embOut + hi * headDim)) {
                    badType.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };

    // REQ-008, REQ-019-01: Parallelize IQ4_NL PLE row dequantization across host pool for large prefill chunks.
    if (batch >= 32) {
        m_expertPool.parallelFor(batch, fillRow);
    } else {
        for (std::size_t t = 0; t < batch; ++t)
            fillRow(t);
    }
    if (outOfRange.load(std::memory_order_relaxed))
        return std::unexpected(runnerError("PLE row index out of range", "invalid_ple_row"));
    if (badType.load(std::memory_order_relaxed))
        return std::unexpected(runnerError("Unsupported PLE table format", "unsupported_type"));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runPleLayerBatchDevice(
    DeviceSlot& dev,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> priorHistory,
    bool pleEmbPreUploaded)
{
    const std::size_t batch = tokens.size();
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t hcDim = hc * h;

    if (auto ok = syncPleRingToDevice(dev, layer); !ok)
        return std::unexpected(ok.error());

    if (!pleEmbPreUploaded) {
        if (auto ok = preparePleEmbeddingBatchHost(tokens, priorHistory, dev.hBatchPleEmb); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(dev.hBatchPleEmb))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->pleNormGate(
            dev.bufBatchPleGated, dev.bufBatchResHc, dev.bufBatchPleKey, dev.bufBatchPleVal,
            layer.pleNormKeyDev, layer.pleNormQueryDev, hc, h, batch, m_config.rmsEps);
        !ok) {
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = dev.backend->groupedRmsNorm(dev.bufBatchPleConvIn, dev.bufBatchPleGated, layer.pleNormConvDev, batch * hc, h, false, m_config.rmsEps, hc); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = dev.backend->pleCircularConv1dAdd(
            dev.bufBatchResHc, dev.bufBatchPleGated, dev.bufBatchPleConvIn, layer.pleConvRingDev, layer.pleConv1dDev,
            hcDim, layer.pleHistLen, layer.pleRingHead, m_config.pleConvKernel, m_config.pleNgramSize, batch);
        !ok) {
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    layer.pleRingHead = (layer.pleRingHead + batch) % layer.pleHistLen;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runPleLayerBatch(
    DeviceSlot& dev,
    std::vector<float>& resHcBatch,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens,
    bool captureSnaps)
{
    if (layer.pleRingOnDevice) {
        if (auto ok = syncPleRingToHost(dev, layer); !ok)
            return std::unexpected(ok.error());
    }
    const std::size_t batch = tokens.size();
    const std::size_t hc = m_config.hcCount;
    const std::size_t h = m_config.hiddenDim;
    const std::size_t hcDim = hc * h;
    const std::size_t nGram = m_config.pleNgramSize;
    const std::size_t perGram = m_config.pleHeadsPerNgram;
    const std::size_t headDim = m_config.pleEmbedDim;
    const std::size_t pleTotalDim = m_config.pleHeadOffsets.size() * headDim;
    const std::uint64_t eos = m_config.pleEosTokenId;

    m_hBatchPleEmb.resize(batch * pleTotalDim);
    m_hBatchPleKey.resize(batch * hcDim);
    m_hBatchPleVal.resize(batch * h);

    // Gather n-gram embeddings across the batch using prior m_tokHistory + in-batch prefix tokens.
    for (std::size_t t = 0; t < batch; ++t) {
        std::array<std::uint64_t, 8> ctx { };
        ctx[0] = tokens[t];
        bool cut = false;
        const std::size_t totalPrev = m_tokHistory.size() + t;
        for (std::size_t s = 1; s < nGram && s < ctx.size(); ++s) {
            if (cut || s > totalPrev) {
                cut = true;
                ctx[s] = eos;
            } else {
                const std::size_t absIdx = totalPrev - s;
                const std::uint32_t prev = (absIdx < m_tokHistory.size())
                    ? m_tokHistory[absIdx]
                    : tokens[absIdx - m_tokHistory.size()];
                if (prev == eos) {
                    cut = true;
                    ctx[s] = eos;
                } else {
                    ctx[s] = prev;
                }
            }
        }
        float* embOut = m_hBatchPleEmb.data() + t * pleTotalDim;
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
                if (!dequantizeRow(rowPtr, m_pleTable.type, headDim, embOut + hi * headDim))
                    return std::unexpected(runnerError("Unsupported PLE table format", "unsupported_type"));
            }
        }
    }

    if (auto ok = dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(m_hBatchPleEmb))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(dev, dev.bufBatchPleKey, layer.pleKey, dev.bufBatchPleEmb, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(dev, dev.bufBatchPleVal, layer.pleValue, dev.bufBatchPleEmb, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->download(dev.bufBatchPleKey, std::as_writable_bytes(std::span(m_hBatchPleKey))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = dev.backend->download(dev.bufBatchPleVal, std::as_writable_bytes(std::span(m_hBatchPleVal))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    const float scale = 1.0F / std::sqrt(static_cast<float>(h));
    const std::size_t kern = m_config.pleConvKernel;
    const std::size_t dil = m_config.pleNgramSize;
    const std::size_t histLen = (kern - 1) * dil;
    for (std::size_t t = 0; t < batch; ++t) {
        float* resHc = resHcBatch.data() + t * hcDim;
        float* pleKey = m_hBatchPleKey.data() + t * hcDim;
        const float* pleVal = m_hBatchPleVal.data() + t * h;
        groupedRmsNorm(pleKey, layer.pleNormKey, hc, h, m_config.rmsEps, pleKey);
        groupedRmsNorm(resHc, layer.pleNormQuery, hc, h, m_config.rmsEps, m_hPleQNorm.data());
        for (std::size_t s = 0; s < hc; ++s) {
            const std::size_t base = s * h;
            float dot = 0.0F;
            for (std::size_t d = 0; d < h; ++d)
                dot += pleKey[base + d] * m_hPleQNorm[base + d];
            dot *= scale;
            const float mag = std::sqrt(std::max(std::abs(dot), 1e-6F));
            const float sgn = (dot > 0.0F) ? 1.0F : ((dot < 0.0F) ? -1.0F : 0.0F);
            const float gate = sigmoid(sgn * mag);
            for (std::size_t d = 0; d < h; ++d)
                m_hPleGated[base + d] = pleVal[d] * gate;
        }
        groupedRmsNorm(m_hPleGated.data(), layer.pleNormConv, hc, h, m_config.rmsEps, m_hPleConvIn.data());
        for (std::size_t c = 0; c < hcDim; ++c) {
            float acc = layer.pleConv1d[c * kern + (kern - 1)] * m_hPleConvIn[c];
            for (std::size_t k = 0; k + 1 < kern; ++k)
                acc += layer.pleConv1d[c * kern + k] * layer.pleConvHistory[(k * dil) * hcDim + c];
            resHc[c] += m_hPleGated[c] + silu(acc);
        }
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
        if (captureSnaps && t + 1 < batch && t < layer.pleConvHistorySnaps.size())
            layer.pleConvHistorySnaps[t] = layer.pleConvHistory;
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runMoeFfnBatch(
    DeviceSlot& dev,
    const LayerWeights& layer,
    std::size_t batch)
{
    const std::size_t nExp = m_config.expertCount;
    const std::size_t topK = m_config.expertUsedCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t ff = m_config.expertFfnDim;
    const std::size_t active = batch * topK;

    if (layer.moeOnDevice) {
        // 100% async GPU batched Sparse MoE + WMMA shared expert path (0 host↔device syncs, REQ-008, REQ-019-01).
        if (auto ok = matMat(dev, dev.bufBatchRouterLogits, layer.routerWeightDev, dev.bufBatchMixed, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->moeTopKRouter(dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, nExp, topK, batch); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        const bool canFuseSwiGlu = (layer.gateExps.type == layer.upExps.type)
            && (layer.gateExps.type == Gguf::TensorType::Q4_K
                || layer.gateExps.type == Gguf::TensorType::Q5_K
                || layer.gateExps.type == Gguf::TensorType::IQ4_XS);
        const bool useTiered = (layer.expertRemapDev != Compute::invalidBufferId);
        if (batch >= 2 && !useTiered) {
            // Build CSR expert schedule once per layer and run tiled RDNA 4 WMMA grouped GEMMs (REQ-008, REQ-019-01).
            if (auto ok = dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, nExp); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (canFuseSwiGlu) {
                if (auto ok = dev.backend->moeGroupedFusedSwiGlu(dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, ff, hidden, nExp, active, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            } else {
                if (auto ok = dev.backend->moeGroupedMatMul(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, ff, hidden, nExp, active, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->moeGroupedMatMul(dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, ff, hidden, nExp, active, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * ff); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->moeGroupedMatMul(dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, hidden, ff, nExp, active, 1); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else if (useTiered) {
            if (canFuseSwiGlu) {
                if (auto ok = dev.backend->moeFusedSwiGluTiered(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, ff, hidden, active, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            } else {
                if (auto ok = dev.backend->moeMatVecTiered(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExpsHost, layer.expertRemapDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, ff, hidden, active, false, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->moeMatVecTiered(dev.bufBatchMoeUp, layer.upExpsDev, layer.upExpsHost, layer.expertRemapDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, ff, hidden, active, false, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * ff); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->moeMatVecTiered(dev.bufBatchMoeOut, layer.downExpsDev, layer.downExpsHost, layer.expertRemapDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, hidden, ff, active, true, 1); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else {
            if (canFuseSwiGlu) {
                if (auto ok = dev.backend->moeFusedSwiGlu(dev.bufBatchMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, ff, hidden, active, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            } else {
                if (auto ok = dev.backend->moeMatVec(dev.bufBatchMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, ff, hidden, active, false, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->moeMatVec(dev.bufBatchMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, ff, hidden, active, false, topK); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * ff); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->moeMatVec(dev.bufBatchMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, hidden, ff, active, true, 1); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = matMat(dev, dev.bufBatchShGate, layer.gateShexp, dev.bufBatchMixed, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(dev, dev.bufBatchShUp, layer.upShexp, dev.bufBatchMixed, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * m_config.sharedExpertFfnDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(dev, dev.bufBatchBlockOut, layer.downShexp, dev.bufBatchShGate, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(dev, dev.bufBatchShGateScalar, layer.sharedGateWeightDev, dev.bufBatchMixed, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->moeWeightedCombine(dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, hidden, topK, batch); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        return { };
    }

    // Hybrid CPU MoE fallback overlapped with async GPU batched shared expert.
    if (auto ok = matMat(dev, dev.bufBatchShGate, layer.gateShexp, dev.bufBatchMixed, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(dev, dev.bufBatchShUp, layer.upShexp, dev.bufBatchMixed, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * m_config.sharedExpertFfnDim); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(dev, dev.bufBatchBlockOut, layer.downShexp, dev.bufBatchShGate, batch); !ok)
        return std::unexpected(ok.error());

    m_hBatchMixed.resize(batch * hidden);
    m_hBatchBlockOut.resize(batch * hidden);
    m_hBatchShOut.resize(batch * hidden);
    if (auto ok = dev.backend->download(dev.bufBatchMixed, std::as_writable_bytes(std::span(m_hBatchMixed))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = dev.backend->download(dev.bufBatchBlockOut, std::as_writable_bytes(std::span(m_hBatchShOut))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    for (std::size_t t = 0; t < batch; ++t) {
        const float* mixed = m_hBatchMixed.data() + t * hidden;
        const float* shOut = m_hBatchShOut.data() + t * hidden;
        float* blkOut = m_hBatchBlockOut.data() + t * hidden;
        float maxLogit = -std::numeric_limits<float>::infinity();
        for (std::size_t e = 0; e < nExp; ++e) {
            const float* w = layer.routerWeight.data() + e * hidden;
            float dot = 0.0F;
            for (std::size_t d = 0; d < hidden; ++d)
                dot += w[d] * mixed[d];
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

        m_expertPool.parallelFor(topK, [&](std::size_t k) {
            const std::size_t e = topIds[k];
            const std::byte* gBase = layer.gateExps.data + e * ff * layer.gateExps.rowBytes;
            const std::byte* uBase = layer.upExps.data + e * ff * layer.upExps.rowBytes;
            const std::byte* dBase = layer.downExps.data + e * hidden * layer.downExps.rowBytes;
            float* inter = m_hExpInter[k].data();
            float* out = m_hExpOut[k].data();
            for (std::size_t r = 0; r < ff; ++r) {
                const float g = Compute::dotQuantizedRow(gBase + r * layer.gateExps.rowBytes, layer.gateExps.type, mixed, hidden);
                const float u = Compute::dotQuantizedRow(uBase + r * layer.upExps.rowBytes, layer.upExps.type, mixed, hidden);
                inter[r] = silu(g) * u;
            }
            for (std::size_t r = 0; r < hidden; ++r)
                out[r] = Compute::dotQuantizedRow(dBase + r * layer.downExps.rowBytes, layer.downExps.type, inter, ff);
        });

        float shDot = 0.0F;
        for (std::size_t d = 0; d < hidden; ++d)
            shDot += layer.sharedGateWeight[d] * mixed[d];
        const float shScale = sigmoid(shDot);
        for (std::size_t d = 0; d < hidden; ++d) {
            float acc = shOut[d] * shScale;
            for (std::size_t k = 0; k < topK; ++k)
                acc += m_hExpOut[k][d] * topWeights[k];
            blkOut[d] = acc;
        }
    }
    if (auto ok = dev.backend->upload(dev.bufBatchBlockOut, std::as_bytes(std::span(m_hBatchBlockOut))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::ensureKvCapacity(std::size_t requiredTokens) noexcept
{
    if (m_tensorParallel || requiredTokens == 0)
        return { };
    const std::size_t kvRowBytes = Compute::kvCacheRowBytes(
        m_options.kvCacheType,
        static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    if (kvRowBytes == 0)
        return { };
    const std::size_t kGrowStep = std::max<std::size_t>(1, m_options.kvGrowStep);
    for (LayerWeights& l : m_layers) {
        if (l.isRecurrent || l.kCache == Compute::invalidBufferId || l.kvCapacity >= requiredTokens)
            continue;
        // Geometric growth (at least kGrowStep) avoids repeated allocate+copy+clFinish stalls up to 131K (REQ-019-01).
        std::size_t newCap = l.kvCapacity;
        while (newCap < requiredTokens) {
            const std::size_t byStep = (newCap <= std::numeric_limits<std::size_t>::max() - kGrowStep)
                ? (newCap + kGrowStep)
                : m_options.maxContextTokens;
            const std::size_t byDouble = (newCap > 0 && newCap <= std::numeric_limits<std::size_t>::max() / 2)
                ? (newCap * 2)
                : byStep;
            newCap = std::max(byStep, byDouble);
            if (newCap >= m_options.maxContextTokens)
                break;
        }
        newCap = std::min<std::size_t>(newCap, m_options.maxContextTokens);
        if (newCap <= l.kvCapacity)
            continue;
        auto& devB = *m_devices[l.deviceIdx].backend;
        const bool isCpu = (devB.info().kind == Compute::BackendKind::CpuReference);
        const auto topo = devB.deviceTopology();
        const std::size_t layerKvBytes = (newCap <= std::numeric_limits<std::size_t>::max() / kvRowBytes)
            ? (newCap * kvRowBytes)
            : std::numeric_limits<std::size_t>::max();
        const std::size_t tempPeakBytes = (layerKvBytes <= std::numeric_limits<std::size_t>::max() / 2)
            ? (2ULL * layerKvBytes)
            : std::numeric_limits<std::size_t>::max();
        Compute::MemoryTier tier = selectKvCacheTier(m_options.kvStreaming, isCpu, topo.freeMemBytes, tempPeakBytes);
        auto newK = devB.allocateTiered(layerKvBytes, tier, false);
        auto newV = newK ? devB.allocateTiered(layerKvBytes, tier, false) : std::expected<Compute::BufferId, Compute::ErrorCode>(std::unexpected(Compute::ErrorCode::BackendFailure));
        if ((!newK || !newV) && tier == Compute::MemoryTier::DeviceLocal && m_options.kvStreaming && !isCpu) {
            if (newK)
                (void)devB.free(*newK);
            if (newV)
                (void)devB.free(*newV);
            // Graceful OOM fallback to PinnedHostZeroCopy only when DeviceLocal allocation fails.
            tier = Compute::MemoryTier::PinnedHostZeroCopy;
            newK = devB.allocateTiered(layerKvBytes, tier, false);
            newV = newK ? devB.allocateTiered(layerKvBytes, tier, false) : std::expected<Compute::BufferId, Compute::ErrorCode>(std::unexpected(Compute::ErrorCode::BackendFailure));
        }
        if (!newK || !newV) {
            if (newK)
                (void)devB.free(*newK);
            if (newV)
                (void)devB.free(*newV);
            return std::unexpected(runnerError("Failed to grow KV cache", "alloc_failed"));
        }
        const std::size_t oldBytes = l.kvCapacity * kvRowBytes;
        if (oldBytes > 0) {
            if (auto ok = devB.copyBuffer(*newK, l.kCache, oldBytes, 0, 0); !ok) {
                (void)devB.free(*newK);
                (void)devB.free(*newV);
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = devB.copyBuffer(*newV, l.vCache, oldBytes, 0, 0); !ok) {
                (void)devB.free(*newK);
                (void)devB.free(*newV);
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
        }
        (void)devB.free(l.kCache);
        (void)devB.free(l.vCache);
        l.kCache = *newK;
        l.vCache = *newV;
        l.kvCapacity = newCap;
        l.kvInHost = (tier == Compute::MemoryTier::PinnedHostZeroCopy);
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardPrefillBatch(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    if (m_tensorParallel)
        return forwardPrefillBatchTp(tokens, startPos, computeLogits);
    const std::size_t batch = tokens.size();
    if (batch == 0 || batch > kMaxPrefillBatch)
        return std::unexpected(runnerError("Invalid prefill batch size", "invalid_batch"));
    if (auto ok = ensureKvCapacity(startPos + batch); !ok)
        return std::unexpected(ok.error());
    if (batch == 1)
        return forwardToken(tokens[0], startPos, computeLogits);

    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hcDim = hc * hidden;
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    for (std::size_t d = 0; d < m_devices.size(); ++d) {
        if (m_perDeviceLayerCounts[d] == 0)
            continue;
        const bool needsPle = std::any_of(m_layers.begin(), m_layers.end(), [&](const LayerWeights& l) {
            return l.deviceIdx == d && l.hasPle;
        });
        if (auto ok = ensureBatchBuffers(m_devices[d], needsPle); !ok)
            return std::unexpected(ok.error());
    }

    m_hBatchResHc.resize(batch * hcDim);
    for (std::size_t t = 0; t < batch; ++t) {
        const std::uint32_t tok = tokens[t];
        if (tok >= m_config.vocabSize)
            return std::unexpected(runnerError("Token ID out of range", "invalid_token"));
        float* dst = m_hBatchResHc.data() + t * hcDim;
        const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tok) * m_tokEmbd.rowBytes;
        if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, dst))
            return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
        for (std::size_t s = 1; s < hc; ++s)
            std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
    }

    std::size_t curDev = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    // Hoist batched Layer-1 PLE embedding pre-upload before layer 0 so GPU0 never stalls mid-queue (REQ-008, REQ-019-01).
    std::size_t preUploadedPleLayer = m_layers.size();
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const LayerWeights& l = m_layers[il];
        if (l.hasPle && l.pleConvRingDev != Compute::invalidBufferId && l.deviceIdx == curDev) {
            if (preUploadedPleLayer != m_layers.size()) {
                preUploadedPleLayer = m_layers.size();
                break;
            }
            preUploadedPleLayer = il;
        }
    }
    if (preUploadedPleLayer < m_layers.size()) {
        DeviceSlot& pleDev = m_devices[curDev];
        if (auto ok = preparePleEmbeddingBatchHost(tokens, m_tokHistory, pleDev.hBatchPleEmb); !ok)
            return std::unexpected(ok.error());
        if (auto ok = pleDev.backend->upload(pleDev.bufBatchPleEmb, std::as_bytes(std::span(pleDev.hBatchPleEmb))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    bool normReady = false;
    std::size_t layersOnCurDev = 0;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.deviceIdx != curDev) {
            if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            curDev = l.deviceIdx;
            if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
            layersOnCurDev = 0;
        }
        DeviceSlot& dev = m_devices[curDev];

        if (m_dflash && il < m_dflashLayerSlot.size() && m_dflashLayerSlot[il] >= 0) {
            if (auto ok = tapDflashLayer(dev, il, dev.bufBatchResHc, batch); !ok)
                return std::unexpected(ok.error());
        }

        if (l.hasPle) {
            if (l.pleConvRingDev != Compute::invalidBufferId) {
                if (auto ok = runPleLayerBatchDevice(dev, l, tokens, m_tokHistory, il == preUploadedPleLayer); !ok)
                    return std::unexpected(ok.error());
            } else {
                if (auto ok = dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = runPleLayerBatch(dev, m_hBatchResHc, l, tokens); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            normReady = false;
        }

        if (normReady) {
            if (auto ok = runHcMixPostNormBatch(dev, l.hcAttnDownInject, l.hcAttnUp, batch); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = runHcMixBatch(dev, l.hcAttnNormDev, l.hcAttnNormElems, l.hcAttnDownInject, l.hcAttnUp, batch); !ok)
                return std::unexpected(ok.error());
        }

        if (l.isRecurrent) {
            if (auto ok = matMat(dev, dev.bufBatchQkvGate, l.attnQkvGate, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, convDim + valDim, 0, convDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, convDim + valDim, convDim, valDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBetaAlpha, l.ssmBetaAlpha, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, m_config.ssmTimeStepRank * 2, 0, m_config.ssmTimeStepRank, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, m_config.ssmTimeStepRank * 2, m_config.ssmTimeStepRank, m_config.ssmTimeStepRank, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->causalConv1dSiluBatch(dev.bufBatchConvOut, l.convState, dev.bufBatchQkv, l.ssmConv1d.id, convDim, m_config.ssmConvKernel, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->deltaNetPrepareBatch(
                    dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta,
                    dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, l.ssmDtBias.id, l.ssmA.id,
                    m_config.ssmGroupCount, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->gatedDeltaNetBatch(
                    dev.bufBatchGdnOut, l.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV,
                    dev.bufBatchDecay, dev.bufBatchBeta, m_config.ssmTimeStepRank, m_config.ssmStateSize, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, l.ssmNorm.id, batch * m_config.ssmTimeStepRank, m_config.ssmStateSize, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBlockOut, l.ssmOut, dev.bufBatchGdnOut, batch); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = matMat(dev, dev.bufBatchQFull, l.attnQ, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(dev, dev.bufBatchK, l.attnK, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(dev, dev.bufBatchV, l.attnV, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * m_config.numQHeads, m_config.headDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, l.attnQNorm.id, m_config.numQHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->kNormRopeKvStore(l.kCache, l.vCache, dev.bufBatchK, dev.bufBatchV, l.attnKNorm.id, m_config.numKVHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps, m_options.kvCacheType); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (l.hasQsa) {
                const std::size_t idxDim = m_config.indexerKeyLength;
                const std::size_t idxHeads = m_config.indexerHeadCount;
                const std::size_t cr = m_config.indexerCompressRatio;
                const std::size_t topPools = m_config.indexerTopK / cr;
                const std::size_t maxSel = topPools * cr + (cr - 1);
                if (auto ok = matMat(dev, dev.bufBatchIdxKRaw, l.indexKProj, dev.bufBatchMixed, batch); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = dev.backend->qsaAppendAndPoolKeys(l.idxKPoolCache, l.idxKRawRing, dev.bufBatchIdxKRaw, l.indexKNorm.id, startPos, batch, idxDim, cr, 0, m_config.ropeFreqBase, m_config.ropeDim, eps); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (startPos + batch > m_config.indexerTopK) {
                    if (auto ok = matMat(dev, dev.bufBatchIdxQ, l.indexQProj, dev.bufBatchMixed, batch); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, l.indexQNorm.id, idxHeads, idxDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, l.idxKPoolCache, startPos, batch, idxHeads, idxDim, cr, m_config.indexerTopK); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, batch, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                } else {
                    if (auto ok = dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
            } else if (auto ok = dev.backend->gqaAttentionBatch(
                           dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads,
                           m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBlockOut, l.attnOutput, dev.bufBatchAttnOut, batch); !ok)
                return std::unexpected(ok.error());
        }

        // Fuse batched residual inject with the next FFN Hyper-Connection grouped RMSNorm (REQ-008, REQ-019-01).
        if (auto ok = dev.backend->hcResidualInjectAndNorm(
                dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, l.hcFfnNormDev,
                m_config.hcLowRank, hc, hidden, l.hcFfnNormElems == hidden, eps, hc, batch);
            !ok) {
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = runHcMixPostNormBatch(dev, l.hcFfnDownInject, l.hcFfnUp, batch); !ok)
            return std::unexpected(ok.error());
        // Phase 2: When batch >= 32 and a layer's experts live in PinnedHostZeroCopy
        // (K_l == 0), stage into a 2-slot VRAM ring using async SDMA copyBuffer on m_transferQueue
        // so RDNA4 WMMA grouped MoE kernels execute at full GDDR6 bandwidth (REQ-008, REQ-019-01).
        bool stagedMoeDone = false;
        if (batch >= 32 && l.moeOnDevice && l.coldExpertCount > 0 && l.vramExpertCount == 0
            && dev.backend->info().kind != Compute::BackendKind::CpuReference) {
            const auto gBytesOpt = dev.backend->bufferSize(l.gateExpsHost);
            const auto uBytesOpt = dev.backend->bufferSize(l.upExpsHost);
            const auto dBytesOpt = dev.backend->bufferSize(l.downExpsHost);
            if (gBytesOpt && uBytesOpt && dBytesOpt) {
                const std::size_t gBytes = *gBytesOpt;
                const std::size_t uBytes = *uBytesOpt;
                const std::size_t dBytes = *dBytesOpt;
                const int ringIdx = static_cast<int>(il & 1U);
                if (dev.stageGate[ringIdx] == Compute::invalidBufferId || dev.stageGateBytes < gBytes) {
                    if (dev.stageGate[ringIdx] != Compute::invalidBufferId)
                        (void)dev.backend->free(dev.stageGate[ringIdx]);
                    auto id = dev.backend->allocate(gBytes);
                    if (id) {
                        dev.stageGate[ringIdx] = *id;
                        dev.stageGateBytes = gBytes;
                    }
                }
                if (dev.stageUp[ringIdx] == Compute::invalidBufferId || dev.stageUpBytes < uBytes) {
                    if (dev.stageUp[ringIdx] != Compute::invalidBufferId)
                        (void)dev.backend->free(dev.stageUp[ringIdx]);
                    auto id = dev.backend->allocate(uBytes);
                    if (id) {
                        dev.stageUp[ringIdx] = *id;
                        dev.stageUpBytes = uBytes;
                    }
                }
                if (dev.stageDown[ringIdx] == Compute::invalidBufferId || dev.stageDownBytes < dBytes) {
                    if (dev.stageDown[ringIdx] != Compute::invalidBufferId)
                        (void)dev.backend->free(dev.stageDown[ringIdx]);
                    auto id = dev.backend->allocate(dBytes);
                    if (id) {
                        dev.stageDown[ringIdx] = *id;
                        dev.stageDownBytes = dBytes;
                    }
                }
                if (dev.stageGate[ringIdx] != Compute::invalidBufferId
                    && dev.stageUp[ringIdx] != Compute::invalidBufferId
                    && dev.stageDown[ringIdx] != Compute::invalidBufferId) {
                    auto f0 = dev.backend->copyBufferAsyncOnTransferQueue(dev.stageGate[ringIdx], l.gateExpsHost, 0, 0, gBytes);
                    auto f1 = dev.backend->copyBufferAsyncOnTransferQueue(dev.stageUp[ringIdx], l.upExpsHost, 0, 0, uBytes);
                    auto f2 = dev.backend->copyBufferAsyncOnTransferQueue(dev.stageDown[ringIdx], l.downExpsHost, 0, 0, dBytes);
                    if (f0)
                        (void)dev.backend->enqueueComputeWait(*f0);
                    if (f1)
                        (void)dev.backend->enqueueComputeWait(*f1);
                    if (f2)
                        (void)dev.backend->enqueueComputeWait(*f2);
                    const Compute::BufferId origG = l.gateExpsDev;
                    const Compute::BufferId origU = l.upExpsDev;
                    const Compute::BufferId origD = l.downExpsDev;
                    const Compute::BufferId origRm = l.expertRemapDev;
                    l.gateExpsDev = dev.stageGate[ringIdx];
                    l.upExpsDev = dev.stageUp[ringIdx];
                    l.downExpsDev = dev.stageDown[ringIdx];
                    l.expertRemapDev = Compute::invalidBufferId;
                    auto moeRes = runMoeFfnBatch(dev, l, batch);
                    l.gateExpsDev = origG;
                    l.upExpsDev = origU;
                    l.downExpsDev = origD;
                    l.expertRemapDev = origRm;
                    if (f0)
                        dev.backend->releaseFence(*f0);
                    if (f1)
                        dev.backend->releaseFence(*f1);
                    if (f2)
                        dev.backend->releaseFence(*f2);
                    if (!moeRes)
                        return std::unexpected(moeRes.error());
                    stagedMoeDone = true;
                }
            }
        }
        if (!stagedMoeDone) {
            if (auto ok = runMoeFfnBatch(dev, l, batch); !ok)
                return std::unexpected(ok.error());
        }

        if (il + 1 < m_layers.size() && m_layers[il + 1].deviceIdx == curDev && !m_layers[il + 1].hasPle) {
            const LayerWeights& next = m_layers[il + 1];
            if (auto ok = dev.backend->hcResidualInjectAndNorm(
                    dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, next.hcAttnNormDev,
                    m_config.hcLowRank, hc, hidden, next.hcAttnNormElems == hidden, eps, hc, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            normReady = true;
        } else {
            if (auto ok = dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, m_config.hcLowRank, hc, hidden, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
        }
        if (layersOnCurDev == 0 || (layersOnCurDev % 4) == 0)
            (void)dev.backend->flush();
        ++layersOnCurDev;
    }

    for (const std::uint32_t tok : tokens)
        m_tokHistory.push_back(tok);
    if (!computeLogits && !m_mtpActive)
        return { };

    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
    const std::size_t lastOffset = (batch - 1) * hcDim;
    if (curDev != m_outputDeviceIdx) {
        if (m_mtpActive) {
            m_hBatchResHc.resize(batch * hcDim);
            if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = outDev.backend->upload(outDev.bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else if (computeLogits) {
            if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufBatchResHc, std::as_writable_bytes(std::span(m_hResHc)), lastOffset * sizeof(float)); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = outDev.backend->upload(outDev.bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
    }
    if (computeLogits) {
        if (curDev == m_outputDeviceIdx || m_mtpActive) {
            if (auto ok = outDev.backend->copyFloatSlice(outDev.bufResHc, outDev.bufBatchResHc, lastOffset, hcDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = runHcMixDevice(outDev, m_outputHcNormDev, m_outputHcNormElems, m_outputHcDown, m_outputHcUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matVec(outDev, outDev.bufLogits, m_lmHead, outDev.bufMixed); !ok)
            return std::unexpected(ok.error());
    }
    if (m_mtpActive && m_mtp) {
        // Save the last trunk residual BEFORE runMtpForward overwrites bufBatchResHc.
        if (auto ok = outDev.backend->copyFloatSlice(outDev.bufMtpChainHidden, outDev.bufBatchResHc, lastOffset, hcDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (startPos > 0) {
            if (auto ok = runMtpForward(tokens.subspan(0, 1), false, false, startPos - 1, startPos, false); !ok)
                return std::unexpected(ok.error());
        }
        if (batch > 1) {
            const std::size_t kvBase = (startPos == 0) ? 0 : startPos;
            const std::size_t ropeBase = (startPos == 0) ? 1 : (startPos + 1);
            if (auto ok = runMtpForward(tokens.subspan(1), false, false, kvBase, ropeBase, false); !ok)
                return std::unexpected(ok.error());
        }
        if (auto ok = outDev.backend->copyBuffer(outDev.bufMtpLastHidden, outDev.bufMtpChainHidden, hcDim * sizeof(float)); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runPrefillLayerRange(
    std::size_t devIdx,
    std::size_t layerBegin,
    std::size_t layerEnd,
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool isFirstStage,
    bool isLastStage,
    bool computeLogits,
    std::span<float> hostResidual,
    std::span<const std::uint32_t> priorHistory)
{
    const std::size_t batch = tokens.size();
    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hcDim = hc * hidden;
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));
    DeviceSlot& dev = m_devices[devIdx];

    if (isFirstStage) {
        for (std::size_t t = 0; t < batch; ++t) {
            const std::uint32_t tok = tokens[t];
            if (tok >= m_config.vocabSize)
                return std::unexpected(runnerError("Token ID out of range", "invalid_token"));
            float* dst = hostResidual.data() + t * hcDim;
            const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tok) * m_tokEmbd.rowBytes;
            if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, dst))
                return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
            for (std::size_t s = 1; s < hc; ++s)
                std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
        }
    }
    if (auto ok = dev.backend->upload(dev.bufBatchResHc, std::as_bytes(hostResidual.subspan(0, batch * hcDim))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    // Hoist batched Layer-1 PLE embedding pre-upload before layer 0 on the first pipeline stage (REQ-008, REQ-019-01).
    std::size_t preUploadedPleLayer = layerEnd;
    if (isFirstStage) {
        for (std::size_t il = layerBegin; il < layerEnd; ++il) {
            const LayerWeights& l = m_layers[il];
            if (l.hasPle && l.pleConvRingDev != Compute::invalidBufferId) {
                if (preUploadedPleLayer != layerEnd) {
                    preUploadedPleLayer = layerEnd;
                    break;
                }
                preUploadedPleLayer = il;
            }
        }
        if (preUploadedPleLayer < layerEnd) {
            if (auto ok = preparePleEmbeddingBatchHost(tokens, priorHistory, dev.hBatchPleEmb); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->upload(dev.bufBatchPleEmb, std::as_bytes(std::span(dev.hBatchPleEmb))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
    }

    bool normReady = false;
    std::size_t layersOnCurDev = 0;
    for (std::size_t il = layerBegin; il < layerEnd; ++il) {
        LayerWeights& l = m_layers[il];
        if (m_dflash && il < m_dflashLayerSlot.size() && m_dflashLayerSlot[il] >= 0) {
            if (auto ok = tapDflashLayer(dev, il, dev.bufBatchResHc, batch); !ok)
                return std::unexpected(ok.error());
        }
        if (l.hasPle) {
            if (auto ok = runPleLayerBatchDevice(dev, l, tokens, priorHistory, il == preUploadedPleLayer); !ok)
                return std::unexpected(ok.error());
            normReady = false;
        }
        if (normReady) {
            if (auto ok = runHcMixPostNormBatch(dev, l.hcAttnDownInject, l.hcAttnUp, batch); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = runHcMixBatch(dev, l.hcAttnNormDev, l.hcAttnNormElems, l.hcAttnDownInject, l.hcAttnUp, batch); !ok)
                return std::unexpected(ok.error());
        }
        if (l.isRecurrent) {
            if (auto ok = matMat(dev, dev.bufBatchQkvGate, l.attnQkvGate, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, convDim + valDim, 0, convDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, convDim + valDim, convDim, valDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBetaAlpha, l.ssmBetaAlpha, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, m_config.ssmTimeStepRank * 2, 0, m_config.ssmTimeStepRank, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, m_config.ssmTimeStepRank * 2, m_config.ssmTimeStepRank, m_config.ssmTimeStepRank, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->causalConv1dSiluBatch(dev.bufBatchConvOut, l.convState, dev.bufBatchQkv, l.ssmConv1d.id, convDim, m_config.ssmConvKernel, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->deltaNetPrepareBatch(
                    dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta,
                    dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, l.ssmDtBias.id, l.ssmA.id,
                    m_config.ssmGroupCount, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->gatedDeltaNetBatch(
                    dev.bufBatchGdnOut, l.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV,
                    dev.bufBatchDecay, dev.bufBatchBeta, m_config.ssmTimeStepRank, m_config.ssmStateSize, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, l.ssmNorm.id, batch * m_config.ssmTimeStepRank, m_config.ssmStateSize, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBlockOut, l.ssmOut, dev.bufBatchGdnOut, batch); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = matMat(dev, dev.bufBatchQFull, l.attnQ, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(dev, dev.bufBatchK, l.attnK, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = matMat(dev, dev.bufBatchV, l.attnV, dev.bufBatchMixed, batch); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * m_config.numQHeads, m_config.headDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, l.attnQNorm.id, m_config.numQHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->kNormRopeKvStore(l.kCache, l.vCache, dev.bufBatchK, dev.bufBatchV, l.attnKNorm.id, m_config.numKVHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps, m_options.kvCacheType); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (l.hasQsa) {
                const std::size_t idxDim = m_config.indexerKeyLength;
                const std::size_t idxHeads = m_config.indexerHeadCount;
                const std::size_t cr = m_config.indexerCompressRatio;
                const std::size_t topPools = m_config.indexerTopK / cr;
                const std::size_t maxSel = topPools * cr + (cr - 1);
                if (auto ok = matMat(dev, dev.bufBatchIdxKRaw, l.indexKProj, dev.bufBatchMixed, batch); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = dev.backend->qsaAppendAndPoolKeys(l.idxKPoolCache, l.idxKRawRing, dev.bufBatchIdxKRaw, l.indexKNorm.id, startPos, batch, idxDim, cr, 0, m_config.ropeFreqBase, m_config.ropeDim, eps); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (startPos + batch > m_config.indexerTopK) {
                    if (auto ok = matMat(dev, dev.bufBatchIdxQ, l.indexQProj, dev.bufBatchMixed, batch); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, l.indexQNorm.id, idxHeads, idxDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, l.idxKPoolCache, startPos, batch, idxHeads, idxDim, cr, m_config.indexerTopK); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, batch, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                } else {
                    if (auto ok = dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
            } else if (auto ok = dev.backend->gqaAttentionBatch(
                           dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads,
                           m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBlockOut, l.attnOutput, dev.bufBatchAttnOut, batch); !ok)
                return std::unexpected(ok.error());
        }
        if (auto ok = dev.backend->hcResidualInjectAndNorm(
                dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, l.hcFfnNormDev,
                m_config.hcLowRank, hc, hidden, l.hcFfnNormElems == hidden, eps, hc, batch);
            !ok) {
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = runHcMixPostNormBatch(dev, l.hcFfnDownInject, l.hcFfnUp, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = runMoeFfnBatch(dev, l, batch); !ok)
            return std::unexpected(ok.error());
        if (il + 1 < layerEnd && !m_layers[il + 1].hasPle) {
            const LayerWeights& next = m_layers[il + 1];
            if (auto ok = dev.backend->hcResidualInjectAndNorm(
                    dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, next.hcAttnNormDev,
                    m_config.hcLowRank, hc, hidden, next.hcAttnNormElems == hidden, eps, hc, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            normReady = true;
        } else {
            if (auto ok = dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, m_config.hcLowRank, hc, hidden, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
        }
        if (layersOnCurDev == 0 || (layersOnCurDev % 4) == 0)
            (void)dev.backend->flush();
        ++layersOnCurDev;
    }

    if (!isLastStage) {
        if (auto ok = dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(hostResidual.subspan(0, batch * hcDim))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        return { };
    }
    if (!computeLogits && !m_mtpActive)
        return { };

    const std::size_t lastOffset = (batch - 1) * hcDim;
    if (computeLogits) {
        if (auto ok = dev.backend->copyFloatSlice(dev.bufResHc, dev.bufBatchResHc, lastOffset, hcDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = runHcMixDevice(dev, m_outputHcNormDev, m_outputHcNormElems, m_outputHcDown, m_outputHcUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matVec(dev, dev.bufLogits, m_lmHead, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
    }
    if (m_mtpActive && m_mtp) {
        if (auto ok = dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, lastOffset, hcDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (startPos > 0) {
            if (auto ok = runMtpForward(tokens.subspan(0, 1), false, false, startPos - 1, startPos, false); !ok)
                return std::unexpected(ok.error());
        }
        if (batch > 1) {
            const std::size_t kvBase = (startPos == 0) ? 0 : startPos;
            const std::size_t ropeBase = (startPos == 0) ? 1 : (startPos + 1);
            if (auto ok = runMtpForward(tokens.subspan(1), false, false, kvBase, ropeBase, false); !ok)
                return std::unexpected(ok.error());
        }
        if (auto ok = dev.backend->copyBuffer(dev.bufMtpLastHidden, dev.bufMtpChainHidden, hcDim * sizeof(float)); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::parallelDevices(
    const std::function<std::expected<void, APIError>(std::size_t)>& task) noexcept
{
    if (m_tpSize <= 1)
        return task(0);
    m_tpTask = &task;
    m_tpPending.store(m_tpSize - 1, std::memory_order_release);
    m_tpGen.fetch_add(1, std::memory_order_release);
    m_tpResults[0] = task(0);
    while (m_tpPending.load(std::memory_order_acquire) != 0)
        std::this_thread::yield();
    for (std::size_t r = 0; r < m_tpSize; ++r) {
        if (!m_tpResults[r])
            return std::unexpected(m_tpResults[r].error());
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::allReduceBlockOut(std::size_t batch)
{
    const std::size_t count = batch * m_config.hiddenDim;
    const bool useFp16 = (batch >= 16);
    if (useFp16) {
        for (std::size_t r = 0; r < m_tpSize; ++r) {
            if (m_hTpPartialsF16[r].size() < count)
                m_hTpPartialsF16[r].resize(count);
        }
        auto dlRes = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
            DeviceSlot& dev = m_devices[r];
            if (auto ok = dev.backend->f32ToF16(dev.bufBatchAllReduceF16, dev.bufBatchBlockOut, count); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->download(dev.bufBatchAllReduceF16, std::as_writable_bytes(std::span(m_hTpPartialsF16[r].data(), count))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            return { };
        });
        if (!dlRes)
            return dlRes;

        std::uint16_t* dst = m_hTpPartialsF16[0].data();
        for (std::size_t i = 0; i < count; ++i) {
            float sum = Gguf::fp16ToFloat32(dst[i]);
            for (std::size_t r = 1; r < m_tpSize; ++r)
                sum += Gguf::fp16ToFloat32(m_hTpPartialsF16[r][i]);
            dst[i] = Gguf::float32ToFp16(sum);
        }

        return parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
            DeviceSlot& dev = m_devices[r];
            if (auto ok = dev.backend->upload(dev.bufBatchAllReduceF16, std::as_bytes(std::span(dst, count))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->flush(); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            return { };
        });
    }

    for (std::size_t r = 0; r < m_tpSize; ++r) {
        if (m_hTpPartials[r].size() < count)
            m_hTpPartials[r].resize(count);
    }
    auto dlRes = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
        DeviceSlot& dev = m_devices[r];
        const Compute::BufferId buf = (batch == 1) ? dev.bufBlockOut : dev.bufBatchBlockOut;
        if (auto ok = dev.backend->download(buf, std::as_writable_bytes(std::span(m_hTpPartials[r].data(), count))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        return { };
    });
    if (!dlRes)
        return dlRes;

    float* dst = m_hTpPartials[0].data();
    for (std::size_t r = 1; r < m_tpSize; ++r) {
        const float* src = m_hTpPartials[r].data();
        for (std::size_t i = 0; i < count; ++i)
            dst[i] += src[i];
    }

    return parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
        DeviceSlot& dev = m_devices[r];
        const Compute::BufferId buf = (batch == 1) ? dev.bufBlockOut : dev.bufBatchBlockOut;
        if (auto ok = dev.backend->upload(buf, std::as_bytes(std::span(dst, count))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = dev.backend->flush(); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        return { };
    });
}

std::expected<void, APIError> Qwen4ExpModelRunner::runMoeFfnShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard) noexcept
{
    const std::size_t nExp = m_config.expertCount;
    const std::size_t topK = m_config.expertUsedCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t localFf = m_tpLocalExpFfn;
    const std::size_t localShFfn = m_tpLocalShFfn;

    if (!shard.moeOnDevice)
        return std::unexpected(runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));

    if (auto ok = matVec(dev, dev.bufRouterLogits, shard.routerWeightDev, dev.bufMixed); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->moeTopKRouter(dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, nExp, topK); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    const bool canFuseSwiGlu = (layer.gateExps.type == layer.upExps.type)
        && (layer.gateExps.type == Gguf::TensorType::Q4_K
            || layer.gateExps.type == Gguf::TensorType::Q5_K
            || layer.gateExps.type == Gguf::TensorType::IQ4_XS);
    if (canFuseSwiGlu) {
        if (auto ok = dev.backend->moeFusedSwiGlu(dev.bufMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, localFf, hidden, topK); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    } else {
        if (auto ok = dev.backend->moeMatVec(dev.bufMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, localFf, hidden, topK, false); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = dev.backend->moeMatVec(dev.bufMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, localFf, hidden, topK, false); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * localFf); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = dev.backend->moeMatVec(dev.bufMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, localFf, topK, true); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    bool shFused = false;
    if (shard.gateShexp.type == shard.upShexp.type && shard.gateShexp.cols == hidden) {
        std::expected<void, Compute::ErrorCode> fr = std::unexpected(Compute::ErrorCode::NotSupported);
        if (shard.gateShexp.type == Gguf::TensorType::Q8_0 && (hidden % 32) == 0)
            fr = dev.backend->fusedSwiGluQ80(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        else if ((hidden % 256) == 0 && shard.gateShexp.type == Gguf::TensorType::Q4_K)
            fr = dev.backend->fusedSwiGluQ4K(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        else if ((hidden % 256) == 0 && shard.gateShexp.type == Gguf::TensorType::Q5_K)
            fr = dev.backend->fusedSwiGluQ5K(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        else if ((hidden % 256) == 0 && shard.gateShexp.type == Gguf::TensorType::Q6_K)
            fr = dev.backend->fusedSwiGluQ6K(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        if (fr)
            shFused = true;
        else if (fr.error() != Compute::ErrorCode::NotSupported)
            return std::unexpected(runnerError(std::string(Compute::describeError(fr.error()))));
    }
    if (!shFused) {
        if (auto ok = matVec(dev, dev.bufShGate, shard.gateShexp, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matVec(dev, dev.bufShUp, shard.upShexp, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, localShFfn); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = matVec(dev, dev.bufBlockOut, shard.downShexp, dev.bufShGate); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matVec(dev, dev.bufShGateScalar, shard.sharedGateWeightDev, dev.bufMixed); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->moeWeightedCombine(dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, hidden, topK); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::runMoeFfnBatchShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::size_t batch) noexcept
{
    const std::size_t nExp = m_config.expertCount;
    const std::size_t topK = m_config.expertUsedCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t localFf = m_tpLocalExpFfn;
    const std::size_t localShFfn = m_tpLocalShFfn;
    const std::size_t active = batch * topK;

    if (!shard.moeOnDevice)
        return std::unexpected(runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));

    if (auto ok = matMat(dev, dev.bufBatchRouterLogits, shard.routerWeightDev, dev.bufBatchMixed, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->moeTopKRouter(dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, nExp, topK, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    const bool canFuseSwiGlu = (layer.gateExps.type == layer.upExps.type)
        && (layer.gateExps.type == Gguf::TensorType::Q4_K
            || layer.gateExps.type == Gguf::TensorType::Q5_K
            || layer.gateExps.type == Gguf::TensorType::IQ4_XS);
    if (batch >= 2) {
        if (auto ok = dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, nExp); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (canFuseSwiGlu) {
            if (auto ok = dev.backend->moeGroupedFusedSwiGlu(dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, hidden, nExp, active, topK); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else {
            if (auto ok = dev.backend->moeGroupedMatMul(dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, hidden, nExp, active, topK); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->moeGroupedMatMul(dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, hidden, nExp, active, topK); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = dev.backend->moeGroupedMatMul(dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, hidden, localFf, nExp, active, 1); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    } else {
        if (canFuseSwiGlu) {
            if (auto ok = dev.backend->moeFusedSwiGlu(dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, hidden, active, topK); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else {
            if (auto ok = dev.backend->moeMatVec(dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, hidden, active, false, topK); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->moeMatVec(dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, hidden, active, false, topK); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = dev.backend->moeMatVec(dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, hidden, localFf, active, true, 1); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = matMat(dev, dev.bufBatchShGate, shard.gateShexp, dev.bufBatchMixed, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(dev, dev.bufBatchShUp, shard.upShexp, dev.bufBatchMixed, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * localShFfn); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(dev, dev.bufBatchBlockOut, shard.downShexp, dev.bufBatchShGate, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(dev, dev.bufBatchShGateScalar, shard.sharedGateWeightDev, dev.bufBatchMixed, batch); !ok)
        return std::unexpected(ok.error());
    if (auto ok = dev.backend->moeWeightedCombine(dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, hidden, topK, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardTokenTp(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t localKeyDim = m_tpLocalSsmG * m_config.ssmStateSize;
    const std::size_t localValDim = m_tpLocalSsmV * m_config.ssmStateSize;
    const std::size_t localConvDim = localKeyDim * 2 + localValDim;
    const std::size_t localQDim = m_tpLocalQHeads * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    if (tokenId >= m_config.vocabSize)
        return std::unexpected(runnerError("Token ID out of range", "invalid_token"));
    if (auto ok = ensureKvCapacity(position + 1); !ok)
        return std::unexpected(ok.error());

    const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tokenId) * m_tokEmbd.rowBytes;
    if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, m_hResHc.data()))
        return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
    for (std::size_t s = 1; s < hc; ++s)
        std::memcpy(m_hResHc.data() + s * hidden, m_hResHc.data(), hidden * sizeof(float));

    if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
            DeviceSlot& dev = m_devices[r];
            if (auto u = dev.backend->upload(dev.bufResHc, std::as_bytes(std::span(m_hResHc))); !u)
                return std::unexpected(runnerError(std::string(Compute::describeError(u.error()))));
            return { };
        });
        !ok) {
        return ok;
    }

    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.hasPle) {
            DeviceSlot& dev0 = m_devices[0];
            if (auto ok = dev0.backend->download(dev0.bufResHc, std::as_writable_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = runPleLayer(dev0, m_hResHc, l, tokenId); !ok)
                return std::unexpected(ok.error());
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    if (auto u = m_devices[r].backend->upload(m_devices[r].bufResHc, std::as_bytes(std::span(m_hResHc))); !u)
                        return std::unexpected(runnerError(std::string(Compute::describeError(u.error()))));
                    return { };
                });
                !ok) {
                return ok;
            }
            normReady = false;
        }

        // Sublayer 1: Hyper-Connection mix + sharded Attention/DeltaNet across all ranks.
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                LayerShard& sh = l.shards[r];
                if (normReady) {
                    if (auto h = runHcMixPostNormDevice(dev, sh.hcAttnDownInject, sh.hcAttnUp); !h)
                        return h;
                } else {
                    if (auto h = runHcMixDevice(dev, sh.hcAttnNormDev, sh.hcAttnNormElems, sh.hcAttnDownInject, sh.hcAttnUp); !h)
                        return h;
                }
                if (l.isRecurrent) {
                    if (auto e = matVec(dev, dev.bufQkvGate, sh.attnQkvGate, dev.bufMixed); !e)
                        return e;
                    if (auto e = matVec(dev, dev.bufBetaAlpha, sh.ssmBetaAlpha, dev.bufMixed); !e)
                        return e;
                    // Zero-copy slice reads directly from bufQkvGate[0..localConvDim) and bufBetaAlpha[0/m_tpLocalSsmV].
                    if (auto e = dev.backend->causalConv1dSilu(dev.bufConvOut, sh.convState, dev.bufQkvGate, sh.ssmConv1d.id, localConvDim, m_config.ssmConvKernel); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->deltaNetPrepare(
                            dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta,
                            dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id,
                            m_tpLocalSsmG, m_tpLocalSsmV, m_config.ssmStateSize, eps,
                            m_tpLocalSsmV);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->gatedDeltaNetStep(
                            dev.bufGdnOut, sh.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta,
                            m_tpLocalSsmV, m_config.ssmStateSize);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->headRmsNormSigmoidMul(dev.bufGdnOut, dev.bufGdnOut, dev.bufQkvGate, sh.ssmNorm.id, m_tpLocalSsmV, m_config.ssmStateSize, eps, localConvDim); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matVec(dev, dev.bufBlockOut, sh.ssmOut, dev.bufGdnOut); !e)
                        return e;
                } else {
                    if (auto e = matVec(dev, dev.bufQFull, sh.attnQ, dev.bufMixed); !e)
                        return e;
                    if (auto e = matVec(dev, dev.bufK, sh.attnK, dev.bufMixed); !e)
                        return e;
                    if (auto e = matVec(dev, dev.bufV, sh.attnV, dev.bufMixed); !e)
                        return e;
                    if (auto e = dev.backend->splitInterleaved(dev.bufQ, dev.bufQGate, dev.bufQFull, m_tpLocalQHeads, m_config.headDim); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->headRmsNormRope(dev.bufQ, dev.bufQ, sh.attnQNorm.id, m_tpLocalQHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim, 1, eps); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->kNormRopeKvStore(sh.kCache, sh.vCache, dev.bufK, dev.bufV, sh.attnKNorm.id, m_tpLocalKVHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim, 1, eps, m_options.kvCacheType); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (sh.hasQsa) {
                        const std::size_t idxDim = m_config.indexerKeyLength;
                        const std::size_t idxHeads = m_config.indexerHeadCount;
                        const std::size_t cr = m_config.indexerCompressRatio;
                        const std::size_t topPools = m_config.indexerTopK / cr;
                        const std::size_t maxSel = topPools * cr + (cr - 1);
                        if (auto e = matVec(dev, dev.bufIdxKRaw, sh.indexKProj, dev.bufMixed); !e)
                            return e;
                        if (auto e = dev.backend->qsaAppendAndPoolKeys(sh.idxKPoolCache, sh.idxKRawRing, dev.bufIdxKRaw, sh.indexKNorm.id, position, 1, idxDim, cr, 0, m_config.ropeFreqBase, m_config.ropeDim, eps); !e)
                            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        if (position + 1 > m_config.indexerTopK) {
                            if (auto e = matVec(dev, dev.bufIdxQ, sh.indexQProj, dev.bufMixed); !e)
                                return e;
                            if (auto e = dev.backend->headRmsNormRope(dev.bufIdxQ, dev.bufIdxQ, sh.indexQNorm.id, idxHeads, idxDim, position, m_config.ropeFreqBase, m_config.ropeDim, 1, eps); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (auto e = dev.backend->qsaScoreAndSelectTopK(dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, sh.idxKPoolCache, position, 1, idxHeads, idxDim, cr, m_config.indexerTopK); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (auto e = dev.backend->gqaAttentionSparse(dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, m_tpLocalQHeads, m_tpLocalKVHeads, m_config.headDim, maxSel, attnScale, m_options.kvCacheType); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        } else {
                            if (auto e = dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, m_tpLocalQHeads, m_tpLocalKVHeads, m_config.headDim, position + 1, attnScale, m_options.kvCacheType); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        }
                    } else if (auto e = dev.backend->gqaAttention(
                                   dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, m_tpLocalQHeads, m_tpLocalKVHeads,
                                   m_config.headDim, position + 1, attnScale, m_options.kvCacheType);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, localQDim); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matVec(dev, dev.bufBlockOut, sh.attnOutput, dev.bufAttnOut); !e)
                        return e;
                }
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(1); !ok)
            return ok;

        // Sublayer 2: Fused HC inject+norm + sharded Sparse MoE across all ranks.
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                LayerShard& sh = l.shards[r];
                if (auto e = dev.backend->hcResidualInjectAndNorm(
                        dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcFfnNormDev,
                        m_config.hcLowRank, hc, hidden, sh.hcFfnNormElems == hidden, eps, hc);
                    !e) {
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                }
                if (auto h = runHcMixPostNormDevice(dev, sh.hcFfnDownInject, sh.hcFfnUp); !h)
                    return h;
                if (auto m = runMoeFfnShard(dev, l, sh); !m)
                    return m;
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(1); !ok)
            return ok;

        const bool fuseNextAttn = (il + 1 < m_layers.size() && !m_layers[il + 1].hasPle);
        const bool fuseOut = (il + 1 == m_layers.size() && computeLogits);
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (fuseNextAttn) {
                    const LayerShard& next = m_layers[il + 1].shards[r];
                    if (auto e = dev.backend->hcResidualInjectAndNorm(
                            dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, next.hcAttnNormDev,
                            m_config.hcLowRank, hc, hidden, next.hcAttnNormElems == hidden, eps, hc);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                } else if (fuseOut) {
                    if (auto e = dev.backend->hcResidualInjectAndNorm(
                            dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, m_outputHcNormShards[r],
                            m_config.hcLowRank, hc, hidden, m_outputHcNormElems == hidden, eps, hc);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                } else {
                    if (auto e = dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, m_config.hcLowRank, hc, hidden); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                }
                return { };
            });
            !ok) {
            return ok;
        }
        normReady = (fuseNextAttn || fuseOut);
    }

    m_tokHistory.push_back(tokenId);
    if (!computeLogits && !m_mtpActive)
        return { };

    if (computeLogits) {
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (normReady) {
                    if (auto h = runHcMixPostNormDevice(dev, m_outputHcDownShards[r], m_outputHcUpShards[r]); !h)
                        return h;
                } else {
                    if (auto h = runHcMixDevice(dev, m_outputHcNormShards[r], m_outputHcNormElems, m_outputHcDownShards[r], m_outputHcUpShards[r]); !h)
                        return h;
                }
                if (auto m = matVec(dev, dev.bufLogits, m_lmHeadShards[r], dev.bufMixed); !m)
                    return m;
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
    }
    if (m_mtpActive && m_mtp) {
        const std::size_t hcDim = hc * hidden;
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (auto e = dev.backend->copyBuffer(dev.bufMtpChainHidden, dev.bufResHc, hcDim * sizeof(float)); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (position > 0) {
            if (auto ok = runMtpForward(std::span(&tokenId, 1), false, false, position - 1, position, false); !ok)
                return std::unexpected(ok.error());
        }
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (auto e = dev.backend->copyBuffer(dev.bufMtpLastHidden, dev.bufMtpChainHidden, hcDim * sizeof(float)); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardPrefillBatchTp(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    const std::size_t batch = tokens.size();
    if (batch == 0 || batch > kMaxPrefillBatch)
        return std::unexpected(runnerError("Invalid prefill batch size", "invalid_batch"));
    if (batch == 1)
        return forwardTokenTp(tokens[0], startPos, computeLogits);

    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hcDim = hc * hidden;
    const std::size_t localKeyDim = m_tpLocalSsmG * m_config.ssmStateSize;
    const std::size_t localValDim = m_tpLocalSsmV * m_config.ssmStateSize;
    const std::size_t localConvDim = localKeyDim * 2 + localValDim;
    const std::size_t localQDim = m_tpLocalQHeads * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    for (std::size_t r = 0; r < m_tpSize; ++r) {
        const bool needsPle = (r == 0) && std::any_of(m_layers.begin(), m_layers.end(), [](const LayerWeights& l) { return l.hasPle; });
        if (auto ok = ensureBatchBuffers(m_devices[r], needsPle); !ok)
            return std::unexpected(ok.error());
    }

    m_hBatchResHc.resize(batch * hcDim);
    for (std::size_t t = 0; t < batch; ++t) {
        const std::uint32_t tok = tokens[t];
        if (tok >= m_config.vocabSize)
            return std::unexpected(runnerError("Token ID out of range", "invalid_token"));
        float* dst = m_hBatchResHc.data() + t * hcDim;
        const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tok) * m_tokEmbd.rowBytes;
        if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, dst))
            return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
        for (std::size_t s = 1; s < hc; ++s)
            std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
    }

    if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
            if (auto u = m_devices[r].backend->upload(m_devices[r].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !u)
                return std::unexpected(runnerError(std::string(Compute::describeError(u.error()))));
            return { };
        });
        !ok) {
        return ok;
    }

    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.hasPle) {
            DeviceSlot& dev0 = m_devices[0];
            if (auto ok = dev0.backend->download(dev0.bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = runPleLayerBatch(dev0, m_hBatchResHc, l, tokens); !ok)
                return std::unexpected(ok.error());
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    if (auto u = m_devices[r].backend->upload(m_devices[r].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !u)
                        return std::unexpected(runnerError(std::string(Compute::describeError(u.error()))));
                    return { };
                });
                !ok) {
                return ok;
            }
            normReady = false;
        }

        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                LayerShard& sh = l.shards[r];
                if (normReady) {
                    if (auto h = runHcMixPostNormBatch(dev, sh.hcAttnDownInject, sh.hcAttnUp, batch); !h)
                        return h;
                } else {
                    if (auto h = runHcMixBatch(dev, sh.hcAttnNormDev, sh.hcAttnNormElems, sh.hcAttnDownInject, sh.hcAttnUp, batch); !h)
                        return h;
                }
                if (l.isRecurrent) {
                    if (auto e = matMat(dev, dev.bufBatchQkvGate, sh.attnQkvGate, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, localConvDim + localValDim, 0, localConvDim, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, localConvDim + localValDim, localConvDim, localValDim, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matMat(dev, dev.bufBatchBetaAlpha, sh.ssmBetaAlpha, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, m_tpLocalSsmV * 2, 0, m_tpLocalSsmV, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, m_tpLocalSsmV * 2, m_tpLocalSsmV, m_tpLocalSsmV, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->causalConv1dSiluBatch(dev.bufBatchConvOut, sh.convState, dev.bufBatchQkv, sh.ssmConv1d.id, localConvDim, m_config.ssmConvKernel, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->deltaNetPrepareBatch(
                            dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta,
                            dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, sh.ssmDtBias.id, sh.ssmA.id,
                            m_tpLocalSsmG, m_tpLocalSsmV, m_config.ssmStateSize, eps, batch);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->gatedDeltaNetBatch(
                            dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV,
                            dev.bufBatchDecay, dev.bufBatchBeta, m_tpLocalSsmV, m_config.ssmStateSize, batch);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, sh.ssmNorm.id, batch * m_tpLocalSsmV, m_config.ssmStateSize, eps); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matMat(dev, dev.bufBatchBlockOut, sh.ssmOut, dev.bufBatchGdnOut, batch); !e)
                        return e;
                } else {
                    if (auto e = matMat(dev, dev.bufBatchQFull, sh.attnQ, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = matMat(dev, dev.bufBatchK, sh.attnK, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = matMat(dev, dev.bufBatchV, sh.attnV, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * m_tpLocalQHeads, m_config.headDim); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, sh.attnQNorm.id, m_tpLocalQHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->kNormRopeKvStore(sh.kCache, sh.vCache, dev.bufBatchK, dev.bufBatchV, sh.attnKNorm.id, m_tpLocalKVHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps, m_options.kvCacheType); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (sh.hasQsa) {
                        const std::size_t idxDim = m_config.indexerKeyLength;
                        const std::size_t idxHeads = m_config.indexerHeadCount;
                        const std::size_t cr = m_config.indexerCompressRatio;
                        const std::size_t topPools = m_config.indexerTopK / cr;
                        const std::size_t maxSel = topPools * cr + (cr - 1);
                        if (auto e = matMat(dev, dev.bufBatchIdxKRaw, sh.indexKProj, dev.bufBatchMixed, batch); !e)
                            return e;
                        if (auto e = dev.backend->qsaAppendAndPoolKeys(sh.idxKPoolCache, sh.idxKRawRing, dev.bufBatchIdxKRaw, sh.indexKNorm.id, startPos, batch, idxDim, cr, 0, m_config.ropeFreqBase, m_config.ropeDim, eps); !e)
                            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        if (startPos + batch > m_config.indexerTopK) {
                            if (auto e = matMat(dev, dev.bufBatchIdxQ, sh.indexQProj, dev.bufBatchMixed, batch); !e)
                                return e;
                            if (auto e = dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, sh.indexQNorm.id, idxHeads, idxDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (auto e = dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, sh.idxKPoolCache, startPos, batch, idxHeads, idxDim, cr, m_config.indexerTopK); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (auto e = dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, m_tpLocalQHeads, m_tpLocalKVHeads, m_config.headDim, batch, attnScale, m_options.kvCacheType); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        } else {
                            if (auto e = dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, m_tpLocalQHeads, m_tpLocalKVHeads, m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        }
                    } else if (auto e = dev.backend->gqaAttentionBatch(
                                   dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, m_tpLocalQHeads, m_tpLocalKVHeads,
                                   m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * localQDim); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matMat(dev, dev.bufBatchBlockOut, sh.attnOutput, dev.bufBatchAttnOut, batch); !e)
                        return e;
                }
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(batch); !ok)
            return ok;

        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                LayerShard& sh = l.shards[r];
                if (auto e = dev.backend->hcResidualInjectAndNorm(
                        dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev,
                        m_config.hcLowRank, hc, hidden, sh.hcFfnNormElems == hidden, eps, hc, batch);
                    !e) {
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                }
                if (auto h = runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch); !h)
                    return h;
                if (auto m = runMoeFfnBatchShard(dev, l, sh, batch); !m)
                    return m;
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(batch); !ok)
            return ok;

        const bool fuseNextAttn = (il + 1 < m_layers.size() && !m_layers[il + 1].hasPle);
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (fuseNextAttn) {
                    const LayerShard& next = m_layers[il + 1].shards[r];
                    if (auto e = dev.backend->hcResidualInjectAndNorm(
                            dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, next.hcAttnNormDev,
                            m_config.hcLowRank, hc, hidden, next.hcAttnNormElems == hidden, eps, hc, batch);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                } else {
                    if (auto e = dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, m_config.hcLowRank, hc, hidden, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                }
                return { };
            });
            !ok) {
            return ok;
        }
        normReady = fuseNextAttn;
    }

    for (const std::uint32_t tok : tokens)
        m_tokHistory.push_back(tok);
    if (!computeLogits && !m_mtpActive)
        return { };

    const std::size_t lastOffset = (batch - 1) * hcDim;
    if (computeLogits) {
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (auto e = dev.backend->copyFloatSlice(dev.bufResHc, dev.bufBatchResHc, lastOffset, hcDim); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto h = runHcMixDevice(dev, m_outputHcNormShards[r], m_outputHcNormElems, m_outputHcDownShards[r], m_outputHcUpShards[r]); !h)
                    return h;
                if (auto m = matVec(dev, dev.bufLogits, m_lmHeadShards[r], dev.bufMixed); !m)
                    return m;
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
    }
    if (m_mtpActive && m_mtp) {
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (auto e = dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, lastOffset, hcDim); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (startPos > 0) {
            if (auto ok = runMtpForward(tokens.subspan(0, 1), false, false, startPos - 1, startPos, false); !ok)
                return std::unexpected(ok.error());
        }
        if (batch > 1) {
            const std::size_t kvBase = (startPos == 0) ? 0 : startPos;
            const std::size_t ropeBase = (startPos == 0) ? 1 : (startPos + 1);
            if (auto ok = runMtpForward(tokens.subspan(1), false, false, kvBase, ropeBase, false); !ok)
                return std::unexpected(ok.error());
        }
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (auto e = dev.backend->copyBuffer(dev.bufMtpLastHidden, dev.bufMtpChainHidden, hcDim * sizeof(float)); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
    }
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::ensureSpecBuffers() noexcept
{
    if (m_specAllocated)
        return { };
    const std::size_t maxSnaps = kMaxSpecBatch - 1;
    const std::size_t effSsmG = m_tensorParallel ? m_tpLocalSsmG : static_cast<std::size_t>(m_config.ssmGroupCount);
    const std::size_t effSsmV = m_tensorParallel ? m_tpLocalSsmV : static_cast<std::size_t>(m_config.ssmTimeStepRank);
    const std::size_t keyDim = effSsmG * m_config.ssmStateSize;
    const std::size_t valDim = effSsmV * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convBytes = convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmBytes = effSsmV * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);

    if (m_tensorParallel) {
        for (std::size_t r = 0; r < m_devices.size(); ++r) {
            auto& dev = m_devices[r];
            if (dev.bufVerifyLogits == Compute::invalidBufferId) {
                auto id = dev.backend->allocate(kMaxSpecBatch * m_lmHeadShards[r].rows * sizeof(float));
                if (!id)
                    return std::unexpected(runnerError("Failed to allocate TP speculative verify logits", "alloc_failed"));
                dev.bufVerifyLogits = *id;
            }
        }
        for (auto& l : m_layers) {
            if (!l.isRecurrent)
                continue;
            for (auto& sh : l.shards) {
                auto& b = *m_devices[sh.deviceIdx].backend;
                for (std::size_t s = 0; s < maxSnaps; ++s) {
                    auto cs = b.allocate(convBytes);
                    auto ss = b.allocate(ssmBytes);
                    if (!cs || !ss)
                        return std::unexpected(runnerError("Failed to allocate TP speculative snapshots", "alloc_failed"));
                    sh.convStateSnaps[s] = *cs;
                    sh.ssmStateSnaps[s] = *ss;
                }
            }
        }
    } else {
        auto& outDev = m_devices[m_outputDeviceIdx];
        if (outDev.bufVerifyLogits == Compute::invalidBufferId) {
            auto id = outDev.backend->allocate(kMaxSpecBatch * m_config.vocabSize * sizeof(float));
            if (!id)
                return std::unexpected(runnerError("Failed to allocate speculative verify logits", "alloc_failed"));
            outDev.bufVerifyLogits = *id;
        }
        for (auto& l : m_layers) {
            if (!l.isRecurrent)
                continue;
            auto& b = *m_devices[l.deviceIdx].backend;
            for (std::size_t s = 0; s < maxSnaps; ++s) {
                auto cs = b.allocate(convBytes);
                auto ss = b.allocate(ssmBytes);
                if (!cs || !ss)
                    return std::unexpected(runnerError("Failed to allocate speculative snapshots", "alloc_failed"));
                l.convStateSnaps[s] = *cs;
                l.ssmStateSnaps[s] = *ss;
            }
        }
    }
    m_specAllocated = true;
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::restoreSpecStep(
    std::size_t accepted,
    std::size_t batch) noexcept
{
    if (accepted >= kMaxSpecBatch - 1 || batch < 2)
        return std::unexpected(runnerError("Invalid speculative rollback index", "invalid_rollback"));

    const std::size_t effSsmG = m_tensorParallel ? m_tpLocalSsmG : static_cast<std::size_t>(m_config.ssmGroupCount);
    const std::size_t effSsmV = m_tensorParallel ? m_tpLocalSsmV : static_cast<std::size_t>(m_config.ssmTimeStepRank);
    const std::size_t keyDim = effSsmG * m_config.ssmStateSize;
    const std::size_t valDim = effSsmV * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convBytes = convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmBytes = effSsmV * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);

    if (m_tensorParallel) {
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                auto& b = *m_devices[r].backend;
                for (auto& l : m_layers) {
                    if (!l.isRecurrent)
                        continue;
                    const auto& sh = l.shards[r];
                    if (auto e = b.copyBuffer(sh.convState, sh.convStateSnaps[accepted], convBytes); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = b.copyBuffer(sh.ssmState, sh.ssmStateSnaps[accepted], ssmBytes); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                }
                return { };
            });
            !ok) {
            return ok;
        }
    } else {
        for (auto& l : m_layers) {
            if (!l.isRecurrent)
                continue;
            auto& b = *m_devices[l.deviceIdx].backend;
            if (auto e = b.copyBuffer(l.convState, l.convStateSnaps[accepted], convBytes); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            if (auto e = b.copyBuffer(l.ssmState, l.ssmStateSnaps[accepted], ssmBytes); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        }
    }

    for (auto& l : m_layers) {
        if (l.hasPle && accepted < l.pleConvHistorySnaps.size()) {
            l.pleConvHistory = l.pleConvHistorySnaps[accepted];
            l.pleRingOnDevice = false;
            l.pleRingHead = 0;
        }
    }

    const std::size_t drop = (batch - 1) - accepted;
    if (m_tokHistory.size() >= drop)
        m_tokHistory.resize(m_tokHistory.size() - drop);
    else
        m_tokHistory.clear();
    return { };
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardBatchVerify(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos)
{
    if (m_tensorParallel)
        return forwardBatchVerifyTp(tokens, startPos);
    const std::size_t batch = tokens.size();
    if (batch < 2 || batch > kMaxSpecBatch)
        return std::unexpected(runnerError("Invalid speculative verify batch size", "invalid_batch"));
    if (auto ok = ensureSpecBuffers(); !ok)
        return ok;

    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hcDim = hc * hidden;
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    for (std::size_t d = 0; d < m_devices.size(); ++d) {
        if (m_perDeviceLayerCounts[d] == 0 && d != m_outputDeviceIdx)
            continue;
        const bool needsPle = std::any_of(m_layers.begin(), m_layers.end(), [&](const LayerWeights& l) {
            return l.deviceIdx == d && l.hasPle;
        });
        if (auto ok = ensureBatchBuffers(m_devices[d], needsPle); !ok)
            return ok;
    }

    m_hBatchResHc.resize(batch * hcDim);
    for (std::size_t t = 0; t < batch; ++t) {
        const std::uint32_t tok = tokens[t];
        if (tok >= m_config.vocabSize)
            return std::unexpected(runnerError("Token ID out of range", "invalid_token"));
        float* dst = m_hBatchResHc.data() + t * hcDim;
        const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tok) * m_tokEmbd.rowBytes;
        if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, dst))
            return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
        for (std::size_t s = 1; s < hc; ++s)
            std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
    }

    std::size_t curDev = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.deviceIdx != curDev) {
            if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            curDev = l.deviceIdx;
            if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
        }
        DeviceSlot& dev = m_devices[curDev];

        if (m_dflash && il < m_dflashLayerSlot.size() && m_dflashLayerSlot[il] >= 0) {
            if (auto ok = tapDflashLayer(dev, il, dev.bufBatchResHc, batch); !ok)
                return ok;
        }

        if (l.hasPle) {
            if (auto ok = dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = runPleLayerBatch(dev, m_hBatchResHc, l, tokens, true); !ok)
                return ok;
            if (auto ok = dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
        }

        if (normReady) {
            if (auto ok = runHcMixPostNormBatch(dev, l.hcAttnDownInject, l.hcAttnUp, batch); !ok)
                return ok;
        } else {
            if (auto ok = runHcMixBatch(dev, l.hcAttnNormDev, l.hcAttnNormElems, l.hcAttnDownInject, l.hcAttnUp, batch); !ok)
                return ok;
        }

        if (l.isRecurrent) {
            if (auto ok = matMat(dev, dev.bufBatchQkvGate, l.attnQkvGate, dev.bufBatchMixed, batch); !ok)
                return ok;
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, convDim + valDim, 0, convDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, convDim + valDim, convDim, valDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBetaAlpha, l.ssmBetaAlpha, dev.bufBatchMixed, batch); !ok)
                return ok;
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, m_config.ssmTimeStepRank * 2, 0, m_config.ssmTimeStepRank, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, m_config.ssmTimeStepRank * 2, m_config.ssmTimeStepRank, m_config.ssmTimeStepRank, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            const std::span<const Compute::BufferId> convSnaps(l.convStateSnaps.data(), batch - 1);
            const std::span<const Compute::BufferId> ssmSnaps(l.ssmStateSnaps.data(), batch - 1);
            if (auto ok = dev.backend->causalConv1dSiluBatchSnap(dev.bufBatchConvOut, l.convState, dev.bufBatchQkv, l.ssmConv1d.id, convSnaps, convDim, m_config.ssmConvKernel, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->deltaNetPrepareBatch(
                    dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta,
                    dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, l.ssmDtBias.id, l.ssmA.id,
                    m_config.ssmGroupCount, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->gatedDeltaNetBatchSnap(
                    dev.bufBatchGdnOut, l.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV,
                    dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, m_config.ssmTimeStepRank, m_config.ssmStateSize, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, l.ssmNorm.id, batch * m_config.ssmTimeStepRank, m_config.ssmStateSize, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBlockOut, l.ssmOut, dev.bufBatchGdnOut, batch); !ok)
                return ok;
        } else {
            if (auto ok = matMat(dev, dev.bufBatchQFull, l.attnQ, dev.bufBatchMixed, batch); !ok)
                return ok;
            if (auto ok = matMat(dev, dev.bufBatchK, l.attnK, dev.bufBatchMixed, batch); !ok)
                return ok;
            if (auto ok = matMat(dev, dev.bufBatchV, l.attnV, dev.bufBatchMixed, batch); !ok)
                return ok;
            if (auto ok = dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * m_config.numQHeads, m_config.headDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, l.attnQNorm.id, m_config.numQHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->kNormRopeKvStore(l.kCache, l.vCache, dev.bufBatchK, dev.bufBatchV, l.attnKNorm.id, m_config.numKVHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps, m_options.kvCacheType); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (l.hasQsa) {
                const std::size_t idxDim = m_config.indexerKeyLength;
                const std::size_t idxHeads = m_config.indexerHeadCount;
                const std::size_t cr = m_config.indexerCompressRatio;
                const std::size_t topPools = m_config.indexerTopK / cr;
                const std::size_t maxSel = topPools * cr + (cr - 1);
                if (auto ok = matMat(dev, dev.bufBatchIdxKRaw, l.indexKProj, dev.bufBatchMixed, batch); !ok)
                    return std::unexpected(ok.error());
                if (auto ok = dev.backend->qsaAppendAndPoolKeys(l.idxKPoolCache, l.idxKRawRing, dev.bufBatchIdxKRaw, l.indexKNorm.id, startPos, batch, idxDim, cr, 0, m_config.ropeFreqBase, m_config.ropeDim, eps); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (startPos + batch > m_config.indexerTopK) {
                    if (auto ok = matMat(dev, dev.bufBatchIdxQ, l.indexQProj, dev.bufBatchMixed, batch); !ok)
                        return std::unexpected(ok.error());
                    if (auto ok = dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, l.indexQNorm.id, idxHeads, idxDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, l.idxKPoolCache, startPos, batch, idxHeads, idxDim, cr, m_config.indexerTopK); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                    if (auto ok = dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, batch, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                } else {
                    if (auto ok = dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType); !ok)
                        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                }
            } else if (auto ok = dev.backend->gqaAttentionBatch(
                           dev.bufBatchAttnOut, dev.bufBatchQ, l.kCache, l.vCache, m_config.numQHeads, m_config.numKVHeads,
                           m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * qDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matMat(dev, dev.bufBatchBlockOut, l.attnOutput, dev.bufBatchAttnOut, batch); !ok)
                return ok;
        }

        if (auto ok = dev.backend->hcResidualInjectAndNorm(
                dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, l.hcFfnNormDev,
                m_config.hcLowRank, hc, hidden, l.hcFfnNormElems == hidden, eps, hc, batch);
            !ok) {
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = runHcMixPostNormBatch(dev, l.hcFfnDownInject, l.hcFfnUp, batch); !ok)
            return ok;
        if (auto ok = runMoeFfnBatch(dev, l, batch); !ok)
            return ok;

        if (il + 1 < m_layers.size() && m_layers[il + 1].deviceIdx == curDev && !m_layers[il + 1].hasPle) {
            const LayerWeights& next = m_layers[il + 1];
            if (auto ok = dev.backend->hcResidualInjectAndNorm(
                    dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, next.hcAttnNormDev,
                    m_config.hcLowRank, hc, hidden, next.hcAttnNormElems == hidden, eps, hc, batch);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            normReady = true;
        } else {
            if (auto ok = dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, m_config.hcLowRank, hc, hidden, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
        }
    }

    for (const std::uint32_t tok : tokens)
        m_tokHistory.push_back(tok);

    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
    if (curDev != m_outputDeviceIdx) {
        if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = outDev.backend->upload(outDev.bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }

    // Batched output HC mix: m_outputHcDown has rows == hcLowRank (no inject rows), so activate
    // all batch * hcLowRank elements in one call dividing by hc (REQ-020-02).
    const std::size_t loDim = m_config.hcLowRank;
    const bool broadcast = (m_outputHcNormElems == hidden);
    if (auto ok = outDev.backend->groupedRmsNorm(outDev.bufBatchHcIn, outDev.bufBatchResHc, m_outputHcNormDev, batch * hc, hidden, broadcast, eps, hc); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(outDev, outDev.bufBatchHcLo, m_outputHcDown, outDev.bufBatchHcIn, batch); !ok)
        return ok;
    if (auto ok = outDev.backend->hcActivateLo(outDev.bufBatchHcLo, batch * loDim, hc, 1); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMat(outDev, outDev.bufBatchHcGate, m_outputHcUp, outDev.bufBatchHcLo, batch); !ok)
        return ok;
    if (auto ok = outDev.backend->hcCombineStreams(outDev.bufBatchMixed, outDev.bufBatchHcIn, outDev.bufBatchHcGate, hc, hidden, batch); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    return matMat(outDev, outDev.bufVerifyLogits, m_lmHead, outDev.bufBatchMixed, batch);
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardBatchVerifyTp(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos)
{
    const std::size_t batch = tokens.size();
    if (batch < 2 || batch > kMaxSpecBatch)
        return std::unexpected(runnerError("Invalid speculative verify batch size", "invalid_batch"));
    if (auto ok = ensureSpecBuffers(); !ok)
        return ok;

    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hcDim = hc * hidden;
    const std::size_t localKeyDim = m_tpLocalSsmG * m_config.ssmStateSize;
    const std::size_t localValDim = m_tpLocalSsmV * m_config.ssmStateSize;
    const std::size_t localConvDim = localKeyDim * 2 + localValDim;
    const std::size_t localQDim = m_tpLocalQHeads * m_config.headDim;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    for (std::size_t r = 0; r < m_tpSize; ++r) {
        const bool needsPle = (r == 0) && std::any_of(m_layers.begin(), m_layers.end(), [](const LayerWeights& l) { return l.hasPle; });
        if (auto ok = ensureBatchBuffers(m_devices[r], needsPle); !ok)
            return ok;
    }

    m_hBatchResHc.resize(batch * hcDim);
    for (std::size_t t = 0; t < batch; ++t) {
        const std::uint32_t tok = tokens[t];
        if (tok >= m_config.vocabSize)
            return std::unexpected(runnerError("Token ID out of range", "invalid_token"));
        float* dst = m_hBatchResHc.data() + t * hcDim;
        const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tok) * m_tokEmbd.rowBytes;
        if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, dst))
            return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
        for (std::size_t s = 1; s < hc; ++s)
            std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
    }

    if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
            auto& dev = m_devices[r];
            if (auto e = dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            return { };
        });
        !ok) {
        return ok;
    }

    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.hasPle) {
            if (auto e = m_devices[0].backend->download(m_devices[0].bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            if (auto ok = runPleLayerBatch(m_devices[0], m_hBatchResHc, l, tokens, true); !ok)
                return ok;
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    if (auto e = m_devices[r].backend->upload(m_devices[r].bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    return { };
                });
                !ok) {
                return ok;
            }
            normReady = false;
        }

        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                LayerShard& sh = l.shards[r];
                if (normReady) {
                    if (auto h = runHcMixPostNormBatch(dev, sh.hcAttnDownInject, sh.hcAttnUp, batch); !h)
                        return h;
                } else {
                    if (auto h = runHcMixBatch(dev, sh.hcAttnNormDev, sh.hcAttnNormElems, sh.hcAttnDownInject, sh.hcAttnUp, batch); !h)
                        return h;
                }
                if (l.isRecurrent) {
                    if (auto e = matMat(dev, dev.bufBatchQkvGate, sh.attnQkvGate, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, localConvDim + localValDim, 0, localConvDim, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, localConvDim + localValDim, localConvDim, localValDim, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matMat(dev, dev.bufBatchBetaAlpha, sh.ssmBetaAlpha, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, m_tpLocalSsmV * 2, 0, m_tpLocalSsmV, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, m_tpLocalSsmV * 2, m_tpLocalSsmV, m_tpLocalSsmV, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    const std::span<const Compute::BufferId> convSnaps(sh.convStateSnaps.data(), batch - 1);
                    const std::span<const Compute::BufferId> ssmSnaps(sh.ssmStateSnaps.data(), batch - 1);
                    if (auto e = dev.backend->causalConv1dSiluBatchSnap(dev.bufBatchConvOut, sh.convState, dev.bufBatchQkv, sh.ssmConv1d.id, convSnaps, localConvDim, m_config.ssmConvKernel, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->deltaNetPrepareBatch(
                            dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta,
                            dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, sh.ssmDtBias.id, sh.ssmA.id,
                            m_tpLocalSsmG, m_tpLocalSsmV, m_config.ssmStateSize, eps, batch);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->gatedDeltaNetBatchSnap(
                            dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV,
                            dev.bufBatchDecay, dev.bufBatchBeta, ssmSnaps, m_tpLocalSsmV, m_config.ssmStateSize, batch);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, sh.ssmNorm.id, batch * m_tpLocalSsmV, m_config.ssmStateSize, eps); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matMat(dev, dev.bufBatchBlockOut, sh.ssmOut, dev.bufBatchGdnOut, batch); !e)
                        return e;
                } else {
                    if (auto e = matMat(dev, dev.bufBatchQFull, sh.attnQ, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = matMat(dev, dev.bufBatchK, sh.attnK, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = matMat(dev, dev.bufBatchV, sh.attnV, dev.bufBatchMixed, batch); !e)
                        return e;
                    if (auto e = dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * m_tpLocalQHeads, m_config.headDim); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, sh.attnQNorm.id, m_tpLocalQHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->kNormRopeKvStore(sh.kCache, sh.vCache, dev.bufBatchK, dev.bufBatchV, sh.attnKNorm.id, m_tpLocalKVHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps, m_options.kvCacheType); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (sh.hasQsa) {
                        const std::size_t idxDim = m_config.indexerKeyLength;
                        const std::size_t idxHeads = m_config.indexerHeadCount;
                        const std::size_t cr = m_config.indexerCompressRatio;
                        const std::size_t topPools = m_config.indexerTopK / cr;
                        const std::size_t maxSel = topPools * cr + (cr - 1);
                        if (auto e = matMat(dev, dev.bufBatchIdxKRaw, sh.indexKProj, dev.bufBatchMixed, batch); !e)
                            return e;
                        if (auto e = dev.backend->qsaAppendAndPoolKeys(sh.idxKPoolCache, sh.idxKRawRing, dev.bufBatchIdxKRaw, sh.indexKNorm.id, startPos, batch, idxDim, cr, 0, m_config.ropeFreqBase, m_config.ropeDim, eps); !e)
                            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        if (startPos + batch > m_config.indexerTopK) {
                            if (auto e = matMat(dev, dev.bufBatchIdxQ, sh.indexQProj, dev.bufBatchMixed, batch); !e)
                                return e;
                            if (auto e = dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, sh.indexQNorm.id, idxHeads, idxDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (auto e = dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, sh.idxKPoolCache, startPos, batch, idxHeads, idxDim, cr, m_config.indexerTopK); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (auto e = dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, m_tpLocalQHeads, m_tpLocalKVHeads, m_config.headDim, batch, attnScale, m_options.kvCacheType); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        } else {
                            if (auto e = dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, m_tpLocalQHeads, m_tpLocalKVHeads, m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                        }
                    } else if (auto e = dev.backend->gqaAttentionBatch(
                                   dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, m_tpLocalQHeads, m_tpLocalKVHeads,
                                   m_config.headDim, startPos, batch, attnScale, m_options.kvCacheType);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                    if (auto e = dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * localQDim); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = matMat(dev, dev.bufBatchBlockOut, sh.attnOutput, dev.bufBatchAttnOut, batch); !e)
                        return e;
                }
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(batch); !ok)
            return ok;

        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                LayerShard& sh = l.shards[r];
                if (auto e = dev.backend->hcResidualInjectAndNorm(
                        dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev,
                        m_config.hcLowRank, hc, hidden, sh.hcFfnNormElems == hidden, eps, hc, batch);
                    !e) {
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                }
                if (auto h = runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch); !h)
                    return h;
                if (auto m = runMoeFfnBatchShard(dev, l, sh, batch); !m)
                    return m;
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(batch); !ok)
            return ok;

        const bool fuseNextAttn = (il + 1 < m_layers.size() && !m_layers[il + 1].hasPle);
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (fuseNextAttn) {
                    const LayerShard& next = m_layers[il + 1].shards[r];
                    if (auto e = dev.backend->hcResidualInjectAndNorm(
                            dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, next.hcAttnNormDev,
                            m_config.hcLowRank, hc, hidden, next.hcAttnNormElems == hidden, eps, hc, batch);
                        !e) {
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    }
                } else {
                    if (auto e = dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, m_config.hcLowRank, hc, hidden, batch); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                }
                return { };
            });
            !ok) {
            return ok;
        }
        normReady = fuseNextAttn;
    }

    for (const std::uint32_t tok : tokens)
        m_tokHistory.push_back(tok);

    const std::size_t loDim = m_config.hcLowRank;
    const bool broadcast = (m_outputHcNormElems == hidden);
    return parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
        DeviceSlot& dev = m_devices[r];
        if (auto e = dev.backend->groupedRmsNorm(dev.bufBatchHcIn, dev.bufBatchResHc, m_outputHcNormShards[r], batch * hc, hidden, broadcast, eps, hc); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto m = matMat(dev, dev.bufBatchHcLo, m_outputHcDownShards[r], dev.bufBatchHcIn, batch); !m)
            return m;
        if (auto e = dev.backend->hcActivateLo(dev.bufBatchHcLo, batch * loDim, hc, 1); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto m = matMat(dev, dev.bufBatchHcGate, m_outputHcUpShards[r], dev.bufBatchHcLo, batch); !m)
            return m;
        if (auto e = dev.backend->hcCombineStreams(dev.bufBatchMixed, dev.bufBatchHcIn, dev.bufBatchHcGate, hc, hidden, batch); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto m = matMat(dev, dev.bufVerifyLogits, m_lmHeadShards[r], dev.bufBatchMixed, batch); !m)
            return m;
        if (auto f = dev.backend->flush(); !f)
            return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
        return { };
    });
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardMtpToken(
    std::uint32_t tokenId,
    Compute::BufferId hBuf,
    std::size_t kvPos,
    std::size_t ropePos,
    bool computeLogits)
{
    (void)hBuf;
    return runMtpForward(std::span(&tokenId, 1), false, false, kvPos, ropePos, computeLogits);
}

std::expected<void, APIError> Qwen4ExpModelRunner::forwardMtpBatch(
    std::span<const std::uint32_t> tokens,
    Compute::BufferId hBuf,
    std::size_t kvPosStart,
    std::size_t ropePosStart,
    bool computeLogits)
{
    (void)hBuf;
    return runMtpForward(tokens, true, false, kvPosStart, ropePosStart, computeLogits);
}

std::expected<void, APIError> Qwen4ExpModelRunner::runMtpForward(
    std::span<const std::uint32_t> tokens,
    bool useBatchH,
    bool useChainH,
    std::size_t kvPosStart,
    std::size_t ropePosStart,
    bool computeLogits)
{
    if (!m_mtpActive || !m_mtp || tokens.empty())
        return { };
    const std::size_t batch = tokens.size();
    if (batch > kMaxPrefillBatch)
        return std::unexpected(runnerError("MTP batch size exceeds kMaxPrefillBatch", "invalid_batch"));

    MtpBlock& mtp = *m_mtp;
    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hcDim = hc * hidden;
    const float eps = m_config.rmsEps;
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));

    // Dequantize token embeddings into host staging [batch, hidden].
    std::vector<float> embHost(batch * hidden);
    for (std::size_t t = 0; t < batch; ++t) {
        if (tokens[t] >= m_config.vocabSize)
            return std::unexpected(runnerError("MTP token ID out of range", "invalid_token"));
        const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tokens[t]) * m_tokEmbd.rowBytes;
        if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, embHost.data() + t * hidden))
            return std::unexpected(runnerError("Unsupported token_embd type in MTP", "unsupported_type"));
    }

    auto runSingleOn = [&](DeviceSlot& dev,
                           Compute::BufferId eNormW,
                           Compute::BufferId hNormW,
                           const DeviceWeight& ehProjW,
                           const LayerWeights& layer,
                           const LayerShard* shard,
                           std::size_t qHeads,
                           std::size_t kvHeads) -> std::expected<void, APIError> {
        const std::size_t qDim = qHeads * m_config.headDim;
        const std::size_t kvDim = kvHeads * m_config.headDim;
        const Compute::BufferId hSrc = useChainH ? dev.bufMtpChainHidden : (useBatchH ? dev.bufMtpBatchH : dev.bufMtpLastHidden);
        if (auto e = dev.backend->upload(dev.bufMtpENorm, std::as_bytes(std::span(embHost))); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->headRmsNorm(dev.bufMtpENorm, dev.bufMtpENorm, eNormW, 1, hidden, eps); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->groupedRmsNorm(dev.bufHcIn, hSrc, hNormW, hc, hidden, mtp.hNormElems == hidden, eps, hc); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->mtpConcatHc(dev.bufMtpEhIn, dev.bufMtpENorm, dev.bufHcIn, hc, hidden, 1); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto m = matMat(dev, dev.bufResHc, ehProjW, dev.bufMtpEhIn, hc); !m)
            return m;

        const Compute::BufferId hcAttnN = shard ? shard->hcAttnNormDev : layer.hcAttnNormDev;
        const std::size_t hcAttnNE = shard ? shard->hcAttnNormElems : layer.hcAttnNormElems;
        const DeviceWeight& hcAttnDI = shard ? shard->hcAttnDownInject : layer.hcAttnDownInject;
        const DeviceWeight& hcAttnU = shard ? shard->hcAttnUp : layer.hcAttnUp;
        const DeviceWeight& wQ = shard ? shard->attnQ : layer.attnQ;
        const DeviceWeight& wK = shard ? shard->attnK : layer.attnK;
        const DeviceWeight& wV = shard ? shard->attnV : layer.attnV;
        const DeviceWeight& wO = shard ? shard->attnOutput : layer.attnOutput;
        const DeviceWeight& wQN = shard ? shard->attnQNorm : layer.attnQNorm;
        const DeviceWeight& wKN = shard ? shard->attnKNorm : layer.attnKNorm;
        const Compute::BufferId kC = shard ? shard->kCache : layer.kCache;
        const Compute::BufferId vC = shard ? shard->vCache : layer.vCache;

        if (auto h = runHcMixDevice(dev, hcAttnN, hcAttnNE, hcAttnDI, hcAttnU); !h)
            return h;
        if (auto m = matVec(dev, dev.bufQFull, wQ, dev.bufMixed); !m)
            return m;
        if (auto m = matVec(dev, dev.bufK, wK, dev.bufMixed); !m)
            return m;
        if (auto m = matVec(dev, dev.bufV, wV, dev.bufMixed); !m)
            return m;
        if (auto e = dev.backend->splitInterleaved(dev.bufQ, dev.bufQGate, dev.bufQFull, qHeads, m_config.headDim); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        // MTP pairs (h_p, x_{p+1}): RoPE uses ropePos == kvPos + 1, so keep headRmsNormRope + kvCacheAppend separate.
        if (auto e = dev.backend->headRmsNormRope(dev.bufQ, dev.bufQ, wQN.id, qHeads, m_config.headDim, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, 1, eps); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->headRmsNormRope(dev.bufK, dev.bufK, wKN.id, kvHeads, m_config.headDim, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, 1, eps); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->kvCacheAppend(kC, vC, dev.bufK, dev.bufV, kvPosStart, kvDim, m_options.kvCacheType); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, kC, vC, qHeads, kvHeads, m_config.headDim, kvPosStart + 1, attnScale, m_options.kvCacheType); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, qDim); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto m = matVec(dev, dev.bufBlockOut, wO, dev.bufAttnOut); !m)
            return m;
        if (m_tensorParallel) {
            if (auto f = dev.backend->flush(); !f)
                return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
        }
        return { };
    };

    if (batch == 1) {
        if (m_tensorParallel) {
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    return runSingleOn(m_devices[r], mtp.eNormShards[r], mtp.hNormShards[r], mtp.ehProjShards[r],
                        mtp.layer, &mtp.layer.shards[r], m_tpLocalQHeads, m_tpLocalKVHeads);
                });
                !ok) {
                return ok;
            }
            if (auto ok = allReduceBlockOut(1); !ok)
                return ok;
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    DeviceSlot& dev = m_devices[r];
                    const LayerShard& sh = mtp.layer.shards[r];
                    if (auto e = dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcFfnNormDev, m_config.hcLowRank, hc, hidden, sh.hcFfnNormElems == hidden, eps, hc); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto h = runHcMixPostNormDevice(dev, sh.hcFfnDownInject, sh.hcFfnUp); !h)
                        return h;
                    if (auto m = runMoeFfnShard(dev, mtp.layer, sh); !m)
                        return m;
                    if (auto f = dev.backend->flush(); !f)
                        return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                    return { };
                });
                !ok) {
                return ok;
            }
            if (auto ok = allReduceBlockOut(1); !ok)
                return ok;
            return parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                if (auto e = dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, m_config.hcLowRank, hc, hidden); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->copyBuffer(dev.bufMtpChainHidden, dev.bufResHc, hcDim * sizeof(float)); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (computeLogits) {
                    if (auto h = runHcMixDevice(dev, mtp.hcHeadNormShards[r], mtp.hcHeadNormElems, mtp.hcHeadDownShards[r], mtp.hcHeadUpShards[r]); !h)
                        return h;
                    if (auto m = matVec(dev, dev.bufLogits, m_lmHeadShards[r], dev.bufMixed); !m)
                        return m;
                }
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
        }

        DeviceSlot& dev = m_devices[mtp.layer.deviceIdx];
        if (auto ok = runSingleOn(dev, mtp.eNormDev, mtp.hNormDev, mtp.ehProj,
                mtp.layer, nullptr, m_config.numQHeads, m_config.numKVHeads);
            !ok) {
            return ok;
        }
        if (auto e = dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, mtp.layer.hcFfnNormDev, m_config.hcLowRank, hc, hidden, mtp.layer.hcFfnNormElems == hidden, eps, hc); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto h = runHcMixPostNormDevice(dev, mtp.layer.hcFfnDownInject, mtp.layer.hcFfnUp); !h)
            return h;
        if (auto m = runMoeFfn(dev, mtp.layer); !m)
            return m;
        if (auto e = dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, m_config.hcLowRank, hc, hidden); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (auto e = dev.backend->copyBuffer(dev.bufMtpChainHidden, dev.bufResHc, hcDim * sizeof(float)); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        if (!computeLogits)
            return { };
        if (auto h = runHcMixDevice(dev, mtp.hcHeadNormDev, mtp.hcHeadNormElems, mtp.hcHeadDown, mtp.hcHeadUp); !h)
            return h;
        return matVec(dev, dev.bufLogits, m_lmHead, dev.bufMixed);
    }

    // Batched path (batch >= 2).
    if (m_tensorParallel) {
        for (std::size_t r = 0; r < m_tpSize; ++r) {
            if (auto ok = ensureBatchBuffers(m_devices[r], false); !ok)
                return ok;
        }
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                const LayerShard& sh = mtp.layer.shards[r];
                const std::size_t qDim = m_tpLocalQHeads * m_config.headDim;
                const std::size_t kvDim = m_tpLocalKVHeads * m_config.headDim;
                const Compute::BufferId hSrc = useBatchH ? dev.bufMtpBatchH : dev.bufBatchResHc;
                if (auto e = dev.backend->upload(dev.bufBatchMtpENorm, std::as_bytes(std::span(embHost))); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->headRmsNorm(dev.bufBatchMtpENorm, dev.bufBatchMtpENorm, mtp.eNormShards[r], batch, hidden, eps); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->groupedRmsNorm(dev.bufBatchHcIn, hSrc, mtp.hNormShards[r], batch * hc, hidden, mtp.hNormElems == hidden, eps, hc); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->mtpConcatHc(dev.bufBatchMtpEhIn, dev.bufBatchMtpENorm, dev.bufBatchHcIn, hc, hidden, batch); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto m = matMat(dev, dev.bufBatchResHc, mtp.ehProjShards[r], dev.bufBatchMtpEhIn, batch * hc); !m)
                    return m;
                if (auto h = runHcMixBatch(dev, sh.hcAttnNormDev, sh.hcAttnNormElems, sh.hcAttnDownInject, sh.hcAttnUp, batch); !h)
                    return h;
                if (auto m = matMat(dev, dev.bufBatchQFull, sh.attnQ, dev.bufBatchMixed, batch); !m)
                    return m;
                if (auto m = matMat(dev, dev.bufBatchK, sh.attnK, dev.bufBatchMixed, batch); !m)
                    return m;
                if (auto m = matMat(dev, dev.bufBatchV, sh.attnV, dev.bufBatchMixed, batch); !m)
                    return m;
                if (auto e = dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * m_tpLocalQHeads, m_config.headDim); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, sh.attnQNorm.id, m_tpLocalQHeads, m_config.headDim, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->headRmsNormRope(dev.bufBatchK, dev.bufBatchK, sh.attnKNorm.id, m_tpLocalKVHeads, m_config.headDim, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->kvCacheAppendBatch(sh.kCache, sh.vCache, dev.bufBatchK, dev.bufBatchV, kvPosStart, kvDim, batch, m_options.kvCacheType); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, m_tpLocalQHeads, m_tpLocalKVHeads, m_config.headDim, kvPosStart, batch, attnScale, m_options.kvCacheType); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto e = dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * qDim); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto m = matMat(dev, dev.bufBatchBlockOut, sh.attnOutput, dev.bufBatchAttnOut, batch); !m)
                    return m;
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(batch); !ok)
            return ok;
        if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                DeviceSlot& dev = m_devices[r];
                const LayerShard& sh = mtp.layer.shards[r];
                if (auto e = dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, m_config.hcLowRank, hc, hidden, sh.hcFfnNormElems == hidden, eps, hc, batch); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto h = runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch); !h)
                    return h;
                if (auto m = runMoeFfnBatchShard(dev, mtp.layer, sh, batch); !m)
                    return m;
                if (auto f = dev.backend->flush(); !f)
                    return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
                return { };
            });
            !ok) {
            return ok;
        }
        if (auto ok = allReduceBlockOut(batch); !ok)
            return ok;
        const std::size_t lastOff = (batch - 1) * hcDim;
        return parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
            DeviceSlot& dev = m_devices[r];
            if (auto e = dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, m_config.hcLowRank, hc, hidden, batch); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            if (auto e = dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, lastOff, hcDim); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            if (computeLogits) {
                if (auto e = dev.backend->copyBuffer(dev.bufResHc, dev.bufMtpChainHidden, hcDim * sizeof(float)); !e)
                    return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                if (auto h = runHcMixDevice(dev, mtp.hcHeadNormShards[r], mtp.hcHeadNormElems, mtp.hcHeadDownShards[r], mtp.hcHeadUpShards[r]); !h)
                    return h;
                if (auto m = matVec(dev, dev.bufLogits, m_lmHeadShards[r], dev.bufMixed); !m)
                    return m;
            }
            if (auto f = dev.backend->flush(); !f)
                return std::unexpected(runnerError(std::string(Compute::describeError(f.error()))));
            return { };
        });
    }

    DeviceSlot& dev = m_devices[mtp.layer.deviceIdx];
    if (auto ok = ensureBatchBuffers(dev, false); !ok)
        return ok;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const Compute::BufferId hSrc = useBatchH ? dev.bufMtpBatchH : dev.bufBatchResHc;
    if (auto e = dev.backend->upload(dev.bufBatchMtpENorm, std::as_bytes(std::span(embHost))); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->headRmsNorm(dev.bufBatchMtpENorm, dev.bufBatchMtpENorm, mtp.eNormDev, batch, hidden, eps); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->groupedRmsNorm(dev.bufBatchHcIn, hSrc, mtp.hNormDev, batch * hc, hidden, mtp.hNormElems == hidden, eps, hc); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->mtpConcatHc(dev.bufBatchMtpEhIn, dev.bufBatchMtpENorm, dev.bufBatchHcIn, hc, hidden, batch); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto m = matMat(dev, dev.bufBatchResHc, mtp.ehProj, dev.bufBatchMtpEhIn, batch * hc); !m)
        return m;
    if (auto h = runHcMixBatch(dev, mtp.layer.hcAttnNormDev, mtp.layer.hcAttnNormElems, mtp.layer.hcAttnDownInject, mtp.layer.hcAttnUp, batch); !h)
        return h;
    if (auto m = matMat(dev, dev.bufBatchQFull, mtp.layer.attnQ, dev.bufBatchMixed, batch); !m)
        return m;
    if (auto m = matMat(dev, dev.bufBatchK, mtp.layer.attnK, dev.bufBatchMixed, batch); !m)
        return m;
    if (auto m = matMat(dev, dev.bufBatchV, mtp.layer.attnV, dev.bufBatchMixed, batch); !m)
        return m;
    if (auto e = dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * m_config.numQHeads, m_config.headDim); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, mtp.layer.attnQNorm.id, m_config.numQHeads, m_config.headDim, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->headRmsNormRope(dev.bufBatchK, dev.bufBatchK, mtp.layer.attnKNorm.id, m_config.numKVHeads, m_config.headDim, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, eps); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->kvCacheAppendBatch(mtp.layer.kCache, mtp.layer.vCache, dev.bufBatchK, dev.bufBatchV, kvPosStart, kvDim, batch, m_options.kvCacheType); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, mtp.layer.kCache, mtp.layer.vCache, m_config.numQHeads, m_config.numKVHeads, m_config.headDim, kvPosStart, batch, attnScale, m_options.kvCacheType); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto e = dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * qDim); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto m = matMat(dev, dev.bufBatchBlockOut, mtp.layer.attnOutput, dev.bufBatchAttnOut, batch); !m)
        return m;
    if (auto e = dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, mtp.layer.hcFfnNormDev, m_config.hcLowRank, hc, hidden, mtp.layer.hcFfnNormElems == hidden, eps, hc, batch); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto h = runHcMixPostNormBatch(dev, mtp.layer.hcFfnDownInject, mtp.layer.hcFfnUp, batch); !h)
        return h;
    if (auto m = runMoeFfnBatch(dev, mtp.layer, batch); !m)
        return m;
    if (auto e = dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, m_config.hcLowRank, hc, hidden, batch); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    const std::size_t lastOff = (batch - 1) * hcDim;
    if (auto e = dev.backend->copyFloatSlice(dev.bufMtpChainHidden, dev.bufBatchResHc, lastOff, hcDim); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (!computeLogits)
        return { };
    if (auto e = dev.backend->copyBuffer(dev.bufResHc, dev.bufMtpChainHidden, hcDim * sizeof(float)); !e)
        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
    if (auto h = runHcMixDevice(dev, mtp.hcHeadNormDev, mtp.hcHeadNormElems, mtp.hcHeadDown, mtp.hcHeadUp); !h)
        return h;
    return matVec(dev, dev.bufLogits, m_lmHead, dev.bufMixed);
}

std::expected<void, APIError> Qwen4ExpModelRunner::buildSamplingDistribution(
    const ChatCompletionRequest& request,
    std::span<const std::uint32_t> uniqueSeenIds,
    std::vector<std::pair<std::uint32_t, double>>& outDist)
{
    outDist.clear();
    const float temperature = static_cast<float>(request.temperature.value_or(0.7));
    const double topP = request.topP.value_or(0.95);
    const double minP = request.minP.value_or(0.0);
    const std::size_t topK = request.topK.value_or(20);
    const float presencePenalty = static_cast<float>(request.presencePenalty.value_or(0.0));
    const float repPenalty = static_cast<float>(request.repetitionPenalty.value_or(1.0));
    const bool hasRepPenalty = std::abs(repPenalty - 1.0F) > 1e-6F;
    const bool hasPenalties = (presencePenalty != 0.0F || hasRepPenalty) && !uniqueSeenIds.empty();
    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];

    auto applyDevPen = [&](DeviceSlot& dev, std::size_t shardRows, std::size_t tokenOffset) -> std::expected<void, APIError> {
        if (!hasPenalties)
            return { };
        if (uniqueSeenIds.size() > dev.seenTokensCap) {
            const std::size_t newCap = std::max<std::size_t>(1024, std::max(uniqueSeenIds.size(), dev.seenTokensCap * 2));
            auto newBuf = dev.backend->allocate(newCap * sizeof(std::uint32_t));
            if (!newBuf)
                return std::unexpected(runnerError("Failed to allocate seen-token buffer", "alloc_failed"));
            if (dev.bufSeenTokens != Compute::invalidBufferId)
                (void)dev.backend->free(dev.bufSeenTokens);
            dev.bufSeenTokens = *newBuf;
            dev.seenTokensCap = newCap;
            dev.uploadedSeenCount = 0;
        }
        if (dev.uploadedSeenCount < uniqueSeenIds.size()) {
            const auto delta = uniqueSeenIds.subspan(dev.uploadedSeenCount);
            if (auto e = dev.backend->upload(dev.bufSeenTokens, std::as_bytes(delta), dev.uploadedSeenCount * sizeof(std::uint32_t)); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            dev.uploadedSeenCount = uniqueSeenIds.size();
        }
        if (auto e = dev.backend->applyTokenPenalties(dev.bufLogits, shardRows, dev.bufSeenTokens, uniqueSeenIds.size(), repPenalty, presencePenalty, tokenOffset); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        return { };
    };

    if (m_tensorParallel) {
        if (hasPenalties) {
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    return applyDevPen(m_devices[r], m_lmHeadShards[r].rows, m_lmHeadRowOffsets[r]);
                });
                !ok) {
                return ok;
            }
        }
    } else if (auto ok = applyDevPen(outDev, m_config.vocabSize, 0); !ok) {
        return ok;
    }

    const float effTemp = std::max(temperature, 1e-6F);
    std::vector<std::pair<float, std::uint32_t>> cand;
    if (topK >= 1 && topK <= 256) {
        const std::size_t k = std::min<std::size_t>(topK, m_config.vocabSize);
        if (m_tensorParallel) {
            std::vector<std::vector<float>> shardVals(m_tpSize);
            std::vector<std::vector<std::uint32_t>> shardIds(m_tpSize);
            for (std::size_t r = 0; r < m_tpSize; ++r) {
                const std::size_t localK = std::min<std::size_t>(k, m_lmHeadShards[r].rows);
                shardVals[r].resize(localK);
                shardIds[r].resize(localK);
            }
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    DeviceSlot& dev = m_devices[r];
                    const std::size_t localK = shardVals[r].size();
                    if (auto e = dev.backend->topKSelect(dev.bufTopKVals, dev.bufTopKIds, dev.bufLogits, m_lmHeadShards[r].rows, localK); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->download(dev.bufTopKVals, std::as_writable_bytes(std::span(shardVals[r]))); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->download(dev.bufTopKIds, std::as_writable_bytes(std::span(shardIds[r]))); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    return { };
                });
                !ok) {
                return ok;
            }
            cand.reserve(m_tpSize * k);
            for (std::size_t r = 0; r < m_tpSize; ++r) {
                const auto rowOff = static_cast<std::uint32_t>(m_lmHeadRowOffsets[r]);
                for (std::size_t i = 0; i < shardVals[r].size(); ++i)
                    cand.emplace_back(shardVals[r][i], rowOff + shardIds[r][i]);
            }
            std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k), cand.end(),
                [](const auto& a, const auto& b) {
                    if (a.first != b.first) {
                        const bool an = std::isnan(a.first);
                        const bool bn = std::isnan(b.first);
                        if (an || bn)
                            return !an && bn;
                        return a.first > b.first;
                    }
                    return a.second < b.second;
                });
            cand.resize(k);
            for (auto& [s, id] : cand)
                s /= effTemp;
        } else {
            std::array<float, 256> topVals { };
            std::array<std::uint32_t, 256> topIds { };
            if (auto ok = outDev.backend->topKSelect(outDev.bufTopKVals, outDev.bufTopKIds, outDev.bufLogits, m_config.vocabSize, k); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = outDev.backend->download(outDev.bufTopKVals, std::as_writable_bytes(std::span(topVals.data(), k))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = outDev.backend->download(outDev.bufTopKIds, std::as_writable_bytes(std::span(topIds.data(), k))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            cand.reserve(k);
            for (std::size_t i = 0; i < k; ++i)
                cand.emplace_back(topVals[i] / effTemp, topIds[i]);
        }
    } else {
        std::vector<float> logits(m_config.vocabSize);
        if (m_tensorParallel) {
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    DeviceSlot& dev = m_devices[r];
                    const auto slice = std::span<float>(logits.data() + m_lmHeadRowOffsets[r], m_lmHeadShards[r].rows);
                    if (auto e = dev.backend->download(dev.bufLogits, std::as_writable_bytes(slice)); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    return { };
                });
                !ok) {
                return ok;
            }
        } else if (auto ok = outDev.backend->download(outDev.bufLogits, std::as_writable_bytes(std::span(logits))); !ok) {
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        cand.reserve(logits.size());
        for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(logits.size()); ++i)
            cand.emplace_back(logits[i] / effTemp, i);
        const std::size_t keep = std::min<std::size_t>(topK > 0 ? topK : cand.size(), cand.size());
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(keep);
    }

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
    outDist.reserve(cut);
    for (std::size_t i = 0; i < cut; ++i)
        outDist.emplace_back(cand[i].second, renorm > 0.0 ? (probs[i] / renorm) : (1.0 / static_cast<double>(cut)));
    return { };
}

std::expected<std::uint32_t, APIError> Qwen4ExpModelRunner::sampleNextToken(
    const ChatCompletionRequest& request,
    std::span<const std::uint32_t> uniqueSeenIds,
    std::size_t stepIndex)
{
    const float temperature = static_cast<float>(request.temperature.value_or(0.7));
    const double topP = request.topP.value_or(0.95);
    const double minP = request.minP.value_or(0.0);
    const std::size_t topK = request.topK.value_or(20);
    const float presencePenalty = static_cast<float>(request.presencePenalty.value_or(0.0));
    const float repPenalty = static_cast<float>(request.repetitionPenalty.value_or(1.0));
    const bool hasRepPenalty = std::abs(repPenalty - 1.0F) > 1e-6F;
    const bool hasPenalties = (presencePenalty != 0.0F || hasRepPenalty) && !uniqueSeenIds.empty();
    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];

    auto applyDevicePenalties = [&](DeviceSlot& dev, std::size_t shardRows, std::size_t tokenOffset) -> std::expected<void, APIError> {
        if (!hasPenalties)
            return { };
        if (uniqueSeenIds.size() > dev.seenTokensCap) {
            const std::size_t newCap = std::max<std::size_t>(1024, std::max(uniqueSeenIds.size(), dev.seenTokensCap * 2));
            auto newBuf = dev.backend->allocate(newCap * sizeof(std::uint32_t));
            if (!newBuf)
                return std::unexpected(runnerError("Failed to allocate seen-token buffer", "alloc_failed"));
            if (dev.bufSeenTokens != Compute::invalidBufferId)
                (void)dev.backend->free(dev.bufSeenTokens);
            dev.bufSeenTokens = *newBuf;
            dev.seenTokensCap = newCap;
            dev.uploadedSeenCount = 0;
        }
        if (dev.uploadedSeenCount < uniqueSeenIds.size()) {
            const auto delta = uniqueSeenIds.subspan(dev.uploadedSeenCount);
            if (auto e = dev.backend->upload(dev.bufSeenTokens, std::as_bytes(delta), dev.uploadedSeenCount * sizeof(std::uint32_t)); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            dev.uploadedSeenCount = uniqueSeenIds.size();
        }
        if (auto e = dev.backend->applyTokenPenalties(dev.bufLogits, shardRows, dev.bufSeenTokens, uniqueSeenIds.size(), repPenalty, presencePenalty, tokenOffset); !e)
            return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
        return { };
    };

    if (m_tensorParallel) {
        if (hasPenalties) {
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    return applyDevicePenalties(m_devices[r], m_lmHeadShards[r].rows, m_lmHeadRowOffsets[r]);
                });
                !ok) {
                return std::unexpected(ok.error());
            }
        }
        if (temperature <= 0.0F) {
            std::vector<float> vals(m_tpSize, -std::numeric_limits<float>::infinity());
            std::vector<std::uint32_t> idxs(m_tpSize, 0);
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    DeviceSlot& dev = m_devices[r];
                    if (auto e = dev.backend->argmax(dev.bufArgmaxVal, dev.bufArgmaxIdx, dev.bufLogits, m_lmHeadShards[r].rows); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->download(dev.bufArgmaxVal, std::as_writable_bytes(std::span(&vals[r], 1))); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->download(dev.bufArgmaxIdx, std::as_writable_bytes(std::span(&idxs[r], 1))); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    return { };
                });
                !ok) {
                return std::unexpected(ok.error());
            }
            std::uint32_t bestId = static_cast<std::uint32_t>(m_lmHeadRowOffsets[0]) + idxs[0];
            float bestVal = vals[0];
            for (std::size_t r = 1; r < m_tpSize; ++r) {
                const std::uint32_t candId = static_cast<std::uint32_t>(m_lmHeadRowOffsets[r]) + idxs[r];
                if (vals[r] > bestVal || (vals[r] == bestVal && candId < bestId)) {
                    bestVal = vals[r];
                    bestId = candId;
                }
            }
            return bestId;
        }
    } else {
        if (auto ok = applyDevicePenalties(outDev, m_config.vocabSize, 0); !ok)
            return std::unexpected(ok.error());
        if (temperature <= 0.0F) {
            if (auto ok = outDev.backend->argmax(outDev.bufArgmaxVal, outDev.bufArgmaxIdx, outDev.bufLogits, m_config.vocabSize); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            std::uint32_t bestId = 0;
            if (auto ok = outDev.backend->download(outDev.bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            return bestId;
        }
    }

    // Fast path: on-device 2-stage bitonic top-K avoids downloading the full vocab over PCIe (REQ-008, REQ-019-01).
    std::vector<std::pair<float, std::uint32_t>> cand;
    if (topK >= 1 && topK <= 256) {
        const std::size_t k = std::min<std::size_t>(topK, m_config.vocabSize);
        if (m_tensorParallel) {
            std::vector<std::vector<float>> shardVals(m_tpSize);
            std::vector<std::vector<std::uint32_t>> shardIds(m_tpSize);
            for (std::size_t r = 0; r < m_tpSize; ++r) {
                const std::size_t localK = std::min<std::size_t>(k, m_lmHeadShards[r].rows);
                shardVals[r].resize(localK);
                shardIds[r].resize(localK);
            }
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    DeviceSlot& dev = m_devices[r];
                    const std::size_t localK = shardVals[r].size();
                    if (auto e = dev.backend->topKSelect(dev.bufTopKVals, dev.bufTopKIds, dev.bufLogits, m_lmHeadShards[r].rows, localK); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->download(dev.bufTopKVals, std::as_writable_bytes(std::span(shardVals[r]))); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (auto e = dev.backend->download(dev.bufTopKIds, std::as_writable_bytes(std::span(shardIds[r]))); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    return { };
                });
                !ok) {
                return std::unexpected(ok.error());
            }
            cand.reserve(m_tpSize * k);
            for (std::size_t r = 0; r < m_tpSize; ++r) {
                const auto rowOff = static_cast<std::uint32_t>(m_lmHeadRowOffsets[r]);
                for (std::size_t i = 0; i < shardVals[r].size(); ++i)
                    cand.emplace_back(shardVals[r][i], rowOff + shardIds[r][i]);
            }
            std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k), cand.end(),
                [](const auto& a, const auto& b) {
                    if (a.first != b.first) {
                        const bool an = std::isnan(a.first);
                        const bool bn = std::isnan(b.first);
                        if (an || bn)
                            return !an && bn;
                        return a.first > b.first;
                    }
                    return a.second < b.second;
                });
            cand.resize(k);
            for (auto& [s, id] : cand)
                s /= temperature;
        } else {
            std::array<float, 256> topVals { };
            std::array<std::uint32_t, 256> topIds { };
            if (auto ok = outDev.backend->topKSelect(outDev.bufTopKVals, outDev.bufTopKIds, outDev.bufLogits, m_config.vocabSize, k); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = outDev.backend->download(outDev.bufTopKVals, std::as_writable_bytes(std::span(topVals.data(), k))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = outDev.backend->download(outDev.bufTopKIds, std::as_writable_bytes(std::span(topIds.data(), k))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            cand.reserve(k);
            for (std::size_t i = 0; i < k; ++i)
                cand.emplace_back(topVals[i] / temperature, topIds[i]);
        }
    } else {
        // Fallback for top_k == 0 or top_k > 256: penalties were already applied on-device above.
        std::vector<float> logits(m_config.vocabSize);
        if (m_tensorParallel) {
            if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    DeviceSlot& dev = m_devices[r];
                    const auto slice = std::span<float>(logits.data() + m_lmHeadRowOffsets[r], m_lmHeadShards[r].rows);
                    if (auto e = dev.backend->download(dev.bufLogits, std::as_writable_bytes(slice)); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    return { };
                });
                !ok) {
                return std::unexpected(ok.error());
            }
        } else if (auto ok = outDev.backend->download(outDev.bufLogits, std::as_writable_bytes(std::span(logits))); !ok) {
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }

        cand.reserve(logits.size());
        for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(logits.size()); ++i)
            cand.emplace_back(logits[i] / temperature, i);
        const std::size_t keep = std::min<std::size_t>(topK > 0 ? topK : cand.size(), cand.size());
        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(keep), cand.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(keep);
    }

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
    std::mt19937_64& rng = request.seed ? (localRng.seed(static_cast<std::uint64_t>(*request.seed) + stepIndex), localRng) : m_rng;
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

    const std::uint64_t remainingCtx = static_cast<std::uint64_t>(m_options.maxContextTokens - promptIds.size());
    const std::uint64_t maxNew = request.maxTokens
        ? std::min<std::uint64_t>(*request.maxTokens, remainingCtx)
        : remainingCtx;

    // REQ-018-05: measure runner prefill duration separately from streaming parser buffering.
    const auto prefillStart = std::chrono::steady_clock::now();

    // Prefix state cache lookup: prefer zero-restore live post-decode continuation, then longest
    // strict-prefix snapshot with partial recurrent-only restore when KV is still valid (REQ-018-05, REQ-019-01).
    // Bypass when DFlash2 is active because PrefixSnapshot does not yet store DFlash2 KV state (REQ-021-02).
    std::size_t startPos = 0;
    if (!m_dflash && m_options.prefixCacheSlots > 0 && promptIds.size() > 1) {
        const PrefixSnapshot* best = nullptr;
        for (const auto& snap : m_prefixCache) {
            const std::size_t len = snap.tokens.size();
            if (len > startPos && len < promptIds.size()
                && std::equal(snap.tokens.begin(), snap.tokens.end(), promptIds.begin())) {
                best = &snap;
                startPos = len;
            }
        }
        // Only continue directly from live GPU state when MTP/DFlash2 are inactive (blk.40 state is not
        // refreshed after the final decode bonus token).
        const bool liveIsStrictPrefix = !m_dflash && !m_mtpActive
            && !m_liveTokens.empty()
            && m_liveTokens.size() < promptIds.size()
            && std::equal(m_liveTokens.begin(), m_liveTokens.end(), promptIds.begin());
        if (liveIsStrictPrefix && m_liveTokens.size() >= startPos) {
            startPos = m_liveTokens.size();
            m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
            m_prefixCacheTokensReusedAtomic.fetch_add(startPos, std::memory_order_relaxed);
        } else if (best) {
            const_cast<PrefixSnapshot*>(best)->lastUsedTick = ++m_prefixCacheTick;
            if (m_liveTokens != best->tokens) {
                const bool skipAppendOnly = !m_liveTokens.empty()
                    && best->tokens.size() <= m_liveTokens.size()
                    && std::equal(best->tokens.begin(), best->tokens.end(), m_liveTokens.begin());
                if (auto ok = restorePrefixSnapshot(*best, skipAppendOnly); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
            }
            m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
            m_prefixCacheTokensReusedAtomic.fetch_add(startPos, std::memory_order_relaxed);
        } else {
            resetState();
            m_prefixCacheMissesAtomic.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        resetState();
    }

    const std::size_t sysEnd = formatted.systemPrefixChars > 0
        ? m_tokenizer.encode(std::string_view(formatted.fullPrompt).substr(0, formatted.systemPrefixChars)).size()
        : 0;
    const std::size_t histEnd = formatted.historyPrefixChars > 0
        ? m_tokenizer.encode(std::string_view(formatted.fullPrompt).substr(0, formatted.historyPrefixChars)).size()
        : 0;

    // Process prompt in chunks up to maxPrefillBatch, stopping cleanly at prefix-cache checkpoints (REQ-008, REQ-019-01).
    const std::size_t maxChunk = std::clamp<std::size_t>(m_options.maxPrefillBatch, 1, kMaxPrefillBatch);
    // Check eligibility for dual-GPU chunk-pipelined prefill overlap (disjoint devices, layers, and on-device PLE/MoE).
    std::size_t ppSplit = 0;
    bool canPipeline2Gpu = (!m_tensorParallel && m_devices.size() == 2 && m_outputDeviceIdx == 1
        && m_perDeviceLayerCounts[0] > 0 && m_perDeviceLayerCounts[1] > 0);
    if (canPipeline2Gpu) {
        for (std::size_t il = 0; il < m_layers.size(); ++il) {
            if (m_layers[il].deviceIdx == 0) {
                if (ppSplit != il) {
                    canPipeline2Gpu = false;
                    break;
                }
                ++ppSplit;
            } else if (m_layers[il].deviceIdx != 1) {
                canPipeline2Gpu = false;
                break;
            }
            if (!m_layers[il].moeOnDevice || (m_layers[il].hasPle && m_layers[il].pleConvRingDev == Compute::invalidBufferId)) {
                canPipeline2Gpu = false;
                break;
            }
        }
    }
    if (canPipeline2Gpu && m_dflash) {
        // Keep 2-GPU chunk-pipelined prefill enabled only when every DFlash2 tapped layer lives on device 1.
        for (const std::uint32_t tl : m_dflash->config().targetLayers) {
            if (tl >= m_layers.size() || m_layers[tl].deviceIdx != 1) {
                canPipeline2Gpu = false;
                break;
            }
        }
    }

    std::size_t cur = startPos;
    while (cur < promptIds.size()) {
        // Compute contiguous span up to the next mid-prompt prefix snapshot boundary.
        std::size_t spanEnd = promptIds.size();
        if (m_options.prefixCacheSlots > 0) {
            // Avoid splitting tiny prefill chunks below WMMA-efficient sizes for mid-prompt snapshots.
            if (sysEnd >= 256 && sysEnd > cur && sysEnd < spanEnd)
                spanEnd = sysEnd;
            if (histEnd >= 512 && histEnd > sysEnd && histEnd > cur && histEnd < spanEnd)
                spanEnd = histEnd;
        }
        const std::size_t spanLen = spanEnd - cur;
        if (canPipeline2Gpu && spanLen >= 256) {
            // Adaptive 2-GPU PP micro-chunking: subdivide 256..1024-token incremental spans into
            // 64-aligned WMMA-efficient chunks (>=128) so both GPUs overlap instead of alternating (REQ-008, REQ-019-01).
            std::size_t pipeChunk = maxChunk;
            if (spanLen <= maxChunk * 2) {
                const std::size_t alignedQuarter = (((spanLen + 3) / 4) + 63) & ~std::size_t { 63 };
                pipeChunk = std::min(maxChunk, std::max<std::size_t>(128, alignedQuarter));
            }
            struct PipeChunk {
                std::size_t pos { 0 };
                std::size_t len { 0 };
                bool isLast { false };
            };
            std::vector<PipeChunk> chunks;
            for (std::size_t p = cur; p < spanEnd; p += pipeChunk) {
                const std::size_t n = std::min(pipeChunk, spanEnd - p);
                chunks.push_back(PipeChunk { .pos = p, .len = n, .isLast = (p + n == promptIds.size()) });
            }
            if (chunks.size() >= 2) {
                if (auto ok = ensureKvCapacity(spanEnd); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                for (std::size_t d = 0; d < 2; ++d) {
                    const bool needsPle = std::any_of(m_layers.begin(), m_layers.end(), [&](const LayerWeights& l) {
                        return l.deviceIdx == d && l.hasPle;
                    });
                    if (auto ok = ensureBatchBuffers(m_devices[d], needsPle); !ok) {
                        m_liveTokens.clear();
                        return std::unexpected(ok.error());
                    }
                }
                const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
                std::array<std::vector<float>, 2> handoff;
                handoff[0].resize(pipeChunk * hcDim);
                handoff[1].resize(pipeChunk * hcDim);
                std::expected<void, APIError> stage1Res { };
                std::thread stage1Thread;
                PipeChunk prevStage1 { };
                bool hasPrevStage1 = false;
                auto joinStage1 = [&]() {
                    if (stage1Thread.joinable())
                        stage1Thread.join();
                };
                for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
                    const PipeChunk ch = chunks[ci];
                    const auto chTokens = std::span<const std::uint32_t>(promptIds.data() + ch.pos, ch.len);
                    const auto priorView = std::span<const std::uint32_t>(promptIds.data(), ch.pos);
                    auto s0Res = runPrefillLayerRange(0, 0, ppSplit, chTokens, ch.pos, true, false, false, handoff[ci & 1], priorView);
                    joinStage1();
                    if (!stage1Res) {
                        m_liveTokens.clear();
                        return std::unexpected(stage1Res.error());
                    }
                    if (!s0Res) {
                        m_liveTokens.clear();
                        return std::unexpected(s0Res.error());
                    }
                    if (m_dflash && hasPrevStage1) {
                        // Stage 1 for prevStage1 finished and dev 1 is idle; flush its tapped features before launching chunk ci.
                        if (auto ok = flushDflashTap(prevStage1.len, prevStage1.pos); !ok) {
                            m_liveTokens.clear();
                            return std::unexpected(ok.error());
                        }
                    }
                    prevStage1 = ch;
                    hasPrevStage1 = true;
                    stage1Thread = std::thread([this, ci, ch, chTokens, priorView, &handoff, &stage1Res]() {
                        stage1Res = runPrefillLayerRange(
                            1, m_layers.size() - m_perDeviceLayerCounts[1], m_layers.size(),
                            chTokens, ch.pos, false, true, ch.isLast, handoff[ci & 1], priorView);
                    });
                }
                joinStage1();
                if (!stage1Res) {
                    m_liveTokens.clear();
                    return std::unexpected(stage1Res.error());
                }
                if (m_dflash && hasPrevStage1) {
                    if (auto ok = flushDflashTap(prevStage1.len, prevStage1.pos); !ok) {
                        m_liveTokens.clear();
                        return std::unexpected(ok.error());
                    }
                }
                for (std::size_t p = cur; p < spanEnd; ++p) {
                    m_tokHistory.push_back(promptIds[p]);
                    m_liveTokens.push_back(promptIds[p]);
                }
                cur = spanEnd;
                if (m_options.prefixCacheSlots > 0 && cur < promptIds.size()) {
                    if ((sysEnd >= 256 && cur == sysEnd) || (histEnd >= 512 && histEnd > sysEnd && cur == histEnd)) {
                        if (auto ok = capturePrefixSnapshot(std::span<const std::uint32_t>(promptIds.data(), cur)); !ok)
                            return std::unexpected(ok.error());
                    }
                }
                continue;
            }
        }

        std::size_t end = std::min(cur + maxChunk, spanEnd);
        const bool isLast = (end == promptIds.size());
        const auto chunk = std::span<const std::uint32_t>(promptIds.data() + cur, end - cur);
        if (chunk.size() > 1) {
            if (auto ok = forwardPrefillBatch(chunk, cur, isLast); !ok) {
                m_liveTokens.clear();
                return std::unexpected(ok.error());
            }
        } else {
            if (auto ok = forwardToken(chunk[0], cur, isLast); !ok) {
                m_liveTokens.clear();
                return std::unexpected(ok.error());
            }
        }
        if (m_dflash) {
            if (auto ok = flushDflashTap(chunk.size(), cur); !ok) {
                m_liveTokens.clear();
                return std::unexpected(ok.error());
            }
        }
        for (const std::uint32_t tok : chunk)
            m_liveTokens.push_back(tok);
        cur = end;
        if (!m_dflash && m_options.prefixCacheSlots > 0 && !isLast) {
            if ((sysEnd >= 256 && cur == sysEnd) || (histEnd >= 512 && histEnd > sysEnd && cur == histEnd)) {
                if (auto ok = capturePrefixSnapshot(std::span<const std::uint32_t>(promptIds.data(), cur)); !ok)
                    return std::unexpected(ok.error());
            }
        }
    }
    if (!m_dflash && m_options.prefixCacheSlots > 0) {
        // Cache the full prompt state so follow-up turns sharing this prefix skip re-prefill.
        if (auto ok = capturePrefixSnapshot(promptIds); !ok)
            return std::unexpected(ok.error());
    }
    const auto prefillEnd = std::chrono::steady_clock::now();
    const auto rawPrefillUs = std::chrono::duration_cast<std::chrono::microseconds>(prefillEnd - prefillStart).count();
    const std::uint64_t prefillUs = rawPrefillUs > 0 ? static_cast<std::uint64_t>(rawPrefillUs) : 0ULL;

    std::vector<std::uint32_t> generated;
    generated.reserve(static_cast<std::size_t>(maxNew));
    std::unordered_set<std::uint32_t> uniqueSeenSet;
    std::vector<std::uint32_t> uniqueSeenIds;
    for (auto& dev : m_devices)
        dev.uploadedSeenCount = 0;
    FinishReason reason = FinishReason::Length;
    std::size_t pos = promptIds.size();
    const bool toolsActive = !request.tools.empty() && request.toolChoiceMode != ToolChoiceMode::None;
    std::optional<StreamingToolCallParser> toolParser;
    if (toolsActive) {
        const std::uint64_t tcBatchId = request.seed
            ? static_cast<std::uint64_t>(*request.seed)
            : (m_nextToolCallBatchId.fetch_add(1, std::memory_order_relaxed) + 1);
        toolParser.emplace(request.tools, "q4_" + std::to_string(tcBatchId));
    }
    StreamingThinkingParser thinkParser(formatted.startsInThinking);
    std::string fullText;
    bool cancelled = false;
    bool hitStop = false;
    m_lastSpecStats = { };
    m_lastMtpStats = { };

    auto emitDecodedToken = [&](std::uint32_t tokId) -> std::expected<void, APIError> {
        if (m_tokenizer.isStopToken(tokId)) {
            hitStop = true;
            reason = FinishReason::Stop;
            return { };
        }
        auto piece = m_tokenizer.decodeToken(tokId, true);
        if (!piece)
            return std::unexpected(runnerError("Failed to decode token", "decode_error"));
        if (piece->empty()) {
            // Qwen4 marks <think>, </think>, <tool_call>, and </tool_call> as token_type=3 (CONTROL).
            // Preserve those structural delimiters so parsers separate reasoning and tool calls cleanly (REQ-013-05, REQ-016-05, REQ-019-01).
            if (const auto raw = m_tokenizer.decodeToken(tokId, false); raw
                && (*raw == "<think>" || *raw == "</think>" || *raw == "<tool_call>" || *raw == "</tool_call>")) {
                piece = *raw;
            }
        }
        generated.push_back(tokId);
        if (uniqueSeenSet.insert(tokId).second)
            uniqueSeenIds.push_back(tokId);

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
        return { };
    };

    const float reqTemp = static_cast<float>(request.temperature.value_or(0.7));
    const float reqPresence = static_cast<float>(request.presencePenalty.value_or(0.0));
    const float reqRep = static_cast<float>(request.repetitionPenalty.value_or(1.0));
    const bool hasPenaltiesReq = (reqPresence != 0.0F || std::abs(reqRep - 1.0F) > 1e-6F);
    const bool useDraftless = m_options.specConfig.enabled()
        && Speculative::supportsDraftless(reqTemp, false)
        && maxNew > 1;
    const bool useDflash = dflashActive() && (reqTemp <= 0.0F) && !useDraftless && maxNew > 1;
    const bool useMtp = m_mtpActive && m_mtp && !useDraftless && !useDflash && maxNew > 1;
    std::optional<std::chrono::steady_clock::time_point> decodeStart { };

    if (useDflash) {
        // RadixArk DFlash2 parallel block-diffusion greedy speculative decoding (REQ-021-02).
        const DFlash2TokEmbdView tokView {
            .data = m_tokEmbd.data,
            .type = m_tokEmbd.type,
            .rowBytes = m_tokEmbd.rowBytes,
            .cols = m_tokEmbd.ne0,
            .vocabSize = m_config.vocabSize
        };
        auto t0Id = sampleNextToken(request, uniqueSeenIds, 0);
        if (!t0Id)
            return std::unexpected(t0Id.error());
        std::uint32_t anchor = *t0Id;
        if (auto ok = emitDecodedToken(anchor); !ok)
            return std::unexpected(ok.error());

        std::array<std::uint32_t, kMaxSpecBatch> verifyIds { };
        std::vector<std::uint32_t> evalSeen;

        while (!cancelled && !hitStop && generated.size() < maxNew && pos < m_options.maxContextTokens) {
            if (!decodeStart)
                decodeStart = std::chrono::steady_clock::now();
            const std::uint64_t remainingGen = maxNew - generated.size();
            const std::size_t remainingCtx = m_options.maxContextTokens - pos;
            if (remainingGen <= 1 || remainingCtx <= 1) {
                if (auto ok = forwardToken(anchor, pos, true); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                if (auto ok = flushDflashTap(1, pos); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                m_liveTokens.push_back(anchor);
                ++pos;
                auto nextId = sampleNextToken(request, uniqueSeenIds, generated.size());
                if (!nextId)
                    return std::unexpected(nextId.error());
                if (auto ok = emitDecodedToken(*nextId); !ok)
                    return std::unexpected(ok.error());
                break;
            }

            const std::size_t maxDrafts = std::min<std::size_t>({ m_dflash->config().blockSize > 1 ? static_cast<std::size_t>(m_dflash->config().blockSize - 1) : 0ULL,
                static_cast<std::size_t>(remainingGen - 1),
                remainingCtx - 1 });
            auto drafts = (maxDrafts > 0)
                ? m_dflash->draftBlock(anchor, pos, tokView, m_lmHead.id, m_lmHead.type, m_config.vocabSize, m_options.mtpPMin, maxDrafts)
                : std::expected<std::vector<std::uint32_t>, APIError>(std::vector<std::uint32_t> { });
            if (!drafts) {
                m_liveTokens.clear();
                return std::unexpected(drafts.error());
            }

            if (drafts->empty()) {
                if (auto ok = forwardToken(anchor, pos, true); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                if (auto ok = flushDflashTap(1, pos); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                m_liveTokens.push_back(anchor);
                ++pos;
                auto nextId = sampleNextToken(request, uniqueSeenIds, generated.size());
                if (!nextId)
                    return std::unexpected(nextId.error());
                anchor = *nextId;
                if (auto ok = emitDecodedToken(anchor); !ok)
                    return std::unexpected(ok.error());
                continue;
            }

            // Verify drafted block in sub-batches of up to kMaxSpecBatch tokens (REQ-020-02, REQ-021-02).
            std::size_t offset = 0;
            std::uint32_t curAnchor = anchor;
            std::uint32_t nextAnchor = anchor;
            while (offset < drafts->size() && !cancelled && !hitStop && generated.size() < maxNew && pos < m_options.maxContextTokens) {
                const std::uint64_t remGenSub = maxNew - generated.size();
                const std::size_t remCtxSub = m_options.maxContextTokens - pos;
                if (remGenSub <= 1 || remCtxSub <= 1)
                    break;
                const std::size_t subDrafts = std::min<std::size_t>({ drafts->size() - offset,
                    kMaxSpecBatch - 1,
                    static_cast<std::size_t>(remGenSub - 1),
                    remCtxSub - 1 });
                verifyIds[0] = curAnchor;
                for (std::size_t k = 0; k < subDrafts; ++k)
                    verifyIds[k + 1] = (*drafts)[offset + k];

                m_lastMtpStats.draftsProposed += subDrafts;
                m_mtpDraftsProposedTotal.fetch_add(subDrafts, std::memory_order_relaxed);

                if (auto ok = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), subDrafts + 1), pos); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }

                const std::size_t baseCommittedSeen = uniqueSeenIds.size();
                evalSeen.assign(uniqueSeenIds.begin(), uniqueSeenIds.end());
                auto appendEvalUnique = [&](std::uint32_t tok) {
                    if (uniqueSeenSet.find(tok) != uniqueSeenSet.end())
                        return;
                    for (std::size_t i = baseCommittedSeen; i < evalSeen.size(); ++i) {
                        if (evalSeen[i] == tok)
                            return;
                    }
                    evalSeen.push_back(tok);
                };
                DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
                std::size_t accepted = 0;
                std::uint32_t bonusToken = 0;
                for (std::size_t s = 0; s <= subDrafts; ++s) {
                    if (s > 0)
                        appendEvalUnique((*drafts)[offset + s - 1]);
                    if (auto e = outDev.backend->copyFloatSlice(outDev.bufLogits, outDev.bufVerifyLogits, s * m_config.vocabSize, m_config.vocabSize); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (hasPenaltiesReq)
                        outDev.uploadedSeenCount = std::min(outDev.uploadedSeenCount, baseCommittedSeen);
                    auto tId = sampleNextToken(request, evalSeen, generated.size() + s);
                    if (!tId)
                        return std::unexpected(tId.error());
                    if (s < subDrafts && *tId == (*drafts)[offset + s]) {
                        ++accepted;
                        continue;
                    }
                    bonusToken = *tId;
                    break;
                }
                if (hasPenaltiesReq)
                    outDev.uploadedSeenCount = std::min(outDev.uploadedSeenCount, baseCommittedSeen);

                m_lastMtpStats.draftsAccepted += accepted;
                m_mtpDraftsAcceptedTotal.fetch_add(accepted, std::memory_order_relaxed);

                for (std::size_t s = 0; s < accepted && !cancelled && !hitStop && generated.size() < maxNew; ++s) {
                    if (auto ok = emitDecodedToken((*drafts)[offset + s]); !ok)
                        return std::unexpected(ok.error());
                }
                if (!cancelled && !hitStop && generated.size() < maxNew) {
                    if (auto ok = emitDecodedToken(bonusToken); !ok)
                        return std::unexpected(ok.error());
                }
                if (accepted < subDrafts) {
                    if (auto ok = restoreSpecStep(accepted, subDrafts + 1); !ok) {
                        m_liveTokens.clear();
                        return std::unexpected(ok.error());
                    }
                }
                if (auto ok = flushDflashTap(accepted + 1, pos); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                pos += (accepted + 1);
                for (std::size_t s = 0; s <= accepted; ++s)
                    m_liveTokens.push_back(verifyIds[s]);
                nextAnchor = bonusToken;
                if (accepted == subDrafts && (offset + subDrafts) < drafts->size() && bonusToken == (*drafts)[offset + subDrafts]) {
                    curAnchor = bonusToken;
                    offset += subDrafts + 1;
                    continue;
                }
                break;
            }
            anchor = nextAnchor;
        }
    } else if (useMtp) {
        // Native Qwen4 blk.40 MTP speculative decoding (greedy + Leviathan stochastic resampling, REQ-019-01).
        const bool isGreedy = (reqTemp <= 0.0F);
        const std::size_t hcDim = static_cast<std::size_t>(m_config.hcCount) * m_config.hiddenDim;
        const std::size_t cfgDrafts = std::clamp<std::size_t>(m_options.mtpDraftTokens, 1, kMaxSpecBatch - 1);
        std::mt19937_64 specRng(request.seed ? static_cast<std::uint64_t>(*request.seed) : m_rng());

        auto sampleFromDist = [&](const std::vector<std::pair<std::uint32_t, double>>& dist) -> std::uint32_t {
            std::uniform_real_distribution<double> u(0.0, 1.0);
            double r = u(specRng);
            for (const auto& [tid, p] : dist) {
                r -= p;
                if (r <= 0.0)
                    return tid;
            }
            return dist.back().first;
        };
        auto lookupProb = [](const std::vector<std::pair<std::uint32_t, double>>& dist, std::uint32_t id) -> double {
            for (const auto& [tid, p] : dist) {
                if (tid == id)
                    return p;
            }
            return 0.0;
        };

        auto copyHiddenToBatchH = [&](bool fromLast, std::size_t count) -> std::expected<void, APIError> {
            const std::size_t bytes = count * hcDim * sizeof(float);
            if (m_tensorParallel) {
                return parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                    DeviceSlot& dev = m_devices[r];
                    const Compute::BufferId src = fromLast ? dev.bufMtpLastHidden : dev.bufBatchResHc;
                    if (auto e = dev.backend->copyBuffer(dev.bufMtpBatchH, src, bytes); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    return { };
                });
            }
            DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
            const Compute::BufferId src = fromLast ? outDev.bufMtpLastHidden : outDev.bufBatchResHc;
            if (auto e = outDev.backend->copyBuffer(outDev.bufMtpBatchH, src, bytes); !e)
                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
            return { };
        };

        // 0. Sample and emit t0 from the trunk logits produced by prompt prefill.
        std::uint32_t t0 = 0;
        if (isGreedy) {
            auto nextId = sampleNextToken(request, uniqueSeenIds, 0);
            if (!nextId)
                return std::unexpected(nextId.error());
            t0 = *nextId;
        } else {
            std::vector<std::pair<std::uint32_t, double>> dist0;
            if (auto ok = buildSamplingDistribution(request, uniqueSeenIds, dist0); !ok)
                return std::unexpected(ok.error());
            t0 = sampleFromDist(dist0);
        }
        if (auto ok = emitDecodedToken(t0); !ok)
            return std::unexpected(ok.error());

        std::size_t mtpPos = promptIds.size() - 1;
        std::vector<std::uint32_t> pendingTokens { t0 };
        if (auto ok = copyHiddenToBatchH(true, 1); !ok)
            return std::unexpected(ok.error());

        std::array<std::uint32_t, kMaxSpecBatch> drafts { };
        std::array<std::uint32_t, kMaxSpecBatch> verifyIds { };
        std::array<std::vector<std::pair<std::uint32_t, double>>, kMaxSpecBatch> draftDists;
        std::vector<std::pair<std::uint32_t, double>> targetDist;
        std::vector<std::uint32_t> evalSeen;

        while (!cancelled && !hitStop && generated.size() < maxNew && pos < m_options.maxContextTokens) {
            // REQ-018-05: start decode clock immediately before the first decode step after t0 from prefill.
            if (!decodeStart)
                decodeStart = std::chrono::steady_clock::now();
            const std::uint64_t remainingGen = maxNew - generated.size();
            const std::size_t remainingCtx = m_options.maxContextTokens - pos;
            if (remainingGen <= 1 || remainingCtx <= 1) {
                if (auto ok = forwardToken(pendingTokens.back(), pos++, true); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                m_liveTokens.push_back(pendingTokens.back());
                auto nextId = sampleNextToken(request, uniqueSeenIds, generated.size());
                if (!nextId)
                    return std::unexpected(nextId.error());
                if (auto ok = emitDecodedToken(*nextId); !ok)
                    return std::unexpected(ok.error());
                break;
            }

            const std::size_t draftCount = std::min<std::size_t>({ cfgDrafts,
                static_cast<std::size_t>(remainingGen - 1),
                remainingCtx - 1,
                kMaxSpecBatch - 1 });
            const std::size_t baseCommittedSeen = uniqueSeenIds.size();
            evalSeen.assign(uniqueSeenIds.begin(), uniqueSeenIds.end());
            auto appendEvalUnique = [&](std::uint32_t tok) {
                if (uniqueSeenSet.find(tok) != uniqueSeenSet.end())
                    return;
                for (std::size_t i = baseCommittedSeen; i < evalSeen.size(); ++i) {
                    if (evalSeen[i] == tok)
                        return;
                }
                evalSeen.push_back(tok);
            };
            auto resetSeenUpload = [&]() {
                if (hasPenaltiesReq) {
                    for (auto& dev : m_devices)
                        dev.uploadedSeenCount = std::min(dev.uploadedSeenCount, baseCommittedSeen);
                }
            };

            // 1. Sync pending (token, trunkHidden) pairs into blk.40 and predict first draft.
            if (auto ok = runMtpForward(pendingTokens, true, false, mtpPos, mtpPos + 1, true); !ok) {
                m_liveTokens.clear();
                return std::unexpected(ok.error());
            }
            mtpPos += pendingTokens.size();

            if (isGreedy) {
                auto d0 = sampleNextToken(request, evalSeen, generated.size());
                if (!d0)
                    return std::unexpected(d0.error());
                drafts[0] = *d0;
            } else {
                if (auto ok = buildSamplingDistribution(request, evalSeen, draftDists[0]); !ok)
                    return std::unexpected(ok.error());
                drafts[0] = sampleFromDist(draftDists[0]);
            }

            // 2. Chain additional MTP drafts using blk.40's own output residual.
            for (std::size_t k = 1; k < draftCount; ++k) {
                if (auto ok = runMtpForward(std::span(&drafts[k - 1], 1), false, true, mtpPos + k - 1, mtpPos + k, true); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                appendEvalUnique(drafts[k - 1]);
                resetSeenUpload();
                if (isGreedy) {
                    auto dk = sampleNextToken(request, evalSeen, generated.size() + k);
                    if (!dk)
                        return std::unexpected(dk.error());
                    drafts[k] = *dk;
                } else {
                    if (auto ok = buildSamplingDistribution(request, evalSeen, draftDists[k]); !ok)
                        return std::unexpected(ok.error());
                    drafts[k] = sampleFromDist(draftDists[k]);
                }
            }
            resetSeenUpload();

            m_lastMtpStats.draftsProposed += draftCount;
            m_mtpDraftsProposedTotal.fetch_add(draftCount, std::memory_order_relaxed);

            // 3. Verify [lastAccepted, draft_0, ..., draft_{draftCount-1}] in one trunk batch.
            verifyIds[0] = pendingTokens.back();
            for (std::size_t k = 0; k < draftCount; ++k)
                verifyIds[k + 1] = drafts[k];
            if (auto ok = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), draftCount + 1), pos); !ok) {
                m_liveTokens.clear();
                return std::unexpected(ok.error());
            }

            evalSeen.assign(uniqueSeenIds.begin(), uniqueSeenIds.end());
            std::size_t accepted = 0;
            std::uint32_t nextBonusToken = 0;
            for (std::size_t s = 0; s <= draftCount; ++s) {
                if (s > 0)
                    appendEvalUnique(drafts[s - 1]);
                if (m_tensorParallel) {
                    if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                            DeviceSlot& dev = m_devices[r];
                            const std::size_t rows = m_lmHeadShards[r].rows;
                            if (auto e = dev.backend->copyFloatSlice(dev.bufLogits, dev.bufVerifyLogits, s * rows, rows); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (hasPenaltiesReq)
                                dev.uploadedSeenCount = std::min(dev.uploadedSeenCount, baseCommittedSeen);
                            return { };
                        });
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                } else {
                    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
                    if (auto e = outDev.backend->copyFloatSlice(outDev.bufLogits, outDev.bufVerifyLogits, s * m_config.vocabSize, m_config.vocabSize); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (hasPenaltiesReq)
                        outDev.uploadedSeenCount = std::min(outDev.uploadedSeenCount, baseCommittedSeen);
                }

                if (isGreedy) {
                    auto tId = sampleNextToken(request, evalSeen, generated.size() + s);
                    if (!tId)
                        return std::unexpected(tId.error());
                    if (s < draftCount && *tId == drafts[s]) {
                        ++accepted;
                        continue;
                    }
                    nextBonusToken = *tId;
                    break;
                }

                if (auto ok = buildSamplingDistribution(request, evalSeen, targetDist); !ok)
                    return std::unexpected(ok.error());
                if (s == draftCount) {
                    nextBonusToken = sampleFromDist(targetDist);
                    break;
                }
                const std::uint32_t d = drafts[s];
                const double pD = lookupProb(targetDist, d);
                const double qD = lookupProb(draftDists[s], d);
                std::uniform_real_distribution<double> u(0.0, 1.0);
                if (qD > 0.0 && u(specRng) * qD < pD) {
                    ++accepted;
                    continue;
                }
                std::vector<std::pair<std::uint32_t, double>> residual;
                residual.reserve(targetDist.size());
                double sumRes = 0.0;
                for (const auto& [tid, p] : targetDist) {
                    const double diff = std::max(0.0, p - lookupProb(draftDists[s], tid));
                    if (diff > 0.0) {
                        residual.emplace_back(tid, diff);
                        sumRes += diff;
                    }
                }
                if (sumRes > 0.0) {
                    for (auto& [tid, rw] : residual)
                        rw /= sumRes;
                    nextBonusToken = sampleFromDist(residual);
                } else {
                    nextBonusToken = sampleFromDist(targetDist);
                }
                break;
            }
            resetSeenUpload();

            m_lastMtpStats.draftsAccepted += accepted;
            m_mtpDraftsAcceptedTotal.fetch_add(accepted, std::memory_order_relaxed);

            // 4. Emit accepted drafts + bonus token, and roll back trunk if any draft was rejected.
            pendingTokens.clear();
            for (std::size_t s = 0; s < accepted && !cancelled && !hitStop && generated.size() < maxNew; ++s) {
                pendingTokens.push_back(drafts[s]);
                if (auto ok = emitDecodedToken(drafts[s]); !ok)
                    return std::unexpected(ok.error());
            }
            if (!cancelled && !hitStop && generated.size() < maxNew) {
                pendingTokens.push_back(nextBonusToken);
                if (auto ok = emitDecodedToken(nextBonusToken); !ok)
                    return std::unexpected(ok.error());
            }
            if (accepted < draftCount) {
                if (auto ok = restoreSpecStep(accepted, draftCount + 1); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
            }
            pos += (accepted + 1);
            for (std::size_t s = 0; s <= accepted; ++s)
                m_liveTokens.push_back(verifyIds[s]);
            if (!pendingTokens.empty()) {
                if (auto ok = copyHiddenToBatchH(false, accepted + 1); !ok)
                    return std::unexpected(ok.error());
            }
        }
    } else if (useDraftless) {
        // Draftless SAM/PLD or n-gram greedy speculative decoding with zero-refeed rollback (REQ-020-02).
        const Speculative::NgramConfig specCfg = m_options.specConfig.validated();
        auto proposer = Speculative::NgramProposer::seeded(specCfg, promptIds);
        std::optional<std::uint32_t> pendingTok;
        std::array<std::uint32_t, kMaxSpecBatch> verifyIds { };
        std::vector<std::uint32_t> evalSeen;

        while (!cancelled && !hitStop && generated.size() < maxNew && pos < m_options.maxContextTokens) {
            std::uint32_t t0 = 0;
            if (pendingTok) {
                t0 = *pendingTok;
                pendingTok.reset();
            } else {
                auto nextId = sampleNextToken(request, uniqueSeenIds, generated.size());
                if (!nextId)
                    return std::unexpected(nextId.error());
                t0 = *nextId;
            }
            if (m_tokenizer.isStopToken(t0)) {
                reason = FinishReason::Stop;
                break;
            }

            // Observe t0 BEFORE proposing so the continuation predicts the token after t0 (REQ-020-02).
            proposer.observe(std::span(&t0, 1));
            const std::uint64_t remainingGen = maxNew - generated.size();
            const std::size_t remainingCtx = (m_options.maxContextTokens > pos + 1) ? (m_options.maxContextTokens - pos - 1) : 0;
            const std::size_t kReq = std::min<std::size_t>(
                specCfg.specK - 1,
                std::min<std::size_t>(static_cast<std::size_t>(remainingGen > 0 ? remainingGen - 1 : 0), remainingCtx));
            const std::vector<std::uint32_t> proposal = (kReq > 0) ? proposer.propose(kReq) : std::vector<std::uint32_t> { };

            if (proposal.empty()) {
                if (auto ok = emitDecodedToken(t0); !ok)
                    return std::unexpected(ok.error());
                if (!cancelled && !hitStop && generated.size() < maxNew && pos < m_options.maxContextTokens) {
                    if (!decodeStart)
                        decodeStart = std::chrono::steady_clock::now();
                    if (auto ok = forwardToken(t0, pos++, true); !ok) {
                        m_liveTokens.clear();
                        return std::unexpected(ok.error());
                    }
                    m_liveTokens.push_back(t0);
                }
                continue;
            }

            const std::size_t kVer = proposal.size();
            verifyIds[0] = t0;
            for (std::size_t i = 0; i < kVer; ++i)
                verifyIds[i + 1] = proposal[i];

            if (!decodeStart)
                decodeStart = std::chrono::steady_clock::now();
            if (auto ok = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), kVer + 1), pos); !ok) {
                m_liveTokens.clear();
                return std::unexpected(ok.error());
            }

            const std::size_t baseCommittedSeen = uniqueSeenIds.size();
            evalSeen.assign(uniqueSeenIds.begin(), uniqueSeenIds.end());
            auto appendEvalUnique = [&](std::uint32_t tok) {
                if (uniqueSeenSet.find(tok) != uniqueSeenSet.end())
                    return;
                for (std::size_t i = baseCommittedSeen; i < evalSeen.size(); ++i) {
                    if (evalSeen[i] == tok)
                        return;
                }
                evalSeen.push_back(tok);
            };

            std::size_t accepted = 0;
            std::uint32_t nextCorrection = 0;
            for (std::size_t s = 0; s <= kVer; ++s) {
                appendEvalUnique(verifyIds[s]);
                if (m_tensorParallel) {
                    if (auto ok = parallelDevices([&](std::size_t r) -> std::expected<void, APIError> {
                            DeviceSlot& dev = m_devices[r];
                            const std::size_t rows = m_lmHeadShards[r].rows;
                            if (auto e = dev.backend->copyFloatSlice(dev.bufLogits, dev.bufVerifyLogits, s * rows, rows); !e)
                                return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                            if (hasPenaltiesReq)
                                dev.uploadedSeenCount = std::min(dev.uploadedSeenCount, baseCommittedSeen);
                            return { };
                        });
                        !ok) {
                        return std::unexpected(ok.error());
                    }
                } else {
                    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
                    if (auto e = outDev.backend->copyFloatSlice(outDev.bufLogits, outDev.bufVerifyLogits, s * m_config.vocabSize, m_config.vocabSize); !e)
                        return std::unexpected(runnerError(std::string(Compute::describeError(e.error()))));
                    if (hasPenaltiesReq)
                        outDev.uploadedSeenCount = std::min(outDev.uploadedSeenCount, baseCommittedSeen);
                }

                auto targetTok = sampleNextToken(request, evalSeen, generated.size() + s + 1);
                if (!targetTok)
                    return std::unexpected(targetTok.error());
                if (s < kVer && *targetTok == verifyIds[s + 1]) {
                    accepted = s + 1;
                    continue;
                }
                nextCorrection = *targetTok;
                break;
            }
            if (hasPenaltiesReq) {
                for (auto& dev : m_devices)
                    dev.uploadedSeenCount = std::min(dev.uploadedSeenCount, baseCommittedSeen);
            }

            const std::size_t examined = std::min(accepted + 1, kVer);
            proposer.recordAccept(accepted, examined);
            m_lastSpecStats.proposed += kVer;
            m_lastSpecStats.accepted += accepted;
            m_lastSpecStats.examined += examined;
            m_specDraftsProposedTotal.fetch_add(kVer, std::memory_order_relaxed);
            m_specDraftsAcceptedTotal.fetch_add(accepted, std::memory_order_relaxed);
            m_specDraftsExaminedTotal.fetch_add(examined, std::memory_order_relaxed);

            if (accepted < kVer) {
                if (auto ok = restoreSpecStep(accepted, kVer + 1); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
            }
            pendingTok = nextCorrection;
            pos += (accepted + 1);
            for (std::size_t s = 0; s <= accepted; ++s)
                m_liveTokens.push_back(verifyIds[s]);
            if (accepted > 0)
                proposer.observe(std::span<const std::uint32_t>(verifyIds.data() + 1, accepted));

            for (std::size_t s = 0; s <= accepted && !cancelled && !hitStop && generated.size() < maxNew; ++s) {
                if (auto ok = emitDecodedToken(verifyIds[s]); !ok)
                    return std::unexpected(ok.error());
            }
        }
    } else {
        for (std::uint64_t step = 0; step < maxNew && !cancelled && !hitStop; ++step) {
            auto nextId = sampleNextToken(request, uniqueSeenIds, generated.size());
            if (!nextId)
                return std::unexpected(nextId.error());
            if (auto ok = emitDecodedToken(*nextId); !ok)
                return std::unexpected(ok.error());
            if (hitStop || cancelled)
                break;

            if (step + 1 < maxNew && pos < m_options.maxContextTokens) {
                if (!decodeStart)
                    decodeStart = std::chrono::steady_clock::now();
                if (auto ok = forwardToken(*nextId, pos++, true); !ok) {
                    m_liveTokens.clear();
                    return std::unexpected(ok.error());
                }
                // Keep m_liveTokens synchronized with live KV/DeltaNet/conv1d/PLE state across decode steps (REQ-019-01).
                m_liveTokens.push_back(*nextId);
            }
        }
    }

    std::uint64_t decodeUs = 0ULL;
    if (decodeStart) {
        const auto rawDecodeUs = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - *decodeStart)
                                     .count();
        decodeUs = rawDecodeUs > 0 ? static_cast<std::uint64_t>(rawDecodeUs) : 0ULL;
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

    const auto usage = makeTokenUsage(
        promptIds.size(),
        generated.size(),
        static_cast<std::uint64_t>(startPos),
        prefillUs,
        decodeUs);
    if (!usage)
        return std::unexpected(runnerError("Token usage overflow", "usage_overflow"));
    return *usage;
}

} // namespace Herald
