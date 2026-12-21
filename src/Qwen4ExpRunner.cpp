// REQ-005, REQ-006, REQ-007, REQ-008, REQ-009, REQ-014, REQ-016, REQ-018, REQ-019.
#include "herald/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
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
    for (auto& b : backends)
        m_devices.push_back(DeviceSlot { .backend = std::move(b) });
    m_perDeviceLayerCounts.assign(m_devices.size(), 0);
}

Qwen4ExpModelRunner::~Qwen4ExpModelRunner() noexcept
{
    m_admission.shutdown();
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
    if (m_outputDeviceIdx < m_devices.size() && m_devices[m_outputDeviceIdx].backend) {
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
        freeBuf(b, l.attnQkvGate.id);
        freeBuf(b, l.ssmBetaAlpha.id);
        freeBuf(b, l.ssmConv1d.id);
        freeBuf(b, l.ssmDtBias.id);
        freeBuf(b, l.ssmA.id);
        freeBuf(b, l.ssmNorm.id);
        freeBuf(b, l.ssmOut.id);
        freeBuf(b, l.convState);
        freeBuf(b, l.ssmState);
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
        freeBuf(b, d.bufLogits);
        freeBuf(b, d.bufArgmaxVal);
        freeBuf(b, d.bufArgmaxIdx);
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
        // Convert BF16 / F16 (or forced F32 vectors) once at load time to device F32.
        const std::size_t elems = static_cast<std::size_t>(ref->info->elementCount());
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

    // Measure exact per-layer dense and MoE VRAM footprint before placing layers across devices (REQ-008, REQ-019).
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

    const std::size_t numDevices = runner->m_devices.size();
    std::vector<std::size_t> budget(numDevices, 0);
    std::size_t totalBudget = 0;
    for (std::size_t d = 0; d < numDevices; ++d) {
        const auto& b = *runner->m_devices[d].backend;
        const std::size_t totalGlobalMem = b.deviceGlobalMemBytes();
        const bool isGpu = (b.info().kind != Compute::BackendKind::CpuReference);
        if (isGpu && totalGlobalMem > 0) {
            const std::size_t headroom = (numDevices == 1)
                ? (2250ULL * 1024ULL * 1024ULL)
                : (d == 0 ? (1800ULL * 1024ULL * 1024ULL) : (3600ULL * 1024ULL * 1024ULL));
            budget[d] = totalGlobalMem > headroom ? (totalGlobalMem - headroom) : 0;
            totalBudget += budget[d];
        }
    }

    std::size_t targetGpuMoeLayers = 0;
    if (options.gpuMoeLayers.has_value())
        targetGpuMoeLayers = std::min<std::size_t>(*options.gpuMoeLayers, c.numLayers);
    else if (totalBudget > 0)
        targetGpuMoeLayers = c.numLayers;

    std::vector<std::size_t> layerDevice(c.numLayers, 0);
    std::vector<bool> wantMoeOnDevice(c.numLayers, false);
    const bool explicitMoeCount = options.gpuMoeLayers.has_value();

    if (numDevices == 1) {
        runner->m_outputDeviceIdx = 0;
        std::size_t used = outputBytes;
        for (std::uint32_t i = 0; i < c.numLayers; ++i)
            used += denseBytes[i];
        std::size_t moeCount = 0;
        for (std::uint32_t i = 0; i < c.numLayers && moeCount < targetGpuMoeLayers; ++i) {
            if (!moeSupported[i])
                continue;
            if (!explicitMoeCount && budget[0] > 0 && used + moeBytes[i] > budget[0])
                break;
            wantMoeOnDevice[i] = true;
            used += moeBytes[i];
            ++moeCount;
        }
    } else if (totalBudget == 0) {
        // Multi-device CPU/synthetic backends: balanced contiguous split.
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            layerDevice[i] = (static_cast<std::size_t>(i) * numDevices) / std::max<std::uint32_t>(c.numLayers, 1);
            if (i < targetGpuMoeLayers && moeSupported[i])
                wantMoeOnDevice[i] = true;
        }
        runner->m_outputDeviceIdx = c.numLayers > 0 ? layerDevice.back() : 0;
    } else {
        std::size_t totalDense = outputBytes;
        std::size_t totalTargetMoe = 0;
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            totalDense += denseBytes[i];
            if (i < targetGpuMoeLayers && moeSupported[i])
                totalTargetMoe += moeBytes[i];
        }

        if (totalDense + totalTargetMoe <= totalBudget) {
            // Full model + target MoE layers fit across combined GPU VRAM: pack contiguously.
            std::vector<std::size_t> used(numDevices, 0);
            std::size_t curDev = 0;
            for (std::uint32_t i = 0; i < c.numLayers; ++i) {
                const bool loadMoe = (i < targetGpuMoeLayers && moeSupported[i]);
                const std::size_t need = denseBytes[i] + (loadMoe ? moeBytes[i] : 0);
                while (curDev + 1 < numDevices && used[curDev] > 0 && used[curDev] + need > budget[curDev])
                    ++curDev;
                layerDevice[i] = curDev;
                used[curDev] += need;
                wantMoeOnDevice[i] = loadMoe;
            }
            if (used[curDev] + outputBytes > budget[curDev] && curDev + 1 < numDevices)
                ++curDev;
            runner->m_outputDeviceIdx = c.numLayers > 0 ? layerDevice.back() : 0;
        } else {
            // Exceeds combined VRAM: partition dense layers proportionally, then fill MoE per device.
            std::vector<std::size_t> used(numDevices, 0);
            std::size_t curDev = 0;
            for (std::uint32_t i = 0; i < c.numLayers; ++i) {
                const std::size_t shareBudget = (budget[curDev] * totalDense) / totalBudget;
                while (curDev + 1 < numDevices && used[curDev] > 0 && used[curDev] + denseBytes[i] > shareBudget)
                    ++curDev;
                layerDevice[i] = curDev;
                used[curDev] += denseBytes[i];
            }
            runner->m_outputDeviceIdx = c.numLayers > 0 ? layerDevice.back() : 0;
            used[runner->m_outputDeviceIdx] += outputBytes;
            std::size_t moeCount = 0;
            for (std::uint32_t i = 0; i < c.numLayers && moeCount < targetGpuMoeLayers; ++i) {
                if (!moeSupported[i])
                    continue;
                const std::size_t d = layerDevice[i];
                if (used[d] + moeBytes[i] <= budget[d]) {
                    wantMoeOnDevice[i] = true;
                    used[d] += moeBytes[i];
                    ++moeCount;
                }
            }
        }
    }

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
            l.pleConvHistory.assign(histLen * hcDim, 0.0F);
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
            auto kc = devB.allocate(options.maxContextTokens * kvRowBytes);
            auto vc = devB.allocate(options.maxContextTokens * kvRowBytes);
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
            l.moeOnDevice = true;
            ++runner->m_gpuMoeLayerCount;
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
                    || !allocF32On(devB, c.hiddenDim, slot.bufPleVal)) {
                    return std::unexpected(runnerError("Failed to allocate PLE scratch buffers", "alloc_failed"));
                }
            }
        }
        if (isOut) {
            if (!allocF32On(devB, c.vocabSize, slot.bufLogits)
                || !allocF32On(devB, 1, slot.bufArgmaxVal)) {
                return std::unexpected(runnerError("Failed to allocate output logit buffers", "alloc_failed"));
            }
            auto idxBuf = devB.allocate(sizeof(std::uint32_t));
            if (!idxBuf)
                return std::unexpected(runnerError("Failed to allocate argmax index buffer", "alloc_failed"));
            slot.bufArgmaxIdx = *idxBuf;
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
        .prefixCacheBytes = m_prefixCacheBytesAtomic.load(std::memory_order_relaxed)
    };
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
        auto& b = *m_devices[l.deviceIdx].backend;
        if (l.isRecurrent) {
            (void)b.upload(l.convState, std::span<const std::byte>(zeros.data(), convBytes));
            (void)b.upload(l.ssmState, std::span<const std::byte>(zeros.data(), ssmBytes));
        }
        if (l.hasPle)
            std::fill(l.pleConvHistory.begin(), l.pleConvHistory.end(), 0.0F);
    }
    m_tokHistory.clear();
    m_liveTokens.clear();
}

std::expected<void, APIError> Qwen4ExpModelRunner::capturePrefixSnapshot(std::span<const std::uint32_t> prefixTokens)
{
    if (m_options.prefixCacheSlots == 0 || prefixTokens.empty())
        return { };

    const std::size_t seqLen = prefixTokens.size();
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t convBytes = convDim * (m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t ssmElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t kvBytes = seqLen * Compute::kvCacheRowBytes(m_options.kvCacheType, kvDim);

    PrefixSnapshot snap;
    snap.tokens.assign(prefixTokens.begin(), prefixTokens.end());
    snap.lastUsedTick = ++m_prefixCacheTick;
    snap.tokHistory = m_tokHistory;
    snap.totalBytes += snap.tokens.size() * sizeof(std::uint32_t) + snap.tokHistory.size() * sizeof(std::uint32_t);

    const bool packF16 = (m_options.prefixCachePrecision != PrefixCachePrecision::F32);
    std::vector<float> ssmTmp(packF16 ? ssmElems : 0);

    for (const auto& l : m_layers) {
        const auto& b = *m_devices[l.deviceIdx].backend;
        if (l.isRecurrent) {
            std::vector<std::byte> conv(convBytes);
            if (auto ok = b.download(l.convState, conv); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            snap.totalBytes += conv.size();
            snap.convStates.push_back(std::move(conv));

            if (packF16) {
                if (auto ok = b.download(l.ssmState, std::as_writable_bytes(std::span(ssmTmp))); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                std::vector<std::byte> packed(ssmElems * sizeof(std::uint16_t));
                for (std::size_t i = 0; i < ssmElems; ++i) {
                    const std::uint16_t h = Gguf::float32ToFp16(ssmTmp[i]);
                    std::memcpy(packed.data() + i * 2, &h, 2);
                }
                snap.totalBytes += packed.size();
                snap.ssmStates.push_back(std::move(packed));
            } else {
                std::vector<std::byte> raw(ssmElems * sizeof(float));
                if (auto ok = b.download(l.ssmState, raw); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                snap.totalBytes += raw.size();
                snap.ssmStates.push_back(std::move(raw));
            }
        } else {
            std::vector<std::byte> kRaw(kvBytes);
            std::vector<std::byte> vRaw(kvBytes);
            if (kvBytes > 0) {
                if (auto ok = b.download(l.kCache, kRaw); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = b.download(l.vCache, vRaw); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            snap.totalBytes += kRaw.size() + vRaw.size();
            snap.kCaches.push_back(std::move(kRaw));
            snap.vCaches.push_back(std::move(vRaw));
        }
        if (l.hasPle) {
            snap.totalBytes += l.pleConvHistory.size() * sizeof(float);
            snap.pleConvHistories.push_back(l.pleConvHistory);
        }
    }

    auto existing = std::find_if(m_prefixCache.begin(), m_prefixCache.end(), [&](const PrefixSnapshot& s) {
        return s.tokens == snap.tokens;
    });
    if (existing != m_prefixCache.end()) {
        *existing = std::move(snap);
    } else {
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

std::expected<void, APIError> Qwen4ExpModelRunner::restorePrefixSnapshot(const PrefixSnapshot& snap)
{
    const std::size_t ssmElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    const bool packF16 = (m_options.prefixCachePrecision != PrefixCachePrecision::F32);
    std::vector<float> ssmTmp(packF16 ? ssmElems : 0);

    std::size_t recIdx = 0;
    std::size_t attnIdx = 0;
    std::size_t pleIdx = 0;
    for (auto& l : m_layers) {
        auto& b = *m_devices[l.deviceIdx].backend;
        if (l.isRecurrent) {
            if (auto ok = b.upload(l.convState, snap.convStates[recIdx]); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (packF16) {
                const auto& packed = snap.ssmStates[recIdx];
                for (std::size_t i = 0; i < ssmElems; ++i) {
                    std::uint16_t h = 0;
                    std::memcpy(&h, packed.data() + i * 2, 2);
                    ssmTmp[i] = Gguf::fp16ToFloat32(h);
                }
                if (auto ok = b.upload(l.ssmState, std::as_bytes(std::span(ssmTmp))); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            } else {
                if (auto ok = b.upload(l.ssmState, snap.ssmStates[recIdx]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            ++recIdx;
        } else {
            if (!snap.kCaches[attnIdx].empty()) {
                if (auto ok = b.upload(l.kCache, snap.kCaches[attnIdx]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
                if (auto ok = b.upload(l.vCache, snap.vCaches[attnIdx]); !ok)
                    return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            ++attnIdx;
        }
        if (l.hasPle)
            l.pleConvHistory = snap.pleConvHistories[pleIdx++];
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
        // 100% async GPU Sparse MoE + gated shared expert path (0 host↔device syncs, REQ-008, REQ-019).
        if (auto ok = matVec(dev, dev.bufRouterLogits, layer.routerWeightDev, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->moeTopKRouter(dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, nExp, topK); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        const bool canFuseSwiGlu = (layer.gateExps.type == layer.upExps.type)
            && (layer.gateExps.type == Gguf::TensorType::Q4_K
                || layer.gateExps.type == Gguf::TensorType::Q5_K
                || layer.gateExps.type == Gguf::TensorType::IQ4_XS);
        if (canFuseSwiGlu) {
            // Single fused Wave32 gate+up+SwiGLU dispatch reusing activation loads (REQ-008, REQ-019).
            if (auto ok = dev.backend->moeFusedSwiGlu(dev.bufMoeGate, layer.gateExpsDev, layer.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        } else {
            if (auto ok = dev.backend->moeMatVec(dev.bufMoeGate, layer.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->moeMatVec(dev.bufMoeUp, layer.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, ff, hidden, topK, false); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * ff); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = dev.backend->moeMatVec(dev.bufMoeOut, layer.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, hidden, ff, topK, true); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matVec(dev, dev.bufShGate, layer.gateShexp, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matVec(dev, dev.bufShUp, layer.upShexp, dev.bufMixed); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, m_config.sharedExpertFfnDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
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

    // Tile the single token embedding across all `hcCount` Hyper-Connection residual streams and upload once.
    const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tokenId) * m_tokEmbd.rowBytes;
    if (!dequantizeRow(embRow, m_tokEmbd.type, hidden, m_hResHc.data()))
        return std::unexpected(runnerError("Unsupported token_embd type", "unsupported_type"));
    for (std::size_t s = 1; s < hc; ++s)
        std::memcpy(m_hResHc.data() + s * hidden, m_hResHc.data(), hidden * sizeof(float));

    std::size_t curDev = m_layers.empty() ? m_outputDeviceIdx : m_layers[0].deviceIdx;
    if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
        return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));

    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        LayerWeights& l = m_layers[il];
        if (l.deviceIdx != curDev) {
            // Single 32 KiB residual transfer at pipeline-parallel device boundary (REQ-008, REQ-019).
            if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufResHc, std::as_writable_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            curDev = l.deviceIdx;
            if (auto ok = m_devices[curDev].backend->upload(m_devices[curDev].bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            normReady = false;
        }
        DeviceSlot& dev = m_devices[curDev];

        if (l.hasPle) {
            if (auto ok = dev.backend->download(dev.bufResHc, std::as_writable_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = runPleLayer(dev, m_hResHc, l, tokenId); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->upload(dev.bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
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
            if (auto ok = dev.backend->copyFloatSlice(dev.bufQkv, dev.bufQkvGate, 0, convDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSlice(dev.bufZGate, dev.bufQkvGate, convDim, valDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = matVec(dev, dev.bufBetaAlpha, l.ssmBetaAlpha, dev.bufMixed); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->copyFloatSlice(dev.bufBetaRaw, dev.bufBetaAlpha, 0, m_config.ssmTimeStepRank); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->copyFloatSlice(dev.bufAlphaRaw, dev.bufBetaAlpha, m_config.ssmTimeStepRank, m_config.ssmTimeStepRank); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->causalConv1dSilu(dev.bufConvOut, l.convState, dev.bufQkv, l.ssmConv1d.id, convDim, m_config.ssmConvKernel); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->deltaNetPrepare(
                    dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta,
                    dev.bufConvOut, dev.bufAlphaRaw, dev.bufBetaRaw, l.ssmDtBias.id, l.ssmA.id,
                    m_config.ssmGroupCount, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            if (auto ok = dev.backend->gatedDeltaNetStep(
                    dev.bufGdnOut, l.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta,
                    m_config.ssmTimeStepRank, m_config.ssmStateSize);
                !ok) {
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            }
            // qwen4exp uses sigmoid output gating on GDN (unlike Qwen3.5's SiLU output gate).
            if (auto ok = dev.backend->headRmsNorm(dev.bufGdnOut, dev.bufGdnOut, l.ssmNorm.id, m_config.ssmTimeStepRank, m_config.ssmStateSize, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->sigmoidMul(dev.bufGdnOut, dev.bufGdnOut, dev.bufZGate, valDim); !ok)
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
            if (auto ok = dev.backend->headRmsNorm(dev.bufQ, dev.bufQ, l.attnQNorm.id, m_config.numQHeads, m_config.headDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->headRmsNorm(dev.bufK, dev.bufK, l.attnKNorm.id, m_config.numKVHeads, m_config.headDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->rope(dev.bufQ, dev.bufQ, m_config.numQHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->rope(dev.bufK, dev.bufK, m_config.numKVHeads, m_config.headDim, position, m_config.ropeFreqBase, m_config.ropeDim); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->kvCacheAppend(l.kCache, l.vCache, dev.bufK, dev.bufV, position, kvDim, m_options.kvCacheType); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->gqaAttention(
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

        // Fuse residual inject with the next FFN Hyper-Connection grouped RMSNorm (REQ-008, REQ-019).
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
    }

    m_tokHistory.push_back(tokenId);
    if (!computeLogits)
        return { };

    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
    if (curDev != m_outputDeviceIdx) {
        if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufResHc, std::as_writable_bytes(std::span(m_hResHc))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = outDev.backend->upload(outDev.bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        normReady = false;
    }
    if (normReady) {
        if (auto ok = runHcMixPostNormDevice(outDev, m_outputHcDown, m_outputHcUp); !ok)
            return std::unexpected(ok.error());
    } else {
        if (auto ok = runHcMixDevice(outDev, m_outputHcNormDev, m_outputHcNormElems, m_outputHcDown, m_outputHcUp); !ok)
            return std::unexpected(ok.error());
    }
    return matVec(outDev, outDev.bufLogits, m_lmHead, outDev.bufMixed);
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
    const std::size_t B = kMaxPrefillBatch;
    const std::size_t hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
    const std::size_t keyDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(c.numQHeads) * c.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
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
        || !allocF32(B * topK * c.expertFfnDim, dev.bufBatchMoeGate)
        || !allocF32(B * topK * c.expertFfnDim, dev.bufBatchMoeUp)
        || !allocF32(B * topK * c.hiddenDim, dev.bufBatchMoeOut)
        || !allocF32(B * (convDim + valDim), dev.bufBatchQkvGate)
        || !allocF32(B * convDim, dev.bufBatchQkv)
        || !allocF32(B * valDim, dev.bufBatchZGate)
        || !allocF32(B * c.ssmTimeStepRank * 2, dev.bufBatchBetaAlpha)
        || !allocF32(B * c.ssmTimeStepRank, dev.bufBatchBetaRaw)
        || !allocF32(B * c.ssmTimeStepRank, dev.bufBatchAlphaRaw)
        || !allocF32(B * convDim, dev.bufBatchConvOut)
        || !allocF32(B * valDim, dev.bufBatchGdnQ)
        || !allocF32(B * valDim, dev.bufBatchGdnK)
        || !allocF32(B * valDim, dev.bufBatchGdnV)
        || !allocF32(B * c.ssmTimeStepRank, dev.bufBatchDecay)
        || !allocF32(B * c.ssmTimeStepRank, dev.bufBatchBeta)
        || !allocF32(B * valDim, dev.bufBatchGdnOut)
        || !allocF32(B * qDim * 2, dev.bufBatchQFull)
        || !allocF32(B * qDim, dev.bufBatchQ)
        || !allocF32(B * qDim, dev.bufBatchQGate)
        || !allocF32(B * kvDim, dev.bufBatchK)
        || !allocF32(B * kvDim, dev.bufBatchV)
        || !allocF32(B * qDim, dev.bufBatchAttnOut)
        || !allocF32(B * c.sharedExpertFfnDim, dev.bufBatchShGate)
        || !allocF32(B * c.sharedExpertFfnDim, dev.bufBatchShUp)) {
        return std::unexpected(runnerError("Failed to allocate batched prefill scratch buffers", "alloc_failed"));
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
            || !allocF32(B * c.hiddenDim, dev.bufBatchPleVal)) {
            return std::unexpected(runnerError("Failed to allocate batched PLE scratch buffers", "alloc_failed"));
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

std::expected<void, APIError> Qwen4ExpModelRunner::runPleLayerBatch(
    DeviceSlot& dev,
    std::vector<float>& resHcBatch,
    LayerWeights& layer,
    std::span<const std::uint32_t> tokens)
{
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
        // 100% async GPU batched Sparse MoE + WMMA shared expert path (0 host↔device syncs, REQ-008, REQ-019).
        if (auto ok = matMat(dev, dev.bufBatchRouterLogits, layer.routerWeightDev, dev.bufBatchMixed, batch); !ok)
            return std::unexpected(ok.error());
        if (auto ok = dev.backend->moeTopKRouter(dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, nExp, topK, batch); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        const bool canFuseSwiGlu = (layer.gateExps.type == layer.upExps.type)
            && (layer.gateExps.type == Gguf::TensorType::Q4_K
                || layer.gateExps.type == Gguf::TensorType::Q5_K
                || layer.gateExps.type == Gguf::TensorType::IQ4_XS);
        if (batch >= 8) {
            // Build CSR expert schedule once per layer and run tiled RDNA 4 WMMA grouped GEMMs (REQ-008, REQ-019).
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

std::expected<void, APIError> Qwen4ExpModelRunner::forwardPrefillBatch(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    const std::size_t batch = tokens.size();
    if (batch == 0 || batch > kMaxPrefillBatch)
        return std::unexpected(runnerError("Invalid prefill batch size", "invalid_batch"));
    if (batch == 1)
        return forwardToken(tokens[0], startPos, computeLogits);

    const std::size_t hc = m_config.hcCount;
    const std::size_t hidden = m_config.hiddenDim;
    const std::size_t hcDim = hc * hidden;
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convDim = keyDim * 2 + valDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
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

        if (l.hasPle) {
            if (auto ok = dev.backend->download(dev.bufBatchResHc, std::as_writable_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = runPleLayerBatch(dev, m_hBatchResHc, l, tokens); !ok)
                return std::unexpected(ok.error());
            if (auto ok = dev.backend->upload(dev.bufBatchResHc, std::as_bytes(std::span(m_hBatchResHc))); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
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
            if (auto ok = dev.backend->headRmsNorm(dev.bufBatchGdnOut, dev.bufBatchGdnOut, l.ssmNorm.id, batch * m_config.ssmTimeStepRank, m_config.ssmStateSize, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->sigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, batch * valDim); !ok)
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
            if (auto ok = dev.backend->headRmsNorm(dev.bufBatchQ, dev.bufBatchQ, l.attnQNorm.id, batch * m_config.numQHeads, m_config.headDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->headRmsNorm(dev.bufBatchK, dev.bufBatchK, l.attnKNorm.id, batch * m_config.numKVHeads, m_config.headDim, eps); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->ropeBatch(dev.bufBatchQ, dev.bufBatchQ, m_config.numQHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->ropeBatch(dev.bufBatchK, dev.bufBatchK, m_config.numKVHeads, m_config.headDim, startPos, m_config.ropeFreqBase, m_config.ropeDim, batch); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->kvCacheAppendBatch(l.kCache, l.vCache, dev.bufBatchK, dev.bufBatchV, startPos, kvDim, batch, m_options.kvCacheType); !ok)
                return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
            if (auto ok = dev.backend->gqaAttentionBatch(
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

        // Fuse batched residual inject with the next FFN Hyper-Connection grouped RMSNorm (REQ-008, REQ-019).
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
    if (!computeLogits)
        return { };

    // Copy only the last token's residual slice to outDev.bufResHc and compute final logits once.
    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];
    const std::size_t lastOffset = (batch - 1) * hcDim;
    if (curDev == m_outputDeviceIdx) {
        if (auto ok = outDev.backend->copyFloatSlice(outDev.bufResHc, outDev.bufBatchResHc, lastOffset, hcDim); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    } else {
        if (auto ok = m_devices[curDev].backend->download(m_devices[curDev].bufBatchResHc, std::as_writable_bytes(std::span(m_hResHc)), lastOffset * sizeof(float)); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = outDev.backend->upload(outDev.bufResHc, std::as_bytes(std::span(m_hResHc))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
    }
    if (auto ok = runHcMixDevice(outDev, m_outputHcNormDev, m_outputHcNormElems, m_outputHcDown, m_outputHcUp); !ok)
        return std::unexpected(ok.error());
    return matVec(outDev, outDev.bufLogits, m_lmHead, outDev.bufMixed);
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
    DeviceSlot& outDev = m_devices[m_outputDeviceIdx];

    if (temperature <= 0.0F && presencePenalty == 0.0F && !hasRepPenalty) {
        if (auto ok = outDev.backend->argmax(outDev.bufArgmaxVal, outDev.bufArgmaxIdx, outDev.bufLogits, m_config.vocabSize); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        std::uint32_t bestId = 0;
        if (auto ok = outDev.backend->download(outDev.bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1))); !ok)
            return std::unexpected(runnerError(std::string(Compute::describeError(ok.error()))));
        return bestId;
    }

    std::vector<float> logits(m_config.vocabSize);
    if (auto ok = outDev.backend->download(outDev.bufLogits, std::as_writable_bytes(std::span(logits))); !ok)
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

    // Prefix state cache lookup: reuse longest strict prefix snapshot across turns (REQ-018, REQ-019).
    std::size_t startPos = 0;
    if (m_options.prefixCacheSlots > 0 && promptIds.size() > 1) {
        const PrefixSnapshot* best = nullptr;
        for (const auto& snap : m_prefixCache) {
            const std::size_t len = snap.tokens.size();
            if (len > startPos && len < promptIds.size()
                && std::equal(snap.tokens.begin(), snap.tokens.end(), promptIds.begin())) {
                best = &snap;
                startPos = len;
            }
        }
        if (best) {
            const_cast<PrefixSnapshot*>(best)->lastUsedTick = ++m_prefixCacheTick;
            if (m_liveTokens != best->tokens) {
                if (auto ok = restorePrefixSnapshot(*best); !ok)
                    return std::unexpected(ok.error());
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

    // Process prompt in chunks up to maxPrefillBatch, stopping cleanly at prefix-cache checkpoints (REQ-008, REQ-019).
    const std::size_t maxChunk = std::clamp<std::size_t>(m_options.maxPrefillBatch, 1, kMaxPrefillBatch);
    std::size_t cur = startPos;
    while (cur < promptIds.size()) {
        std::size_t end = std::min(cur + maxChunk, promptIds.size());
        if (m_options.prefixCacheSlots > 0) {
            if (sysEnd > cur && sysEnd < end)
                end = sysEnd;
            if (histEnd > sysEnd && histEnd > cur && histEnd < end)
                end = histEnd;
        }
        const bool isLast = (end == promptIds.size());
        const auto chunk = std::span<const std::uint32_t>(promptIds.data() + cur, end - cur);
        if (chunk.size() > 1) {
            if (auto ok = forwardPrefillBatch(chunk, cur, isLast); !ok)
                return std::unexpected(ok.error());
        } else {
            if (auto ok = forwardToken(chunk[0], cur, isLast); !ok)
                return std::unexpected(ok.error());
        }
        for (const std::uint32_t tok : chunk)
            m_liveTokens.push_back(tok);
        cur = end;
        if (m_options.prefixCacheSlots > 0 && !isLast) {
            if ((sysEnd > 0 && cur == sysEnd) || (histEnd > sysEnd && cur == histEnd)) {
                if (auto ok = capturePrefixSnapshot(std::span<const std::uint32_t>(promptIds.data(), cur)); !ok)
                    return std::unexpected(ok.error());
            }
        }
    }
    if (m_options.prefixCacheSlots > 0) {
        // Cache the full prompt state so follow-up turns sharing this prefix skip re-prefill.
        if (auto ok = capturePrefixSnapshot(promptIds); !ok)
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

    const auto usage = makeTokenUsage(
        promptIds.size(),
        generated.size(),
        static_cast<std::uint64_t>(startPos));
    if (!usage)
        return std::unexpected(runnerError("Token usage overflow", "usage_overflow"));
    return *usage;
}

} // namespace Herald
