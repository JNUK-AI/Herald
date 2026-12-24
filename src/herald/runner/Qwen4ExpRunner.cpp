// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
#include "gguf/Quant.hpp"
#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>

namespace herald::runner {

namespace detail {

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `Qwen4ExpModelRunner` failures (`REQ-004-01`, `REQ-019-01`).
    /// @param[in] message Human-readable error message.
    /// @param[in] code Optional machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    herald::types::APIError runnerError(std::string message, std::string code)
    {
        return herald::types::makeApiError(Http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Computes `1 / (1 + exp(-x))` (`REQ-019-01`).
    /// @param[in] x Scalar logit.
    /// @return Sigmoid probability in `[0, 1]`.
    /// @throws None (noexcept).
    float sigmoid(float x) noexcept
    {
        return 1.0F / (1.0F + std::exp(-x));
    }

    /// @brief Computes `x * sigmoid(x)` (`REQ-019-01`).
    /// @param[in] x Scalar activation.
    /// @return SiLU output.
    /// @throws None (noexcept).
    float silu(float x) noexcept
    {
        return x / (1.0F + std::exp(-x));
    }

    [[nodiscard]] std::size_t proportionalShare(std::size_t weight, std::size_t totalWeight, std::size_t amount) noexcept
    {
        if (totalWeight == 0 || weight == 0 || amount == 0) {
            return 0;
        }
        if (weight >= totalWeight) {
            return amount;
        }
        const long double ratio = static_cast<long double>(weight) / static_cast<long double>(totalWeight);
        const long double scaled = ratio * static_cast<long double>(amount);
        if (scaled <= 0.0L) {
            return 0;
        }
        const long double maxAmount = static_cast<long double>(amount);
        if (scaled >= maxAmount) {
            return amount;
        }
        return static_cast<std::size_t>(scaled);
    }

    void releaseComputeBuffer(Compute::Backend& backend, Compute::BufferId& id) noexcept
    {
        herald::runner::releaseComputeBuffer(backend, id);
    }

    void releaseComputeBufferId(Compute::Backend& backend, Compute::BufferId id) noexcept
    {
        herald::runner::releaseComputeBufferId(backend, id);
    }

    /// @brief Clamps MoE worker thread count into `[1, 16]` (`REQ-019-01`).
    /// @param[in] requested Requested thread count (`0` uses hardware concurrency).
    /// @return Clamped thread count in `[1, 16]`.
    /// @throws None (noexcept).
    std::size_t resolveMoeThreads(std::size_t requested) noexcept
    {
        const std::size_t raw = (requested == 0) ? static_cast<std::size_t>(std::thread::hardware_concurrency()) : requested;
        return std::min<std::size_t>(std::max<std::size_t>(raw, 1), 16);
    }

    void groupedRmsNorm(const float* x, std::span<const float> w, const GroupedNormShape& shape, float* out) noexcept
    {
        const bool broadcast = (w.size() == shape.groupSize);
        for (std::size_t g = 0; g < shape.groups; ++g) {
            const std::size_t base = g * shape.groupSize;
            float sumSq = 0.0F;
            for (std::size_t i = 0; i < shape.groupSize; ++i) {
                sumSq += x[base + i] * x[base + i];
            }
            const float inv = 1.0F / std::sqrt(sumSq / static_cast<float>(shape.groupSize) + shape.eps);
            for (std::size_t i = 0; i < shape.groupSize; ++i) {
                out[base + i] = x[base + i] * inv * w[broadcast ? i : (base + i)];
            }
        }
    }

} // namespace detail

namespace {

    using ApiVoid = std::expected<void, herald::types::APIError>;
    using ApiBuf = std::expected<Compute::BufferId, herald::types::APIError>;
    using ApiSpan = std::expected<std::span<const std::byte>, herald::types::APIError>;
    using ApiConfig = std::expected<Qwen4ExpConfig, herald::types::APIError>;
    using ApiRunner = std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError>;

    /// @brief Dequantizes one sequence of `Block` elements into `out` (`REQ-019-01`, `GGUF-003`).
    /// @tparam Block Quantized block struct type.
    /// @tparam ElemCount Number of floats decoded per block.
    /// @tparam Decoder Callable accepting `(const Block&, std::span<float, ElemCount>)`.
    /// @param[in] src Source raw bytes.
    /// @param[in] count Total element count.
    /// @param[in] blockBytes Encoded byte size per block.
    /// @param[out] out Destination float buffer.
    /// @param[in] decode Per-block decoder function.
    /// @throws None (noexcept).
    template <typename Block, std::size_t ElemCount, typename Decoder>
    void dequantizeBlocks(const std::byte* src, std::size_t count, std::size_t blockBytes, float* out, Decoder decode) noexcept
    {
        const std::size_t blocks = count / ElemCount;
        for (std::size_t b = 0; b < blocks; ++b) {
            Block blk { };
            std::memcpy(&blk, src + b * blockBytes, sizeof(blk));
            decode(blk, std::span<float, ElemCount>(out + b * ElemCount, ElemCount));
        }
    }

    /// @brief Dequantizes `F32`, `F16`, and `BF16` rows (`REQ-019-01`).
    /// @param[in] src Source bytes.
    /// @param[in] type Element format.
    /// @param[in] count Element count.
    /// @param[out] out Destination float buffer.
    /// @return `true` if handled.
    /// @throws None (noexcept).
    [[nodiscard]] bool dequantizeFloatRow(const std::byte* src, Gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        if (type == Gguf::TensorType::F32) {
            std::memcpy(out, src, count * sizeof(float));
            return true;
        }
        if (type != Gguf::TensorType::F16 && type != Gguf::TensorType::BF16) {
            return false;
        }
        for (std::size_t i = 0; i < count; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + i * 2, sizeof(bits));
            out[i] = (type == Gguf::TensorType::F16) ? Gguf::fp16ToFloat32(bits) : Gguf::bf16ToFloat32(bits);
        }
        return true;
    }

    /// @brief Dequantizes `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` rows (`REQ-019-01`).
    /// @param[in] src Source bytes.
    /// @param[in] type Quantized block format.
    /// @param[in] count Element count.
    /// @param[out] out Destination float buffer.
    /// @return `true` if handled.
    /// @throws None (noexcept).
    [[nodiscard]] bool dequantizeQuantRow(const std::byte* src, Gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        switch (type) {
        case Gguf::TensorType::Q8_0:
            dequantizeBlocks<Gguf::BlockQ80, Gguf::q80BlockElements>(src, count, Gguf::q80BlockBytes, out, Gguf::dequantizeQ80);
            return true;
        case Gguf::TensorType::IQ4_NL:
            dequantizeBlocks<Gguf::BlockIQ4NL, Gguf::iq4NlBlockElements>(src, count, Gguf::iq4NlBlockBytes, out, Gguf::dequantizeIQ4NL);
            return true;
        case Gguf::TensorType::IQ4_XS:
            dequantizeBlocks<Gguf::BlockIQ4XS, Gguf::iq4XsBlockElements>(src, count, Gguf::iq4XsBlockBytes, out, Gguf::dequantizeIQ4XS);
            return true;
        case Gguf::TensorType::Q4_K:
            dequantizeBlocks<Gguf::BlockQ4K, Gguf::superBlockElements>(src, count, Gguf::q4KBlockBytes, out, Gguf::dequantizeQ4K);
            return true;
        case Gguf::TensorType::Q5_K:
            dequantizeBlocks<Gguf::BlockQ5K, Gguf::superBlockElements>(src, count, Gguf::q5KBlockBytes, out, Gguf::dequantizeQ5K);
            return true;
        case Gguf::TensorType::Q6_K:
            dequantizeBlocks<Gguf::BlockQ6K, Gguf::superBlockElements>(src, count, Gguf::q6KBlockBytes, out, Gguf::dequantizeQ6K);
            return true;
        default:
            return false;
        }
    }

} // namespace

namespace detail {

    [[nodiscard]] bool dequantizeRow(const std::byte* src, Gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        return dequantizeFloatRow(src, type, count, out) || dequantizeQuantRow(src, type, count, out);
    }

} // namespace detail

namespace {

    /// @brief Loads a `uint64_t` or non-negative `int64_t` metadata array (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @param[in] key Metadata key name.
    /// @param[out] dst Output vector.
    /// @return `true` on success or absence, `false` if any `int64_t` element is negative.
    /// @throws std::bad_alloc if resizing fails.
    [[nodiscard]] bool loadU64OrI64Array(const Gguf::FileView& view, std::string_view key, std::vector<std::uint64_t>& dst)
    {
        const std::vector<std::uint64_t>* uArr = view.getUInt64Array(key);
        if (uArr != nullptr) {
            dst = *uArr;
            return true;
        }
        const std::vector<std::int64_t>* iArr = view.getInt64Array(key);
        if (iArr == nullptr) {
            return true;
        }
        dst.clear();
        dst.reserve(iArr->size());
        for (const std::int64_t v : *iArr) {
            if (v < 0) {
                return false;
            }
            dst.push_back(static_cast<std::uint64_t>(v));
        }
        return true;
    }

    /// @brief Parses QSA sparse indexer metadata keys (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @param[in,out] cfg Target configuration struct.
    /// @throws std::bad_alloc if vector copy fails.
    void parseIndexerConfig(const Gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.indexerHeadCount = view.getUInt32("qwen4exp.attention.indexer.head_count").value_or(0U);
        cfg.indexerKeyLength = view.getUInt32("qwen4exp.attention.indexer.key_length").value_or(0U);
        cfg.indexerTopK = view.getUInt32("qwen4exp.attention.indexer.top_k").value_or(0U);
        const std::vector<std::int32_t>* crI32 = view.getInt32Array("qwen4exp.attention.compress_ratios");
        if (crI32 != nullptr && !crI32->empty()) {
            cfg.indexerCompressRatios.reserve(crI32->size());
            for (const std::int32_t v : *crI32) {
                const std::uint32_t u = (v > 0) ? static_cast<std::uint32_t>(v) : 0U;
                cfg.indexerCompressRatios.push_back(u);
                if (u > 0 && cfg.indexerCompressRatio == 0) {
                    cfg.indexerCompressRatio = u;
                }
            }
            return;
        }
        const std::vector<std::uint32_t>* crU32 = view.getUInt32Array("qwen4exp.attention.compress_ratios");
        if (crU32 == nullptr || crU32->empty()) {
            return;
        }
        cfg.indexerCompressRatios = *crU32;
        for (const std::uint32_t u : *crU32) {
            if (u > 0 && cfg.indexerCompressRatio == 0) {
                cfg.indexerCompressRatio = u;
            }
        }
    }

    /// @brief Populates per-layer recurrent flags (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @param[in,out] cfg Target configuration struct.
    /// @throws std::bad_alloc if resizing fails.
    void parseRecurrentLayers(const Gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.recurrentLayers.assign(cfg.numLayers, false);
        const std::vector<bool>* recArr = view.getBoolArray("qwen4exp.attention.recurrent_layers");
        if (recArr != nullptr && recArr->size() >= cfg.numLayers) {
            for (std::uint32_t i = 0; i < cfg.numLayers; ++i) {
                cfg.recurrentLayers[i] = (*recArr)[i];
            }
            return;
        }
        const std::uint32_t interval = view.getUInt32("qwen4exp.full_attention_interval").value_or(4U);
        for (std::uint32_t i = 0; i < cfg.numLayers; ++i) {
            cfg.recurrentLayers[i] = ((i + 1U) % interval) != 0U;
        }
    }

    /// @brief Populates per-layer PLE enable flags (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @param[in,out] cfg Target configuration struct.
    /// @return `true` if at least one PLE layer is active.
    /// @throws std::bad_alloc if resizing fails.
    [[nodiscard]] bool parsePleIndices(const Gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.pleLayers.assign(cfg.numLayers, false);
        bool hasAnyPle = false;
        const std::vector<std::int32_t>* pleIdxI32 = view.getInt32Array("qwen4exp.ple.layers");
        if (pleIdxI32 != nullptr && !pleIdxI32->empty()) {
            for (const std::int32_t il : *pleIdxI32) {
                if (il >= 0 && static_cast<std::uint32_t>(il) < cfg.numLayers) {
                    cfg.pleLayers[static_cast<std::size_t>(il)] = true;
                    hasAnyPle = true;
                }
            }
            return hasAnyPle;
        }
        const std::vector<std::uint32_t>* pleIdxU32 = view.getUInt32Array("qwen4exp.ple.layers");
        if (pleIdxU32 == nullptr || pleIdxU32->empty()) {
            return false;
        }
        for (const std::uint32_t il : *pleIdxU32) {
            if (il < cfg.numLayers) {
                cfg.pleLayers[il] = true;
                hasAnyPle = true;
            }
        }
        return hasAnyPle;
    }

    /// @brief Parses and validates PLE n-gram metadata (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @param[in,out] cfg Target configuration struct.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if vector allocations fail.
    [[nodiscard]] ApiVoid parsePleMetadata(const Gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.pleNgramSize = view.getUInt32("qwen4exp.ple.ngram_size").value_or(3U);
        cfg.pleHeadsPerNgram = view.getUInt32("qwen4exp.ple.heads_per_ngram").value_or(8U);
        cfg.pleConvKernel = view.getUInt32("qwen4exp.ple.conv_kernel").value_or(4U);
        cfg.pleEmbedDim = view.getUInt32("qwen4exp.embedding_length_per_layer_input").value_or(128U);
        cfg.pleEosTokenId = view.getUInt32("qwen4exp.ple.eos_token_id").value_or(0U);
        if (!loadU64OrI64Array(view, "qwen4exp.ple.layer_multipliers", cfg.pleMultipliers)
            || !loadU64OrI64Array(view, "qwen4exp.ple.head_offsets", cfg.pleHeadOffsets)
            || !loadU64OrI64Array(view, "qwen4exp.ple.head_vocab_sizes", cfg.pleHeadVocabSizes)) {
            return std::unexpected(detail::runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
        }
        if (cfg.pleNgramSize < 2U || cfg.pleConvKernel < 1U || cfg.pleHeadsPerNgram < 1U || cfg.pleEmbedDim < 1U) {
            return std::unexpected(detail::runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
        }
        const std::size_t expectedHeads = static_cast<std::size_t>(cfg.pleNgramSize - 1U) * cfg.pleHeadsPerNgram;
        if (cfg.pleMultipliers.size() < cfg.pleNgramSize
            || cfg.pleHeadOffsets.size() < expectedHeads
            || cfg.pleHeadVocabSizes.size() < expectedHeads) {
            return std::unexpected(detail::runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
        }
        for (std::size_t hi = 0; hi < expectedHeads; ++hi) {
            if (cfg.pleHeadVocabSizes[hi] == 0U) {
                return std::unexpected(detail::runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
            }
        }
        return { };
    }

    /// @brief Parses core scalar `qwen4exp.*` metadata keys (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @return Populated `Qwen4ExpConfig`, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] ApiConfig parseCoreConfig(const Gguf::FileView& view) noexcept
    {
        Qwen4ExpConfig cfg;
        const std::optional<std::uint32_t> blockCount = view.getUInt32("qwen4exp.block_count");
        cfg.numMtpLayers = view.getUInt32("qwen4exp.nextn_predict_layers").value_or(0U);
        const std::optional<std::uint32_t> embd = view.getUInt32("qwen4exp.embedding_length");
        const std::optional<std::uint32_t> hcCount = view.getUInt32("qwen4exp.hyper_connection.count");
        const std::optional<std::uint32_t> hcLow = view.getUInt32("qwen4exp.hyper_connection.low_rank");
        const std::optional<std::uint32_t> qHeads = view.getUInt32("qwen4exp.attention.head_count");
        const std::optional<std::uint32_t> kvHeads = view.getUInt32("qwen4exp.attention.head_count_kv");
        const std::optional<std::uint32_t> headDim = view.getUInt32("qwen4exp.attention.key_length");
        const std::optional<std::uint32_t> experts = view.getUInt32("qwen4exp.expert_count");
        const std::optional<std::uint32_t> expertsUsed = view.getUInt32("qwen4exp.expert_used_count");
        const std::optional<std::uint32_t> expFf = view.getUInt32("qwen4exp.expert_feed_forward_length");
        if (!blockCount || !embd || !hcCount || !hcLow || !qHeads || !kvHeads || !headDim || !experts || !expertsUsed || !expFf) {
            return std::unexpected(detail::runnerError("Missing required qwen4exp metadata keys", "invalid_metadata"));
        }
        if (*blockCount <= cfg.numMtpLayers || *hcCount <= 1 || *expertsUsed == 0 || *expertsUsed > *experts) {
            return std::unexpected(detail::runnerError("Invalid qwen4exp dimension metadata", "invalid_metadata"));
        }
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
        return cfg;
    }

    /// @brief Parses `qwen4exp.*` metadata hyperparameters from shard 0 (`REQ-019-01`).
    /// @param[in] view Primary `Gguf::FileView`.
    /// @return Populated `Qwen4ExpConfig`, or `500` `APIError`.
    /// @throws std::bad_alloc if vector copies fail.
    [[nodiscard]] ApiConfig parseConfig(const Gguf::FileView& view)
    {
        const std::optional<std::string_view> arch = view.getString("general.architecture");
        if (!arch || *arch != "qwen4exp") {
            return std::unexpected(detail::runnerError("Expected general.architecture == 'qwen4exp'", "invalid_architecture"));
        }
        ApiConfig cfg = parseCoreConfig(view);
        if (!cfg) {
            return std::unexpected(cfg.error());
        }
        parseIndexerConfig(view, *cfg);
        parseRecurrentLayers(view, *cfg);
        if (parsePleIndices(view, *cfg)) {
            if (const ApiVoid ple = parsePleMetadata(view, *cfg); !ple) {
                return std::unexpected(ple.error());
            }
        }
        return cfg;
    }

    /// @brief Assigns all layers to device 0 and fills MoE within budget (`REQ-008`, `REQ-019-01`).
    /// @param[in] input Placement inputs.
    /// @param[in,out] plan Output plan.
    /// @throws None (noexcept).
    void planSingleDevicePlacement(const PipelinePlacementInput& input, PipelineLayerPlan& plan) noexcept
    {
        const std::vector<bool>& moeSupported = *input.moeSupported;
        plan.outputDeviceIdx = 0;
        std::size_t used = input.outputBytes;
        for (const std::size_t d : input.denseBytes) {
            used += d;
        }
        std::size_t moeCount = 0;
        for (std::size_t i = 0; i < input.denseBytes.size() && moeCount < input.targetGpuMoeLayers; ++i) {
            if (!moeSupported[i]) {
                continue;
            }
            if (!input.explicitMoeCount && input.deviceBudgets[0] > 0 && used + input.moeBytes[i] > input.deviceBudgets[0]) {
                break;
            }
            plan.wantMoeOnDevice[i] = true;
            used += input.moeBytes[i];
            ++moeCount;
        }
    }

    /// @brief Evenly partitions layers across CPU/synthetic multi-device slots (`REQ-008`, `REQ-019-01`).
    /// @param[in] input Placement inputs.
    /// @param[in,out] plan Output plan.
    /// @throws None (noexcept).
    void planZeroBudgetPlacement(const PipelinePlacementInput& input, PipelineLayerPlan& plan) noexcept
    {
        const std::size_t numDevices = input.deviceBudgets.size();
        const std::size_t numLayers = input.denseBytes.size();
        const std::vector<bool>& moeSupported = *input.moeSupported;
        for (std::size_t i = 0; i < numLayers; ++i) {
            plan.layerDevice[i] = (i * numDevices) / numLayers;
            if (i < input.targetGpuMoeLayers && moeSupported[i]) {
                plan.wantMoeOnDevice[i] = true;
            }
        }
        plan.outputDeviceIdx = plan.layerDevice.back();
    }

    /// @brief Balances full model + target MoE layers proportionally to GPU VRAM (`REQ-008`, `REQ-019-01`).
    /// @param[in] input Placement inputs.
    /// @param[in,out] plan Output plan.
    /// @param[in] totalLayerBytes Combined dense + target MoE layer bytes (excluding `outputBytes`).
    /// @throws std::bad_alloc if tracking vectors fail to allocate.
    void planProportionalFitPlacement(
        const PipelinePlacementInput& input,
        PipelineLayerPlan& plan,
        std::size_t totalLayerBytes)
    {
        const std::size_t numDevices = input.deviceBudgets.size();
        const std::vector<bool>& moeSupported = *input.moeSupported;
        std::vector<std::size_t> effBudget(input.deviceBudgets.begin(), input.deviceBudgets.end());
        const std::size_t lastIdx = numDevices - 1;
        effBudget[lastIdx] = (effBudget[lastIdx] > input.outputBytes) ? (effBudget[lastIdx] - input.outputBytes) : 0;
        std::size_t effTotal = 0;
        for (const std::size_t b : effBudget) {
            effTotal += b;
        }
        effTotal = std::max<std::size_t>(effTotal, 1);
        std::vector<std::size_t> used(numDevices, 0);
        std::size_t curDev = 0;
        for (std::size_t i = 0; i < input.denseBytes.size(); ++i) {
            const bool loadMoe = (i < input.targetGpuMoeLayers && moeSupported[i]);
            const std::size_t need = input.denseBytes[i] + (loadMoe ? input.moeBytes[i] : 0);
            while (curDev + 1 < numDevices && used[curDev] > 0
                && (used[curDev] + need > effBudget[curDev]
                    || used[curDev] + (need / 2) > detail::proportionalShare(effBudget[curDev], effTotal, totalLayerBytes))) {
                ++curDev;
            }
            plan.layerDevice[i] = curDev;
            used[curDev] += need;
            plan.wantMoeOnDevice[i] = loadMoe;
        }
        plan.outputDeviceIdx = plan.layerDevice.back();
    }

    /// @brief Partitions dense layers proportionally and fills MoE per device when VRAM overflows (`REQ-008`, `REQ-019-01`).
    /// @param[in] input Placement inputs.
    /// @param[in,out] plan Output plan.
    /// @param[in] totalBudget Sum of device budgets.
    /// @param[in] totalDense Combined dense + output bytes.
    /// @throws std::bad_alloc if tracking vectors fail to allocate.
    void planOverflowSpillPlacement(
        const PipelinePlacementInput& input,
        PipelineLayerPlan& plan,
        std::size_t totalBudget,
        std::size_t totalDense)
    {
        const std::size_t numDevices = input.deviceBudgets.size();
        const std::vector<bool>& moeSupported = *input.moeSupported;
        std::vector<std::size_t> used(numDevices, 0);
        std::size_t curDev = 0;
        for (std::size_t i = 0; i < input.denseBytes.size(); ++i) {
            while (curDev + 1 < numDevices && used[curDev] > 0
                && used[curDev] + input.denseBytes[i] > detail::proportionalShare(input.deviceBudgets[curDev], totalBudget, totalDense)) {
                ++curDev;
            }
            plan.layerDevice[i] = curDev;
            used[curDev] += input.denseBytes[i];
        }
        plan.outputDeviceIdx = plan.layerDevice.back();
        used[plan.outputDeviceIdx] += input.outputBytes;
        std::size_t moeCount = 0;
        for (std::size_t i = 0; i < input.denseBytes.size() && moeCount < input.targetGpuMoeLayers; ++i) {
            if (!moeSupported[i]) {
                continue;
            }
            const std::size_t d = plan.layerDevice[i];
            if (used[d] + input.moeBytes[i] <= input.deviceBudgets[d]) {
                plan.wantMoeOnDevice[i] = true;
                used[d] += input.moeBytes[i];
                ++moeCount;
            }
        }
    }

} // namespace

PipelineLayerPlan planPipelineLayerPlacement(const PipelinePlacementInput& input)
{
    PipelineLayerPlan plan;
    const std::size_t numDevices = input.deviceBudgets.size();
    const std::size_t numLayers = input.denseBytes.size();
    if (numDevices == 0 || numLayers == 0) {
        return plan;
    }
    plan.layerDevice.assign(numLayers, 0);
    plan.wantMoeOnDevice.assign(numLayers, false);
    if (numDevices == 1) {
        planSingleDevicePlacement(input, plan);
        return plan;
    }
    std::size_t totalBudget = 0;
    for (const std::size_t b : input.deviceBudgets) {
        totalBudget += b;
    }
    if (totalBudget == 0) {
        planZeroBudgetPlacement(input, plan);
        return plan;
    }
    const std::vector<bool>& moeSupported = *input.moeSupported;
    std::size_t totalDense = input.outputBytes;
    std::size_t totalTargetMoe = 0;
    for (std::size_t i = 0; i < numLayers; ++i) {
        totalDense += input.denseBytes[i];
        if (i < input.targetGpuMoeLayers && moeSupported[i]) {
            totalTargetMoe += input.moeBytes[i];
        }
    }
    if (totalDense + totalTargetMoe <= totalBudget) {
        planProportionalFitPlacement(input, plan, (totalDense - input.outputBytes) + totalTargetMoe);
        return plan;
    }
    planOverflowSpillPlacement(input, plan, totalBudget, totalDense);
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
    if (isCpuBackend || !kvStreaming || freeVramBytes == 0) {
        return Compute::MemoryTier::DeviceLocal;
    }
    if (tempPeakLayerKvBytes <= freeVramBytes && (freeVramBytes - tempPeakLayerKvBytes) >= safetyReserveBytes) {
        return Compute::MemoryTier::DeviceLocal;
    }
    return Compute::MemoryTier::PinnedHostZeroCopy;
}

void Qwen4ExpModelRunner::ExpertPool::startWorkers(std::size_t threadCount)
{
    m_workers.reserve(threadCount);
    for (std::size_t w = 0; w < threadCount; ++w) {
        m_workers.emplace_back([this]() {
            std::uint64_t seenGen = 0;
            while (true) {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cvWork.wait(lock, [&]() { return m_stop || m_generation != seenGen; });
                if (m_stop) {
                    return;
                }
                seenGen = m_generation;
                const std::function<void(std::size_t)>* task = m_task;
                const std::size_t count = m_count;
                lock.unlock();
                while (true) {
                    const std::size_t idx = m_next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= count) {
                        break;
                    }
                    (*task)(idx);
                    std::lock_guard<std::mutex> doneLock(m_mutex);
                    if (--m_remaining == 0) {
                        m_cvDone.notify_one();
                    }
                }
            }
        });
    }
}

void Qwen4ExpModelRunner::ExpertPool::shutdown() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_cvWork.notify_all();
    for (std::thread& t : m_workers) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void Qwen4ExpModelRunner::ExpertPool::parallelFor(std::size_t count, const std::function<void(std::size_t)>& task) noexcept
{
    if (count == 0) {
        return;
    }
    if (m_workers.empty() || count == 1) {
        for (std::size_t i = 0; i < count; ++i) {
            task(i);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_task = &task;
        m_count = count;
        m_next.store(0, std::memory_order_relaxed);
        m_remaining = count;
        ++m_generation;
    }
    m_cvWork.notify_all();
    std::unique_lock<std::mutex> lock(m_mutex);
    m_cvDone.wait(lock, [&]() { return m_remaining == 0; });
}

/// @cond INTERNAL
/// @brief Friend helper struct decomposing initialization, TP/PP weight loading, and cleanup (`REQ-019-01`).
struct RunnerInitOps {
    using BufId = Compute::BufferId;
    using DeviceSlot = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard = Qwen4ExpModelRunner::LayerShard;
    using MtpBlock = Qwen4ExpModelRunner::MtpBlock;
    using HostTensor = Qwen4ExpModelRunner::HostTensor;
    using DeviceWeight = Qwen4ExpModelRunner::DeviceWeight;

    /// @brief Precomputed tensor-parallel shard geometry (`REQ-008`, `REQ-019-01`).
    struct TpShapes {
        std::size_t tp { 1 };
        std::size_t localQHeads { 0 };
        std::size_t localKVHeads { 0 };
        std::size_t localSsmG { 0 };
        std::size_t localSsmV { 0 };
        std::size_t ssmRatio { 0 };
        std::size_t localFf { 0 };
        std::size_t localShFfn { 0 };
        std::size_t localQDim { 0 };
        std::size_t localKvDim { 0 };
        std::size_t localKeyDim { 0 };
        std::size_t localValDim { 0 };
        std::size_t localConvDim { 0 };
        std::size_t localKvRowBytes { 0 };
        std::size_t hcDim { 0 };
        std::size_t pleTotalDim { 0 };
        bool hasAnyPle { false };
    };

    /// @brief Precomputed model dimensions for PP initialization (`REQ-019-01`).
    struct ModelDims {
        std::size_t hcDim { 0 };
        std::size_t convDim { 0 };
        std::size_t valDim { 0 };
        std::size_t qDim { 0 };
        std::size_t kvDim { 0 };
        std::size_t kvRowBytes { 0 };
        std::size_t pleTotalDim { 0 };
        bool hasAnyPle { false };
        bool hasOutputWeight { false };
    };

    /// @brief Byte slice range descriptor for row/column sharding (`REQ-019-01`).
    struct SliceRange {
        std::size_t offset { 0 };
        std::size_t count { 0 };
    };

    /// @brief Per-layer measured VRAM footprint arrays (`REQ-008`, `REQ-019-01`).
    struct LayerFootprints {
        std::vector<std::size_t> denseBytes;
        std::vector<std::size_t> moeBytes;
        std::vector<bool> moeSupported;
        std::size_t outputBytes { 0 };
    };

    /// @brief Releases one backend buffer via the shared HAL wrapper (`REQ-008`, `REQ-019-01`).
    static void freeBuf(Compute::Backend& backend, BufId& id) noexcept
    {
        herald::runner::releaseComputeBuffer(backend, id);
    }

    /// @brief Releases HC and attention buffers of one `LayerShard` (`REQ-019-01`).
    static void releaseShardHcAndAttn(Compute::Backend& b, LayerShard& sh) noexcept
    {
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
        for (BufId& snap : sh.convStateSnaps) {
            freeBuf(b, snap);
        }
        for (BufId& snap : sh.ssmStateSnaps) {
            freeBuf(b, snap);
        }
        freeBuf(b, sh.attnQ.id);
        freeBuf(b, sh.attnK.id);
        freeBuf(b, sh.attnV.id);
        freeBuf(b, sh.attnOutput.id);
        freeBuf(b, sh.attnQNorm.id);
        freeBuf(b, sh.attnKNorm.id);
        freeBuf(b, sh.kCache);
        freeBuf(b, sh.vCache);
    }

    /// @brief Releases QSA and MoE buffers of one `LayerShard` (`REQ-019-01`).
    static void releaseShardQsaAndMoe(Compute::Backend& b, LayerShard& sh) noexcept
    {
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

    /// @brief Releases HC, PLE, and attention buffers of one PP `LayerWeights` (`REQ-019-01`).
    static void releaseLayerHcAndAttn(Compute::Backend& b, LayerWeights& l) noexcept
    {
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
        for (BufId& snap : l.convStateSnaps) {
            freeBuf(b, snap);
        }
        for (BufId& snap : l.ssmStateSnaps) {
            freeBuf(b, snap);
        }
        freeBuf(b, l.attnQ.id);
        freeBuf(b, l.attnK.id);
        freeBuf(b, l.attnV.id);
        freeBuf(b, l.attnOutput.id);
        freeBuf(b, l.attnQNorm.id);
        freeBuf(b, l.attnKNorm.id);
        freeBuf(b, l.kCache);
        freeBuf(b, l.vCache);
    }

    /// @brief Releases QSA and MoE buffers of one PP `LayerWeights` (`REQ-019-01`).
    static void releaseLayerQsaAndMoe(Compute::Backend& b, LayerWeights& l) noexcept
    {
        freeBuf(b, l.indexKProj.id);
        freeBuf(b, l.indexQProj.id);
        freeBuf(b, l.indexKNorm.id);
        freeBuf(b, l.indexQNorm.id);
        freeBuf(b, l.idxKRawRing);
        freeBuf(b, l.idxKPoolCache);
        freeBuf(b, l.routerWeightDev.id);
        freeBuf(b, l.sharedGateWeightDev.id);
        if (l.gateExpsHost != l.gateExpsDev) {
            freeBuf(b, l.gateExpsHost);
        }
        if (l.upExpsHost != l.upExpsDev) {
            freeBuf(b, l.upExpsHost);
        }
        if (l.downExpsHost != l.downExpsDev) {
            freeBuf(b, l.downExpsHost);
        }
        freeBuf(b, l.gateExpsDev);
        freeBuf(b, l.upExpsDev);
        freeBuf(b, l.downExpsDev);
        freeBuf(b, l.expertRemapDev);
        freeBuf(b, l.gateShexp.id);
        freeBuf(b, l.upShexp.id);
        freeBuf(b, l.downShexp.id);
    }

    /// @brief Releases replicated TP MTP head shards (`REQ-019-01`).
    static void releaseTpMtpHeadShards(Qwen4ExpModelRunner& runner, MtpBlock& mtp) noexcept
    {
        for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
            if (!runner.m_devices[r].backend) {
                continue;
            }
            Compute::Backend& b = *runner.m_devices[r].backend;
            if (r < mtp.eNormShards.size()) {
                freeBuf(b, mtp.eNormShards[r]);
            }
            if (r < mtp.hNormShards.size()) {
                freeBuf(b, mtp.hNormShards[r]);
            }
            if (r < mtp.ehProjShards.size()) {
                freeBuf(b, mtp.ehProjShards[r].id);
            }
            if (r < mtp.hcHeadNormShards.size()) {
                freeBuf(b, mtp.hcHeadNormShards[r]);
            }
            if (r < mtp.hcHeadDownShards.size()) {
                freeBuf(b, mtp.hcHeadDownShards[r].id);
            }
            if (r < mtp.hcHeadUpShards.size()) {
                freeBuf(b, mtp.hcHeadUpShards[r].id);
            }
        }
    }

    /// @brief Releases replicated and sharded buffers of `MtpBlock` (`REQ-019-01`).
    static void releaseMtpBlock(Qwen4ExpModelRunner& runner) noexcept
    {
        if (!runner.m_mtp) {
            return;
        }
        MtpBlock& mtp = *runner.m_mtp;
        if (runner.m_tensorParallel) {
            releaseTpMtpHeadShards(runner, mtp);
            for (LayerShard& sh : mtp.layer.shards) {
                if (sh.deviceIdx < runner.m_devices.size() && runner.m_devices[sh.deviceIdx].backend) {
                    releaseShardHcAndAttn(*runner.m_devices[sh.deviceIdx].backend, sh);
                    releaseShardQsaAndMoe(*runner.m_devices[sh.deviceIdx].backend, sh);
                }
            }
        } else if (mtp.layer.deviceIdx < runner.m_devices.size() && runner.m_devices[mtp.layer.deviceIdx].backend) {
            Compute::Backend& b = *runner.m_devices[mtp.layer.deviceIdx].backend;
            freeBuf(b, mtp.eNormDev);
            freeBuf(b, mtp.hNormDev);
            freeBuf(b, mtp.ehProj.id);
            freeBuf(b, mtp.hcHeadNormDev);
            freeBuf(b, mtp.hcHeadDown.id);
            freeBuf(b, mtp.hcHeadUp.id);
            releaseLayerHcAndAttn(b, mtp.layer);
            releaseLayerQsaAndMoe(b, mtp.layer);
        }
        runner.m_mtp.reset();
    }

    /// @brief Releases output logits, sampling, and penalty buffers on `slot` (`REQ-019-01`).
    static void releaseDeviceOutputScratch(Compute::Backend& b, DeviceSlot& d) noexcept
    {
        freeBuf(b, d.bufLogits);
        freeBuf(b, d.bufArgmaxVal);
        freeBuf(b, d.bufArgmaxIdx);
        freeBuf(b, d.bufTopKVals);
        freeBuf(b, d.bufTopKIds);
        freeBuf(b, d.bufVerifyLogits);
        freeBuf(b, d.bufSeenTokens);
        d.seenTokensCap = 0;
        d.uploadedSeenCount = 0;
    }

    /// @brief Releases single-token scratch buffers on one `DeviceSlot` (`REQ-019-01`).
    static void releaseDeviceCoreScratch(Compute::Backend& b, DeviceSlot& d) noexcept
    {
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
        releaseDeviceOutputScratch(b, d);
    }

    /// @brief Releases batched prefill scratch buffers on one `DeviceSlot` (`REQ-019-01`).
    static void releaseDeviceBatchScratch(Compute::Backend& b, DeviceSlot& d) noexcept
    {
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
        d.batchAllocated = false;
    }

    /// @brief Releases staging, MTP, QSA, and DFlash2 scratch buffers on one `DeviceSlot` (`REQ-019-01`).
    static void releaseDeviceAuxScratch(Compute::Backend& b, DeviceSlot& d) noexcept
    {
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
    }

    /// @brief Returns `true` when `t` can stay natively quantized on device (`REQ-019-01`).
    [[nodiscard]] static bool isNativeQuant(Gguf::TensorType t) noexcept
    {
        return t == Gguf::TensorType::F32 || t == Gguf::TensorType::Q8_0 || t == Gguf::TensorType::Q4_K
            || t == Gguf::TensorType::Q5_K || t == Gguf::TensorType::Q6_K;
    }

    /// @brief Returns `true` when `t` is supported by GPU MoE kernels (`REQ-019-01`).
    [[nodiscard]] static bool isGpuMoeSupportedType(Gguf::TensorType t) noexcept
    {
        return t == Gguf::TensorType::F32 || t == Gguf::TensorType::Q4_K || t == Gguf::TensorType::Q5_K
            || t == Gguf::TensorType::Q6_K || t == Gguf::TensorType::Q8_0 || t == Gguf::TensorType::IQ4_XS;
    }

    /// @brief Returns the element block size of `t` for TP column alignment checks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t quantBlockSize(Gguf::TensorType t) noexcept
    {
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
        default:
            return 0;
        }
    }

    /// @brief Binds a zero-copy host mmap tensor view (`REQ-019-01`).
    [[nodiscard]] static ApiVoid bindHost(const Gguf::ShardedModel& model, std::string_view name, HostTensor& out)
    {
        const std::optional<Gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        out.data = ref->data.data();
        out.type = ref->info->type;
        out.ne0 = static_cast<std::size_t>(ref->info->dimensions[0]);
        out.ne1 = (ref->info->dimensionCount >= 2) ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        out.ne2 = (ref->info->dimensionCount >= 3) ? static_cast<std::size_t>(ref->info->dimensions[2]) : 1;
        const std::expected<std::uint64_t, Gguf::ErrorCode> bSz = Gguf::computeTensorByteSize(out.type, std::array<std::uint64_t, 1> { out.ne0 });
        if (!bSz) {
            return std::unexpected(detail::runnerError("Invalid row size for tensor: " + std::string(name), "invalid_tensor"));
        }
        out.rowBytes = static_cast<std::size_t>(*bSz);
        return { };
    }

    /// @brief Loads and dequantizes a host `F32` vector tensor (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadHostF32(const Gguf::ShardedModel& model, std::string_view name, std::vector<float>& out)
    {
        const std::optional<Gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t elems = static_cast<std::size_t>(ref->info->elementCount());
        out.resize(elems);
        if (!detail::dequantizeRow(ref->data.data(), ref->info->type, elems, out.data())) {
            return std::unexpected(detail::runnerError("Unsupported host tensor type: " + std::string(name), "unsupported_type"));
        }
        return { };
    }

    /// @brief Estimates device byte size of tensor `name` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t tensorDeviceBytes(const Gguf::ShardedModel& model, std::string_view name, bool forceF32 = false) noexcept
    {
        const std::optional<Gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return 0;
        }
        if (!forceF32 && isNativeQuant(ref->info->type)) {
            return ref->data.size();
        }
        return static_cast<std::size_t>(ref->info->elementCount()) * sizeof(float);
    }

    /// @brief Allocates a float32 device buffer (`REQ-019-01`).
    [[nodiscard]] static bool allocF32On(Compute::Backend& backend, std::size_t elems, BufId& out) noexcept
    {
        const std::expected<BufId, Compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
        if (!id) {
            return false;
        }
        out.value = id->value;
        return true;
    }

    /// @brief Allocates and uploads raw bytes onto `backend` (`REQ-019-01`).
    [[nodiscard]] static ApiBuf uploadBytesOn(Compute::Backend& backend, std::span<const std::byte> bytes) noexcept
    {
        const std::expected<BufId, Compute::ErrorCode> id = backend.allocate(bytes.size());
        if (!id) {
            return std::unexpected(detail::runnerError(std::string(Compute::describeError(id.error())), "alloc_failed"));
        }
        if (const std::expected<void, Compute::ErrorCode> ok = backend.upload(*id, bytes); !ok) {
            detail::releaseComputeBufferId(backend, *id);
            return std::unexpected(detail::runnerError(std::string(Compute::describeError(ok.error())), "upload_failed"));
        }
        return *id;
    }

    /// @brief Allocates and uploads a host `float` vector onto `backend` (`REQ-019-01`).
    [[nodiscard]] static bool uploadF32VecOn(Compute::Backend& backend, const std::vector<float>& src, BufId& out) noexcept
    {
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(src)));
        if (!id) {
            return false;
        }
        out.value = id->value;
        return true;
    }

    /// @brief Uploads a 2D `F16`/`BF16` matrix natively as device `F16` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeviceF16(
        Compute::Backend& backend,
        const Gguf::TensorRef& ref,
        std::string_view name,
        DeviceWeight& out)
    {
        const std::size_t elems = static_cast<std::size_t>(ref.info->elementCount());
        const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::size_t rows = static_cast<std::size_t>(ref.info->dimensions[1]);
        std::vector<std::uint16_t> f16Data(elems);
        if (ref.info->type == Gguf::TensorType::F16) {
            std::memcpy(f16Data.data(), ref.data.data(), elems * sizeof(std::uint16_t));
        } else {
            std::vector<float> tmp(elems);
            if (!detail::dequantizeRow(ref.data.data(), ref.info->type, elems, tmp.data())) {
                return std::unexpected(detail::runnerError("Unsupported device tensor type: " + std::string(name), "unsupported_type"));
            }
            for (std::size_t i = 0; i < elems; ++i) {
                f16Data[i] = Gguf::float32ToFp16(tmp[i]);
            }
        }
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(f16Data)));
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F16, .rows = rows, .cols = cols };
        return { };
    }

    /// @brief Uploads tensor `name` onto `backend`, keeping native quants and 2D F16 (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeviceOn(
        Compute::Backend& backend,
        const Gguf::ShardedModel& model,
        std::string_view name,
        DeviceWeight& out,
        bool forceF32 = false)
    {
        const std::optional<Gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows = (ref->info->dimensionCount >= 2) ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        if (!forceF32 && isNativeQuant(ref->info->type)) {
            const ApiBuf id = uploadBytesOn(backend, ref->data);
            if (!id) {
                return std::unexpected(id.error());
            }
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = cols };
            return { };
        }
        if (!forceF32 && backend.info().kind != Compute::BackendKind::CpuReference && ref->info->dimensionCount >= 2
            && (ref->info->type == Gguf::TensorType::F16 || ref->info->type == Gguf::TensorType::BF16)) {
            return uploadDeviceF16(backend, *ref, name, out);
        }
        const std::size_t elems = static_cast<std::size_t>(ref->info->elementCount());
        std::vector<float> tmp(elems);
        if (!detail::dequantizeRow(ref->data.data(), ref->info->type, elems, tmp.data())) {
            return std::unexpected(detail::runnerError("Unsupported device tensor type: " + std::string(name), "unsupported_type"));
        }
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(tmp)));
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = rows, .cols = cols };
        return { };
    }

    /// @brief Checks whether tensor triplet supports GPU MoE offload (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static bool hasSupportedMoeRefs(const Gguf::ShardedModel& model, const std::string& pfx) noexcept
    {
        const std::optional<Gguf::TensorRef> gRef = model.findTensor(pfx + "ffn_gate_exps.weight");
        const std::optional<Gguf::TensorRef> uRef = model.findTensor(pfx + "ffn_up_exps.weight");
        const std::optional<Gguf::TensorRef> dRef = model.findTensor(pfx + "ffn_down_exps.weight");
        return gRef && uRef && dRef
            && isGpuMoeSupportedType(gRef->info->type)
            && isGpuMoeSupportedType(uRef->info->type)
            && isGpuMoeSupportedType(dRef->info->type);
    }

    /// @brief Measures dense byte footprint for trunk layer `i` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t measureDenseLayerBytes(
        const Gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const ModelDims& dims,
        std::uint32_t i,
        std::size_t maxCtx) noexcept
    {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        std::size_t d = tensorDeviceBytes(model, pfx + "hc_attn_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "hc_attn_down_inject.weight")
            + tensorDeviceBytes(model, pfx + "hc_attn_up.weight")
            + tensorDeviceBytes(model, pfx + "hc_ffn_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "hc_ffn_down_inject.weight")
            + tensorDeviceBytes(model, pfx + "hc_ffn_up.weight")
            + tensorDeviceBytes(model, pfx + "ffn_gate_shexp.weight")
            + tensorDeviceBytes(model, pfx + "ffn_up_shexp.weight")
            + tensorDeviceBytes(model, pfx + "ffn_down_shexp.weight");
        if (c.pleLayers[i]) {
            d += tensorDeviceBytes(model, pfx + "ple_key.weight", true) + tensorDeviceBytes(model, pfx + "ple_value.weight", true);
        }
        if (c.recurrentLayers[i]) {
            return d + tensorDeviceBytes(model, pfx + "attn_qkv_gate.weight")
                + tensorDeviceBytes(model, pfx + "ssm_beta_alpha.weight")
                + tensorDeviceBytes(model, pfx + "ssm_conv1d.weight", true)
                + tensorDeviceBytes(model, pfx + "ssm_dt.bias", true)
                + tensorDeviceBytes(model, pfx + "ssm_a", true)
                + tensorDeviceBytes(model, pfx + "ssm_norm.weight", true)
                + tensorDeviceBytes(model, pfx + "ssm_out.weight")
                + dims.convDim * (c.ssmConvKernel - 1) * sizeof(float)
                + static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize * sizeof(float);
        }
        return d + tensorDeviceBytes(model, pfx + "attn_q.weight")
            + tensorDeviceBytes(model, pfx + "attn_k.weight")
            + tensorDeviceBytes(model, pfx + "attn_v.weight")
            + tensorDeviceBytes(model, pfx + "attn_output.weight")
            + tensorDeviceBytes(model, pfx + "attn_q_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "attn_k_norm.weight", true)
            + 2ULL * maxCtx * dims.kvRowBytes;
    }

    /// @brief Measures exact per-layer dense and MoE footprints (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static LayerFootprints measureLayerFootprints(
        const Gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const ModelDims& dims,
        std::size_t maxCtx)
    {
        LayerFootprints fp;
        fp.denseBytes.assign(c.numLayers, 0);
        fp.moeBytes.assign(c.numLayers, 0);
        fp.moeSupported.assign(c.numLayers, false);
        const std::size_t lmBytes = dims.hasOutputWeight ? tensorDeviceBytes(model, "output.weight") : tensorDeviceBytes(model, "token_embd.weight");
        fp.outputBytes = tensorDeviceBytes(model, "output_hc_norm.weight", true)
            + tensorDeviceBytes(model, "output_hc_down.weight")
            + tensorDeviceBytes(model, "output_hc_up.weight")
            + lmBytes + (64ULL * 1024ULL * 1024ULL);
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            fp.denseBytes[i] = measureDenseLayerBytes(model, c, dims, i, maxCtx);
            const std::string pfx = "blk." + std::to_string(i) + ".";
            const std::optional<Gguf::TensorRef> rRef = model.findTensor(pfx + "ffn_gate_inp.weight");
            const std::optional<Gguf::TensorRef> sRef = model.findTensor(pfx + "ffn_gate_inp_shexp.weight");
            if (hasSupportedMoeRefs(model, pfx) && rRef && sRef) {
                const Gguf::TensorRef gRef = *model.findTensor(pfx + "ffn_gate_exps.weight");
                const Gguf::TensorRef uRef = *model.findTensor(pfx + "ffn_up_exps.weight");
                const Gguf::TensorRef dRef = *model.findTensor(pfx + "ffn_down_exps.weight");
                fp.moeSupported[i] = true;
                fp.moeBytes[i] = gRef.data.size() + uRef.data.size() + dRef.data.size()
                    + (static_cast<std::size_t>(rRef->info->elementCount()) + static_cast<std::size_t>(sRef->info->elementCount())) * sizeof(float);
            }
        }
        return fp;
    }

    /// @brief Checks whether QSA indexer tensors exist for layer `pfx` (`REQ-019-01`).
    [[nodiscard]] static bool hasQsaTensors(
        const Gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const Qwen4ExpRunnerOptions& opts,
        const std::string& pfx,
        std::uint32_t layerCr) noexcept
    {
        return opts.enableQsa && c.indexerHeadCount > 0 && c.indexerKeyLength > 0 && c.indexerTopK > 0 && layerCr > 0
            && model.findTensor(pfx + "indexer.k_proj.weight").has_value()
            && model.findTensor(pfx + "indexer.q_proj.weight").has_value()
            && model.findTensor(pfx + "indexer.k_norm.weight").has_value()
            && model.findTensor(pfx + "indexer.q_norm.weight").has_value();
    }

    /// @brief Validates TP divisibility and derives per-rank shapes (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::expected<TpShapes, herald::types::APIError> validateTpShapes(
        const Qwen4ExpConfig& c,
        const Qwen4ExpRunnerOptions& opts,
        std::size_t tp) noexcept
    {
        if (c.numQHeads == 0 || (c.numQHeads % tp) != 0 || c.numKVHeads == 0 || (c.numKVHeads % tp) != 0
            || c.ssmGroupCount == 0 || (c.ssmGroupCount % tp) != 0 || c.ssmTimeStepRank == 0 || (c.ssmTimeStepRank % tp) != 0
            || (c.ssmTimeStepRank % c.ssmGroupCount) != 0 || c.expertFfnDim == 0 || (c.expertFfnDim % tp) != 0
            || c.sharedExpertFfnDim == 0 || (c.sharedExpertFfnDim % tp) != 0) {
            return std::unexpected(detail::runnerError("Model dimensions are not evenly divisible by TP world size", "invalid_tp_shape"));
        }
        TpShapes s;
        s.tp = tp;
        s.localQHeads = c.numQHeads / tp;
        s.localKVHeads = c.numKVHeads / tp;
        s.localSsmG = c.ssmGroupCount / tp;
        s.localSsmV = c.ssmTimeStepRank / tp;
        s.ssmRatio = c.ssmTimeStepRank / c.ssmGroupCount;
        s.localFf = c.expertFfnDim / tp;
        s.localShFfn = c.sharedExpertFfnDim / tp;
        s.localQDim = s.localQHeads * c.headDim;
        s.localKvDim = s.localKVHeads * c.headDim;
        s.localKeyDim = s.localSsmG * c.ssmStateSize;
        s.localValDim = s.localSsmV * c.ssmStateSize;
        s.localConvDim = s.localKeyDim * 2 + s.localValDim;
        s.localKvRowBytes = Compute::kvCacheRowBytes(opts.kvCacheType, s.localKvDim);
        s.hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
        s.pleTotalDim = c.pleHeadOffsets.size() * c.pleEmbedDim;
        s.hasAnyPle = std::any_of(c.pleLayers.begin(), c.pleLayers.end(), [](bool v) { return v; });
        if (s.localKvRowBytes == 0) {
            return std::unexpected(detail::runnerError("Invalid KV cache type for TP", "invalid_kv_cache_type"));
        }
        return s;
    }

    /// @brief Slices a contiguous row range, keeping native quants or dequantizing to F32 (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiSpan sliceRowSpan(
        const Gguf::TensorRef& ref,
        const SliceRange& range,
        std::vector<std::byte>& tmp,
        Gguf::TensorType& outType)
    {
        const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::expected<std::uint64_t, Gguf::ErrorCode> rowBytesOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowBytesOpt) {
            return std::unexpected(detail::runnerError("Invalid row byte size during TP shard", "invalid_tensor"));
        }
        const std::size_t rowBytes = static_cast<std::size_t>(*rowBytesOpt);
        if (isNativeQuant(ref.info->type)) {
            outType = ref.info->type;
            return ref.data.subspan(range.offset * rowBytes, range.count * rowBytes);
        }
        std::vector<float> f32(range.count * cols);
        if (!detail::dequantizeRow(ref.data.data() + range.offset * rowBytes, ref.info->type, range.count * cols, f32.data())) {
            return std::unexpected(detail::runnerError("Unsupported tensor type during TP row shard", "unsupported_type"));
        }
        tmp.resize(f32.size() * sizeof(float));
        std::memcpy(tmp.data(), f32.data(), tmp.size());
        outType = Gguf::TensorType::F32;
        return std::span<const std::byte>(tmp);
    }

    /// @brief Uploads a row slice of tensor `name` onto `backend` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadRowSliceOn(
        Compute::Backend& backend,
        const Gguf::ShardedModel& model,
        std::string_view name,
        const SliceRange& range,
        DeviceWeight& out)
    {
        const std::optional<Gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        std::vector<std::byte> tmp;
        Gguf::TensorType outType = ref->info->type;
        const ApiSpan span = sliceRowSpan(*ref, range, tmp, outType);
        if (!span) {
            return std::unexpected(span.error());
        }
        const ApiBuf id = uploadBytesOn(backend, *span);
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = outType, .rows = range.count, .cols = cols };
        return { };
    }

    /// @brief Uploads a block-aligned column slice of tensor `name` onto `backend` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadColSliceOn(
        Compute::Backend& backend,
        const Gguf::ShardedModel& model,
        std::string_view name,
        const SliceRange& range,
        DeviceWeight& out)
    {
        const std::optional<Gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows = (ref->info->dimensionCount >= 2) ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        const std::size_t qBlk = quantBlockSize(ref->info->type);
        if (qBlk == 0 || (range.offset % qBlk) != 0 || (range.count % qBlk) != 0 || (cols % qBlk) != 0) {
            return std::unexpected(detail::runnerError("Unaligned TP column slice: " + std::string(name), "unaligned_tp_slice"));
        }
        const std::expected<std::uint64_t, Gguf::ErrorCode> srcRowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        const std::expected<std::uint64_t, Gguf::ErrorCode> offOpt = (range.offset == 0) ? std::expected<std::uint64_t, Gguf::ErrorCode> { 0 } : Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { range.offset });
        const std::expected<std::uint64_t, Gguf::ErrorCode> dstRowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { range.count });
        if (!srcRowOpt || !offOpt || !dstRowOpt) {
            return std::unexpected(detail::runnerError("Invalid column slice byte size", "invalid_tensor"));
        }
        std::vector<std::byte> packed(rows * static_cast<std::size_t>(*dstRowOpt));
        for (std::size_t r = 0; r < rows; ++r) {
            std::memcpy(packed.data() + r * static_cast<std::size_t>(*dstRowOpt), ref->data.data() + r * static_cast<std::size_t>(*srcRowOpt) + static_cast<std::size_t>(*offOpt), static_cast<std::size_t>(*dstRowOpt));
        }
        if (isNativeQuant(ref->info->type)) {
            const ApiBuf id = uploadBytesOn(backend, packed);
            if (!id) {
                return std::unexpected(id.error());
            }
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = range.count };
            return { };
        }
        std::vector<float> tmp(rows * range.count);
        if (!detail::dequantizeRow(packed.data(), ref->info->type, tmp.size(), tmp.data())) {
            return std::unexpected(detail::runnerError("Unsupported tensor type during TP col shard", "unsupported_type"));
        }
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(tmp)));
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = rows, .cols = range.count };
        return { };
    }

    /// @brief Uploads a cyclically sharded DeltaNet `attn_qkv_gate` tensor (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeltaNetQkvGateShardOn(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::string_view name,
        std::size_t rank,
        DeviceWeight& out)
    {
        const std::optional<Gguf::TensorRef> ref = runner.m_model->findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::expected<std::uint64_t, Gguf::ErrorCode> rowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowOpt || !isNativeQuant(ref->info->type)) {
            return std::unexpected(detail::runnerError("Unsupported DeltaNet qkv_gate type for TP", "unsupported_type"));
        }
        const std::size_t rowB = static_cast<std::size_t>(*rowOpt);
        const std::size_t fullKeyDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
        const std::size_t fullValDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t outRows = sh.localConvDim + sh.localValDim;
        std::vector<std::byte> packed(outRows * rowB);
        std::size_t dstR = 0;
        std::memcpy(packed.data(), ref->data.data() + rank * sh.localKeyDim * rowB, sh.localKeyDim * rowB);
        dstR += sh.localKeyDim;
        std::memcpy(packed.data() + dstR * rowB, ref->data.data() + (fullKeyDim + rank * sh.localKeyDim) * rowB, sh.localKeyDim * rowB);
        dstR += sh.localKeyDim;
        for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
            const std::size_t src = fullKeyDim * 2 + (rep * c.ssmGroupCount + rank * sh.localSsmG) * c.ssmStateSize;
            std::memcpy(packed.data() + dstR * rowB, ref->data.data() + src * rowB, sh.localKeyDim * rowB);
            dstR += sh.localKeyDim;
        }
        for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
            const std::size_t src = fullKeyDim * 2 + fullValDim + (rep * c.ssmGroupCount + rank * sh.localSsmG) * c.ssmStateSize;
            std::memcpy(packed.data() + dstR * rowB, ref->data.data() + src * rowB, sh.localKeyDim * rowB);
            dstR += sh.localKeyDim;
        }
        const ApiBuf id = uploadBytesOn(*runner.m_devices[rank].backend, packed);
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = outRows, .cols = cols };
        return { };
    }

    /// @brief Uploads a cyclically sharded DeltaNet `ssm_beta_alpha` tensor (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeltaNetBetaAlphaShardOn(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::string_view name,
        std::size_t rank,
        DeviceWeight& out)
    {
        const std::optional<Gguf::TensorRef> ref = runner.m_model->findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::expected<std::uint64_t, Gguf::ErrorCode> rowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowOpt || !isNativeQuant(ref->info->type)) {
            return std::unexpected(detail::runnerError("Unsupported DeltaNet beta_alpha type for TP", "unsupported_type"));
        }
        const std::size_t rowB = static_cast<std::size_t>(*rowOpt);
        std::vector<std::byte> packed(sh.localSsmV * 2 * rowB);
        std::size_t dstR = 0;
        for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
            std::memcpy(packed.data() + dstR * rowB, ref->data.data() + (rep * c.ssmGroupCount + rank * sh.localSsmG) * rowB, sh.localSsmG * rowB);
            dstR += sh.localSsmG;
        }
        for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
            std::memcpy(packed.data() + dstR * rowB, ref->data.data() + (c.ssmTimeStepRank + rep * c.ssmGroupCount + rank * sh.localSsmG) * rowB, sh.localSsmG * rowB);
            dstR += sh.localSsmG;
        }
        const ApiBuf id = uploadBytesOn(*runner.m_devices[rank].backend, packed);
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = sh.localSsmV * 2, .cols = cols };
        return { };
    }

    /// @brief Uploads a cyclically sharded DeltaNet `ssm_conv1d` tensor (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeltaNetConv1dShardOn(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::string_view name,
        std::size_t rank,
        DeviceWeight& out)
    {
        std::vector<float> full;
        if (const ApiVoid ok = loadHostF32(*runner.m_model, name, full); !ok) {
            return ok;
        }
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t k = c.ssmConvKernel;
        const std::size_t fullKeyDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
        std::vector<float> packed(sh.localConvDim * k);
        std::size_t dstC = 0;
        std::memcpy(packed.data(), full.data() + rank * sh.localKeyDim * k, sh.localKeyDim * k * sizeof(float));
        dstC += sh.localKeyDim;
        std::memcpy(packed.data() + dstC * k, full.data() + (fullKeyDim + rank * sh.localKeyDim) * k, sh.localKeyDim * k * sizeof(float));
        dstC += sh.localKeyDim;
        for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
            const std::size_t src = fullKeyDim * 2 + (rep * c.ssmGroupCount + rank * sh.localSsmG) * c.ssmStateSize;
            std::memcpy(packed.data() + dstC * k, full.data() + src * k, sh.localKeyDim * k * sizeof(float));
            dstC += sh.localKeyDim;
        }
        const ApiBuf id = uploadBytesOn(*runner.m_devices[rank].backend, std::as_bytes(std::span(packed)));
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = sh.localConvDim, .cols = k };
        return { };
    }

    /// @brief Uploads a cyclically sharded DeltaNet scalar-per-head vector (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeltaNetVecShardOn(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::string_view name,
        std::size_t rank,
        DeviceWeight& out)
    {
        std::vector<float> full;
        if (const ApiVoid ok = loadHostF32(*runner.m_model, name, full); !ok) {
            return ok;
        }
        std::vector<float> packed(sh.localSsmV);
        std::size_t dstI = 0;
        for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
            std::memcpy(packed.data() + dstI, full.data() + rep * runner.m_config.ssmGroupCount + rank * sh.localSsmG, sh.localSsmG * sizeof(float));
            dstI += sh.localSsmG;
        }
        const ApiBuf id = uploadBytesOn(*runner.m_devices[rank].backend, std::as_bytes(std::span(packed)));
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = 1, .cols = sh.localSsmV };
        return { };
    }

    /// @brief Uploads a cyclically column-sharded DeltaNet `ssm_out` matrix (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeltaNetSsmOutShardOn(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::string_view name,
        std::size_t rank,
        DeviceWeight& out)
    {
        const std::optional<Gguf::TensorRef> ref = runner.m_model->findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows = static_cast<std::size_t>(ref->info->dimensions[1]);
        const std::size_t qBlk = quantBlockSize(ref->info->type);
        if (qBlk == 0 || (sh.localKeyDim % qBlk) != 0 || (cols % qBlk) != 0 || !isNativeQuant(ref->info->type)) {
            return std::unexpected(detail::runnerError("Unaligned DeltaNet ssm_out for TP", "unaligned_tp_slice"));
        }
        const std::expected<std::uint64_t, Gguf::ErrorCode> srcRowOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        const std::expected<std::uint64_t, Gguf::ErrorCode> segOpt = Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { sh.localKeyDim });
        if (!srcRowOpt || !segOpt) {
            return std::unexpected(detail::runnerError("Invalid ssm_out byte size for TP", "invalid_tensor"));
        }
        const std::size_t srcRowB = static_cast<std::size_t>(*srcRowOpt);
        const std::size_t segB = static_cast<std::size_t>(*segOpt);
        const std::size_t dstRowB = segB * sh.ssmRatio;
        std::vector<std::byte> packed(rows * dstRowB);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
                const std::size_t colOff = (rep * c.ssmGroupCount + rank * sh.localSsmG) * c.ssmStateSize;
                const std::size_t offB = (colOff == 0) ? 0 : static_cast<std::size_t>(*Gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { colOff }));
                std::memcpy(packed.data() + r * dstRowB + rep * segB, ref->data.data() + r * srcRowB + offB, segB);
            }
        }
        const ApiBuf id = uploadBytesOn(*runner.m_devices[rank].backend, packed);
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = sh.localValDim };
        return { };
    }

    /// @brief Uploads a row-sharded 3D MoE tensor (`gate_exps`/`up_exps`) (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadMoe3DRowShardOn(
        Compute::Backend& backend,
        const Gguf::TensorRef& ref,
        const SliceRange& range,
        BufId& outId)
    {
        const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::size_t fullRows = static_cast<std::size_t>(ref.info->dimensions[1]);
        const std::size_t nExp = static_cast<std::size_t>(ref.info->dimensions[2]);
        const std::expected<std::uint64_t, Gguf::ErrorCode> rowOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowOpt) {
            return std::unexpected(detail::runnerError("Invalid MoE 3D row size", "invalid_tensor"));
        }
        const std::size_t rowB = static_cast<std::size_t>(*rowOpt);
        const std::size_t srcExpB = fullRows * rowB;
        const std::size_t dstExpB = range.count * rowB;
        std::vector<std::byte> packed(nExp * dstExpB);
        for (std::size_t e = 0; e < nExp; ++e) {
            std::memcpy(packed.data() + e * dstExpB, ref.data.data() + e * srcExpB + range.offset * rowB, dstExpB);
        }
        const ApiBuf id = uploadBytesOn(backend, packed);
        if (!id) {
            return std::unexpected(id.error());
        }
        outId.value = id->value;
        return { };
    }

    /// @brief Uploads a column-sharded 3D MoE tensor (`down_exps`) (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadMoe3DColShardOn(
        Compute::Backend& backend,
        const Gguf::TensorRef& ref,
        const SliceRange& range,
        BufId& outId)
    {
        const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::size_t rows = static_cast<std::size_t>(ref.info->dimensions[1]);
        const std::size_t nExp = static_cast<std::size_t>(ref.info->dimensions[2]);
        const std::size_t qBlk = quantBlockSize(ref.info->type);
        if (qBlk == 0 || (range.offset % qBlk) != 0 || (range.count % qBlk) != 0 || (cols % qBlk) != 0) {
            return std::unexpected(detail::runnerError("Unaligned MoE down_exps column shard for TP", "unaligned_tp_slice"));
        }
        const std::expected<std::uint64_t, Gguf::ErrorCode> srcRowOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
        const std::expected<std::uint64_t, Gguf::ErrorCode> offOpt = (range.offset == 0) ? std::expected<std::uint64_t, Gguf::ErrorCode> { 0 } : Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { range.offset });
        const std::expected<std::uint64_t, Gguf::ErrorCode> dstRowOpt = Gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { range.count });
        if (!srcRowOpt || !offOpt || !dstRowOpt) {
            return std::unexpected(detail::runnerError("Invalid MoE 3D column size", "invalid_tensor"));
        }
        const std::size_t totalRows = nExp * rows;
        std::vector<std::byte> packed(totalRows * static_cast<std::size_t>(*dstRowOpt));
        for (std::size_t r = 0; r < totalRows; ++r) {
            std::memcpy(packed.data() + r * static_cast<std::size_t>(*dstRowOpt), ref.data.data() + r * static_cast<std::size_t>(*srcRowOpt) + static_cast<std::size_t>(*offOpt), static_cast<std::size_t>(*dstRowOpt));
        }
        const ApiBuf id = uploadBytesOn(backend, packed);
        if (!id) {
            return std::unexpected(id.error());
        }
        outId.value = id->value;
        return { };
    }

    /// @brief Loads host HC norms, router weights, and zero-copy MoE tensors for layer `pfx` (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadHostLayerMeta(const Gguf::ShardedModel& model, const std::string& pfx, LayerWeights& l)
    {
        if (const ApiVoid ok = loadHostF32(model, pfx + "hc_attn_norm.weight", l.hcAttnNorm); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(model, pfx + "hc_ffn_norm.weight", l.hcFfnNorm); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(model, pfx + "ffn_gate_inp.weight", l.routerWeight); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(model, pfx + "ffn_gate_inp_shexp.weight", l.sharedGateWeight); !ok) {
            return ok;
        }
        if (const ApiVoid ok = bindHost(model, pfx + "ffn_gate_exps.weight", l.gateExps); !ok) {
            return ok;
        }
        if (const ApiVoid ok = bindHost(model, pfx + "ffn_up_exps.weight", l.upExps); !ok) {
            return ok;
        }
        return bindHost(model, pfx + "ffn_down_exps.weight", l.downExps);
    }

    /// @brief Loads QSA indexer weights and caches for one layer or TP shard (`REQ-019-01`).
    template <typename Target>
    [[nodiscard]] static ApiVoid loadQsaInto(
        Qwen4ExpModelRunner& runner,
        Compute::Backend& devB,
        const std::string& pfx,
        std::uint32_t layerCr,
        Target& target)
    {
        if (!hasQsaTensors(*runner.m_model, runner.m_config, runner.m_options, pfx, layerCr)) {
            return { };
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.k_proj.weight", target.indexKProj, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.q_proj.weight", target.indexQProj, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.k_norm.weight", target.indexKNorm, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.q_norm.weight", target.indexQNorm, true); !ok) {
            return ok;
        }
        const std::size_t maxPools = runner.m_options.maxContextTokens / layerCr + 1;
        const std::expected<BufId, Compute::ErrorCode> ringBuf = devB.allocate(16ULL * runner.m_config.indexerKeyLength * sizeof(float));
        const std::expected<BufId, Compute::ErrorCode> poolBuf = devB.allocate(maxPools * runner.m_config.indexerKeyLength * sizeof(std::uint16_t));
        if (!ringBuf || !poolBuf) {
            return std::unexpected(detail::runnerError("Failed to allocate QSA indexer caches", "alloc_failed"));
        }
        target.idxKRawRing.value = ringBuf->value;
        target.idxKPoolCache.value = poolBuf->value;
        target.hasQsa = true;
        runner.m_qsaActive = true;
        return { };
    }

    /// @brief Loads host/device PLE metadata weights for layer `pfx` (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPleWeights(
        Compute::Backend& devB,
        const Gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const std::string& pfx,
        LayerWeights& l)
    {
        if (const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "ple_key.weight", l.pleKey, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "ple_value.weight", l.pleValue, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(model, pfx + "ple_norm_key.weight", l.pleNormKey); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(model, pfx + "ple_norm_query.weight", l.pleNormQuery); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(model, pfx + "ple_norm_conv.weight", l.pleNormConv); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(model, pfx + "ple_conv1d.weight", l.pleConv1d); !ok) {
            return ok;
        }
        const std::size_t histLen = static_cast<std::size_t>(c.pleConvKernel - 1) * c.pleNgramSize;
        l.pleHistLen = histLen;
        l.pleRingHead = 0;
        l.pleConvHistory.assign(histLen * static_cast<std::size_t>(c.hcCount) * c.hiddenDim, 0.0F);
        return { };
    }

    /// @brief Loads replicated HC mixer weights onto `devB` (`REQ-019-01`).
    template <typename Target>
    [[nodiscard]] static ApiVoid loadHcWeights(
        Compute::Backend& devB,
        const Gguf::ShardedModel& model,
        const std::string& pfx,
        const LayerWeights& hostNorms,
        Target& target)
    {
        if (!uploadF32VecOn(devB, hostNorms.hcAttnNorm, target.hcAttnNormDev)) {
            return std::unexpected(detail::runnerError("Failed to upload hc_attn_norm.weight", "upload_failed"));
        }
        target.hcAttnNormElems = hostNorms.hcAttnNorm.size();
        if (const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "hc_attn_down_inject.weight", target.hcAttnDownInject); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "hc_attn_up.weight", target.hcAttnUp); !ok) {
            return ok;
        }
        if (!uploadF32VecOn(devB, hostNorms.hcFfnNorm, target.hcFfnNormDev)) {
            return std::unexpected(detail::runnerError("Failed to upload hc_ffn_norm.weight", "upload_failed"));
        }
        target.hcFfnNormElems = hostNorms.hcFfnNorm.size();
        if (const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "hc_ffn_down_inject.weight", target.hcFfnDownInject); !ok) {
            return ok;
        }
        return uploadDeviceOn(devB, model, pfx + "hc_ffn_up.weight", target.hcFfnUp);
    }

    /// @brief Computes minimum GPU VRAM budget across all TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::pair<std::size_t, bool> computeMinTpGpuBudget(const Qwen4ExpModelRunner& runner) noexcept
    {
        std::size_t minGpuBudget = std::numeric_limits<std::size_t>::max();
        bool anyGpu = false;
        for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
            const Compute::Backend& b = *runner.m_devices[r].backend;
            const Compute::DeviceTopologyInfo topo = b.deviceTopology();
            if (b.info().kind == Compute::BackendKind::CpuReference || b.deviceGlobalMemBytes() == 0) {
                continue;
            }
            anyGpu = true;
            constexpr std::size_t reserve = 1024ULL * 1024ULL * 1024ULL;
            const std::size_t baseMem = (topo.freeMemBytes > 0) ? topo.freeMemBytes : b.deviceGlobalMemBytes();
            minGpuBudget = std::min(minGpuBudget, (baseMem > reserve) ? (baseMem - reserve) : 0);
        }
        return { minGpuBudget, anyGpu };
    }

    /// @brief Loads replicated output HC and row-sharded LM head across TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpOutputShards(Qwen4ExpModelRunner& runner, const TpShapes& sh, bool hasOutputWeight)
    {
        if (const ApiVoid ok = loadHostF32(*runner.m_model, "output_hc_norm.weight", runner.m_outputHcNorm); !ok) {
            return ok;
        }
        runner.m_outputHcNormElems = runner.m_outputHcNorm.size();
        runner.m_outputHcNormShards.assign(sh.tp, Compute::invalidBufferId);
        runner.m_outputHcDownShards.resize(sh.tp);
        runner.m_outputHcUpShards.resize(sh.tp);
        runner.m_lmHeadShards.resize(sh.tp);
        runner.m_lmHeadRowOffsets.resize(sh.tp);
        const std::string_view lmHeadName = hasOutputWeight ? "output.weight" : "token_embd.weight";
        const std::size_t baseVocab = runner.m_config.vocabSize / sh.tp;
        const std::size_t remVocab = runner.m_config.vocabSize % sh.tp;
        std::size_t vOff = 0;
        for (std::size_t r = 0; r < sh.tp; ++r) {
            Compute::Backend& devB = *runner.m_devices[r].backend;
            const std::size_t vCount = baseVocab + ((r < remVocab) ? 1 : 0);
            runner.m_lmHeadRowOffsets[r] = vOff;
            if (!uploadF32VecOn(devB, runner.m_outputHcNorm, runner.m_outputHcNormShards[r])) {
                return std::unexpected(detail::runnerError("Failed to upload TP output_hc_norm", "upload_failed"));
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, "output_hc_down.weight", runner.m_outputHcDownShards[r]); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, "output_hc_up.weight", runner.m_outputHcUpShards[r]); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadRowSliceOn(devB, *runner.m_model, lmHeadName, SliceRange { vOff, vCount }, runner.m_lmHeadShards[r]); !ok) {
                return ok;
            }
            vOff += vCount;
        }
        return { };
    }

    /// @brief Uploads sharded DeltaNet weights and allocates state buffers for one TP rank (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpDeltaNetShard(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        const std::string& pfx,
        std::size_t rank,
        LayerShard& target)
    {
        Compute::Backend& devB = *runner.m_devices[rank].backend;
        if (const ApiVoid ok = uploadDeltaNetQkvGateShardOn(runner, sh, pfx + "attn_qkv_gate.weight", rank, target.attnQkvGate); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeltaNetBetaAlphaShardOn(runner, sh, pfx + "ssm_beta_alpha.weight", rank, target.ssmBetaAlpha); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeltaNetConv1dShardOn(runner, sh, pfx + "ssm_conv1d.weight", rank, target.ssmConv1d); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeltaNetVecShardOn(runner, sh, pfx + "ssm_dt.bias", rank, target.ssmDtBias); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeltaNetVecShardOn(runner, sh, pfx + "ssm_a", rank, target.ssmA); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_norm.weight", target.ssmNorm, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeltaNetSsmOutShardOn(runner, sh, pfx + "ssm_out.weight", rank, target.ssmOut); !ok) {
            return ok;
        }
        const Qwen4ExpConfig& c = runner.m_config;
        if (!allocF32On(devB, sh.localConvDim * (c.ssmConvKernel - 1), target.convState)
            || !allocF32On(devB, sh.localSsmV * c.ssmStateSize * c.ssmStateSize, target.ssmState)) {
            return std::unexpected(detail::runnerError("Failed to allocate TP DeltaNet state buffers", "alloc_failed"));
        }
        return { };
    }

    /// @brief Uploads sharded full-attention weights, KV caches, and optional QSA for one TP rank (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpFullAttnShard(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        const std::string& pfx,
        std::size_t rank,
        LayerShard& target)
    {
        Compute::Backend& devB = *runner.m_devices[rank].backend;
        if (const ApiVoid ok = uploadRowSliceOn(devB, *runner.m_model, pfx + "attn_q.weight", SliceRange { rank * sh.localQDim * 2, sh.localQDim * 2 }, target.attnQ); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadRowSliceOn(devB, *runner.m_model, pfx + "attn_k.weight", SliceRange { rank * sh.localKvDim, sh.localKvDim }, target.attnK); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadRowSliceOn(devB, *runner.m_model, pfx + "attn_v.weight", SliceRange { rank * sh.localKvDim, sh.localKvDim }, target.attnV); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadColSliceOn(devB, *runner.m_model, pfx + "attn_output.weight", SliceRange { rank * sh.localQDim, sh.localQDim }, target.attnOutput); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_q_norm.weight", target.attnQNorm, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_k_norm.weight", target.attnKNorm, true); !ok) {
            return ok;
        }
        const std::expected<BufId, Compute::ErrorCode> kc = devB.allocate(runner.m_options.maxContextTokens * sh.localKvRowBytes);
        const std::expected<BufId, Compute::ErrorCode> vc = devB.allocate(runner.m_options.maxContextTokens * sh.localKvRowBytes);
        if (!kc || !vc) {
            return std::unexpected(detail::runnerError("Failed to allocate TP KV cache", "alloc_failed"));
        }
        target.kCache.value = kc->value;
        target.vCache.value = vc->value;
        return { };
    }

    /// @brief Uploads sharded shared-expert and optional routed MoE weights for one TP rank (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpMoeShard(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        const std::string& pfx,
        std::size_t rank,
        LayerWeights& layer,
        bool loadMoe)
    {
        Compute::Backend& devB = *runner.m_devices[rank].backend;
        LayerShard& target = layer.shards[rank];
        if (const ApiVoid ok = uploadRowSliceOn(devB, *runner.m_model, pfx + "ffn_gate_shexp.weight", SliceRange { rank * sh.localShFfn, sh.localShFfn }, target.gateShexp); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadRowSliceOn(devB, *runner.m_model, pfx + "ffn_up_shexp.weight", SliceRange { rank * sh.localShFfn, sh.localShFfn }, target.upShexp); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadColSliceOn(devB, *runner.m_model, pfx + "ffn_down_shexp.weight", SliceRange { rank * sh.localShFfn, sh.localShFfn }, target.downShexp); !ok) {
            return ok;
        }
        if (!loadMoe) {
            return { };
        }
        const std::optional<Gguf::TensorRef> gRef = runner.m_model->findTensor(pfx + "ffn_gate_exps.weight");
        const std::optional<Gguf::TensorRef> uRef = runner.m_model->findTensor(pfx + "ffn_up_exps.weight");
        const std::optional<Gguf::TensorRef> dRef = runner.m_model->findTensor(pfx + "ffn_down_exps.weight");
        if (!gRef || !uRef || !dRef) {
            return { };
        }
        if (const ApiVoid ok = uploadMoe3DRowShardOn(devB, *gRef, SliceRange { rank * sh.localFf, sh.localFf }, target.gateExpsDev); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadMoe3DRowShardOn(devB, *uRef, SliceRange { rank * sh.localFf, sh.localFf }, target.upExpsDev); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadMoe3DColShardOn(devB, *dRef, SliceRange { rank * sh.localFf, sh.localFf }, target.downExpsDev); !ok) {
            return ok;
        }
        if (!uploadF32VecOn(devB, layer.routerWeight, target.routerWeightDev.id)
            || !uploadF32VecOn(devB, layer.sharedGateWeight, target.sharedGateWeightDev.id)) {
            return std::unexpected(detail::runnerError("Failed to upload TP MoE router weights", "upload_failed"));
        }
        const Qwen4ExpConfig& c = runner.m_config;
        target.routerWeightDev = DeviceWeight { .id = target.routerWeightDev.id, .type = Gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
        target.sharedGateWeightDev = DeviceWeight { .id = target.sharedGateWeightDev.id, .type = Gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
        target.moeOnDevice = true;
        return { };
    }

    /// @brief Loads one trunk layer across all TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpLayer(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::uint32_t i,
        bool loadMoe)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::string pfx = "blk." + std::to_string(i) + ".";
        LayerWeights& l = runner.m_layers[i];
        l.deviceIdx = 0;
        l.isRecurrent = c.recurrentLayers[i];
        l.hasPle = c.pleLayers[i];
        l.shards.resize(sh.tp);
        if (const ApiVoid ok = loadHostLayerMeta(*runner.m_model, pfx, l); !ok) {
            return ok;
        }
        if (l.hasPle) {
            if (const ApiVoid ok = loadPleWeights(*runner.m_devices[0].backend, *runner.m_model, c, pfx, l); !ok) {
                return ok;
            }
        }
        const std::uint32_t layerCr = (i < c.indexerCompressRatios.size()) ? c.indexerCompressRatios[i] : c.indexerCompressRatio;
        for (std::size_t r = 0; r < sh.tp; ++r) {
            LayerShard& target = l.shards[r];
            target.deviceIdx = r;
            ++runner.m_perDeviceLayerCounts[r];
            if (const ApiVoid ok = loadHcWeights(*runner.m_devices[r].backend, *runner.m_model, pfx, l, target); !ok) {
                return ok;
            }
            const ApiVoid attn = l.isRecurrent ? loadTpDeltaNetShard(runner, sh, pfx, r, target) : loadTpFullAttnShard(runner, sh, pfx, r, target);
            if (!attn) {
                return attn;
            }
            if (!l.isRecurrent) {
                if (const ApiVoid qsa = loadQsaInto(runner, *runner.m_devices[r].backend, pfx, layerCr, target); !qsa) {
                    return qsa;
                }
                l.hasQsa = l.hasQsa || target.hasQsa;
            }
            if (const ApiVoid moe = loadTpMoeShard(runner, sh, pfx, r, l, loadMoe); !moe) {
                return moe;
            }
        }
        return { };
    }

    /// @brief Allocates core Hyper-Connection scratch buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocHcOnlyScratch(
        Compute::Backend& devB,
        const Qwen4ExpConfig& c,
        std::size_t hcDim,
        DeviceSlot& slot) noexcept
    {
        return allocF32On(devB, hcDim, slot.bufResHc)
            && allocF32On(devB, hcDim, slot.bufHcIn)
            && allocF32On(devB, c.hcLowRank + c.hcCount, slot.bufHcLo)
            && allocF32On(devB, hcDim, slot.bufHcGate)
            && allocF32On(devB, c.hiddenDim, slot.bufMixed)
            && allocF32On(devB, c.hiddenDim, slot.bufBlockOut);
    }

    /// @brief Allocates routed MoE scratch buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocMoeOnlyScratch(
        Compute::Backend& devB,
        const Qwen4ExpConfig& c,
        std::size_t localFf,
        DeviceSlot& slot) noexcept
    {
        return allocF32On(devB, c.expertCount, slot.bufRouterLogits)
            && allocF32On(devB, c.expertUsedCount, slot.bufExpWeights)
            && allocF32On(devB, 1, slot.bufShGateScalar)
            && allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * localFf, slot.bufMoeGate)
            && allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * localFf, slot.bufMoeUp)
            && allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * c.hiddenDim, slot.bufMoeOut);
    }

    /// @brief Allocates recurrent, attention, and shared-expert scratch buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocLayerScratch(
        Compute::Backend& devB,
        const TpShapes& sh,
        DeviceSlot& slot) noexcept
    {
        return allocF32On(devB, sh.localConvDim + sh.localValDim, slot.bufQkvGate)
            && allocF32On(devB, sh.localConvDim, slot.bufQkv)
            && allocF32On(devB, sh.localValDim, slot.bufZGate)
            && allocF32On(devB, sh.localSsmV * 2, slot.bufBetaAlpha)
            && allocF32On(devB, sh.localSsmV, slot.bufBetaRaw)
            && allocF32On(devB, sh.localSsmV, slot.bufAlphaRaw)
            && allocF32On(devB, sh.localConvDim, slot.bufConvOut)
            && allocF32On(devB, sh.localValDim, slot.bufGdnQ)
            && allocF32On(devB, sh.localValDim, slot.bufGdnK)
            && allocF32On(devB, sh.localValDim, slot.bufGdnV)
            && allocF32On(devB, sh.localSsmV, slot.bufDecay)
            && allocF32On(devB, sh.localSsmV, slot.bufBeta)
            && allocF32On(devB, sh.localValDim, slot.bufGdnOut)
            && allocF32On(devB, sh.localQDim * 2, slot.bufQFull)
            && allocF32On(devB, sh.localQDim, slot.bufQ)
            && allocF32On(devB, sh.localQDim, slot.bufQGate)
            && allocF32On(devB, sh.localKvDim, slot.bufK)
            && allocF32On(devB, sh.localKvDim, slot.bufV)
            && allocF32On(devB, sh.localQDim, slot.bufAttnOut)
            && allocF32On(devB, sh.localShFfn, slot.bufShGate)
            && allocF32On(devB, sh.localShFfn, slot.bufShUp);
    }

    /// @brief Allocates output logits and sampling index buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocOutputScratch(Compute::Backend& devB, std::size_t vocabRows, DeviceSlot& slot) noexcept
    {
        if (!allocF32On(devB, vocabRows, slot.bufLogits)
            || !allocF32On(devB, 1, slot.bufArgmaxVal)
            || !allocF32On(devB, 256, slot.bufTopKVals)) {
            return false;
        }
        const std::expected<BufId, Compute::ErrorCode> idxBuf = devB.allocate(sizeof(std::uint32_t));
        const std::expected<BufId, Compute::ErrorCode> topKIdsBuf = devB.allocate(256 * sizeof(std::uint32_t));
        if (!idxBuf || !topKIdsBuf) {
            return false;
        }
        slot.bufArgmaxIdx.value = idxBuf->value;
        slot.bufTopKIds.value = topKIdsBuf->value;
        return true;
    }

    /// @brief Allocates MTP scratch buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocMtpScratch(Compute::Backend& devB, const Qwen4ExpConfig& c, std::size_t hcDim, DeviceSlot& slot) noexcept
    {
        return allocF32On(devB, hcDim, slot.bufMtpLastHidden)
            && allocF32On(devB, hcDim, slot.bufMtpChainHidden)
            && allocF32On(devB, Qwen4ExpModelRunner::kMaxSpecBatch * hcDim, slot.bufMtpBatchH)
            && allocF32On(devB, c.hiddenDim, slot.bufMtpENorm)
            && allocF32On(devB, hcDim * 2, slot.bufMtpEhIn);
    }

    /// @brief Allocates QSA scratch buffers on active devices (`REQ-019-01`).
    [[nodiscard]] static ApiVoid allocQsaScratchAll(Qwen4ExpModelRunner& runner) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        if (!runner.m_qsaActive || c.indexerHeadCount == 0 || c.indexerKeyLength == 0 || c.indexerCompressRatio == 0 || c.indexerTopK == 0) {
            return { };
        }
        const std::size_t idxDim = c.indexerKeyLength;
        const std::size_t topPools = c.indexerTopK / c.indexerCompressRatio;
        const std::size_t maxSel = topPools * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
        for (std::size_t d = 0; d < runner.m_devices.size(); ++d) {
            if (runner.m_perDeviceLayerCounts[d] == 0) {
                continue;
            }
            DeviceSlot& slot = runner.m_devices[d];
            Compute::Backend& devB = *slot.backend;
            if (!allocF32On(devB, idxDim, slot.bufIdxKRaw) || !allocF32On(devB, static_cast<std::size_t>(c.indexerHeadCount) * idxDim, slot.bufIdxQ)) {
                return std::unexpected(detail::runnerError("Failed to allocate QSA scratch buffers", "alloc_failed"));
            }
            const std::expected<BufId, Compute::ErrorCode> si = devB.allocate(maxSel * sizeof(std::uint32_t));
            const std::expected<BufId, Compute::ErrorCode> sc = devB.allocate(sizeof(std::uint32_t));
            if (!si || !sc) {
                return std::unexpected(detail::runnerError("Failed to allocate QSA index scratch buffers", "alloc_failed"));
            }
            slot.bufQsaSelIdx.value = si->value;
            slot.bufQsaSelCnt.value = sc->value;
        }
        return { };
    }

    /// @brief Resizes host single-token staging vectors (`REQ-019-01`).
    static void resizeHostBuffers(Qwen4ExpModelRunner& runner, std::size_t hcDim, std::size_t pleTotalDim, bool hasAnyPle)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        runner.m_hResHc.resize(hcDim);
        runner.m_hXn.resize(hcDim);
        runner.m_hLoInject.resize(c.hcLowRank + c.hcCount);
        runner.m_hGate.resize(hcDim);
        runner.m_hMixed.resize(c.hiddenDim);
        runner.m_hBlockOut.resize(c.hiddenDim);
        runner.m_hInject.resize(c.hcCount);
        runner.m_hRouterLogits.resize(c.expertCount);
        runner.m_hMoeOut.resize(c.hiddenDim);
        runner.m_hShOut.resize(c.hiddenDim);
        if (hasAnyPle && pleTotalDim > 0) {
            runner.m_hPleEmb.resize(pleTotalDim);
            runner.m_hPleKey.resize(hcDim);
            runner.m_hPleVal.resize(c.hiddenDim);
            runner.m_hPleQNorm.resize(hcDim);
            runner.m_hPleGated.resize(hcDim);
            runner.m_hPleConvIn.resize(hcDim);
        }
        runner.m_hExpOut.assign(c.expertUsedCount, std::vector<float>(c.hiddenDim));
        runner.m_hExpInter.assign(c.expertUsedCount, std::vector<float>(c.expertFfnDim));
    }

    /// @brief Checks whether native MTP tensors exist for `mtpPfx` (`REQ-019-01`).
    [[nodiscard]] static bool hasMtpTensors(const Gguf::ShardedModel& model, const Qwen4ExpConfig& c, const Qwen4ExpRunnerOptions& opts, const std::string& mtpPfx) noexcept
    {
        return opts.enableMtp && opts.dflashModelPath.empty() && c.numMtpLayers >= 1
            && model.findTensor(mtpPfx + "nextn.enorm.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hnorm.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.eh_proj.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hc_head_norm.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hc_head_down.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hc_head_up.weight").has_value()
            && model.findTensor(mtpPfx + "attn_q.weight").has_value()
            && model.findTensor(mtpPfx + "ffn_gate_exps.weight").has_value();
    }

    /// @brief Loads native Qwen4 MTP block sharded across TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpMtp(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::size_t perRankUsed,
        const std::pair<std::size_t, bool>& gpuBudget)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::string mtpPfx = "blk." + std::to_string(c.numLayers) + ".";
        if (!hasMtpTensors(*runner.m_model, c, runner.m_options, mtpPfx) || !hasSupportedMoeRefs(*runner.m_model, mtpPfx)) {
            return { };
        }
        const Gguf::TensorRef gRef = *runner.m_model->findTensor(mtpPfx + "ffn_gate_exps.weight");
        const Gguf::TensorRef uRef = *runner.m_model->findTensor(mtpPfx + "ffn_up_exps.weight");
        const Gguf::TensorRef dRef = *runner.m_model->findTensor(mtpPfx + "ffn_down_exps.weight");
        const std::size_t mtpShardMoe = (gRef.data.size() + uRef.data.size() + dRef.data.size()) / sh.tp;
        if (gpuBudget.second && perRankUsed + mtpShardMoe > gpuBudget.first) {
            return { };
        }
        MtpBlock mtp;
        std::vector<float> eNormHost;
        std::vector<float> hNormHost;
        std::vector<float> hcHeadNormHost;
        if (const ApiVoid ok = loadHostF32(*runner.m_model, mtpPfx + "nextn.enorm.weight", eNormHost); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(*runner.m_model, mtpPfx + "nextn.hnorm.weight", hNormHost); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(*runner.m_model, mtpPfx + "nextn.hc_head_norm.weight", hcHeadNormHost); !ok) {
            return ok;
        }
        mtp.eNormElems = eNormHost.size();
        mtp.hNormElems = hNormHost.size();
        mtp.hcHeadNormElems = hcHeadNormHost.size();
        mtp.eNormShards.assign(sh.tp, Compute::invalidBufferId);
        mtp.hNormShards.assign(sh.tp, Compute::invalidBufferId);
        mtp.ehProjShards.resize(sh.tp);
        mtp.hcHeadNormShards.assign(sh.tp, Compute::invalidBufferId);
        mtp.hcHeadDownShards.resize(sh.tp);
        mtp.hcHeadUpShards.resize(sh.tp);
        mtp.layer.shards.resize(sh.tp);
        if (const ApiVoid ok = loadHostLayerMeta(*runner.m_model, mtpPfx, mtp.layer); !ok) {
            return ok;
        }
        for (std::size_t r = 0; r < sh.tp; ++r) {
            Compute::Backend& devB = *runner.m_devices[r].backend;
            if (!uploadF32VecOn(devB, eNormHost, mtp.eNormShards[r])
                || !uploadF32VecOn(devB, hNormHost, mtp.hNormShards[r])
                || !uploadF32VecOn(devB, hcHeadNormHost, mtp.hcHeadNormShards[r])) {
                return std::unexpected(detail::runnerError("Failed to upload TP MTP norm weights", "upload_failed"));
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, mtpPfx + "nextn.eh_proj.weight", mtp.ehProjShards[r]); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, mtpPfx + "nextn.hc_head_down.weight", mtp.hcHeadDownShards[r]); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, mtpPfx + "nextn.hc_head_up.weight", mtp.hcHeadUpShards[r]); !ok) {
                return ok;
            }
            mtp.layer.shards[r].deviceIdx = r;
            if (const ApiVoid ok = loadHcWeights(devB, *runner.m_model, mtpPfx, mtp.layer, mtp.layer.shards[r]); !ok) {
                return ok;
            }
            if (const ApiVoid ok = loadTpFullAttnShard(runner, sh, mtpPfx, r, mtp.layer.shards[r]); !ok) {
                return ok;
            }
            if (const ApiVoid ok = loadTpMoeShard(runner, sh, mtpPfx, r, mtp.layer, true); !ok) {
                return ok;
            }
            if (!allocMtpScratch(devB, c, sh.hcDim, runner.m_devices[r])) {
                return std::unexpected(detail::runnerError("Failed to allocate TP MTP scratch buffers", "alloc_failed"));
            }
        }
        runner.m_mtp = std::move(mtp);
        runner.m_mtpActive = true;
        return { };
    }

    /// @brief Spawns persistent spin-yield workers for TP ranks `1..N-1` (`REQ-008`, `REQ-019-01`).
    static void spawnTpWorkers(Qwen4ExpModelRunner& runner, std::size_t tp)
    {
        runner.m_tpWorkers.reserve(tp - 1);
        for (std::size_t r = 1; r < tp; ++r) {
            runner.m_tpWorkers.emplace_back([raw = &runner, r]() {
                std::uint64_t seen = 0;
                while (true) {
                    while (!raw->m_tpStop.load(std::memory_order_acquire)
                        && raw->m_tpGen.load(std::memory_order_acquire) == seen) {
                        std::this_thread::yield();
                    }
                    if (raw->m_tpStop.load(std::memory_order_acquire)) {
                        return;
                    }
                    seen = raw->m_tpGen.load(std::memory_order_acquire);
                    raw->m_tpResults[r] = (*raw->m_tpTask)(r);
                    raw->m_tpPending.fetch_sub(1, std::memory_order_release);
                }
            });
        }
    }

    /// @brief Allocates TP scratch buffers and resizes TP host staging arrays (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid allocAllTpScratch(Qwen4ExpModelRunner& runner, const TpShapes& sh)
    {
        for (std::size_t r = 0; r < sh.tp; ++r) {
            DeviceSlot& slot = runner.m_devices[r];
            Compute::Backend& devB = *slot.backend;
            if (!allocHcOnlyScratch(devB, runner.m_config, sh.hcDim, slot)
                || !allocMoeOnlyScratch(devB, runner.m_config, sh.localFf, slot)
                || !allocLayerScratch(devB, sh, slot)
                || !allocOutputScratch(devB, runner.m_lmHeadShards[r].rows, slot)) {
                return std::unexpected(detail::runnerError("Failed to allocate TP device scratch buffers", "alloc_failed"));
            }
            const std::expected<BufId, Compute::ErrorCode> expIdsBuf = devB.allocate(static_cast<std::size_t>(runner.m_config.expertUsedCount) * sizeof(std::uint32_t));
            if (!expIdsBuf) {
                return std::unexpected(detail::runnerError("Failed to allocate TP expert index buffer", "alloc_failed"));
            }
            slot.bufExpIds.value = expIdsBuf->value;
            if (r == 0 && sh.hasAnyPle && sh.pleTotalDim > 0) {
                if (!allocF32On(devB, sh.pleTotalDim, slot.bufPleEmb) || !allocF32On(devB, sh.hcDim, slot.bufPleKey) || !allocF32On(devB, runner.m_config.hiddenDim, slot.bufPleVal)) {
                    return std::unexpected(detail::runnerError("Failed to allocate TP PLE scratch buffers", "alloc_failed"));
                }
            }
        }
        if (const ApiVoid qsa = allocQsaScratchAll(runner); !qsa) {
            return qsa;
        }
        resizeHostBuffers(runner, sh.hcDim, sh.pleTotalDim, sh.hasAnyPle);
        runner.m_hTpPartials.assign(sh.tp, std::vector<float>(runner.m_config.hiddenDim));
        runner.m_hTpPartialsF16.assign(sh.tp, std::vector<std::uint16_t>(runner.m_config.hiddenDim));
        runner.m_tpResults.assign(sh.tp, ApiVoid { });
        return { };
    }

    /// @brief Completes tensor-parallel initialization (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid initializeTensorParallel(
        Qwen4ExpModelRunner& runner,
        const LayerFootprints& fp,
        bool hasOutputWeight)
    {
        if (!runner.m_options.dflashModelPath.empty()) {
            return std::unexpected(detail::runnerError("DFlash2 is not supported in tensor-parallel mode", "unsupported_mode"));
        }
        const std::expected<TpShapes, herald::types::APIError> sh = validateTpShapes(runner.m_config, runner.m_options, runner.m_devices.size());
        if (!sh) {
            return std::unexpected(sh.error());
        }
        runner.m_tensorParallel = true;
        runner.m_tpSize = sh->tp;
        runner.m_tpLocalQHeads = sh->localQHeads;
        runner.m_tpLocalKVHeads = sh->localKVHeads;
        runner.m_tpLocalSsmG = sh->localSsmG;
        runner.m_tpLocalSsmV = sh->localSsmV;
        runner.m_tpLocalExpFfn = sh->localFf;
        runner.m_tpLocalShFfn = sh->localShFfn;
        runner.m_outputDeviceIdx = 0;
        if (const ApiVoid ok = bindHost(*runner.m_model, "token_embd.weight", runner.m_tokEmbd); !ok) {
            return ok;
        }
        if (sh->hasAnyPle) {
            if (const ApiVoid ok = bindHost(*runner.m_model, "per_layer_token_embd.weight", runner.m_pleTable); !ok) {
                return ok;
            }
        }
        if (const ApiVoid ok = loadTpOutputShards(runner, *sh, hasOutputWeight); !ok) {
            return ok;
        }
        const std::pair<std::size_t, bool> gpuBudget = computeMinTpGpuBudget(runner);
        std::size_t perRankUsed = fp.outputBytes;
        for (const std::size_t d : fp.denseBytes) {
            perRankUsed += d;
        }
        const std::size_t targetMoe = runner.m_options.gpuMoeLayers.has_value()
            ? std::min<std::size_t>(*runner.m_options.gpuMoeLayers, runner.m_config.numLayers)
            : (gpuBudget.second ? runner.m_config.numLayers : 0);
        runner.m_layers.resize(runner.m_config.numLayers);
        for (std::uint32_t i = 0; i < runner.m_config.numLayers; ++i) {
            const std::size_t shardMoeNeed = fp.moeBytes[i] / sh->tp;
            const bool loadMoe = fp.moeSupported[i] && runner.m_gpuMoeLayerCount < targetMoe
                && (!gpuBudget.second || runner.m_options.gpuMoeLayers.has_value() || perRankUsed + shardMoeNeed <= gpuBudget.first);
            if (const ApiVoid ok = loadTpLayer(runner, *sh, i, loadMoe); !ok) {
                return ok;
            }
            if (loadMoe) {
                ++runner.m_gpuMoeLayerCount;
                perRankUsed += shardMoeNeed;
            }
        }
        if (const ApiVoid sc = allocAllTpScratch(runner, *sh); !sc) {
            return sc;
        }
        if (const ApiVoid mtp = loadTpMtp(runner, *sh, perRankUsed, gpuBudget); !mtp) {
            return mtp;
        }
        spawnTpWorkers(runner, sh->tp);
        return { };
    }

    /// @brief Computes free-VRAM budgets per device for PP placement (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::vector<std::size_t> computePpDeviceBudgets(
        const Qwen4ExpModelRunner& runner,
        std::size_t& totalBudget)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t numDevices = runner.m_devices.size();
        std::vector<std::size_t> budget(numDevices, 0);
        totalBudget = 0;
        const std::size_t estKvBytes = Compute::kvCacheRowBytes(runner.m_options.kvCacheType, static_cast<std::size_t>(c.numKVHeads) * c.headDim)
            * std::min<std::size_t>(runner.m_options.maxContextTokens, 8192) * 2ULL;
        std::size_t qsaLayers = 0;
        for (const bool rec : c.recurrentLayers) {
            qsaLayers += rec ? 0 : 1;
        }
        const std::size_t estKvState = qsaLayers * estKvBytes + (c.numLayers - qsaLayers) * (2ULL * 1024ULL * 1024ULL);
        for (std::size_t d = 0; d < numDevices; ++d) {
            const Compute::Backend& b = *runner.m_devices[d].backend;
            const std::size_t totalGlobalMem = b.deviceGlobalMemBytes();
            if (b.info().kind == Compute::BackendKind::CpuReference || totalGlobalMem == 0) {
                continue;
            }
            const Compute::DeviceTopologyInfo topo = b.deviceTopology();
            const std::size_t dispOff = (d == 0 && numDevices > 1) ? (2600ULL * 1024ULL * 1024ULL) : 0ULL;
            const std::size_t baseFree = (topo.freeMemBytes > 0) ? topo.freeMemBytes : ((totalGlobalMem > dispOff) ? (totalGlobalMem - dispOff) : 0ULL);
            const std::size_t reserve = (estKvState / numDevices) + (1024ULL * 1024ULL * 1024ULL);
            budget[d] = (baseFree > reserve) ? (baseFree - reserve) : 0;
            totalBudget += budget[d];
        }
        return budget;
    }

    /// @brief Loads host token/PLE tables and output-device LM head (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpOutputWeights(Qwen4ExpModelRunner& runner, const ModelDims& dims)
    {
        if (const ApiVoid ok = bindHost(*runner.m_model, "token_embd.weight", runner.m_tokEmbd); !ok) {
            return ok;
        }
        Compute::Backend& outB = *runner.m_devices[runner.m_outputDeviceIdx].backend;
        if (const ApiVoid ok = loadHostF32(*runner.m_model, "output_hc_norm.weight", runner.m_outputHcNorm); !ok) {
            return ok;
        }
        if (!uploadF32VecOn(outB, runner.m_outputHcNorm, runner.m_outputHcNormDev)) {
            return std::unexpected(detail::runnerError("Failed to upload output_hc_norm.weight", "upload_failed"));
        }
        runner.m_outputHcNormElems = runner.m_outputHcNorm.size();
        if (const ApiVoid ok = uploadDeviceOn(outB, *runner.m_model, "output_hc_down.weight", runner.m_outputHcDown); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(outB, *runner.m_model, "output_hc_up.weight", runner.m_outputHcUp); !ok) {
            return ok;
        }
        const std::string_view lmHeadName = dims.hasOutputWeight ? "output.weight" : "token_embd.weight";
        if (const ApiVoid ok = uploadDeviceOn(outB, *runner.m_model, lmHeadName, runner.m_lmHead); !ok) {
            return ok;
        }
        return dims.hasAnyPle ? bindHost(*runner.m_model, "per_layer_token_embd.weight", runner.m_pleTable) : ApiVoid { };
    }

    /// @brief Uploads PP recurrent or full-attention weights and caches (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpLayerAttn(
        Qwen4ExpModelRunner& runner,
        Compute::Backend& devB,
        const ModelDims& dims,
        const std::string& pfx,
        LayerWeights& l)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        if (l.isRecurrent) {
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_qkv_gate.weight", l.attnQkvGate); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_beta_alpha.weight", l.ssmBetaAlpha); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_conv1d.weight", l.ssmConv1d, true); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_dt.bias", l.ssmDtBias, true); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_a", l.ssmA, true); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_norm.weight", l.ssmNorm, true); !ok) {
                return ok;
            }
            if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_out.weight", l.ssmOut); !ok) {
                return ok;
            }
            if (!allocF32On(devB, dims.convDim * (c.ssmConvKernel - 1), l.convState)
                || !allocF32On(devB, static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize, l.ssmState)) {
                return std::unexpected(detail::runnerError("Failed to allocate DeltaNet state buffers", "alloc_failed"));
            }
            return { };
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_q.weight", l.attnQ); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_k.weight", l.attnK); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_v.weight", l.attnV); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_output.weight", l.attnOutput); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_q_norm.weight", l.attnQNorm, true); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_k_norm.weight", l.attnKNorm, true); !ok) {
            return ok;
        }
        const std::size_t growStep = std::max<std::size_t>(1, runner.m_options.kvGrowStep);
        const std::size_t initKvCap = runner.m_options.kvGrow ? std::min<std::size_t>(runner.m_options.maxContextTokens, growStep) : runner.m_options.maxContextTokens;
        const std::expected<BufId, Compute::ErrorCode> kc = devB.allocate(initKvCap * dims.kvRowBytes);
        const std::expected<BufId, Compute::ErrorCode> vc = devB.allocate(initKvCap * dims.kvRowBytes);
        if (!kc || !vc) {
            return std::unexpected(detail::runnerError("Failed to allocate KV cache", "alloc_failed"));
        }
        l.kCache.value = kc->value;
        l.vCache.value = vc->value;
        l.kvCapacity = initKvCap;
        l.kvInHost = false;
        return { };
    }

    /// @brief Releases an optional `expected<BufferId, ErrorCode>` if valid (`REQ-019-01`).
    static void releaseOptBuf(Compute::Backend& devB, const std::expected<BufId, Compute::ErrorCode>& buf) noexcept
    {
        if (buf) {
            detail::releaseComputeBufferId(devB, *buf);
        }
    }

    /// @brief Uploads MoE triplet and router weights into already-allocated buffers (`REQ-019-01`).
    [[nodiscard]] static bool uploadMoeTriplet(
        Compute::Backend& devB,
        const std::array<BufId, 3>& ids,
        const std::array<std::span<const std::byte>, 3>& datas,
        LayerWeights& l) noexcept
    {
        return devB.upload(ids[0], datas[0]) && devB.upload(ids[1], datas[1]) && devB.upload(ids[2], datas[2])
            && uploadF32VecOn(devB, l.routerWeight, l.routerWeightDev.id)
            && uploadF32VecOn(devB, l.sharedGateWeight, l.sharedGateWeightDev.id);
    }

    /// @brief Finalizes `LayerWeights` MoE descriptors after successful upload (`REQ-019-01`).
    static void commitMoeDescriptors(LayerWeights& l, const Qwen4ExpConfig& c, const std::array<BufId, 3>& ids, bool pinned) noexcept
    {
        l.gateExpsDev.value = ids[0].value;
        l.upExpsDev.value = ids[1].value;
        l.downExpsDev.value = ids[2].value;
        if (pinned) {
            l.gateExpsHost.value = ids[0].value;
            l.upExpsHost.value = ids[1].value;
            l.downExpsHost.value = ids[2].value;
        }
        l.vramExpertCount = pinned ? 0 : c.expertCount;
        l.coldExpertCount = pinned ? c.expertCount : 0;
        l.routerWeightDev = DeviceWeight { .id = l.routerWeightDev.id, .type = Gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
        l.sharedGateWeightDev = DeviceWeight { .id = l.sharedGateWeightDev.id, .type = Gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
        l.moeOnDevice = true;
    }

    /// @brief Attempts to upload MoE tensors into `PinnedHostZeroCopy` RAM (`REQ-008`, `REQ-019-01`).
    static void tryLoadPinnedMoe(
        Compute::Backend& devB,
        const Gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const std::string& pfx,
        LayerWeights& l)
    {
        if (devB.info().kind == Compute::BackendKind::CpuReference || !hasSupportedMoeRefs(model, pfx)) {
            return;
        }
        const Gguf::TensorRef gRef = *model.findTensor(pfx + "ffn_gate_exps.weight");
        const Gguf::TensorRef uRef = *model.findTensor(pfx + "ffn_up_exps.weight");
        const Gguf::TensorRef dRef = *model.findTensor(pfx + "ffn_down_exps.weight");
        const std::expected<BufId, Compute::ErrorCode> gId = devB.allocateTiered(gRef.data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
        const std::expected<BufId, Compute::ErrorCode> uId = devB.allocateTiered(uRef.data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
        const std::expected<BufId, Compute::ErrorCode> dId = devB.allocateTiered(dRef.data.size(), Compute::MemoryTier::PinnedHostZeroCopy, true);
        std::vector<std::int32_t> remapHost(c.expertCount, 0);
        for (std::uint32_t e = 0; e < c.expertCount; ++e) {
            remapHost[e] = -static_cast<std::int32_t>(e) - 1;
        }
        const std::expected<BufId, Compute::ErrorCode> rmId = devB.allocate(remapHost.size() * sizeof(std::int32_t));
        const bool uploaded = gId && uId && dId && rmId
            && devB.upload(*rmId, std::as_bytes(std::span(remapHost)))
            && uploadMoeTriplet(devB, { *gId, *uId, *dId }, { gRef.data, uRef.data, dRef.data }, l);
        if (uploaded) {
            l.expertRemapDev.value = rmId->value;
            commitMoeDescriptors(l, c, { *gId, *uId, *dId }, true);
            return;
        }
        releaseOptBuf(devB, gId);
        releaseOptBuf(devB, uId);
        releaseOptBuf(devB, dId);
        releaseOptBuf(devB, rmId);
        freeBuf(devB, l.routerWeightDev.id);
        freeBuf(devB, l.sharedGateWeightDev.id);
    }

    /// @brief Uploads PP routed MoE tensors into `DeviceLocal` VRAM (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid tryLoadDeviceMoe(
        Compute::Backend& devB,
        const Gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const std::string& pfx,
        LayerWeights& l,
        bool explicitMoeCount)
    {
        if (!hasSupportedMoeRefs(model, pfx)) {
            return { };
        }
        const Gguf::TensorRef gRef = *model.findTensor(pfx + "ffn_gate_exps.weight");
        const Gguf::TensorRef uRef = *model.findTensor(pfx + "ffn_up_exps.weight");
        const Gguf::TensorRef dRef = *model.findTensor(pfx + "ffn_down_exps.weight");
        const std::expected<BufId, Compute::ErrorCode> gId = devB.allocate(gRef.data.size());
        const std::expected<BufId, Compute::ErrorCode> uId = devB.allocate(uRef.data.size());
        const std::expected<BufId, Compute::ErrorCode> dId = devB.allocate(dRef.data.size());
        if (gId && uId && dId && devB.upload(*gId, gRef.data) && devB.upload(*uId, uRef.data) && devB.upload(*dId, dRef.data)
            && uploadF32VecOn(devB, l.routerWeight, l.routerWeightDev.id)
            && uploadF32VecOn(devB, l.sharedGateWeight, l.sharedGateWeightDev.id)) {
            l.gateExpsDev.value = gId->value;
            l.upExpsDev.value = uId->value;
            l.downExpsDev.value = dId->value;
            l.routerWeightDev = DeviceWeight { .id = l.routerWeightDev.id, .type = Gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
            l.sharedGateWeightDev = DeviceWeight { .id = l.sharedGateWeightDev.id, .type = Gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
            l.vramExpertCount = c.expertCount;
            l.coldExpertCount = 0;
            l.moeOnDevice = true;
            return { };
        }
        if (gId) {
            detail::releaseComputeBufferId(devB, *gId);
        }
        if (uId) {
            detail::releaseComputeBufferId(devB, *uId);
        }
        if (dId) {
            detail::releaseComputeBufferId(devB, *dId);
        }
        freeBuf(devB, l.routerWeightDev.id);
        freeBuf(devB, l.sharedGateWeightDev.id);
        if (!explicitMoeCount) {
            return { };
        }
        return std::unexpected(detail::runnerError("Failed to allocate or upload GPU MoE layer tensors", "alloc_failed"));
    }

    /// @brief Loads shared-expert weights onto `devB` (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadSharedExpertWeights(Compute::Backend& devB, const Gguf::ShardedModel& model, const std::string& pfx, LayerWeights& l)
    {
        if (const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "ffn_gate_shexp.weight", l.gateShexp); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "ffn_up_shexp.weight", l.upShexp); !ok) {
            return ok;
        }
        return uploadDeviceOn(devB, model, pfx + "ffn_down_shexp.weight", l.downShexp);
    }

    /// @brief Loads one PP trunk layer (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpLayer(
        Qwen4ExpModelRunner& runner,
        const ModelDims& dims,
        std::uint32_t i,
        const PipelineLayerPlan& plan,
        std::vector<bool>& deviceHasPle)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::string pfx = "blk." + std::to_string(i) + ".";
        LayerWeights& l = runner.m_layers[i];
        l.deviceIdx = plan.layerDevice[i];
        l.isRecurrent = c.recurrentLayers[i];
        l.hasPle = c.pleLayers[i];
        if (l.hasPle) {
            deviceHasPle[l.deviceIdx] = true;
        }
        ++runner.m_perDeviceLayerCounts[l.deviceIdx];
        Compute::Backend& devB = *runner.m_devices[l.deviceIdx].backend;
        if (const ApiVoid ok = loadHostLayerMeta(*runner.m_model, pfx, l); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHcWeights(devB, *runner.m_model, pfx, l, l); !ok) {
            return ok;
        }
        if (l.hasPle) {
            if (const ApiVoid ok = loadPleWeights(devB, *runner.m_model, c, pfx, l); !ok) {
                return ok;
            }
            if (!uploadF32VecOn(devB, l.pleNormKey, l.pleNormKeyDev)
                || !uploadF32VecOn(devB, l.pleNormQuery, l.pleNormQueryDev)
                || !uploadF32VecOn(devB, l.pleNormConv, l.pleNormConvDev)
                || !uploadF32VecOn(devB, l.pleConv1d, l.pleConv1dDev)
                || !uploadF32VecOn(devB, l.pleConvHistory, l.pleConvRingDev)) {
                return std::unexpected(detail::runnerError("Failed to upload on-device PLE tensors", "upload_failed"));
            }
            l.pleRingOnDevice = true;
        }
        if (const ApiVoid ok = loadPpLayerAttn(runner, devB, dims, pfx, l); !ok) {
            return ok;
        }
        if (!l.isRecurrent) {
            const std::uint32_t layerCr = (i < c.indexerCompressRatios.size()) ? c.indexerCompressRatios[i] : c.indexerCompressRatio;
            if (const ApiVoid qsa = loadQsaInto(runner, devB, pfx, layerCr, l); !qsa) {
                return qsa;
            }
        }
        if (const ApiVoid ok = loadSharedExpertWeights(devB, *runner.m_model, pfx, l); !ok) {
            return ok;
        }
        if (plan.wantMoeOnDevice[i]) {
            if (const ApiVoid m = tryLoadDeviceMoe(devB, *runner.m_model, c, pfx, l, runner.m_options.gpuMoeLayers.has_value()); !m) {
                return m;
            }
            if (l.moeOnDevice) {
                ++runner.m_gpuMoeLayerCount;
            }
        } else {
            tryLoadPinnedMoe(devB, *runner.m_model, c, pfx, l);
        }
        return { };
    }

    /// @brief Allocates PP scratch buffers on all active devices (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid allocPpDeviceScratch(
        Qwen4ExpModelRunner& runner,
        const ModelDims& dims,
        const std::vector<bool>& deviceHasPle) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const TpShapes ppSh { .tp = 1, .localQHeads = c.numQHeads, .localKVHeads = c.numKVHeads, .localSsmG = c.ssmGroupCount, .localSsmV = c.ssmTimeStepRank, .ssmRatio = 0, .localFf = c.expertFfnDim, .localShFfn = c.sharedExpertFfnDim, .localQDim = dims.qDim, .localKvDim = dims.kvDim, .localKeyDim = 0, .localValDim = dims.valDim, .localConvDim = dims.convDim, .localKvRowBytes = dims.kvRowBytes, .hcDim = dims.hcDim, .pleTotalDim = dims.pleTotalDim, .hasAnyPle = dims.hasAnyPle };
        for (std::size_t d = 0; d < runner.m_devices.size(); ++d) {
            const bool isOut = (d == runner.m_outputDeviceIdx);
            if (runner.m_perDeviceLayerCounts[d] == 0 && !isOut) {
                continue;
            }
            DeviceSlot& slot = runner.m_devices[d];
            Compute::Backend& devB = *slot.backend;
            if (!allocHcOnlyScratch(devB, c, dims.hcDim, slot)) {
                return std::unexpected(detail::runnerError("Failed to allocate device HC scratch buffers", "alloc_failed"));
            }
            if (runner.m_perDeviceLayerCounts[d] > 0) {
                if (!allocMoeOnlyScratch(devB, c, c.expertFfnDim, slot) || !allocLayerScratch(devB, ppSh, slot)) {
                    return std::unexpected(detail::runnerError("Failed to allocate device layer scratch buffers", "alloc_failed"));
                }
                const std::expected<BufId, Compute::ErrorCode> expIdsBuf = devB.allocate(static_cast<std::size_t>(c.expertUsedCount) * sizeof(std::uint32_t));
                if (!expIdsBuf) {
                    return std::unexpected(detail::runnerError("Failed to allocate expert index buffer", "alloc_failed"));
                }
                slot.bufExpIds.value = expIdsBuf->value;
                if (deviceHasPle[d] && dims.pleTotalDim > 0) {
                    if (!allocF32On(devB, dims.pleTotalDim, slot.bufPleEmb) || !allocF32On(devB, dims.hcDim, slot.bufPleKey)
                        || !allocF32On(devB, c.hiddenDim, slot.bufPleVal) || !allocF32On(devB, dims.hcDim, slot.bufPleGated)
                        || !allocF32On(devB, dims.hcDim, slot.bufPleConvIn)) {
                        return std::unexpected(detail::runnerError("Failed to allocate PLE scratch buffers", "alloc_failed"));
                    }
                }
            }
            if (isOut && !allocOutputScratch(devB, c.vocabSize, slot)) {
                return std::unexpected(detail::runnerError("Failed to allocate output logit buffers", "alloc_failed"));
            }
        }
        return { };
    }

    /// @brief Loads native Qwen4 MTP (`blk.40`) on the PP output device (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpMtp(Qwen4ExpModelRunner& runner, const ModelDims& dims)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::string mtpPfx = "blk." + std::to_string(c.numLayers) + ".";
        if (!hasMtpTensors(*runner.m_model, c, runner.m_options, mtpPfx)) {
            return { };
        }
        Compute::Backend& outB = *runner.m_devices[runner.m_outputDeviceIdx].backend;
        MtpBlock mtp;
        std::vector<float> eNormHost;
        std::vector<float> hNormHost;
        std::vector<float> hcHeadNormHost;
        if (const ApiVoid ok = loadHostF32(*runner.m_model, mtpPfx + "nextn.enorm.weight", eNormHost); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(*runner.m_model, mtpPfx + "nextn.hnorm.weight", hNormHost); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHostF32(*runner.m_model, mtpPfx + "nextn.hc_head_norm.weight", hcHeadNormHost); !ok) {
            return ok;
        }
        mtp.eNormElems = eNormHost.size();
        mtp.hNormElems = hNormHost.size();
        mtp.hcHeadNormElems = hcHeadNormHost.size();
        if (!uploadF32VecOn(outB, eNormHost, mtp.eNormDev) || !uploadF32VecOn(outB, hNormHost, mtp.hNormDev) || !uploadF32VecOn(outB, hcHeadNormHost, mtp.hcHeadNormDev)) {
            return std::unexpected(detail::runnerError("Failed to upload MTP norm weights", "upload_failed"));
        }
        if (const ApiVoid ok = uploadDeviceOn(outB, *runner.m_model, mtpPfx + "nextn.eh_proj.weight", mtp.ehProj); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(outB, *runner.m_model, mtpPfx + "nextn.hc_head_down.weight", mtp.hcHeadDown); !ok) {
            return ok;
        }
        if (const ApiVoid ok = uploadDeviceOn(outB, *runner.m_model, mtpPfx + "nextn.hc_head_up.weight", mtp.hcHeadUp); !ok) {
            return ok;
        }
        mtp.layer.deviceIdx = runner.m_outputDeviceIdx;
        if (const ApiVoid ok = loadHostLayerMeta(*runner.m_model, mtpPfx, mtp.layer); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadHcWeights(outB, *runner.m_model, mtpPfx, mtp.layer, mtp.layer); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadPpLayerAttn(runner, outB, dims, mtpPfx, mtp.layer); !ok) {
            return ok;
        }
        if (const ApiVoid ok = loadSharedExpertWeights(outB, *runner.m_model, mtpPfx, mtp.layer); !ok) {
            return ok;
        }
        (void)tryLoadDeviceMoe(outB, *runner.m_model, c, mtpPfx, mtp.layer, false);
        if (!mtp.layer.moeOnDevice) {
            tryLoadPinnedMoe(outB, *runner.m_model, c, mtpPfx, mtp.layer);
        }
        if (!allocMtpScratch(outB, c, dims.hcDim, runner.m_devices[runner.m_outputDeviceIdx])) {
            return std::unexpected(detail::runnerError("Failed to allocate MTP scratch buffers", "alloc_failed"));
        }
        runner.m_mtp = std::move(mtp);
        runner.m_mtpActive = true;
        return { };
    }

    /// @brief Releases TP output shards on all ranks (`REQ-019-01`).
    static void releaseTpOutputShards(Qwen4ExpModelRunner& runner) noexcept
    {
        for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
            if (!runner.m_devices[r].backend) {
                continue;
            }
            Compute::Backend& b = *runner.m_devices[r].backend;
            if (r < runner.m_outputHcNormShards.size()) {
                freeBuf(b, runner.m_outputHcNormShards[r]);
            }
            if (r < runner.m_outputHcDownShards.size()) {
                freeBuf(b, runner.m_outputHcDownShards[r].id);
            }
            if (r < runner.m_outputHcUpShards.size()) {
                freeBuf(b, runner.m_outputHcUpShards[r].id);
            }
            if (r < runner.m_lmHeadShards.size()) {
                freeBuf(b, runner.m_lmHeadShards[r].id);
            }
        }
    }

    /// @brief Releases TP output shards and per-layer shard buffers (`REQ-019-01`).
    static void releaseTpResources(Qwen4ExpModelRunner& runner) noexcept
    {
        releaseTpOutputShards(runner);
        for (LayerWeights& l : runner.m_layers) {
            if (!runner.m_devices.empty() && runner.m_devices[0].backend) {
                freeBuf(*runner.m_devices[0].backend, l.pleKey.id);
                freeBuf(*runner.m_devices[0].backend, l.pleValue.id);
            }
            for (LayerShard& sh : l.shards) {
                if (sh.deviceIdx < runner.m_devices.size() && runner.m_devices[sh.deviceIdx].backend) {
                    releaseShardHcAndAttn(*runner.m_devices[sh.deviceIdx].backend, sh);
                    releaseShardQsaAndMoe(*runner.m_devices[sh.deviceIdx].backend, sh);
                }
            }
        }
    }

    /// @brief Optionally loads the RadixArk DFlash2 parallel drafter (`REQ-021-02`).
    [[nodiscard]] static ApiVoid loadDflashDrafter(Qwen4ExpModelRunner& runner)
    {
        if (runner.m_options.dflashModelPath.empty()) {
            return { };
        }
        std::expected<std::unique_ptr<DFlash2Drafter>, herald::types::APIError> dflash = DFlash2Drafter::loadFromFile(
            runner.m_options.dflashModelPath,
            runner.m_devices[runner.m_outputDeviceIdx].backend);
        if (!dflash) {
            return std::unexpected(dflash.error());
        }
        const DFlash2Config& dc = (*dflash)->config();
        if (dc.hiddenDim != runner.m_config.hiddenDim || dc.targetLayers.empty()) {
            return std::unexpected(detail::runnerError("Invalid DFlash2 configuration for target model", "invalid_dflash_config"));
        }
        runner.m_dflashLayerSlot.assign(runner.m_config.numLayers, -1);
        for (std::size_t slotIdx = 0; slotIdx < dc.targetLayers.size(); ++slotIdx) {
            const std::uint32_t tl = dc.targetLayers[slotIdx];
            if (tl >= runner.m_config.numLayers) {
                return std::unexpected(detail::runnerError("DFlash2 target_layer index out of range", "invalid_dflash_config"));
            }
            runner.m_dflashLayerSlot[tl] = static_cast<int>(slotIdx);
        }
        runner.m_dflash = std::move(*dflash);
        return { };
    }

    /// @brief Validates backend list, context limit, and parses model config + tokenizer (`REQ-019-01`).
    [[nodiscard]] static ApiConfig validateAndParseInputs(
        const Gguf::ShardedModel& model,
        const std::vector<std::shared_ptr<Compute::Backend>>& backends,
        const Qwen4ExpRunnerOptions& options,
        std::optional<Tokenizer::BpeTokenizer>& outTok)
    {
        if (backends.empty() || options.maxContextTokens == 0) {
            return std::unexpected(detail::runnerError("Invalid backend list or maxContextTokens", "invalid_options"));
        }
        for (const std::shared_ptr<Compute::Backend>& b : backends) {
            if (!b) {
                return std::unexpected(detail::runnerError("Compute backend is null", "null_backend"));
            }
        }
        ApiConfig cfg = parseConfig(model.primaryMetadata());
        if (!cfg) {
            return std::unexpected(cfg.error());
        }
        const std::expected<Tokenizer::BpeTokenizer, Tokenizer::ErrorCode> tok = Tokenizer::BpeTokenizer::fromGguf(model.primaryMetadata());
        if (!tok) {
            return std::unexpected(detail::runnerError(std::string(Tokenizer::describeError(tok.error())), "tokenizer_load_failed"));
        }
        const std::optional<Gguf::TensorRef> embRef = model.findTensor("token_embd.weight");
        if (!embRef || embRef->info->dimensionCount != 2) {
            return std::unexpected(detail::runnerError("Missing or invalid token_embd.weight", "missing_tensor"));
        }
        cfg->vocabSize = static_cast<std::uint32_t>(embRef->info->dimensions[1]);
        outTok.emplace(std::move(*tok));
        return cfg;
    }

    /// @brief Derives model dimensions for initialization (`REQ-019-01`).
    [[nodiscard]] static ModelDims computeModelDims(
        const Qwen4ExpConfig& c,
        const Gguf::ShardedModel& model,
        Compute::KvCacheType kvType) noexcept
    {
        const std::size_t valDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
        return ModelDims {
            .hcDim = static_cast<std::size_t>(c.hcCount) * c.hiddenDim,
            .convDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim,
            .valDim = valDim,
            .qDim = static_cast<std::size_t>(c.numQHeads) * c.headDim,
            .kvDim = kvDim,
            .kvRowBytes = Compute::kvCacheRowBytes(kvType, kvDim),
            .pleTotalDim = c.pleHeadOffsets.size() * c.pleEmbedDim,
            .hasAnyPle = std::any_of(c.pleLayers.begin(), c.pleLayers.end(), [](bool v) { return v; }),
            .hasOutputWeight = model.findTensor("output.weight").has_value()
        };
    }

    /// @brief Completes pipeline-parallel initialization (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid initializePipelineParallel(
        Qwen4ExpModelRunner& runner,
        const ModelDims& dims,
        const LayerFootprints& fp)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        std::size_t totalBudget = 0;
        const std::vector<std::size_t> budget = computePpDeviceBudgets(runner, totalBudget);
        const std::size_t targetMoe = runner.m_options.gpuMoeLayers.has_value()
            ? std::min<std::size_t>(*runner.m_options.gpuMoeLayers, c.numLayers)
            : ((totalBudget > 0) ? c.numLayers : 0);
        const PipelineLayerPlan plan = planPipelineLayerPlacement(PipelinePlacementInput {
            budget, fp.denseBytes, fp.moeBytes, &fp.moeSupported, fp.outputBytes, targetMoe, runner.m_options.gpuMoeLayers.has_value() });
        runner.m_outputDeviceIdx = plan.outputDeviceIdx;
        if (const ApiVoid out = loadPpOutputWeights(runner, dims); !out) {
            return out;
        }
        std::vector<bool> deviceHasPle(runner.m_devices.size(), false);
        runner.m_layers.resize(c.numLayers);
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            if (const ApiVoid lr = loadPpLayer(runner, dims, i, plan, deviceHasPle); !lr) {
                return lr;
            }
        }
        if (const ApiVoid sc = allocPpDeviceScratch(runner, dims, deviceHasPle); !sc) {
            return sc;
        }
        if (const ApiVoid mtp = loadPpMtp(runner, dims); !mtp) {
            return mtp;
        }
        if (const ApiVoid df = loadDflashDrafter(runner); !df) {
            return df;
        }
        if (const ApiVoid qsa = allocQsaScratchAll(runner); !qsa) {
            return qsa;
        }
        resizeHostBuffers(runner, dims.hcDim, dims.pleTotalDim, dims.hasAnyPle);
        return { };
    }
};
/// @endcond

Qwen4ExpModelRunner::Qwen4ExpModelRunner(PassKey key, Qwen4ExpInitArgs args)
    : m_model { std::move(args.model) }
    , m_tokenizer { std::move(args.tokenizer) }
    , m_config { std::move(args.config) }
    , m_options { args.options }
    , m_admission { args.options.maxConcurrent, args.options.maxQueued, args.options.queueTimeoutMs }
    , m_rng { args.options.seed.value_or(0x484552414C443451ULL) }
    , m_expertPool { detail::resolveMoeThreads(args.options.moeThreads) }
{
    (void)key;
    m_devices.reserve(args.backends.size());
    for (std::shared_ptr<Compute::Backend>& b : args.backends) {
        DeviceSlot slot;
        slot.backend = std::move(b);
        m_devices.push_back(std::move(slot));
    }
    m_perDeviceLayerCounts.assign(m_devices.size(), 0);
}

void Qwen4ExpModelRunner::releaseBuffers() noexcept
{
    m_admission.shutdown();
    m_tpStop.store(true, std::memory_order_release);
    for (std::thread& t : m_tpWorkers) {
        if (t.joinable()) {
            t.join();
        }
    }
    if (m_tensorParallel) {
        RunnerInitOps::releaseTpResources(*this);
    } else if (m_outputDeviceIdx < m_devices.size() && m_devices[m_outputDeviceIdx].backend) {
        Compute::Backend& outB = *m_devices[m_outputDeviceIdx].backend;
        RunnerInitOps::freeBuf(outB, m_outputHcNormDev);
        RunnerInitOps::freeBuf(outB, m_outputHcDown.id);
        RunnerInitOps::freeBuf(outB, m_outputHcUp.id);
        RunnerInitOps::freeBuf(outB, m_lmHead.id);
    }
    for (LayerWeights& l : m_layers) {
        if (l.deviceIdx < m_devices.size() && m_devices[l.deviceIdx].backend) {
            RunnerInitOps::releaseLayerHcAndAttn(*m_devices[l.deviceIdx].backend, l);
            RunnerInitOps::releaseLayerQsaAndMoe(*m_devices[l.deviceIdx].backend, l);
        }
    }
    RunnerInitOps::releaseMtpBlock(*this);
    m_dflash.reset();
    for (DeviceSlot& d : m_devices) {
        if (d.backend) {
            RunnerInitOps::releaseDeviceCoreScratch(*d.backend, d);
            RunnerInitOps::releaseDeviceBatchScratch(*d.backend, d);
            RunnerInitOps::releaseDeviceAuxScratch(*d.backend, d);
        }
    }
}

ApiRunner Qwen4ExpModelRunner::initialize(
    std::unique_ptr<Gguf::ShardedModel> model,
    std::vector<std::shared_ptr<Compute::Backend>> backends,
    Qwen4ExpRunnerOptions options)
{
    std::optional<Tokenizer::BpeTokenizer> tok;
    ApiConfig cfg = RunnerInitOps::validateAndParseInputs(*model, backends, options, tok);
    if (!cfg) {
        return std::unexpected(cfg.error());
    }
    std::unique_ptr<Qwen4ExpModelRunner> runner = std::make_unique<Qwen4ExpModelRunner>(PassKey { }, Qwen4ExpInitArgs { std::move(model), std::move(*tok), std::move(backends), std::move(*cfg), options });
    const RunnerInitOps::ModelDims dims = RunnerInitOps::computeModelDims(runner->m_config, *runner->m_model, options.kvCacheType);
    if (dims.kvRowBytes == 0) {
        return std::unexpected(detail::runnerError("Invalid KV cache type", "invalid_kv_cache_type"));
    }
    const RunnerInitOps::LayerFootprints fp = RunnerInitOps::measureLayerFootprints(*runner->m_model, runner->m_config, dims, options.maxContextTokens);
    if (options.tensorParallel && runner->m_devices.size() >= 2) {
        const ApiVoid tp = RunnerInitOps::initializeTensorParallel(*runner, fp, dims.hasOutputWeight);
        return tp ? ApiRunner { std::move(runner) } : std::unexpected(tp.error());
    }
    const ApiVoid pp = RunnerInitOps::initializePipelineParallel(*runner, dims, fp);
    return pp ? ApiRunner { std::move(runner) } : std::unexpected(pp.error());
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

} // namespace herald::runner
