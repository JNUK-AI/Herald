// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
#include "gguf/Quant.hpp"
#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <sys/mman.h>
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
        return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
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
        if ((totalWeight == 0) || (weight == 0) || (amount == 0)) {
            return 0;
        }
        if (weight >= totalWeight) {
            return amount;
        }
        const long double ratio  = static_cast<long double>(weight) / static_cast<long double>(totalWeight);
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

    void releaseComputeBuffer(compute::Backend& backend, compute::BufferId& id) noexcept
    {
        herald::runner::releaseComputeBuffer(backend, id);
    }

    void releaseComputeBufferId(compute::Backend& backend, compute::BufferId id) noexcept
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
            float sumSq            = 0.0F;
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

    using ApiVoid   = std::expected<void, herald::types::APIError>;
    using ApiBuf    = std::expected<compute::BufferId, herald::types::APIError>;
    using ApiSpan   = std::expected<std::span<const std::byte>, herald::types::APIError>;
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
    [[nodiscard]] bool dequantizeFloatRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        if (type == gguf::TensorType::F32) {
            std::memcpy(out, src, count * sizeof(float));
            return true;
        }
        if ((type != gguf::TensorType::F16) && (type != gguf::TensorType::BF16)) {
            return false;
        }
        for (std::size_t i = 0; i < count; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + i * 2, sizeof(bits));
            out[i] = (type == gguf::TensorType::F16) ? gguf::fp16ToFloat32(bits) : gguf::bf16ToFloat32(bits);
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
    /// @brief Dequantizes sub-4-bit `IQ*` row bytes into `out` (`REQ-019-01`, `GGUF-003`).
    [[nodiscard]] bool dequantizeSub4IqRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        switch (type) {
        case gguf::TensorType::IQ2_XXS:
            dequantizeBlocks<gguf::BlockIQ2XXS, gguf::superBlockElements>(src, count, gguf::iq2XxsBlockBytes, out, gguf::dequantizeIQ2XXS);
            return true;
        case gguf::TensorType::IQ2_XS:
            dequantizeBlocks<gguf::BlockIQ2XS, gguf::superBlockElements>(src, count, gguf::iq2XsBlockBytes, out, gguf::dequantizeIQ2XS);
            return true;
        case gguf::TensorType::IQ2_S:
            dequantizeBlocks<gguf::BlockIQ2S, gguf::superBlockElements>(src, count, gguf::iq2SBlockBytes, out, gguf::dequantizeIQ2S);
            return true;
        case gguf::TensorType::IQ3_XXS:
            dequantizeBlocks<gguf::BlockIQ3XXS, gguf::superBlockElements>(src, count, gguf::iq3XxsBlockBytes, out, gguf::dequantizeIQ3XXS);
            return true;
        case gguf::TensorType::IQ3_S:
            dequantizeBlocks<gguf::BlockIQ3S, gguf::superBlockElements>(src, count, gguf::iq3SBlockBytes, out, gguf::dequantizeIQ3S);
            return true;
        case gguf::TensorType::IQ1_M:
            dequantizeBlocks<gguf::BlockIQ1M, gguf::superBlockElements>(src, count, gguf::iq1MBlockBytes, out, gguf::dequantizeIQ1M);
            return true;
        default:
            return false;
        }
    }

    [[nodiscard]] bool dequantizeQuantRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        switch (type) {
        case gguf::TensorType::Q8_0:
            dequantizeBlocks<gguf::BlockQ80, gguf::q80BlockElements>(src, count, gguf::q80BlockBytes, out, gguf::dequantizeQ80);
            return true;
        case gguf::TensorType::IQ4_NL:
            dequantizeBlocks<gguf::BlockIQ4NL, gguf::iq4NlBlockElements>(src, count, gguf::iq4NlBlockBytes, out, gguf::dequantizeIQ4NL);
            return true;
        case gguf::TensorType::IQ4_XS:
            dequantizeBlocks<gguf::BlockIQ4XS, gguf::iq4XsBlockElements>(src, count, gguf::iq4XsBlockBytes, out, gguf::dequantizeIQ4XS);
            return true;
        case gguf::TensorType::Q4_K:
            dequantizeBlocks<gguf::BlockQ4K, gguf::superBlockElements>(src, count, gguf::q4KBlockBytes, out, gguf::dequantizeQ4K);
            return true;
        case gguf::TensorType::Q5_K:
            dequantizeBlocks<gguf::BlockQ5K, gguf::superBlockElements>(src, count, gguf::q5KBlockBytes, out, gguf::dequantizeQ5K);
            return true;
        case gguf::TensorType::Q6_K:
            dequantizeBlocks<gguf::BlockQ6K, gguf::superBlockElements>(src, count, gguf::q6KBlockBytes, out, gguf::dequantizeQ6K);
            return true;
        default:
            return dequantizeSub4IqRow(src, type, count, out);
        }
    }

} // namespace

namespace detail {

    [[nodiscard]] bool dequantizeRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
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
    [[nodiscard]] bool loadU64OrI64Array(const gguf::FileView& view, std::string_view key, std::vector<std::uint64_t>& dst)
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
    void parseIndexerConfig(const gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.indexerHeadCount                   = view.getUInt32("qwen4exp.attention.indexer.head_count").value_or(0U);
        cfg.indexerKeyLength                   = view.getUInt32("qwen4exp.attention.indexer.key_length").value_or(0U);
        cfg.indexerTopK                        = view.getUInt32("qwen4exp.attention.indexer.top_k").value_or(0U);
        const std::vector<std::int32_t>* crI32 = view.getInt32Array("qwen4exp.attention.compress_ratios");
        if ((crI32 != nullptr) && !crI32->empty()) {
            cfg.indexerCompressRatios.reserve(crI32->size());
            for (const std::int32_t v : *crI32) {
                const std::uint32_t u = (v > 0) ? static_cast<std::uint32_t>(v) : 0U;
                cfg.indexerCompressRatios.push_back(u);
                if ((u > 0) && (cfg.indexerCompressRatio == 0)) {
                    cfg.indexerCompressRatio = u;
                }
            }
            return;
        }
        const std::vector<std::uint32_t>* crU32 = view.getUInt32Array("qwen4exp.attention.compress_ratios");
        if ((crU32 == nullptr) || crU32->empty()) {
            return;
        }
        cfg.indexerCompressRatios = *crU32;
        for (const std::uint32_t u : *crU32) {
            if ((u > 0) && (cfg.indexerCompressRatio == 0)) {
                cfg.indexerCompressRatio = u;
            }
        }
    }

    /// @brief Populates per-layer recurrent flags (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @param[in,out] cfg Target configuration struct.
    /// @throws std::bad_alloc if resizing fails.
    void parseRecurrentLayers(const gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.recurrentLayers.assign(cfg.numLayers, false);
        const std::vector<bool>* recArr = view.getBoolArray("qwen4exp.attention.recurrent_layers");
        if ((recArr != nullptr) && (recArr->size() >= cfg.numLayers)) {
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
    [[nodiscard]] bool parsePleIndices(const gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.pleLayers.assign(cfg.numLayers, false);
        bool hasAnyPle                             = false;
        const std::vector<std::int32_t>* pleIdxI32 = view.getInt32Array("qwen4exp.ple.layers");
        if ((pleIdxI32 != nullptr) && !pleIdxI32->empty()) {
            for (const std::int32_t il : *pleIdxI32) {
                if ((il >= 0) && (static_cast<std::uint32_t>(il) < cfg.numLayers)) {
                    cfg.pleLayers[static_cast<std::size_t>(il)] = true;
                    hasAnyPle                                   = true;
                }
            }
            return hasAnyPle;
        }
        const std::vector<std::uint32_t>* pleIdxU32 = view.getUInt32Array("qwen4exp.ple.layers");
        if ((pleIdxU32 == nullptr) || pleIdxU32->empty()) {
            return false;
        }
        for (const std::uint32_t il : *pleIdxU32) {
            if (il < cfg.numLayers) {
                cfg.pleLayers[il] = true;
                hasAnyPle         = true;
            }
        }
        return hasAnyPle;
    }

    /// @brief Parses and validates PLE n-gram metadata (`REQ-019-01`).
    /// @brief Returns `true` when all PLE metadata arrays and head sizes are valid (`REQ-019-01`).
    [[nodiscard]] bool isValidPleConfig(const Qwen4ExpConfig& cfg) noexcept
    {
        if ((cfg.pleNgramSize < 2U) || (cfg.pleConvKernel < 1U) || (cfg.pleHeadsPerNgram < 1U) || (cfg.pleEmbedDim < 1U)) {
            return false;
        }
        const std::size_t expectedHeads = static_cast<std::size_t>(cfg.pleNgramSize - 1U) * cfg.pleHeadsPerNgram;
        if ((cfg.pleMultipliers.size() < cfg.pleNgramSize) || (cfg.pleHeadOffsets.size() < expectedHeads) || (cfg.pleHeadVocabSizes.size() < expectedHeads)) {
            return false;
        }
        return std::all_of(cfg.pleHeadVocabSizes.begin(), cfg.pleHeadVocabSizes.begin() + static_cast<std::ptrdiff_t>(expectedHeads), [](std::uint64_t sz) noexcept {
            return sz != 0U;
        });
    }

    /// @param[in] view GGUF metadata view.
    /// @param[in,out] cfg Target configuration struct.
    /// @return Empty expected on success, or `500` `APIError`.
    /// @throws std::bad_alloc if vector allocations fail.
    [[nodiscard]] ApiVoid parsePleMetadata(const gguf::FileView& view, Qwen4ExpConfig& cfg)
    {
        cfg.pleNgramSize     = view.getUInt32("qwen4exp.ple.ngram_size").value_or(3U);
        cfg.pleHeadsPerNgram = view.getUInt32("qwen4exp.ple.heads_per_ngram").value_or(8U);
        cfg.pleConvKernel    = view.getUInt32("qwen4exp.ple.conv_kernel").value_or(4U);
        cfg.pleEmbedDim      = view.getUInt32("qwen4exp.embedding_length_per_layer_input").value_or(128U);
        cfg.pleEosTokenId    = view.getUInt32("qwen4exp.ple.eos_token_id").value_or(0U);
        const bool loaded    = loadU64OrI64Array(view, "qwen4exp.ple.layer_multipliers", cfg.pleMultipliers)
            && loadU64OrI64Array(view, "qwen4exp.ple.head_offsets", cfg.pleHeadOffsets)
            && loadU64OrI64Array(view, "qwen4exp.ple.head_vocab_sizes", cfg.pleHeadVocabSizes);
        if (!loaded || !isValidPleConfig(cfg)) {
            return std::unexpected(detail::runnerError("Invalid qwen4exp PLE metadata", "invalid_metadata"));
        }
        return { };
    }

    /// @brief Reads an optional `uint32_t` metadata key into `out` (`REQ-019-01`).
    [[nodiscard]] bool readRequiredU32(const gguf::FileView& view, std::string_view key, std::uint32_t& out) noexcept
    {
        const std::optional<std::uint32_t> val = view.getUInt32(key);
        if (!val.has_value()) {
            return false;
        }
        out = *val;
        return true;
    }

    /// @brief Populates optional scalar defaults for `Qwen4ExpConfig` (`REQ-019-01`).
    void populateOptionalCoreFields(const gguf::FileView& view, Qwen4ExpConfig& cfg) noexcept
    {
        cfg.ropeDim            = view.getUInt32("qwen4exp.rope.dimension_count").value_or(cfg.headDim);
        cfg.ropeFreqBase       = view.getFloat32("qwen4exp.rope.freq_base").value_or(10000000.0F);
        cfg.rmsEps             = view.getFloat32("qwen4exp.attention.layer_norm_rms_epsilon").value_or(1e-6F);
        cfg.ssmConvKernel      = view.getUInt32("qwen4exp.ssm.conv_kernel").value_or(4U);
        cfg.ssmStateSize       = view.getUInt32("qwen4exp.ssm.state_size").value_or(128U);
        cfg.ssmGroupCount      = view.getUInt32("qwen4exp.ssm.group_count").value_or(16U);
        cfg.ssmTimeStepRank    = view.getUInt32("qwen4exp.ssm.time_step_rank").value_or(32U);
        cfg.ssmInnerSize       = view.getUInt32("qwen4exp.ssm.inner_size").value_or(4096U);
        cfg.sharedExpertFfnDim = view.getUInt32("qwen4exp.expert_shared_feed_forward_length").value_or(cfg.expertFfnDim);
        cfg.contextLength      = view.getUInt32("qwen4exp.context_length").value_or(2048U);
    }

    /// @brief Parses core scalar `qwen4exp.*` metadata keys (`REQ-019-01`).
    /// @param[in] view GGUF metadata view.
    /// @return Populated `Qwen4ExpConfig`, or `500` `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] ApiConfig parseCoreConfig(const gguf::FileView& view) noexcept
    {
        Qwen4ExpConfig cfg;
        std::uint32_t blockCount = 0;
        cfg.numMtpLayers         = view.getUInt32("qwen4exp.nextn_predict_layers").value_or(0U);
        const std::array<std::pair<std::string_view, std::uint32_t*>, 10> reqKeys { {
            { "qwen4exp.block_count", &blockCount },
            { "qwen4exp.embedding_length", &cfg.hiddenDim },
            { "qwen4exp.hyper_connection.count", &cfg.hcCount },
            { "qwen4exp.hyper_connection.low_rank", &cfg.hcLowRank },
            { "qwen4exp.attention.head_count", &cfg.numQHeads },
            { "qwen4exp.attention.head_count_kv", &cfg.numKVHeads },
            { "qwen4exp.attention.key_length", &cfg.headDim },
            { "qwen4exp.expert_count", &cfg.expertCount },
            { "qwen4exp.expert_used_count", &cfg.expertUsedCount },
            { "qwen4exp.expert_feed_forward_length", &cfg.expertFfnDim },
        } };
        for (const std::pair<std::string_view, std::uint32_t*>& entry : reqKeys) {
            if (!readRequiredU32(view, entry.first, *entry.second)) {
                return std::unexpected(detail::runnerError("Missing required qwen4exp metadata keys", "invalid_metadata"));
            }
        }
        if ((blockCount <= cfg.numMtpLayers) || (cfg.hcCount <= 1) || (cfg.expertUsedCount == 0) || (cfg.expertUsedCount > cfg.expertCount)) {
            return std::unexpected(detail::runnerError("Invalid qwen4exp dimension metadata", "invalid_metadata"));
        }
        cfg.numLayers = blockCount - cfg.numMtpLayers;
        populateOptionalCoreFields(view, cfg);
        return cfg;
    }

    /// @brief Parses `qwen4exp.*` metadata hyperparameters from shard 0 (`REQ-019-01`).
    /// @param[in] view Primary `gguf::FileView`.
    /// @return Populated `Qwen4ExpConfig`, or `500` `APIError`.
    /// @throws std::bad_alloc if vector copies fail.
    [[nodiscard]] ApiConfig parseConfig(const gguf::FileView& view)
    {
        const std::optional<std::string_view> arch = view.getString("general.architecture");
        if (!arch || (*arch != "qwen4exp")) {
            return std::unexpected(detail::runnerError("Expected general.architecture == 'qwen4exp'", "invalid_architecture"));
        }
        ApiConfig cfg = parseCoreConfig(view);
        if (!cfg) {
            return std::unexpected(cfg.error());
        }
        parseIndexerConfig(view, *cfg);
        parseRecurrentLayers(view, *cfg);
        if (parsePleIndices(view, *cfg)) {
            const ApiVoid ple = parsePleMetadata(view, *cfg);
            if (!ple) {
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
        plan.outputDeviceIdx                  = 0;
        std::size_t used                      = input.outputBytes;
        for (const std::size_t d : input.denseBytes) {
            used += d;
        }
        std::size_t moeCount = 0;
        for (std::size_t i = 0; (i < input.denseBytes.size()) && (moeCount < input.targetGpuMoeLayers); ++i) {
            if (!moeSupported[i]) {
                continue;
            }
            if (!input.explicitMoeCount && (input.deviceBudgets[0] > 0) && (used + input.moeBytes[i] > input.deviceBudgets[0])) {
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
        const std::size_t numDevices          = input.deviceBudgets.size();
        const std::size_t numLayers           = input.denseBytes.size();
        const std::vector<bool>& moeSupported = *input.moeSupported;
        for (std::size_t i = 0; i < numLayers; ++i) {
            plan.layerDevice[i] = (i * numDevices) / numLayers;
            if ((i < input.targetGpuMoeLayers) && (moeSupported[i])) {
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
        const std::size_t numDevices          = input.deviceBudgets.size();
        const std::vector<bool>& moeSupported = *input.moeSupported;
        std::vector<std::size_t> effBudget(input.deviceBudgets.begin(), input.deviceBudgets.end());
        const std::size_t lastIdx = numDevices - 1;
        effBudget[lastIdx]        = (effBudget[lastIdx] > input.outputBytes) ? (effBudget[lastIdx] - input.outputBytes) : 0;
        std::size_t effTotal      = 0;
        for (const std::size_t b : effBudget) {
            effTotal += b;
        }
        effTotal = std::max<std::size_t>(effTotal, 1);
        std::vector<std::size_t> used(numDevices, 0);
        std::size_t curDev = 0;
        for (std::size_t i = 0; i < input.denseBytes.size(); ++i) {
            const bool loadMoe     = ((i < input.targetGpuMoeLayers) && (moeSupported[i]));
            const std::size_t need = input.denseBytes[i] + (loadMoe ? input.moeBytes[i] : 0);
            while ((curDev + 1 < numDevices) && (used[curDev] > 0)
                && ((used[curDev] + need > effBudget[curDev])
                    || (used[curDev] + (need / 2) > detail::proportionalShare(effBudget[curDev], effTotal, totalLayerBytes)))) {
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
        const std::size_t numDevices          = input.deviceBudgets.size();
        const std::vector<bool>& moeSupported = *input.moeSupported;
        std::vector<std::size_t> used(numDevices, 0);
        std::size_t curDev = 0;
        for (std::size_t i = 0; i < input.denseBytes.size(); ++i) {
            while ((curDev + 1 < numDevices) && (used[curDev] > 0)
                && (used[curDev] + input.denseBytes[i] > detail::proportionalShare(input.deviceBudgets[curDev], totalBudget, totalDense))) {
                ++curDev;
            }
            plan.layerDevice[i] = curDev;
            used[curDev] += input.denseBytes[i];
        }
        plan.outputDeviceIdx = plan.layerDevice.back();
        used[plan.outputDeviceIdx] += input.outputBytes;
        std::size_t moeCount = 0;
        for (std::size_t i = 0; (i < input.denseBytes.size()) && (moeCount < input.targetGpuMoeLayers); ++i) {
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
    const std::size_t numLayers  = input.denseBytes.size();
    if ((numDevices == 0) || (numLayers == 0)) {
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
    std::size_t totalDense                = input.outputBytes;
    std::size_t totalTargetMoe            = 0;
    for (std::size_t i = 0; i < numLayers; ++i) {
        totalDense += input.denseBytes[i];
        if ((i < input.targetGpuMoeLayers) && (moeSupported[i])) {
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

compute::MemoryTier selectKvCacheTier(
    bool kvStreaming,
    bool isCpuBackend,
    std::size_t freeVramBytes,
    std::size_t tempPeakLayerKvBytes,
    std::size_t safetyReserveBytes) noexcept
{
    // REQ-008, REQ-019-01: Keep KV caches in DeviceLocal GDDR6 whenever CPU execution is active,
    // streaming overflow is disabled, free-VRAM telemetry is unavailable (0), or the temporary
    // peak fits in VRAM while preserving safetyReserveBytes headroom.
    if (isCpuBackend || !kvStreaming || (freeVramBytes == 0)) {
        return compute::MemoryTier::DeviceLocal;
    }
    if ((tempPeakLayerKvBytes <= freeVramBytes) && ((freeVramBytes - tempPeakLayerKvBytes) >= safetyReserveBytes)) {
        return compute::MemoryTier::DeviceLocal;
    }
    return compute::MemoryTier::PinnedHostZeroCopy;
}

PleIoMode resolvePleIoMode(
    PleIoMode requested,
    bool isZfs,
    std::size_t pleBytes,
    std::size_t effectiveMemAvailableBytes) noexcept
{
    if (requested != PleIoMode::Auto) {
        return requested;
    }
    if (!isZfs) {
        return PleIoMode::Mmap;
    }
    if (effectiveMemAvailableBytes == 0U) {
        return PleIoMode::Pread;
    }
    const bool fitsRam = (pleBytes <= effectiveMemAvailableBytes) && ((effectiveMemAvailableBytes - pleBytes) >= kPleMmapHeadroomBytes);
    return fitsRam ? PleIoMode::Ram : PleIoMode::Pread;
}

bool shouldUseZfsPlePread(
    PleIoMode mode,
    bool isZfs,
    std::size_t pleBytes,
    std::size_t hostMemAvailableBytes) noexcept
{
    return resolvePleIoMode(mode, isZfs, pleBytes, hostMemAvailableBytes) == PleIoMode::Pread;
}

bool shouldUseAutoTensorParallel(
    std::span<const compute::DeviceTopologyInfo> topologies,
    bool hasDflash) noexcept
{
    (void)hasDflash;
    if (topologies.size() < 2U) {
        return false;
    }
    std::size_t minFree = std::numeric_limits<std::size_t>::max();
    std::size_t maxFree = 0U;
    for (const compute::DeviceTopologyInfo& topo : topologies) {
        if ((topo.estPcieBandwidthGBps > 0.0) && (topo.estPcieBandwidthGBps < 12.0)) {
            return false;
        }
        if (topo.freeMemBytes > 0U) {
            minFree = std::min(minFree, topo.freeMemBytes);
            maxFree = std::max(maxFree, topo.freeMemBytes);
        }
    }
    if ((maxFree > 0U) && (minFree < maxFree)) {
        return static_cast<double>(minFree) >= (0.88 * static_cast<double>(maxFree));
    }
    return true;
}

namespace {

    /// @brief Parses a single integer key-value line from `/proc/meminfo` or `arcstats` (`REQ-019-02`).
    /// @param[in] line Input line text.
    /// @param[in] prefix Key prefix to match.
    /// @param[out] outVal Parsed unsigned value.
    /// @return `true` when matched and parsed successfully.
    /// @throws None (noexcept).
    [[nodiscard]] bool parseLeadingUint(std::string_view line, std::string_view prefix, std::size_t& outVal) noexcept
    {
        if (!line.starts_with(prefix)) {
            return false;
        }
        std::string_view rest = line.substr(prefix.size());
        while (!rest.empty() && ((rest.front() == ' ') || (rest.front() == '\t'))) {
            rest.remove_prefix(1U);
        }
        const std::from_chars_result res = std::from_chars(rest.data(), rest.data() + rest.size(), outVal);
        return res.ec == std::errc { };
    }

    /// @brief Queries reclaimable OpenZFS ARC bytes (`max(0, size - c_min)`) (`REQ-019-02`).
    /// @return Reclaimable ARC bytes, or `0` if unavailable.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t queryReclaimableZfsArcBytes() noexcept
    {
        std::ifstream arcstats("/proc/spl/kstat/zfs/arcstats");
        if (!arcstats.is_open()) {
            return 0U;
        }
        std::size_t arcSize = 0U;
        std::size_t arcMin  = 0U;
        std::string line;
        while (std::getline(arcstats, line)) {
            std::size_t val = 0U;
            if (line.starts_with("size ")) {
                std::size_t sp = line.rfind(' ');
                if ((sp != std::string::npos) && parseLeadingUint(std::string_view(line).substr(sp + 1U), "", val)) {
                    arcSize = val;
                }
            } else if (line.starts_with("c_min ")) {
                std::size_t sp = line.rfind(' ');
                if ((sp != std::string::npos) && parseLeadingUint(std::string_view(line).substr(sp + 1U), "", val)) {
                    arcMin = val;
                }
            } else {
                // Other ARC statistics are irrelevant to reclaimable headroom.
            }
        }
        return (arcSize > arcMin) ? (arcSize - arcMin) : 0U;
    }

    /// @brief Queries Linux `MemAvailable` plus optional reclaimable OpenZFS ARC in bytes (`REQ-019-02`).
    /// @param[in] isZfs When `true`, adds reclaimable ZFS ARC bytes with saturation.
    /// @return Effective available host RAM in bytes, or `0` if unavailable.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t queryHostEffectiveMemAvailableBytes(bool isZfs) noexcept
    {
        std::ifstream meminfo("/proc/meminfo");
        if (!meminfo.is_open()) {
            return 0U;
        }
        constexpr std::string_view prefix { "MemAvailable:" };
        constexpr std::size_t bytesPerKib = 1024U;
        std::size_t availBytes            = 0U;
        std::string line;
        while (std::getline(meminfo, line)) {
            std::size_t kib = 0U;
            if (parseLeadingUint(line, prefix, kib)) {
                availBytes = (kib <= (std::numeric_limits<std::size_t>::max() / bytesPerKib)) ? (kib * bytesPerKib) : std::numeric_limits<std::size_t>::max();
                break;
            }
        }
        if (!isZfs || (availBytes == 0U)) {
            return availBytes;
        }
        const std::size_t arcReclaim = queryReclaimableZfsArcBytes();
        const std::size_t maxSz      = std::numeric_limits<std::size_t>::max();
        return (availBytes <= (maxSz - arcReclaim)) ? (availBytes + arcReclaim) : maxSz;
    }

} // namespace

void Qwen4ExpModelRunner::ExpertPool::startWorkers(std::size_t threadCount)
{
    auto runBatch = [this](const std::function<void(std::size_t)>* task, std::size_t count) {
        for (std::size_t idx = m_next.fetch_add(1, std::memory_order_relaxed); idx < count; idx = m_next.fetch_add(1, std::memory_order_relaxed)) {
            (*task)(idx);
            std::lock_guard<std::mutex> doneLock(m_mutex);
            if (--m_remaining == 0) {
                m_cvDone.notify_one();
            }
        }
    };
    this->m_workers.reserve(threadCount);
    for (std::size_t w = 0; w < threadCount; ++w) {
        this->m_workers.emplace_back([this, runBatch]() {
            std::uint64_t seenGen = 0;
            while (true) {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cvWork.wait(lock, [&]() { return m_stop || (m_generation != seenGen); });
                if (m_stop) {
                    return;
                }
                seenGen                                      = m_generation;
                const std::function<void(std::size_t)>* task = m_task;
                const std::size_t count                      = m_count;
                lock.unlock();
                runBatch(task, count);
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
    if (m_workers.empty() || (count == 1)) {
        for (std::size_t i = 0; i < count; ++i) {
            task(i);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_task  = &task;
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
    using BufId        = compute::BufferId;
    using DeviceSlot   = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard   = Qwen4ExpModelRunner::LayerShard;
    using MtpBlock     = Qwen4ExpModelRunner::MtpBlock;
    using HostTensor   = Qwen4ExpModelRunner::HostTensor;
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
    static void freeBuf(compute::Backend& backend, BufId& id) noexcept
    {
        herald::runner::releaseComputeBuffer(backend, id);
    }

    /// @brief Releases HC and attention buffers of one `LayerShard` (`REQ-019-01`).
    static void releaseShardHcAndAttn(compute::Backend& b, LayerShard& sh) noexcept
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
    static void releaseShardQsaAndMoe(compute::Backend& b, LayerShard& sh) noexcept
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
    static void releaseLayerHcAndAttn(compute::Backend& b, LayerWeights& layer) noexcept
    {
        freeBuf(b, layer.hcAttnNormDev);
        freeBuf(b, layer.hcAttnDownInject.id);
        freeBuf(b, layer.hcAttnUp.id);
        freeBuf(b, layer.hcFfnNormDev);
        freeBuf(b, layer.hcFfnDownInject.id);
        freeBuf(b, layer.hcFfnUp.id);
        freeBuf(b, layer.pleKey.id);
        freeBuf(b, layer.pleValue.id);
        freeBuf(b, layer.pleNormKeyDev);
        freeBuf(b, layer.pleNormQueryDev);
        freeBuf(b, layer.pleNormConvDev);
        freeBuf(b, layer.pleConv1dDev);
        freeBuf(b, layer.pleConvRingDev);
        freeBuf(b, layer.pleConvRingPrevDev);
        freeBuf(b, layer.attnQkvGate.id);
        freeBuf(b, layer.ssmBetaAlpha.id);
        freeBuf(b, layer.ssmConv1d.id);
        freeBuf(b, layer.ssmDtBias.id);
        freeBuf(b, layer.ssmA.id);
        freeBuf(b, layer.ssmNorm.id);
        freeBuf(b, layer.ssmOut.id);
        freeBuf(b, layer.convState);
        freeBuf(b, layer.ssmState);
        for (BufId& snap : layer.convStateSnaps) {
            freeBuf(b, snap);
        }
        for (BufId& snap : layer.ssmStateSnaps) {
            freeBuf(b, snap);
        }
        freeBuf(b, layer.attnQ.id);
        freeBuf(b, layer.attnK.id);
        freeBuf(b, layer.attnV.id);
        freeBuf(b, layer.attnOutput.id);
        freeBuf(b, layer.attnQNorm.id);
        freeBuf(b, layer.attnKNorm.id);
        freeBuf(b, layer.kCache);
        freeBuf(b, layer.vCache);
    }

    /// @brief Releases QSA and MoE buffers of one PP `LayerWeights` (`REQ-019-01`).
    static void releaseLayerQsaAndMoe(compute::Backend& b, LayerWeights& layer) noexcept
    {
        freeBuf(b, layer.indexKProj.id);
        freeBuf(b, layer.indexQProj.id);
        freeBuf(b, layer.indexKNorm.id);
        freeBuf(b, layer.indexQNorm.id);
        freeBuf(b, layer.idxKRawRing);
        freeBuf(b, layer.idxKPoolCache);
        freeBuf(b, layer.routerWeightDev.id);
        freeBuf(b, layer.sharedGateWeightDev.id);
        if (layer.gateExpsHost != layer.gateExpsDev) {
            freeBuf(b, layer.gateExpsHost);
        }
        if (layer.upExpsHost != layer.upExpsDev) {
            freeBuf(b, layer.upExpsHost);
        }
        if (layer.downExpsHost != layer.downExpsDev) {
            freeBuf(b, layer.downExpsHost);
        }
        freeBuf(b, layer.gateExpsDev);
        freeBuf(b, layer.upExpsDev);
        freeBuf(b, layer.downExpsDev);
        freeBuf(b, layer.expertRemapDev);
        freeBuf(b, layer.gateShexp.id);
        freeBuf(b, layer.upShexp.id);
        freeBuf(b, layer.downShexp.id);
    }

    /// @brief Releases replicated TP MTP head shards (`REQ-019-01`).
    static void releaseTpMtpHeadShards(Qwen4ExpModelRunner& runner, MtpBlock& mtp) noexcept
    {
        for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
            if (!runner.m_devices[r].backend) {
                continue;
            }
            compute::Backend& b = *runner.m_devices[r].backend;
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
                if ((sh.deviceIdx < runner.m_devices.size()) && (runner.m_devices[sh.deviceIdx].backend != nullptr)) {
                    releaseShardHcAndAttn(*runner.m_devices[sh.deviceIdx].backend, sh);
                    releaseShardQsaAndMoe(*runner.m_devices[sh.deviceIdx].backend, sh);
                }
            }
        } else if ((mtp.layer.deviceIdx < runner.m_devices.size()) && (runner.m_devices[mtp.layer.deviceIdx].backend != nullptr)) {
            compute::Backend& b = *runner.m_devices[mtp.layer.deviceIdx].backend;
            freeBuf(b, mtp.eNormDev);
            freeBuf(b, mtp.hNormDev);
            freeBuf(b, mtp.ehProj.id);
            freeBuf(b, mtp.hcHeadNormDev);
            freeBuf(b, mtp.hcHeadDown.id);
            freeBuf(b, mtp.hcHeadUp.id);
            releaseLayerHcAndAttn(b, mtp.layer);
            releaseLayerQsaAndMoe(b, mtp.layer);
        } else {
            // No valid device backend owns MTP buffers; nothing to release.
        }
        runner.m_mtp.reset();
    }

    /// @brief Releases output logits, sampling, and penalty buffers on `slot` (`REQ-019-01`).
    static void releaseDeviceOutputScratch(compute::Backend& b, DeviceSlot& d) noexcept
    {
        freeBuf(b, d.bufLogits);
        freeBuf(b, d.bufArgmaxVal);
        freeBuf(b, d.bufArgmaxIdx);
        freeBuf(b, d.bufTopKVals);
        freeBuf(b, d.bufTopKIds);
        freeBuf(b, d.bufVerifyLogits);
        freeBuf(b, d.bufVerifyTopKVals);
        freeBuf(b, d.bufVerifyTopKIds);
        freeBuf(b, d.bufSeenTokens);
        d.seenTokensCap     = 0;
        d.uploadedSeenCount = 0;
    }

    /// @brief Releases single-token scratch buffers on one `DeviceSlot` (`REQ-019-01`).
    static void releaseDeviceCoreScratch(compute::Backend& b, DeviceSlot& d) noexcept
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
    static void releaseDeviceBatchScratch(compute::Backend& b, DeviceSlot& d) noexcept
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
    static void releaseDeviceAuxScratch(compute::Backend& b, DeviceSlot& d) noexcept
    {
        for (std::size_t s = 0; s < 2; ++s) {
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
    [[nodiscard]] static bool isNativeQuant(gguf::TensorType t) noexcept
    {
        return (t == gguf::TensorType::F32) || (t == gguf::TensorType::Q8_0) || (t == gguf::TensorType::Q4_K)
            || (t == gguf::TensorType::Q5_K) || (t == gguf::TensorType::Q6_K) || (t == gguf::TensorType::IQ4_XS);
    }

    /// @brief Returns `true` when `t` is supported by GPU MoE kernels (`REQ-019-01`).
    [[nodiscard]] static bool isGpuMoeSupportedType(gguf::TensorType t) noexcept
    {
        return (t == gguf::TensorType::F32) || (t == gguf::TensorType::Q4_K) || (t == gguf::TensorType::Q5_K)
            || (t == gguf::TensorType::Q6_K) || (t == gguf::TensorType::Q8_0) || (t == gguf::TensorType::IQ4_XS)
            || (t == gguf::TensorType::IQ2_XXS) || (t == gguf::TensorType::IQ2_XS) || (t == gguf::TensorType::IQ2_S)
            || (t == gguf::TensorType::IQ3_XXS) || (t == gguf::TensorType::IQ3_S) || (t == gguf::TensorType::IQ1_M);
    }

    /// @brief Returns the element block size of `t` for TP column alignment checks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t quantBlockSize(gguf::TensorType t) noexcept
    {
        static constexpr std::array<std::pair<gguf::TensorType, std::size_t>, 23> table { {
            { gguf::TensorType::Q2_K, 256 },
            { gguf::TensorType::Q3_K, 256 },
            { gguf::TensorType::Q4_K, 256 },
            { gguf::TensorType::Q5_K, 256 },
            { gguf::TensorType::Q6_K, 256 },
            { gguf::TensorType::Q8_K, 256 },
            { gguf::TensorType::IQ4_XS, 256 },
            { gguf::TensorType::IQ2_XXS, 256 },
            { gguf::TensorType::IQ2_XS, 256 },
            { gguf::TensorType::IQ2_S, 256 },
            { gguf::TensorType::IQ3_XXS, 256 },
            { gguf::TensorType::IQ3_S, 256 },
            { gguf::TensorType::IQ1_M, 256 },
            { gguf::TensorType::Q4_0, 32 },
            { gguf::TensorType::Q4_1, 32 },
            { gguf::TensorType::Q5_0, 32 },
            { gguf::TensorType::Q5_1, 32 },
            { gguf::TensorType::Q8_0, 32 },
            { gguf::TensorType::Q8_1, 32 },
            { gguf::TensorType::IQ4_NL, 32 },
            { gguf::TensorType::F32, 1 },
            { gguf::TensorType::F16, 1 },
            { gguf::TensorType::BF16, 1 },
        } };
        for (const std::pair<gguf::TensorType, std::size_t>& entry : table) {
            if (entry.first == t) {
                return entry.second;
            }
        }
        return 0;
    }

    /// @brief Binds a zero-copy host mmap tensor view (`REQ-019-01`).
    [[nodiscard]] static ApiVoid bindHost(const gguf::ShardedModel& model, std::string_view name, HostTensor& out)
    {
        const std::optional<gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        out.data                                                = ref->data.data();
        out.type                                                = ref->info->type;
        out.ne0                                                 = static_cast<std::size_t>(ref->info->dimensions[0]);
        out.ne1                                                 = (ref->info->dimensionCount >= 2) ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        out.ne2                                                 = (ref->info->dimensionCount >= 3) ? static_cast<std::size_t>(ref->info->dimensions[2]) : 1;
        const std::expected<std::uint64_t, gguf::ErrorCode> bSz = gguf::computeTensorByteSize(out.type, std::array<std::uint64_t, 1> { out.ne0 });
        if (!bSz) {
            return std::unexpected(detail::runnerError("Invalid row size for tensor: " + std::string(name), "invalid_tensor"));
        }
        out.rowBytes = static_cast<std::size_t>(*bSz);
        return { };
    }

    /// @brief Binds the host PLE embedding table and configures ZFS `pread` or non-ZFS `MADV_RANDOM` (`REQ-019-01`).
    /// @brief Populates an anonymous RAM mapping in 4 MiB stripes across worker threads (`REQ-019-02`).
    static void populatePleAnonStripes(
        const gguf::ShardedModel& model,
        std::size_t shardIdx,
        std::span<const std::byte> src,
        std::byte* dst)
    {
        constexpr std::size_t kStripeBytes = 4ULL * 1024ULL * 1024ULL;
        const std::size_t totalBytes       = src.size();
        const std::size_t stripeCount      = (totalBytes + kStripeBytes - 1U) / kStripeBytes;
        const std::size_t workers          = std::min<std::size_t>(8U, std::max<std::size_t>(1U, stripeCount));
        std::atomic<std::size_t> nextStripe { 0U };
        auto runWorker = [&]() noexcept {
            for (std::size_t s = nextStripe.fetch_add(1U, std::memory_order_relaxed); s < stripeCount; s = nextStripe.fetch_add(1U, std::memory_order_relaxed)) {
                const std::size_t off = s * kStripeBytes;
                const std::size_t len = std::min(kStripeBytes, totalBytes - off);
                const std::span<const std::byte> srcSlice(src.data() + off, len);
                const std::span<std::byte> dstSlice(dst + off, len);
                if (!model.readTensorBytes(shardIdx, srcSlice, dstSlice)) {
                    std::memcpy(dst + off, src.data() + off, len);
                }
            }
        };
        std::vector<std::thread> threads;
        for (std::size_t w = 1U; w < workers; ++w) {
            threads.emplace_back(runWorker);
        }
        runWorker();
        for (std::thread& t : threads) {
            t.join();
        }
    }

    /// @brief Materialises `m_pleTable` into read-only anonymous THP RAM (`REQ-019-02`).
    [[nodiscard]] static bool materializePleToAnonRam(
        Qwen4ExpModelRunner& runner,
        const gguf::TensorRef& ref) noexcept
    {
        const std::size_t pleBytes = ref.data.size();
        if (pleBytes == 0U) {
            return false;
        }
        void* const ptr = ::mmap(nullptr, pleBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            return false;
        }
#ifdef MADV_HUGEPAGE
        (void)::madvise(ptr, pleBytes, MADV_HUGEPAGE);
#endif
#ifdef MADV_DONTDUMP
        (void)::madvise(ptr, pleBytes, MADV_DONTDUMP);
#endif
        populatePleAnonStripes(*runner.m_model, ref.shardIndex, ref.data, static_cast<std::byte*>(ptr));
        runner.m_model->releaseTensorPages(ref);
        (void)::mprotect(ptr, pleBytes, PROT_READ);
        runner.m_pleAnonPtr      = ptr;
        runner.m_pleAnonBytes    = pleBytes;
        runner.m_pleTable.data   = static_cast<const std::byte*>(ptr);
        runner.m_pleUsePread     = false;
        runner.m_activePleIoMode = PleIoMode::Ram;
        return true;
    }

    /// @brief Binds `per_layer_token_embd.weight` metadata and records its target I/O mode (`REQ-019-01`, `REQ-019-02`).
    [[nodiscard]] static ApiVoid bindPleTable(Qwen4ExpModelRunner& runner)
    {
        const ApiVoid ok = bindHost(*runner.m_model, "per_layer_token_embd.weight", runner.m_pleTable);
        if (!ok) {
            return ok;
        }
        const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor("per_layer_token_embd.weight");
        if (!ref) {
            return { };
        }
        runner.m_pleShardIndex     = ref->shardIndex;
        const bool isZfs           = runner.m_model->isShardZfs(ref->shardIndex);
        const std::size_t availMem = (isZfs && (runner.m_options.pleIoMode == PleIoMode::Auto)) ? queryHostEffectiveMemAvailableBytes(true) : 0U;
        runner.m_activePleIoMode   = resolvePleIoMode(runner.m_options.pleIoMode, isZfs, ref->data.size(), availMem);
        runner.m_pleUsePread       = (runner.m_activePleIoMode == PleIoMode::Pread);
        return { };
    }

    /// @brief Finalises the PLE table backing (anonymous THP RAM, `pread()`, or `mmap`) after GPU upload (`REQ-019-02`).
    static void finalizePleTable(Qwen4ExpModelRunner& runner) noexcept
    {
        if (runner.m_pleTable.data == nullptr) {
            return;
        }
        const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor("per_layer_token_embd.weight");
        if (!ref) {
            return;
        }
        const bool isZfs = runner.m_model->isShardZfs(ref->shardIndex);
        if (runner.m_activePleIoMode == PleIoMode::Ram) {
            if (materializePleToAnonRam(runner, *ref)) {
                return;
            }
            runner.m_activePleIoMode = isZfs ? PleIoMode::Pread : PleIoMode::Mmap;
            runner.m_pleUsePread     = (runner.m_activePleIoMode == PleIoMode::Pread);
        }
        if (runner.m_pleUsePread) {
            runner.m_model->releaseTensorPages(*ref);
        } else if (ref->shardIndex > 0U) {
            runner.m_model->adviseShardRandom(ref->shardIndex);
        } else {
            // Shard 0 stays mapped sequentially for resident metadata and embeddings.
        }
    }

    /// @brief Loads and dequantizes a host `F32` vector tensor (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadHostF32(const gguf::ShardedModel& model, std::string_view name, std::vector<float>& out)
    {
        const std::optional<gguf::TensorRef> ref = model.findTensor(name);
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
    [[nodiscard]] static std::size_t tensorDeviceBytes(const gguf::ShardedModel& model, std::string_view name, bool forceF32 = false) noexcept
    {
        const std::optional<gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return 0;
        }
        const gguf::TensorType t = ref->info->type;
        if (!forceF32 && (isNativeQuant(t) || (t == gguf::TensorType::F16) || (t == gguf::TensorType::BF16))) {
            return ref->data.size();
        }
        return static_cast<std::size_t>(ref->info->elementCount()) * sizeof(float);
    }

    /// @brief Allocates a float32 device buffer (`REQ-019-01`).
    [[nodiscard]] static bool allocF32On(compute::Backend& backend, std::size_t elems, BufId& out) noexcept
    {
        const std::expected<BufId, compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
        if (!id) {
            return false;
        }
        out.value = id->value;
        return true;
    }

    /// @brief Allocates and uploads raw bytes onto `backend` (`REQ-019-01`).
    [[nodiscard]] static ApiBuf uploadBytesOn(compute::Backend& backend, std::span<const std::byte> bytes) noexcept
    {
        const std::expected<BufId, compute::ErrorCode> id = backend.allocate(bytes.size());
        if (!id) {
            return std::unexpected(detail::runnerError(std::string(compute::describeError(id.error())), "alloc_failed"));
        }
        const std::expected<void, compute::ErrorCode> ok = backend.upload(*id, bytes);
        if (!ok) {
            detail::releaseComputeBufferId(backend, *id);
            return std::unexpected(detail::runnerError(std::string(compute::describeError(ok.error())), "upload_failed"));
        }
        return *id;
    }

    /// @brief Allocates and uploads a host `float` vector onto `backend` (`REQ-019-01`).
    [[nodiscard]] static bool uploadF32VecOn(compute::Backend& backend, const std::vector<float>& src, BufId& out) noexcept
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
        compute::Backend& backend,
        const gguf::TensorRef& ref,
        std::string_view name,
        DeviceWeight& out)
    {
        const std::size_t elems = static_cast<std::size_t>(ref.info->elementCount());
        const std::size_t cols  = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::size_t rows  = static_cast<std::size_t>(ref.info->dimensions[1]);
        std::vector<std::uint16_t> f16Data(elems);
        if (ref.info->type == gguf::TensorType::F16) {
            std::memcpy(f16Data.data(), ref.data.data(), elems * sizeof(std::uint16_t));
        } else {
            std::vector<float> tmp(elems);
            if (!detail::dequantizeRow(ref.data.data(), ref.info->type, elems, tmp.data())) {
                return std::unexpected(detail::runnerError("Unsupported device tensor type: " + std::string(name), "unsupported_type"));
            }
            for (std::size_t i = 0; i < elems; ++i) {
                f16Data[i] = gguf::float32ToFp16(tmp[i]);
            }
        }
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(f16Data)));
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = gguf::TensorType::F16, .rows = rows, .cols = cols };
        return { };
    }

    /// @brief Dequantizes `ref` to F32 and uploads it onto `backend` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeviceDequantF32(
        compute::Backend& backend,
        const gguf::TensorRef& ref,
        std::string_view name,
        DeviceWeight& out)
    {
        const std::size_t cols  = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::size_t rows  = (ref.info->dimensionCount >= 2) ? static_cast<std::size_t>(ref.info->dimensions[1]) : 1;
        const std::size_t elems = static_cast<std::size_t>(ref.info->elementCount());
        std::vector<float> tmp(elems);
        if (!detail::dequantizeRow(ref.data.data(), ref.info->type, elems, tmp.data())) {
            return std::unexpected(detail::runnerError("Unsupported device tensor type: " + std::string(name), "unsupported_type"));
        }
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(tmp)));
        if (!id.has_value()) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = gguf::TensorType::F32, .rows = rows, .cols = cols };
        return { };
    }

    /// @brief Returns `true` when `ref` can be uploaded directly as 2D F16 (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static bool canUploadAsF16(const compute::Backend& backend, const gguf::TensorRef& ref, bool forceF32) noexcept
    {
        return !forceF32 && (backend.info().kind != compute::BackendKind::CpuReference)
            && (ref.info->dimensionCount >= 2)
            && ((ref.info->type == gguf::TensorType::F16) || (ref.info->type == gguf::TensorType::BF16));
    }

    /// @brief Uploads tensor `name` onto `backend`, keeping native quants and 2D F16 (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadDeviceOn(
        compute::Backend& backend,
        const gguf::ShardedModel& model,
        std::string_view name,
        DeviceWeight& out,
        bool forceF32 = false)
    {
        const std::optional<gguf::TensorRef> ref = model.findTensor(name);
        if (!ref.has_value()) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows = (ref->info->dimensionCount >= 2) ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        ApiVoid result { };
        if (!forceF32 && isNativeQuant(ref->info->type)) {
            const ApiBuf id = uploadBytesOn(backend, ref->data);
            if (!id.has_value()) {
                return std::unexpected(id.error());
            }
            out = DeviceWeight { .id = *id, .type = ref->info->type, .rows = rows, .cols = cols };
        } else if (canUploadAsF16(backend, *ref, forceF32)) {
            result = uploadDeviceF16(backend, *ref, name, out);
        } else {
            result = uploadDeviceDequantF32(backend, *ref, name, out);
        }
        if (result.has_value() && (backend.info().kind != compute::BackendKind::CpuReference)) {
            model.releaseTensorPages(*ref);
        }
        return result;
    }

    /// @brief Checks whether tensor triplet supports GPU MoE offload (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static bool hasSupportedMoeRefs(const gguf::ShardedModel& model, const std::string& pfx) noexcept
    {
        const std::optional<gguf::TensorRef> gRef = model.findTensor(pfx + "ffn_gate_exps.weight");
        const std::optional<gguf::TensorRef> uRef = model.findTensor(pfx + "ffn_up_exps.weight");
        const std::optional<gguf::TensorRef> dRef = model.findTensor(pfx + "ffn_down_exps.weight");
        return gRef.has_value() && uRef.has_value() && dRef.has_value()
            && isGpuMoeSupportedType(gRef->info->type)
            && isGpuMoeSupportedType(uRef->info->type)
            && isGpuMoeSupportedType(dRef->info->type);
    }

    /// @brief Measures dense byte footprint for trunk layer `i` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t measureDenseLayerBytes(
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const ModelDims& dims,
        const Qwen4ExpRunnerOptions& opts,
        std::uint32_t i) noexcept
    {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        std::size_t d         = tensorDeviceBytes(model, pfx + "hc_attn_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "hc_attn_down_inject.weight")
            + tensorDeviceBytes(model, pfx + "hc_attn_up.weight")
            + tensorDeviceBytes(model, pfx + "hc_ffn_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "hc_ffn_down_inject.weight")
            + tensorDeviceBytes(model, pfx + "hc_ffn_up.weight")
            + tensorDeviceBytes(model, pfx + "ffn_gate_shexp.weight")
            + tensorDeviceBytes(model, pfx + "ffn_up_shexp.weight")
            + tensorDeviceBytes(model, pfx + "ffn_down_shexp.weight");
        if (c.pleLayers[i]) {
            d += tensorDeviceBytes(model, pfx + "ple_key.weight") + tensorDeviceBytes(model, pfx + "ple_value.weight");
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
            + 2ULL * opts.maxContextTokens * dims.kvRowBytes
            + measureTpQsaBytes(model, c, opts, i);
    }

    /// @brief Measures exact per-layer dense and MoE footprints (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static LayerFootprints measureLayerFootprints(
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const ModelDims& dims,
        const Qwen4ExpRunnerOptions& opts)
    {
        LayerFootprints fp;
        fp.denseBytes.assign(c.numLayers, 0);
        fp.moeBytes.assign(c.numLayers, 0);
        fp.moeSupported.assign(c.numLayers, false);
        const std::size_t lmBytes = dims.hasOutputWeight ? tensorDeviceBytes(model, "output.weight") : tensorDeviceBytes(model, "token_embd.weight");
        fp.outputBytes            = tensorDeviceBytes(model, "output_hc_norm.weight", true)
            + tensorDeviceBytes(model, "output_hc_down.weight")
            + tensorDeviceBytes(model, "output_hc_up.weight")
            + lmBytes + (64ULL * 1024ULL * 1024ULL);
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            fp.denseBytes[i]                          = measureDenseLayerBytes(model, c, dims, opts, i);
            const std::string pfx                     = "blk." + std::to_string(i) + ".";
            const std::optional<gguf::TensorRef> rRef = model.findTensor(pfx + "ffn_gate_inp.weight");
            const std::optional<gguf::TensorRef> sRef = model.findTensor(pfx + "ffn_gate_inp_shexp.weight");
            if (hasSupportedMoeRefs(model, pfx) && rRef.has_value() && sRef.has_value()) {
                const gguf::TensorRef gRef = *model.findTensor(pfx + "ffn_gate_exps.weight");
                const gguf::TensorRef uRef = *model.findTensor(pfx + "ffn_up_exps.weight");
                const gguf::TensorRef dRef = *model.findTensor(pfx + "ffn_down_exps.weight");
                fp.moeSupported[i]         = true;
                fp.moeBytes[i]             = gRef.data.size() + uRef.data.size() + dRef.data.size()
                    + (static_cast<std::size_t>(rRef->info->elementCount()) + static_cast<std::size_t>(sRef->info->elementCount())) * sizeof(float);
            }
        }
        return fp;
    }

    /// @brief Checks whether QSA indexer tensors exist for layer `pfx` (`REQ-019-01`).
    [[nodiscard]] static bool hasQsaTensors(
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const Qwen4ExpRunnerOptions& opts,
        const std::string& pfx,
        std::uint32_t layerCr) noexcept
    {
        return opts.enableQsa && (c.indexerHeadCount > 0) && (c.indexerKeyLength > 0) && (c.indexerTopK > 0) && (layerCr > 0)
            && model.findTensor(pfx + "indexer.k_proj.weight").has_value()
            && model.findTensor(pfx + "indexer.q_proj.weight").has_value()
            && model.findTensor(pfx + "indexer.k_norm.weight").has_value()
            && model.findTensor(pfx + "indexer.q_norm.weight").has_value();
    }

    /// @brief Checks whether tensor dimensions divide evenly across `tp` ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static bool isTpDivisible(const Qwen4ExpConfig& c, std::size_t tp) noexcept
    {
        const std::array<std::size_t, 6> dims { c.numQHeads, c.numKVHeads, c.ssmGroupCount, c.ssmTimeStepRank, c.expertFfnDim, c.sharedExpertFfnDim };
        const bool allDiv = std::all_of(dims.begin(), dims.end(), [tp](std::size_t v) noexcept {
            return (v != 0) && ((v % tp) == 0);
        });
        return allDiv && ((c.ssmTimeStepRank % c.ssmGroupCount) == 0);
    }

    /// @brief Validates TP divisibility and derives per-rank shapes (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::expected<TpShapes, herald::types::APIError> validateTpShapes(
        const Qwen4ExpConfig& c,
        const Qwen4ExpRunnerOptions& opts,
        std::size_t tp) noexcept
    {
        if (!isTpDivisible(c, tp)) {
            return std::unexpected(detail::runnerError("Model dimensions are not evenly divisible by TP world size", "invalid_tp_shape"));
        }
        TpShapes s;
        s.tp              = tp;
        s.localQHeads     = c.numQHeads / tp;
        s.localKVHeads    = c.numKVHeads / tp;
        s.localSsmG       = c.ssmGroupCount / tp;
        s.localSsmV       = c.ssmTimeStepRank / tp;
        s.ssmRatio        = c.ssmTimeStepRank / c.ssmGroupCount;
        s.localFf         = c.expertFfnDim / tp;
        s.localShFfn      = c.sharedExpertFfnDim / tp;
        s.localQDim       = s.localQHeads * c.headDim;
        s.localKvDim      = s.localKVHeads * c.headDim;
        s.localKeyDim     = s.localSsmG * c.ssmStateSize;
        s.localValDim     = s.localSsmV * c.ssmStateSize;
        s.localConvDim    = s.localKeyDim * 2 + s.localValDim;
        s.localKvRowBytes = compute::kvCacheRowBytes(opts.kvCacheType, s.localKvDim);
        s.hcDim           = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
        s.pleTotalDim     = c.pleHeadOffsets.size() * c.pleEmbedDim;
        s.hasAnyPle       = std::any_of(c.pleLayers.begin(), c.pleLayers.end(), [](bool v) { return v; });
        if (s.localKvRowBytes == 0) {
            return std::unexpected(detail::runnerError("Invalid KV cache type for TP", "invalid_kv_cache_type"));
        }
        return s;
    }

    /// @brief Uploads a packed `F16` or `BF16` TP shard as native device `F16` (`REQ-008`, `REQ-019-01`, `REQ-019-06`).
    [[nodiscard]] static ApiVoid uploadPackedShardF16(
        compute::Backend& backend,
        gguf::TensorType type,
        std::span<const std::byte> packed,
        std::pair<std::size_t, std::size_t> rowsCols,
        DeviceWeight& out)
    {
        const std::size_t elems = rowsCols.first * rowsCols.second;
        std::vector<std::uint16_t> f16(elems);
        if (type == gguf::TensorType::F16) {
            std::memcpy(f16.data(), packed.data(), elems * sizeof(std::uint16_t));
        } else {
            for (std::size_t i = 0; i < elems; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, packed.data() + i * sizeof(std::uint16_t), sizeof(bits));
                f16[i] = gguf::float32ToFp16(gguf::bf16ToFloat32(bits));
            }
        }
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(f16)));
        if (!id.has_value()) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = gguf::TensorType::F16, .rows = rowsCols.first, .cols = rowsCols.second };
        return { };
    }

    /// @brief Uploads a packed 2D TP shard as native quant, device `F16` (`BF16`/`F16` on GPU), or dequantised `F32` (`REQ-008`, `REQ-019-01`, `REQ-019-06`).
    [[nodiscard]] static ApiVoid uploadPackedShardMatrix(
        compute::Backend& backend,
        gguf::TensorType type,
        std::span<const std::byte> packed,
        std::pair<std::size_t, std::size_t> rowsCols,
        DeviceWeight& out)
    {
        if (isNativeQuant(type)) {
            const ApiBuf id = uploadBytesOn(backend, packed);
            if (!id.has_value()) {
                return std::unexpected(id.error());
            }
            out = DeviceWeight { .id = *id, .type = type, .rows = rowsCols.first, .cols = rowsCols.second };
            return { };
        }
        if ((backend.info().kind != compute::BackendKind::CpuReference)
            && ((type == gguf::TensorType::F16) || (type == gguf::TensorType::BF16))) {
            return uploadPackedShardF16(backend, type, packed, rowsCols, out);
        }
        std::vector<float> tmp(rowsCols.first * rowsCols.second);
        if (!detail::dequantizeRow(packed.data(), type, tmp.size(), tmp.data())) {
            return std::unexpected(detail::runnerError("Unsupported tensor type during TP shard upload", "unsupported_type"));
        }
        const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(tmp)));
        if (!id.has_value()) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = gguf::TensorType::F32, .rows = rowsCols.first, .cols = rowsCols.second };
        return { };
    }

    /// @brief Uploads a row slice of tensor `name` onto `backend` (`REQ-008`, `REQ-019-01`, `REQ-019-06`).
    [[nodiscard]] static ApiVoid uploadRowSliceOn(
        compute::Backend& backend,
        const gguf::ShardedModel& model,
        std::string_view name,
        const SliceRange& range,
        DeviceWeight& out)
    {
        const std::optional<gguf::TensorRef> ref = model.findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t cols                                          = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::expected<std::uint64_t, gguf::ErrorCode> rowBytesOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowBytesOpt) {
            return std::unexpected(detail::runnerError("Invalid row byte size during TP shard", "invalid_tensor"));
        }
        const std::size_t rowBytes = static_cast<std::size_t>(*rowBytesOpt);
        if ((range.offset + range.count) * rowBytes > ref->data.size()) {
            return std::unexpected(detail::runnerError("Row slice out of bounds during TP shard", "invalid_tensor"));
        }
        return uploadPackedShardMatrix(backend, ref->info->type, ref->data.subspan(range.offset * rowBytes, range.count * rowBytes), { range.count, cols }, out);
    }

    /// @brief Uploads a block-aligned column slice of tensor `name` onto `backend` (`REQ-008`, `REQ-019-01`, `REQ-019-06`).
    [[nodiscard]] static ApiVoid uploadColSliceOn(
        compute::Backend& backend,
        const gguf::ShardedModel& model,
        std::string_view name,
        const SliceRange& range,
        DeviceWeight& out)
    {
        const std::optional<gguf::TensorRef> ref = model.findTensor(name);
        if (!ref.has_value()) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const std::size_t cols = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows = (ref->info->dimensionCount >= 2) ? static_cast<std::size_t>(ref->info->dimensions[1]) : 1;
        const std::size_t qBlk = quantBlockSize(ref->info->type);
        if ((qBlk == 0) || ((range.offset % qBlk) != 0) || ((range.count % qBlk) != 0) || ((cols % qBlk) != 0)) {
            return std::unexpected(detail::runnerError("Unaligned TP column slice: " + std::string(name), "unaligned_tp_slice"));
        }
        const std::expected<std::uint64_t, gguf::ErrorCode> srcRowOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        const std::expected<std::uint64_t, gguf::ErrorCode> offOpt    = (range.offset == 0) ? std::expected<std::uint64_t, gguf::ErrorCode> { 0 } : gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { range.offset });
        const std::expected<std::uint64_t, gguf::ErrorCode> dstRowOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { range.count });
        if (!srcRowOpt.has_value() || !offOpt.has_value() || !dstRowOpt.has_value()) {
            return std::unexpected(detail::runnerError("Invalid column slice byte size", "invalid_tensor"));
        }
        std::vector<std::byte> packed(rows * static_cast<std::size_t>(*dstRowOpt));
        for (std::size_t r = 0; r < rows; ++r) {
            std::memcpy(packed.data() + r * static_cast<std::size_t>(*dstRowOpt), ref->data.data() + r * static_cast<std::size_t>(*srcRowOpt) + static_cast<std::size_t>(*offOpt), static_cast<std::size_t>(*dstRowOpt));
        }
        return uploadPackedShardMatrix(backend, ref->info->type, packed, { rows, range.count }, out);
    }

    /// @brief Uploads a cyclically sharded DeltaNet `attn_qkv_gate` tensor (`REQ-008`, `REQ-019-01`, `REQ-019-06`).
    [[nodiscard]] static ApiVoid uploadDeltaNetQkvGateShardOn(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::string_view name,
        std::size_t rank,
        DeviceWeight& out)
    {
        const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const Qwen4ExpConfig& c                                    = runner.m_config;
        const std::size_t cols                                     = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::expected<std::uint64_t, gguf::ErrorCode> rowOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowOpt) {
            return std::unexpected(detail::runnerError("Unsupported DeltaNet qkv_gate type for TP", "unsupported_type"));
        }
        const std::size_t rowB       = static_cast<std::size_t>(*rowOpt);
        const std::size_t fullKeyDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
        const std::size_t fullValDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t outRows    = sh.localConvDim + sh.localValDim;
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
        return uploadPackedShardMatrix(*runner.m_devices[rank].backend, ref->info->type, packed, { outRows, cols }, out);
    }

    /// @brief Uploads a cyclically sharded DeltaNet `ssm_beta_alpha` tensor (`REQ-008`, `REQ-019-01`, `REQ-019-06`).
    [[nodiscard]] static ApiVoid uploadDeltaNetBetaAlphaShardOn(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::string_view name,
        std::size_t rank,
        DeviceWeight& out)
    {
        const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const Qwen4ExpConfig& c                                    = runner.m_config;
        const std::size_t cols                                     = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::expected<std::uint64_t, gguf::ErrorCode> rowOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowOpt) {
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
        return uploadPackedShardMatrix(*runner.m_devices[rank].backend, ref->info->type, packed, { sh.localSsmV * 2, cols }, out);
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
        const ApiVoid ok = loadHostF32(*runner.m_model, name, full);
        if (!ok) {
            return ok;
        }
        const Qwen4ExpConfig& c      = runner.m_config;
        const std::size_t k          = c.ssmConvKernel;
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
        out = DeviceWeight { .id = *id, .type = gguf::TensorType::F32, .rows = sh.localConvDim, .cols = k };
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
        const ApiVoid ok = loadHostF32(*runner.m_model, name, full);
        if (!ok) {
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
        out = DeviceWeight { .id = *id, .type = gguf::TensorType::F32, .rows = 1, .cols = sh.localSsmV };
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
        const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor(name);
        if (!ref) {
            return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
        }
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t cols  = static_cast<std::size_t>(ref->info->dimensions[0]);
        const std::size_t rows  = static_cast<std::size_t>(ref->info->dimensions[1]);
        const std::size_t qBlk  = quantBlockSize(ref->info->type);
        if ((qBlk == 0) || ((sh.localKeyDim % qBlk) != 0) || ((cols % qBlk) != 0)) {
            return std::unexpected(detail::runnerError("Unaligned DeltaNet ssm_out for TP", "unaligned_tp_slice"));
        }
        const std::expected<std::uint64_t, gguf::ErrorCode> srcRowOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
        const std::expected<std::uint64_t, gguf::ErrorCode> segOpt    = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { sh.localKeyDim });
        if (!srcRowOpt || !segOpt) {
            return std::unexpected(detail::runnerError("Invalid ssm_out byte size for TP", "invalid_tensor"));
        }
        const std::size_t srcRowB = static_cast<std::size_t>(*srcRowOpt);
        const std::size_t segB    = static_cast<std::size_t>(*segOpt);
        const std::size_t dstRowB = segB * sh.ssmRatio;
        std::vector<std::byte> packed(rows * dstRowB);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
                const std::size_t colOff = (rep * c.ssmGroupCount + rank * sh.localSsmG) * c.ssmStateSize;
                const std::size_t offB   = (colOff == 0) ? 0 : static_cast<std::size_t>(*gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { colOff }));
                std::memcpy(packed.data() + r * dstRowB + rep * segB, ref->data.data() + r * srcRowB + offB, segB);
            }
        }
        return uploadPackedShardMatrix(*runner.m_devices[rank].backend, ref->info->type, packed, { rows, sh.localValDim }, out);
    }

    /// @brief Uploads a row-sharded 3D MoE tensor (`gate_exps`/`up_exps`) (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid uploadMoe3DRowShardOn(
        compute::Backend& backend,
        const gguf::TensorRef& ref,
        const SliceRange& range,
        BufId& outId)
    {
        const std::size_t cols                                     = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::size_t fullRows                                 = static_cast<std::size_t>(ref.info->dimensions[1]);
        const std::size_t nExp                                     = static_cast<std::size_t>(ref.info->dimensions[2]);
        const std::expected<std::uint64_t, gguf::ErrorCode> rowOpt = gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
        if (!rowOpt) {
            return std::unexpected(detail::runnerError("Invalid MoE 3D row size", "invalid_tensor"));
        }
        const std::size_t rowB    = static_cast<std::size_t>(*rowOpt);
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
        compute::Backend& backend,
        const gguf::TensorRef& ref,
        const SliceRange& range,
        BufId& outId)
    {
        const std::size_t cols = static_cast<std::size_t>(ref.info->dimensions[0]);
        const std::size_t rows = static_cast<std::size_t>(ref.info->dimensions[1]);
        const std::size_t nExp = static_cast<std::size_t>(ref.info->dimensions[2]);
        const std::size_t qBlk = quantBlockSize(ref.info->type);
        if ((qBlk == 0) || ((range.offset % qBlk) != 0) || ((range.count % qBlk) != 0) || ((cols % qBlk) != 0)) {
            return std::unexpected(detail::runnerError("Unaligned MoE down_exps column shard for TP", "unaligned_tp_slice"));
        }
        const std::expected<std::uint64_t, gguf::ErrorCode> srcRowOpt = gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { cols });
        const std::expected<std::uint64_t, gguf::ErrorCode> offOpt    = (range.offset == 0) ? std::expected<std::uint64_t, gguf::ErrorCode> { 0 } : gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { range.offset });
        const std::expected<std::uint64_t, gguf::ErrorCode> dstRowOpt = gguf::computeTensorByteSize(ref.info->type, std::array<std::uint64_t, 1> { range.count });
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
    [[nodiscard]] static ApiVoid loadHostLayerMeta(const gguf::ShardedModel& model, const std::string& pfx, LayerWeights& layer)
    {
        const ApiVoid ok6 = loadHostF32(model, pfx + "hc_attn_norm.weight", layer.hcAttnNorm);
        if (!ok6) {
            return ok6;
        }
        const ApiVoid ok5 = loadHostF32(model, pfx + "hc_ffn_norm.weight", layer.hcFfnNorm);
        if (!ok5) {
            return ok5;
        }
        const ApiVoid ok4 = loadHostF32(model, pfx + "ffn_gate_inp.weight", layer.routerWeight);
        if (!ok4) {
            return ok4;
        }
        const ApiVoid ok3 = loadHostF32(model, pfx + "ffn_gate_inp_shexp.weight", layer.sharedGateWeight);
        if (!ok3) {
            return ok3;
        }
        const ApiVoid ok2 = bindHost(model, pfx + "ffn_gate_exps.weight", layer.gateExps);
        if (!ok2) {
            return ok2;
        }
        const ApiVoid ok = bindHost(model, pfx + "ffn_up_exps.weight", layer.upExps);
        if (!ok) {
            return ok;
        }
        return bindHost(model, pfx + "ffn_down_exps.weight", layer.downExps);
    }

    /// @brief Loads QSA indexer weights and caches for one layer or TP shard (`REQ-019-01`).
    template <typename Target>
    [[nodiscard]] static ApiVoid loadQsaInto(
        Qwen4ExpModelRunner& runner,
        compute::Backend& devB,
        const std::string& pfx,
        std::uint32_t layerCr,
        Target& target)
    {
        if (!hasQsaTensors(*runner.m_model, runner.m_config, runner.m_options, pfx, layerCr)) {
            return { };
        }
        const ApiVoid ok4 = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.k_proj.weight", target.indexKProj);
        if (!ok4) {
            return ok4;
        }
        const ApiVoid ok3 = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.q_proj.weight", target.indexQProj);
        if (!ok3) {
            return ok3;
        }
        const ApiVoid ok2 = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.k_norm.weight", target.indexKNorm, true);
        if (!ok2) {
            return ok2;
        }
        const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "indexer.q_norm.weight", target.indexQNorm, true);
        if (!ok) {
            return ok;
        }
        const std::size_t maxPools                             = runner.m_options.maxContextTokens / layerCr + 1;
        const std::expected<BufId, compute::ErrorCode> ringBuf = devB.allocate(16ULL * runner.m_config.indexerKeyLength * sizeof(float));
        const std::expected<BufId, compute::ErrorCode> poolBuf = devB.allocate(maxPools * runner.m_config.indexerKeyLength * sizeof(std::uint16_t));
        if (!ringBuf || !poolBuf) {
            return std::unexpected(detail::runnerError("Failed to allocate QSA indexer caches", "alloc_failed"));
        }
        target.idxKRawRing.value   = ringBuf->value;
        target.idxKPoolCache.value = poolBuf->value;
        target.hasQsa              = true;
        runner.m_qsaActive         = true;
        return { };
    }

    /// @brief Loads host/device PLE metadata weights for layer `pfx` (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPleWeights(
        compute::Backend& devB,
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const std::string& pfx,
        LayerWeights& layer)
    {
        const ApiVoid ok6 = uploadDeviceOn(devB, model, pfx + "ple_key.weight", layer.pleKey);
        if (!ok6) {
            return ok6;
        }
        const ApiVoid ok5 = uploadDeviceOn(devB, model, pfx + "ple_value.weight", layer.pleValue);
        if (!ok5) {
            return ok5;
        }
        const ApiVoid ok4 = loadHostF32(model, pfx + "ple_norm_key.weight", layer.pleNormKey);
        if (!ok4) {
            return ok4;
        }
        const ApiVoid ok3 = loadHostF32(model, pfx + "ple_norm_query.weight", layer.pleNormQuery);
        if (!ok3) {
            return ok3;
        }
        const ApiVoid ok2 = loadHostF32(model, pfx + "ple_norm_conv.weight", layer.pleNormConv);
        if (!ok2) {
            return ok2;
        }
        const ApiVoid ok = loadHostF32(model, pfx + "ple_conv1d.weight", layer.pleConv1d);
        if (!ok) {
            return ok;
        }
        const std::size_t histLen = static_cast<std::size_t>(c.pleConvKernel - 1) * c.pleNgramSize;
        layer.pleHistLen          = histLen;
        layer.pleRingHead         = 0;
        layer.pleConvHistory.assign(histLen * static_cast<std::size_t>(c.hcCount) * c.hiddenDim, 0.0F);
        return { };
    }

    /// @brief Loads replicated HC mixer weights onto `devB` (`REQ-019-01`).
    template <typename Target>
    [[nodiscard]] static ApiVoid loadHcWeights(
        compute::Backend& devB,
        const gguf::ShardedModel& model,
        const std::string& pfx,
        const LayerWeights& hostNorms,
        Target& target)
    {
        if (!uploadF32VecOn(devB, hostNorms.hcAttnNorm, target.hcAttnNormDev)) {
            return std::unexpected(detail::runnerError("Failed to upload hc_attn_norm.weight", "upload_failed"));
        }
        target.hcAttnNormElems = hostNorms.hcAttnNorm.size();
        const ApiVoid ok3      = uploadDeviceOn(devB, model, pfx + "hc_attn_down_inject.weight", target.hcAttnDownInject);
        if (!ok3) {
            return ok3;
        }
        const ApiVoid ok2 = uploadDeviceOn(devB, model, pfx + "hc_attn_up.weight", target.hcAttnUp);
        if (!ok2) {
            return ok2;
        }
        if (!uploadF32VecOn(devB, hostNorms.hcFfnNorm, target.hcFfnNormDev)) {
            return std::unexpected(detail::runnerError("Failed to upload hc_ffn_norm.weight", "upload_failed"));
        }
        target.hcFfnNormElems = hostNorms.hcFfnNorm.size();
        const ApiVoid ok      = uploadDeviceOn(devB, model, pfx + "hc_ffn_down_inject.weight", target.hcFfnDownInject);
        if (!ok) {
            return ok;
        }
        return uploadDeviceOn(devB, model, pfx + "hc_ffn_up.weight", target.hcFfnUp);
    }

    /// @brief Computes minimum GPU VRAM budget across all TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::pair<std::size_t, bool> computeMinTpGpuBudget(const Qwen4ExpModelRunner& runner) noexcept
    {
        std::size_t minGpuBudget = std::numeric_limits<std::size_t>::max();
        bool anyGpu              = false;
        for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
            const compute::Backend& b              = *runner.m_devices[r].backend;
            const compute::DeviceTopologyInfo topo = b.deviceTopology();
            if ((b.info().kind == compute::BackendKind::CpuReference) || (b.deviceGlobalMemBytes() == 0)) {
                continue;
            }
            anyGpu                    = true;
            const bool hasDfOnRank    = (r == runner.m_dflashDeviceIdx) && !runner.m_options.dflashModelPath.empty();
            const std::size_t reserve = (2048ULL * 1024ULL * 1024ULL) + (hasDfOnRank ? (1600ULL * 1024ULL * 1024ULL) : 0ULL);
            const std::size_t baseMem = (topo.freeMemBytes > 0) ? topo.freeMemBytes : b.deviceGlobalMemBytes();
            minGpuBudget              = std::min(minGpuBudget, (baseMem > reserve) ? (baseMem - reserve) : 0);
        }
        return { minGpuBudget, anyGpu };
    }

    /// @brief Selects the TP rank with the largest free VRAM headroom for host-bound PLE tensors (`REQ-019-01`).
    [[nodiscard]] static std::size_t selectPleDeviceRank(const Qwen4ExpModelRunner& runner) noexcept
    {
        std::size_t bestRank = 0U;
        std::size_t bestMem  = 0U;
        for (std::size_t r = 0U; r < runner.m_devices.size(); ++r) {
            const compute::Backend& b              = *runner.m_devices[r].backend;
            const compute::DeviceTopologyInfo topo = b.deviceTopology();
            const std::size_t avail                = (topo.freeMemBytes > 0U) ? topo.freeMemBytes : b.deviceGlobalMemBytes();
            if (avail > bestMem) {
                bestMem  = avail;
                bestRank = r;
            }
        }
        return bestRank;
    }

    /// @brief Computes per-rank free VRAM headrooms for TP LM head partitioning (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::pair<std::vector<std::size_t>, std::size_t> computeTpRankHeadrooms(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh)
    {
        std::vector<std::size_t> headroom(sh.tp, 0U);
        std::size_t totalHeadroom = 0U;
        for (std::size_t r = 0U; r < sh.tp; ++r) {
            const compute::Backend& b = *runner.m_devices[r].backend;
            if ((b.info().kind == compute::BackendKind::CpuReference) || (b.deviceGlobalMemBytes() == 0U)) {
                return { headroom, 0U };
            }
            const compute::DeviceTopologyInfo topo = b.deviceTopology();
            const std::size_t baseMem              = (topo.freeMemBytes > 0U) ? topo.freeMemBytes : b.deviceGlobalMemBytes();
            const bool hasDf                       = (r == runner.m_dflashDeviceIdx) && !runner.m_options.dflashModelPath.empty();
            const bool hasPle                      = (r == runner.m_pleDeviceIdx) && sh.hasAnyPle;
            const std::size_t reserve              = (hasDf ? (640ULL * 1024ULL * 1024ULL) : 0ULL) + (hasPle ? (160ULL * 1024ULL * 1024ULL) : 0ULL);
            headroom[r]                            = (baseMem > reserve) ? (baseMem - reserve) : 1U;
            totalHeadroom += headroom[r];
        }
        return { std::move(headroom), totalHeadroom };
    }

    /// @brief Computes VRAM-proportional, 256-row-aligned TP LM head row counts (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::vector<std::size_t> computeTpVocabCounts(
        const Qwen4ExpModelRunner& runner,
        const TpShapes& sh)
    {
        const std::size_t vocab = runner.m_config.vocabSize;
        std::vector<std::size_t> counts(sh.tp, vocab / sh.tp);
        const std::pair<std::vector<std::size_t>, std::size_t> hr = computeTpRankHeadrooms(runner, sh);
        if ((sh.tp <= 1U) || (hr.second == 0U)) {
            const std::size_t rem = vocab % sh.tp;
            for (std::size_t r = 0U; r < rem; ++r) {
                ++counts[r];
            }
            return counts;
        }
        const std::size_t minRows = vocab / (4U * sh.tp);
        std::size_t remaining     = vocab;
        for (std::size_t r = 0U; r + 1U < sh.tp; ++r) {
            const std::size_t maxRows = remaining - minRows * (sh.tp - 1U - r);
            const std::size_t raw     = std::clamp((vocab * hr.first[r]) / hr.second, minRows, maxRows);
            const std::size_t aligned = (raw / 256U) * 256U;
            counts[r]                 = (aligned >= minRows) ? aligned : raw;
            remaining -= counts[r];
        }
        counts[sh.tp - 1U] = remaining;
        return counts;
    }

    /// @brief Loads replicated output HC and row-sharded LM head across TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpOutputShards(Qwen4ExpModelRunner& runner, const TpShapes& sh, bool hasOutputWeight)
    {
        const ApiVoid ok4 = loadHostF32(*runner.m_model, "output_hc_norm.weight", runner.m_outputHcNorm);
        if (!ok4) {
            return ok4;
        }
        runner.m_outputHcNormElems = runner.m_outputHcNorm.size();
        runner.m_outputHcNormShards.assign(sh.tp, compute::invalidBufferId);
        runner.m_outputHcDownShards.resize(sh.tp);
        runner.m_outputHcUpShards.resize(sh.tp);
        runner.m_lmHeadShards.resize(sh.tp);
        runner.m_lmHeadRowOffsets.resize(sh.tp);
        const std::string_view lmHeadName   = hasOutputWeight ? "output.weight" : "token_embd.weight";
        const std::vector<std::size_t> rows = computeTpVocabCounts(runner, sh);
        std::size_t vOff                    = 0;
        for (std::size_t r = 0; r < sh.tp; ++r) {
            compute::Backend& devB       = *runner.m_devices[r].backend;
            const std::size_t vCount     = rows[r];
            runner.m_lmHeadRowOffsets[r] = vOff;
            if (!uploadF32VecOn(devB, runner.m_outputHcNorm, runner.m_outputHcNormShards[r])) {
                return std::unexpected(detail::runnerError("Failed to upload TP output_hc_norm", "upload_failed"));
            }
            const ApiVoid ok3 = uploadDeviceOn(devB, *runner.m_model, "output_hc_down.weight", runner.m_outputHcDownShards[r]);
            if (!ok3) {
                return ok3;
            }
            const ApiVoid ok2 = uploadDeviceOn(devB, *runner.m_model, "output_hc_up.weight", runner.m_outputHcUpShards[r]);
            if (!ok2) {
                return ok2;
            }
            const ApiVoid ok = uploadRowSliceOn(devB, *runner.m_model, lmHeadName, SliceRange { vOff, vCount }, runner.m_lmHeadShards[r]);
            if (!ok) {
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
        compute::Backend& devB = *runner.m_devices[rank].backend;
        const ApiVoid ok7      = uploadDeltaNetQkvGateShardOn(runner, sh, pfx + "attn_qkv_gate.weight", rank, target.attnQkvGate);
        if (!ok7) {
            return ok7;
        }
        const ApiVoid ok6 = uploadDeltaNetBetaAlphaShardOn(runner, sh, pfx + "ssm_beta_alpha.weight", rank, target.ssmBetaAlpha);
        if (!ok6) {
            return ok6;
        }
        const ApiVoid ok5 = uploadDeltaNetConv1dShardOn(runner, sh, pfx + "ssm_conv1d.weight", rank, target.ssmConv1d);
        if (!ok5) {
            return ok5;
        }
        const ApiVoid ok4 = uploadDeltaNetVecShardOn(runner, sh, pfx + "ssm_dt.bias", rank, target.ssmDtBias);
        if (!ok4) {
            return ok4;
        }
        const ApiVoid ok3 = uploadDeltaNetVecShardOn(runner, sh, pfx + "ssm_a", rank, target.ssmA);
        if (!ok3) {
            return ok3;
        }
        const ApiVoid ok2 = uploadDeviceOn(devB, *runner.m_model, pfx + "ssm_norm.weight", target.ssmNorm, true);
        if (!ok2) {
            return ok2;
        }
        const ApiVoid ok = uploadDeltaNetSsmOutShardOn(runner, sh, pfx + "ssm_out.weight", rank, target.ssmOut);
        if (!ok) {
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
        compute::Backend& devB = *runner.m_devices[rank].backend;
        const ApiVoid ok6      = uploadRowSliceOn(devB, *runner.m_model, pfx + "attn_q.weight", SliceRange { rank * sh.localQDim * 2, sh.localQDim * 2 }, target.attnQ);
        if (!ok6) {
            return ok6;
        }
        const ApiVoid ok5 = uploadRowSliceOn(devB, *runner.m_model, pfx + "attn_k.weight", SliceRange { rank * sh.localKvDim, sh.localKvDim }, target.attnK);
        if (!ok5) {
            return ok5;
        }
        const ApiVoid ok4 = uploadRowSliceOn(devB, *runner.m_model, pfx + "attn_v.weight", SliceRange { rank * sh.localKvDim, sh.localKvDim }, target.attnV);
        if (!ok4) {
            return ok4;
        }
        const ApiVoid ok3 = uploadColSliceOn(devB, *runner.m_model, pfx + "attn_output.weight", SliceRange { rank * sh.localQDim, sh.localQDim }, target.attnOutput);
        if (!ok3) {
            return ok3;
        }
        const ApiVoid ok2 = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_q_norm.weight", target.attnQNorm, true);
        if (!ok2) {
            return ok2;
        }
        const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + "attn_k_norm.weight", target.attnKNorm, true);
        if (!ok) {
            return ok;
        }
        const std::size_t growStep                        = std::max<std::size_t>(1, runner.m_options.kvGrowStep);
        const std::size_t initKvCap                       = runner.m_options.kvGrow ? std::min<std::size_t>(runner.m_options.maxContextTokens, growStep) : runner.m_options.maxContextTokens;
        const std::expected<BufId, compute::ErrorCode> kc = devB.allocate(initKvCap * sh.localKvRowBytes);
        const std::expected<BufId, compute::ErrorCode> vc = devB.allocate(initKvCap * sh.localKvRowBytes);
        if (!kc || !vc) {
            return std::unexpected(detail::runnerError("Failed to allocate TP KV cache", "alloc_failed"));
        }
        target.kCache.value = kc->value;
        target.vCache.value = vc->value;
        target.kvCapacity   = initKvCap;
        return { };
    }

    /// @brief Bundled arguments for `loadTpMoeShard` (`REQ-008`, `REQ-019-01`, `CC-002`).
    struct TpMoeLoadArgs {
        const TpShapes& sh;
        const std::string& pfx;
        std::size_t rank { 0 };
        bool loadMoe { false };
    };

    /// @brief Uploads sharded routed MoE 3D experts and router weights for one TP rank (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpRoutedMoeShard(
        Qwen4ExpModelRunner& runner,
        compute::Backend& devB,
        LayerWeights& layer,
        const TpMoeLoadArgs& args)
    {
        const std::optional<gguf::TensorRef> gRef = runner.m_model->findTensor(args.pfx + "ffn_gate_exps.weight");
        const std::optional<gguf::TensorRef> uRef = runner.m_model->findTensor(args.pfx + "ffn_up_exps.weight");
        const std::optional<gguf::TensorRef> dRef = runner.m_model->findTensor(args.pfx + "ffn_down_exps.weight");
        if (!gRef.has_value() || !uRef.has_value() || !dRef.has_value()) {
            return { };
        }
        LayerShard& target = layer.shards[args.rank];
        const SliceRange r { args.rank * args.sh.localFf, args.sh.localFf };
        const ApiVoid ok3 = uploadMoe3DRowShardOn(devB, *gRef, r, target.gateExpsDev);
        if (!ok3.has_value()) {
            return ok3;
        }
        const ApiVoid ok2 = uploadMoe3DRowShardOn(devB, *uRef, r, target.upExpsDev);
        if (!ok2.has_value()) {
            return ok2;
        }
        const ApiVoid ok = uploadMoe3DColShardOn(devB, *dRef, r, target.downExpsDev);
        if (!ok.has_value()) {
            return ok;
        }
        const bool routersOk = uploadF32VecOn(devB, layer.routerWeight, target.routerWeightDev.id)
            && uploadF32VecOn(devB, layer.sharedGateWeight, target.sharedGateWeightDev.id);
        if (!routersOk) {
            return std::unexpected(detail::runnerError("Failed to upload TP MoE router weights", "upload_failed"));
        }
        const Qwen4ExpConfig& c    = runner.m_config;
        target.routerWeightDev     = DeviceWeight { .id = target.routerWeightDev.id, .type = gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
        target.sharedGateWeightDev = DeviceWeight { .id = target.sharedGateWeightDev.id, .type = gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
        target.moeOnDevice         = true;
        return { };
    }

    /// @brief Uploads sharded shared-expert and optional routed MoE weights for one TP rank (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpMoeShard(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        const TpMoeLoadArgs& args)
    {
        compute::Backend& devB = *runner.m_devices[args.rank].backend;
        LayerShard& target     = layer.shards[args.rank];
        const SliceRange shR { args.rank * args.sh.localShFfn, args.sh.localShFfn };
        const ApiVoid ok6 = uploadRowSliceOn(devB, *runner.m_model, args.pfx + "ffn_gate_shexp.weight", shR, target.gateShexp);
        if (!ok6.has_value()) {
            return ok6;
        }
        const ApiVoid ok5 = uploadRowSliceOn(devB, *runner.m_model, args.pfx + "ffn_up_shexp.weight", shR, target.upShexp);
        if (!ok5.has_value()) {
            return ok5;
        }
        const ApiVoid ok4 = uploadColSliceOn(devB, *runner.m_model, args.pfx + "ffn_down_shexp.weight", shR, target.downShexp);
        if (!ok4.has_value()) {
            return ok4;
        }
        return args.loadMoe ? loadTpRoutedMoeShard(runner, devB, layer, args) : ApiVoid { };
    }

    /// @brief Loads one TP rank slice of trunk layer `i` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpRankSlice(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        const TpMoeLoadArgs& args,
        std::uint32_t layerCr)
    {
        LayerShard& target = layer.shards[args.rank];
        target.deviceIdx   = args.rank;
        ++runner.m_perDeviceLayerCounts[args.rank];
        const ApiVoid ok = loadHcWeights(*runner.m_devices[args.rank].backend, *runner.m_model, args.pfx, layer, target);
        if (!ok.has_value()) {
            return ok;
        }
        const ApiVoid attn = layer.isRecurrent ? loadTpDeltaNetShard(runner, args.sh, args.pfx, args.rank, target) : loadTpFullAttnShard(runner, args.sh, args.pfx, args.rank, target);
        if (!attn.has_value()) {
            return attn;
        }
        if (!layer.isRecurrent) {
            const ApiVoid qsa = loadQsaInto(runner, *runner.m_devices[args.rank].backend, args.pfx, layerCr, target);
            if (!qsa.has_value()) {
                return qsa;
            }
            layer.hasQsa = layer.hasQsa || target.hasQsa;
        }
        return loadTpMoeShard(runner, layer, args);
    }

    /// @brief Releases page-cache pages for uploaded TP layer tensors (`REQ-008`, `REQ-019-01`).
    static void releaseTpUploadedLayerPages(
        const gguf::ShardedModel& model,
        const std::string& pfx,
        bool isRecurrent,
        bool loadMoe) noexcept
    {
        const auto dropOne = [&model, &pfx](std::string_view suffix) noexcept {
            const std::optional<gguf::TensorRef> ref = model.findTensor(pfx + std::string(suffix));
            if (ref.has_value()) {
                model.releaseTensorPages(*ref);
            }
        };
        dropOne("ffn_gate_shexp.weight");
        dropOne("ffn_up_shexp.weight");
        dropOne("ffn_down_shexp.weight");
        if (isRecurrent) {
            dropOne("attn_qkv_gate.weight");
            dropOne("ssm_beta_alpha.weight");
            dropOne("ssm_out.weight");
        } else {
            dropOne("attn_q.weight");
            dropOne("attn_k.weight");
            dropOne("attn_v.weight");
            dropOne("attn_output.weight");
        }
        if (loadMoe) {
            dropOne("ffn_gate_exps.weight");
            dropOne("ffn_up_exps.weight");
            dropOne("ffn_down_exps.weight");
        }
    }

    /// @brief Loads one trunk layer across all TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpLayer(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::uint32_t i,
        bool loadMoe)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::string pfx   = "blk." + std::to_string(i) + ".";
        LayerWeights& layer     = runner.m_layers[i];
        layer.deviceIdx         = runner.m_pleDeviceIdx;
        layer.isRecurrent       = c.recurrentLayers[i];
        layer.hasPle            = c.pleLayers[i];
        layer.shards.resize(sh.tp);
        const ApiVoid ok2 = loadHostLayerMeta(*runner.m_model, pfx, layer);
        if (!ok2.has_value()) {
            return ok2;
        }
        if (layer.hasPle) {
            const ApiVoid ok = loadPpLayerPle(*runner.m_devices[runner.m_pleDeviceIdx].backend, *runner.m_model, c, pfx, layer);
            if (!ok.has_value()) {
                return ok;
            }
        }
        const std::uint32_t layerCr = (i < c.indexerCompressRatios.size()) ? c.indexerCompressRatios[i] : c.indexerCompressRatio;
        for (std::size_t r = 0; r < sh.tp; ++r) {
            const ApiVoid rk = loadTpRankSlice(runner, layer, TpMoeLoadArgs { sh, pfx, r, loadMoe }, layerCr);
            if (!rk.has_value()) {
                return rk;
            }
        }
        if (runner.m_devices[0].backend->info().kind != compute::BackendKind::CpuReference) {
            releaseTpUploadedLayerPages(*runner.m_model, pfx, layer.isRecurrent, loadMoe);
        }
        return { };
    }

    /// @brief Allocates core Hyper-Connection scratch buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocHcOnlyScratch(
        compute::Backend& devB,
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
        compute::Backend& devB,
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

    /// @brief Allocates a descriptor table of F32 device buffers (`REQ-019-01`).
    template <std::size_t N>
    [[nodiscard]] static bool allocF32OnTable(compute::Backend& devB, const std::array<std::pair<std::size_t, BufId*>, N>& specs) noexcept
    {
        return std::all_of(specs.begin(), specs.end(), [&devB](const std::pair<std::size_t, BufId*>& s) noexcept {
            return allocF32On(devB, s.first, *s.second);
        });
    }

    /// @brief Allocates recurrent, attention, and shared-expert scratch buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocLayerScratch(
        compute::Backend& devB,
        const TpShapes& sh,
        DeviceSlot& slot) noexcept
    {
        const std::array<std::pair<std::size_t, BufId*>, 21> specs { {
            { sh.localConvDim + sh.localValDim, &slot.bufQkvGate },
            { sh.localConvDim, &slot.bufQkv },
            { sh.localValDim, &slot.bufZGate },
            { sh.localSsmV * 2, &slot.bufBetaAlpha },
            { sh.localSsmV, &slot.bufBetaRaw },
            { sh.localSsmV, &slot.bufAlphaRaw },
            { sh.localConvDim, &slot.bufConvOut },
            { sh.localValDim, &slot.bufGdnQ },
            { sh.localValDim, &slot.bufGdnK },
            { sh.localValDim, &slot.bufGdnV },
            { sh.localSsmV, &slot.bufDecay },
            { sh.localSsmV, &slot.bufBeta },
            { sh.localValDim, &slot.bufGdnOut },
            { sh.localQDim * 2, &slot.bufQFull },
            { sh.localQDim, &slot.bufQ },
            { sh.localQDim, &slot.bufQGate },
            { sh.localKvDim, &slot.bufK },
            { sh.localKvDim, &slot.bufV },
            { sh.localQDim, &slot.bufAttnOut },
            { sh.localShFfn, &slot.bufShGate },
            { sh.localShFfn, &slot.bufShUp },
        } };
        return allocF32OnTable(devB, specs) && (slot.bufAttnOut != compute::invalidBufferId);
    }

    /// @brief Allocates output logits and sampling index buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocOutputScratch(compute::Backend& devB, std::size_t vocabRows, DeviceSlot& slot) noexcept
    {
        if (!allocF32On(devB, vocabRows, slot.bufLogits)
            || !allocF32On(devB, 1, slot.bufArgmaxVal)
            || !allocF32On(devB, 256, slot.bufTopKVals)) {
            return false;
        }
        const std::expected<BufId, compute::ErrorCode> idxBuf     = devB.allocate(sizeof(std::uint32_t));
        const std::expected<BufId, compute::ErrorCode> topKIdsBuf = devB.allocate(256 * sizeof(std::uint32_t));
        if (!idxBuf || !topKIdsBuf) {
            return false;
        }
        slot.bufArgmaxIdx.value = idxBuf->value;
        slot.bufTopKIds.value   = topKIdsBuf->value;
        return true;
    }

    /// @brief Allocates MTP scratch buffers on `slot` (`REQ-019-01`).
    [[nodiscard]] static bool allocMtpScratch(compute::Backend& devB, const Qwen4ExpConfig& c, std::size_t hcDim, DeviceSlot& slot) noexcept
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
        if (!runner.m_qsaActive || (c.indexerHeadCount == 0) || (c.indexerKeyLength == 0) || (c.indexerCompressRatio == 0) || (c.indexerTopK == 0)) {
            return { };
        }
        const std::size_t idxDim   = c.indexerKeyLength;
        const std::size_t topPools = c.indexerTopK / c.indexerCompressRatio;
        const std::size_t maxSel   = topPools * c.indexerCompressRatio + (c.indexerCompressRatio - 1);
        for (std::size_t d = 0; d < runner.m_devices.size(); ++d) {
            if (runner.m_perDeviceLayerCounts[d] == 0) {
                continue;
            }
            DeviceSlot& slot       = runner.m_devices[d];
            compute::Backend& devB = *slot.backend;
            if (!allocF32On(devB, idxDim, slot.bufIdxKRaw) || !allocF32On(devB, static_cast<std::size_t>(c.indexerHeadCount) * idxDim, slot.bufIdxQ)) {
                return std::unexpected(detail::runnerError("Failed to allocate QSA scratch buffers", "alloc_failed"));
            }
            const std::expected<BufId, compute::ErrorCode> si = devB.allocate(maxSel * sizeof(std::uint32_t));
            const std::expected<BufId, compute::ErrorCode> sc = devB.allocate(sizeof(std::uint32_t));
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
        if (hasAnyPle && (pleTotalDim > 0)) {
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
    [[nodiscard]] static bool hasMtpTensors(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const Qwen4ExpRunnerOptions& opts, const std::string& mtpPfx) noexcept
    {
        return opts.enableMtp && opts.dflashModelPath.empty() && (c.numMtpLayers >= 1)
            && model.findTensor(mtpPfx + "nextn.enorm.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hnorm.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.eh_proj.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hc_head_norm.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hc_head_down.weight").has_value()
            && model.findTensor(mtpPfx + "nextn.hc_head_up.weight").has_value()
            && model.findTensor(mtpPfx + "attn_q.weight").has_value()
            && model.findTensor(mtpPfx + "ffn_gate_exps.weight").has_value();
    }

    /// @brief Uploads host MTP norms and metadata arrays for TP setup (`REQ-008`, `REQ-019-01`).
    struct TpMtpNorms {
        std::vector<float> eNorm;
        std::vector<float> hNorm;
        std::vector<float> hcHeadNorm;
    };

    /// @brief Loads host MTP norm vectors and prepares shard slots (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid initTpMtpHostNorms(
        const gguf::ShardedModel& model,
        const std::string& mtpPfx,
        std::size_t tp,
        MtpBlock& mtp,
        TpMtpNorms& norms)
    {
        const ApiVoid ok1 = loadHostF32(model, mtpPfx + "nextn.enorm.weight", norms.eNorm);
        if (!ok1.has_value()) {
            return ok1;
        }
        const ApiVoid ok2 = loadHostF32(model, mtpPfx + "nextn.hnorm.weight", norms.hNorm);
        if (!ok2.has_value()) {
            return ok2;
        }
        const ApiVoid ok3 = loadHostF32(model, mtpPfx + "nextn.hc_head_norm.weight", norms.hcHeadNorm);
        if (!ok3.has_value()) {
            return ok3;
        }
        mtp.eNormElems      = norms.eNorm.size();
        mtp.hNormElems      = norms.hNorm.size();
        mtp.hcHeadNormElems = norms.hcHeadNorm.size();
        mtp.eNormShards.assign(tp, compute::invalidBufferId);
        mtp.hNormShards.assign(tp, compute::invalidBufferId);
        mtp.ehProjShards.resize(tp);
        mtp.hcHeadNormShards.assign(tp, compute::invalidBufferId);
        mtp.hcHeadDownShards.resize(tp);
        mtp.hcHeadUpShards.resize(tp);
        mtp.layer.shards.resize(tp);
        return loadHostLayerMeta(model, mtpPfx, mtp.layer);
    }

    /// @brief Uploads one TP rank's MTP norms, projections, attention, MoE, and scratch (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpMtpRank(
        Qwen4ExpModelRunner& runner,
        const TpMoeLoadArgs& args,
        const TpMtpNorms& norms,
        MtpBlock& mtp)
    {
        compute::Backend& devB = *runner.m_devices[args.rank].backend;
        const bool normsOk     = uploadF32VecOn(devB, norms.eNorm, mtp.eNormShards[args.rank])
            && uploadF32VecOn(devB, norms.hNorm, mtp.hNormShards[args.rank])
            && uploadF32VecOn(devB, norms.hcHeadNorm, mtp.hcHeadNormShards[args.rank]);
        if (!normsOk) {
            return std::unexpected(detail::runnerError("Failed to upload TP MTP norm weights", "upload_failed"));
        }
        const ApiVoid ok1 = uploadDeviceOn(devB, *runner.m_model, args.pfx + "nextn.eh_proj.weight", mtp.ehProjShards[args.rank]);
        if (!ok1.has_value()) {
            return ok1;
        }
        const ApiVoid ok2 = uploadDeviceOn(devB, *runner.m_model, args.pfx + "nextn.hc_head_down.weight", mtp.hcHeadDownShards[args.rank]);
        if (!ok2.has_value()) {
            return ok2;
        }
        const ApiVoid ok3 = uploadDeviceOn(devB, *runner.m_model, args.pfx + "nextn.hc_head_up.weight", mtp.hcHeadUpShards[args.rank]);
        if (!ok3.has_value()) {
            return ok3;
        }
        mtp.layer.shards[args.rank].deviceIdx = args.rank;
        const ApiVoid ok4                     = loadHcWeights(devB, *runner.m_model, args.pfx, mtp.layer, mtp.layer.shards[args.rank]);
        if (!ok4.has_value()) {
            return ok4;
        }
        const ApiVoid ok5 = loadTpFullAttnShard(runner, args.sh, args.pfx, args.rank, mtp.layer.shards[args.rank]);
        if (!ok5.has_value()) {
            return ok5;
        }
        const ApiVoid ok6 = loadTpMoeShard(runner, mtp.layer, args);
        if (!ok6.has_value()) {
            return ok6;
        }
        return allocMtpScratch(devB, runner.m_config, args.sh.hcDim, runner.m_devices[args.rank])
            ? ApiVoid { }
            : std::unexpected(detail::runnerError("Failed to allocate TP MTP scratch buffers", "alloc_failed"));
    }

    /// @brief Loads native Qwen4 MTP block sharded across TP ranks (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadTpMtp(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::size_t perRankUsed,
        const std::pair<std::size_t, bool>& gpuBudget)
    {
        const Qwen4ExpConfig& c  = runner.m_config;
        const std::string mtpPfx = "blk." + std::to_string(c.numLayers) + ".";
        if (!hasMtpTensors(*runner.m_model, c, runner.m_options, mtpPfx) || !hasSupportedMoeRefs(*runner.m_model, mtpPfx)) {
            return { };
        }
        const gguf::TensorRef gRef    = *runner.m_model->findTensor(mtpPfx + "ffn_gate_exps.weight");
        const gguf::TensorRef uRef    = *runner.m_model->findTensor(mtpPfx + "ffn_up_exps.weight");
        const gguf::TensorRef dRef    = *runner.m_model->findTensor(mtpPfx + "ffn_down_exps.weight");
        const std::size_t mtpShardMoe = (gRef.data.size() + uRef.data.size() + dRef.data.size()) / sh.tp;
        if (gpuBudget.second && (perRankUsed + mtpShardMoe > gpuBudget.first)) {
            return { };
        }
        MtpBlock mtp;
        TpMtpNorms norms;
        const ApiVoid initOk = initTpMtpHostNorms(*runner.m_model, mtpPfx, sh.tp, mtp, norms);
        if (!initOk.has_value()) {
            return initOk;
        }
        for (std::size_t r = 0; r < sh.tp; ++r) {
            const ApiVoid rk = loadTpMtpRank(runner, TpMoeLoadArgs { sh, mtpPfx, r, true }, norms, mtp);
            if (!rk.has_value()) {
                return rk;
            }
        }
        runner.m_mtp       = std::move(mtp);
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
                        && (raw->m_tpGen.load(std::memory_order_acquire) == seen)) {
                        std::this_thread::yield();
                    }
                    if (raw->m_tpStop.load(std::memory_order_acquire)) {
                        return;
                    }
                    seen                = raw->m_tpGen.load(std::memory_order_acquire);
                    raw->m_tpResults[r] = (*raw->m_tpTask)(r);
                    raw->m_tpPending.fetch_sub(1, std::memory_order_release);
                }
            });
        }
    }

    /// @brief Allocates scratch buffers on one TP rank (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid allocOneTpRankScratch(Qwen4ExpModelRunner& runner, const TpShapes& sh, std::size_t rank)
    {
        DeviceSlot& slot       = runner.m_devices[rank];
        compute::Backend& devB = *slot.backend;
        const bool coreOk      = allocHcOnlyScratch(devB, runner.m_config, sh.hcDim, slot)
            && allocMoeOnlyScratch(devB, runner.m_config, sh.localFf, slot)
            && allocLayerScratch(devB, sh, slot)
            && allocOutputScratch(devB, runner.m_lmHeadShards[rank].rows, slot);
        if (!coreOk) {
            return std::unexpected(detail::runnerError("Failed to allocate TP device scratch buffers", "alloc_failed"));
        }
        const std::expected<BufId, compute::ErrorCode> expIdsBuf = devB.allocate(static_cast<std::size_t>(runner.m_config.expertUsedCount) * sizeof(std::uint32_t));
        if (!expIdsBuf.has_value()) {
            return std::unexpected(detail::runnerError("Failed to allocate TP expert index buffer", "alloc_failed"));
        }
        slot.bufExpIds.value = expIdsBuf->value;
        if ((rank == runner.m_pleDeviceIdx) && sh.hasAnyPle && (sh.pleTotalDim > 0)) {
            const std::array<std::pair<std::size_t, BufId*>, 5> pleSpecs { {
                { sh.pleTotalDim, &slot.bufPleEmb },
                { sh.hcDim, &slot.bufPleKey },
                { runner.m_config.hiddenDim, &slot.bufPleVal },
                { sh.hcDim, &slot.bufPleGated },
                { sh.hcDim, &slot.bufPleConvIn },
            } };
            if (!allocF32OnTable(devB, pleSpecs)) {
                return std::unexpected(detail::runnerError("Failed to allocate TP PLE scratch buffers", "alloc_failed"));
            }
        }
        return { };
    }

    /// @brief Allocates TP scratch buffers and resizes TP host staging arrays (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid allocAllTpScratch(Qwen4ExpModelRunner& runner, const TpShapes& sh)
    {
        for (std::size_t r = 0; r < sh.tp; ++r) {
            const ApiVoid ok = allocOneTpRankScratch(runner, sh, r);
            if (!ok.has_value()) {
                return ok;
            }
        }
        const ApiVoid qsa = allocQsaScratchAll(runner);
        if (!qsa.has_value()) {
            return qsa;
        }
        resizeHostBuffers(runner, sh.hcDim, sh.pleTotalDim, sh.hasAnyPle);
        const std::size_t batchCap = std::clamp<std::size_t>(runner.m_options.maxPrefillBatch, 1U, Qwen4ExpModelRunner::kMaxPrefillBatch);
        runner.m_hTpPartials.assign(sh.tp, std::vector<float>(batchCap * runner.m_config.hiddenDim));
        runner.m_hTpPartialsF16.assign(sh.tp, std::vector<std::uint16_t>(batchCap * runner.m_config.hiddenDim));
        runner.m_hTpReduced.assign(batchCap * runner.m_config.hiddenDim, 0.0F);
        runner.m_hTpReducedF16.assign(batchCap * runner.m_config.hiddenDim, 0U);
        runner.m_tpResults.assign(sh.tp, ApiVoid { });
        return { };
    }

    /// @brief Estimates PLE tensor and ring bytes for one TP layer (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t measureTpPleBytes(
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const TpShapes& sh,
        const std::string& pfx) noexcept
    {
        const std::size_t histLen = (c.pleConvKernel > 1U) ? static_cast<std::size_t>(c.pleConvKernel - 1U) * c.pleNgramSize : 0U;
        return tensorDeviceBytes(model, pfx + "ple_key.weight")
            + tensorDeviceBytes(model, pfx + "ple_value.weight")
            + tensorDeviceBytes(model, pfx + "ple_norm_key.weight", true)
            + tensorDeviceBytes(model, pfx + "ple_norm_query.weight", true)
            + tensorDeviceBytes(model, pfx + "ple_norm_conv.weight", true)
            + tensorDeviceBytes(model, pfx + "ple_conv1d.weight", true)
            + histLen * sh.hcDim * sizeof(float);
    }

    /// @brief Estimates sharded per-rank dense bytes for one TP trunk layer (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t measureTpDenseLayerBytes(
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const TpShapes& sh,
        std::uint32_t i,
        std::size_t maxCtx) noexcept
    {
        const std::string pfx    = "blk." + std::to_string(i) + ".";
        const std::size_t shSexp = (tensorDeviceBytes(model, pfx + "ffn_gate_shexp.weight")
                                       + tensorDeviceBytes(model, pfx + "ffn_up_shexp.weight")
                                       + tensorDeviceBytes(model, pfx + "ffn_down_shexp.weight"))
            / sh.tp;
        std::size_t total = tensorDeviceBytes(model, pfx + "hc_attn_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "hc_attn_down_inject.weight")
            + tensorDeviceBytes(model, pfx + "hc_attn_up.weight")
            + tensorDeviceBytes(model, pfx + "hc_ffn_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "hc_ffn_down_inject.weight")
            + tensorDeviceBytes(model, pfx + "hc_ffn_up.weight")
            + shSexp;
        if (c.pleLayers[i]) {
            total += measureTpPleBytes(model, c, sh, pfx);
        }
        if (c.recurrentLayers[i]) {
            const std::size_t shRec = (tensorDeviceBytes(model, pfx + "attn_qkv_gate.weight")
                                          + tensorDeviceBytes(model, pfx + "ssm_beta_alpha.weight")
                                          + tensorDeviceBytes(model, pfx + "ssm_conv1d.weight", true)
                                          + tensorDeviceBytes(model, pfx + "ssm_dt.bias", true)
                                          + tensorDeviceBytes(model, pfx + "ssm_a", true)
                                          + tensorDeviceBytes(model, pfx + "ssm_out.weight"))
                / sh.tp;
            return total + shRec + tensorDeviceBytes(model, pfx + "ssm_norm.weight", true)
                + sh.localConvDim * (c.ssmConvKernel - 1U) * sizeof(float)
                + sh.localSsmV * c.ssmStateSize * c.ssmStateSize * sizeof(float);
        }
        const std::size_t shAttn = (tensorDeviceBytes(model, pfx + "attn_q.weight")
                                       + tensorDeviceBytes(model, pfx + "attn_k.weight")
                                       + tensorDeviceBytes(model, pfx + "attn_v.weight")
                                       + tensorDeviceBytes(model, pfx + "attn_output.weight"))
            / sh.tp;
        return total + shAttn + tensorDeviceBytes(model, pfx + "attn_q_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "attn_k_norm.weight", true) + 2ULL * maxCtx * sh.localKvRowBytes;
    }

    /// @brief Estimates replicated QSA indexer bytes for one TP layer (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t measureTpQsaBytes(
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const Qwen4ExpRunnerOptions& opts,
        std::uint32_t i) noexcept
    {
        const std::string pfx       = "blk." + std::to_string(i) + ".";
        const std::uint32_t layerCr = (i < c.indexerCompressRatios.size()) ? c.indexerCompressRatios[i] : c.indexerCompressRatio;
        if (c.recurrentLayers[i]) {
            return 0U;
        }
        if (!hasQsaTensors(model, c, opts, pfx, layerCr)) {
            return 0U;
        }
        const std::size_t maxPools = opts.maxContextTokens / layerCr + 1U;
        return tensorDeviceBytes(model, pfx + "indexer.k_proj.weight")
            + tensorDeviceBytes(model, pfx + "indexer.q_proj.weight")
            + tensorDeviceBytes(model, pfx + "indexer.k_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "indexer.q_norm.weight", true)
            + (16ULL * c.indexerKeyLength * sizeof(float))
            + (maxPools * c.indexerKeyLength * sizeof(std::uint16_t));
    }

    /// @brief Estimates total sharded per-rank base VRAM footprint before routed MoE (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t measureTpRankBaseBytes(
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const TpShapes& sh,
        const Qwen4ExpRunnerOptions& opts,
        bool hasOutputWeight) noexcept
    {
        constexpr std::size_t kScratchBytes = 64ULL * 1024ULL * 1024ULL;
        const std::size_t lmBytes           = hasOutputWeight ? tensorDeviceBytes(model, "output.weight") : tensorDeviceBytes(model, "token_embd.weight");
        std::size_t total                   = tensorDeviceBytes(model, "output_hc_norm.weight", true)
            + tensorDeviceBytes(model, "output_hc_down.weight")
            + tensorDeviceBytes(model, "output_hc_up.weight")
            + (lmBytes / sh.tp)
            + kScratchBytes;
        const std::size_t initKvCap = opts.kvGrow ? std::min<std::size_t>(opts.maxContextTokens, std::max<std::size_t>(1, opts.kvGrowStep)) : opts.maxContextTokens;
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            total += measureTpDenseLayerBytes(model, c, sh, i, initKvCap);
            total += measureTpQsaBytes(model, c, opts, i);
        }
        return total;
    }

    /// @brief Loads all TP trunk layers within the per-rank VRAM budget (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> loadAllTpLayers(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        const LayerFootprints& fp,
        const std::pair<std::size_t, bool>& gpuBudget,
        bool hasOutputWeight)
    {
        std::size_t perRankUsed     = measureTpRankBaseBytes(*runner.m_model, runner.m_config, sh, runner.m_options, hasOutputWeight);
        const std::size_t targetMoe = runner.m_options.gpuMoeLayers.has_value()
            ? std::min<std::size_t>(*runner.m_options.gpuMoeLayers, runner.m_config.numLayers)
            : (gpuBudget.second ? runner.m_config.numLayers : 0);
        runner.m_layers.resize(runner.m_config.numLayers);
        for (std::uint32_t i = 0; i < runner.m_config.numLayers; ++i) {
            const std::size_t shardMoeNeed = fp.moeBytes[i] / sh.tp;
            const bool supported           = fp.moeSupported[i];
            const bool fits                = !gpuBudget.second || runner.m_options.gpuMoeLayers.has_value() || ((perRankUsed + shardMoeNeed) <= gpuBudget.first);
            const bool loadMoe             = supported && (runner.m_gpuMoeLayerCount < targetMoe) && fits;
            const ApiVoid ok               = loadTpLayer(runner, sh, i, loadMoe);
            if (!ok.has_value()) {
                return std::unexpected(ok.error());
            }
            if (loadMoe) {
                ++runner.m_gpuMoeLayerCount;
                perRankUsed += shardMoeNeed;
            }
            logLayerLoadProgress(i + 1U, runner.m_config.numLayers, 0U);
        }
        return perRankUsed;
    }

    /// @brief Assigns resolved TP dimensions to `runner` (`REQ-008`, `REQ-019-01`).
    static void applyTpShapes(Qwen4ExpModelRunner& runner, const TpShapes& sh) noexcept
    {
        runner.m_tensorParallel  = true;
        runner.m_tpSize          = sh.tp;
        runner.m_tpLocalQHeads   = sh.localQHeads;
        runner.m_tpLocalKVHeads  = sh.localKVHeads;
        runner.m_tpLocalSsmG     = sh.localSsmG;
        runner.m_tpLocalSsmV     = sh.localSsmV;
        runner.m_tpLocalExpFfn   = sh.localFf;
        runner.m_tpLocalShFfn    = sh.localShFfn;
        runner.m_outputDeviceIdx = 0;
    }

    /// @brief Auto-clamps TP prefill chunk size after weight load when remaining GPU budget is tight (`< 2 GiB`, `REQ-019-06`).
    static void clampTpPrefillBatchAfterLoad(
        Qwen4ExpModelRunner& runner,
        std::size_t usedPerRank,
        std::pair<std::size_t, bool> gpuBudget) noexcept
    {
        if (!gpuBudget.second) {
            return;
        }
        const std::size_t remaining = gpuBudget.first - std::min(gpuBudget.first, usedPerRank);
        if (remaining < (2ULL * 1024ULL * 1024ULL * 1024ULL)) {
            runner.m_options.maxPrefillBatch = std::min<std::size_t>(runner.m_options.maxPrefillBatch, 512U);
        }
    }

    /// @brief Loads either DFlash2 (with full LM head on GPU 1) or native MTP for TP mode (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static ApiVoid loadTpSpecHead(
        Qwen4ExpModelRunner& runner,
        const TpShapes& sh,
        std::size_t used,
        std::pair<std::size_t, bool> gpuBudget,
        bool hasOutputWeight)
    {
        if (runner.m_options.dflashModelPath.empty()) {
            return loadTpMtp(runner, sh, used, gpuBudget);
        }
        // REQ-021-02: pin DFlash2 and full unsharded LM head onto GPU 1 in TP mode.
        const std::string_view lmName = hasOutputWeight ? "output.weight" : "token_embd.weight";
        const ApiVoid lmOk            = uploadDeviceOn(*runner.m_devices[runner.m_dflashDeviceIdx].backend, *runner.m_model, lmName, runner.m_dflashLmHead);
        return lmOk.has_value() ? loadDflashDrafter(runner) : lmOk;
    }

    /// @brief Auto-clamps TP prefill chunk size before scratch allocation when any GPU has `< 14 GiB` free VRAM (`REQ-019-06`).
    static void clampTpPrefillBatchForFreeVram(Qwen4ExpModelRunner& runner) noexcept
    {
        constexpr std::size_t kTightFreeVram = 14ULL * 1024ULL * 1024ULL * 1024ULL;
        for (const DeviceSlot& slot : runner.m_devices) {
            const compute::Backend& b = *slot.backend;
            if ((b.info().kind == compute::BackendKind::CpuReference) || (b.deviceGlobalMemBytes() == 0U)) {
                continue;
            }
            const compute::DeviceTopologyInfo topo = b.deviceTopology();
            const std::size_t freeBytes            = (topo.freeMemBytes > 0U) ? topo.freeMemBytes : b.deviceGlobalMemBytes();
            if (freeBytes < kTightFreeVram) {
                runner.m_options.maxPrefillBatch = std::min<std::size_t>(runner.m_options.maxPrefillBatch, 512U);
                return;
            }
        }
    }

    /// @brief Completes tensor-parallel initialization (`REQ-008`, `REQ-019-01`, `REQ-021-02`).
    [[nodiscard]] static ApiVoid initializeTensorParallel(
        Qwen4ExpModelRunner& runner,
        const LayerFootprints& fp,
        bool hasOutputWeight)
    {
        const std::expected<TpShapes, herald::types::APIError> sh = validateTpShapes(runner.m_config, runner.m_options, runner.m_devices.size());
        if (!sh.has_value()) {
            return std::unexpected(sh.error());
        }
        runner.m_dflashDeviceIdx = runner.m_devices.size() - 1U;
        runner.m_pleDeviceIdx    = selectPleDeviceRank(runner);
        applyTpShapes(runner, *sh);
        clampTpPrefillBatchForFreeVram(runner);
        const ApiVoid ok2 = bindHost(*runner.m_model, "token_embd.weight", runner.m_tokEmbd);
        if (!ok2.has_value()) {
            return ok2;
        }
        const ApiVoid pleOk = sh->hasAnyPle ? bindPleTable(runner) : ApiVoid { };
        if (!pleOk.has_value()) {
            return pleOk;
        }
        const ApiVoid ok = loadTpOutputShards(runner, *sh, hasOutputWeight);
        if (!ok.has_value()) {
            return ok;
        }
        const std::pair<std::size_t, bool> gpuBudget                   = computeMinTpGpuBudget(runner);
        const std::expected<std::size_t, herald::types::APIError> used = loadAllTpLayers(runner, *sh, fp, gpuBudget, hasOutputWeight);
        if (!used.has_value()) {
            return std::unexpected(used.error());
        }
        clampTpPrefillBatchAfterLoad(runner, *used, gpuBudget);
        const ApiVoid sc = allocAllTpScratch(runner, *sh);
        if (!sc.has_value()) {
            return sc;
        }
        const ApiVoid specOk = loadTpSpecHead(runner, *sh, *used, gpuBudget, hasOutputWeight);
        if (!specOk.has_value()) {
            return specOk;
        }
        if (sh->hasAnyPle) {
            finalizePleTable(runner);
        }
        spawnTpWorkers(runner, sh->tp);
        return { };
    }

    /// @brief Computes free-VRAM budget for a single PP device slot (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t computeSinglePpDeviceBudget(
        const compute::Backend& b,
        std::size_t devIdx,
        std::size_t numDevices,
        std::size_t baseReserve) noexcept
    {
        const std::size_t totalGlobalMem = b.deviceGlobalMemBytes();
        if ((b.info().kind == compute::BackendKind::CpuReference) || (totalGlobalMem == 0U)) {
            return 0U;
        }
        const compute::DeviceTopologyInfo topo = b.deviceTopology();
        const bool primaryMulti                = (devIdx == 0U) && (numDevices > 1U);
        const std::size_t dispOff              = primaryMulti ? (2600ULL * 1024ULL * 1024ULL) : 0ULL;
        const std::size_t fallbackFree         = totalGlobalMem - std::min(totalGlobalMem, dispOff);
        const std::size_t baseFree             = (topo.freeMemBytes > 0U) ? topo.freeMemBytes : fallbackFree;
        // Reserve extra VRAM headroom on any device already carrying display/external allocations
        // regardless of enumeration index (REQ-008, REQ-019-01).
        const bool hasExternalVramUse  = (topo.freeMemBytes > 0U) && ((topo.freeMemBytes * 10ULL) < (totalGlobalMem * 9ULL));
        const std::size_t dispHeadroom = hasExternalVramUse ? (1536ULL * 1024ULL * 1024ULL) : 0ULL;
        const std::size_t reserve      = baseReserve + dispHeadroom;
        return baseFree - std::min(baseFree, reserve);
    }

    /// @brief Computes free-VRAM budgets per device for PP placement (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::vector<std::size_t> computePpDeviceBudgets(
        const Qwen4ExpModelRunner& runner,
        std::size_t& totalBudget)
    {
        const Qwen4ExpConfig& c      = runner.m_config;
        const std::size_t numDevices = runner.m_devices.size();
        std::vector<std::size_t> budget(numDevices, 0);
        totalBudget           = 0;
        std::size_t qsaLayers = 0;
        for (const bool rec : c.recurrentLayers) {
            qsaLayers += rec ? std::size_t { 0 } : std::size_t { 1 };
        }
        const std::size_t batchCap         = std::clamp<std::size_t>(std::max(runner.m_options.maxPrefillBatch, Qwen4ExpModelRunner::kMaxSpecBatch), 1U, Qwen4ExpModelRunner::kMaxPrefillBatch);
        const std::size_t batchScratchEst  = batchCap * 640ULL * 1024ULL;
        const std::size_t recLayers        = (c.numLayers > qsaLayers) ? (c.numLayers - qsaLayers) : 0U;
        const std::size_t specSnapPerLayer = (Qwen4ExpModelRunner::kMaxSpecBatch - 1U) * static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize * sizeof(float);
        const std::size_t specReserve      = ((recLayers + numDevices - 1U) / numDevices) * specSnapPerLayer;
        const std::size_t baseReserve      = (1024ULL * 1024ULL * 1024ULL) + batchScratchEst + specReserve;
        for (std::size_t d = 0; d < numDevices; ++d) {
            budget[d] = computeSinglePpDeviceBudget(*runner.m_devices[d].backend, d, numDevices, baseReserve);
            totalBudget += budget[d];
        }
        return budget;
    }

    /// @brief Releases uploaded PP output-head tensor pages on non-CPU backends (`REQ-019-01`).
    static void releasePpOutputPages(const gguf::ShardedModel& model, const compute::Backend& outB, const ModelDims& dims) noexcept
    {
        if (outB.info().kind == compute::BackendKind::CpuReference) {
            return;
        }
        const std::array<std::string_view, 2> names { "output_hc_down.weight", "output_hc_up.weight" };
        for (const std::string_view name : names) {
            const std::optional<gguf::TensorRef> ref = model.findTensor(name);
            if (ref.has_value()) {
                model.releaseTensorPages(*ref);
            }
        }
        if (dims.hasOutputWeight) {
            const std::optional<gguf::TensorRef> ref = model.findTensor("output.weight");
            if (ref.has_value()) {
                model.releaseTensorPages(*ref);
            }
        }
    }

    /// @brief Loads host token/PLE tables and output-device LM head (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpOutputWeights(Qwen4ExpModelRunner& runner, const ModelDims& dims)
    {
        const ApiVoid ok5 = bindHost(*runner.m_model, "token_embd.weight", runner.m_tokEmbd);
        if (!ok5) {
            return ok5;
        }
        compute::Backend& outB = *runner.m_devices[runner.m_outputDeviceIdx].backend;
        const ApiVoid ok4      = loadHostF32(*runner.m_model, "output_hc_norm.weight", runner.m_outputHcNorm);
        if (!ok4) {
            return ok4;
        }
        if (!uploadF32VecOn(outB, runner.m_outputHcNorm, runner.m_outputHcNormDev)) {
            return std::unexpected(detail::runnerError("Failed to upload output_hc_norm.weight", "upload_failed"));
        }
        runner.m_outputHcNormElems = runner.m_outputHcNorm.size();
        const ApiVoid ok3          = uploadDeviceOn(outB, *runner.m_model, "output_hc_down.weight", runner.m_outputHcDown);
        if (!ok3) {
            return ok3;
        }
        const ApiVoid ok2 = uploadDeviceOn(outB, *runner.m_model, "output_hc_up.weight", runner.m_outputHcUp);
        if (!ok2) {
            return ok2;
        }
        const std::string_view lmHeadName = dims.hasOutputWeight ? "output.weight" : "token_embd.weight";
        const ApiVoid ok                  = uploadDeviceOn(outB, *runner.m_model, lmHeadName, runner.m_lmHead);
        if (!ok) {
            return ok;
        }
        releasePpOutputPages(*runner.m_model, outB, dims);
        return dims.hasAnyPle ? bindPleTable(runner) : ApiVoid { };
    }

    /// @brief Uploads PP DeltaNet recurrent weights and allocates state buffers (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpRecurrentWeights(
        compute::Backend& devB,
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const std::pair<const ModelDims*, const std::string*>& ctx,
        LayerWeights& layer)
    {
        const std::string& pfx = *ctx.second;
        const std::array<std::tuple<const char*, DeviceWeight*, bool>, 7> specs { {
            { "attn_qkv_gate.weight", &layer.attnQkvGate, false },
            { "ssm_beta_alpha.weight", &layer.ssmBetaAlpha, false },
            { "ssm_conv1d.weight", &layer.ssmConv1d, true },
            { "ssm_dt.bias", &layer.ssmDtBias, true },
            { "ssm_a", &layer.ssmA, true },
            { "ssm_norm.weight", &layer.ssmNorm, true },
            { "ssm_out.weight", &layer.ssmOut, false },
        } };
        for (const std::tuple<const char*, DeviceWeight*, bool>& s : specs) {
            const ApiVoid ok = uploadDeviceOn(devB, model, pfx + std::get<0>(s), *std::get<1>(s), std::get<2>(s));
            if (!ok.has_value()) {
                return ok;
            }
        }
        const bool stateOk = allocF32On(devB, ctx.first->convDim * (c.ssmConvKernel - 1), layer.convState)
            && allocF32On(devB, static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize, layer.ssmState);
        return stateOk ? ApiVoid { } : std::unexpected(detail::runnerError("Failed to allocate DeltaNet state buffers", "alloc_failed"));
    }

    /// @brief Uploads PP recurrent or full-attention weights and caches (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpLayerAttn(
        Qwen4ExpModelRunner& runner,
        compute::Backend& devB,
        const ModelDims& dims,
        const std::string& pfx,
        LayerWeights& layer)
    {
        if (layer.isRecurrent) {
            return loadPpRecurrentWeights(devB, *runner.m_model, runner.m_config, { &dims, &pfx }, layer);
        }
        const std::array<std::tuple<const char*, DeviceWeight*, bool>, 6> specs { {
            { "attn_q.weight", &layer.attnQ, false },
            { "attn_k.weight", &layer.attnK, false },
            { "attn_v.weight", &layer.attnV, false },
            { "attn_output.weight", &layer.attnOutput, false },
            { "attn_q_norm.weight", &layer.attnQNorm, true },
            { "attn_k_norm.weight", &layer.attnKNorm, true },
        } };
        for (const std::tuple<const char*, DeviceWeight*, bool>& s : specs) {
            const ApiVoid ok = uploadDeviceOn(devB, *runner.m_model, pfx + std::get<0>(s), *std::get<1>(s), std::get<2>(s));
            if (!ok.has_value()) {
                return ok;
            }
        }
        const std::size_t growStep                        = std::max<std::size_t>(1, runner.m_options.kvGrowStep);
        const std::size_t initKvCap                       = runner.m_options.kvGrow ? std::min<std::size_t>(runner.m_options.maxContextTokens, growStep) : runner.m_options.maxContextTokens;
        const std::expected<BufId, compute::ErrorCode> kc = devB.allocate(initKvCap * dims.kvRowBytes);
        const std::expected<BufId, compute::ErrorCode> vc = devB.allocate(initKvCap * dims.kvRowBytes);
        if (!kc.has_value() || !vc.has_value()) {
            return std::unexpected(detail::runnerError("Failed to allocate KV cache", "alloc_failed"));
        }
        layer.kCache.value = kc->value;
        layer.vCache.value = vc->value;
        layer.kvCapacity   = initKvCap;
        layer.kvInHost     = false;
        return { };
    }

    /// @brief Releases an optional `expected<BufferId, ErrorCode>` if valid (`REQ-019-01`).
    static void releaseOptBuf(compute::Backend& devB, const std::expected<BufId, compute::ErrorCode>& buf) noexcept
    {
        if (buf) {
            detail::releaseComputeBufferId(devB, *buf);
        }
    }

    /// @brief Uploads MoE triplet and router weights into already-allocated buffers (`REQ-019-01`).
    [[nodiscard]] static bool uploadMoeTriplet(
        compute::Backend& devB,
        const std::array<BufId, 3>& ids,
        const std::array<std::span<const std::byte>, 3>& datas,
        LayerWeights& layer) noexcept
    {
        return devB.upload(ids[0], datas[0]).has_value() && devB.upload(ids[1], datas[1]).has_value() && devB.upload(ids[2], datas[2]).has_value()
            && uploadF32VecOn(devB, layer.routerWeight, layer.routerWeightDev.id)
            && uploadF32VecOn(devB, layer.sharedGateWeight, layer.sharedGateWeightDev.id);
    }

    /// @brief Finalizes `LayerWeights` MoE descriptors after successful upload (`REQ-019-01`).
    static void commitMoeDescriptors(LayerWeights& layer, const Qwen4ExpConfig& c, const std::array<BufId, 3>& ids, bool pinned) noexcept
    {
        layer.gateExpsDev.value = ids[0].value;
        layer.upExpsDev.value   = ids[1].value;
        layer.downExpsDev.value = ids[2].value;
        if (pinned) {
            layer.gateExpsHost.value = ids[0].value;
            layer.upExpsHost.value   = ids[1].value;
            layer.downExpsHost.value = ids[2].value;
        }
        layer.vramExpertCount     = pinned ? 0 : c.expertCount;
        layer.coldExpertCount     = pinned ? c.expertCount : 0;
        layer.routerWeightDev     = DeviceWeight { .id = layer.routerWeightDev.id, .type = gguf::TensorType::F32, .rows = c.expertCount, .cols = c.hiddenDim };
        layer.sharedGateWeightDev = DeviceWeight { .id = layer.sharedGateWeightDev.id, .type = gguf::TensorType::F32, .rows = 1, .cols = c.hiddenDim };
        layer.moeOnDevice         = true;
    }

    /// @brief Attempts to upload MoE tensors into `PinnedHostZeroCopy` RAM (`REQ-008`, `REQ-019-01`).
    static void tryLoadPinnedMoe(
        compute::Backend& devB,
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const std::string& pfx,
        LayerWeights& layer)
    {
        if ((devB.info().kind == compute::BackendKind::CpuReference) || !hasSupportedMoeRefs(model, pfx)) {
            return;
        }
        const gguf::TensorRef gRef                         = *model.findTensor(pfx + "ffn_gate_exps.weight");
        const gguf::TensorRef uRef                         = *model.findTensor(pfx + "ffn_up_exps.weight");
        const gguf::TensorRef dRef                         = *model.findTensor(pfx + "ffn_down_exps.weight");
        const std::expected<BufId, compute::ErrorCode> gId = devB.allocateTiered(gRef.data.size(), compute::MemoryTier::PinnedHostZeroCopy, true);
        const std::expected<BufId, compute::ErrorCode> uId = devB.allocateTiered(uRef.data.size(), compute::MemoryTier::PinnedHostZeroCopy, true);
        const std::expected<BufId, compute::ErrorCode> dId = devB.allocateTiered(dRef.data.size(), compute::MemoryTier::PinnedHostZeroCopy, true);
        std::vector<std::int32_t> remapHost(c.expertCount, 0);
        for (std::uint32_t e = 0; e < c.expertCount; ++e) {
            remapHost[e] = -static_cast<std::int32_t>(e) - 1;
        }
        const std::expected<BufId, compute::ErrorCode> rmId = devB.allocate(remapHost.size() * sizeof(std::int32_t));
        const bool uploaded                                 = gId.has_value() && uId.has_value() && dId.has_value() && rmId.has_value()
            && devB.upload(*rmId, std::as_bytes(std::span(remapHost))).has_value()
            && uploadMoeTriplet(devB, { *gId, *uId, *dId }, { gRef.data, uRef.data, dRef.data }, layer);
        if (uploaded) {
            layer.expertRemapDev.value = rmId->value;
            commitMoeDescriptors(layer, c, { *gId, *uId, *dId }, true);
            return;
        }
        releaseOptBuf(devB, gId);
        releaseOptBuf(devB, uId);
        releaseOptBuf(devB, dId);
        releaseOptBuf(devB, rmId);
        freeBuf(devB, layer.routerWeightDev.id);
        freeBuf(devB, layer.sharedGateWeightDev.id);
    }

    /// @brief Releases page-cache pages for an uploaded MoE expert triplet (`REQ-008`, `REQ-019-01`).
    /// @param[in] model Loaded sharded GGUF v3 model.
    /// @param[in] g Gate expert tensor reference.
    /// @param[in] u Up expert tensor reference.
    /// @param[in] d Down expert tensor reference.
    /// @throws None (noexcept).
    static void releaseMoePages(
        const gguf::ShardedModel& model,
        const gguf::TensorRef& g,
        const gguf::TensorRef& u,
        const gguf::TensorRef& d) noexcept
    {
        model.releaseTensorPages(g);
        model.releaseTensorPages(u);
        model.releaseTensorPages(d);
    }

    /// @brief Bundled arguments for `tryLoadDeviceMoe` (`REQ-008`, `REQ-019-01`, `CC-002`).
    struct DeviceMoeLoadArgs {
        const gguf::ShardedModel& model;
        const Qwen4ExpConfig& cfg;
        const std::string& pfx;
        bool explicitMoeCount { false };
    };

    /// @brief Uploads PP routed MoE tensors into `DeviceLocal` VRAM (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid tryLoadDeviceMoe(
        compute::Backend& devB,
        LayerWeights& layer,
        const DeviceMoeLoadArgs& args)
    {
        if (!hasSupportedMoeRefs(args.model, args.pfx)) {
            return { };
        }
        const gguf::TensorRef gRef                         = *args.model.findTensor(args.pfx + "ffn_gate_exps.weight");
        const gguf::TensorRef uRef                         = *args.model.findTensor(args.pfx + "ffn_up_exps.weight");
        const gguf::TensorRef dRef                         = *args.model.findTensor(args.pfx + "ffn_down_exps.weight");
        const std::expected<BufId, compute::ErrorCode> gId = devB.allocate(gRef.data.size());
        const std::expected<BufId, compute::ErrorCode> uId = devB.allocate(uRef.data.size());
        const std::expected<BufId, compute::ErrorCode> dId = devB.allocate(dRef.data.size());
        const bool ok                                      = gId.has_value() && uId.has_value() && dId.has_value()
            && uploadMoeTriplet(devB, { *gId, *uId, *dId }, { gRef.data, uRef.data, dRef.data }, layer);
        if (ok) {
            commitMoeDescriptors(layer, args.cfg, { *gId, *uId, *dId }, false);
            releaseMoePages(args.model, gRef, uRef, dRef);
            return { };
        }
        releaseOptBuf(devB, gId);
        releaseOptBuf(devB, uId);
        releaseOptBuf(devB, dId);
        freeBuf(devB, layer.routerWeightDev.id);
        freeBuf(devB, layer.sharedGateWeightDev.id);
        return args.explicitMoeCount ? std::unexpected(detail::runnerError("Failed to allocate or upload GPU MoE layer tensors", "alloc_failed")) : ApiVoid { };
    }

    /// @brief Loads shared-expert weights onto `devB` (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadSharedExpertWeights(compute::Backend& devB, const gguf::ShardedModel& model, const std::string& pfx, LayerWeights& layer)
    {
        const ApiVoid ok2 = uploadDeviceOn(devB, model, pfx + "ffn_gate_shexp.weight", layer.gateShexp);
        if (!ok2) {
            return ok2;
        }
        const ApiVoid ok = uploadDeviceOn(devB, model, pfx + "ffn_up_shexp.weight", layer.upShexp);
        if (!ok) {
            return ok;
        }
        return uploadDeviceOn(devB, model, pfx + "ffn_down_shexp.weight", layer.downShexp);
    }

    /// @brief Uploads optional on-device PLE norms and conv ring for a PP layer (`REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpLayerPle(
        compute::Backend& devB,
        const gguf::ShardedModel& model,
        const Qwen4ExpConfig& c,
        const std::string& pfx,
        LayerWeights& layer)
    {
        if (!layer.hasPle) {
            return { };
        }
        const ApiVoid ok = loadPleWeights(devB, model, c, pfx, layer);
        if (!ok.has_value()) {
            return ok;
        }
        const bool ringOk = uploadF32VecOn(devB, layer.pleNormKey, layer.pleNormKeyDev)
            && uploadF32VecOn(devB, layer.pleNormQuery, layer.pleNormQueryDev)
            && uploadF32VecOn(devB, layer.pleNormConv, layer.pleNormConvDev)
            && uploadF32VecOn(devB, layer.pleConv1d, layer.pleConv1dDev)
            && uploadF32VecOn(devB, layer.pleConvHistory, layer.pleConvRingDev);
        if (!ringOk) {
            return std::unexpected(detail::runnerError("Failed to upload on-device PLE tensors", "upload_failed"));
        }
        layer.pleRingOnDevice = true;
        return { };
    }

    /// @brief Loads PP routed MoE weights into VRAM or falls back to pinned host RAM (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpLayerMoe(
        Qwen4ExpModelRunner& runner,
        compute::Backend& devB,
        const std::string& pfx,
        LayerWeights& layer,
        bool wantDevice)
    {
        if (!wantDevice) {
            tryLoadPinnedMoe(devB, *runner.m_model, runner.m_config, pfx, layer);
            return { };
        }
        const ApiVoid m = tryLoadDeviceMoe(devB, layer, DeviceMoeLoadArgs { *runner.m_model, runner.m_config, pfx, runner.m_options.gpuMoeLayers.has_value() });
        if (m.has_value() && layer.moeOnDevice) {
            ++runner.m_gpuMoeLayerCount;
        }
        return m;
    }

    /// @brief Uploads PP attention/QSA/shared-expert/MoE weights and releases uploaded pages (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpLayerBody(
        Qwen4ExpModelRunner& runner,
        compute::Backend& devB,
        const ModelDims& dims,
        std::uint32_t i,
        bool wantMoe)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::string pfx   = "blk." + std::to_string(i) + ".";
        LayerWeights& layer     = runner.m_layers[i];
        const ApiVoid ok2       = loadPpLayerAttn(runner, devB, dims, pfx, layer);
        if (!ok2.has_value()) {
            return ok2;
        }
        if (!layer.isRecurrent) {
            const std::uint32_t layerCr = (i < c.indexerCompressRatios.size()) ? c.indexerCompressRatios[i] : c.indexerCompressRatio;
            const ApiVoid qsa           = loadQsaInto(runner, devB, pfx, layerCr, layer);
            if (!qsa.has_value()) {
                return qsa;
            }
        }
        const ApiVoid ok = loadSharedExpertWeights(devB, *runner.m_model, pfx, layer);
        if (!ok.has_value()) {
            return ok;
        }
        const ApiVoid moeOk = loadPpLayerMoe(runner, devB, pfx, layer, wantMoe);
        if (moeOk.has_value() && (devB.info().kind != compute::BackendKind::CpuReference)) {
            releaseTpUploadedLayerPages(*runner.m_model, pfx, layer.isRecurrent, false);
        }
        return moeOk;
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
        const std::string pfx   = "blk." + std::to_string(i) + ".";
        LayerWeights& layer     = runner.m_layers[i];
        layer.deviceIdx         = plan.layerDevice[i];
        layer.isRecurrent       = c.recurrentLayers[i];
        layer.hasPle            = c.pleLayers[i];
        if (layer.hasPle) {
            deviceHasPle[layer.deviceIdx] = true;
        }
        ++runner.m_perDeviceLayerCounts[layer.deviceIdx];
        compute::Backend& devB = *runner.m_devices[layer.deviceIdx].backend;
        const ApiVoid ok4      = loadHostLayerMeta(*runner.m_model, pfx, layer);
        if (!ok4.has_value()) {
            return ok4;
        }
        const ApiVoid ok3 = loadHcWeights(devB, *runner.m_model, pfx, layer, layer);
        if (!ok3.has_value()) {
            return ok3;
        }
        const ApiVoid pleOk = loadPpLayerPle(devB, *runner.m_model, c, pfx, layer);
        if (!pleOk.has_value()) {
            return pleOk;
        }
        return loadPpLayerBody(runner, devB, dims, i, plan.wantMoeOnDevice[i]);
    }

    /// @brief Allocates PP scratch buffers for one active device slot (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid allocOnePpDeviceScratch(
        Qwen4ExpModelRunner& runner,
        const ModelDims& dims,
        const TpShapes& ppSh,
        std::size_t d,
        bool hasPle) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        DeviceSlot& slot        = runner.m_devices[d];
        compute::Backend& devB  = *slot.backend;
        if (!allocHcOnlyScratch(devB, c, dims.hcDim, slot)) {
            return std::unexpected(detail::runnerError("Failed to allocate device HC scratch buffers", "alloc_failed"));
        }
        if (runner.m_perDeviceLayerCounts[d] > 0) {
            if (!allocMoeOnlyScratch(devB, c, c.expertFfnDim, slot) || !allocLayerScratch(devB, ppSh, slot)) {
                return std::unexpected(detail::runnerError("Failed to allocate device layer scratch buffers", "alloc_failed"));
            }
            const std::expected<BufId, compute::ErrorCode> expIdsBuf = devB.allocate(static_cast<std::size_t>(c.expertUsedCount) * sizeof(std::uint32_t));
            if (!expIdsBuf.has_value()) {
                return std::unexpected(detail::runnerError("Failed to allocate expert index buffer", "alloc_failed"));
            }
            slot.bufExpIds.value = expIdsBuf->value;
            if (hasPle && (dims.pleTotalDim > 0)) {
                const std::array<std::pair<std::size_t, BufId*>, 5> pleSpecs { {
                    { dims.pleTotalDim, &slot.bufPleEmb },
                    { dims.hcDim, &slot.bufPleKey },
                    { c.hiddenDim, &slot.bufPleVal },
                    { dims.hcDim, &slot.bufPleGated },
                    { dims.hcDim, &slot.bufPleConvIn },
                } };
                if (!allocF32OnTable(devB, pleSpecs)) {
                    return std::unexpected(detail::runnerError("Failed to allocate PLE scratch buffers", "alloc_failed"));
                }
            }
        }
        if ((d == runner.m_outputDeviceIdx) && !allocOutputScratch(devB, c.vocabSize, slot)) {
            return std::unexpected(detail::runnerError("Failed to allocate output logit buffers", "alloc_failed"));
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
            if ((runner.m_perDeviceLayerCounts[d] == 0) && (d != runner.m_outputDeviceIdx)) {
                continue;
            }
            const ApiVoid ok = allocOnePpDeviceScratch(runner, dims, ppSh, d, deviceHasPle[d]);
            if (!ok.has_value()) {
                return ok;
            }
        }
        return { };
    }

    /// @brief Loads PP MTP norms and head projections onto `outB` (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpMtpHead(
        compute::Backend& outB,
        const gguf::ShardedModel& model,
        const std::string& mtpPfx,
        MtpBlock& mtp)
    {
        std::vector<float> eNormHost;
        std::vector<float> hNormHost;
        std::vector<float> hcHeadNormHost;
        const ApiVoid ok1 = loadHostF32(model, mtpPfx + "nextn.enorm.weight", eNormHost);
        if (!ok1.has_value()) {
            return ok1;
        }
        const ApiVoid ok2 = loadHostF32(model, mtpPfx + "nextn.hnorm.weight", hNormHost);
        if (!ok2.has_value()) {
            return ok2;
        }
        const ApiVoid ok3 = loadHostF32(model, mtpPfx + "nextn.hc_head_norm.weight", hcHeadNormHost);
        if (!ok3.has_value()) {
            return ok3;
        }
        mtp.eNormElems      = eNormHost.size();
        mtp.hNormElems      = hNormHost.size();
        mtp.hcHeadNormElems = hcHeadNormHost.size();
        const bool normsOk  = uploadF32VecOn(outB, eNormHost, mtp.eNormDev) && uploadF32VecOn(outB, hNormHost, mtp.hNormDev) && uploadF32VecOn(outB, hcHeadNormHost, mtp.hcHeadNormDev);
        if (!normsOk) {
            return std::unexpected(detail::runnerError("Failed to upload MTP norm weights", "upload_failed"));
        }
        const std::array<std::pair<const char*, DeviceWeight*>, 3> headWeights { {
            { "nextn.eh_proj.weight", &mtp.ehProj },
            { "nextn.hc_head_down.weight", &mtp.hcHeadDown },
            { "nextn.hc_head_up.weight", &mtp.hcHeadUp },
        } };
        for (const std::pair<const char*, DeviceWeight*>& hw : headWeights) {
            const ApiVoid ok = uploadDeviceOn(outB, model, mtpPfx + hw.first, *hw.second);
            if (!ok.has_value()) {
                return ok;
            }
        }
        return { };
    }

    /// @brief Loads native Qwen4 MTP (`blk.40`) on the PP output device (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid loadPpMtp(Qwen4ExpModelRunner& runner, const ModelDims& dims)
    {
        const Qwen4ExpConfig& c  = runner.m_config;
        const std::string mtpPfx = "blk." + std::to_string(c.numLayers) + ".";
        if (!hasMtpTensors(*runner.m_model, c, runner.m_options, mtpPfx)) {
            return { };
        }
        compute::Backend& outB = *runner.m_devices[runner.m_outputDeviceIdx].backend;
        MtpBlock mtp;
        const ApiVoid headOk = loadPpMtpHead(outB, *runner.m_model, mtpPfx, mtp);
        if (!headOk.has_value()) {
            return headOk;
        }
        mtp.layer.deviceIdx = runner.m_outputDeviceIdx;
        const ApiVoid ok4   = loadHostLayerMeta(*runner.m_model, mtpPfx, mtp.layer);
        if (!ok4.has_value()) {
            return ok4;
        }
        const ApiVoid ok3 = loadHcWeights(outB, *runner.m_model, mtpPfx, mtp.layer, mtp.layer);
        if (!ok3.has_value()) {
            return ok3;
        }
        const ApiVoid ok2 = loadPpLayerAttn(runner, outB, dims, mtpPfx, mtp.layer);
        if (!ok2.has_value()) {
            return ok2;
        }
        const ApiVoid ok = loadSharedExpertWeights(outB, *runner.m_model, mtpPfx, mtp.layer);
        if (!ok.has_value()) {
            return ok;
        }
        (void)tryLoadDeviceMoe(outB, mtp.layer, DeviceMoeLoadArgs { *runner.m_model, c, mtpPfx, false });
        if (!mtp.layer.moeOnDevice) {
            tryLoadPinnedMoe(outB, *runner.m_model, c, mtpPfx, mtp.layer);
        }
        if (!allocMtpScratch(outB, c, dims.hcDim, runner.m_devices[runner.m_outputDeviceIdx])) {
            return std::unexpected(detail::runnerError("Failed to allocate MTP scratch buffers", "alloc_failed"));
        }
        runner.m_mtp       = std::move(mtp);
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
            compute::Backend& b = *runner.m_devices[r].backend;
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
        for (LayerWeights& layer : runner.m_layers) {
            const std::size_t pleDev = (runner.m_pleDeviceIdx < runner.m_devices.size()) ? runner.m_pleDeviceIdx : 0U;
            if (!runner.m_devices.empty() && (runner.m_devices[pleDev].backend != nullptr)) {
                compute::Backend& bPle = *runner.m_devices[pleDev].backend;
                freeBuf(bPle, layer.pleKey.id);
                freeBuf(bPle, layer.pleValue.id);
                freeBuf(bPle, layer.pleNormKeyDev);
                freeBuf(bPle, layer.pleNormQueryDev);
                freeBuf(bPle, layer.pleNormConvDev);
                freeBuf(bPle, layer.pleConv1dDev);
                freeBuf(bPle, layer.pleConvRingDev);
                freeBuf(bPle, layer.pleConvRingPrevDev);
            }
            for (LayerShard& sh : layer.shards) {
                if ((sh.deviceIdx < runner.m_devices.size()) && (runner.m_devices[sh.deviceIdx].backend != nullptr)) {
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
            runner.m_devices[runner.m_dflashDeviceIdx].backend,
            runner.m_options.maxContextTokens);
        if (!dflash) {
            return std::unexpected(dflash.error());
        }
        const DFlash2Config& dc = (*dflash)->config();
        if ((dc.hiddenDim != runner.m_config.hiddenDim) || dc.targetLayers.empty()) {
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

    /// @brief Releases optional DFlash2 drafter and pinned LM head copy (`REQ-021-02`).
    static void releaseDflashResources(Qwen4ExpModelRunner& runner) noexcept
    {
        runner.m_dflash.reset();
        if ((runner.m_dflashDeviceIdx < runner.m_devices.size()) && (runner.m_devices[runner.m_dflashDeviceIdx].backend != nullptr)) {
            freeBuf(*runner.m_devices[runner.m_dflashDeviceIdx].backend, runner.m_dflashLmHead.id);
        }
    }

    /// @brief Validates backend list, context limit, and parses model config + tokenizer (`REQ-019-01`).
    [[nodiscard]] static ApiConfig validateAndParseInputs(
        const gguf::ShardedModel& model,
        const std::vector<std::shared_ptr<compute::Backend>>& backends,
        const Qwen4ExpRunnerOptions& options,
        std::optional<tokenizer::BpeTokenizer>& outTok)
    {
        if (backends.empty() || (options.maxContextTokens == 0)) {
            return std::unexpected(detail::runnerError("Invalid backend list or maxContextTokens", "invalid_options"));
        }
        for (const std::shared_ptr<compute::Backend>& b : backends) {
            if (!b) {
                return std::unexpected(detail::runnerError("Compute backend is null", "null_backend"));
            }
        }
        ApiConfig cfg = parseConfig(model.primaryMetadata());
        if (!cfg) {
            return std::unexpected(cfg.error());
        }
        const std::expected<tokenizer::BpeTokenizer, tokenizer::ErrorCode> tok = tokenizer::BpeTokenizer::fromGguf(model.primaryMetadata());
        if (!tok) {
            return std::unexpected(detail::runnerError(std::string(tokenizer::describeError(tok.error())), "tokenizer_load_failed"));
        }
        const std::optional<gguf::TensorRef> embRef = model.findTensor("token_embd.weight");
        if (!embRef || (embRef->info->dimensionCount != 2)) {
            return std::unexpected(detail::runnerError("Missing or invalid token_embd.weight", "missing_tensor"));
        }
        cfg->vocabSize = static_cast<std::uint32_t>(embRef->info->dimensions[1]);
        outTok.emplace(std::move(*tok));
        return cfg;
    }

    /// @brief Derives model dimensions for initialization (`REQ-019-01`).
    [[nodiscard]] static ModelDims computeModelDims(
        const Qwen4ExpConfig& c,
        const gguf::ShardedModel& model,
        compute::KvCacheType kvType) noexcept
    {
        const std::size_t valDim = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize;
        const std::size_t kvDim  = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
        const bool hasAnyPle     = std::any_of(c.pleLayers.begin(), c.pleLayers.end(), [](bool v) { return v; });
        return ModelDims {
            .hcDim           = static_cast<std::size_t>(c.hcCount) * c.hiddenDim,
            .convDim         = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize * 2 + valDim,
            .valDim          = valDim,
            .qDim            = static_cast<std::size_t>(c.numQHeads) * c.headDim,
            .kvDim           = kvDim,
            .kvRowBytes      = compute::kvCacheRowBytes(kvType, kvDim),
            .pleTotalDim     = c.pleHeadOffsets.size() * c.pleEmbedDim,
            .hasAnyPle       = hasAnyPle,
            .hasOutputWeight = model.findTensor("output.weight").has_value(),
        };
    }

    /// @brief Logs live per-layer GPU upload progress for large multi-layer models (`REQ-019-01`).
    /// @param[in] loaded Number of layers loaded so far (`1..numLayers`).
    /// @param[in] numLayers Total number of trunk layers.
    /// @param[in] deviceIdx Device index receiving the most recent layer.
    /// @throws None (noexcept).
    static void logLayerLoadProgress(std::uint32_t loaded, std::uint32_t numLayers, std::size_t deviceIdx) noexcept
    {
        if (numLayers < 8U) {
            return;
        }
        (void)std::fprintf(stderr, "\rLoading Qwen4Exp layers: %u/%u (gpu%zu)", loaded, numLayers, deviceIdx);
        if (loaded == numLayers) {
            (void)std::fputc('\n', stderr);
        }
        (void)std::fflush(stderr);
    }

    /// @brief Computes auxiliary VRAM reserved on the PP output device for DFlash2/MTP (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static std::size_t computePpAuxOutputReserve(const Qwen4ExpModelRunner& runner) noexcept
    {
        if (!runner.m_options.dflashModelPath.empty()) {
            return 640ULL * 1024ULL * 1024ULL;
        }
        if (runner.m_options.enableMtp && (runner.m_config.numMtpLayers > 0U)) {
            return 768ULL * 1024ULL * 1024ULL;
        }
        return 0ULL;
    }

    /// @brief Finalises PP scratch buffers, MTP/DFlash2 drafters, and PLE backing (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid finalizePpTail(
        Qwen4ExpModelRunner& runner,
        const ModelDims& dims,
        const std::vector<bool>& deviceHasPle)
    {
        const ApiVoid sc = allocPpDeviceScratch(runner, dims, deviceHasPle);
        if (!sc) {
            return sc;
        }
        const ApiVoid mtp = loadPpMtp(runner, dims);
        if (!mtp) {
            return mtp;
        }
        runner.m_dflashDeviceIdx = runner.m_outputDeviceIdx;
        const ApiVoid df         = loadDflashDrafter(runner);
        if (!df) {
            return df;
        }
        const ApiVoid qsa = allocQsaScratchAll(runner);
        if (!qsa) {
            return qsa;
        }
        if (dims.hasAnyPle) {
            finalizePleTable(runner);
        }
        resizeHostBuffers(runner, dims.hcDim, dims.pleTotalDim, dims.hasAnyPle);
        return { };
    }

    /// @brief Completes pipeline-parallel initialization (`REQ-008`, `REQ-019-01`).
    [[nodiscard]] static ApiVoid initializePipelineParallel(
        Qwen4ExpModelRunner& runner,
        const ModelDims& dims,
        const LayerFootprints& fp)
    {
        const Qwen4ExpConfig& c               = runner.m_config;
        std::size_t totalBudget               = 0;
        const std::vector<std::size_t> budget = computePpDeviceBudgets(runner, totalBudget);
        const std::size_t targetMoe           = runner.m_options.gpuMoeLayers.has_value()
            ? std::min<std::size_t>(*runner.m_options.gpuMoeLayers, c.numLayers)
            : ((totalBudget > 0) ? c.numLayers : 0);
        const std::size_t auxOutReserve       = computePpAuxOutputReserve(runner);
        const PipelineLayerPlan plan          = planPipelineLayerPlacement(PipelinePlacementInput {
            budget, fp.denseBytes, fp.moeBytes, &fp.moeSupported, fp.outputBytes + auxOutReserve, targetMoe, runner.m_options.gpuMoeLayers.has_value() });
        runner.m_outputDeviceIdx              = plan.outputDeviceIdx;
        const ApiVoid out                     = loadPpOutputWeights(runner, dims);
        if (!out) {
            return out;
        }
        std::vector<bool> deviceHasPle(runner.m_devices.size(), false);
        runner.m_layers.resize(c.numLayers);
        for (std::uint32_t i = 0; i < c.numLayers; ++i) {
            const ApiVoid lr = loadPpLayer(runner, dims, i, plan, deviceHasPle);
            if (!lr) {
                return lr;
            }
            logLayerLoadProgress(i + 1U, c.numLayers, plan.layerDevice[i]);
        }
        return finalizePpTail(runner, dims, deviceHasPle);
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
    for (std::shared_ptr<compute::Backend>& b : args.backends) {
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
    } else if ((m_outputDeviceIdx < m_devices.size()) && (m_devices[m_outputDeviceIdx].backend != nullptr)) {
        compute::Backend& outB = *m_devices[m_outputDeviceIdx].backend;
        RunnerInitOps::freeBuf(outB, m_outputHcNormDev);
        RunnerInitOps::freeBuf(outB, m_outputHcDown.id);
        RunnerInitOps::freeBuf(outB, m_outputHcUp.id);
        RunnerInitOps::freeBuf(outB, m_lmHead.id);
    } else {
        // No active output backend owns final projection buffers; nothing to release.
    }
    for (LayerWeights& layer : m_layers) {
        if ((layer.deviceIdx < m_devices.size()) && (m_devices[layer.deviceIdx].backend != nullptr)) {
            RunnerInitOps::releaseLayerHcAndAttn(*m_devices[layer.deviceIdx].backend, layer);
            RunnerInitOps::releaseLayerQsaAndMoe(*m_devices[layer.deviceIdx].backend, layer);
        }
    }
    RunnerInitOps::releaseMtpBlock(*this);
    RunnerInitOps::releaseDflashResources(*this);
    for (DeviceSlot& d : m_devices) {
        if (d.backend) {
            RunnerInitOps::releaseDeviceCoreScratch(*d.backend, d);
            RunnerInitOps::releaseDeviceBatchScratch(*d.backend, d);
            RunnerInitOps::releaseDeviceAuxScratch(*d.backend, d);
        }
    }
    if (m_pleAnonPtr != nullptr) {
        (void)::munmap(m_pleAnonPtr, m_pleAnonBytes);
        m_pleAnonPtr   = nullptr;
        m_pleAnonBytes = 0U;
    }
}

ApiRunner Qwen4ExpModelRunner::initialize(
    std::unique_ptr<gguf::ShardedModel> model,
    std::vector<std::shared_ptr<compute::Backend>> backends,
    Qwen4ExpRunnerOptions options)
{
    std::optional<tokenizer::BpeTokenizer> tok;
    ApiConfig cfg = RunnerInitOps::validateAndParseInputs(*model, backends, options, tok);
    if (!cfg) {
        return std::unexpected(cfg.error());
    }
    std::unique_ptr<Qwen4ExpModelRunner> runner = std::make_unique<Qwen4ExpModelRunner>(PassKey { }, Qwen4ExpInitArgs { std::move(model), std::move(*tok), std::move(backends), std::move(*cfg), options });
    const RunnerInitOps::ModelDims dims         = RunnerInitOps::computeModelDims(runner->m_config, *runner->m_model, options.kvCacheType);
    if (dims.kvRowBytes == 0) {
        return std::unexpected(detail::runnerError("Invalid KV cache type", "invalid_kv_cache_type"));
    }
    const RunnerInitOps::LayerFootprints fp = RunnerInitOps::measureLayerFootprints(*runner->m_model, runner->m_config, dims, options);
    if (options.tensorParallel && (runner->m_devices.size() >= 2)) {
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

bool Qwen4ExpModelRunner::dequantizePleRow(std::uint64_t row, std::size_t headDim, float* out) const noexcept
{
    const std::byte* rowPtr = m_pleTable.data + static_cast<std::size_t>(row) * m_pleTable.rowBytes;
    std::array<std::byte, 512> stackRow { };
    if (m_pleUsePread && (m_model != nullptr) && (m_pleTable.rowBytes <= stackRow.size())) {
        // POSIX.1-2024 / GGUF-002: on OpenZFS, read directly from ARC via pread() to avoid VFS double-caching.
        const std::span<const std::byte> srcSpan(rowPtr, m_pleTable.rowBytes);
        const std::span<std::byte> dstSpan(stackRow.data(), m_pleTable.rowBytes);
        if (!m_model->readTensorBytes(m_pleShardIndex, srcSpan, dstSpan)) {
            return false;
        }
        rowPtr = stackRow.data();
    }
    return detail::dequantizeRow(rowPtr, m_pleTable.type, headDim, out);
}

void Qwen4ExpModelRunner::releaseSlot() noexcept
{
    m_admission.release();
}

void Qwen4ExpModelRunner::cancelQueuedSlots() noexcept
{
    // Signal active prefill/decode loops to exit promptly before waking queued waiters (REQ-014-03).
    m_shutdownRequested.store(true, std::memory_order_release);
    m_admission.shutdown();
}

RunnerTelemetry Qwen4ExpModelRunner::telemetrySnapshot() const noexcept
{
    return RunnerTelemetry {
        .admission               = m_admission.stats(),
        .prefixCacheHits         = m_prefixCacheHitsAtomic.load(std::memory_order_relaxed),
        .prefixCacheMisses       = m_prefixCacheMissesAtomic.load(std::memory_order_relaxed),
        .prefixCacheTokensReused = m_prefixCacheTokensReusedAtomic.load(std::memory_order_relaxed),
        .prefixCacheEntries      = m_prefixCacheEntriesAtomic.load(std::memory_order_relaxed),
        .prefixCacheBytes        = m_prefixCacheBytesAtomic.load(std::memory_order_relaxed),
        .mtpDraftsProposedTotal  = m_mtpDraftsProposedTotal.load(std::memory_order_relaxed),
        .mtpDraftsAcceptedTotal  = m_mtpDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsProposedTotal = m_specDraftsProposedTotal.load(std::memory_order_relaxed),
        .specDraftsAcceptedTotal = m_specDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsExaminedTotal = m_specDraftsExaminedTotal.load(std::memory_order_relaxed)
    };
}

} // namespace herald::runner
