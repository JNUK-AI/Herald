// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02, REQ-019-42.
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

namespace {

    using ApiVoid   = std::expected<void, herald::types::APIError>;
    using ApiBuf    = std::expected<compute::BufferId, herald::types::APIError>;
    using ApiSpan   = std::expected<std::span<const std::byte>, herald::types::APIError>;
    using ApiConfig = std::expected<Qwen4ExpConfig, herald::types::APIError>;
    using ApiRunner = std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError>;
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

} // namespace

/// @brief Detects whether a `qwen4exp` GGUF uses Qwen3.8's `<tool_response>` ChatML format (`REQ-019-42`).
/// @param[in] view Primary `gguf::FileView`.
/// @return `true` when metadata selects `formatQwen38ChatPrompt`; `false` for native Qwen4 prompts.
/// @throws None (noexcept).
/// @satisfies REQ-019-42
[[nodiscard]] bool detectQwen38ChatTemplate(const gguf::FileView& view) noexcept
{
    const std::optional<std::string_view> tmpl = view.getString("tokenizer.chat_template");
    if (tmpl.has_value()) {
        return (tmpl->find("<tool_response>") != std::string_view::npos)
            && (tmpl->find("<|im_start|>tool") == std::string_view::npos);
    }
    const std::optional<std::string_view> pre = view.getString("tokenizer.ggml.pre");
    return pre.has_value() && (*pre == "qwen35");
}

/// @brief Parses `qwen4exp.*` metadata hyperparameters from shard 0 (`REQ-019-01`, `REQ-019-42`).
/// @param[in] view Primary `gguf::FileView`.
/// @return Populated `Qwen4ExpConfig`, or `500` `APIError`.
/// @throws std::bad_alloc if vector copies fail.
/// @satisfies REQ-019-01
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
    cfg->usesQwen38ChatTemplate = detectQwen38ChatTemplate(view);
    return cfg;
}
namespace {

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

    /// @brief Returns `true` when stage 0 has at least double stage 1's PCIe bandwidth (`REQ-019-36`).
    /// @param[in] input Placement budgets and optional PCIe link estimates.
    /// @return `true` for an asymmetric dual-GPU pipeline requiring stage-0 expert spilling.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-36
    [[nodiscard]] bool isAsymmetricTwoGpuPcie(const PipelinePlacementInput& input) noexcept
    {
        return (input.deviceBudgets.size() == 2U)
            && (input.devicePcieBwGBps.size() == 2U)
            && (input.devicePcieBwGBps[1] > 0.0)
            && (input.devicePcieBwGBps[0] >= (2.0 * input.devicePcieBwGBps[1]));
    }

    /// @brief Assigns largest MoE layers to stage-0 VRAM so only smallest experts spill (`REQ-019-36`).
    /// @param[in] input Placement inputs and budgets.
    /// @param[in,out] plan Output plan receiving stage-0 `wantMoeOnDevice` flags.
    /// @param[in] splitIdx First layer index assigned to stage 1.
    /// @param[in] moeOn1 Count of MoE layers already placed on stage 1.
    /// @throws std::bad_alloc if sorting index vector fails to allocate.
    /// @satisfies REQ-019-36
    void assignFastStageExperts(
        const PipelinePlacementInput& input,
        PipelineLayerPlan& plan,
        std::size_t splitIdx,
        std::size_t moeOn1)
    {
        const std::vector<bool>& moeSupported = *input.moeSupported;
        std::size_t used0                     = 0U;
        std::size_t allMoe0                   = 0U;
        std::vector<std::size_t> candidates;
        candidates.reserve(splitIdx);
        for (std::size_t i = 0U; i < splitIdx; ++i) {
            used0 += input.denseBytes[i];
            if (moeSupported[i]) {
                candidates.push_back(i);
                allMoe0 += input.moeBytes[i];
            }
        }
        // REQ-019-36, REQ-019-38: when stage 0 spills >= 1 MoE layer to host-pinned RAM,
        // reserve 320 MiB VRAM for single-slot gate+up SDMA staging so one extra resident
        // layer never starves async staging across all remaining spilled layers.
        constexpr std::size_t kColdStagingReserve = 320ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kMinReserveBudget   = 1024ULL * 1024ULL * 1024ULL;
        const bool allFit                         = ((moeOn1 + candidates.size()) <= input.targetGpuMoeLayers)
            && ((used0 + allMoe0) <= input.deviceBudgets[0]);
        const std::size_t effBudget0 = ((!allFit) && (input.deviceBudgets[0] >= kMinReserveBudget))
            ? (input.deviceBudgets[0] - kColdStagingReserve)
            : input.deviceBudgets[0];
        std::sort(candidates.begin(), candidates.end(), [&](std::size_t lhs, std::size_t rhs) noexcept {
            return (input.moeBytes[lhs] != input.moeBytes[rhs]) ? (input.moeBytes[lhs] > input.moeBytes[rhs]) : (lhs < rhs);
        });
        std::size_t moeTotal = moeOn1;
        for (const std::size_t idx : candidates) {
            if (moeTotal >= input.targetGpuMoeLayers) {
                break;
            }
            if ((used0 + input.moeBytes[idx]) <= effBudget0) {
                plan.wantMoeOnDevice[idx] = true;
                used0 += input.moeBytes[idx];
                ++moeTotal;
            }
        }
    }

    /// @brief Finds the earliest layer suffix fitting in stage-1 VRAM with 100% resident experts (`REQ-019-36`).
    /// @param[in] input Placement budgets and footprints.
    /// @param[out] moeOn1 Count of MoE layers assigned to stage 1.
    /// @return First layer index assigned to stage 1.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-36
    [[nodiscard]] std::size_t findAsymmetricSplitIndex(const PipelinePlacementInput& input, std::size_t& moeOn1) noexcept
    {
        const std::size_t numLayers           = input.denseBytes.size();
        const std::vector<bool>& moeSupported = *input.moeSupported;
        const std::size_t cap1                = (input.deviceBudgets[1] > input.outputBytes) ? (input.deviceBudgets[1] - input.outputBytes) : 0U;
        std::size_t used1                     = 0U;
        std::size_t splitIdx                  = numLayers;
        moeOn1                                = 0U;
        while (splitIdx > 1U) {
            const std::size_t idx  = splitIdx - 1U;
            const bool supported   = moeSupported[idx];
            const bool canMoe      = supported && (moeOn1 < input.targetGpuMoeLayers);
            const std::size_t need = input.denseBytes[idx] + input.moeBytes[idx];
            if ((!canMoe) || ((used1 + need) > cap1)) {
                break;
            }
            used1 += need;
            ++moeOn1;
            splitIdx = idx;
        }
        return splitIdx;
    }

    /// @brief Keeps slow-PCIe stage 100% VRAM-resident and spills smallest experts on stage 0 (`REQ-019-36`).
    /// @param[in] input Placement budgets, footprints, and PCIe link bandwidths.
    /// @param[in,out] plan Output plan populated on success.
    /// @return `true` when asymmetric placement succeeded, `false` to use proportional fallback.
    /// @throws std::bad_alloc if candidate sorting vector fails to allocate.
    /// @satisfies REQ-019-36
    [[nodiscard]] bool tryPlanAsymmetricPcieSpill(const PipelinePlacementInput& input, PipelineLayerPlan& plan)
    {
        if (!isAsymmetricTwoGpuPcie(input)) {
            return false;
        }
        const std::size_t numLayers = input.denseBytes.size();
        std::size_t moeOn1          = 0U;
        const std::size_t splitIdx  = findAsymmetricSplitIndex(input, moeOn1);
        std::size_t dense0          = 0U;
        for (std::size_t i = 0U; i < splitIdx; ++i) {
            dense0 += input.denseBytes[i];
        }
        if ((splitIdx == 0U) || (splitIdx >= numLayers) || (dense0 > input.deviceBudgets[0])) {
            return false;
        }
        for (std::size_t i = 0U; i < numLayers; ++i) {
            plan.layerDevice[i]     = (i < splitIdx) ? 0U : 1U;
            plan.wantMoeOnDevice[i] = (i >= splitIdx);
        }
        plan.outputDeviceIdx = 1U;
        assignFastStageExperts(input, plan, splitIdx, moeOn1);
        return true;
    }

    /// @brief Partitions dense layers proportionally and fills MoE per device when VRAM overflows (`REQ-008`, `REQ-019-01`, `REQ-019-36`).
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
        if (tryPlanAsymmetricPcieSpill(input, plan)) {
            return;
        }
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

/// @satisfies REQ-019-08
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

/// @satisfies REQ-019-03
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

/// @satisfies REQ-019-29
PleIoMode resolvePleIoMode(
    PleIoMode requested,
    bool isZfs,
    std::size_t pleBytes,
    std::size_t availableBytes) noexcept
{
    if (requested != PleIoMode::Auto) {
        return requested;
    }
    if (!isZfs) {
        return PleIoMode::Mmap;
    }
    if (availableBytes < kPleMmapHeadroomBytes) {
        return PleIoMode::Pread;
    }
    // REQ-019-29. Divide the remaining budget to avoid doubling an untrusted length.
    const bool fitsRam = pleBytes <= (availableBytes - kPleMmapHeadroomBytes) / 2U;
    return fitsRam ? PleIoMode::Ram : PleIoMode::Pread;
}

/// @satisfies REQ-019-08
bool shouldUseZfsPlePread(
    PleIoMode mode,
    bool isZfs,
    std::size_t pleBytes,
    std::size_t hostMemAvailableBytes) noexcept
{
    return resolvePleIoMode(mode, isZfs, pleBytes, hostMemAvailableBytes) == PleIoMode::Pread;
}

/// @satisfies REQ-019-06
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

} // namespace herald::runner
