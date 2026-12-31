// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "RunnerInitOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Computes minimum GPU VRAM budget across all TP ranks (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::computeMinTpGpuBudget(const Qwen4ExpModelRunner& runner) noexcept -> std::pair<std::size_t, bool>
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
auto RunnerInitOps::selectPleDeviceRank(const Qwen4ExpModelRunner& runner) noexcept -> std::size_t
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
auto RunnerInitOps::computeTpRankHeadrooms(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh) -> std::pair<std::vector<std::size_t>, std::size_t>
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
auto RunnerInitOps::computeTpVocabCounts(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh) -> std::vector<std::size_t>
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
auto RunnerInitOps::loadTpOutputShards(Qwen4ExpModelRunner& runner, const TpShapes& sh, bool hasOutputWeight) -> ApiVoid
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

/// @brief Uploads fused `attn_qkv_gate` or split `attn_qkv`+`attn_gate` shards for one TP rank (`REQ-019-33`).
/// @satisfies REQ-019-33
auto RunnerInitOps::uploadTpQkvOrSplit(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    const std::string& pfx,
    std::size_t rank,
    LayerShard& target) -> ApiVoid
{
    if (runner.m_model->findTensor(pfx + "attn_qkv_gate.weight").has_value()) {
        return uploadDeltaNetQkvGateShardOn(runner, sh, pfx + "attn_qkv_gate.weight", rank, target.attnQkvGate);
    }
    const ApiVoid okQ = uploadDeltaNetQkvShardOn(runner, sh, pfx + "attn_qkv.weight", rank, target.attnQkv);
    if (!okQ) {
        return okQ;
    }
    return uploadDeltaNetGateShardOn(runner, sh, pfx + "attn_gate.weight", rank, target.attnGate);
}

/// @brief Uploads sharded DeltaNet weights and allocates state buffers for one TP rank (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::loadTpDeltaNetShard(
    Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    const std::string& pfx,
    std::size_t rank,
    LayerShard& target) -> ApiVoid
{
    compute::Backend& devB = *runner.m_devices[rank].backend;
    const ApiVoid ok7      = uploadTpQkvOrSplit(runner, sh, pfx, rank, target);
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
auto RunnerInitOps::loadTpFullAttnShard(
    Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    const std::string& pfx,
    std::size_t rank,
    LayerShard& target) -> ApiVoid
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

/// @brief Uploads sharded routed MoE 3D experts and router weights for one TP rank (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::loadTpRoutedMoeShard(
    Qwen4ExpModelRunner& runner,
    compute::Backend& devB,
    LayerWeights& layer,
    const TpMoeLoadArgs& args) -> ApiVoid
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
auto RunnerInitOps::loadTpMoeShard(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    const TpMoeLoadArgs& args) -> ApiVoid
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
auto RunnerInitOps::loadTpRankSlice(
    Qwen4ExpModelRunner& runner,
    LayerWeights& layer,
    const TpMoeLoadArgs& args,
    std::uint32_t layerCr) -> ApiVoid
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
auto RunnerInitOps::releaseTpUploadedLayerPages(
    const gguf::ShardedModel& model,
    const std::string& pfx,
    bool isRecurrent,
    bool loadMoe) noexcept -> void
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
        dropOne("attn_qkv.weight");
        dropOne("attn_gate.weight");
        dropOne("ssm_beta_alpha.weight");
        dropOne("ssm_beta.weight");
        dropOne("ssm_alpha.weight");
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
auto RunnerInitOps::loadTpLayer(
    Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::uint32_t i,
    bool loadMoe) -> ApiVoid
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
auto RunnerInitOps::allocHcOnlyScratch(
    compute::Backend& devB,
    const Qwen4ExpConfig& c,
    std::size_t hcDim,
    DeviceSlot& slot) noexcept -> bool
{
    return allocF32On(devB, hcDim, slot.bufResHc)
        && allocF32On(devB, hcDim, slot.bufHcIn)
        && allocF32On(devB, c.hcLowRank + c.hcCount, slot.bufHcLo)
        && allocF32On(devB, hcDim, slot.bufHcGate)
        && allocF32On(devB, c.hiddenDim, slot.bufMixed)
        && allocF32On(devB, c.hiddenDim, slot.bufBlockOut);
}

/// @brief Allocates routed MoE scratch buffers on `slot` (`REQ-019-01`).
auto RunnerInitOps::allocMoeOnlyScratch(
    compute::Backend& devB,
    const Qwen4ExpConfig& c,
    std::size_t localFf,
    DeviceSlot& slot) noexcept -> bool
{
    return allocF32On(devB, c.expertCount, slot.bufRouterLogits)
        && allocF32On(devB, c.expertUsedCount, slot.bufExpWeights)
        && allocF32On(devB, 1, slot.bufShGateScalar)
        && allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * localFf, slot.bufMoeGate)
        && allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * localFf, slot.bufMoeUp)
        && allocF32On(devB, static_cast<std::size_t>(c.expertUsedCount) * c.hiddenDim, slot.bufMoeOut);
}

/// @brief Allocates recurrent, attention, and shared-expert scratch buffers on `slot` (`REQ-019-01`).
auto RunnerInitOps::allocLayerScratch(
    compute::Backend& devB,
    const TpShapes& sh,
    DeviceSlot& slot) noexcept -> bool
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
auto RunnerInitOps::allocOutputScratch(compute::Backend& devB, std::size_t vocabRows, DeviceSlot& slot) noexcept -> bool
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
auto RunnerInitOps::allocMtpScratch(compute::Backend& devB, const Qwen4ExpConfig& c, std::size_t hcDim, DeviceSlot& slot) noexcept -> bool
{
    return allocF32On(devB, hcDim, slot.bufMtpLastHidden)
        && allocF32On(devB, hcDim, slot.bufMtpChainHidden)
        && allocF32On(devB, Qwen4ExpModelRunner::kMaxSpecBatch * hcDim, slot.bufMtpBatchH)
        && allocF32On(devB, c.hiddenDim, slot.bufMtpENorm)
        && allocF32On(devB, hcDim * 2, slot.bufMtpEhIn);
}

/// @brief Allocates QSA scratch buffers on active devices (`REQ-019-01`).
auto RunnerInitOps::allocQsaScratchAll(Qwen4ExpModelRunner& runner) noexcept -> ApiVoid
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
auto RunnerInitOps::resizeHostBuffers(Qwen4ExpModelRunner& runner, std::size_t hcDim, std::size_t pleTotalDim, bool hasAnyPle) -> void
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
/// @endcond

} // namespace herald::runner
