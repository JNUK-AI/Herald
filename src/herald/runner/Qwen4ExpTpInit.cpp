// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "RunnerInitOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Checks whether native MTP tensors exist for `mtpPfx` (`REQ-019-01`).
auto RunnerInitOps::hasMtpTensors(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const Qwen4ExpRunnerOptions& opts, const std::string& mtpPfx) noexcept -> bool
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

/// @brief Loads host MTP norm vectors and prepares shard slots (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::initTpMtpHostNorms(
    const gguf::ShardedModel& model,
    const std::string& mtpPfx,
    std::size_t tp,
    MtpBlock& mtp,
    TpMtpNorms& norms) -> ApiVoid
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
auto RunnerInitOps::loadTpMtpRank(
    Qwen4ExpModelRunner& runner,
    const TpMoeLoadArgs& args,
    const TpMtpNorms& norms,
    MtpBlock& mtp) -> ApiVoid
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
auto RunnerInitOps::loadTpMtp(
    Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::size_t perRankUsed,
    const std::pair<std::size_t, bool>& gpuBudget) -> ApiVoid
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
auto RunnerInitOps::spawnTpWorkers(Qwen4ExpModelRunner& runner, std::size_t tp) -> void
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
auto RunnerInitOps::allocOneTpRankScratch(Qwen4ExpModelRunner& runner, const TpShapes& sh, std::size_t rank) -> ApiVoid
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
auto RunnerInitOps::allocAllTpScratch(Qwen4ExpModelRunner& runner, const TpShapes& sh) -> ApiVoid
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
    const std::size_t redScale = (sh.tp == 2U) ? 2U : 1U;
    runner.m_hTpPartials.assign(sh.tp, std::vector<float>(batchCap * runner.m_config.hiddenDim));
    runner.m_hTpPartialsF16.assign(sh.tp, std::vector<std::uint16_t>(batchCap * runner.m_config.hiddenDim));
    runner.m_hTpReduced.assign(redScale * batchCap * runner.m_config.hiddenDim, 0.0F);
    runner.m_hTpReducedF16.assign(redScale * batchCap * runner.m_config.hiddenDim, 0U);
    runner.m_tpResults.assign(sh.tp, ApiVoid { });
    return { };
}

/// @brief Estimates PLE tensor and ring bytes for one TP layer (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::measureTpPleBytes(
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const TpShapes& sh,
    const std::string& pfx) noexcept -> std::size_t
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
auto RunnerInitOps::measureTpDenseLayerBytes(
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const TpShapes& sh,
    std::uint32_t i,
    std::size_t maxCtx) noexcept -> std::size_t
{
    const std::string pfx    = "blk." + std::to_string(i) + ".";
    const std::size_t shSexp = (tensorDeviceBytes(model, pfx + "ffn_gate_shexp.weight")
                                   + tensorDeviceBytes(model, pfx + "ffn_up_shexp.weight")
                                   + tensorDeviceBytes(model, pfx + "ffn_down_shexp.weight"))
        / sh.tp;
    std::size_t total = tensorDeviceBytes(model, pfx + "hc_attn_norm.weight", true)
        + fusedOrPairBytes(model, pfx + "hc_attn_down_inject.weight", { pfx + "hc_attn_down.weight", pfx + "hc_attn_inject.weight" })
        + tensorDeviceBytes(model, pfx + "hc_attn_up.weight")
        + tensorDeviceBytes(model, pfx + "hc_ffn_norm.weight", true)
        + fusedOrPairBytes(model, pfx + "hc_ffn_down_inject.weight", { pfx + "hc_ffn_down.weight", pfx + "hc_ffn_inject.weight" })
        + tensorDeviceBytes(model, pfx + "hc_ffn_up.weight")
        + shSexp;
    if (c.pleLayers[i]) {
        total += measureTpPleBytes(model, c, sh, pfx);
    }
    if (c.recurrentLayers[i]) {
        const std::size_t shRec = (fusedOrPairBytes(model, pfx + "attn_qkv_gate.weight", { pfx + "attn_qkv.weight", pfx + "attn_gate.weight" })
                                      + fusedOrPairBytes(model, pfx + "ssm_beta_alpha.weight", { pfx + "ssm_beta.weight", pfx + "ssm_alpha.weight" })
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
auto RunnerInitOps::measureTpQsaBytes(
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const Qwen4ExpRunnerOptions& opts,
    std::uint32_t i) noexcept -> std::size_t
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
auto RunnerInitOps::measureTpRankBaseBytes(
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const TpShapes& sh,
    const Qwen4ExpRunnerOptions& opts,
    bool hasOutputWeight) noexcept -> std::size_t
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
auto RunnerInitOps::loadAllTpLayers(
    Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    const LayerFootprints& fp,
    const std::pair<std::size_t, bool>& gpuBudget,
    bool hasOutputWeight) -> std::expected<std::size_t, herald::types::APIError>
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
auto RunnerInitOps::applyTpShapes(Qwen4ExpModelRunner& runner, const TpShapes& sh) noexcept -> void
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
auto RunnerInitOps::clampTpPrefillBatchAfterLoad(
    Qwen4ExpModelRunner& runner,
    std::size_t usedPerRank,
    std::pair<std::size_t, bool> gpuBudget) noexcept -> void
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
auto RunnerInitOps::loadTpSpecHead(
    Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::size_t used,
    std::pair<std::size_t, bool> gpuBudget,
    bool hasOutputWeight) -> ApiVoid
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
auto RunnerInitOps::clampTpPrefillBatchForFreeVram(Qwen4ExpModelRunner& runner) noexcept -> void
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
auto RunnerInitOps::initializeTensorParallel(
    Qwen4ExpModelRunner& runner,
    const LayerFootprints& fp,
    bool hasOutputWeight) -> ApiVoid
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
/// @endcond

} // namespace herald::runner
