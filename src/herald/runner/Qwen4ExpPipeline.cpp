// REQ-019-01, REQ-019-37, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "RunnerInitOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Computes free-VRAM budget for a single PP device slot (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::computeSinglePpDeviceBudget(
    const compute::Backend& b,
    std::size_t devIdx,
    std::size_t numDevices,
    std::size_t baseReserve) noexcept -> std::size_t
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
    // Reserve modest extra VRAM headroom on devices already carrying display/external allocations;
    // topo.freeMemBytes already excludes live display allocations (REQ-008, REQ-019-01, REQ-019-36).
    const bool hasExternalVramUse  = (topo.freeMemBytes > 0U) && ((topo.freeMemBytes * 10ULL) < (totalGlobalMem * 9ULL));
    const std::size_t dispHeadroom = hasExternalVramUse ? (384ULL * 1024ULL * 1024ULL) : 0ULL;
    const std::size_t reserve      = baseReserve + dispHeadroom;
    return baseFree - std::min(baseFree, reserve);
}

/// @brief Computes free-VRAM budgets per device for PP placement (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::computePpDeviceBudgets(
    const Qwen4ExpModelRunner& runner,
    std::size_t& totalBudget) -> std::vector<std::size_t>
{
    const Qwen4ExpConfig& c      = runner.m_config;
    const std::size_t numDevices = runner.m_devices.size();
    std::vector<std::size_t> budget(numDevices, 0);
    totalBudget           = 0;
    std::size_t qsaLayers = 0;
    for (const bool rec : c.recurrentLayers) {
        qsaLayers += rec ? std::size_t { 0 } : std::size_t { 1 };
    }
    const std::size_t batchCap = std::clamp<std::size_t>(std::max(runner.m_options.maxPrefillBatch, Qwen4ExpModelRunner::kMaxSpecBatch), 1U, Qwen4ExpModelRunner::kMaxPrefillBatch);
    // REQ-019-36: match actual ~395 MiB ensureBatchBuffers footprint at batchCap = 512 (784 KiB/tok).
    const std::size_t batchScratchEst  = batchCap * 784ULL * 1024ULL;
    const std::size_t recLayers        = (c.numLayers > qsaLayers) ? (c.numLayers - qsaLayers) : 0U;
    const std::size_t convDim          = (static_cast<std::size_t>(c.ssmGroupCount) * 2U + c.ssmTimeStepRank) * c.ssmStateSize;
    const std::size_t convBytes        = (c.ssmConvKernel > 1U) ? (convDim * static_cast<std::size_t>(c.ssmConvKernel - 1U) * sizeof(float)) : 0U;
    const std::size_t ssmBytes         = static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize * sizeof(float);
    const std::size_t specSnapPerLayer = (Qwen4ExpModelRunner::kMaxSpecBatch - 1U) * (convBytes + ssmBytes);
    // REQ-019-01: only speculative verification allocates rollback snapshots.
    // Keep the KV, scratch and display margins independent of this decision.
    const bool verifyDrafts       = runner.m_options.enableMtp || !runner.m_options.dflashModelPath.empty() || runner.m_options.specConfig.enabled();
    const std::size_t specReserve = verifyDrafts ? ((recLayers + numDevices - 1U) / numDevices) * specSnapPerLayer : 0U;
    // REQ-019-37: 384 MiB base reserve balances dual-GPU stage packing while dispHeadroom protects display GPUs.
    const std::size_t baseReserve = (384ULL * 1024ULL * 1024ULL) + batchScratchEst + specReserve;
    for (std::size_t d = 0; d < numDevices; ++d) {
        // REQ-019-41: stage 0 holds extra recurrent layers plus cold-staging and AMDGPU GART/scanout pins during speculative verify.
        const std::size_t stage0SpecMargin = (verifyDrafts && (d == 0U) && (numDevices > 1U)) ? (384ULL * 1024ULL * 1024ULL) : 0ULL;
        budget[d]                          = computeSinglePpDeviceBudget(*runner.m_devices[d].backend, d, numDevices, baseReserve + stage0SpecMargin);
        totalBudget += budget[d];
    }
    return budget;
}

/// @brief Check whether both pipeline stages can project the final hidden vector.
/// @details REQ-019-15 leaves draft and verification passes on the complete head.
/// @param[in] runner Model and decoding options.
/// @param[in] plan Assigned pipeline stages.
/// @return Encoding for a compatible pair or no value for an indivisible head.
/// @throws std::bad_alloc if tensor lookup fails to allocate.
auto RunnerInitOps::partitionWeightType(const Qwen4ExpModelRunner& runner, const PipelineLayerPlan& plan) -> std::optional<gguf::TensorType>
{
    const Qwen4ExpRunnerOptions& opts = runner.m_options;
    if ((runner.m_devices.size() != 2U) || (plan.outputDeviceIdx != 1U) || (plan.layerDevice.front() != 0U)) {
        return std::nullopt;
    }
    if (opts.enableMtp || opts.specConfig.enabled() || !opts.dflashModelPath.empty()) {
        return std::nullopt;
    }
    const std::optional<gguf::TensorRef> head = runner.m_model->findTensor("output.weight");
    const bool valid                          = head.has_value() && (head->info->dimensionCount == 2U)
        && (head->info->dimensions[0] == runner.m_config.hiddenDim)
        && (head->info->dimensions[1] == runner.m_config.vocabSize);
    return valid ? std::optional { head->info->type } : std::nullopt;
}

/// @brief Choose a peer partition within the remaining device budget.
/// @details REQ-019-23. Balance the profiled GGUF v3 Q8_0 head when the reserved space permits.
/// @param[in] config Model dimensions.
/// @param[in] type Output matrix encoding.
/// @param[in] outputBytes Full output footprint in bytes.
/// @param[in] budget Available bytes after reserves and assigned layers.
/// @return Peer rows or zero for a single projection.
/// @throws None (noexcept).
/// @satisfies REQ-019-23
auto RunnerInitOps::planPeerRows(const Qwen4ExpConfig& config, gguf::TensorType type, std::size_t outputBytes, std::size_t budget) noexcept -> std::size_t
{
    const std::uint64_t vocab = config.vocabSize;
    if ((vocab < 131072U) || (outputBytes == 0U)) {
        return 0U;
    }
    const auto fits = [&](std::uint64_t rows) noexcept {
        // REQ-019-23. Divide before scaling. Both remainder factors fit in 32 bits.
        const std::uint64_t tail    = (outputBytes % vocab) * rows;
        const std::uint64_t weights = (outputBytes / vocab) * rows + (tail + vocab - 1U) / vocab;
        // REQ-019-22. Reserve logits, one maximum and 256 score and index pairs.
        const std::uint64_t scratch = rows * sizeof(float) + 257U * (sizeof(float) + sizeof(std::uint32_t));
        return (budget >= scratch) && (weights <= budget - scratch);
    };
    if ((vocab == 248320U) && (config.hiddenDim == 2048U) && (type == gguf::TensorType::Q8_0) && (fits(124160U))) {
        return 124160U;
    }
    const std::size_t fallback = static_cast<std::size_t>((vocab * 2U / 5U) & ~std::uint64_t { 31 });
    return fits(fallback) ? fallback : 0U;
}

/// @brief Select a contiguous tail of the vocabulary for the first pipeline stage.
/// @details REQ-019-15 retains the full KV budget and leaves speculative verification on its original device.
/// @param[in] runner Initialised device list and model options.
/// @param[in] plan Committed layer assignments.
/// @param[in] fp Layer footprints including full context storage.
/// @param[in] budget First device budget after reserves, in bytes.
/// @return Peer row count, or zero for the ordinary output path.
/// @throws std::bad_alloc if tensor lookup fails to allocate.
auto RunnerInitOps::peerVocabularyRows(const Qwen4ExpModelRunner& runner, const PipelineLayerPlan& plan, const LayerFootprints& fp, std::size_t budget) -> std::size_t
{
    const std::optional<gguf::TensorType> type = partitionWeightType(runner, plan);
    if (!type) {
        return 0;
    }
    const compute::BackendInfo& first = runner.m_devices.front().backend->info();
    const compute::BackendInfo& last  = runner.m_devices.back().backend->info();
    const std::size_t vocab           = runner.m_config.vocabSize;
    // The reference pair exercises the same gather with small, uneven partitions.
    if ((first.kind == compute::BackendKind::CpuReference) && (last.kind == compute::BackendKind::CpuReference)) {
        return (vocab * 2U) / 5U;
    }
    if ((first.kernelProfile != "amd/gfx1200") || (last.kernelProfile != "amd/gfx1200")) {
        return 0;
    }
    bool stage0SpillsMoe = false;
    for (std::size_t i = 0; i < plan.layerDevice.size(); ++i) {
        if (plan.layerDevice[i] == 0U) {
            budget -= std::min(budget, fp.denseBytes[i]);
            if (plan.wantMoeOnDevice[i]) {
                budget -= std::min(budget, fp.moeBytes[i]);
            } else {
                if (fp.moeSupported[i]) {
                    stage0SpillsMoe = true;
                }
            }
        }
    }
    // REQ-019-41: preserve 512 MiB stage-0 cold-staging and KV-growth headroom so peer
    // vocabulary partitioning never oversubscribes physical VRAM into host GTT.
    if (stage0SpillsMoe) {
        constexpr std::size_t kColdStagingAndKvReserve = 512ULL * 1024ULL * 1024ULL;
        budget -= std::min(budget, kColdStagingAndKvReserve);
    }
    return planPeerRows(runner.m_config, *type, fp.outputBytes, budget);
}

/// @brief Upload disjoint GGUF row slices without duplicating the projection.
/// @details REQ-019-15 preserves the original row encoding and token order.
/// @param[in,out] runner Owner of the projection and scratch buffers.
/// @param[in] name Output or tied embedding tensor.
/// @return Success or the first allocation or upload failure.
/// @throws std::bad_alloc if host staging fails.
auto RunnerInitOps::loadPpVocabulary(Qwen4ExpModelRunner& runner, std::string_view name) -> ApiVoid
{
    DeviceSlot& peer        = runner.m_devices.front();
    compute::Backend& out   = *runner.m_devices[runner.m_outputDeviceIdx].backend;
    const std::size_t count = peer.tailLogits.size();
    if (count == 0U) {
        return uploadDeviceOn(out, *runner.m_model, name, runner.m_lmHead);
    }
    const std::size_t cut = runner.m_config.vocabSize - count;
    // REQ-019-22. The peer needs its own bounded selection buffers before decoding.
    if (!allocOutputScratch(*peer.backend, count, peer)) {
        return std::unexpected(detail::runnerError("Failed to allocate peer sampling buffers", "alloc_failed"));
    }
    const ApiVoid tail = uploadRowSliceOn(*peer.backend, *runner.m_model, name, SliceRange { cut, count }, peer.vocabularyTail);
    if (!tail) {
        return tail;
    }
    return uploadRowSliceOn(out, *runner.m_model, name, SliceRange { 0, cut }, runner.m_lmHead);
}

/// @brief Releases uploaded PP output-head tensor pages on non-CPU backends (`REQ-019-01`).
auto RunnerInitOps::releasePpOutputPages(const gguf::ShardedModel& model, const compute::Backend& outB, const ModelDims& dims) noexcept -> void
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
auto RunnerInitOps::loadPpOutputWeights(Qwen4ExpModelRunner& runner, const ModelDims& dims) -> ApiVoid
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
    const ApiVoid ok                  = loadPpVocabulary(runner, lmHeadName);
    if (!ok) {
        return ok;
    }
    releasePpOutputPages(*runner.m_model, outB, dims);
    return dims.hasAnyPle ? bindPleTable(runner) : ApiVoid { };
}

/// @brief Uploads PP DeltaNet recurrent weights supporting fused or split pairs (`REQ-019-33`).
/// @satisfies REQ-019-33
auto RunnerInitOps::loadPpRecurrentWeights(
    compute::Backend& devB,
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const std::pair<const ModelDims*, const std::string*>& ctx,
    LayerWeights& layer) -> ApiVoid
{
    const std::string& pfx = *ctx.second;
    const ApiVoid qkvOk    = model.findTensor(pfx + "attn_qkv_gate.weight").has_value()
        ? uploadDeviceOn(devB, model, pfx + "attn_qkv_gate.weight", layer.attnQkvGate, false)
        : ApiVoid { };
    if (!qkvOk.has_value()) {
        return qkvOk;
    }
    if (layer.attnQkvGate.id == compute::invalidBufferId) {
        const ApiVoid okQ = uploadDeviceOn(devB, model, pfx + "attn_qkv.weight", layer.attnQkv, false);
        if (!okQ.has_value()) {
            return okQ;
        }
        const ApiVoid okG = uploadDeviceOn(devB, model, pfx + "attn_gate.weight", layer.attnGate, false);
        if (!okG.has_value()) {
            return okG;
        }
    }
    const ApiVoid baOk = uploadFusedOrRowPairOn(devB, model, pfx + "ssm_beta_alpha.weight", { pfx + "ssm_beta.weight", pfx + "ssm_alpha.weight" }, layer.ssmBetaAlpha);
    if (!baOk.has_value()) {
        return baOk;
    }
    const std::array<std::tuple<const char*, DeviceWeight*, bool>, 5> specs { {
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
auto RunnerInitOps::loadPpLayerAttn(
    Qwen4ExpModelRunner& runner,
    compute::Backend& devB,
    const ModelDims& dims,
    const std::string& pfx,
    LayerWeights& layer) -> ApiVoid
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
auto RunnerInitOps::releaseOptBuf(compute::Backend& devB, const std::expected<BufId, compute::ErrorCode>& buf) noexcept -> void
{
    if (buf) {
        detail::releaseComputeBufferId(devB, *buf);
    }
}

/// @brief Upload three expert tensors and their router weights in order.
/// @details `REQ-019-27` retains one complete source until each synchronous upload returns.
/// @param[in,out] devB Destination backend.
/// @param[in] ids Allocated gate, up and down buffers.
/// @param[in] refs Validated GGUF v3 tensor ranges in destination order.
/// @param[in,out] layer Owner of the router weights and device identifiers.
/// @param[in] model Owner of the tensor mappings and shard descriptors.
/// @return True when every upload succeeds.
/// @throws None (noexcept).
/// @satisfies REQ-019-27
bool RunnerInitOps::uploadMoeTriplet(compute::Backend& devB, const std::array<BufId, 3>& ids, const std::array<gguf::TensorRef, 3>& refs, LayerWeights& layer, const gguf::ShardedModel& model) noexcept
{
    for (std::size_t i = 0; i < refs.size(); ++i) {
        const gguf::TensorRef& ref = refs[i];
        std::unique_ptr<const std::byte[]> storage;
        // REQ-019-27, REQ-019-36: bounded 8-thread pread() staging avoids single-threaded mmap faults during upload.
        if (devB.info().kernelProfile == "amd/gfx1200") {
            storage = stageExpertWeight(ref.data.size(), queryHostAvailableBytes(), [&](std::span<std::byte> destination) noexcept {
                return readWeightStripes(model, ref, destination);
            });
        }
        const std::span<const std::byte> source = storage ? std::span<const std::byte>(storage.get(), ref.data.size()) : ref.data;
        if (!devB.upload(ids[i], source)) {
            return false;
        }
    }
    return uploadF32VecOn(devB, layer.routerWeight, layer.routerWeightDev.id)
        && uploadF32VecOn(devB, layer.sharedGateWeight, layer.sharedGateWeightDev.id);
}

/// @brief Finalizes `LayerWeights` MoE descriptors after successful upload (`REQ-019-01`).
auto RunnerInitOps::commitMoeDescriptors(LayerWeights& layer, const Qwen4ExpConfig& c, const std::array<BufId, 3>& ids, bool pinned) noexcept -> void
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
auto RunnerInitOps::tryLoadPinnedMoe(
    compute::Backend& devB,
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const std::string& pfx,
    LayerWeights& layer) -> void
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
        && uploadMoeTriplet(devB, { *gId, *uId, *dId }, { gRef, uRef, dRef }, layer, model);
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
auto RunnerInitOps::releaseMoePages(
    const gguf::ShardedModel& model,
    const gguf::TensorRef& g,
    const gguf::TensorRef& u,
    const gguf::TensorRef& d) noexcept -> void
{
    model.releaseTensorPages(g);
    model.releaseTensorPages(u);
    model.releaseTensorPages(d);
}

/// @brief Uploads PP routed MoE tensors into `DeviceLocal` VRAM (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::tryLoadDeviceMoe(
    compute::Backend& devB,
    LayerWeights& layer,
    const DeviceMoeLoadArgs& args) -> ApiVoid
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
        && uploadMoeTriplet(devB, { *gId, *uId, *dId }, { gRef, uRef, dRef }, layer, args.model);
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
auto RunnerInitOps::loadSharedExpertWeights(compute::Backend& devB, const gguf::ShardedModel& model, const std::string& pfx, LayerWeights& layer) -> ApiVoid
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
auto RunnerInitOps::loadPpLayerPle(
    compute::Backend& devB,
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const std::string& pfx,
    LayerWeights& layer) -> ApiVoid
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
auto RunnerInitOps::loadPpLayerMoe(
    Qwen4ExpModelRunner& runner,
    compute::Backend& devB,
    const std::string& pfx,
    LayerWeights& layer,
    bool wantDevice) -> ApiVoid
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
auto RunnerInitOps::loadPpLayerBody(
    Qwen4ExpModelRunner& runner,
    compute::Backend& devB,
    const ModelDims& dims,
    std::uint32_t i,
    bool wantMoe) -> ApiVoid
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
auto RunnerInitOps::loadPpLayer(
    Qwen4ExpModelRunner& runner,
    const ModelDims& dims,
    std::uint32_t i,
    const PipelineLayerPlan& plan,
    std::vector<bool>& deviceHasPle) -> ApiVoid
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
auto RunnerInitOps::allocOnePpDeviceScratch(
    Qwen4ExpModelRunner& runner,
    const ModelDims& dims,
    const TpShapes& ppSh,
    std::size_t d,
    bool hasPle) noexcept -> ApiVoid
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
auto RunnerInitOps::allocPpDeviceScratch(
    Qwen4ExpModelRunner& runner,
    const ModelDims& dims,
    const std::vector<bool>& deviceHasPle) noexcept -> ApiVoid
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
auto RunnerInitOps::loadPpMtpHead(
    compute::Backend& outB,
    const gguf::ShardedModel& model,
    const std::string& mtpPfx,
    MtpBlock& mtp) -> ApiVoid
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
auto RunnerInitOps::loadPpMtp(Qwen4ExpModelRunner& runner, const ModelDims& dims) -> ApiVoid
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
/// @endcond

} // namespace herald::runner
