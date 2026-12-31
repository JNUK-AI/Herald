// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "RunnerInitOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Releases TP output shards on all ranks (`REQ-019-01`).
auto RunnerInitOps::releaseTpOutputShards(Qwen4ExpModelRunner& runner) noexcept -> void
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
auto RunnerInitOps::releaseTpResources(Qwen4ExpModelRunner& runner) noexcept -> void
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
auto RunnerInitOps::loadDflashDrafter(Qwen4ExpModelRunner& runner) -> ApiVoid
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
auto RunnerInitOps::releaseDflashResources(Qwen4ExpModelRunner& runner) noexcept -> void
{
    runner.m_dflash.reset();
    if ((runner.m_dflashDeviceIdx < runner.m_devices.size()) && (runner.m_devices[runner.m_dflashDeviceIdx].backend != nullptr)) {
        freeBuf(*runner.m_devices[runner.m_dflashDeviceIdx].backend, runner.m_dflashLmHead.id);
    }
}

/// @brief Validates backend list, context limit, and parses model config + tokenizer (`REQ-019-01`).
auto RunnerInitOps::validateAndParseInputs(
    const gguf::ShardedModel& model,
    const std::vector<std::shared_ptr<compute::Backend>>& backends,
    const Qwen4ExpRunnerOptions& options,
    std::optional<tokenizer::BpeTokenizer>& outTok) -> ApiConfig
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
auto RunnerInitOps::computeModelDims(
    const Qwen4ExpConfig& c,
    const gguf::ShardedModel& model,
    compute::KvCacheType kvType) noexcept -> ModelDims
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
auto RunnerInitOps::logLayerLoadProgress(std::uint32_t loaded, std::uint32_t numLayers, std::size_t deviceIdx) noexcept -> void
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
auto RunnerInitOps::computePpAuxOutputReserve(const Qwen4ExpModelRunner& runner) noexcept -> std::size_t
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
auto RunnerInitOps::finalizePpTail(
    Qwen4ExpModelRunner& runner,
    const ModelDims& dims,
    const std::vector<bool>& deviceHasPle) -> ApiVoid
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
auto RunnerInitOps::initializePipelineParallel(
    Qwen4ExpModelRunner& runner,
    const ModelDims& dims,
    const LayerFootprints& fp) -> ApiVoid
{
    const Qwen4ExpConfig& c               = runner.m_config;
    std::size_t totalBudget               = 0;
    const std::vector<std::size_t> budget = computePpDeviceBudgets(runner, totalBudget);
    const std::size_t targetMoe           = runner.m_options.gpuMoeLayers.has_value()
        ? std::min<std::size_t>(*runner.m_options.gpuMoeLayers, c.numLayers)
        : ((totalBudget > 0) ? c.numLayers : 0);
    const std::size_t auxOutReserve       = computePpAuxOutputReserve(runner);
    std::vector<double> pcieBw(runner.m_devices.size(), 0.0);
    for (std::size_t d = 0U; d < runner.m_devices.size(); ++d) {
        pcieBw[d] = runner.m_devices[d].backend->deviceTopology().estPcieBandwidthGBps;
    }
    const PipelineLayerPlan plan = planPipelineLayerPlacement(PipelinePlacementInput {
        budget, fp.denseBytes, fp.moeBytes, &fp.moeSupported, fp.outputBytes + auxOutReserve, targetMoe, runner.m_options.gpuMoeLayers.has_value(), pcieBw });
    runner.m_outputDeviceIdx     = plan.outputDeviceIdx;
    runner.m_devices.front().tailLogits.resize(peerVocabularyRows(runner, plan, fp, budget.front()));
    const ApiVoid out = loadPpOutputWeights(runner, dims);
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

std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError> Qwen4ExpModelRunner::loadFromFile(
    std::string_view firstShardPath,
    std::vector<std::shared_ptr<compute::Backend>> backends,
    Qwen4ExpRunnerOptions options)
{
    const std::expected<std::string, herald::types::APIError> resolved = resolveModelPath(firstShardPath);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }
    std::expected<gguf::ShardedModel, gguf::ErrorCode> sharded = gguf::ShardedModel::open(*resolved);
    if (!sharded) {
        return std::unexpected(detail::runnerError(std::string(gguf::describeError(sharded.error())), "gguf_load_failed"));
    }
    return initialize(std::make_unique<gguf::ShardedModel>(std::move(*sharded)), std::move(backends), std::move(options));
}

} // namespace herald::runner
