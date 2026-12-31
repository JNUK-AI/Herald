#pragma once

// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "Qwen4ExpRunnerUtils.hpp"

namespace herald::runner {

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

    static void freeBuf(compute::Backend& backend, BufId& id) noexcept;

    static void releaseShardHcAndAttn(compute::Backend& b, LayerShard& sh) noexcept;

    static void releaseShardQsaAndMoe(compute::Backend& b, LayerShard& sh) noexcept;

    static void releaseLayerHcAndAttn(compute::Backend& b, LayerWeights& layer) noexcept;

    static void releaseLayerQsaAndMoe(compute::Backend& b, LayerWeights& layer) noexcept;

    static void releaseTpMtpHeadShards(Qwen4ExpModelRunner& runner, MtpBlock& mtp) noexcept;

    static void releaseMtpBlock(Qwen4ExpModelRunner& runner) noexcept;

    static void releaseDeviceOutputScratch(compute::Backend& b, DeviceSlot& d) noexcept;

    static void releaseDeviceCoreScratch(compute::Backend& b, DeviceSlot& d) noexcept;

    static void releaseDeviceBatchScratch(compute::Backend& b, DeviceSlot& d) noexcept;

    static void releaseDeviceAuxScratch(compute::Backend& b, DeviceSlot& d) noexcept;
    [[nodiscard]] static bool isNativeQuant(gguf::TensorType t) noexcept;
    [[nodiscard]] static bool isGpuMoeSupportedType(gguf::TensorType t) noexcept;
    [[nodiscard]] static std::size_t quantBlockSize(gguf::TensorType t) noexcept;
    [[nodiscard]] static ApiVoid bindHost(const gguf::ShardedModel& model, std::string_view name, HostTensor& out);

    /// @brief Select ordinary pages for the resident dual-device embedding table.
    /// @details `REQ-019-26` avoids requesting Linux huge pages during pipelined gfx1200 startup.
    /// @param[in] count Number of devices.
    /// @param[in] tensorParallel Whether the runner shards layers across devices.
    /// @param[in] first First kernel profile.
    /// @param[in] last Last kernel profile.
    /// @return True for a pair of pipelined gfx1200 devices.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-26
    [[nodiscard]] static bool ordinaryPlePages(std::size_t count, bool tensorParallel, std::string_view first, std::string_view last) noexcept;

    /// @brief Warm the file cache without retaining a private copy of the table.
    /// @details `REQ-019-30` stops optional reads when memory falls or the source becomes unavailable.
    /// @tparam Available Non-throwing query for current host capacity.
    /// @tparam Read Non-throwing synchronous reader for one block of encoded weights.
    /// @param[in] bytes Length of the validated GGUF v3 tensor in bytes.
    /// @param[in] available Query host headroom before each read.
    /// @param[in] read Fetch a block at the supplied tensor offset into reusable storage.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-30
    template <typename Available, typename Read>
    static void warmEmbeddingCache(std::size_t bytes, Available available, Read read) noexcept
    {
        constexpr std::size_t block  = 32ULL * 1024ULL * 1024ULL;
        constexpr std::size_t margin = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        // REQ-019-30. Allow for both the scratch block and file data plus runtime allocations.
        constexpr std::size_t threshold = kPleMmapHeadroomBytes + margin + 2U * block;
        std::unique_ptr<std::byte[]> storage;
        for (std::size_t offset = 0U; offset < bytes;) {
            if (available() < threshold) {
                return;
            }
            const std::size_t length = std::min(block, bytes - offset);
            if (!storage) {
                try {
                    storage = std::make_unique_for_overwrite<std::byte[]>(length);
                } catch (const std::bad_alloc&) {
                    return;
                }
            }
            if (!read(offset, std::span<std::byte>(storage.get(), length))) {
                return;
            }
            offset += length;
        }
    }

    /// @brief Fill disjoint stripes from a validated tensor on the owning shard.
    /// @details `REQ-019-28` joins all readers before publication and restores failed POSIX.1-2024 pread ranges from the mapping.
    /// @param[in] model Owner of the GGUF v3 shard descriptors.
    /// @param[in] ref Original tensor bytes and shard index.
    /// @param[out] dst Separate storage covering the exact tensor extent.
    /// @return False for mismatched extents, otherwise true after all copies finish.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-28
    [[nodiscard]] static bool readWeightStripes(const gguf::ShardedModel& model, const gguf::TensorRef& ref, std::span<std::byte> dst) noexcept;
    [[nodiscard]] static bool materializePleToAnonRam(Qwen4ExpModelRunner& runner, const gguf::TensorRef& ref) noexcept;
    [[nodiscard]] static ApiVoid bindPleTable(Qwen4ExpModelRunner& runner);

    /// @brief Copy eligible token rows into host memory after loading the PLE table.
    /// @details `REQ-019-25` preserves GGUF v3 tensor bytes and reserves space for both mappings.
    /// @param[in] rows Complete encoded token table from the validated tensor.
    /// @param[in] available Available host bytes excluding reclaimable ZFS cache.
    /// @param[in] isZfs Whether the token shard uses ZFS.
    /// @return Owned bytes on success or a null pointer to retain the original mapping.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-25
    [[nodiscard]] static std::unique_ptr<const std::byte[]> copyTokenEmbeddings(std::span<const std::byte> rows, std::size_t available, bool isZfs) noexcept;

    /// @brief Retain a private token table after the PLE allocation succeeds.
    /// @details `REQ-019-25` keeps the original GGUF v3 mapping until every encoded row has an owner.
    /// @param[in,out] runner Owner of the mapping and optional private table.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-25
    static void cacheTokenEmbeddings(Qwen4ExpModelRunner& runner) noexcept;

    static void finalizePleTable(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static ApiVoid loadHostF32(const gguf::ShardedModel& model, std::string_view name, std::vector<float>& out);
    [[nodiscard]] static std::size_t tensorDeviceBytes(const gguf::ShardedModel& model, std::string_view name, bool forceF32 = false) noexcept;
    [[nodiscard]] static bool allocF32On(compute::Backend& backend, std::size_t elems, BufId& out) noexcept;
    [[nodiscard]] static ApiBuf uploadBytesOn(compute::Backend& backend, std::span<const std::byte> bytes) noexcept;
    [[nodiscard]] static bool uploadF32VecOn(compute::Backend& backend, const std::vector<float>& src, BufId& out) noexcept;
    [[nodiscard]] static ApiVoid uploadDeviceF16(compute::Backend& backend, const gguf::TensorRef& ref, std::string_view name, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadDeviceDequantF32(compute::Backend& backend, const gguf::TensorRef& ref, std::string_view name, DeviceWeight& out);
    [[nodiscard]] static bool canUploadAsF16(const compute::Backend& backend, const gguf::TensorRef& ref, bool forceF32) noexcept;
    [[nodiscard]] static ApiVoid uploadDeviceOn(compute::Backend& backend, const gguf::ShardedModel& model, std::string_view name, DeviceWeight& out, bool forceF32 = false);
    [[nodiscard]] static std::size_t fusedOrPairBytes(const gguf::ShardedModel& model, std::string_view fusedName, std::pair<std::string_view, std::string_view> splitNames) noexcept;
    [[nodiscard]] static ApiVoid uploadFusedOrRowPairOn(compute::Backend& backend, const gguf::ShardedModel& model, std::string_view fusedName, std::pair<std::string_view, std::string_view> splitNames, DeviceWeight& out);
    [[nodiscard]] static bool hasSupportedMoeRefs(const gguf::ShardedModel& model, const std::string& pfx) noexcept;
    [[nodiscard]] static std::size_t measureDenseLayerBytes(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const ModelDims& dims, const Qwen4ExpRunnerOptions& opts, std::uint32_t i) noexcept;
    [[nodiscard]] static LayerFootprints measureLayerFootprints(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const ModelDims& dims, const Qwen4ExpRunnerOptions& opts);
    [[nodiscard]] static bool hasQsaTensors(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const Qwen4ExpRunnerOptions& opts, const std::string& pfx, std::uint32_t layerCr) noexcept;
    [[nodiscard]] static bool isTpDivisible(const Qwen4ExpConfig& c, std::size_t tp) noexcept;
    [[nodiscard]] static std::expected<TpShapes, herald::types::APIError> validateTpShapes(const Qwen4ExpConfig& c, const Qwen4ExpRunnerOptions& opts, std::size_t tp) noexcept;
    [[nodiscard]] static ApiVoid uploadPackedShardF16(compute::Backend& backend, gguf::TensorType type, std::span<const std::byte> packed, std::pair<std::size_t, std::size_t> rowsCols, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadPackedShardMatrix(compute::Backend& backend, gguf::TensorType type, std::span<const std::byte> packed, std::pair<std::size_t, std::size_t> rowsCols, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadRowSliceOn(compute::Backend& backend, const gguf::ShardedModel& model, std::string_view name, const SliceRange& range, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadColSliceOn(compute::Backend& backend, const gguf::ShardedModel& model, std::string_view name, const SliceRange& range, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadDeltaNetQkvGateShardOn(const Qwen4ExpModelRunner& runner, const TpShapes& sh, std::string_view name, std::size_t rank, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadDeltaNetQkvShardOn(const Qwen4ExpModelRunner& runner, const TpShapes& sh, std::string_view name, std::size_t rank, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadDeltaNetGateShardOn(const Qwen4ExpModelRunner& runner, const TpShapes& sh, std::string_view name, std::size_t rank, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadTpQkvOrSplit(const Qwen4ExpModelRunner& runner, const TpShapes& sh, const std::string& pfx, std::size_t rank, LayerShard& target);
    [[nodiscard]] static ApiVoid uploadDeltaNetBetaAlphaShardOn(const Qwen4ExpModelRunner& runner, const TpShapes& sh, std::string_view name, std::size_t rank, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadDeltaNetConv1dShardOn(const Qwen4ExpModelRunner& runner, const TpShapes& sh, std::string_view name, std::size_t rank, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadDeltaNetVecShardOn(const Qwen4ExpModelRunner& runner, const TpShapes& sh, std::string_view name, std::size_t rank, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadDeltaNetSsmOutShardOn(const Qwen4ExpModelRunner& runner, const TpShapes& sh, std::string_view name, std::size_t rank, DeviceWeight& out);
    [[nodiscard]] static ApiVoid uploadMoe3DRowShardOn(compute::Backend& backend, const gguf::TensorRef& ref, const SliceRange& range, BufId& outId);
    [[nodiscard]] static ApiVoid uploadMoe3DColShardOn(compute::Backend& backend, const gguf::TensorRef& ref, const SliceRange& range, BufId& outId);
    [[nodiscard]] static ApiVoid loadHostLayerMeta(const gguf::ShardedModel& model, const std::string& pfx, LayerWeights& layer);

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
    [[nodiscard]] static ApiVoid loadPleWeights(compute::Backend& devB, const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const std::string& pfx, LayerWeights& layer);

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
        const ApiVoid ok3      = uploadFusedOrRowPairOn(devB, model, pfx + "hc_attn_down_inject.weight", { pfx + "hc_attn_down.weight", pfx + "hc_attn_inject.weight" }, target.hcAttnDownInject);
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
        const ApiVoid ok      = uploadFusedOrRowPairOn(devB, model, pfx + "hc_ffn_down_inject.weight", { pfx + "hc_ffn_down.weight", pfx + "hc_ffn_inject.weight" }, target.hcFfnDownInject);
        if (!ok) {
            return ok;
        }
        return uploadDeviceOn(devB, model, pfx + "hc_ffn_up.weight", target.hcFfnUp);
    }
    [[nodiscard]] static std::pair<std::size_t, bool> computeMinTpGpuBudget(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::size_t selectPleDeviceRank(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static std::pair<std::vector<std::size_t>, std::size_t> computeTpRankHeadrooms(const Qwen4ExpModelRunner& runner, const TpShapes& sh);
    [[nodiscard]] static std::vector<std::size_t> computeTpVocabCounts(const Qwen4ExpModelRunner& runner, const TpShapes& sh);
    [[nodiscard]] static ApiVoid loadTpOutputShards(Qwen4ExpModelRunner& runner, const TpShapes& sh, bool hasOutputWeight);
    [[nodiscard]] static ApiVoid loadTpDeltaNetShard(Qwen4ExpModelRunner& runner, const TpShapes& sh, const std::string& pfx, std::size_t rank, LayerShard& target);
    [[nodiscard]] static ApiVoid loadTpFullAttnShard(Qwen4ExpModelRunner& runner, const TpShapes& sh, const std::string& pfx, std::size_t rank, LayerShard& target);

    /// @brief Bundled arguments for `loadTpMoeShard` (`REQ-008`, `REQ-019-01`, `CC-002`).
    struct TpMoeLoadArgs {
        const TpShapes& sh;
        const std::string& pfx;
        std::size_t rank { 0 };
        bool loadMoe { false };
    };
    [[nodiscard]] static ApiVoid loadTpRoutedMoeShard(Qwen4ExpModelRunner& runner, compute::Backend& devB, LayerWeights& layer, const TpMoeLoadArgs& args);
    [[nodiscard]] static ApiVoid loadTpMoeShard(Qwen4ExpModelRunner& runner, LayerWeights& layer, const TpMoeLoadArgs& args);
    [[nodiscard]] static ApiVoid loadTpRankSlice(Qwen4ExpModelRunner& runner, LayerWeights& layer, const TpMoeLoadArgs& args, std::uint32_t layerCr);

    static void releaseTpUploadedLayerPages(const gguf::ShardedModel& model, const std::string& pfx, bool isRecurrent, bool loadMoe) noexcept;
    [[nodiscard]] static ApiVoid loadTpLayer(Qwen4ExpModelRunner& runner, const TpShapes& sh, std::uint32_t i, bool loadMoe);
    [[nodiscard]] static bool allocHcOnlyScratch(compute::Backend& devB, const Qwen4ExpConfig& c, std::size_t hcDim, DeviceSlot& slot) noexcept;
    [[nodiscard]] static bool allocMoeOnlyScratch(compute::Backend& devB, const Qwen4ExpConfig& c, std::size_t localFf, DeviceSlot& slot) noexcept;

    /// @brief Allocates a descriptor table of F32 device buffers (`REQ-019-01`).
    template <std::size_t N>
    [[nodiscard]] static bool allocF32OnTable(compute::Backend& devB, const std::array<std::pair<std::size_t, BufId*>, N>& specs) noexcept
    {
        return std::all_of(specs.begin(), specs.end(), [&devB](const std::pair<std::size_t, BufId*>& s) noexcept {
            return allocF32On(devB, s.first, *s.second);
        });
    }
    [[nodiscard]] static bool allocLayerScratch(compute::Backend& devB, const TpShapes& sh, DeviceSlot& slot) noexcept;
    [[nodiscard]] static bool allocOutputScratch(compute::Backend& devB, std::size_t vocabRows, DeviceSlot& slot) noexcept;
    [[nodiscard]] static bool allocMtpScratch(compute::Backend& devB, const Qwen4ExpConfig& c, std::size_t hcDim, DeviceSlot& slot) noexcept;
    [[nodiscard]] static ApiVoid allocQsaScratchAll(Qwen4ExpModelRunner& runner) noexcept;

    static void resizeHostBuffers(Qwen4ExpModelRunner& runner, std::size_t hcDim, std::size_t pleTotalDim, bool hasAnyPle);
    [[nodiscard]] static bool hasMtpTensors(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const Qwen4ExpRunnerOptions& opts, const std::string& mtpPfx) noexcept;

    /// @brief Uploads host MTP norms and metadata arrays for TP setup (`REQ-008`, `REQ-019-01`).
    struct TpMtpNorms {
        std::vector<float> eNorm;
        std::vector<float> hNorm;
        std::vector<float> hcHeadNorm;
    };
    [[nodiscard]] static ApiVoid initTpMtpHostNorms(const gguf::ShardedModel& model, const std::string& mtpPfx, std::size_t tp, MtpBlock& mtp, TpMtpNorms& norms);
    [[nodiscard]] static ApiVoid loadTpMtpRank(Qwen4ExpModelRunner& runner, const TpMoeLoadArgs& args, const TpMtpNorms& norms, MtpBlock& mtp);
    [[nodiscard]] static ApiVoid loadTpMtp(Qwen4ExpModelRunner& runner, const TpShapes& sh, std::size_t perRankUsed, const std::pair<std::size_t, bool>& gpuBudget);

    static void spawnTpWorkers(Qwen4ExpModelRunner& runner, std::size_t tp);
    [[nodiscard]] static ApiVoid allocOneTpRankScratch(Qwen4ExpModelRunner& runner, const TpShapes& sh, std::size_t rank);
    [[nodiscard]] static ApiVoid allocAllTpScratch(Qwen4ExpModelRunner& runner, const TpShapes& sh);
    [[nodiscard]] static std::size_t measureTpPleBytes(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const TpShapes& sh, const std::string& pfx) noexcept;
    [[nodiscard]] static std::size_t measureTpDenseLayerBytes(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const TpShapes& sh, std::uint32_t i, std::size_t maxCtx) noexcept;
    [[nodiscard]] static std::size_t measureTpQsaBytes(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const Qwen4ExpRunnerOptions& opts, std::uint32_t i) noexcept;
    [[nodiscard]] static std::size_t measureTpRankBaseBytes(const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const TpShapes& sh, const Qwen4ExpRunnerOptions& opts, bool hasOutputWeight) noexcept;
    [[nodiscard]] static std::expected<std::size_t, herald::types::APIError> loadAllTpLayers(Qwen4ExpModelRunner& runner, const TpShapes& sh, const LayerFootprints& fp, const std::pair<std::size_t, bool>& gpuBudget, bool hasOutputWeight);

    static void applyTpShapes(Qwen4ExpModelRunner& runner, const TpShapes& sh) noexcept;

    static void clampTpPrefillBatchAfterLoad(Qwen4ExpModelRunner& runner, std::size_t usedPerRank, std::pair<std::size_t, bool> gpuBudget) noexcept;
    [[nodiscard]] static ApiVoid loadTpSpecHead(Qwen4ExpModelRunner& runner, const TpShapes& sh, std::size_t used, std::pair<std::size_t, bool> gpuBudget, bool hasOutputWeight);

    static void clampTpPrefillBatchForFreeVram(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static ApiVoid initializeTensorParallel(Qwen4ExpModelRunner& runner, const LayerFootprints& fp, bool hasOutputWeight);
    [[nodiscard]] static std::size_t computeSinglePpDeviceBudget(const compute::Backend& b, std::size_t devIdx, std::size_t numDevices, std::size_t baseReserve) noexcept;
    [[nodiscard]] static std::vector<std::size_t> computePpDeviceBudgets(const Qwen4ExpModelRunner& runner, std::size_t& totalBudget);

    [[nodiscard]] static std::optional<gguf::TensorType> partitionWeightType(const Qwen4ExpModelRunner& runner, const PipelineLayerPlan& plan);
    /// @brief Choose a peer partition within the remaining device budget.
    /// @details REQ-019-23. Balance the profiled GGUF v3 Q8_0 head when the reserved space permits.
    /// @param[in] config Model dimensions.
    /// @param[in] type Output matrix encoding.
    /// @param[in] outputBytes Full output footprint in bytes.
    /// @param[in] budget Available bytes after reserves and assigned layers.
    /// @return Peer rows or zero for a single projection.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-23
    [[nodiscard]] static std::size_t planPeerRows(const Qwen4ExpConfig& config, gguf::TensorType type, std::size_t outputBytes, std::size_t budget) noexcept;
    [[nodiscard]] static std::size_t peerVocabularyRows(const Qwen4ExpModelRunner& runner, const PipelineLayerPlan& plan, const LayerFootprints& fp, std::size_t budget);
    [[nodiscard]] static ApiVoid loadPpVocabulary(Qwen4ExpModelRunner& runner, std::string_view name);
    static void releasePpOutputPages(const gguf::ShardedModel& model, const compute::Backend& outB, const ModelDims& dims) noexcept;
    [[nodiscard]] static ApiVoid loadPpOutputWeights(Qwen4ExpModelRunner& runner, const ModelDims& dims);
    [[nodiscard]] static ApiVoid loadPpRecurrentWeights(compute::Backend& devB, const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const std::pair<const ModelDims*, const std::string*>& ctx, LayerWeights& layer);
    [[nodiscard]] static ApiVoid loadPpLayerAttn(Qwen4ExpModelRunner& runner, compute::Backend& devB, const ModelDims& dims, const std::string& pfx, LayerWeights& layer);

    static void releaseOptBuf(compute::Backend& devB, const std::expected<BufId, compute::ErrorCode>& buf) noexcept;

    /// @brief Read a complete expert weight into bounded temporary storage.
    /// @details `REQ-019-27` discards partial POSIX.1-2024 pread results and preserves the mapped fallback.
    /// @tparam Reader Non-throwing callable that fills the entire destination on success.
    /// @param[in] bytes Validated GGUF v3 tensor length in bytes.
    /// @param[in] available Available host bytes excluding reclaimable ZFS cache.
    /// @param[in] read Read the original encoded range without conversion.
    /// @return Owned bytes or a null pointer to use the original mapping.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-27
    template <typename Reader>
    [[nodiscard]] static std::unique_ptr<const std::byte[]> stageExpertWeight(std::size_t bytes, std::size_t available, Reader read) noexcept
    {
        constexpr std::size_t reserve = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        constexpr std::size_t limit   = 256ULL * 1024ULL * 1024ULL;
        if ((bytes == 0U) || (bytes > limit) || (available < reserve + bytes)) {
            return nullptr;
        }
        try {
            std::unique_ptr<std::byte[]> data = std::make_unique_for_overwrite<std::byte[]>(bytes);
            if (read(std::span<std::byte>(data.get(), bytes))) {
                return data;
            }
        } catch (const std::bad_alloc&) {
            // REQ-019-27. Optional storage cannot invalidate the original mapping.
            return nullptr;
        }
        return nullptr;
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
    [[nodiscard]] static bool uploadMoeTriplet(compute::Backend& devB, const std::array<BufId, 3>& ids, const std::array<gguf::TensorRef, 3>& refs, LayerWeights& layer, const gguf::ShardedModel& model) noexcept;

    static void commitMoeDescriptors(LayerWeights& layer, const Qwen4ExpConfig& c, const std::array<BufId, 3>& ids, bool pinned) noexcept;

    static void tryLoadPinnedMoe(compute::Backend& devB, const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const std::string& pfx, LayerWeights& layer);

    static void releaseMoePages(const gguf::ShardedModel& model, const gguf::TensorRef& g, const gguf::TensorRef& u, const gguf::TensorRef& d) noexcept;

    /// @brief Bundled arguments for `tryLoadDeviceMoe` (`REQ-008`, `REQ-019-01`, `CC-002`).
    struct DeviceMoeLoadArgs {
        const gguf::ShardedModel& model;
        const Qwen4ExpConfig& cfg;
        const std::string& pfx;
        bool explicitMoeCount { false };
    };
    [[nodiscard]] static ApiVoid tryLoadDeviceMoe(compute::Backend& devB, LayerWeights& layer, const DeviceMoeLoadArgs& args);
    [[nodiscard]] static ApiVoid loadSharedExpertWeights(compute::Backend& devB, const gguf::ShardedModel& model, const std::string& pfx, LayerWeights& layer);
    [[nodiscard]] static ApiVoid loadPpLayerPle(compute::Backend& devB, const gguf::ShardedModel& model, const Qwen4ExpConfig& c, const std::string& pfx, LayerWeights& layer);
    [[nodiscard]] static ApiVoid loadPpLayerMoe(Qwen4ExpModelRunner& runner, compute::Backend& devB, const std::string& pfx, LayerWeights& layer, bool wantDevice);
    [[nodiscard]] static ApiVoid loadPpLayerBody(Qwen4ExpModelRunner& runner, compute::Backend& devB, const ModelDims& dims, std::uint32_t i, bool wantMoe);
    [[nodiscard]] static ApiVoid loadPpLayer(Qwen4ExpModelRunner& runner, const ModelDims& dims, std::uint32_t i, const PipelineLayerPlan& plan, std::vector<bool>& deviceHasPle);
    [[nodiscard]] static ApiVoid allocOnePpDeviceScratch(Qwen4ExpModelRunner& runner, const ModelDims& dims, const TpShapes& ppSh, std::size_t d, bool hasPle) noexcept;
    [[nodiscard]] static ApiVoid allocPpDeviceScratch(Qwen4ExpModelRunner& runner, const ModelDims& dims, const std::vector<bool>& deviceHasPle) noexcept;
    [[nodiscard]] static ApiVoid loadPpMtpHead(compute::Backend& outB, const gguf::ShardedModel& model, const std::string& mtpPfx, MtpBlock& mtp);
    [[nodiscard]] static ApiVoid loadPpMtp(Qwen4ExpModelRunner& runner, const ModelDims& dims);

    static void releaseTpOutputShards(Qwen4ExpModelRunner& runner) noexcept;

    static void releaseTpResources(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static ApiVoid loadDflashDrafter(Qwen4ExpModelRunner& runner);

    static void releaseDflashResources(Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static ApiConfig validateAndParseInputs(const gguf::ShardedModel& model, const std::vector<std::shared_ptr<compute::Backend>>& backends, const Qwen4ExpRunnerOptions& options, std::optional<tokenizer::BpeTokenizer>& outTok);
    [[nodiscard]] static ModelDims computeModelDims(const Qwen4ExpConfig& c, const gguf::ShardedModel& model, compute::KvCacheType kvType) noexcept;

    static void logLayerLoadProgress(std::uint32_t loaded, std::uint32_t numLayers, std::size_t deviceIdx) noexcept;
    [[nodiscard]] static std::size_t computePpAuxOutputReserve(const Qwen4ExpModelRunner& runner) noexcept;
    [[nodiscard]] static ApiVoid finalizePpTail(Qwen4ExpModelRunner& runner, const ModelDims& dims, const std::vector<bool>& deviceHasPle);
    [[nodiscard]] static ApiVoid initializePipelineParallel(Qwen4ExpModelRunner& runner, const ModelDims& dims, const LayerFootprints& fp);
};
/// @endcond

} // namespace herald::runner
