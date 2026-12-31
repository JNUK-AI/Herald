// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "RunnerInitOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Copy eligible token rows into host memory after loading the PLE table.
/// @details `REQ-019-25` preserves GGUF v3 tensor bytes and reserves space for both mappings.
/// @param[in] rows Complete encoded token table from the validated tensor.
/// @param[in] available Available host bytes excluding reclaimable ZFS cache.
/// @param[in] isZfs Whether the token shard uses ZFS.
/// @return Owned bytes on success or a null pointer to retain the original mapping.
/// @throws None (noexcept).
/// @satisfies REQ-019-25
std::unique_ptr<const std::byte[]> RunnerInitOps::copyTokenEmbeddings(std::span<const std::byte> rows, std::size_t available, bool isZfs) noexcept
{
    constexpr std::size_t maxTableBytes = 640ULL * 1024ULL * 1024ULL;
    constexpr std::size_t reserveBytes  = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    // REQ-019-25. A cold source can consume file cache while the destination becomes resident.
    if (!isZfs || rows.empty() || (rows.size() > maxTableBytes) || (available < reserveBytes) || (rows.size() > (available - reserveBytes) / 2U)) {
        return nullptr;
    }
    try {
        auto copy = std::make_unique_for_overwrite<std::byte[]>(rows.size());
        std::memcpy(copy.get(), rows.data(), rows.size());
        return copy;
    } catch (const std::bad_alloc&) {
        // The shard still owns the original rows. Failure only removes the latency optimisation.
        return nullptr;
    }
}

/// @brief Retain a private token table after the PLE allocation succeeds.
/// @details `REQ-019-25` keeps the original GGUF v3 mapping until every encoded row has an owner.
/// @param[in,out] runner Owner of the mapping and optional private table.
/// @throws None (noexcept).
/// @satisfies REQ-019-25
void RunnerInitOps::cacheTokenEmbeddings(Qwen4ExpModelRunner& runner) noexcept
{
    const std::optional<gguf::TensorRef> tokens = runner.m_model->findTensor("token_embd.weight");
    if (!tokens || (tokens->data.data() != runner.m_tokEmbd.data)) {
        return;
    }
    // REQ-019-25. Charge the PLE table first. Publish the replacement only after the complete GGUF v3 copy.
    runner.m_tokenStorage = copyTokenEmbeddings(tokens->data, queryHostAvailableBytes(), runner.m_model->isShardZfs(tokens->shardIndex));
    if (runner.m_tokenStorage) {
        runner.m_tokEmbd.data = runner.m_tokenStorage.get();
        runner.m_model->releaseTensorPages(*tokens);
    }
}

/// @brief Returns `true` when `t` can stay natively quantized on device (`REQ-019-01`).
auto RunnerInitOps::isNativeQuant(gguf::TensorType t) noexcept -> bool
{
    return (t == gguf::TensorType::F32) || (t == gguf::TensorType::Q8_0) || (t == gguf::TensorType::Q4_K)
        || (t == gguf::TensorType::Q5_K) || (t == gguf::TensorType::Q6_K) || (t == gguf::TensorType::IQ4_XS);
}

/// @brief Returns `true` when `t` is supported by GPU MoE kernels (`REQ-019-35`).
/// @satisfies REQ-019-35
auto RunnerInitOps::isGpuMoeSupportedType(gguf::TensorType t) noexcept -> bool
{
    static constexpr std::array<gguf::TensorType, 14> supported {
        gguf::TensorType::F32,
        gguf::TensorType::Q4_K,
        gguf::TensorType::Q5_K,
        gguf::TensorType::Q6_K,
        gguf::TensorType::Q8_0,
        gguf::TensorType::IQ4_XS,
        gguf::TensorType::IQ4_NL,
        gguf::TensorType::Q2_0,
        gguf::TensorType::IQ2_XXS,
        gguf::TensorType::IQ2_XS,
        gguf::TensorType::IQ2_S,
        gguf::TensorType::IQ3_XXS,
        gguf::TensorType::IQ3_S,
        gguf::TensorType::IQ1_M,
    };
    return std::find(supported.begin(), supported.end(), t) != supported.end();
}

/// @brief Returns the element block size of `t` for TP column alignment checks (`REQ-008`, `REQ-019-35`).
auto RunnerInitOps::quantBlockSize(gguf::TensorType t) noexcept -> std::size_t
{
    static constexpr std::array<std::pair<gguf::TensorType, std::size_t>, 24> table { {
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
        { gguf::TensorType::Q2_0, 64 },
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
auto RunnerInitOps::bindHost(const gguf::ShardedModel& model, std::string_view name, HostTensor& out) -> ApiVoid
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

/// @brief Fill disjoint stripes from a validated tensor on the owning shard.
/// @details `REQ-019-28` joins all readers before publication and restores failed POSIX.1-2024 pread ranges from the mapping.
/// @param[in] model Owner of the GGUF v3 shard descriptors.
/// @param[in] ref Original tensor bytes and shard index.
/// @param[out] dst Separate storage covering the exact tensor extent.
/// @return False for mismatched extents, otherwise true after all copies finish.
/// @throws None (noexcept).
/// @satisfies REQ-019-28
bool RunnerInitOps::readWeightStripes(const gguf::ShardedModel& model, const gguf::TensorRef& ref, std::span<std::byte> dst) noexcept
{
    if (dst.size() != ref.data.size()) {
        return false;
    }
    constexpr std::size_t stripeBytes = 4ULL * 1024ULL * 1024ULL;
    const std::size_t count           = dst.size() / stripeBytes + static_cast<std::size_t>((dst.size() % stripeBytes) != 0U);
    std::atomic<std::size_t> next { 0U };
    const auto copy = [&]() noexcept {
        for (std::size_t i = next.fetch_add(1U, std::memory_order_relaxed); i < count; i = next.fetch_add(1U, std::memory_order_relaxed)) {
            const std::size_t offset             = i * stripeBytes;
            const std::size_t length             = std::min(stripeBytes, dst.size() - offset);
            const std::span<const std::byte> src = ref.data.subspan(offset, length);
            if (!model.readTensorBytes(ref.shardIndex, src, dst.subspan(offset, length))) {
                // REQ-019-28. Replace the entire stripe even after a partial read.
                std::memcpy(dst.data() + offset, src.data(), length);
            }
        }
    };
    // REQ-019-28. The caller drains unclaimed stripes if a worker cannot start.
    // Destroy the joining threads before the shared cursor and captured spans.
    std::array<std::jthread, 7> readers;
    try {
        for (std::size_t i = 0; (i < readers.size()) && (i + 1U < count); ++i) {
            readers[i] = std::jthread(copy);
        }
    } catch (const std::system_error&) {
        // The remaining readers share the same cursor.
    } catch (const std::bad_alloc&) {
        // No extra work queue is required for the caller.
    }
    copy();
    return true;
}

/// @brief Select ordinary pages for the resident dual-device embedding table.
/// @details `REQ-019-26` avoids requesting Linux huge pages during pipelined gfx1200 startup.
/// @param[in] count Number of devices.
/// @param[in] tensorParallel Whether the runner shards layers across devices.
/// @param[in] first First kernel profile.
/// @param[in] last Last kernel profile.
/// @return True for a pair of pipelined gfx1200 devices.
/// @throws None (noexcept).
/// @satisfies REQ-019-26
bool RunnerInitOps::ordinaryPlePages(std::size_t count, bool tensorParallel, std::string_view first, std::string_view last) noexcept
{
    return (count == 2U) && !tensorParallel && (first == "amd/gfx1200") && (last == "amd/gfx1200");
}

/// @brief Copy per-layer embeddings into a private read-only mapping.
/// @details `REQ-019-02` and `REQ-019-26` preserve GGUF v3 rows independently of Linux page advice.
/// @param[in,out] runner Owner of the mapping and initialised devices.
/// @param[in] ref Validated per-layer tensor.
/// @return False when the caller must retain file-backed access.
/// @throws None (noexcept).
/// @satisfies REQ-019-26
auto RunnerInitOps::materializePleToAnonRam(
    Qwen4ExpModelRunner& runner,
    const gguf::TensorRef& ref) noexcept -> bool
{
    const std::size_t pleBytes = ref.data.size();
    if (pleBytes == 0U) {
        return false;
    }
    void* const ptr = ::mmap(nullptr, pleBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return false;
    }
#if defined(MADV_NOHUGEPAGE) && defined(MADV_HUGEPAGE)
    // REQ-019-26. Advise before first touch. Compaction can interrupt both queues.
    // Linux madvise(2) hints may fail. The original mapping still holds every row.
    const std::vector<DeviceSlot>& devices = runner.m_devices;
    const bool ordinary                    = !devices.empty() && ordinaryPlePages(devices.size(), runner.m_tensorParallel, devices.front().backend->info().kernelProfile, devices.back().backend->info().kernelProfile);
    (void)::madvise(ptr, pleBytes, ordinary ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
#elif defined(MADV_HUGEPAGE)
    (void)::madvise(ptr, pleBytes, MADV_HUGEPAGE);
#endif
#ifdef MADV_DONTDUMP
    (void)::madvise(ptr, pleBytes, MADV_DONTDUMP);
#endif
    if (!readWeightStripes(*runner.m_model, ref, std::span<std::byte>(static_cast<std::byte*>(ptr), pleBytes))) {
        (void)::munmap(ptr, pleBytes);
        return false;
    }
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
auto RunnerInitOps::bindPleTable(Qwen4ExpModelRunner& runner) -> ApiVoid
{
    const ApiVoid ok = bindHost(*runner.m_model, "per_layer_token_embd.weight", runner.m_pleTable);
    if (!ok) {
        return ok;
    }
    const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor("per_layer_token_embd.weight");
    if (!ref) {
        return { };
    }
    runner.m_pleShardIndex = ref->shardIndex;
    return { };
}

namespace {

    /// @brief Warms the file cache backing a PLE embedding tensor using bounded striped reads (`REQ-019-30`).
    /// @param[in] model Loaded sharded GGUF v3 model.
    /// @param[in] ref Validated PLE embedding tensor reference.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-30
    void warmPleShardCache(const gguf::ShardedModel& model, const gguf::TensorRef& ref) noexcept
    {
        RunnerInitOps::warmEmbeddingCache(ref.data.size(), queryHostAvailableBytes, [&](std::size_t offset, std::span<std::byte> dst) noexcept {
            const gguf::TensorRef slice { ref.info, ref.data.subspan(offset, dst.size()), ref.shardIndex };
            return RunnerInitOps::readWeightStripes(model, slice, dst);
        });
    }

    /// @brief Warms a large non-ZFS mapped PLE shard before applying random-access advice (`REQ-019-39`).
    /// @param[in,out] model Loaded sharded GGUF v3 model.
    /// @param[in] ref Validated PLE embedding tensor reference.
    /// @param[in] isAuto True when `pleIoMode` is `Auto`.
    /// @param[in] isZfs True when `ref` resides on OpenZFS.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-39
    void adviseAndWarmMappedPle(gguf::ShardedModel& model, const gguf::TensorRef& ref, bool isAuto, bool isZfs) noexcept
    {
        constexpr std::size_t kMinWarmMmapBytes = 64ULL * 1024ULL * 1024ULL;
        if (isAuto && (!isZfs) && (ref.data.size() >= kMinWarmMmapBytes)) {
            warmPleShardCache(model, ref);
        }
        model.adviseShardRandom(ref.shardIndex);
    }

    /// @brief Releases file pages and optionally warms ZFS read-ahead for a `pread()` PLE table (`REQ-019-30`).
    /// @param[in] model Loaded sharded GGUF v3 model.
    /// @param[in] ref Validated PLE embedding tensor reference.
    /// @param[in] isAuto True when `pleIoMode` is `Auto`.
    /// @param[in] isZfs True when `ref` resides on OpenZFS.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-30
    void releaseAndWarmPreadPle(const gguf::ShardedModel& model, const gguf::TensorRef& ref, bool isAuto, bool isZfs) noexcept
    {
        model.releaseTensorPages(ref);
        if (isAuto && isZfs) {
            warmPleShardCache(model, ref);
        }
    }

} // namespace

/// @brief Select the embedding backing after device uploads finish.
/// @details `REQ-019-29` uses a fresh memory sample before allocating the GGUF v3 table.
/// @param[in,out] runner Owner of the table and optional token copy.
/// @throws None (noexcept).
/// @satisfies REQ-019-29
auto RunnerInitOps::finalizePleTable(Qwen4ExpModelRunner& runner) noexcept -> void
{
    if (runner.m_pleTable.data == nullptr) {
        return;
    }
    const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor("per_layer_token_embd.weight");
    if (!ref) {
        return;
    }
    const bool isZfs            = runner.m_model->isShardZfs(ref->shardIndex);
    const PleIoMode requested   = runner.m_options.pleIoMode;
    const bool isAuto           = (requested == PleIoMode::Auto);
    const std::size_t available = (isZfs && isAuto) ? queryHostAvailableBytes() : 0U;
    runner.m_activePleIoMode    = resolvePleIoMode(requested, isZfs, ref->data.size(), available);
    if (runner.m_activePleIoMode == PleIoMode::Ram) {
        if (materializePleToAnonRam(runner, *ref)) {
            cacheTokenEmbeddings(runner);
            return;
        }
        runner.m_activePleIoMode = isZfs ? PleIoMode::Pread : PleIoMode::Mmap;
    }
    runner.m_pleUsePread = (runner.m_activePleIoMode == PleIoMode::Pread);
    if (runner.m_pleUsePread) {
        if (isAuto) {
            // REQ-019-25. The smaller token table has its own independent reserve check.
            cacheTokenEmbeddings(runner);
        }
        releaseAndWarmPreadPle(*runner.m_model, *ref, isAuto, isZfs);
    } else if (ref->shardIndex > 0U) {
        // REQ-019-30, REQ-019-39: warm large non-ZFS mmap PLE shards before MADV_RANDOM suppresses read-ahead.
        adviseAndWarmMappedPle(*runner.m_model, *ref, isAuto, isZfs);
    } else {
        // Shard 0 stays mapped sequentially for resident metadata and embeddings.
    }
}

/// @brief Loads and dequantizes a host `F32` vector tensor (`REQ-019-01`).
auto RunnerInitOps::loadHostF32(const gguf::ShardedModel& model, std::string_view name, std::vector<float>& out) -> ApiVoid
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
auto RunnerInitOps::tensorDeviceBytes(const gguf::ShardedModel& model, std::string_view name, bool forceF32) noexcept -> std::size_t
{
    const std::optional<gguf::TensorRef> ref = model.findTensor(name);
    if (!ref) {
        return 0;
    }
    const gguf::TensorType t = ref->info->type;
    if (!forceF32 && (isNativeQuant(t) || (t == gguf::TensorType::F16) || (t == gguf::TensorType::BF16))) {
        return ref->data.size();
    }
    // REQ-019-39: budget non-native 2D dense matrices as FP16 on device backends.
    const std::size_t elemBytes = (!forceF32 && (ref->info->dimensionCount >= 2U)) ? sizeof(std::uint16_t) : sizeof(float);
    return static_cast<std::size_t>(ref->info->elementCount()) * elemBytes;
}

/// @brief Allocates a float32 device buffer (`REQ-019-01`).
auto RunnerInitOps::allocF32On(compute::Backend& backend, std::size_t elems, BufId& out) noexcept -> bool
{
    const std::expected<BufId, compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
    if (!id) {
        return false;
    }
    out.value = id->value;
    return true;
}

/// @brief Allocates and uploads raw bytes onto `backend` (`REQ-019-01`).
auto RunnerInitOps::uploadBytesOn(compute::Backend& backend, std::span<const std::byte> bytes) noexcept -> ApiBuf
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
auto RunnerInitOps::uploadF32VecOn(compute::Backend& backend, const std::vector<float>& src, BufId& out) noexcept -> bool
{
    const ApiBuf id = uploadBytesOn(backend, std::as_bytes(std::span(src)));
    if (!id) {
        return false;
    }
    out.value = id->value;
    return true;
}

/// @brief Uploads a 2D `F16`/`BF16` matrix natively as device `F16` (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::uploadDeviceF16(
    compute::Backend& backend,
    const gguf::TensorRef& ref,
    std::string_view name,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadDeviceDequantF32(
    compute::Backend& backend,
    const gguf::TensorRef& ref,
    std::string_view name,
    DeviceWeight& out) -> ApiVoid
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

/// @brief Returns `true` when `ref` can be uploaded directly as 2D F16 (`REQ-008`, `REQ-019-01`, `REQ-019-39`).
/// @satisfies REQ-019-39
auto RunnerInitOps::canUploadAsF16(const compute::Backend& backend, const gguf::TensorRef& ref, bool forceF32) noexcept -> bool
{
    return (!forceF32) && (backend.info().kind != compute::BackendKind::CpuReference)
        && (ref.info->dimensionCount >= 2U);
}

/// @brief Uploads tensor `name` onto `backend`, keeping native quants and 2D F16 (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::uploadDeviceOn(
    compute::Backend& backend,
    const gguf::ShardedModel& model,
    std::string_view name,
    DeviceWeight& out,
    bool forceF32) -> ApiVoid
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

/// @brief Returns device byte footprint of `fusedName` or the sum of its split pair (`REQ-019-01`).
auto RunnerInitOps::fusedOrPairBytes(
    const gguf::ShardedModel& model,
    std::string_view fusedName,
    std::pair<std::string_view, std::string_view> splitNames) noexcept -> std::size_t
{
    const std::size_t fused = tensorDeviceBytes(model, fusedName);
    if (fused > 0U) {
        return fused;
    }
    return tensorDeviceBytes(model, splitNames.first) + tensorDeviceBytes(model, splitNames.second);
}

namespace {

    /// @brief Uploads a merged host float matrix as `F16` on GPU backends or `F32` on CPU (`REQ-019-01`, `REQ-019-33`).
    /// @param[in,out] backend Destination compute backend.
    /// @param[in] merged Concatenated float elements in row-major order.
    /// @param[in] isGpu True when uploading to a non-CPU backend.
    /// @return Device buffer handle on success or `APIError`.
    /// @throws std::bad_alloc if temporary FP16 conversion allocation fails.
    [[nodiscard]] ApiBuf uploadMergedFloatRowsOn(
        compute::Backend& backend,
        const std::vector<float>& merged,
        bool isGpu)
    {
        if (!isGpu) {
            return RunnerInitOps::uploadBytesOn(backend, std::as_bytes(std::span(merged)));
        }
        std::vector<std::uint16_t> f16(merged.size());
        for (std::size_t i = 0; i < merged.size(); ++i) {
            f16[i] = gguf::float32ToFp16(merged[i]);
        }
        return RunnerInitOps::uploadBytesOn(backend, std::as_bytes(std::span(f16)));
    }

    /// @brief Validates and dequantises a split tensor pair into one concatenated float buffer (`REQ-019-33`).
    /// @param[in] top Upper matrix tensor reference.
    /// @param[in] bot Lower matrix tensor reference.
    /// @param[in] fusedName Logical fused tensor name used in diagnostic messages.
    /// @return Concatenated float elements with `{ rows, cols }`, or `APIError`.
    /// @throws std::bad_alloc if temporary float storage allocation fails.
    [[nodiscard]] std::expected<std::pair<std::vector<float>, std::pair<std::size_t, std::size_t>>, herald::types::APIError> dequantSplitPair(
        const gguf::TensorRef& top,
        const gguf::TensorRef& bot,
        std::string_view fusedName)
    {
        const std::size_t cols = static_cast<std::size_t>(top.info->dimensions[0]);
        if ((cols == 0U) || (bot.info->dimensions[0] != cols)) {
            return std::unexpected(detail::runnerError("Mismatched column count in split tensor pair: " + std::string(fusedName), "invalid_tensor"));
        }
        const std::size_t topRows  = (top.info->dimensionCount >= 2U) ? static_cast<std::size_t>(top.info->dimensions[1]) : 1U;
        const std::size_t botRows  = (bot.info->dimensionCount >= 2U) ? static_cast<std::size_t>(bot.info->dimensions[1]) : 1U;
        const std::size_t topElems = topRows * cols;
        const std::size_t botElems = botRows * cols;
        std::vector<float> merged(topElems + botElems);
        if ((!detail::dequantizeRow(top.data.data(), top.info->type, topElems, merged.data()))
            || (!detail::dequantizeRow(bot.data.data(), bot.info->type, botElems, merged.data() + topElems))) {
            return std::unexpected(detail::runnerError("Unsupported split tensor type: " + std::string(fusedName), "unsupported_type"));
        }
        return std::pair { std::move(merged), std::pair { topRows + botRows, cols } };
    }

} // namespace

/// @brief Uploads a fused tensor when present, or row-concatenates a split pair as `F16`/`F32` (`REQ-019-01`).
auto RunnerInitOps::uploadFusedOrRowPairOn(
    compute::Backend& backend,
    const gguf::ShardedModel& model,
    std::string_view fusedName,
    std::pair<std::string_view, std::string_view> splitNames,
    DeviceWeight& out) -> ApiVoid
{
    if (model.findTensor(fusedName).has_value()) {
        return uploadDeviceOn(backend, model, fusedName, out);
    }
    const std::optional<gguf::TensorRef> top = model.findTensor(splitNames.first);
    const std::optional<gguf::TensorRef> bot = model.findTensor(splitNames.second);
    if ((!top.has_value()) || (!bot.has_value())) {
        return std::unexpected(detail::runnerError("Missing fused tensor and split fallback: " + std::string(fusedName), "missing_tensor"));
    }
    const std::expected<std::pair<std::vector<float>, std::pair<std::size_t, std::size_t>>, herald::types::APIError> merged = dequantSplitPair(*top, *bot, fusedName);
    if (!merged.has_value()) {
        return std::unexpected(merged.error());
    }
    const bool isGpu = (backend.info().kind != compute::BackendKind::CpuReference);
    const ApiBuf id  = uploadMergedFloatRowsOn(backend, merged->first, isGpu);
    if (!id.has_value()) {
        return std::unexpected(id.error());
    }
    out = DeviceWeight { .id = *id, .type = isGpu ? gguf::TensorType::F16 : gguf::TensorType::F32, .rows = merged->second.first, .cols = merged->second.second };
    if (isGpu) {
        model.releaseTensorPages(*top);
        model.releaseTensorPages(*bot);
    }
    return { };
}

/// @brief Checks whether tensor triplet supports GPU MoE offload (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::hasSupportedMoeRefs(const gguf::ShardedModel& model, const std::string& pfx) noexcept -> bool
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
auto RunnerInitOps::measureDenseLayerBytes(
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const ModelDims& dims,
    const Qwen4ExpRunnerOptions& opts,
    std::uint32_t i) noexcept -> std::size_t
{
    const std::string pfx = "blk." + std::to_string(i) + ".";
    std::size_t d         = tensorDeviceBytes(model, pfx + "hc_attn_norm.weight", true)
        + fusedOrPairBytes(model, pfx + "hc_attn_down_inject.weight", { pfx + "hc_attn_down.weight", pfx + "hc_attn_inject.weight" })
        + tensorDeviceBytes(model, pfx + "hc_attn_up.weight")
        + tensorDeviceBytes(model, pfx + "hc_ffn_norm.weight", true)
        + fusedOrPairBytes(model, pfx + "hc_ffn_down_inject.weight", { pfx + "hc_ffn_down.weight", pfx + "hc_ffn_inject.weight" })
        + tensorDeviceBytes(model, pfx + "hc_ffn_up.weight")
        + tensorDeviceBytes(model, pfx + "ffn_gate_shexp.weight")
        + tensorDeviceBytes(model, pfx + "ffn_up_shexp.weight")
        + tensorDeviceBytes(model, pfx + "ffn_down_shexp.weight");
    if (c.pleLayers[i]) {
        d += tensorDeviceBytes(model, pfx + "ple_key.weight") + tensorDeviceBytes(model, pfx + "ple_value.weight");
    }
    if (c.recurrentLayers[i]) {
        return d + fusedOrPairBytes(model, pfx + "attn_qkv_gate.weight", { pfx + "attn_qkv.weight", pfx + "attn_gate.weight" })
            + fusedOrPairBytes(model, pfx + "ssm_beta_alpha.weight", { pfx + "ssm_beta.weight", pfx + "ssm_alpha.weight" })
            + tensorDeviceBytes(model, pfx + "ssm_conv1d.weight", true)
            + tensorDeviceBytes(model, pfx + "ssm_dt.bias", true)
            + tensorDeviceBytes(model, pfx + "ssm_a", true)
            + tensorDeviceBytes(model, pfx + "ssm_norm.weight", true)
            + tensorDeviceBytes(model, pfx + "ssm_out.weight")
            + dims.convDim * (c.ssmConvKernel - 1) * sizeof(float)
            + static_cast<std::size_t>(c.ssmTimeStepRank) * c.ssmStateSize * c.ssmStateSize * sizeof(float);
    }
    // REQ-019-36: With dynamic KV growth active, reserve 16K tokens upfront rather than maxContextTokens.
    const std::size_t kvBudgetTokens = opts.kvGrow
        ? std::min<std::size_t>(opts.maxContextTokens, std::max<std::size_t>(opts.kvGrowStep, 16384U))
        : opts.maxContextTokens;
    return d + tensorDeviceBytes(model, pfx + "attn_q.weight")
        + tensorDeviceBytes(model, pfx + "attn_k.weight")
        + tensorDeviceBytes(model, pfx + "attn_v.weight")
        + tensorDeviceBytes(model, pfx + "attn_output.weight")
        + tensorDeviceBytes(model, pfx + "attn_q_norm.weight", true)
        + tensorDeviceBytes(model, pfx + "attn_k_norm.weight", true)
        + 2ULL * kvBudgetTokens * dims.kvRowBytes
        + measureTpQsaBytes(model, c, opts, i);
}

/// @brief Measures exact per-layer dense and MoE footprints (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::measureLayerFootprints(
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const ModelDims& dims,
    const Qwen4ExpRunnerOptions& opts) -> LayerFootprints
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
auto RunnerInitOps::hasQsaTensors(
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const Qwen4ExpRunnerOptions& opts,
    const std::string& pfx,
    std::uint32_t layerCr) noexcept -> bool
{
    return opts.enableQsa && (c.indexerHeadCount > 0) && (c.indexerKeyLength > 0) && (c.indexerTopK > 0) && (layerCr > 0)
        && model.findTensor(pfx + "indexer.k_proj.weight").has_value()
        && model.findTensor(pfx + "indexer.q_proj.weight").has_value()
        && model.findTensor(pfx + "indexer.k_norm.weight").has_value()
        && model.findTensor(pfx + "indexer.q_norm.weight").has_value();
}

/// @brief Checks whether tensor dimensions divide evenly across `tp` ranks (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::isTpDivisible(const Qwen4ExpConfig& c, std::size_t tp) noexcept -> bool
{
    const std::array<std::size_t, 6> dims { c.numQHeads, c.numKVHeads, c.ssmGroupCount, c.ssmTimeStepRank, c.expertFfnDim, c.sharedExpertFfnDim };
    const bool allDiv = std::all_of(dims.begin(), dims.end(), [tp](std::size_t v) noexcept {
        return (v != 0) && ((v % tp) == 0);
    });
    return allDiv && ((c.ssmTimeStepRank % c.ssmGroupCount) == 0);
}
/// @endcond

} // namespace herald::runner
