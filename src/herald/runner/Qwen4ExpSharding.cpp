// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "RunnerInitOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Validates TP divisibility and derives per-rank shapes (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::validateTpShapes(
    const Qwen4ExpConfig& c,
    const Qwen4ExpRunnerOptions& opts,
    std::size_t tp) noexcept -> std::expected<TpShapes, herald::types::APIError>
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
auto RunnerInitOps::uploadPackedShardF16(
    compute::Backend& backend,
    gguf::TensorType type,
    std::span<const std::byte> packed,
    std::pair<std::size_t, std::size_t> rowsCols,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadPackedShardMatrix(
    compute::Backend& backend,
    gguf::TensorType type,
    std::span<const std::byte> packed,
    std::pair<std::size_t, std::size_t> rowsCols,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadRowSliceOn(
    compute::Backend& backend,
    const gguf::ShardedModel& model,
    std::string_view name,
    const SliceRange& range,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadColSliceOn(
    compute::Backend& backend,
    const gguf::ShardedModel& model,
    std::string_view name,
    const SliceRange& range,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadDeltaNetQkvGateShardOn(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::string_view name,
    std::size_t rank,
    DeviceWeight& out) -> ApiVoid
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

/// @brief Uploads a cyclically sharded DeltaNet `attn_qkv` tensor (`REQ-008`, `REQ-019-33`).
/// @satisfies REQ-019-33
auto RunnerInitOps::uploadDeltaNetQkvShardOn(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::string_view name,
    std::size_t rank,
    DeviceWeight& out) -> ApiVoid
{
    const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor(name);
    if (!ref) {
        return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
    }
    const Qwen4ExpConfig& c                                    = runner.m_config;
    const std::size_t cols                                     = static_cast<std::size_t>(ref->info->dimensions[0]);
    const std::expected<std::uint64_t, gguf::ErrorCode> rowOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
    if (!rowOpt) {
        return std::unexpected(detail::runnerError("Unsupported DeltaNet attn_qkv type for TP", "unsupported_type"));
    }
    const std::size_t rowB       = static_cast<std::size_t>(*rowOpt);
    const std::size_t fullKeyDim = static_cast<std::size_t>(c.ssmGroupCount) * c.ssmStateSize;
    std::vector<std::byte> packed(sh.localConvDim * rowB);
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
    return uploadPackedShardMatrix(*runner.m_devices[rank].backend, ref->info->type, packed, { sh.localConvDim, cols }, out);
}

/// @brief Uploads a cyclically sharded DeltaNet `attn_gate` tensor (`REQ-008`, `REQ-019-33`).
/// @satisfies REQ-019-33
auto RunnerInitOps::uploadDeltaNetGateShardOn(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::string_view name,
    std::size_t rank,
    DeviceWeight& out) -> ApiVoid
{
    const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor(name);
    if (!ref) {
        return std::unexpected(detail::runnerError("Missing tensor: " + std::string(name), "missing_tensor"));
    }
    const Qwen4ExpConfig& c                                    = runner.m_config;
    const std::size_t cols                                     = static_cast<std::size_t>(ref->info->dimensions[0]);
    const std::expected<std::uint64_t, gguf::ErrorCode> rowOpt = gguf::computeTensorByteSize(ref->info->type, std::array<std::uint64_t, 1> { cols });
    if (!rowOpt) {
        return std::unexpected(detail::runnerError("Unsupported DeltaNet attn_gate type for TP", "unsupported_type"));
    }
    const std::size_t rowB = static_cast<std::size_t>(*rowOpt);
    std::vector<std::byte> packed(sh.localValDim * rowB);
    std::size_t dstR = 0;
    for (std::size_t rep = 0; rep < sh.ssmRatio; ++rep) {
        const std::size_t src = (rep * c.ssmGroupCount + rank * sh.localSsmG) * c.ssmStateSize;
        std::memcpy(packed.data() + dstR * rowB, ref->data.data() + src * rowB, sh.localKeyDim * rowB);
        dstR += sh.localKeyDim;
    }
    return uploadPackedShardMatrix(*runner.m_devices[rank].backend, ref->info->type, packed, { sh.localValDim, cols }, out);
}

namespace {

    /// @brief Context bundle for `uploadSplitBetaAlphaShardOn` (`CC-002`).
    struct SplitBetaAlphaCtx {
        const gguf::ShardedModel& model; ///< Owning sharded GGUF model.
        compute::Backend& backend; ///< Target rank compute backend.
        const Qwen4ExpConfig& cfg; ///< Model configuration.
        const RunnerInitOps::TpShapes& sh; ///< Per-rank TP shapes.
    };

    /// @brief Uploads a cyclically sharded split `ssm_beta` + `ssm_alpha` pair (`REQ-008`, `REQ-019-33`).
    /// @param[in] ctx Model, backend, config, and TP shape bundle.
    /// @param[in] pfxAndRank Pair `{layerPrefix, rankIndex}`.
    /// @param[out] out Destination `DeviceWeight`.
    /// @return Success or pre-commit `APIError`.
    /// @throws std::bad_alloc if staging allocation fails.
    [[nodiscard]] ApiVoid uploadSplitBetaAlphaShardOn(
        const SplitBetaAlphaCtx& ctx,
        std::pair<std::string_view, std::size_t> pfxAndRank,
        RunnerInitOps::DeviceWeight& out)
    {
        const std::string pfx(pfxAndRank.first);
        const std::size_t rank                    = pfxAndRank.second;
        const std::optional<gguf::TensorRef> bRef = ctx.model.findTensor(pfx + "ssm_beta.weight");
        const std::optional<gguf::TensorRef> aRef = ctx.model.findTensor(pfx + "ssm_alpha.weight");
        if (!bRef || !aRef || (bRef->info->dimensions[0] != aRef->info->dimensions[0])) {
            return std::unexpected(detail::runnerError("Missing split ssm_beta/ssm_alpha tensors for " + pfx, "missing_tensor"));
        }
        const std::size_t cols = static_cast<std::size_t>(bRef->info->dimensions[0]);
        std::vector<float> bFull(static_cast<std::size_t>(ctx.cfg.ssmTimeStepRank) * cols);
        std::vector<float> aFull(static_cast<std::size_t>(ctx.cfg.ssmTimeStepRank) * cols);
        if (!detail::dequantizeRow(bRef->data.data(), bRef->info->type, bFull.size(), bFull.data())
            || !detail::dequantizeRow(aRef->data.data(), aRef->info->type, aFull.size(), aFull.data())) {
            return std::unexpected(detail::runnerError("Unsupported split ssm_beta/ssm_alpha type", "unsupported_type"));
        }
        std::vector<float> packed(ctx.sh.localSsmV * 2 * cols);
        std::size_t dstR = 0;
        for (std::size_t rep = 0; rep < ctx.sh.ssmRatio; ++rep) {
            const std::size_t src = (rep * ctx.cfg.ssmGroupCount + rank * ctx.sh.localSsmG) * cols;
            std::memcpy(packed.data() + dstR * cols, bFull.data() + src, ctx.sh.localSsmG * cols * sizeof(float));
            dstR += ctx.sh.localSsmG;
        }
        for (std::size_t rep = 0; rep < ctx.sh.ssmRatio; ++rep) {
            const std::size_t src = (rep * ctx.cfg.ssmGroupCount + rank * ctx.sh.localSsmG) * cols;
            std::memcpy(packed.data() + dstR * cols, aFull.data() + src, ctx.sh.localSsmG * cols * sizeof(float));
            dstR += ctx.sh.localSsmG;
        }
        if (ctx.backend.info().kind == compute::BackendKind::CpuReference) {
            return RunnerInitOps::uploadPackedShardMatrix(ctx.backend, gguf::TensorType::F32, std::as_bytes(std::span(packed)), { ctx.sh.localSsmV * 2, cols }, out);
        }
        std::vector<std::uint16_t> f16(packed.size());
        for (std::size_t i = 0; i < packed.size(); ++i) {
            f16[i] = gguf::float32ToFp16(packed[i]);
        }
        return RunnerInitOps::uploadPackedShardMatrix(ctx.backend, gguf::TensorType::F16, std::as_bytes(std::span(f16)), { ctx.sh.localSsmV * 2, cols }, out);
    }

} // namespace

/// @brief Uploads a cyclically sharded DeltaNet `ssm_beta_alpha` or split `ssm_beta`/`ssm_alpha` pair (`REQ-008`, `REQ-019-33`).
/// @satisfies REQ-019-33
auto RunnerInitOps::uploadDeltaNetBetaAlphaShardOn(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::string_view name,
    std::size_t rank,
    DeviceWeight& out) -> ApiVoid
{
    const std::optional<gguf::TensorRef> ref = runner.m_model->findTensor(name);
    const Qwen4ExpConfig& c                  = runner.m_config;
    if (!ref) {
        const std::size_t dotPos = name.rfind("ssm_beta_alpha.weight");
        const std::string pfx    = (dotPos != std::string_view::npos) ? std::string(name.substr(0, dotPos)) : std::string { };
        return uploadSplitBetaAlphaShardOn(SplitBetaAlphaCtx { *runner.m_model, *runner.m_devices[rank].backend, c, sh }, { pfx, rank }, out);
    }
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
auto RunnerInitOps::uploadDeltaNetConv1dShardOn(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::string_view name,
    std::size_t rank,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadDeltaNetVecShardOn(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::string_view name,
    std::size_t rank,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadDeltaNetSsmOutShardOn(
    const Qwen4ExpModelRunner& runner,
    const TpShapes& sh,
    std::string_view name,
    std::size_t rank,
    DeviceWeight& out) -> ApiVoid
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
auto RunnerInitOps::uploadMoe3DRowShardOn(
    compute::Backend& backend,
    const gguf::TensorRef& ref,
    const SliceRange& range,
    BufId& outId) -> ApiVoid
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
auto RunnerInitOps::uploadMoe3DColShardOn(
    compute::Backend& backend,
    const gguf::TensorRef& ref,
    const SliceRange& range,
    BufId& outId) -> ApiVoid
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
auto RunnerInitOps::loadHostLayerMeta(const gguf::ShardedModel& model, const std::string& pfx, LayerWeights& layer) -> ApiVoid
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

/// @brief Loads host/device PLE metadata weights for layer `pfx` (`REQ-019-01`).
auto RunnerInitOps::loadPleWeights(
    compute::Backend& devB,
    const gguf::ShardedModel& model,
    const Qwen4ExpConfig& c,
    const std::string& pfx,
    LayerWeights& layer) -> ApiVoid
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
/// @endcond

} // namespace herald::runner
