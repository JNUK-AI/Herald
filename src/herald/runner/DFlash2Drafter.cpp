// REQ-007-01, REQ-008, REQ-019-01, REQ-021-01.
#include "herald/runner/DFlash2Drafter.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace herald::runner {

namespace {

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `DFlash2Drafter` failures (`REQ-004-01`, `REQ-021-01`).
    /// @param[in] message Human-readable error message.
    /// @param[in] code Machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] herald::types::APIError dflashError(std::string message, std::string code = "dflash2_error")
    {
        return herald::types::makeApiError(Http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Converts a `Compute::ErrorCode` into a pre-commit `APIError` (`REQ-021-01`).
    /// @param[in] err Compute backend error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] herald::types::APIError computeErr(Compute::ErrorCode err)
    {
        return dflashError(std::string(Compute::describeError(err)));
    }

    /// @brief Dequantises one row of `F32`, `F16`, `BF16`, `Q8_0`, or K-quant bytes into `out` floats (`GGUF-003`).
    /// @param[in] src Raw encoded row bytes.
    /// @param[in] type GGUF tensor type.
    /// @param[in] count Number of logical elements in the row.
    /// @param[out] out Destination float array of length `count`.
    /// @return `true` if `type` is supported.
    /// @throws None (noexcept).
    [[nodiscard]] bool dequantizeRowDflash(const std::byte* src, Gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        switch (type) {
        case Gguf::TensorType::F32:
            std::memcpy(out, src, count * sizeof(float));
            return true;
        case Gguf::TensorType::F16:
            for (std::size_t i = 0; i < count; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, src + i * 2, sizeof(bits));
                out[i] = Gguf::fp16ToFloat32(bits);
            }
            return true;
        case Gguf::TensorType::BF16:
            for (std::size_t i = 0; i < count; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, src + i * 2, sizeof(bits));
                out[i] = Gguf::bf16ToFloat32(bits);
            }
            return true;
        case Gguf::TensorType::Q8_0:
            for (std::size_t b = 0; b < count / Gguf::q80BlockElements; ++b) {
                Gguf::BlockQ80 blk { };
                std::memcpy(&blk, src + b * Gguf::q80BlockBytes, sizeof(blk));
                Gguf::dequantizeQ80(blk, std::span<float, Gguf::q80BlockElements>(out + b * 32, 32));
            }
            return true;
        case Gguf::TensorType::Q4_K:
            for (std::size_t b = 0; b < count / Gguf::superBlockElements; ++b) {
                Gguf::BlockQ4K blk { };
                std::memcpy(&blk, src + b * Gguf::q4KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ4K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        case Gguf::TensorType::Q5_K:
            for (std::size_t b = 0; b < count / Gguf::superBlockElements; ++b) {
                Gguf::BlockQ5K blk { };
                std::memcpy(&blk, src + b * Gguf::q5KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ5K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        case Gguf::TensorType::Q6_K:
            for (std::size_t b = 0; b < count / Gguf::superBlockElements; ++b) {
                Gguf::BlockQ6K blk { };
                std::memcpy(&blk, src + b * Gguf::q6KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ6K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        default:
            return false;
        }
    }

    /// @brief Returns `true` for formats supported directly by device `matMat` kernels.
    /// @param[in] t Tensor quantisation format.
    /// @return `true` if native device kernel exists.
    /// @throws None (noexcept).
    [[nodiscard]] bool isNativeMatType(Gguf::TensorType t) noexcept
    {
        return t == Gguf::TensorType::F32 || t == Gguf::TensorType::F16 || t == Gguf::TensorType::Q8_0
            || t == Gguf::TensorType::Q4_K || t == Gguf::TensorType::Q5_K || t == Gguf::TensorType::Q6_K;
    }

    /// @brief Allocates and uploads a raw byte span to a compute backend (`REQ-021-01`).
    /// @param[in,out] backend Active compute backend.
    /// @param[in] bytes Source host bytes.
    /// @return Device buffer handle, or `APIError`.
    /// @throws std::bad_alloc if error formatting fails.
    [[nodiscard]] std::expected<Compute::BufferId, herald::types::APIError> uploadDeviceBytes(
        Compute::Backend& backend,
        std::span<const std::byte> bytes)
    {
        const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(bytes.size());
        if (!id) {
            return std::unexpected(dflashError("DFlash2 device alloc failed", "alloc_failed"));
        }
        if (!backend.upload(*id, bytes)) {
            releaseComputeBufferId(backend, *id);
            return std::unexpected(dflashError("DFlash2 device upload failed", "upload_failed"));
        }
        return *id;
    }

    /// @brief Parses `dflash.target_layers` from unsigned or signed integer metadata arrays (`REQ-021-01`).
    /// @param[in] view Parsed GGUF v3 file view.
    /// @return Target layer indices, or `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::expected<std::vector<std::uint32_t>, herald::types::APIError> parseTargetLayers(const Gguf::FileView& view)
    {
        const std::vector<std::uint32_t>* const tLayers = view.getUInt32Array("dflash.target_layers");
        if (tLayers && !tLayers->empty()) {
            return *tLayers;
        }
        const std::vector<std::int32_t>* const iLayers = view.getInt32Array("dflash.target_layers");
        if (!iLayers || iLayers->empty()) {
            return std::unexpected(dflashError("Missing dflash.target_layers metadata array", "invalid_metadata"));
        }
        std::vector<std::uint32_t> out;
        out.reserve(iLayers->size());
        for (const std::int32_t idx : *iLayers) {
            if (idx < 0) {
                return std::unexpected(dflashError("Negative index in dflash.target_layers", "invalid_metadata"));
            }
            out.push_back(static_cast<std::uint32_t>(idx));
        }
        return out;
    }

    /// @brief Parses `DFlash2Config` from a validated `dflash` GGUF v3 file view (`REQ-021-01`).
    /// @param[in] view Parsed GGUF v3 view.
    /// @return Populated `DFlash2Config` or `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::expected<DFlash2Config, herald::types::APIError> parseDFlash2Config(const Gguf::FileView& view)
    {
        const std::optional<std::string_view> arch = view.getString("general.architecture");
        if (!arch || *arch != "dflash") {
            return std::unexpected(dflashError("Expected general.architecture == 'dflash'", "invalid_arch"));
        }
        const std::optional<std::uint32_t> nLayers = view.getUInt32("dflash.block_count");
        const std::optional<std::uint32_t> hidden = view.getUInt32("dflash.embedding_length");
        const std::optional<std::uint32_t> ffn = view.getUInt32("dflash.feed_forward_length");
        const std::optional<std::uint32_t> qHeads = view.getUInt32("dflash.attention.head_count");
        const std::optional<std::uint32_t> kvHeads = view.getUInt32("dflash.attention.head_count_kv");
        if (!nLayers || !hidden || !ffn || !qHeads || !kvHeads) {
            return std::unexpected(dflashError("Missing required dflash metadata fields", "invalid_metadata"));
        }
        DFlash2Config c;
        c.numLayers = *nLayers;
        c.hiddenDim = *hidden;
        c.ffnDim = *ffn;
        c.numQHeads = *qHeads;
        c.numKVHeads = *kvHeads;
        c.blockSize = view.getUInt32("dflash.block_size").value_or(8U);
        c.headDim = view.getUInt32("dflash.attention.key_length").value_or(c.hiddenDim / std::max(c.numQHeads, 1U));
        c.ropeDim = view.getUInt32("dflash.rope.dimension_count").value_or(c.headDim);
        c.ropeFreqBase = view.getFloat32("dflash.rope.freq_base").value_or(10000000.0F);
        c.rmsEps = view.getFloat32("dflash.attention.layer_norm_rms_epsilon").value_or(1e-6F);
        c.convKernelSize = view.getUInt32("dflash.conv_kernel_size").value_or(2U);
        c.convGroupSize = view.getUInt32("dflash.conv_group_size").value_or(16U);
        c.selectorRank = view.getUInt32("dflash.selector_rank").value_or(0U);
        c.selectorTopK = view.getUInt32("dflash.selector_top_k").value_or(0U);
        c.logitScale = view.getFloat32("dflash.logit_scale").value_or(1.0F);
        c.slidingWindow = view.getUInt32("dflash.attention.sliding_window").value_or(2048U);
        c.maskTokenId = view.getUInt32("tokenizer.ggml.mask_token_id").value_or(0U);
        std::expected<std::vector<std::uint32_t>, herald::types::APIError> layers = parseTargetLayers(view);
        if (!layers) {
            return std::unexpected(layers.error());
        }
        c.targetLayers = std::move(*layers);
        if (c.numLayers == 0 || c.blockSize < 2 || c.hiddenDim == 0 || c.convGroupSize == 0
            || (c.hiddenDim % c.convGroupSize) != 0 || c.selectorRank == 0 || c.selectorTopK == 0) {
            return std::unexpected(dflashError("Invalid DFlash2 configuration dimensions", "invalid_metadata"));
        }
        return c;
    }

    /// @brief Allocates a float32 device buffer of `elems` elements (`REQ-021-01`).
    /// @param[in,out] backend Active compute backend.
    /// @param[in] elems Element count.
    /// @return Allocated buffer ID, or `Compute::invalidBufferId` on failure.
    /// @throws None (noexcept).
    [[nodiscard]] Compute::BufferId allocF32Buf(Compute::Backend& backend, std::size_t elems) noexcept
    {
        const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(elems * sizeof(float));
        return id ? *id : Compute::invalidBufferId;
    }

    /// @brief Dispatches single-vector `matVec` for supported tensor formats (`REQ-021-01`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] dst Output buffer `[rows]`.
    /// @param[in] id Weight buffer handle.
    /// @param[in] type Quantization type.
    /// @param[in] dims `{rows, cols, 0}` paired with input vector.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> dispatchDflashMatVec(
        Compute::Backend& backend,
        Compute::BufferId dst,
        std::pair<Compute::BufferId, Gguf::TensorType> weight,
        std::array<std::size_t, 2> dims,
        Compute::BufferId vec) noexcept
    {
        std::expected<void, Compute::ErrorCode> res;
        switch (weight.second) {
        case Gguf::TensorType::F32:
            res = backend.matVecF32(dst, weight.first, vec, dims[0], dims[1]);
            break;
        case Gguf::TensorType::F16:
            res = backend.matVecF16(dst, weight.first, vec, dims[0], dims[1]);
            break;
        case Gguf::TensorType::Q8_0:
            res = backend.matVecQ80(dst, weight.first, vec, dims[0], dims[1]);
            break;
        case Gguf::TensorType::Q4_K:
            res = backend.matVecQ4K(dst, weight.first, vec, dims[0], dims[1]);
            break;
        case Gguf::TensorType::Q5_K:
            res = backend.matVecQ5K(dst, weight.first, vec, dims[0], dims[1]);
            break;
        case Gguf::TensorType::Q6_K:
            res = backend.matVecQ6K(dst, weight.first, vec, dims[0], dims[1]);
            break;
        default:
            return std::unexpected(dflashError("Unsupported DFlash2 matVec type", "unsupported_type"));
        }
        return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error()));
    }

    /// @brief Dispatches batched `matMat` for supported tensor formats (`REQ-021-01`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] dst Output buffer `[batch, rows]`.
    /// @param[in] weight `{weightId, type}` pair.
    /// @param[in] dims `{rows, cols, batch}`.
    /// @param[in] mat Input matrix buffer.
    /// @return Empty expected on success, or `APIError`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, herald::types::APIError> dispatchDflashMatMat(
        Compute::Backend& backend,
        Compute::BufferId dst,
        std::pair<Compute::BufferId, Gguf::TensorType> weight,
        std::array<std::size_t, 3> dims,
        Compute::BufferId mat) noexcept
    {
        std::expected<void, Compute::ErrorCode> res;
        switch (weight.second) {
        case Gguf::TensorType::F32:
            res = backend.matMatF32(dst, weight.first, mat, dims[0], dims[1], dims[2]);
            break;
        case Gguf::TensorType::F16:
            res = backend.matMatF16(dst, weight.first, mat, dims[0], dims[1], dims[2]);
            break;
        case Gguf::TensorType::Q8_0:
            res = backend.matMatQ80(dst, weight.first, mat, dims[0], dims[1], dims[2]);
            break;
        case Gguf::TensorType::Q4_K:
            res = backend.matMatQ4K(dst, weight.first, mat, dims[0], dims[1], dims[2]);
            break;
        case Gguf::TensorType::Q5_K:
            res = backend.matMatQ5K(dst, weight.first, mat, dims[0], dims[1], dims[2]);
            break;
        case Gguf::TensorType::Q6_K:
            res = backend.matMatQ6K(dst, weight.first, mat, dims[0], dims[1], dims[2]);
            break;
        default:
            return std::unexpected(dflashError("Unsupported DFlash2 matMat type", "unsupported_type"));
        }
        return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error()));
    }

    /// @brief Scores one candidate token against the gated selector predecessor/successor lattice (`REQ-021-01`).
    /// @param[in] succTable Host successor table descriptor.
    /// @param[in] cid Candidate token ID.
    /// @param[in] predVec Gated predecessor vector `[rank]`.
    /// @param[in,out] succVec Scratch successor vector `[rank]`.
    /// @param[in] baseScore Scaled base logit.
    /// @return Combined candidate score, or `std::nullopt` if out of bounds or unsupported.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<float> scoreCandidatePair(
        const std::tuple<const std::byte*, Gguf::TensorType, std::size_t, std::size_t>& succTable,
        std::uint32_t cid,
        std::span<const float> predVec,
        std::span<float> succVec,
        float baseScore) noexcept
    {
        const std::byte* const data = std::get<0>(succTable);
        const Gguf::TensorType type = std::get<1>(succTable);
        const std::size_t rowBytes = std::get<2>(succTable);
        const std::size_t rows = std::get<3>(succTable);
        if (cid >= rows || !dequantizeRowDflash(data + static_cast<std::size_t>(cid) * rowBytes, type, predVec.size(), succVec.data())) {
            return std::nullopt;
        }
        float pair = 0.0F;
        for (std::size_t r = 0; r < predVec.size(); ++r) {
            pair += predVec[r] * succVec[r];
        }
        return baseScore + pair;
    }

    /// @brief Checks whether the top-1 candidate softmax probability meets `pMin` (`REQ-021-01`).
    /// @param[in] scores Candidate scores for one draft slot.
    /// @param[in] bestScore Maximum score in `scores`.
    /// @param[in] pMin Minimum probability threshold.
    /// @return `true` if drafting should keep the token.
    /// @throws None (noexcept).
    [[nodiscard]] bool passesDflashMinProb(std::span<const float> scores, float bestScore, double pMin) noexcept
    {
        if (pMin <= 0.0) {
            return true;
        }
        float sumExp = 0.0F;
        for (const float s : scores) {
            sumExp += std::exp(s - bestScore);
        }
        return sumExp <= 0.0F || (1.0F / sumExp) >= static_cast<float>(pMin);
    }

    /// @brief Binds a host mmap selector table tensor view (`REQ-021-01`).
    /// @param[in] view Parsed GGUF file view.
    /// @param[in] name Tensor name.
    /// @param[out] data Output raw pointer.
    /// @param[out] meta `{type, rowBytes, cols, rows}` output tuple.
    /// @return `true` on success.
    /// @throws None (noexcept).
    [[nodiscard]] bool bindDflashHostTable(
        const Gguf::FileView& view,
        std::string_view name,
        const std::byte*& data,
        std::tuple<Gguf::TensorType, std::size_t, std::size_t, std::size_t>& meta) noexcept
    {
        const Gguf::TensorInfo* const ref = view.findTensor(name);
        if (ref == nullptr || ref->dimensionCount < 2) {
            return false;
        }
        const std::size_t cols = static_cast<std::size_t>(ref->dimensions[0]);
        const std::size_t rows = static_cast<std::size_t>(ref->dimensions[1]);
        const std::expected<std::uint64_t, Gguf::ErrorCode> rowB = Gguf::computeTensorByteSize(ref->type, std::array<std::uint64_t, 1> { cols });
        if (!rowB || rows == 0) {
            return false;
        }
        data = view.tensorData(*ref).data();
        meta = { ref->type, static_cast<std::size_t>(*rowB), cols, rows };
        return true;
    }

} // namespace

DFlash2Drafter::~DFlash2Drafter() noexcept
{
    releaseBuffers();
}

void DFlash2Drafter::releaseScratchBuffers() noexcept
{
    Compute::Backend& b = *m_backend;
    const std::array<Compute::BufferId*, 20> bufs {
        &m_bufX, &m_bufNorm, &m_bufConvDyn, &m_bufConvOut, &m_bufQ, &m_bufK, &m_bufV,
        &m_bufAttnOut, &m_bufProjOut, &m_bufFfnGate, &m_bufFfnUp, &m_bufSelGate,
        &m_bufLogits, &m_bufSlotLogits, &m_bufTopKVals, &m_bufTopKIds, &m_bufDraftHidden,
        &m_bufInjG, &m_bufInjK, &m_bufInjV
    };
    for (Compute::BufferId* const id : bufs) {
        releaseComputeBuffer(b, *id);
    }
    m_injectCap = 0;
}

void DFlash2Drafter::releaseBuffers() noexcept
{
    if (!m_backend) {
        return;
    }
    Compute::Backend& b = *m_backend;
    releaseComputeBuffer(b, m_fc.id);
    releaseComputeBuffer(b, m_encOutputNorm);
    releaseComputeBuffer(b, m_outputNorm);
    releaseComputeBuffer(b, m_selectorHidden.id);
    for (LayerWeights& l : m_layers) {
        const std::array<Compute::BufferId*, 17> layerBufs {
            &l.attnNorm, &l.attnConvBase, &l.attnConvProj.id, &l.attnQ.id, &l.attnK.id, &l.attnV.id,
            &l.attnOutput.id, &l.attnQNorm, &l.attnKNorm, &l.ffnNorm, &l.ffnConvBase, &l.ffnConvProj.id,
            &l.ffnGate.id, &l.ffnUp.id, &l.ffnDown.id, &l.kCache, &l.vCache
        };
        for (Compute::BufferId* const id : layerBufs) {
            releaseComputeBuffer(b, *id);
        }
    }
    m_layers.clear();
    releaseScratchBuffers();
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromFile(
    std::string_view path,
    std::shared_ptr<Compute::Backend> backend)
{
    std::expected<Gguf::MappedFile, Gguf::ErrorCode> mapped = Gguf::MappedFile::openReadOnly(path);
    if (!mapped) {
        return std::unexpected(dflashError("Failed to mmap DFlash2 model: " + std::string(path), "mmap_failed"));
    }
    const std::expected<Gguf::FileView, Gguf::ErrorCode> view = Gguf::FileView::parse(mapped->bytes());
    if (!view) {
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 header", "parse_failed"));
    }
    std::expected<void, herald::types::APIError> ok = initializeFromView(*view, std::move(backend));
    if (!ok) {
        return std::unexpected(ok.error());
    }
    m_mappedFile = std::make_unique<Gguf::MappedFile>(std::move(*mapped));
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<Compute::Backend> backend)
{
    const std::expected<Gguf::FileView, Gguf::ErrorCode> view = Gguf::FileView::parse(buffer);
    if (!view) {
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 buffer", "parse_failed"));
    }
    return initializeFromView(*view, std::move(backend));
}

std::expected<void, herald::types::APIError> DFlash2Drafter::uploadF32Tensor(
    const Gguf::FileView& view,
    std::string_view name,
    Compute::BufferId& out) const
{
    const Gguf::TensorInfo* const ref = view.findTensor(name);
    if (ref == nullptr) {
        return std::unexpected(dflashError("Missing DFlash2 tensor: " + std::string(name), "missing_tensor"));
    }
    const std::span<const std::byte> data = view.tensorData(*ref);
    std::size_t elems = 1;
    for (std::uint32_t d = 0; d < ref->dimensionCount; ++d) {
        elems *= static_cast<std::size_t>(ref->dimensions[d]);
    }
    std::vector<float> tmp(elems);
    if (!dequantizeRowDflash(data.data(), ref->type, elems, tmp.data())) {
        return std::unexpected(dflashError("Unsupported DFlash2 F32 tensor: " + std::string(name), "unsupported_type"));
    }
    const std::expected<Compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, std::as_bytes(std::span(tmp)));
    if (!id) {
        return std::unexpected(id.error());
    }
    out = *id;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::uploadMatrixTensor(
    const Gguf::FileView& view,
    std::string_view name,
    DeviceWeight& out) const
{
    const Gguf::TensorInfo* const ref = view.findTensor(name);
    if (ref == nullptr || ref->dimensionCount < 2) {
        return std::unexpected(dflashError("Missing DFlash2 matrix: " + std::string(name), "missing_tensor"));
    }
    const std::span<const std::byte> data = view.tensorData(*ref);
    const std::size_t cols = static_cast<std::size_t>(ref->dimensions[0]);
    const std::size_t rows = static_cast<std::size_t>(ref->dimensions[1]);
    if (isNativeMatType(ref->type)) {
        const std::expected<Compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, data);
        if (!id) {
            return std::unexpected(id.error());
        }
        out = DeviceWeight { .id = *id, .type = ref->type, .rows = rows, .cols = cols };
        return { };
    }
    std::vector<float> tmp(rows * cols);
    if (!dequantizeRowDflash(data.data(), ref->type, rows * cols, tmp.data())) {
        return std::unexpected(dflashError("Unsupported DFlash2 matrix: " + std::string(name), "unsupported_type"));
    }
    const std::expected<Compute::BufferId, herald::types::APIError> id = uploadDeviceBytes(*m_backend, std::as_bytes(std::span(tmp)));
    if (!id) {
        return std::unexpected(id.error());
    }
    out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = rows, .cols = cols };
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::loadSingleLayerTensors(
    const Gguf::FileView& view,
    const std::string& prefix,
    LayerWeights& layer) const
{
    const std::array<std::pair<std::string_view, Compute::BufferId*>, 5> f32Specs { {
        { "attn_norm.weight", &layer.attnNorm },
        { "attn_conv_base", &layer.attnConvBase },
        { "attn_q_norm.weight", &layer.attnQNorm },
        { "attn_k_norm.weight", &layer.attnKNorm },
        { "ffn_norm.weight", &layer.ffnNorm },
    } };
    for (const std::pair<std::string_view, Compute::BufferId*>& spec : f32Specs) {
        if (const std::expected<void, herald::types::APIError> ok = uploadF32Tensor(view, prefix + std::string(spec.first), *spec.second); !ok) {
            return std::unexpected(ok.error());
        }
    }
    if (const std::expected<void, herald::types::APIError> ok = uploadF32Tensor(view, prefix + "ffn_conv_base", layer.ffnConvBase); !ok) {
        return std::unexpected(ok.error());
    }
    const std::array<std::pair<std::string_view, DeviceWeight*>, 9> matSpecs { {
        { "attn_conv_proj.weight", &layer.attnConvProj },
        { "attn_q.weight", &layer.attnQ },
        { "attn_k.weight", &layer.attnK },
        { "attn_v.weight", &layer.attnV },
        { "attn_output.weight", &layer.attnOutput },
        { "ffn_conv_proj.weight", &layer.ffnConvProj },
        { "ffn_gate.weight", &layer.ffnGate },
        { "ffn_up.weight", &layer.ffnUp },
        { "ffn_down.weight", &layer.ffnDown },
    } };
    for (const std::pair<std::string_view, DeviceWeight*>& spec : matSpecs) {
        if (const std::expected<void, herald::types::APIError> ok = uploadMatrixTensor(view, prefix + std::string(spec.first), *spec.second); !ok) {
            return std::unexpected(ok.error());
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::loadLayerWeights(
    const Gguf::FileView& view,
    std::size_t kvRowBytes)
{
    m_layers.resize(m_config.numLayers);
    for (std::uint32_t i = 0; i < m_config.numLayers; ++i) {
        LayerWeights& l = m_layers[i];
        if (const std::expected<void, herald::types::APIError> ok = loadSingleLayerTensors(view, "blk." + std::to_string(i) + ".", l); !ok) {
            return std::unexpected(ok.error());
        }
        const std::expected<Compute::BufferId, Compute::ErrorCode> kc = m_backend->allocate(m_kvCap * kvRowBytes);
        const std::expected<Compute::BufferId, Compute::ErrorCode> vc = m_backend->allocate(m_kvCap * kvRowBytes);
        if (!kc || !vc) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 KV cache", "alloc_failed"));
        }
        l.kCache = *kc;
        l.vCache = *vc;
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::allocateScratchBuffers(
    std::size_t qDim,
    std::size_t kvDim) noexcept
{
    Compute::Backend& b = *m_backend;
    const DFlash2Config& c = m_config;
    const std::size_t block = c.blockSize;
    const std::size_t convDynDim = 2ULL * c.convKernelSize * (c.hiddenDim / c.convGroupSize);
    const std::size_t draftRows = block - 1;
    const std::array<std::pair<Compute::BufferId*, std::size_t>, 16> specs { {
        { &m_bufX, block * c.hiddenDim },
        { &m_bufNorm, block * c.hiddenDim },
        { &m_bufConvDyn, block * convDynDim },
        { &m_bufConvOut, block * c.hiddenDim },
        { &m_bufQ, block * qDim },
        { &m_bufK, block * kvDim },
        { &m_bufV, block * kvDim },
        { &m_bufAttnOut, block * qDim },
        { &m_bufProjOut, block * c.hiddenDim },
        { &m_bufFfnGate, block * c.ffnDim },
        { &m_bufFfnUp, block * c.ffnDim },
        { &m_bufSelGate, draftRows * c.selectorRank },
        { &m_bufLogits, draftRows * m_selectorPred.rows },
        { &m_bufSlotLogits, m_selectorPred.rows },
        { &m_bufTopKVals, 256 },
        { &m_bufDraftHidden, draftRows * c.hiddenDim },
    } };
    for (const std::pair<Compute::BufferId*, std::size_t>& s : specs) {
        s.first->value = allocF32Buf(b, s.second).value;
        if (*s.first == Compute::invalidBufferId) {
            return std::unexpected(dflashError("Failed to allocate DFlash2 scratch buffers", "alloc_failed"));
        }
    }
    const std::expected<Compute::BufferId, Compute::ErrorCode> topKIds = b.allocate(256 * sizeof(std::uint32_t));
    if (!topKIds) {
        return std::unexpected(dflashError("Failed to allocate DFlash2 scratch buffers", "alloc_failed"));
    }
    m_bufTopKIds.value = topKIds->value;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::initializeFromView(
    const Gguf::FileView& view,
    std::shared_ptr<Compute::Backend> backend)
{
    if (!backend) {
        return std::unexpected(dflashError("DFlash2 backend must not be null", "null_backend"));
    }
    std::expected<DFlash2Config, herald::types::APIError> cfg = parseDFlash2Config(view);
    if (!cfg) {
        return std::unexpected(cfg.error());
    }
    m_backend = std::move(backend);
    m_config = std::move(*cfg);
    std::tuple<Gguf::TensorType, std::size_t, std::size_t, std::size_t> predMeta { };
    std::tuple<Gguf::TensorType, std::size_t, std::size_t, std::size_t> succMeta { };
    const bool weightsOk = uploadMatrixTensor(view, "fc.weight", m_fc).has_value()
        && uploadF32Tensor(view, "enc.output_norm.weight", m_encOutputNorm).has_value()
        && uploadF32Tensor(view, "output_norm.weight", m_outputNorm).has_value()
        && uploadMatrixTensor(view, "selector_hidden.weight", m_selectorHidden).has_value()
        && bindDflashHostTable(view, "selector_predecessor.weight", m_selectorPred.data, predMeta)
        && bindDflashHostTable(view, "selector_successor.weight", m_selectorSucc.data, succMeta);
    if (!weightsOk) {
        return std::unexpected(dflashError("Failed to load DFlash2 header tensors", "missing_tensor"));
    }
    std::tie(m_selectorPred.type, m_selectorPred.rowBytes, m_selectorPred.cols, m_selectorPred.rows) = predMeta;
    std::tie(m_selectorSucc.type, m_selectorSucc.rowBytes, m_selectorSucc.cols, m_selectorSucc.rows) = succMeta;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim;
    m_kvCap = static_cast<std::size_t>(m_config.slidingWindow) + m_config.blockSize;
    if (const std::expected<void, herald::types::APIError> ok = loadLayerWeights(view, Compute::kvCacheRowBytes(Compute::KvCacheType::F16, kvDim)); !ok) {
        return std::unexpected(ok.error());
    }
    return allocateScratchBuffers(qDim, kvDim);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::matMat(
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId mat,
    std::size_t batch) const noexcept
{
    return matMatRaw(dst, w, mat, batch);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::matMatRaw(
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId mat,
    std::size_t batch) const noexcept
{
    if (batch == 1) {
        return dispatchDflashMatVec(*m_backend, dst, { w.id, w.type }, { w.rows, w.cols }, mat);
    }
    return dispatchDflashMatMat(*m_backend, dst, { w.id, w.type }, { w.rows, w.cols, batch }, mat);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureInjectScratch(std::size_t batch) noexcept
{
    if (batch <= m_injectCap) {
        return { };
    }
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    releaseComputeBuffer(*m_backend, m_bufInjG);
    releaseComputeBuffer(*m_backend, m_bufInjK);
    releaseComputeBuffer(*m_backend, m_bufInjV);
    const std::expected<Compute::BufferId, Compute::ErrorCode> g = m_backend->allocate(batch * m_config.hiddenDim * sizeof(float));
    const std::expected<Compute::BufferId, Compute::ErrorCode> k = m_backend->allocate(batch * kvDim * sizeof(float));
    const std::expected<Compute::BufferId, Compute::ErrorCode> v = m_backend->allocate(batch * kvDim * sizeof(float));
    if (!g || !k || !v) {
        if (g) {
            releaseComputeBufferId(*m_backend, *g);
        }
        if (k) {
            releaseComputeBufferId(*m_backend, *k);
        }
        if (v) {
            releaseComputeBufferId(*m_backend, *v);
        }
        m_injectCap = 0;
        return std::unexpected(dflashError("Failed to allocate DFlash2 inject scratch", "alloc_failed"));
    }
    m_bufInjG = *g;
    m_bufInjK = *k;
    m_bufInjV = *v;
    m_injectCap = batch;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::ensureKvSpace(std::size_t incoming) noexcept
{
    if (m_kvLen + incoming + m_config.blockSize <= m_kvCap) {
        return { };
    }
    const std::size_t maxKeep = (m_kvCap > incoming + m_config.blockSize) ? (m_kvCap - incoming - m_config.blockSize) : 0;
    const std::size_t keep = std::min({ m_kvLen, m_kvCap / 2, maxKeep });
    const std::size_t drop = m_kvLen - keep;
    const std::size_t rowBytes = Compute::kvCacheRowBytes(Compute::KvCacheType::F16, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    std::vector<std::byte> stage(m_kvLen * rowBytes);
    for (LayerWeights& l : m_layers) {
        if (keep == 0) {
            continue;
        }
        const std::span<const std::byte> view(stage.data() + drop * rowBytes, keep * rowBytes);
        if (!m_backend->download(l.kCache, stage) || !m_backend->upload(l.kCache, view)
            || !m_backend->download(l.vCache, stage) || !m_backend->upload(l.vCache, view)) {
            return std::unexpected(dflashError("DFlash2 KV compact failed", "kv_compact_failed"));
        }
    }
    m_kvLen = keep;
    m_kvStartPos += drop;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::injectTargetFeatures(
    Compute::BufferId concatFeaturesDev,
    std::size_t count,
    std::size_t startPos) noexcept
{
    if (count == 0) {
        return { };
    }
    if (count >= m_kvCap) {
        m_kvLen = 0;
        m_kvStartPos = startPos;
        return { };
    }
    if (const std::expected<void, herald::types::APIError> ok = ensureKvSpace(count); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, herald::types::APIError> ok = ensureInjectScratch(count); !ok) {
        return std::unexpected(ok.error());
    }
    const DFlash2Config& c = m_config;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    if (const std::expected<void, herald::types::APIError> ok = matMat(m_bufInjG, m_fc, concatFeaturesDev, count); !ok) {
        return std::unexpected(ok.error());
    }
    if (const std::expected<void, Compute::ErrorCode> ok = m_backend->rmsNormBatch(m_bufInjG, m_bufInjG, m_encOutputNorm, c.hiddenDim, count, c.rmsEps); !ok) {
        return std::unexpected(computeErr(ok.error()));
    }
    for (LayerWeights& l : m_layers) {
        if (const std::expected<void, herald::types::APIError> ok = matMat(m_bufInjK, l.attnK, m_bufInjG, count); !ok) {
            return std::unexpected(ok.error());
        }
        if (const std::expected<void, herald::types::APIError> ok = matMat(m_bufInjV, l.attnV, m_bufInjG, count); !ok) {
            return std::unexpected(ok.error());
        }
        if (const std::expected<void, Compute::ErrorCode> ok = m_backend->headRmsNormRope(m_bufInjK, m_bufInjK, l.attnKNorm, c.numKVHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, count, c.rmsEps); !ok) {
            return std::unexpected(computeErr(ok.error()));
        }
        if (const std::expected<void, Compute::ErrorCode> ok = m_backend->kvCacheAppendBatch(l.kCache, l.vCache, m_bufInjK, m_bufInjV, m_kvLen, kvDim, count, Compute::KvCacheType::F16); !ok) {
            return std::unexpected(computeErr(ok.error()));
        }
    }
    m_kvLen += count;
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttnQkv(const LayerWeights& layer)
{
    const DFlash2Config& c = m_config;
    const std::size_t block = c.blockSize;
    const bool ok = m_backend->rmsNormBatch(m_bufNorm, m_bufX, layer.attnNorm, c.hiddenDim, block, c.rmsEps).has_value()
        && matMat(m_bufConvDyn, layer.attnConvProj, m_bufNorm, block).has_value()
        && m_backend->dflash2DynamicConv(m_bufConvOut, m_bufNorm, m_bufConvDyn, layer.attnConvBase, c.hiddenDim, block, c.convKernelSize, c.convGroupSize, 0).has_value()
        && matMat(m_bufQ, layer.attnQ, m_bufConvOut, block).has_value()
        && matMat(m_bufK, layer.attnK, m_bufConvOut, block).has_value()
        && matMat(m_bufV, layer.attnV, m_bufConvOut, block).has_value();
    if (!ok) {
        return std::unexpected(dflashError("DFlash2 attention QKV projection failed", "proj_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttnCore(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale)
{
    const DFlash2Config& c = m_config;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const std::size_t block = c.blockSize;
    const bool ok = m_backend->headRmsNormRope(m_bufQ, m_bufQ, layer.attnQNorm, c.numQHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, block, c.rmsEps).has_value()
        && m_backend->headRmsNormRope(m_bufK, m_bufK, layer.attnKNorm, c.numKVHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, block, c.rmsEps).has_value()
        && m_backend->kvCacheAppendBatch(layer.kCache, layer.vCache, m_bufK, m_bufV, m_kvLen, kvDim, block, Compute::KvCacheType::F16).has_value()
        && m_backend->gqaAttentionBatch(m_bufAttnOut, m_bufQ, layer.kCache, layer.vCache, c.numQHeads, c.numKVHeads, c.headDim, m_kvLen, block, attnScale, Compute::KvCacheType::F16).has_value()
        && matMat(m_bufProjOut, layer.attnOutput, m_bufAttnOut, block).has_value()
        && m_backend->dflash2DynamicConv(m_bufConvOut, m_bufProjOut, m_bufConvDyn, layer.attnConvBase, c.hiddenDim, block, c.convKernelSize, c.convGroupSize, 1).has_value()
        && m_backend->add(m_bufX, m_bufX, m_bufConvOut, block * c.hiddenDim).has_value();
    if (!ok) {
        return std::unexpected(dflashError("DFlash2 attention block failed", "attn_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftAttention(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale)
{
    if (const std::expected<void, herald::types::APIError> ok = runDraftAttnQkv(layer); !ok) {
        return std::unexpected(ok.error());
    }
    return runDraftAttnCore(layer, absPos, attnScale);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::computeDraftLogits(
    const DFlash2DraftRequest& request,
    std::size_t nDraft,
    std::vector<float>& gateHost)
{
    const DFlash2Config& c = m_config;
    const DeviceWeight lmHead { .id = request.lmHeadId, .type = request.lmHeadType, .rows = request.vocabSize, .cols = c.hiddenDim };
    const bool ok = m_backend->rmsNormBatch(m_bufX, m_bufX, m_outputNorm, c.hiddenDim, c.blockSize, c.rmsEps).has_value()
        && m_backend->copyFloatSlice(m_bufDraftHidden, m_bufX, c.hiddenDim, nDraft * c.hiddenDim).has_value()
        && matMatRaw(m_bufLogits, lmHead, m_bufDraftHidden, nDraft).has_value()
        && matMat(m_bufSelGate, m_selectorHidden, m_bufDraftHidden, nDraft).has_value()
        && m_backend->download(m_bufSelGate, std::as_writable_bytes(std::span(gateHost))).has_value();
    if (!ok) {
        return std::unexpected(dflashError("Failed to compute DFlash2 draft logits", "draft_logits_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftFfn(const LayerWeights& layer)
{
    const DFlash2Config& c = m_config;
    const std::size_t block = c.blockSize;
    const bool ffnOk = m_backend->rmsNormBatch(m_bufNorm, m_bufX, layer.ffnNorm, c.hiddenDim, block, c.rmsEps).has_value()
        && matMat(m_bufConvDyn, layer.ffnConvProj, m_bufNorm, block).has_value()
        && m_backend->dflash2DynamicConv(m_bufConvOut, m_bufNorm, m_bufConvDyn, layer.ffnConvBase, c.hiddenDim, block, c.convKernelSize, c.convGroupSize, 0).has_value()
        && matMat(m_bufFfnGate, layer.ffnGate, m_bufConvOut, block).has_value()
        && matMat(m_bufFfnUp, layer.ffnUp, m_bufConvOut, block).has_value()
        && m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, block * c.ffnDim).has_value()
        && matMat(m_bufProjOut, layer.ffnDown, m_bufFfnGate, block).has_value()
        && m_backend->dflash2DynamicConv(m_bufConvOut, m_bufProjOut, m_bufConvDyn, layer.ffnConvBase, c.hiddenDim, block, c.convKernelSize, c.convGroupSize, 1).has_value()
        && m_backend->add(m_bufX, m_bufX, m_bufConvOut, block * c.hiddenDim).has_value();
    if (!ffnOk) {
        return std::unexpected(dflashError("DFlash2 FFN block failed", "ffn_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> DFlash2Drafter::runDraftLayer(
    LayerWeights& layer,
    std::size_t absPos,
    float attnScale)
{
    if (const std::expected<void, herald::types::APIError> ok = runDraftAttention(layer, absPos, attnScale); !ok) {
        return std::unexpected(ok.error());
    }
    return runDraftFfn(layer);
}

std::expected<void, herald::types::APIError> DFlash2Drafter::prepareDraftEmbeddings(
    const DFlash2DraftRequest& request)
{
    const DFlash2Config& c = m_config;
    const DFlash2TokEmbdView& tokEmbd = *request.tokEmbd;
    if (request.anchorToken >= tokEmbd.vocabSize || c.maskTokenId >= tokEmbd.vocabSize) {
        return std::unexpected(dflashError("DFlash2 token ID out of range", "invalid_token"));
    }
    std::vector<float> embHost(c.blockSize * c.hiddenDim);
    std::vector<float> maskEmb(c.hiddenDim);
    if (!dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(request.anchorToken) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, embHost.data())
        || !dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(c.maskTokenId) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, maskEmb.data())) {
        return std::unexpected(dflashError("Unsupported target token embedding format", "unsupported_type"));
    }
    for (std::size_t t = 1; t < c.blockSize; ++t) {
        std::memcpy(embHost.data() + t * c.hiddenDim, maskEmb.data(), c.hiddenDim * sizeof(float));
    }
    if (!m_backend->upload(m_bufX, std::as_bytes(std::span(embHost)))) {
        return std::unexpected(dflashError("Failed to upload DFlash2 block embeddings", "upload_failed"));
    }
    return { };
}

std::expected<std::optional<std::uint32_t>, herald::types::APIError> DFlash2Drafter::selectDraftToken(
    std::size_t slot,
    std::uint32_t prevTok,
    const float* gateRow,
    const DFlash2DraftRequest& request)
{
    const DFlash2Config& c = m_config;
    const std::size_t topK = std::min<std::size_t>(c.selectorTopK, std::min<std::size_t>(request.vocabSize, 256));
    const std::size_t rank = c.selectorRank;
    std::vector<float> topVals(topK);
    std::vector<std::uint32_t> topIds(topK);
    std::vector<float> predVec(rank);
    const bool ready = m_backend->copyFloatSlice(m_bufSlotLogits, m_bufLogits, slot * request.vocabSize, request.vocabSize).has_value()
        && m_backend->topKSelect(m_bufTopKVals, m_bufTopKIds, m_bufSlotLogits, request.vocabSize, topK).has_value()
        && m_backend->download(m_bufTopKVals, std::as_writable_bytes(std::span(topVals))).has_value()
        && m_backend->download(m_bufTopKIds, std::as_writable_bytes(std::span(topIds))).has_value()
        && prevTok < m_selectorPred.rows
        && dequantizeRowDflash(m_selectorPred.data + static_cast<std::size_t>(prevTok) * m_selectorPred.rowBytes, m_selectorPred.type, rank, predVec.data());
    if (!ready) {
        return std::unexpected(dflashError("Failed to prepare DFlash2 selector candidates", "download_failed"));
    }
    for (std::size_t r = 0; r < rank; ++r) {
        predVec[r] *= gateRow[r];
    }
    const std::tuple<const std::byte*, Gguf::TensorType, std::size_t, std::size_t> succMeta { m_selectorSucc.data, m_selectorSucc.type, m_selectorSucc.rowBytes, m_selectorSucc.rows };
    std::vector<float> succVec(rank);
    std::vector<float> scores(topK);
    std::size_t bestIdx = 0;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (std::size_t k = 0; k < topK; ++k) {
        const std::optional<float> sc = scoreCandidatePair(succMeta, topIds[k], predVec, succVec, topVals[k] * c.logitScale);
        if (!sc) {
            return std::unexpected(dflashError("Failed to score DFlash2 candidate", "unsupported_type"));
        }
        scores[k] = *sc;
        if (*sc > bestScore) {
            bestScore = *sc;
            bestIdx = k;
        }
    }
    return passesDflashMinProb(scores, bestScore, request.pMin) ? std::optional<std::uint32_t> { topIds[bestIdx] } : std::optional<std::uint32_t> { std::nullopt };
}

std::expected<std::vector<std::uint32_t>, herald::types::APIError> DFlash2Drafter::draftBlock(
    const DFlash2DraftRequest& request)
{
    const DFlash2Config& c = m_config;
    const std::size_t nDraft = std::min<std::size_t>(request.maxDrafts, c.blockSize - 1);
    if (nDraft == 0 || m_kvLen + c.blockSize > m_kvCap) {
        return std::vector<std::uint32_t> { };
    }
    if (const std::expected<void, herald::types::APIError> ok = prepareDraftEmbeddings(request); !ok) {
        return std::unexpected(ok.error());
    }
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    for (LayerWeights& l : m_layers) {
        if (const std::expected<void, herald::types::APIError> ok = runDraftLayer(l, request.absPos, attnScale); !ok) {
            return std::unexpected(ok.error());
        }
    }
    std::vector<float> gateHost(nDraft * c.selectorRank);
    if (const std::expected<void, herald::types::APIError> ok = computeDraftLogits(request, nDraft, gateHost); !ok) {
        return std::unexpected(ok.error());
    }
    std::vector<std::uint32_t> drafts;
    std::uint32_t prevTok = request.anchorToken;
    for (std::size_t slot = 0; slot < nDraft; ++slot) {
        const std::expected<std::optional<std::uint32_t>, herald::types::APIError> sel = selectDraftToken(slot, prevTok, gateHost.data() + slot * c.selectorRank, request);
        if (!sel) {
            return std::unexpected(sel.error());
        }
        if (!*sel) {
            break;
        }
        prevTok = **sel;
        drafts.push_back(prevTok);
    }
    return drafts;
}

} // namespace herald::runner
