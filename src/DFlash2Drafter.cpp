// REQ-007-01, REQ-008, REQ-019-01, REQ-021-01.
#include "herald/DFlash2Drafter.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace Herald {

namespace {

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `DFlash2Drafter` failures (`REQ-004-01`, `REQ-021-01`).
    /// @param[in] message Human-readable error message.
    /// @param[in] code Machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] APIError dflashError(std::string message, std::string code = "dflash2_error")
    {
        return makeApiError(Http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Dequantizes one row of `F32`, `F16`, `BF16`, or `Q8_0` bytes into `out` floats (`GGUF-003`).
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
        case Gguf::TensorType::Q8_0: {
            const std::size_t blocks = count / Gguf::q80BlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ80 blk { };
                std::memcpy(&blk, src + b * Gguf::q80BlockBytes, sizeof(blk));
                Gguf::dequantizeQ80(blk, std::span<float, Gguf::q80BlockElements>(out + b * 32, 32));
            }
            return true;
        }
        case Gguf::TensorType::Q4_K: {
            const std::size_t blocks = count / Gguf::superBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ4K blk { };
                std::memcpy(&blk, src + b * Gguf::q4KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ4K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        }
        case Gguf::TensorType::Q5_K: {
            const std::size_t blocks = count / Gguf::superBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ5K blk { };
                std::memcpy(&blk, src + b * Gguf::q5KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ5K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        }
        case Gguf::TensorType::Q6_K: {
            const std::size_t blocks = count / Gguf::superBlockElements;
            for (std::size_t b = 0; b < blocks; ++b) {
                Gguf::BlockQ6K blk { };
                std::memcpy(&blk, src + b * Gguf::q6KBlockBytes, sizeof(blk));
                Gguf::dequantizeQ6K(blk, std::span<float, Gguf::superBlockElements>(out + b * 256, 256));
            }
            return true;
        }
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q8_K:
        case Gguf::TensorType::IQ4_NL:
        case Gguf::TensorType::IQ4_XS:
            return false;
        }
        return false;
    }

    /// @brief Returns `true` for formats supported directly by device `matMat` kernels.
    /// @param[in] t Tensor quantization format.
    /// @return `true` if native device kernel exists.
    /// @throws None (noexcept).
    [[nodiscard]] bool isNativeMatType(Gguf::TensorType t) noexcept
    {
        return t == Gguf::TensorType::F32
            || t == Gguf::TensorType::F16
            || t == Gguf::TensorType::Q8_0
            || t == Gguf::TensorType::Q4_K
            || t == Gguf::TensorType::Q5_K
            || t == Gguf::TensorType::Q6_K;
    }

    /// @brief Safely frees a backend buffer handle and resets it to `invalidBufferId`.
    /// @param[in,out] b Active compute backend.
    /// @param[in,out] id Buffer handle to release.
    /// @throws None (noexcept).
    void freeBuf(Compute::Backend& b, Compute::BufferId& id) noexcept
    {
        if (id != Compute::invalidBufferId) {
            (void)b.free(id);
            id = Compute::invalidBufferId;
        }
    }

    /// @brief Parses `DFlash2Config` from a validated `dflash` GGUF v3 file view (`REQ-021-01`).
    /// @param[in] view Parsed GGUF v3 view.
    /// @return Populated `DFlash2Config` or `APIError`.
    /// @throws std::bad_alloc if vector allocation fails.
    [[nodiscard]] std::expected<DFlash2Config, APIError> parseDFlash2Config(const Gguf::FileView& view)
    {
        const auto arch = view.getString("general.architecture");
        if (!arch || *arch != "dflash")
            return std::unexpected(dflashError("Expected general.architecture == 'dflash'", "invalid_arch"));

        DFlash2Config c;
        const auto nLayers = view.getUInt32("dflash.block_count");
        const auto hidden = view.getUInt32("dflash.embedding_length");
        const auto ffn = view.getUInt32("dflash.feed_forward_length");
        const auto qHeads = view.getUInt32("dflash.attention.head_count");
        const auto kvHeads = view.getUInt32("dflash.attention.head_count_kv");
        if (!nLayers || !hidden || !ffn || !qHeads || !kvHeads)
            return std::unexpected(dflashError("Missing required dflash metadata fields", "invalid_metadata"));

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

        if (const auto tLayers = view.getUInt32Array("dflash.target_layers"); tLayers && !tLayers->empty()) {
            c.targetLayers = *tLayers;
        } else if (const auto iLayers = view.getInt32Array("dflash.target_layers"); iLayers && !iLayers->empty()) {
            c.targetLayers.reserve(iLayers->size());
            for (const std::int32_t idx : *iLayers) {
                if (idx < 0)
                    return std::unexpected(dflashError("Negative index in dflash.target_layers", "invalid_metadata"));
                c.targetLayers.push_back(static_cast<std::uint32_t>(idx));
            }
        } else {
            return std::unexpected(dflashError("Missing dflash.target_layers metadata array", "invalid_metadata"));
        }

        if (c.numLayers == 0 || c.blockSize < 2 || c.hiddenDim == 0 || c.convGroupSize == 0
            || (c.hiddenDim % c.convGroupSize) != 0 || c.selectorRank == 0 || c.selectorTopK == 0) {
            return std::unexpected(dflashError("Invalid DFlash2 configuration dimensions", "invalid_metadata"));
        }
        return c;
    }

} // namespace

std::expected<std::unique_ptr<DFlash2Drafter>, APIError> DFlash2Drafter::loadFromFile(
    std::string_view path,
    std::shared_ptr<Compute::Backend> backend)
{
    auto mapped = Gguf::MappedFile::openReadOnly(path);
    if (!mapped)
        return std::unexpected(dflashError("Failed to mmap DFlash2 model: " + std::string(path), "mmap_failed"));
    auto view = Gguf::FileView::parse(mapped->bytes());
    if (!view)
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 header", "parse_failed"));
    auto drafter = initialize(*view, std::move(backend));
    if (!drafter)
        return std::unexpected(drafter.error());
    (*drafter)->m_mappedFile = std::make_unique<Gguf::MappedFile>(std::move(*mapped));
    return drafter;
}

std::expected<std::unique_ptr<DFlash2Drafter>, APIError> DFlash2Drafter::loadFromBuffer(
    std::span<const std::byte> buffer,
    std::shared_ptr<Compute::Backend> backend)
{
    auto view = Gguf::FileView::parse(buffer);
    if (!view)
        return std::unexpected(dflashError("Failed to parse DFlash2 GGUF v3 buffer", "parse_failed"));
    return initialize(*view, std::move(backend));
}

DFlash2Drafter::~DFlash2Drafter() noexcept
{
    releaseBuffers();
}

void DFlash2Drafter::releaseBuffers() noexcept
{
    if (!m_backend)
        return;
    Compute::Backend& b = *m_backend;
    freeBuf(b, m_fc.id);
    freeBuf(b, m_encOutputNorm);
    freeBuf(b, m_outputNorm);
    freeBuf(b, m_selectorHidden.id);
    for (auto& l : m_layers) {
        freeBuf(b, l.attnNorm);
        freeBuf(b, l.attnConvBase);
        freeBuf(b, l.attnConvProj.id);
        freeBuf(b, l.attnQ.id);
        freeBuf(b, l.attnK.id);
        freeBuf(b, l.attnV.id);
        freeBuf(b, l.attnOutput.id);
        freeBuf(b, l.attnQNorm);
        freeBuf(b, l.attnKNorm);
        freeBuf(b, l.ffnNorm);
        freeBuf(b, l.ffnConvBase);
        freeBuf(b, l.ffnConvProj.id);
        freeBuf(b, l.ffnGate.id);
        freeBuf(b, l.ffnUp.id);
        freeBuf(b, l.ffnDown.id);
        freeBuf(b, l.kCache);
        freeBuf(b, l.vCache);
    }
    m_layers.clear();
    freeBuf(b, m_bufX);
    freeBuf(b, m_bufNorm);
    freeBuf(b, m_bufConvDyn);
    freeBuf(b, m_bufConvOut);
    freeBuf(b, m_bufQ);
    freeBuf(b, m_bufK);
    freeBuf(b, m_bufV);
    freeBuf(b, m_bufAttnOut);
    freeBuf(b, m_bufProjOut);
    freeBuf(b, m_bufFfnGate);
    freeBuf(b, m_bufFfnUp);
    freeBuf(b, m_bufSelGate);
    freeBuf(b, m_bufLogits);
    freeBuf(b, m_bufSlotLogits);
    freeBuf(b, m_bufTopKVals);
    freeBuf(b, m_bufTopKIds);
    freeBuf(b, m_bufDraftHidden);
    freeBuf(b, m_bufInjG);
    freeBuf(b, m_bufInjK);
    freeBuf(b, m_bufInjV);
    m_injectCap = 0;
}

std::expected<std::unique_ptr<DFlash2Drafter>, APIError> DFlash2Drafter::initialize(
    const Gguf::FileView& view,
    std::shared_ptr<Compute::Backend> backend)
{
    if (!backend)
        return std::unexpected(dflashError("DFlash2 backend must not be null", "null_backend"));
    auto cfg = parseDFlash2Config(view);
    if (!cfg)
        return std::unexpected(cfg.error());

    auto drafter = std::unique_ptr<DFlash2Drafter>(new DFlash2Drafter());
    drafter->m_backend = std::move(backend);
    drafter->m_config = std::move(*cfg);
    Compute::Backend& b = *drafter->m_backend;
    const DFlash2Config& c = drafter->m_config;

    auto uploadBytes = [&](std::span<const std::byte> bytes) -> std::expected<Compute::BufferId, APIError> {
        auto id = b.allocate(bytes.size());
        if (!id)
            return std::unexpected(dflashError("DFlash2 device alloc failed", "alloc_failed"));
        if (!b.upload(*id, bytes)) {
            (void)b.free(*id);
            return std::unexpected(dflashError("DFlash2 device upload failed", "upload_failed"));
        }
        return *id;
    };

    auto uploadF32Vec = [&](std::string_view name, Compute::BufferId& out) -> std::expected<void, APIError> {
        const Gguf::TensorInfo* ref = view.findTensor(name);
        if (!ref)
            return std::unexpected(dflashError("Missing DFlash2 tensor: " + std::string(name), "missing_tensor"));
        const std::span<const std::byte> data = view.tensorData(*ref);
        std::size_t elems = 1;
        for (std::uint32_t d = 0; d < ref->dimensionCount; ++d)
            elems *= static_cast<std::size_t>(ref->dimensions[d]);
        std::vector<float> tmp(elems);
        if (!dequantizeRowDflash(data.data(), ref->type, elems, tmp.data()))
            return std::unexpected(dflashError("Unsupported DFlash2 F32 tensor: " + std::string(name), "unsupported_type"));
        auto id = uploadBytes(std::as_bytes(std::span(tmp)));
        if (!id)
            return std::unexpected(id.error());
        out = *id;
        return { };
    };

    auto uploadMatrix = [&](std::string_view name, DeviceWeight& out) -> std::expected<void, APIError> {
        const Gguf::TensorInfo* ref = view.findTensor(name);
        if (!ref || ref->dimensionCount < 2)
            return std::unexpected(dflashError("Missing DFlash2 matrix: " + std::string(name), "missing_tensor"));
        const std::span<const std::byte> data = view.tensorData(*ref);
        const std::size_t cols = static_cast<std::size_t>(ref->dimensions[0]);
        const std::size_t rows = static_cast<std::size_t>(ref->dimensions[1]);
        if (isNativeMatType(ref->type)) {
            auto id = uploadBytes(data);
            if (!id)
                return std::unexpected(id.error());
            out = DeviceWeight { .id = *id, .type = ref->type, .rows = rows, .cols = cols };
            return { };
        }
        std::vector<float> tmp(rows * cols);
        if (!dequantizeRowDflash(data.data(), ref->type, rows * cols, tmp.data()))
            return std::unexpected(dflashError("Unsupported DFlash2 matrix: " + std::string(name), "unsupported_type"));
        auto id = uploadBytes(std::as_bytes(std::span(tmp)));
        if (!id)
            return std::unexpected(id.error());
        out = DeviceWeight { .id = *id, .type = Gguf::TensorType::F32, .rows = rows, .cols = cols };
        return { };
    };

    auto bindHostTable = [&](std::string_view name, HostTableView& out) -> std::expected<void, APIError> {
        const Gguf::TensorInfo* ref = view.findTensor(name);
        if (!ref || ref->dimensionCount < 2)
            return std::unexpected(dflashError("Missing DFlash2 selector table: " + std::string(name), "missing_tensor"));
        const std::span<const std::byte> data = view.tensorData(*ref);
        const std::size_t cols = static_cast<std::size_t>(ref->dimensions[0]);
        const std::size_t rows = static_cast<std::size_t>(ref->dimensions[1]);
        const auto rowB = Gguf::computeTensorByteSize(ref->type, std::array<std::uint64_t, 1> { cols });
        if (!rowB || rows == 0)
            return std::unexpected(dflashError("Invalid DFlash2 selector table: " + std::string(name), "invalid_tensor"));
        out = HostTableView {
            .data = data.data(),
            .type = ref->type,
            .rowBytes = static_cast<std::size_t>(*rowB),
            .cols = cols,
            .rows = rows
        };
        return { };
    };

    if (auto ok = uploadMatrix("fc.weight", drafter->m_fc); !ok)
        return std::unexpected(ok.error());
    if (auto ok = uploadF32Vec("enc.output_norm.weight", drafter->m_encOutputNorm); !ok)
        return std::unexpected(ok.error());
    if (auto ok = uploadF32Vec("output_norm.weight", drafter->m_outputNorm); !ok)
        return std::unexpected(ok.error());
    if (auto ok = uploadMatrix("selector_hidden.weight", drafter->m_selectorHidden); !ok)
        return std::unexpected(ok.error());
    if (auto ok = bindHostTable("selector_predecessor.weight", drafter->m_selectorPred); !ok)
        return std::unexpected(ok.error());
    if (auto ok = bindHostTable("selector_successor.weight", drafter->m_selectorSucc); !ok)
        return std::unexpected(ok.error());

    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const std::size_t qDim = static_cast<std::size_t>(c.numQHeads) * c.headDim;
    const std::size_t kvRowBytes = Compute::kvCacheRowBytes(Compute::KvCacheType::F16, kvDim);
    drafter->m_kvCap = static_cast<std::size_t>(c.slidingWindow) + c.blockSize;

    drafter->m_layers.resize(c.numLayers);
    for (std::uint32_t i = 0; i < c.numLayers; ++i) {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        LayerWeights& l = drafter->m_layers[i];
        if (auto ok = uploadF32Vec(pfx + "attn_norm.weight", l.attnNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadF32Vec(pfx + "attn_conv_base", l.attnConvBase); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "attn_conv_proj.weight", l.attnConvProj); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "attn_q.weight", l.attnQ); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "attn_k.weight", l.attnK); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "attn_v.weight", l.attnV); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "attn_output.weight", l.attnOutput); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadF32Vec(pfx + "attn_q_norm.weight", l.attnQNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadF32Vec(pfx + "attn_k_norm.weight", l.attnKNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadF32Vec(pfx + "ffn_norm.weight", l.ffnNorm); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadF32Vec(pfx + "ffn_conv_base", l.ffnConvBase); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "ffn_conv_proj.weight", l.ffnConvProj); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "ffn_gate.weight", l.ffnGate); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "ffn_up.weight", l.ffnUp); !ok)
            return std::unexpected(ok.error());
        if (auto ok = uploadMatrix(pfx + "ffn_down.weight", l.ffnDown); !ok)
            return std::unexpected(ok.error());
        auto kc = b.allocate(drafter->m_kvCap * kvRowBytes);
        auto vc = b.allocate(drafter->m_kvCap * kvRowBytes);
        if (!kc || !vc)
            return std::unexpected(dflashError("Failed to allocate DFlash2 KV cache", "alloc_failed"));
        l.kCache = *kc;
        l.vCache = *vc;
    }

    auto allocF32 = [&](std::size_t elems, Compute::BufferId& out) -> bool {
        auto id = b.allocate(elems * sizeof(float));
        if (!id)
            return false;
        out = *id;
        return true;
    };
    const std::size_t B = c.blockSize;
    const std::size_t nGroups = c.hiddenDim / c.convGroupSize;
    const std::size_t convDynDim = 2ULL * c.convKernelSize * nGroups;
    const std::size_t draftRows = B - 1;
    if (!allocF32(B * c.hiddenDim, drafter->m_bufX)
        || !allocF32(B * c.hiddenDim, drafter->m_bufNorm)
        || !allocF32(B * convDynDim, drafter->m_bufConvDyn)
        || !allocF32(B * c.hiddenDim, drafter->m_bufConvOut)
        || !allocF32(B * qDim, drafter->m_bufQ)
        || !allocF32(B * kvDim, drafter->m_bufK)
        || !allocF32(B * kvDim, drafter->m_bufV)
        || !allocF32(B * qDim, drafter->m_bufAttnOut)
        || !allocF32(B * c.hiddenDim, drafter->m_bufProjOut)
        || !allocF32(B * c.ffnDim, drafter->m_bufFfnGate)
        || !allocF32(B * c.ffnDim, drafter->m_bufFfnUp)
        || !allocF32(draftRows * c.selectorRank, drafter->m_bufSelGate)
        || !allocF32(draftRows * drafter->m_selectorPred.rows, drafter->m_bufLogits)
        || !allocF32(drafter->m_selectorPred.rows, drafter->m_bufSlotLogits)
        || !allocF32(256, drafter->m_bufTopKVals)
        || !allocF32(draftRows * c.hiddenDim, drafter->m_bufDraftHidden)) {
        return std::unexpected(dflashError("Failed to allocate DFlash2 scratch buffers", "alloc_failed"));
    }
    auto topKIds = b.allocate(256 * sizeof(std::uint32_t));
    if (!topKIds)
        return std::unexpected(dflashError("Failed to allocate DFlash2 topK ID buffer", "alloc_failed"));
    drafter->m_bufTopKIds = *topKIds;
    return drafter;
}

std::expected<void, APIError> DFlash2Drafter::matMat(
    Compute::BufferId dst,
    const DeviceWeight& w,
    Compute::BufferId mat,
    std::size_t batch) const noexcept
{
    return matMatRaw(dst, w.id, w.type, w.rows, w.cols, mat, batch);
}

std::expected<void, APIError> DFlash2Drafter::matMatRaw(
    Compute::BufferId dst,
    Compute::BufferId weightId,
    Gguf::TensorType type,
    std::size_t rows,
    std::size_t cols,
    Compute::BufferId mat,
    std::size_t batch) const noexcept
{
    std::expected<void, Compute::ErrorCode> res;
    if (batch == 1) {
        switch (type) {
        case Gguf::TensorType::F32:
            res = m_backend->matVecF32(dst, weightId, mat, rows, cols);
            break;
        case Gguf::TensorType::F16:
            res = m_backend->matVecF16(dst, weightId, mat, rows, cols);
            break;
        case Gguf::TensorType::Q8_0:
            res = m_backend->matVecQ80(dst, weightId, mat, rows, cols);
            break;
        case Gguf::TensorType::Q4_K:
            res = m_backend->matVecQ4K(dst, weightId, mat, rows, cols);
            break;
        case Gguf::TensorType::Q5_K:
            res = m_backend->matVecQ5K(dst, weightId, mat, rows, cols);
            break;
        case Gguf::TensorType::Q6_K:
            res = m_backend->matVecQ6K(dst, weightId, mat, rows, cols);
            break;
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q8_K:
        case Gguf::TensorType::IQ4_NL:
        case Gguf::TensorType::IQ4_XS:
        case Gguf::TensorType::BF16:
            return std::unexpected(dflashError("Unsupported DFlash2 matVec type", "unsupported_type"));
        }
    } else {
        switch (type) {
        case Gguf::TensorType::F32:
            res = m_backend->matMatF32(dst, weightId, mat, rows, cols, batch);
            break;
        case Gguf::TensorType::F16:
            res = m_backend->matMatF16(dst, weightId, mat, rows, cols, batch);
            break;
        case Gguf::TensorType::Q8_0:
            res = m_backend->matMatQ80(dst, weightId, mat, rows, cols, batch);
            break;
        case Gguf::TensorType::Q4_K:
            res = m_backend->matMatQ4K(dst, weightId, mat, rows, cols, batch);
            break;
        case Gguf::TensorType::Q5_K:
            res = m_backend->matMatQ5K(dst, weightId, mat, rows, cols, batch);
            break;
        case Gguf::TensorType::Q6_K:
            res = m_backend->matMatQ6K(dst, weightId, mat, rows, cols, batch);
            break;
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q8_K:
        case Gguf::TensorType::IQ4_NL:
        case Gguf::TensorType::IQ4_XS:
        case Gguf::TensorType::BF16:
            return std::unexpected(dflashError("Unsupported DFlash2 matMat type", "unsupported_type"));
        }
    }
    if (!res)
        return std::unexpected(dflashError(std::string(Compute::describeError(res.error())), "mat_failed"));
    return { };
}

std::expected<void, APIError> DFlash2Drafter::ensureInjectScratch(std::size_t batch) noexcept
{
    if (batch <= m_injectCap)
        return { };
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    freeBuf(*m_backend, m_bufInjG);
    freeBuf(*m_backend, m_bufInjK);
    freeBuf(*m_backend, m_bufInjV);
    auto g = m_backend->allocate(batch * m_config.hiddenDim * sizeof(float));
    auto k = m_backend->allocate(batch * kvDim * sizeof(float));
    auto v = m_backend->allocate(batch * kvDim * sizeof(float));
    if (!g || !k || !v) {
        if (g)
            (void)m_backend->free(*g);
        if (k)
            (void)m_backend->free(*k);
        if (v)
            (void)m_backend->free(*v);
        m_injectCap = 0;
        return std::unexpected(dflashError("Failed to allocate DFlash2 inject scratch", "alloc_failed"));
    }
    m_bufInjG = *g;
    m_bufInjK = *k;
    m_bufInjV = *v;
    m_injectCap = batch;
    return { };
}

std::expected<void, APIError> DFlash2Drafter::ensureKvSpace(std::size_t incoming) noexcept
{
    if (m_kvLen + incoming + m_config.blockSize <= m_kvCap)
        return { };
    const std::size_t maxKeep = (m_kvCap > incoming + m_config.blockSize) ? (m_kvCap - incoming - m_config.blockSize) : 0;
    const std::size_t keep = std::min({ m_kvLen, m_kvCap / 2, maxKeep });
    const std::size_t drop = m_kvLen - keep;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t rowBytes = Compute::kvCacheRowBytes(Compute::KvCacheType::F16, kvDim);
    // Avoid overlapping self-copy (undefined in OpenCL 1.2 clEnqueueCopyBuffer) via host staging.
    const std::size_t totalBytes = m_kvLen * rowBytes;
    const std::size_t keepBytes = keep * rowBytes;
    const std::size_t dropBytes = drop * rowBytes;
    std::vector<std::byte> stage(totalBytes);
    for (auto& l : m_layers) {
        if (keep > 0) {
            if (!m_backend->download(l.kCache, stage)
                || !m_backend->upload(l.kCache, std::span<const std::byte>(stage.data() + dropBytes, keepBytes))) {
                return std::unexpected(dflashError("DFlash2 KV compact K failed", "kv_compact_failed"));
            }
            if (!m_backend->download(l.vCache, stage)
                || !m_backend->upload(l.vCache, std::span<const std::byte>(stage.data() + dropBytes, keepBytes))) {
                return std::unexpected(dflashError("DFlash2 KV compact V failed", "kv_compact_failed"));
            }
        }
    }
    m_kvLen = keep;
    m_kvStartPos += drop;
    return { };
}

std::expected<void, APIError> DFlash2Drafter::injectTargetFeatures(
    Compute::BufferId concatFeaturesDev,
    std::size_t count,
    std::size_t startPos) noexcept
{
    if (count == 0)
        return { };
    if (count >= m_kvCap) {
        m_kvLen = 0;
        m_kvStartPos = startPos;
        return { };
    }
    if (auto ok = ensureKvSpace(count); !ok)
        return std::unexpected(ok.error());
    if (auto ok = ensureInjectScratch(count); !ok)
        return std::unexpected(ok.error());

    const DFlash2Config& c = m_config;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    if (auto ok = matMat(m_bufInjG, m_fc, concatFeaturesDev, count); !ok)
        return std::unexpected(ok.error());
    if (auto ok = m_backend->rmsNormBatch(m_bufInjG, m_bufInjG, m_encOutputNorm, c.hiddenDim, count, c.rmsEps); !ok)
        return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));

    for (auto& l : m_layers) {
        if (auto ok = matMat(m_bufInjK, l.attnK, m_bufInjG, count); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(m_bufInjV, l.attnV, m_bufInjG, count); !ok)
            return std::unexpected(ok.error());
        // Rotate injected keys using their true absolute sequence positions (REQ-021-01),
        // then append into the compacted physical KV cache starting at `m_kvLen`.
        if (auto ok = m_backend->headRmsNormRope(
                m_bufInjK, m_bufInjK, l.attnKNorm,
                c.numKVHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, count, c.rmsEps);
            !ok) {
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        }
        if (auto ok = m_backend->kvCacheAppendBatch(
                l.kCache, l.vCache, m_bufInjK, m_bufInjV, m_kvLen, kvDim, count, Compute::KvCacheType::F16);
            !ok) {
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        }
    }
    m_kvLen += count;
    return { };
}

std::expected<std::vector<std::uint32_t>, APIError> DFlash2Drafter::draftBlock(
    std::uint32_t anchorToken,
    std::size_t absPos,
    const DFlash2TokEmbdView& tokEmbd,
    Compute::BufferId lmHeadId,
    Gguf::TensorType lmHeadType,
    std::size_t vocabSize,
    double pMin,
    std::size_t maxDrafts)
{
    const DFlash2Config& c = m_config;
    const std::size_t kvDim = static_cast<std::size_t>(c.numKVHeads) * c.headDim;
    const std::size_t B = c.blockSize;
    const std::size_t nDraft = std::min<std::size_t>(maxDrafts, B - 1);
    if (nDraft == 0 || m_kvLen + B > m_kvCap)
        return std::vector<std::uint32_t> { };

    if (anchorToken >= tokEmbd.vocabSize || c.maskTokenId >= tokEmbd.vocabSize)
        return std::unexpected(dflashError("DFlash2 token ID out of range", "invalid_token"));

    // Build input embedding block: [anchorToken, maskToken, ..., maskToken].
    std::vector<float> embHost(B * c.hiddenDim);
    if (!dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(anchorToken) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, embHost.data()))
        return std::unexpected(dflashError("Unsupported target token_embd format", "unsupported_type"));
    std::vector<float> maskEmb(c.hiddenDim);
    if (!dequantizeRowDflash(tokEmbd.data + static_cast<std::size_t>(c.maskTokenId) * tokEmbd.rowBytes, tokEmbd.type, c.hiddenDim, maskEmb.data()))
        return std::unexpected(dflashError("Unsupported target mask embedding format", "unsupported_type"));
    for (std::size_t t = 1; t < B; ++t)
        std::memcpy(embHost.data() + t * c.hiddenDim, maskEmb.data(), c.hiddenDim * sizeof(float));

    if (!m_backend->upload(m_bufX, std::as_bytes(std::span(embHost))))
        return std::unexpected(dflashError("Failed to upload DFlash2 block embeddings", "upload_failed"));

    const float attnScale = 1.0F / std::sqrt(static_cast<float>(c.headDim));
    for (auto& l : m_layers) {
        if (auto ok = m_backend->rmsNormBatch(m_bufNorm, m_bufX, l.attnNorm, c.hiddenDim, B, c.rmsEps); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufConvDyn, l.attnConvProj, m_bufNorm, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->dflash2DynamicConv(m_bufConvOut, m_bufNorm, m_bufConvDyn, l.attnConvBase, c.hiddenDim, B, c.convKernelSize, c.convGroupSize, 0); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufQ, l.attnQ, m_bufConvOut, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(m_bufK, l.attnK, m_bufConvOut, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(m_bufV, l.attnV, m_bufConvOut, B); !ok)
            return std::unexpected(ok.error());
        // Rotate draft Q/K with true absolute position `absPos` while storing and attending
        // at physical KV offset `m_kvLen` so phases stay continuous after compaction (REQ-021-01).
        if (auto ok = m_backend->headRmsNormRope(m_bufQ, m_bufQ, l.attnQNorm, c.numQHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, B, c.rmsEps); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->headRmsNormRope(m_bufK, m_bufK, l.attnKNorm, c.numKVHeads, c.headDim, absPos, c.ropeFreqBase, c.ropeDim, B, c.rmsEps); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->kvCacheAppendBatch(l.kCache, l.vCache, m_bufK, m_bufV, m_kvLen, kvDim, B, Compute::KvCacheType::F16); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->gqaAttentionBatch(m_bufAttnOut, m_bufQ, l.kCache, l.vCache, c.numQHeads, c.numKVHeads, c.headDim, m_kvLen, B, attnScale, Compute::KvCacheType::F16); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufProjOut, l.attnOutput, m_bufAttnOut, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->dflash2DynamicConv(m_bufConvOut, m_bufProjOut, m_bufConvDyn, l.attnConvBase, c.hiddenDim, B, c.convKernelSize, c.convGroupSize, 1); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->add(m_bufX, m_bufX, m_bufConvOut, B * c.hiddenDim); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));

        if (auto ok = m_backend->rmsNormBatch(m_bufNorm, m_bufX, l.ffnNorm, c.hiddenDim, B, c.rmsEps); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufConvDyn, l.ffnConvProj, m_bufNorm, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->dflash2DynamicConv(m_bufConvOut, m_bufNorm, m_bufConvDyn, l.ffnConvBase, c.hiddenDim, B, c.convKernelSize, c.convGroupSize, 0); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufFfnGate, l.ffnGate, m_bufConvOut, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = matMat(m_bufFfnUp, l.ffnUp, m_bufConvOut, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, B * c.ffnDim); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = matMat(m_bufProjOut, l.ffnDown, m_bufFfnGate, B); !ok)
            return std::unexpected(ok.error());
        if (auto ok = m_backend->dflash2DynamicConv(m_bufConvOut, m_bufProjOut, m_bufConvDyn, l.ffnConvBase, c.hiddenDim, B, c.convKernelSize, c.convGroupSize, 1); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->add(m_bufX, m_bufX, m_bufConvOut, B * c.hiddenDim); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
    }

    if (auto ok = m_backend->rmsNormBatch(m_bufX, m_bufX, m_outputNorm, c.hiddenDim, B, c.rmsEps); !ok)
        return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));

    // Batch lm_head and selector_hidden across all nDraft rows in one GPU dispatch each (REQ-021-01).
    const std::size_t topK = std::min<std::size_t>(c.selectorTopK, std::min<std::size_t>(vocabSize, 256));
    const std::size_t rank = c.selectorRank;
    if (auto ok = m_backend->copyFloatSlice(m_bufDraftHidden, m_bufX, c.hiddenDim, nDraft * c.hiddenDim); !ok)
        return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
    if (auto ok = matMatRaw(m_bufLogits, lmHeadId, lmHeadType, vocabSize, c.hiddenDim, m_bufDraftHidden, nDraft); !ok)
        return std::unexpected(ok.error());
    if (auto ok = matMat(m_bufSelGate, m_selectorHidden, m_bufDraftHidden, nDraft); !ok)
        return std::unexpected(ok.error());

    std::vector<float> gateHost(nDraft * rank);
    if (!m_backend->download(m_bufSelGate, std::as_writable_bytes(std::span(gateHost))))
        return std::unexpected(dflashError("Failed to read DFlash2 selector gates", "download_failed"));

    // Greedy low-rank selector lattice walk across draft slots 0..nDraft-1 (positions 1..nDraft).
    std::vector<std::uint32_t> drafts;
    drafts.reserve(nDraft);
    std::vector<float> topVals(topK);
    std::vector<std::uint32_t> topIds(topK);
    std::vector<float> predVec(rank);
    std::vector<float> succVec(rank);
    std::vector<float> scores(topK);
    std::uint32_t prevTok = anchorToken;

    for (std::size_t slot = 0; slot < nDraft; ++slot) {
        if (auto ok = m_backend->copyFloatSlice(m_bufSlotLogits, m_bufLogits, slot * vocabSize, vocabSize); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (auto ok = m_backend->topKSelect(m_bufTopKVals, m_bufTopKIds, m_bufSlotLogits, vocabSize, topK); !ok)
            return std::unexpected(dflashError(std::string(Compute::describeError(ok.error()))));
        if (!m_backend->download(m_bufTopKVals, std::as_writable_bytes(std::span(topVals)))
            || !m_backend->download(m_bufTopKIds, std::as_writable_bytes(std::span(topIds)))) {
            return std::unexpected(dflashError("Failed to read DFlash2 selector top-K outputs", "download_failed"));
        }
        if (prevTok >= m_selectorPred.rows)
            return std::unexpected(dflashError("DFlash2 predecessor token out of range", "invalid_token"));
        if (!dequantizeRowDflash(m_selectorPred.data + static_cast<std::size_t>(prevTok) * m_selectorPred.rowBytes, m_selectorPred.type, rank, predVec.data()))
            return std::unexpected(dflashError("Failed to dequantize selector_predecessor row", "unsupported_type"));
        const float* gateRow = gateHost.data() + slot * rank;
        for (std::size_t r = 0; r < rank; ++r)
            predVec[r] *= gateRow[r];

        std::size_t bestIdx = 0;
        float bestScore = -std::numeric_limits<float>::infinity();
        for (std::size_t k = 0; k < topK; ++k) {
            const std::uint32_t cid = topIds[k];
            if (cid >= m_selectorSucc.rows)
                continue;
            if (!dequantizeRowDflash(m_selectorSucc.data + static_cast<std::size_t>(cid) * m_selectorSucc.rowBytes, m_selectorSucc.type, rank, succVec.data()))
                return std::unexpected(dflashError("Failed to dequantize selector_successor row", "unsupported_type"));
            float pair = 0.0F;
            for (std::size_t r = 0; r < rank; ++r)
                pair += predVec[r] * succVec[r];
            scores[k] = topVals[k] * c.logitScale + pair;
            if (scores[k] > bestScore) {
                bestScore = scores[k];
                bestIdx = k;
            }
        }
        if (pMin > 0.0) {
            float sumExp = 0.0F;
            for (std::size_t k = 0; k < topK; ++k)
                sumExp += std::exp(scores[k] - bestScore);
            if (sumExp > 0.0F && (1.0F / sumExp) < static_cast<float>(pMin))
                break;
        }
        prevTok = topIds[bestIdx];
        drafts.push_back(prevTok);
    }
    return drafts;
}

} // namespace Herald
