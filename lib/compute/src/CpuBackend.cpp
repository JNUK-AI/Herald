// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-001, COMP-002, COMP-003, COMP-005.
#include "compute/CpuBackend.hpp"
#include "compute/HostQuant.hpp"

#include "amd/zen3/Zen3Kernels.hpp"
#include "amd/zen3/qwen/qwen35/Zen3Qwen35Kernels.hpp"
#include "generic/CoreKernels.hpp"
#include "generic/QuantKernels.hpp"
#include "generic/qwen/qwen35/Qwen35Kernels.hpp"
#include "gguf/Quant.hpp"
#include "gguf/Types.hpp"
#include "x86_64/generic/ThreadPool.hpp"
#include "x86_64/generic/X8664Kernels.hpp"
#include "x86_64/generic/qwen/qwen35/X8664Qwen35Kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace Compute {

namespace {

    /// @brief Overflow-checked multiplication of two `std::size_t` values.
    /// @param[in] lhs First factor.
    /// @param[in] rhs Second factor.
    /// @return Product on success, or `std::nullopt` on overflow.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::size_t> checkedMul(std::size_t lhs, std::size_t rhs) noexcept
    {
        if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
            return std::nullopt;
        return lhs * rhs;
    }

    /// @brief Overflow-checked byte count for `count` floats.
    /// @param[in] count Number of `float` elements.
    /// @return Byte count, or `std::nullopt` on overflow.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::size_t> floatBytes(std::size_t count) noexcept
    {
        return checkedMul(count, sizeof(float));
    }

    /// @brief Validates whether `headDim` satisfies block alignment for `kvType` (`REQ-009`, `COMP-003`).
    /// @param[in] kvType Active KV cache storage format.
    /// @param[in] headDim Per-head scalar dimension.
    /// @return `true` when every head starts on a valid block boundary.
    /// @throws None (noexcept).
    [[nodiscard]] bool isHeadDimAlignedForKv(KvCacheType kvType, std::size_t headDim) noexcept
    {
        if (headDim == 0)
            return false;
        switch (kvType) {
        case KvCacheType::F32:
        case KvCacheType::F16:
            return true;
        case KvCacheType::Q8_0:
        case KvCacheType::Q4_0:
            return (headDim % 32) == 0;
        }
        return false;
    }

    /// @brief Encodes one `float32` KV vector row into `dst` according to `kvType` (`REQ-009`, `COMP-003`).
    /// @param[out] dst Destination encoded row buffer (size `kvCacheRowBytes(kvType, kvDim)`).
    /// @param[in] src Source `float32` pointer (`kvDim` elements).
    /// @param[in] kvDim Number of scalar elements in the row.
    /// @param[in] kvType Target storage format (`F16`, `Q8_0`, or `Q4_0`).
    /// @throws None (noexcept).
    void encodeKvRow(std::byte* dst, const float* src, std::size_t kvDim, KvCacheType kvType) noexcept
    {
        switch (kvType) {
        case KvCacheType::F32:
            std::memcpy(dst, src, kvDim * sizeof(float));
            break;
        case KvCacheType::F16:
            for (std::size_t i = 0; i < kvDim; ++i) {
                const std::uint16_t h = Gguf::float32ToFp16(src[i]);
                std::memcpy(dst + i * sizeof(std::uint16_t), &h, sizeof(h));
            }
            break;
        case KvCacheType::Q8_0:
            for (std::size_t i = 0; i < kvDim; i += 32) {
                Gguf::BlockQ80 blk;
                Gguf::quantizeQ80(std::span<const float, 32>(src + i, 32), blk);
                std::memcpy(dst + (i / 32) * Gguf::q80BlockBytes, &blk, sizeof(blk));
            }
            break;
        case KvCacheType::Q4_0:
            for (std::size_t i = 0; i < kvDim; i += 32) {
                Gguf::BlockQ40 blk;
                Gguf::quantizeQ40(std::span<const float, 32>(src + i, 32), blk);
                std::memcpy(dst + (i / 32) * Gguf::q40BlockBytes, &blk, sizeof(blk));
            }
            break;
        }
    }

    /// @brief Decodes one KV head slice from `src` into `dst` floats (`REQ-009`, `COMP-003`).
    /// @param[out] dst Output buffer receiving `headDim` decoded floats.
    /// @param[in] src Pointer to the start of the encoded head row inside the KV cache.
    /// @param[in] headDim Per-head scalar dimension.
    /// @param[in] kvType Active KV cache storage format (`F16`, `Q8_0`, or `Q4_0`).
    /// @throws None (noexcept).
    void decodeKvHead(float* dst, const std::byte* src, std::size_t headDim, KvCacheType kvType) noexcept
    {
        switch (kvType) {
        case KvCacheType::F32:
            std::memcpy(dst, src, headDim * sizeof(float));
            break;
        case KvCacheType::F16:
            for (std::size_t i = 0; i < headDim; ++i) {
                std::uint16_t h = 0;
                std::memcpy(&h, src + i * sizeof(std::uint16_t), sizeof(h));
                dst[i] = Gguf::fp16ToFloat32(h);
            }
            break;
        case KvCacheType::Q8_0:
            for (std::size_t i = 0; i < headDim; i += 32) {
                Gguf::BlockQ80 blk;
                std::memcpy(&blk, src + (i / 32) * Gguf::q80BlockBytes, sizeof(blk));
                Gguf::dequantizeQ80(blk, std::span<float, 32>(dst + i, 32));
            }
            break;
        case KvCacheType::Q4_0:
            for (std::size_t i = 0; i < headDim; i += 32) {
                Gguf::BlockQ40 blk;
                std::memcpy(&blk, src + (i / 32) * Gguf::q40BlockBytes, sizeof(blk));
                Gguf::dequantizeQ40(blk, std::span<float, 32>(dst + i, 32));
            }
            break;
        }
    }

    /// @brief Online-softmax GQA for one query head against a quantized KV cache (`REQ-009`, `COMP-003`).
    /// @param[out] outHead Output slice (`headDim` floats).
    /// @param[in] qHead Query slice (`headDim` floats).
    /// @param[in] kCache Base byte pointer to key cache.
    /// @param[in] vCache Base byte pointer to value cache.
    /// @param[in] kvHead KV head index mapped from the query head.
    /// @param[in] headDim Per-head scalar dimension.
    /// @param[in] rowBytes Encoded byte stride between consecutive sequence positions.
    /// @param[in] headBytes Encoded byte stride of a single head.
    /// @param[in] seqLen Number of causal positions `[0, seqLen)` to attend.
    /// @param[in] scale Attention dot-product scaling factor.
    /// @param[in] kvType Active KV cache storage format.
    /// @param[in,out] scratch Scratch buffer holding at least `2 * headDim` floats (K and V decode).
    /// @throws None (noexcept).
    void runGqaHeadQuant(
        float* outHead,
        const float* qHead,
        const std::byte* kCache,
        const std::byte* vCache,
        std::size_t kvHead,
        std::size_t headDim,
        std::size_t rowBytes,
        std::size_t headBytes,
        std::size_t seqLen,
        float scale,
        KvCacheType kvType,
        float* scratch) noexcept
    {
        float* kBuf = scratch;
        float* vBuf = scratch + headDim;
        for (std::size_t d = 0; d < headDim; ++d)
            outHead[d] = 0.0F;

        float runningMax = -std::numeric_limits<float>::infinity();
        float runningSum = 0.0F;
        const std::size_t kvHeadOffset = kvHead * headBytes;

        for (std::size_t t = 0; t < seqLen; ++t) {
            const std::size_t off = t * rowBytes + kvHeadOffset;
            decodeKvHead(kBuf, kCache + off, headDim, kvType);
            float dot = 0.0F;
            for (std::size_t d = 0; d < headDim; ++d)
                dot += qHead[d] * kBuf[d];
            const float score = dot * scale;

            const float newMax = std::max(runningMax, score);
            const float alpha = std::isinf(runningMax) ? 0.0F : std::exp(runningMax - newMax);
            const float beta = std::exp(score - newMax);
            runningSum = runningSum * alpha + beta;
            runningMax = newMax;

            decodeKvHead(vBuf, vCache + off, headDim, kvType);
            for (std::size_t d = 0; d < headDim; ++d)
                outHead[d] = outHead[d] * alpha + beta * vBuf[d];
        }

        const float invSum = (runningSum > 0.0F) ? (1.0F / runningSum) : 0.0F;
        for (std::size_t d = 0; d < headDim; ++d)
            outHead[d] *= invSum;
    }

    /// @brief Reads a `float` safely via `std::memcpy` from a byte buffer.
    /// @param[in] buf Backing byte vector.
    /// @param[in] index Float element index (caller verified bounds).
    /// @return Decoded `float`.
    /// @throws None (noexcept).
    [[nodiscard]] float readFloat(const std::vector<std::byte>& buf, std::size_t index) noexcept
    {
        float value = 0.0F;
        std::memcpy(&value, buf.data() + index * sizeof(float), sizeof(float));
        return value;
    }

    /// @brief Writes a `float` safely via `std::memcpy` into a byte buffer.
    /// @param[in,out] buf Backing byte vector.
    /// @param[in] index Float element index (caller verified bounds).
    /// @param[in] value Value to store.
    /// @throws None (noexcept).
    void writeFloat(std::vector<std::byte>& buf, std::size_t index, float value) noexcept
    {
        std::memcpy(buf.data() + index * sizeof(float), &value, sizeof(float));
    }

    /// @brief Writes a `uint32_t` safely via `std::memcpy` into a byte buffer.
    /// @param[in,out] buf Backing byte vector.
    /// @param[in] index Element index (caller verified bounds).
    /// @param[in] value Value to store.
    /// @throws None (noexcept).
    void writeU32(std::vector<std::byte>& buf, std::size_t index, std::uint32_t value) noexcept
    {
        std::memcpy(buf.data() + index * sizeof(std::uint32_t), &value, sizeof(std::uint32_t));
    }

    /// @brief Reads a `uint32_t` safely via `std::memcpy` from a byte buffer.
    /// @param[in] buf Backing byte vector.
    /// @param[in] index Element index (caller verified bounds).
    /// @return Decoded `uint32_t`.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint32_t readU32(const std::vector<std::byte>& buf, std::size_t index) noexcept
    {
        std::uint32_t value = 0;
        std::memcpy(&value, buf.data() + index * sizeof(std::uint32_t), sizeof(std::uint32_t));
        return value;
    }

} // namespace

CpuBackend::CpuBackend(CpuOptions options)
{
    if (options.profile == KernelProfile::Generic || options.profileOverride == "generic") {
        m_tier = CpuKernelTier::Generic;
    } else if (options.profileOverride == "x86_64/generic") {
        m_tier = Kernels::X8664::isAvailable() ? CpuKernelTier::X8664Generic : CpuKernelTier::Generic;
    } else if (options.profileOverride == "amd/zen3") {
        if (Kernels::Amd::Zen3::isAvailable())
            m_tier = CpuKernelTier::AmdZen3;
        else if (Kernels::X8664::isAvailable())
            m_tier = CpuKernelTier::X8664Generic;
        else
            m_tier = CpuKernelTier::Generic;
    } else if (Kernels::Amd::Zen3::isAvailable()) {
        m_tier = CpuKernelTier::AmdZen3;
    } else if (Kernels::X8664::isAvailable()) {
        m_tier = CpuKernelTier::X8664Generic;
    } else {
        m_tier = CpuKernelTier::Generic;
    }

    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        m_pool = std::make_unique<Kernels::X8664::ThreadPool>(options.numThreads);
        m_info = BackendInfo {
            .kind = BackendKind::CpuReference,
            .name = "cpu-amd-zen3",
            .deviceName = "AMD Zen 3 (AVX2 + FMA3 + F16C)",
            .kernelProfile = "amd/zen3"
        };
        break;
    case CpuKernelTier::X8664Generic:
        m_pool = std::make_unique<Kernels::X8664::ThreadPool>(options.numThreads);
        m_info = BackendInfo {
            .kind = BackendKind::CpuReference,
            .name = "cpu-x86_64-generic",
            .deviceName = "x86-64 Generic Baseline (SSE2)",
            .kernelProfile = "x86_64/generic"
        };
        break;
    case CpuKernelTier::Generic:
        m_info = BackendInfo {
            .kind = BackendKind::CpuReference,
            .name = "cpu-generic",
            .deviceName = "ISO C++23 Portable CPU Reference",
            .kernelProfile = "generic"
        };
        break;
    }
}

CpuBackend::~CpuBackend() noexcept = default;

std::expected<std::vector<std::byte>*, ErrorCode> CpuBackend::requireMutable(
    BufferId id,
    std::size_t requiredBytes) noexcept
{
    if (id == invalidBufferId)
        return std::unexpected(ErrorCode::InvalidBuffer);
    const auto it = m_buffers.find(id.value);
    if (it == m_buffers.end())
        return std::unexpected(ErrorCode::InvalidBuffer);
    if (it->second.size() < requiredBytes)
        return std::unexpected(ErrorCode::OutOfBounds);
    return &it->second;
}

std::expected<const std::vector<std::byte>*, ErrorCode> CpuBackend::requireConst(
    BufferId id,
    std::size_t requiredBytes) const noexcept
{
    if (id == invalidBufferId)
        return std::unexpected(ErrorCode::InvalidBuffer);
    const auto it = m_buffers.find(id.value);
    if (it == m_buffers.end())
        return std::unexpected(ErrorCode::InvalidBuffer);
    if (it->second.size() < requiredBytes)
        return std::unexpected(ErrorCode::OutOfBounds);
    return &it->second;
}

std::expected<BufferId, ErrorCode> CpuBackend::allocate(std::size_t byteSize)
{
    if (byteSize == 0)
        return std::unexpected(ErrorCode::InvalidSize);
    const std::uint64_t id = m_nextId++;
    m_buffers.emplace(id, std::vector<std::byte>(byteSize, std::byte { 0 }));
    return BufferId { id };
}

std::expected<void, ErrorCode> CpuBackend::free(BufferId id) noexcept
{
    if (id == invalidBufferId)
        return std::unexpected(ErrorCode::InvalidBuffer);
    const auto erased = m_buffers.erase(id.value);
    if (erased == 0)
        return std::unexpected(ErrorCode::InvalidBuffer);
    return { };
}

std::expected<std::size_t, ErrorCode> CpuBackend::bufferSize(BufferId id) const noexcept
{
    if (id == invalidBufferId)
        return std::unexpected(ErrorCode::InvalidBuffer);
    const auto it = m_buffers.find(id.value);
    if (it == m_buffers.end())
        return std::unexpected(ErrorCode::InvalidBuffer);
    return it->second.size();
}

std::expected<void, ErrorCode> CpuBackend::upload(
    BufferId dst,
    std::span<const std::byte> src,
    std::size_t dstOffset) noexcept
{
    if (src.size() > std::numeric_limits<std::size_t>::max() - dstOffset)
        return std::unexpected(ErrorCode::OutOfBounds);
    auto dstBuf = requireMutable(dst, dstOffset + src.size());
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!src.empty())
        std::memcpy((*dstBuf)->data() + dstOffset, src.data(), src.size());
    return { };
}

std::expected<void, ErrorCode> CpuBackend::download(
    BufferId src,
    std::span<std::byte> dst,
    std::size_t srcOffset) const noexcept
{
    if (dst.size() > std::numeric_limits<std::size_t>::max() - srcOffset)
        return std::unexpected(ErrorCode::OutOfBounds);
    auto srcBuf = requireConst(src, srcOffset + dst.size());
    if (!srcBuf)
        return std::unexpected(srcBuf.error());
    if (!dst.empty())
        std::memcpy(dst.data(), (*srcBuf)->data() + srcOffset, dst.size());
    return { };
}

std::expected<void, ErrorCode> CpuBackend::add(
    BufferId dst,
    BufferId a,
    BufferId b,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dstBuf = requireMutable(dst, *bytes);
    auto aBuf = requireConst(a, *bytes);
    auto bBuf = requireConst(b, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!aBuf)
        return std::unexpected(aBuf.error());
    if (!bBuf)
        return std::unexpected(bBuf.error());
    Kernels::Generic::add(**dstBuf, **aBuf, **bBuf, count);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::rmsNorm(
    BufferId dst,
    BufferId x,
    BufferId weight,
    std::size_t count,
    float eps) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dstBuf = requireMutable(dst, *bytes);
    auto xBuf = requireConst(x, *bytes);
    auto wBuf = requireConst(weight, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::rmsNorm(**dstBuf, **xBuf, **wBuf, count, eps);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::rmsNorm(**dstBuf, **xBuf, **wBuf, count, eps);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::rmsNorm(**dstBuf, **xBuf, **wBuf, count, eps);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::siluMul(
    BufferId dst,
    BufferId gate,
    BufferId up,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dstBuf = requireMutable(dst, *bytes);
    auto gBuf = requireConst(gate, *bytes);
    auto uBuf = requireConst(up, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());
    if (!uBuf)
        return std::unexpected(uBuf.error());
    Kernels::Generic::siluMul(**dstBuf, **gBuf, **uBuf, count);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::softmax(
    BufferId dst,
    BufferId x,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dstBuf = requireMutable(dst, *bytes);
    auto xBuf = requireConst(x, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    Kernels::Generic::softmax(**dstBuf, **xBuf, count);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::rope(
    BufferId dst,
    BufferId src,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t position,
    float thetaBase,
    std::size_t rotaryDim) noexcept
{
    if (rotaryDim == 0)
        rotaryDim = headDim;
    if (numHeads == 0 || headDim == 0 || rotaryDim > headDim || (rotaryDim % 2) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(thetaBase > 0.0F) || !std::isfinite(thetaBase))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto total = checkedMul(numHeads, headDim);
    if (!total)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto bytes = floatBytes(*total);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dstBuf = requireMutable(dst, *bytes);
    auto srcBuf = requireConst(src, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!srcBuf)
        return std::unexpected(srcBuf.error());
    Kernels::Generic::rope(**dstBuf, **srcBuf, numHeads, headDim, position, thetaBase, rotaryDim);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matVecF32(
    BufferId dst,
    BufferId weights,
    BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto matElems = checkedMul(rows, cols);
    if (!matElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = floatBytes(*matElems);
    const auto vBytes = floatBytes(cols);
    const auto dBytes = floatBytes(rows);
    if (!wBytes || !vBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(weights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matVecF32(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matVecF32(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matVecF32(**dBuf, **wBuf, **vBuf, rows, cols);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matVecQ4K(
    BufferId dst,
    BufferId q4kWeights,
    BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    if (!totalBlocks)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q4KBlockBytes);
    const auto vBytes = floatBytes(cols);
    const auto dBytes = floatBytes(rows);
    if (!wBytes || !vBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(q4kWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matVecQ4K(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matVecQ4K(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matVecQ4K(**dBuf, **wBuf, **vBuf, rows, cols);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matVecQ5K(
    BufferId dst,
    BufferId q5kWeights,
    BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    if (!totalBlocks)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q5KBlockBytes);
    const auto vBytes = floatBytes(cols);
    const auto dBytes = floatBytes(rows);
    if (!wBytes || !vBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(q5kWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matVecQ5K(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matVecQ5K(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matVecQ5K(**dBuf, **wBuf, **vBuf, rows, cols);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matVecQ6K(
    BufferId dst,
    BufferId q6kWeights,
    BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    if (!totalBlocks)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q6KBlockBytes);
    const auto vBytes = floatBytes(cols);
    const auto dBytes = floatBytes(rows);
    if (!wBytes || !vBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(q6kWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matVecQ6K(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matVecQ6K(*m_pool, **dBuf, **wBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matVecQ6K(**dBuf, **wBuf, **vBuf, rows, cols);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::gatedDeltaNetStep(
    BufferId out,
    BufferId stateBuf,
    BufferId q,
    BufferId k,
    BufferId v,
    BufferId decay,
    BufferId beta,
    std::size_t numHeads,
    std::size_t headDim) noexcept
{
    if (numHeads == 0 || headDim == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto vecElems = checkedMul(numHeads, headDim);
    const auto stateElems = vecElems ? checkedMul(*vecElems, headDim) : std::nullopt;
    if (!vecElems || !stateElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto vBytes = floatBytes(*vecElems);
    const auto sBytes = floatBytes(*stateElems);
    const auto hBytes = floatBytes(numHeads);
    if (!vBytes || !sBytes || !hBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto outBuf = requireMutable(out, *vBytes);
    auto stBuf = requireMutable(stateBuf, *sBytes);
    auto qBuf = requireConst(q, *vBytes);
    auto kBuf = requireConst(k, *vBytes);
    auto vBuf = requireConst(v, *vBytes);
    auto dBuf = requireConst(decay, *hBytes);
    auto bBuf = requireConst(beta, *hBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!stBuf)
        return std::unexpected(stBuf.error());
    if (!qBuf)
        return std::unexpected(qBuf.error());
    if (!kBuf)
        return std::unexpected(kBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!bBuf)
        return std::unexpected(bBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::Qwen35::gatedDeltaNetStep(*m_pool, **outBuf, **stBuf, **qBuf, **kBuf, **vBuf, **dBuf, **bBuf, numHeads, headDim);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::Qwen35::gatedDeltaNetStep(*m_pool, **outBuf, **stBuf, **qBuf, **kBuf, **vBuf, **dBuf, **bBuf, numHeads, headDim);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::Qwen35::gatedDeltaNetStep(**outBuf, **stBuf, **qBuf, **kBuf, **vBuf, **dBuf, **bBuf, numHeads, headDim);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::gqaAttention(
    BufferId out,
    BufferId q,
    BufferId kCache,
    BufferId vCache,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t seqLen,
    float scale,
    KvCacheType kvType)
{
    if (numQHeads == 0 || numKVHeads == 0 || headDim == 0 || seqLen == 0 || (numQHeads % numKVHeads) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!isHeadDimAlignedForKv(kvType, headDim))
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(scale > 0.0F) || !std::isfinite(scale))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto qElems = checkedMul(numQHeads, headDim);
    const auto kvDim = checkedMul(numKVHeads, headDim);
    const auto qBytes = qElems ? floatBytes(*qElems) : std::nullopt;
    const std::size_t rowBytes = kvDim ? kvCacheRowBytes(kvType, *kvDim) : 0;
    const std::size_t headBytes = kvCacheRowBytes(kvType, headDim);
    const auto cBytes = (rowBytes > 0) ? checkedMul(seqLen, rowBytes) : std::nullopt;
    if (!qBytes || !cBytes || headBytes == 0)
        return std::unexpected(ErrorCode::InvalidSize);
    auto outBuf = requireMutable(out, *qBytes);
    auto qBuf = requireConst(q, *qBytes);
    auto kBuf = requireConst(kCache, *cBytes);
    auto vBuf = requireConst(vCache, *cBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!qBuf)
        return std::unexpected(qBuf.error());
    if (!kBuf)
        return std::unexpected(kBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    if (kvType != KvCacheType::F32) {
        const std::size_t groupSize = numQHeads / numKVHeads;
        auto* outPtr = reinterpret_cast<float*>((**outBuf).data());
        const auto* qPtr = reinterpret_cast<const float*>((**qBuf).data());
        const std::byte* kPtr = (**kBuf).data();
        const std::byte* vPtr = (**vBuf).data();
        auto runHead = [&](std::size_t h) {
            std::vector<float> scratch(headDim * 2);
            runGqaHeadQuant(
                outPtr + h * headDim,
                qPtr + h * headDim,
                kPtr,
                vPtr,
                h / groupSize,
                headDim,
                rowBytes,
                headBytes,
                seqLen,
                scale,
                kvType,
                scratch.data());
        };
        if (m_pool && numQHeads > 1) {
            struct GqaQuantCtx {
                float* outPtr;
                const float* qPtr;
                const std::byte* kPtr;
                const std::byte* vPtr;
                std::size_t groupSize;
                std::size_t headDim;
                std::size_t rowBytes;
                std::size_t headBytes;
                std::size_t seqLen;
                float scale;
                KvCacheType kvType;
            } ctx { outPtr, qPtr, kPtr, vPtr, groupSize, headDim, rowBytes, headBytes, seqLen, scale, kvType };
            m_pool->parallelFor(
                numQHeads,
                2,
                [](std::size_t begin, std::size_t end, void* raw) noexcept {
                    const auto* c = static_cast<const GqaQuantCtx*>(raw);
                    std::vector<float> scratch(c->headDim * 2);
                    for (std::size_t h = begin; h < end; ++h) {
                        runGqaHeadQuant(
                            c->outPtr + h * c->headDim,
                            c->qPtr + h * c->headDim,
                            c->kPtr,
                            c->vPtr,
                            h / c->groupSize,
                            c->headDim,
                            c->rowBytes,
                            c->headBytes,
                            c->seqLen,
                            c->scale,
                            c->kvType,
                            scratch.data());
                    }
                },
                &ctx);
        } else {
            for (std::size_t h = 0; h < numQHeads; ++h)
                runHead(h);
        }
        return { };
    }
    if (headDim <= 512) {
        switch (m_tier) {
        case CpuKernelTier::AmdZen3:
            Kernels::Amd::Zen3::gqaAttention(*m_pool, **outBuf, **qBuf, **kBuf, **vBuf, numQHeads, numKVHeads, headDim, seqLen, scale);
            return { };
        case CpuKernelTier::X8664Generic:
            Kernels::X8664::gqaAttention(*m_pool, **outBuf, **qBuf, **kBuf, **vBuf, numQHeads, numKVHeads, headDim, seqLen, scale);
            return { };
        case CpuKernelTier::Generic:
            break;
        }
    }
    Kernels::Generic::gqaAttention(**outBuf, **qBuf, **kBuf, **vBuf, numQHeads, numKVHeads, headDim, seqLen, scale);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::splitInterleaved(
    BufferId firstOut,
    BufferId secondOut,
    BufferId src,
    std::size_t numGroups,
    std::size_t halfWidth) noexcept
{
    if (numGroups == 0 || halfWidth == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto halfElems = checkedMul(numGroups, halfWidth);
    const auto srcElems = halfElems ? checkedMul(*halfElems, 2) : std::nullopt;
    if (!halfElems || !srcElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto hBytes = floatBytes(*halfElems);
    const auto sBytes = floatBytes(*srcElems);
    if (!hBytes || !sBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto fBuf = requireMutable(firstOut, *hBytes);
    auto sOutBuf = requireMutable(secondOut, *hBytes);
    auto inBuf = requireConst(src, *sBytes);
    if (!fBuf)
        return std::unexpected(fBuf.error());
    if (!sOutBuf)
        return std::unexpected(sOutBuf.error());
    if (!inBuf)
        return std::unexpected(inBuf.error());
    Kernels::Generic::Qwen35::splitInterleaved(**fBuf, **sOutBuf, **inBuf, numGroups, halfWidth);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::headRmsNorm(
    BufferId dst,
    BufferId src,
    BufferId weight,
    std::size_t numHeads,
    std::size_t headDim,
    float eps) noexcept
{
    if (numHeads == 0 || headDim == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto total = checkedMul(numHeads, headDim);
    if (!total)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto bytes = floatBytes(*total);
    const auto wBytes = floatBytes(headDim);
    if (!bytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *bytes);
    auto sBuf = requireConst(src, *bytes);
    auto wBuf = requireConst(weight, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    Kernels::Generic::Qwen35::headRmsNorm(**dBuf, **sBuf, **wBuf, numHeads, headDim, eps);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::sigmoidMul(
    BufferId dst,
    BufferId src,
    BufferId gate,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *bytes);
    auto sBuf = requireConst(src, *bytes);
    auto gBuf = requireConst(gate, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());
    Kernels::Generic::Qwen35::sigmoidMul(**dBuf, **sBuf, **gBuf, count);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::kvCacheAppend(
    BufferId kCache,
    BufferId vCache,
    BufferId kVec,
    BufferId vVec,
    std::size_t position,
    std::size_t kvDim,
    KvCacheType kvType) noexcept
{
    if (kvDim == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t rowBytes = kvCacheRowBytes(kvType, kvDim);
    if (rowBytes == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto posPlusOne = position < std::numeric_limits<std::size_t>::max() ? std::optional<std::size_t>(position + 1) : std::nullopt;
    const auto cBytes = posPlusOne ? checkedMul(*posPlusOne, rowBytes) : std::nullopt;
    const auto vBytes = floatBytes(kvDim);
    if (!cBytes || !vBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto kcBuf = requireMutable(kCache, *cBytes);
    auto vcBuf = requireMutable(vCache, *cBytes);
    auto kvBuf = requireConst(kVec, *vBytes);
    auto vvBuf = requireConst(vVec, *vBytes);
    if (!kcBuf)
        return std::unexpected(kcBuf.error());
    if (!vcBuf)
        return std::unexpected(vcBuf.error());
    if (!kvBuf)
        return std::unexpected(kvBuf.error());
    if (!vvBuf)
        return std::unexpected(vvBuf.error());
    if (kvType == KvCacheType::F32) {
        Kernels::Generic::kvCacheAppend(**kcBuf, **vcBuf, **kvBuf, **vvBuf, position, kvDim);
    } else {
        const std::size_t off = position * rowBytes;
        encodeKvRow((**kcBuf).data() + off, reinterpret_cast<const float*>((**kvBuf).data()), kvDim, kvType);
        encodeKvRow((**vcBuf).data() + off, reinterpret_cast<const float*>((**vvBuf).data()), kvDim, kvType);
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::causalConv1dSilu(
    BufferId dst,
    BufferId convState,
    BufferId input,
    BufferId weights,
    std::size_t convDim,
    std::size_t kernelSize) noexcept
{
    if (convDim == 0 || kernelSize < 2)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto stateElems = checkedMul(convDim, kernelSize - 1);
    const auto weightElems = checkedMul(convDim, kernelSize);
    if (!stateElems || !weightElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto dBytes = floatBytes(convDim);
    const auto sBytes = floatBytes(*stateElems);
    const auto wBytes = floatBytes(*weightElems);
    if (!dBytes || !sBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto sBuf = requireMutable(convState, *sBytes);
    auto iBuf = requireConst(input, *dBytes);
    auto wBuf = requireConst(weights, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!iBuf)
        return std::unexpected(iBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    Kernels::Generic::Qwen35::causalConv1dSilu(**dBuf, **sBuf, **iBuf, **wBuf, convDim, kernelSize);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::deltaNetPrepare(
    BufferId qOut,
    BufferId kOut,
    BufferId vOut,
    BufferId decayOut,
    BufferId betaOut,
    BufferId convQkv,
    BufferId alphaRaw,
    BufferId betaRaw,
    BufferId dtBias,
    BufferId ssmA,
    std::size_t numKHeads,
    std::size_t numVHeads,
    std::size_t stateDim,
    float eps) noexcept
{
    if (numKHeads == 0 || numVHeads == 0 || stateDim == 0 || (numVHeads % numKHeads) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto qkDim = checkedMul(numKHeads, stateDim);
    const auto vDim = checkedMul(numVHeads, stateDim);
    if (!qkDim || !vDim || *qkDim > (std::numeric_limits<std::size_t>::max() - *vDim) / 2)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto qkvBytes = floatBytes(2 * *qkDim + *vDim);
    const auto vBytes = floatBytes(*vDim);
    const auto hBytes = floatBytes(numVHeads);
    if (!qkvBytes || !vBytes || !hBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto qB = requireMutable(qOut, *vBytes);
    auto kB = requireMutable(kOut, *vBytes);
    auto vB = requireMutable(vOut, *vBytes);
    auto dB = requireMutable(decayOut, *hBytes);
    auto bB = requireMutable(betaOut, *hBytes);
    auto cB = requireConst(convQkv, *qkvBytes);
    auto aB = requireConst(alphaRaw, *hBytes);
    auto brB = requireConst(betaRaw, *hBytes);
    auto dtB = requireConst(dtBias, *hBytes);
    auto saB = requireConst(ssmA, *hBytes);
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!dB)
        return std::unexpected(dB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!cB)
        return std::unexpected(cB.error());
    if (!aB)
        return std::unexpected(aB.error());
    if (!brB)
        return std::unexpected(brB.error());
    if (!dtB)
        return std::unexpected(dtB.error());
    if (!saB)
        return std::unexpected(saB.error());
    Kernels::Generic::Qwen35::deltaNetPrepare(**qB, **kB, **vB, **dB, **bB, **cB, **aB, **brB, **dtB, **saB, numKHeads, numVHeads, stateDim, eps);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::gatedRmsNormSilu(
    BufferId dst,
    BufferId src,
    BufferId weight,
    BufferId gate,
    std::size_t numHeads,
    std::size_t headDim,
    float eps) noexcept
{
    if (numHeads == 0 || headDim == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto total = checkedMul(numHeads, headDim);
    if (!total)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto bytes = floatBytes(*total);
    const auto wBytes = floatBytes(headDim);
    if (!bytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *bytes);
    auto sBuf = requireConst(src, *bytes);
    auto gBuf = requireConst(gate, *bytes);
    auto wBuf = requireConst(weight, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    Kernels::Generic::Qwen35::gatedRmsNormSilu(**dBuf, **sBuf, **wBuf, **gBuf, numHeads, headDim, eps);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::addRmsNorm(
    BufferId normOut,
    BufferId xInOut,
    BufferId residual,
    BufferId weight,
    std::size_t count,
    float eps) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto nBuf = requireMutable(normOut, *bytes);
    auto rBuf = requireMutable(xInOut, *bytes);
    auto dBuf = requireConst(residual, *bytes);
    auto wBuf = requireConst(weight, *bytes);
    if (!rBuf)
        return std::unexpected(rBuf.error());
    if (!nBuf)
        return std::unexpected(nBuf.error());
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    Kernels::Generic::Qwen35::addRmsNorm(**rBuf, **nBuf, **dBuf, **wBuf, count, eps);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::fusedSwiGluQ4K(
    BufferId dst,
    BufferId gateWeights,
    BufferId upWeights,
    BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    if (!totalBlocks)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q4KBlockBytes);
    const auto vBytes = floatBytes(cols);
    const auto dBytes = floatBytes(rows);
    if (!wBytes || !vBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto gBuf = requireConst(gateWeights, *wBytes);
    auto uBuf = requireConst(upWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());
    if (!uBuf)
        return std::unexpected(uBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::fusedSwiGluQ4K(*m_pool, **dBuf, **gBuf, **uBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::fusedSwiGluQ4K(*m_pool, **dBuf, **gBuf, **uBuf, **vBuf, rows, cols);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::fusedSwiGluQ4K(**dBuf, **gBuf, **uBuf, **vBuf, rows, cols);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupF32(
    BufferId dst,
    BufferId weights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (cols == 0 || vocabSize == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);
    const auto rowBytes = floatBytes(cols);
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    if (!rowBytes || !srcBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *rowBytes);
    auto eBuf = requireConst(weights, *srcBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    Kernels::Generic::embeddingLookupF32(**dBuf, **eBuf, tokenId, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupQ4K(
    BufferId dst,
    BufferId q4kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (cols == 0 || vocabSize == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto rowBytes = checkedMul(blocksPerRow, Gguf::q4KBlockBytes);
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    const auto dBytes = floatBytes(cols);
    if (!rowBytes || !srcBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto eBuf = requireConst(q4kWeights, *srcBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    Kernels::Generic::embeddingLookupQ4K(**dBuf, **eBuf, tokenId, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupQ5K(
    BufferId dst,
    BufferId q5kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (cols == 0 || vocabSize == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto rowBytes = checkedMul(blocksPerRow, Gguf::q5KBlockBytes);
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    const auto dBytes = floatBytes(cols);
    if (!rowBytes || !srcBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto eBuf = requireConst(q5kWeights, *srcBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    Kernels::Generic::embeddingLookupQ5K(**dBuf, **eBuf, tokenId, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupQ6K(
    BufferId dst,
    BufferId q6kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (cols == 0 || vocabSize == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto rowBytes = checkedMul(blocksPerRow, Gguf::q6KBlockBytes);
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    const auto dBytes = floatBytes(cols);
    if (!rowBytes || !srcBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto eBuf = requireConst(q6kWeights, *srcBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    Kernels::Generic::embeddingLookupQ6K(**dBuf, **eBuf, tokenId, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::argmax(
    BufferId outVal,
    BufferId outIdx,
    BufferId x,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto ovBuf = requireMutable(outVal, sizeof(float));
    auto oiBuf = requireMutable(outIdx, sizeof(std::uint32_t));
    auto buf = requireConst(x, *bytes);
    if (!ovBuf)
        return std::unexpected(ovBuf.error());
    if (!oiBuf)
        return std::unexpected(oiBuf.error());
    if (!buf)
        return std::unexpected(buf.error());
    std::uint32_t idx = 0;
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        idx = Kernels::Amd::Zen3::argmax(*m_pool, **buf, count);
        break;
    case CpuKernelTier::X8664Generic:
        idx = Kernels::X8664::argmax(*m_pool, **buf, count);
        break;
    case CpuKernelTier::Generic:
        idx = Kernels::Generic::argmax(**buf, count);
        break;
    }
    writeFloat(**ovBuf, 0, readFloat(**buf, idx));
    writeU32(**oiBuf, 0, idx);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::filterLogitsAbove(
    BufferId outVals,
    BufferId outIds,
    BufferId outCount,
    BufferId x,
    BufferId maxValBuf,
    std::size_t count,
    float margin,
    std::size_t maxOut) noexcept
{
    if (count == 0 || maxOut == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!std::isfinite(margin) || margin < 0.0F)
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto bytes = floatBytes(count);
    const auto outVBytes = floatBytes(maxOut);
    const auto outIBytes = checkedMul(maxOut, sizeof(std::uint32_t));
    if (!bytes || !outVBytes || !outIBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto ovBuf = requireMutable(outVals, *outVBytes);
    auto oiBuf = requireMutable(outIds, *outIBytes);
    auto ocBuf = requireMutable(outCount, sizeof(std::uint32_t));
    auto buf = requireConst(x, *bytes);
    auto mBuf = requireConst(maxValBuf, sizeof(float));
    if (!ovBuf)
        return std::unexpected(ovBuf.error());
    if (!oiBuf)
        return std::unexpected(oiBuf.error());
    if (!ocBuf)
        return std::unexpected(ocBuf.error());
    if (!buf)
        return std::unexpected(buf.error());
    if (!mBuf)
        return std::unexpected(mBuf.error());
    const float threshold = readFloat(**mBuf, 0) - margin;
    std::uint32_t written = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float v = readFloat(**buf, i);
        if (v >= threshold) {
            if (written < maxOut) {
                writeFloat(**ovBuf, written, v);
                writeU32(**oiBuf, written, static_cast<std::uint32_t>(i));
            }
            ++written;
        }
    }
    writeU32(**ocBuf, 0, written);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::applyTokenPenalties(
    BufferId logits,
    std::size_t vocabCount,
    BufferId seenIds,
    std::size_t seenCount,
    float repetitionPenalty,
    float presencePenalty,
    std::size_t tokenOffset) noexcept
{
    if (vocabCount == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!std::isfinite(repetitionPenalty) || repetitionPenalty <= 0.0F || !std::isfinite(presencePenalty))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto lBytes = floatBytes(vocabCount);
    if (!lBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto lBuf = requireMutable(logits, *lBytes);
    if (!lBuf)
        return std::unexpected(lBuf.error());
    if (seenCount == 0)
        return { };
    const auto sBytes = checkedMul(seenCount, sizeof(std::uint32_t));
    if (!sBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto sBuf = requireConst(seenIds, *sBytes);
    if (!sBuf)
        return std::unexpected(sBuf.error());

    const bool applyRep = std::abs(repetitionPenalty - 1.0F) > 1e-6F;
    if (!applyRep && presencePenalty == 0.0F)
        return { };

    for (std::size_t i = 0; i < seenCount; ++i) {
        const auto tok = static_cast<std::size_t>(readU32(**sBuf, i));
        if (tok < tokenOffset)
            continue;
        const std::size_t localIdx = tok - tokenOffset;
        if (localIdx >= vocabCount)
            continue;
        float v = readFloat(**lBuf, localIdx);
        if (applyRep)
            v = (v > 0.0F) ? (v / repetitionPenalty) : (v * repetitionPenalty);
        if (presencePenalty != 0.0F)
            v -= presencePenalty;
        writeFloat(**lBuf, localIdx, v);
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::topKSelect(
    BufferId outVals,
    BufferId outIds,
    BufferId x,
    std::size_t count,
    std::size_t k) noexcept
{
    if (count == 0 || k == 0 || k > 256 || k > count)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto xBytes = floatBytes(count);
    const auto ovBytes = floatBytes(k);
    const auto oiBytes = checkedMul(k, sizeof(std::uint32_t));
    if (!xBytes || !ovBytes || !oiBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto ovBuf = requireMutable(outVals, *ovBytes);
    auto oiBuf = requireMutable(outIds, *oiBytes);
    auto xBuf = requireConst(x, *xBytes);
    if (!ovBuf)
        return std::unexpected(ovBuf.error());
    if (!oiBuf)
        return std::unexpected(oiBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());

    struct Candidate {
        float val;
        std::uint32_t id;
    };
    const auto better = [](const Candidate& a, const Candidate& b) noexcept {
        if (a.val != b.val) {
            const bool an = std::isnan(a.val);
            const bool bn = std::isnan(b.val);
            if (an || bn)
                return !an && bn;
            return a.val > b.val;
        }
        return a.id < b.id;
    };

    std::array<Candidate, 256> top { };
    std::size_t filled = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const Candidate cand { .val = readFloat(**xBuf, i), .id = static_cast<std::uint32_t>(i) };
        if (filled < k) {
            std::size_t pos = filled++;
            while (pos > 0 && better(cand, top[pos - 1])) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = cand;
        } else if (better(cand, top[k - 1])) {
            std::size_t pos = k - 1;
            while (pos > 0 && better(cand, top[pos - 1])) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = cand;
        }
    }

    for (std::size_t i = 0; i < k; ++i) {
        writeFloat(**ovBuf, i, top[i].val);
        writeU32(**oiBuf, i, top[i].id);
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::copyFloatSlice(
    BufferId dst,
    BufferId src,
    std::size_t srcOffset,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (count > std::numeric_limits<std::size_t>::max() - srcOffset)
        return std::unexpected(ErrorCode::OutOfBounds);
    const auto dBytes = floatBytes(count);
    const auto sBytes = floatBytes(srcOffset + count);
    if (!dBytes || !sBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto sBuf = requireConst(src, *sBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    Kernels::Generic::copyFloatSlice(**dBuf, **sBuf, srcOffset, count);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matMatF32(
    BufferId dst,
    BufferId weights,
    BufferId x,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto wElems = checkedMul(rows, cols);
    const auto xElems = checkedMul(batch, cols);
    const auto dElems = checkedMul(batch, rows);
    if (!wElems || !xElems || !dElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = floatBytes(*wElems);
    const auto xBytes = floatBytes(*xElems);
    const auto dBytes = floatBytes(*dElems);
    if (!wBytes || !xBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(weights, *wBytes);
    auto xBuf = requireConst(x, *xBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matMatF32(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matMatF32(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matMatF32(**dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matMatQ4K(
    BufferId dst,
    BufferId q4kWeights,
    BufferId x,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    const auto xElems = checkedMul(batch, cols);
    const auto dElems = checkedMul(batch, rows);
    if (!totalBlocks || !xElems || !dElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q4KBlockBytes);
    const auto xBytes = floatBytes(*xElems);
    const auto dBytes = floatBytes(*dElems);
    if (!wBytes || !xBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(q4kWeights, *wBytes);
    auto xBuf = requireConst(x, *xBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matMatQ4K(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matMatQ4K(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matMatQ4K(**dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matMatQ5K(
    BufferId dst,
    BufferId q5kWeights,
    BufferId x,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    const auto xElems = checkedMul(batch, cols);
    const auto dElems = checkedMul(batch, rows);
    if (!totalBlocks || !xElems || !dElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q5KBlockBytes);
    const auto xBytes = floatBytes(*xElems);
    const auto dBytes = floatBytes(*dElems);
    if (!wBytes || !xBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(q5kWeights, *wBytes);
    auto xBuf = requireConst(x, *xBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matMatQ5K(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matMatQ5K(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matMatQ5K(**dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matMatQ6K(
    BufferId dst,
    BufferId q6kWeights,
    BufferId x,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    const auto xElems = checkedMul(batch, cols);
    const auto dElems = checkedMul(batch, rows);
    if (!totalBlocks || !xElems || !dElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q6KBlockBytes);
    const auto xBytes = floatBytes(*xElems);
    const auto dBytes = floatBytes(*dElems);
    if (!wBytes || !xBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(q6kWeights, *wBytes);
    auto xBuf = requireConst(x, *xBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::matMatQ6K(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::matMatQ6K(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::matMatQ6K(**dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupBatchF32(
    BufferId dst,
    BufferId weights,
    BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (batch == 0 || cols == 0 || vocabSize == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto dElems = checkedMul(batch, cols);
    const auto rowBytes = floatBytes(cols);
    const auto dBytes = dElems ? floatBytes(*dElems) : std::nullopt;
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    const auto idBytes = checkedMul(batch, sizeof(std::uint32_t));
    if (!rowBytes || !dBytes || !srcBytes || !idBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto eBuf = requireConst(weights, *srcBytes);
    auto idBuf = requireConst(tokenIds, *idBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    if (!idBuf)
        return std::unexpected(idBuf.error());
    for (std::size_t t = 0; t < batch; ++t) {
        if (readU32(**idBuf, t) >= vocabSize)
            return std::unexpected(ErrorCode::OutOfBounds);
    }
    std::span<const std::uint32_t> ids(reinterpret_cast<const std::uint32_t*>((*idBuf)->data()), batch);
    Kernels::Generic::embeddingLookupBatchF32(**dBuf, **eBuf, ids, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupBatchQ4K(
    BufferId dst,
    BufferId q4kWeights,
    BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (batch == 0 || cols == 0 || vocabSize == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto rowBytes = checkedMul(blocksPerRow, Gguf::q4KBlockBytes);
    const auto dElems = checkedMul(batch, cols);
    const auto dBytes = dElems ? floatBytes(*dElems) : std::nullopt;
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    const auto idBytes = checkedMul(batch, sizeof(std::uint32_t));
    if (!rowBytes || !dBytes || !srcBytes || !idBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto eBuf = requireConst(q4kWeights, *srcBytes);
    auto idBuf = requireConst(tokenIds, *idBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    if (!idBuf)
        return std::unexpected(idBuf.error());
    for (std::size_t t = 0; t < batch; ++t) {
        if (readU32(**idBuf, t) >= vocabSize)
            return std::unexpected(ErrorCode::OutOfBounds);
    }
    std::span<const std::uint32_t> ids(reinterpret_cast<const std::uint32_t*>((*idBuf)->data()), batch);
    Kernels::Generic::embeddingLookupBatchQ4K(**dBuf, **eBuf, ids, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupBatchQ5K(
    BufferId dst,
    BufferId q5kWeights,
    BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (batch == 0 || cols == 0 || vocabSize == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto rowBytes = checkedMul(blocksPerRow, Gguf::q5KBlockBytes);
    const auto dElems = checkedMul(batch, cols);
    const auto dBytes = dElems ? floatBytes(*dElems) : std::nullopt;
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    const auto idBytes = checkedMul(batch, sizeof(std::uint32_t));
    if (!rowBytes || !dBytes || !srcBytes || !idBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto eBuf = requireConst(q5kWeights, *srcBytes);
    auto idBuf = requireConst(tokenIds, *idBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    if (!idBuf)
        return std::unexpected(idBuf.error());
    for (std::size_t t = 0; t < batch; ++t) {
        if (readU32(**idBuf, t) >= vocabSize)
            return std::unexpected(ErrorCode::OutOfBounds);
    }
    std::span<const std::uint32_t> ids(reinterpret_cast<const std::uint32_t*>((*idBuf)->data()), batch);
    Kernels::Generic::embeddingLookupBatchQ5K(**dBuf, **eBuf, ids, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupBatchQ6K(
    BufferId dst,
    BufferId q6kWeights,
    BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (batch == 0 || cols == 0 || vocabSize == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto rowBytes = checkedMul(blocksPerRow, Gguf::q6KBlockBytes);
    const auto dElems = checkedMul(batch, cols);
    const auto dBytes = dElems ? floatBytes(*dElems) : std::nullopt;
    const auto srcBytes = rowBytes ? checkedMul(vocabSize, *rowBytes) : std::nullopt;
    const auto idBytes = checkedMul(batch, sizeof(std::uint32_t));
    if (!rowBytes || !dBytes || !srcBytes || !idBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto eBuf = requireConst(q6kWeights, *srcBytes);
    auto idBuf = requireConst(tokenIds, *idBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!eBuf)
        return std::unexpected(eBuf.error());
    if (!idBuf)
        return std::unexpected(idBuf.error());
    for (std::size_t t = 0; t < batch; ++t) {
        if (readU32(**idBuf, t) >= vocabSize)
            return std::unexpected(ErrorCode::OutOfBounds);
    }
    std::span<const std::uint32_t> ids(reinterpret_cast<const std::uint32_t*>((*idBuf)->data()), batch);
    Kernels::Generic::embeddingLookupBatchQ6K(**dBuf, **eBuf, ids, cols);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::rmsNormBatch(
    BufferId dst,
    BufferId x,
    BufferId weight,
    std::size_t count,
    std::size_t batch,
    float eps) noexcept
{
    if (count == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto total = checkedMul(batch, count);
    const auto bytes = total ? floatBytes(*total) : std::nullopt;
    const auto wBytes = floatBytes(count);
    if (!bytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *bytes);
    auto xBuf = requireConst(x, *bytes);
    auto wBuf = requireConst(weight, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::rmsNormBatch(*m_pool, **dBuf, **xBuf, **wBuf, count, eps, batch);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::rmsNormBatch(*m_pool, **dBuf, **xBuf, **wBuf, count, eps, batch);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::rmsNormBatch(**dBuf, **xBuf, **wBuf, count, eps, batch);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::addRmsNormBatch(
    BufferId normOut,
    BufferId xInOut,
    BufferId residual,
    BufferId weight,
    std::size_t count,
    std::size_t batch,
    float eps) noexcept
{
    if (count == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto total = checkedMul(batch, count);
    const auto bytes = total ? floatBytes(*total) : std::nullopt;
    const auto wBytes = floatBytes(count);
    if (!bytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto nBuf = requireMutable(normOut, *bytes);
    auto rBuf = requireMutable(xInOut, *bytes);
    auto dBuf = requireConst(residual, *bytes);
    auto wBuf = requireConst(weight, *wBytes);
    if (!rBuf)
        return std::unexpected(rBuf.error());
    if (!nBuf)
        return std::unexpected(nBuf.error());
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    Kernels::Generic::Qwen35::addRmsNormBatch(**rBuf, **nBuf, **dBuf, **wBuf, count, eps, batch);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::ropeBatch(
    BufferId dst,
    BufferId src,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t posStart,
    float thetaBase,
    std::size_t rotaryDim,
    std::size_t batch) noexcept
{
    if (rotaryDim == 0)
        rotaryDim = headDim;
    if (numHeads == 0 || headDim == 0 || batch == 0 || rotaryDim > headDim || (rotaryDim % 2) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(thetaBase > 0.0F) || !std::isfinite(thetaBase))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto tokElems = checkedMul(numHeads, headDim);
    const auto total = tokElems ? checkedMul(batch, *tokElems) : std::nullopt;
    const auto bytes = total ? floatBytes(*total) : std::nullopt;
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *bytes);
    auto sBuf = requireConst(src, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    Kernels::Generic::ropeBatch(**dBuf, **sBuf, numHeads, headDim, posStart, batch, thetaBase, rotaryDim);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::kvCacheAppendBatch(
    BufferId kCache,
    BufferId vCache,
    BufferId kVec,
    BufferId vVec,
    std::size_t posStart,
    std::size_t kvDim,
    std::size_t batch,
    KvCacheType kvType) noexcept
{
    if (kvDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t rowBytes = kvCacheRowBytes(kvType, kvDim);
    if (rowBytes == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (batch > std::numeric_limits<std::size_t>::max() - posStart)
        return std::unexpected(ErrorCode::OutOfBounds);
    const auto vecElems = checkedMul(batch, kvDim);
    const auto cBytes = checkedMul(posStart + batch, rowBytes);
    const auto vBytes = vecElems ? floatBytes(*vecElems) : std::nullopt;
    if (!cBytes || !vBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto kcBuf = requireMutable(kCache, *cBytes);
    auto vcBuf = requireMutable(vCache, *cBytes);
    auto kvBuf = requireConst(kVec, *vBytes);
    auto vvBuf = requireConst(vVec, *vBytes);
    if (!kcBuf)
        return std::unexpected(kcBuf.error());
    if (!vcBuf)
        return std::unexpected(vcBuf.error());
    if (!kvBuf)
        return std::unexpected(kvBuf.error());
    if (!vvBuf)
        return std::unexpected(vvBuf.error());
    if (kvType == KvCacheType::F32) {
        Kernels::Generic::kvCacheAppendBatch(**kcBuf, **vcBuf, **kvBuf, **vvBuf, posStart, kvDim, batch);
    } else {
        const auto* kSrc = reinterpret_cast<const float*>((**kvBuf).data());
        const auto* vSrc = reinterpret_cast<const float*>((**vvBuf).data());
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t off = (posStart + b) * rowBytes;
            encodeKvRow((**kcBuf).data() + off, kSrc + b * kvDim, kvDim, kvType);
            encodeKvRow((**vcBuf).data() + off, vSrc + b * kvDim, kvDim, kvType);
        }
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::causalConv1dSiluBatch(
    BufferId dst,
    BufferId convState,
    BufferId input,
    BufferId weights,
    std::size_t convDim,
    std::size_t kernelSize,
    std::size_t batch) noexcept
{
    if (convDim == 0 || kernelSize < 2 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto ioElems = checkedMul(batch, convDim);
    const auto stateElems = checkedMul(convDim, kernelSize - 1);
    const auto weightElems = checkedMul(convDim, kernelSize);
    const auto ioBytes = ioElems ? floatBytes(*ioElems) : std::nullopt;
    const auto sBytes = stateElems ? floatBytes(*stateElems) : std::nullopt;
    const auto wBytes = weightElems ? floatBytes(*weightElems) : std::nullopt;
    if (!ioBytes || !sBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *ioBytes);
    auto sBuf = requireMutable(convState, *sBytes);
    auto iBuf = requireConst(input, *ioBytes);
    auto wBuf = requireConst(weights, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!iBuf)
        return std::unexpected(iBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    Kernels::Generic::Qwen35::causalConv1dSiluBatch(**dBuf, **sBuf, **iBuf, **wBuf, convDim, kernelSize, batch);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::deltaNetPrepareBatch(
    BufferId qOut,
    BufferId kOut,
    BufferId vOut,
    BufferId decayOut,
    BufferId betaOut,
    BufferId convQkv,
    BufferId alphaRaw,
    BufferId betaRaw,
    BufferId dtBias,
    BufferId ssmA,
    std::size_t numKHeads,
    std::size_t numVHeads,
    std::size_t stateDim,
    float eps,
    std::size_t batch) noexcept
{
    if (numKHeads == 0 || numVHeads == 0 || stateDim == 0 || batch == 0 || (numVHeads % numKHeads) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto qkDim = checkedMul(numKHeads, stateDim);
    const auto vDim = checkedMul(numVHeads, stateDim);
    if (!qkDim || !vDim || *qkDim > (std::numeric_limits<std::size_t>::max() - *vDim) / 2)
        return std::unexpected(ErrorCode::InvalidSize);
    const std::size_t convDim = 2 * *qkDim + *vDim;
    const auto cElems = checkedMul(batch, convDim);
    const auto vElems = checkedMul(batch, *vDim);
    const auto hElems = checkedMul(batch, numVHeads);
    const auto cBytes = cElems ? floatBytes(*cElems) : std::nullopt;
    const auto vBytes = vElems ? floatBytes(*vElems) : std::nullopt;
    const auto hBytes = hElems ? floatBytes(*hElems) : std::nullopt;
    const auto pBytes = floatBytes(numVHeads);
    if (!cBytes || !vBytes || !hBytes || !pBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto qB = requireMutable(qOut, *vBytes);
    auto kB = requireMutable(kOut, *vBytes);
    auto vB = requireMutable(vOut, *vBytes);
    auto dB = requireMutable(decayOut, *hBytes);
    auto bB = requireMutable(betaOut, *hBytes);
    auto cB = requireConst(convQkv, *cBytes);
    auto aB = requireConst(alphaRaw, *hBytes);
    auto brB = requireConst(betaRaw, *hBytes);
    auto dtB = requireConst(dtBias, *pBytes);
    auto saB = requireConst(ssmA, *pBytes);
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!dB)
        return std::unexpected(dB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!cB)
        return std::unexpected(cB.error());
    if (!aB)
        return std::unexpected(aB.error());
    if (!brB)
        return std::unexpected(brB.error());
    if (!dtB)
        return std::unexpected(dtB.error());
    if (!saB)
        return std::unexpected(saB.error());
    Kernels::Generic::Qwen35::deltaNetPrepareBatch(**qB, **kB, **vB, **dB, **bB, **cB, **aB, **brB, **dtB, **saB, numKHeads, numVHeads, stateDim, eps, batch);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::gatedDeltaNetBatch(
    BufferId out,
    BufferId stateBuf,
    BufferId q,
    BufferId k,
    BufferId v,
    BufferId decay,
    BufferId beta,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t batch) noexcept
{
    if (numHeads == 0 || headDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto vecElems = checkedMul(numHeads, headDim);
    const auto bVecElems = vecElems ? checkedMul(batch, *vecElems) : std::nullopt;
    const auto stateElems = vecElems ? checkedMul(*vecElems, headDim) : std::nullopt;
    const auto bHeadElems = checkedMul(batch, numHeads);
    const auto vBytes = bVecElems ? floatBytes(*bVecElems) : std::nullopt;
    const auto sBytes = stateElems ? floatBytes(*stateElems) : std::nullopt;
    const auto hBytes = bHeadElems ? floatBytes(*bHeadElems) : std::nullopt;
    if (!vBytes || !sBytes || !hBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto oB = requireMutable(out, *vBytes);
    auto sB = requireMutable(stateBuf, *sBytes);
    auto qB = requireConst(q, *vBytes);
    auto kB = requireConst(k, *vBytes);
    auto vB = requireConst(v, *vBytes);
    auto dB = requireConst(decay, *hBytes);
    auto bB = requireConst(beta, *hBytes);
    if (!oB)
        return std::unexpected(oB.error());
    if (!sB)
        return std::unexpected(sB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!dB)
        return std::unexpected(dB.error());
    if (!bB)
        return std::unexpected(bB.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::Qwen35::gatedDeltaNetBatch(*m_pool, **oB, **sB, **qB, **kB, **vB, **dB, **bB, numHeads, headDim, batch);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::Qwen35::gatedDeltaNetBatch(*m_pool, **oB, **sB, **qB, **kB, **vB, **dB, **bB, numHeads, headDim, batch);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::Qwen35::gatedDeltaNetBatch(**oB, **sB, **qB, **kB, **vB, **dB, **bB, numHeads, headDim, batch);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::gqaAttentionBatch(
    BufferId out,
    BufferId q,
    BufferId kCache,
    BufferId vCache,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t posStart,
    std::size_t batch,
    float scale,
    KvCacheType kvType)
{
    if (numQHeads == 0 || numKVHeads == 0 || headDim == 0 || batch == 0 || (numQHeads % numKVHeads) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!isHeadDimAlignedForKv(kvType, headDim))
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(scale > 0.0F) || !std::isfinite(scale))
        return std::unexpected(ErrorCode::InvalidParameter);
    if (batch > std::numeric_limits<std::size_t>::max() - posStart)
        return std::unexpected(ErrorCode::OutOfBounds);
    const auto qDim = checkedMul(numQHeads, headDim);
    const auto kvDim = checkedMul(numKVHeads, headDim);
    const auto qElems = qDim ? checkedMul(batch, *qDim) : std::nullopt;
    const auto qBytes = qElems ? floatBytes(*qElems) : std::nullopt;
    const std::size_t rowBytes = kvDim ? kvCacheRowBytes(kvType, *kvDim) : 0;
    const std::size_t headBytes = kvCacheRowBytes(kvType, headDim);
    const auto cBytes = (rowBytes > 0) ? checkedMul(posStart + batch, rowBytes) : std::nullopt;
    if (!qBytes || !cBytes || headBytes == 0)
        return std::unexpected(ErrorCode::InvalidSize);
    auto outBuf = requireMutable(out, *qBytes);
    auto qBuf = requireConst(q, *qBytes);
    auto kBuf = requireConst(kCache, *cBytes);
    auto vBuf = requireConst(vCache, *cBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!qBuf)
        return std::unexpected(qBuf.error());
    if (!kBuf)
        return std::unexpected(kBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    if (kvType != KvCacheType::F32) {
        const std::size_t groupSize = numQHeads / numKVHeads;
        const std::size_t totalItems = batch * numQHeads;
        auto* outPtr = reinterpret_cast<float*>((**outBuf).data());
        const auto* qPtr = reinterpret_cast<const float*>((**qBuf).data());
        const std::byte* kPtr = (**kBuf).data();
        const std::byte* vPtr = (**vBuf).data();
        if (m_pool && totalItems > 1) {
            struct GqaBatchQuantCtx {
                float* outPtr;
                const float* qPtr;
                const std::byte* kPtr;
                const std::byte* vPtr;
                std::size_t numQHeads;
                std::size_t groupSize;
                std::size_t headDim;
                std::size_t rowBytes;
                std::size_t headBytes;
                std::size_t posStart;
                float scale;
                KvCacheType kvType;
            } ctx { outPtr, qPtr, kPtr, vPtr, numQHeads, groupSize, headDim, rowBytes, headBytes, posStart, scale, kvType };
            m_pool->parallelFor(
                totalItems,
                2,
                [](std::size_t begin, std::size_t end, void* raw) noexcept {
                    const auto* c = static_cast<const GqaBatchQuantCtx*>(raw);
                    std::vector<float> scratch(c->headDim * 2);
                    for (std::size_t idx = begin; idx < end; ++idx) {
                        const std::size_t b = idx / c->numQHeads;
                        const std::size_t h = idx % c->numQHeads;
                        runGqaHeadQuant(
                            c->outPtr + idx * c->headDim,
                            c->qPtr + idx * c->headDim,
                            c->kPtr,
                            c->vPtr,
                            h / c->groupSize,
                            c->headDim,
                            c->rowBytes,
                            c->headBytes,
                            c->posStart + b + 1,
                            c->scale,
                            c->kvType,
                            scratch.data());
                    }
                },
                &ctx);
        } else {
            std::vector<float> scratch(headDim * 2);
            for (std::size_t idx = 0; idx < totalItems; ++idx) {
                const std::size_t b = idx / numQHeads;
                const std::size_t h = idx % numQHeads;
                runGqaHeadQuant(
                    outPtr + idx * headDim,
                    qPtr + idx * headDim,
                    kPtr,
                    vPtr,
                    h / groupSize,
                    headDim,
                    rowBytes,
                    headBytes,
                    posStart + b + 1,
                    scale,
                    kvType,
                    scratch.data());
            }
        }
        return { };
    }
    if (headDim <= 512) {
        switch (m_tier) {
        case CpuKernelTier::AmdZen3:
            Kernels::Amd::Zen3::gqaAttentionBatch(*m_pool, **outBuf, **qBuf, **kBuf, **vBuf, numQHeads, numKVHeads, headDim, posStart, batch, scale);
            return { };
        case CpuKernelTier::X8664Generic:
            Kernels::X8664::gqaAttentionBatch(*m_pool, **outBuf, **qBuf, **kBuf, **vBuf, numQHeads, numKVHeads, headDim, posStart, batch, scale);
            return { };
        case CpuKernelTier::Generic:
            break;
        }
    }
    Kernels::Generic::gqaAttentionBatch(**outBuf, **qBuf, **kBuf, **vBuf, numQHeads, numKVHeads, headDim, posStart, batch, scale);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::copyBuffer(
    BufferId dst,
    BufferId src,
    std::size_t byteCount,
    std::size_t dstOffset,
    std::size_t srcOffset) noexcept
{
    if (byteCount == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (byteCount > std::numeric_limits<std::size_t>::max() - dstOffset
        || byteCount > std::numeric_limits<std::size_t>::max() - srcOffset) {
        return std::unexpected(ErrorCode::OutOfBounds);
    }
    auto dBuf = requireMutable(dst, dstOffset + byteCount);
    auto sBuf = requireConst(src, srcOffset + byteCount);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    std::memmove((*dBuf)->data() + dstOffset, (*sBuf)->data() + srcOffset, byteCount);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::matVecQ80(
    BufferId dst,
    BufferId q80Weights,
    BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    return matMatQ80(dst, q80Weights, vec, rows, cols, 1);
}

std::expected<void, ErrorCode> CpuBackend::matMatQ80(
    BufferId dst,
    BufferId q80Weights,
    BufferId x,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % Gguf::q80BlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t blocksPerRow = cols / Gguf::q80BlockElements;
    const auto totalBlocks = checkedMul(rows, blocksPerRow);
    const auto xElems = checkedMul(batch, cols);
    const auto dElems = checkedMul(batch, rows);
    if (!totalBlocks || !xElems || !dElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto wBytes = checkedMul(*totalBlocks, Gguf::q80BlockBytes);
    const auto xBytes = floatBytes(*xElems);
    const auto dBytes = floatBytes(*dElems);
    if (!wBytes || !xBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dBuf = requireMutable(dst, *dBytes);
    auto wBuf = requireConst(q80Weights, *wBytes);
    auto xBuf = requireConst(x, *xBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        if (batch == 1)
            Kernels::Amd::Zen3::matVecQ80(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols);
        else
            Kernels::Amd::Zen3::matMatQ80(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::X8664Generic:
        if (batch == 1)
            Kernels::X8664::matVecQ80(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols);
        else
            Kernels::X8664::matMatQ80(*m_pool, **dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    case CpuKernelTier::Generic:
        if (batch == 1)
            Kernels::Generic::matVecQ80(**dBuf, **wBuf, **xBuf, rows, cols);
        else
            Kernels::Generic::matMatQ80(**dBuf, **wBuf, **xBuf, rows, cols, batch);
        break;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::causalConv1dSiluBatchSnap(
    BufferId out,
    BufferId convState,
    BufferId input,
    BufferId weights,
    std::span<const BufferId> snapBuffers,
    std::size_t convDim,
    std::size_t kernelSize,
    std::size_t batch) noexcept
{
    if (convDim == 0 || kernelSize < 2 || batch < 2 || batch > 4 || snapBuffers.size() < batch - 1)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto ioElems = checkedMul(batch, convDim);
    const auto stateElems = checkedMul(convDim, kernelSize - 1);
    const auto weightElems = checkedMul(convDim, kernelSize);
    const auto ioBytes = ioElems ? floatBytes(*ioElems) : std::nullopt;
    const auto sBytes = stateElems ? floatBytes(*stateElems) : std::nullopt;
    const auto wBytes = weightElems ? floatBytes(*weightElems) : std::nullopt;
    if (!ioBytes || !sBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto outBuf = requireMutable(out, *ioBytes);
    auto stateBuf = requireMutable(convState, *sBytes);
    auto inBuf = requireConst(input, *ioBytes);
    auto wBuf = requireConst(weights, *wBytes);
    auto snap0 = requireMutable(snapBuffers[0], *sBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!stateBuf)
        return std::unexpected(stateBuf.error());
    if (!inBuf)
        return std::unexpected(inBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!snap0)
        return std::unexpected(snap0.error());
    std::vector<std::byte>* snap1Ptr = nullptr;
    std::vector<std::byte>* snap2Ptr = nullptr;
    if (batch >= 3) {
        auto s1 = requireMutable(snapBuffers[1], *sBytes);
        if (!s1)
            return std::unexpected(s1.error());
        snap1Ptr = *s1;
    }
    if (batch >= 4) {
        auto s2 = requireMutable(snapBuffers[2], *sBytes);
        if (!s2)
            return std::unexpected(s2.error());
        snap2Ptr = *s2;
    }
    Kernels::Generic::Qwen35::causalConv1dSiluBatchSnap(**outBuf, **stateBuf, **snap0, snap1Ptr, snap2Ptr, **inBuf, **wBuf, convDim, kernelSize, batch);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::gatedDeltaNetBatchSnap(
    BufferId out,
    BufferId stateBuf,
    BufferId q,
    BufferId k,
    BufferId v,
    BufferId decay,
    BufferId beta,
    std::span<const BufferId> snapBuffers,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t batch) noexcept
{
    if (numHeads == 0 || headDim == 0 || batch < 2 || batch > 4 || snapBuffers.size() < batch - 1)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto vecElems = checkedMul(numHeads, headDim);
    const auto bVecElems = vecElems ? checkedMul(batch, *vecElems) : std::nullopt;
    const auto stateElems = vecElems ? checkedMul(*vecElems, headDim) : std::nullopt;
    const auto bHeadElems = checkedMul(batch, numHeads);
    const auto vBytes = bVecElems ? floatBytes(*bVecElems) : std::nullopt;
    const auto sBytes = stateElems ? floatBytes(*stateElems) : std::nullopt;
    const auto hBytes = bHeadElems ? floatBytes(*bHeadElems) : std::nullopt;
    if (!vBytes || !sBytes || !hBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto oB = requireMutable(out, *vBytes);
    auto sB = requireMutable(stateBuf, *sBytes);
    auto qB = requireConst(q, *vBytes);
    auto kB = requireConst(k, *vBytes);
    auto vB = requireConst(v, *vBytes);
    auto dB = requireConst(decay, *hBytes);
    auto bB = requireConst(beta, *hBytes);
    auto snap0 = requireMutable(snapBuffers[0], *sBytes);
    if (!oB)
        return std::unexpected(oB.error());
    if (!sB)
        return std::unexpected(sB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!dB)
        return std::unexpected(dB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!snap0)
        return std::unexpected(snap0.error());
    std::vector<std::byte>* snap1Ptr = nullptr;
    std::vector<std::byte>* snap2Ptr = nullptr;
    if (batch >= 3) {
        auto s1 = requireMutable(snapBuffers[1], *sBytes);
        if (!s1)
            return std::unexpected(s1.error());
        snap1Ptr = *s1;
    }
    if (batch >= 4) {
        auto s2 = requireMutable(snapBuffers[2], *sBytes);
        if (!s2)
            return std::unexpected(s2.error());
        snap2Ptr = *s2;
    }
    switch (m_tier) {
    case CpuKernelTier::AmdZen3:
        Kernels::Amd::Zen3::Qwen35::gatedDeltaNetBatchSnap(*m_pool, **oB, **sB, **snap0, snap1Ptr, snap2Ptr, **qB, **kB, **vB, **dB, **bB, numHeads, headDim, batch);
        break;
    case CpuKernelTier::X8664Generic:
        Kernels::X8664::Qwen35::gatedDeltaNetBatchSnap(*m_pool, **oB, **sB, **snap0, snap1Ptr, snap2Ptr, **qB, **kB, **vB, **dB, **bB, numHeads, headDim, batch);
        break;
    case CpuKernelTier::Generic:
        Kernels::Generic::Qwen35::gatedDeltaNetBatchSnap(**oB, **sB, **snap0, snap1Ptr, snap2Ptr, **qB, **kB, **vB, **dB, **bB, numHeads, headDim, batch);
        break;
    }
    return { };
}

float dotQuantizedRow(
    const std::byte* src,
    Gguf::TensorType type,
    const float* vec,
    std::size_t cols) noexcept
{
    if (!src || !vec || cols == 0)
        return 0.0F;
    static const bool useZen3 = Kernels::Amd::Zen3::isAvailable();
    if (useZen3) {
        switch (type) {
        case Gguf::TensorType::F32:
            return Kernels::Amd::Zen3::dotRowF32(src, vec, cols);
        case Gguf::TensorType::Q4_K:
            return Kernels::Amd::Zen3::dotRowQ4K(src, vec, cols);
        case Gguf::TensorType::Q5_K:
            return Kernels::Amd::Zen3::dotRowQ5K(src, vec, cols);
        case Gguf::TensorType::Q6_K:
            return Kernels::Amd::Zen3::dotRowQ6K(src, vec, cols);
        case Gguf::TensorType::Q8_0:
            return Kernels::Amd::Zen3::dotRowQ80(src, vec, cols);
        case Gguf::TensorType::IQ4_XS:
            return Kernels::Amd::Zen3::dotRowIQ4XS(src, vec, cols);
        case Gguf::TensorType::F16:
        case Gguf::TensorType::BF16:
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q8_K:
        case Gguf::TensorType::IQ4_NL:
            break;
        }
    }

    float acc = 0.0F;
    switch (type) {
    case Gguf::TensorType::F32:
        for (std::size_t i = 0; i < cols; ++i) {
            float w = 0.0F;
            std::memcpy(&w, src + i * 4, 4);
            acc += w * vec[i];
        }
        return acc;
    case Gguf::TensorType::F16:
        for (std::size_t i = 0; i < cols; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + i * 2, 2);
            acc += Gguf::fp16ToFloat32(bits) * vec[i];
        }
        return acc;
    case Gguf::TensorType::BF16:
        for (std::size_t i = 0; i < cols; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + i * 2, 2);
            acc += Gguf::bf16ToFloat32(bits) * vec[i];
        }
        return acc;
    case Gguf::TensorType::Q8_0: {
        const std::size_t blocks = cols / Gguf::q80BlockElements;
        float tmp[Gguf::q80BlockElements] { };
        for (std::size_t b = 0; b < blocks; ++b) {
            Gguf::BlockQ80 blk { };
            std::memcpy(&blk, src + b * Gguf::q80BlockBytes, sizeof(blk));
            Gguf::dequantizeQ80(blk, std::span<float, Gguf::q80BlockElements>(tmp, Gguf::q80BlockElements));
            for (std::size_t i = 0; i < Gguf::q80BlockElements; ++i)
                acc += tmp[i] * vec[b * Gguf::q80BlockElements + i];
        }
        return acc;
    }
    case Gguf::TensorType::IQ4_XS: {
        const std::size_t blocks = cols / Gguf::iq4XsBlockElements;
        float tmp[Gguf::iq4XsBlockElements] { };
        for (std::size_t b = 0; b < blocks; ++b) {
            Gguf::BlockIQ4XS blk { };
            std::memcpy(&blk, src + b * Gguf::iq4XsBlockBytes, sizeof(blk));
            Gguf::dequantizeIQ4XS(blk, std::span<float, Gguf::iq4XsBlockElements>(tmp, Gguf::iq4XsBlockElements));
            for (std::size_t i = 0; i < Gguf::iq4XsBlockElements; ++i)
                acc += tmp[i] * vec[b * Gguf::iq4XsBlockElements + i];
        }
        return acc;
    }
    case Gguf::TensorType::Q4_K: {
        const std::size_t blocks = cols / Gguf::superBlockElements;
        float tmp[Gguf::superBlockElements] { };
        for (std::size_t b = 0; b < blocks; ++b) {
            Gguf::BlockQ4K blk { };
            std::memcpy(&blk, src + b * Gguf::q4KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ4K(blk, std::span<float, Gguf::superBlockElements>(tmp, Gguf::superBlockElements));
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += tmp[i] * vec[b * Gguf::superBlockElements + i];
        }
        return acc;
    }
    case Gguf::TensorType::Q5_K: {
        const std::size_t blocks = cols / Gguf::superBlockElements;
        float tmp[Gguf::superBlockElements] { };
        for (std::size_t b = 0; b < blocks; ++b) {
            Gguf::BlockQ5K blk { };
            std::memcpy(&blk, src + b * Gguf::q5KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ5K(blk, std::span<float, Gguf::superBlockElements>(tmp, Gguf::superBlockElements));
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += tmp[i] * vec[b * Gguf::superBlockElements + i];
        }
        return acc;
    }
    case Gguf::TensorType::Q6_K: {
        const std::size_t blocks = cols / Gguf::superBlockElements;
        float tmp[Gguf::superBlockElements] { };
        for (std::size_t b = 0; b < blocks; ++b) {
            Gguf::BlockQ6K blk { };
            std::memcpy(&blk, src + b * Gguf::q6KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ6K(blk, std::span<float, Gguf::superBlockElements>(tmp, Gguf::superBlockElements));
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += tmp[i] * vec[b * Gguf::superBlockElements + i];
        }
        return acc;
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
        return 0.0F;
    }
    return 0.0F;
}

std::expected<void, ErrorCode> CpuBackend::groupedRmsNorm(
    BufferId dst,
    BufferId x,
    BufferId weight,
    std::size_t groups,
    std::size_t groupSize,
    bool weightBroadcast,
    float eps,
    std::size_t weightGroups) noexcept
{
    if (groups == 0 || groupSize == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(ErrorCode::InvalidParameter);
    const std::size_t wrapGroups = (weightGroups > 0) ? weightGroups : groups;
    const auto elems = checkedMul(groups, groupSize);
    const auto wElems = checkedMul(weightBroadcast ? 1 : wrapGroups, groupSize);
    const auto bytes = elems ? floatBytes(*elems) : std::nullopt;
    const auto wBytes = wElems ? floatBytes(*wElems) : std::nullopt;
    if (!bytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dst, *bytes);
    auto xB = requireConst(x, *bytes);
    auto wB = requireConst(weight, *wBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!wB)
        return std::unexpected(wB.error());

    auto* outP = reinterpret_cast<float*>((*dB)->data());
    const auto* xP = reinterpret_cast<const float*>((*xB)->data());
    const auto* wP = reinterpret_cast<const float*>((*wB)->data());
    for (std::size_t g = 0; g < groups; ++g) {
        const std::size_t base = g * groupSize;
        const std::size_t wBase = weightBroadcast ? 0 : ((g % wrapGroups) * groupSize);
        float sumSq = 0.0F;
        for (std::size_t i = 0; i < groupSize; ++i)
            sumSq += xP[base + i] * xP[base + i];
        const float inv = 1.0F / std::sqrt(sumSq / static_cast<float>(groupSize) + eps);
        for (std::size_t i = 0; i < groupSize; ++i)
            outP[base + i] = xP[base + i] * inv * wP[wBase + i];
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::copyFloatSliceBatch(
    BufferId dst,
    BufferId src,
    std::size_t srcStride,
    std::size_t srcOffset,
    std::size_t sliceLen,
    std::size_t batch) noexcept
{
    if (sliceLen == 0 || batch == 0 || srcOffset + sliceLen > srcStride)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto dBytes = floatBytes(batch * sliceLen);
    const auto sBytes = floatBytes(batch * srcStride);
    if (!dBytes || !sBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dst, *dBytes);
    auto sB = requireConst(src, *sBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!sB)
        return std::unexpected(sB.error());
    auto* outP = reinterpret_cast<float*>((*dB)->data());
    const auto* srcP = reinterpret_cast<const float*>((*sB)->data());
    for (std::size_t t = 0; t < batch; ++t)
        std::memcpy(outP + t * sliceLen, srcP + t * srcStride + srcOffset, sliceLen * sizeof(float));
    return { };
}

std::expected<void, ErrorCode> CpuBackend::hcActivateLo(
    BufferId loInject,
    std::size_t loDim,
    std::size_t hcCount,
    std::size_t batch,
    BufferId loOnlyDst) noexcept
{
    if (loDim == 0 || hcCount == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t stride = loDim + hcCount;
    const auto bytes = floatBytes(batch * stride);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto buf = requireMutable(loInject, *bytes);
    if (!buf)
        return std::unexpected(buf.error());
    float* loOnlyP = nullptr;
    if (loOnlyDst != invalidBufferId) {
        const auto loOnlyBytes = floatBytes(batch * loDim);
        if (!loOnlyBytes)
            return std::unexpected(ErrorCode::InvalidSize);
        auto loOnlyBuf = requireMutable(loOnlyDst, *loOnlyBytes);
        if (!loOnlyBuf)
            return std::unexpected(loOnlyBuf.error());
        loOnlyP = reinterpret_cast<float*>((*loOnlyBuf)->data());
    }
    auto* p = reinterpret_cast<float*>((*buf)->data());
    const float invHc = 1.0F / static_cast<float>(hcCount);
    for (std::size_t t = 0; t < batch; ++t) {
        float* row = p + t * stride;
        float* loOnlyRow = loOnlyP ? (loOnlyP + t * loDim) : nullptr;
        for (std::size_t i = 0; i < loDim; ++i) {
            const float v = row[i] * invHc;
            const float act = v / (1.0F + std::exp(-v));
            row[i] = act;
            if (loOnlyRow)
                loOnlyRow[i] = act;
        }
        for (std::size_t s = 0; s < hcCount; ++s)
            row[loDim + s] *= invHc;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::hcCombineStreams(
    BufferId mixedOut,
    BufferId xn,
    BufferId gate,
    std::size_t hcCount,
    std::size_t hiddenDim,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto hcElems = checkedMul(hcCount, hiddenDim);
    const auto hcBytes = hcElems ? floatBytes(batch * *hcElems) : std::nullopt;
    const auto hBytes = floatBytes(batch * hiddenDim);
    if (!hcBytes || !hBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto mB = requireMutable(mixedOut, *hBytes);
    auto xB = requireConst(xn, *hcBytes);
    auto gB = requireConst(gate, *hcBytes);
    if (!mB)
        return std::unexpected(mB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!gB)
        return std::unexpected(gB.error());
    auto* outP = reinterpret_cast<float*>((*mB)->data());
    const auto* xP = reinterpret_cast<const float*>((*xB)->data());
    const auto* gP = reinterpret_cast<const float*>((*gB)->data());
    const float invHc = 1.0F / static_cast<float>(hcCount);
    for (std::size_t t = 0; t < batch; ++t) {
        const std::size_t base = t * *hcElems;
        float* mRow = outP + t * hiddenDim;
        for (std::size_t d = 0; d < hiddenDim; ++d) {
            float acc = 0.0F;
            for (std::size_t s = 0; s < hcCount; ++s) {
                const std::size_t idx = base + s * hiddenDim + d;
                acc += xP[idx] / (1.0F + std::exp(-gP[idx]));
            }
            mRow[d] = acc * invHc;
        }
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::hcResidualInject(
    BufferId resHc,
    BufferId blockOut,
    BufferId loInject,
    std::size_t loDim,
    std::size_t hcCount,
    std::size_t hiddenDim,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto hcElems = checkedMul(hcCount, hiddenDim);
    const std::size_t loStride = loDim + hcCount;
    const auto hcBytes = hcElems ? floatBytes(batch * *hcElems) : std::nullopt;
    const auto hBytes = floatBytes(batch * hiddenDim);
    const auto loBytes = floatBytes(batch * loStride);
    if (!hcBytes || !hBytes || !loBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto rB = requireMutable(resHc, *hcBytes);
    auto bB = requireConst(blockOut, *hBytes);
    auto lB = requireConst(loInject, *loBytes);
    if (!rB)
        return std::unexpected(rB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!lB)
        return std::unexpected(lB.error());
    auto* rP = reinterpret_cast<float*>((*rB)->data());
    const auto* bP = reinterpret_cast<const float*>((*bB)->data());
    const auto* lP = reinterpret_cast<const float*>((*lB)->data());
    for (std::size_t t = 0; t < batch; ++t) {
        float* rRow = rP + t * *hcElems;
        const float* bRow = bP + t * hiddenDim;
        const float* lRow = lP + t * loStride;
        for (std::size_t s = 0; s < hcCount; ++s) {
            const float w = 2.0F / (1.0F + std::exp(-lRow[loDim + s]));
            const std::size_t base = s * hiddenDim;
            for (std::size_t d = 0; d < hiddenDim; ++d)
                rRow[base + d] += w * bRow[d];
        }
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::hcResidualInjectAndNorm(
    BufferId resHc,
    BufferId normOut,
    BufferId blockOut,
    BufferId loInject,
    BufferId normWeight,
    std::size_t loDim,
    std::size_t hcCount,
    std::size_t hiddenDim,
    bool weightBroadcast,
    float eps,
    std::size_t weightGroups,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(ErrorCode::InvalidParameter);
    const std::size_t groups = (weightGroups == 0) ? hcCount : weightGroups;
    const auto hcElems = checkedMul(hcCount, hiddenDim);
    const std::size_t loStride = loDim + hcCount;
    const auto totalElems = hcElems ? checkedMul(batch, *hcElems) : std::nullopt;
    const auto hcBytes = totalElems ? floatBytes(*totalElems) : std::nullopt;
    const auto hBytes = floatBytes(batch * hiddenDim);
    const auto loBytes = floatBytes(batch * loStride);
    const auto wElems = weightBroadcast ? std::optional<std::size_t>(hiddenDim) : checkedMul(groups, hiddenDim);
    const auto wBytes = wElems ? floatBytes(*wElems) : std::nullopt;
    if (!hcBytes || !hBytes || !loBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto rB = requireMutable(resHc, *hcBytes);
    auto nB = requireMutable(normOut, *hcBytes);
    auto bB = requireConst(blockOut, *hBytes);
    auto lB = requireConst(loInject, *loBytes);
    auto wB = requireConst(normWeight, *wBytes);
    if (!rB)
        return std::unexpected(rB.error());
    if (!nB)
        return std::unexpected(nB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!lB)
        return std::unexpected(lB.error());
    if (!wB)
        return std::unexpected(wB.error());
    auto* rP = reinterpret_cast<float*>((*rB)->data());
    auto* nP = reinterpret_cast<float*>((*nB)->data());
    const auto* bP = reinterpret_cast<const float*>((*bB)->data());
    const auto* lP = reinterpret_cast<const float*>((*lB)->data());
    const auto* wP = reinterpret_cast<const float*>((*wB)->data());
    const float invDim = 1.0F / static_cast<float>(hiddenDim);
    for (std::size_t t = 0; t < batch; ++t) {
        const float* bRow = bP + t * hiddenDim;
        const float* lRow = lP + t * loStride;
        for (std::size_t s = 0; s < hcCount; ++s) {
            const std::size_t g = t * hcCount + s;
            const std::size_t base = g * hiddenDim;
            const float injW = 2.0F / (1.0F + std::exp(-lRow[loDim + s]));
            float sumSq = 0.0F;
            for (std::size_t d = 0; d < hiddenDim; ++d) {
                const float v = rP[base + d] + injW * bRow[d];
                rP[base + d] = v;
                sumSq += v * v;
            }
            const float inv = 1.0F / std::sqrt(sumSq * invDim + eps);
            const std::size_t wBase = weightBroadcast ? 0 : ((g % groups) * hiddenDim);
            for (std::size_t d = 0; d < hiddenDim; ++d)
                nP[base + d] = rP[base + d] * inv * wP[wBase + d];
        }
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::moeTopKRouter(
    BufferId expertIdsOut,
    BufferId expertWeightsOut,
    BufferId routerLogits,
    std::size_t numExperts,
    std::size_t topK,
    std::size_t batch) noexcept
{
    if (numExperts == 0 || topK == 0 || topK > numExperts || topK > 16 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto idBytes = checkedMul(batch * topK, sizeof(std::uint32_t));
    const auto wBytes = floatBytes(batch * topK);
    const auto lBytes = floatBytes(batch * numExperts);
    if (!idBytes || !wBytes || !lBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto iB = requireMutable(expertIdsOut, *idBytes);
    auto wB = requireMutable(expertWeightsOut, *wBytes);
    auto lB = requireConst(routerLogits, *lBytes);
    if (!iB)
        return std::unexpected(iB.error());
    if (!wB)
        return std::unexpected(wB.error());
    if (!lB)
        return std::unexpected(lB.error());

    auto* idsAll = reinterpret_cast<std::uint32_t*>((*iB)->data());
    auto* wAll = reinterpret_cast<float*>((*wB)->data());
    const auto* lAll = reinterpret_cast<const float*>((*lB)->data());
    for (std::size_t t = 0; t < batch; ++t) {
        auto* idsP = idsAll + t * topK;
        auto* wP = wAll + t * topK;
        const auto* lP = lAll + t * numExperts;
        float maxLogit = lP[0];
        for (std::size_t e = 1; e < numExperts; ++e)
            maxLogit = std::max(maxLogit, lP[e]);
        float sumExp = 0.0F;
        for (std::size_t e = 0; e < numExperts; ++e)
            sumExp += std::exp(lP[e] - maxLogit);
        const float invSum = (sumExp > 0.0F) ? (1.0F / sumExp) : 0.0F;

        float topSum = 0.0F;
        for (std::size_t k = 0; k < topK; ++k) {
            std::uint32_t bestIdx = 0;
            float bestProb = -1.0F;
            for (std::size_t e = 0; e < numExperts; ++e) {
                bool used = false;
                for (std::size_t p = 0; p < k; ++p) {
                    if (idsP[p] == static_cast<std::uint32_t>(e)) {
                        used = true;
                        break;
                    }
                }
                if (used)
                    continue;
                const float prob = std::exp(lP[e] - maxLogit) * invSum;
                if (prob > bestProb) {
                    bestProb = prob;
                    bestIdx = static_cast<std::uint32_t>(e);
                }
            }
            idsP[k] = bestIdx;
            wP[k] = bestProb;
            topSum += bestProb;
        }
        const float invTop = (topSum > 0.0F) ? (1.0F / topSum) : 0.0F;
        for (std::size_t k = 0; k < topK; ++k)
            wP[k] *= invTop;
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::moeMatVec(
    BufferId dst,
    BufferId weights,
    Gguf::TensorType weightType,
    BufferId x,
    BufferId expertIds,
    std::size_t rows,
    std::size_t cols,
    std::size_t activeCount,
    bool xStrided,
    std::size_t xGroupSize) noexcept
{
    if (rows == 0 || cols == 0 || activeCount == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    std::size_t blockElems = 1;
    std::size_t blockBytes = 4;
    switch (weightType) {
    case Gguf::TensorType::F32:
        blockElems = 1;
        blockBytes = 4;
        break;
    case Gguf::TensorType::Q8_0:
        blockElems = Gguf::q80BlockElements;
        blockBytes = Gguf::q80BlockBytes;
        break;
    case Gguf::TensorType::Q4_K:
        blockElems = Gguf::superBlockElements;
        blockBytes = Gguf::q4KBlockBytes;
        break;
    case Gguf::TensorType::Q5_K:
        blockElems = Gguf::superBlockElements;
        blockBytes = Gguf::q5KBlockBytes;
        break;
    case Gguf::TensorType::Q6_K:
        blockElems = Gguf::superBlockElements;
        blockBytes = Gguf::q6KBlockBytes;
        break;
    case Gguf::TensorType::IQ4_XS:
        blockElems = Gguf::iq4XsBlockElements;
        blockBytes = Gguf::iq4XsBlockBytes;
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::BF16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
        return std::unexpected(ErrorCode::NotSupported);
    }
    if ((cols % blockElems) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t groupSize = (xGroupSize > 0) ? xGroupSize : (xStrided ? 1 : activeCount);
    const std::size_t xTokens = (activeCount + groupSize - 1) / groupSize;
    const std::size_t rowBytes = (cols / blockElems) * blockBytes;
    const auto dBytes = floatBytes(activeCount * rows);
    const auto xBytes = floatBytes(xTokens * cols);
    const auto idBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!dBytes || !xBytes || !idBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dst, *dBytes);
    auto wB = requireConst(weights, rowBytes * rows);
    auto xB = requireConst(x, *xBytes);
    auto iB = requireConst(expertIds, *idBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!wB)
        return std::unexpected(wB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!iB)
        return std::unexpected(iB.error());

    auto* outP = reinterpret_cast<float*>((*dB)->data());
    const auto* wData = (*wB)->data();
    const std::size_t wSize = (*wB)->size();
    const auto* xP = reinterpret_cast<const float*>((*xB)->data());
    const auto* idsP = reinterpret_cast<const std::uint32_t*>((*iB)->data());
    const std::size_t expertBytes = rows * rowBytes;

    for (std::size_t k = 0; k < activeCount; ++k) {
        const std::size_t e = idsP[k];
        if ((e + 1) * expertBytes > wSize)
            return std::unexpected(ErrorCode::OutOfBounds);
        const std::byte* eBase = wData + e * expertBytes;
        const float* xSlice = xP + (k / groupSize) * cols;
        float* oSlice = outP + k * rows;
        for (std::size_t r = 0; r < rows; ++r)
            oSlice[r] = dotQuantizedRow(eBase + r * rowBytes, weightType, xSlice, cols);
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::moeWeightedCombine(
    BufferId dst,
    BufferId expertOuts,
    BufferId expertWeights,
    BufferId sharedOut,
    BufferId sharedGateLogit,
    std::size_t hiddenDim,
    std::size_t topK,
    std::size_t batch) noexcept
{
    if (hiddenDim == 0 || topK == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto hBytes = floatBytes(batch * hiddenDim);
    const auto eBytes = floatBytes(batch * topK * hiddenDim);
    const auto wBytes = floatBytes(batch * topK);
    const auto gBytes = floatBytes(batch);
    if (!hBytes || !eBytes || !wBytes || !gBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dst, *hBytes);
    auto eoB = requireConst(expertOuts, *eBytes);
    auto ewB = requireConst(expertWeights, *wBytes);
    auto sB = requireConst(sharedOut, *hBytes);
    auto sgB = requireConst(sharedGateLogit, *gBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!eoB)
        return std::unexpected(eoB.error());
    if (!ewB)
        return std::unexpected(ewB.error());
    if (!sB)
        return std::unexpected(sB.error());
    if (!sgB)
        return std::unexpected(sgB.error());

    auto* outP = reinterpret_cast<float*>((*dB)->data());
    const auto* eoP = reinterpret_cast<const float*>((*eoB)->data());
    const auto* ewP = reinterpret_cast<const float*>((*ewB)->data());
    const auto* sP = reinterpret_cast<const float*>((*sB)->data());
    const auto* sgP = reinterpret_cast<const float*>((*sgB)->data());

    for (std::size_t t = 0; t < batch; ++t) {
        const float shScale = 1.0F / (1.0F + std::exp(-sgP[t]));
        const std::size_t hBase = t * hiddenDim;
        const std::size_t wBase = t * topK;
        for (std::size_t d = 0; d < hiddenDim; ++d) {
            float acc = sP[hBase + d] * shScale;
            for (std::size_t k = 0; k < topK; ++k)
                acc += eoP[(wBase + k) * hiddenDim + d] * ewP[wBase + k];
            outP[hBase + d] = acc;
        }
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::moeFusedSwiGlu(
    BufferId dst,
    BufferId gateWeights,
    BufferId upWeights,
    Gguf::TensorType weightType,
    BufferId x,
    BufferId expertIds,
    std::size_t rows,
    std::size_t cols,
    std::size_t activeCount,
    std::size_t topK) noexcept
{
    if (rows == 0 || cols == 0 || activeCount == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    std::size_t blockElems = 1;
    std::size_t blockBytes = 4;
    switch (weightType) {
    case Gguf::TensorType::F32:
        blockElems = 1;
        blockBytes = 4;
        break;
    case Gguf::TensorType::Q8_0:
        blockElems = Gguf::q80BlockElements;
        blockBytes = Gguf::q80BlockBytes;
        break;
    case Gguf::TensorType::Q4_K:
        blockElems = Gguf::superBlockElements;
        blockBytes = Gguf::q4KBlockBytes;
        break;
    case Gguf::TensorType::Q5_K:
        blockElems = Gguf::superBlockElements;
        blockBytes = Gguf::q5KBlockBytes;
        break;
    case Gguf::TensorType::Q6_K:
        blockElems = Gguf::superBlockElements;
        blockBytes = Gguf::q6KBlockBytes;
        break;
    case Gguf::TensorType::IQ4_XS:
        blockElems = Gguf::iq4XsBlockElements;
        blockBytes = Gguf::iq4XsBlockBytes;
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::BF16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
        return std::unexpected(ErrorCode::NotSupported);
    }
    if ((cols % blockElems) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t rowBytes = (cols / blockElems) * blockBytes;
    const std::size_t effTopK = (topK > 0) ? topK : activeCount;
    const std::size_t xTokens = (activeCount + effTopK - 1) / effTopK;
    const auto dBytes = floatBytes(activeCount * rows);
    const auto xBytes = floatBytes(xTokens * cols);
    const auto idBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!dBytes || !xBytes || !idBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dst, *dBytes);
    auto gB = requireConst(gateWeights, 1);
    auto uB = requireConst(upWeights, 1);
    auto xB = requireConst(x, *xBytes);
    auto iB = requireConst(expertIds, *idBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!gB)
        return std::unexpected(gB.error());
    if (!uB)
        return std::unexpected(uB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!iB)
        return std::unexpected(iB.error());

    auto* outP = reinterpret_cast<float*>((*dB)->data());
    const std::byte* gData = (*gB)->data();
    const std::size_t gSize = (*gB)->size();
    const std::byte* uData = (*uB)->data();
    const std::size_t uSize = (*uB)->size();
    const auto* xP = reinterpret_cast<const float*>((*xB)->data());
    const auto* idsP = reinterpret_cast<const std::uint32_t*>((*iB)->data());
    const std::size_t expertBytes = rows * rowBytes;

    for (std::size_t k = 0; k < activeCount; ++k) {
        const std::size_t e = idsP[k];
        if ((e + 1) * expertBytes > gSize || (e + 1) * expertBytes > uSize)
            return std::unexpected(ErrorCode::OutOfBounds);
        const std::byte* gBase = gData + e * expertBytes;
        const std::byte* uBase = uData + e * expertBytes;
        const float* xSlice = xP + (k / effTopK) * cols;
        float* oSlice = outP + k * rows;
        for (std::size_t r = 0; r < rows; ++r) {
            const float g = dotQuantizedRow(gBase + r * rowBytes, weightType, xSlice, cols);
            const float u = dotQuantizedRow(uBase + r * rowBytes, weightType, xSlice, cols);
            oSlice[r] = (g / (1.0F + std::exp(-g))) * u;
        }
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::moeBuildExpertSchedule(
    BufferId expertOffsets,
    BufferId sortedSlots,
    BufferId expertIds,
    std::size_t activeCount,
    std::size_t numExperts) noexcept
{
    if (activeCount == 0 || numExperts == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto offBytes = checkedMul(numExperts + 1, sizeof(std::uint32_t));
    const auto slotBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!offBytes || !slotBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto offB = requireMutable(expertOffsets, *offBytes);
    auto slotB = requireMutable(sortedSlots, *slotBytes);
    auto idB = requireConst(expertIds, *slotBytes);
    if (!offB)
        return std::unexpected(offB.error());
    if (!slotB)
        return std::unexpected(slotB.error());
    if (!idB)
        return std::unexpected(idB.error());

    auto* offs = reinterpret_cast<std::uint32_t*>((*offB)->data());
    auto* slots = reinterpret_cast<std::uint32_t*>((*slotB)->data());
    const auto* ids = reinterpret_cast<const std::uint32_t*>((*idB)->data());

    // Build CSR offsets: count -> exclusive prefix sum -> scatter active slot indices.
    std::fill(offs, offs + numExperts + 1, 0U);
    for (std::size_t k = 0; k < activeCount; ++k) {
        if (ids[k] >= numExperts)
            return std::unexpected(ErrorCode::OutOfBounds);
        ++offs[ids[k] + 1];
    }
    for (std::size_t e = 0; e < numExperts; ++e)
        offs[e + 1] += offs[e];

    std::vector<std::uint32_t> cursor(offs, offs + numExperts);
    for (std::size_t k = 0; k < activeCount; ++k)
        slots[cursor[ids[k]]++] = static_cast<std::uint32_t>(k);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::moeGroupedFusedSwiGlu(
    BufferId dst,
    BufferId gateWeights,
    BufferId upWeights,
    Gguf::TensorType weightType,
    BufferId x,
    BufferId expertIds,
    BufferId expertOffsets,
    BufferId sortedSlots,
    std::size_t rows,
    std::size_t cols,
    std::size_t numExperts,
    std::size_t activeCount,
    std::size_t topK) noexcept
{
    if (rows == 0 || cols == 0 || numExperts == 0 || activeCount == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto offBytes = checkedMul(numExperts + 1, sizeof(std::uint32_t));
    const auto slotBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!offBytes || !slotBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    if (!requireConst(expertOffsets, *offBytes) || !requireConst(sortedSlots, *slotBytes))
        return std::unexpected(ErrorCode::InvalidBuffer);
    return moeFusedSwiGlu(dst, gateWeights, upWeights, weightType, x, expertIds, rows, cols, activeCount, topK);
}

std::expected<void, ErrorCode> CpuBackend::moeGroupedMatMul(
    BufferId dst,
    BufferId weights,
    Gguf::TensorType weightType,
    BufferId x,
    BufferId expertIds,
    BufferId expertOffsets,
    BufferId sortedSlots,
    std::size_t rows,
    std::size_t cols,
    std::size_t numExperts,
    std::size_t activeCount,
    std::size_t xGroupSize) noexcept
{
    if (rows == 0 || cols == 0 || numExperts == 0 || activeCount == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto offBytes = checkedMul(numExperts + 1, sizeof(std::uint32_t));
    const auto slotBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!offBytes || !slotBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    if (!requireConst(expertOffsets, *offBytes) || !requireConst(sortedSlots, *slotBytes))
        return std::unexpected(ErrorCode::InvalidBuffer);
    return moeMatVec(dst, weights, weightType, x, expertIds, rows, cols, activeCount, xGroupSize == 1, xGroupSize);
}

std::expected<void, ErrorCode> CpuBackend::flush() noexcept
{
    return { };
}

std::expected<void, ErrorCode> CpuBackend::f32ToF16(
    BufferId dstF16,
    BufferId srcF32,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto dBytes = checkedMul(count, sizeof(std::uint16_t));
    const auto sBytes = floatBytes(count);
    if (!dBytes || !sBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dstF16, *dBytes);
    auto sB = requireConst(srcF32, *sBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!sB)
        return std::unexpected(sB.error());
    auto* dst = reinterpret_cast<std::uint16_t*>((*dB)->data());
    const auto* src = reinterpret_cast<const float*>((*sB)->data());
    for (std::size_t i = 0; i < count; ++i)
        dst[i] = Gguf::float32ToFp16(src[i]);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::f16ToF32(
    BufferId dstF32,
    BufferId srcF16,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto dBytes = floatBytes(count);
    const auto sBytes = checkedMul(count, sizeof(std::uint16_t));
    if (!dBytes || !sBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dstF32, *dBytes);
    auto sB = requireConst(srcF16, *sBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!sB)
        return std::unexpected(sB.error());
    auto* dst = reinterpret_cast<float*>((*dB)->data());
    const auto* src = reinterpret_cast<const std::uint16_t*>((*sB)->data());
    for (std::size_t i = 0; i < count; ++i)
        dst[i] = Gguf::fp16ToFloat32(src[i]);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::headRmsNormRope(
    BufferId dst,
    BufferId src,
    BufferId weight,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t posStart,
    float freqBase,
    std::size_t ropeDim,
    std::size_t batch,
    float eps) noexcept
{
    if (auto ok = headRmsNorm(dst, src, weight, batch * numHeads, headDim, eps); !ok)
        return ok;
    return ropeBatch(dst, dst, numHeads, headDim, posStart, freqBase, ropeDim, batch);
}

std::expected<void, ErrorCode> CpuBackend::kNormRopeKvStore(
    BufferId kCache,
    BufferId vCache,
    BufferId kIn,
    BufferId vIn,
    BufferId kNormWeight,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t posStart,
    float freqBase,
    std::size_t ropeDim,
    std::size_t batch,
    float eps,
    KvCacheType kvType) noexcept
{
    const std::size_t kvDim = numKVHeads * headDim;
    const auto bytes = floatBytes(batch * kvDim);
    if (!bytes || numKVHeads == 0 || headDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    auto tmpId = allocate(*bytes);
    if (!tmpId)
        return std::unexpected(tmpId.error());
    auto res = headRmsNormRope(*tmpId, kIn, kNormWeight, numKVHeads, headDim, posStart, freqBase, ropeDim, batch, eps);
    if (res)
        res = kvCacheAppendBatch(kCache, vCache, *tmpId, vIn, posStart, kvDim, batch, kvType);
    (void)free(*tmpId);
    return res;
}

std::expected<void, ErrorCode> CpuBackend::mtpConcatHc(
    BufferId dst,
    BufferId eNorm,
    BufferId hNorm,
    std::size_t hcCount,
    std::size_t hiddenDim,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto bHc = checkedMul(batch, hcCount);
    const auto eElems = checkedMul(batch, hiddenDim);
    const auto hElems = bHc ? checkedMul(*bHc, hiddenDim) : std::nullopt;
    const auto dElems = hElems ? checkedMul(*hElems, 2) : std::nullopt;
    const auto eBytes = eElems ? floatBytes(*eElems) : std::nullopt;
    const auto hBytes = hElems ? floatBytes(*hElems) : std::nullopt;
    const auto dBytes = dElems ? floatBytes(*dElems) : std::nullopt;
    if (!eBytes || !hBytes || !dBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto dB = requireMutable(dst, *dBytes);
    auto eB = requireConst(eNorm, *eBytes);
    auto hB = requireConst(hNorm, *hBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!eB)
        return std::unexpected(eB.error());
    if (!hB)
        return std::unexpected(hB.error());
    auto* dPtr = reinterpret_cast<float*>((*dB)->data());
    const auto* ePtr = reinterpret_cast<const float*>((*eB)->data());
    const auto* hPtr = reinterpret_cast<const float*>((*hB)->data());
    for (std::size_t b = 0; b < batch; ++b) {
        const float* eRow = ePtr + b * hiddenDim;
        for (std::size_t s = 0; s < hcCount; ++s) {
            const std::size_t rowIdx = b * hcCount + s;
            const float* hRow = hPtr + rowIdx * hiddenDim;
            float* dRow = dPtr + rowIdx * (2 * hiddenDim);
            // Qwen4 graph_mtp concatenates e_norm FIRST, h_norm SECOND along dim 0.
            std::memcpy(dRow, eRow, hiddenDim * sizeof(float));
            std::memcpy(dRow + hiddenDim, hRow, hiddenDim * sizeof(float));
        }
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::qsaAppendAndPoolKeys(
    BufferId idxKPoolCache,
    BufferId idxKRawRing,
    BufferId kRaw,
    BufferId kNorm,
    std::size_t posStart,
    std::size_t batch,
    std::size_t idxDim,
    std::size_t compressRatio,
    std::size_t ropePosOffset,
    float thetaBase,
    std::size_t rotaryDim,
    float eps) noexcept
{
    if (batch == 0 || idxDim == 0 || (idxDim % 2) != 0 || compressRatio == 0 || compressRatio > 8
        || (16 % compressRatio) != 0 || rotaryDim > idxDim || (rotaryDim % 2) != 0
        || !(thetaBase > 0.0F) || !(eps > 0.0F)) {
        return std::unexpected(ErrorCode::InvalidShape);
    }
    const std::size_t endPos = posStart + batch;
    const std::size_t numPoolsAfter = endPos / compressRatio;
    const auto poolBytes = checkedMul(checkedMul(numPoolsAfter, idxDim).value_or(0), sizeof(std::uint16_t));
    const auto ringBytes = floatBytes(16 * idxDim);
    const auto kRawBytes = floatBytes(batch * idxDim);
    const auto normBytes = floatBytes(idxDim);
    if (!poolBytes || !ringBytes || !kRawBytes || !normBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto pB = requireMutable(idxKPoolCache, numPoolsAfter == 0 ? 0 : *poolBytes);
    auto rB = requireMutable(idxKRawRing, *ringBytes);
    auto kB = requireConst(kRaw, *kRawBytes);
    auto nB = requireConst(kNorm, *normBytes);
    if (!pB)
        return std::unexpected(pB.error());
    if (!rB)
        return std::unexpected(rB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!nB)
        return std::unexpected(nB.error());

    auto* poolPtr = reinterpret_cast<std::uint16_t*>((*pB)->data());
    auto* ringPtr = reinterpret_cast<float*>((*rB)->data());
    const auto* kPtr = reinterpret_cast<const float*>((*kB)->data());
    const auto* normPtr = reinterpret_cast<const float*>((*nB)->data());

    const std::size_t firstBlock = posStart / compressRatio;
    const std::size_t rot = (rotaryDim == 0) ? idxDim : rotaryDim;
    const std::size_t halfRot = rot / 2;
    const float invCr = 1.0F / static_cast<float>(compressRatio);
    std::vector<float> tmp(idxDim);

    for (std::size_t b = firstBlock; b < numPoolsAfter; ++b) {
        const std::size_t bStart = b * compressRatio;
        const std::size_t bEnd = bStart + compressRatio;
        if (bEnd <= posStart || bEnd > endPos)
            continue;
        std::fill(tmp.begin(), tmp.end(), 0.0F);
        for (std::size_t m = bStart; m < bEnd; ++m) {
            const float* src = (m < posStart)
                ? (ringPtr + (m & 15U) * idxDim)
                : (kPtr + (m - posStart) * idxDim);
            for (std::size_t d = 0; d < idxDim; ++d)
                tmp[d] += src[d];
        }
        float sumSq = 0.0F;
        for (std::size_t d = 0; d < idxDim; ++d) {
            tmp[d] *= invCr;
            sumSq += tmp[d] * tmp[d];
        }
        const float invRms = 1.0F / std::sqrt(sumSq / static_cast<float>(idxDim) + eps);
        for (std::size_t d = 0; d < idxDim; ++d)
            tmp[d] = tmp[d] * invRms * normPtr[d];

        const float ropePos = static_cast<float>(bStart + ropePosOffset);
        for (std::size_t i = 0; i < halfRot; ++i) {
            const float expVal = static_cast<float>(2 * i) / static_cast<float>(rot);
            const float angle = ropePos / std::pow(thetaBase, expVal);
            const float ca = std::cos(angle);
            const float sa = std::sin(angle);
            const float x0 = tmp[i];
            const float x1 = tmp[halfRot + i];
            tmp[i] = x0 * ca - x1 * sa;
            tmp[halfRot + i] = x0 * sa + x1 * ca;
        }
        std::uint16_t* dst = poolPtr + b * idxDim;
        for (std::size_t d = 0; d < idxDim; ++d)
            dst[d] = Gguf::float32ToFp16(tmp[d]);
    }

    const std::size_t startCopy = (batch > 16) ? (batch - 16) : 0;
    for (std::size_t t = startCopy; t < batch; ++t) {
        const std::size_t slot = (posStart + t) & 15U;
        std::memcpy(ringPtr + slot * idxDim, kPtr + t * idxDim, idxDim * sizeof(float));
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::qsaScoreAndSelectTopK(
    BufferId outSelectedIndices,
    BufferId outSelectedCounts,
    BufferId idxQ,
    BufferId idxKPoolCache,
    std::size_t posStart,
    std::size_t batch,
    std::size_t idxHeads,
    std::size_t idxDim,
    std::size_t compressRatio,
    std::size_t topK) noexcept
{
    if (batch == 0 || idxHeads == 0 || idxDim == 0 || compressRatio == 0 || topK < compressRatio)
        return std::unexpected(ErrorCode::InvalidShape);
    const std::size_t topPools = topK / compressRatio;
    const std::size_t maxSelected = topPools * compressRatio + (compressRatio - 1);
    const std::size_t maxPools = (posStart + batch) / compressRatio;
    const auto idxBytes = checkedMul(checkedMul(batch, maxSelected).value_or(0), sizeof(std::uint32_t));
    const auto cntBytes = checkedMul(batch, sizeof(std::uint32_t));
    const auto qBytes = floatBytes(batch * idxHeads * idxDim);
    const auto poolBytes = checkedMul(checkedMul(maxPools, idxDim).value_or(0), sizeof(std::uint16_t));
    if (!idxBytes || !cntBytes || !qBytes || !poolBytes)
        return std::unexpected(ErrorCode::InvalidSize);
    auto outIB = requireMutable(outSelectedIndices, *idxBytes);
    auto outCB = requireMutable(outSelectedCounts, *cntBytes);
    auto qB = requireConst(idxQ, *qBytes);
    auto pB = requireConst(idxKPoolCache, maxPools == 0 ? 0 : *poolBytes);
    if (!outIB)
        return std::unexpected(outIB.error());
    if (!outCB)
        return std::unexpected(outCB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!pB)
        return std::unexpected(pB.error());

    auto* outIdx = reinterpret_cast<std::uint32_t*>((*outIB)->data());
    auto* outCnt = reinterpret_cast<std::uint32_t*>((*outCB)->data());
    const auto* qPtr = reinterpret_cast<const float*>((*qB)->data());
    const auto* poolPtr = reinterpret_cast<const std::uint16_t*>((*pB)->data());
    const float invSqrt = 1.0F / std::sqrt(static_cast<float>(idxDim));

    std::vector<std::pair<float, std::uint32_t>> scored;
    std::vector<std::uint32_t> picked;
    for (std::size_t t = 0; t < batch; ++t) {
        const std::size_t tokPos = posStart + t;
        const std::size_t seqLen = tokPos + 1;
        const std::size_t numPools = seqLen / compressRatio;
        const std::size_t tailLen = seqLen % compressRatio;
        std::uint32_t* dst = outIdx + t * maxSelected;

        if (numPools <= topPools) {
            for (std::size_t p = 0; p < seqLen; ++p)
                dst[p] = static_cast<std::uint32_t>(p);
            outCnt[t] = static_cast<std::uint32_t>(seqLen);
            continue;
        }

        scored.resize(numPools);
        const float* qTok = qPtr + t * idxHeads * idxDim;
        for (std::size_t b = 0; b < numPools; ++b) {
            const std::uint16_t* kRow = poolPtr + b * idxDim;
            float sum = 0.0F;
            for (std::size_t h = 0; h < idxHeads; ++h) {
                const float* qh = qTok + h * idxDim;
                float d = 0.0F;
                for (std::size_t i = 0; i < idxDim; ++i)
                    d += qh[i] * Gguf::fp16ToFloat32(kRow[i]);
                if (d > 0.0F)
                    sum += d;
            }
            scored[b] = { sum * invSqrt, static_cast<std::uint32_t>(b) };
        }
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(topPools), scored.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first)
                    return a.first > b.first;
                return a.second < b.second;
            });
        picked.resize(topPools);
        for (std::size_t i = 0; i < topPools; ++i)
            picked[i] = scored[i].second;
        std::sort(picked.begin(), picked.end());

        std::size_t outPos = 0;
        for (const std::uint32_t b : picked) {
            const std::uint32_t base = b * static_cast<std::uint32_t>(compressRatio);
            for (std::size_t m = 0; m < compressRatio; ++m)
                dst[outPos++] = base + static_cast<std::uint32_t>(m);
        }
        const std::uint32_t tailBase = static_cast<std::uint32_t>(numPools * compressRatio);
        for (std::size_t m = 0; m < tailLen; ++m)
            dst[outPos++] = tailBase + static_cast<std::uint32_t>(m);
        outCnt[t] = static_cast<std::uint32_t>(outPos);
    }
    return { };
}

namespace {

    float readKvElemOracle(const std::byte* cache, std::size_t rowBytes, std::size_t headBytes, std::size_t pos, std::size_t kvh, std::size_t d, KvCacheType kvType) noexcept
    {
        const std::byte* headPtr = cache + pos * rowBytes + kvh * headBytes;
        switch (kvType) {
        case KvCacheType::F32: {
            float v = 0.0F;
            std::memcpy(&v, headPtr + d * 4, 4);
            return v;
        }
        case KvCacheType::F16: {
            std::uint16_t h = 0;
            std::memcpy(&h, headPtr + d * 2, 2);
            return Gguf::fp16ToFloat32(h);
        }
        case KvCacheType::Q8_0: {
            const std::size_t blk = d >> 5;
            const std::size_t lane = d & 31U;
            const std::byte* bp = headPtr + blk * 34U;
            std::uint16_t dh = 0;
            std::memcpy(&dh, bp, 2);
            std::int8_t qv = 0;
            std::memcpy(&qv, bp + 2 + lane, 1);
            return Gguf::fp16ToFloat32(dh) * static_cast<float>(qv);
        }
        case KvCacheType::Q4_0: {
            const std::size_t blk = d >> 5;
            const std::size_t lane = d & 31U;
            const std::byte* bp = headPtr + blk * 18U;
            std::uint16_t dh = 0;
            std::memcpy(&dh, bp, 2);
            const auto packed = static_cast<std::uint8_t>(bp[2 + (lane & 15U)]);
            const int nib = (lane < 16U) ? static_cast<int>(packed & 0x0FU) : static_cast<int>(packed >> 4U);
            return Gguf::fp16ToFloat32(dh) * static_cast<float>(nib - 8);
        }
        }
        return 0.0F;
    }

} // namespace

std::expected<void, ErrorCode> CpuBackend::gqaAttentionSparse(
    BufferId out,
    BufferId q,
    BufferId kCache,
    BufferId vCache,
    BufferId selectedIndices,
    BufferId selectedCount,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t maxSelected,
    float scale,
    KvCacheType kvType)
{
    return gqaAttentionBatchSparse(out, q, kCache, vCache, selectedIndices, selectedCount, maxSelected, numQHeads, numKVHeads, headDim, 1, scale, kvType);
}

std::expected<void, ErrorCode> CpuBackend::gqaAttentionBatchSparse(
    BufferId out,
    BufferId q,
    BufferId kCache,
    BufferId vCache,
    BufferId selectedIndices,
    BufferId selectedCounts,
    std::size_t maxSelected,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t batch,
    float scale,
    KvCacheType kvType)
{
    if (batch == 0 || numQHeads == 0 || numKVHeads == 0 || headDim == 0 || maxSelected == 0
        || (numQHeads % numKVHeads) != 0 || !std::isfinite(scale)) {
        return std::unexpected(ErrorCode::InvalidShape);
    }
    const std::size_t kvDim = numKVHeads * headDim;
    const std::size_t rowBytes = kvCacheRowBytes(kvType, kvDim);
    const std::size_t headBytes = kvCacheRowBytes(kvType, headDim);
    const auto qBytes = floatBytes(batch * numQHeads * headDim);
    const auto iBytes = checkedMul(checkedMul(batch, maxSelected).value_or(0), sizeof(std::uint32_t));
    const auto cBytes = checkedMul(batch, sizeof(std::uint32_t));
    if (!qBytes || !iBytes || !cBytes || rowBytes == 0)
        return std::unexpected(ErrorCode::InvalidSize);
    auto oB = requireMutable(out, *qBytes);
    auto qB = requireConst(q, *qBytes);
    auto kB = requireConst(kCache, rowBytes);
    auto vB = requireConst(vCache, rowBytes);
    auto iB = requireConst(selectedIndices, *iBytes);
    auto cB = requireConst(selectedCounts, *cBytes);
    if (!oB)
        return std::unexpected(oB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!iB)
        return std::unexpected(iB.error());
    if (!cB)
        return std::unexpected(cB.error());

    auto* outPtr = reinterpret_cast<float*>((*oB)->data());
    const auto* qPtr = reinterpret_cast<const float*>((*qB)->data());
    const std::byte* kPtr = (*kB)->data();
    const std::byte* vPtr = (*vB)->data();
    const auto* idxPtr = reinterpret_cast<const std::uint32_t*>((*iB)->data());
    const auto* cntPtr = reinterpret_cast<const std::uint32_t*>((*cB)->data());
    const std::size_t kRows = (*kB)->size() / rowBytes;
    const std::size_t vRows = (*vB)->size() / rowBytes;
    const std::size_t maxValidPos = std::min(kRows, vRows);
    const std::size_t groupSize = numQHeads / numKVHeads;

    std::vector<float> scores;
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t count = cntPtr[b];
        if (count == 0 || count > maxSelected)
            return std::unexpected(ErrorCode::InvalidShape);
        scores.resize(count);
        const std::uint32_t* tokIdx = idxPtr + b * maxSelected;
        for (std::size_t i = 0; i < count; ++i) {
            if (tokIdx[i] >= maxValidPos)
                return std::unexpected(ErrorCode::OutOfBounds);
        }
        for (std::size_t qh = 0; qh < numQHeads; ++qh) {
            const std::size_t kvh = qh / groupSize;
            const float* qhPtr = qPtr + (b * numQHeads + qh) * headDim;
            float* oPtr = outPtr + (b * numQHeads + qh) * headDim;
            float maxScore = -std::numeric_limits<float>::infinity();
            for (std::size_t i = 0; i < count; ++i) {
                const std::size_t pos = tokIdx[i];
                float dot = 0.0F;
                for (std::size_t d = 0; d < headDim; ++d)
                    dot += qhPtr[d] * readKvElemOracle(kPtr, rowBytes, headBytes, pos, kvh, d, kvType);
                const float s = dot * scale;
                scores[i] = s;
                if (s > maxScore)
                    maxScore = s;
            }
            float sumExp = 0.0F;
            for (std::size_t i = 0; i < count; ++i) {
                scores[i] = std::exp(scores[i] - maxScore);
                sumExp += scores[i];
            }
            const float inv = (sumExp > 0.0F) ? (1.0F / sumExp) : 0.0F;
            std::fill(oPtr, oPtr + headDim, 0.0F);
            for (std::size_t i = 0; i < count; ++i) {
                const float w = scores[i] * inv;
                const std::size_t pos = tokIdx[i];
                for (std::size_t d = 0; d < headDim; ++d)
                    oPtr[d] += w * readKvElemOracle(vPtr, rowBytes, headBytes, pos, kvh, d, kvType);
            }
        }
    }
    return { };
}

} // namespace Compute
