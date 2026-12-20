// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-001, COMP-002, COMP-003, COMP-005.
#include "compute/CpuBackend.hpp"

#include "amd/zen3/Zen3Kernels.hpp"
#include "amd/zen3/qwen/qwen35/Zen3Qwen35Kernels.hpp"
#include "generic/CoreKernels.hpp"
#include "generic/QuantKernels.hpp"
#include "generic/qwen/qwen35/Qwen35Kernels.hpp"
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
    float scale)
{
    if (numQHeads == 0 || numKVHeads == 0 || headDim == 0 || seqLen == 0 || (numQHeads % numKVHeads) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(scale > 0.0F) || !std::isfinite(scale))
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto qElems = checkedMul(numQHeads, headDim);
    const auto kvDim = checkedMul(numKVHeads, headDim);
    const auto cacheElems = kvDim ? checkedMul(seqLen, *kvDim) : std::nullopt;
    if (!qElems || !kvDim || !cacheElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto qBytes = floatBytes(*qElems);
    const auto cBytes = floatBytes(*cacheElems);
    if (!qBytes || !cBytes)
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
    std::size_t kvDim) noexcept
{
    if (kvDim == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto posPlusOne = position < std::numeric_limits<std::size_t>::max() ? std::optional<std::size_t>(position + 1) : std::nullopt;
    const auto cacheElems = posPlusOne ? checkedMul(*posPlusOne, kvDim) : std::nullopt;
    if (!cacheElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto cBytes = floatBytes(*cacheElems);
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
    Kernels::Generic::kvCacheAppend(**kcBuf, **vcBuf, **kvBuf, **vvBuf, position, kvDim);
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
    std::size_t batch) noexcept
{
    if (kvDim == 0 || batch == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (batch > std::numeric_limits<std::size_t>::max() - posStart)
        return std::unexpected(ErrorCode::OutOfBounds);
    const auto cacheElems = checkedMul(posStart + batch, kvDim);
    const auto vecElems = checkedMul(batch, kvDim);
    const auto cBytes = cacheElems ? floatBytes(*cacheElems) : std::nullopt;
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
    Kernels::Generic::kvCacheAppendBatch(**kcBuf, **vcBuf, **kvBuf, **vvBuf, posStart, kvDim, batch);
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
    float scale)
{
    if (numQHeads == 0 || numKVHeads == 0 || headDim == 0 || batch == 0 || (numQHeads % numKVHeads) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!(scale > 0.0F) || !std::isfinite(scale))
        return std::unexpected(ErrorCode::InvalidParameter);
    if (batch > std::numeric_limits<std::size_t>::max() - posStart)
        return std::unexpected(ErrorCode::OutOfBounds);
    const auto qDim = checkedMul(numQHeads, headDim);
    const auto kvDim = checkedMul(numKVHeads, headDim);
    const auto qElems = qDim ? checkedMul(batch, *qDim) : std::nullopt;
    const auto cacheElems = kvDim ? checkedMul(posStart + batch, *kvDim) : std::nullopt;
    const auto qBytes = qElems ? floatBytes(*qElems) : std::nullopt;
    const auto cBytes = cacheElems ? floatBytes(*cacheElems) : std::nullopt;
    if (!qBytes || !cBytes)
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

} // namespace Compute
