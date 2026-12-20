// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-001, COMP-002, COMP-003.
#include "compute/CpuBackend.hpp"

#include "gguf/Quant.hpp"
#include "gguf/Types.hpp"

#include <algorithm>
#include <array>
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

} // namespace

CpuBackend::CpuBackend()
    : m_info(BackendInfo {
          .kind = BackendKind::CpuReference,
          .name = "cpu-reference",
          .deviceName = "ISO C++23 Portable CPU Reference" })
{
}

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
    const auto it = (dst == invalidBufferId) ? m_buffers.end() : m_buffers.find(dst.value);
    if (it == m_buffers.end())
        return std::unexpected(ErrorCode::InvalidBuffer);
    if (dstOffset > it->second.size() || src.size() > it->second.size() - dstOffset)
        return std::unexpected(ErrorCode::OutOfBounds);
    if (!src.empty())
        std::memcpy(it->second.data() + dstOffset, src.data(), src.size());
    return { };
}

std::expected<void, ErrorCode> CpuBackend::download(
    BufferId src,
    std::span<std::byte> dst,
    std::size_t srcOffset) const noexcept
{
    const auto it = (src == invalidBufferId) ? m_buffers.end() : m_buffers.find(src.value);
    if (it == m_buffers.end())
        return std::unexpected(ErrorCode::InvalidBuffer);
    if (srcOffset > it->second.size() || dst.size() > it->second.size() - srcOffset)
        return std::unexpected(ErrorCode::OutOfBounds);
    if (!dst.empty())
        std::memcpy(dst.data(), it->second.data() + srcOffset, dst.size());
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

    for (std::size_t i = 0; i < count; ++i)
        writeFloat(**dstBuf, i, readFloat(**aBuf, i) + readFloat(**bBuf, i));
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
    if (!std::isfinite(eps) || eps <= 0.0F)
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

    double sumSq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double val = static_cast<double>(readFloat(**xBuf, i));
        sumSq += val * val;
    }
    const float invRms = 1.0F / std::sqrt(static_cast<float>(sumSq / static_cast<double>(count)) + eps);
    for (std::size_t i = 0; i < count; ++i)
        writeFloat(**dstBuf, i, readFloat(**xBuf, i) * invRms * readFloat(**wBuf, i));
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
    auto gateBuf = requireConst(gate, *bytes);
    auto upBuf = requireConst(up, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!gateBuf)
        return std::unexpected(gateBuf.error());
    if (!upBuf)
        return std::unexpected(upBuf.error());

    for (std::size_t i = 0; i < count; ++i) {
        const float g = readFloat(**gateBuf, i);
        const float silu = g / (1.0F + std::exp(-g));
        writeFloat(**dstBuf, i, silu * readFloat(**upBuf, i));
    }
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

    float maxVal = readFloat(**xBuf, 0);
    for (std::size_t i = 1; i < count; ++i)
        maxVal = std::max(maxVal, readFloat(**xBuf, i));

    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float e = std::exp(readFloat(**xBuf, i) - maxVal);
        writeFloat(**dstBuf, i, e);
        sum += static_cast<double>(e);
    }
    const float invSum = 1.0F / static_cast<float>(sum);
    for (std::size_t i = 0; i < count; ++i)
        writeFloat(**dstBuf, i, readFloat(**dstBuf, i) * invSum);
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
    const std::size_t effectiveRotary = (rotaryDim == 0) ? headDim : rotaryDim;
    if (numHeads == 0 || headDim == 0 || (headDim % 2) != 0 || effectiveRotary == 0 || effectiveRotary > headDim || (effectiveRotary % 2) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (!std::isfinite(thetaBase) || thetaBase <= 0.0F)
        return std::unexpected(ErrorCode::InvalidParameter);

    const auto totalElems = checkedMul(numHeads, headDim);
    if (!totalElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto bytes = floatBytes(*totalElems);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *bytes);
    auto srcBuf = requireConst(src, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!srcBuf)
        return std::unexpected(srcBuf.error());

    const std::size_t half = effectiveRotary / 2;
    const double pos = static_cast<double>(position);
    const double base = static_cast<double>(thetaBase);

    for (std::size_t h = 0; h < numHeads; ++h) {
        const std::size_t headOffset = h * headDim;
        for (std::size_t i = 0; i < half; ++i) {
            const double expVal = static_cast<double>(2 * i) / static_cast<double>(effectiveRotary);
            const double angle = pos / std::pow(base, expVal);
            const float cosA = static_cast<float>(std::cos(angle));
            const float sinA = static_cast<float>(std::sin(angle));

            // Read before write so in-place dst == src is safe.
            const float x0 = readFloat(**srcBuf, headOffset + i);
            const float x1 = readFloat(**srcBuf, headOffset + half + i);
            writeFloat(**dstBuf, headOffset + i, x0 * cosA - x1 * sinA);
            writeFloat(**dstBuf, headOffset + half + i, x0 * sinA + x1 * cosA);
        }
        // Copy unrotated passthrough tail unchanged for partial RoPE (Qwen3.5-4B: rotaryDim=64, headDim=256).
        for (std::size_t i = effectiveRotary; i < headDim; ++i)
            writeFloat(**dstBuf, headOffset + i, readFloat(**srcBuf, headOffset + i));
    }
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
    const auto dstBytes = floatBytes(rows);
    const auto wBytes = floatBytes(*matElems);
    const auto vBytes = floatBytes(cols);
    if (!dstBytes || !wBytes || !vBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(weights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    for (std::size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const std::size_t rowOffset = r * cols;
        for (std::size_t c = 0; c < cols; ++c)
            acc += static_cast<double>(readFloat(**wBuf, rowOffset + c)) * static_cast<double>(readFloat(**vBuf, c));
        writeFloat(**dstBuf, r, static_cast<float>(acc));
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
    const auto dstBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dstBytes || !vBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(q4kWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    std::array<float, Gguf::superBlockElements> dequant { };
    for (std::size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ4K block { };
            const std::size_t byteOffset = (r * blocksPerRow + b) * Gguf::q4KBlockBytes;
            std::memcpy(&block, (*wBuf)->data() + byteOffset, sizeof(block));
            Gguf::dequantizeQ4K(block, dequant);

            const std::size_t colBase = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += static_cast<double>(dequant[i]) * static_cast<double>(readFloat(**vBuf, colBase + i));
        }
        writeFloat(**dstBuf, r, static_cast<float>(acc));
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
    const auto dstBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dstBytes || !vBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(q5kWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    std::array<float, Gguf::superBlockElements> dequant { };
    for (std::size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ5K block { };
            const std::size_t byteOffset = (r * blocksPerRow + b) * Gguf::q5KBlockBytes;
            std::memcpy(&block, (*wBuf)->data() + byteOffset, sizeof(block));
            Gguf::dequantizeQ5K(block, dequant);

            const std::size_t colBase = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += static_cast<double>(dequant[i]) * static_cast<double>(readFloat(**vBuf, colBase + i));
        }
        writeFloat(**dstBuf, r, static_cast<float>(acc));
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
    const auto dstBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dstBytes || !vBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(q6kWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    std::array<float, Gguf::superBlockElements> dequant { };
    for (std::size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ6K block { };
            const std::size_t byteOffset = (r * blocksPerRow + b) * Gguf::q6KBlockBytes;
            std::memcpy(&block, (*wBuf)->data() + byteOffset, sizeof(block));
            Gguf::dequantizeQ6K(block, dequant);

            const std::size_t colBase = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += static_cast<double>(dequant[i]) * static_cast<double>(readFloat(**vBuf, colBase + i));
        }
        writeFloat(**dstBuf, r, static_cast<float>(acc));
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

    const auto vecBytes = floatBytes(*vecElems);
    const auto stateBytes = floatBytes(*stateElems);
    const auto headBytes = floatBytes(numHeads);
    if (!vecBytes || !stateBytes || !headBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto outBuf = requireMutable(out, *vecBytes);
    auto sBuf = requireMutable(stateBuf, *stateBytes);
    auto qBuf = requireConst(q, *vecBytes);
    auto kBuf = requireConst(k, *vecBytes);
    auto vBuf = requireConst(v, *vecBytes);
    auto decayBuf = requireConst(decay, *headBytes);
    auto betaBuf = requireConst(beta, *headBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!qBuf)
        return std::unexpected(qBuf.error());
    if (!kBuf)
        return std::unexpected(kBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    if (!decayBuf)
        return std::unexpected(decayBuf.error());
    if (!betaBuf)
        return std::unexpected(betaBuf.error());

    for (std::size_t h = 0; h < numHeads; ++h) {
        const float g = readFloat(**decayBuf, h);
        const float b = readFloat(**betaBuf, h);
        const std::size_t vecBase = h * headDim;
        const std::size_t sBase = h * headDim * headDim;

        // 1. Apply scalar decay: S <- g * S.
        for (std::size_t idx = 0; idx < headDim * headDim; ++idx)
            writeFloat(**sBuf, sBase + idx, g * readFloat(**sBuf, sBase + idx));

        // 2. For each value column j: e_j = v_j - sum_i S[i, j] * k_i; S[i, j] += b * k_i * e_j.
        for (std::size_t j = 0; j < headDim; ++j) {
            double pred = 0.0;
            for (std::size_t i = 0; i < headDim; ++i)
                pred += static_cast<double>(readFloat(**sBuf, sBase + i * headDim + j)) * static_cast<double>(readFloat(**kBuf, vecBase + i));
            const float err = readFloat(**vBuf, vecBase + j) - static_cast<float>(pred);
            for (std::size_t i = 0; i < headDim; ++i) {
                const std::size_t sIdx = sBase + i * headDim + j;
                const float updated = readFloat(**sBuf, sIdx) + b * readFloat(**kBuf, vecBase + i) * err;
                writeFloat(**sBuf, sIdx, updated);
            }
        }

        // 3. Query readout: out_j = sum_i S[i, j] * q_i.
        for (std::size_t j = 0; j < headDim; ++j) {
            double acc = 0.0;
            for (std::size_t i = 0; i < headDim; ++i)
                acc += static_cast<double>(readFloat(**sBuf, sBase + i * headDim + j)) * static_cast<double>(readFloat(**qBuf, vecBase + i));
            writeFloat(**outBuf, vecBase + j, static_cast<float>(acc));
        }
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
    if (!std::isfinite(scale))
        return std::unexpected(ErrorCode::InvalidParameter);

    const auto qElems = checkedMul(numQHeads, headDim);
    const auto kvHeadDim = checkedMul(numKVHeads, headDim);
    const auto kvElems = kvHeadDim ? checkedMul(seqLen, *kvHeadDim) : std::nullopt;
    if (!qElems || !kvElems)
        return std::unexpected(ErrorCode::InvalidSize);

    const auto qBytes = floatBytes(*qElems);
    const auto kvBytes = floatBytes(*kvElems);
    if (!qBytes || !kvBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto outBuf = requireMutable(out, *qBytes);
    auto qBuf = requireConst(q, *qBytes);
    auto kBuf = requireConst(kCache, *kvBytes);
    auto vBuf = requireConst(vCache, *kvBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!qBuf)
        return std::unexpected(qBuf.error());
    if (!kBuf)
        return std::unexpected(kBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    const std::size_t groupSize = numQHeads / numKVHeads;
    std::vector<float> scores(seqLen, 0.0F);

    for (std::size_t qh = 0; qh < numQHeads; ++qh) {
        const std::size_t kvh = qh / groupSize;
        const std::size_t qBase = qh * headDim;

        float maxScore = -std::numeric_limits<float>::infinity();
        for (std::size_t t = 0; t < seqLen; ++t) {
            const std::size_t kvBase = (t * numKVHeads + kvh) * headDim;
            double dot = 0.0;
            for (std::size_t d = 0; d < headDim; ++d)
                dot += static_cast<double>(readFloat(**qBuf, qBase + d)) * static_cast<double>(readFloat(**kBuf, kvBase + d));
            const float s = static_cast<float>(dot) * scale;
            scores[t] = s;
            maxScore = std::max(maxScore, s);
        }

        double denom = 0.0;
        for (std::size_t t = 0; t < seqLen; ++t) {
            scores[t] = std::exp(scores[t] - maxScore);
            denom += static_cast<double>(scores[t]);
        }
        const float invDenom = 1.0F / static_cast<float>(denom);
        for (std::size_t t = 0; t < seqLen; ++t)
            scores[t] *= invDenom;

        for (std::size_t d = 0; d < headDim; ++d) {
            double acc = 0.0;
            for (std::size_t t = 0; t < seqLen; ++t) {
                const std::size_t kvBase = (t * numKVHeads + kvh) * headDim;
                acc += static_cast<double>(scores[t]) * static_cast<double>(readFloat(**vBuf, kvBase + d));
            }
            writeFloat(**outBuf, qBase + d, static_cast<float>(acc));
        }
    }
    return { };
}

} // namespace Compute
