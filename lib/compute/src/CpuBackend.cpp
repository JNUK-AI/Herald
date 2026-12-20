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

    const auto halfBytes = floatBytes(*halfElems);
    const auto srcBytes = floatBytes(*srcElems);
    if (!halfBytes || !srcBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto firstBuf = requireMutable(firstOut, *halfBytes);
    auto secondBuf = requireMutable(secondOut, *halfBytes);
    auto srcBuf = requireConst(src, *srcBytes);
    if (!firstBuf)
        return std::unexpected(firstBuf.error());
    if (!secondBuf)
        return std::unexpected(secondBuf.error());
    if (!srcBuf)
        return std::unexpected(srcBuf.error());

    for (std::size_t g = 0; g < numGroups; ++g) {
        const std::size_t dstBase = g * halfWidth;
        const std::size_t srcBase = 2 * g * halfWidth;
        for (std::size_t i = 0; i < halfWidth; ++i) {
            writeFloat(**firstBuf, dstBase + i, readFloat(**srcBuf, srcBase + i));
            writeFloat(**secondBuf, dstBase + i, readFloat(**srcBuf, srcBase + halfWidth + i));
        }
    }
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
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(ErrorCode::InvalidParameter);

    const auto totalElems = checkedMul(numHeads, headDim);
    if (!totalElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto totalBytes = floatBytes(*totalElems);
    const auto wBytes = floatBytes(headDim);
    if (!totalBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *totalBytes);
    auto srcBuf = requireConst(src, *totalBytes);
    auto wBuf = requireConst(weight, *wBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!srcBuf)
        return std::unexpected(srcBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    for (std::size_t h = 0; h < numHeads; ++h) {
        const std::size_t base = h * headDim;
        double sumSq = 0.0;
        for (std::size_t i = 0; i < headDim; ++i) {
            const double val = static_cast<double>(readFloat(**srcBuf, base + i));
            sumSq += val * val;
        }
        const float invRms = 1.0F / std::sqrt(static_cast<float>(sumSq / static_cast<double>(headDim)) + eps);
        for (std::size_t i = 0; i < headDim; ++i)
            writeFloat(**dstBuf, base + i, readFloat(**srcBuf, base + i) * invRms * readFloat(**wBuf, i));
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::sigmoidMul(
    BufferId dst,
    BufferId a,
    BufferId gate,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *bytes);
    auto aBuf = requireConst(a, *bytes);
    auto gateBuf = requireConst(gate, *bytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!aBuf)
        return std::unexpected(aBuf.error());
    if (!gateBuf)
        return std::unexpected(gateBuf.error());

    for (std::size_t i = 0; i < count; ++i) {
        const float g = readFloat(**gateBuf, i);
        const float sig = 1.0F / (1.0F + std::exp(-g));
        writeFloat(**dstBuf, i, readFloat(**aBuf, i) * sig);
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::kvCacheAppend(
    BufferId kCache,
    BufferId vCache,
    BufferId kSrc,
    BufferId vSrc,
    std::size_t position,
    std::size_t kvDim) noexcept
{
    if (kvDim == 0)
        return std::unexpected(ErrorCode::InvalidShape);

    const auto nextPos = (position < std::numeric_limits<std::size_t>::max())
        ? std::optional<std::size_t>(position + 1)
        : std::nullopt;
    const auto cacheElems = nextPos ? checkedMul(*nextPos, kvDim) : std::nullopt;
    if (!cacheElems)
        return std::unexpected(ErrorCode::InvalidSize);

    const auto cacheBytes = floatBytes(*cacheElems);
    const auto srcBytes = floatBytes(kvDim);
    if (!cacheBytes || !srcBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto kCacheBuf = requireMutable(kCache, *cacheBytes);
    auto vCacheBuf = requireMutable(vCache, *cacheBytes);
    auto kSrcBuf = requireConst(kSrc, *srcBytes);
    auto vSrcBuf = requireConst(vSrc, *srcBytes);
    if (!kCacheBuf)
        return std::unexpected(kCacheBuf.error());
    if (!vCacheBuf)
        return std::unexpected(vCacheBuf.error());
    if (!kSrcBuf)
        return std::unexpected(kSrcBuf.error());
    if (!vSrcBuf)
        return std::unexpected(vSrcBuf.error());

    const std::size_t byteOffset = position * kvDim * sizeof(float);
    std::memcpy((*kCacheBuf)->data() + byteOffset, (*kSrcBuf)->data(), *srcBytes);
    std::memcpy((*vCacheBuf)->data() + byteOffset, (*vSrcBuf)->data(), *srcBytes);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::causalConv1dSilu(
    BufferId out,
    BufferId convState,
    BufferId input,
    BufferId weights,
    std::size_t convDim,
    std::size_t kernelSize) noexcept
{
    if (convDim == 0 || kernelSize < 2)
        return std::unexpected(ErrorCode::InvalidShape);

    const std::size_t stateWidth = kernelSize - 1;
    const auto stateElems = checkedMul(convDim, stateWidth);
    const auto wElems = checkedMul(convDim, kernelSize);
    if (!stateElems || !wElems)
        return std::unexpected(ErrorCode::InvalidSize);

    const auto vecBytes = floatBytes(convDim);
    const auto stateBytes = floatBytes(*stateElems);
    const auto wBytes = floatBytes(*wElems);
    if (!vecBytes || !stateBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto outBuf = requireMutable(out, *vecBytes);
    auto stateBuf = requireMutable(convState, *stateBytes);
    auto inBuf = requireConst(input, *vecBytes);
    auto wBuf = requireConst(weights, *wBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!stateBuf)
        return std::unexpected(stateBuf.error());
    if (!inBuf)
        return std::unexpected(inBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    for (std::size_t c = 0; c < convDim; ++c) {
        const std::size_t sBase = c * stateWidth;
        const std::size_t wBase = c * kernelSize;
        const float x = readFloat(**inBuf, c);

        // Compute depthwise causal dot product over history + current input.
        double acc = 0.0;
        for (std::size_t k = 0; k < stateWidth; ++k)
            acc += static_cast<double>(readFloat(**stateBuf, sBase + k)) * static_cast<double>(readFloat(**wBuf, wBase + k));
        acc += static_cast<double>(x) * static_cast<double>(readFloat(**wBuf, wBase + stateWidth));

        // Shift state window left and append the current input.
        for (std::size_t k = 0; k + 1 < stateWidth; ++k)
            writeFloat(**stateBuf, sBase + k, readFloat(**stateBuf, sBase + k + 1));
        writeFloat(**stateBuf, sBase + stateWidth - 1, x);

        const float val = static_cast<float>(acc);
        writeFloat(**outBuf, c, val / (1.0F + std::exp(-val)));
    }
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
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(ErrorCode::InvalidParameter);

    const auto kElems = checkedMul(numKHeads, stateDim);
    const auto vElems = checkedMul(numVHeads, stateDim);
    const auto qkvElems = (kElems && vElems)
        ? ((2 * *kElems <= std::numeric_limits<std::size_t>::max() - *vElems && *kElems <= std::numeric_limits<std::size_t>::max() / 2)
                  ? std::optional<std::size_t>(2 * *kElems + *vElems)
                  : std::nullopt)
        : std::nullopt;
    if (!kElems || !vElems || !qkvElems)
        return std::unexpected(ErrorCode::InvalidSize);

    const auto vBytes = floatBytes(*vElems);
    const auto qkvBytes = floatBytes(*qkvElems);
    const auto hBytes = floatBytes(numVHeads);
    if (!vBytes || !qkvBytes || !hBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto qOutBuf = requireMutable(qOut, *vBytes);
    auto kOutBuf = requireMutable(kOut, *vBytes);
    auto vOutBuf = requireMutable(vOut, *vBytes);
    auto decayBuf = requireMutable(decayOut, *hBytes);
    auto betaOutBuf = requireMutable(betaOut, *hBytes);
    auto convBuf = requireConst(convQkv, *qkvBytes);
    auto alphaBuf = requireConst(alphaRaw, *hBytes);
    auto betaInBuf = requireConst(betaRaw, *hBytes);
    auto dtBuf = requireConst(dtBias, *hBytes);
    auto aBuf = requireConst(ssmA, *hBytes);
    if (!qOutBuf)
        return std::unexpected(qOutBuf.error());
    if (!kOutBuf)
        return std::unexpected(kOutBuf.error());
    if (!vOutBuf)
        return std::unexpected(vOutBuf.error());
    if (!decayBuf)
        return std::unexpected(decayBuf.error());
    if (!betaOutBuf)
        return std::unexpected(betaOutBuf.error());
    if (!convBuf)
        return std::unexpected(convBuf.error());
    if (!alphaBuf)
        return std::unexpected(alphaBuf.error());
    if (!betaInBuf)
        return std::unexpected(betaInBuf.error());
    if (!dtBuf)
        return std::unexpected(dtBuf.error());
    if (!aBuf)
        return std::unexpected(aBuf.error());

    const std::size_t kBaseOff = *kElems;
    const std::size_t vBaseOff = 2 * *kElems;
    const float qScale = 1.0F / std::sqrt(static_cast<float>(stateDim));

    for (std::size_t vh = 0; vh < numVHeads; ++vh) {
        // Qwen3.5-4B DeltaNet uses cyclic repeat/tile (vh % numKHeads) across V heads.
        const std::size_t kh = vh % numKHeads;
        const std::size_t qSrcBase = kh * stateDim;
        const std::size_t kSrcBase = kBaseOff + kh * stateDim;
        const std::size_t vSrcBase = vBaseOff + vh * stateDim;
        const std::size_t dstBase = vh * stateDim;

        double qSq = 0.0;
        double kSq = 0.0;
        for (std::size_t d = 0; d < stateDim; ++d) {
            const double qv = static_cast<double>(readFloat(**convBuf, qSrcBase + d));
            const double kv = static_cast<double>(readFloat(**convBuf, kSrcBase + d));
            qSq += qv * qv;
            kSq += kv * kv;
        }
        const float qInv = qScale / std::sqrt(static_cast<float>(qSq) + eps);
        const float kInv = 1.0F / std::sqrt(static_cast<float>(kSq) + eps);

        for (std::size_t d = 0; d < stateDim; ++d) {
            writeFloat(**qOutBuf, dstBase + d, readFloat(**convBuf, qSrcBase + d) * qInv);
            writeFloat(**kOutBuf, dstBase + d, readFloat(**convBuf, kSrcBase + d) * kInv);
            writeFloat(**vOutBuf, dstBase + d, readFloat(**convBuf, vSrcBase + d));
        }

        const float x = readFloat(**alphaBuf, vh) + readFloat(**dtBuf, vh);
        const float softplus = (x > 20.0F) ? x : std::log1p(std::exp(x));
        writeFloat(**decayBuf, vh, std::exp(readFloat(**aBuf, vh) * softplus));
        writeFloat(**betaOutBuf, vh, 1.0F / (1.0F + std::exp(-readFloat(**betaInBuf, vh))));
    }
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
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(ErrorCode::InvalidParameter);

    const auto totalElems = checkedMul(numHeads, headDim);
    if (!totalElems)
        return std::unexpected(ErrorCode::InvalidSize);
    const auto totalBytes = floatBytes(*totalElems);
    const auto wBytes = floatBytes(headDim);
    if (!totalBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *totalBytes);
    auto srcBuf = requireConst(src, *totalBytes);
    auto wBuf = requireConst(weight, *wBytes);
    auto gateBuf = requireConst(gate, *totalBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!srcBuf)
        return std::unexpected(srcBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!gateBuf)
        return std::unexpected(gateBuf.error());

    for (std::size_t h = 0; h < numHeads; ++h) {
        const std::size_t base = h * headDim;
        double sumSq = 0.0;
        for (std::size_t i = 0; i < headDim; ++i) {
            const double val = static_cast<double>(readFloat(**srcBuf, base + i));
            sumSq += val * val;
        }
        const float invRms = 1.0F / std::sqrt(static_cast<float>(sumSq / static_cast<double>(headDim)) + eps);
        for (std::size_t i = 0; i < headDim; ++i) {
            const float g = readFloat(**gateBuf, base + i);
            const float siluG = g / (1.0F + std::exp(-g));
            writeFloat(**dstBuf, base + i, readFloat(**srcBuf, base + i) * invRms * readFloat(**wBuf, i) * siluG);
        }
    }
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
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(ErrorCode::InvalidParameter);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto outBuf = requireMutable(normOut, *bytes);
    auto xBuf = requireMutable(xInOut, *bytes);
    auto rBuf = requireConst(residual, *bytes);
    auto wBuf = requireConst(weight, *bytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    if (!rBuf)
        return std::unexpected(rBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    double sumSq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float v = readFloat(**xBuf, i) + readFloat(**rBuf, i);
        writeFloat(**xBuf, i, v);
        sumSq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float invRms = 1.0F / std::sqrt(static_cast<float>(sumSq / static_cast<double>(count)) + eps);
    for (std::size_t i = 0; i < count; ++i)
        writeFloat(**outBuf, i, readFloat(**xBuf, i) * invRms * readFloat(**wBuf, i));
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
    const auto dstBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dstBytes || !vBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto gBuf = requireConst(gateWeights, *wBytes);
    auto uBuf = requireConst(upWeights, *wBytes);
    auto vBuf = requireConst(vec, *vBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());
    if (!uBuf)
        return std::unexpected(uBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    std::array<float, Gguf::superBlockElements> deqG { };
    std::array<float, Gguf::superBlockElements> deqU { };
    for (std::size_t r = 0; r < rows; ++r) {
        double accG = 0.0;
        double accU = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            const std::size_t byteOffset = (r * blocksPerRow + b) * Gguf::q4KBlockBytes;
            Gguf::BlockQ4K blkG { };
            Gguf::BlockQ4K blkU { };
            std::memcpy(&blkG, (*gBuf)->data() + byteOffset, sizeof(blkG));
            std::memcpy(&blkU, (*uBuf)->data() + byteOffset, sizeof(blkU));
            Gguf::dequantizeQ4K(blkG, deqG);
            Gguf::dequantizeQ4K(blkU, deqU);

            const std::size_t colBase = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i) {
                const double x = static_cast<double>(readFloat(**vBuf, colBase + i));
                accG += static_cast<double>(deqG[i]) * x;
                accU += static_cast<double>(deqU[i]) * x;
            }
        }
        const float g = static_cast<float>(accG);
        const float siluG = g / (1.0F + std::exp(-g));
        writeFloat(**dstBuf, r, siluG * static_cast<float>(accU));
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
    if (vocabSize == 0 || cols == 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);

    const auto matElems = checkedMul(vocabSize, cols);
    const auto dstBytes = floatBytes(cols);
    const auto wBytes = matElems ? floatBytes(*matElems) : std::nullopt;
    if (!dstBytes || !wBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(weights, *wBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    std::memcpy((*dstBuf)->data(), (*wBuf)->data() + tokenId * *dstBytes, *dstBytes);
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupQ4K(
    BufferId dst,
    BufferId q4kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (vocabSize == 0 || cols == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);

    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(vocabSize, blocksPerRow);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, Gguf::q4KBlockBytes) : std::nullopt;
    const auto dstBytes = floatBytes(cols);
    if (!wBytes || !dstBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(q4kWeights, *wBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t b = 0; b < blocksPerRow; ++b) {
        Gguf::BlockQ4K blk { };
        const std::size_t byteOffset = (tokenId * blocksPerRow + b) * Gguf::q4KBlockBytes;
        std::memcpy(&blk, (*wBuf)->data() + byteOffset, sizeof(blk));
        Gguf::dequantizeQ4K(blk, deq);
        std::memcpy((*dstBuf)->data() + b * Gguf::superBlockElements * sizeof(float), deq.data(), deq.size() * sizeof(float));
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupQ5K(
    BufferId dst,
    BufferId q5kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (vocabSize == 0 || cols == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);

    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(vocabSize, blocksPerRow);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, Gguf::q5KBlockBytes) : std::nullopt;
    const auto dstBytes = floatBytes(cols);
    if (!wBytes || !dstBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(q5kWeights, *wBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t b = 0; b < blocksPerRow; ++b) {
        Gguf::BlockQ5K blk { };
        const std::size_t byteOffset = (tokenId * blocksPerRow + b) * Gguf::q5KBlockBytes;
        std::memcpy(&blk, (*wBuf)->data() + byteOffset, sizeof(blk));
        Gguf::dequantizeQ5K(blk, deq);
        std::memcpy((*dstBuf)->data() + b * Gguf::superBlockElements * sizeof(float), deq.data(), deq.size() * sizeof(float));
    }
    return { };
}

std::expected<void, ErrorCode> CpuBackend::embeddingLookupQ6K(
    BufferId dst,
    BufferId q6kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (vocabSize == 0 || cols == 0 || (cols % Gguf::superBlockElements) != 0)
        return std::unexpected(ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(ErrorCode::OutOfBounds);

    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const auto totalBlocks = checkedMul(vocabSize, blocksPerRow);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, Gguf::q6KBlockBytes) : std::nullopt;
    const auto dstBytes = floatBytes(cols);
    if (!wBytes || !dstBytes)
        return std::unexpected(ErrorCode::InvalidSize);

    auto dstBuf = requireMutable(dst, *dstBytes);
    auto wBuf = requireConst(q6kWeights, *wBytes);
    if (!dstBuf)
        return std::unexpected(dstBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t b = 0; b < blocksPerRow; ++b) {
        Gguf::BlockQ6K blk { };
        const std::size_t byteOffset = (tokenId * blocksPerRow + b) * Gguf::q6KBlockBytes;
        std::memcpy(&blk, (*wBuf)->data() + byteOffset, sizeof(blk));
        Gguf::dequantizeQ6K(blk, deq);
        std::memcpy((*dstBuf)->data() + b * Gguf::superBlockElements * sizeof(float), deq.data(), deq.size() * sizeof(float));
    }
    return { };
}

} // namespace Compute
