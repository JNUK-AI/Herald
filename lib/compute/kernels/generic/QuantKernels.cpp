// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-005.
#include "generic/QuantKernels.hpp"

#include "gguf/Quant.hpp"
#include "gguf/Types.hpp"

#include <array>
#include <cmath>
#include <cstring>

namespace Compute::Kernels::Generic {

namespace {

    /// @brief Reads a `float` safely via `std::memcpy`.
    /// @param[in] buf Backing byte vector.
    /// @param[in] index Float element index.
    /// @return Decoded float value.
    /// @throws None (noexcept).
    [[nodiscard]] inline float readFloat(const std::vector<std::byte>& buf, std::size_t index) noexcept
    {
        float value = 0.0F;
        std::memcpy(&value, buf.data() + index * sizeof(float), sizeof(float));
        return value;
    }

    /// @brief Writes a `float` safely via `std::memcpy`.
    /// @param[in,out] buf Backing byte vector.
    /// @param[in] index Float element index.
    /// @param[in] value Value to store.
    /// @throws None (noexcept).
    inline void writeFloat(std::vector<std::byte>& buf, std::size_t index, float value) noexcept
    {
        std::memcpy(buf.data() + index * sizeof(float), &value, sizeof(float));
    }

} // namespace

void matVecF32(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t rowBase = r * cols;
        double acc = 0.0;
        for (std::size_t c = 0; c < cols; ++c)
            acc += static_cast<double>(readFloat(weights, rowBase + c)) * static_cast<double>(readFloat(vec, c));
        writeFloat(dst, r, static_cast<float>(acc));
    }
}

void matVecQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q4KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        double acc = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ4K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ4K(blk, deq);
            const std::size_t base = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(vec, base + i));
        }
        writeFloat(dst, r, static_cast<float>(acc));
    }
}

void matVecQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q5KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        double acc = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ5K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ5K(blk, deq);
            const std::size_t base = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(vec, base + i));
        }
        writeFloat(dst, r, static_cast<float>(acc));
    }
}

void matVecQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q6KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        double acc = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ6K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ6K(blk, deq);
            const std::size_t base = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(vec, base + i));
        }
        writeFloat(dst, r, static_cast<float>(acc));
    }
}

void matVecQ80(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::q80BlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q80BlockBytes;
    std::array<float, Gguf::q80BlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        double acc = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ80 blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q80BlockBytes, sizeof(blk));
            Gguf::dequantizeQ80(blk, deq);
            const std::size_t base = b * Gguf::q80BlockElements;
            for (std::size_t i = 0; i < Gguf::q80BlockElements; ++i)
                acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(vec, base + i));
        }
        writeFloat(dst, r, static_cast<float>(acc));
    }
}

void matMatF32(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    for (std::size_t t = 0; t < batch; ++t) {
        const std::size_t xBase = t * cols;
        const std::size_t dBase = t * rows;
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t rowBase = r * cols;
            double acc = 0.0;
            for (std::size_t c = 0; c < cols; ++c)
                acc += static_cast<double>(readFloat(weights, rowBase + c)) * static_cast<double>(readFloat(x, xBase + c));
            writeFloat(dst, dBase + r, static_cast<float>(acc));
        }
    }
}

void matMatQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q4KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        for (std::size_t t = 0; t < batch; ++t)
            writeFloat(dst, t * rows + r, 0.0F);
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ4K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ4K(blk, deq);
            const std::size_t colOff = b * Gguf::superBlockElements;
            for (std::size_t t = 0; t < batch; ++t) {
                double acc = readFloat(dst, t * rows + r);
                for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                    acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(x, t * cols + colOff + i));
                writeFloat(dst, t * rows + r, static_cast<float>(acc));
            }
        }
    }
}

void matMatQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q5KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        for (std::size_t t = 0; t < batch; ++t)
            writeFloat(dst, t * rows + r, 0.0F);
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ5K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ5K(blk, deq);
            const std::size_t colOff = b * Gguf::superBlockElements;
            for (std::size_t t = 0; t < batch; ++t) {
                double acc = readFloat(dst, t * rows + r);
                for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                    acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(x, t * cols + colOff + i));
                writeFloat(dst, t * rows + r, static_cast<float>(acc));
            }
        }
    }
}

void matMatQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q6KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        for (std::size_t t = 0; t < batch; ++t)
            writeFloat(dst, t * rows + r, 0.0F);
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ6K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ6K(blk, deq);
            const std::size_t colOff = b * Gguf::superBlockElements;
            for (std::size_t t = 0; t < batch; ++t) {
                double acc = readFloat(dst, t * rows + r);
                for (std::size_t i = 0; i < Gguf::superBlockElements; ++i)
                    acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(x, t * cols + colOff + i));
                writeFloat(dst, t * rows + r, static_cast<float>(acc));
            }
        }
    }
}

void matMatQ80(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::q80BlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q80BlockBytes;
    std::array<float, Gguf::q80BlockElements> deq { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* rowPtr = weights.data() + r * rowBytes;
        for (std::size_t t = 0; t < batch; ++t)
            writeFloat(dst, t * rows + r, 0.0F);
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ80 blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q80BlockBytes, sizeof(blk));
            Gguf::dequantizeQ80(blk, deq);
            const std::size_t colOff = b * Gguf::q80BlockElements;
            for (std::size_t t = 0; t < batch; ++t) {
                double acc = readFloat(dst, t * rows + r);
                for (std::size_t i = 0; i < Gguf::q80BlockElements; ++i)
                    acc += static_cast<double>(deq[i]) * static_cast<double>(readFloat(x, t * cols + colOff + i));
                writeFloat(dst, t * rows + r, static_cast<float>(acc));
            }
        }
    }
}

void fusedSwiGluQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t rowBytes = blocksPerRow * Gguf::q4KBlockBytes;
    std::array<float, Gguf::superBlockElements> dg { };
    std::array<float, Gguf::superBlockElements> du { };
    for (std::size_t r = 0; r < rows; ++r) {
        const std::byte* gp = gateWeights.data() + r * rowBytes;
        const std::byte* up = upWeights.data() + r * rowBytes;
        double accG = 0.0;
        double accU = 0.0;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ4K bg { };
            Gguf::BlockQ4K bu { };
            std::memcpy(&bg, gp + b * Gguf::q4KBlockBytes, sizeof(bg));
            std::memcpy(&bu, up + b * Gguf::q4KBlockBytes, sizeof(bu));
            Gguf::dequantizeQ4K(bg, dg);
            Gguf::dequantizeQ4K(bu, du);
            const std::size_t base = b * Gguf::superBlockElements;
            for (std::size_t i = 0; i < Gguf::superBlockElements; ++i) {
                const double v = static_cast<double>(readFloat(vec, base + i));
                accG += static_cast<double>(dg[i]) * v;
                accU += static_cast<double>(du[i]) * v;
            }
        }
        const float g = static_cast<float>(accG);
        const float u = static_cast<float>(accU);
        writeFloat(dst, r, (g / (1.0F + std::exp(-g))) * u);
    }
}

void embeddingLookupF32(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept
{
    const std::size_t rowBytes = cols * sizeof(float);
    std::memcpy(dst.data(), emb.data() + tokenId * rowBytes, rowBytes);
}

void embeddingLookupQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::byte* rowPtr = emb.data() + tokenId * blocksPerRow * Gguf::q4KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t b = 0; b < blocksPerRow; ++b) {
        Gguf::BlockQ4K blk { };
        std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
        Gguf::dequantizeQ4K(blk, deq);
        std::memcpy(dst.data() + b * Gguf::superBlockElements * sizeof(float), deq.data(), Gguf::superBlockElements * sizeof(float));
    }
}

void embeddingLookupQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::byte* rowPtr = emb.data() + tokenId * blocksPerRow * Gguf::q5KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t b = 0; b < blocksPerRow; ++b) {
        Gguf::BlockQ5K blk { };
        std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
        Gguf::dequantizeQ5K(blk, deq);
        std::memcpy(dst.data() + b * Gguf::superBlockElements * sizeof(float), deq.data(), Gguf::superBlockElements * sizeof(float));
    }
}

void embeddingLookupQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::byte* rowPtr = emb.data() + tokenId * blocksPerRow * Gguf::q6KBlockBytes;
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t b = 0; b < blocksPerRow; ++b) {
        Gguf::BlockQ6K blk { };
        std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
        Gguf::dequantizeQ6K(blk, deq);
        std::memcpy(dst.data() + b * Gguf::superBlockElements * sizeof(float), deq.data(), Gguf::superBlockElements * sizeof(float));
    }
}

void embeddingLookupBatchF32(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept
{
    const std::size_t rowBytes = cols * sizeof(float);
    for (std::size_t t = 0; t < tokenIds.size(); ++t)
        std::memcpy(dst.data() + t * rowBytes, emb.data() + static_cast<std::size_t>(tokenIds[t]) * rowBytes, rowBytes);
}

void embeddingLookupBatchQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t srcRowBytes = blocksPerRow * Gguf::q4KBlockBytes;
    const std::size_t dstRowBytes = cols * sizeof(float);
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t t = 0; t < tokenIds.size(); ++t) {
        const std::byte* rowPtr = emb.data() + static_cast<std::size_t>(tokenIds[t]) * srcRowBytes;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ4K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ4K(blk, deq);
            std::memcpy(dst.data() + t * dstRowBytes + b * Gguf::superBlockElements * sizeof(float), deq.data(), Gguf::superBlockElements * sizeof(float));
        }
    }
}

void embeddingLookupBatchQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t srcRowBytes = blocksPerRow * Gguf::q5KBlockBytes;
    const std::size_t dstRowBytes = cols * sizeof(float);
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t t = 0; t < tokenIds.size(); ++t) {
        const std::byte* rowPtr = emb.data() + static_cast<std::size_t>(tokenIds[t]) * srcRowBytes;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ5K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ5K(blk, deq);
            std::memcpy(dst.data() + t * dstRowBytes + b * Gguf::superBlockElements * sizeof(float), deq.data(), Gguf::superBlockElements * sizeof(float));
        }
    }
}

void embeddingLookupBatchQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept
{
    const std::size_t blocksPerRow = cols / Gguf::superBlockElements;
    const std::size_t srcRowBytes = blocksPerRow * Gguf::q6KBlockBytes;
    const std::size_t dstRowBytes = cols * sizeof(float);
    std::array<float, Gguf::superBlockElements> deq { };
    for (std::size_t t = 0; t < tokenIds.size(); ++t) {
        const std::byte* rowPtr = emb.data() + static_cast<std::size_t>(tokenIds[t]) * srcRowBytes;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ6K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
            Gguf::dequantizeQ6K(blk, deq);
            std::memcpy(dst.data() + t * dstRowBytes + b * Gguf::superBlockElements * sizeof(float), deq.data(), Gguf::superBlockElements * sizeof(float));
        }
    }
}

} // namespace Compute::Kernels::Generic
