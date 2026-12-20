// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-003, COMP-005.
#include "generic/CoreKernels.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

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

void add(std::vector<std::byte>& dst, const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t count) noexcept
{
    for (std::size_t i = 0; i < count; ++i)
        writeFloat(dst, i, readFloat(a, i) + readFloat(b, i));
}

void rmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept
{
    double sumSq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(readFloat(x, i));
        sumSq += v * v;
    }
    const double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(count) + static_cast<double>(eps));
    for (std::size_t i = 0; i < count; ++i)
        writeFloat(dst, i, static_cast<float>(static_cast<double>(readFloat(x, i)) * invRms * static_cast<double>(readFloat(weight, i))));
}

void rmsNormBatch(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept
{
    for (std::size_t t = 0; t < batch; ++t) {
        const std::size_t base = t * count;
        double sumSq = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const double v = static_cast<double>(readFloat(x, base + i));
            sumSq += v * v;
        }
        const double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(count) + static_cast<double>(eps));
        for (std::size_t i = 0; i < count; ++i)
            writeFloat(dst, base + i, static_cast<float>(static_cast<double>(readFloat(x, base + i)) * invRms * static_cast<double>(readFloat(weight, i))));
    }
}

void siluMul(std::vector<std::byte>& dst, const std::vector<std::byte>& gate, const std::vector<std::byte>& up, std::size_t count) noexcept
{
    for (std::size_t i = 0; i < count; ++i) {
        const float g = readFloat(gate, i);
        const float silu = g / (1.0F + std::exp(-g));
        writeFloat(dst, i, silu * readFloat(up, i));
    }
}

void softmax(std::vector<std::byte>& dst, const std::vector<std::byte>& x, std::size_t count) noexcept
{
    float maxVal = readFloat(x, 0);
    for (std::size_t i = 1; i < count; ++i) {
        const float v = readFloat(x, i);
        if (v > maxVal)
            maxVal = v;
    }
    double denom = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double e = std::exp(static_cast<double>(readFloat(x, i) - maxVal));
        writeFloat(dst, i, static_cast<float>(e));
        denom += e;
    }
    const double inv = 1.0 / denom;
    for (std::size_t i = 0; i < count; ++i)
        writeFloat(dst, i, static_cast<float>(static_cast<double>(readFloat(dst, i)) * inv));
}

void rope(std::vector<std::byte>& dst, const std::vector<std::byte>& src, std::size_t numHeads, std::size_t headDim, std::size_t position, float thetaBase, std::size_t rotaryDim) noexcept
{
    const std::size_t half = rotaryDim / 2;
    for (std::size_t h = 0; h < numHeads; ++h) {
        const std::size_t base = h * headDim;
        for (std::size_t j = 0; j < half; ++j) {
            const double exponent = (2.0 * static_cast<double>(j)) / static_cast<double>(rotaryDim);
            const double freq = 1.0 / std::pow(static_cast<double>(thetaBase), exponent);
            const double angle = static_cast<double>(position) * freq;
            const double cs = std::cos(angle);
            const double sn = std::sin(angle);
            const double x0 = static_cast<double>(readFloat(src, base + j));
            const double x1 = static_cast<double>(readFloat(src, base + j + half));
            writeFloat(dst, base + j, static_cast<float>(x0 * cs - x1 * sn));
            writeFloat(dst, base + j + half, static_cast<float>(x0 * sn + x1 * cs));
        }
        for (std::size_t d = rotaryDim; d < headDim; ++d)
            writeFloat(dst, base + d, readFloat(src, base + d));
    }
}

void ropeBatch(std::vector<std::byte>& dst, const std::vector<std::byte>& src, std::size_t numHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float thetaBase, std::size_t rotaryDim) noexcept
{
    const std::size_t half = rotaryDim / 2;
    const std::size_t tokenStride = numHeads * headDim;
    for (std::size_t t = 0; t < batch; ++t) {
        const std::size_t pos = posStart + t;
        for (std::size_t h = 0; h < numHeads; ++h) {
            const std::size_t base = t * tokenStride + h * headDim;
            for (std::size_t j = 0; j < half; ++j) {
                const double exponent = (2.0 * static_cast<double>(j)) / static_cast<double>(rotaryDim);
                const double freq = 1.0 / std::pow(static_cast<double>(thetaBase), exponent);
                const double angle = static_cast<double>(pos) * freq;
                const double cs = std::cos(angle);
                const double sn = std::sin(angle);
                const double x0 = static_cast<double>(readFloat(src, base + j));
                const double x1 = static_cast<double>(readFloat(src, base + j + half));
                writeFloat(dst, base + j, static_cast<float>(x0 * cs - x1 * sn));
                writeFloat(dst, base + j + half, static_cast<float>(x0 * sn + x1 * cs));
            }
            for (std::size_t d = rotaryDim; d < headDim; ++d)
                writeFloat(dst, base + d, readFloat(src, base + d));
        }
    }
}

void kvCacheAppend(std::vector<std::byte>& kCache, std::vector<std::byte>& vCache, const std::vector<std::byte>& kVec, const std::vector<std::byte>& vVec, std::size_t position, std::size_t kvDim) noexcept
{
    const std::size_t byteOffset = position * kvDim * sizeof(float);
    const std::size_t vecBytes = kvDim * sizeof(float);
    std::memcpy(kCache.data() + byteOffset, kVec.data(), vecBytes);
    std::memcpy(vCache.data() + byteOffset, vVec.data(), vecBytes);
}

void kvCacheAppendBatch(std::vector<std::byte>& kCache, std::vector<std::byte>& vCache, const std::vector<std::byte>& kVec, const std::vector<std::byte>& vVec, std::size_t posStart, std::size_t kvDim, std::size_t batch) noexcept
{
    const std::size_t byteOffset = posStart * kvDim * sizeof(float);
    const std::size_t copyBytes = batch * kvDim * sizeof(float);
    std::memcpy(kCache.data() + byteOffset, kVec.data(), copyBytes);
    std::memcpy(vCache.data() + byteOffset, vVec.data(), copyBytes);
}

void gqaAttention(std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale)
{
    const std::size_t kvDim = numKVHeads * headDim;
    const std::size_t groupSize = numQHeads / numKVHeads;
    std::vector<float> scores(seqLen, 0.0F);
    for (std::size_t h = 0; h < numQHeads; ++h) {
        const std::size_t kvh = h / groupSize;
        const std::size_t qBase = h * headDim;
        float maxScore = -std::numeric_limits<float>::infinity();
        for (std::size_t s = 0; s < seqLen; ++s) {
            const std::size_t kvBase = s * kvDim + kvh * headDim;
            double dot = 0.0;
            for (std::size_t d = 0; d < headDim; ++d)
                dot += static_cast<double>(readFloat(q, qBase + d)) * static_cast<double>(readFloat(kCache, kvBase + d));
            const float sc = static_cast<float>(dot) * scale;
            scores[s] = sc;
            if (sc > maxScore)
                maxScore = sc;
        }
        double denom = 0.0;
        for (std::size_t s = 0; s < seqLen; ++s) {
            const double w = std::exp(static_cast<double>(scores[s] - maxScore));
            scores[s] = static_cast<float>(w);
            denom += w;
        }
        const double inv = denom > 0.0 ? (1.0 / denom) : 0.0;
        for (std::size_t d = 0; d < headDim; ++d) {
            double acc = 0.0;
            for (std::size_t s = 0; s < seqLen; ++s) {
                const std::size_t vBase = s * kvDim + kvh * headDim;
                acc += static_cast<double>(scores[s]) * static_cast<double>(readFloat(vCache, vBase + d));
            }
            writeFloat(out, qBase + d, static_cast<float>(acc * inv));
        }
    }
}

void gqaAttentionBatch(std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale)
{
    const std::size_t kvDim = numKVHeads * headDim;
    const std::size_t qDim = numQHeads * headDim;
    const std::size_t groupSize = numQHeads / numKVHeads;
    std::vector<float> scores(posStart + batch, 0.0F);
    for (std::size_t t = 0; t < batch; ++t) {
        const std::size_t seqLen = posStart + t + 1;
        for (std::size_t h = 0; h < numQHeads; ++h) {
            const std::size_t kvh = h / groupSize;
            const std::size_t qBase = t * qDim + h * headDim;
            float maxScore = -std::numeric_limits<float>::infinity();
            for (std::size_t s = 0; s < seqLen; ++s) {
                const std::size_t kvBase = s * kvDim + kvh * headDim;
                double dot = 0.0;
                for (std::size_t d = 0; d < headDim; ++d)
                    dot += static_cast<double>(readFloat(q, qBase + d)) * static_cast<double>(readFloat(kCache, kvBase + d));
                const float sc = static_cast<float>(dot) * scale;
                scores[s] = sc;
                if (sc > maxScore)
                    maxScore = sc;
            }
            double denom = 0.0;
            for (std::size_t s = 0; s < seqLen; ++s) {
                const double w = std::exp(static_cast<double>(scores[s] - maxScore));
                scores[s] = static_cast<float>(w);
                denom += w;
            }
            const double inv = denom > 0.0 ? (1.0 / denom) : 0.0;
            for (std::size_t d = 0; d < headDim; ++d) {
                double acc = 0.0;
                for (std::size_t s = 0; s < seqLen; ++s) {
                    const std::size_t vBase = s * kvDim + kvh * headDim;
                    acc += static_cast<double>(scores[s]) * static_cast<double>(readFloat(vCache, vBase + d));
                }
                writeFloat(out, qBase + d, static_cast<float>(acc * inv));
            }
        }
    }
}

std::uint32_t argmax(const std::vector<std::byte>& logits, std::size_t count) noexcept
{
    float bestVal = readFloat(logits, 0);
    std::uint32_t bestIdx = 0;
    for (std::size_t i = 1; i < count; ++i) {
        const float v = readFloat(logits, i);
        if (v > bestVal) {
            bestVal = v;
            bestIdx = static_cast<std::uint32_t>(i);
        }
    }
    return bestIdx;
}

void copyFloatSlice(std::vector<std::byte>& dst, const std::vector<std::byte>& src, std::size_t srcOffset, std::size_t count) noexcept
{
    std::memcpy(dst.data(), src.data() + srcOffset * sizeof(float), count * sizeof(float));
}

} // namespace Compute::Kernels::Generic
