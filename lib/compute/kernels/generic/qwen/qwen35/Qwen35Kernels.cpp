// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-003, COMP-005.
#include "generic/qwen/qwen35/Qwen35Kernels.hpp"

#include <cmath>
#include <cstring>

namespace Compute::Kernels::Generic::Qwen35 {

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

void splitInterleaved(std::vector<std::byte>& firstOut, std::vector<std::byte>& secondOut, const std::vector<std::byte>& src, std::size_t numGroups, std::size_t halfWidth) noexcept
{
    const std::size_t halfBytes = halfWidth * sizeof(float);
    for (std::size_t g = 0; g < numGroups; ++g) {
        const std::size_t srcBase = g * 2 * halfBytes;
        const std::size_t dstBase = g * halfBytes;
        std::memcpy(firstOut.data() + dstBase, src.data() + srcBase, halfBytes);
        std::memcpy(secondOut.data() + dstBase, src.data() + srcBase + halfBytes, halfBytes);
    }
}

void headRmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& src, const std::vector<std::byte>& weight, std::size_t numHeads, std::size_t headDim, float eps) noexcept
{
    for (std::size_t h = 0; h < numHeads; ++h) {
        const std::size_t base = h * headDim;
        double sumSq = 0.0;
        for (std::size_t d = 0; d < headDim; ++d) {
            const double v = static_cast<double>(readFloat(src, base + d));
            sumSq += v * v;
        }
        const double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(headDim) + static_cast<double>(eps));
        for (std::size_t d = 0; d < headDim; ++d)
            writeFloat(dst, base + d, static_cast<float>(static_cast<double>(readFloat(src, base + d)) * invRms * static_cast<double>(readFloat(weight, d))));
    }
}

void sigmoidMul(std::vector<std::byte>& dst, const std::vector<std::byte>& src, const std::vector<std::byte>& gate, std::size_t count) noexcept
{
    for (std::size_t i = 0; i < count; ++i) {
        const float g = readFloat(gate, i);
        const float sig = 1.0F / (1.0F + std::exp(-g));
        writeFloat(dst, i, readFloat(src, i) * sig);
    }
}

void causalConv1dSilu(std::vector<std::byte>& dst, std::vector<std::byte>& convState, const std::vector<std::byte>& input, const std::vector<std::byte>& weights, std::size_t convDim, std::size_t kernelSize) noexcept
{
    const std::size_t stateWidth = kernelSize - 1;
    for (std::size_t c = 0; c < convDim; ++c) {
        const std::size_t sBase = c * stateWidth;
        const std::size_t wBase = c * kernelSize;
        const float x = readFloat(input, c);
        double acc = 0.0;
        for (std::size_t k = 0; k < stateWidth; ++k)
            acc += static_cast<double>(readFloat(convState, sBase + k)) * static_cast<double>(readFloat(weights, wBase + k));
        acc += static_cast<double>(x) * static_cast<double>(readFloat(weights, wBase + stateWidth));
        for (std::size_t k = 0; k + 1 < stateWidth; ++k)
            writeFloat(convState, sBase + k, readFloat(convState, sBase + k + 1));
        writeFloat(convState, sBase + stateWidth - 1, x);
        const float val = static_cast<float>(acc);
        writeFloat(dst, c, val / (1.0F + std::exp(-val)));
    }
}

void causalConv1dSiluBatch(std::vector<std::byte>& dst, std::vector<std::byte>& convState, const std::vector<std::byte>& input, const std::vector<std::byte>& weights, std::size_t convDim, std::size_t kernelSize, std::size_t batch) noexcept
{
    const std::size_t stateWidth = kernelSize - 1;
    for (std::size_t t = 0; t < batch; ++t) {
        for (std::size_t c = 0; c < convDim; ++c) {
            const std::size_t sBase = c * stateWidth;
            const std::size_t wBase = c * kernelSize;
            const float x = readFloat(input, t * convDim + c);
            double acc = 0.0;
            for (std::size_t k = 0; k < stateWidth; ++k)
                acc += static_cast<double>(readFloat(convState, sBase + k)) * static_cast<double>(readFloat(weights, wBase + k));
            acc += static_cast<double>(x) * static_cast<double>(readFloat(weights, wBase + stateWidth));
            for (std::size_t k = 0; k + 1 < stateWidth; ++k)
                writeFloat(convState, sBase + k, readFloat(convState, sBase + k + 1));
            writeFloat(convState, sBase + stateWidth - 1, x);
            const float val = static_cast<float>(acc);
            writeFloat(dst, t * convDim + c, val / (1.0F + std::exp(-val)));
        }
    }
}

void causalConv1dSiluBatchSnap(std::vector<std::byte>& dst, std::vector<std::byte>& convState, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& input, const std::vector<std::byte>& weights, std::size_t convDim, std::size_t kernelSize, std::size_t batch) noexcept
{
    const std::size_t stateWidth = kernelSize - 1;
    const std::size_t stateBytes = convDim * stateWidth * sizeof(float);
    for (std::size_t t = 0; t < batch; ++t) {
        for (std::size_t c = 0; c < convDim; ++c) {
            const std::size_t sBase = c * stateWidth;
            const std::size_t wBase = c * kernelSize;
            const float x = readFloat(input, t * convDim + c);
            double acc = 0.0;
            for (std::size_t k = 0; k < stateWidth; ++k)
                acc += static_cast<double>(readFloat(convState, sBase + k)) * static_cast<double>(readFloat(weights, wBase + k));
            acc += static_cast<double>(x) * static_cast<double>(readFloat(weights, wBase + stateWidth));
            for (std::size_t k = 0; k + 1 < stateWidth; ++k)
                writeFloat(convState, sBase + k, readFloat(convState, sBase + k + 1));
            writeFloat(convState, sBase + stateWidth - 1, x);
            const float val = static_cast<float>(acc);
            writeFloat(dst, t * convDim + c, val / (1.0F + std::exp(-val)));
        }
        if (t == 0)
            std::memcpy(snap0.data(), convState.data(), stateBytes);
        else if (t == 1 && snap1)
            std::memcpy(snap1->data(), convState.data(), stateBytes);
        else if (t == 2 && snap2)
            std::memcpy(snap2->data(), convState.data(), stateBytes);
    }
}

void deltaNetPrepare(std::vector<std::byte>& qOut, std::vector<std::byte>& kOut, std::vector<std::byte>& vOut, std::vector<std::byte>& decayOut, std::vector<std::byte>& betaOut, const std::vector<std::byte>& convQkv, const std::vector<std::byte>& alphaRaw, const std::vector<std::byte>& betaRaw, const std::vector<std::byte>& dtBias, const std::vector<std::byte>& ssmA, std::size_t numKHeads, std::size_t numVHeads, std::size_t stateDim, float eps) noexcept
{
    const std::size_t qkDim = numKHeads * stateDim;
    const std::size_t vDim = numVHeads * stateDim;
    const float qScale = 1.0F / std::sqrt(static_cast<float>(stateDim));
    for (std::size_t vh = 0; vh < numVHeads; ++vh) {
        // Cyclic Q/K head mapping matches Qwen3.5 GGUF layout (num_v_heads is a multiple of num_k_heads).
        const std::size_t kh = vh % numKHeads;
        const std::size_t qSrcBase = kh * stateDim;
        const std::size_t kSrcBase = qkDim + kh * stateDim;
        const std::size_t vSrcBase = 2 * qkDim + vh * stateDim;
        const std::size_t dstBase = vh * stateDim;
        double qSq = 0.0;
        double kSq = 0.0;
        for (std::size_t d = 0; d < stateDim; ++d) {
            const double qv = static_cast<double>(readFloat(convQkv, qSrcBase + d));
            const double kv = static_cast<double>(readFloat(convQkv, kSrcBase + d));
            qSq += qv * qv;
            kSq += kv * kv;
        }
        const float qNorm = qScale / std::sqrt(static_cast<float>(qSq) + eps);
        const float kNorm = 1.0F / std::sqrt(static_cast<float>(kSq) + eps);
        for (std::size_t d = 0; d < stateDim; ++d) {
            writeFloat(qOut, dstBase + d, readFloat(convQkv, qSrcBase + d) * qNorm);
            writeFloat(kOut, dstBase + d, readFloat(convQkv, kSrcBase + d) * kNorm);
            writeFloat(vOut, dstBase + d, readFloat(convQkv, vSrcBase + d));
        }
        const float xA = readFloat(alphaRaw, vh) + readFloat(dtBias, vh);
        const float sp = xA > 20.0F ? xA : std::log1p(std::exp(xA));
        writeFloat(decayOut, vh, std::exp(readFloat(ssmA, vh) * sp));
        const float xB = readFloat(betaRaw, vh);
        writeFloat(betaOut, vh, 1.0F / (1.0F + std::exp(-xB)));
    }
    (void)vDim;
}

void deltaNetPrepareBatch(std::vector<std::byte>& qOut, std::vector<std::byte>& kOut, std::vector<std::byte>& vOut, std::vector<std::byte>& decayOut, std::vector<std::byte>& betaOut, const std::vector<std::byte>& convQkv, const std::vector<std::byte>& alphaRaw, const std::vector<std::byte>& betaRaw, const std::vector<std::byte>& dtBias, const std::vector<std::byte>& ssmA, std::size_t numKHeads, std::size_t numVHeads, std::size_t stateDim, float eps, std::size_t batch) noexcept
{
    const std::size_t qkDim = numKHeads * stateDim;
    const std::size_t vDim = numVHeads * stateDim;
    const std::size_t convDim = 2 * qkDim + vDim;
    const float qScale = 1.0F / std::sqrt(static_cast<float>(stateDim));
    for (std::size_t t = 0; t < batch; ++t) {
        for (std::size_t vh = 0; vh < numVHeads; ++vh) {
            const std::size_t kh = vh % numKHeads;
            const std::size_t qSrcBase = t * convDim + kh * stateDim;
            const std::size_t kSrcBase = t * convDim + qkDim + kh * stateDim;
            const std::size_t vSrcBase = t * convDim + 2 * qkDim + vh * stateDim;
            const std::size_t dstBase = t * vDim + vh * stateDim;
            double qSq = 0.0;
            double kSq = 0.0;
            for (std::size_t d = 0; d < stateDim; ++d) {
                const double qv = static_cast<double>(readFloat(convQkv, qSrcBase + d));
                const double kv = static_cast<double>(readFloat(convQkv, kSrcBase + d));
                qSq += qv * qv;
                kSq += kv * kv;
            }
            const float qNorm = qScale / std::sqrt(static_cast<float>(qSq) + eps);
            const float kNorm = 1.0F / std::sqrt(static_cast<float>(kSq) + eps);
            for (std::size_t d = 0; d < stateDim; ++d) {
                writeFloat(qOut, dstBase + d, readFloat(convQkv, qSrcBase + d) * qNorm);
                writeFloat(kOut, dstBase + d, readFloat(convQkv, kSrcBase + d) * kNorm);
                writeFloat(vOut, dstBase + d, readFloat(convQkv, vSrcBase + d));
            }
            const float xA = readFloat(alphaRaw, t * numVHeads + vh) + readFloat(dtBias, vh);
            const float sp = xA > 20.0F ? xA : std::log1p(std::exp(xA));
            writeFloat(decayOut, t * numVHeads + vh, std::exp(readFloat(ssmA, vh) * sp));
            const float xB = readFloat(betaRaw, t * numVHeads + vh);
            writeFloat(betaOut, t * numVHeads + vh, 1.0F / (1.0F + std::exp(-xB)));
        }
    }
}

void gatedDeltaNetStep(std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim) noexcept
{
    for (std::size_t h = 0; h < numHeads; ++h) {
        const std::size_t vecBase = h * headDim;
        const std::size_t sBase = h * headDim * headDim;
        const float g = readFloat(decay, h);
        const float b = readFloat(beta, h);
        for (std::size_t j = 0; j < headDim; ++j) {
            double pred = 0.0;
            for (std::size_t i = 0; i < headDim; ++i)
                pred += static_cast<double>(readFloat(stateBuf, sBase + i * headDim + j) * g) * static_cast<double>(readFloat(k, vecBase + i));
            const float bErr = b * (readFloat(v, vecBase + j) - static_cast<float>(pred));
            double acc = 0.0;
            for (std::size_t i = 0; i < headDim; ++i) {
                const std::size_t idx = sBase + i * headDim + j;
                const float sNew = readFloat(stateBuf, idx) * g + bErr * readFloat(k, vecBase + i);
                writeFloat(stateBuf, idx, sNew);
                acc += static_cast<double>(sNew) * static_cast<double>(readFloat(q, vecBase + i));
            }
            writeFloat(out, vecBase + j, static_cast<float>(acc));
        }
    }
}

void gatedDeltaNetBatch(std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    const std::size_t vecTotal = numHeads * headDim;
    for (std::size_t t = 0; t < batch; ++t) {
        for (std::size_t h = 0; h < numHeads; ++h) {
            const std::size_t vecBase = t * vecTotal + h * headDim;
            const std::size_t sBase = h * headDim * headDim;
            const float g = readFloat(decay, t * numHeads + h);
            const float b = readFloat(beta, t * numHeads + h);
            for (std::size_t j = 0; j < headDim; ++j) {
                double pred = 0.0;
                for (std::size_t i = 0; i < headDim; ++i)
                    pred += static_cast<double>(readFloat(stateBuf, sBase + i * headDim + j) * g) * static_cast<double>(readFloat(k, vecBase + i));
                const float bErr = b * (readFloat(v, vecBase + j) - static_cast<float>(pred));
                double acc = 0.0;
                for (std::size_t i = 0; i < headDim; ++i) {
                    const std::size_t idx = sBase + i * headDim + j;
                    const float sNew = readFloat(stateBuf, idx) * g + bErr * readFloat(k, vecBase + i);
                    writeFloat(stateBuf, idx, sNew);
                    acc += static_cast<double>(sNew) * static_cast<double>(readFloat(q, vecBase + i));
                }
                writeFloat(out, vecBase + j, static_cast<float>(acc));
            }
        }
    }
}

void gatedDeltaNetBatchSnap(std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    const std::size_t vecTotal = numHeads * headDim;
    const std::size_t stateBytes = numHeads * headDim * headDim * sizeof(float);
    for (std::size_t t = 0; t < batch; ++t) {
        for (std::size_t h = 0; h < numHeads; ++h) {
            const std::size_t vecBase = t * vecTotal + h * headDim;
            const std::size_t sBase = h * headDim * headDim;
            const float g = readFloat(decay, t * numHeads + h);
            const float b = readFloat(beta, t * numHeads + h);
            for (std::size_t j = 0; j < headDim; ++j) {
                double pred = 0.0;
                for (std::size_t i = 0; i < headDim; ++i)
                    pred += static_cast<double>(readFloat(stateBuf, sBase + i * headDim + j) * g) * static_cast<double>(readFloat(k, vecBase + i));
                const float bErr = b * (readFloat(v, vecBase + j) - static_cast<float>(pred));
                double acc = 0.0;
                for (std::size_t i = 0; i < headDim; ++i) {
                    const std::size_t idx = sBase + i * headDim + j;
                    const float sNew = readFloat(stateBuf, idx) * g + bErr * readFloat(k, vecBase + i);
                    writeFloat(stateBuf, idx, sNew);
                    acc += static_cast<double>(sNew) * static_cast<double>(readFloat(q, vecBase + i));
                }
                writeFloat(out, vecBase + j, static_cast<float>(acc));
            }
        }
        if (t == 0)
            std::memcpy(snap0.data(), stateBuf.data(), stateBytes);
        else if (t == 1 && snap1)
            std::memcpy(snap1->data(), stateBuf.data(), stateBytes);
        else if (t == 2 && snap2)
            std::memcpy(snap2->data(), stateBuf.data(), stateBytes);
    }
}

void gatedRmsNormSilu(std::vector<std::byte>& dst, const std::vector<std::byte>& src, const std::vector<std::byte>& weight, const std::vector<std::byte>& gate, std::size_t numHeads, std::size_t headDim, float eps) noexcept
{
    for (std::size_t h = 0; h < numHeads; ++h) {
        const std::size_t base = h * headDim;
        double sumSq = 0.0;
        for (std::size_t d = 0; d < headDim; ++d) {
            const double v = static_cast<double>(readFloat(src, base + d));
            sumSq += v * v;
        }
        const double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(headDim) + static_cast<double>(eps));
        for (std::size_t d = 0; d < headDim; ++d) {
            const float g = readFloat(gate, base + d);
            const float silu = g / (1.0F + std::exp(-g));
            const float norm = static_cast<float>(static_cast<double>(readFloat(src, base + d)) * invRms * static_cast<double>(readFloat(weight, d)));
            writeFloat(dst, base + d, norm * silu);
        }
    }
}

void addRmsNorm(std::vector<std::byte>& residual, std::vector<std::byte>& normOut, const std::vector<std::byte>& delta, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept
{
    double sumSq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float r = readFloat(residual, i) + readFloat(delta, i);
        writeFloat(residual, i, r);
        sumSq += static_cast<double>(r) * static_cast<double>(r);
    }
    const double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(count) + static_cast<double>(eps));
    for (std::size_t i = 0; i < count; ++i)
        writeFloat(normOut, i, static_cast<float>(static_cast<double>(readFloat(residual, i)) * invRms * static_cast<double>(readFloat(weight, i))));
}

void addRmsNormBatch(std::vector<std::byte>& residual, std::vector<std::byte>& normOut, const std::vector<std::byte>& delta, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept
{
    for (std::size_t t = 0; t < batch; ++t) {
        const std::size_t base = t * count;
        double sumSq = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const float r = readFloat(residual, base + i) + readFloat(delta, base + i);
            writeFloat(residual, base + i, r);
            sumSq += static_cast<double>(r) * static_cast<double>(r);
        }
        const double invRms = 1.0 / std::sqrt(sumSq / static_cast<double>(count) + static_cast<double>(eps));
        for (std::size_t i = 0; i < count; ++i)
            writeFloat(normOut, base + i, static_cast<float>(static_cast<double>(readFloat(residual, base + i)) * invRms * static_cast<double>(readFloat(weight, i))));
    }
}

} // namespace Compute::Kernels::Generic::Qwen35
