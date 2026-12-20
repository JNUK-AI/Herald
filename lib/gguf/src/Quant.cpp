// REQ-007, REQ-009, REQ-010, REQ-011 / GGUF-003.
#include "gguf/Quant.hpp"

#include <bit>
#include <cstdint>

namespace Gguf {

namespace {

    /// @brief Unpacks the 6-bit scale and minimum for sub-block `j` in a `Q4_K` super-block.
    /// @details Matches the canonical GGML `get_scale_min_k4` bit-packing layout (`GGUF v3`).
    /// @param[in] index Sub-block index in `[0, 7]`.
    /// @param[in] scales Packed 12-byte `scales` array from `BlockQ4K`.
    /// @param[out] scaleOut Unpacked 6-bit scale value.
    /// @param[out] minOut Unpacked 6-bit minimum value.
    /// @throws None (noexcept).
    void unpackScaleMinK4(int index, const std::uint8_t scales[12], std::uint8_t& scaleOut, std::uint8_t& minOut) noexcept
    {
        if (index < 4) {
            scaleOut = static_cast<std::uint8_t>(scales[index] & 63U);
            minOut = static_cast<std::uint8_t>(scales[index + 4] & 63U);
        } else {
            scaleOut = static_cast<std::uint8_t>((scales[index + 4] & 0x0FU) | ((scales[index - 4] >> 6) << 4));
            minOut = static_cast<std::uint8_t>((scales[index + 4] >> 4) | ((scales[index] >> 6) << 4));
        }
    }

} // namespace

float fp16ToFloat32(std::uint16_t bits) noexcept
{
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits & 0x8000U)) << 16;
    std::uint32_t exponent = (bits >> 10) & 0x1FU;
    std::uint32_t mantissa = bits & 0x03FFU;

    if (exponent == 0) {
        if (mantissa == 0)
            return std::bit_cast<float>(sign);
        // Normalize subnormal binary16 value into binary32.
        exponent = 1;
        while ((mantissa & 0x0400U) == 0) {
            mantissa <<= 1;
            --exponent;
        }
        mantissa &= 0x03FFU;
        const std::uint32_t exp32 = (exponent + (127U - 15U)) << 23;
        return std::bit_cast<float>(sign | exp32 | (mantissa << 13));
    }

    if (exponent == 31) {
        // Infinity or NaN.
        return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
    }

    const std::uint32_t exp32 = (exponent + (127U - 15U)) << 23;
    return std::bit_cast<float>(sign | exp32 | (mantissa << 13));
}

void dequantizeQ80(const BlockQ80& block, std::span<float, q80BlockElements> output) noexcept
{
    const float d = fp16ToFloat32(block.d);
    for (std::size_t i = 0; i < q80BlockElements; ++i)
        output[i] = d * static_cast<float>(block.qs[i]);
}

void dequantizeQ4K(const BlockQ4K& block, std::span<float, superBlockElements> output) noexcept
{
    const float d = fp16ToFloat32(block.d);
    const float minBase = fp16ToFloat32(block.dmin);

    const std::uint8_t* q = block.qs;
    std::size_t outIdx = 0;
    int subBlock = 0;

    for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc = 0;
        std::uint8_t m = 0;
        unpackScaleMinK4(subBlock + 0, block.scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = minBase * static_cast<float>(m);

        unpackScaleMinK4(subBlock + 1, block.scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = minBase * static_cast<float>(m);

        for (int l = 0; l < 32; ++l)
            output[outIdx++] = d1 * static_cast<float>(q[l] & 0x0FU) - m1;
        for (int l = 0; l < 32; ++l)
            output[outIdx++] = d2 * static_cast<float>(q[l] >> 4) - m2;

        q += 32;
        subBlock += 2;
    }
}

void dequantizeQ5K(const BlockQ5K& block, std::span<float, superBlockElements> output) noexcept
{
    const float d = fp16ToFloat32(block.d);
    const float minBase = fp16ToFloat32(block.dmin);

    const std::uint8_t* ql = block.qs;
    const std::uint8_t* qh = block.qh;
    std::size_t outIdx = 0;
    int subBlock = 0;
    std::uint8_t u1 = 1;
    std::uint8_t u2 = 2;

    for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc = 0;
        std::uint8_t m = 0;
        unpackScaleMinK4(subBlock + 0, block.scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = minBase * static_cast<float>(m);

        unpackScaleMinK4(subBlock + 1, block.scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = minBase * static_cast<float>(m);

        for (int l = 0; l < 32; ++l) {
            const std::uint8_t q = static_cast<std::uint8_t>((ql[l] & 0x0FU) + ((qh[l] & u1) ? 16U : 0U));
            output[outIdx++] = d1 * static_cast<float>(q) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            const std::uint8_t q = static_cast<std::uint8_t>((ql[l] >> 4) + ((qh[l] & u2) ? 16U : 0U));
            output[outIdx++] = d2 * static_cast<float>(q) - m2;
        }

        ql += 32;
        subBlock += 2;
        u1 = static_cast<std::uint8_t>(u1 << 2);
        u2 = static_cast<std::uint8_t>(u2 << 2);
    }
}

void dequantizeQ6K(const BlockQ6K& block, std::span<float, superBlockElements> output) noexcept
{
    const float d = fp16ToFloat32(block.d);
    const std::uint8_t* ql = block.ql;
    const std::uint8_t* qh = block.qh;
    const std::int8_t* sc = block.scales;

    for (std::size_t n = 0; n < 256; n += 128) {
        for (std::size_t l = 0; l < 32; ++l) {
            const std::size_t is = l / 16;
            const std::int8_t q1 = static_cast<std::int8_t>((ql[l + 0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
            const std::int8_t q2 = static_cast<std::int8_t>((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
            const std::int8_t q3 = static_cast<std::int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3U) << 4)) - 32;
            const std::int8_t q4 = static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3U) << 4)) - 32;

            output[n + l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            output[n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            output[n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            output[n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

} // namespace Gguf
