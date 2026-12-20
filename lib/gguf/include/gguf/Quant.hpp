#pragma once

#include "gguf/Types.hpp"

#include <cstdint>
#include <span>

namespace Gguf {

/// @brief Binary layout of a 32-element `Q8_0` block (`GGUF v3`, `REQ-009`, `GGUF-003`).
/// @details Total size is strictly 34 bytes with zero padding (`2 + 32`). Used by `Qwen3.5-4B`
///          MTP projection `blk.32.nextn.eh_proj.weight`.
struct BlockQ80 {
    std::uint16_t d { 0 }; ///< FP16 block scale factor.
    std::int8_t qs[32] { }; ///< Signed 8-bit quantized weights.
};

static_assert(sizeof(BlockQ80) == q80BlockBytes, "BlockQ80 must be exactly 34 bytes");

/// @brief Binary layout of a 256-element `Q4_K` super-block (`GGUF v3`, `REQ-009`, `GGUF-003`).
/// @details Total size is strictly 144 bytes with zero padding (`2 + 2 + 12 + 128`).
struct BlockQ4K {
    std::uint16_t d { 0 }; ///< FP16 super-block scale for quantized scales.
    std::uint16_t dmin { 0 }; ///< FP16 super-block scale for quantized mins.
    std::uint8_t scales[12] { }; ///< Packed 6-bit sub-block scales and minimums (8 sub-blocks).
    std::uint8_t qs[128] { }; ///< Packed 4-bit quantized weights (2 weights per byte).
};

static_assert(sizeof(BlockQ4K) == q4KBlockBytes, "BlockQ4K must be exactly 144 bytes");

/// @brief Binary layout of a 256-element `Q5_K` super-block (`GGUF v3`, `REQ-009`, `GGUF-003`).
/// @details Total size is strictly 176 bytes with zero padding (`2 + 2 + 12 + 32 + 128`).
struct BlockQ5K {
    std::uint16_t d { 0 }; ///< FP16 super-block scale for quantized scales.
    std::uint16_t dmin { 0 }; ///< FP16 super-block scale for quantized mins.
    std::uint8_t scales[12] { }; ///< Packed 6-bit sub-block scales and minimums (8 sub-blocks).
    std::uint8_t qh[32] { }; ///< High bit (bit 4) of each 5-bit quantized weight.
    std::uint8_t qs[128] { }; ///< Lower 4 bits of each 5-bit quantized weight (2 weights per byte).
};

static_assert(sizeof(BlockQ5K) == q5KBlockBytes, "BlockQ5K must be exactly 176 bytes");

/// @brief Binary layout of a 256-element `Q6_K` super-block (`GGUF v3`, `REQ-009`, `GGUF-003`).
/// @details Total size is strictly 210 bytes with zero padding (`128 + 64 + 16 + 2`).
struct BlockQ6K {
    std::uint8_t ql[128] { }; ///< Lower 4 bits of each 6-bit quantized weight.
    std::uint8_t qh[64] { }; ///< Upper 2 bits of each 6-bit quantized weight.
    std::int8_t scales[16] { }; ///< Signed 8-bit scales (1 per 16-element sub-block).
    std::uint16_t d { 0 }; ///< FP16 super-block scale.
};

static_assert(sizeof(BlockQ6K) == q6KBlockBytes, "BlockQ6K must be exactly 210 bytes");

/// @brief Converts an IEEE-754 binary16 bit pattern to IEEE-754 binary32 (`REQ-009`, `GGUF-003`).
/// @details Pure C++23 bit-level conversion handling zero, subnormal, normal, infinity, and NaN.
/// @param[in] bits Raw little-endian 16-bit half-precision bit pattern.
/// @return Equivalent 32-bit `float`.
/// @throws None (noexcept).
[[nodiscard]] float fp16ToFloat32(std::uint16_t bits) noexcept;

/// @brief Dequantizes one 32-element `Q8_0` block into `float` values (`REQ-009`, `GGUF-003`).
/// @details Matches the canonical GGML `dequantize_row_q8_0` formula: `output[i] = fp16(d) * qs[i]`.
/// @param[in] block Input 34-byte `Q8_0` block.
/// @param[out] output Output span receiving exactly `32` dequantized floats.
/// @throws None (noexcept).
void dequantizeQ80(const BlockQ80& block, std::span<float, q80BlockElements> output) noexcept;

/// @brief Dequantizes one 256-element `Q4_K` super-block into `float` values (`REQ-009`, `GGUF-003`).
/// @details Matches the canonical GGML `dequantize_row_q4_K` formula using 8 sub-blocks of 32 weights.
/// @param[in] block Input 144-byte `Q4_K` super-block.
/// @param[out] output Output span receiving exactly `256` dequantized floats.
/// @throws None (noexcept).
void dequantizeQ4K(const BlockQ4K& block, std::span<float, superBlockElements> output) noexcept;

/// @brief Dequantizes one 256-element `Q5_K` super-block into `float` values (`REQ-009`, `GGUF-003`).
/// @details Matches the canonical GGML `dequantize_row_q5_K` formula using 8 sub-blocks of 32 weights.
/// @param[in] block Input 176-byte `Q5_K` super-block.
/// @param[out] output Output span receiving exactly `256` dequantized floats.
/// @throws None (noexcept).
void dequantizeQ5K(const BlockQ5K& block, std::span<float, superBlockElements> output) noexcept;

/// @brief Dequantizes one 256-element `Q6_K` super-block into `float` values (`REQ-009`, `GGUF-003`).
/// @details Matches the canonical GGML `dequantize_row_q6_K` formula using 16 sub-blocks of 16 weights.
/// @param[in] block Input 210-byte `Q6_K` super-block.
/// @param[out] output Output span receiving exactly `256` dequantized floats.
/// @throws None (noexcept).
void dequantizeQ6K(const BlockQ6K& block, std::span<float, superBlockElements> output) noexcept;

} // namespace Gguf
