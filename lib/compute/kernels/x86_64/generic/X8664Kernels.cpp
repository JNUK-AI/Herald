// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-003, COMP-005.
#include "x86_64/generic/X8664Kernels.hpp"

#include "generic/CoreKernels.hpp"
#include "generic/QuantKernels.hpp"
#include "gguf/Quant.hpp"
#include "gguf/Types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h> // System V AMD64 ABI mandatory SSE2 baseline.
#define HERALD_HAVE_X86_64_SSE2 1
#else
#define HERALD_HAVE_X86_64_SSE2 0
#endif

namespace Compute::Kernels::X8664 {

bool isAvailable() noexcept
{
#if HERALD_HAVE_X86_64_SSE2
    return true;
#else
    return false;
#endif
}

#if HERALD_HAVE_X86_64_SSE2

namespace {

    /// @brief Horizontal sum of four packed single-precision lanes in an SSE2 register.
    /// @param[in] v SSE2 register holding 4 floats.
    /// @return Sum `v[0] + v[1] + v[2] + v[3]`.
    /// @throws None (noexcept).
    [[nodiscard]] inline float hsumPs(__m128 v) noexcept
    {
        __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
        __m128 sums = _mm_add_ps(v, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
    }

    /// @brief Unpacks a 6-bit `(scale, min)` pair from a `Q4_K`/`Q5_K` 12-byte scale table.
    /// @param[in] index Sub-block index in `[0, 7]`.
    /// @param[in] scales Packed 12-byte scale/min array.
    /// @param[out] sc Unpacked 6-bit scale.
    /// @param[out] m Unpacked 6-bit minimum.
    /// @throws None (noexcept).
    inline void unpackScaleMinK4(int index, const std::uint8_t scales[12], std::uint8_t& sc, std::uint8_t& m) noexcept
    {
        if (index < 4) {
            sc = static_cast<std::uint8_t>(scales[index] & 63U);
            m = static_cast<std::uint8_t>(scales[index + 4] & 63U);
        } else {
            sc = static_cast<std::uint8_t>((scales[index + 4] & 0x0FU) | ((scales[index - 4] >> 6) << 4));
            m = static_cast<std::uint8_t>((scales[index + 4] >> 4) | ((scales[index] >> 6) << 4));
        }
    }

    /// @brief Converts 4 unsigned bytes in the low 32 bits of `x` to 4 SSE2 `float` lanes.
    /// @param[in] x SSE2 register whose low 4 bytes hold unsigned integers.
    /// @return Float vector `[b0, b1, b2, b3]`.
    /// @throws None (noexcept).
    [[nodiscard]] inline __m128 u8Low4ToF32(__m128i x) noexcept
    {
        const __m128i zero = _mm_setzero_si128();
        const __m128i i16 = _mm_unpacklo_epi8(x, zero);
        const __m128i i32 = _mm_unpacklo_epi16(i16, zero);
        return _mm_cvtepi32_ps(i32);
    }

    /// @brief Converts 4 signed bytes in the low 32 bits of `x` to 4 SSE2 `float` lanes.
    /// @param[in] x SSE2 register whose low 4 bytes hold signed integers.
    /// @return Float vector `[s0, s1, s2, s3]`.
    /// @throws None (noexcept).
    [[nodiscard]] inline __m128 i8Low4ToF32(__m128i x) noexcept
    {
        const __m128i sign8 = _mm_cmpgt_epi8(_mm_setzero_si128(), x);
        const __m128i i16 = _mm_unpacklo_epi8(x, sign8);
        const __m128i sign16 = _mm_cmpgt_epi16(_mm_setzero_si128(), i16);
        const __m128i i32 = _mm_unpacklo_epi16(i16, sign16);
        return _mm_cvtepi32_ps(i32);
    }

    /// @brief SSE2 dot product of two contiguous float arrays using unrolled 4-wide accumulators.
    /// @param[in] a First float pointer.
    /// @param[in] b Second float pointer.
    /// @param[in] count Element count.
    /// @return Inner product `sum(a[i] * b[i])`.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotF32Sse2(const float* a, const float* b, std::size_t count) noexcept
    {
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        std::size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
        }
        for (; i + 4 <= count; i += 4)
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        float sum = hsumPs(_mm_add_ps(acc0, acc1));
        for (; i < count; ++i)
            sum += a[i] * b[i];
        return sum;
    }

    /// @brief Accumulates a fused `Q4_K` super-block dot product directly into 1 token accumulator (`COMP-002`, `COMP-005`).
    /// @param[in] blk `Q4_K` super-block (144 bytes).
    /// @param[in] v Input FP32 activation slice of 256 floats.
    /// @return Block dot-product contribution.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ4KSse2(const Gguf::BlockQ4K& blk, const float* v) noexcept
    {
        const float d = Gguf::fp16ToFloat32(blk.d);
        const float dmin = Gguf::fp16ToFloat32(blk.dmin);
        const __m128i mask0F = _mm_set1_epi8(0x0F);
        float acc = 0.0F;
        int subBlock = 0;
        const std::uint8_t* qs = blk.qs;

        for (int j = 0; j < 256; j += 64) {
            std::uint8_t sc0 = 0;
            std::uint8_t m0 = 0;
            std::uint8_t sc1 = 0;
            std::uint8_t m1 = 0;
            unpackScaleMinK4(subBlock + 0, blk.scales, sc0, m0);
            unpackScaleMinK4(subBlock + 1, blk.scales, sc1, m1);

            __m128 qvLo = _mm_setzero_ps();
            __m128 svLo = _mm_setzero_ps();
            __m128 qvHi = _mm_setzero_ps();
            __m128 svHi = _mm_setzero_ps();
            const float* vlo = v + j;
            const float* vhi = v + j + 32;

            for (int l = 0; l < 32; l += 16) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + l));
                __m128i lo = _mm_and_si128(raw, mask0F);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0F);

                for (int g = 0; g < 16; g += 4) {
                    const __m128 xlo = _mm_loadu_ps(vlo + l + g);
                    const __m128 xhi = _mm_loadu_ps(vhi + l + g);
                    qvLo = _mm_add_ps(qvLo, _mm_mul_ps(u8Low4ToF32(lo), xlo));
                    svLo = _mm_add_ps(svLo, xlo);
                    qvHi = _mm_add_ps(qvHi, _mm_mul_ps(u8Low4ToF32(hi), xhi));
                    svHi = _mm_add_ps(svHi, xhi);
                    lo = _mm_srli_si128(lo, 4);
                    hi = _mm_srli_si128(hi, 4);
                }
            }
            acc += (d * static_cast<float>(sc0)) * hsumPs(qvLo) - (dmin * static_cast<float>(m0)) * hsumPs(svLo);
            acc += (d * static_cast<float>(sc1)) * hsumPs(qvHi) - (dmin * static_cast<float>(m1)) * hsumPs(svHi);
            qs += 32;
            subBlock += 2;
        }
        return acc;
    }

    /// @brief Accumulates a fused `Q5_K` super-block dot product directly into a float (`COMP-002`, `COMP-005`).
    /// @param[in] blk `Q5_K` super-block (176 bytes).
    /// @param[in] v Input FP32 activation slice of 256 floats.
    /// @return Block dot-product contribution.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ5KSse2(const Gguf::BlockQ5K& blk, const float* v) noexcept
    {
        const float d = Gguf::fp16ToFloat32(blk.d);
        const float dmin = Gguf::fp16ToFloat32(blk.dmin);
        const __m128i mask0F = _mm_set1_epi8(0x0F);
        const __m128i mask1 = _mm_set1_epi8(1);
        float acc = 0.0F;
        int subBlock = 0;
        const std::uint8_t* ql = blk.qs;
        const std::uint8_t* qh = blk.qh;

        for (int j = 0; j < 256; j += 64) {
            std::uint8_t sc0 = 0;
            std::uint8_t m0 = 0;
            std::uint8_t sc1 = 0;
            std::uint8_t m1 = 0;
            unpackScaleMinK4(subBlock + 0, blk.scales, sc0, m0);
            unpackScaleMinK4(subBlock + 1, blk.scales, sc1, m1);

            __m128 qvLo = _mm_setzero_ps();
            __m128 svLo = _mm_setzero_ps();
            __m128 qvHi = _mm_setzero_ps();
            __m128 svHi = _mm_setzero_ps();
            const float* vlo = v + j;
            const float* vhi = v + j + 32;
            const int bitLo = subBlock;
            const int bitHi = subBlock + 1;

            for (int l = 0; l < 32; l += 16) {
                const __m128i rawL = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                const __m128i rawH = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));
                const __m128i hbLo = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, bitLo), mask1), 4);
                const __m128i hbHi = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, bitHi), mask1), 4);
                __m128i lo = _mm_or_si128(_mm_and_si128(rawL, mask0F), hbLo);
                __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(rawL, 4), mask0F), hbHi);

                for (int g = 0; g < 16; g += 4) {
                    const __m128 xlo = _mm_loadu_ps(vlo + l + g);
                    const __m128 xhi = _mm_loadu_ps(vhi + l + g);
                    qvLo = _mm_add_ps(qvLo, _mm_mul_ps(u8Low4ToF32(lo), xlo));
                    svLo = _mm_add_ps(svLo, xlo);
                    qvHi = _mm_add_ps(qvHi, _mm_mul_ps(u8Low4ToF32(hi), xhi));
                    svHi = _mm_add_ps(svHi, xhi);
                    lo = _mm_srli_si128(lo, 4);
                    hi = _mm_srli_si128(hi, 4);
                }
            }
            acc += (d * static_cast<float>(sc0)) * hsumPs(qvLo) - (dmin * static_cast<float>(m0)) * hsumPs(svLo);
            acc += (d * static_cast<float>(sc1)) * hsumPs(qvHi) - (dmin * static_cast<float>(m1)) * hsumPs(svHi);
            ql += 32;
            subBlock += 2;
        }
        return acc;
    }

    /// @brief Accumulates a fused `Q6_K` super-block dot product directly into a float (`COMP-002`, `COMP-005`).
    /// @param[in] blk `Q6_K` super-block (210 bytes).
    /// @param[in] v Input FP32 activation slice of 256 floats.
    /// @return Block dot-product contribution.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ6KSse2(const Gguf::BlockQ6K& blk, const float* v) noexcept
    {
        const float d = Gguf::fp16ToFloat32(blk.d);
        const __m128i mask0F = _mm_set1_epi8(0x0F);
        const __m128i mask03 = _mm_set1_epi8(0x03);
        const __m128 thirtyTwo = _mm_set1_ps(32.0F);
        const std::uint8_t* ql = blk.ql;
        const std::uint8_t* qh = blk.qh;
        const std::int8_t* sc = blk.scales;
        float acc = 0.0F;

        for (std::size_t n = 0; n < 256; n += 128) {
            for (std::size_t l = 0; l < 32; l += 16) {
                const std::size_t is = l / 16;
                const __m128i rawL0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                const __m128i rawL1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l + 32));
                const __m128i rawH = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));

                __m128i q1 = _mm_or_si128(_mm_and_si128(rawL0, mask0F), _mm_slli_epi16(_mm_and_si128(rawH, mask03), 4));
                __m128i q2 = _mm_or_si128(_mm_and_si128(rawL1, mask0F), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, 2), mask03), 4));
                __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(rawL0, 4), mask0F), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, 4), mask03), 4));
                __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(rawL1, 4), mask0F), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, 6), mask03), 4));

                __m128 a1 = _mm_setzero_ps();
                __m128 a2 = _mm_setzero_ps();
                __m128 a3 = _mm_setzero_ps();
                __m128 a4 = _mm_setzero_ps();

                for (std::size_t g = 0; g < 16; g += 4) {
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_sub_ps(u8Low4ToF32(q1), thirtyTwo), _mm_loadu_ps(v + n + l + g + 0)));
                    a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_sub_ps(u8Low4ToF32(q2), thirtyTwo), _mm_loadu_ps(v + n + l + g + 32)));
                    a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_sub_ps(u8Low4ToF32(q3), thirtyTwo), _mm_loadu_ps(v + n + l + g + 64)));
                    a4 = _mm_add_ps(a4, _mm_mul_ps(_mm_sub_ps(u8Low4ToF32(q4), thirtyTwo), _mm_loadu_ps(v + n + l + g + 96)));
                    q1 = _mm_srli_si128(q1, 4);
                    q2 = _mm_srli_si128(q2, 4);
                    q3 = _mm_srli_si128(q3, 4);
                    q4 = _mm_srli_si128(q4, 4);
                }

                acc += (d * static_cast<float>(sc[is + 0])) * hsumPs(a1);
                acc += (d * static_cast<float>(sc[is + 2])) * hsumPs(a2);
                acc += (d * static_cast<float>(sc[is + 4])) * hsumPs(a3);
                acc += (d * static_cast<float>(sc[is + 6])) * hsumPs(a4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        return acc;
    }

    /// @brief Accumulates a fused `Q8_0` 32-element block dot product directly into a float (`COMP-002`, `COMP-005`).
    /// @param[in] blk `Q8_0` block (34 bytes).
    /// @param[in] v Input FP32 activation slice of 32 floats.
    /// @return Block dot-product contribution.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ80Sse2(const Gguf::BlockQ80& blk, const float* v) noexcept
    {
        const float d = Gguf::fp16ToFloat32(blk.d);
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        for (int l = 0; l < 32; l += 16) {
            __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + l));
            for (int g = 0; g < 16; g += 4) {
                const __m128 wf = i8Low4ToF32(q);
                const __m128 vf = _mm_loadu_ps(v + l + g);
                if (g < 8)
                    acc0 = _mm_add_ps(acc0, _mm_mul_ps(wf, vf));
                else
                    acc1 = _mm_add_ps(acc1, _mm_mul_ps(wf, vf));
                q = _mm_srli_si128(q, 4);
            }
        }
        return d * hsumPs(_mm_add_ps(acc0, acc1));
    }

    /// @brief Minimum row count threshold for waking worker threads on matrix ops.
    inline constexpr std::size_t minParallelRows = 16;

    /// @brief Context passed to row-parallel F32 matrix-vector worker slices.
    struct MatVecF32Ctx {
        float* dst; ///< Output float pointer.
        const float* weights; ///< Row-major F32 weight pointer.
        const float* vec; ///< Input activation pointer.
        std::size_t cols; ///< Inner dimension.
    };

    /// @brief Context passed to row-parallel quantized matrix-vector worker slices.
    struct MatVecQuantCtx {
        float* dst; ///< Output float pointer.
        const std::byte* weights; ///< Row-major quantized weight pointer.
        const float* vec; ///< Input activation pointer.
        std::size_t cols; ///< Inner dimension.
        std::size_t blocksPerRow; ///< Quantized blocks per row.
    };

    /// @brief Context passed to row-parallel F32/quantized batched matrix multiplication.
    struct MatMatCtx {
        float* dst; ///< Output buffer (`batch * rows`).
        const std::byte* weights; ///< Weight pointer.
        const float* x; ///< Input batch pointer (`batch * cols`).
        std::size_t rows; ///< Output row count.
        std::size_t cols; ///< Inner dimension.
        std::size_t batch; ///< Batch size.
        std::size_t blocksPerRow; ///< Blocks per row (unused for F32).
    };

    /// @brief Context passed to row-parallel fused Q4_K SwiGLU.
    struct FusedSwiGluCtx {
        float* dst; ///< Output pointer.
        const std::byte* gateWeights; ///< Gate Q4_K weights.
        const std::byte* upWeights; ///< Up Q4_K weights.
        const float* vec; ///< Input vector.
        std::size_t cols; ///< Inner dimension.
        std::size_t blocksPerRow; ///< Super-blocks per row.
    };

    /// @brief Context passed to batched RMSNorm worker slices.
    struct RmsNormBatchCtx {
        float* dst; ///< Output batch pointer.
        const float* x; ///< Input batch pointer.
        const float* weight; ///< Scale vector pointer.
        std::size_t count; ///< Vector width.
        float eps; ///< Stability epsilon.
    };

    /// @brief Context passed to single/batched GQA attention worker slices.
    struct GqaCtx {
        float* out; ///< Output buffer pointer.
        const float* q; ///< Query pointer.
        const float* kCache; ///< Key cache pointer.
        const float* vCache; ///< Value cache pointer.
        std::size_t numQHeads; ///< Query head count.
        std::size_t numKVHeads; ///< KV head count.
        std::size_t headDim; ///< Head dimension.
        std::size_t posStart; ///< Active seqLen (single) or posStart (batch).
        std::size_t batch; ///< Batch token count.
        float scale; ///< Attention scale factor.
    };

    /// @brief Context passed to parallel argmax reduction.
    struct ArgmaxCtx {
        const float* logits; ///< Input logits pointer.
        std::size_t count; ///< Total logits count.
        std::array<float, 64> localMax { }; ///< Per-chunk maximum value.
        std::array<std::uint32_t, 64> localIdx { }; ///< Per-chunk winning index.
        std::size_t chunkCount { 1 }; ///< Number of chunks.
    };

    /// @brief Computes fused dot product for one Q4_K row using SSE2.
    /// @param[in] rowPtr Pointer to row's Q4_K super-blocks.
    /// @param[in] vec Input activation pointer.
    /// @param[in] blocksPerRow Super-blocks per row.
    /// @return Dot product value.
    /// @throws None (noexcept).
    [[nodiscard]] float dotRowQ4K(const std::byte* rowPtr, const float* vec, std::size_t blocksPerRow) noexcept
    {
        float acc = 0.0F;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ4K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
            acc += dotBlockQ4KSse2(blk, vec + b * Gguf::superBlockElements);
        }
        return acc;
    }

    /// @brief Computes fused dot product for one Q5_K row using SSE2.
    /// @param[in] rowPtr Pointer to row's Q5_K super-blocks.
    /// @param[in] vec Input activation pointer.
    /// @param[in] blocksPerRow Super-blocks per row.
    /// @return Dot product value.
    /// @throws None (noexcept).
    [[nodiscard]] float dotRowQ5K(const std::byte* rowPtr, const float* vec, std::size_t blocksPerRow) noexcept
    {
        float acc = 0.0F;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ5K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
            acc += dotBlockQ5KSse2(blk, vec + b * Gguf::superBlockElements);
        }
        return acc;
    }

    /// @brief Computes fused dot product for one Q6_K row using SSE2.
    /// @param[in] rowPtr Pointer to row's Q6_K super-blocks.
    /// @param[in] vec Input activation pointer.
    /// @param[in] blocksPerRow Super-blocks per row.
    /// @return Dot product value.
    /// @throws None (noexcept).
    [[nodiscard]] float dotRowQ6K(const std::byte* rowPtr, const float* vec, std::size_t blocksPerRow) noexcept
    {
        float acc = 0.0F;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ6K blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
            acc += dotBlockQ6KSse2(blk, vec + b * Gguf::superBlockElements);
        }
        return acc;
    }

    /// @brief Computes fused dot product for one Q8_0 row using SSE2.
    /// @param[in] rowPtr Pointer to row's Q8_0 blocks.
    /// @param[in] vec Input activation pointer.
    /// @param[in] blocksPerRow Blocks per row.
    /// @return Dot product value.
    /// @throws None (noexcept).
    [[nodiscard]] float dotRowQ80(const std::byte* rowPtr, const float* vec, std::size_t blocksPerRow) noexcept
    {
        float acc = 0.0F;
        for (std::size_t b = 0; b < blocksPerRow; ++b) {
            Gguf::BlockQ80 blk { };
            std::memcpy(&blk, rowPtr + b * Gguf::q80BlockBytes, sizeof(blk));
            acc += dotBlockQ80Sse2(blk, vec + b * Gguf::q80BlockElements);
        }
        return acc;
    }

} // namespace

void matVecF32(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    MatVecF32Ctx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = reinterpret_cast<const float*>(weights.data()),
        .vec = reinterpret_cast<const float*>(vec.data()),
        .cols = cols
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatVecF32Ctx*>(raw);
            for (std::size_t r = begin; r < end; ++r)
                c->dst[r] = dotF32Sse2(c->weights + r * c->cols, c->vec, c->cols);
        },
        &ctx);
}

void matVecQ4K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    MatVecQuantCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .vec = reinterpret_cast<const float*>(vec.data()),
        .cols = cols,
        .blocksPerRow = cols / Gguf::superBlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatVecQuantCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q4KBlockBytes;
            for (std::size_t r = begin; r < end; ++r)
                c->dst[r] = dotRowQ4K(c->weights + r * rowBytes, c->vec, c->blocksPerRow);
        },
        &ctx);
}

void matVecQ5K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    MatVecQuantCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .vec = reinterpret_cast<const float*>(vec.data()),
        .cols = cols,
        .blocksPerRow = cols / Gguf::superBlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatVecQuantCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q5KBlockBytes;
            for (std::size_t r = begin; r < end; ++r)
                c->dst[r] = dotRowQ5K(c->weights + r * rowBytes, c->vec, c->blocksPerRow);
        },
        &ctx);
}

void matVecQ6K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    MatVecQuantCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .vec = reinterpret_cast<const float*>(vec.data()),
        .cols = cols,
        .blocksPerRow = cols / Gguf::superBlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatVecQuantCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q6KBlockBytes;
            for (std::size_t r = begin; r < end; ++r)
                c->dst[r] = dotRowQ6K(c->weights + r * rowBytes, c->vec, c->blocksPerRow);
        },
        &ctx);
}

void matVecQ80(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    MatVecQuantCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .vec = reinterpret_cast<const float*>(vec.data()),
        .cols = cols,
        .blocksPerRow = cols / Gguf::q80BlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatVecQuantCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q80BlockBytes;
            for (std::size_t r = begin; r < end; ++r)
                c->dst[r] = dotRowQ80(c->weights + r * rowBytes, c->vec, c->blocksPerRow);
        },
        &ctx);
}

void matMatF32(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    MatMatCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .x = reinterpret_cast<const float*>(x.data()),
        .rows = rows,
        .cols = cols,
        .batch = batch,
        .blocksPerRow = 0
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatMatCtx*>(raw);
            const auto* w = reinterpret_cast<const float*>(c->weights);
            for (std::size_t r = begin; r < end; ++r) {
                const float* row = w + r * c->cols;
                for (std::size_t t = 0; t < c->batch; ++t)
                    c->dst[t * c->rows + r] = dotF32Sse2(row, c->x + t * c->cols, c->cols);
            }
        },
        &ctx);
}

void matMatQ4K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    MatMatCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .x = reinterpret_cast<const float*>(x.data()),
        .rows = rows,
        .cols = cols,
        .batch = batch,
        .blocksPerRow = cols / Gguf::superBlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatMatCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q4KBlockBytes;
            const __m128i mask0F = _mm_set1_epi8(0x0F);
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                for (std::size_t t0 = 0; t0 < c->batch; t0 += 4) {
                    const std::size_t tn = std::min<std::size_t>(4, c->batch - t0);
                    std::array<float, 4> acc { 0.0F, 0.0F, 0.0F, 0.0F };
                    for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                        Gguf::BlockQ4K blk { };
                        std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
                        const float d = Gguf::fp16ToFloat32(blk.d);
                        const float dmin = Gguf::fp16ToFloat32(blk.dmin);
                        const std::size_t colOff = b * Gguf::superBlockElements;
                        const std::uint8_t* qs = blk.qs;
                        int subBlock = 0;
                        for (int j = 0; j < 256; j += 64) {
                            std::uint8_t sc0 = 0;
                            std::uint8_t m0 = 0;
                            std::uint8_t sc1 = 0;
                            std::uint8_t m1 = 0;
                            unpackScaleMinK4(subBlock + 0, blk.scales, sc0, m0);
                            unpackScaleMinK4(subBlock + 1, blk.scales, sc1, m1);
                            const float d0f = d * static_cast<float>(sc0);
                            const float m0f = dmin * static_cast<float>(m0);
                            const float d1f = d * static_cast<float>(sc1);
                            const float m1f = dmin * static_cast<float>(m1);
                            __m128 qvLo[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            __m128 svLo[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            __m128 qvHi[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            __m128 svHi[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            for (int l = 0; l < 32; l += 16) {
                                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + l));
                                __m128i lo = _mm_and_si128(raw, mask0F);
                                __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0F);
                                for (int g = 0; g < 16; g += 4) {
                                    const __m128 wfLo = u8Low4ToF32(lo);
                                    const __m128 wfHi = u8Low4ToF32(hi);
                                    for (std::size_t k = 0; k < tn; ++k) {
                                        const float* xp = c->x + (t0 + k) * c->cols + colOff + j + l + g;
                                        const __m128 xlo = _mm_loadu_ps(xp);
                                        const __m128 xhi = _mm_loadu_ps(xp + 32);
                                        qvLo[k] = _mm_add_ps(qvLo[k], _mm_mul_ps(wfLo, xlo));
                                        svLo[k] = _mm_add_ps(svLo[k], xlo);
                                        qvHi[k] = _mm_add_ps(qvHi[k], _mm_mul_ps(wfHi, xhi));
                                        svHi[k] = _mm_add_ps(svHi[k], xhi);
                                    }
                                    lo = _mm_srli_si128(lo, 4);
                                    hi = _mm_srli_si128(hi, 4);
                                }
                            }
                            for (std::size_t k = 0; k < tn; ++k) {
                                acc[k] += d0f * hsumPs(qvLo[k]) - m0f * hsumPs(svLo[k]);
                                acc[k] += d1f * hsumPs(qvHi[k]) - m1f * hsumPs(svHi[k]);
                            }
                            qs += 32;
                            subBlock += 2;
                        }
                    }
                    for (std::size_t k = 0; k < tn; ++k)
                        c->dst[(t0 + k) * c->rows + r] = acc[k];
                }
            }
        },
        &ctx);
}

void matMatQ5K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    MatMatCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .x = reinterpret_cast<const float*>(x.data()),
        .rows = rows,
        .cols = cols,
        .batch = batch,
        .blocksPerRow = cols / Gguf::superBlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatMatCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q5KBlockBytes;
            const __m128i mask0F = _mm_set1_epi8(0x0F);
            const __m128i mask1 = _mm_set1_epi8(1);
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                for (std::size_t t0 = 0; t0 < c->batch; t0 += 4) {
                    const std::size_t tn = std::min<std::size_t>(4, c->batch - t0);
                    std::array<float, 4> acc { 0.0F, 0.0F, 0.0F, 0.0F };
                    for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                        Gguf::BlockQ5K blk { };
                        std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
                        const float d = Gguf::fp16ToFloat32(blk.d);
                        const float dmin = Gguf::fp16ToFloat32(blk.dmin);
                        const std::size_t colOff = b * Gguf::superBlockElements;
                        const std::uint8_t* ql = blk.qs;
                        const std::uint8_t* qh = blk.qh;
                        int subBlock = 0;
                        for (int j = 0; j < 256; j += 64) {
                            std::uint8_t sc0 = 0;
                            std::uint8_t m0 = 0;
                            std::uint8_t sc1 = 0;
                            std::uint8_t m1 = 0;
                            unpackScaleMinK4(subBlock + 0, blk.scales, sc0, m0);
                            unpackScaleMinK4(subBlock + 1, blk.scales, sc1, m1);
                            const float d0f = d * static_cast<float>(sc0);
                            const float m0f = dmin * static_cast<float>(m0);
                            const float d1f = d * static_cast<float>(sc1);
                            const float m1f = dmin * static_cast<float>(m1);
                            __m128 qvLo[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            __m128 svLo[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            __m128 qvHi[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            __m128 svHi[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                            const int bitLo = subBlock;
                            const int bitHi = subBlock + 1;
                            for (int l = 0; l < 32; l += 16) {
                                const __m128i rawL = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                                const __m128i rawH = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));
                                const __m128i hbLo = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, bitLo), mask1), 4);
                                const __m128i hbHi = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, bitHi), mask1), 4);
                                __m128i lo = _mm_or_si128(_mm_and_si128(rawL, mask0F), hbLo);
                                __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(rawL, 4), mask0F), hbHi);
                                for (int g = 0; g < 16; g += 4) {
                                    const __m128 wfLo = u8Low4ToF32(lo);
                                    const __m128 wfHi = u8Low4ToF32(hi);
                                    for (std::size_t k = 0; k < tn; ++k) {
                                        const float* xp = c->x + (t0 + k) * c->cols + colOff + j + l + g;
                                        const __m128 xlo = _mm_loadu_ps(xp);
                                        const __m128 xhi = _mm_loadu_ps(xp + 32);
                                        qvLo[k] = _mm_add_ps(qvLo[k], _mm_mul_ps(wfLo, xlo));
                                        svLo[k] = _mm_add_ps(svLo[k], xlo);
                                        qvHi[k] = _mm_add_ps(qvHi[k], _mm_mul_ps(wfHi, xhi));
                                        svHi[k] = _mm_add_ps(svHi[k], xhi);
                                    }
                                    lo = _mm_srli_si128(lo, 4);
                                    hi = _mm_srli_si128(hi, 4);
                                }
                            }
                            for (std::size_t k = 0; k < tn; ++k) {
                                acc[k] += d0f * hsumPs(qvLo[k]) - m0f * hsumPs(svLo[k]);
                                acc[k] += d1f * hsumPs(qvHi[k]) - m1f * hsumPs(svHi[k]);
                            }
                            ql += 32;
                            subBlock += 2;
                        }
                    }
                    for (std::size_t k = 0; k < tn; ++k)
                        c->dst[(t0 + k) * c->rows + r] = acc[k];
                }
            }
        },
        &ctx);
}

void matMatQ6K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    MatMatCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .x = reinterpret_cast<const float*>(x.data()),
        .rows = rows,
        .cols = cols,
        .batch = batch,
        .blocksPerRow = cols / Gguf::superBlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatMatCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q6KBlockBytes;
            const __m128i mask0F = _mm_set1_epi8(0x0F);
            const __m128i mask03 = _mm_set1_epi8(0x03);
            const __m128 thirtyTwo = _mm_set1_ps(32.0F);
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                for (std::size_t t0 = 0; t0 < c->batch; t0 += 4) {
                    const std::size_t tn = std::min<std::size_t>(4, c->batch - t0);
                    std::array<float, 4> acc { 0.0F, 0.0F, 0.0F, 0.0F };
                    for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                        Gguf::BlockQ6K blk { };
                        std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
                        const float d = Gguf::fp16ToFloat32(blk.d);
                        const std::size_t colOff = b * Gguf::superBlockElements;
                        const std::uint8_t* ql = blk.ql;
                        const std::uint8_t* qh = blk.qh;
                        const std::int8_t* sc = blk.scales;
                        for (std::size_t n = 0; n < 256; n += 128) {
                            for (std::size_t l = 0; l < 32; l += 16) {
                                const std::size_t is = l / 16;
                                const __m128i rawL0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                                const __m128i rawL1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l + 32));
                                const __m128i rawH = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));
                                __m128i q1 = _mm_or_si128(_mm_and_si128(rawL0, mask0F), _mm_slli_epi16(_mm_and_si128(rawH, mask03), 4));
                                __m128i q2 = _mm_or_si128(_mm_and_si128(rawL1, mask0F), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, 2), mask03), 4));
                                __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(rawL0, 4), mask0F), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, 4), mask03), 4));
                                __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(rawL1, 4), mask0F), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(rawH, 6), mask03), 4));
                                __m128 a1[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                                __m128 a2[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                                __m128 a3[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                                __m128 a4[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                                for (std::size_t g = 0; g < 16; g += 4) {
                                    const __m128 w1 = _mm_sub_ps(u8Low4ToF32(q1), thirtyTwo);
                                    const __m128 w2 = _mm_sub_ps(u8Low4ToF32(q2), thirtyTwo);
                                    const __m128 w3 = _mm_sub_ps(u8Low4ToF32(q3), thirtyTwo);
                                    const __m128 w4 = _mm_sub_ps(u8Low4ToF32(q4), thirtyTwo);
                                    for (std::size_t k = 0; k < tn; ++k) {
                                        const float* xp = c->x + (t0 + k) * c->cols + colOff + n + l + g;
                                        a1[k] = _mm_add_ps(a1[k], _mm_mul_ps(w1, _mm_loadu_ps(xp + 0)));
                                        a2[k] = _mm_add_ps(a2[k], _mm_mul_ps(w2, _mm_loadu_ps(xp + 32)));
                                        a3[k] = _mm_add_ps(a3[k], _mm_mul_ps(w3, _mm_loadu_ps(xp + 64)));
                                        a4[k] = _mm_add_ps(a4[k], _mm_mul_ps(w4, _mm_loadu_ps(xp + 96)));
                                    }
                                    q1 = _mm_srli_si128(q1, 4);
                                    q2 = _mm_srli_si128(q2, 4);
                                    q3 = _mm_srli_si128(q3, 4);
                                    q4 = _mm_srli_si128(q4, 4);
                                }
                                const float s0 = d * static_cast<float>(sc[is + 0]);
                                const float s2 = d * static_cast<float>(sc[is + 2]);
                                const float s4 = d * static_cast<float>(sc[is + 4]);
                                const float s6 = d * static_cast<float>(sc[is + 6]);
                                for (std::size_t k = 0; k < tn; ++k)
                                    acc[k] += s0 * hsumPs(a1[k]) + s2 * hsumPs(a2[k]) + s4 * hsumPs(a3[k]) + s6 * hsumPs(a4[k]);
                            }
                            ql += 64;
                            qh += 32;
                            sc += 8;
                        }
                    }
                    for (std::size_t k = 0; k < tn; ++k)
                        c->dst[(t0 + k) * c->rows + r] = acc[k];
                }
            }
        },
        &ctx);
}

void matMatQ80(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    MatMatCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .weights = weights.data(),
        .x = reinterpret_cast<const float*>(x.data()),
        .rows = rows,
        .cols = cols,
        .batch = batch,
        .blocksPerRow = cols / Gguf::q80BlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<MatMatCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q80BlockBytes;
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                for (std::size_t t0 = 0; t0 < c->batch; t0 += 4) {
                    const std::size_t tn = std::min<std::size_t>(4, c->batch - t0);
                    std::array<float, 4> acc { 0.0F, 0.0F, 0.0F, 0.0F };
                    for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                        Gguf::BlockQ80 blk { };
                        std::memcpy(&blk, rowPtr + b * Gguf::q80BlockBytes, sizeof(blk));
                        const float d = Gguf::fp16ToFloat32(blk.d);
                        const std::size_t colOff = b * Gguf::q80BlockElements;
                        __m128 bv[4] { _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps() };
                        for (int l = 0; l < 32; l += 16) {
                            __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + l));
                            for (int g = 0; g < 16; g += 4) {
                                const __m128 wf = i8Low4ToF32(q);
                                for (std::size_t k = 0; k < tn; ++k)
                                    bv[k] = _mm_add_ps(bv[k], _mm_mul_ps(wf, _mm_loadu_ps(c->x + (t0 + k) * c->cols + colOff + l + g)));
                                q = _mm_srli_si128(q, 4);
                            }
                        }
                        for (std::size_t k = 0; k < tn; ++k)
                            acc[k] += d * hsumPs(bv[k]);
                    }
                    for (std::size_t k = 0; k < tn; ++k)
                        c->dst[(t0 + k) * c->rows + r] = acc[k];
                }
            }
        },
        &ctx);
}

void fusedSwiGluQ4K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    FusedSwiGluCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .gateWeights = gateWeights.data(),
        .upWeights = upWeights.data(),
        .vec = reinterpret_cast<const float*>(vec.data()),
        .cols = cols,
        .blocksPerRow = cols / Gguf::superBlockElements
    };
    pool.parallelFor(
        rows,
        minParallelRows,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<FusedSwiGluCtx*>(raw);
            const std::size_t rowBytes = c->blocksPerRow * Gguf::q4KBlockBytes;
            for (std::size_t r = begin; r < end; ++r) {
                const float g = dotRowQ4K(c->gateWeights + r * rowBytes, c->vec, c->blocksPerRow);
                const float u = dotRowQ4K(c->upWeights + r * rowBytes, c->vec, c->blocksPerRow);
                c->dst[r] = (g / (1.0F + std::exp(-g))) * u;
            }
        },
        &ctx);
}

void rmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept
{
    const auto* xp = reinterpret_cast<const float*>(x.data());
    const auto* wp = reinterpret_cast<const float*>(weight.data());
    auto* dp = reinterpret_cast<float*>(dst.data());
    const float sumSq = dotF32Sse2(xp, xp, count);
    const float invRms = 1.0F / std::sqrt(sumSq / static_cast<float>(count) + eps);
    const __m128 scaleV = _mm_set1_ps(invRms);
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4)
        _mm_storeu_ps(dp + i, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xp + i), scaleV), _mm_loadu_ps(wp + i)));
    for (; i < count; ++i)
        dp[i] = xp[i] * invRms * wp[i];
}

void rmsNormBatch(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept
{
    RmsNormBatchCtx ctx {
        .dst = reinterpret_cast<float*>(dst.data()),
        .x = reinterpret_cast<const float*>(x.data()),
        .weight = reinterpret_cast<const float*>(weight.data()),
        .count = count,
        .eps = eps
    };
    pool.parallelFor(
        batch,
        2,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<RmsNormBatchCtx*>(raw);
            for (std::size_t t = begin; t < end; ++t) {
                const float* xp = c->x + t * c->count;
                float* dp = c->dst + t * c->count;
                const float sumSq = dotF32Sse2(xp, xp, c->count);
                const float invRms = 1.0F / std::sqrt(sumSq / static_cast<float>(c->count) + c->eps);
                const __m128 scaleV = _mm_set1_ps(invRms);
                std::size_t i = 0;
                for (; i + 4 <= c->count; i += 4)
                    _mm_storeu_ps(dp + i, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xp + i), scaleV), _mm_loadu_ps(c->weight + i)));
                for (; i < c->count; ++i)
                    dp[i] = xp[i] * invRms * c->weight[i];
            }
        },
        &ctx);
}

void gqaAttention(ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale) noexcept
{
    GqaCtx ctx {
        .out = reinterpret_cast<float*>(out.data()),
        .q = reinterpret_cast<const float*>(q.data()),
        .kCache = reinterpret_cast<const float*>(kCache.data()),
        .vCache = reinterpret_cast<const float*>(vCache.data()),
        .numQHeads = numQHeads,
        .numKVHeads = numKVHeads,
        .headDim = headDim,
        .posStart = seqLen,
        .batch = 1,
        .scale = scale
    };
    pool.parallelFor(
        numQHeads,
        2,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<GqaCtx*>(raw);
            const std::size_t kvDim = c->numKVHeads * c->headDim;
            const std::size_t groupSize = c->numQHeads / c->numKVHeads;
            std::array<float, 512> outAcc { };
            for (std::size_t h = begin; h < end; ++h) {
                const std::size_t kvh = h / groupSize;
                const float* qh = c->q + h * c->headDim;
                float* oh = c->out + h * c->headDim;
                float maxScore = -std::numeric_limits<float>::infinity();
                float denom = 0.0F;
                if (c->headDim <= outAcc.size()) {
                    std::fill_n(outAcc.data(), c->headDim, 0.0F);
                    for (std::size_t s = 0; s < c->posStart; ++s) {
                        const float* ks = c->kCache + s * kvDim + kvh * c->headDim;
                        const float* vs = c->vCache + s * kvDim + kvh * c->headDim;
                        const float score = dotF32Sse2(qh, ks, c->headDim) * c->scale;
                        const float newMax = score > maxScore ? score : maxScore;
                        const float alpha = std::exp(maxScore - newMax);
                        const float w = std::exp(score - newMax);
                        denom = denom * alpha + w;
                        maxScore = newMax;
                        const __m128 alphaV = _mm_set1_ps(alpha);
                        const __m128 wV = _mm_set1_ps(w);
                        std::size_t d = 0;
                        for (; d + 4 <= c->headDim; d += 4)
                            _mm_storeu_ps(outAcc.data() + d, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(outAcc.data() + d), alphaV), _mm_mul_ps(_mm_loadu_ps(vs + d), wV)));
                        for (; d < c->headDim; ++d)
                            outAcc[d] = outAcc[d] * alpha + vs[d] * w;
                    }
                    const float inv = denom > 0.0F ? (1.0F / denom) : 0.0F;
                    for (std::size_t d = 0; d < c->headDim; ++d)
                        oh[d] = outAcc[d] * inv;
                }
            }
        },
        &ctx);
}

void gqaAttentionBatch(ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale) noexcept
{
    GqaCtx ctx {
        .out = reinterpret_cast<float*>(out.data()),
        .q = reinterpret_cast<const float*>(q.data()),
        .kCache = reinterpret_cast<const float*>(kCache.data()),
        .vCache = reinterpret_cast<const float*>(vCache.data()),
        .numQHeads = numQHeads,
        .numKVHeads = numKVHeads,
        .headDim = headDim,
        .posStart = posStart,
        .batch = batch,
        .scale = scale
    };
    pool.parallelFor(
        numQHeads * batch,
        2,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<GqaCtx*>(raw);
            const std::size_t kvDim = c->numKVHeads * c->headDim;
            const std::size_t qDim = c->numQHeads * c->headDim;
            const std::size_t groupSize = c->numQHeads / c->numKVHeads;
            std::array<float, 512> outAcc { };
            for (std::size_t idx = begin; idx < end; ++idx) {
                const std::size_t t = idx / c->numQHeads;
                const std::size_t h = idx % c->numQHeads;
                const std::size_t kvh = h / groupSize;
                const std::size_t seqLen = c->posStart + t + 1;
                const float* qh = c->q + t * qDim + h * c->headDim;
                float* oh = c->out + t * qDim + h * c->headDim;
                float maxScore = -std::numeric_limits<float>::infinity();
                float denom = 0.0F;
                if (c->headDim <= outAcc.size()) {
                    std::fill_n(outAcc.data(), c->headDim, 0.0F);
                    for (std::size_t s = 0; s < seqLen; ++s) {
                        const float* ks = c->kCache + s * kvDim + kvh * c->headDim;
                        const float* vs = c->vCache + s * kvDim + kvh * c->headDim;
                        const float score = dotF32Sse2(qh, ks, c->headDim) * c->scale;
                        const float newMax = score > maxScore ? score : maxScore;
                        const float alpha = std::exp(maxScore - newMax);
                        const float w = std::exp(score - newMax);
                        denom = denom * alpha + w;
                        maxScore = newMax;
                        const __m128 alphaV = _mm_set1_ps(alpha);
                        const __m128 wV = _mm_set1_ps(w);
                        std::size_t d = 0;
                        for (; d + 4 <= c->headDim; d += 4)
                            _mm_storeu_ps(outAcc.data() + d, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(outAcc.data() + d), alphaV), _mm_mul_ps(_mm_loadu_ps(vs + d), wV)));
                        for (; d < c->headDim; ++d)
                            outAcc[d] = outAcc[d] * alpha + vs[d] * w;
                    }
                    const float inv = denom > 0.0F ? (1.0F / denom) : 0.0F;
                    for (std::size_t d = 0; d < c->headDim; ++d)
                        oh[d] = outAcc[d] * inv;
                }
            }
        },
        &ctx);
}

std::uint32_t argmax(ThreadPool& pool, const std::vector<std::byte>& logits, std::size_t count) noexcept
{
    if (count < 4096)
        return Generic::argmax(logits, count);

    ArgmaxCtx ctx {
        .logits = reinterpret_cast<const float*>(logits.data()),
        .count = count
    };
    ctx.chunkCount = std::min<std::size_t>(ctx.localMax.size(), pool.threadCount());
    pool.parallelFor(
        ctx.chunkCount,
        2,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<ArgmaxCtx*>(raw);
            const std::size_t perChunk = (c->count + c->chunkCount - 1) / c->chunkCount;
            for (std::size_t ch = begin; ch < end; ++ch) {
                const std::size_t lo = std::min(c->count, ch * perChunk);
                const std::size_t hi = std::min(c->count, lo + perChunk);
                if (lo >= hi) {
                    c->localMax[ch] = -std::numeric_limits<float>::infinity();
                    c->localIdx[ch] = static_cast<std::uint32_t>(c->count);
                    continue;
                }
                float bestVal = c->logits[lo];
                std::uint32_t bestIdx = static_cast<std::uint32_t>(lo);
                for (std::size_t i = lo + 1; i < hi; ++i) {
                    const float v = c->logits[i];
                    if (v > bestVal) {
                        bestVal = v;
                        bestIdx = static_cast<std::uint32_t>(i);
                    }
                }
                c->localMax[ch] = bestVal;
                c->localIdx[ch] = bestIdx;
            }
        },
        &ctx);

    float bestVal = ctx.localMax[0];
    std::uint32_t bestIdx = ctx.localIdx[0];
    for (std::size_t ch = 1; ch < ctx.chunkCount; ++ch) {
        if (ctx.localMax[ch] > bestVal || (ctx.localMax[ch] == bestVal && ctx.localIdx[ch] < bestIdx)) {
            bestVal = ctx.localMax[ch];
            bestIdx = ctx.localIdx[ch];
        }
    }
    return bestIdx;
}

#else

void matVecF32(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    Generic::matVecF32(dst, weights, vec, rows, cols);
}
void matVecQ4K(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    Generic::matVecQ4K(dst, weights, vec, rows, cols);
}
void matVecQ5K(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    Generic::matVecQ5K(dst, weights, vec, rows, cols);
}
void matVecQ6K(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    Generic::matVecQ6K(dst, weights, vec, rows, cols);
}
void matVecQ80(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    Generic::matVecQ80(dst, weights, vec, rows, cols);
}
void matMatF32(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    Generic::matMatF32(dst, weights, x, rows, cols, batch);
}
void matMatQ4K(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    Generic::matMatQ4K(dst, weights, x, rows, cols, batch);
}
void matMatQ5K(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    Generic::matMatQ5K(dst, weights, x, rows, cols, batch);
}
void matMatQ6K(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    Generic::matMatQ6K(dst, weights, x, rows, cols, batch);
}
void matMatQ80(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    Generic::matMatQ80(dst, weights, x, rows, cols, batch);
}
void fusedSwiGluQ4K(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    Generic::fusedSwiGluQ4K(dst, gateWeights, upWeights, vec, rows, cols);
}
void rmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept
{
    Generic::rmsNorm(dst, x, weight, count, eps);
}
void rmsNormBatch(ThreadPool&, std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept
{
    Generic::rmsNormBatch(dst, x, weight, count, eps, batch);
}
void gqaAttention(ThreadPool&, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale) noexcept
{
    Generic::gqaAttention(out, q, kCache, vCache, numQHeads, numKVHeads, headDim, seqLen, scale);
}
void gqaAttentionBatch(ThreadPool&, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale) noexcept
{
    Generic::gqaAttentionBatch(out, q, kCache, vCache, numQHeads, numKVHeads, headDim, posStart, batch, scale);
}
std::uint32_t argmax(ThreadPool&, const std::vector<std::byte>& logits, std::size_t count) noexcept
{
    return Generic::argmax(logits, count);
}

#endif

} // namespace Compute::Kernels::X8664
