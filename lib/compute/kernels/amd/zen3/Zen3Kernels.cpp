// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-003, COMP-005.
#include "amd/zen3/Zen3Kernels.hpp"

#include "generic/CoreKernels.hpp"
#include "gguf/Quant.hpp"
#include "gguf/Types.hpp"
#include "x86_64/generic/X8664Kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define HERALD_HAVE_AMD_ZEN3_AVX2 1
#else
#define HERALD_HAVE_AMD_ZEN3_AVX2 0
#endif

namespace Compute::Kernels::Amd::Zen3 {

CpuFeatures queryHostCpuFeatures()
{
    CpuFeatures f;
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        const unsigned int maxLeaf = eax;
        char vendor[13] { };
        std::memcpy(vendor + 0, &ebx, 4);
        std::memcpy(vendor + 4, &edx, 4);
        std::memcpy(vendor + 8, &ecx, 4);
        vendor[12] = '\0';
        f.vendor = vendor;

        if (maxLeaf >= 1 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
            const std::uint32_t baseFamily = (eax >> 8) & 0xFU;
            const std::uint32_t extFamily = (eax >> 20) & 0xFFU;
            f.family = (baseFamily == 0xFU) ? (baseFamily + extFamily) : baseFamily;
            f.hasSse2 = (edx & (1U << 26)) != 0;
            f.hasFma = (ecx & (1U << 12)) != 0;
            f.hasF16c = (ecx & (1U << 29)) != 0;
            const bool hasOsxsave = (ecx & (1U << 27)) != 0;
            if (hasOsxsave) {
                std::uint32_t xcrLo = 0;
                std::uint32_t xcrHi = 0;
                __asm__ volatile("xgetbv" : "=a"(xcrLo), "=d"(xcrHi) : "c"(0));
                f.osSupportsAvx = (xcrLo & 0x6U) == 0x6U;
            }
        }
        if (maxLeaf >= 7 && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
            f.hasAvx2 = (ebx & (1U << 5)) != 0;
    }
#endif
    return f;
}

std::string_view detectCpuProfile(const CpuFeatures& features) noexcept
{
    if (features.vendor == "AuthenticAMD"
        && features.family >= 0x19U
        && features.hasAvx2
        && features.hasFma
        && features.hasF16c
        && features.osSupportsAvx) {
        return "amd/zen3";
    }
    if (features.hasSse2)
        return "x86_64/generic";
    return "generic";
}

bool isAvailable() noexcept
{
#if HERALD_HAVE_AMD_ZEN3_AVX2
    static const bool supported = (detectCpuProfile(queryHostCpuFeatures()) == "amd/zen3");
    return supported;
#else
    return false;
#endif
}

#if HERALD_HAVE_AMD_ZEN3_AVX2

namespace {

    /// @brief Horizontal sum of 8 packed floats in an AVX2 register.
    /// @param[in] v 256-bit float vector.
    /// @return Sum of all 8 lanes.
    /// @throws None (noexcept).
    [[nodiscard]] inline float hsum256Ps(__m256 v) noexcept
    {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 sum = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(2, 3, 0, 1));
        sum = _mm_add_ps(sum, shuf);
        shuf = _mm_movehl_ps(shuf, sum);
        sum = _mm_add_ss(sum, shuf);
        return _mm_cvtss_f32(sum);
    }

    /// @brief Hardware F16C conversion of IEEE binary16 bits to binary32 float.
    /// @param[in] bits Raw 16-bit IEEE binary16 value.
    /// @return Converted `float`.
    /// @throws None (noexcept).
    [[nodiscard]] inline float f16ToF32(std::uint16_t bits) noexcept
    {
        return _cvtsh_ss(bits);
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

    /// @brief Converts 8 unsigned bytes from the low 64 bits of `x` to 8 AVX2 `float` lanes.
    /// @param[in] x 128-bit register holding unsigned bytes in its low 64 bits.
    /// @return 256-bit vector of 8 floats.
    /// @throws None (noexcept).
    [[nodiscard]] inline __m256 u8Low8ToF32(__m128i x) noexcept
    {
        return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(x));
    }

    /// @brief Converts 8 signed bytes from the low 64 bits of `x` to 8 AVX2 `float` lanes.
    /// @param[in] x 128-bit register holding signed bytes in its low 64 bits.
    /// @return 256-bit vector of 8 floats.
    /// @throws None (noexcept).
    [[nodiscard]] inline __m256 i8Low8ToF32(__m128i x) noexcept
    {
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x));
    }

    /// @brief AVX2+FMA3 dot product of two contiguous float arrays.
    /// @param[in] a First float pointer.
    /// @param[in] b Second float pointer.
    /// @param[in] count Element count.
    /// @return Inner product.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotF32Avx2(const float* a, const float* b, std::size_t count) noexcept
    {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        }
        for (; i + 8 <= count; i += 8)
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        float sum = hsum256Ps(_mm256_add_ps(acc0, acc1));
        for (; i < count; ++i)
            sum += a[i] * b[i];
        return sum;
    }

    /// @brief Fused AVX2+FMA3+F16C `Q4_K` super-block dot product.
    /// @param[in] blk `Q4_K` super-block (144 bytes).
    /// @param[in] v Activation slice of 256 floats.
    /// @return Block dot product.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ4KAvx2(const Gguf::BlockQ4K& blk, const float* v) noexcept
    {
        const float d = f16ToF32(blk.d);
        const float dmin = f16ToF32(blk.dmin);
        const __m256i mask0F = _mm256_set1_epi8(0x0F);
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

            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
            const __m256i loAll = _mm256_and_si256(raw, mask0F);
            const __m256i hiAll = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0F);
            const __m128i lo0 = _mm256_castsi256_si128(loAll);
            const __m128i lo1 = _mm256_extracti128_si256(loAll, 1);
            const __m128i hi0 = _mm256_castsi256_si128(hiAll);
            const __m128i hi1 = _mm256_extracti128_si256(hiAll, 1);

            const float* vlo = v + j;
            const float* vhi = v + j + 32;
            const __m256 xl0 = _mm256_loadu_ps(vlo + 0);
            const __m256 xl1 = _mm256_loadu_ps(vlo + 8);
            const __m256 xl2 = _mm256_loadu_ps(vlo + 16);
            const __m256 xl3 = _mm256_loadu_ps(vlo + 24);
            const __m256 xh0 = _mm256_loadu_ps(vhi + 0);
            const __m256 xh1 = _mm256_loadu_ps(vhi + 8);
            const __m256 xh2 = _mm256_loadu_ps(vhi + 16);
            const __m256 xh3 = _mm256_loadu_ps(vhi + 24);

            __m256 qvLo = _mm256_mul_ps(u8Low8ToF32(lo0), xl0);
            qvLo = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(lo0, 8)), xl1, qvLo);
            qvLo = _mm256_fmadd_ps(u8Low8ToF32(lo1), xl2, qvLo);
            qvLo = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(lo1, 8)), xl3, qvLo);
            __m256 svLo = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));

            __m256 qvHi = _mm256_mul_ps(u8Low8ToF32(hi0), xh0);
            qvHi = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(hi0, 8)), xh1, qvHi);
            qvHi = _mm256_fmadd_ps(u8Low8ToF32(hi1), xh2, qvHi);
            qvHi = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(hi1, 8)), xh3, qvHi);
            __m256 svHi = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));

            acc += (d * static_cast<float>(sc0)) * hsum256Ps(qvLo) - (dmin * static_cast<float>(m0)) * hsum256Ps(svLo);
            acc += (d * static_cast<float>(sc1)) * hsum256Ps(qvHi) - (dmin * static_cast<float>(m1)) * hsum256Ps(svHi);
            qs += 32;
            subBlock += 2;
        }
        return acc;
    }

    /// @brief Fused AVX2+FMA3+F16C `Q5_K` super-block dot product.
    /// @param[in] blk `Q5_K` super-block (176 bytes).
    /// @param[in] v Activation slice of 256 floats.
    /// @return Block dot product.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ5KAvx2(const Gguf::BlockQ5K& blk, const float* v) noexcept
    {
        const float d = f16ToF32(blk.d);
        const float dmin = f16ToF32(blk.dmin);
        const __m256i mask0F = _mm256_set1_epi8(0x0F);
        const __m256i mask1 = _mm256_set1_epi8(1);
        const __m256i rawH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
        float acc = 0.0F;
        int subBlock = 0;
        const std::uint8_t* ql = blk.qs;

        for (int j = 0; j < 256; j += 64) {
            std::uint8_t sc0 = 0;
            std::uint8_t m0 = 0;
            std::uint8_t sc1 = 0;
            std::uint8_t m1 = 0;
            unpackScaleMinK4(subBlock + 0, blk.scales, sc0, m0);
            unpackScaleMinK4(subBlock + 1, blk.scales, sc1, m1);

            const __m256i rawL = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i hbLo = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, subBlock), mask1), 4);
            const __m256i hbHi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, subBlock + 1), mask1), 4);
            const __m256i loAll = _mm256_or_si256(_mm256_and_si256(rawL, mask0F), hbLo);
            const __m256i hiAll = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rawL, 4), mask0F), hbHi);
            const __m128i lo0 = _mm256_castsi256_si128(loAll);
            const __m128i lo1 = _mm256_extracti128_si256(loAll, 1);
            const __m128i hi0 = _mm256_castsi256_si128(hiAll);
            const __m128i hi1 = _mm256_extracti128_si256(hiAll, 1);

            const float* vlo = v + j;
            const float* vhi = v + j + 32;
            const __m256 xl0 = _mm256_loadu_ps(vlo + 0);
            const __m256 xl1 = _mm256_loadu_ps(vlo + 8);
            const __m256 xl2 = _mm256_loadu_ps(vlo + 16);
            const __m256 xl3 = _mm256_loadu_ps(vlo + 24);
            const __m256 xh0 = _mm256_loadu_ps(vhi + 0);
            const __m256 xh1 = _mm256_loadu_ps(vhi + 8);
            const __m256 xh2 = _mm256_loadu_ps(vhi + 16);
            const __m256 xh3 = _mm256_loadu_ps(vhi + 24);

            __m256 qvLo = _mm256_mul_ps(u8Low8ToF32(lo0), xl0);
            qvLo = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(lo0, 8)), xl1, qvLo);
            qvLo = _mm256_fmadd_ps(u8Low8ToF32(lo1), xl2, qvLo);
            qvLo = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(lo1, 8)), xl3, qvLo);
            __m256 svLo = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));

            __m256 qvHi = _mm256_mul_ps(u8Low8ToF32(hi0), xh0);
            qvHi = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(hi0, 8)), xh1, qvHi);
            qvHi = _mm256_fmadd_ps(u8Low8ToF32(hi1), xh2, qvHi);
            qvHi = _mm256_fmadd_ps(u8Low8ToF32(_mm_srli_si128(hi1, 8)), xh3, qvHi);
            __m256 svHi = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));

            acc += (d * static_cast<float>(sc0)) * hsum256Ps(qvLo) - (dmin * static_cast<float>(m0)) * hsum256Ps(svLo);
            acc += (d * static_cast<float>(sc1)) * hsum256Ps(qvHi) - (dmin * static_cast<float>(m1)) * hsum256Ps(svHi);
            ql += 32;
            subBlock += 2;
        }
        return acc;
    }

    /// @brief Fused AVX2+FMA3+F16C `Q6_K` super-block dot product.
    /// @param[in] blk `Q6_K` super-block (210 bytes).
    /// @param[in] v Activation slice of 256 floats.
    /// @return Block dot product.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ6KAvx2(const Gguf::BlockQ6K& blk, const float* v) noexcept
    {
        const float d = f16ToF32(blk.d);
        const __m256i mask0F = _mm256_set1_epi8(0x0F);
        const __m256i mask03 = _mm256_set1_epi8(0x03);
        const __m256 thirtyTwo = _mm256_set1_ps(32.0F);
        const std::uint8_t* ql = blk.ql;
        const std::uint8_t* qh = blk.qh;
        const std::int8_t* sc = blk.scales;
        float acc = 0.0F;

        for (std::size_t n = 0; n < 256; n += 128) {
            const __m256i rawL0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i rawL1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i rawH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

            const __m256i q1All = _mm256_or_si256(_mm256_and_si256(rawL0, mask0F), _mm256_slli_epi16(_mm256_and_si256(rawH, mask03), 4));
            const __m256i q2All = _mm256_or_si256(_mm256_and_si256(rawL1, mask0F), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, 2), mask03), 4));
            const __m256i q3All = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rawL0, 4), mask0F), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, 4), mask03), 4));
            const __m256i q4All = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rawL1, 4), mask0F), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, 6), mask03), 4));

            for (std::size_t half = 0; half < 2; ++half) {
                const __m128i q1h = (half == 0) ? _mm256_castsi256_si128(q1All) : _mm256_extracti128_si256(q1All, 1);
                const __m128i q2h = (half == 0) ? _mm256_castsi256_si128(q2All) : _mm256_extracti128_si256(q2All, 1);
                const __m128i q3h = (half == 0) ? _mm256_castsi256_si128(q3All) : _mm256_extracti128_si256(q3All, 1);
                const __m128i q4h = (half == 0) ? _mm256_castsi256_si128(q4All) : _mm256_extracti128_si256(q4All, 1);
                const std::size_t off = n + half * 16;

                __m256 a1 = _mm256_mul_ps(_mm256_sub_ps(u8Low8ToF32(q1h), thirtyTwo), _mm256_loadu_ps(v + off + 0));
                a1 = _mm256_fmadd_ps(_mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q1h, 8)), thirtyTwo), _mm256_loadu_ps(v + off + 8), a1);

                __m256 a2 = _mm256_mul_ps(_mm256_sub_ps(u8Low8ToF32(q2h), thirtyTwo), _mm256_loadu_ps(v + off + 32));
                a2 = _mm256_fmadd_ps(_mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q2h, 8)), thirtyTwo), _mm256_loadu_ps(v + off + 40), a2);

                __m256 a3 = _mm256_mul_ps(_mm256_sub_ps(u8Low8ToF32(q3h), thirtyTwo), _mm256_loadu_ps(v + off + 64));
                a3 = _mm256_fmadd_ps(_mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q3h, 8)), thirtyTwo), _mm256_loadu_ps(v + off + 72), a3);

                __m256 a4 = _mm256_mul_ps(_mm256_sub_ps(u8Low8ToF32(q4h), thirtyTwo), _mm256_loadu_ps(v + off + 96));
                a4 = _mm256_fmadd_ps(_mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q4h, 8)), thirtyTwo), _mm256_loadu_ps(v + off + 104), a4);

                acc += (d * static_cast<float>(sc[half + 0])) * hsum256Ps(a1);
                acc += (d * static_cast<float>(sc[half + 2])) * hsum256Ps(a2);
                acc += (d * static_cast<float>(sc[half + 4])) * hsum256Ps(a3);
                acc += (d * static_cast<float>(sc[half + 6])) * hsum256Ps(a4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        return acc;
    }

    /// @brief Fused AVX2+FMA3+F16C `Q8_0` 32-element block dot product.
    /// @param[in] blk `Q8_0` block (34 bytes).
    /// @param[in] v Activation slice of 32 floats.
    /// @return Block dot product.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockQ80Avx2(const Gguf::BlockQ80& blk, const float* v) noexcept
    {
        const float d = f16ToF32(blk.d);
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16));
        __m256 acc0 = _mm256_mul_ps(i8Low8ToF32(lo), _mm256_loadu_ps(v + 0));
        __m256 acc1 = _mm256_mul_ps(i8Low8ToF32(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(v + 8));
        acc0 = _mm256_fmadd_ps(i8Low8ToF32(hi), _mm256_loadu_ps(v + 16), acc0);
        acc1 = _mm256_fmadd_ps(i8Low8ToF32(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(v + 24), acc1);
        return d * hsum256Ps(_mm256_add_ps(acc0, acc1));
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

    /// @brief Context passed to row-parallel batched matrix multiplication.
    struct MatMatCtx {
        float* dst; ///< Output buffer (`batch * rows`).
        const std::byte* weights; ///< Weight pointer.
        const float* x; ///< Input batch pointer (`batch * cols`).
        std::size_t rows; ///< Output row count.
        std::size_t cols; ///< Inner dimension.
        std::size_t batch; ///< Batch size.
        std::size_t blocksPerRow; ///< Blocks per row (unused for F32).
    };

    /// @brief Fused AVX2+FMA3+F16C `IQ4_XS` super-block dot product via `PSHUFB` LUT lookup.
    /// @param[in] blk `IQ4_XS` super-block (136 bytes).
    /// @param[in] v Activation slice of 256 floats.
    /// @return Block dot product.
    /// @throws None (noexcept).
    [[nodiscard]] inline float dotBlockIQ4XSAvx2(const Gguf::BlockIQ4XS& blk, const float* v) noexcept
    {
        const float d = f16ToF32(blk.d);
        const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(Gguf::iq4NlValues.data()));
        const __m128i mask0F = _mm_set1_epi8(0x0F);
        float acc = 0.0F;

        for (std::size_t ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((blk.scalesL[ib / 2] >> (4 * (ib % 2))) & 0x0FU) | (((blk.scalesH >> (2 * ib)) & 3U) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const __m128i qBytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + ib * 16));
            const __m128i loIdx = _mm_and_si128(qBytes, mask0F);
            const __m128i hiIdx = _mm_and_si128(_mm_srli_epi16(qBytes, 4), mask0F);
            const __m128i loVals = _mm_shuffle_epi8(lut, loIdx);
            const __m128i hiVals = _mm_shuffle_epi8(lut, hiIdx);

            const float* vb = v + ib * 32;
            __m256 bsum = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(loVals)), _mm256_loadu_ps(vb + 0));
            bsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(loVals, 8))), _mm256_loadu_ps(vb + 8), bsum);
            bsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hiVals)), _mm256_loadu_ps(vb + 16), bsum);
            bsum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hiVals, 8))), _mm256_loadu_ps(vb + 24), bsum);
            acc += dl * hsum256Ps(bsum);
        }
        return acc;
    }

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

} // namespace

void matVecF32(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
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
                c->dst[r] = dotF32Avx2(c->weights + r * c->cols, c->vec, c->cols);
        },
        &ctx);
}

void matVecQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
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
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                float acc = 0.0F;
                for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                    Gguf::BlockQ4K blk { };
                    std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
                    acc += dotBlockQ4KAvx2(blk, c->vec + b * Gguf::superBlockElements);
                }
                c->dst[r] = acc;
            }
        },
        &ctx);
}

void matVecQ5K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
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
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                float acc = 0.0F;
                for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                    Gguf::BlockQ5K blk { };
                    std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
                    acc += dotBlockQ5KAvx2(blk, c->vec + b * Gguf::superBlockElements);
                }
                c->dst[r] = acc;
            }
        },
        &ctx);
}

void matVecQ6K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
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
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                float acc = 0.0F;
                for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                    Gguf::BlockQ6K blk { };
                    std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
                    acc += dotBlockQ6KAvx2(blk, c->vec + b * Gguf::superBlockElements);
                }
                c->dst[r] = acc;
            }
        },
        &ctx);
}

void matVecQ80(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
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
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                float acc = 0.0F;
                for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                    Gguf::BlockQ80 blk { };
                    std::memcpy(&blk, rowPtr + b * Gguf::q80BlockBytes, sizeof(blk));
                    acc += dotBlockQ80Avx2(blk, c->vec + b * Gguf::q80BlockElements);
                }
                c->dst[r] = acc;
            }
        },
        &ctx);
}

void matMatF32(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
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
                    c->dst[t * c->rows + r] = dotF32Avx2(row, c->x + t * c->cols, c->cols);
            }
        },
        &ctx);
}

void matMatQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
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
            const __m256i mask0F = _mm256_set1_epi8(0x0F);
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                for (std::size_t t0 = 0; t0 < c->batch; t0 += 4) {
                    const std::size_t tn = std::min<std::size_t>(4, c->batch - t0);
                    std::array<float, 4> acc { 0.0F, 0.0F, 0.0F, 0.0F };
                    for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                        Gguf::BlockQ4K blk { };
                        std::memcpy(&blk, rowPtr + b * Gguf::q4KBlockBytes, sizeof(blk));
                        const float d = f16ToF32(blk.d);
                        const float dmin = f16ToF32(blk.dmin);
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
                            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs));
                            const __m256i loAll = _mm256_and_si256(raw, mask0F);
                            const __m256i hiAll = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0F);
                            const __m128i lo0 = _mm256_castsi256_si128(loAll);
                            const __m128i lo1 = _mm256_extracti128_si256(loAll, 1);
                            const __m128i hi0 = _mm256_castsi256_si128(hiAll);
                            const __m128i hi1 = _mm256_extracti128_si256(hiAll, 1);
                            const __m256 wl0 = u8Low8ToF32(lo0);
                            const __m256 wl1 = u8Low8ToF32(_mm_srli_si128(lo0, 8));
                            const __m256 wl2 = u8Low8ToF32(lo1);
                            const __m256 wl3 = u8Low8ToF32(_mm_srli_si128(lo1, 8));
                            const __m256 wh0 = u8Low8ToF32(hi0);
                            const __m256 wh1 = u8Low8ToF32(_mm_srli_si128(hi0, 8));
                            const __m256 wh2 = u8Low8ToF32(hi1);
                            const __m256 wh3 = u8Low8ToF32(_mm_srli_si128(hi1, 8));
                            const float d0f = d * static_cast<float>(sc0);
                            const float m0f = dmin * static_cast<float>(m0);
                            const float d1f = d * static_cast<float>(sc1);
                            const float m1f = dmin * static_cast<float>(m1);
                            for (std::size_t k = 0; k < tn; ++k) {
                                const float* vlo = c->x + (t0 + k) * c->cols + colOff + j;
                                const float* vhi = vlo + 32;
                                const __m256 xl0 = _mm256_loadu_ps(vlo + 0);
                                const __m256 xl1 = _mm256_loadu_ps(vlo + 8);
                                const __m256 xl2 = _mm256_loadu_ps(vlo + 16);
                                const __m256 xl3 = _mm256_loadu_ps(vlo + 24);
                                const __m256 xh0 = _mm256_loadu_ps(vhi + 0);
                                const __m256 xh1 = _mm256_loadu_ps(vhi + 8);
                                const __m256 xh2 = _mm256_loadu_ps(vhi + 16);
                                const __m256 xh3 = _mm256_loadu_ps(vhi + 24);
                                __m256 qvLo = _mm256_fmadd_ps(wl3, xl3, _mm256_fmadd_ps(wl2, xl2, _mm256_fmadd_ps(wl1, xl1, _mm256_mul_ps(wl0, xl0))));
                                __m256 svLo = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));
                                __m256 qvHi = _mm256_fmadd_ps(wh3, xh3, _mm256_fmadd_ps(wh2, xh2, _mm256_fmadd_ps(wh1, xh1, _mm256_mul_ps(wh0, xh0))));
                                __m256 svHi = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));
                                acc[k] += d0f * hsum256Ps(qvLo) - m0f * hsum256Ps(svLo);
                                acc[k] += d1f * hsum256Ps(qvHi) - m1f * hsum256Ps(svHi);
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

void matMatQ5K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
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
            const __m256i mask0F = _mm256_set1_epi8(0x0F);
            const __m256i mask1 = _mm256_set1_epi8(1);
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                for (std::size_t t0 = 0; t0 < c->batch; t0 += 4) {
                    const std::size_t tn = std::min<std::size_t>(4, c->batch - t0);
                    std::array<float, 4> acc { 0.0F, 0.0F, 0.0F, 0.0F };
                    for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                        Gguf::BlockQ5K blk { };
                        std::memcpy(&blk, rowPtr + b * Gguf::q5KBlockBytes, sizeof(blk));
                        const float d = f16ToF32(blk.d);
                        const float dmin = f16ToF32(blk.dmin);
                        const std::size_t colOff = b * Gguf::superBlockElements;
                        const __m256i rawH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                        const std::uint8_t* ql = blk.qs;
                        int subBlock = 0;
                        for (int j = 0; j < 256; j += 64) {
                            std::uint8_t sc0 = 0;
                            std::uint8_t m0 = 0;
                            std::uint8_t sc1 = 0;
                            std::uint8_t m1 = 0;
                            unpackScaleMinK4(subBlock + 0, blk.scales, sc0, m0);
                            unpackScaleMinK4(subBlock + 1, blk.scales, sc1, m1);
                            const __m256i rawL = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
                            const __m256i hbLo = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, subBlock), mask1), 4);
                            const __m256i hbHi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, subBlock + 1), mask1), 4);
                            const __m256i loAll = _mm256_or_si256(_mm256_and_si256(rawL, mask0F), hbLo);
                            const __m256i hiAll = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rawL, 4), mask0F), hbHi);
                            const __m128i lo0 = _mm256_castsi256_si128(loAll);
                            const __m128i lo1 = _mm256_extracti128_si256(loAll, 1);
                            const __m128i hi0 = _mm256_castsi256_si128(hiAll);
                            const __m128i hi1 = _mm256_extracti128_si256(hiAll, 1);
                            const __m256 wl0 = u8Low8ToF32(lo0);
                            const __m256 wl1 = u8Low8ToF32(_mm_srli_si128(lo0, 8));
                            const __m256 wl2 = u8Low8ToF32(lo1);
                            const __m256 wl3 = u8Low8ToF32(_mm_srli_si128(lo1, 8));
                            const __m256 wh0 = u8Low8ToF32(hi0);
                            const __m256 wh1 = u8Low8ToF32(_mm_srli_si128(hi0, 8));
                            const __m256 wh2 = u8Low8ToF32(hi1);
                            const __m256 wh3 = u8Low8ToF32(_mm_srli_si128(hi1, 8));
                            const float d0f = d * static_cast<float>(sc0);
                            const float m0f = dmin * static_cast<float>(m0);
                            const float d1f = d * static_cast<float>(sc1);
                            const float m1f = dmin * static_cast<float>(m1);
                            for (std::size_t k = 0; k < tn; ++k) {
                                const float* vlo = c->x + (t0 + k) * c->cols + colOff + j;
                                const float* vhi = vlo + 32;
                                const __m256 xl0 = _mm256_loadu_ps(vlo + 0);
                                const __m256 xl1 = _mm256_loadu_ps(vlo + 8);
                                const __m256 xl2 = _mm256_loadu_ps(vlo + 16);
                                const __m256 xl3 = _mm256_loadu_ps(vlo + 24);
                                const __m256 xh0 = _mm256_loadu_ps(vhi + 0);
                                const __m256 xh1 = _mm256_loadu_ps(vhi + 8);
                                const __m256 xh2 = _mm256_loadu_ps(vhi + 16);
                                const __m256 xh3 = _mm256_loadu_ps(vhi + 24);
                                __m256 qvLo = _mm256_fmadd_ps(wl3, xl3, _mm256_fmadd_ps(wl2, xl2, _mm256_fmadd_ps(wl1, xl1, _mm256_mul_ps(wl0, xl0))));
                                __m256 svLo = _mm256_add_ps(_mm256_add_ps(xl0, xl1), _mm256_add_ps(xl2, xl3));
                                __m256 qvHi = _mm256_fmadd_ps(wh3, xh3, _mm256_fmadd_ps(wh2, xh2, _mm256_fmadd_ps(wh1, xh1, _mm256_mul_ps(wh0, xh0))));
                                __m256 svHi = _mm256_add_ps(_mm256_add_ps(xh0, xh1), _mm256_add_ps(xh2, xh3));
                                acc[k] += d0f * hsum256Ps(qvLo) - m0f * hsum256Ps(svLo);
                                acc[k] += d1f * hsum256Ps(qvHi) - m1f * hsum256Ps(svHi);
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

void matMatQ6K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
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
            const __m256i mask0F = _mm256_set1_epi8(0x0F);
            const __m256i mask03 = _mm256_set1_epi8(0x03);
            const __m256 thirtyTwo = _mm256_set1_ps(32.0F);
            for (std::size_t r = begin; r < end; ++r) {
                const std::byte* rowPtr = c->weights + r * rowBytes;
                for (std::size_t t0 = 0; t0 < c->batch; t0 += 4) {
                    const std::size_t tn = std::min<std::size_t>(4, c->batch - t0);
                    std::array<float, 4> acc { 0.0F, 0.0F, 0.0F, 0.0F };
                    for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                        Gguf::BlockQ6K blk { };
                        std::memcpy(&blk, rowPtr + b * Gguf::q6KBlockBytes, sizeof(blk));
                        const float d = f16ToF32(blk.d);
                        const std::size_t colOff = b * Gguf::superBlockElements;
                        const std::uint8_t* ql = blk.ql;
                        const std::uint8_t* qh = blk.qh;
                        const std::int8_t* sc = blk.scales;
                        for (std::size_t n = 0; n < 256; n += 128) {
                            const __m256i rawL0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
                            const __m256i rawL1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
                            const __m256i rawH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                            const __m256i q1All = _mm256_or_si256(_mm256_and_si256(rawL0, mask0F), _mm256_slli_epi16(_mm256_and_si256(rawH, mask03), 4));
                            const __m256i q2All = _mm256_or_si256(_mm256_and_si256(rawL1, mask0F), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, 2), mask03), 4));
                            const __m256i q3All = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rawL0, 4), mask0F), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, 4), mask03), 4));
                            const __m256i q4All = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rawL1, 4), mask0F), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(rawH, 6), mask03), 4));
                            for (std::size_t half = 0; half < 2; ++half) {
                                const __m128i q1h = (half == 0) ? _mm256_castsi256_si128(q1All) : _mm256_extracti128_si256(q1All, 1);
                                const __m128i q2h = (half == 0) ? _mm256_castsi256_si128(q2All) : _mm256_extracti128_si256(q2All, 1);
                                const __m128i q3h = (half == 0) ? _mm256_castsi256_si128(q3All) : _mm256_extracti128_si256(q3All, 1);
                                const __m128i q4h = (half == 0) ? _mm256_castsi256_si128(q4All) : _mm256_extracti128_si256(q4All, 1);
                                const __m256 w1a = _mm256_sub_ps(u8Low8ToF32(q1h), thirtyTwo);
                                const __m256 w1b = _mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q1h, 8)), thirtyTwo);
                                const __m256 w2a = _mm256_sub_ps(u8Low8ToF32(q2h), thirtyTwo);
                                const __m256 w2b = _mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q2h, 8)), thirtyTwo);
                                const __m256 w3a = _mm256_sub_ps(u8Low8ToF32(q3h), thirtyTwo);
                                const __m256 w3b = _mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q3h, 8)), thirtyTwo);
                                const __m256 w4a = _mm256_sub_ps(u8Low8ToF32(q4h), thirtyTwo);
                                const __m256 w4b = _mm256_sub_ps(u8Low8ToF32(_mm_srli_si128(q4h, 8)), thirtyTwo);
                                const float s0 = d * static_cast<float>(sc[half + 0]);
                                const float s2 = d * static_cast<float>(sc[half + 2]);
                                const float s4 = d * static_cast<float>(sc[half + 4]);
                                const float s6 = d * static_cast<float>(sc[half + 6]);
                                const std::size_t off = colOff + n + half * 16;
                                for (std::size_t k = 0; k < tn; ++k) {
                                    const float* xp = c->x + (t0 + k) * c->cols + off;
                                    const __m256 a1 = _mm256_fmadd_ps(w1b, _mm256_loadu_ps(xp + 8), _mm256_mul_ps(w1a, _mm256_loadu_ps(xp + 0)));
                                    const __m256 a2 = _mm256_fmadd_ps(w2b, _mm256_loadu_ps(xp + 40), _mm256_mul_ps(w2a, _mm256_loadu_ps(xp + 32)));
                                    const __m256 a3 = _mm256_fmadd_ps(w3b, _mm256_loadu_ps(xp + 72), _mm256_mul_ps(w3a, _mm256_loadu_ps(xp + 64)));
                                    const __m256 a4 = _mm256_fmadd_ps(w4b, _mm256_loadu_ps(xp + 104), _mm256_mul_ps(w4a, _mm256_loadu_ps(xp + 96)));
                                    acc[k] += s0 * hsum256Ps(a1) + s2 * hsum256Ps(a2) + s4 * hsum256Ps(a3) + s6 * hsum256Ps(a4);
                                }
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

void matMatQ80(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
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
                        const float d = f16ToF32(blk.d);
                        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
                        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16));
                        const __m256 w0 = i8Low8ToF32(lo);
                        const __m256 w1 = i8Low8ToF32(_mm_srli_si128(lo, 8));
                        const __m256 w2 = i8Low8ToF32(hi);
                        const __m256 w3 = i8Low8ToF32(_mm_srli_si128(hi, 8));
                        const std::size_t colOff = b * Gguf::q80BlockElements;
                        for (std::size_t k = 0; k < tn; ++k) {
                            const float* xp = c->x + (t0 + k) * c->cols + colOff;
                            __m256 bv = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), _mm256_mul_ps(w0, _mm256_loadu_ps(xp + 0)))));
                            acc[k] += d * hsum256Ps(bv);
                        }
                    }
                    for (std::size_t k = 0; k < tn; ++k)
                        c->dst[(t0 + k) * c->rows + r] = acc[k];
                }
            }
        },
        &ctx);
}

void fusedSwiGluQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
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
                const std::byte* gp = c->gateWeights + r * rowBytes;
                const std::byte* up = c->upWeights + r * rowBytes;
                float g = 0.0F;
                float u = 0.0F;
                for (std::size_t b = 0; b < c->blocksPerRow; ++b) {
                    Gguf::BlockQ4K bg { };
                    Gguf::BlockQ4K bu { };
                    std::memcpy(&bg, gp + b * Gguf::q4KBlockBytes, sizeof(bg));
                    std::memcpy(&bu, up + b * Gguf::q4KBlockBytes, sizeof(bu));
                    const float* vp = c->vec + b * Gguf::superBlockElements;
                    g += dotBlockQ4KAvx2(bg, vp);
                    u += dotBlockQ4KAvx2(bu, vp);
                }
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
    const float sumSq = dotF32Avx2(xp, xp, count);
    const float invRms = 1.0F / std::sqrt(sumSq / static_cast<float>(count) + eps);
    const __m256 scaleV = _mm256_set1_ps(invRms);
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8)
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + i), scaleV), _mm256_loadu_ps(wp + i)));
    for (; i < count; ++i)
        dp[i] = xp[i] * invRms * wp[i];
}

void rmsNormBatch(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept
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
                const float sumSq = dotF32Avx2(xp, xp, c->count);
                const float invRms = 1.0F / std::sqrt(sumSq / static_cast<float>(c->count) + c->eps);
                const __m256 scaleV = _mm256_set1_ps(invRms);
                std::size_t i = 0;
                for (; i + 8 <= c->count; i += 8)
                    _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp + i), scaleV), _mm256_loadu_ps(c->weight + i)));
                for (; i < c->count; ++i)
                    dp[i] = xp[i] * invRms * c->weight[i];
            }
        },
        &ctx);
}

void gqaAttention(X8664::ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale) noexcept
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
            alignas(32) std::array<float, 512> outAcc { };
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
                        const float score = dotF32Avx2(qh, ks, c->headDim) * c->scale;
                        const float newMax = score > maxScore ? score : maxScore;
                        const float alpha = std::exp(maxScore - newMax);
                        const float w = std::exp(score - newMax);
                        denom = denom * alpha + w;
                        maxScore = newMax;
                        const __m256 alphaV = _mm256_set1_ps(alpha);
                        const __m256 wV = _mm256_set1_ps(w);
                        std::size_t d = 0;
                        for (; d + 8 <= c->headDim; d += 8)
                            _mm256_store_ps(outAcc.data() + d, _mm256_fmadd_ps(_mm256_loadu_ps(vs + d), wV, _mm256_mul_ps(_mm256_load_ps(outAcc.data() + d), alphaV)));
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

void gqaAttentionBatch(X8664::ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale) noexcept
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
            alignas(32) std::array<float, 512> outAcc { };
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
                        const float score = dotF32Avx2(qh, ks, c->headDim) * c->scale;
                        const float newMax = score > maxScore ? score : maxScore;
                        const float alpha = std::exp(maxScore - newMax);
                        const float w = std::exp(score - newMax);
                        denom = denom * alpha + w;
                        maxScore = newMax;
                        const __m256 alphaV = _mm256_set1_ps(alpha);
                        const __m256 wV = _mm256_set1_ps(w);
                        std::size_t d = 0;
                        for (; d + 8 <= c->headDim; d += 8)
                            _mm256_store_ps(outAcc.data() + d, _mm256_fmadd_ps(_mm256_loadu_ps(vs + d), wV, _mm256_mul_ps(_mm256_load_ps(outAcc.data() + d), alphaV)));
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

std::uint32_t argmax(X8664::ThreadPool& pool, const std::vector<std::byte>& logits, std::size_t count) noexcept
{
    return X8664::argmax(pool, logits, count);
}

float dotRowF32(const std::byte* src, const float* vec, std::size_t cols) noexcept
{
    return dotF32Avx2(reinterpret_cast<const float*>(src), vec, cols);
}

float dotRowQ4K(const std::byte* src, const float* vec, std::size_t cols) noexcept
{
    const std::size_t blocks = cols / Gguf::superBlockElements;
    float acc = 0.0F;
    for (std::size_t b = 0; b < blocks; ++b) {
        Gguf::BlockQ4K blk { };
        std::memcpy(&blk, src + b * Gguf::q4KBlockBytes, sizeof(blk));
        acc += dotBlockQ4KAvx2(blk, vec + b * Gguf::superBlockElements);
    }
    return acc;
}

float dotRowQ5K(const std::byte* src, const float* vec, std::size_t cols) noexcept
{
    const std::size_t blocks = cols / Gguf::superBlockElements;
    float acc = 0.0F;
    for (std::size_t b = 0; b < blocks; ++b) {
        Gguf::BlockQ5K blk { };
        std::memcpy(&blk, src + b * Gguf::q5KBlockBytes, sizeof(blk));
        acc += dotBlockQ5KAvx2(blk, vec + b * Gguf::superBlockElements);
    }
    return acc;
}

float dotRowQ6K(const std::byte* src, const float* vec, std::size_t cols) noexcept
{
    const std::size_t blocks = cols / Gguf::superBlockElements;
    float acc = 0.0F;
    for (std::size_t b = 0; b < blocks; ++b) {
        Gguf::BlockQ6K blk { };
        std::memcpy(&blk, src + b * Gguf::q6KBlockBytes, sizeof(blk));
        acc += dotBlockQ6KAvx2(blk, vec + b * Gguf::superBlockElements);
    }
    return acc;
}

float dotRowQ80(const std::byte* src, const float* vec, std::size_t cols) noexcept
{
    const std::size_t blocks = cols / Gguf::q80BlockElements;
    float acc = 0.0F;
    for (std::size_t b = 0; b < blocks; ++b) {
        Gguf::BlockQ80 blk { };
        std::memcpy(&blk, src + b * Gguf::q80BlockBytes, sizeof(blk));
        acc += dotBlockQ80Avx2(blk, vec + b * Gguf::q80BlockElements);
    }
    return acc;
}

float dotRowIQ4XS(const std::byte* src, const float* vec, std::size_t cols) noexcept
{
    const std::size_t blocks = cols / Gguf::iq4XsBlockElements;
    float acc = 0.0F;
    for (std::size_t b = 0; b < blocks; ++b) {
        Gguf::BlockIQ4XS blk { };
        std::memcpy(&blk, src + b * Gguf::iq4XsBlockBytes, sizeof(blk));
        acc += dotBlockIQ4XSAvx2(blk, vec + b * Gguf::iq4XsBlockElements);
    }
    return acc;
}

#else

void matVecF32(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    X8664::matVecF32(pool, dst, weights, vec, rows, cols);
}
void matVecQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    X8664::matVecQ4K(pool, dst, weights, vec, rows, cols);
}
void matVecQ5K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    X8664::matVecQ5K(pool, dst, weights, vec, rows, cols);
}
void matVecQ6K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    X8664::matVecQ6K(pool, dst, weights, vec, rows, cols);
}
void matVecQ80(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    X8664::matVecQ80(pool, dst, weights, vec, rows, cols);
}
void matMatF32(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    X8664::matMatF32(pool, dst, weights, x, rows, cols, batch);
}
void matMatQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    X8664::matMatQ4K(pool, dst, weights, x, rows, cols, batch);
}
void matMatQ5K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    X8664::matMatQ5K(pool, dst, weights, x, rows, cols, batch);
}
void matMatQ6K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    X8664::matMatQ6K(pool, dst, weights, x, rows, cols, batch);
}
void matMatQ80(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept
{
    X8664::matMatQ80(pool, dst, weights, x, rows, cols, batch);
}
void fusedSwiGluQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept
{
    X8664::fusedSwiGluQ4K(pool, dst, gateWeights, upWeights, vec, rows, cols);
}
void rmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept
{
    X8664::rmsNorm(dst, x, weight, count, eps);
}
void rmsNormBatch(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept
{
    X8664::rmsNormBatch(pool, dst, x, weight, count, eps, batch);
}
void gqaAttention(X8664::ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale) noexcept
{
    X8664::gqaAttention(pool, out, q, kCache, vCache, numQHeads, numKVHeads, headDim, seqLen, scale);
}
void gqaAttentionBatch(X8664::ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale) noexcept
{
    X8664::gqaAttentionBatch(pool, out, q, kCache, vCache, numQHeads, numKVHeads, headDim, posStart, batch, scale);
}
std::uint32_t argmax(X8664::ThreadPool& pool, const std::vector<std::byte>& logits, std::size_t count) noexcept
{
    return X8664::argmax(pool, logits, count);
}
float dotRowF32(const std::byte*, const float*, std::size_t) noexcept { return 0.0F; }
float dotRowQ4K(const std::byte*, const float*, std::size_t) noexcept { return 0.0F; }
float dotRowQ5K(const std::byte*, const float*, std::size_t) noexcept { return 0.0F; }
float dotRowQ6K(const std::byte*, const float*, std::size_t) noexcept { return 0.0F; }
float dotRowQ80(const std::byte*, const float*, std::size_t) noexcept { return 0.0F; }
float dotRowIQ4XS(const std::byte*, const float*, std::size_t) noexcept { return 0.0F; }

#endif

} // namespace Compute::Kernels::Amd::Zen3
