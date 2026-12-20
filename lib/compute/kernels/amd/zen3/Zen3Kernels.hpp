#pragma once

// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-003, COMP-005.
#include "x86_64/generic/ThreadPool.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

/// @brief AMD Zen 3 (Family 19h) optimized kernels using AVX2, FMA3, and F16C (`amd/zen3/`).
namespace Compute::Kernels::Amd::Zen3 {

/// @brief Runtime-probed CPU vendor, family, and SIMD feature flags (`COMP-005`).
struct CpuFeatures {
    std::string vendor; ///< CPUID vendor string (e.g., `"AuthenticAMD"`, `"GenuineIntel"`).
    std::uint32_t family { 0 }; ///< Effective CPUID family (base + extended).
    bool hasSse2 { false }; ///< `true` when SSE2 is supported.
    bool hasAvx2 { false }; ///< `true` when AVX2 is supported.
    bool hasFma { false }; ///< `true` when FMA3 is supported.
    bool hasF16c { false }; ///< `true` when F16C is supported.
    bool osSupportsAvx { false }; ///< `true` when OSXSAVE and `XCR0[2:1] == 0b11` are enabled.
};

/// @brief Queries host CPU vendor, family, and SIMD features via CPUID and XGETBV (`COMP-005`).
/// @return Populated `CpuFeatures` on x86-64 hosts, or empty defaults elsewhere.
/// @throws std::bad_alloc if assigning the vendor string fails.
[[nodiscard]] CpuFeatures queryHostCpuFeatures();

/// @brief Selects the best CPU kernel profile matching `features` (`COMP-005`).
/// @details Returns `"amd/zen3"` for `AuthenticAMD` Family `>= 0x19` with AVX2 + FMA3 + F16C + OS AVX
///          support, `"x86_64/generic"` when SSE2 is present, or `"generic"` otherwise.
/// @param[in] features Probed CPU capability descriptor.
/// @return Profile identifier (`"amd/zen3"`, `"x86_64/generic"`, or `"generic"`).
/// @throws None (noexcept).
[[nodiscard]] std::string_view detectCpuProfile(const CpuFeatures& features) noexcept;

/// @brief Returns `true` when the host supports the `amd/zen3` AVX2+FMA3+F16C kernel tier (`COMP-005`).
/// @return `true` when compiled for x86-64 and runtime CPUID/XGETBV detects Zen 3+.
/// @throws None (noexcept).
[[nodiscard]] bool isAvailable() noexcept;

/// @brief AVX2+FMA3 F32 matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major F32 matrix bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count.
/// @throws None (noexcept).
void matVecF32(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C Q4_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q4_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C Q5_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q5_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ5K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C Q6_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q6_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ6K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C Q8_0 matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q8_0 weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 32).
/// @throws None (noexcept).
void matVecQ80(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief AVX2+FMA3 4-token-tiled F32 batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major F32 matrix bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatF32(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Fused AVX2+FMA3+F16C 4-token-tiled Q4_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q4_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Fused AVX2+FMA3+F16C 4-token-tiled Q5_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q5_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ5K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Fused AVX2+FMA3+F16C 4-token-tiled Q6_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q6_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ6K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Fused AVX2+FMA3+F16C 4-token-tiled Q8_0 batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q8_0 weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 32).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ80(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Fused single-pass AVX2+FMA3+F16C Q4_K SwiGLU projection (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] gateWeights Row-major Q4_K gate weights.
/// @param[in] upWeights Row-major Q4_K up weights.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Intermediate row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void fusedSwiGluQ4K(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief AVX2+FMA3 weighted RMS normalization over a single vector (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] x Input vector bytes.
/// @param[in] weight Scale vector bytes.
/// @param[in] count Vector width.
/// @param[in] eps Positive stability epsilon.
/// @throws None (noexcept).
void rmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept;

/// @brief AVX2+FMA3 multi-threaded batched weighted RMS normalization (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] x Input batch bytes.
/// @param[in] weight Scale vector bytes.
/// @param[in] count Vector width.
/// @param[in] eps Positive stability epsilon.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void rmsNormBatch(X8664::ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept;

/// @brief AVX2+FMA3 multi-threaded single-token causal GQA attention (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] out Output buffer bytes.
/// @param[in] q Query buffer bytes.
/// @param[in] kCache Key cache bytes.
/// @param[in] vCache Value cache bytes.
/// @param[in] numQHeads Query head count.
/// @param[in] numKVHeads KV head count.
/// @param[in] headDim Head width.
/// @param[in] seqLen Active sequence length.
/// @param[in] scale Dot-product scale factor.
/// @throws None (noexcept).
void gqaAttention(X8664::ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale) noexcept;

/// @brief AVX2+FMA3 multi-threaded batched causal GQA attention (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] out Output buffer bytes.
/// @param[in] q Query batch bytes.
/// @param[in] kCache Key cache bytes.
/// @param[in] vCache Value cache bytes.
/// @param[in] numQHeads Query head count.
/// @param[in] numKVHeads KV head count.
/// @param[in] headDim Head width.
/// @param[in] posStart Starting sequence position.
/// @param[in] batch Token batch size.
/// @param[in] scale Dot-product scale factor.
/// @throws None (noexcept).
void gqaAttentionBatch(X8664::ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale) noexcept;

/// @brief Parallel argmax over logits (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[in] logits Input logits bytes.
/// @param[in] count Element count (`>= 1`).
/// @return Index of maximum value (first index wins ties).
/// @throws None (noexcept).
[[nodiscard]] std::uint32_t argmax(X8664::ThreadPool& pool, const std::vector<std::byte>& logits, std::size_t count) noexcept;

/// @brief Fused AVX2+FMA3 F32 single-row dot product (`COMP-002`, `COMP-005`).
/// @param[in] src Encoded F32 row bytes.
/// @param[in] vec Input FP32 activation vector.
/// @param[in] cols Inner dimension length.
/// @return Dot product scalar.
/// @throws None (noexcept).
[[nodiscard]] float dotRowF32(const std::byte* src, const float* vec, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C `Q4_K` single-row dot product (`COMP-002`, `COMP-005`).
/// @param[in] src Encoded `Q4_K` row bytes.
/// @param[in] vec Input FP32 activation vector.
/// @param[in] cols Inner dimension length (multiple of 256).
/// @return Dot product scalar.
/// @throws None (noexcept).
[[nodiscard]] float dotRowQ4K(const std::byte* src, const float* vec, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C `Q5_K` single-row dot product (`COMP-002`, `COMP-005`).
/// @param[in] src Encoded `Q5_K` row bytes.
/// @param[in] vec Input FP32 activation vector.
/// @param[in] cols Inner dimension length (multiple of 256).
/// @return Dot product scalar.
/// @throws None (noexcept).
[[nodiscard]] float dotRowQ5K(const std::byte* src, const float* vec, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C `Q6_K` single-row dot product (`COMP-002`, `COMP-005`).
/// @param[in] src Encoded `Q6_K` row bytes.
/// @param[in] vec Input FP32 activation vector.
/// @param[in] cols Inner dimension length (multiple of 256).
/// @return Dot product scalar.
/// @throws None (noexcept).
[[nodiscard]] float dotRowQ6K(const std::byte* src, const float* vec, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C `Q8_0` single-row dot product (`COMP-002`, `COMP-005`).
/// @param[in] src Encoded `Q8_0` row bytes.
/// @param[in] vec Input FP32 activation vector.
/// @param[in] cols Inner dimension length (multiple of 32).
/// @return Dot product scalar.
/// @throws None (noexcept).
[[nodiscard]] float dotRowQ80(const std::byte* src, const float* vec, std::size_t cols) noexcept;

/// @brief Fused AVX2+FMA3+F16C `IQ4_XS` single-row dot product (`COMP-002`, `COMP-005`).
/// @param[in] src Encoded `IQ4_XS` row bytes.
/// @param[in] vec Input FP32 activation vector.
/// @param[in] cols Inner dimension length (multiple of 256).
/// @return Dot product scalar.
/// @throws None (noexcept).
[[nodiscard]] float dotRowIQ4XS(const std::byte* src, const float* vec, std::size_t cols) noexcept;

} // namespace Compute::Kernels::Amd::Zen3
