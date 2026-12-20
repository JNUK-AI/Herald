#pragma once

// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-003, COMP-005.
#include "x86_64/generic/ThreadPool.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

/// @brief Baseline x86-64 kernels using mandatory System V AMD64 SSE2 and `std::thread` (`x86_64/generic/`).
namespace Compute::Kernels::X8664 {

/// @brief Returns `true` when compiled for an x86-64 target with mandatory SSE2 support (`COMP-005`).
/// @return `true` on `__x86_64__` / `_M_X64`, `false` otherwise.
/// @throws None (noexcept).
[[nodiscard]] bool isAvailable() noexcept;

/// @brief SSE2 + multi-threaded F32 matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major F32 matrix bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count.
/// @throws None (noexcept).
void matVecF32(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief SSE2 + multi-threaded Q4_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q4_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ4K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief SSE2 + multi-threaded Q5_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q5_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ5K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief SSE2 + multi-threaded Q6_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q6_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ6K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief SSE2 + multi-threaded Q8_0 matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q8_0 weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 32).
/// @throws None (noexcept).
void matVecQ80(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief SSE2 + multi-threaded F32 batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major F32 matrix bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatF32(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief SSE2 + multi-threaded Q4_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q4_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ4K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief SSE2 + multi-threaded Q5_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q5_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ5K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief SSE2 + multi-threaded Q6_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q6_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ6K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief SSE2 + multi-threaded Q8_0 batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q8_0 weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 32).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ80(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief SSE2 + multi-threaded fused Q4_K SwiGLU projection (`COMP-002`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] gateWeights Row-major Q4_K gate weights.
/// @param[in] upWeights Row-major Q4_K up weights.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Intermediate row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void fusedSwiGluQ4K(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief SSE2 weighted RMS normalization over a single vector (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] x Input vector bytes.
/// @param[in] weight Scale vector bytes.
/// @param[in] count Vector width.
/// @param[in] eps Positive stability epsilon.
/// @throws None (noexcept).
void rmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept;

/// @brief SSE2 + multi-threaded batched weighted RMS normalization (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] dst Output buffer bytes.
/// @param[in] x Input batch bytes.
/// @param[in] weight Scale vector bytes.
/// @param[in] count Vector width.
/// @param[in] eps Positive stability epsilon.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void rmsNormBatch(ThreadPool& pool, std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept;

/// @brief SSE2 + multi-threaded single-token causal GQA attention (`COMP-003`, `COMP-005`).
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
void gqaAttention(ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale) noexcept;

/// @brief SSE2 + multi-threaded batched causal GQA attention (`COMP-003`, `COMP-005`).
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
void gqaAttentionBatch(ThreadPool& pool, std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale) noexcept;

/// @brief SSE2/multi-threaded argmax over logits (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[in] logits Input logits bytes.
/// @param[in] count Element count (`>= 1`).
/// @return Index of maximum value (first index wins ties).
/// @throws None (noexcept).
[[nodiscard]] std::uint32_t argmax(ThreadPool& pool, const std::vector<std::byte>& logits, std::size_t count) noexcept;

} // namespace Compute::Kernels::X8664
