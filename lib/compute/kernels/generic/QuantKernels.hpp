#pragma once

// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-005.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Compute::Kernels::Generic {

/// @brief Scalar F32 matrix-vector product `dst = weights * vec` (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major F32 matrix bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count.
/// @throws None (noexcept).
void matVecF32(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Scalar Q4_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q4_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Scalar Q5_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q5_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Scalar Q6_K matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q6_K weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void matVecQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Scalar Q8_0 matrix-vector product (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] weights Row-major Q8_0 weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 32).
/// @throws None (noexcept).
void matVecQ80(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Scalar F32 batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major F32 matrix bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatF32(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Scalar Q4_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q4_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Scalar Q5_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q5_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Scalar Q6_K batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q6_K weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Scalar Q8_0 batched matrix multiplication (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes (`batch * rows`).
/// @param[in] weights Row-major Q8_0 weight bytes.
/// @param[in] x Input matrix bytes (`batch * cols`).
/// @param[in] rows Output row count.
/// @param[in] cols Inner column count (multiple of 32).
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void matMatQ80(std::vector<std::byte>& dst, const std::vector<std::byte>& weights, const std::vector<std::byte>& x, std::size_t rows, std::size_t cols, std::size_t batch) noexcept;

/// @brief Scalar fused Q4_K SwiGLU projection `silu(gate * vec) * (up * vec)` (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] gateWeights Row-major Q4_K gate weight bytes.
/// @param[in] upWeights Row-major Q4_K up weight bytes.
/// @param[in] vec Input vector bytes.
/// @param[in] rows Intermediate row count.
/// @param[in] cols Inner column count (multiple of 256).
/// @throws None (noexcept).
void fusedSwiGluQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& gateWeights, const std::vector<std::byte>& upWeights, const std::vector<std::byte>& vec, std::size_t rows, std::size_t cols) noexcept;

/// @brief Single-token F32 embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenId Token row index.
/// @param[in] cols Embedding width.
/// @throws None (noexcept).
void embeddingLookupF32(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept;

/// @brief Single-token Q4_K embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenId Token row index.
/// @param[in] cols Embedding width (multiple of 256).
/// @throws None (noexcept).
void embeddingLookupQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept;

/// @brief Single-token Q5_K embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenId Token row index.
/// @param[in] cols Embedding width (multiple of 256).
/// @throws None (noexcept).
void embeddingLookupQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept;

/// @brief Single-token Q6_K embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenId Token row index.
/// @param[in] cols Embedding width (multiple of 256).
/// @throws None (noexcept).
void embeddingLookupQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::size_t tokenId, std::size_t cols) noexcept;

/// @brief Batched F32 embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenIds Span of token row indices.
/// @param[in] cols Embedding width.
/// @throws None (noexcept).
void embeddingLookupBatchF32(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept;

/// @brief Batched Q4_K embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenIds Span of token row indices.
/// @param[in] cols Embedding width (multiple of 256).
/// @throws None (noexcept).
void embeddingLookupBatchQ4K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept;

/// @brief Batched Q5_K embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenIds Span of token row indices.
/// @param[in] cols Embedding width (multiple of 256).
/// @throws None (noexcept).
void embeddingLookupBatchQ5K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept;

/// @brief Batched Q6_K embedding lookup (`COMP-002`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] emb Table bytes.
/// @param[in] tokenIds Span of token row indices.
/// @param[in] cols Embedding width (multiple of 256).
/// @throws None (noexcept).
void embeddingLookupBatchQ6K(std::vector<std::byte>& dst, const std::vector<std::byte>& emb, std::span<const std::uint32_t> tokenIds, std::size_t cols) noexcept;

} // namespace Compute::Kernels::Generic
