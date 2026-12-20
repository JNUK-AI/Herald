#pragma once

// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-002, COMP-003, COMP-005.
#include <cstddef>
#include <cstdint>
#include <vector>

/// @brief Portable ISO C++23 scalar reference kernels (`generic/`).
namespace Compute::Kernels::Generic {

/// @brief Elementwise addition `dst[i] = a[i] + b[i]` (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] a First input buffer bytes.
/// @param[in] b Second input buffer bytes.
/// @param[in] count Element count.
/// @throws None (noexcept).
void add(std::vector<std::byte>& dst, const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t count) noexcept;

/// @brief Weighted RMS normalization over a single vector (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] x Input buffer bytes.
/// @param[in] weight Scale vector buffer bytes.
/// @param[in] count Vector length.
/// @param[in] eps Positive stability epsilon.
/// @throws None (noexcept).
void rmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept;

/// @brief Batched weighted RMS normalization (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] x Input buffer bytes.
/// @param[in] weight Scale vector buffer bytes.
/// @param[in] count Vector width.
/// @param[in] eps Positive stability epsilon.
/// @param[in] batch Batch row count.
/// @throws None (noexcept).
void rmsNormBatch(std::vector<std::byte>& dst, const std::vector<std::byte>& x, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept;

/// @brief Elementwise `dst[i] = silu(gate[i]) * up[i]` (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] gate Gate activation buffer bytes.
/// @param[in] up Up activation buffer bytes.
/// @param[in] count Element count.
/// @throws None (noexcept).
void siluMul(std::vector<std::byte>& dst, const std::vector<std::byte>& gate, const std::vector<std::byte>& up, std::size_t count) noexcept;

/// @brief Numerically stable softmax (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] x Input logits buffer bytes.
/// @param[in] count Element count.
/// @throws None (noexcept).
void softmax(std::vector<std::byte>& dst, const std::vector<std::byte>& x, std::size_t count) noexcept;

/// @brief Rotary positional embedding over a single token (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] src Input buffer bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim Dimension per head.
/// @param[in] position Token sequence position.
/// @param[in] thetaBase RoPE frequency base.
/// @param[in] rotaryDim Rotated prefix width per head.
/// @throws None (noexcept).
void rope(std::vector<std::byte>& dst, const std::vector<std::byte>& src, std::size_t numHeads, std::size_t headDim, std::size_t position, float thetaBase, std::size_t rotaryDim) noexcept;

/// @brief Batched rotary positional embedding (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] src Input buffer bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim Dimension per head.
/// @param[in] posStart Starting sequence position.
/// @param[in] batch Token batch size.
/// @param[in] thetaBase RoPE frequency base.
/// @param[in] rotaryDim Rotated prefix width per head.
/// @throws None (noexcept).
void ropeBatch(std::vector<std::byte>& dst, const std::vector<std::byte>& src, std::size_t numHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float thetaBase, std::size_t rotaryDim) noexcept;

/// @brief Appends one K/V token slice into contiguous caches (`COMP-003`, `COMP-005`).
/// @param[in,out] kCache Key cache bytes.
/// @param[in,out] vCache Value cache bytes.
/// @param[in] kVec Key vector bytes.
/// @param[in] vVec Value vector bytes.
/// @param[in] position Sequence position index.
/// @param[in] kvDim K/V slice width.
/// @throws None (noexcept).
void kvCacheAppend(std::vector<std::byte>& kCache, std::vector<std::byte>& vCache, const std::vector<std::byte>& kVec, const std::vector<std::byte>& vVec, std::size_t position, std::size_t kvDim) noexcept;

/// @brief Appends a batch of K/V slices into contiguous caches (`COMP-003`, `COMP-005`).
/// @param[in,out] kCache Key cache bytes.
/// @param[in,out] vCache Value cache bytes.
/// @param[in] kVec Key batch bytes.
/// @param[in] vVec Value batch bytes.
/// @param[in] posStart Starting sequence position.
/// @param[in] kvDim K/V slice width.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void kvCacheAppendBatch(std::vector<std::byte>& kCache, std::vector<std::byte>& vCache, const std::vector<std::byte>& kVec, const std::vector<std::byte>& vVec, std::size_t posStart, std::size_t kvDim, std::size_t batch) noexcept;

/// @brief Causal grouped-query attention for one decode token (`COMP-003`, `COMP-005`).
/// @param[out] out Output attention buffer bytes.
/// @param[in] q Query buffer bytes.
/// @param[in] kCache Key cache bytes.
/// @param[in] vCache Value cache bytes.
/// @param[in] numQHeads Query head count.
/// @param[in] numKVHeads KV head count.
/// @param[in] headDim Head dimension.
/// @param[in] seqLen Active sequence length.
/// @param[in] scale Dot-product scale factor.
/// @throws std::bad_alloc if the temporary attention scores vector fails to allocate.
void gqaAttention(std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t seqLen, float scale);

/// @brief Batched causal grouped-query attention (`COMP-003`, `COMP-005`).
/// @param[out] out Output attention buffer bytes.
/// @param[in] q Query batch bytes.
/// @param[in] kCache Key cache bytes.
/// @param[in] vCache Value cache bytes.
/// @param[in] numQHeads Query head count.
/// @param[in] numKVHeads KV head count.
/// @param[in] headDim Head dimension.
/// @param[in] posStart Starting cache position of the batch.
/// @param[in] batch Token batch size.
/// @param[in] scale Dot-product scale factor.
/// @throws std::bad_alloc if the temporary attention scores vector fails to allocate.
void gqaAttentionBatch(std::vector<std::byte>& out, const std::vector<std::byte>& q, const std::vector<std::byte>& kCache, const std::vector<std::byte>& vCache, std::size_t numQHeads, std::size_t numKVHeads, std::size_t headDim, std::size_t posStart, std::size_t batch, float scale);

/// @brief Finds the index of the maximum float value (first index wins ties) (`COMP-003`, `COMP-005`).
/// @param[in] logits Input logits buffer bytes.
/// @param[in] count Element count (`>= 1`).
/// @return Argmax element index.
/// @throws None (noexcept).
[[nodiscard]] std::uint32_t argmax(const std::vector<std::byte>& logits, std::size_t count) noexcept;

/// @brief Copies a contiguous float slice `[srcOffset, srcOffset + count)` (`COMP-001`, `COMP-005`).
/// @param[out] dst Destination buffer bytes.
/// @param[in] src Source buffer bytes.
/// @param[in] srcOffset Starting element offset in `src`.
/// @param[in] count Element count.
/// @throws None (noexcept).
void copyFloatSlice(std::vector<std::byte>& dst, const std::vector<std::byte>& src, std::size_t srcOffset, std::size_t count) noexcept;

} // namespace Compute::Kernels::Generic
