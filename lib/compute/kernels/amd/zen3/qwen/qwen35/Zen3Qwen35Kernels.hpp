#pragma once

// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-003, COMP-005.
#include "x86_64/generic/ThreadPool.hpp"

#include <cstddef>
#include <vector>

/// @brief AMD Zen 3 (AVX2 + FMA3) kernels specific to `Qwen3.5-4B` (`amd/zen3/qwen/qwen35/`).
namespace Compute::Kernels::Amd::Zen3::Qwen35 {

/// @brief Multi-threaded per-head AVX2+FMA3 Gated DeltaNet single-token update (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] out Output buffer bytes.
/// @param[in,out] stateBuf Recurrent state buffer bytes.
/// @param[in] q Query buffer bytes.
/// @param[in] k Key buffer bytes.
/// @param[in] v Value buffer bytes.
/// @param[in] decay Decay buffer bytes.
/// @param[in] beta Beta buffer bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim State dimension per head.
/// @throws None (noexcept).
void gatedDeltaNetStep(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim) noexcept;

/// @brief Multi-threaded per-head AVX2+FMA3 batched Gated DeltaNet update (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] out Output buffer bytes.
/// @param[in,out] stateBuf Recurrent state buffer bytes.
/// @param[in] q Query batch bytes.
/// @param[in] k Key batch bytes.
/// @param[in] v Value batch bytes.
/// @param[in] decay Decay batch bytes.
/// @param[in] beta Beta batch bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim State dimension per head.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void gatedDeltaNetBatch(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept;

/// @brief Multi-threaded per-head AVX2+FMA3 batched Gated DeltaNet update with MTP rollback snapshots (`COMP-003`, `COMP-005`).
/// @param[in,out] pool Worker thread pool.
/// @param[out] out Output buffer bytes.
/// @param[in,out] stateBuf Recurrent state buffer bytes.
/// @param[out] snap0 Snapshot after token 0.
/// @param[out] snap1 Optional snapshot after token 1 (`batch >= 2`).
/// @param[out] snap2 Optional snapshot after token 2 (`batch >= 3`).
/// @param[in] q Query batch bytes.
/// @param[in] k Key batch bytes.
/// @param[in] v Value batch bytes.
/// @param[in] decay Decay batch bytes.
/// @param[in] beta Beta batch bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim State dimension per head.
/// @param[in] batch Token batch size (`1..4`).
/// @throws None (noexcept).
void gatedDeltaNetBatchSnap(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept;

} // namespace Compute::Kernels::Amd::Zen3::Qwen35
