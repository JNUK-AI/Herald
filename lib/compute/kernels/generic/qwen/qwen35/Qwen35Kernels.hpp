#pragma once

// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-003, COMP-005.
#include <cstddef>
#include <vector>

/// @brief Portable ISO C++23 scalar reference kernels specific to `Qwen3.5-4B` (`generic/qwen/qwen35/`).
namespace Compute::Kernels::Generic::Qwen35 {

/// @brief Splits interleaved `[first, second]` groups (`COMP-003`, `COMP-005`).
/// @param[out] firstOut Output buffer for first halves.
/// @param[out] secondOut Output buffer for second halves.
/// @param[in] src Interleaved input buffer.
/// @param[in] numGroups Number of groups.
/// @param[in] halfWidth Width of each half.
/// @throws None (noexcept).
void splitInterleaved(std::vector<std::byte>& firstOut, std::vector<std::byte>& secondOut, const std::vector<std::byte>& src, std::size_t numGroups, std::size_t halfWidth) noexcept;

/// @brief Per-head RMS normalization (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] src Input buffer bytes.
/// @param[in] weight Per-element head scale buffer bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim Head width.
/// @param[in] eps Positive stability epsilon.
/// @throws None (noexcept).
void headRmsNorm(std::vector<std::byte>& dst, const std::vector<std::byte>& src, const std::vector<std::byte>& weight, std::size_t numHeads, std::size_t headDim, float eps) noexcept;

/// @brief Elementwise `dst[i] = src[i] * sigmoid(gate[i])` (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] src Input buffer bytes.
/// @param[in] gate Gate buffer bytes.
/// @param[in] count Element count.
/// @throws None (noexcept).
void sigmoidMul(std::vector<std::byte>& dst, const std::vector<std::byte>& src, const std::vector<std::byte>& gate, std::size_t count) noexcept;

/// @brief Single-step depthwise causal conv1d + SiLU (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in,out] convState Rolling conv state buffer bytes.
/// @param[in] input Current input vector bytes.
/// @param[in] weights Conv filter weight bytes.
/// @param[in] convDim Channel count.
/// @param[in] kernelSize Conv kernel width.
/// @throws None (noexcept).
void causalConv1dSilu(std::vector<std::byte>& dst, std::vector<std::byte>& convState, const std::vector<std::byte>& input, const std::vector<std::byte>& weights, std::size_t convDim, std::size_t kernelSize) noexcept;

/// @brief Batched depthwise causal conv1d + SiLU (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in,out] convState Rolling conv state buffer bytes.
/// @param[in] input Input batch buffer bytes.
/// @param[in] weights Conv filter weight bytes.
/// @param[in] convDim Channel count.
/// @param[in] kernelSize Conv kernel width.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void causalConv1dSiluBatch(std::vector<std::byte>& dst, std::vector<std::byte>& convState, const std::vector<std::byte>& input, const std::vector<std::byte>& weights, std::size_t convDim, std::size_t kernelSize, std::size_t batch) noexcept;

/// @brief Batched causal conv1d + SiLU recording intermediate snapshots for MTP rollback (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in,out] convState Rolling conv state buffer bytes.
/// @param[out] snap0 Snapshot after token 0.
/// @param[out] snap1 Snapshot after token 1 (optional when `batch >= 2`).
/// @param[out] snap2 Snapshot after token 2 (optional when `batch >= 3`).
/// @param[in] input Input batch buffer bytes.
/// @param[in] weights Conv filter weight bytes.
/// @param[in] convDim Channel count.
/// @param[in] kernelSize Conv kernel width.
/// @param[in] batch Token batch size (`1..4`).
/// @throws None (noexcept).
void causalConv1dSiluBatchSnap(std::vector<std::byte>& dst, std::vector<std::byte>& convState, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& input, const std::vector<std::byte>& weights, std::size_t convDim, std::size_t kernelSize, std::size_t batch) noexcept;

/// @brief Prepares Q, K, V, decay, and beta tensors for Gated DeltaNet (`COMP-003`, `COMP-005`).
/// @param[out] qOut Normalized query output bytes.
/// @param[out] kOut Normalized key output bytes.
/// @param[out] vOut Value output bytes.
/// @param[out] decayOut Decay output bytes.
/// @param[out] betaOut Beta output bytes.
/// @param[in] convQkv Conv output buffer bytes.
/// @param[in] alphaRaw Raw alpha projection bytes.
/// @param[in] betaRaw Raw beta projection bytes.
/// @param[in] dtBias Time-step bias bytes.
/// @param[in] ssmA Decay parameter bytes.
/// @param[in] numKHeads Key/query head count.
/// @param[in] numVHeads Value head count.
/// @param[in] stateDim Per-head state dimension.
/// @param[in] eps Positive stability epsilon.
/// @throws None (noexcept).
void deltaNetPrepare(std::vector<std::byte>& qOut, std::vector<std::byte>& kOut, std::vector<std::byte>& vOut, std::vector<std::byte>& decayOut, std::vector<std::byte>& betaOut, const std::vector<std::byte>& convQkv, const std::vector<std::byte>& alphaRaw, const std::vector<std::byte>& betaRaw, const std::vector<std::byte>& dtBias, const std::vector<std::byte>& ssmA, std::size_t numKHeads, std::size_t numVHeads, std::size_t stateDim, float eps) noexcept;

/// @brief Batched Gated DeltaNet tensor preparation (`COMP-003`, `COMP-005`).
/// @param[out] qOut Normalized query output bytes.
/// @param[out] kOut Normalized key output bytes.
/// @param[out] vOut Value output bytes.
/// @param[out] decayOut Decay output bytes.
/// @param[out] betaOut Beta output bytes.
/// @param[in] convQkv Conv output batch bytes.
/// @param[in] alphaRaw Raw alpha projection batch bytes.
/// @param[in] betaRaw Raw beta projection batch bytes.
/// @param[in] dtBias Time-step bias bytes.
/// @param[in] ssmA Decay parameter bytes.
/// @param[in] numKHeads Key/query head count.
/// @param[in] numVHeads Value head count.
/// @param[in] stateDim Per-head state dimension.
/// @param[in] eps Positive stability epsilon.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void deltaNetPrepareBatch(std::vector<std::byte>& qOut, std::vector<std::byte>& kOut, std::vector<std::byte>& vOut, std::vector<std::byte>& decayOut, std::vector<std::byte>& betaOut, const std::vector<std::byte>& convQkv, const std::vector<std::byte>& alphaRaw, const std::vector<std::byte>& betaRaw, const std::vector<std::byte>& dtBias, const std::vector<std::byte>& ssmA, std::size_t numKHeads, std::size_t numVHeads, std::size_t stateDim, float eps, std::size_t batch) noexcept;

/// @brief Single-step Gated DeltaNet state update (`COMP-003`, `COMP-005`).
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
void gatedDeltaNetStep(std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim) noexcept;

/// @brief Batched Gated DeltaNet state update (`COMP-003`, `COMP-005`).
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
void gatedDeltaNetBatch(std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept;

/// @brief Batched Gated DeltaNet state update recording intermediate snapshots for MTP rollback (`COMP-003`, `COMP-005`).
/// @param[out] out Output buffer bytes.
/// @param[in,out] stateBuf Recurrent state buffer bytes.
/// @param[out] snap0 Snapshot after token 0.
/// @param[out] snap1 Snapshot after token 1 (optional when `batch >= 2`).
/// @param[out] snap2 Snapshot after token 2 (optional when `batch >= 3`).
/// @param[in] q Query batch bytes.
/// @param[in] k Key batch bytes.
/// @param[in] v Value batch bytes.
/// @param[in] decay Decay batch bytes.
/// @param[in] beta Beta batch bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim State dimension per head.
/// @param[in] batch Token batch size (`1..4`).
/// @throws None (noexcept).
void gatedDeltaNetBatchSnap(std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept;

/// @brief Per-head RMSNorm multiplied by `silu(gate)` (`COMP-003`, `COMP-005`).
/// @param[out] dst Output buffer bytes.
/// @param[in] src Input buffer bytes.
/// @param[in] weight Per-element scale buffer bytes.
/// @param[in] gate Gate buffer bytes.
/// @param[in] numHeads Head count.
/// @param[in] headDim Head width.
/// @param[in] eps Positive stability epsilon.
/// @throws None (noexcept).
void gatedRmsNormSilu(std::vector<std::byte>& dst, const std::vector<std::byte>& src, const std::vector<std::byte>& weight, const std::vector<std::byte>& gate, std::size_t numHeads, std::size_t headDim, float eps) noexcept;

/// @brief Fused residual add + RMSNorm (`COMP-003`, `COMP-005`).
/// @param[in,out] residual Residual vector bytes (updated in place).
/// @param[out] normOut Normalized output buffer bytes.
/// @param[in] delta Delta vector bytes added to `residual`.
/// @param[in] weight Scale vector bytes.
/// @param[in] count Vector length.
/// @param[in] eps Positive stability epsilon.
/// @throws None (noexcept).
void addRmsNorm(std::vector<std::byte>& residual, std::vector<std::byte>& normOut, const std::vector<std::byte>& delta, const std::vector<std::byte>& weight, std::size_t count, float eps) noexcept;

/// @brief Batched fused residual add + RMSNorm (`COMP-003`, `COMP-005`).
/// @param[in,out] residual Residual batch bytes (updated in place).
/// @param[out] normOut Normalized output batch bytes.
/// @param[in] delta Delta batch bytes.
/// @param[in] weight Scale vector bytes.
/// @param[in] count Vector width.
/// @param[in] eps Positive stability epsilon.
/// @param[in] batch Token batch size.
/// @throws None (noexcept).
void addRmsNormBatch(std::vector<std::byte>& residual, std::vector<std::byte>& normOut, const std::vector<std::byte>& delta, const std::vector<std::byte>& weight, std::size_t count, float eps, std::size_t batch) noexcept;

} // namespace Compute::Kernels::Generic::Qwen35
