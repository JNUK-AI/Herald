#pragma once

// REQ-019-03, REQ-008, REQ-019-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace herald::runner {

/// @brief Appends `delta` bytes onto `target` when non-empty (`REQ-019-03`).
/// @param[in,out] target Destination byte buffer.
/// @param[in] delta Source byte slice to append.
/// @throws std::bad_alloc if buffer growth fails.
/// @satisfies REQ-019-03
inline void appendBytes(std::vector<std::byte>& target, const std::vector<std::byte>& delta)
{
    if (!delta.empty()) {
        target.insert(target.end(), delta.begin(), delta.end());
    }
}

/// @brief Concatenates `base` and `delta` into a new vector (`REQ-019-03`).
/// @param[in] base Prefix byte slice.
/// @param[in] delta Suffix byte slice.
/// @return Combined byte vector.
/// @throws std::bad_alloc if allocation fails.
/// @satisfies REQ-019-03
[[nodiscard]] inline std::vector<std::byte> concatBytes(
    const std::vector<std::byte>& base,
    const std::vector<std::byte>& delta)
{
    std::vector<std::byte> out;
    out.reserve(base.size() + delta.size());
    out.insert(out.end(), base.begin(), base.end());
    out.insert(out.end(), delta.begin(), delta.end());
    return out;
}

/// @brief Sums byte sizes across a vector of byte vectors (`REQ-019-03`).
/// @param[in] list Vector of byte arrays.
/// @return Total byte count.
/// @throws None (noexcept).
/// @satisfies REQ-019-03
[[nodiscard]] inline std::size_t sumByteVectors(const std::vector<std::vector<std::byte>>& list) noexcept
{
    std::size_t total = 0;
    for (const std::vector<std::byte>& v : list) {
        total += v.size();
    }
    return total;
}

/// @brief Computes geometric KV growth target capped at `maxCtx` (`REQ-019-03`).
/// @param[in] curCap Current token capacity.
/// @param[in] required Required token count.
/// @param[in] growStep Minimum growth step.
/// @param[in] maxCtx Hard maximum context window.
/// @return Next capacity in `[curCap, maxCtx]`.
/// @throws None (noexcept).
/// @satisfies REQ-019-09
[[nodiscard]] inline std::size_t computeNextKvCap(
    std::size_t curCap,
    std::size_t required,
    std::size_t growStep,
    std::size_t maxCtx) noexcept
{
    const std::size_t maxSz = std::numeric_limits<std::size_t>::max();
    std::size_t cap         = curCap;
    while ((cap < required) && (cap < maxCtx)) {
        const std::size_t byStep   = (cap <= maxSz - growStep) ? (cap + growStep) : maxCtx;
        const std::size_t byDouble = ((cap > 0) && (cap <= maxSz / 2)) ? (cap * 2) : byStep;
        cap                        = std::max(byStep, byDouble);
    }
    return std::min<std::size_t>(cap, maxCtx);
}

/// @brief Uploads a zero buffer into recurrent or QSA raw ring slots (`REQ-019-03`).
/// @param[in,out] backend Compute backend.
/// @param[in] buf Target buffer handle.
/// @param[in] zeros Zero-filled staging span.
/// @param[in] byteCount Number of bytes to upload.
/// @throws None (noexcept).
/// @satisfies REQ-019-09
inline void zeroDeviceBuffer(
    compute::Backend& backend,
    compute::BufferId buf,
    const std::vector<std::byte>& zeros,
    std::size_t byteCount) noexcept
{
    if (buf != compute::invalidBufferId && (byteCount > 0)) {
        (void)backend.upload(buf, std::span<const std::byte>(zeros.data(), byteCount));
    }
}

/// @brief Downloads a slice of `kC` and `vC` into `outK` and `outV` (`REQ-019-03`).
/// @param[in] backend Compute backend.
/// @param[in] pair Pair `(kCache, vCache)`.
/// @param[in] byteRange Pair `(oldBytes, deltaBytes)`.
/// @param[out] outK Downloaded K delta slot.
/// @param[out] outV Downloaded V delta slot.
/// @return Empty expected on success, or `APIError`.
/// @throws std::bad_alloc if allocation fails.
/// @satisfies REQ-019-09
[[nodiscard]] inline std::expected<void, herald::types::APIError> downloadKvDeltaInto(
    const compute::Backend& backend,
    std::pair<compute::BufferId, compute::BufferId> pair,
    std::pair<std::size_t, std::size_t> byteRange,
    std::vector<std::byte>& outK,
    std::vector<std::byte>& outV)
{
    outK.resize(byteRange.second);
    outV.resize(byteRange.second);
    if (byteRange.second > 0) {
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(backend.download(pair.first, outK, byteRange.first));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(backend.download(pair.second, outV, byteRange.first));
        if (!ok2) {
            return ok2;
        }
    }
    return { };
}

/// @brief Downloads a slice of `kC` and `vC` into `outK` and `outV` (`REQ-019-03`).
/// @param[in] backend Compute backend.
/// @param[in] pair Pair `(kCache, vCache)`.
/// @param[in] byteRange Pair `(oldBytes, deltaBytes)`.
/// @param[out] outK Downloaded K delta list.
/// @param[out] outV Downloaded V delta list.
/// @return Empty expected on success, or `APIError`.
/// @throws std::bad_alloc if allocation fails.
/// @satisfies REQ-019-09
[[nodiscard]] inline std::expected<void, herald::types::APIError> downloadKvDelta(
    const compute::Backend& backend,
    std::pair<compute::BufferId, compute::BufferId> pair,
    std::pair<std::size_t, std::size_t> byteRange,
    std::vector<std::vector<std::byte>>& outK,
    std::vector<std::vector<std::byte>>& outV)
{
    std::vector<std::byte> kRaw;
    std::vector<std::byte> vRaw;
    const std::expected<void, herald::types::APIError> ok = downloadKvDeltaInto(backend, pair, byteRange, kRaw, vRaw);
    if (!ok) {
        return ok;
    }
    outK.push_back(std::move(kRaw));
    outV.push_back(std::move(vRaw));
    return { };
}

/// @brief Computes overflow-safe byte product `a * b` saturating at `max()` (`REQ-019-03`).
/// @param[in] a First factor.
/// @param[in] b Second factor.
/// @return Saturated product.
/// @throws None (noexcept).
/// @satisfies REQ-019-09
[[nodiscard]] inline std::size_t mulSaturate(std::size_t a, std::size_t b) noexcept
{
    if ((a == 0) || (b == 0)) {
        return 0;
    }
    const std::size_t maxSz = std::numeric_limits<std::size_t>::max();
    return (a <= maxSz / b) ? (a * b) : maxSz;
}

/// @brief Uploads a pair of K/V buffers if non-empty and not skipped (`REQ-019-03`).
/// @param[in,out] backend Compute backend.
/// @param[in] pair Pair `(kCache, vCache)`.
/// @param[in] kData Key cache bytes.
/// @param[in] vData Value cache bytes.
/// @param[in] skip When `true`, skips append-only upload.
/// @return Empty expected on success, or `APIError`.
/// @throws None (noexcept).
/// @satisfies REQ-019-09
[[nodiscard]] inline std::expected<void, herald::types::APIError> uploadKvPairIfNeeded(
    compute::Backend& backend,
    std::pair<compute::BufferId, compute::BufferId> pair,
    const std::vector<std::byte>& kData,
    const std::vector<std::byte>& vData,
    bool skip) noexcept
{
    if (skip || kData.empty()) {
        return { };
    }
    const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(backend.upload(pair.first, kData));
    if (!ok) {
        return ok;
    }
    return detail::wrapCompute(backend.upload(pair.second, vData));
}

/// @brief Allocates a `(K, V)` cache buffer pair in `tier` (`REQ-019-03`).
/// @param[in,out] backend Compute backend.
/// @param[in] layerKvBytes Byte size per buffer.
/// @param[in] tier Target memory tier.
/// @return Pair of allocated handles or `invalidBufferId` on failure.
/// @throws None (noexcept).
/// @satisfies REQ-019-09
[[nodiscard]] inline std::pair<compute::BufferId, compute::BufferId> allocateKvPair(
    compute::Backend& backend,
    std::size_t layerKvBytes,
    compute::MemoryTier tier) noexcept
{
    const std::expected<compute::BufferId, compute::ErrorCode> k = backend.allocateTiered(layerKvBytes, tier, false);
    if (!k) {
        return { compute::invalidBufferId, compute::invalidBufferId };
    }
    const std::expected<compute::BufferId, compute::ErrorCode> v = backend.allocateTiered(layerKvBytes, tier, false);
    if (!v) {
        detail::releaseComputeBufferId(backend, *k);
        return { compute::invalidBufferId, compute::invalidBufferId };
    }
    return { *k, *v };
}

} // namespace herald::runner
