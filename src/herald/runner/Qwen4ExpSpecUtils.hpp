#pragma once

// REQ-020-02, REQ-021-02, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace herald::runner {

using PosBatch     = std::pair<std::size_t, std::size_t>;
using ConvSsmBytes = std::pair<std::size_t, std::size_t>;
using HeadCounts   = std::pair<std::size_t, std::size_t>;

/// @brief Allocates one buffer if currently invalid (`REQ-020-02`).
/// @param[in,out] backend Compute backend.
/// @param[in,out] target Buffer handle to populate.
/// @param[in] byteSize Requested allocation size in bytes.
/// @param[in] errMsg Error message on failure.
/// @return Empty expected on success, or HTTP 500 `APIError`.
/// @throws std::bad_alloc if error string copying fails.
/// @satisfies REQ-019-14
[[nodiscard]] inline std::expected<void, herald::types::APIError> ensureBufferAllocated(
    compute::Backend& backend,
    compute::BufferId& target,
    std::size_t byteSize,
    const char* errMsg)
{
    if (target != compute::invalidBufferId) {
        return { };
    }
    const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(byteSize);
    if (!id) {
        return std::unexpected(detail::runnerError(errMsg, "alloc_failed"));
    }
    target.value = id->value;
    return { };
}

/// @brief Allocates a snapshot array of `(conv, ssm)` buffers (`REQ-020-02`).
/// @brief Allocates missing `(conv, ssm)` snapshot buffer pairs up to `countBytes.first` slots (`REQ-020-02`).
/// @tparam N Array extent.
/// @param[in,out] backend Compute backend.
/// @param[in,out] convSnaps Output conv snapshot handles.
/// @param[in,out] ssmSnaps Output SSM snapshot handles.
/// @param[in] countBytes Pair `(neededSnaps, (convBytes, ssmBytes))`.
/// @param[in] errMsg Error message on failure.
/// @return Empty expected on success, or `APIError`.
/// @throws std::bad_alloc if error string copying fails.
/// @satisfies REQ-019-14
template <std::size_t N>
[[nodiscard]] inline std::expected<void, herald::types::APIError> allocSnapPairArray(
    compute::Backend& backend,
    std::array<compute::BufferId, N>& convSnaps,
    std::array<compute::BufferId, N>& ssmSnaps,
    std::pair<std::size_t, ConvSsmBytes> countBytes,
    const char* errMsg)
{
    const std::size_t limit   = std::min(countBytes.first, N);
    const ConvSsmBytes& bytes = countBytes.second;
    for (std::size_t s = 0; s < limit; ++s) {
        if ((convSnaps[s] != compute::invalidBufferId) && (ssmSnaps[s] != compute::invalidBufferId)) {
            continue;
        }
        const std::expected<compute::BufferId, compute::ErrorCode> cs = backend.allocate(bytes.first);
        const std::expected<compute::BufferId, compute::ErrorCode> ss = backend.allocate(bytes.second);
        if (!cs || !ss) {
            if (cs) {
                detail::releaseComputeBufferId(backend, *cs);
            }
            if (ss) {
                detail::releaseComputeBufferId(backend, *ss);
            }
            return std::unexpected(detail::runnerError(errMsg, "alloc_failed"));
        }
        convSnaps[s].value = cs->value;
        ssmSnaps[s].value  = ss->value;
    }
    return { };
}

/// @brief Copies one `(conv, ssm)` snapshot back to live state (`REQ-020-02`).
/// @param[in,out] backend Compute backend.
/// @param[in] bufs Four handles `{convState, convSnap, ssmState, ssmSnap}`.
/// @param[in] bytes Pair `(convBytes, ssmBytes)`.
/// @return Empty expected on success, or `APIError`.
/// @throws None (noexcept).
/// @satisfies REQ-019-14
[[nodiscard]] inline std::expected<void, herald::types::APIError> copySnapPair(
    compute::Backend& backend,
    const std::array<compute::BufferId, 4>& bufs,
    ConvSsmBytes bytes) noexcept
{
    const std::expected<void, herald::types::APIError> c = detail::wrapCompute(backend.copyBuffer(bufs[0], bufs[1], bytes.first));
    if (!c) {
        return c;
    }
    return detail::wrapCompute(backend.copyBuffer(bufs[2], bufs[3], bytes.second));
}

} // namespace herald::runner
