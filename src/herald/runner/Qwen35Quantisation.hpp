#pragma once

// REQ-005-03, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-04.
#include "herald/runner/Qwen35Runner.hpp"
#include "herald/types/ToolCalling.hpp"

#include "gguf/Quant.hpp"
#include "json/Parser.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>

namespace herald::runner {

/// @brief Builds a `500 Internal Server Error` `APIError` for runner failures.
/// @param[in] message Human-readable diagnostic message.
/// @param[in] code Short machine-readable error code.
/// @return Populated `APIError`.
/// @throws std::bad_alloc if string copying fails.
/// @satisfies REQ-004-01
[[nodiscard]] inline herald::types::APIError runnerError(std::string message, std::string code = "model_execution_error")
{
    return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
}

/// @brief Converts a `compute::ErrorCode` into a `500` `APIError`.
/// @param[in] err Compute backend error code.
/// @param[in] code Machine-readable error code.
/// @return Populated `APIError`.
/// @throws std::bad_alloc if string copying fails.
/// @satisfies REQ-004-01
[[nodiscard]] inline herald::types::APIError computeErr(compute::ErrorCode err, std::string code = "model_execution_error")
{
    return runnerError(std::string(compute::describeError(err)), std::move(code));
}

/// @brief Returns whether `id` has already appeared in `seenTokens` or speculative `extraSeen` (`REQ-009`).
/// @param[in] id Candidate token ID.
/// @param[in] seenTokens Distinct tokens already emitted in the current completion.
/// @param[in] extraSeen Additional speculative draft tokens preceding the current position.
/// @return `true` if `id` is present in either set.
/// @throws None (noexcept).
/// @satisfies REQ-024-04
[[nodiscard]] inline bool isSeenToken(
    std::uint32_t id,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen) noexcept
{
    if (seenTokens.contains(id)) {
        return true;
    }
    for (const std::uint32_t extra : extraSeen) {
        if (extra == id) {
            return true;
        }
    }
    return false;
}

/// @brief Returns the worker count for parallel host prefix pack/unpack (`REQ-009`).
/// @param[in] elements Total scalar element count to process.
/// @return Thread count in `[1, 8]` (returns `1` below `65536` elements).
/// @throws None (noexcept).
/// @satisfies REQ-024-01
[[nodiscard]] inline std::size_t prefixPackThreads(std::size_t elements) noexcept
{
    if (elements < 65536) {
        return 1;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return (hw <= 1) ? 1U : std::min<std::size_t>(8, hw);
}

/// @brief Dispatches a contiguous index range `[0, count)` across up to `numThreads` workers.
/// @tparam Fn Callable accepting `(std::size_t begin, std::size_t end)`.
/// @param[in] count Total number of work items.
/// @param[in] numThreads Maximum worker threads (`<= 1` runs inline).
/// @param[in] fn Range callback.
/// @throws std::system_error if spawning a worker thread fails.
/// @satisfies REQ-024-01
template <typename Fn>
inline void parallelRange(std::size_t count, std::size_t numThreads, Fn&& fn)
{
    if ((numThreads <= 1) || (count <= 1)) {
        fn(0, count);
        return;
    }
    const std::size_t chunk = (count + numThreads - 1) / numThreads;
    std::vector<std::thread> workers;
    workers.reserve(numThreads);
    for (std::size_t t = 0; t < numThreads; ++t) {
        const std::size_t begin = t * chunk;
        if (begin >= count) {
            break;
        }
        const std::size_t end = std::min(count, begin + chunk);
        workers.emplace_back([&fn, begin, end] { fn(begin, end); });
    }
    for (std::thread& w : workers) {
        w.join();
    }
}

/// @brief Packs float32 values into FP16 storage (`REQ-009`, `GGUF-003`).
/// @param[in] src Input float span.
/// @param[in] numThreads Worker thread count.
/// @param[out] outBytes Destination byte vector.
/// @throws std::bad_alloc if resizing `outBytes` fails.
/// @satisfies REQ-024-01
inline void packF16(std::span<const float> src, std::size_t numThreads, std::vector<std::byte>& outBytes)
{
    outBytes.resize(src.size() * sizeof(std::uint16_t));
    parallelRange(src.size(), numThreads, [&](std::size_t begin, std::size_t end) noexcept {
        for (std::size_t i = begin; i < end; ++i) {
            const float clamped   = std::isfinite(src[i]) ? std::clamp(src[i], -65504.0F, 65504.0F) : 0.0F;
            const std::uint16_t h = gguf::float32ToFp16(clamped);
            std::memcpy(outBytes.data() + i * sizeof(std::uint16_t), &h, sizeof(h));
        }
    });
}

/// @brief Packs float32 values into Q8_0 block storage (`REQ-009`, `GGUF-003`).
/// @param[in] src Input float span.
/// @param[in] numThreads Worker thread count.
/// @param[out] outBytes Destination byte vector.
/// @throws std::bad_alloc if resizing `outBytes` fails.
/// @satisfies REQ-024-01
inline void packQ80(std::span<const float> src, std::size_t numThreads, std::vector<std::byte>& outBytes)
{
    const std::size_t n      = src.size();
    const std::size_t blocks = (n + gguf::q80BlockElements - 1) / gguf::q80BlockElements;
    outBytes.resize(blocks * sizeof(gguf::BlockQ80));
    parallelRange(blocks, numThreads, [&](std::size_t begin, std::size_t end) noexcept {
        std::array<float, gguf::q80BlockElements> tile { };
        for (std::size_t b = begin; b < end; ++b) {
            tile.fill(0.0F);
            const std::size_t start = b * gguf::q80BlockElements;
            const std::size_t take  = std::min(gguf::q80BlockElements, n - start);
            std::copy_n(src.data() + start, take, tile.data());
            gguf::BlockQ80 blk { };
            gguf::quantizeQ80(tile, blk);
            std::memcpy(outBytes.data() + b * sizeof(blk), &blk, sizeof(blk));
        }
    });
}

/// @brief Packs float32 values into Q4_0 block storage (`REQ-009`, `GGUF-003`).
/// @param[in] src Input float span.
/// @param[in] numThreads Worker thread count.
/// @param[out] outBytes Destination byte vector.
/// @throws std::bad_alloc if resizing `outBytes` fails.
/// @satisfies REQ-024-01
inline void packQ40(std::span<const float> src, std::size_t numThreads, std::vector<std::byte>& outBytes)
{
    const std::size_t n      = src.size();
    const std::size_t blocks = (n + gguf::q40BlockElements - 1) / gguf::q40BlockElements;
    outBytes.resize(blocks * sizeof(gguf::BlockQ40));
    parallelRange(blocks, numThreads, [&](std::size_t begin, std::size_t end) noexcept {
        std::array<float, gguf::q40BlockElements> tile { };
        for (std::size_t b = begin; b < end; ++b) {
            tile.fill(0.0F);
            const std::size_t start = b * gguf::q40BlockElements;
            const std::size_t take  = std::min(gguf::q40BlockElements, n - start);
            std::copy_n(src.data() + start, take, tile.data());
            gguf::BlockQ40 blk { };
            gguf::quantizeQ40(tile, blk);
            std::memcpy(outBytes.data() + b * sizeof(blk), &blk, sizeof(blk));
        }
    });
}

/// @brief Packs a float buffer into raw IEEE-754 `F32` host bytes (`REQ-009`, `GGUF-003`).
/// @param[in] src Input float span.
/// @param[out] outBytes Destination byte vector (resized/overwritten).
/// @throws std::bad_alloc if resizing `outBytes` fails.
/// @satisfies REQ-024-01
inline void packF32(std::span<const float> src, std::vector<std::byte>& outBytes)
{
    outBytes.resize(src.size() * sizeof(float));
    if (!src.empty()) {
        std::memcpy(outBytes.data(), src.data(), outBytes.size());
    }
}

/// @brief Packs a float buffer into `F32`, `F16`, `Q8_0`, or `Q4_0` host storage (`REQ-009`, `GGUF-003`).
/// @param[in] src Input float span.
/// @param[in] precision Target host storage precision.
/// @param[out] outBytes Destination byte vector (resized/overwritten).
/// @throws std::bad_alloc if resizing `outBytes` fails.
/// @satisfies REQ-024-01
inline void packFloatBuffer(
    std::span<const float> src,
    herald::types::PrefixCachePrecision precision,
    std::vector<std::byte>& outBytes)
{
    const std::size_t numThreads = prefixPackThreads(src.size());
    switch (precision) {
    case herald::types::PrefixCachePrecision::F32:
        packF32(src, outBytes);
        break;
    case herald::types::PrefixCachePrecision::F16:
        packF16(src, numThreads, outBytes);
        break;
    case herald::types::PrefixCachePrecision::Q8_0:
        packQ80(src, numThreads, outBytes);
        break;
    case herald::types::PrefixCachePrecision::Q4_0:
        packQ40(src, numThreads, outBytes);
        break;
    default:
        outBytes.clear();
        break;
    }
}

/// @brief Unpacks FP16 bytes into float32 (`REQ-009`, `GGUF-003`).
/// @param[in] bytes Packed FP16 byte slice.
/// @param[in] numThreads Worker thread count.
/// @param[out] dst Output float vector.
/// @throws None (noexcept).
/// @satisfies REQ-024-02
inline void unpackF16(std::span<const std::byte> bytes, std::size_t numThreads, std::vector<float>& dst) noexcept
{
    parallelRange(dst.size(), numThreads, [&](std::size_t begin, std::size_t end) noexcept {
        for (std::size_t i = begin; i < end; ++i) {
            std::uint16_t h = 0;
            std::memcpy(&h, bytes.data() + i * sizeof(std::uint16_t), sizeof(h));
            dst[i] = gguf::fp16ToFloat32(h);
        }
    });
}

/// @brief Unpacks Q8_0 block bytes into float32 (`REQ-009`, `GGUF-003`).
/// @param[in] bytes Packed Q8_0 byte slice.
/// @param[in] numThreads Worker thread count.
/// @param[out] dst Output float vector.
/// @throws None (noexcept).
/// @satisfies REQ-024-02
inline void unpackQ80(std::span<const std::byte> bytes, std::size_t numThreads, std::vector<float>& dst) noexcept
{
    const std::size_t n      = dst.size();
    const std::size_t blocks = (n + gguf::q80BlockElements - 1) / gguf::q80BlockElements;
    parallelRange(blocks, numThreads, [&](std::size_t begin, std::size_t end) noexcept {
        std::array<float, gguf::q80BlockElements> tile { };
        for (std::size_t b = begin; b < end; ++b) {
            gguf::BlockQ80 blk { };
            std::memcpy(&blk, bytes.data() + b * sizeof(blk), sizeof(blk));
            gguf::dequantizeQ80(blk, tile);
            const std::size_t start = b * gguf::q80BlockElements;
            std::copy_n(tile.data(), std::min(gguf::q80BlockElements, n - start), dst.data() + start);
        }
    });
}

/// @brief Unpacks Q4_0 block bytes into float32 (`REQ-009`, `GGUF-003`).
/// @param[in] bytes Packed Q4_0 byte slice.
/// @param[in] numThreads Worker thread count.
/// @param[out] dst Output float vector.
/// @throws None (noexcept).
/// @satisfies REQ-024-02
inline void unpackQ40(std::span<const std::byte> bytes, std::size_t numThreads, std::vector<float>& dst) noexcept
{
    const std::size_t n      = dst.size();
    const std::size_t blocks = (n + gguf::q40BlockElements - 1) / gguf::q40BlockElements;
    parallelRange(blocks, numThreads, [&](std::size_t begin, std::size_t end) noexcept {
        std::array<float, gguf::q40BlockElements> tile { };
        for (std::size_t b = begin; b < end; ++b) {
            gguf::BlockQ40 blk { };
            std::memcpy(&blk, bytes.data() + b * sizeof(blk), sizeof(blk));
            gguf::dequantizeQ40(blk, tile);
            const std::size_t start = b * gguf::q40BlockElements;
            std::copy_n(tile.data(), std::min(gguf::q40BlockElements, n - start), dst.data() + start);
        }
    });
}

/// @brief Unpacks raw IEEE-754 `F32` host bytes into a float destination vector (`REQ-009`, `GGUF-003`).
/// @param[in] elementCount Logical float count to restore.
/// @param[in] bytes Packed byte slice.
/// @param[out] dst Output float vector (already resized to `elementCount`).
/// @throws None (noexcept).
/// @satisfies REQ-024-02
inline void unpackF32(std::size_t elementCount, std::span<const std::byte> bytes, std::vector<float>& dst) noexcept
{
    if (elementCount > 0) {
        std::memcpy(dst.data(), bytes.data(), elementCount * sizeof(float));
    }
}

/// @brief Unpacks a host-stored `F32`, `F16`, `Q8_0`, or `Q4_0` payload into `dst` (`REQ-009`, `GGUF-003`).
/// @param[in] elementCount Logical float count to restore.
/// @param[in] bytes Packed byte slice.
/// @param[in] precision Storage precision used when packing.
/// @param[out] dst Output float vector (resized to `elementCount`).
/// @throws std::bad_alloc if resizing `dst` fails.
/// @satisfies REQ-024-02
inline void unpackFloatBuffer(
    std::size_t elementCount,
    std::span<const std::byte> bytes,
    herald::types::PrefixCachePrecision precision,
    std::vector<float>& dst)
{
    dst.resize(elementCount);
    const std::size_t numThreads = prefixPackThreads(elementCount);
    switch (precision) {
    case herald::types::PrefixCachePrecision::F32:
        unpackF32(elementCount, bytes, dst);
        break;
    case herald::types::PrefixCachePrecision::F16:
        unpackF16(bytes, numThreads, dst);
        break;
    case herald::types::PrefixCachePrecision::Q8_0:
        unpackQ80(bytes, numThreads, dst);
        break;
    case herald::types::PrefixCachePrecision::Q4_0:
        unpackQ40(bytes, numThreads, dst);
        break;
    default:
        break;
    }
}

/// @brief Checks whether `prefix` is a strict token-for-token prefix of `full`.
/// @param[in] prefix Candidate prefix token sequence.
/// @param[in] full Complete prompt token sequence.
/// @return `true` if `1 <= prefix.size() < full.size()` and all leading tokens match.
/// @throws None (noexcept).
/// @satisfies REQ-024-02
[[nodiscard]] inline bool isStrictPrefix(
    std::span<const std::uint32_t> prefix,
    std::span<const std::uint32_t> full) noexcept
{
    return !prefix.empty() && (prefix.size() < full.size())
        && std::equal(prefix.begin(), prefix.end(), full.begin());
}

/// @brief Computes elapsed microseconds since `start` clamped to non-negative values.
/// @param[in] start Monotonic start timestamp.
/// @return Elapsed microseconds.
/// @throws None (noexcept).
/// @satisfies REQ-018-04
[[nodiscard]] inline std::uint64_t elapsedUsSince(std::chrono::steady_clock::time_point start) noexcept
{
    const std::chrono::microseconds::rep raw = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start)
                                                   .count();
    return raw > 0 ? static_cast<std::uint64_t>(raw) : 0ULL;
}

/// @brief Samples one token ID from a normalised `(id, prob)` distribution.
/// @param[in] dist Normalised candidate distribution.
/// @param[in,out] rng PRNG state.
/// @return Sampled token ID.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
[[nodiscard]] inline std::uint32_t sampleFromDist(
    const std::vector<std::pair<std::uint32_t, double>>& dist,
    std::mt19937_64& rng) noexcept
{
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double target = u(rng);
    double acc          = 0.0;
    for (const std::pair<std::uint32_t, double>& entry : dist) {
        acc += entry.second;
        if (acc >= target) {
            return entry.first;
        }
    }
    return dist.back().first;
}

/// @brief Looks up the probability mass assigned to `id` in `dist`.
/// @param[in] dist Candidate distribution.
/// @param[in] id Token ID to search.
/// @return Matching probability or `0.0`.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
[[nodiscard]] inline double lookupProb(const std::vector<std::pair<std::uint32_t, double>>& dist, std::uint32_t id) noexcept
{
    for (const std::pair<std::uint32_t, double>& entry : dist) {
        if (entry.first == id) {
            return entry.second;
        }
    }
    return 0.0;
}

/// @brief Computes Leviathan et al. residual-resampled token from `(targetDist, draftDist)` (`REQ-009`).
/// @param[in] targetDist Target distribution `p`.
/// @param[in] draftDist Draft distribution `q`.
/// @param[in,out] rng PRNG state.
/// @return Resampled token ID.
/// @throws std::bad_alloc if residual buffer allocation fails.
/// @satisfies REQ-024-05
[[nodiscard]] inline std::uint32_t resampleResidual(
    const std::vector<std::pair<std::uint32_t, double>>& targetDist,
    const std::vector<std::pair<std::uint32_t, double>>& draftDist,
    std::mt19937_64& rng)
{
    std::vector<std::pair<std::uint32_t, double>> residual;
    residual.reserve(targetDist.size());
    double sumRes = 0.0;
    for (const std::pair<std::uint32_t, double>& entry : targetDist) {
        const double diff = std::max(0.0, entry.second - lookupProb(draftDist, entry.first));
        if (diff > 0.0) {
            residual.emplace_back(entry.first, diff);
            sumRes += diff;
        }
    }
    if (sumRes <= 0.0) {
        return sampleFromDist(targetDist, rng);
    }
    for (std::pair<std::uint32_t, double>& entry : residual) {
        entry.second /= sumRes;
    }
    return sampleFromDist(residual, rng);
}

/// @brief Applies `min_p` truncation and renormalises `distOut` (`REQ-009`).
/// @param[in] minP Relative probability floor in `[0, 1]`.
/// @param[in,out] distOut Normalised distribution sorted descending.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
inline void applyMinPTruncation(double minP, std::vector<std::pair<std::uint32_t, double>>& distOut) noexcept
{
    if ((minP <= 0.0) || distOut.empty()) {
        return;
    }
    const double threshold = minP * distOut[0].second;
    std::size_t keep       = 1;
    while ((keep < distOut.size()) && (distOut[keep].second >= threshold)) {
        ++keep;
    }
    distOut.resize(keep);
    double total = 0.0;
    for (const std::pair<std::uint32_t, double>& entry : distOut) {
        total += entry.second;
    }
    if (total > 0.0) {
        for (std::pair<std::uint32_t, double>& entry : distOut) {
            entry.second /= total;
        }
    }
}

/// @brief Applies `top_p` nucleus truncation and renormalises `distOut` (`REQ-009`).
/// @param[in] topP Cumulative probability threshold in `[0, 1]`.
/// @param[in,out] distOut Normalised distribution sorted descending.
/// @throws None (noexcept).
/// @satisfies REQ-024-03
inline void applyTopPTruncation(double topP, std::vector<std::pair<std::uint32_t, double>>& distOut) noexcept
{
    double cumulative = 0.0;
    std::size_t keep  = 0;
    for (const std::pair<std::uint32_t, double>& entry : distOut) {
        cumulative += entry.second;
        ++keep;
        if (cumulative >= topP) {
            break;
        }
    }
    distOut.resize(keep);
    for (std::pair<std::uint32_t, double>& entry : distOut) {
        entry.second /= cumulative;
    }
}

/// @brief Returns `true` for tensor formats natively supported by `Qwen35ModelRunner`.
/// @param[in] type GGUF tensor quantization type.
/// @return `true` if supported.
/// @throws None (noexcept).
/// @satisfies REQ-024-08
[[nodiscard]] inline bool isSupportedWeightType(gguf::TensorType type) noexcept
{
    return (type == gguf::TensorType::F32) || (type == gguf::TensorType::Q4_K)
        || (type == gguf::TensorType::Q5_K) || (type == gguf::TensorType::Q6_K)
        || (type == gguf::TensorType::Q8_0);
}

/// @brief Collects unique IDs from `seenTokens` followed by `extraSeen` (`REQ-009`).
/// @param[in] seenTokens Distinct emitted tokens.
/// @param[in] extraSeen Additional speculative draft tokens.
/// @return Deduplicated token ID vector.
/// @throws std::bad_alloc if vector allocation fails.
/// @satisfies REQ-024-04
[[nodiscard]] inline std::vector<std::uint32_t> collectUniqueSeenIds(
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen)
{
    std::vector<std::uint32_t> uniqueIds;
    uniqueIds.reserve(seenTokens.size() + extraSeen.size());
    for (const std::uint32_t id : seenTokens) {
        uniqueIds.push_back(id);
    }
    const std::size_t baseSize = seenTokens.size();
    for (const std::uint32_t id : extraSeen) {
        if (!seenTokens.contains(id) && (std::find(uniqueIds.begin() + static_cast<std::ptrdiff_t>(baseSize), uniqueIds.end(), id) == uniqueIds.end())) {
            uniqueIds.push_back(id);
        }
    }
    return uniqueIds;
}

/// @brief Trims trailing emitted text when any stop sequence appears in `accumulated`.
/// @param[in] stopSeqs Configured stop strings.
/// @param[in] accumulated Full accumulated completion text.
/// @param[in,out] emit Newly decoded text chunk to trim if matched.
/// @return `true` if a stop sequence matched.
/// @throws None (noexcept).
/// @satisfies REQ-024-07
[[nodiscard]] inline bool matchAndTrimStopSeq(
    const std::vector<std::string>& stopSeqs,
    std::string_view accumulated,
    std::string& emit) noexcept
{
    for (const std::string& stopSeq : stopSeqs) {
        if (stopSeq.empty()) {
            continue;
        }
        const std::size_t tailLen = emit.size() + stopSeq.size();
        const std::size_t start   = (accumulated.size() > tailLen) ? (accumulated.size() - tailLen) : 0U;
        const std::size_t found   = accumulated.find(stopSeq, start);
        if (found != std::string_view::npos) {
            const std::size_t trim = accumulated.size() - found;
            if (trim <= emit.size()) {
                emit.resize(emit.size() - trim);
            }
            return true;
        }
    }
    return false;
}

/// @brief Checks whether a token passes `firstByteMask` and `constraint->canFeed`.
/// @param[in] piece Decoded token text.
/// @param[in] firstByteMask 256-bit allowed first-byte mask.
/// @param[in] constraint Active JSON constraint.
/// @return `true` if allowed.
/// @throws None (noexcept).
/// @satisfies REQ-015-02
[[nodiscard]] inline bool tokenPassesConstraintMask(
    std::string_view piece,
    const std::array<std::uint64_t, 4>& firstByteMask,
    const json::JsonConstraint& constraint) noexcept
{
    if (piece.empty()) {
        return false;
    }
    const unsigned char first  = static_cast<unsigned char>(piece.front());
    const std::uint32_t firstU = static_cast<std::uint32_t>(first);
    return ((firstByteMask[firstU >> 6U] & (std::uint64_t { 1 } << (firstU & 63U))) != 0)
        && constraint.canFeed(piece);
}

/// @brief Returns `true` when every required `qwen35.*` metadata field is present (`REQ-009`).
/// @param[in] view Parsed GGUF v3 file view.
/// @return `true` if all required hyperparameters exist and `blockCount > nextn`.
/// @throws None (noexcept).
/// @satisfies REQ-024-08
[[nodiscard]] inline bool hasRequiredQwen35Meta(const gguf::FileView& view) noexcept
{
    const std::uint32_t nextn                 = view.getUInt32("qwen35.nextn_predict_layers").value_or(0U);
    const std::optional<std::uint32_t> blocks = view.getUInt32("qwen35.block_count");
    if (!blocks || (*blocks <= nextn)) {
        return false;
    }
    static constexpr std::array<const char*, 10> keys {
        "qwen35.embedding_length",
        "qwen35.feed_forward_length",
        "qwen35.attention.head_count",
        "qwen35.attention.head_count_kv",
        "qwen35.attention.key_length",
        "qwen35.ssm.conv_kernel",
        "qwen35.ssm.state_size",
        "qwen35.ssm.group_count",
        "qwen35.ssm.time_step_rank",
        "qwen35.ssm.inner_size",
    };
    return std::all_of(keys.begin(), keys.end(), [&view](const char* key) noexcept {
        return view.getUInt32(key).has_value();
    });
}

/// @brief Applies host repetition and presence penalties when not already applied on-device.
/// @param[in] val Raw logit value.
/// @param[in] repPenalty Multiplicative repetition penalty.
/// @param[in] presPenalty Additive presence penalty.
/// @param[in] applyRep Apply multiplicative repetition penalty when `true`.
/// @param[in] applyPres Apply additive presence penalty when `true`.
/// @return Penalised logit value.
/// @throws None (noexcept).
/// @satisfies REQ-024-04
[[nodiscard]] inline float applyHostLogitPenalty(
    float val,
    double repPenalty,
    double presPenalty,
    bool applyRep,
    bool applyPres) noexcept
{
    if (applyRep) {
        const float rep = static_cast<float>(repPenalty);
        val             = (val > 0.0F) ? (val / rep) : (val * rep);
    }
    if (applyPres) {
        val -= static_cast<float>(presPenalty);
    }
    return val;
}

/// @brief Checks whether a raw byte slice passes `constraint` flags and prefix mask.
/// @param[in] flags Vocab token flag bits (`1 = stop`, `2 = special`).
/// @param[in] piece Decoded token text.
/// @param[in] mask 256-bit allowed first-byte mask.
/// @param[in] canStop `true` when `constraint->isComplete()`.
/// @param[in] constraint Active JSON constraint.
/// @return `true` if allowed.
/// @throws None (noexcept).
/// @satisfies REQ-015-02
[[nodiscard]] inline bool hostTokenAllowed(
    std::uint8_t flags,
    std::string_view piece,
    const std::array<std::uint64_t, 4>& mask,
    bool canStop,
    const json::JsonConstraint& constraint) noexcept
{
    if ((flags & 1U) != 0) {
        return canStop;
    }
    return ((flags & 2U) == 0) && tokenPassesConstraintMask(piece, mask, constraint);
}

/// @brief Sorts candidate logits descending by `(logit, -id)`.
/// @tparam Candidate Struct containing `logit` and `id` members.
/// @param[in,out] cands Candidates to sort in place.
/// @param[in] keep Maximum candidates to retain (`0` keeps all).
/// @throws None (noexcept).
/// @satisfies REQ-024-03
template <typename Candidate>
inline void sortCandidatesDesc(std::vector<Candidate>& cands, std::size_t keep) noexcept
{
    const auto cmp = [](const Candidate& a, const Candidate& b) noexcept {
        return (a.logit > b.logit) || ((a.logit == b.logit) && (a.id < b.id));
    };
    if ((keep == 0) || (keep >= cands.size())) {
        std::sort(cands.begin(), cands.end(), cmp);
        return;
    }
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep), cands.end(), cmp);
    cands.resize(keep);
}

} // namespace herald::runner
