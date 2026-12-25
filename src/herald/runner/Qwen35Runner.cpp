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

namespace {

    /// @brief Builds a `500 Internal Server Error` `APIError` for runner failures.
    /// @param[in] message Human-readable diagnostic message.
    /// @param[in] code Short machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] herald::types::APIError runnerError(std::string message, std::string code = "model_execution_error")
    {
        return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Converts a `compute::ErrorCode` into a `500` `APIError`.
    /// @param[in] err Compute backend error code.
    /// @param[in] code Machine-readable error code.
    /// @return Populated `APIError`.
    /// @throws std::bad_alloc if string copying fails.
    [[nodiscard]] herald::types::APIError computeErr(compute::ErrorCode err, std::string code = "model_execution_error")
    {
        return runnerError(std::string(compute::describeError(err)), std::move(code));
    }

    /// @brief Returns whether `id` has already appeared in `seenTokens` or speculative `extraSeen` (`REQ-009`).
    /// @param[in] id Candidate token ID.
    /// @param[in] seenTokens Distinct tokens already emitted in the current completion.
    /// @param[in] extraSeen Additional speculative draft tokens preceding the current position.
    /// @return `true` if `id` is present in either set.
    /// @throws None (noexcept).
    [[nodiscard]] bool isSeenToken(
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
    [[nodiscard]] std::size_t prefixPackThreads(std::size_t elements) noexcept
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
    template <typename Fn>
    void parallelRange(std::size_t count, std::size_t numThreads, Fn&& fn)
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
    void packF16(std::span<const float> src, std::size_t numThreads, std::vector<std::byte>& outBytes)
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
    void packQ80(std::span<const float> src, std::size_t numThreads, std::vector<std::byte>& outBytes)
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
    void packQ40(std::span<const float> src, std::size_t numThreads, std::vector<std::byte>& outBytes)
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
    void packF32(std::span<const float> src, std::vector<std::byte>& outBytes)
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
    void packFloatBuffer(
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
    void unpackF16(std::span<const std::byte> bytes, std::size_t numThreads, std::vector<float>& dst) noexcept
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
    void unpackQ80(std::span<const std::byte> bytes, std::size_t numThreads, std::vector<float>& dst) noexcept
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
    void unpackQ40(std::span<const std::byte> bytes, std::size_t numThreads, std::vector<float>& dst) noexcept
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
    void unpackF32(std::size_t elementCount, std::span<const std::byte> bytes, std::vector<float>& dst) noexcept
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
    void unpackFloatBuffer(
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
    [[nodiscard]] bool isStrictPrefix(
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
    [[nodiscard]] std::uint64_t elapsedUsSince(std::chrono::steady_clock::time_point start) noexcept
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
    [[nodiscard]] std::uint32_t sampleFromDist(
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
    [[nodiscard]] double lookupProb(const std::vector<std::pair<std::uint32_t, double>>& dist, std::uint32_t id) noexcept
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
    [[nodiscard]] std::uint32_t resampleResidual(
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
    void applyMinPTruncation(double minP, std::vector<std::pair<std::uint32_t, double>>& distOut) noexcept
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
    void applyTopPTruncation(double topP, std::vector<std::pair<std::uint32_t, double>>& distOut) noexcept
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
    [[nodiscard]] bool isSupportedWeightType(gguf::TensorType type) noexcept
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
    [[nodiscard]] std::vector<std::uint32_t> collectUniqueSeenIds(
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
    [[nodiscard]] bool matchAndTrimStopSeq(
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
    [[nodiscard]] bool tokenPassesConstraintMask(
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
    [[nodiscard]] bool hasRequiredQwen35Meta(const gguf::FileView& view) noexcept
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
    [[nodiscard]] float applyHostLogitPenalty(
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
    [[nodiscard]] bool hostTokenAllowed(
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
    template <typename Candidate>
    void sortCandidatesDesc(std::vector<Candidate>& cands, std::size_t keep) noexcept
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

    /// @brief Dispatches one decoded event batch through `toolParser` (when active) and `onToken`.
    /// @param[in] tev Thinking parser event.
    /// @param[in] onToken Streaming callback.
    /// @param[in,out] toolParser Optional tool-call XML parser.
    /// @return `false` if downstream cancelled the stream.
    /// @throws std::bad_alloc if tool parser allocates.
    [[nodiscard]] bool emitOneEvent(
        const herald::types::TokenEvent& tev,
        const ModelRunner::TokenCallback& onToken,
        std::optional<herald::types::StreamingToolCallParser>& toolParser,
        bool& forwardedAny)
    {
        if (!tev.isReasoning && toolParser.has_value()) {
            for (const herald::types::TokenEvent& ev : toolParser->feed(tev.text)) {
                forwardedAny = true;
                if (!onToken(ev)) {
                    return false;
                }
            }
            return true;
        }
        forwardedAny = true;
        return onToken(tev);
    }

    /// @brief Checks whether a token piece is a preserved control tag.
    /// @param[in] raw Unfiltered decoded token text.
    /// @return `true` for `<think>`, `</think>`, `<tool_call>`, or `</tool_call>`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isControlTagPiece(std::string_view raw) noexcept
    {
        return (raw == "<think>") || (raw == "</think>") || (raw == "<tool_call>") || (raw == "</tool_call>");
    }

    /// @brief Clamps a prefill chunk length against the next checkpoint boundary (`REQ-009`).
    /// @param[in] offset Current token offset.
    /// @param[in] maxChunk Remaining tokens bounded by `maxPrefillBatch`.
    /// @param[in] nextCp Next checkpoint offset (`0` if none).
    /// @return Clamped chunk length.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t clampPrefillChunk(std::size_t offset, std::size_t maxChunk, std::size_t nextCp) noexcept
    {
        return ((nextCp > offset) && (offset + maxChunk > nextCp)) ? (nextCp - offset) : maxChunk;
    }

    /// @brief Decodes one token ID preserving `<think>` and `<tool_call>` control tags (`REQ-009`).
    /// @param[in] tok Active BPE tokenizer.
    /// @param[in] tokenId Token ID to decode.
    /// @return Decoded token text, or error string on failure.
    /// @throws std::bad_alloc if string allocation fails.
    [[nodiscard]] std::expected<std::string, std::string> decodeTokenPreservingTags(
        const tokenizer::BpeTokenizer& tok,
        std::uint32_t tokenId)
    {
        std::expected<std::string, tokenizer::ErrorCode> piece = tok.decodeToken(tokenId, true);
        if (!piece) {
            return std::unexpected(std::string(tokenizer::describeError(piece.error())));
        }
        if (piece->empty()) {
            const std::expected<std::string, tokenizer::ErrorCode> raw = tok.decodeToken(tokenId, false);
            if (raw.has_value() && isControlTagPiece(*raw)) {
                return *raw;
            }
        }
        return *piece;
    }

    /// @brief Returns `true` and marks cancellation flags when shutdown was requested (`REQ-014-03`).
    /// @param[in] flag Runner shutdown atomic flag.
    /// @param[out] cancelled Stream cancellation flag.
    /// @param[out] stopLoop Decode loop stop flag.
    /// @return `true` when caller should abort immediately.
    /// @throws None (noexcept).
    [[nodiscard]] bool checkLoopShutdown(
        const std::atomic<bool>& flag,
        bool& cancelled,
        bool& stopLoop) noexcept
    {
        if (!flag.load(std::memory_order_relaxed)) {
            return false;
        }
        cancelled = true;
        stopLoop  = true;
        return true;
    }

    /// @brief Computes bounded MTP draft count for the next verification cycle (`REQ-009`).
    /// @param[in] maxCtx Configured context window length.
    /// @param[in] pos Current KV cache position.
    /// @param[in] remGen Remaining generation budget (`>= 1`).
    /// @param[in] maxDrafts Configured draft ceiling.
    /// @return Draft count in `[0, maxDrafts]`.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t computeMtpDraftCount(
        std::size_t maxCtx,
        std::size_t pos,
        std::uint64_t remGen,
        std::size_t maxDrafts) noexcept
    {
        const std::size_t remCtx = (maxCtx > pos + 1U) ? (maxCtx - pos - 1U) : 0U;
        const std::size_t genLim = (remGen > 1U) ? static_cast<std::size_t>(remGen - 1U) : 0U;
        return std::min<std::size_t>(maxDrafts, std::min<std::size_t>(genLim, remCtx));
    }

    /// @brief Uploads raw prefix cache bytes when non-empty (`REQ-009`).
    /// @param[in,out] backend Compute backend owning `dst`.
    /// @param[in] bytes Raw serialized cache bytes.
    /// @param[in] dst Target backend buffer.
    /// @return `true` if empty or upload succeeds.
    /// @throws None (noexcept).
    [[nodiscard]] bool uploadRawPrefixBytes(
        compute::Backend& backend,
        const std::vector<std::byte>& bytes,
        compute::BufferId dst) noexcept
    {
        return bytes.empty() || backend.upload(dst, std::span<const std::byte>(bytes)).has_value();
    }

    /// @brief Unpacks and uploads a packed float prefix buffer when non-empty (`REQ-009`).
    /// @param[in,out] backend Compute backend owning `dst`.
    /// @param[in] elementCount Logical float element count.
    /// @param[in] bytes Packed source bytes.
    /// @param[in] precision Encoding format for `bytes`.
    /// @param[in,out] scratch Reusable host float staging vector.
    /// @param[in] dst Target backend buffer.
    /// @return `true` if empty or upload succeeds.
    /// @throws std::bad_alloc if `scratch` fails to grow.
    struct PrefixUnpackArgs {
        std::size_t elementCount { 0 };
        const std::vector<std::byte>* bytes { nullptr };
        herald::types::PrefixCachePrecision precision { herald::types::PrefixCachePrecision::F16 };
        std::vector<float>* scratch { nullptr };
    };

    [[nodiscard]] bool uploadPackedPrefixFloats(
        compute::Backend& backend,
        compute::BufferId dst,
        const PrefixUnpackArgs& args)
    {
        if ((args.elementCount == 0) || !(args.bytes != nullptr)) {
            return true;
        }
        unpackFloatBuffer(args.elementCount, *args.bytes, args.precision, *args.scratch);
        return backend.upload(dst, std::as_bytes(std::span(*args.scratch))).has_value();
    }

    /// @brief Resolves the norm buffer to fuse at the end of a prefill batch layer (`REQ-009`).
    /// @param[in] hasNextLayer `true` when another trunk layer follows.
    /// @param[in] needFinalNorm `true` when final logits or all norms are requested.
    /// @param[in] nextNorm Next layer's attention norm buffer.
    /// @param[in] outputNorm Model output norm buffer.
    /// @return Buffer handle to fuse, or `invalidBufferId`.
    /// @throws None (noexcept).
    [[nodiscard]] compute::BufferId resolveBatchNextNormId(
        bool hasNextLayer,
        bool needFinalNorm,
        compute::BufferId nextNorm,
        compute::BufferId outputNorm) noexcept
    {
        if (hasNextLayer) {
            return nextNorm;
        }
        return needFinalNorm ? outputNorm : compute::invalidBufferId;
    }

    /// @brief Computes the initial RMSNorm gate for a batch pass when layers exist (`REQ-009`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] normOut Destination normalized buffer.
    /// @param[in] xIn Embedded input buffer.
    /// @param[in] firstNorm Layer 0 norm weight, or `invalidBufferId` when no layers exist.
    /// @param[in] hidden Hidden dimension size.
    /// @param[in] batch Token batch size.
    /// @param[in] eps RMSNorm epsilon.
    /// @return `true` if no layers exist or RMSNorm succeeds.
    /// @throws None (noexcept).
    struct InitBatchNormArgs {
        compute::BufferId normOut { compute::invalidBufferId };
        compute::BufferId xIn { compute::invalidBufferId };
        compute::BufferId firstNorm { compute::invalidBufferId };
        std::uint32_t hidden { 0 };
        std::size_t batch { 0 };
    };

    [[nodiscard]] bool runInitBatchNorm(compute::Backend& backend, const InitBatchNormArgs& args, float eps) noexcept
    {
        if (args.firstNorm == compute::invalidBufferId) {
            return true;
        }
        return backend.rmsNormBatch({ args.normOut, args.xIn, args.firstNorm, args.hidden, args.batch, eps }).has_value();
    }

    /// @brief Computes the GPU logit filter margin for tier-1 sampling (`REQ-009`).
    /// @param[in] temperature Active sampling temperature.
    /// @param[in] presencePenalty Active presence penalty.
    /// @param[in] isGreedy `true` for greedy decoding.
    /// @param[in] hasPenalty `true` when presence penalty is active.
    /// @param[in] hasConstraint `true` when JSON constraint filtering is active.
    /// @return Logit delta margin below argmax.
    /// @throws None (noexcept).
    [[nodiscard]] float computeTier1FilterMargin(
        double temperature,
        double presencePenalty,
        bool isGreedy,
        bool hasPenalty,
        bool hasConstraint) noexcept
    {
        const float tempMargin = isGreedy ? 0.0F : (16.0F * static_cast<float>(temperature));
        const float penMargin  = hasPenalty ? (static_cast<float>(std::abs(presencePenalty)) + 1e-3F) : 0.0F;
        const float total      = tempMargin + penMargin;
        return hasConstraint ? std::max(total, 16.0F) : total;
    }

    /// @brief Downloads filtered candidate value and ID arrays from the backend (`REQ-009`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] valsBuf Device values buffer.
    /// @param[in] idsBuf Device IDs buffer.
    /// @param[in] count Number of elements to download.
    /// @param[out] vals Destination float span.
    /// @param[out] ids Destination ID span.
    /// @return `true` when both downloads succeed.
    /// @throws None (noexcept).
    [[nodiscard]] bool downloadFilteredPair(
        compute::Backend& backend,
        std::pair<compute::BufferId, compute::BufferId> bufs,
        std::span<float> vals,
        std::span<std::uint32_t> ids) noexcept
    {
        return backend.download(bufs.first, std::as_writable_bytes(vals)).has_value()
            && backend.download(bufs.second, std::as_writable_bytes(ids)).has_value();
    }

    /// @brief Picks the fallback token ID when constrained host filtering yields zero candidates (`REQ-009`).
    /// @param[in] logits Full vocabulary logit vector.
    /// @param[in] canStop `true` if the active constraint permits EOS.
    /// @param[in] eosId Optional EOS token ID.
    /// @return Selected fallback token ID.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint32_t pickEmptyVocabFallback(
        const std::vector<float>& logits,
        bool canStop,
        std::optional<std::uint32_t> eosId) noexcept
    {
        if (canStop && eosId.has_value()) {
            return *eosId;
        }
        return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    /// @brief Computes whether tier-1 filtered sampling is eligible (`REQ-009`).
    /// @param[in] hasRepPenalty `true` when repetition penalty is active.
    /// @param[in] penaltiesApplied `true` when penalties were applied on-device.
    /// @param[in] topK Optional top-K limit.
    /// @return `true` when tier-1 filtering may run.
    /// @throws None (noexcept).
    [[nodiscard]] bool canRunFilteredTier1(bool hasRepPenalty, bool penaltiesApplied, std::optional<std::size_t> topK) noexcept
    {
        if (hasRepPenalty && !penaltiesApplied) {
            return false;
        }
        return topK.value_or(0U) <= 512U;
    }

    /// @brief Checks whether a greedy or sampling loop still has remaining token budget (`REQ-009`).
    /// @param[in] stopLoop Loop termination flag.
    /// @param[in] completionTokens Tokens generated so far.
    /// @param[in] maxGen Maximum tokens allowed.
    /// @return `true` when another token may be emitted.
    /// @throws None (noexcept).
    [[nodiscard]] bool hasEmitBudget(bool stopLoop, std::uint64_t completionTokens, std::uint64_t maxGen) noexcept
    {
        return !stopLoop && (completionTokens < maxGen);
    }

    /// @brief Computes the remaining draftless speculation count for the current step (`REQ-009`).
    /// @param[in] maxContext Maximum context window.
    /// @param[in] pos Current KV position.
    /// @param[in] maxGen Maximum tokens allowed.
    /// @param[in] completionTokens Tokens emitted so far.
    /// @param[in] specK Configured speculation window size.
    /// @return Clamped draft request count.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t computeSpecDraftRequest(
        std::size_t maxContext,
        std::size_t pos,
        std::uint64_t maxGen,
        std::uint64_t completionTokens,
        std::size_t specK) noexcept
    {
        const std::size_t remCtx    = (maxContext > pos + 1) ? (maxContext - pos - 1) : 0;
        const std::size_t remGen    = (maxGen > completionTokens + 1) ? static_cast<std::size_t>(maxGen - completionTokens - 1) : 0;
        const std::size_t maxDrafts = (specK > 1) ? (specK - 1) : 0;
        return std::min(maxDrafts, std::min(remGen, remCtx));
    }

    /// @brief Feeds post-thinking events into a JSON grammar constraint (`REQ-009`).
    /// @param[in,out] constraint Optional active grammar constraint.
    /// @param[in,out] active Whether constraint feeding is active.
    /// @param[in] thinkingEnded Whether `</think>` has been observed.
    /// @param[in] rawPiece Raw decoded token text.
    /// @param[in] events Emitted thinking parser events.
    /// @throws std::bad_alloc if constraint buffers grow.
    void feedJsonConstraintEvents(
        std::optional<json::JsonConstraint>& constraint,
        bool& active,
        bool thinkingEnded,
        std::string_view rawPiece,
        const std::vector<herald::types::TokenEvent>& events)
    {
        if (!constraint) {
            return;
        }
        if (active) {
            (void)constraint->feed(rawPiece);
            return;
        }
        if (!thinkingEnded) {
            return;
        }
        active = true;
        for (const herald::types::TokenEvent& tev : events) {
            if (!tev.isReasoning && !tev.text.empty()) {
                (void)constraint->feed(tev.text);
            }
        }
    }

    /// @brief Selected decode loop strategy for `generateStreaming` (`REQ-009`).
    enum class DecodeMode : std::uint8_t {
        Standard,
        Mtp,
        Draftless
    };

    /// @brief Chooses the decode strategy from runner and request state (`REQ-009`).
    /// @param[in] mtpLoaded `true` when MTP head weights are loaded.
    /// @param[in] hasConstraint `true` when JSON constraint decoding is active.
    /// @param[in] maxGen Maximum generation length.
    /// @param[in] draftlessEnabled `true` when draftless speculation is enabled for this request.
    /// @return Selected `DecodeMode`.
    /// @throws None (noexcept).
    [[nodiscard]] DecodeMode selectDecodeMode(bool mtpLoaded, bool hasConstraint, std::uint64_t maxGen, bool draftlessEnabled) noexcept
    {
        if (mtpLoaded && !hasConstraint && (maxGen > 0)) {
            return DecodeMode::Mtp;
        }
        if (draftlessEnabled && (maxGen > 1)) {
            return DecodeMode::Draftless;
        }
        return DecodeMode::Standard;
    }

    /// @brief Returns `a` when `cond` is `true`, otherwise `b` (`REQ-009`).
    /// @param[in] cond Selection predicate.
    /// @param[in] a Value when `true`.
    /// @param[in] b Value when `false`.
    /// @return Selected `BufferId`.
    /// @throws None (noexcept).
    [[nodiscard]] compute::BufferId pickBufferId(bool cond, compute::BufferId a, compute::BufferId b) noexcept
    {
        return cond ? a : b;
    }

    /// @brief Returns `true` when either boolean flag is set (`REQ-009`).
    /// @param[in] a First flag.
    /// @param[in] b Second flag.
    /// @return Logical disjunction.
    /// @throws None (noexcept).
    [[nodiscard]] bool eitherFlag(bool a, bool b) noexcept
    {
        return a || b;
    }

    /// @brief Precomputed constraint mask state for host-side vocabulary filtering (`REQ-009`).
    struct HostConstraintState {
        std::array<std::uint64_t, 4> mask { }; ///< Allowed first-byte bitmask.
        bool canStop { false }; ///< `true` when the constraint accepts completion.
    };

    /// @brief Builds `HostConstraintState` from an optional constraint pointer (`REQ-009`).
    /// @param[in] constraint Optional JSON grammar constraint.
    /// @return Populated `HostConstraintState`.
    /// @throws None (noexcept).
    [[nodiscard]] HostConstraintState buildHostConstraintState(const json::JsonConstraint* constraint) noexcept
    {
        if (!(constraint != nullptr)) {
            return HostConstraintState { };
        }
        return HostConstraintState { .mask = constraint->allowedFirstBytes(), .canStop = constraint->isComplete() };
    }

    /// @brief Returns `true` when host-side logit penalties must be applied (`REQ-009`).
    /// @param[in] penaltiesApplied `true` if penalties already ran on-device.
    /// @param[in] hasRepPenalty `true` when repetition penalty is active.
    /// @param[in] hasPenalty `true` when presence penalty is active.
    /// @return `true` when host penalty application is required.
    /// @throws None (noexcept).
    [[nodiscard]] bool needsHostPenalty(bool penaltiesApplied, bool hasRepPenalty, bool hasPenalty) noexcept
    {
        return !penaltiesApplied && (hasRepPenalty || hasPenalty);
    }

    /// @brief Derived sampling flags and candidate cap for `extractPenalizedCandidates` (`REQ-009`).
    struct CandidateQueryFlags {
        std::size_t targetCap { 1 }; ///< Maximum retained candidates.
        bool hasPenalty { false }; ///< Presence penalty active.
        bool hasRepPenalty { false }; ///< Repetition penalty active.
        bool isGreedy { true }; ///< Greedy decoding active.
    };

    /// @brief Computes derived candidate query flags from request parameters (`REQ-009`).
    /// @param[in] temperature Request temperature.
    /// @param[in] presencePenalty Request presence penalty.
    /// @param[in] repetitionPenalty Request repetition penalty.
    /// @param[in] topK Optional top-K limit.
    /// @param[in] hasAnySeen `true` when seen token history is non-empty.
    /// @param[in] vocabSize Model vocabulary size.
    /// @return Populated `CandidateQueryFlags`.
    /// @throws None (noexcept).
    struct RawPenaltyConfig {
        double temperature { 0.0 };
        double presencePenalty { 0.0 };
        double repetitionPenalty { 1.0 };
        std::optional<std::size_t> topK { std::nullopt };
    };

    [[nodiscard]] CandidateQueryFlags buildCandidateQueryFlags(
        const RawPenaltyConfig& raw,
        bool hasAnySeen,
        std::size_t vocabSize) noexcept
    {
        const bool isGreedy         = (raw.temperature <= 1e-6);
        const std::size_t targetCap = isGreedy ? 1U : std::min<std::size_t>(vocabSize, raw.topK.value_or(256U));
        return CandidateQueryFlags {
            .targetCap     = targetCap,
            .hasPenalty    = hasAnySeen && (std::abs(raw.presencePenalty) > 1e-6),
            .hasRepPenalty = hasAnySeen && (std::abs(raw.repetitionPenalty - 1.0) > 1e-6),
            .isGreedy      = isGreedy
        };
    }

    /// @brief Checks whether a verify step matches the draft proposal (`REQ-009`).
    /// @param[in] step Current verify index.
    /// @param[in] draftCount Number of draft tokens.
    /// @param[in] sampledId Verified target token ID.
    /// @param[in] proposal Draft token sequence.
    /// @return `true` when this draft token is accepted.
    /// @throws None (noexcept).
    [[nodiscard]] bool isVerifiedDraftMatch(
        std::size_t step,
        std::size_t draftCount,
        std::uint32_t sampledId,
        const std::vector<std::uint32_t>& proposal) noexcept
    {
        return (step < draftCount) && (sampledId == proposal[step]);
    }

    /// @brief Checks whether the draftless loop can execute another step (`REQ-009`).
    /// @param[in] stopLoop Loop termination flag.
    /// @param[in] completionTokens Tokens emitted so far.
    /// @param[in] maxGen Maximum generation length.
    /// @param[in] pos Current KV position.
    /// @param[in] maxContext Context window limit.
    /// @return `true` when another step is permitted.
    /// @throws None (noexcept).
    [[nodiscard]] bool canRunLoopStep(
        bool stopLoop,
        std::uint64_t completionTokens,
        std::uint64_t maxGen,
        std::size_t pos,
        std::size_t maxContext) noexcept
    {
        return !stopLoop && (completionTokens < maxGen) && (pos < maxContext);
    }

    /// @brief Proposes draftless tokens only when `kReq > 0` (`REQ-009`).
    /// @param[in,out] proposer Active n-gram proposer.
    /// @param[in] kReq Requested draft count.
    /// @return Proposed token vector (empty if `kReq == 0`).
    /// @throws std::bad_alloc if vector growth fails.
    [[nodiscard]] std::vector<std::uint32_t> proposeIfPositive(speculative::NgramProposer& proposer, std::size_t kReq)
    {
        return (kReq > 0) ? proposer.propose(kReq) : std::vector<std::uint32_t> { };
    }

    /// @brief Copies pending MTP hidden states to `dst` when tokens remain (`REQ-009`).
    /// @param[in,out] backend Compute backend.
    /// @param[in] hasPending `true` when `pendingTokens` is non-empty.
    /// @param[in] dst Destination buffer.
    /// @param[in] src Source buffer.
    /// @param[in] bytes Byte count to copy.
    /// @return `true` when skipped or copy succeeds.
    /// @throws None (noexcept).
    [[nodiscard]] bool syncMtpHiddenIfPending(
        compute::Backend& backend,
        bool hasPending,
        compute::BufferId dst,
        compute::BufferId src,
        std::size_t bytes) noexcept
    {
        return !hasPending || backend.copyBuffer(dst, src, bytes).has_value();
    }

    /// @brief Updates draftless speculation counters after verification (`REQ-009`, `REQ-018-04`).
    /// @param[in] prev Previous stats record.
    /// @param[in,out] proposer N-gram proposer receiving acceptance feedback.
    /// @param[in] proposed Count of proposed drafts.
    /// @param[in] accepted Count of accepted drafts.
    /// @return Pair of updated stats record and examined draft count.
    /// @throws None (noexcept).
    [[nodiscard]] std::pair<speculative::ProposerStats, std::size_t> recordProposerStats(
        const speculative::ProposerStats& prev,
        speculative::NgramProposer& proposer,
        std::size_t proposed,
        std::size_t accepted) noexcept
    {
        const std::size_t examined = std::min(accepted + 1, proposed);
        proposer.recordAccept(accepted, examined);
        speculative::ProposerStats next = prev;
        next.proposed += proposed;
        next.accepted += accepted;
        next.examined += examined;
        return { next, examined };
    }

    /// @brief Filters `items` in-place keeping at most `cap` items satisfying `pred` (`REQ-009`).
    /// @tparam T Element type.
    /// @tparam Pred Callable accepting `const T&` and returning `bool`.
    /// @param[in,out] items Candidate vector to filter in-place.
    /// @param[in] cap Maximum items to keep.
    /// @param[in] pred Acceptance predicate.
    /// @return `true` if at least one item remains.
    /// @throws None (noexcept if `pred` does not throw).
    template <typename T, typename Pred>
    [[nodiscard]] bool filterVectorInPlace(std::vector<T>& items, std::size_t cap, Pred&& pred) noexcept
    {
        std::size_t writeIdx = 0;
        for (std::size_t readIdx = 0; (readIdx < items.size()) && (writeIdx < cap); ++readIdx) {
            if (pred(items[readIdx])) {
                items[writeIdx++] = items[readIdx];
            }
        }
        items.resize(writeIdx);
        return writeIdx > 0;
    }

    /// @brief Returns `true` when either seen token container is non-empty (`REQ-009`).
    /// @param[in] seenTokens Distinct emitted token set.
    /// @param[in] extraSeen Extra draft token IDs.
    /// @return Logical disjunction of non-emptiness.
    /// @throws None (noexcept).
    [[nodiscard]] bool hasAnySeenToken(
        const std::unordered_set<std::uint32_t>& seenTokens,
        std::span<const std::uint32_t> extraSeen) noexcept
    {
        return !seenTokens.empty() || !extraSeen.empty();
    }

    /// @brief Returns `true` when device-side penalty kernels should run (`REQ-009`).
    /// @param[in] hasConstraint `true` when JSON constraint decoding is active.
    /// @param[in] hasPenalty `true` when presence penalty is active.
    /// @param[in] hasRepPenalty `true` when repetition penalty is active.
    /// @return `true` when unconstrained penalties are requested.
    /// @throws None (noexcept).
    [[nodiscard]] bool shouldApplyDevicePenalties(bool hasConstraint, bool hasPenalty, bool hasRepPenalty) noexcept
    {
        return !hasConstraint && (hasPenalty || hasRepPenalty);
    }

    /// @brief Packs `[t0, proposal...]` into a fixed verification token buffer (`REQ-009`).
    /// @tparam N Maximum buffer size.
    /// @param[in] t0 Root verified token ID.
    /// @param[in] proposal Proposed draft tokens.
    /// @return Populated fixed-size array.
    /// @throws None (noexcept).
    template <std::size_t N>
    [[nodiscard]] std::array<std::uint32_t, N> buildVerifyTokenArray(
        std::uint32_t t0,
        const std::vector<std::uint32_t>& proposal) noexcept
    {
        std::array<std::uint32_t, N> verifyIds { };
        verifyIds[0] = t0;
        std::copy_n(proposal.data(), proposal.size(), verifyIds.data() + 1);
        return verifyIds;
    }

    /// @brief Observes accepted draft tokens into the proposer when non-zero (`REQ-009`).
    /// @param[in,out] proposer Active n-gram proposer.
    /// @param[in] proposal Draft token sequence.
    /// @param[in] accepted Count of accepted tokens.
    /// @throws None (noexcept).
    void observeAcceptedDrafts(
        speculative::NgramProposer& proposer,
        const std::vector<std::uint32_t>& proposal,
        std::size_t accepted) noexcept
    {
        if (accepted > 0) {
            proposer.observe(std::span<const std::uint32_t>(proposal.data(), accepted));
        }
    }

    /// @brief Returns `true` when a prompt token length falls outside the context window (`REQ-009`).
    /// @param[in] promptSize Prompt token count.
    /// @param[in] maxContext Configured context window size.
    /// @return `true` when the prompt is empty or meets/exceeds `maxContext`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isPromptLengthInvalid(std::size_t promptSize, std::size_t maxContext) noexcept
    {
        return (promptSize == 0) || (promptSize >= maxContext);
    }

} // namespace

Qwen35ModelRunner::Qwen35ModelRunner(PassKey key, std::shared_ptr<compute::Backend> backend, Qwen35RunnerOptions options)
    : m_backend { std::move(backend) }
    , m_options { options }
    , m_admission { options.maxConcurrent, options.maxQueued, options.queueTimeoutMs }
{
    (void)key;
}

void Qwen35ModelRunner::releaseBuffers() noexcept
{
    if (!m_backend) {
        return;
    }
    releaseComputeBuffer(*m_backend, m_bufSeenTokens);
    for (compute::BufferId& id : m_ownedBuffers) {
        releaseComputeBuffer(*m_backend, id);
    }
    this->m_ownedBuffers.clear();
}

Qwen35ModelRunner::~Qwen35ModelRunner() noexcept
{
    m_admission.shutdown();
    releaseBuffers();
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::initializeFromFile(std::string_view path)
{
    std::expected<gguf::MappedFile, gguf::ErrorCode> mapped = gguf::MappedFile::openReadOnly(path);
    if (!mapped) {
        return std::unexpected(runnerError(std::string(gguf::describeError(mapped.error())), "model_load_failed"));
    }
    m_mappedFile = std::move(*mapped);
    return this->initialize(m_mappedFile->bytes());
}

std::expected<compute::BufferId, herald::types::APIError> Qwen35ModelRunner::allocTracked(std::size_t byteSize)
{
    const std::expected<compute::BufferId, compute::ErrorCode> id = this->m_backend->allocate(byteSize);
    if (!id) {
        return std::unexpected(computeErr(id.error(), "backend_alloc_failed"));
    }
    m_ownedBuffers.push_back(*id);
    return *id;
}

bool Qwen35ModelRunner::allocF32(std::size_t count, compute::BufferId& dst)
{
    const std::expected<compute::BufferId, herald::types::APIError> id = allocTracked(count * sizeof(float));
    if (!id) {
        return false;
    }
    dst.value = id->value;
    return true;
}

std::expected<Qwen35ModelRunner::WeightTensor, herald::types::APIError> Qwen35ModelRunner::uploadWeight(
    std::string_view name,
    std::size_t expectedRows,
    std::size_t expectedCols)
{
    const gguf::TensorInfo* const info = m_ggufView->findTensor(name);
    if (!(info != nullptr)) {
        return std::unexpected(runnerError("Missing required tensor: " + std::string(name), "missing_tensor"));
    }
    if (!isSupportedWeightType(info->type)) {
        return std::unexpected(runnerError("Unsupported tensor format for: " + std::string(name), "unsupported_tensor_type"));
    }
    if (info->elementCount() != expectedRows * expectedCols) {
        return std::unexpected(runnerError("Unexpected tensor shape for: " + std::string(name), "invalid_tensor_shape"));
    }
    const std::span<const std::byte> bytes                             = m_ggufView->tensorData(*info);
    const std::expected<compute::BufferId, herald::types::APIError> id = this->allocTracked(bytes.size());
    if (!id) {
        return std::unexpected(id.error());
    }
    const std::expected<void, compute::ErrorCode> up = m_backend->upload(*id, bytes);
    if (!up) {
        return std::unexpected(computeErr(up.error(), "backend_upload_failed"));
    }
    return WeightTensor { .id = *id, .type = info->type, .rows = expectedRows, .cols = expectedCols };
}

bool Qwen35ModelRunner::validateKvCacheType() const noexcept
{
    const std::size_t kvDim      = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const std::size_t kvRowBytes = compute::kvCacheRowBytes(m_options.kvCacheType, kvDim);
    const bool quantized         = ((m_options.kvCacheType == compute::KvCacheType::Q8_0) || (m_options.kvCacheType == compute::KvCacheType::Q4_0));
    return (kvRowBytes != 0) && (!quantized || ((m_config.headDim % 32) == 0));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::embeddingLookup(
    compute::BufferId dst,
    std::uint32_t tokenId) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (m_tokenEmbd.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->embeddingLookupF32(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->embeddingLookupQ4K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->embeddingLookupQ5K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->embeddingLookupQ6K(dst, m_tokenEmbd.id, tokenId, m_tokenEmbd.rows, m_tokenEmbd.cols);
        break;
    default:
        return std::unexpected(runnerError("Unsupported embedding format", "unsupported_embedding"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "embedding_lookup_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::embeddingLookupBatch(
    compute::BufferId dst,
    compute::BufferId tokenIds,
    std::size_t batch) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (m_tokenEmbd.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->embeddingLookupBatchF32({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->embeddingLookupBatchQ4K({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->embeddingLookupBatchQ5K({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->embeddingLookupBatchQ6K({ dst, m_tokenEmbd.id, tokenIds, m_tokenEmbd.rows, m_tokenEmbd.cols, batch });
        break;
    default:
        return std::unexpected(runnerError("Unsupported embedding format", "unsupported_embedding"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "embedding_batch_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::matVec(
    compute::BufferId dst,
    const WeightTensor& w,
    compute::BufferId vec) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (w.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->matVecF32(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->matVecQ4K(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->matVecQ5K(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->matVecQ6K(dst, w.id, vec, w.rows, w.cols);
        break;
    case gguf::TensorType::Q8_0:
        res = m_backend->matVecQ80(dst, w.id, vec, w.rows, w.cols);
        break;
    default:
        return std::unexpected(runnerError("Unsupported weight format", "unsupported_weight"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "matvec_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::matMat(
    compute::BufferId dst,
    const WeightTensor& w,
    compute::BufferId mat,
    std::size_t batch) noexcept
{
    std::expected<void, compute::ErrorCode> res { };
    switch (w.type) {
    case gguf::TensorType::F32:
        res = this->m_backend->matMatF32({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q4_K:
        res = m_backend->matMatQ4K({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q5_K:
        res = m_backend->matMatQ5K({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q6_K:
        res = m_backend->matMatQ6K({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    case gguf::TensorType::Q8_0:
        res = m_backend->matMatQ80({ dst, w.id, mat, w.rows, w.cols, batch });
        break;
    default:
        return std::unexpected(runnerError("Unsupported weight format", "unsupported_weight"));
    }
    return res ? std::expected<void, herald::types::APIError> { } : std::unexpected(computeErr(res.error(), "matmat_failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::parseModelConfig()
{
    if (!hasRequiredQwen35Meta(*m_ggufView)) {
        return std::unexpected(runnerError("Missing required qwen35.* hyperparameters in GGUF metadata", "missing_hparams"));
    }
    const std::uint32_t nextn   = m_ggufView->getUInt32("qwen35.nextn_predict_layers").value_or(0U);
    const std::uint32_t headDim = *m_ggufView->getUInt32("qwen35.attention.key_length");
    this->m_config              = Qwen35Config {
        .numLayers        = *m_ggufView->getUInt32("qwen35.block_count") - nextn,
        .numMtpLayers     = nextn,
        .hiddenDim        = *m_ggufView->getUInt32("qwen35.embedding_length"),
        .ffnDim           = *m_ggufView->getUInt32("qwen35.feed_forward_length"),
        .numQHeads        = *m_ggufView->getUInt32("qwen35.attention.head_count"),
        .numKVHeads       = *m_ggufView->getUInt32("qwen35.attention.head_count_kv"),
        .headDim          = headDim,
        .ropeDim          = m_ggufView->getUInt32("qwen35.rope.dimension_count").value_or(headDim),
        .ropeFreqBase     = m_ggufView->getFloat32("qwen35.rope.freq_base").value_or(10000000.0F),
        .rmsEps           = m_ggufView->getFloat32("qwen35.attention.layer_norm_rms_epsilon").value_or(1e-6F),
        .fullAttnInterval = m_ggufView->getUInt32("qwen35.full_attention_interval").value_or(4U),
        .ssmConvKernel    = *m_ggufView->getUInt32("qwen35.ssm.conv_kernel"),
        .ssmStateSize     = *m_ggufView->getUInt32("qwen35.ssm.state_size"),
        .ssmGroupCount    = *m_ggufView->getUInt32("qwen35.ssm.group_count"),
        .ssmTimeStepRank  = *m_ggufView->getUInt32("qwen35.ssm.time_step_rank"),
        .ssmInnerSize     = *m_ggufView->getUInt32("qwen35.ssm.inner_size"),
        .vocabSize        = static_cast<std::uint32_t>(m_tokenizer->vocabSize()),
        .contextLength    = m_ggufView->getUInt32("qwen35.context_length").value_or(0U)
    };
    if ((m_options.maxContextTokens == 0) || ((m_config.contextLength > 0) && (m_options.maxContextTokens > m_config.contextLength))) {
        return std::unexpected(runnerError("Requested maxContextTokens exceeds model context_length", "invalid_context_length"));
    }
    if (((m_config.ssmTimeStepRank % m_config.ssmGroupCount) != 0) || ((m_config.numQHeads % m_config.numKVHeads) != 0)) {
        return std::unexpected(runnerError("Invalid head divisibility in qwen35 metadata", "invalid_hparams"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadHeaderWeights()
{
    const std::expected<WeightTensor, herald::types::APIError> outNorm = this->uploadWeight("output_norm.weight", m_config.hiddenDim, 1);
    if (!outNorm) {
        return std::unexpected(outNorm.error());
    }
    m_outputNorm                                                      = *outNorm;
    const bool hasSeparateOutput                                      = (m_ggufView->findTensor("output.weight") != nullptr);
    const std::string_view headName                                   = hasSeparateOutput ? "output.weight" : "token_embd.weight";
    const std::expected<WeightTensor, herald::types::APIError> lmHead = uploadWeight(headName, m_config.vocabSize, m_config.hiddenDim);
    if (!lmHead) {
        return std::unexpected(lmHead.error());
    }
    m_lmHead = *lmHead;
    if (!hasSeparateOutput) {
        m_tokenEmbd = m_lmHead;
        return { };
    }
    const std::expected<WeightTensor, herald::types::APIError> embd = uploadWeight("token_embd.weight", m_config.vocabSize, m_config.hiddenDim);
    if (!embd) {
        return std::unexpected(embd.error());
    }
    m_tokenEmbd = *embd;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadRecurrentLayer(
    const std::string& prefix,
    const LayerDims& dims,
    LayerData& layer)
{
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 9> recSpecs { {
        { "attn_qkv.weight", dims.convDim, m_config.hiddenDim, &layer.attnQkv },
        { "attn_gate.weight", dims.valDim, m_config.hiddenDim, &layer.attnGate },
        { "ssm_alpha.weight", m_config.ssmTimeStepRank, m_config.hiddenDim, &layer.ssmAlpha },
        { "ssm_beta.weight", m_config.ssmTimeStepRank, m_config.hiddenDim, &layer.ssmBeta },
        { "ssm_conv1d.weight", dims.convDim, m_config.ssmConvKernel, &layer.ssmConv1d },
        { "ssm_dt.bias", m_config.ssmTimeStepRank, 1, &layer.ssmDtBias },
        { "ssm_a", m_config.ssmTimeStepRank, 1, &layer.ssmA },
        { "ssm_norm.weight", m_config.ssmStateSize, 1, &layer.ssmNorm },
        { "ssm_out.weight", m_config.hiddenDim, dims.valDim, &layer.ssmOut },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : recSpecs) {
        const std::expected<WeightTensor, herald::types::APIError> w = this->uploadWeight(prefix + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::size_t convBytes                                          = dims.convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t stateBytes                                         = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    const std::expected<compute::BufferId, herald::types::APIError> csId = allocTracked(convBytes);
    const std::expected<compute::BufferId, herald::types::APIError> stId = allocTracked(stateBytes);
    if (!csId || !stId) {
        return std::unexpected(runnerError("Failed to allocate DeltaNet state for " + prefix, "state_alloc_failed"));
    }
    layer.convState = *csId;
    layer.ssmState  = *stId;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadAttentionLayer(
    const std::string& prefix,
    const LayerDims& dims,
    LayerData& layer)
{
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 6> attnSpecs { {
        { "attn_q.weight", dims.qFullDim, m_config.hiddenDim, &layer.attnQ },
        { "attn_k.weight", dims.kvDim, m_config.hiddenDim, &layer.attnK },
        { "attn_v.weight", dims.kvDim, m_config.hiddenDim, &layer.attnV },
        { "attn_q_norm.weight", m_config.headDim, 1, &layer.attnQNorm },
        { "attn_k_norm.weight", m_config.headDim, 1, &layer.attnKNorm },
        { "attn_output.weight", m_config.hiddenDim, dims.qDim, &layer.attnOutput },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : attnSpecs) {
        const std::expected<WeightTensor, herald::types::APIError> w = this->uploadWeight(prefix + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::expected<compute::BufferId, herald::types::APIError> kc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    const std::expected<compute::BufferId, herald::types::APIError> vc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    if (!kc || !vc) {
        return std::unexpected(runnerError("Failed to allocate KV cache for " + prefix, "kv_alloc_failed"));
    }
    layer.kCache = *kc;
    layer.vCache = *vc;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadSingleLayer(std::uint32_t layerIdx, const LayerDims& dims)
{
    LayerData layer;
    const std::string prefix = "blk." + std::to_string(layerIdx) + ".";
    layer.isRecurrent        = ((layerIdx + 1) % m_config.fullAttnInterval) != 0;
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 5> commonSpecs { {
        { "attn_norm.weight", m_config.hiddenDim, 1, &layer.attnNorm },
        { "post_attention_norm.weight", m_config.hiddenDim, 1, &layer.postAttnNorm },
        { "ffn_gate.weight", m_config.ffnDim, m_config.hiddenDim, &layer.ffnGate },
        { "ffn_up.weight", m_config.ffnDim, m_config.hiddenDim, &layer.ffnUp },
        { "ffn_down.weight", m_config.hiddenDim, m_config.ffnDim, &layer.ffnDown },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : commonSpecs) {
        const std::expected<WeightTensor, herald::types::APIError> w = uploadWeight(prefix + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
        ? loadRecurrentLayer(prefix, dims, layer)
        : loadAttentionLayer(prefix, dims, layer);
    if (!sub) {
        return std::unexpected(sub.error());
    }
    m_layers.push_back(std::move(layer));
    return { };
}

bool Qwen35ModelRunner::allocateBatchScratch(const LayerDims& dims)
{
    const std::array<std::pair<compute::BufferId*, std::size_t>, 22> specs { {
        { &m_bufTokenIds, maxPrefillBatch },
        { &m_bufBX, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufBNorm, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufBProj, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufBFfnGate, maxPrefillBatch * m_config.ffnDim },
        { &m_bufBFfnUp, maxPrefillBatch * m_config.ffnDim },
        { &m_bufBQkv, maxPrefillBatch * dims.convDim },
        { &m_bufBConvOut, maxPrefillBatch * dims.convDim },
        { &m_bufBZGate, maxPrefillBatch * dims.valDim },
        { &m_bufBAlpha, maxPrefillBatch * m_config.ssmTimeStepRank },
        { &m_bufBBeta, maxPrefillBatch * m_config.ssmTimeStepRank },
        { &m_bufBDecay, maxPrefillBatch * m_config.ssmTimeStepRank },
        { &m_bufBGdnQ, maxPrefillBatch * dims.valDim },
        { &m_bufBGdnK, maxPrefillBatch * dims.valDim },
        { &m_bufBGdnV, maxPrefillBatch * dims.valDim },
        { &m_bufBGdnOut, maxPrefillBatch * dims.valDim },
        { &m_bufBQFull, maxPrefillBatch * dims.qFullDim },
        { &m_bufBQ, maxPrefillBatch * dims.qDim },
        { &m_bufBQGate, maxPrefillBatch * dims.qDim },
        { &m_bufBK, maxPrefillBatch * dims.kvDim },
        { &m_bufBV, maxPrefillBatch * dims.kvDim },
        { &m_bufBAttnOut, maxPrefillBatch * dims.qDim },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : specs) {
        if (!this->allocF32(s.second, *s.first)) {
            return false;
        }
    }
    return true;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::allocateScratchBuffers(const LayerDims& dims)
{
    const std::array<std::pair<compute::BufferId*, std::size_t>, 27> specs { {
        { &m_bufX, m_config.hiddenDim },
        { &m_bufNorm, m_config.hiddenDim },
        { &m_bufProj, m_config.hiddenDim },
        { &m_bufFfnGate, m_config.ffnDim },
        { &m_bufFfnUp, m_config.ffnDim },
        { &m_bufQkv, dims.convDim },
        { &m_bufConvOut, dims.convDim },
        { &m_bufZGate, dims.valDim },
        { &m_bufAlpha, m_config.ssmTimeStepRank },
        { &m_bufBeta, m_config.ssmTimeStepRank },
        { &m_bufDecay, m_config.ssmTimeStepRank },
        { &m_bufGdnQ, dims.valDim },
        { &m_bufGdnK, dims.valDim },
        { &m_bufGdnV, dims.valDim },
        { &m_bufGdnOut, dims.valDim },
        { &m_bufQFull, dims.qFullDim },
        { &m_bufQ, dims.qDim },
        { &m_bufQGate, dims.qDim },
        { &m_bufK, dims.kvDim },
        { &m_bufV, dims.kvDim },
        { &m_bufAttnOut, dims.qDim },
        { &m_bufLogits, m_config.vocabSize },
        { &m_bufArgmaxVal, 1 },
        { &m_bufArgmaxIdx, 1 },
        { &m_bufTopVals, 512 },
        { &m_bufTopIds, 512 },
        { &m_bufTopCount, 1 },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : specs) {
        if (!this->allocF32(s.second, *s.first)) {
            return std::unexpected(runnerError("Failed to allocate runner scratch buffers", "scratch_alloc_failed"));
        }
    }
    if (!allocateBatchScratch(dims)) {
        return std::unexpected(runnerError("Failed to allocate batch scratch buffers", "scratch_alloc_failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::loadMtpLayer(const LayerDims& dims)
{
    m_mtpDraftCount       = std::clamp<std::size_t>(m_options.mtpDraftTokens, 1, maxMtpDrafts);
    const std::string pfx = "blk." + std::to_string(m_config.numLayers) + ".";
    if (!m_options.enableMtp || (m_config.numMtpLayers < 1) || (m_ggufView->findTensor(pfx + "nextn.eh_proj.weight") == nullptr)) {
        return { };
    }
    const std::array<std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>, 15> specs { {
        { "nextn.enorm.weight", m_config.hiddenDim, 1, &m_mtp.enorm },
        { "nextn.hnorm.weight", m_config.hiddenDim, 1, &m_mtp.hnorm },
        { "nextn.eh_proj.weight", m_config.hiddenDim, m_config.hiddenDim * 2, &m_mtp.ehProj },
        { "nextn.shared_head_norm.weight", m_config.hiddenDim, 1, &m_mtp.sharedHeadNorm },
        { "attn_norm.weight", m_config.hiddenDim, 1, &m_mtp.attnNorm },
        { "attn_q.weight", dims.qFullDim, m_config.hiddenDim, &m_mtp.attnQ },
        { "attn_k.weight", dims.kvDim, m_config.hiddenDim, &m_mtp.attnK },
        { "attn_v.weight", dims.kvDim, m_config.hiddenDim, &m_mtp.attnV },
        { "attn_q_norm.weight", m_config.headDim, 1, &m_mtp.attnQNorm },
        { "attn_k_norm.weight", m_config.headDim, 1, &m_mtp.attnKNorm },
        { "attn_output.weight", m_config.hiddenDim, dims.qDim, &m_mtp.attnOutput },
        { "post_attention_norm.weight", m_config.hiddenDim, 1, &m_mtp.postAttnNorm },
        { "ffn_gate.weight", m_config.ffnDim, m_config.hiddenDim, &m_mtp.ffnGate },
        { "ffn_up.weight", m_config.ffnDim, m_config.hiddenDim, &m_mtp.ffnUp },
        { "ffn_down.weight", m_config.hiddenDim, m_config.ffnDim, &m_mtp.ffnDown },
    } };
    for (const std::tuple<const char*, std::size_t, std::size_t, WeightTensor*>& s : specs) {
        const std::expected<WeightTensor, herald::types::APIError> w = uploadWeight(pfx + std::get<0>(s), std::get<1>(s), std::get<2>(s));
        if (!w) {
            return std::unexpected(w.error());
        }
        *std::get<3>(s) = *w;
    }
    const std::expected<compute::BufferId, herald::types::APIError> kc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    const std::expected<compute::BufferId, herald::types::APIError> vc = allocTracked(m_options.maxContextTokens * dims.kvRowBytes);
    if (!kc || !vc) {
        return std::unexpected(runnerError("Failed to allocate MTP KV cache", "mtp_kv_alloc_failed"));
    }
    m_mtp.kCache.value = kc->value;
    m_mtp.vCache.value = vc->value;
    m_mtp.loaded       = true;
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::allocateMtpScratch()
{
    if (!m_mtp.loaded) {
        return { };
    }
    const std::array<std::pair<compute::BufferId*, std::size_t>, 7> mtpSpecs { {
        { &m_bufMtpLastHidden, m_config.hiddenDim },
        { &m_bufMtpHidden, m_config.hiddenDim },
        { &m_bufMtpEmb, m_config.hiddenDim },
        { &m_bufMtpConcat, m_config.hiddenDim * 2 },
        { &m_bufMtpBEmb, maxPrefillBatch * m_config.hiddenDim },
        { &m_bufMtpBConcat, maxPrefillBatch * m_config.hiddenDim * 2 },
        { &m_bufMtpBH, (maxMtpDrafts + 2) * m_config.hiddenDim },
    } };
    for (const std::pair<compute::BufferId*, std::size_t>& s : mtpSpecs) {
        if (!this->allocF32(s.second, *s.first)) {
            return std::unexpected(runnerError("Failed to allocate MTP scratch buffers", "mtp_scratch_alloc_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::allocateSpecSnapshots(const LayerDims& dims)
{
    const std::size_t specDraftCount = m_options.specConfig.enabled() ? (m_options.specConfig.validated().specK - 1) : 0;
    const std::size_t snapSlotCount  = std::max(m_mtp.loaded ? m_mtpDraftCount : 0U, specDraftCount);
    if (snapSlotCount == 0) {
        return allocateMtpScratch();
    }
    const std::size_t convBytes  = dims.convDim * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t stateBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    for (LayerData& layer : m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        for (std::size_t s = 0; s < snapSlotCount; ++s) {
            const std::expected<compute::BufferId, herald::types::APIError> cs = this->allocTracked(convBytes);
            const std::expected<compute::BufferId, herald::types::APIError> ss = allocTracked(stateBytes);
            if (!cs || !ss) {
                return std::unexpected(runnerError("Failed to allocate speculative recurrent snapshots", "mtp_snap_alloc_failed"));
            }
            layer.convStateSnaps[s] = *cs;
            layer.ssmStateSnaps[s]  = *ss;
        }
    }
    if (!allocF32((maxMtpDrafts + 1) * m_config.vocabSize, m_bufVerifyLogits)) {
        return std::unexpected(runnerError("Failed to allocate verify logit buffer", "mtp_scratch_alloc_failed"));
    }
    return allocateMtpScratch();
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::initialize(std::span<const std::byte> buffer)
{
    std::expected<gguf::FileView, gguf::ErrorCode> view = gguf::FileView::parse(buffer);
    if (!view) {
        return std::unexpected(runnerError(std::string(gguf::describeError(view.error())), "model_parse_failed"));
    }
    m_ggufView                                 = std::move(*view);
    const std::optional<std::string_view> arch = m_ggufView->getString("general.architecture");
    if (!arch || (*arch != "qwen35")) {
        return std::unexpected(runnerError("Expected general.architecture == 'qwen35'", "unsupported_architecture"));
    }
    std::expected<tokenizer::BpeTokenizer, tokenizer::ErrorCode> tok = tokenizer::BpeTokenizer::fromGguf(*m_ggufView);
    if (!tok) {
        return std::unexpected(runnerError(std::string(tokenizer::describeError(tok.error())), "tokenizer_load_failed"));
    }
    m_tokenizer                                            = std::move(*tok);
    const std::expected<void, herald::types::APIError> ok5 = this->parseModelConfig();
    if (!ok5) {
        return std::unexpected(ok5.error());
    }
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::expected<void, herald::types::APIError> ok4 = loadHeaderWeights();
    if (!ok4) {
        return std::unexpected(ok4.error());
    }
    const std::size_t keyDim = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t kvDim  = static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim;
    const LayerDims dims {
        .convDim = keyDim * 2 + valDim, .valDim = valDim, .qFullDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim * 2, .qDim = static_cast<std::size_t>(m_config.numQHeads) * m_config.headDim, .kvDim = kvDim, .kvRowBytes = compute::kvCacheRowBytes(m_options.kvCacheType, kvDim)
    };
    m_layers.reserve(m_config.numLayers);
    for (std::uint32_t layer = 0; layer < m_config.numLayers; ++layer) {
        const std::expected<void, herald::types::APIError> ok = loadSingleLayer(layer, dims);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    const std::expected<void, herald::types::APIError> ok3 = allocateScratchBuffers(dims);
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    const std::expected<void, herald::types::APIError> ok2 = loadMtpLayer(dims);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    return allocateSpecSnapshots(dims);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::resetStates()
{
    const std::size_t keyDim     = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim     = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convElems  = (keyDim * 2 + valDim) * static_cast<std::size_t>(m_config.ssmConvKernel - 1);
    const std::size_t stateElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    std::vector<float> zeros(std::max(convElems, stateElems), 0.0F);
    const std::span<const std::byte> convZeroBytes  = std::as_bytes(std::span(zeros.data(), convElems));
    const std::span<const std::byte> stateZeroBytes = std::as_bytes(std::span(zeros.data(), stateElems));
    for (LayerData& layer : m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        const std::expected<void, compute::ErrorCode> up3 = this->m_backend->upload(layer.convState, convZeroBytes);
        if (!up3) {
            return std::unexpected(computeErr(up3.error(), "conv_reset_failed"));
        }
        const std::expected<void, compute::ErrorCode> up2 = m_backend->upload(layer.ssmState, stateZeroBytes);
        if (!up2) {
            return std::unexpected(computeErr(up2.error(), "state_reset_failed"));
        }
    }
    return { };
}

void Qwen35ModelRunner::clearPrefixCache() noexcept
{
    m_prefixCache.clear();
    m_prefixCacheStats.cachedEntries = 0;
    m_prefixCacheStats.cachedBytes   = 0;
    m_prefixCacheEntriesAtomic.store(0, std::memory_order_relaxed);
    m_prefixCacheBytesAtomic.store(0, std::memory_order_relaxed);
}

std::expected<std::size_t, herald::types::APIError> Qwen35ModelRunner::downloadAndPackTensor(
    compute::BufferId buf,
    std::size_t count,
    PackedTensor& dst,
    std::vector<float>& scratch) const
{
    dst.elementCount = count;
    if (count == 0) {
        dst.bytes.clear();
        return 0U;
    }
    scratch.resize(count);
    const std::expected<void, compute::ErrorCode> dl = m_backend->download(buf, std::as_writable_bytes(std::span(scratch)));
    if (!dl) {
        return std::unexpected(computeErr(dl.error(), "prefix_cache_download_failed"));
    }
    packFloatBuffer(scratch, m_options.prefixCachePrecision, dst.bytes);
    return dst.bytes.size();
}

std::expected<std::size_t, herald::types::APIError> Qwen35ModelRunner::downloadRawKvTensor(
    compute::BufferId buf,
    std::size_t byteCount,
    PackedTensor& dst) const
{
    dst.elementCount = byteCount;
    dst.bytes.resize(byteCount);
    if (byteCount == 0) {
        return 0U;
    }
    const std::expected<void, compute::ErrorCode> dl = m_backend->download(buf, std::span<std::byte>(dst.bytes));
    if (!dl) {
        return std::unexpected(computeErr(dl.error(), "prefix_cache_download_failed"));
    }
    return dst.bytes.size();
}

void Qwen35ModelRunner::evictPrefixCacheIfFull() noexcept
{
    while (m_prefixCache.size() >= m_options.prefixCacheSlots) {
        const std::vector<PrefixSnapshot>::iterator lruIt = std::min_element(
            m_prefixCache.begin(), m_prefixCache.end(),
            [](const PrefixSnapshot& a, const PrefixSnapshot& b) noexcept {
                return a.lastUsedTick < b.lastUsedTick;
            });
        m_prefixCacheStats.cachedBytes -= lruIt->totalBytes;
        m_prefixCache.erase(lruIt);
    }
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::snapshotTrunkLayers(
    std::size_t kvBytes,
    PrefixSnapshot& snap,
    std::vector<float>& scratch) const
{
    const std::size_t keyDim     = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim     = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convElems  = (keyDim * 2 + valDim) * static_cast<std::size_t>(m_config.ssmConvKernel - 1);
    const std::size_t stateElems = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize;
    for (const LayerData& layer : m_layers) {
        PackedTensor first;
        PackedTensor second;
        const std::expected<std::size_t, herald::types::APIError> b1 = layer.isRecurrent
            ? downloadAndPackTensor(layer.convState, convElems, first, scratch)
            : downloadRawKvTensor(layer.kCache, kvBytes, first);
        const std::expected<std::size_t, herald::types::APIError> b2 = layer.isRecurrent
            ? downloadAndPackTensor(layer.ssmState, stateElems, second, scratch)
            : downloadRawKvTensor(layer.vCache, kvBytes, second);
        if (!b1 || !b2) {
            return std::unexpected(runnerError("Failed to snapshot trunk layer prefix state", "prefix_cache_download_failed"));
        }
        snap.totalBytes += (*b1 + *b2);
        if (layer.isRecurrent) {
            snap.convStates.push_back(std::move(first));
            snap.ssmStates.push_back(std::move(second));
        } else {
            snap.kCaches.push_back(std::move(first));
            snap.vCaches.push_back(std::move(second));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::capturePrefixSnapshot(
    std::span<const std::uint32_t> prefixTokens)
{
    if ((m_options.prefixCacheSlots == 0) || prefixTokens.empty()) {
        return { };
    }
    for (PrefixSnapshot& existing : m_prefixCache) {
        if ((existing.tokens.size() == prefixTokens.size())
            && std::equal(existing.tokens.begin(), existing.tokens.end(), prefixTokens.begin())) {
            existing.lastUsedTick = ++m_prefixCacheTick;
            return { };
        }
    }
    const std::size_t seqLen     = prefixTokens.size();
    const std::size_t kvRowBytes = compute::kvCacheRowBytes(m_options.kvCacheType, static_cast<std::size_t>(m_config.numKVHeads) * m_config.headDim);
    PrefixSnapshot snap;
    snap.tokens.assign(prefixTokens.begin(), prefixTokens.end());
    snap.lastUsedTick = ++m_prefixCacheTick;
    std::vector<float> scratch;
    const std::expected<void, herald::types::APIError> ok = snapshotTrunkLayers(seqLen * kvRowBytes, snap, scratch);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if (m_mtp.loaded) {
        const std::size_t mtpKvBytes                                 = (seqLen > 0 ? seqLen - 1 : 0) * kvRowBytes;
        const std::expected<std::size_t, herald::types::APIError> bK = downloadRawKvTensor(m_mtp.kCache, mtpKvBytes, snap.mtpKCache);
        const std::expected<std::size_t, herald::types::APIError> bV = downloadRawKvTensor(m_mtp.vCache, mtpKvBytes, snap.mtpVCache);
        const std::expected<std::size_t, herald::types::APIError> bH = downloadAndPackTensor(m_bufMtpLastHidden, m_config.hiddenDim, snap.mtpLastHidden, scratch);
        if (!bK || !bV || !bH) {
            return std::unexpected(runnerError("Failed to snapshot MTP prefix state", "prefix_cache_download_failed"));
        }
        snap.totalBytes += (*bK + *bV + *bH);
    }
    evictPrefixCacheIfFull();
    m_prefixCacheStats.cachedBytes += snap.totalBytes;
    m_prefixCache.push_back(std::move(snap));
    m_prefixCacheStats.cachedEntries = m_prefixCache.size();
    m_prefixCacheEntriesAtomic.store(m_prefixCacheStats.cachedEntries, std::memory_order_relaxed);
    m_prefixCacheBytesAtomic.store(m_prefixCacheStats.cachedBytes, std::memory_order_relaxed);
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::restorePrefixSnapshot(const PrefixSnapshot& snap) const
{
    std::vector<float> scratch;
    std::size_t recIdx  = 0;
    std::size_t attnIdx = 0;
    for (const LayerData& layer : m_layers) {
        bool ok = false;
        if (layer.isRecurrent) {
            const PrefixUnpackArgs convArgs { snap.convStates[recIdx].elementCount, &snap.convStates[recIdx].bytes, m_options.prefixCachePrecision, &scratch };
            const PrefixUnpackArgs ssmArgs { snap.ssmStates[recIdx].elementCount, &snap.ssmStates[recIdx].bytes, m_options.prefixCachePrecision, &scratch };
            ok = uploadPackedPrefixFloats(*m_backend, layer.convState, convArgs) && uploadPackedPrefixFloats(*m_backend, layer.ssmState, ssmArgs);
            ++recIdx;
        } else {
            ok = uploadRawPrefixBytes(*m_backend, snap.kCaches[attnIdx].bytes, layer.kCache) && uploadRawPrefixBytes(*m_backend, snap.vCaches[attnIdx].bytes, layer.vCache);
            ++attnIdx;
        }
        if (!ok) {
            return std::unexpected(runnerError("Failed to restore layer prefix state", "prefix_cache_upload_failed"));
        }
    }
    if (m_mtp.loaded) {
        const PrefixUnpackArgs hArgs { snap.mtpLastHidden.elementCount, &snap.mtpLastHidden.bytes, m_options.prefixCachePrecision, &scratch };
        if (!uploadRawPrefixBytes(*m_backend, snap.mtpKCache.bytes, m_mtp.kCache) || !uploadRawPrefixBytes(*m_backend, snap.mtpVCache.bytes, m_mtp.vCache) || !uploadPackedPrefixFloats(*m_backend, m_bufMtpLastHidden, hArgs)) {
            return std::unexpected(runnerError("Failed to restore MTP prefix state", "prefix_cache_upload_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardTokenRecurrent(LayerData& layer) noexcept
{
    const std::size_t nKHeads  = m_config.ssmGroupCount;
    const std::size_t nVHeads  = m_config.ssmTimeStepRank;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t convDim  = (nKHeads * stateDim) * 2 + (nVHeads * stateDim);
    const bool ok              = this->matVec(m_bufQkv, layer.attnQkv, m_bufNorm).has_value()
        && matVec(m_bufZGate, layer.attnGate, m_bufNorm).has_value()
        && matVec(m_bufAlpha, layer.ssmAlpha, m_bufNorm).has_value()
        && matVec(m_bufBeta, layer.ssmBeta, m_bufNorm).has_value()
        && m_backend->causalConv1dSilu({ m_bufConvOut, layer.convState, m_bufQkv, layer.ssmConv1d.id, convDim, m_config.ssmConvKernel }).has_value()
        && m_backend->deltaNetPrepare({ m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta, m_bufConvOut, m_bufAlpha, m_bufBeta, layer.ssmDtBias.id, layer.ssmA.id, nKHeads, nVHeads, stateDim, m_config.rmsEps }).has_value()
        && m_backend->gatedDeltaNetStep({ m_bufGdnOut, layer.ssmState, m_bufGdnQ, m_bufGdnK, m_bufGdnV, m_bufDecay, m_bufBeta, nVHeads, stateDim }).has_value()
        && m_backend->gatedRmsNormSilu({ m_bufGdnOut, m_bufGdnOut, layer.ssmNorm.id, m_bufZGate, nVHeads, stateDim, m_config.rmsEps }).has_value()
        && matVec(m_bufProj, layer.ssmOut, m_bufGdnOut).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("Recurrent DeltaNet forward step failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardTokenAttention(LayerData& layer, std::size_t pos, float attnScale) noexcept
{
    const std::size_t hd   = m_config.headDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const bool ok          = this->matVec(m_bufQFull, layer.attnQ, m_bufNorm).has_value()
        && matVec(m_bufK, layer.attnK, m_bufNorm).has_value()
        && matVec(m_bufV, layer.attnV, m_bufNorm).has_value()
        && m_backend->splitInterleaved(m_bufQ, m_bufQGate, m_bufQFull, m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufQ, m_bufQ, layer.attnQNorm.id, m_config.numQHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps }).has_value()
        && m_backend->kNormRopeKvStore({ layer.kCache, layer.vCache, m_bufK, m_bufV, layer.attnKNorm.id, m_config.numKVHeads, hd, pos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttention({ m_bufAttnOut, m_bufQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, pos + 1, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufAttnOut, m_bufAttnOut, m_bufQGate, qDim).has_value()
        && matVec(m_bufProj, layer.attnOutput, m_bufAttnOut).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("GQA attention forward step failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardTokenFfn(const LayerData& layer, compute::BufferId nextNormId) noexcept
{
    const std::size_t hidden = m_config.hiddenDim;
    const float eps          = m_config.rmsEps;
    if (!this->m_backend->addRmsNorm({ m_bufNorm, m_bufX, m_bufProj, layer.postAttnNorm.id, hidden, eps })) {
        return std::unexpected(runnerError("Post-attention RMSNorm failed"));
    }
    bool swigluOk = false;
    if ((layer.ffnGate.type == gguf::TensorType::Q4_K) && (layer.ffnUp.type == gguf::TensorType::Q4_K)) {
        swigluOk = m_backend->fusedSwiGluQ4K({ m_bufFfnGate, layer.ffnGate.id, layer.ffnUp.id, m_bufNorm, m_config.ffnDim, hidden }).has_value();
    } else {
        swigluOk = matVec(m_bufFfnGate, layer.ffnGate, m_bufNorm).has_value()
            && matVec(m_bufFfnUp, layer.ffnUp, m_bufNorm).has_value()
            && m_backend->siluMul(m_bufFfnGate, m_bufFfnGate, m_bufFfnUp, m_config.ffnDim).has_value();
    }
    if (!swigluOk || !matVec(m_bufProj, layer.ffnDown, m_bufFfnGate)) {
        return std::unexpected(runnerError("FFN forward step failed"));
    }
    if (nextNormId != compute::invalidBufferId && !m_backend->addRmsNorm({ m_bufNorm, m_bufX, m_bufProj, nextNormId, hidden, eps })) {
        return std::unexpected(runnerError("End-of-layer RMSNorm failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardToken(
    std::uint32_t tokenId,
    std::size_t pos,
    bool computeLogits)
{
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::expected<void, herald::types::APIError> ok = embeddingLookup(m_bufX, tokenId);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    const float attnScale = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));
    if (!m_layers.empty() && !this->m_backend->rmsNorm(m_bufNorm, m_bufX, m_layers[0].attnNorm.id, m_config.hiddenDim, m_config.rmsEps)) {
        return std::unexpected(runnerError("Initial RMSNorm failed"));
    }
    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        LayerData& layer                                       = m_layers[layerIdx];
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? forwardTokenRecurrent(layer)
            : forwardTokenAttention(layer, pos, attnScale);
        if (!sub) {
            return std::unexpected(sub.error());
        }
        const compute::BufferId nextNorm                       = (layerIdx + 1 < m_layers.size()) ? m_layers[layerIdx + 1].attnNorm.id : (computeLogits ? m_outputNorm.id : compute::invalidBufferId);
        const std::expected<void, herald::types::APIError> ffn = forwardTokenFfn(layer, nextNorm);
        if (!ffn) {
            return std::unexpected(ffn.error());
        }
    }
    return computeLogits ? matVec(m_bufLogits, m_lmHead, m_bufNorm) : std::expected<void, herald::types::APIError> { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchRecurrent(LayerData& layer, std::size_t batch, bool captureSnaps) noexcept
{
    const std::size_t nKHeads  = m_config.ssmGroupCount;
    const std::size_t nVHeads  = m_config.ssmTimeStepRank;
    const std::size_t stateDim = m_config.ssmStateSize;
    const std::size_t convDim  = (nKHeads * stateDim) * 2 + (nVHeads * stateDim);
    const bool projOk          = this->matMat(m_bufBQkv, layer.attnQkv, m_bufBNorm, batch).has_value()
        && matMat(m_bufBZGate, layer.attnGate, m_bufBNorm, batch).has_value()
        && matMat(m_bufBAlpha, layer.ssmAlpha, m_bufBNorm, batch).has_value()
        && matMat(m_bufBBeta, layer.ssmBeta, m_bufBNorm, batch).has_value();
    if (!projOk) {
        return std::unexpected(runnerError("Batched DeltaNet projections failed"));
    }
    const bool convOk = captureSnaps
        ? m_backend->causalConv1dSiluBatchSnap({ m_bufBConvOut, layer.convState, m_bufBQkv, layer.ssmConv1d.id, std::span<const compute::BufferId>(layer.convStateSnaps.data(), batch - 1), convDim, m_config.ssmConvKernel, batch }).has_value()
        : m_backend->causalConv1dSiluBatch({ m_bufBConvOut, layer.convState, m_bufBQkv, layer.ssmConv1d.id, convDim, m_config.ssmConvKernel, batch }).has_value();
    if (!convOk || !m_backend->deltaNetPrepareBatch({ m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta, m_bufBConvOut, m_bufBAlpha, m_bufBBeta, layer.ssmDtBias.id, layer.ssmA.id, nKHeads, nVHeads, stateDim, m_config.rmsEps, batch })) {
        return std::unexpected(runnerError("Batched DeltaNet prep failed"));
    }
    const bool gdnOk = captureSnaps
        ? m_backend->gatedDeltaNetBatchSnap({ m_bufBGdnOut, layer.ssmState, m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta, std::span<const compute::BufferId>(layer.ssmStateSnaps.data(), batch - 1), nVHeads, stateDim, batch }).has_value()
        : m_backend->gatedDeltaNetBatch({ m_bufBGdnOut, layer.ssmState, m_bufBGdnQ, m_bufBGdnK, m_bufBGdnV, m_bufBDecay, m_bufBBeta, nVHeads, stateDim, batch }).has_value();
    if (!gdnOk || !m_backend->gatedRmsNormSilu({ m_bufBGdnOut, m_bufBGdnOut, layer.ssmNorm.id, m_bufBZGate, batch * nVHeads, stateDim, m_config.rmsEps }) || !matMat(m_bufBProj, layer.ssmOut, m_bufBGdnOut, batch)) {
        return std::unexpected(runnerError("Batched DeltaNet recurrence failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchAttention(LayerData& layer, std::size_t posStart, std::size_t batch, float attnScale) noexcept
{
    const std::size_t hd   = m_config.headDim;
    const std::size_t qDim = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const bool ok          = this->matMat(m_bufBQFull, layer.attnQ, m_bufBNorm, batch).has_value()
        && matMat(m_bufBK, layer.attnK, m_bufBNorm, batch).has_value()
        && matMat(m_bufBV, layer.attnV, m_bufBNorm, batch).has_value()
        && m_backend->splitInterleaved(m_bufBQ, m_bufBQGate, m_bufBQFull, batch * m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufBQ, m_bufBQ, layer.attnQNorm.id, m_config.numQHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps }).has_value()
        && m_backend->kNormRopeKvStore({ layer.kCache, layer.vCache, m_bufBK, m_bufBV, layer.attnKNorm.id, m_config.numKVHeads, hd, posStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttentionBatch({ m_bufBAttnOut, m_bufBQ, layer.kCache, layer.vCache, m_config.numQHeads, m_config.numKVHeads, hd, posStart, batch, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufBAttnOut, m_bufBAttnOut, m_bufBQGate, batch * qDim).has_value()
        && matMat(m_bufBProj, layer.attnOutput, m_bufBAttnOut, batch).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("Batched GQA attention failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchFfn(const LayerData& layer, std::size_t batch, compute::BufferId nextNormId) noexcept
{
    const std::size_t hidden = m_config.hiddenDim;
    const float eps          = m_config.rmsEps;
    const bool ok            = this->m_backend->addRmsNormBatch({ m_bufBNorm, m_bufBX, m_bufBProj, layer.postAttnNorm.id, hidden, batch, eps }).has_value()
        && matMat(m_bufBFfnGate, layer.ffnGate, m_bufBNorm, batch).has_value()
        && matMat(m_bufBFfnUp, layer.ffnUp, m_bufBNorm, batch).has_value()
        && m_backend->siluMul(m_bufBFfnGate, m_bufBFfnGate, m_bufBFfnUp, batch * m_config.ffnDim).has_value()
        && matMat(m_bufBProj, layer.ffnDown, m_bufBFfnGate, batch).has_value();
    if (!ok) {
        return std::unexpected(runnerError("Batched FFN failed"));
    }
    if (nextNormId != compute::invalidBufferId && !m_backend->addRmsNormBatch({ m_bufBNorm, m_bufBX, m_bufBProj, nextNormId, hidden, batch, eps })) {
        return std::unexpected(runnerError("Batched end-of-layer RMSNorm failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatch(
    std::span<const std::uint32_t> tokenIds,
    std::size_t posStart,
    bool computeLastLogits,
    bool computeAllNorms)
{
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::size_t batch = tokenIds.size();
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));
    if (!this->m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds))) {
        return std::unexpected(runnerError("Batch token ID upload failed"));
    }
    if (!embeddingLookupBatch(m_bufBX, m_bufTokenIds, batch)) {
        return std::unexpected(runnerError("Batch embedding lookup failed"));
    }
    const compute::BufferId firstNorm = pickBufferId(m_layers.empty(), compute::invalidBufferId, m_layers[0].attnNorm.id);
    const InitBatchNormArgs normArgs { m_bufBNorm, m_bufBX, firstNorm, m_config.hiddenDim, batch };
    if (!runInitBatchNorm(*m_backend, normArgs, m_config.rmsEps)) {
        return std::unexpected(runnerError("Initial batch RMSNorm failed"));
    }
    const bool needFinalNorm = eitherFlag(computeLastLogits, computeAllNorms);
    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        LayerData& layer                                       = m_layers[layerIdx];
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? forwardBatchRecurrent(layer, batch, false)
            : forwardBatchAttention(layer, posStart, batch, attnScale);
        if (!sub) {
            return std::unexpected(sub.error());
        }
        const bool hasNext                                     = (layerIdx + 1 < m_layers.size());
        const compute::BufferId nextCandidate                  = pickBufferId(hasNext, m_layers[hasNext ? (layerIdx + 1) : 0].attnNorm.id, compute::invalidBufferId);
        const compute::BufferId nextNormId                     = resolveBatchNextNormId(hasNext, needFinalNorm, nextCandidate, m_outputNorm.id);
        const std::expected<void, herald::types::APIError> ffn = forwardBatchFfn(layer, batch, nextNormId);
        if (!ffn) {
            return std::unexpected(ffn.error());
        }
    }
    if (!computeLastLogits) {
        return { };
    }
    if (!m_backend->copyFloatSlice(m_bufNorm, m_bufBNorm, (batch - 1) * m_config.hiddenDim, m_config.hiddenDim)) {
        return std::unexpected(runnerError("Failed to slice final batch hidden state"));
    }
    return matVec(m_bufLogits, m_lmHead, m_bufNorm);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::restoreRecurrentSnapshot(std::size_t snapSlot) noexcept
{
    const std::size_t keyDim     = static_cast<std::size_t>(m_config.ssmGroupCount) * m_config.ssmStateSize;
    const std::size_t valDim     = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize;
    const std::size_t convBytes  = (keyDim * 2 + valDim) * static_cast<std::size_t>(m_config.ssmConvKernel - 1) * sizeof(float);
    const std::size_t stateBytes = static_cast<std::size_t>(m_config.ssmTimeStepRank) * m_config.ssmStateSize * m_config.ssmStateSize * sizeof(float);
    for (LayerData& layer : m_layers) {
        if (!layer.isRecurrent) {
            continue;
        }
        if (!this->m_backend->copyBuffer(layer.convState, layer.convStateSnaps[snapSlot], convBytes)
            || !m_backend->copyBuffer(layer.ssmState, layer.ssmStateSnaps[snapSlot], stateBytes)) {
            return std::unexpected(runnerError("Failed to restore speculative snapshot", "mtp_restore_failed"));
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpTokenAttn(std::size_t mtpPos, std::size_t ropePos, float attnScale) noexcept
{
    const std::size_t hd    = m_config.headDim;
    const std::size_t qDim  = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * hd;
    const bool ok           = this->m_backend->rmsNorm(m_bufNorm, m_bufX, m_mtp.attnNorm.id, m_config.hiddenDim, m_config.rmsEps).has_value()
        && matVec(m_bufQFull, m_mtp.attnQ, m_bufNorm).has_value()
        && matVec(m_bufK, m_mtp.attnK, m_bufNorm).has_value()
        && matVec(m_bufV, m_mtp.attnV, m_bufNorm).has_value()
        && m_backend->splitInterleaved(m_bufQ, m_bufQGate, m_bufQFull, m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufQ, m_bufQ, m_mtp.attnQNorm.id, m_config.numQHeads, hd, ropePos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps }).has_value()
        && m_backend->headRmsNormRope({ m_bufK, m_bufK, m_mtp.attnKNorm.id, m_config.numKVHeads, hd, ropePos, m_config.ropeFreqBase, m_config.ropeDim, 1, m_config.rmsEps }).has_value()
        && m_backend->kvCacheAppend({ m_mtp.kCache, m_mtp.vCache, m_bufK, m_bufV, mtpPos, kvDim, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttention({ m_bufAttnOut, m_bufQ, m_mtp.kCache, m_mtp.vCache, m_config.numQHeads, m_config.numKVHeads, hd, mtpPos + 1, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufAttnOut, m_bufAttnOut, m_bufQGate, qDim).has_value()
        && matVec(m_bufProj, m_mtp.attnOutput, m_bufAttnOut).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("MTP attention failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpToken(
    std::uint32_t tokenId,
    compute::BufferId hPrevBuf,
    std::size_t mtpPos,
    std::size_t ropePos,
    bool computeLogits)
{
    const std::size_t hidden = m_config.hiddenDim;
    const float eps          = m_config.rmsEps;
    const bool fuseOk        = embeddingLookup(m_bufMtpEmb, tokenId).has_value()
        && this->m_backend->rmsNorm(m_bufMtpConcat, m_bufMtpEmb, m_mtp.enorm.id, hidden, eps).has_value()
        && m_backend->rmsNorm(m_bufNorm, hPrevBuf, m_mtp.hnorm.id, hidden, eps).has_value()
        && m_backend->copyBuffer(m_bufMtpConcat, m_bufNorm, hidden * sizeof(float), hidden * sizeof(float), 0).has_value()
        && matVec(m_bufX, m_mtp.ehProj, m_bufMtpConcat).has_value();
    if (!fuseOk) {
        return std::unexpected(runnerError("MTP fusion failed"));
    }
    const std::expected<void, herald::types::APIError> ok3 = forwardMtpTokenAttn(mtpPos, ropePos, 1.0F / std::sqrt(static_cast<float>(m_config.headDim)));
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    LayerData ffnView;
    ffnView.postAttnNorm                                   = m_mtp.postAttnNorm;
    ffnView.ffnGate                                        = m_mtp.ffnGate;
    ffnView.ffnUp                                          = m_mtp.ffnUp;
    ffnView.ffnDown                                        = m_mtp.ffnDown;
    const std::expected<void, herald::types::APIError> ok2 = forwardTokenFfn(ffnView, m_mtp.sharedHeadNorm.id);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    return computeLogits ? matVec(m_bufLogits, m_lmHead, m_bufNorm) : std::expected<void, herald::types::APIError> { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpBatchFusion(
    std::span<const std::uint32_t> tokenIds,
    compute::BufferId hPrevBatchBuf) noexcept
{
    const std::size_t batch       = tokenIds.size();
    const std::size_t hidden      = m_config.hiddenDim;
    const std::size_t hiddenBytes = hidden * sizeof(float);
    const bool prepOk             = this->m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds)).has_value()
        && embeddingLookupBatch(m_bufMtpBEmb, m_bufTokenIds, batch).has_value()
        && m_backend->rmsNormBatch({ m_bufMtpBEmb, m_bufMtpBEmb, m_mtp.enorm.id, hidden, batch, m_config.rmsEps }).has_value()
        && m_backend->rmsNormBatch({ m_bufBNorm, hPrevBatchBuf, m_mtp.hnorm.id, hidden, batch, m_config.rmsEps }).has_value();
    if (!prepOk) {
        return std::unexpected(runnerError("MTP batch fusion prep failed"));
    }
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t dstBase = b * 2 * hiddenBytes;
        if (!m_backend->copyBuffer(m_bufMtpBConcat, m_bufMtpBEmb, hiddenBytes, dstBase, b * hiddenBytes)
            || !m_backend->copyBuffer(m_bufMtpBConcat, m_bufBNorm, hiddenBytes, dstBase + hiddenBytes, b * hiddenBytes)) {
            return std::unexpected(runnerError("MTP batch concat copy failed"));
        }
    }
    return matMat(m_bufBX, m_mtp.ehProj, m_bufMtpBConcat, batch);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpBatchAttn(
    std::size_t mtpPosStart,
    std::size_t ropePosStart,
    std::size_t batch,
    float attnScale) noexcept
{
    const std::size_t hd    = m_config.headDim;
    const std::size_t qDim  = static_cast<std::size_t>(m_config.numQHeads) * hd;
    const std::size_t kvDim = static_cast<std::size_t>(m_config.numKVHeads) * hd;
    const bool ok           = this->m_backend->rmsNormBatch({ m_bufBNorm, m_bufBX, m_mtp.attnNorm.id, m_config.hiddenDim, batch, m_config.rmsEps }).has_value()
        && matMat(m_bufBQFull, m_mtp.attnQ, m_bufBNorm, batch).has_value()
        && matMat(m_bufBK, m_mtp.attnK, m_bufBNorm, batch).has_value()
        && matMat(m_bufBV, m_mtp.attnV, m_bufBNorm, batch).has_value()
        && m_backend->splitInterleaved(m_bufBQ, m_bufBQGate, m_bufBQFull, batch * m_config.numQHeads, hd).has_value()
        && m_backend->headRmsNormRope({ m_bufBQ, m_bufBQ, m_mtp.attnQNorm.id, m_config.numQHeads, hd, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps }).has_value()
        && m_backend->headRmsNormRope({ m_bufBK, m_bufBK, m_mtp.attnKNorm.id, m_config.numKVHeads, hd, ropePosStart, m_config.ropeFreqBase, m_config.ropeDim, batch, m_config.rmsEps }).has_value()
        && m_backend->kvCacheAppendBatch({ m_mtp.kCache, m_mtp.vCache, m_bufBK, m_bufBV, mtpPosStart, kvDim, batch, m_options.kvCacheType }).has_value()
        && m_backend->gqaAttentionBatch({ m_bufBAttnOut, m_bufBQ, m_mtp.kCache, m_mtp.vCache, m_config.numQHeads, m_config.numKVHeads, hd, mtpPosStart, batch, attnScale, m_options.kvCacheType }).has_value()
        && m_backend->sigmoidMul(m_bufBAttnOut, m_bufBAttnOut, m_bufBQGate, batch * qDim).has_value()
        && matMat(m_bufBProj, m_mtp.attnOutput, m_bufBAttnOut, batch).has_value();
    return ok ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("MTP batch attention failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardMtpBatch(
    std::span<const std::uint32_t> tokenIds,
    compute::BufferId hPrevBatchBuf,
    std::size_t mtpPosStart,
    std::size_t ropePosStart,
    bool computeLastLogits)
{
    const std::size_t batch = tokenIds.size();
    if (batch == 0) {
        return { };
    }
    if (batch == 1) {
        return forwardMtpToken(tokenIds[0], hPrevBatchBuf, mtpPosStart, ropePosStart, computeLastLogits);
    }
    const std::expected<void, herald::types::APIError> ok4 = this->forwardMtpBatchFusion(tokenIds, hPrevBatchBuf);
    if (!ok4) {
        return std::unexpected(ok4.error());
    }
    const std::expected<void, herald::types::APIError> ok3 = forwardMtpBatchAttn(mtpPosStart, ropePosStart, batch, 1.0F / std::sqrt(static_cast<float>(m_config.headDim)));
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    LayerData ffnView;
    ffnView.postAttnNorm                                   = m_mtp.postAttnNorm;
    ffnView.ffnGate                                        = m_mtp.ffnGate;
    ffnView.ffnUp                                          = m_mtp.ffnUp;
    ffnView.ffnDown                                        = m_mtp.ffnDown;
    const std::expected<void, herald::types::APIError> ok2 = forwardBatchFfn(ffnView, batch, m_mtp.sharedHeadNorm.id);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    if (!computeLastLogits) {
        return { };
    }
    if (!m_backend->copyFloatSlice(m_bufNorm, m_bufBNorm, (batch - 1) * m_config.hiddenDim, m_config.hiddenDim)) {
        return std::unexpected(runnerError("Failed to slice final MTP hidden state"));
    }
    return matVec(m_bufLogits, m_lmHead, m_bufNorm);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::forwardBatchVerify(
    std::span<const std::uint32_t> tokenIds,
    std::size_t posStart)
{
    if (!validateKvCacheType()) {
        return std::unexpected(runnerError("Requested quantized KV cache format requires headDim to be a multiple of 32", "invalid_kv_cache_type"));
    }
    const std::size_t batch = tokenIds.size();
    const float attnScale   = 1.0F / std::sqrt(static_cast<float>(m_config.headDim));
    if (!this->m_backend->upload(m_bufTokenIds, std::as_bytes(tokenIds)) || !embeddingLookupBatch(m_bufBX, m_bufTokenIds, batch)) {
        return std::unexpected(runnerError("Verify batch embedding lookup failed"));
    }
    if (!m_layers.empty() && !m_backend->rmsNormBatch({ m_bufBNorm, m_bufBX, m_layers[0].attnNorm.id, m_config.hiddenDim, batch, m_config.rmsEps })) {
        return std::unexpected(runnerError("Initial verify RMSNorm failed"));
    }
    for (std::size_t layerIdx = 0; layerIdx < m_layers.size(); ++layerIdx) {
        LayerData& layer                                       = m_layers[layerIdx];
        const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
            ? forwardBatchRecurrent(layer, batch, true)
            : forwardBatchAttention(layer, posStart, batch, attnScale);
        if (!sub) {
            return std::unexpected(sub.error());
        }
        const compute::BufferId nextNorm                       = (layerIdx + 1 < m_layers.size()) ? m_layers[layerIdx + 1].attnNorm.id : m_outputNorm.id;
        const std::expected<void, herald::types::APIError> ffn = forwardBatchFfn(layer, batch, nextNorm);
        if (!ffn) {
            return std::unexpected(ffn.error());
        }
    }
    return matMat(m_bufVerifyLogits, m_lmHead, m_bufBNorm, batch);
}

void Qwen35ModelRunner::ensureVocabPiecesCached()
{
    if (!m_vocabPieces.empty() || !m_tokenizer) {
        return;
    }
    const std::size_t vocab = m_config.vocabSize;
    m_vocabPieces.resize(vocab);
    m_vocabFlags.assign(vocab, 0);
    m_thinkCloseTokenId = m_tokenizer->findTokenId("</think>");
    for (std::uint32_t id = 0; id < vocab; ++id) {
        if (m_tokenizer->isStopToken(id)) {
            m_vocabFlags[id] |= 1U;
            continue;
        }
        const std::expected<std::string, tokenizer::ErrorCode> skipped = m_tokenizer->decodeToken(id, true);
        if (!skipped || skipped->empty()) {
            m_vocabFlags[id] |= 2U;
            continue;
        }
        m_vocabPieces[id] = *skipped;
    }
}

bool Qwen35ModelRunner::isTokenAllowedByConstraint(std::uint32_t id, const json::JsonConstraint* constraint) const noexcept
{
    if (!(constraint != nullptr)) {
        return true;
    }
    const std::uint8_t flags = m_vocabFlags[id];
    if ((flags & 1U) != 0) {
        return constraint->isComplete();
    }
    if ((flags & 2U) != 0) {
        return false;
    }
    return !m_vocabPieces[id].empty() && constraint->canFeed(m_vocabPieces[id]);
}

std::expected<bool, herald::types::APIError> Qwen35ModelRunner::applyPenaltiesOnDevice(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen)
{
    const std::vector<std::uint32_t> uniqueIds = collectUniqueSeenIds(seenTokens, extraSeen);
    if (uniqueIds.empty()) {
        return false;
    }
    if (uniqueIds.size() > m_seenTokensCap) {
        const std::size_t newCap                                          = std::max<std::size_t>(1024, std::max(uniqueIds.size(), m_seenTokensCap * 2));
        const std::expected<compute::BufferId, compute::ErrorCode> newBuf = m_backend->allocate(newCap * sizeof(std::uint32_t));
        if (!newBuf) {
            return std::unexpected(runnerError("Failed to allocate seen-token buffer", "alloc_failed"));
        }
        releaseComputeBuffer(*m_backend, m_bufSeenTokens);
        m_bufSeenTokens.value = newBuf->value;
        m_seenTokensCap       = newCap;
    }
    if (!m_backend->upload(m_bufSeenTokens, std::as_bytes(std::span(uniqueIds)))
        || !m_backend->applyTokenPenalties({ m_bufLogits, m_config.vocabSize, m_bufSeenTokens, uniqueIds.size(), static_cast<float>(params.repetitionPenalty), static_cast<float>(params.presencePenalty) })) {
        return std::unexpected(runnerError("Failed to apply token penalties on-device"));
    }
    return true;
}

std::expected<bool, herald::types::APIError> Qwen35ModelRunner::selectUnconstrainedFast(
    std::size_t targetCap,
    bool isGreedy,
    std::vector<SampleCandidate>& outCandidates)
{
    const std::size_t vocab = m_config.vocabSize;
    if (isGreedy) {
        std::uint32_t bestId = 0;
        if (!this->m_backend->argmax(m_bufArgmaxVal, m_bufArgmaxIdx, m_bufLogits, vocab)
            || !m_backend->download(m_bufArgmaxIdx, std::as_writable_bytes(std::span(&bestId, 1)))) {
            return std::unexpected(runnerError("Failed to execute on-device argmax"));
        }
        outCandidates.push_back(SampleCandidate { .logit = 0.0F, .id = bestId });
        return true;
    }
    if (targetCap > 256U) {
        return false;
    }
    std::array<float, 256> topVals { };
    std::array<std::uint32_t, 256> topIds { };
    if (!m_backend->topKSelect(m_bufTopVals, m_bufTopIds, m_bufLogits, vocab, targetCap)
        || !m_backend->download(m_bufTopVals, std::as_writable_bytes(std::span(topVals.data(), targetCap)))
        || !m_backend->download(m_bufTopIds, std::as_writable_bytes(std::span(topIds.data(), targetCap)))) {
        return std::unexpected(runnerError("Failed to execute on-device top-K select"));
    }
    outCandidates.reserve(targetCap);
    for (std::size_t i = 0; i < targetCap; ++i) {
        outCandidates.push_back(SampleCandidate { .logit = topVals[i], .id = topIds[i] });
    }
    return true;
}

std::expected<bool, herald::types::APIError> Qwen35ModelRunner::selectFilteredTier1(
    const CandidateSelectCtx& ctx,
    std::vector<SampleCandidate>& outCandidates)
{
    constexpr std::size_t maxFiltered = 512;
    const float margin                = computeTier1FilterMargin(ctx.params->temperature, ctx.params->presencePenalty, ctx.isGreedy, ctx.hasPenalty, ctx.constraint != nullptr);
    std::uint32_t count               = 0;
    if (!this->m_backend->filterLogitsAbove({ m_bufTopVals, m_bufTopIds, m_bufTopCount, m_bufLogits, m_bufArgmaxVal, m_config.vocabSize, margin, maxFiltered })
        || !m_backend->download(m_bufTopCount, std::as_writable_bytes(std::span(&count, 1)))) {
        return std::unexpected(runnerError("Failed to filter logits on-device"));
    }
    std::array<float, maxFiltered> vals { };
    std::array<std::uint32_t, maxFiltered> ids { };
    if ((count == 0) || (count > maxFiltered)) {
        return false;
    }
    if (!downloadFilteredPair(*m_backend, { m_bufTopVals, m_bufTopIds }, std::span(vals.data(), count), std::span(ids.data(), count))) {
        return std::unexpected(runnerError("Failed to download filtered logit candidates"));
    }
    const float penVal = static_cast<float>(ctx.params->presencePenalty);
    for (std::size_t i = 0; i < count; ++i) {
        const float pen = (ctx.hasPenalty && isSeenToken(ids[i], *ctx.seenTokens, ctx.extraSeen)) ? penVal : 0.0F;
        outCandidates.push_back(SampleCandidate { .logit = vals[i] - pen, .id = ids[i] });
    }
    sortCandidatesDesc(outCandidates, 0);
    if (!(ctx.constraint != nullptr)) {
        outCandidates.resize(std::min(outCandidates.size(), ctx.targetCap));
        return true;
    }
    return filterVectorInPlace(outCandidates, ctx.targetCap, [&](const SampleCandidate& c) { return isTokenAllowedByConstraint(c.id, ctx.constraint); });
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::selectFullVocabHost(
    const CandidateSelectCtx& ctx,
    std::vector<SampleCandidate>& outCandidates)
{
    const std::size_t vocab = m_config.vocabSize;
    std::vector<float> logits(vocab, 0.0F);
    if (!this->m_backend->download(m_bufLogits, std::as_writable_bytes(std::span(logits)))) {
        return std::unexpected(runnerError("Failed to download fallback logits"));
    }
    const bool applyHostPen      = needsHostPenalty(ctx.penaltiesApplied, ctx.hasRepPenalty, ctx.hasPenalty);
    const HostConstraintState cs = buildHostConstraintState(ctx.constraint);
    for (std::size_t i = 0; i < vocab; ++i) {
        const std::uint32_t id = static_cast<std::uint32_t>(i);
        if ((ctx.constraint != nullptr) && !hostTokenAllowed(m_vocabFlags[id], m_vocabPieces[id], cs.mask, cs.canStop, *ctx.constraint)) {
            continue;
        }
        const float val = (applyHostPen && isSeenToken(id, *ctx.seenTokens, ctx.extraSeen))
            ? applyHostLogitPenalty(logits[i], ctx.params->repetitionPenalty, ctx.params->presencePenalty, ctx.hasRepPenalty, ctx.hasPenalty)
            : logits[i];
        outCandidates.push_back(SampleCandidate { .logit = val, .id = id });
    }
    if (outCandidates.empty()) {
        const std::optional<std::uint32_t> eosId = m_tokenizer ? m_tokenizer->eosTokenId() : std::nullopt;
        const std::uint32_t fallbackId           = pickEmptyVocabFallback(logits, cs.canStop, eosId);
        outCandidates.push_back(SampleCandidate { .logit = logits[fallbackId], .id = fallbackId });
        return { };
    }
    sortCandidatesDesc(outCandidates, ctx.targetCap);
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::extractPenalizedCandidates(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen,
    std::vector<SampleCandidate>& outCandidates,
    const json::JsonConstraint* constraint)
{
    outCandidates.clear();
    if (m_config.vocabSize == 0) {
        return std::unexpected(runnerError("Vocabulary size is zero", "invalid_vocab"));
    }
    const RawPenaltyConfig raw { params.temperature, params.presencePenalty, params.repetitionPenalty, params.topK };
    const CandidateQueryFlags q = buildCandidateQueryFlags(raw, hasAnySeenToken(seenTokens, extraSeen), m_config.vocabSize);
    CandidateSelectCtx ctx {
        .params = &params, .seenTokens = &seenTokens, .extraSeen = extraSeen, .constraint = constraint, .targetCap = q.targetCap, .hasPenalty = q.hasPenalty, .hasRepPenalty = q.hasRepPenalty, .isGreedy = q.isGreedy, .penaltiesApplied = false
    };
    if (shouldApplyDevicePenalties(constraint != nullptr, q.hasPenalty, q.hasRepPenalty)) {
        const std::expected<bool, herald::types::APIError> app = applyPenaltiesOnDevice(params, seenTokens, extraSeen);
        if (!app) {
            return std::unexpected(app.error());
        }
        ctx.penaltiesApplied = *app;
    }
    if (!(constraint != nullptr)) {
        const std::expected<bool, herald::types::APIError> fast = selectUnconstrainedFast(q.targetCap, q.isGreedy, outCandidates);
        if (!fast) {
            return std::unexpected(fast.error());
        }
        if (*fast) {
            return { };
        }
    }
    if (!m_backend->argmax(m_bufArgmaxVal, m_bufArgmaxIdx, m_bufLogits, m_config.vocabSize)) {
        return std::unexpected(runnerError("Failed to compute argmax prior to filtering"));
    }
    if (canRunFilteredTier1(q.hasRepPenalty, ctx.penaltiesApplied, params.topK)) {
        const std::expected<bool, herald::types::APIError> t1 = selectFilteredTier1(ctx, outCandidates);
        if (!t1) {
            return std::unexpected(t1.error());
        }
        if (*t1) {
            return { };
        }
    }
    return selectFullVocabHost(ctx, outCandidates);
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::buildSamplingDistribution(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen,
    TokenProbList& distOut,
    const json::JsonConstraint* constraint)
{
    distOut.clear();
    std::vector<SampleCandidate> candidates;
    const std::expected<void, herald::types::APIError> ok = extractPenalizedCandidates(params, seenTokens, extraSeen, candidates, constraint);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if ((params.temperature <= 1e-6) || (candidates.size() == 1)) {
        distOut.emplace_back(candidates[0].id, 1.0);
        return { };
    }
    const float invTemp  = 1.0F / static_cast<float>(params.temperature);
    const float maxLogit = candidates[0].logit * invTemp;
    double total         = 0.0;
    distOut.reserve(candidates.size());
    for (const SampleCandidate& c : candidates) {
        const double p = static_cast<double>(std::exp(c.logit * invTemp - maxLogit));
        distOut.emplace_back(c.id, p);
        total += p;
    }
    for (std::pair<std::uint32_t, double>& entry : distOut) {
        entry.second /= total;
    }
    applyMinPTruncation(params.minP, distOut);
    applyTopPTruncation(params.topP, distOut);
    return { };
}

std::expected<std::uint32_t, herald::types::APIError> Qwen35ModelRunner::sampleNextTokenOnDevice(
    const SamplingParams& params,
    const std::unordered_set<std::uint32_t>& seenTokens,
    std::span<const std::uint32_t> extraSeen,
    std::mt19937_64& rng,
    const json::JsonConstraint* constraint)
{
    TokenProbList dist;
    const std::expected<void, herald::types::APIError> ok = this->buildSamplingDistribution(params, seenTokens, extraSeen, dist, constraint);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    return (dist.size() == 1) ? dist[0].first : sampleFromDist(dist, rng);
}

bool Qwen35ModelRunner::tryAcquireSlot() noexcept
{
    return m_admission.acquire();
}

void Qwen35ModelRunner::releaseSlot() noexcept
{
    m_admission.release();
}

void Qwen35ModelRunner::cancelQueuedSlots() noexcept
{
    // Signal active prefill/decode loops to exit promptly before waking queued waiters (REQ-014-03).
    m_shutdownRequested.store(true, std::memory_order_release);
    m_admission.shutdown();
}

AdmissionStats Qwen35ModelRunner::admissionStats() const noexcept
{
    return m_admission.stats();
}

RunnerTelemetry Qwen35ModelRunner::telemetrySnapshot() const noexcept
{
    return RunnerTelemetry {
        .admission               = m_admission.stats(),
        .prefixCacheHits         = m_prefixCacheHitsAtomic.load(std::memory_order_relaxed),
        .prefixCacheMisses       = m_prefixCacheMissesAtomic.load(std::memory_order_relaxed),
        .prefixCacheTokensReused = m_prefixCacheTokensReusedAtomic.load(std::memory_order_relaxed),
        .prefixCacheEntries      = m_prefixCacheEntriesAtomic.load(std::memory_order_relaxed),
        .prefixCacheBytes        = m_prefixCacheBytesAtomic.load(std::memory_order_relaxed),
        .mtpDraftsProposedTotal  = m_mtpDraftsProposedTotal.load(std::memory_order_relaxed),
        .mtpDraftsAcceptedTotal  = m_mtpDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsProposedTotal = m_specDraftsProposedTotal.load(std::memory_order_relaxed),
        .specDraftsAcceptedTotal = m_specDraftsAcceptedTotal.load(std::memory_order_relaxed),
        .specDraftsExaminedTotal = m_specDraftsExaminedTotal.load(std::memory_order_relaxed)
    };
}

std::vector<std::size_t> Qwen35ModelRunner::buildPrefixCheckpoints(
    const herald::types::FormattedChatPrompt& formatted,
    std::span<const std::uint32_t> promptIds) const
{
    std::vector<std::size_t> checkpoints;
    if ((m_options.prefixCacheSlots == 0) || (promptIds.size() < 2)) {
        return checkpoints;
    }
    const std::string_view promptView(formatted.fullPrompt);
    if (formatted.systemPrefixChars > 0) {
        const std::vector<std::uint32_t> sysIds = m_tokenizer->encode(promptView.substr(0, formatted.systemPrefixChars));
        if (isStrictPrefix(sysIds, promptIds)) {
            checkpoints.push_back(sysIds.size());
        }
    }
    std::size_t historyPrefixLen = 0;
    if (formatted.historyPrefixChars > 0) {
        const std::vector<std::uint32_t> histIds = m_tokenizer->encode(promptView.substr(0, formatted.historyPrefixChars));
        if (isStrictPrefix(histIds, promptIds)) {
            historyPrefixLen = histIds.size();
            checkpoints.push_back(historyPrefixLen);
        }
    }
    const std::size_t endCkpt = promptIds.size() - 1;
    if ((historyPrefixLen == 0) || (endCkpt > historyPrefixLen + 16)) {
        checkpoints.push_back(endCkpt);
    }
    std::sort(checkpoints.begin(), checkpoints.end());
    checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
    return checkpoints;
}

std::expected<std::size_t, herald::types::APIError> Qwen35ModelRunner::restoreOrResetPrefix(GenerateCtx& ctx)
{
    PrefixSnapshot* bestSnap = nullptr;
    if (m_options.prefixCacheSlots > 0) {
        for (PrefixSnapshot& entry : m_prefixCache) {
            if (isStrictPrefix(entry.tokens, ctx.promptIds) && (!(bestSnap != nullptr) || (entry.tokens.size() > bestSnap->tokens.size()))) {
                bestSnap = &entry;
            }
        }
    }
    if (!(bestSnap != nullptr)) {
        const std::expected<void, herald::types::APIError> ok = resetStates();
        if (!ok) {
            return std::unexpected(ok.error());
        }
        ++m_prefixCacheStats.misses;
        m_prefixCacheMissesAtomic.fetch_add(1, std::memory_order_relaxed);
        return 0U;
    }
    const std::expected<void, herald::types::APIError> ok2 = restorePrefixSnapshot(*bestSnap);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    bestSnap->lastUsedTick   = ++m_prefixCacheTick;
    const std::size_t offset = bestSnap->tokens.size();
    ctx.pos                  = offset;
    ctx.mtpPos               = offset - 1;
    ctx.cachedPromptTokens   = static_cast<std::uint64_t>(offset);
    ++m_prefixCacheStats.hits;
    m_prefixCacheStats.tokensReused += offset;
    m_prefixCacheHitsAtomic.fetch_add(1, std::memory_order_relaxed);
    m_prefixCacheTokensReusedAtomic.fetch_add(offset, std::memory_order_relaxed);
    return offset;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::prefillSingleStep(
    GenerateCtx& ctx,
    std::size_t offset,
    bool isLast)
{
    const std::size_t hiddenBytes                         = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    const std::expected<void, herald::types::APIError> ok = forwardToken(ctx.promptIds[offset], ctx.pos, isLast || m_mtp.loaded);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if (!m_mtp.loaded) {
        return { };
    }
    if (offset > 0) {
        const std::size_t curMtp = ctx.mtpPos++;
        if (!forwardMtpToken(ctx.promptIds[offset], m_bufMtpLastHidden, curMtp, curMtp + 1, false)) {
            return std::unexpected(runnerError("MTP prefill token step failed"));
        }
    }
    if (!m_backend->copyBuffer(m_bufMtpLastHidden, m_bufNorm, hiddenBytes)) {
        return std::unexpected(runnerError("MTP hidden state copy failed"));
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::prefillBatchStep(
    GenerateCtx& ctx,
    std::size_t offset,
    std::size_t chunk,
    bool isLast)
{
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    const std::span<const std::uint32_t> slice(ctx.promptIds.data() + offset, chunk);
    const std::expected<void, herald::types::APIError> ok = forwardBatch(slice, ctx.pos, isLast, m_mtp.loaded);
    if (!ok) {
        return std::unexpected(ok.error());
    }
    if (!m_mtp.loaded) {
        return { };
    }
    if (offset > 0) {
        const std::size_t curMtp = ctx.mtpPos++;
        if (!forwardMtpToken(ctx.promptIds[offset], m_bufMtpLastHidden, curMtp, curMtp + 1, false)) {
            return std::unexpected(runnerError("MTP prefill bridge token failed"));
        }
    }
    if (!m_backend->copyBuffer(m_bufMtpLastHidden, m_bufBNorm, hiddenBytes, 0, (chunk - 1) * hiddenBytes)
        || !forwardMtpBatch(slice.subspan(1), m_bufBNorm, ctx.mtpPos, ctx.mtpPos + 1, false)) {
        return std::unexpected(runnerError("MTP prefill batch step failed"));
    }
    ctx.mtpPos += (chunk - 1);
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runPrefillLoop(
    GenerateCtx& ctx,
    std::size_t offset,
    std::span<const std::size_t> checkpoints)
{
    std::size_t cpIdx = 0;
    while ((cpIdx < checkpoints.size()) && (checkpoints[cpIdx] <= offset)) {
        ++cpIdx;
    }
    while (offset < ctx.promptIds.size()) {
        if (m_shutdownRequested.load(std::memory_order_relaxed)) {
            return std::unexpected(runnerError("Generation aborted due to server shutdown", "server_shutdown"));
        }
        const std::size_t nextCp                              = (cpIdx < checkpoints.size()) ? checkpoints[cpIdx] : 0;
        const std::size_t chunk                               = clampPrefillChunk(offset, std::min(ctx.promptIds.size() - offset, maxPrefillBatch), nextCp);
        const bool hitCheckpoint                              = ((nextCp > offset) && (offset + chunk == nextCp));
        const bool isLast                                     = (offset + chunk == ctx.promptIds.size());
        const std::expected<void, herald::types::APIError> ok = (chunk == 1)
            ? prefillSingleStep(ctx, offset, isLast)
            : prefillBatchStep(ctx, offset, chunk, isLast);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        offset += chunk;
        ctx.pos += chunk;
        if (hitCheckpoint) {
            const std::expected<void, herald::types::APIError> snap = capturePrefixSnapshot(std::span<const std::uint32_t>(ctx.promptIds.data(), offset));
            if (!snap) {
                return std::unexpected(snap.error());
            }
            ++cpIdx;
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::initGenerateConstraint(
    GenerateCtx& ctx,
    bool toolsActive,
    bool effectiveThinking)
{
    if (toolsActive || (ctx.request->responseFormat.type == herald::types::ResponseFormatType::Text)) {
        return { };
    }
    ensureVocabPiecesCached();
    if ((ctx.request->responseFormat.type == herald::types::ResponseFormatType::JsonObject) || !ctx.request->responseFormat.schemaJson) {
        ctx.jsonConstraint.emplace(json::JsonConstraint::jsonObject());
    } else {
        const std::expected<json::Value, json::ParseError> parsed = json::parse(*ctx.request->responseFormat.schemaJson);
        if (!parsed) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Failed to parse response_format schema", "invalid_request_error", "invalid_schema", "response_format"));
        }
        std::expected<json::JsonConstraint, json::ConstraintError> compiled = json::JsonConstraint::fromSchema(*parsed);
        if (!compiled) {
            return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Invalid response_format schema: " + compiled.error().detail, "invalid_request_error", "invalid_schema", "response_format"));
        }
        ctx.jsonConstraint.emplace(std::move(*compiled));
    }
    ctx.constraintActive = !effectiveThinking;
    return { };
}

void Qwen35ModelRunner::dispatchThinkingEvents(
    GenerateCtx& ctx,
    const std::vector<herald::types::TokenEvent>& thinkingEvents) const
{
    if (!*ctx.onToken) {
        return;
    }
    bool forwardedAny = false;
    for (const herald::types::TokenEvent& tev : thinkingEvents) {
        if (!emitOneEvent(tev, *ctx.onToken, ctx.toolParser, forwardedAny)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
            return;
        }
        if (forwardedAny) {
            ctx.emittedStreamEvent   = true;
            ctx.silentBufferedTokens = 0U;
        }
    }
    if (forwardedAny) {
        return;
    }
    ++ctx.silentBufferedTokens;
    // Periodically emit an SSE keep-alive probe while `<tool_call>` buffers so peer disconnects abort promptly (REQ-003-03).
    if (ctx.emittedStreamEvent && (ctx.silentBufferedTokens >= 32U)) {
        ctx.silentBufferedTokens = 0U;
        const herald::types::TokenEvent keepAlive { .text = { } };
        if (!(*ctx.onToken)(keepAlive)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
        }
    }
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::emitDecodedToken(GenerateCtx& ctx, std::uint32_t nextId)
{
    if (checkLoopShutdown(m_shutdownRequested, ctx.cancelled, ctx.stopLoop)) {
        return { };
    }
    ++ctx.completionTokens;
    ctx.seenTokens.insert(nextId);
    if (m_tokenizer->isStopToken(nextId)) {
        ctx.reason   = herald::types::FinishReason::Stop;
        ctx.stopLoop = true;
        return { };
    }
    const std::expected<std::string, std::string> piece = decodeTokenPreservingTags(*m_tokenizer, nextId);
    if (!piece) {
        return std::unexpected(runnerError(piece.error()));
    }
    std::string emit = *piece;
    ctx.accumulated.append(emit);
    const bool hitStop                                          = matchAndTrimStopSeq(ctx.request->stop, ctx.accumulated, emit);
    const std::vector<herald::types::TokenEvent> thinkingEvents = ctx.thinkingParser.feed(emit);
    feedJsonConstraintEvents(ctx.jsonConstraint, ctx.constraintActive, ctx.thinkingParser.thinkingEnded(), *piece, thinkingEvents);
    dispatchThinkingEvents(ctx, thinkingEvents);
    // REQ-003-02: Emit one empty sentinel event if the first decoded token was buffered (e.g. `<tool_call>`).
    if (!ctx.cancelled && !ctx.emittedStreamEvent && (ctx.onToken != nullptr) && (*ctx.onToken != nullptr)) {
        ctx.emittedStreamEvent = true;
        const herald::types::TokenEvent sentinel { .text = { } };
        if (!(*ctx.onToken)(sentinel)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
        }
    }
    if (hitStop) {
        ctx.reason   = herald::types::FinishReason::Stop;
        ctx.stopLoop = true;
    }
    return { };
}

std::expected<std::uint32_t, herald::types::APIError> Qwen35ModelRunner::verifyDraftlessProposal(
    GenerateCtx& ctx,
    std::uint32_t t0,
    const std::vector<std::uint32_t>& proposal,
    speculative::NgramProposer& proposer)
{
    const std::size_t kVer                                 = proposal.size();
    std::array<std::uint32_t, maxMtpDrafts + 1> verifyIds  = buildVerifyTokenArray<maxMtpDrafts + 1>(t0, proposal);
    ctx.decodeStart                                        = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
    const std::expected<void, herald::types::APIError> vOk = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), kVer + 1), ctx.pos);
    if (!vOk) {
        return std::unexpected(vOk.error());
    }
    std::size_t accepted   = 0;
    std::uint32_t nextCorr = 0;
    for (std::size_t s = 0; s <= kVer; ++s) {
        if (!m_backend->copyFloatSlice(m_bufLogits, m_bufVerifyLogits, s * m_config.vocabSize, m_config.vocabSize)) {
            return std::unexpected(runnerError("Verify logit slice failed"));
        }
        const std::expected<std::uint32_t, herald::types::APIError> tId = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, std::span<const std::uint32_t>(verifyIds.data(), s + 1), ctx.rng);
        if (!tId) {
            return std::unexpected(tId.error());
        }
        if (isVerifiedDraftMatch(s, kVer, *tId, proposal)) {
            ++accepted;
            continue;
        }
        nextCorr = *tId;
        break;
    }
    const std::pair<speculative::ProposerStats, std::size_t> updated = recordProposerStats(m_lastSpecStats, proposer, kVer, accepted);
    m_lastSpecStats                                                  = updated.first;
    m_specDraftsProposedTotal.fetch_add(kVer, std::memory_order_relaxed);
    m_specDraftsAcceptedTotal.fetch_add(accepted, std::memory_order_relaxed);
    m_specDraftsExaminedTotal.fetch_add(updated.second, std::memory_order_relaxed);
    if ((accepted < kVer) && !restoreRecurrentSnapshot(accepted)) {
        return std::unexpected(runnerError("Failed to restore speculative snapshot"));
    }
    ctx.pos += (accepted + 1);
    observeAcceptedDrafts(proposer, proposal, accepted);
    for (std::size_t s = 0; (s <= accepted) && hasEmitBudget(ctx.stopLoop, ctx.completionTokens, ctx.maxGen); ++s) {
        const std::expected<void, herald::types::APIError> ok = emitDecodedToken(ctx, verifyIds[s]);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return nextCorr;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runDraftlessDecodeLoop(GenerateCtx& ctx)
{
    const speculative::NgramConfig specCfg = m_options.specConfig.validated();
    speculative::NgramProposer proposer    = speculative::NgramProposer::seeded(specCfg, ctx.promptIds);
    std::optional<std::uint32_t> pendingTok;
    while (canRunLoopStep(ctx.stopLoop, ctx.completionTokens, ctx.maxGen, ctx.pos, m_options.maxContextTokens)) {
        if (checkLoopShutdown(m_shutdownRequested, ctx.cancelled, ctx.stopLoop)) {
            break;
        }
        std::uint32_t t0 = 0;
        if (pendingTok) {
            t0 = *pendingTok;
            pendingTok.reset();
        } else {
            const std::expected<std::uint32_t, herald::types::APIError> s = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, { }, ctx.rng);
            if (!s) {
                return std::unexpected(s.error());
            }
            t0 = *s;
        }
        if (m_tokenizer->isStopToken(t0)) {
            ctx.reason = herald::types::FinishReason::Stop;
            break;
        }
        proposer.observe(std::span(&t0, 1));
        const std::size_t kReq                    = computeSpecDraftRequest(m_options.maxContextTokens, ctx.pos, ctx.maxGen, ctx.completionTokens, specCfg.specK);
        const std::vector<std::uint32_t> proposal = proposeIfPositive(proposer, kReq);
        if (!proposal.empty()) {
            const std::expected<std::uint32_t, herald::types::APIError> corr = verifyDraftlessProposal(ctx, t0, proposal, proposer);
            if (!corr) {
                return std::unexpected(corr.error());
            }
            pendingTok = *corr;
            continue;
        }
        const std::expected<void, herald::types::APIError> ok2 = emitDecodedToken(ctx, t0);
        if (!ok2) {
            return std::unexpected(ok2.error());
        }
        if (!canRunLoopStep(ctx.stopLoop, ctx.completionTokens, ctx.maxGen, ctx.pos, m_options.maxContextTokens)) {
            continue;
        }
        ctx.decodeStart                                       = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        const std::expected<void, herald::types::APIError> ok = forwardToken(t0, ctx.pos++, true);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runStandardDecodeLoop(GenerateCtx& ctx)
{
    for (std::uint64_t step = 0; (step < ctx.maxGen) && (ctx.pos < m_options.maxContextTokens); ++step) {
        if (m_shutdownRequested.load(std::memory_order_relaxed)) {
            ctx.cancelled = true;
            ctx.stopLoop  = true;
            break;
        }
        const json::JsonConstraint* activeConstraint                        = (ctx.jsonConstraint.has_value() && ctx.constraintActive) ? &(*ctx.jsonConstraint) : nullptr;
        const std::expected<std::uint32_t, herald::types::APIError> sampled = sampleNextTokenOnDevice(ctx.sampling, ctx.seenTokens, { }, ctx.rng, activeConstraint);
        if (!sampled) {
            return std::unexpected(sampled.error());
        }
        const std::expected<void, herald::types::APIError> ok2 = emitDecodedToken(ctx, *sampled);
        if (!ok2) {
            return std::unexpected(ok2.error());
        }
        if (ctx.stopLoop) {
            break;
        }
        if ((step + 1 < ctx.maxGen) && (ctx.pos < m_options.maxContextTokens)) {
            ctx.decodeStart                                       = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
            const std::expected<void, herald::types::APIError> ok = forwardToken(*sampled, ctx.pos++, true);
            if (!ok) {
                return std::unexpected(ok.error());
            }
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::draftMtpTokens(
    GenerateCtx& ctx,
    const std::vector<std::uint32_t>& pendingTokens,
    std::size_t draftCount,
    DraftTokenArray& drafts,
    DraftDistArray& draftDists)
{
    const std::expected<void, herald::types::APIError> ok2 = forwardMtpBatch(pendingTokens, m_bufMtpBH, ctx.mtpPos, ctx.mtpPos + 1, true);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    ctx.mtpPos += pendingTokens.size();
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    for (std::size_t k = 0; k < draftCount; ++k) {
        if (k > 0) {
            if (!m_backend->copyBuffer(m_bufMtpHidden, m_bufNorm, hiddenBytes)
                || !forwardMtpToken(drafts[k - 1], m_bufMtpHidden, ctx.mtpPos + k - 1, ctx.mtpPos + k, true)) {
                return std::unexpected(runnerError("MTP chained draft failed"));
            }
        }
        const std::span<const std::uint32_t> extraSeen(drafts.data(), k);
        if (ctx.isGreedy) {
            const std::expected<std::uint32_t, herald::types::APIError> dk = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, extraSeen, ctx.rng);
            if (!dk) {
                return std::unexpected(dk.error());
            }
            drafts[k] = *dk;
        } else {
            const std::expected<void, herald::types::APIError> ok = buildSamplingDistribution(ctx.sampling, ctx.seenTokens, extraSeen, draftDists[k]);
            if (!ok) {
                return std::unexpected(ok.error());
            }
            drafts[k] = sampleFromDist(draftDists[k], ctx.rng);
        }
    }
    return { };
}

std::expected<Qwen35ModelRunner::VerifyResult, herald::types::APIError> Qwen35ModelRunner::verifyMtpDrafts(
    GenerateCtx& ctx,
    std::size_t draftCount,
    const DraftTokenArray& drafts,
    const DraftDistArray& draftDists)
{
    TokenProbList targetDist;
    std::size_t accepted     = 0;
    std::uint32_t bonusToken = 0;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (std::size_t s = 0; s <= draftCount; ++s) {
        if (!this->m_backend->copyFloatSlice(m_bufLogits, m_bufVerifyLogits, s * m_config.vocabSize, m_config.vocabSize)) {
            return std::unexpected(runnerError("MTP verify logit slice failed"));
        }
        const std::span<const std::uint32_t> extraSeen(drafts.data(), s);
        if (ctx.isGreedy) {
            const std::expected<std::uint32_t, herald::types::APIError> tId = sampleNextTokenOnDevice(ctx.greedySampling, ctx.seenTokens, extraSeen, ctx.rng);
            if (!tId) {
                return std::unexpected(tId.error());
            }
            if ((s < draftCount) && (*tId == drafts[s])) {
                ++accepted;
                continue;
            }
            bonusToken = *tId;
            break;
        }
        const std::expected<void, herald::types::APIError> ok = buildSamplingDistribution(ctx.sampling, ctx.seenTokens, extraSeen, targetDist);
        if (!ok) {
            return std::unexpected(ok.error());
        }
        if (s == draftCount) {
            bonusToken = sampleFromDist(targetDist, ctx.rng);
            break;
        }
        const double qD = lookupProb(draftDists[s], drafts[s]);
        if ((qD > 0.0) && (u(ctx.rng) * qD < lookupProb(targetDist, drafts[s]))) {
            ++accepted;
            continue;
        }
        bonusToken = resampleResidual(targetDist, draftDists[s], ctx.rng);
        break;
    }
    return VerifyResult { accepted, bonusToken };
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runMtpVerifyCycle(
    GenerateCtx& ctx,
    std::size_t draftCount,
    std::vector<std::uint32_t>& pendingTokens)
{
    DraftTokenArray drafts { };
    DraftDistArray draftDists;
    const std::expected<void, herald::types::APIError> ok3 = draftMtpTokens(ctx, pendingTokens, draftCount, drafts, draftDists);
    if (!ok3) {
        return std::unexpected(ok3.error());
    }
    m_lastMtpStats.draftsProposed += draftCount;
    m_mtpDraftsProposedTotal.fetch_add(draftCount, std::memory_order_relaxed);
    std::array<std::uint32_t, maxMtpDrafts + 1> verifyIds { };
    verifyIds[0] = pendingTokens.back();
    std::copy_n(drafts.data(), draftCount, verifyIds.data() + 1);
    const std::expected<void, herald::types::APIError> ok2 = forwardBatchVerify(std::span<const std::uint32_t>(verifyIds.data(), draftCount + 1), ctx.pos);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::expected<VerifyResult, herald::types::APIError> vr = verifyMtpDrafts(ctx, draftCount, drafts, draftDists);
    if (!vr) {
        return std::unexpected(vr.error());
    }
    const std::size_t accepted = vr->first;
    this->m_lastMtpStats.draftsAccepted += accepted;
    this->m_mtpDraftsAcceptedTotal.fetch_add(accepted, std::memory_order_relaxed);
    pendingTokens.clear();
    for (std::size_t s = 0; (s < accepted) && hasEmitBudget(ctx.stopLoop, ctx.completionTokens, ctx.maxGen); ++s) {
        pendingTokens.push_back(drafts[s]);
        const std::expected<void, herald::types::APIError> ok = emitDecodedToken(ctx, drafts[s]);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    if (hasEmitBudget(ctx.stopLoop, ctx.completionTokens, ctx.maxGen)) {
        pendingTokens.push_back(vr->second);
        const std::expected<void, herald::types::APIError> ok = emitDecodedToken(ctx, vr->second);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    if ((accepted < draftCount) && !restoreRecurrentSnapshot(accepted)) {
        return std::unexpected(runnerError("MTP snapshot rollback failed"));
    }
    ctx.pos += (accepted + 1);
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    return syncMtpHiddenIfPending(*m_backend, !pendingTokens.empty(), m_bufMtpBH, m_bufBNorm, (accepted + 1) * hiddenBytes) ? std::expected<void, herald::types::APIError> { } : std::unexpected(runnerError("MTP hidden batch sync failed"));
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runMtpDecodeLoop(GenerateCtx& ctx)
{
    const std::expected<std::uint32_t, herald::types::APIError> firstTok = sampleNextTokenOnDevice(ctx.sampling, ctx.seenTokens, { }, ctx.rng);
    if (!firstTok) {
        return std::unexpected(firstTok.error());
    }
    const std::expected<void, herald::types::APIError> ok2 = emitDecodedToken(ctx, *firstTok);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::size_t hiddenBytes = static_cast<std::size_t>(m_config.hiddenDim) * sizeof(float);
    std::vector<std::uint32_t> pendingTokens { *firstTok };
    if (!m_backend->copyBuffer(m_bufMtpBH, m_bufMtpLastHidden, hiddenBytes)) {
        return std::unexpected(runnerError("MTP hidden copy failed"));
    }
    while (!ctx.stopLoop && (ctx.completionTokens < ctx.maxGen) && (ctx.pos < m_options.maxContextTokens)) {
        if (checkLoopShutdown(m_shutdownRequested, ctx.cancelled, ctx.stopLoop)) {
            break;
        }
        ctx.decodeStart              = ctx.decodeStart.value_or(std::chrono::steady_clock::now());
        const std::size_t draftCount = computeMtpDraftCount(m_options.maxContextTokens, ctx.pos, ctx.maxGen - ctx.completionTokens, m_mtpDraftCount);
        if (draftCount == 0) {
            if (!forwardToken(pendingTokens.back(), ctx.pos++, true)) {
                return std::unexpected(runnerError("MTP tail token failed"));
            }
            const std::expected<std::uint32_t, herald::types::APIError> sampled = sampleNextTokenOnDevice(ctx.sampling, ctx.seenTokens, { }, ctx.rng);
            return sampled ? emitDecodedToken(ctx, *sampled) : std::unexpected(sampled.error());
        }
        const std::expected<void, herald::types::APIError> ok = runMtpVerifyCycle(ctx, draftCount, pendingTokens);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    }
    return { };
}

void Qwen35ModelRunner::flushDecodeParsers(GenerateCtx& ctx) const
{
    if (!ctx.cancelled && (*ctx.onToken != nullptr)) {
        dispatchThinkingEvents(ctx, ctx.thinkingParser.flush());
    }
    if (ctx.toolParser.has_value() && !ctx.cancelled) {
        if (*ctx.onToken) {
            for (const herald::types::TokenEvent& ev : ctx.toolParser->flush()) {
                if (!(*ctx.onToken)(ev)) {
                    ctx.cancelled = true;
                    break;
                }
            }
        }
        if ((ctx.toolParser->emittedToolCalls() > 0) && (ctx.reason == herald::types::FinishReason::Stop)) {
            ctx.reason = herald::types::FinishReason::ToolCalls;
        }
    }
    if (!ctx.cancelled && (*ctx.onToken != nullptr)) {
        (void)(*ctx.onToken)(herald::types::TokenEvent { .text = "", .isFinal = true, .finishReason = ctx.reason });
    }
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::configureDecodeContext(GenerateCtx& ctx, bool effectiveThinking)
{
    const herald::types::ChatCompletionRequest& request = *ctx.request;
    const std::uint64_t remCtx                          = (m_options.maxContextTokens > ctx.promptIds.size()) ? static_cast<std::uint64_t>(m_options.maxContextTokens - ctx.promptIds.size()) : 1ULL;
    const std::uint64_t defaultCap                      = (m_options.defaultMaxTokens > 0U) ? std::min<std::uint64_t>(m_options.defaultMaxTokens, remCtx) : remCtx;
    ctx.maxGen                                          = request.maxTokens ? std::min<std::uint64_t>(*request.maxTokens, remCtx) : defaultCap;
    ctx.sampling                                        = SamplingParams { .temperature = request.temperature.value_or(0.0), .topP = request.topP.value_or(1.0), .minP = request.minP.value_or(0.0), .topK = request.topK, .presencePenalty = request.presencePenalty.value_or(0.0), .repetitionPenalty = request.repetitionPenalty.value_or(1.0) };
    ctx.greedySampling                                  = SamplingParams { .temperature = 0.0, .topP = 1.0, .minP = 0.0, .topK = ctx.sampling.topK, .presencePenalty = ctx.sampling.presencePenalty, .repetitionPenalty = ctx.sampling.repetitionPenalty };
    ctx.isGreedy                                        = (ctx.sampling.temperature <= 1e-6);
    ctx.rng.seed(request.seed ? static_cast<std::uint64_t>(*request.seed) : m_options.seed.value_or(0x486572616C64ULL));
    const bool toolsActive = !request.tools.empty() && (request.toolChoiceMode != herald::types::ToolChoiceMode::None);
    if (toolsActive) {
        ctx.toolParser.emplace(request.tools, std::to_string(request.seed ? static_cast<std::uint64_t>(*request.seed) : (m_nextToolCallBatchId.fetch_add(1, std::memory_order_relaxed) + 1)));
    }
    return initGenerateConstraint(ctx, toolsActive, effectiveThinking);
}

std::expected<ModelRunner::GenerationOutput, herald::types::APIError> Qwen35ModelRunner::generate(
    const herald::types::ChatCompletionRequest& request)
{
    GenerationOutput output;
    const std::expected<herald::types::TokenUsage, herald::types::APIError> usage = generateStreaming(request, [&](const herald::types::TokenEvent& ev) {
        output.events.push_back(ev);
        return true;
    });
    if (!usage) {
        return std::unexpected(usage.error());
    }
    output.usage = *usage;
    return output;
}

std::expected<void, herald::types::APIError> Qwen35ModelRunner::runActiveDecodeMode(GenerateCtx& ctx)
{
    const bool draftlessAllowed = m_options.specConfig.enabled() && speculative::supportsDraftless(static_cast<float>(ctx.sampling.temperature), ctx.jsonConstraint.has_value());
    const DecodeMode mode       = selectDecodeMode(m_mtp.loaded, ctx.jsonConstraint.has_value(), ctx.maxGen, draftlessAllowed);
    switch (mode) {
    case DecodeMode::Draftless:
        return this->runDraftlessDecodeLoop(ctx);
    case DecodeMode::Mtp:
        return runMtpDecodeLoop(ctx);
    case DecodeMode::Standard:
        return runStandardDecodeLoop(ctx);
    default:
        return runStandardDecodeLoop(ctx);
    }
}

std::expected<herald::types::TokenUsage, herald::types::APIError> Qwen35ModelRunner::generateStreaming(
    const herald::types::ChatCompletionRequest& request,
    const TokenCallback& onToken)
{
    std::lock_guard<std::mutex> lock(m_execMutex);
    const bool effectiveThinking                       = request.enableThinking.value_or(m_options.enableThinking);
    const herald::types::FormattedChatPrompt formatted = herald::types::formatQwen35ChatPrompt(request, effectiveThinking);
    GenerateCtx ctx;
    ctx.request        = &request;
    ctx.onToken        = &onToken;
    ctx.promptIds      = m_tokenizer->encode(formatted.fullPrompt);
    ctx.thinkingParser = herald::types::StreamingThinkingParser(formatted.startsInThinking);
    if (isPromptLengthInvalid(ctx.promptIds.size(), m_options.maxContextTokens)) {
        return std::unexpected(herald::types::makeApiError(http::StatusCode::BadRequest, "Prompt token count exceeds configured context window", "invalid_request_error", "context_length_exceeded"));
    }
    const std::chrono::steady_clock::time_point prefillStart         = std::chrono::steady_clock::now();
    m_lastMtpStats                                                   = MtpStats { };
    m_lastSpecStats                                                  = { };
    const std::expected<std::size_t, herald::types::APIError> offset = restoreOrResetPrefix(ctx);
    if (!offset) {
        return std::unexpected(offset.error());
    }
    if (!runPrefillLoop(ctx, *offset, buildPrefixCheckpoints(formatted, ctx.promptIds))) {
        return std::unexpected(runnerError("Prefill execution failed"));
    }
    ctx.prefillUs                                          = elapsedUsSince(prefillStart);
    const std::expected<void, herald::types::APIError> ok2 = configureDecodeContext(ctx, effectiveThinking);
    if (!ok2) {
        return std::unexpected(ok2.error());
    }
    const std::expected<void, herald::types::APIError> dec = runActiveDecodeMode(ctx);
    if (!dec) {
        return std::unexpected(dec.error());
    }
    const std::uint64_t decodeUs = ctx.decodeStart ? elapsedUsSince(*ctx.decodeStart) : 0ULL;
    flushDecodeParsers(ctx);
    const std::expected<herald::types::TokenUsage, http::StatusCode> usage = herald::types::makeTokenUsage(static_cast<std::uint64_t>(ctx.promptIds.size()), ctx.completionTokens, ctx.cachedPromptTokens, ctx.prefillUs, decodeUs);
    return usage ? std::expected<herald::types::TokenUsage, herald::types::APIError>(*usage) : std::unexpected(runnerError("Token usage accounting overflow", "usage_overflow"));
}

} // namespace herald::runner
