// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
#include "gguf/Quant.hpp"
#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <sys/mman.h>
#include <unordered_set>

namespace herald::runner {

namespace detail {

    /// @brief Builds a pre-commit HTTP 500 `APIError` for `Qwen4ExpModelRunner` failures (`REQ-004-01`, `REQ-019-01`).
    herald::types::APIError runnerError(std::string message, std::string code)
    {
        return herald::types::makeApiError(http::StatusCode::InternalServerError, std::move(message), "server_error", std::move(code));
    }

    /// @brief Computes `1 / (1 + exp(-x))` (`REQ-019-01`).
    float sigmoid(float x) noexcept
    {
        return 1.0F / (1.0F + std::exp(-x));
    }

    /// @brief Computes `x * sigmoid(x)` (`REQ-019-01`).
    float silu(float x) noexcept
    {
        return x / (1.0F + std::exp(-x));
    }

    /// @satisfies REQ-019-06
    [[nodiscard]] std::size_t proportionalShare(std::size_t weight, std::size_t totalWeight, std::size_t amount) noexcept
    {
        if ((totalWeight == 0) || (weight == 0) || (amount == 0)) {
            return 0;
        }
        if (weight >= totalWeight) {
            return amount;
        }
        const long double ratio  = static_cast<long double>(weight) / static_cast<long double>(totalWeight);
        const long double scaled = ratio * static_cast<long double>(amount);
        if (scaled <= 0.0L) {
            return 0;
        }
        const long double maxAmount = static_cast<long double>(amount);
        if (scaled >= maxAmount) {
            return amount;
        }
        return static_cast<std::size_t>(scaled);
    }

    /// @satisfies REQ-008
    void releaseComputeBuffer(compute::Backend& backend, compute::BufferId& id) noexcept
    {
        herald::runner::releaseComputeBuffer(backend, id);
    }

    /// @satisfies REQ-008
    void releaseComputeBufferId(compute::Backend& backend, compute::BufferId id) noexcept
    {
        herald::runner::releaseComputeBufferId(backend, id);
    }

    /// @brief Clamps MoE worker thread count into `[1, 16]` (`REQ-019-01`).
    std::size_t resolveMoeThreads(std::size_t requested) noexcept
    {
        const std::size_t raw = (requested == 0) ? static_cast<std::size_t>(std::thread::hardware_concurrency()) : requested;
        return std::min<std::size_t>(std::max<std::size_t>(raw, 1), 16);
    }

    /// @satisfies REQ-019-04
    void groupedRmsNorm(const float* x, std::span<const float> w, const GroupedNormShape& shape, float* out) noexcept
    {
        const bool broadcast = (w.size() == shape.groupSize);
        for (std::size_t g = 0; g < shape.groups; ++g) {
            const std::size_t base = g * shape.groupSize;
            float sumSq            = 0.0F;
            for (std::size_t i = 0; i < shape.groupSize; ++i) {
                sumSq += x[base + i] * x[base + i];
            }
            const float inv = 1.0F / std::sqrt(sumSq / static_cast<float>(shape.groupSize) + shape.eps);
            for (std::size_t i = 0; i < shape.groupSize; ++i) {
                out[base + i] = x[base + i] * inv * w[broadcast ? i : (base + i)];
            }
        }
    }

} // namespace detail

namespace {

    using ApiVoid   = std::expected<void, herald::types::APIError>;
    using ApiBuf    = std::expected<compute::BufferId, herald::types::APIError>;
    using ApiSpan   = std::expected<std::span<const std::byte>, herald::types::APIError>;
    using ApiConfig = std::expected<Qwen4ExpConfig, herald::types::APIError>;
    using ApiRunner = std::expected<std::unique_ptr<Qwen4ExpModelRunner>, herald::types::APIError>;

    /// @brief Dequantizes one sequence of `Block` elements into `out` (`REQ-019-01`, `GGUF-003`).
    /// @tparam Block Quantized block struct type.
    /// @tparam ElemCount Number of floats decoded per block.
    /// @tparam Decoder Callable accepting `(const Block&, std::span<float, ElemCount>)`.
    /// @param[in] src Source raw bytes.
    /// @param[in] count Total element count.
    /// @param[in] blockBytes Encoded byte size per block.
    /// @param[out] out Destination float buffer.
    /// @param[in] decode Per-block decoder function.
    /// @throws None (noexcept).
    template <typename Block, std::size_t ElemCount, typename Decoder>
    void dequantizeBlocks(const std::byte* src, std::size_t count, std::size_t blockBytes, float* out, Decoder decode) noexcept
    {
        const std::size_t blocks = count / ElemCount;
        for (std::size_t b = 0; b < blocks; ++b) {
            Block blk { };
            std::memcpy(&blk, src + b * blockBytes, sizeof(blk));
            decode(blk, std::span<float, ElemCount>(out + b * ElemCount, ElemCount));
        }
    }

    /// @brief Dequantizes `F32`, `F16`, and `BF16` rows (`REQ-019-01`).
    /// @param[in] src Source bytes.
    /// @param[in] type Element format.
    /// @param[in] count Element count.
    /// @param[out] out Destination float buffer.
    /// @return `true` if handled.
    /// @throws None (noexcept).
    [[nodiscard]] bool dequantizeFloatRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        if (type == gguf::TensorType::F32) {
            std::memcpy(out, src, count * sizeof(float));
            return true;
        }
        if ((type != gguf::TensorType::F16) && (type != gguf::TensorType::BF16)) {
            return false;
        }
        for (std::size_t i = 0; i < count; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + i * 2, sizeof(bits));
            out[i] = (type == gguf::TensorType::F16) ? gguf::fp16ToFloat32(bits) : gguf::bf16ToFloat32(bits);
        }
        return true;
    }

    /// @brief Dequantizes `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` rows (`REQ-019-01`).
    /// @param[in] src Source bytes.
    /// @param[in] type Quantized block format.
    /// @param[in] count Element count.
    /// @param[out] out Destination float buffer.
    /// @return `true` if handled.
    /// @throws None (noexcept).
    /// @brief Dequantizes sub-4-bit `IQ*` row bytes into `out` (`REQ-019-01`, `GGUF-003`).
    [[nodiscard]] bool dequantizeSub4IqRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        switch (type) {
        case gguf::TensorType::IQ2_XXS:
            dequantizeBlocks<gguf::BlockIQ2XXS, gguf::superBlockElements>(src, count, gguf::iq2XxsBlockBytes, out, gguf::dequantizeIQ2XXS);
            return true;
        case gguf::TensorType::IQ2_XS:
            dequantizeBlocks<gguf::BlockIQ2XS, gguf::superBlockElements>(src, count, gguf::iq2XsBlockBytes, out, gguf::dequantizeIQ2XS);
            return true;
        case gguf::TensorType::IQ2_S:
            dequantizeBlocks<gguf::BlockIQ2S, gguf::superBlockElements>(src, count, gguf::iq2SBlockBytes, out, gguf::dequantizeIQ2S);
            return true;
        case gguf::TensorType::IQ3_XXS:
            dequantizeBlocks<gguf::BlockIQ3XXS, gguf::superBlockElements>(src, count, gguf::iq3XxsBlockBytes, out, gguf::dequantizeIQ3XXS);
            return true;
        case gguf::TensorType::IQ3_S:
            dequantizeBlocks<gguf::BlockIQ3S, gguf::superBlockElements>(src, count, gguf::iq3SBlockBytes, out, gguf::dequantizeIQ3S);
            return true;
        case gguf::TensorType::IQ1_M:
            dequantizeBlocks<gguf::BlockIQ1M, gguf::superBlockElements>(src, count, gguf::iq1MBlockBytes, out, gguf::dequantizeIQ1M);
            return true;
        default:
            return false;
        }
    }

    /// @brief Dequantises `Q2_0`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` rows (`REQ-019-35`).
    /// @param[in] src Source bytes.
    /// @param[in] type Quantised block format.
    /// @param[in] count Element count.
    /// @param[out] out Destination float buffer.
    /// @return `true` if handled.
    /// @throws None (noexcept).
    /// @satisfies REQ-019-35
    [[nodiscard]] bool dequantizeQuantRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        switch (type) {
        case gguf::TensorType::Q2_0:
            dequantizeBlocks<gguf::BlockQ20, gguf::q20BlockElements>(src, count, gguf::q20BlockBytes, out, gguf::dequantizeQ20);
            return true;
        case gguf::TensorType::Q8_0:
            dequantizeBlocks<gguf::BlockQ80, gguf::q80BlockElements>(src, count, gguf::q80BlockBytes, out, gguf::dequantizeQ80);
            return true;
        case gguf::TensorType::IQ4_NL:
            dequantizeBlocks<gguf::BlockIQ4NL, gguf::iq4NlBlockElements>(src, count, gguf::iq4NlBlockBytes, out, gguf::dequantizeIQ4NL);
            return true;
        case gguf::TensorType::IQ4_XS:
            dequantizeBlocks<gguf::BlockIQ4XS, gguf::iq4XsBlockElements>(src, count, gguf::iq4XsBlockBytes, out, gguf::dequantizeIQ4XS);
            return true;
        case gguf::TensorType::Q4_K:
            dequantizeBlocks<gguf::BlockQ4K, gguf::superBlockElements>(src, count, gguf::q4KBlockBytes, out, gguf::dequantizeQ4K);
            return true;
        case gguf::TensorType::Q5_K:
            dequantizeBlocks<gguf::BlockQ5K, gguf::superBlockElements>(src, count, gguf::q5KBlockBytes, out, gguf::dequantizeQ5K);
            return true;
        case gguf::TensorType::Q6_K:
            dequantizeBlocks<gguf::BlockQ6K, gguf::superBlockElements>(src, count, gguf::q6KBlockBytes, out, gguf::dequantizeQ6K);
            return true;
        default:
            return dequantizeSub4IqRow(src, type, count, out);
        }
    }

} // namespace

namespace detail {

    /// @satisfies REQ-019-08
    [[nodiscard]] bool dequantizeRow(const std::byte* src, gguf::TensorType type, std::size_t count, float* out) noexcept
    {
        return dequantizeFloatRow(src, type, count, out) || dequantizeQuantRow(src, type, count, out);
    }

} // namespace detail

} // namespace herald::runner
