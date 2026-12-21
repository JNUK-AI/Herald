#pragma once

#include "gguf/Types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

/// @brief Reusable, pluggable compute-backend HAL and portable CPU reference backend.
/// @details Isolated under `lib/compute/` per `REQ-010` with zero dependencies on Herald headers
///          and zero third-party C/C++ libraries (`REQ-007`, `ISO/IEC 14882:2024`; links only sibling
///          `lib/gguf` for `Q4_K`/`Q6_K` block definitions). Formal model and requirements reside in
///          `lib/compute/model/` (`REQ-011`, `COMP-001`..`COMP-004`), scoped strictly to Herald's
///          `REQ-008` and `REQ-009`.
namespace Compute {

/// @brief Execution target category implemented by a `Backend` (`REQ-008`, `COMP-001`).
/// @details Mirrors `ComputeTypes::BackendKind` in `lib/compute/model/ComputeModel.sysml`.
enum class BackendKind : std::uint8_t {
    CpuReference, ///< Portable C++23 CPU reference backend (ground-truth oracle).
    OpenCL, ///< Dynamic `dlopen` OpenCL 1.2/3.0 backend (`gfx1200`, Polaris, Kepler, Maxwell).
    Metal, ///< Native Apple Metal backend (Apple M1).
    NativeGfx1200 ///< Optional native AMD `gfx1200` Wave32 / 16x16x16 WMMA backend.
};

/// @brief Kernel selection policy for compute backends (`REQ-008`, `COMP-005`, `OCL-005`).
enum class KernelProfile : std::uint8_t {
    Auto, ///< Select the best matching hardware/model-specific kernel profile with fallback to `Generic`.
    Generic ///< Force portable generic kernels without hardware-specific overrides.
};

/// @brief Descriptive metadata identifying a concrete `Backend` instance (`REQ-008`).
struct BackendInfo {
    BackendKind kind { BackendKind::CpuReference }; ///< Backend target classification.
    std::string name; ///< Short backend name (e.g., `"cpu-generic"`, `"cpu-x86_64-generic"`).
    std::string deviceName; ///< Device description string.
    std::string kernelProfile { "generic" }; ///< Active kernel hierarchy profile (e.g., `"generic"`, `"x86_64/generic"`, `"amd/gfx1200"`).
};

/// @brief Opaque handle identifying a backend-allocated buffer (`COMP-001`).
struct BufferId {
    std::uint64_t value { 0 }; ///< Monotonic non-zero handle; `0` is invalid.

    /// @brief Compares two buffer handles for equality.
    /// @param[in] lhs First handle.
    /// @param[in] rhs Second handle.
    /// @return `true` if both handles refer to the same ID.
    /// @throws None (noexcept).
    friend bool operator==(const BufferId& lhs, const BufferId& rhs) noexcept = default;
};

/// @brief Element storage format for active on-device KV caches (`REQ-008`, `REQ-009`, `COMP-003`).
/// @details Values match the `uint kv_type` discriminants consumed by OpenCL C 1.2 kernels in
///          `lib/opencl/kernels/generic/Common.cl`. `Q8_0` and `Q4_0` require `headDim % 32 == 0`
///          so every head row starts on a 32-element block boundary.
enum class KvCacheType : std::uint8_t {
    F32 = 0, ///< Unquantized IEEE 754 binary32 (`4` bytes per element).
    F16 = 1, ///< IEEE 754 binary16 half precision (`2` bytes per element).
    Q8_0 = 2, ///< `GGUF` `Q8_0` symmetric 8-bit blocks (`34` bytes per `32` elements).
    Q4_0 = 3 ///< `GGUF` `Q4_0` signed 4-bit blocks (`18` bytes per `32` elements).
};

/// @brief Computes the encoded byte size of a single KV cache token row (`REQ-009`, `COMP-003`).
/// @details Exhaustive `switch` without `default:` (`-Werror=switch`, `ISO/IEC 14882:2024`).
///          Returns `0` if `kvDim` is `0`, overflows `std::size_t`, or is not divisible by `32`
///          for block-quantized formats (`Q8_0`, `Q4_0`).
/// @param[in] type Active KV cache storage format.
/// @param[in] kvDim Number of scalar elements per token row (`numKVHeads * headDim`).
/// @return Row byte length on success, or `0` when `kvDim` is invalid for `type`.
/// @throws None (noexcept).
[[nodiscard]] inline std::size_t kvCacheRowBytes(KvCacheType type, std::size_t kvDim) noexcept
{
    if (kvDim == 0)
        return 0;
    constexpr std::size_t maxSize = ~std::size_t { 0 };
    switch (type) {
    case KvCacheType::F32:
        return (kvDim > maxSize / sizeof(float)) ? 0 : kvDim * sizeof(float);
    case KvCacheType::F16:
        return (kvDim > maxSize / sizeof(std::uint16_t)) ? 0 : kvDim * sizeof(std::uint16_t);
    case KvCacheType::Q8_0:
        if (kvDim % 32 != 0)
            return 0;
        return ((kvDim / 32) > maxSize / 34) ? 0 : (kvDim / 32) * 34;
    case KvCacheType::Q4_0:
        if (kvDim % 32 != 0)
            return 0;
        return ((kvDim / 32) > maxSize / 18) ? 0 : (kvDim / 32) * 18;
    }
    return 0;
}

/// @brief Sentinel representing an unallocated or invalid `BufferId`.
inline constexpr BufferId invalidBufferId { 0 };

/// @brief Recoverable buffer and kernel-dispatch error codes (`COMP-001`, `COMP-002`, `COMP-003`).
enum class ErrorCode : std::uint8_t {
    InvalidSize, ///< Allocation or transfer byte size is zero or overflows.
    InvalidBuffer, ///< Buffer handle is unknown or already freed (`NoDispatchAfterFreeInv`).
    OutOfBounds, ///< Transfer or kernel access exceeds the allocated buffer byte size.
    InvalidShape, ///< Tensor dimensions are zero, incompatible, or violate block alignment.
    InvalidParameter, ///< Scalar parameter is invalid (e.g., `eps <= 0`, non-finite scale).
    NotSupported, ///< Optional operator is not implemented by this backend.
    BackendFailure ///< Underlying driver or runtime reported an execution error.
};

/// @brief Converts an `ErrorCode` enumerator to a human-readable diagnostic string.
/// @details Exhaustive `switch` without `default:` (`-Werror=switch`, `ISO/IEC 14882:2024`).
/// @param[in] code Error code to describe.
/// @return Static string view describing the failure.
/// @throws None (noexcept).
[[nodiscard]] inline std::string_view describeError(ErrorCode code) noexcept
{
    switch (code) {
    case ErrorCode::InvalidSize:
        return "Buffer size must be positive and non-overflowing";
    case ErrorCode::InvalidBuffer:
        return "Buffer handle is invalid or already freed";
    case ErrorCode::OutOfBounds:
        return "Buffer access exceeds allocated bounds";
    case ErrorCode::InvalidShape:
        return "Tensor shape is invalid or misaligned for operator";
    case ErrorCode::InvalidParameter:
        return "Operator scalar parameter is invalid";
    case ErrorCode::NotSupported:
        return "Operator is not supported by this compute backend";
    case ErrorCode::BackendFailure:
        return "Compute backend execution failure";
    }
    return "Unknown compute error";
}

/// @brief Abstract pluggable compute-backend HAL for Qwen3.5-4B inference (`REQ-008`, `REQ-009`).
/// @details Exposes the minimal primitive surface required by hybrid Gated DeltaNet + full GQA
///          transformer layers: buffer management, `add`, `rmsNorm`, `siluMul`, `softmax`, `rope`,
///          `matVecF32`, `matVecQ4K`, `matVecQ6K`, `gatedDeltaNetStep`, and `gqaAttention`.
class Backend {
public:
    /// @brief Virtual destructor releasing backend resources.
    virtual ~Backend() = default;

    /// @brief Returns metadata describing this backend and active device.
    /// @return Const reference to `BackendInfo`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual const BackendInfo& info() const noexcept = 0;

    /// @brief Returns total device global memory in bytes (`0` if unknown or host-only, `REQ-008`, `REQ-019`).
    /// @return Global memory capacity in bytes.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::size_t deviceGlobalMemBytes() const noexcept { return 0; }

    /// @brief Allocates a device/host buffer of `byteSize` bytes (`COMP-001`).
    /// @param[in] byteSize Positive allocation size in bytes.
    /// @return Allocated `BufferId`, or `ErrorCode::InvalidSize`.
    /// @throws std::bad_alloc if host backing storage fails.
    [[nodiscard]] virtual std::expected<BufferId, ErrorCode> allocate(std::size_t byteSize) = 0;

    /// @brief Releases a previously allocated buffer (`COMP-001`).
    /// @param[in] id Buffer handle to free.
    /// @return Empty expected on success, or `ErrorCode::InvalidBuffer`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> free(BufferId id) noexcept = 0;

    /// @brief Returns the allocated byte length of `id`.
    /// @param[in] id Buffer handle to query.
    /// @return Byte size on success, or `ErrorCode::InvalidBuffer`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<std::size_t, ErrorCode> bufferSize(BufferId id) const noexcept = 0;

    /// @brief Copies host bytes into `dst` starting at `dstOffset` (`COMP-001`).
    /// @param[in] dst Destination buffer handle.
    /// @param[in] src Source host bytes.
    /// @param[in] dstOffset Byte offset inside `dst`.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> upload(
        BufferId dst,
        std::span<const std::byte> src,
        std::size_t dstOffset = 0) noexcept = 0;

    /// @brief Copies bytes from `src` starting at `srcOffset` into host span `dst` (`COMP-001`).
    /// @param[in] src Source buffer handle.
    /// @param[out] dst Destination host span.
    /// @param[in] srcOffset Byte offset inside `src`.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> download(
        BufferId src,
        std::span<std::byte> dst,
        std::size_t srcOffset = 0) const noexcept = 0;

    /// @brief Element-wise addition: `dst[i] = a[i] + b[i]` (`COMP-003`).
    /// @param[in] dst Output float buffer (`count` floats).
    /// @param[in] a First input float buffer (`count` floats).
    /// @param[in] b Second input float buffer (`count` floats).
    /// @param[in] count Number of float elements.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> add(
        BufferId dst,
        BufferId a,
        BufferId b,
        std::size_t count) noexcept = 0;

    /// @brief Root Mean Square Layer Normalization: `dst[i] = x[i] / rms(x) * weight[i]` (`COMP-003`).
    /// @param[in] dst Output float buffer (`count` floats).
    /// @param[in] x Input float buffer (`count` floats).
    /// @param[in] weight Scale float buffer (`count` floats).
    /// @param[in] count Vector length (`> 0`).
    /// @param[in] eps Positive numerical stability epsilon (`> 0`, finite).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> rmsNorm(
        BufferId dst,
        BufferId x,
        BufferId weight,
        std::size_t count,
        float eps) noexcept = 0;

    /// @brief Fused SwiGLU activation: `dst[i] = silu(gate[i]) * up[i]` (`COMP-003`).
    /// @param[in] dst Output float buffer (`count` floats).
    /// @param[in] gate Gate projection float buffer (`count` floats).
    /// @param[in] up Up projection float buffer (`count` floats).
    /// @param[in] count Vector length (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> siluMul(
        BufferId dst,
        BufferId gate,
        BufferId up,
        std::size_t count) noexcept = 0;

    /// @brief Numerically stable softmax over `count` floats (`COMP-003`).
    /// @param[in] dst Output probability buffer (`count` floats).
    /// @param[in] x Input logit buffer (`count` floats).
    /// @param[in] count Vector length (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> softmax(
        BufferId dst,
        BufferId x,
        std::size_t count) noexcept = 0;

    /// @brief Applies half-split (NeoX) Rotary Positional Embedding across `numHeads` heads (`COMP-003`).
    /// @details Supports partial RoPE (`rotaryDim > 0 && rotaryDim <= headDim`): dimensions `[0, rotaryDim)`
    ///          are rotated in half-split pairs while `[rotaryDim, headDim)` pass through unchanged.
    ///          Passing `rotaryDim == 0` rotates the entire `headDim`.
    /// @param[in] dst Output buffer (`numHeads * headDim` floats).
    /// @param[in] src Input buffer (`numHeads * headDim` floats).
    /// @param[in] numHeads Number of attention heads (`> 0`).
    /// @param[in] headDim Per-head dimension (must be positive and even).
    /// @param[in] position Token sequence position index.
    /// @param[in] thetaBase RoPE frequency base (`> 0`, finite).
    /// @param[in] rotaryDim Optional number of leading rotated dimensions (`0` means `headDim`; must be even and `<= headDim`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> rope(
        BufferId dst,
        BufferId src,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t position,
        float thetaBase,
        std::size_t rotaryDim = 0) noexcept = 0;

    /// @brief Matrix-vector multiply over row-major FP32 weights: `dst[r] = sum_c W[r, c] * vec[c]` (`COMP-002`).
    /// @param[in] dst Output float buffer (`rows` floats).
    /// @param[in] weights Row-major FP32 matrix (`rows * cols` floats).
    /// @param[in] vec Input float vector (`cols` floats).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matVecF32(
        BufferId dst,
        BufferId weights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept = 0;

    /// @brief Matrix-vector multiply over `Q4_K` super-block weights (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`rows` floats).
    /// @param[in] q4kWeights Packed `Q4_K` blocks (`rows * (cols / 256)` blocks of 144 bytes).
    /// @param[in] vec Input float vector (`cols` floats).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (must be positive multiple of `256`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matVecQ4K(
        BufferId dst,
        BufferId q4kWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept = 0;

    /// @brief Matrix-vector multiply over `Q5_K` super-block weights (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`rows` floats).
    /// @param[in] q5kWeights Packed `Q5_K` blocks (`rows * (cols / 256)` blocks of 176 bytes).
    /// @param[in] vec Input float vector (`cols` floats).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (must be positive multiple of `256`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matVecQ5K(
        BufferId dst,
        BufferId q5kWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept = 0;

    /// @brief Matrix-vector multiply over `Q6_K` super-block weights (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`rows` floats).
    /// @param[in] q6kWeights Packed `Q6_K` blocks (`rows * (cols / 256)` blocks of 210 bytes).
    /// @param[in] vec Input float vector (`cols` floats).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (must be positive multiple of `256`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matVecQ6K(
        BufferId dst,
        BufferId q6kWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept = 0;

    /// @brief Single recurrent step of Gated DeltaNet linear attention (`REQ-009`, `COMP-003`).
    /// @details For each head `h` with state matrix `S[headDim, headDim]`:
    ///          `S <- decay[h] * S`, delta `e = v - S^T k`, `S <- S + beta[h] * (k outer e)`,
    ///          `out = S^T q`.
    /// @param[in] out Output float buffer (`numHeads * headDim` floats).
    /// @param[in,out] stateBuf Recurrent state buffer (`numHeads * headDim * headDim` floats).
    /// @param[in] q Query vector (`numHeads * headDim` floats).
    /// @param[in] k Key vector (`numHeads * headDim` floats).
    /// @param[in] v Value vector (`numHeads * headDim` floats).
    /// @param[in] decay Per-head decay factors (`numHeads` floats).
    /// @param[in] beta Per-head update step sizes (`numHeads` floats).
    /// @param[in] numHeads Number of linear-attention heads (`> 0`).
    /// @param[in] headDim Per-head state dimension (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> gatedDeltaNetStep(
        BufferId out,
        BufferId stateBuf,
        BufferId q,
        BufferId k,
        BufferId v,
        BufferId decay,
        BufferId beta,
        std::size_t numHeads,
        std::size_t headDim) noexcept = 0;

    /// @brief Single-query Grouped Query Attention over a cached KV sequence (`REQ-009`, `COMP-003`).
    /// @param[in] out Output buffer (`numQHeads * headDim` floats).
    /// @param[in] q Query buffer (`numQHeads * headDim` floats).
    /// @param[in] kCache Key cache `[seqLen, numKVHeads, headDim]` floats.
    /// @param[in] vCache Value cache `[seqLen, numKVHeads, headDim]` floats.
    /// @param[in] numQHeads Number of query heads (`> 0`, divisible by `numKVHeads`).
    /// @param[in] numKVHeads Number of key/value heads (`> 0`).
    /// @param[in] headDim Per-head dimension (`> 0`).
    /// @param[in] seqLen Number of cached tokens (`> 0`).
    /// @param[in] scale Attention dot-product scaling factor (finite, typically `1/sqrt(headDim)`).
    /// @param[in] kvType Element storage format of `kCache` and `vCache` (default `F32`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws std::bad_alloc if temporary attention score scratch allocation fails.
    [[nodiscard]] virtual std::expected<void, ErrorCode> gqaAttention(
        BufferId out,
        BufferId q,
        BufferId kCache,
        BufferId vCache,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t seqLen,
        float scale,
        KvCacheType kvType = KvCacheType::F32) = 0;

    /// @brief De-interleaves grouped `[first, second]` halves from `src` (`REQ-009`, `COMP-003`).
    /// @details For each group `g in [0, numGroups)` and element `i in [0, halfWidth)`:
    ///          `firstOut[g * halfWidth + i] = src[(2 * g) * halfWidth + i]` and
    ///          `secondOut[g * halfWidth + i] = src[(2 * g + 1) * halfWidth + i]`.
    /// @param[in] firstOut Output buffer for the first half of each group (`numGroups * halfWidth` floats).
    /// @param[in] secondOut Output buffer for the second half of each group (`numGroups * halfWidth` floats).
    /// @param[in] src Interleaved input buffer (`2 * numGroups * halfWidth` floats).
    /// @param[in] numGroups Number of interleaved groups (`> 0`).
    /// @param[in] halfWidth Number of floats in each half of a group (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> splitInterleaved(
        BufferId firstOut,
        BufferId secondOut,
        BufferId src,
        std::size_t numGroups,
        std::size_t halfWidth) noexcept = 0;

    /// @brief Applies RMSNorm independently to each head using a shared per-head weight (`REQ-009`, `COMP-003`).
    /// @details For each head `h in [0, numHeads)` and element `i in [0, headDim)`:
    ///          `dst[h * headDim + i] = src[h * headDim + i] / rms(src_h) * weight[i]`.
    /// @param[in] dst Output buffer (`numHeads * headDim` floats).
    /// @param[in] src Input buffer (`numHeads * headDim` floats).
    /// @param[in] weight Shared per-head scale buffer (`headDim` floats).
    /// @param[in] numHeads Number of heads (`> 0`).
    /// @param[in] headDim Per-head dimension (`> 0`).
    /// @param[in] eps Positive numerical stability epsilon (`> 0`, finite).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> headRmsNorm(
        BufferId dst,
        BufferId src,
        BufferId weight,
        std::size_t numHeads,
        std::size_t headDim,
        float eps) noexcept = 0;

    /// @brief Element-wise sigmoid-gated multiply: `dst[i] = a[i] * sigmoid(gate[i])` (`REQ-009`, `COMP-003`).
    /// @param[in] dst Output float buffer (`count` floats).
    /// @param[in] a Input float buffer (`count` floats).
    /// @param[in] gate Gate logit float buffer (`count` floats).
    /// @param[in] count Number of float elements (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> sigmoidMul(
        BufferId dst,
        BufferId a,
        BufferId gate,
        std::size_t count) noexcept = 0;

    /// @brief Copies one token's K and V vectors into the KV cache at `position` (`REQ-009`, `COMP-003`).
    /// @details Writes `kSrc[0..kvDim)` to `kCache[position * kvDim .. (position + 1) * kvDim)`
    ///          and `vSrc[0..kvDim)` to `vCache[position * kvDim .. (position + 1) * kvDim)`.
    /// @param[in,out] kCache Destination key cache (`>= (position + 1) * kvDim` floats).
    /// @param[in,out] vCache Destination value cache (`>= (position + 1) * kvDim` floats).
    /// @param[in] kSrc Source key vector (`kvDim` floats).
    /// @param[in] vSrc Source value vector (`kvDim` floats).
    /// @param[in] position Token sequence index in the cache.
    /// @param[in] kvDim Number of scalar elements per cached token (`numKVHeads * headDim`, `> 0`).
    /// @param[in] kvType Element storage format of `kCache` and `vCache` (default `F32`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> kvCacheAppend(
        BufferId kCache,
        BufferId vCache,
        BufferId kSrc,
        BufferId vSrc,
        std::size_t position,
        std::size_t kvDim,
        KvCacheType kvType = KvCacheType::F32) noexcept = 0;

    /// @brief Shifts causal 1D convolution state, applies depthwise weights, and activates with SiLU (`REQ-009`, `COMP-003`).
    /// @details For each channel `c in [0, convDim)`, computes the depthwise causal dot product over
    ///          the sliding history window `convState[c, 0..kernelSize-2]` plus current `input[c]`
    ///          with `weights[c, 0..kernelSize-1]`, shifts `convState[c]` left by 1 storing `input[c]`
    ///          at the end, and writes `silu(acc)` to `out[c]`.
    /// @param[in] out Output float buffer (`convDim` floats).
    /// @param[in,out] convState Recurrent history buffer (`convDim * (kernelSize - 1)` floats).
    /// @param[in] input Current step input vector (`convDim` floats).
    /// @param[in] weights Depthwise convolution weights (`convDim * kernelSize` floats).
    /// @param[in] convDim Number of channels (`> 0`).
    /// @param[in] kernelSize Convolution kernel width (`>= 2`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> causalConv1dSilu(
        BufferId out,
        BufferId convState,
        BufferId input,
        BufferId weights,
        std::size_t convDim,
        std::size_t kernelSize) noexcept = 0;

    /// @brief Prepares L2-normalized, tiled Q/K/V and scalar decay/beta for Gated DeltaNet (`REQ-009`, `COMP-003`).
    /// @details Splits `convQkv` into `q` (`numKHeads * stateDim`), `k` (`numKHeads * stateDim`), and
    ///          `v` (`numVHeads * stateDim`). For each value head `vh in [0, numVHeads)`, reads key head
    ///          `kh = vh % numKHeads` (cyclic repeat/tile per Qwen3.5-4B), L2-normalizes `q` (scaled by
    ///          `1/sqrt(stateDim)`) and `k` with `eps`, copies `v`, and computes:
    ///          `decayOut[vh] = exp(ssmA[vh] * softplus(alphaRaw[vh] + dtBias[vh]))` and
    ///          `betaOut[vh] = sigmoid(betaRaw[vh])`.
    /// @param[in] qOut Output query buffer (`numVHeads * stateDim` floats).
    /// @param[in] kOut Output key buffer (`numVHeads * stateDim` floats).
    /// @param[in] vOut Output value buffer (`numVHeads * stateDim` floats).
    /// @param[in] decayOut Output decay buffer (`numVHeads` floats).
    /// @param[in] betaOut Output beta buffer (`numVHeads` floats).
    /// @param[in] convQkv Concatenated conv output (`(2 * numKHeads + numVHeads) * stateDim` floats).
    /// @param[in] alphaRaw Raw alpha gate projection (`numVHeads` floats).
    /// @param[in] betaRaw Raw beta gate projection (`numVHeads` floats).
    /// @param[in] dtBias Per-head time-step bias (`numVHeads` floats).
    /// @param[in] ssmA Per-head `-exp(A_log)` tensor (`numVHeads` floats).
    /// @param[in] numKHeads Number of key/query heads (`> 0`).
    /// @param[in] numVHeads Number of value heads (`> 0`, divisible by `numKHeads`).
    /// @param[in] stateDim Per-head state dimension (`> 0`).
    /// @param[in] eps Positive numerical stability epsilon (`> 0`, finite).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> deltaNetPrepare(
        BufferId qOut,
        BufferId kOut,
        BufferId vOut,
        BufferId decayOut,
        BufferId betaOut,
        BufferId convQkv,
        BufferId alphaRaw,
        BufferId betaRaw,
        BufferId dtBias,
        BufferId ssmA,
        std::size_t numKHeads,
        std::size_t numVHeads,
        std::size_t stateDim,
        float eps) noexcept = 0;

    /// @brief Applies per-head RMSNorm multiplied by `silu(gate)` (`REQ-009`, `COMP-003`).
    /// @details For each head `h in [0, numHeads)` and element `i in [0, headDim)`:
    ///          `dst[h * headDim + i] = src[h * headDim + i] / rms(src_h) * weight[i] * silu(gate[h * headDim + i])`.
    /// @param[in] dst Output float buffer (`numHeads * headDim` floats).
    /// @param[in] src Input float buffer (`numHeads * headDim` floats).
    /// @param[in] weight Shared per-head scale buffer (`headDim` floats).
    /// @param[in] gate Gate float buffer (`numHeads * headDim` floats).
    /// @param[in] numHeads Number of heads (`> 0`).
    /// @param[in] headDim Per-head dimension (`> 0`).
    /// @param[in] eps Positive numerical stability epsilon (`> 0`, finite).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> gatedRmsNormSilu(
        BufferId dst,
        BufferId src,
        BufferId weight,
        BufferId gate,
        std::size_t numHeads,
        std::size_t headDim,
        float eps) noexcept = 0;

    /// @brief Fused in-place residual add and RMSNorm (`REQ-009`, `COMP-003`).
    /// @details Computes `xInOut[i] += residual[i]` and then
    ///          `normOut[i] = xInOut[i] / rms(xInOut) * weight[i]`.
    /// @param[in] normOut Output normalized float buffer (`count` floats).
    /// @param[in,out] xInOut Residual stream updated in place (`count` floats).
    /// @param[in] residual Residual delta to add (`count` floats).
    /// @param[in] weight RMSNorm scale weights (`count` floats).
    /// @param[in] count Vector length (`> 0`).
    /// @param[in] eps Positive numerical stability epsilon (`> 0`, finite).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> addRmsNorm(
        BufferId normOut,
        BufferId xInOut,
        BufferId residual,
        BufferId weight,
        std::size_t count,
        float eps) noexcept = 0;

    /// @brief Fused SwiGLU MLP projection over `Q4_K` gate and up weights (`REQ-009`, `COMP-002`, `COMP-003`).
    /// @details Computes `dst[r] = silu(dot(gateWeights[r], vec)) * dot(upWeights[r], vec)`.
    /// @param[in] dst Output float buffer (`rows` floats).
    /// @param[in] gateWeights Packed `Q4_K` gate matrix (`rows * (cols / 256)` blocks of 144 bytes).
    /// @param[in] upWeights Packed `Q4_K` up matrix (`rows * (cols / 256)` blocks of 144 bytes).
    /// @param[in] vec Input float vector (`cols` floats).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (must be positive multiple of `256`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> fusedSwiGluQ4K(
        BufferId dst,
        BufferId gateWeights,
        BufferId upWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept = 0;

    /// @brief Copies one row of an FP32 embedding table on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`cols` floats).
    /// @param[in] weights Row-major FP32 embedding table (`vocabSize * cols` floats).
    /// @param[in] tokenId Token row index (`< vocabSize`).
    /// @param[in] vocabSize Number of rows in the embedding table (`> 0`).
    /// @param[in] cols Embedding width (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupF32(
        BufferId dst,
        BufferId weights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept = 0;

    /// @brief Dequantizes one row of a `Q4_K` embedding table on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`cols` floats).
    /// @param[in] q4kWeights Packed `Q4_K` table (`vocabSize * (cols / 256)` blocks of 144 bytes).
    /// @param[in] tokenId Token row index (`< vocabSize`).
    /// @param[in] vocabSize Number of rows in the embedding table (`> 0`).
    /// @param[in] cols Embedding width (must be positive multiple of `256`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupQ4K(
        BufferId dst,
        BufferId q4kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept = 0;

    /// @brief Dequantizes one row of a `Q5_K` embedding table on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`cols` floats).
    /// @param[in] q5kWeights Packed `Q5_K` table (`vocabSize * (cols / 256)` blocks of 176 bytes).
    /// @param[in] tokenId Token row index (`< vocabSize`).
    /// @param[in] vocabSize Number of rows in the embedding table (`> 0`).
    /// @param[in] cols Embedding width (must be positive multiple of `256`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupQ5K(
        BufferId dst,
        BufferId q5kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept = 0;

    /// @brief Dequantizes one row of a `Q6_K` embedding table on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`cols` floats).
    /// @param[in] q6kWeights Packed `Q6_K` table (`vocabSize * (cols / 256)` blocks of 210 bytes).
    /// @param[in] tokenId Token row index (`< vocabSize`).
    /// @param[in] vocabSize Number of rows in the embedding table (`> 0`).
    /// @param[in] cols Embedding width (must be positive multiple of `256`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupQ6K(
        BufferId dst,
        BufferId q6kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept = 0;

    /// @brief Computes the maximum value and smallest maximizing index of `x` (`REQ-009`, `COMP-003`).
    /// @param[in] outVal Output buffer holding 1 `float` (maximum value).
    /// @param[in] outIdx Output buffer holding 1 `std::uint32_t` (argmax index).
    /// @param[in] x Input float buffer (`count` floats).
    /// @param[in] count Number of elements (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> argmax(
        BufferId outVal,
        BufferId outIdx,
        BufferId x,
        std::size_t count) noexcept = 0;

    /// @brief Collects logit entries at or above `maxValBuf[0] - margin` (`REQ-009`, `COMP-003`).
    /// @details Writes up to `maxOut` matching `(value, id)` pairs to `outVals`/`outIds` and writes
    ///          the total number of matches (which may exceed `maxOut`) to `outCount`.
    /// @param[in] outVals Output float buffer (`maxOut` floats).
    /// @param[in] outIds Output `std::uint32_t` buffer (`maxOut` elements).
    /// @param[in] outCount Output `std::uint32_t` buffer (`1` element, total match count).
    /// @param[in] x Input logit buffer (`count` floats).
    /// @param[in] maxValBuf Buffer holding 1 `float` (maximum logit value).
    /// @param[in] count Number of elements in `x` (`> 0`).
    /// @param[in] margin Non-negative finite margin subtracted from `maxValBuf[0]`.
    /// @param[in] maxOut Maximum number of candidate entries stored (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> filterLogitsAbove(
        BufferId outVals,
        BufferId outIds,
        BufferId outCount,
        BufferId x,
        BufferId maxValBuf,
        std::size_t count,
        float margin,
        std::size_t maxOut) noexcept = 0;

    /// @brief Applies repetition and presence penalties in-place to logits for `seenIds` (`REQ-009`, `REQ-019`, `COMP-003`).
    /// @details For each token ID `tok` in `seenIds[0..seenCount)` where `tokenOffset <= tok < tokenOffset + vocabCount`,
    ///          computes `v = (v > 0) ? (v / repetitionPenalty) : (v * repetitionPenalty)` (when `|repetitionPenalty - 1| > 1e-6`)
    ///          followed by `v -= presencePenalty` at index `tok - tokenOffset`.
    /// @param[in,out] logits Float buffer of length `vocabCount` modified in-place.
    /// @param[in] vocabCount Number of logits in this buffer (`> 0`).
    /// @param[in] seenIds Buffer of unique `std::uint32_t` global token IDs (must hold `seenCount` entries when `seenCount > 0`).
    /// @param[in] seenCount Number of token IDs in `seenIds` (`0` is a no-op).
    /// @param[in] repetitionPenalty Positive finite multiplicative repetition penalty (`1.0` disables).
    /// @param[in] presencePenalty Finite additive presence penalty (`0.0` disables).
    /// @param[in] tokenOffset Starting global token ID corresponding to `logits[0]` (for tensor-parallel vocabulary shards).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> applyTokenPenalties(
        BufferId logits,
        std::size_t vocabCount,
        BufferId seenIds,
        std::size_t seenCount,
        float repetitionPenalty,
        float presencePenalty,
        std::size_t tokenOffset = 0) noexcept = 0;

    /// @brief Selects the exact top-`k` `(value, index)` pairs in descending order (`REQ-009`, `REQ-019`, `COMP-003`).
    /// @details Uses deterministic ordering: non-NaN beats NaN, larger value wins, and equal values
    ///          prefer the smaller token index. Supports `1 <= k <= 256` and `k <= count`.
    /// @param[out] outVals Output float buffer holding at least `k` elements.
    /// @param[out] outIds Output `std::uint32_t` buffer holding at least `k` elements.
    /// @param[in] x Input float buffer of length `count`.
    /// @param[in] count Number of elements in `x` (`> 0`).
    /// @param[in] k Number of top candidates to extract (`1 <= k <= 256`, `k <= count`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> topKSelect(
        BufferId outVals,
        BufferId outIds,
        BufferId x,
        std::size_t count,
        std::size_t k) noexcept = 0;

    /// @brief Copies `count` floats from `src[srcOffsetElems..)` to `dst[0..count)` (`REQ-009`, `COMP-001`).
    /// @param[in] dst Destination float buffer (`count` floats).
    /// @param[in] src Source float buffer (`srcOffsetElems + count` floats).
    /// @param[in] srcOffsetElems Starting float element offset in `src`.
    /// @param[in] count Number of floats to copy (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> copyFloatSlice(
        BufferId dst,
        BufferId src,
        std::size_t srcOffsetElems,
        std::size_t count) noexcept = 0;

    /// @brief Batched FP32 matrix multiply: `dst[t, r] = sum_c weights[r, c] * mat[t, c]` (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output buffer (`batch * rows` floats, token-major).
    /// @param[in] weights Row-major FP32 weights (`rows * cols` floats).
    /// @param[in] mat Input activations (`batch * cols` floats, token-major).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (`> 0`).
    /// @param[in] batch Number of prompt tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matMatF32(
        BufferId dst,
        BufferId weights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched `Q4_K` matrix multiply (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output buffer (`batch * rows` floats, token-major).
    /// @param[in] q4kWeights Packed `Q4_K` weights (`rows * (cols / 256)` blocks of 144 bytes).
    /// @param[in] mat Input activations (`batch * cols` floats, token-major).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (positive multiple of `256`).
    /// @param[in] batch Number of prompt tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matMatQ4K(
        BufferId dst,
        BufferId q4kWeights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched `Q5_K` matrix multiply (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output buffer (`batch * rows` floats, token-major).
    /// @param[in] q5kWeights Packed `Q5_K` weights (`rows * (cols / 256)` blocks of 176 bytes).
    /// @param[in] mat Input activations (`batch * cols` floats, token-major).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (positive multiple of `256`).
    /// @param[in] batch Number of prompt tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matMatQ5K(
        BufferId dst,
        BufferId q5kWeights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched `Q6_K` matrix multiply (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output buffer (`batch * rows` floats, token-major).
    /// @param[in] q6kWeights Packed `Q6_K` weights (`rows * (cols / 256)` blocks of 210 bytes).
    /// @param[in] mat Input activations (`batch * cols` floats, token-major).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (positive multiple of `256`).
    /// @param[in] batch Number of prompt tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matMatQ6K(
        BufferId dst,
        BufferId q6kWeights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched FP32 embedding lookup on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`batch * cols` floats).
    /// @param[in] weights Row-major FP32 embedding table (`vocabSize * cols` floats).
    /// @param[in] tokenIds Device buffer of `batch` `std::uint32_t` token indices.
    /// @param[in] vocabSize Number of rows in `weights` (`> 0`).
    /// @param[in] cols Embedding width (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupBatchF32(
        BufferId dst,
        BufferId weights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched `Q4_K` embedding lookup on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`batch * cols` floats).
    /// @param[in] q4kWeights Packed `Q4_K` embedding table.
    /// @param[in] tokenIds Device buffer of `batch` `std::uint32_t` token indices.
    /// @param[in] vocabSize Number of rows in `q4kWeights` (`> 0`).
    /// @param[in] cols Embedding width (positive multiple of `256`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupBatchQ4K(
        BufferId dst,
        BufferId q4kWeights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched `Q5_K` embedding lookup on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`batch * cols` floats).
    /// @param[in] q5kWeights Packed `Q5_K` embedding table.
    /// @param[in] tokenIds Device buffer of `batch` `std::uint32_t` token indices.
    /// @param[in] vocabSize Number of rows in `q5kWeights` (`> 0`).
    /// @param[in] cols Embedding width (positive multiple of `256`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupBatchQ5K(
        BufferId dst,
        BufferId q5kWeights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched `Q6_K` embedding lookup on-device (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`batch * cols` floats).
    /// @param[in] q6kWeights Packed `Q6_K` embedding table.
    /// @param[in] tokenIds Device buffer of `batch` `std::uint32_t` token indices.
    /// @param[in] vocabSize Number of rows in `q6kWeights` (`> 0`).
    /// @param[in] cols Embedding width (positive multiple of `256`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> embeddingLookupBatchQ6K(
        BufferId dst,
        BufferId q6kWeights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Batched RMSNorm applied independently to each token row (`REQ-009`, `COMP-003`).
    /// @param[in] dst Output buffer (`batch * count` floats).
    /// @param[in] x Input buffer (`batch * count` floats).
    /// @param[in] weight Shared scale weights (`count` floats).
    /// @param[in] count Width of each token row (`> 0`).
    /// @param[in] batch Number of token rows (`> 0`).
    /// @param[in] eps Positive finite stability epsilon.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> rmsNormBatch(
        BufferId dst,
        BufferId x,
        BufferId weight,
        std::size_t count,
        std::size_t batch,
        float eps) noexcept = 0;

    /// @brief Batched fused residual add + RMSNorm across `batch` token rows (`REQ-009`, `COMP-003`).
    /// @param[in] normOut Output normalized buffer (`batch * count` floats).
    /// @param[in,out] xInOut Residual stream updated in place (`batch * count` floats).
    /// @param[in] residual Residual delta buffer (`batch * count` floats).
    /// @param[in] weight Shared scale weights (`count` floats).
    /// @param[in] count Width of each token row (`> 0`).
    /// @param[in] batch Number of token rows (`> 0`).
    /// @param[in] eps Positive finite stability epsilon.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> addRmsNormBatch(
        BufferId normOut,
        BufferId xInOut,
        BufferId residual,
        BufferId weight,
        std::size_t count,
        std::size_t batch,
        float eps) noexcept = 0;

    /// @brief Batched partial half-split NeoX RoPE with token `b` at position `posStart + b` (`REQ-009`, `COMP-003`).
    /// @param[in] dst Output buffer (`batch * numHeads * headDim` floats).
    /// @param[in] src Input buffer (`batch * numHeads * headDim` floats).
    /// @param[in] numHeads Number of attention heads per token (`> 0`).
    /// @param[in] headDim Per-head dimension (positive and even).
    /// @param[in] posStart Sequence position of token `0` in the batch.
    /// @param[in] thetaBase Positive finite RoPE base.
    /// @param[in] rotaryDim Rotated prefix width (`0` means `headDim`; even and `<= headDim`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> ropeBatch(
        BufferId dst,
        BufferId src,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t posStart,
        float thetaBase,
        std::size_t rotaryDim,
        std::size_t batch) noexcept = 0;

    /// @brief Appends `batch` consecutive K/V token rows into the KV cache starting at `posStart` (`REQ-009`, `COMP-003`).
    /// @param[in,out] kCache Key cache (`>= (posStart + batch) * kvDim` floats).
    /// @param[in,out] vCache Value cache (`>= (posStart + batch) * kvDim` floats).
    /// @param[in] kSrc Source keys (`batch * kvDim` floats).
    /// @param[in] vSrc Source values (`batch * kvDim` floats).
    /// @param[in] posStart First sequence position to write.
    /// @param[in] kvDim Width per token (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @param[in] kvType Element storage format of `kCache` and `vCache` (default `F32`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> kvCacheAppendBatch(
        BufferId kCache,
        BufferId vCache,
        BufferId kSrc,
        BufferId vSrc,
        std::size_t posStart,
        std::size_t kvDim,
        std::size_t batch,
        KvCacheType kvType = KvCacheType::F32) noexcept = 0;

    /// @brief Applies causal depthwise 1D convolution + SiLU sequentially over `batch` tokens (`REQ-009`, `COMP-003`).
    /// @param[in] out Output buffer (`batch * convDim` floats).
    /// @param[in,out] convState Rolling history buffer (`convDim * (kernelSize - 1)` floats).
    /// @param[in] input Input buffer (`batch * convDim` floats).
    /// @param[in] weights Depthwise weights (`convDim * kernelSize` floats).
    /// @param[in] convDim Number of channels (`> 0`).
    /// @param[in] kernelSize Convolution width (`>= 2`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> causalConv1dSiluBatch(
        BufferId out,
        BufferId convState,
        BufferId input,
        BufferId weights,
        std::size_t convDim,
        std::size_t kernelSize,
        std::size_t batch) noexcept = 0;

    /// @brief Prepares L2-normalized Q/K/V, decay, and beta for `batch` tokens (`REQ-009`, `COMP-003`).
    /// @param[in] qOut Output queries (`batch * numVHeads * stateDim` floats).
    /// @param[in] kOut Output keys (`batch * numVHeads * stateDim` floats).
    /// @param[in] vOut Output values (`batch * numVHeads * stateDim` floats).
    /// @param[in] decayOut Output decay factors (`batch * numVHeads` floats).
    /// @param[in] betaOut Output beta factors (`batch * numVHeads` floats).
    /// @param[in] convQkv Conv outputs (`batch * (2 * numKHeads + numVHeads) * stateDim` floats).
    /// @param[in] alphaRaw Raw alpha projections (`batch * numVHeads` floats).
    /// @param[in] betaRaw Raw beta projections (`batch * numVHeads` floats).
    /// @param[in] dtBias Per-head bias (`numVHeads` floats).
    /// @param[in] ssmA Per-head `-exp(A_log)` (`numVHeads` floats).
    /// @param[in] numKHeads Number of key/query heads (`> 0`).
    /// @param[in] numVHeads Number of value heads (`> 0`, divisible by `numKHeads`).
    /// @param[in] stateDim Per-head state width (`> 0`).
    /// @param[in] eps Positive finite stability epsilon.
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> deltaNetPrepareBatch(
        BufferId qOut,
        BufferId kOut,
        BufferId vOut,
        BufferId decayOut,
        BufferId betaOut,
        BufferId convQkv,
        BufferId alphaRaw,
        BufferId betaRaw,
        BufferId dtBias,
        BufferId ssmA,
        std::size_t numKHeads,
        std::size_t numVHeads,
        std::size_t stateDim,
        float eps,
        std::size_t batch) noexcept = 0;

    /// @brief Runs `batch` sequential recurrent Gated DeltaNet steps in one dispatch (`REQ-009`, `COMP-003`).
    /// @param[in] out Output buffer (`batch * numHeads * headDim` floats).
    /// @param[in,out] stateBuf Recurrent state (`numHeads * headDim * headDim` floats).
    /// @param[in] q Queries (`batch * numHeads * headDim` floats).
    /// @param[in] k Keys (`batch * numHeads * headDim` floats).
    /// @param[in] v Values (`batch * numHeads * headDim` floats).
    /// @param[in] decay Decay factors (`batch * numHeads` floats).
    /// @param[in] beta Beta factors (`batch * numHeads` floats).
    /// @param[in] numHeads Number of linear-attention heads (`> 0`).
    /// @param[in] headDim Per-head state dimension (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> gatedDeltaNetBatch(
        BufferId out,
        BufferId stateBuf,
        BufferId q,
        BufferId k,
        BufferId v,
        BufferId decay,
        BufferId beta,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t batch) noexcept = 0;

    /// @brief Copies `byteSize` bytes device-to-device from `src[srcOffset..)` to `dst[dstOffset..)` (`REQ-009`, `COMP-001`).
    /// @param[in] dst Destination buffer handle.
    /// @param[in] src Source buffer handle (may alias `dst`).
    /// @param[in] byteSize Number of bytes to copy (`> 0`).
    /// @param[in] dstOffset Byte offset inside `dst`.
    /// @param[in] srcOffset Byte offset inside `src`.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> copyBuffer(
        BufferId dst,
        BufferId src,
        std::size_t byteSize,
        std::size_t dstOffset = 0,
        std::size_t srcOffset = 0) noexcept = 0;

    /// @brief Matrix-vector product over `Q8_0` quantized weights (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output float buffer (`rows` floats).
    /// @param[in] q80Weights Packed `Q8_0` weights (`rows * (cols / 32)` blocks of 34 bytes).
    /// @param[in] vec Input float buffer (`cols` floats).
    /// @param[in] rows Number of output rows (`> 0`).
    /// @param[in] cols Number of input columns (positive multiple of `32`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matVecQ80(
        BufferId dst,
        BufferId q80Weights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept = 0;

    /// @brief Batched `Q8_0` matrix multiply (`REQ-009`, `COMP-002`).
    /// @param[in] dst Output buffer (`batch * rows` floats, token-major).
    /// @param[in] q80Weights Packed `Q8_0` weights (`rows * (cols / 32)` blocks of 34 bytes).
    /// @param[in] mat Input activations (`batch * cols` floats, token-major).
    /// @param[in] rows Output dimension (`> 0`).
    /// @param[in] cols Input dimension (positive multiple of `32`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> matMatQ80(
        BufferId dst,
        BufferId q80Weights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept = 0;

    /// @brief Applies causal depthwise 1D convolution + SiLU over `batch` tokens and saves state snapshots (`REQ-009`, `COMP-003`).
    /// @details Writes the rolling state after each token `t < batch - 1` into `snapBuffers[t]` so MTP
    ///          verification can roll back without per-token `copyBuffer` dispatches.
    /// @param[in] out Output buffer (`batch * convDim` floats).
    /// @param[in,out] convState Rolling history buffer (`convDim * (kernelSize - 1)` floats).
    /// @param[in] input Input buffer (`batch * convDim` floats).
    /// @param[in] weights Depthwise weights (`convDim * kernelSize` floats).
    /// @param[in] snapBuffers Up to `batch - 1` snapshot destination buffers matching `convState` size.
    /// @param[in] convDim Number of channels (`> 0`).
    /// @param[in] kernelSize Convolution width (`>= 2`).
    /// @param[in] batch Number of tokens (`2 <= batch <= 4`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> causalConv1dSiluBatchSnap(
        BufferId out,
        BufferId convState,
        BufferId input,
        BufferId weights,
        std::span<const BufferId> snapBuffers,
        std::size_t convDim,
        std::size_t kernelSize,
        std::size_t batch) noexcept = 0;

    /// @brief Runs `batch` sequential Gated DeltaNet steps and saves state snapshots (`REQ-009`, `COMP-003`).
    /// @details Writes the recurrent state after each token `t < batch - 1` into `snapBuffers[t]` so MTP
    ///          verification can roll back without per-token `copyBuffer` dispatches.
    /// @param[in] out Output buffer (`batch * numHeads * headDim` floats).
    /// @param[in,out] stateBuf Recurrent state (`numHeads * headDim * headDim` floats).
    /// @param[in] q Queries (`batch * numHeads * headDim` floats).
    /// @param[in] k Keys (`batch * numHeads * headDim` floats).
    /// @param[in] v Values (`batch * numHeads * headDim` floats).
    /// @param[in] decay Decay factors (`batch * numHeads` floats).
    /// @param[in] beta Beta factors (`batch * numHeads` floats).
    /// @param[in] snapBuffers Up to `batch - 1` snapshot destination buffers matching `stateBuf` size.
    /// @param[in] numHeads Number of linear-attention heads (`> 0`).
    /// @param[in] headDim Per-head state dimension (`> 0`).
    /// @param[in] batch Number of tokens (`2 <= batch <= 4`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> gatedDeltaNetBatchSnap(
        BufferId out,
        BufferId stateBuf,
        BufferId q,
        BufferId k,
        BufferId v,
        BufferId decay,
        BufferId beta,
        std::span<const BufferId> snapBuffers,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t batch) noexcept = 0;

    /// @brief Causal batched Grouped Query Attention for `batch` tokens (`REQ-009`, `COMP-003`).
    /// @details Token `b in [0, batch)` attends causally to KV cache positions `[0, posStart + b]`.
    /// @param[in] out Output buffer (`batch * numQHeads * headDim` floats).
    /// @param[in] q Query buffer (`batch * numQHeads * headDim` floats).
    /// @param[in] kCache Key cache (`>= (posStart + batch) * numKVHeads * headDim` floats).
    /// @param[in] vCache Value cache (`>= (posStart + batch) * numKVHeads * headDim` floats).
    /// @param[in] numQHeads Query head count (`> 0`, divisible by `numKVHeads`).
    /// @param[in] numKVHeads KV head count (`> 0`).
    /// @param[in] headDim Per-head dimension (`> 0`).
    /// @param[in] posStart Sequence index of token `0` in the batch.
    /// @param[in] batch Number of query tokens (`> 0`).
    /// @param[in] scale Finite dot-product scale factor.
    /// @param[in] kvType Element storage format of `kCache` and `vCache` (default `F32`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws std::bad_alloc if temporary attention scratch allocation fails.
    [[nodiscard]] virtual std::expected<void, ErrorCode> gqaAttentionBatch(
        BufferId out,
        BufferId q,
        BufferId kCache,
        BufferId vCache,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t posStart,
        std::size_t batch,
        float scale,
        KvCacheType kvType = KvCacheType::F32) = 0;

    /// @brief Copies a contiguous slice from each row of a token-major matrix (`REQ-008`, `REQ-019`).
    /// @param[in] dst Output buffer (`batch * sliceLen` floats).
    /// @param[in] src Input token-major buffer (`batch * srcStride` floats).
    /// @param[in] srcStride Elements per token row in `src`.
    /// @param[in] srcOffset Starting column offset within each row.
    /// @param[in] sliceLen Number of floats copied per token.
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> copyFloatSliceBatch(
        BufferId dst,
        BufferId src,
        std::size_t srcStride,
        std::size_t srcOffset,
        std::size_t sliceLen,
        std::size_t batch) noexcept = 0;

    /// @brief Computes grouped RMSNorm over `groups` independent vectors of length `groupSize` (`REQ-019`).
    /// @param[in] dst Output buffer (`groups * groupSize` floats).
    /// @param[in] x Input buffer (`groups * groupSize` floats).
    /// @param[in] weight Gamma vector (`groupSize` floats when `weightBroadcast`, else `weightGroups * groupSize`).
    /// @param[in] groups Total groups/streams (`batch * hcCount`, `> 0`).
    /// @param[in] groupSize Elements per group (`> 0`).
    /// @param[in] weightBroadcast `true` to broadcast `weight[0..groupSize)` across all groups.
    /// @param[in] eps Positive stability epsilon.
    /// @param[in] weightGroups Weight group wrap count (`0` defaults to `groups`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> groupedRmsNorm(
        BufferId dst,
        BufferId x,
        BufferId weight,
        std::size_t groups,
        std::size_t groupSize,
        bool weightBroadcast,
        float eps,
        std::size_t weightGroups = 0) noexcept = 0;

    /// @brief Applies in-place Hyper-Connection bottleneck activation (`REQ-019`).
    /// @details Computes `loInject[i] = silu(loInject[i] / hcCount)` for `i < loDim` and
    ///          `loInject[loDim + s] /= hcCount` for `s < hcCount` across `batch` tokens.
    ///          When `loOnlyDst != invalidBufferId`, also writes the tightly packed `[batch, loDim]`
    ///          activated slice directly to `loOnlyDst` to avoid a separate copy dispatch.
    /// @param[in,out] loInject Buffer holding `batch * (loDim + hcCount)` floats.
    /// @param[in] loDim Low-rank bottleneck width (`> 0`).
    /// @param[in] hcCount Number of residual streams (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @param[out] loOnlyDst Optional output buffer holding `batch * loDim` floats (`invalidBufferId` to skip).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> hcActivateLo(
        BufferId loInject,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t batch = 1,
        BufferId loOnlyDst = invalidBufferId) noexcept = 0;

    /// @brief Combines `hcCount` gated Hyper-Connection streams into hidden vectors (`REQ-019`).
    /// @details Computes `mixedOut[t*h + d] = (1/hcCount) * sum_s xn[(t*hc+s)*h + d] * sigmoid(gate[(t*hc+s)*h + d])`.
    /// @param[in] mixedOut Output buffer (`batch * hiddenDim` floats).
    /// @param[in] xn Grouped-normed input buffer (`batch * hcCount * hiddenDim` floats).
    /// @param[in] gate Gate logits buffer (`batch * hcCount * hiddenDim` floats).
    /// @param[in] hcCount Number of residual streams (`> 0`).
    /// @param[in] hiddenDim Per-stream width (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> hcCombineStreams(
        BufferId mixedOut,
        BufferId xn,
        BufferId gate,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept = 0;

    /// @brief Injects sublayer outputs back into `hcCount` Hyper-Connection residual streams (`REQ-019`).
    /// @details Computes `resHc[(t*hc+s)*h + d] += 2 * sigmoid(loInject[t*(loDim+hc) + loDim + s]) * blockOut[t*h + d]`.
    /// @param[in,out] resHc Residual streams buffer (`batch * hcCount * hiddenDim` floats).
    /// @param[in] blockOut Sublayer output vectors (`batch * hiddenDim` floats).
    /// @param[in] loInject Bottleneck + inject logits buffer (`batch * (loDim + hcCount)` floats).
    /// @param[in] loDim Offset to the `hcCount` inject scalars inside each token slice.
    /// @param[in] hcCount Number of residual streams (`> 0`).
    /// @param[in] hiddenDim Per-stream width (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> hcResidualInject(
        BufferId resHc,
        BufferId blockOut,
        BufferId loInject,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept = 0;

    /// @brief Injects sublayer outputs into `hcCount` residual streams and computes the next grouped RMSNorm (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details Fuses `hcResidualInject` and `groupedRmsNorm` into a single dispatch so `resHc` is updated
    ///          in place and normalized into `normOut` without an extra global memory round-trip.
    /// @param[in,out] resHc Residual streams buffer (`batch * hcCount * hiddenDim` floats).
    /// @param[out] normOut Normalized residual streams buffer (`batch * hcCount * hiddenDim` floats).
    /// @param[in] blockOut Sublayer output vectors (`batch * hiddenDim` floats).
    /// @param[in] loInject Bottleneck + inject logits buffer (`batch * (loDim + hcCount)` floats).
    /// @param[in] normWeight RMSNorm scale weights (`hiddenDim` if `weightBroadcast`, else `groups * hiddenDim`).
    /// @param[in] loDim Offset to the `hcCount` inject scalars inside each token slice.
    /// @param[in] hcCount Number of residual streams (`> 0`).
    /// @param[in] hiddenDim Per-stream width (`> 0`).
    /// @param[in] weightBroadcast If `true`, all streams share one `hiddenDim` weight vector.
    /// @param[in] eps Positive numerical stability epsilon (`> 0`, finite).
    /// @param[in] weightGroups Repeating weight group count (`0` defaults to `hcCount`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> hcResidualInjectAndNorm(
        BufferId resHc,
        BufferId normOut,
        BufferId blockOut,
        BufferId loInject,
        BufferId normWeight,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t hiddenDim,
        bool weightBroadcast,
        float eps,
        std::size_t weightGroups = 0,
        std::size_t batch = 1) noexcept = 0;

    /// @brief Softmax + top-K expert selection + renormalization for Sparse MoE routing (`REQ-019`).
    /// @param[in] expertIdsOut Output `uint32_t` buffer (`batch * topK` IDs).
    /// @param[in] expertWeightsOut Output `float` buffer (`batch * topK` normalized weights).
    /// @param[in] routerLogits Input router logits (`batch * numExperts` floats).
    /// @param[in] numExperts Total expert count (`> 0`).
    /// @param[in] topK Number of active experts selected (`1 <= topK <= numExperts`, `<= 16`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> moeTopKRouter(
        BufferId expertIdsOut,
        BufferId expertWeightsOut,
        BufferId routerLogits,
        std::size_t numExperts,
        std::size_t topK,
        std::size_t batch = 1) noexcept = 0;

    /// @brief Executes `activeCount` expert-indexed matrix-vector products in a single dispatch (`REQ-019`).
    /// @details For each `k in [0, activeCount)`, selects expert `e = expertIds[k]` and multiplies
    ///          matrix `weights[e]` (`[rows, cols]`) by `x + (k / groupSize) * cols`, where
    ///          `groupSize = (xGroupSize > 0) ? xGroupSize : (xStrided ? 1 : activeCount)`.
    /// @param[in] dst Output buffer (`activeCount * rows` floats).
    /// @param[in] weights Contiguous 3D expert weight tensor (`>= max(e)+1` slices of `[rows, cols]`).
    /// @param[in] weightType Storage format (`F32`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`).
    /// @param[in] x Input activation buffer (`ceil(activeCount / groupSize) * cols` floats).
    /// @param[in] expertIds Device `uint32_t` buffer of `activeCount` expert indices.
    /// @param[in] rows Output row count per expert.
    /// @param[in] cols Inner dimension length per expert.
    /// @param[in] activeCount Total active expert slots (`batch * topK`).
    /// @param[in] xStrided Legacy single-token stride flag (`true` => groupSize 1, `false` => groupSize `activeCount`).
    /// @param[in] xGroupSize Optional explicit group size (`topK` for batched shared-input `x[batch, cols]`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> moeMatVec(
        BufferId dst,
        BufferId weights,
        Gguf::TensorType weightType,
        BufferId x,
        BufferId expertIds,
        std::size_t rows,
        std::size_t cols,
        std::size_t activeCount,
        bool xStrided,
        std::size_t xGroupSize = 0) noexcept = 0;

    /// @brief Combines weighted routed expert outputs with the sigmoid-gated shared expert (`REQ-019`).
    /// @details Computes `dst[t*h + d] = sharedOut[t*h + d] * sigmoid(sharedGateLogit[t]) + sum_k expertOuts[(t*topK+k)*h + d] * expertWeights[t*topK + k]`.
    /// @param[in] dst Output buffer (`batch * hiddenDim` floats).
    /// @param[in] expertOuts Stacked active expert outputs (`batch * topK * hiddenDim` floats).
    /// @param[in] expertWeights Normalized top-K routing weights (`batch * topK` floats).
    /// @param[in] sharedOut Shared expert outputs (`batch * hiddenDim` floats).
    /// @param[in] sharedGateLogit Shared expert gate logits (`batch` floats).
    /// @param[in] hiddenDim Output vector length (`> 0`).
    /// @param[in] topK Number of active experts per token (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> moeWeightedCombine(
        BufferId dst,
        BufferId expertOuts,
        BufferId expertWeights,
        BufferId sharedOut,
        BufferId sharedGateLogit,
        std::size_t hiddenDim,
        std::size_t topK,
        std::size_t batch = 1) noexcept = 0;

    /// @brief Executes fused expert-indexed SwiGLU projection `silu(gate * x) * (up * x)` (`REQ-008`, `REQ-019`).
    /// @details Reuses input activation loads across gate and up matrices and eliminates one kernel
    ///          dispatch and intermediate global memory round-trip. Backends may return `NotSupported`
    ///          for quantization formats without a fused kernel so callers fall back cleanly.
    /// @param[in] dst Output buffer (`activeCount * rows` floats).
    /// @param[in] gateWeights Contiguous 3D expert gate tensor (`[rows, cols]` per expert).
    /// @param[in] upWeights Contiguous 3D expert up tensor (`[rows, cols]` per expert).
    /// @param[in] weightType Shared storage format (`Q4_K`, `Q5_K`, `IQ4_XS`).
    /// @param[in] x Input activation buffer (`ceil(activeCount / effectiveTopK) * cols` floats).
    /// @param[in] expertIds Device `uint32_t` buffer of `activeCount` expert indices.
    /// @param[in] rows Output row count per expert.
    /// @param[in] cols Inner dimension length per expert.
    /// @param[in] activeCount Total active expert slots (`batch * topK`).
    /// @param[in] topK Experts per token (`0` defaults to `activeCount`, single-token).
    /// @return Empty expected on success, or `ErrorCode` (`NotSupported` when unsupported).
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> moeFusedSwiGlu(
        BufferId dst,
        BufferId gateWeights,
        BufferId upWeights,
        Gguf::TensorType weightType,
        BufferId x,
        BufferId expertIds,
        std::size_t rows,
        std::size_t cols,
        std::size_t activeCount,
        std::size_t topK = 0) noexcept = 0;

    /// @brief Builds a CSR expert-to-slot schedule grouping active MoE slots by expert ID (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details Produces `expertOffsets[numExperts + 1]` and `sortedSlots[activeCount]` so that
    ///          for every expert `e` in `[0, numExperts)`, the slice
    ///          `sortedSlots[expertOffsets[e] .. expertOffsets[e + 1])` lists every slot `k`
    ///          satisfying `expertIds[k] == e`.
    /// @param[in] expertOffsets Output device `uint32_t` buffer (`numExperts + 1` elements).
    /// @param[in] sortedSlots Output device `uint32_t` buffer (`activeCount` elements).
    /// @param[in] expertIds Input device `uint32_t` buffer of `activeCount` expert IDs in `[0, numExperts)`.
    /// @param[in] activeCount Total active expert slots (`batch * topK`).
    /// @param[in] numExperts Total number of experts in the layer.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> moeBuildExpertSchedule(
        BufferId expertOffsets,
        BufferId sortedSlots,
        BufferId expertIds,
        std::size_t activeCount,
        std::size_t numExperts) noexcept = 0;

    /// @brief Executes expert-grouped fused SwiGLU projection `silu(gate * x) * (up * x)` (`REQ-008`, `REQ-019`, `COMP-002`).
    /// @details Consumes a CSR schedule produced by `moeBuildExpertSchedule()` so GPU backends
    ///          can tile all tokens routed to each expert together via WMMA GEMMs and read each
    ///          expert's weights once per tile. Writes outputs in canonical slot order
    ///          `dst[slot * rows + r]`.
    /// @param[in] dst Output buffer (`activeCount * rows` floats).
    /// @param[in] gateWeights Contiguous 3D expert gate tensor (`[rows, cols]` per expert).
    /// @param[in] upWeights Contiguous 3D expert up tensor (`[rows, cols]` per expert).
    /// @param[in] weightType Shared storage format (`Q4_K`, `Q5_K`, `IQ4_XS`).
    /// @param[in] x Input activation buffer (`ceil(activeCount / effectiveTopK) * cols` floats).
    /// @param[in] expertIds Device `uint32_t` buffer of `activeCount` expert indices.
    /// @param[in] expertOffsets CSR offsets buffer (`numExperts + 1` `uint32_t` elements).
    /// @param[in] sortedSlots CSR slot permutation buffer (`activeCount` `uint32_t` elements).
    /// @param[in] rows Output row count per expert.
    /// @param[in] cols Inner dimension length per expert.
    /// @param[in] numExperts Total number of experts in the layer.
    /// @param[in] activeCount Total active expert slots (`batch * topK`).
    /// @param[in] topK Experts per token (`0` defaults to `activeCount`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> moeGroupedFusedSwiGlu(
        BufferId dst,
        BufferId gateWeights,
        BufferId upWeights,
        Gguf::TensorType weightType,
        BufferId x,
        BufferId expertIds,
        BufferId expertOffsets,
        BufferId sortedSlots,
        std::size_t rows,
        std::size_t cols,
        std::size_t numExperts,
        std::size_t activeCount,
        std::size_t topK = 0) noexcept = 0;

    /// @brief Executes expert-grouped matrix multiplication `dst[slot] = weights[e] * x[slot / xGroupSize]` (`REQ-008`, `REQ-019`, `COMP-002`).
    /// @details Consumes a CSR schedule produced by `moeBuildExpertSchedule()` so GPU backends
    ///          can process all tokens routed to each expert via tiled WMMA GEMMs. Writes outputs
    ///          in canonical slot order `dst[slot * rows + r]`.
    /// @param[in] dst Output buffer (`activeCount * rows` floats).
    /// @param[in] weights Contiguous 3D expert weight tensor (`[rows, cols]` per expert).
    /// @param[in] weightType Storage format (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `F32`).
    /// @param[in] x Input activation buffer (`ceil(activeCount / effectiveGroupSize) * cols` floats).
    /// @param[in] expertIds Device `uint32_t` buffer of `activeCount` expert indices.
    /// @param[in] expertOffsets CSR offsets buffer (`numExperts + 1` `uint32_t` elements).
    /// @param[in] sortedSlots CSR slot permutation buffer (`activeCount` `uint32_t` elements).
    /// @param[in] rows Output row count per expert.
    /// @param[in] cols Inner dimension length per expert.
    /// @param[in] numExperts Total number of experts in the layer.
    /// @param[in] activeCount Total active expert slots (`batch * topK`).
    /// @param[in] xGroupSize Consecutive slots sharing one input slice (`1` for per-slot inputs such as `ffn_down`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> moeGroupedMatMul(
        BufferId dst,
        BufferId weights,
        Gguf::TensorType weightType,
        BufferId x,
        BufferId expertIds,
        BufferId expertOffsets,
        BufferId sortedSlots,
        std::size_t rows,
        std::size_t cols,
        std::size_t numExperts,
        std::size_t activeCount,
        std::size_t xGroupSize = 1) noexcept = 0;

    /// @brief Submits all queued commands to the device without blocking the host (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details Enables concurrent execution across multiple GPU command queues before host
    ///          synchronization during dual-GPU tensor parallelism.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> flush() noexcept = 0;

    /// @brief Converts a contiguous FP32 vector to IEEE-754 binary16 on device (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details Used to halve host/PCIe transfer bandwidth during batched multi-GPU All-Reduce.
    /// @param[out] dstF16 Destination buffer holding at least `count` `uint16_t` FP16 elements.
    /// @param[in] srcF32 Source buffer holding at least `count` FP32 floats.
    /// @param[in] count Number of elements to convert (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> f32ToF16(
        BufferId dstF16,
        BufferId srcF32,
        std::size_t count) noexcept = 0;

    /// @brief Converts a contiguous IEEE-754 binary16 vector to FP32 on device (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details Restores FP32 activations after FP16-compressed multi-GPU All-Reduce.
    /// @param[out] dstF32 Destination buffer holding at least `count` FP32 floats.
    /// @param[in] srcF16 Source buffer holding at least `count` `uint16_t` FP16 elements.
    /// @param[in] count Number of elements to convert (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> f16ToF32(
        BufferId dstF32,
        BufferId srcF16,
        std::size_t count) noexcept = 0;

    /// @brief Fuses per-head RMSNorm and partial NeoX RoPE into one dispatch (`REQ-008`, `REQ-009`, `REQ-019`, `COMP-003`).
    /// @details Equivalent to `headRmsNorm(dst, src, weight, batch * numHeads, headDim, eps)`
    ///          followed by `ropeBatch(dst, dst, numHeads, headDim, posStart, freqBase, ropeDim, batch)`.
    /// @param[out] dst Output buffer (`batch * numHeads * headDim` floats).
    /// @param[in] src Input buffer (`batch * numHeads * headDim` floats).
    /// @param[in] weight Per-head RMSNorm scale vector (`headDim` floats).
    /// @param[in] numHeads Number of heads per token (`> 0`).
    /// @param[in] headDim Elements per head (`> 0`, even).
    /// @param[in] posStart Starting sequence position for token `0`.
    /// @param[in] freqBase RoPE frequency base (`> 0`).
    /// @param[in] ropeDim Leading rotated dimensions per head (`0 <= ropeDim <= headDim`, even).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @param[in] eps Small positive RMSNorm stability epsilon (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> headRmsNormRope(
        BufferId dst,
        BufferId src,
        BufferId weight,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t posStart,
        float freqBase,
        std::size_t ropeDim,
        std::size_t batch,
        float eps) noexcept = 0;

    /// @brief Fuses K RMSNorm, partial NeoX RoPE, and quantized K/V cache append (`REQ-008`, `REQ-009`, `REQ-019`, `COMP-003`).
    /// @details Eliminates intermediate global-memory writeback of normalized/rotated `K` and collapses
    ///          three full-attention dispatches (`headRmsNorm`, `ropeBatch`, `kvCacheAppendBatch`) into one.
    /// @param[out] kCache Destination key cache buffer.
    /// @param[out] vCache Destination value cache buffer.
    /// @param[in] kIn Unnormalized key tensor (`batch * numKVHeads * headDim` floats).
    /// @param[in] vIn Value tensor (`batch * numKVHeads * headDim` floats).
    /// @param[in] kNormWeight Per-head key RMSNorm scale vector (`headDim` floats).
    /// @param[in] numKVHeads Number of KV heads per token (`> 0`).
    /// @param[in] headDim Elements per KV head (`> 0`, even; multiple of 32 for `Q8_0`/`Q4_0`).
    /// @param[in] posStart First destination slot in `kCache`/`vCache`.
    /// @param[in] freqBase RoPE frequency base (`> 0`).
    /// @param[in] ropeDim Leading rotated dimensions per head (`0 <= ropeDim <= headDim`, even).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @param[in] eps Small positive RMSNorm stability epsilon (`> 0`).
    /// @param[in] kvType Active KV cache storage format (`F32`, `F16`, `Q8_0`, `Q4_0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> kNormRopeKvStore(
        BufferId kCache,
        BufferId vCache,
        BufferId kIn,
        BufferId vIn,
        BufferId kNormWeight,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t posStart,
        float freqBase,
        std::size_t ropeDim,
        std::size_t batch,
        float eps,
        KvCacheType kvType) noexcept = 0;

    /// @brief Concatenates repeated token embeddings and per-stream hidden states for Qwen4 MTP (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details Writes `dst[((b * hcCount + s) * 2) * hiddenDim + i] = eNorm[b * hiddenDim + i]` and
    ///          `dst[((b * hcCount + s) * 2 + 1) * hiddenDim + i] = hNorm[(b * hcCount + s) * hiddenDim + i]`
    ///          matching `llama.cpp` `graph_mtp` (`concat(repeat_hc(e_norm), h_norm, dim=0)`).
    /// @param[out] dst Output buffer (`batch * hcCount * 2 * hiddenDim` floats).
    /// @param[in] eNorm RMS-normed token embeddings (`batch * hiddenDim` floats).
    /// @param[in] hNorm Grouped-RMS-normed Hyper-Connection hidden states (`batch * hcCount * hiddenDim` floats).
    /// @param[in] hcCount Number of parallel Hyper-Connection residual streams (`> 0`).
    /// @param[in] hiddenDim Per-stream hidden width (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> mtpConcatHc(
        BufferId dst,
        BufferId eNorm,
        BufferId hNorm,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept = 0;

    /// @brief Updates the raw QSA indexer key ring and pools newly completed key blocks (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details Raw keys are stored un-normed and un-rotated in `idxKRawRing` (`[16, idxDim]`, indexed
    ///          by `pos & 15`). For every newly completed block of `compressRatio` cells, computes the
    ///          element-wise mean, applies RMSNorm(`kNorm`, `eps`), applies half-split NeoX partial RoPE
    ///          at `b * compressRatio + ropePosOffset`, and stores the result as `F16` in `idxKPoolCache[b]`.
    /// @param[in,out] idxKPoolCache Pooled key cache (`[maxPools, idxDim]` `F16`).
    /// @param[in,out] idxKRawRing Raw key ring buffer (`[16, idxDim]` `F32`).
    /// @param[in] kRaw Un-normed raw indexer keys for `[posStart, posStart + batch)` (`[batch, idxDim]` `F32`).
    /// @param[in] kNorm Per-head indexer key RMSNorm weight (`[idxDim]` `F32`).
    /// @param[in] posStart Starting sequence position of `kRaw[0]`.
    /// @param[in] batch Number of tokens in `kRaw` (`> 0`).
    /// @param[in] idxDim Indexer head dimension (`> 0`, even).
    /// @param[in] compressRatio Cells per pooled block (`1 <= compressRatio <= 8`, divides `16`).
    /// @param[in] ropePosOffset Offset added to block start position for RoPE (`0` trunk, `1` MTP).
    /// @param[in] thetaBase RoPE frequency base (`> 0`).
    /// @param[in] rotaryDim Leading rotated dimensions (`<= idxDim`, even).
    /// @param[in] eps Positive RMSNorm stability epsilon (`> 0`).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> qsaAppendAndPoolKeys(
        BufferId idxKPoolCache,
        BufferId idxKRawRing,
        BufferId kRaw,
        BufferId kNorm,
        std::size_t posStart,
        std::size_t batch,
        std::size_t idxDim,
        std::size_t compressRatio,
        std::size_t ropePosOffset,
        float thetaBase,
        std::size_t rotaryDim,
        float eps) noexcept = 0;

    /// @brief Scores pooled QSA indexer keys and emits ascending selected KV positions (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @details For each token `t` with `seqLen = posStart + t + 1` and `numPools = seqLen / compressRatio`:
    ///          if `numPools <= topK / compressRatio`, emits `[0, seqLen)` directly; otherwise selects the
    ///          top `topK / compressRatio` blocks by `(1 / sqrt(idxDim)) * sum_h max(0, dot(q[t,h], pool[b]))`
    ///          (tie-break smaller `b`), sorts selected block IDs ascending, expands each to `compressRatio`
    ///          positions, and appends the incomplete tail `[numPools * compressRatio, seqLen)`.
    /// @param[out] outSelectedIndices Output KV indices (`[batch, maxSelected]` `uint32_t`).
    /// @param[out] outSelectedCounts Output valid count per token (`[batch]` `uint32_t`).
    /// @param[in] idxQ Normed and RoPE-rotated indexer queries (`[batch, idxHeads, idxDim]` `F32`).
    /// @param[in] idxKPoolCache Pooled key cache (`[maxPools, idxDim]` `F16`).
    /// @param[in] posStart Starting sequence position of `idxQ[0]`.
    /// @param[in] batch Number of tokens (`> 0`).
    /// @param[in] idxHeads Number of indexer query heads (`> 0`).
    /// @param[in] idxDim Indexer head dimension (`> 0`).
    /// @param[in] compressRatio Cells per pooled block (`>= 1`).
    /// @param[in] topK Target sparse token budget (rounded down to whole blocks).
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] virtual std::expected<void, ErrorCode> qsaScoreAndSelectTopK(
        BufferId outSelectedIndices,
        BufferId outSelectedCounts,
        BufferId idxQ,
        BufferId idxKPoolCache,
        std::size_t posStart,
        std::size_t batch,
        std::size_t idxHeads,
        std::size_t idxDim,
        std::size_t compressRatio,
        std::size_t topK) noexcept = 0;

    /// @brief Single-query sparse Grouped Query Attention gathering KV positions from `selectedIndices` (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @param[out] out Output buffer (`numQHeads * headDim` floats).
    /// @param[in] q Query buffer (`numQHeads * headDim` floats).
    /// @param[in] kCache Key cache `[maxSeq, numKVHeads, headDim]`.
    /// @param[in] vCache Value cache `[maxSeq, numKVHeads, headDim]`.
    /// @param[in] selectedIndices Selected KV positions (`maxSelected` `uint32_t`).
    /// @param[in] selectedCount Buffer holding active index count (`1` `uint32_t`, `<= maxSelected`).
    /// @param[in] numQHeads Query head count (`> 0`, divisible by `numKVHeads`).
    /// @param[in] numKVHeads KV head count (`> 0`).
    /// @param[in] headDim Per-head dimension (`> 0`).
    /// @param[in] maxSelected Capacity of `selectedIndices` (`> 0`).
    /// @param[in] scale Dot-product scale factor (`1 / sqrt(headDim)`).
    /// @param[in] kvType Active KV cache storage format.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws std::bad_alloc if temporary score scratch fails.
    [[nodiscard]] virtual std::expected<void, ErrorCode> gqaAttentionSparse(
        BufferId out,
        BufferId q,
        BufferId kCache,
        BufferId vCache,
        BufferId selectedIndices,
        BufferId selectedCount,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t maxSelected,
        float scale,
        KvCacheType kvType = KvCacheType::F32) = 0;

    /// @brief Batched sparse Grouped Query Attention gathering KV positions per token (`REQ-008`, `REQ-019`, `COMP-003`).
    /// @param[out] out Output buffer (`batch * numQHeads * headDim` floats).
    /// @param[in] q Query buffer (`batch * numQHeads * headDim` floats).
    /// @param[in] kCache Key cache `[maxSeq, numKVHeads, headDim]`.
    /// @param[in] vCache Value cache `[maxSeq, numKVHeads, headDim]`.
    /// @param[in] selectedIndices Selected KV positions (`[batch, maxSelected]` `uint32_t`).
    /// @param[in] selectedCounts Active index count per token (`[batch]` `uint32_t`).
    /// @param[in] maxSelected Stride between per-token rows in `selectedIndices` (`> 0`).
    /// @param[in] numQHeads Query head count (`> 0`, divisible by `numKVHeads`).
    /// @param[in] numKVHeads KV head count (`> 0`).
    /// @param[in] headDim Per-head dimension (`> 0`).
    /// @param[in] batch Number of tokens (`> 0`).
    /// @param[in] scale Dot-product scale factor (`1 / sqrt(headDim)`).
    /// @param[in] kvType Active KV cache storage format.
    /// @return Empty expected on success, or `ErrorCode`.
    /// @throws std::bad_alloc if temporary score scratch fails.
    [[nodiscard]] virtual std::expected<void, ErrorCode> gqaAttentionBatchSparse(
        BufferId out,
        BufferId q,
        BufferId kCache,
        BufferId vCache,
        BufferId selectedIndices,
        BufferId selectedCounts,
        std::size_t maxSelected,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t batch,
        float scale,
        KvCacheType kvType = KvCacheType::F32) = 0;
};

} // namespace Compute
