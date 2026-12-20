#pragma once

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

/// @brief Descriptive metadata identifying a concrete `Backend` instance (`REQ-008`).
struct BackendInfo {
    BackendKind kind { BackendKind::CpuReference }; ///< Backend target classification.
    std::string name; ///< Short backend name (e.g., `"cpu-reference"`).
    std::string deviceName; ///< Device description string.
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
        float scale) = 0;
};

} // namespace Compute
