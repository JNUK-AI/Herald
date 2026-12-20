#pragma once

#include "compute/Backend.hpp"
#include "opencl/Loader.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

namespace OpenCL {

/// @brief Runtime device selection options for `OpenCLBackend::create` (`REQ-008`, `OCL-001`).
struct DeviceSelection {
    bool preferGpu { true }; ///< Prefer `CL_DEVICE_TYPE_GPU` before falling back to all devices.
    std::size_t deviceIndex { 0 }; ///< Index into the enumerated device list.
    std::string libraryPath { }; ///< Optional explicit `libOpenCL.so` path for `dlopen`.
};

/// @brief Dynamic `dlopen` OpenCL 1.2/3.0 implementation of `Compute::Backend` (`REQ-007`..`REQ-011`).
/// @details Compiles all 24 OpenCL C 1.2 kernels at runtime (`embeddedKernelSource()`) and targets
///          AMD `gfx1200`, Polaris, NVIDIA Kepler, and NVIDIA Maxwell without any link-time SDK.
///          Enqueues kernels asynchronously on an in-order command queue and synchronizes on
///          blocking host downloads, buffer frees, and destruction. Releases all device buffers,
///          kernels, program, command queue, context, and library handle deterministically on
///          destruction (`ClosedReleasesAllInv`, `OCL-003`).
class OpenCLBackend final : public Compute::Backend {
public:
    /// @brief Loads OpenCL via `dlopen`, selects a device, and compiles all 24 kernels.
    /// @param[in] selection Optional device selection and library path configuration.
    /// @return Owned `OpenCLBackend` on success, or `Compute::ErrorCode` (`NotSupported` / `BackendFailure`).
    /// @throws std::bad_alloc if internal strings or maps fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<OpenCLBackend>, Compute::ErrorCode> create(
        const DeviceSelection& selection = { });

    /// @brief Releases all live buffers, kernels, program, queue, context, and `dlopen` handle (`OCL-003`).
    /// @throws None (noexcept).
    ~OpenCLBackend() noexcept override;

    OpenCLBackend(const OpenCLBackend&) = delete;
    OpenCLBackend& operator=(const OpenCLBackend&) = delete;
    OpenCLBackend(OpenCLBackend&&) = delete;
    OpenCLBackend& operator=(OpenCLBackend&&) = delete;

    /// @copydoc Compute::Backend::info
    [[nodiscard]] const Compute::BackendInfo& info() const noexcept override { return m_info; }

    /// @brief Returns the count of currently live device buffers (leak check helper).
    /// @return Number of live `cl_mem` allocations.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t liveBufferCount() const noexcept { return m_buffers.size(); }

    /// @brief Returns the OpenCL compiler build log captured during initialization.
    /// @return Build log view (empty on clean build).
    /// @throws None (noexcept).
    [[nodiscard]] std::string_view buildLog() const noexcept { return m_buildLog; }

    /// @copydoc Compute::Backend::allocate
    [[nodiscard]] std::expected<Compute::BufferId, Compute::ErrorCode> allocate(std::size_t byteSize) override;

    /// @copydoc Compute::Backend::free
    [[nodiscard]] std::expected<void, Compute::ErrorCode> free(Compute::BufferId id) noexcept override;

    /// @copydoc Compute::Backend::bufferSize
    [[nodiscard]] std::expected<std::size_t, Compute::ErrorCode> bufferSize(Compute::BufferId id) const noexcept override;

    /// @copydoc Compute::Backend::upload
    [[nodiscard]] std::expected<void, Compute::ErrorCode> upload(
        Compute::BufferId dst,
        std::span<const std::byte> src,
        std::size_t dstOffset = 0) noexcept override;

    /// @copydoc Compute::Backend::download
    [[nodiscard]] std::expected<void, Compute::ErrorCode> download(
        Compute::BufferId src,
        std::span<std::byte> dst,
        std::size_t srcOffset = 0) const noexcept override;

    /// @copydoc Compute::Backend::add
    [[nodiscard]] std::expected<void, Compute::ErrorCode> add(
        Compute::BufferId dst,
        Compute::BufferId a,
        Compute::BufferId b,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::rmsNorm
    [[nodiscard]] std::expected<void, Compute::ErrorCode> rmsNorm(
        Compute::BufferId dst,
        Compute::BufferId x,
        Compute::BufferId weight,
        std::size_t count,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::siluMul
    [[nodiscard]] std::expected<void, Compute::ErrorCode> siluMul(
        Compute::BufferId dst,
        Compute::BufferId gate,
        Compute::BufferId up,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::softmax
    [[nodiscard]] std::expected<void, Compute::ErrorCode> softmax(
        Compute::BufferId dst,
        Compute::BufferId x,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::rope
    [[nodiscard]] std::expected<void, Compute::ErrorCode> rope(
        Compute::BufferId dst,
        Compute::BufferId src,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t position,
        float thetaBase,
        std::size_t rotaryDim = 0) noexcept override;

    /// @copydoc Compute::Backend::matVecF32
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matVecF32(
        Compute::BufferId dst,
        Compute::BufferId weights,
        Compute::BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::matVecQ4K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matVecQ4K(
        Compute::BufferId dst,
        Compute::BufferId q4kWeights,
        Compute::BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::matVecQ5K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matVecQ5K(
        Compute::BufferId dst,
        Compute::BufferId q5kWeights,
        Compute::BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::matVecQ6K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matVecQ6K(
        Compute::BufferId dst,
        Compute::BufferId q6kWeights,
        Compute::BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::gatedDeltaNetStep
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gatedDeltaNetStep(
        Compute::BufferId out,
        Compute::BufferId stateBuf,
        Compute::BufferId q,
        Compute::BufferId k,
        Compute::BufferId v,
        Compute::BufferId decay,
        Compute::BufferId beta,
        std::size_t numHeads,
        std::size_t headDim) noexcept override;

    /// @copydoc Compute::Backend::gqaAttention
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gqaAttention(
        Compute::BufferId out,
        Compute::BufferId q,
        Compute::BufferId kCache,
        Compute::BufferId vCache,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t seqLen,
        float scale) override;

    /// @copydoc Compute::Backend::splitInterleaved
    [[nodiscard]] std::expected<void, Compute::ErrorCode> splitInterleaved(
        Compute::BufferId firstOut,
        Compute::BufferId secondOut,
        Compute::BufferId src,
        std::size_t numGroups,
        std::size_t halfWidth) noexcept override;

    /// @copydoc Compute::Backend::headRmsNorm
    [[nodiscard]] std::expected<void, Compute::ErrorCode> headRmsNorm(
        Compute::BufferId dst,
        Compute::BufferId src,
        Compute::BufferId weight,
        std::size_t numHeads,
        std::size_t headDim,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::sigmoidMul
    [[nodiscard]] std::expected<void, Compute::ErrorCode> sigmoidMul(
        Compute::BufferId dst,
        Compute::BufferId a,
        Compute::BufferId gate,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::kvCacheAppend
    [[nodiscard]] std::expected<void, Compute::ErrorCode> kvCacheAppend(
        Compute::BufferId kCache,
        Compute::BufferId vCache,
        Compute::BufferId kSrc,
        Compute::BufferId vSrc,
        std::size_t position,
        std::size_t kvDim) noexcept override;

    /// @copydoc Compute::Backend::causalConv1dSilu
    [[nodiscard]] std::expected<void, Compute::ErrorCode> causalConv1dSilu(
        Compute::BufferId out,
        Compute::BufferId convState,
        Compute::BufferId input,
        Compute::BufferId weights,
        std::size_t convDim,
        std::size_t kernelSize) noexcept override;

    /// @copydoc Compute::Backend::deltaNetPrepare
    [[nodiscard]] std::expected<void, Compute::ErrorCode> deltaNetPrepare(
        Compute::BufferId qOut,
        Compute::BufferId kOut,
        Compute::BufferId vOut,
        Compute::BufferId decayOut,
        Compute::BufferId betaOut,
        Compute::BufferId convQkv,
        Compute::BufferId alphaRaw,
        Compute::BufferId betaRaw,
        Compute::BufferId dtBias,
        Compute::BufferId ssmA,
        std::size_t numKHeads,
        std::size_t numVHeads,
        std::size_t stateDim,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::gatedRmsNormSilu
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gatedRmsNormSilu(
        Compute::BufferId dst,
        Compute::BufferId src,
        Compute::BufferId weight,
        Compute::BufferId gate,
        std::size_t numHeads,
        std::size_t headDim,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::addRmsNorm
    [[nodiscard]] std::expected<void, Compute::ErrorCode> addRmsNorm(
        Compute::BufferId normOut,
        Compute::BufferId xInOut,
        Compute::BufferId residual,
        Compute::BufferId weight,
        std::size_t count,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::fusedSwiGluQ4K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> fusedSwiGluQ4K(
        Compute::BufferId dst,
        Compute::BufferId gateWeights,
        Compute::BufferId upWeights,
        Compute::BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupF32
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupF32(
        Compute::BufferId dst,
        Compute::BufferId weights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupQ4K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupQ4K(
        Compute::BufferId dst,
        Compute::BufferId q4kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupQ5K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupQ5K(
        Compute::BufferId dst,
        Compute::BufferId q5kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupQ6K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupQ6K(
        Compute::BufferId dst,
        Compute::BufferId q6kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

private:
    /// @brief Tracks a live `cl_mem` object together with its allocated byte size.
    struct BufferEntry {
        ClMem handle { nullptr }; ///< Underlying OpenCL memory handle.
        std::size_t byteSize { 0 }; ///< Allocated size in bytes.
    };

    /// @brief Private constructor used exclusively by `OpenCLBackend::create`.
    /// @param[in] lib Loaded OpenCL dynamic library handle.
    /// @throws None (noexcept).
    explicit OpenCLBackend(Library lib) noexcept
        : m_lib(std::move(lib))
    {
    }

    /// @brief Looks up a live buffer handle and verifies it holds at least `requiredBytes`.
    /// @param[in] id Buffer handle.
    /// @param[in] requiredBytes Minimum byte length required.
    /// @return `ClMem` handle on success, or `Compute::ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<ClMem, Compute::ErrorCode> requireBuffer(
        Compute::BufferId id,
        std::size_t requiredBytes) const noexcept;

    /// @brief Enqueues a 1D kernel asynchronously on the in-order command queue.
    /// @param[in] kernel Compiled `cl_kernel` handle.
    /// @param[in] globalWorkSize Global 1D work-item count (`>= 1`).
    /// @return Empty expected on success, or `Compute::ErrorCode::BackendFailure`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, Compute::ErrorCode> launch1D(
        ClKernel kernel,
        std::size_t globalWorkSize) const noexcept;

    /// @brief Enqueues a 1D kernel with explicit local workgroup size asynchronously on the in-order command queue.
    /// @param[in] kernel Compiled `cl_kernel` handle.
    /// @param[in] globalWorkSize Global 1D work-item count (must be multiple of `localWorkSize`).
    /// @param[in] localWorkSize Local 1D workgroup size (`>= 1`).
    /// @return Empty expected on success, or `Compute::ErrorCode::BackendFailure`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, Compute::ErrorCode> launch1DWithLocal(
        ClKernel kernel,
        std::size_t globalWorkSize,
        std::size_t localWorkSize) const noexcept;

    Library m_lib; ///< Owned `dlopen` handle (`OCL-001`).
    ClDeviceId m_device { nullptr }; ///< Selected OpenCL device.
    ClContext m_context { nullptr }; ///< Active OpenCL context.
    ClCommandQueue m_queue { nullptr }; ///< Active in-order command queue.
    ClProgram m_program { nullptr }; ///< Compiled kernel program.
    ClKernel m_kAdd { nullptr }; ///< `herald_add` kernel.
    ClKernel m_kRmsNorm { nullptr }; ///< `herald_rms_norm` kernel.
    ClKernel m_kSiluMul { nullptr }; ///< `herald_silu_mul` kernel.
    ClKernel m_kSoftmax { nullptr }; ///< `herald_softmax` kernel.
    ClKernel m_kRope { nullptr }; ///< `herald_rope` kernel.
    ClKernel m_kMatVecF32 { nullptr }; ///< `herald_matvec_f32` kernel.
    ClKernel m_kMatVecQ4K { nullptr }; ///< `herald_matvec_q4_k` kernel.
    ClKernel m_kMatVecQ5K { nullptr }; ///< `herald_matvec_q5_k` kernel.
    ClKernel m_kMatVecQ6K { nullptr }; ///< `herald_matvec_q6_k` kernel.
    ClKernel m_kGatedDeltaNet { nullptr }; ///< `herald_gated_deltanet_step` kernel.
    ClKernel m_kGqaAttention { nullptr }; ///< `herald_gqa_attention` kernel.
    ClKernel m_kSplitInterleaved { nullptr }; ///< `herald_split_interleaved` kernel.
    ClKernel m_kHeadRmsNorm { nullptr }; ///< `herald_head_rms_norm` kernel.
    ClKernel m_kSigmoidMul { nullptr }; ///< `herald_sigmoid_mul` kernel.
    ClKernel m_kKvCacheAppend { nullptr }; ///< `herald_kv_cache_append` kernel.
    ClKernel m_kCausalConv1dSilu { nullptr }; ///< `herald_causal_conv1d_silu` kernel.
    ClKernel m_kDeltaNetPrepare { nullptr }; ///< `herald_deltanet_prepare` kernel.
    ClKernel m_kGatedRmsNormSilu { nullptr }; ///< `herald_gated_rms_norm_silu` kernel.
    ClKernel m_kAddRmsNorm { nullptr }; ///< `herald_add_rms_norm` kernel.
    ClKernel m_kFusedSwiGluQ4K { nullptr }; ///< `herald_fused_swiglu_q4_k` kernel.
    ClKernel m_kEmbF32 { nullptr }; ///< `herald_embedding_lookup_f32` kernel.
    ClKernel m_kEmbQ4K { nullptr }; ///< `herald_embedding_lookup_q4_k` kernel.
    ClKernel m_kEmbQ5K { nullptr }; ///< `herald_embedding_lookup_q5_k` kernel.
    ClKernel m_kEmbQ6K { nullptr }; ///< `herald_embedding_lookup_q6_k` kernel.
    Compute::BackendInfo m_info { }; ///< Backend and device metadata.
    std::string m_buildLog { }; ///< OpenCL program build log.
    std::uint64_t m_nextId { 1 }; ///< Monotonic buffer ID counter.
    std::unordered_map<std::uint64_t, BufferEntry> m_buffers { }; ///< Live `cl_mem` buffer table.
};

} // namespace OpenCL
