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

/// @brief Runtime device selection options for `OpenCLBackend::create` (`REQ-008`, `OCL-001`, `OCL-005`).
struct DeviceSelection {
    bool preferGpu { true }; ///< Prefer `CL_DEVICE_TYPE_GPU` before falling back to all devices.
    std::size_t deviceIndex { 0 }; ///< Index into the enumerated device list.
    std::string libraryPath { }; ///< Optional explicit `libOpenCL.so` path for `dlopen`.
    Compute::KernelProfile kernelProfile { Compute::KernelProfile::Auto }; ///< Kernel hierarchy selection (`Auto` or `Generic`).
    std::string profileOverride { }; ///< Optional explicit profile (`"generic"`, `"amd/gfx1200"`).
};

/// @brief Dynamic `dlopen` OpenCL 1.2/3.0 implementation of `Compute::Backend` (`REQ-007`..`REQ-011`).
/// @details Compiles modular OpenCL C 1.2 kernels at runtime via `kernelSourcesForProfile()` —
///          combining `generic/`, `generic/qwen/qwen35/`, and hardware-specific overrides such as
///          `amd/gfx1200/RDNA4.cl` (`OCL-005`). Targets AMD `gfx1200`, Polaris, NVIDIA Kepler, and
///          NVIDIA Maxwell without any link-time SDK. Enqueues kernels asynchronously on an in-order
///          command queue and synchronizes on blocking host downloads, buffer frees, and destruction.
///          Releases all device buffers, kernels, program, command queue, context, and library handle
///          deterministically on destruction (`ClosedReleasesAllInv`, `OCL-003`).
class OpenCLBackend final : public Compute::Backend {
public:
    /// @brief Loads OpenCL via `dlopen`, selects a device, detects its kernel profile, and compiles kernels.
    /// @param[in] selection Optional device selection, library path, and kernel profile configuration.
    /// @return Owned `OpenCLBackend` on success, or `Compute::ErrorCode` (`NotSupported` / `BackendFailure`).
    /// @throws std::bad_alloc if internal strings or maps fail to allocate.
    [[nodiscard]] static std::expected<std::unique_ptr<OpenCLBackend>, Compute::ErrorCode> create(
        const DeviceSelection& selection = { });

    /// @brief Counts available OpenCL devices matching `selection` without creating contexts (`REQ-008`, `OCL-001`).
    /// @details Uses `clDeviceTypeGpu` when `selection.preferGpu` is set, falling back to `clDeviceTypeAll`
    ///          if no GPU devices are present. Returns `0` when the OpenCL ICD cannot be loaded or on error.
    /// @param[in] selection Device selection hints (`preferGpu` and optional `libraryPath`).
    /// @return Number of enumerated OpenCL devices (`0` if unavailable).
    /// @throws None (noexcept).
    [[nodiscard]] static std::size_t enumerateDeviceCount(const DeviceSelection& selection = { }) noexcept;

    /// @brief Releases all live buffers, kernels, program, queue, context, and `dlopen` handle (`OCL-003`).
    /// @throws None (noexcept).
    ~OpenCLBackend() noexcept override;

    /// @brief Deleted copy constructor (backend owns unique OpenCL context and buffers).
    OpenCLBackend(const OpenCLBackend&) = delete;
    /// @brief Deleted copy assignment operator (backend owns unique OpenCL context and buffers).
    OpenCLBackend& operator=(const OpenCLBackend&) = delete;
    /// @brief Deleted move constructor (backend owns pinned OpenCL handles).
    OpenCLBackend(OpenCLBackend&&) = delete;
    /// @brief Deleted move assignment operator (backend owns pinned OpenCL handles).
    OpenCLBackend& operator=(OpenCLBackend&&) = delete;

    /// @copydoc Compute::Backend::info
    [[nodiscard]] const Compute::BackendInfo& info() const noexcept override { return m_info; }

    /// @copydoc Compute::Backend::deviceGlobalMemBytes
    [[nodiscard]] std::size_t deviceGlobalMemBytes() const noexcept override { return m_globalMemBytes; }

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
        float scale,
        Compute::KvCacheType kvType = Compute::KvCacheType::F32) override;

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
        std::size_t kvDim,
        Compute::KvCacheType kvType = Compute::KvCacheType::F32) noexcept override;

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

    /// @copydoc Compute::Backend::argmax
    [[nodiscard]] std::expected<void, Compute::ErrorCode> argmax(
        Compute::BufferId outVal,
        Compute::BufferId outIdx,
        Compute::BufferId x,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::filterLogitsAbove
    [[nodiscard]] std::expected<void, Compute::ErrorCode> filterLogitsAbove(
        Compute::BufferId outVals,
        Compute::BufferId outIds,
        Compute::BufferId outCount,
        Compute::BufferId x,
        Compute::BufferId maxValBuf,
        std::size_t count,
        float margin,
        std::size_t maxOut) noexcept override;

    /// @copydoc Compute::Backend::applyTokenPenalties
    [[nodiscard]] std::expected<void, Compute::ErrorCode> applyTokenPenalties(
        Compute::BufferId logits,
        std::size_t vocabCount,
        Compute::BufferId seenIds,
        std::size_t seenCount,
        float repetitionPenalty,
        float presencePenalty,
        std::size_t tokenOffset = 0) noexcept override;

    /// @copydoc Compute::Backend::topKSelect
    [[nodiscard]] std::expected<void, Compute::ErrorCode> topKSelect(
        Compute::BufferId outVals,
        Compute::BufferId outIds,
        Compute::BufferId x,
        std::size_t count,
        std::size_t k) noexcept override;

    /// @copydoc Compute::Backend::copyFloatSlice
    [[nodiscard]] std::expected<void, Compute::ErrorCode> copyFloatSlice(
        Compute::BufferId dst,
        Compute::BufferId src,
        std::size_t srcOffsetElems,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::matMatF32
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matMatF32(
        Compute::BufferId dst,
        Compute::BufferId weights,
        Compute::BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::matMatQ4K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matMatQ4K(
        Compute::BufferId dst,
        Compute::BufferId q4kWeights,
        Compute::BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::matMatQ5K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matMatQ5K(
        Compute::BufferId dst,
        Compute::BufferId q5kWeights,
        Compute::BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::matMatQ6K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matMatQ6K(
        Compute::BufferId dst,
        Compute::BufferId q6kWeights,
        Compute::BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupBatchF32
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupBatchF32(
        Compute::BufferId dst,
        Compute::BufferId weights,
        Compute::BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupBatchQ4K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupBatchQ4K(
        Compute::BufferId dst,
        Compute::BufferId q4kWeights,
        Compute::BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupBatchQ5K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupBatchQ5K(
        Compute::BufferId dst,
        Compute::BufferId q5kWeights,
        Compute::BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::embeddingLookupBatchQ6K
    [[nodiscard]] std::expected<void, Compute::ErrorCode> embeddingLookupBatchQ6K(
        Compute::BufferId dst,
        Compute::BufferId q6kWeights,
        Compute::BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::rmsNormBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> rmsNormBatch(
        Compute::BufferId dst,
        Compute::BufferId x,
        Compute::BufferId weight,
        std::size_t count,
        std::size_t batch,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::addRmsNormBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> addRmsNormBatch(
        Compute::BufferId normOut,
        Compute::BufferId xInOut,
        Compute::BufferId residual,
        Compute::BufferId weight,
        std::size_t count,
        std::size_t batch,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::ropeBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> ropeBatch(
        Compute::BufferId dst,
        Compute::BufferId src,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t posStart,
        float thetaBase,
        std::size_t rotaryDim,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::kvCacheAppendBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> kvCacheAppendBatch(
        Compute::BufferId kCache,
        Compute::BufferId vCache,
        Compute::BufferId kSrc,
        Compute::BufferId vSrc,
        std::size_t posStart,
        std::size_t kvDim,
        std::size_t batch,
        Compute::KvCacheType kvType = Compute::KvCacheType::F32) noexcept override;

    /// @copydoc Compute::Backend::causalConv1dSiluBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> causalConv1dSiluBatch(
        Compute::BufferId out,
        Compute::BufferId convState,
        Compute::BufferId input,
        Compute::BufferId weights,
        std::size_t convDim,
        std::size_t kernelSize,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::deltaNetPrepareBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> deltaNetPrepareBatch(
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
        float eps,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::gatedDeltaNetBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gatedDeltaNetBatch(
        Compute::BufferId out,
        Compute::BufferId stateBuf,
        Compute::BufferId q,
        Compute::BufferId k,
        Compute::BufferId v,
        Compute::BufferId decay,
        Compute::BufferId beta,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::copyBuffer
    [[nodiscard]] std::expected<void, Compute::ErrorCode> copyBuffer(
        Compute::BufferId dst,
        Compute::BufferId src,
        std::size_t byteSize,
        std::size_t dstOffset = 0,
        std::size_t srcOffset = 0) noexcept override;

    /// @copydoc Compute::Backend::matVecQ80
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matVecQ80(
        Compute::BufferId dst,
        Compute::BufferId q80Weights,
        Compute::BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Compute::Backend::matMatQ80
    [[nodiscard]] std::expected<void, Compute::ErrorCode> matMatQ80(
        Compute::BufferId dst,
        Compute::BufferId q80Weights,
        Compute::BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::causalConv1dSiluBatchSnap
    [[nodiscard]] std::expected<void, Compute::ErrorCode> causalConv1dSiluBatchSnap(
        Compute::BufferId out,
        Compute::BufferId convState,
        Compute::BufferId input,
        Compute::BufferId weights,
        std::span<const Compute::BufferId> snapBuffers,
        std::size_t convDim,
        std::size_t kernelSize,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::gatedDeltaNetBatchSnap
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gatedDeltaNetBatchSnap(
        Compute::BufferId out,
        Compute::BufferId stateBuf,
        Compute::BufferId q,
        Compute::BufferId k,
        Compute::BufferId v,
        Compute::BufferId decay,
        Compute::BufferId beta,
        std::span<const Compute::BufferId> snapBuffers,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::gqaAttentionBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gqaAttentionBatch(
        Compute::BufferId out,
        Compute::BufferId q,
        Compute::BufferId kCache,
        Compute::BufferId vCache,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t posStart,
        std::size_t batch,
        float scale,
        Compute::KvCacheType kvType = Compute::KvCacheType::F32) override;

    /// @copydoc Compute::Backend::copyFloatSliceBatch
    [[nodiscard]] std::expected<void, Compute::ErrorCode> copyFloatSliceBatch(
        Compute::BufferId dst,
        Compute::BufferId src,
        std::size_t srcStride,
        std::size_t srcOffset,
        std::size_t sliceLen,
        std::size_t batch) noexcept override;

    /// @copydoc Compute::Backend::groupedRmsNorm
    [[nodiscard]] std::expected<void, Compute::ErrorCode> groupedRmsNorm(
        Compute::BufferId dst,
        Compute::BufferId x,
        Compute::BufferId weight,
        std::size_t groups,
        std::size_t groupSize,
        bool weightBroadcast,
        float eps,
        std::size_t weightGroups = 0) noexcept override;

    /// @copydoc Compute::Backend::hcActivateLo
    [[nodiscard]] std::expected<void, Compute::ErrorCode> hcActivateLo(
        Compute::BufferId loInject,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t batch = 1,
        Compute::BufferId loOnlyDst = Compute::invalidBufferId) noexcept override;

    /// @copydoc Compute::Backend::hcCombineStreams
    [[nodiscard]] std::expected<void, Compute::ErrorCode> hcCombineStreams(
        Compute::BufferId mixedOut,
        Compute::BufferId xn,
        Compute::BufferId gate,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Compute::Backend::hcResidualInject
    [[nodiscard]] std::expected<void, Compute::ErrorCode> hcResidualInject(
        Compute::BufferId resHc,
        Compute::BufferId blockOut,
        Compute::BufferId loInject,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Compute::Backend::hcResidualInjectAndNorm
    [[nodiscard]] std::expected<void, Compute::ErrorCode> hcResidualInjectAndNorm(
        Compute::BufferId resHc,
        Compute::BufferId normOut,
        Compute::BufferId blockOut,
        Compute::BufferId loInject,
        Compute::BufferId normWeight,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t hiddenDim,
        bool weightBroadcast,
        float eps,
        std::size_t weightGroups = 0,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Compute::Backend::moeTopKRouter
    [[nodiscard]] std::expected<void, Compute::ErrorCode> moeTopKRouter(
        Compute::BufferId expertIdsOut,
        Compute::BufferId expertWeightsOut,
        Compute::BufferId routerLogits,
        std::size_t numExperts,
        std::size_t topK,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Compute::Backend::moeMatVec
    [[nodiscard]] std::expected<void, Compute::ErrorCode> moeMatVec(
        Compute::BufferId dst,
        Compute::BufferId weights,
        Gguf::TensorType weightType,
        Compute::BufferId x,
        Compute::BufferId expertIds,
        std::size_t rows,
        std::size_t cols,
        std::size_t activeCount,
        bool xStrided,
        std::size_t xGroupSize = 0) noexcept override;

    /// @copydoc Compute::Backend::moeWeightedCombine
    [[nodiscard]] std::expected<void, Compute::ErrorCode> moeWeightedCombine(
        Compute::BufferId dst,
        Compute::BufferId expertOuts,
        Compute::BufferId expertWeights,
        Compute::BufferId sharedOut,
        Compute::BufferId sharedGateLogit,
        std::size_t hiddenDim,
        std::size_t topK,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Compute::Backend::moeFusedSwiGlu
    [[nodiscard]] std::expected<void, Compute::ErrorCode> moeFusedSwiGlu(
        Compute::BufferId dst,
        Compute::BufferId gateWeights,
        Compute::BufferId upWeights,
        Gguf::TensorType weightType,
        Compute::BufferId x,
        Compute::BufferId expertIds,
        std::size_t rows,
        std::size_t cols,
        std::size_t activeCount,
        std::size_t topK = 0) noexcept override;

    /// @copydoc Compute::Backend::moeBuildExpertSchedule
    [[nodiscard]] std::expected<void, Compute::ErrorCode> moeBuildExpertSchedule(
        Compute::BufferId expertOffsets,
        Compute::BufferId sortedSlots,
        Compute::BufferId expertIds,
        std::size_t activeCount,
        std::size_t numExperts) noexcept override;

    /// @copydoc Compute::Backend::moeGroupedFusedSwiGlu
    [[nodiscard]] std::expected<void, Compute::ErrorCode> moeGroupedFusedSwiGlu(
        Compute::BufferId dst,
        Compute::BufferId gateWeights,
        Compute::BufferId upWeights,
        Gguf::TensorType weightType,
        Compute::BufferId x,
        Compute::BufferId expertIds,
        Compute::BufferId expertOffsets,
        Compute::BufferId sortedSlots,
        std::size_t rows,
        std::size_t cols,
        std::size_t numExperts,
        std::size_t activeCount,
        std::size_t topK = 0) noexcept override;

    /// @copydoc Compute::Backend::moeGroupedMatMul
    [[nodiscard]] std::expected<void, Compute::ErrorCode> moeGroupedMatMul(
        Compute::BufferId dst,
        Compute::BufferId weights,
        Gguf::TensorType weightType,
        Compute::BufferId x,
        Compute::BufferId expertIds,
        Compute::BufferId expertOffsets,
        Compute::BufferId sortedSlots,
        std::size_t rows,
        std::size_t cols,
        std::size_t numExperts,
        std::size_t activeCount,
        std::size_t xGroupSize = 1) noexcept override;

    /// @copydoc Compute::Backend::flush
    [[nodiscard]] std::expected<void, Compute::ErrorCode> flush() noexcept override;

    /// @copydoc Compute::Backend::f32ToF16
    [[nodiscard]] std::expected<void, Compute::ErrorCode> f32ToF16(
        Compute::BufferId dstF16,
        Compute::BufferId srcF32,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::f16ToF32
    [[nodiscard]] std::expected<void, Compute::ErrorCode> f16ToF32(
        Compute::BufferId dstF32,
        Compute::BufferId srcF16,
        std::size_t count) noexcept override;

    /// @copydoc Compute::Backend::headRmsNormRope
    [[nodiscard]] std::expected<void, Compute::ErrorCode> headRmsNormRope(
        Compute::BufferId dst,
        Compute::BufferId src,
        Compute::BufferId weight,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t posStart,
        float freqBase,
        std::size_t ropeDim,
        std::size_t batch,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::kNormRopeKvStore
    [[nodiscard]] std::expected<void, Compute::ErrorCode> kNormRopeKvStore(
        Compute::BufferId kCache,
        Compute::BufferId vCache,
        Compute::BufferId kIn,
        Compute::BufferId vIn,
        Compute::BufferId kNormWeight,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t posStart,
        float freqBase,
        std::size_t ropeDim,
        std::size_t batch,
        float eps,
        Compute::KvCacheType kvType) noexcept override;

    /// @copydoc Compute::Backend::mtpConcatHc
    [[nodiscard]] std::expected<void, Compute::ErrorCode> mtpConcatHc(
        Compute::BufferId dst,
        Compute::BufferId eNorm,
        Compute::BufferId hNorm,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Compute::Backend::qsaAppendAndPoolKeys
    [[nodiscard]] std::expected<void, Compute::ErrorCode> qsaAppendAndPoolKeys(
        Compute::BufferId idxKPoolCache,
        Compute::BufferId idxKRawRing,
        Compute::BufferId kRaw,
        Compute::BufferId kNorm,
        std::size_t posStart,
        std::size_t batch,
        std::size_t idxDim,
        std::size_t compressRatio,
        std::size_t ropePosOffset,
        float thetaBase,
        std::size_t rotaryDim,
        float eps) noexcept override;

    /// @copydoc Compute::Backend::qsaScoreAndSelectTopK
    [[nodiscard]] std::expected<void, Compute::ErrorCode> qsaScoreAndSelectTopK(
        Compute::BufferId outSelectedIndices,
        Compute::BufferId outSelectedCounts,
        Compute::BufferId idxQ,
        Compute::BufferId idxKPoolCache,
        std::size_t posStart,
        std::size_t batch,
        std::size_t idxHeads,
        std::size_t idxDim,
        std::size_t compressRatio,
        std::size_t topK) noexcept override;

    /// @copydoc Compute::Backend::gqaAttentionSparse
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gqaAttentionSparse(
        Compute::BufferId out,
        Compute::BufferId q,
        Compute::BufferId kCache,
        Compute::BufferId vCache,
        Compute::BufferId selectedIndices,
        Compute::BufferId selectedCount,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t maxSelected,
        float scale,
        Compute::KvCacheType kvType = Compute::KvCacheType::F32) override;

    /// @copydoc Compute::Backend::gqaAttentionBatchSparse
    [[nodiscard]] std::expected<void, Compute::ErrorCode> gqaAttentionBatchSparse(
        Compute::BufferId out,
        Compute::BufferId q,
        Compute::BufferId kCache,
        Compute::BufferId vCache,
        Compute::BufferId selectedIndices,
        Compute::BufferId selectedCounts,
        std::size_t maxSelected,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t batch,
        float scale,
        Compute::KvCacheType kvType = Compute::KvCacheType::F32) override;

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

    /// @brief Enqueues a 2D kernel with explicit local workgroup dimensions asynchronously.
    /// @param[in] kernel Compiled `cl_kernel` handle.
    /// @param[in] global0 Global size along dimension 0.
    /// @param[in] global1 Global size along dimension 1.
    /// @param[in] local0 Local workgroup size along dimension 0.
    /// @param[in] local1 Local workgroup size along dimension 1.
    /// @return Empty expected on success, or `Compute::ErrorCode::BackendFailure`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<void, Compute::ErrorCode> launch2DWithLocal(
        ClKernel kernel,
        std::size_t global0,
        std::size_t global1,
        std::size_t local0,
        std::size_t local1) const noexcept;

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
    ClKernel m_kKvCacheAppendQuant { nullptr }; ///< `herald_kv_cache_append_quant` kernel.
    ClKernel m_kCausalConv1dSilu { nullptr }; ///< `herald_causal_conv1d_silu` kernel.
    ClKernel m_kDeltaNetPrepare { nullptr }; ///< `herald_deltanet_prepare` kernel.
    ClKernel m_kGatedRmsNormSilu { nullptr }; ///< `herald_gated_rms_norm_silu` kernel.
    ClKernel m_kAddRmsNorm { nullptr }; ///< `herald_add_rms_norm` kernel.
    ClKernel m_kFusedSwiGluQ4K { nullptr }; ///< `herald_fused_swiglu_q4_k` kernel.
    ClKernel m_kEmbF32 { nullptr }; ///< `herald_embedding_lookup_f32` kernel.
    ClKernel m_kEmbQ4K { nullptr }; ///< `herald_embedding_lookup_q4_k` kernel.
    ClKernel m_kEmbQ5K { nullptr }; ///< `herald_embedding_lookup_q5_k` kernel.
    ClKernel m_kEmbQ6K { nullptr }; ///< `herald_embedding_lookup_q6_k` kernel.
    ClKernel m_kArgmaxStage1 { nullptr }; ///< `herald_argmax_stage1` kernel.
    ClKernel m_kArgmaxStage2 { nullptr }; ///< `herald_argmax_stage2` kernel.
    ClKernel m_kFilterLogits { nullptr }; ///< `herald_filter_logits_above` kernel.
    ClKernel m_kApplyTokenPenalties { nullptr }; ///< `herald_apply_token_penalties` kernel (`REQ-009`, `REQ-019`).
    ClKernel m_kTopKStage1 { nullptr }; ///< `herald_topk_stage1` kernel (`REQ-009`, `REQ-019`).
    ClKernel m_kTopKStage2 { nullptr }; ///< `herald_topk_stage2` kernel (`REQ-009`, `REQ-019`).
    ClKernel m_kCopyFloatSlice { nullptr }; ///< `herald_copy_float_slice` kernel.
    ClKernel m_kMatMatF32 { nullptr }; ///< `herald_matmat_f32` kernel.
    ClKernel m_kMatMatQ4K { nullptr }; ///< `herald_matmat_q4_k` kernel.
    ClKernel m_kMatMatQ5K { nullptr }; ///< `herald_matmat_q5_k` kernel.
    ClKernel m_kMatMatQ6K { nullptr }; ///< `herald_matmat_q6_k` kernel.
    ClKernel m_kEmbBatchF32 { nullptr }; ///< `herald_embedding_lookup_batch_f32` kernel.
    ClKernel m_kEmbBatchQ4K { nullptr }; ///< `herald_embedding_lookup_batch_q4_k` kernel.
    ClKernel m_kEmbBatchQ5K { nullptr }; ///< `herald_embedding_lookup_batch_q5_k` kernel.
    ClKernel m_kEmbBatchQ6K { nullptr }; ///< `herald_embedding_lookup_batch_q6_k` kernel.
    ClKernel m_kRmsNormBatch { nullptr }; ///< `herald_rms_norm_batch` kernel.
    ClKernel m_kAddRmsNormBatch { nullptr }; ///< `herald_add_rms_norm_batch` kernel.
    ClKernel m_kRopeBatch { nullptr }; ///< `herald_rope_batch` kernel.
    ClKernel m_kKvCacheAppendBatch { nullptr }; ///< `herald_kv_cache_append_batch` kernel.
    ClKernel m_kKvCacheAppendBatchQuant { nullptr }; ///< `herald_kv_cache_append_batch_quant` kernel.
    ClKernel m_kCausalConv1dSiluBatch { nullptr }; ///< `herald_causal_conv1d_silu_batch` kernel.
    ClKernel m_kDeltaNetPrepareBatch { nullptr }; ///< `herald_deltanet_prepare_batch` kernel.
    ClKernel m_kGatedDeltaNetBatch { nullptr }; ///< `herald_gated_deltanet_batch` kernel.
    ClKernel m_kGqaAttentionBatch { nullptr }; ///< `herald_gqa_attention_batch` kernel.
    ClKernel m_kGqaSplitKStage1 { nullptr }; ///< `herald_gqa_splitk_stage1` kernel.
    ClKernel m_kGqaSplitKCombine { nullptr }; ///< `herald_gqa_splitk_combine` kernel.
    ClKernel m_kMatVecQ80 { nullptr }; ///< `herald_matvec_q8_0` kernel.
    ClKernel m_kMatMatQ80 { nullptr }; ///< `herald_matmat_q8_0` kernel.
    ClKernel m_kMatMatSmallQ4K { nullptr }; ///< `herald_amd_gfx1200_matmat_small_q4_k` kernel.
    ClKernel m_kMatMatSmallQ5K { nullptr }; ///< `herald_amd_gfx1200_matmat_small_q5_k` kernel.
    ClKernel m_kMatMatSmallQ6K { nullptr }; ///< `herald_amd_gfx1200_matmat_small_q6_k` kernel.
    ClKernel m_kMatMatSmallQ80 { nullptr }; ///< `herald_amd_gfx1200_matmat_small_q8_0` kernel (`OCL-005`).
    ClKernel m_kMatMatWmmaQ4K { nullptr }; ///< `herald_amd_gfx1200_matmat_wmma_q4_k` kernel (`OCL-005`).
    ClKernel m_kMatMatWmmaQ5K { nullptr }; ///< `herald_amd_gfx1200_matmat_wmma_q5_k` kernel (`OCL-005`).
    ClKernel m_kMatMatWmmaQ6K { nullptr }; ///< `herald_amd_gfx1200_matmat_wmma_q6_k` kernel (`OCL-005`).
    ClKernel m_kGatedDeltaNetBatchRDNA4 { nullptr }; ///< `herald_amd_gfx1200_gated_deltanet_batch` kernel (`OCL-005`).
    ClKernel m_kGatedDeltaNetWyChunk16RDNA4 { nullptr }; ///< `herald_amd_gfx1200_gated_deltanet_wy_chunk16` kernel (`OCL-005`).
    ClKernel m_kGqaFlashWmma256RDNA4 { nullptr }; ///< `herald_amd_gfx1200_gqa_flash_wmma_256` kernel (`OCL-005`).
    ClKernel m_kCausalConv1dSiluBatchSnap { nullptr }; ///< `herald_causal_conv1d_silu_batch_snap` kernel.
    ClKernel m_kGatedDeltaNetBatchSnap { nullptr }; ///< `herald_gated_deltanet_batch_snap` kernel.
    ClKernel m_kGroupedRmsNorm { nullptr }; ///< `herald_grouped_rms_norm` kernel (`REQ-019`).
    ClKernel m_kHcActivateLo { nullptr }; ///< `herald_hc_activate_lo` kernel (`REQ-019`).
    ClKernel m_kHcCombineStreams { nullptr }; ///< `herald_hc_combine_streams` kernel (`REQ-019`).
    ClKernel m_kHcResidualInject { nullptr }; ///< `herald_hc_residual_inject` kernel (`REQ-019`).
    ClKernel m_kHcResidualInjectAndNorm { nullptr }; ///< `herald_hc_residual_inject_and_norm` kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kF32ToF16 { nullptr }; ///< `herald_f32_to_f16` kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kF16ToF32 { nullptr }; ///< `herald_f16_to_f32` kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kMoeTopKRouter { nullptr }; ///< `herald_moe_topk_router` kernel (`REQ-019`).
    ClKernel m_kMoeWeightedCombine { nullptr }; ///< `herald_moe_weighted_combine` kernel (`REQ-019`).
    ClKernel m_kMoeMatVecF32 { nullptr }; ///< `herald_moe_matvec_f32` kernel (`REQ-019`).
    ClKernel m_kMoeMatVecQ4K { nullptr }; ///< `herald_moe_matvec_q4_k` kernel (`REQ-019`).
    ClKernel m_kMoeMatVecQ5K { nullptr }; ///< `herald_moe_matvec_q5_k` kernel (`REQ-019`).
    ClKernel m_kMoeMatVecQ6K { nullptr }; ///< `herald_moe_matvec_q6_k` kernel (`REQ-019`).
    ClKernel m_kMoeMatVecQ80 { nullptr }; ///< `herald_moe_matvec_q8_0` kernel (`REQ-019`).
    ClKernel m_kMoeMatVecIQ4XS { nullptr }; ///< `herald_moe_matvec_iq4_xs` kernel (`REQ-019`).
    ClKernel m_kMoeFusedSwiGluQ4K { nullptr }; ///< `herald_moe_fused_swiglu_q4_k` kernel (`REQ-019`).
    ClKernel m_kMoeFusedSwiGluQ5K { nullptr }; ///< `herald_moe_fused_swiglu_q5_k` kernel (`REQ-019`).
    ClKernel m_kMoeFusedSwiGluIQ4XS { nullptr }; ///< `herald_moe_fused_swiglu_iq4_xs` kernel (`REQ-019`).
    ClKernel m_kCopyFloatSliceBatch { nullptr }; ///< `herald_copy_float_slice_batch` kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kMatMatWmmaQ80 { nullptr }; ///< `herald_amd_gfx1200_matmat_wmma_q8_0` kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kMoeBuildSchedule { nullptr }; ///< `herald_moe_build_schedule` CSR scheduler kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kMoeWmmaSwiGluQ4K { nullptr }; ///< `herald_amd_gfx1200_moe_wmma_swiglu_q4_k` kernel (`OCL-005`).
    ClKernel m_kMoeWmmaSwiGluQ5K { nullptr }; ///< `herald_amd_gfx1200_moe_wmma_swiglu_q5_k` kernel (`OCL-005`).
    ClKernel m_kMoeWmmaSwiGluIQ4XS { nullptr }; ///< `herald_amd_gfx1200_moe_wmma_swiglu_iq4_xs` kernel (`OCL-005`).
    ClKernel m_kMoeWmmaQ4K { nullptr }; ///< `herald_amd_gfx1200_moe_wmma_q4_k` kernel (`OCL-005`).
    ClKernel m_kMoeWmmaQ5K { nullptr }; ///< `herald_amd_gfx1200_moe_wmma_q5_k` kernel (`OCL-005`).
    ClKernel m_kMoeWmmaQ6K { nullptr }; ///< `herald_amd_gfx1200_moe_wmma_q6_k` kernel (`OCL-005`).
    ClKernel m_kMoeWmmaIQ4XS { nullptr }; ///< `herald_amd_gfx1200_moe_wmma_iq4_xs` kernel (`OCL-005`).
    ClKernel m_kHeadRmsNormRope { nullptr }; ///< `herald_head_rms_norm_rope` fused norm+RoPE kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kKNormRopeKvStore { nullptr }; ///< `herald_k_norm_rope_kv_store` fused K norm+RoPE+KV store (`REQ-008`, `REQ-019`).
    ClKernel m_kMtpConcatHc { nullptr }; ///< `herald_mtp_concat_hc` Qwen4 MTP concat kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kQsaPoolKeys { nullptr }; ///< `herald_qsa_pool_keys` QSA block pooling kernel (`REQ-008`, `REQ-019`).
    ClKernel m_kQsaUpdateRawRing { nullptr }; ///< `herald_qsa_update_raw_ring` QSA raw ring update (`REQ-008`, `REQ-019`).
    ClKernel m_kQsaScorePools { nullptr }; ///< `herald_qsa_score_pools` QSA indexer scoring (`REQ-008`, `REQ-019`).
    ClKernel m_kQsaScorePoolsWmma { nullptr }; ///< `herald_amd_gfx1200_qsa_score_pools_wmma` RDNA 4 WMMA prefill scorer (`REQ-008`, `REQ-019`, `OCL-005`).
    ClKernel m_kQsaScorePoolsWave32 { nullptr }; ///< `herald_amd_gfx1200_qsa_score_pools_wave32` Wave32 decode scorer (`REQ-008`, `REQ-019`, `OCL-005`).
    ClKernel m_kQsaSelectTopKPools { nullptr }; ///< `herald_qsa_select_topk_pools` radix top-K selector (`REQ-008`, `REQ-019`).
    ClKernel m_kGqaAttentionSparse { nullptr }; ///< `herald_gqa_attention_sparse` generic sparse decode (`REQ-008`, `REQ-019`).
    ClKernel m_kGqaAttentionBatchSparse { nullptr }; ///< `herald_gqa_attention_batch_sparse` generic sparse batch (`REQ-008`, `REQ-019`).
    ClKernel m_kGqaSparseSplitKStage1RDNA4 { nullptr }; ///< `herald_amd_gfx1200_gqa_sparse_splitk_stage1` Wave32 override (`OCL-005`).
    ClKernel m_kGqaBatchSparseRDNA4 { nullptr }; ///< `herald_amd_gfx1200_gqa_batch_sparse` Wave32 override (`OCL-005`).
    ClMem m_qsaScoresBuf { nullptr }; ///< Lazily grown internal QSA score scratch `[batch * maxPools]` floats.
    std::size_t m_qsaScoresCap { 0 }; ///< Capacity of `m_qsaScoresBuf` in bytes.
    ClMem m_pinnedBuf { nullptr }; ///< Persistent host-accessible `CL_MEM_ALLOC_HOST_PTR` staging buffer.
    std::byte* m_pinnedPtr { nullptr }; ///< Mapped host pointer for `m_pinnedBuf`, or `nullptr` if unavailable.
    std::size_t m_pinnedSize { 0 }; ///< Size of `m_pinnedBuf` in bytes.
    ClKernel m_kMoeMatVecQ5KSmallK { nullptr }; ///< `herald_amd_gfx1200_moe_matvec_q5_k_smallk` half-warp K=512 kernel (`OCL-005`).
    ClKernel m_kMoeDedupSwiGluQ4K { nullptr }; ///< `herald_amd_gfx1200_moe_dedup_swiglu_q4_k` CSR small-batch kernel (`OCL-005`).
    ClKernel m_kMoeDedupSwiGluQ5K { nullptr }; ///< `herald_amd_gfx1200_moe_dedup_swiglu_q5_k` CSR small-batch kernel (`OCL-005`).
    ClKernel m_kMoeDedupSwiGluIQ4XS { nullptr }; ///< `herald_amd_gfx1200_moe_dedup_swiglu_iq4_xs` CSR small-batch kernel (`OCL-005`).
    ClKernel m_kMoeDedupMatVecQ4K { nullptr }; ///< `herald_amd_gfx1200_moe_dedup_matvec_q4_k` CSR small-batch kernel (`OCL-005`).
    ClKernel m_kMoeDedupMatVecQ5K { nullptr }; ///< `herald_amd_gfx1200_moe_dedup_matvec_q5_k` CSR small-batch kernel (`OCL-005`).
    ClKernel m_kMoeDedupMatVecQ6K { nullptr }; ///< `herald_amd_gfx1200_moe_dedup_matvec_q6_k` CSR small-batch kernel (`OCL-005`).
    ClKernel m_kMoeDedupMatVecIQ4XS { nullptr }; ///< `herald_amd_gfx1200_moe_dedup_matvec_iq4_xs` CSR small-batch kernel (`OCL-005`).
    std::size_t m_globalMemBytes { 0 }; ///< Queried `CL_DEVICE_GLOBAL_MEM_SIZE` in bytes.
    ClMem m_argmaxVals { nullptr }; ///< Internal 64-float argmax stage-1 scratch (not in `m_buffers`).
    ClMem m_argmaxIds { nullptr }; ///< Internal 64-uint32 argmax stage-1 scratch (not in `m_buffers`).
    ClMem m_topKStage1Vals { nullptr }; ///< Internal `64 * 256`-float top-K stage-1 scratch (not in `m_buffers`).
    ClMem m_topKStage1Ids { nullptr }; ///< Internal `64 * 256`-uint32 top-K stage-1 scratch (not in `m_buffers`).
    ClMem m_gqaPartialOut { nullptr }; ///< Internal Split-K GQA partial numerator scratch (`64*16*256` floats).
    ClMem m_gqaPartialMax { nullptr }; ///< Internal Split-K GQA partial max scratch (`64*16` floats).
    ClMem m_gqaPartialDenom { nullptr }; ///< Internal Split-K GQA partial denom scratch (`64*16` floats).
    Compute::BackendInfo m_info { }; ///< Backend and device metadata.
    std::string m_buildLog { }; ///< OpenCL program build log.
    std::uint64_t m_nextId { 1 }; ///< Monotonic buffer ID counter.
    std::unordered_map<std::uint64_t, BufferEntry> m_buffers { }; ///< Live `cl_mem` buffer table.
};

} // namespace OpenCL
