#pragma once

#include "compute/Backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace Compute {

namespace Kernels::X8664 {
    class ThreadPool;
} // namespace Kernels::X8664

/// @brief Runtime options controlling `CpuBackend` kernel selection and threading (`REQ-008`, `COMP-005`).
struct CpuOptions {
    KernelProfile profile { KernelProfile::Auto }; ///< `Auto` selects best host tier (`amd/zen3` or `x86_64/generic`); `Generic` forces scalar oracle.
    std::size_t numThreads { 0 }; ///< Worker thread count (`0` uses `std::thread::hardware_concurrency()`, clamped to `>= 1`).
    std::string profileOverride { }; ///< Optional explicit profile (`"generic"`, `"x86_64/generic"`, `"amd/zen3"`).
};

/// @brief Active CPU kernel dispatch tier selected at construction (`COMP-005`).
enum class CpuKernelTier : std::uint8_t {
    Generic, ///< Portable scalar ISO C++23 oracle (`kernels/generic/`).
    X8664Generic, ///< Baseline x86-64 fused SSE2 + `std::thread` (`kernels/x86_64/generic/`).
    AmdZen3 ///< CPUID/XGETBV-gated AMD Zen 3 AVX2+FMA3+F16C (`kernels/amd/zen3/`).
};

/// @brief Portable C++23 CPU reference implementation of `Compute::Backend` (`REQ-007`, `REQ-008`, `REQ-009`, `COMP-005`).
/// @details Works on any `POSIX.1-2024` host with zero external dependencies. Supports both the
///          portable scalar `generic/` oracle and the multi-threaded SSE2 `x86_64/generic/` baseline.
class CpuBackend final : public Backend {
public:
    /// @brief Constructs a `CpuBackend` instance with the requested kernel profile and thread count.
    /// @param[in] options Optional kernel profile and worker thread count configuration.
    /// @throws std::bad_alloc if initializing `BackendInfo` strings or the worker pool fails.
    explicit CpuBackend(CpuOptions options = { });

    /// @brief Shuts down any worker thread pool and releases host buffers.
    /// @throws None (noexcept).
    ~CpuBackend() noexcept override;

    /// @brief Deleted copy constructor (backend owns unique host buffers and pool).
    CpuBackend(const CpuBackend&) = delete;
    /// @brief Deleted copy assignment operator (backend owns unique host buffers and pool).
    CpuBackend& operator=(const CpuBackend&) = delete;
    /// @brief Deleted move constructor (backend manages live worker threads).
    CpuBackend(CpuBackend&&) = delete;
    /// @brief Deleted move assignment operator (backend manages live worker threads).
    CpuBackend& operator=(CpuBackend&&) = delete;

    /// @brief Returns metadata describing the CPU reference backend.
    /// @return Const reference to `BackendInfo`.
    /// @throws None (noexcept).
    [[nodiscard]] const BackendInfo& info() const noexcept override { return m_info; }

    /// @brief Returns the count of currently live allocated buffers (leak check helper).
    /// @return Number of live buffers.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t liveBufferCount() const noexcept { return m_buffers.size(); }

    /// @copydoc Backend::allocate
    [[nodiscard]] std::expected<BufferId, ErrorCode> allocate(std::size_t byteSize) override;

    /// @copydoc Backend::free
    [[nodiscard]] std::expected<void, ErrorCode> free(BufferId id) noexcept override;

    /// @copydoc Backend::bufferSize
    [[nodiscard]] std::expected<std::size_t, ErrorCode> bufferSize(BufferId id) const noexcept override;

    /// @copydoc Backend::upload
    [[nodiscard]] std::expected<void, ErrorCode> upload(
        BufferId dst,
        std::span<const std::byte> src,
        std::size_t dstOffset = 0) noexcept override;

    /// @copydoc Backend::download
    [[nodiscard]] std::expected<void, ErrorCode> download(
        BufferId src,
        std::span<std::byte> dst,
        std::size_t srcOffset = 0) const noexcept override;

    /// @copydoc Backend::add
    [[nodiscard]] std::expected<void, ErrorCode> add(
        BufferId dst,
        BufferId a,
        BufferId b,
        std::size_t count) noexcept override;

    /// @copydoc Backend::rmsNorm
    [[nodiscard]] std::expected<void, ErrorCode> rmsNorm(
        BufferId dst,
        BufferId x,
        BufferId weight,
        std::size_t count,
        float eps) noexcept override;

    /// @copydoc Backend::siluMul
    [[nodiscard]] std::expected<void, ErrorCode> siluMul(
        BufferId dst,
        BufferId gate,
        BufferId up,
        std::size_t count) noexcept override;

    /// @copydoc Backend::softmax
    [[nodiscard]] std::expected<void, ErrorCode> softmax(
        BufferId dst,
        BufferId x,
        std::size_t count) noexcept override;

    /// @copydoc Backend::rope
    [[nodiscard]] std::expected<void, ErrorCode> rope(
        BufferId dst,
        BufferId src,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t position,
        float thetaBase,
        std::size_t rotaryDim = 0) noexcept override;

    /// @copydoc Backend::matVecF32
    [[nodiscard]] std::expected<void, ErrorCode> matVecF32(
        BufferId dst,
        BufferId weights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::matVecQ4K
    [[nodiscard]] std::expected<void, ErrorCode> matVecQ4K(
        BufferId dst,
        BufferId q4kWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::matVecQ5K
    [[nodiscard]] std::expected<void, ErrorCode> matVecQ5K(
        BufferId dst,
        BufferId q5kWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::matVecQ6K
    [[nodiscard]] std::expected<void, ErrorCode> matVecQ6K(
        BufferId dst,
        BufferId q6kWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::gatedDeltaNetStep
    [[nodiscard]] std::expected<void, ErrorCode> gatedDeltaNetStep(
        BufferId out,
        BufferId stateBuf,
        BufferId q,
        BufferId k,
        BufferId v,
        BufferId decay,
        BufferId beta,
        std::size_t numHeads,
        std::size_t headDim) noexcept override;

    /// @copydoc Backend::gqaAttention
    [[nodiscard]] std::expected<void, ErrorCode> gqaAttention(
        BufferId out,
        BufferId q,
        BufferId kCache,
        BufferId vCache,
        std::size_t numQHeads,
        std::size_t numKVHeads,
        std::size_t headDim,
        std::size_t seqLen,
        float scale,
        KvCacheType kvType = KvCacheType::F32) override;

    /// @copydoc Backend::splitInterleaved
    [[nodiscard]] std::expected<void, ErrorCode> splitInterleaved(
        BufferId firstOut,
        BufferId secondOut,
        BufferId src,
        std::size_t numGroups,
        std::size_t halfWidth) noexcept override;

    /// @copydoc Backend::headRmsNorm
    [[nodiscard]] std::expected<void, ErrorCode> headRmsNorm(
        BufferId dst,
        BufferId src,
        BufferId weight,
        std::size_t numHeads,
        std::size_t headDim,
        float eps) noexcept override;

    /// @copydoc Backend::sigmoidMul
    [[nodiscard]] std::expected<void, ErrorCode> sigmoidMul(
        BufferId dst,
        BufferId a,
        BufferId gate,
        std::size_t count) noexcept override;

    /// @copydoc Backend::kvCacheAppend
    [[nodiscard]] std::expected<void, ErrorCode> kvCacheAppend(
        BufferId kCache,
        BufferId vCache,
        BufferId kSrc,
        BufferId vSrc,
        std::size_t position,
        std::size_t kvDim,
        KvCacheType kvType = KvCacheType::F32) noexcept override;

    /// @copydoc Backend::causalConv1dSilu
    [[nodiscard]] std::expected<void, ErrorCode> causalConv1dSilu(
        BufferId out,
        BufferId convState,
        BufferId input,
        BufferId weights,
        std::size_t convDim,
        std::size_t kernelSize) noexcept override;

    /// @copydoc Backend::deltaNetPrepare
    [[nodiscard]] std::expected<void, ErrorCode> deltaNetPrepare(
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
        float eps) noexcept override;

    /// @copydoc Backend::gatedRmsNormSilu
    [[nodiscard]] std::expected<void, ErrorCode> gatedRmsNormSilu(
        BufferId dst,
        BufferId src,
        BufferId weight,
        BufferId gate,
        std::size_t numHeads,
        std::size_t headDim,
        float eps) noexcept override;

    /// @copydoc Backend::addRmsNorm
    [[nodiscard]] std::expected<void, ErrorCode> addRmsNorm(
        BufferId normOut,
        BufferId xInOut,
        BufferId residual,
        BufferId weight,
        std::size_t count,
        float eps) noexcept override;

    /// @copydoc Backend::fusedSwiGluQ4K
    [[nodiscard]] std::expected<void, ErrorCode> fusedSwiGluQ4K(
        BufferId dst,
        BufferId gateWeights,
        BufferId upWeights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::embeddingLookupF32
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupF32(
        BufferId dst,
        BufferId weights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::embeddingLookupQ4K
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupQ4K(
        BufferId dst,
        BufferId q4kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::embeddingLookupQ5K
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupQ5K(
        BufferId dst,
        BufferId q5kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::embeddingLookupQ6K
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupQ6K(
        BufferId dst,
        BufferId q6kWeights,
        std::size_t tokenId,
        std::size_t vocabSize,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::argmax
    [[nodiscard]] std::expected<void, ErrorCode> argmax(
        BufferId outVal,
        BufferId outIdx,
        BufferId x,
        std::size_t count) noexcept override;

    /// @copydoc Backend::filterLogitsAbove
    [[nodiscard]] std::expected<void, ErrorCode> filterLogitsAbove(
        BufferId outVals,
        BufferId outIds,
        BufferId outCount,
        BufferId x,
        BufferId maxValBuf,
        std::size_t count,
        float margin,
        std::size_t maxOut) noexcept override;

    /// @copydoc Backend::applyTokenPenalties
    [[nodiscard]] std::expected<void, ErrorCode> applyTokenPenalties(
        BufferId logits,
        std::size_t vocabCount,
        BufferId seenIds,
        std::size_t seenCount,
        float repetitionPenalty,
        float presencePenalty,
        std::size_t tokenOffset = 0) noexcept override;

    /// @copydoc Backend::topKSelect
    [[nodiscard]] std::expected<void, ErrorCode> topKSelect(
        BufferId outVals,
        BufferId outIds,
        BufferId x,
        std::size_t count,
        std::size_t k) noexcept override;

    /// @copydoc Backend::copyFloatSlice
    [[nodiscard]] std::expected<void, ErrorCode> copyFloatSlice(
        BufferId dst,
        BufferId src,
        std::size_t srcOffsetElems,
        std::size_t count) noexcept override;

    /// @copydoc Backend::matMatF32
    [[nodiscard]] std::expected<void, ErrorCode> matMatF32(
        BufferId dst,
        BufferId weights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::matMatQ4K
    [[nodiscard]] std::expected<void, ErrorCode> matMatQ4K(
        BufferId dst,
        BufferId q4kWeights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::matMatQ5K
    [[nodiscard]] std::expected<void, ErrorCode> matMatQ5K(
        BufferId dst,
        BufferId q5kWeights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::matMatQ6K
    [[nodiscard]] std::expected<void, ErrorCode> matMatQ6K(
        BufferId dst,
        BufferId q6kWeights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::embeddingLookupBatchF32
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupBatchF32(
        BufferId dst,
        BufferId weights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::embeddingLookupBatchQ4K
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupBatchQ4K(
        BufferId dst,
        BufferId q4kWeights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::embeddingLookupBatchQ5K
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupBatchQ5K(
        BufferId dst,
        BufferId q5kWeights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::embeddingLookupBatchQ6K
    [[nodiscard]] std::expected<void, ErrorCode> embeddingLookupBatchQ6K(
        BufferId dst,
        BufferId q6kWeights,
        BufferId tokenIds,
        std::size_t vocabSize,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::copyBuffer
    [[nodiscard]] std::expected<void, ErrorCode> copyBuffer(
        BufferId dst,
        BufferId src,
        std::size_t byteSize,
        std::size_t dstOffset = 0,
        std::size_t srcOffset = 0) noexcept override;

    /// @copydoc Backend::matVecQ80
    [[nodiscard]] std::expected<void, ErrorCode> matVecQ80(
        BufferId dst,
        BufferId q80Weights,
        BufferId vec,
        std::size_t rows,
        std::size_t cols) noexcept override;

    /// @copydoc Backend::matMatQ80
    [[nodiscard]] std::expected<void, ErrorCode> matMatQ80(
        BufferId dst,
        BufferId q80Weights,
        BufferId mat,
        std::size_t rows,
        std::size_t cols,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::causalConv1dSiluBatchSnap
    [[nodiscard]] std::expected<void, ErrorCode> causalConv1dSiluBatchSnap(
        BufferId out,
        BufferId convState,
        BufferId input,
        BufferId weights,
        std::span<const BufferId> snapBuffers,
        std::size_t convDim,
        std::size_t kernelSize,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::gatedDeltaNetBatchSnap
    [[nodiscard]] std::expected<void, ErrorCode> gatedDeltaNetBatchSnap(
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
        std::size_t batch) noexcept override;

    /// @copydoc Backend::rmsNormBatch
    [[nodiscard]] std::expected<void, ErrorCode> rmsNormBatch(
        BufferId dst,
        BufferId x,
        BufferId weight,
        std::size_t count,
        std::size_t batch,
        float eps) noexcept override;

    /// @copydoc Backend::addRmsNormBatch
    [[nodiscard]] std::expected<void, ErrorCode> addRmsNormBatch(
        BufferId normOut,
        BufferId xInOut,
        BufferId residual,
        BufferId weight,
        std::size_t count,
        std::size_t batch,
        float eps) noexcept override;

    /// @copydoc Backend::ropeBatch
    [[nodiscard]] std::expected<void, ErrorCode> ropeBatch(
        BufferId dst,
        BufferId src,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t posStart,
        float thetaBase,
        std::size_t rotaryDim,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::kvCacheAppendBatch
    [[nodiscard]] std::expected<void, ErrorCode> kvCacheAppendBatch(
        BufferId kCache,
        BufferId vCache,
        BufferId kSrc,
        BufferId vSrc,
        std::size_t posStart,
        std::size_t kvDim,
        std::size_t batch,
        KvCacheType kvType = KvCacheType::F32) noexcept override;

    /// @copydoc Backend::causalConv1dSiluBatch
    [[nodiscard]] std::expected<void, ErrorCode> causalConv1dSiluBatch(
        BufferId out,
        BufferId convState,
        BufferId input,
        BufferId weights,
        std::size_t convDim,
        std::size_t kernelSize,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::deltaNetPrepareBatch
    [[nodiscard]] std::expected<void, ErrorCode> deltaNetPrepareBatch(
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
        std::size_t batch) noexcept override;

    /// @copydoc Backend::gatedDeltaNetBatch
    [[nodiscard]] std::expected<void, ErrorCode> gatedDeltaNetBatch(
        BufferId out,
        BufferId stateBuf,
        BufferId q,
        BufferId k,
        BufferId v,
        BufferId decay,
        BufferId beta,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::gqaAttentionBatch
    [[nodiscard]] std::expected<void, ErrorCode> gqaAttentionBatch(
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
        KvCacheType kvType = KvCacheType::F32) override;

    /// @copydoc Backend::copyFloatSliceBatch
    [[nodiscard]] std::expected<void, ErrorCode> copyFloatSliceBatch(
        BufferId dst,
        BufferId src,
        std::size_t srcStride,
        std::size_t srcOffset,
        std::size_t sliceLen,
        std::size_t batch) noexcept override;

    /// @copydoc Backend::groupedRmsNorm
    [[nodiscard]] std::expected<void, ErrorCode> groupedRmsNorm(
        BufferId dst,
        BufferId x,
        BufferId weight,
        std::size_t groups,
        std::size_t groupSize,
        bool weightBroadcast,
        float eps,
        std::size_t weightGroups = 0) noexcept override;

    /// @copydoc Backend::hcActivateLo
    [[nodiscard]] std::expected<void, ErrorCode> hcActivateLo(
        BufferId loInject,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t batch = 1,
        BufferId loOnlyDst = invalidBufferId) noexcept override;

    /// @copydoc Backend::hcCombineStreams
    [[nodiscard]] std::expected<void, ErrorCode> hcCombineStreams(
        BufferId mixedOut,
        BufferId xn,
        BufferId gate,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Backend::hcResidualInject
    [[nodiscard]] std::expected<void, ErrorCode> hcResidualInject(
        BufferId resHc,
        BufferId blockOut,
        BufferId loInject,
        std::size_t loDim,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Backend::hcResidualInjectAndNorm
    [[nodiscard]] std::expected<void, ErrorCode> hcResidualInjectAndNorm(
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
        std::size_t batch = 1) noexcept override;

    /// @copydoc Backend::moeTopKRouter
    [[nodiscard]] std::expected<void, ErrorCode> moeTopKRouter(
        BufferId expertIdsOut,
        BufferId expertWeightsOut,
        BufferId routerLogits,
        std::size_t numExperts,
        std::size_t topK,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Backend::moeMatVec
    [[nodiscard]] std::expected<void, ErrorCode> moeMatVec(
        BufferId dst,
        BufferId weights,
        Gguf::TensorType weightType,
        BufferId x,
        BufferId expertIds,
        std::size_t rows,
        std::size_t cols,
        std::size_t activeCount,
        bool xStrided,
        std::size_t xGroupSize = 0) noexcept override;

    /// @copydoc Backend::moeWeightedCombine
    [[nodiscard]] std::expected<void, ErrorCode> moeWeightedCombine(
        BufferId dst,
        BufferId expertOuts,
        BufferId expertWeights,
        BufferId sharedOut,
        BufferId sharedGateLogit,
        std::size_t hiddenDim,
        std::size_t topK,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Backend::moeFusedSwiGlu
    [[nodiscard]] std::expected<void, ErrorCode> moeFusedSwiGlu(
        BufferId dst,
        BufferId gateWeights,
        BufferId upWeights,
        Gguf::TensorType weightType,
        BufferId x,
        BufferId expertIds,
        std::size_t rows,
        std::size_t cols,
        std::size_t activeCount,
        std::size_t topK = 0) noexcept override;

    /// @copydoc Backend::moeBuildExpertSchedule
    [[nodiscard]] std::expected<void, ErrorCode> moeBuildExpertSchedule(
        BufferId expertOffsets,
        BufferId sortedSlots,
        BufferId expertIds,
        std::size_t activeCount,
        std::size_t numExperts) noexcept override;

    /// @copydoc Backend::moeGroupedFusedSwiGlu
    [[nodiscard]] std::expected<void, ErrorCode> moeGroupedFusedSwiGlu(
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
        std::size_t topK = 0) noexcept override;

    /// @copydoc Backend::moeGroupedMatMul
    [[nodiscard]] std::expected<void, ErrorCode> moeGroupedMatMul(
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
        std::size_t xGroupSize = 1) noexcept override;

    /// @copydoc Backend::flush
    [[nodiscard]] std::expected<void, ErrorCode> flush() noexcept override;

    /// @copydoc Backend::f32ToF16
    [[nodiscard]] std::expected<void, ErrorCode> f32ToF16(
        BufferId dstF16,
        BufferId srcF32,
        std::size_t count) noexcept override;

    /// @copydoc Backend::f16ToF32
    [[nodiscard]] std::expected<void, ErrorCode> f16ToF32(
        BufferId dstF32,
        BufferId srcF16,
        std::size_t count) noexcept override;

    /// @copydoc Backend::headRmsNormRope
    [[nodiscard]] std::expected<void, ErrorCode> headRmsNormRope(
        BufferId dst,
        BufferId src,
        BufferId weight,
        std::size_t numHeads,
        std::size_t headDim,
        std::size_t posStart,
        float freqBase,
        std::size_t ropeDim,
        std::size_t batch,
        float eps) noexcept override;

    /// @copydoc Backend::kNormRopeKvStore
    [[nodiscard]] std::expected<void, ErrorCode> kNormRopeKvStore(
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
        KvCacheType kvType) noexcept override;

    /// @copydoc Backend::mtpConcatHc
    [[nodiscard]] std::expected<void, ErrorCode> mtpConcatHc(
        BufferId dst,
        BufferId eNorm,
        BufferId hNorm,
        std::size_t hcCount,
        std::size_t hiddenDim,
        std::size_t batch = 1) noexcept override;

    /// @copydoc Backend::qsaAppendAndPoolKeys
    [[nodiscard]] std::expected<void, ErrorCode> qsaAppendAndPoolKeys(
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
        float eps) noexcept override;

    /// @copydoc Backend::qsaScoreAndSelectTopK
    [[nodiscard]] std::expected<void, ErrorCode> qsaScoreAndSelectTopK(
        BufferId outSelectedIndices,
        BufferId outSelectedCounts,
        BufferId idxQ,
        BufferId idxKPoolCache,
        std::size_t posStart,
        std::size_t batch,
        std::size_t idxHeads,
        std::size_t idxDim,
        std::size_t compressRatio,
        std::size_t topK) noexcept override;

    /// @copydoc Backend::gqaAttentionSparse
    [[nodiscard]] std::expected<void, ErrorCode> gqaAttentionSparse(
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
        KvCacheType kvType = KvCacheType::F32) override;

    /// @copydoc Backend::gqaAttentionBatchSparse
    [[nodiscard]] std::expected<void, ErrorCode> gqaAttentionBatchSparse(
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
        KvCacheType kvType = KvCacheType::F32) override;

private:
    /// @brief Looks up a mutable buffer and verifies it holds at least `requiredBytes`.
    /// @param[in] id Buffer handle.
    /// @param[in] requiredBytes Minimum required byte length.
    /// @return Pointer to backing vector, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<std::vector<std::byte>*, ErrorCode> requireMutable(
        BufferId id,
        std::size_t requiredBytes) noexcept;

    /// @brief Looks up a const buffer and verifies it holds at least `requiredBytes`.
    /// @param[in] id Buffer handle.
    /// @param[in] requiredBytes Minimum required byte length.
    /// @return Pointer to backing vector, or `ErrorCode`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<const std::vector<std::byte>*, ErrorCode> requireConst(
        BufferId id,
        std::size_t requiredBytes) const noexcept;

    BackendInfo m_info; ///< Backend metadata.
    CpuKernelTier m_tier { CpuKernelTier::Generic }; ///< Active CPU kernel dispatch tier (`COMP-005`).
    std::unique_ptr<Kernels::X8664::ThreadPool> m_pool; ///< Optional worker pool for SIMD tiers.
    std::uint64_t m_nextId { 1 }; ///< Monotonic handle generator.
    std::unordered_map<std::uint64_t, std::vector<std::byte>> m_buffers; ///< Live host buffers.
};

} // namespace Compute
