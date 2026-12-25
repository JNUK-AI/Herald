// REQ-019-06, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace herald::runner {

namespace {

    /// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-06`).
    /// @param[in] gateType Gate tensor quantization type.
    /// @param[in] upType Up tensor quantization type.
    /// @return `true` when `gateType == upType` and matches `Q4_K`, `Q5_K`, `IQ4_XS`, or sub-4-bit `IQ*`.
    /// @throws None (noexcept).
    [[nodiscard]] bool supportsFusedMoeSwiGluTp(gguf::TensorType gateType, gguf::TensorType upType) noexcept
    {
        if (gateType != upType) {
            return false;
        }
        return (gateType == gguf::TensorType::Q4_K)
            || (gateType == gguf::TensorType::Q5_K)
            || (gateType == gguf::TensorType::IQ4_XS)
            || (gateType == gguf::TensorType::IQ2_XXS)
            || (gateType == gguf::TensorType::IQ2_XS)
            || (gateType == gguf::TensorType::IQ2_S)
            || (gateType == gguf::TensorType::IQ3_XXS)
            || (gateType == gguf::TensorType::IQ3_S)
            || (gateType == gguf::TensorType::IQ1_M);
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing tensor-parallel execution (`REQ-019-06`).
struct TpOps {
    using DeviceSlot   = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard   = Qwen4ExpModelRunner::LayerShard;

    /// @brief Returns `true` when TP all-reduce should use FP16 wire staging (`REQ-019-06`).
    [[nodiscard]] static bool useFp16AllReduce(const Qwen4ExpModelRunner& runner, std::size_t batch) noexcept
    {
        return (batch >= 16U)
            && (runner.m_devices[0].backend->info().kind != compute::BackendKind::CpuReference)
            && (runner.m_devices[0].bufBatchAllReduceF16 != compute::invalidBufferId);
    }

    /// @brief Descriptor for one TP `blockOut` partial download (`REQ-019-06`).
    struct TpPartialRef {
        std::size_t rank { 0U };
        std::size_t batch { 1U };
        std::size_t count { 0U };
        bool useF16 { false };
    };

    /// @brief Downloads one TP rank's `blockOut` partial into host staging (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> downloadBlockOutPartial(
        Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const TpPartialRef& ref) noexcept
    {
        if (ref.useF16) {
            const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f32ToF16(dev.bufBatchAllReduceF16, dev.bufBatchBlockOut, ref.count));
            if (!c) {
                return c;
            }
            if (runner.m_tpSize == 2U) {
                // Round local partial identically through IEEE binary16 before on-device peer sum.
                const std::expected<void, herald::types::APIError> rt = detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, ref.count));
                if (!rt) {
                    return rt;
                }
            }
            return detail::wrapCompute(dev.backend->download(dev.bufBatchAllReduceF16, std::as_writable_bytes(std::span(runner.m_hTpPartialsF16[ref.rank].data(), ref.count))));
        }
        const compute::BufferId buf = (ref.batch == 1U) ? dev.bufBlockOut : dev.bufBatchBlockOut;
        return detail::wrapCompute(dev.backend->download(buf, std::as_writable_bytes(std::span(runner.m_hTpPartials[ref.rank].data(), ref.count))));
    }

    /// @brief Reduces host TP partials into the persistent reduced staging buffer (`REQ-019-06`).
    static void reducePartialsIntoReduced(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16) noexcept
    {
        if (runner.m_tpSize == 2U) {
            return;
        }
        if (useF16) {
            std::uint16_t* dst = runner.m_hTpReducedF16.data();
            for (std::size_t i = 0; i < count; ++i) {
                float sum = 0.0F;
                for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
                    sum += gguf::fp16ToFloat32(runner.m_hTpPartialsF16[r][i]);
                }
                dst[i] = gguf::float32ToFp16(sum);
            }
            return;
        }
        float* dst = runner.m_hTpReduced.data();
        std::memcpy(dst, runner.m_hTpPartials[0].data(), count * sizeof(float));
        for (std::size_t r = 1; r < runner.m_tpSize; ++r) {
            const float* src = runner.m_hTpPartials[r].data();
            for (std::size_t i = 0; i < count; ++i) {
                dst[i] += src[i];
            }
        }
    }

    /// @brief Uploads reduced host `blockOut` into `dev` using non-blocking `uploadAsync` (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> uploadReducedBlockOutAsync(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t batch,
        std::size_t count,
        bool useF16) noexcept
    {
        if (useF16) {
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpReducedF16.data(), count))));
            if (!u) {
                return u;
            }
            return detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count));
        }
        const compute::BufferId buf = (batch == 1U) ? dev.bufBlockOut : dev.bufBatchBlockOut;
        return detail::wrapCompute(dev.backend->uploadAsync(buf, std::as_bytes(std::span(runner.m_hTpReduced.data(), count))));
    }

    /// @brief Uploads peer partial and sums on-device for 2-rank TP, avoiding host FP16 loops (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> uploadReducedBlockOutRankAsync(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        std::size_t rank,
        std::pair<std::size_t, std::size_t> batchCount,
        bool useF16) noexcept
    {
        if (runner.m_tpSize != 2U) {
            return uploadReducedBlockOutAsync(runner, dev, batchCount.first, batchCount.second, useF16);
        }
        const std::size_t peer         = 1U - rank;
        const std::size_t count        = batchCount.second;
        const compute::BufferId dstBuf = (batchCount.first == 1U) ? dev.bufBlockOut : dev.bufBatchBlockOut;
        const compute::BufferId tmpBuf = (batchCount.first == 1U) ? dev.bufMixed : dev.bufBatchMixed;
        if (useF16) {
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(dev.bufBatchAllReduceF16, std::as_bytes(std::span(runner.m_hTpPartialsF16[peer].data(), count))));
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f16ToF32(tmpBuf, dev.bufBatchAllReduceF16, count));
            return c ? detail::wrapCompute(dev.backend->add(dstBuf, dstBuf, tmpBuf, count)) : c;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->uploadAsync(tmpBuf, std::as_bytes(std::span(runner.m_hTpPartials[peer].data(), count))));
        return u ? detail::wrapCompute(dev.backend->add(dstBuf, dstBuf, tmpBuf, count)) : u;
    }

    /// @brief Ensures persistent TP host staging vectors hold at least `count` elements (`REQ-019-06`).
    static void ensureTpStaging(Qwen4ExpModelRunner& runner, std::size_t count, bool useF16)
    {
        if (useF16) {
            for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
                runner.m_hTpPartialsF16[r].resize(std::max(runner.m_hTpPartialsF16[r].size(), count));
            }
            runner.m_hTpReducedF16.resize(std::max(runner.m_hTpReducedF16.size(), count));
            return;
        }
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            runner.m_hTpPartials[r].resize(std::max(runner.m_hTpPartials[r].size(), count));
        }
        runner.m_hTpReduced.resize(std::max(runner.m_hTpReduced.size(), count));
    }

    /// @brief All-reduces `bufBatchBlockOut` using FP16 host staging (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> allReduceFp16(
        Qwen4ExpModelRunner& runner,
        std::size_t count)
    {
        ensureTpStaging(runner, count, true);
        const std::expected<void, herald::types::APIError> dl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            return downloadBlockOutPartial(runner, runner.m_devices[r], { r, 2U, count, true });
        });
        if (!dl) {
            return dl;
        }
        reducePartialsIntoReduced(runner, count, true);
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                      = runner.m_devices[r];
            const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { 2U, count }, true);
            return u ? detail::wrapCompute(dev.backend->flush()) : u;
        });
    }

    /// @brief All-reduces `blockOut` using FP32 host staging (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> allReduceFp32(
        Qwen4ExpModelRunner& runner,
        std::size_t batch,
        std::size_t count)
    {
        ensureTpStaging(runner, count, false);
        const std::expected<void, herald::types::APIError> dl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            return downloadBlockOutPartial(runner, runner.m_devices[r], { r, batch, count, false });
        });
        if (!dl) {
            return dl;
        }
        reducePartialsIntoReduced(runner, count, false);
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                      = runner.m_devices[r];
            const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, false);
            return u ? detail::wrapCompute(dev.backend->flush()) : u;
        });
    }

    /// @brief Dispatches a fused shared-expert SwiGLU kernel matching `type` (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, compute::ErrorCode> dispatchFusedShardSwiGlu(
        compute::Backend& backend,
        gguf::TensorType type,
        const compute::FusedSwiGluParams& params) noexcept
    {
        const bool aligned = (params.cols % 256) == 0;
        if ((type == gguf::TensorType::Q8_0) && ((params.cols % 32) == 0)) {
            return backend.fusedSwiGluQ80(params);
        }
        if (aligned && (type == gguf::TensorType::Q4_K)) {
            return backend.fusedSwiGluQ4K(params);
        }
        if (aligned && (type == gguf::TensorType::Q5_K)) {
            return backend.fusedSwiGluQ5K(params);
        }
        if (aligned && (type == gguf::TensorType::Q6_K)) {
            return backend.fusedSwiGluQ6K(params);
        }
        return std::unexpected(compute::ErrorCode::NotSupported);
    }

    /// @brief Runs fused shared-expert SwiGLU on one TP shard when supported (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryFusedSharedShard(
        DeviceSlot& dev,
        const LayerShard& shard,
        std::size_t localShFfn,
        std::size_t hidden) noexcept
    {
        if ((shard.gateShexp.type != shard.upShexp.type) || (shard.gateShexp.cols != hidden)) {
            return false;
        }
        const compute::FusedSwiGluParams params { dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden };
        const std::expected<void, compute::ErrorCode> fr = dispatchFusedShardSwiGlu(*dev.backend, shard.gateShexp.type, params);
        if (fr.has_value()) {
            return true;
        }
        if (fr.error() == compute::ErrorCode::NotSupported) {
            return false;
        }
        return std::unexpected(detail::runnerError(std::string(compute::describeError(fr.error()))));
    }

    /// @brief Runs unfused routed expert projections for single-token TP shard (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runUnfusedMoeShard(
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard,
        std::pair<std::size_t, std::size_t> dims,
        std::size_t topK) noexcept
    {
        const std::expected<void, herald::types::APIError> g2 = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, dims.second, dims.first, topK, false }));
        if (!g2) {
            return g2;
        }
        const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, dims.second, dims.first, topK, false }));
        if (!u) {
            return u;
        }
        return detail::wrapCompute(dev.backend->siluMul(dev.bufMoeGate, dev.bufMoeGate, dev.bufMoeUp, topK * dims.second));
    }

    /// @brief Runs grouped routed MoE projections for batched TP shard (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchMoeGrouped(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard,
        std::size_t active) noexcept
    {
        const Qwen4ExpConfig& c                              = runner.m_config;
        const std::size_t localFf                            = runner.m_tpLocalExpFfn;
        const std::expected<void, herald::types::APIError> s = detail::wrapCompute(dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, c.expertCount));
        if (!s) {
            return s;
        }
        if (supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)) {
            const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeGroupedFusedSwiGlu({ dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
            if (!f) {
                return f;
            }
        } else {
            const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
            if (!g) {
                return g;
            }
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount }));
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf));
            if (!sm) {
                return sm;
            }
        }
        return detail::wrapCompute(dev.backend->moeGroupedMatMul({ dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.hiddenDim, localFf, c.expertCount, active, 1 }));
    }

    /// @brief Runs single-token routed MoE projections for batched TP shard (`batch == 1`) (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchMoeSingle(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard,
        std::size_t active) noexcept
    {
        const Qwen4ExpConfig& c   = runner.m_config;
        const std::size_t localFf = runner.m_tpLocalExpFfn;
        if (supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)) {
            const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, c.expertUsedCount }));
            if (!f) {
                return f;
            }
        } else {
            const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, false, c.expertUsedCount }));
            if (!g) {
                return g;
            }
            const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, false, c.expertUsedCount }));
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf));
            if (!sm) {
                return sm;
            }
        }
        return detail::wrapCompute(dev.backend->moeMatVec({ dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, localFf, active, true, 1 }));
    }

    /// @brief Dispatches batched routed MoE via CSR grouping or direct kernels (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchMoeDispatch(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard,
        std::size_t batch) noexcept
    {
        const std::size_t active = batch * runner.m_config.expertUsedCount;
        return (batch >= 2U)
            ? runBatchMoeGrouped(runner, dev, layer, shard, active)
            : runBatchMoeSingle(runner, dev, layer, shard, active);
    }

    /// @brief Broadcasts `bufResHc` or `bufBatchResHc` from `runner.m_hResHc` / `m_hBatchResHc` (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> broadcastHostResidual(
        Qwen4ExpModelRunner& runner,
        const std::vector<float>& hostBuf,
        bool isBatch,
        std::size_t skipRank = std::numeric_limits<std::size_t>::max())
    {
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            if (r == skipRank) {
                return { };
            }
            DeviceSlot& dev             = runner.m_devices[r];
            const compute::BufferId dst = isBatch ? dev.bufBatchResHc : dev.bufResHc;
            return detail::wrapCompute(dev.backend->uploadAsync(dst, std::as_bytes(std::span(hostBuf))));
        });
    }

    /// @brief Runs single-token sharded recurrent sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runRecurrentRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh) noexcept
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::size_t localConvDim                         = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * c.ssmStateSize;
        const std::expected<void, herald::types::APIError> ok7 = runner.matVec(dev, dev.bufQkvGate, sh.attnQkvGate, dev.bufMixed);
        if (!ok7) {
            return ok7;
        }
        const std::expected<void, herald::types::APIError> ok6 = runner.matVec(dev, dev.bufBetaAlpha, sh.ssmBetaAlpha, dev.bufMixed);
        if (!ok6) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSilu({ dev.bufConvOut, sh.convState, dev.bufQkvGate, sh.ssmConv1d.id, localConvDim, c.ssmConvKernel }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepare({ dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, runner.m_tpLocalSsmV }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetStep({ dev.bufGdnOut, sh.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, runner.m_tpLocalSsmV, c.ssmStateSize }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufGdnOut, dev.bufGdnOut, dev.bufQkvGate, sh.ssmNorm.id, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, localConvDim }));
        if (!ok2) {
            return ok2;
        }
        return runner.matVec(dev, dev.bufBlockOut, sh.ssmOut, dev.bufGdnOut);
    }

    /// @brief Runs single-token sharded attention core (QSA sparse or dense) on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionCoreRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::size_t position,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        if (!sh.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
        }
        const std::size_t cr                                   = c.indexerCompressRatio;
        const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
        const std::expected<void, herald::types::APIError> ok6 = runner.matVec(dev, dev.bufIdxKRaw, sh.indexKProj, dev.bufMixed);
        if (!ok6) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ sh.idxKPoolCache, sh.idxKRawRing, dev.bufIdxKRaw, sh.indexKNorm.id, position, 1, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        if (position + 1 <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttention({ dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType }));
        }
        const std::expected<void, herald::types::APIError> ok4 = runner.matVec(dev, dev.bufIdxQ, sh.indexQProj, dev.bufMixed);
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufIdxQ, dev.bufIdxQ, sh.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, sh.idxKPoolCache, position, 1, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
        if (!ok2) {
            return ok2;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionSparse({ dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, maxSel, attnScale, runner.m_options.kvCacheType }));
    }

    /// @brief Runs single-token sharded GQA/QSA attention sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::size_t position,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::size_t localQDim                            = runner.m_tpLocalQHeads * c.headDim;
        const std::expected<void, herald::types::APIError> ok9 = runner.matVec(dev, dev.bufQFull, sh.attnQ, dev.bufMixed);
        if (!ok9) {
            return ok9;
        }
        const std::expected<void, herald::types::APIError> ok8 = runner.matVec(dev, dev.bufK, sh.attnK, dev.bufMixed);
        if (!ok8) {
            return ok8;
        }
        const std::expected<void, herald::types::APIError> ok7 = runner.matVec(dev, dev.bufV, sh.attnV, dev.bufMixed);
        if (!ok7) {
            return ok7;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufQ, dev.bufQGate, dev.bufQFull, sh.attnQNorm.id, runner.m_tpLocalQHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ sh.kCache, sh.vCache, dev.bufK, dev.bufV, sh.attnKNorm.id, runner.m_tpLocalKVHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps, runner.m_options.kvCacheType }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = runAttentionCoreRank(runner, dev, sh, position, attnScale);
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, localQDim));
        if (!ok2) {
            return ok2;
        }
        return runner.matVec(dev, dev.bufBlockOut, sh.attnOutput, dev.bufAttnOut);
    }

    /// @brief Runs batched sharded QKV/beta/alpha projections on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> projectBatchRecurrentRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerShard& sh,
        std::size_t batch) noexcept
    {
        const std::expected<void, herald::types::APIError> ok1 = runner.matMat(dev, dev.bufBatchQkvGate, sh.attnQkvGate, dev.bufBatchMixed, batch);
        if (!ok1) {
            return ok1;
        }
        return runner.matMat(dev, dev.bufBatchBetaAlpha, sh.ssmBetaAlpha, dev.bufBatchMixed, batch);
    }

    /// @brief Runs batched sharded recurrent sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchRecurrentRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c                                 = runner.m_config;
        const std::size_t localValDim                           = runner.m_tpLocalSsmV * c.ssmStateSize;
        const std::size_t localConvDim                          = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * c.ssmStateSize;
        const std::size_t qkvGateStride                         = localConvDim + localValDim;
        const std::expected<void, herald::types::APIError> proj = projectBatchRecurrentRank(runner, dev, sh, batch);
        if (!proj) {
            return proj;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->causalConv1dSiluBatch({ dev.bufBatchConvOut, sh.convState, dev.bufBatchQkvGate, sh.ssmConv1d.id, localConvDim, c.ssmConvKernel, batch, qkvGateStride, 0 }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->deltaNetPrepareBatch({ dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchBetaAlpha, dev.bufBatchBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, batch, runner.m_tpLocalSsmV * 2, runner.m_tpLocalSsmV, 0 }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->gatedDeltaNetBatch({ dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, runner.m_tpLocalSsmV, c.ssmStateSize, batch }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul({ dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchQkvGate, sh.ssmNorm.id, batch * runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, localConvDim, qkvGateStride, runner.m_tpLocalSsmV }));
        if (!ok2) {
            return ok2;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, sh.ssmOut, dev.bufBatchGdnOut, batch);
    }

    /// @brief Runs batched sharded attention core (QSA sparse or dense) on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttentionCoreRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::pair<std::size_t, std::size_t> posBatch,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c    = runner.m_config;
        const std::size_t startPos = posBatch.first;
        const std::size_t batch    = posBatch.second;
        if (!sh.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, startPos, batch, attnScale, runner.m_options.kvCacheType }));
        }
        const std::size_t cr                                   = c.indexerCompressRatio;
        const std::size_t maxSel                               = (c.indexerTopK / cr) * cr + (cr - 1);
        const std::expected<void, herald::types::APIError> ok6 = runner.matMat(dev, dev.bufBatchIdxKRaw, sh.indexKProj, dev.bufBatchMixed, batch);
        if (!ok6) {
            return ok6;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys({ sh.idxKPoolCache, sh.idxKRawRing, dev.bufBatchIdxKRaw, sh.indexKNorm.id, startPos, batch, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        if (startPos + batch <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch({ dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, startPos, batch, attnScale, runner.m_options.kvCacheType }));
        }
        const std::expected<void, herald::types::APIError> ok4 = runner.matMat(dev, dev.bufBatchIdxQ, sh.indexQProj, dev.bufBatchMixed, batch);
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = detail::wrapCompute(dev.backend->headRmsNormRope({ dev.bufBatchIdxQ, dev.bufBatchIdxQ, sh.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps }));
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK({ dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, sh.idxKPoolCache, startPos, batch, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK }));
        if (!ok2) {
            return ok2;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse({ dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, batch, attnScale, runner.m_options.kvCacheType }));
    }

    /// @brief Runs batched sharded GQA/QSA attention sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttentionRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::pair<std::size_t, std::size_t> posBatch,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c                                = runner.m_config;
        const std::size_t startPos                             = posBatch.first;
        const std::size_t batch                                = posBatch.second;
        const std::expected<void, herald::types::APIError> ok9 = runner.matMat(dev, dev.bufBatchQFull, sh.attnQ, dev.bufBatchMixed, batch);
        if (!ok9) {
            return ok9;
        }
        const std::expected<void, herald::types::APIError> ok8 = runner.matMat(dev, dev.bufBatchK, sh.attnK, dev.bufBatchMixed, batch);
        if (!ok8) {
            return ok8;
        }
        const std::expected<void, herald::types::APIError> ok7 = runner.matMat(dev, dev.bufBatchV, sh.attnV, dev.bufBatchMixed, batch);
        if (!ok7) {
            return ok7;
        }
        const std::expected<void, herald::types::APIError> ok5 = detail::wrapCompute(dev.backend->qSplitNormRope({ dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, sh.attnQNorm.id, runner.m_tpLocalQHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps }));
        if (!ok5) {
            return ok5;
        }
        const std::expected<void, herald::types::APIError> ok4 = detail::wrapCompute(dev.backend->kNormRopeKvStore({ sh.kCache, sh.vCache, dev.bufBatchK, dev.bufBatchV, sh.attnKNorm.id, runner.m_tpLocalKVHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps, runner.m_options.kvCacheType }));
        if (!ok4) {
            return ok4;
        }
        const std::expected<void, herald::types::APIError> ok3 = runBatchAttentionCoreRank(runner, dev, sh, posBatch, attnScale);
        if (!ok3) {
            return ok3;
        }
        const std::expected<void, herald::types::APIError> ok2 = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * runner.m_tpLocalQHeads * c.headDim));
        if (!ok2) {
            return ok2;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, sh.attnOutput, dev.bufBatchAttnOut, batch);
    }

    /// @brief Runs optional single-token PLE layer on rank 0 and broadcasts residual (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runPleSingleTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        std::uint32_t tokenId,
        bool normReady)
    {
        if (!layer.hasPle) {
            return normReady;
        }
        DeviceSlot& dev0 = runner.m_devices[runner.m_pleDeviceIdx];
        if (layer.pleConvRingDev != compute::invalidBufferId) {
            const std::expected<void, herald::types::APIError> p = runner.runPleLayerDevice(dev0, layer, tokenId, false);
            if (!p.has_value()) {
                return std::unexpected(p.error());
            }
            const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev0.backend->download(dev0.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
            if (!d.has_value()) {
                return std::unexpected(d.error());
            }
            const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hResHc, false, runner.m_pleDeviceIdx);
            return b.has_value() ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(b.error());
        }
        const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev0.backend->download(dev0.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc))));
        if (!d2) {
            return std::unexpected(d2.error());
        }
        const std::expected<void, herald::types::APIError> p2 = runner.runPleLayer(dev0, runner.m_hResHc, layer, tokenId);
        if (!p2) {
            return std::unexpected(p2.error());
        }
        const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hResHc, false);
        if (!b) {
            return std::unexpected(b.error());
        }
        return false;
    }

    /// @brief Runs optional batched PLE layer on rank 0 and broadcasts residual (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runPleBatchTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        std::span<const std::uint32_t> tokens,
        bool normReady)
    {
        if (!layer.hasPle) {
            return normReady;
        }
        DeviceSlot& dev0 = runner.m_devices[runner.m_pleDeviceIdx];
        if (layer.pleConvRingDev != compute::invalidBufferId) {
            const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatchDevice(dev0, layer, tokens, runner.m_tokHistory, false);
            if (!p.has_value()) {
                return std::unexpected(p.error());
            }
            const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev0.backend->download(dev0.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
            if (!d.has_value()) {
                return std::unexpected(d.error());
            }
            const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hBatchResHc, true, runner.m_pleDeviceIdx);
            return b.has_value() ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(b.error());
        }
        const std::expected<void, herald::types::APIError> d2 = detail::wrapCompute(dev0.backend->download(dev0.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc))));
        if (!d2) {
            return std::unexpected(d2.error());
        }
        const std::expected<void, herald::types::APIError> p2 = runner.runPleLayerBatch(dev0, runner.m_hBatchResHc, layer, tokens);
        if (!p2) {
            return std::unexpected(p2.error());
        }
        const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hBatchResHc, true);
        if (!b) {
            return std::unexpected(b.error());
        }
        return false;
    }

    /// @brief Flushes deferred FFN residual injection before a host-side PLE layer (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> flushPendingFfnBeforePle(
        Qwen4ExpModelRunner& runner,
        std::size_t batch,
        bool pendingFfn)
    {
        if (!pendingFfn) {
            return false;
        }
        const Qwen4ExpConfig& c                               = runner.m_config;
        const std::size_t count                               = batch * c.hiddenDim;
        const bool useF16                                     = useFp16AllReduce(runner, batch);
        const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                      = runner.m_devices[r];
            const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, useF16);
            if (!u) {
                return u;
            }
            if (batch == 1U) {
                return detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
            }
            return detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
        });
        return ok ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(ok.error());
    }

    /// @brief Returns `true` when TP rank `rank` should record a DFlash2 tap for layer `il` (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static bool shouldTapDflashTp(
        const Qwen4ExpModelRunner& runner,
        std::size_t rank,
        std::size_t il) noexcept
    {
        return (rank == runner.m_dflashDeviceIdx) && (runner.m_dflash != nullptr)
            && (il < runner.m_dflashLayerSlot.size()) && (runner.m_dflashLayerSlot[il] >= 0);
    }

    /// @brief Context bundle for single-token TP barrier helpers (`REQ-019-06`, `REQ-021-02`).
    struct TpLayerCtx {
        std::size_t il { 0U };
        std::size_t position { 0U };
        bool normReady { false };
        bool pendingFfn { false };
    };

    /// @brief Runs the attention barrier of one single-token TP layer (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSingleAttnBarrierTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        const TpLayerCtx& ctx)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t count = c.hiddenDim;
        const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            LayerShard& sh  = layer.shards[r];
            bool localNorm  = ctx.normReady;
            if (ctx.pendingFfn) {
                const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { 1U, count }, false);
                if (!u) {
                    return u;
                }
                const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
                if (!rn) {
                    return rn;
                }
                localNorm = true;
            }
            if (shouldTapDflashTp(runner, r, ctx.il)) {
                const std::expected<void, herald::types::APIError> tp = runner.tapDflashLayer(dev, ctx.il, dev.bufResHc, 1U);
                if (!tp) {
                    return tp;
                }
            }
            const std::expected<void, herald::types::APIError> h = localNorm
                ? runner.runHcMixPostNormDevice(dev, sh.hcAttnDownInject, sh.hcAttnUp)
                : runner.runHcMixDevice(dev, sh.hcAttnNormDev, sh.hcAttnNormElems, sh.hcAttnDownInject, sh.hcAttnUp);
            if (!h) {
                return h;
            }
            const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
                ? runRecurrentRank(runner, dev, sh)
                : runAttentionRank(runner, dev, sh, ctx.position, attnScale);
            return sub ? downloadBlockOutPartial(runner, dev, { r, 1U, count, false }) : sub;
        });
    }

    /// @brief Runs the FFN barrier of one single-token TP layer (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSingleFfnBarrierTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        std::size_t count)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                      = runner.m_devices[r];
            LayerShard& sh                                       = layer.shards[r];
            const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { 1U, count }, false);
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
            if (!rn2) {
                return rn2;
            }
            const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormDevice(dev, sh.hcFfnDownInject, sh.hcFfnUp);
            if (!h) {
                return h;
            }
            const std::expected<void, herald::types::APIError> m = runner.runMoeFfnShard(dev, layer, sh);
            return m ? downloadBlockOutPartial(runner, dev, { r, 1U, count, false }) : m;
        });
    }

    /// @brief Executes one single-token TP layer with 2 `parallelDevices` barriers (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runSingleLayerTp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::uint32_t tokenId,
        std::size_t position,
        bool pendingFfn)
    {
        LayerWeights& layer     = runner.m_layers[il];
        const std::size_t count = runner.m_config.hiddenDim;
        bool normReady          = false;
        if (layer.hasPle) {
            const std::expected<bool, herald::types::APIError> fp = flushPendingFfnBeforePle(runner, 1U, pendingFfn);
            if (!fp) {
                return fp;
            }
            pendingFfn                                            = false;
            const std::expected<bool, herald::types::APIError> nr = runPleSingleTp(runner, layer, tokenId, false);
            if (!nr) {
                return nr;
            }
            normReady = *nr;
        }
        ensureTpStaging(runner, count, false);
        const std::expected<void, herald::types::APIError> s1 = runSingleAttnBarrierTp(runner, layer, { il, position, normReady, pendingFfn });
        if (!s1) {
            return std::unexpected(s1.error());
        }
        reducePartialsIntoReduced(runner, count, false);
        const std::expected<void, herald::types::APIError> s2 = runSingleFfnBarrierTp(runner, layer, count);
        if (!s2) {
            return std::unexpected(s2.error());
        }
        reducePartialsIntoReduced(runner, count, false);
        return true;
    }

    /// @brief Context bundle for batched TP barrier helpers (`REQ-019-06`, `REQ-021-02`).
    struct TpBatchLayerCtx {
        std::size_t il { 0U };
        std::span<const std::uint32_t> tokens { };
        std::size_t startPos { 0U };
        bool normReady { false };
        bool pendingFfn { false };
        bool useF16 { false };
    };

    /// @brief Runs the attention barrier of one batched TP layer (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttnBarrierTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        const TpBatchLayerCtx& ctx)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = ctx.tokens.size();
        const std::size_t count = batch * c.hiddenDim;
        const float attnScale   = 1.0F / std::sqrt(static_cast<float>(c.headDim));
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            LayerShard& sh  = layer.shards[r];
            bool localNorm  = ctx.normReady;
            if (ctx.pendingFfn) {
                const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, ctx.useF16);
                if (!u) {
                    return u;
                }
                const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
                if (!rn) {
                    return rn;
                }
                localNorm = true;
            }
            if (shouldTapDflashTp(runner, r, ctx.il)) {
                const std::expected<void, herald::types::APIError> tp = runner.tapDflashLayer(dev, ctx.il, dev.bufBatchResHc, batch);
                if (!tp) {
                    return tp;
                }
            }
            const std::expected<void, herald::types::APIError> h = localNorm
                ? runner.runHcMixPostNormBatch(dev, sh.hcAttnDownInject, sh.hcAttnUp, batch)
                : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { sh.hcAttnNormDev, sh.hcAttnNormElems, &sh.hcAttnDownInject, &sh.hcAttnUp }, batch);
            if (!h) {
                return h;
            }
            const std::expected<void, herald::types::APIError> sub = layer.isRecurrent
                ? runBatchRecurrentRank(runner, dev, sh, batch)
                : runBatchAttentionRank(runner, dev, sh, { ctx.startPos, batch }, attnScale);
            return sub ? downloadBlockOutPartial(runner, dev, { r, batch, count, ctx.useF16 }) : sub;
        });
    }

    /// @brief Runs the FFN barrier of one batched TP layer (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchFfnBarrierTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& layer,
        const TpBatchLayerCtx& ctx)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = ctx.tokens.size();
        const std::size_t count = batch * c.hiddenDim;
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev                                      = runner.m_devices[r];
            LayerShard& sh                                       = layer.shards[r];
            const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, ctx.useF16);
            if (!u) {
                return u;
            }
            const std::expected<void, herald::types::APIError> rn2 = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch }));
            if (!rn2) {
                return rn2;
            }
            const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch);
            if (!h) {
                return h;
            }
            const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, layer, sh, batch);
            return m ? downloadBlockOutPartial(runner, dev, { r, batch, count, ctx.useF16 }) : m;
        });
    }

    /// @brief Executes one batched TP layer with 2 `parallelDevices` barriers (`REQ-019-06`, `REQ-021-02`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runBatchLayerTp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool pendingFfn)
    {
        LayerWeights& layer     = runner.m_layers[il];
        const std::size_t batch = tokens.size();
        const std::size_t count = batch * runner.m_config.hiddenDim;
        const bool useF16       = useFp16AllReduce(runner, batch);
        bool normReady          = false;
        if (layer.hasPle) {
            const std::expected<bool, herald::types::APIError> fp = flushPendingFfnBeforePle(runner, batch, pendingFfn);
            if (!fp) {
                return fp;
            }
            pendingFfn                                            = false;
            const std::expected<bool, herald::types::APIError> nr = runPleBatchTp(runner, layer, tokens, false);
            if (!nr) {
                return nr;
            }
            normReady = *nr;
        }
        ensureTpStaging(runner, count, useF16);
        const TpBatchLayerCtx ctx { il, tokens, startPos, normReady, pendingFfn, useF16 };
        const std::expected<void, herald::types::APIError> s1 = runBatchAttnBarrierTp(runner, layer, ctx);
        if (!s1) {
            return std::unexpected(s1.error());
        }
        reducePartialsIntoReduced(runner, count, useF16);
        const std::expected<void, herald::types::APIError> s2 = runBatchFfnBarrierTp(runner, layer, ctx);
        if (!s2) {
            return std::unexpected(s2.error());
        }
        reducePartialsIntoReduced(runner, count, useF16);
        return true;
    }

    /// @brief Runs shared expert SwiGLU (fused or fallback) for one TP shard (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runSharedExpertShard(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerShard& shard) noexcept
    {
        const std::expected<bool, herald::types::APIError> fused = tryFusedSharedShard(dev, shard, runner.m_tpLocalShFfn, runner.m_config.hiddenDim);
        if (!fused) {
            return std::unexpected(fused.error());
        }
        if (*fused) {
            return { };
        }
        const std::expected<void, herald::types::APIError> g2 = runner.matVec(dev, dev.bufShGate, shard.gateShexp, dev.bufMixed);
        if (!g2) {
            return g2;
        }
        const std::expected<void, herald::types::APIError> u = runner.matVec(dev, dev.bufShUp, shard.upShexp, dev.bufMixed);
        if (!u) {
            return u;
        }
        return detail::wrapCompute(dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, runner.m_tpLocalShFfn));
    }

    /// @brief Ensures batch buffers and uploads embedded prompt batch to all TP ranks (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> prepareTpBatchResiduals(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens)
    {
        const std::size_t batch  = tokens.size();
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t hcDim  = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            const bool needsPle                                   = (r == runner.m_pleDeviceIdx) && std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [](const LayerWeights& layer) { return layer.hasPle; });
            const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[r], needsPle);
            if (!ok) {
                return ok;
            }
        }
        runner.m_hBatchResHc.resize(batch * hcDim);
        for (std::size_t t = 0; t < batch; ++t) {
            if (tokens[t] >= runner.m_config.vocabSize) {
                return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
            }
            float* dst              = runner.m_hBatchResHc.data() + t * hcDim;
            const std::byte* embRow = runner.m_tokEmbd.data + static_cast<std::size_t>(tokens[t]) * runner.m_tokEmbd.rowBytes;
            if (!detail::dequantizeRow(embRow, runner.m_tokEmbd.type, hidden, dst)) {
                return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
            }
            for (std::size_t s = 1; s < runner.m_config.hcCount; ++s) {
                std::memcpy(dst + s * hidden, dst, hidden * sizeof(float));
            }
        }
        return broadcastHostResidual(runner, runner.m_hBatchResHc, true);
    }

    /// @brief Injects a deferred single-token FFN residual on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> applyPendingFfnSingle(
        Qwen4ExpModelRunner& runner,
        std::size_t rank,
        bool computeLogits) noexcept
    {
        const Qwen4ExpConfig& c                              = runner.m_config;
        DeviceSlot& dev                                      = runner.m_devices[rank];
        const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, rank, { 1U, c.hiddenDim }, false);
        if (!u) {
            return std::unexpected(u.error());
        }
        if (computeLogits) {
            const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm({ dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, runner.m_outputHcNormShards[rank], c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_outputHcNormElems == c.hiddenDim, c.rmsEps, c.hcCount }));
            return rn ? std::expected<bool, herald::types::APIError>(true) : std::unexpected(rn.error());
        }
        const std::expected<void, herald::types::APIError> ri = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim }));
        return ri ? std::expected<bool, herald::types::APIError>(false) : std::unexpected(ri.error());
    }

    /// @brief Runs single-token TP deferred residual injection and optional logits head (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> flushAndProjectTpSingle(
        Qwen4ExpModelRunner& runner,
        bool computeLogits,
        bool pendingFfn)
    {
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            bool normReady  = false;
            if (pendingFfn) {
                const std::expected<bool, herald::types::APIError> nr = applyPendingFfnSingle(runner, r, computeLogits);
                if (!nr) {
                    return std::unexpected(nr.error());
                }
                normReady = *nr;
            }
            if (!computeLogits) {
                return detail::wrapCompute(dev.backend->flush());
            }
            const std::expected<void, herald::types::APIError> h = normReady
                ? runner.runHcMixPostNormDevice(dev, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r])
                : runner.runHcMixDevice(dev, runner.m_outputHcNormShards[r], runner.m_outputHcNormElems, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r]);
            if (!h) {
                return h;
            }
            const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed);
            return m ? detail::wrapCompute(dev.backend->flush()) : m;
        });
    }

    /// @brief Finalizes TP single-token logits and MTP hidden state carry (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeTpSingleOutput(
        Qwen4ExpModelRunner& runner,
        std::uint32_t tokenId,
        std::size_t position,
        bool computeLogits,
        bool pendingFfn)
    {
        if (computeLogits || pendingFfn) {
            const std::expected<void, herald::types::APIError> ok = flushAndProjectTpSingle(runner, computeLogits, pendingFfn);
            if (!ok) {
                return ok;
            }
        }
        if (!runner.m_mtpActive || !runner.m_mtp) {
            return { };
        }
        const std::size_t hcBytes                              = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
        const std::expected<void, herald::types::APIError> ok2 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpChainHidden, runner.m_devices[r].bufResHc, hcBytes)); });
        if (!ok2) {
            return ok2;
        }
        if (position > 0) {
            const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&tokenId, 1), false, false, position - 1, position, false });
            if (!m) {
                return m;
            }
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpLastHidden, runner.m_devices[r].bufMtpChainHidden, hcBytes)); });
    }

    /// @brief Advances TP MTP hidden-state carry after a prefill batch (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> carryTpBatchMtpState(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos)
    {
        if (!runner.m_mtpActive || !runner.m_mtp.has_value()) {
            return { };
        }
        const std::size_t batch                                = tokens.size();
        const std::size_t hcDim                                = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        const std::size_t lastOffset                           = (batch - 1) * hcDim;
        const std::expected<void, herald::types::APIError> ok2 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyFloatSlice(runner.m_devices[r].bufMtpChainHidden, runner.m_devices[r].bufBatchResHc, lastOffset, hcDim)); });
        if (!ok2) {
            return ok2;
        }
        if (startPos > 0) {
            const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(0, 1), false, false, startPos - 1, startPos, false });
            if (!m) {
                return m;
            }
        }
        if (batch > 1) {
            const std::size_t ropeBase                           = (startPos == 0) ? 1 : (startPos + 1);
            const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(1), false, false, startPos, ropeBase, false });
            if (!m) {
                return m;
            }
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpLastHidden, runner.m_devices[r].bufMtpChainHidden, hcDim * sizeof(float))); });
    }

    /// @brief Finalizes TP batched logits and MTP hidden state carry (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeTpBatchOutput(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool computeLogits,
        bool pendingFfn)
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t batch = tokens.size();
        const std::size_t count = batch * c.hiddenDim;
        const bool useF16       = useFp16AllReduce(runner, batch);
        if (computeLogits || pendingFfn) {
            const std::size_t hcDim                               = static_cast<std::size_t>(c.hcCount) * c.hiddenDim;
            const std::size_t lastOffset                          = (batch - 1U) * hcDim;
            const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                if (pendingFfn) {
                    const std::expected<void, herald::types::APIError> u = uploadReducedBlockOutRankAsync(runner, dev, r, { batch, count }, useF16);
                    if (!u) {
                        return u;
                    }
                    const std::expected<void, herald::types::APIError> ri = detail::wrapCompute(dev.backend->hcResidualInject({ dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch }));
                    if (!ri) {
                        return ri;
                    }
                }
                if (!computeLogits) {
                    return detail::wrapCompute(dev.backend->flush());
                }
                const std::expected<void, herald::types::APIError> c2 = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufResHc, dev.bufBatchResHc, lastOffset, hcDim));
                if (!c2) {
                    return c2;
                }
                const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, runner.m_outputHcNormShards[r], runner.m_outputHcNormElems, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r]);
                if (!h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed);
                return m.has_value() ? detail::wrapCompute(dev.backend->flush()) : m;
            });
            if (!ok) {
                return ok;
            }
        }
        return carryTpBatchMtpState(runner, tokens, startPos);
    }
};
/// @endcond

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::parallelDevices(
    const std::function<std::expected<void, herald::types::APIError>(std::size_t)>& task) noexcept
{
    if (m_tpSize <= 1) {
        return task(0);
    }
    m_tpTask = &task;
    m_tpPending.store(m_tpSize - 1, std::memory_order_release);
    m_tpGen.fetch_add(1, std::memory_order_release);
    m_tpResults[0] = task(0);
    while (m_tpPending.load(std::memory_order_acquire) != 0) {
        std::this_thread::yield();
    }
    for (std::size_t r = 0; r < m_tpSize; ++r) {
        if (!m_tpResults[r]) {
            return std::unexpected(m_tpResults[r].error());
        }
    }
    return { };
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::allReduceBlockOut(std::size_t batch)
{
    const std::size_t count = batch * m_config.hiddenDim;
    if (batch >= 16) {
        m_hTpPartialsF16[0].resize(std::max(m_hTpPartialsF16[0].size(), count));
        return TpOps::allReduceFp16(*this, count);
    }
    m_hTpPartials[0].resize(std::max(m_hTpPartials[0].size(), count));
    return TpOps::allReduceFp32(*this, batch, count);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfnShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard) const noexcept
{
    if (!shard.moeOnDevice) {
        return std::unexpected(detail::runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));
    }
    const Qwen4ExpConfig& c                               = m_config;
    const std::expected<void, herald::types::APIError> r2 = matVec(dev, dev.bufRouterLogits, shard.routerWeightDev, dev.bufMixed);
    if (!r2) {
        return r2;
    }
    const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, c.expertCount, c.expertUsedCount }));
    if (!tk2) {
        return tk2;
    }
    const std::expected<void, herald::types::APIError> ex = supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)
        ? detail::wrapCompute(dev.backend->moeFusedSwiGlu({ dev.bufMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, m_tpLocalExpFfn, c.hiddenDim, c.expertUsedCount }))
        : TpOps::runUnfusedMoeShard(dev, layer, shard, { c.hiddenDim, m_tpLocalExpFfn }, c.expertUsedCount);
    if (!ex) {
        return ex;
    }
    const std::expected<void, herald::types::APIError> dn2 = detail::wrapCompute(dev.backend->moeMatVec({ dev.bufMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, c.hiddenDim, m_tpLocalExpFfn, c.expertUsedCount, true }));
    if (!dn2) {
        return dn2;
    }
    const std::expected<void, herald::types::APIError> sh2 = TpOps::runSharedExpertShard(*this, dev, shard);
    if (!sh2) {
        return sh2;
    }
    const std::expected<void, herald::types::APIError> d2 = matVec(dev, dev.bufBlockOut, shard.downShexp, dev.bufShGate);
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> sg = matVec(dev, dev.bufShGateScalar, shard.sharedGateWeightDev, dev.bufMixed);
    if (!sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, c.hiddenDim, c.expertUsedCount }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfnBatchShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::size_t batch) const noexcept
{
    if (!shard.moeOnDevice) {
        return std::unexpected(detail::runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));
    }
    const Qwen4ExpConfig& c                               = m_config;
    const std::expected<void, herald::types::APIError> r2 = matMat(dev, dev.bufBatchRouterLogits, shard.routerWeightDev, dev.bufBatchMixed, batch);
    if (!r2) {
        return r2;
    }
    const std::expected<void, herald::types::APIError> tk2 = detail::wrapCompute(dev.backend->moeTopKRouter({ dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, c.expertCount, c.expertUsedCount, batch }));
    if (!tk2) {
        return tk2;
    }
    const std::expected<void, herald::types::APIError> ex = TpOps::runBatchMoeDispatch(*this, dev, layer, shard, batch);
    if (!ex) {
        return ex;
    }
    const std::expected<void, herald::types::APIError> g2 = matMat(dev, dev.bufBatchShGate, shard.gateShexp, dev.bufBatchMixed, batch);
    if (!g2) {
        return g2;
    }
    const std::expected<void, herald::types::APIError> u2 = matMat(dev, dev.bufBatchShUp, shard.upShexp, dev.bufBatchMixed, batch);
    if (!u2) {
        return u2;
    }
    const std::expected<void, herald::types::APIError> sm2 = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * m_tpLocalShFfn));
    if (!sm2) {
        return sm2;
    }
    const std::expected<void, herald::types::APIError> d2 = matMat(dev, dev.bufBatchBlockOut, shard.downShexp, dev.bufBatchShGate, batch);
    if (!d2) {
        return d2;
    }
    const std::expected<void, herald::types::APIError> sg = matMat(dev, dev.bufBatchShGateScalar, shard.sharedGateWeightDev, dev.bufBatchMixed, batch);
    if (!sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine({ dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, c.hiddenDim, c.expertUsedCount, batch }));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardTokenTp(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    if (tokenId >= m_config.vocabSize) {
        return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
    }
    const std::expected<void, herald::types::APIError> kv2 = ensureKvCapacity(position + 1);
    if (!kv2) {
        return kv2;
    }
    const std::size_t hidden = m_config.hiddenDim;
    const std::byte* embRow  = m_tokEmbd.data + static_cast<std::size_t>(tokenId) * m_tokEmbd.rowBytes;
    if (!detail::dequantizeRow(embRow, m_tokEmbd.type, hidden, m_hResHc.data())) {
        return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
    }
    for (std::size_t s = 1; s < m_config.hcCount; ++s) {
        std::memcpy(m_hResHc.data() + s * hidden, m_hResHc.data(), hidden * sizeof(float));
    }
    const std::expected<void, herald::types::APIError> b = TpOps::broadcastHostResidual(*this, m_hResHc, false);
    if (!b) {
        return b;
    }
    bool pendingFfn = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = TpOps::runSingleLayerTp(*this, il, tokenId, position, pendingFfn);
        if (!next) {
            return std::unexpected(next.error());
        }
        pendingFfn = *next;
    }
    m_tokHistory.push_back(tokenId);
    if (!computeLogits && !m_mtpActive && !pendingFfn) {
        return { };
    }
    return TpOps::finalizeTpSingleOutput(*this, tokenId, position, computeLogits, pendingFfn);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardPrefillBatchTp(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    const std::size_t batch = tokens.size();
    if ((batch == 0) || (batch > kMaxPrefillBatch)) {
        return std::unexpected(detail::runnerError("Invalid prefill batch size", "invalid_batch"));
    }
    if (batch == 1) {
        return forwardTokenTp(tokens[0], startPos, computeLogits);
    }
    const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(startPos + batch);
    if (!kv) {
        return kv;
    }
    const std::expected<void, herald::types::APIError> prep = TpOps::prepareTpBatchResiduals(*this, tokens);
    if (!prep) {
        return prep;
    }
    bool pendingFfn = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = TpOps::runBatchLayerTp(*this, il, tokens, startPos, pendingFfn);
        if (!next) {
            return std::unexpected(next.error());
        }
        pendingFfn = *next;
    }
    for (const std::uint32_t tok : tokens) {
        m_tokHistory.push_back(tok);
    }
    if (!computeLogits && !m_mtpActive && !pendingFfn) {
        return { };
    }
    return TpOps::finalizeTpBatchOutput(*this, tokens, startPos, computeLogits, pendingFfn);
}

} // namespace herald::runner
