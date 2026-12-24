// REQ-019-06, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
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
    /// @return `true` when `gateType == upType` and matches `Q4_K`, `Q5_K`, or `IQ4_XS`.
    /// @throws None (noexcept).
    [[nodiscard]] bool supportsFusedMoeSwiGluTp(Gguf::TensorType gateType, Gguf::TensorType upType) noexcept
    {
        if (gateType != upType) {
            return false;
        }
        return gateType == Gguf::TensorType::Q4_K
            || gateType == Gguf::TensorType::Q5_K
            || gateType == Gguf::TensorType::IQ4_XS;
    }

    /// @brief Sums FP16 partial buffers across TP ranks in-place into rank 0 (`REQ-019-06`).
    /// @param[in,out] partials Per-rank FP16 host staging arrays.
    /// @param[in] tpSize Active tensor-parallel world size.
    /// @param[in] count Element count to reduce.
    /// @throws None (noexcept).
    void reduceFp16HostPartials(
        std::vector<std::vector<std::uint16_t>>& partials,
        std::size_t tpSize,
        std::size_t count) noexcept
    {
        std::uint16_t* dst = partials[0].data();
        for (std::size_t i = 0; i < count; ++i) {
            float sum = Gguf::fp16ToFloat32(dst[i]);
            for (std::size_t r = 1; r < tpSize; ++r) {
                sum += Gguf::fp16ToFloat32(partials[r][i]);
            }
            dst[i] = Gguf::float32ToFp16(sum);
        }
    }

    /// @brief Sums FP32 partial buffers across TP ranks in-place into rank 0 (`REQ-019-06`).
    /// @param[in,out] partials Per-rank FP32 host staging arrays.
    /// @param[in] tpSize Active tensor-parallel world size.
    /// @param[in] count Element count to reduce.
    /// @throws None (noexcept).
    void reduceFp32HostPartials(
        std::vector<std::vector<float>>& partials,
        std::size_t tpSize,
        std::size_t count) noexcept
    {
        float* dst = partials[0].data();
        for (std::size_t r = 1; r < tpSize; ++r) {
            const float* src = partials[r].data();
            for (std::size_t i = 0; i < count; ++i) {
                dst[i] += src[i];
            }
        }
    }

} // namespace

/// @cond INTERNAL
/// @brief Friend helper struct decomposing tensor-parallel execution (`REQ-019-06`).
struct TpOps {
    using DeviceSlot = Qwen4ExpModelRunner::DeviceSlot;
    using LayerWeights = Qwen4ExpModelRunner::LayerWeights;
    using LayerShard = Qwen4ExpModelRunner::LayerShard;

    /// @brief All-reduces `bufBatchBlockOut` using FP16 host staging (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> allReduceFp16(
        Qwen4ExpModelRunner& runner,
        std::size_t count)
    {
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            runner.m_hTpPartialsF16[r].resize(std::max(runner.m_hTpPartialsF16[r].size(), count));
        }
        if (const std::expected<void, herald::types::APIError> dl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                if (const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f32ToF16(dev.bufBatchAllReduceF16, dev.bufBatchBlockOut, count)); !c) {
                    return c;
                }
                return detail::wrapCompute(dev.backend->download(dev.bufBatchAllReduceF16, std::as_writable_bytes(std::span(runner.m_hTpPartialsF16[r].data(), count))));
            });
            !dl) {
            return dl;
        }
        reduceFp16HostPartials(runner.m_hTpPartialsF16, runner.m_tpSize, count);
        const std::uint16_t* dst = runner.m_hTpPartialsF16[0].data();
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(dev.bufBatchAllReduceF16, std::as_bytes(std::span(dst, count)))); !u) {
                return u;
            }
            if (const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->f16ToF32(dev.bufBatchBlockOut, dev.bufBatchAllReduceF16, count)); !c) {
                return c;
            }
            return detail::wrapCompute(dev.backend->flush());
        });
    }

    /// @brief All-reduces `blockOut` using FP32 host staging (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> allReduceFp32(
        Qwen4ExpModelRunner& runner,
        std::size_t batch,
        std::size_t count)
    {
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            runner.m_hTpPartials[r].resize(std::max(runner.m_hTpPartials[r].size(), count));
        }
        if (const std::expected<void, herald::types::APIError> dl = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                const Compute::BufferId buf = (batch == 1) ? dev.bufBlockOut : dev.bufBatchBlockOut;
                return detail::wrapCompute(dev.backend->download(buf, std::as_writable_bytes(std::span(runner.m_hTpPartials[r].data(), count))));
            });
            !dl) {
            return dl;
        }
        reduceFp32HostPartials(runner.m_hTpPartials, runner.m_tpSize, count);
        const float* dst = runner.m_hTpPartials[0].data();
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            const Compute::BufferId buf = (batch == 1) ? dev.bufBlockOut : dev.bufBatchBlockOut;
            if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->upload(buf, std::as_bytes(std::span(dst, count)))); !u) {
                return u;
            }
            return detail::wrapCompute(dev.backend->flush());
        });
    }

    /// @brief Runs fused shared-expert SwiGLU on one TP shard when supported (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> tryFusedSharedShard(
        DeviceSlot& dev,
        const LayerShard& shard,
        std::size_t localShFfn,
        std::size_t hidden) noexcept
    {
        if (shard.gateShexp.type != shard.upShexp.type || shard.gateShexp.cols != hidden) {
            return false;
        }
        std::expected<void, Compute::ErrorCode> fr = std::unexpected(Compute::ErrorCode::NotSupported);
        const bool aligned = (hidden % 256) == 0;
        if (shard.gateShexp.type == Gguf::TensorType::Q8_0 && (hidden % 32) == 0) {
            fr = dev.backend->fusedSwiGluQ80(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        } else if (aligned && shard.gateShexp.type == Gguf::TensorType::Q4_K) {
            fr = dev.backend->fusedSwiGluQ4K(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        } else if (aligned && shard.gateShexp.type == Gguf::TensorType::Q5_K) {
            fr = dev.backend->fusedSwiGluQ5K(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        } else if (aligned && shard.gateShexp.type == Gguf::TensorType::Q6_K) {
            fr = dev.backend->fusedSwiGluQ6K(dev.bufShGate, shard.gateShexp.id, shard.upShexp.id, dev.bufMixed, localShFfn, hidden);
        }
        if (fr) {
            return true;
        }
        if (fr.error() == Compute::ErrorCode::NotSupported) {
            return false;
        }
        return std::unexpected(detail::runnerError(std::string(Compute::describeError(fr.error()))));
    }

    /// @brief Runs unfused routed expert projections for single-token TP shard (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runUnfusedMoeShard(
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard,
        std::pair<std::size_t, std::size_t> dims,
        std::size_t topK) noexcept
    {
        if (const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeMatVec(dev.bufMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, dims.second, dims.first, topK, false)); !g) {
            return g;
        }
        if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeMatVec(dev.bufMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufMixed, dev.bufExpIds, dims.second, dims.first, topK, false)); !u) {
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
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t localFf = runner.m_tpLocalExpFfn;
        if (const std::expected<void, herald::types::APIError> s = detail::wrapCompute(dev.backend->moeBuildExpertSchedule(dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, dev.bufBatchExpIds, active, c.expertCount)); !s) {
            return s;
        }
        if (supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)) {
            if (const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeGroupedFusedSwiGlu(dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount)); !f) {
                return f;
            }
        } else {
            if (const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeGroupedMatMul(dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount)); !g) {
                return g;
            }
            if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeGroupedMatMul(dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, localFf, c.hiddenDim, c.expertCount, active, c.expertUsedCount)); !u) {
                return u;
            }
            if (const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf)); !sm) {
                return sm;
            }
        }
        return detail::wrapCompute(dev.backend->moeGroupedMatMul(dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, dev.bufBatchExpOffsets, dev.bufBatchSortedSlots, c.hiddenDim, localFf, c.expertCount, active, 1));
    }

    /// @brief Runs single-token routed MoE projections for batched TP shard (`batch == 1`) (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchMoeSingle(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        const LayerWeights& layer,
        const LayerShard& shard,
        std::size_t active) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t localFf = runner.m_tpLocalExpFfn;
        if (supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)) {
            if (const std::expected<void, herald::types::APIError> f = detail::wrapCompute(dev.backend->moeFusedSwiGlu(dev.bufBatchMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, c.expertUsedCount)); !f) {
                return f;
            }
        } else {
            if (const std::expected<void, herald::types::APIError> g = detail::wrapCompute(dev.backend->moeMatVec(dev.bufBatchMoeGate, shard.gateExpsDev, layer.gateExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, false, c.expertUsedCount)); !g) {
                return g;
            }
            if (const std::expected<void, herald::types::APIError> u = detail::wrapCompute(dev.backend->moeMatVec(dev.bufBatchMoeUp, shard.upExpsDev, layer.upExps.type, dev.bufBatchMixed, dev.bufBatchExpIds, localFf, c.hiddenDim, active, false, c.expertUsedCount)); !u) {
                return u;
            }
            if (const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchMoeGate, dev.bufBatchMoeGate, dev.bufBatchMoeUp, active * localFf)); !sm) {
                return sm;
            }
        }
        return detail::wrapCompute(dev.backend->moeMatVec(dev.bufBatchMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufBatchMoeGate, dev.bufBatchExpIds, c.hiddenDim, localFf, active, true, 1));
    }

    /// @brief Broadcasts `bufResHc` or `bufBatchResHc` from `runner.m_hResHc` / `m_hBatchResHc` (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> broadcastHostResidual(
        Qwen4ExpModelRunner& runner,
        const std::vector<float>& hostBuf,
        bool isBatch)
    {
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
            DeviceSlot& dev = runner.m_devices[r];
            const Compute::BufferId dst = isBatch ? dev.bufBatchResHc : dev.bufResHc;
            return detail::wrapCompute(dev.backend->upload(dst, std::as_bytes(std::span(hostBuf))));
        });
    }

    /// @brief Runs single-token sharded recurrent sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runRecurrentRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t localConvDim = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * c.ssmStateSize;
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufQkvGate, sh.attnQkvGate, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufBetaAlpha, sh.ssmBetaAlpha, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->causalConv1dSilu(dev.bufConvOut, sh.convState, dev.bufQkvGate, sh.ssmConv1d.id, localConvDim, c.ssmConvKernel)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->deltaNetPrepare(dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, dev.bufConvOut, dev.bufBetaAlpha, dev.bufBetaAlpha, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, runner.m_tpLocalSsmV)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->gatedDeltaNetStep(dev.bufGdnOut, sh.ssmState, dev.bufGdnQ, dev.bufGdnK, dev.bufGdnV, dev.bufDecay, dev.bufBeta, runner.m_tpLocalSsmV, c.ssmStateSize)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul(dev.bufGdnOut, dev.bufGdnOut, dev.bufQkvGate, sh.ssmNorm.id, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, localConvDim)); !ok) {
            return ok;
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
            return detail::wrapCompute(dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType));
        }
        const std::size_t cr = c.indexerCompressRatio;
        const std::size_t maxSel = (c.indexerTopK / cr) * cr + (cr - 1);
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufIdxKRaw, sh.indexKProj, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys(sh.idxKPoolCache, sh.idxKRawRing, dev.bufIdxKRaw, sh.indexKNorm.id, position, 1, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps)); !ok) {
            return ok;
        }
        if (position + 1 <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttention(dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, position + 1, attnScale, runner.m_options.kvCacheType));
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufIdxQ, sh.indexQProj, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufIdxQ, dev.bufIdxQ, sh.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK(dev.bufQsaSelIdx, dev.bufQsaSelCnt, dev.bufIdxQ, sh.idxKPoolCache, position, 1, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK)); !ok) {
            return ok;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionSparse(dev.bufAttnOut, dev.bufQ, sh.kCache, sh.vCache, dev.bufQsaSelIdx, dev.bufQsaSelCnt, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, maxSel, attnScale, runner.m_options.kvCacheType));
    }

    /// @brief Runs single-token sharded GQA/QSA attention sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runAttentionRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::size_t position,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t localQDim = runner.m_tpLocalQHeads * c.headDim;
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufQFull, sh.attnQ, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufK, sh.attnK, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matVec(dev, dev.bufV, sh.attnV, dev.bufMixed); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->splitInterleaved(dev.bufQ, dev.bufQGate, dev.bufQFull, runner.m_tpLocalQHeads, c.headDim)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufQ, dev.bufQ, sh.attnQNorm.id, runner.m_tpLocalQHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->kNormRopeKvStore(sh.kCache, sh.vCache, dev.bufK, dev.bufV, sh.attnKNorm.id, runner.m_tpLocalKVHeads, c.headDim, position, c.ropeFreqBase, c.ropeDim, 1, c.rmsEps, runner.m_options.kvCacheType)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runAttentionCoreRank(runner, dev, sh, position, attnScale); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufAttnOut, dev.bufAttnOut, dev.bufQGate, localQDim)); !ok) {
            return ok;
        }
        return runner.matVec(dev, dev.bufBlockOut, sh.attnOutput, dev.bufAttnOut);
    }

    /// @brief Runs batched sharded recurrent sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchRecurrentRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::size_t batch) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t localValDim = runner.m_tpLocalSsmV * c.ssmStateSize;
        const std::size_t localConvDim = (runner.m_tpLocalSsmG * 2 + runner.m_tpLocalSsmV) * c.ssmStateSize;
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchQkvGate, sh.attnQkvGate, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchQkv, dev.bufBatchQkvGate, localConvDim + localValDim, 0, localConvDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchZGate, dev.bufBatchQkvGate, localConvDim + localValDim, localConvDim, localValDim, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchBetaAlpha, sh.ssmBetaAlpha, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchBetaRaw, dev.bufBatchBetaAlpha, runner.m_tpLocalSsmV * 2, 0, runner.m_tpLocalSsmV, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->copyFloatSliceBatch(dev.bufBatchAlphaRaw, dev.bufBatchBetaAlpha, runner.m_tpLocalSsmV * 2, runner.m_tpLocalSsmV, runner.m_tpLocalSsmV, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->causalConv1dSiluBatch(dev.bufBatchConvOut, sh.convState, dev.bufBatchQkv, sh.ssmConv1d.id, localConvDim, c.ssmConvKernel, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->deltaNetPrepareBatch(dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, dev.bufBatchConvOut, dev.bufBatchAlphaRaw, dev.bufBatchBetaRaw, sh.ssmDtBias.id, sh.ssmA.id, runner.m_tpLocalSsmG, runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->gatedDeltaNetBatch(dev.bufBatchGdnOut, sh.ssmState, dev.bufBatchGdnQ, dev.bufBatchGdnK, dev.bufBatchGdnV, dev.bufBatchDecay, dev.bufBatchBeta, runner.m_tpLocalSsmV, c.ssmStateSize, batch)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormSigmoidMul(dev.bufBatchGdnOut, dev.bufBatchGdnOut, dev.bufBatchZGate, sh.ssmNorm.id, batch * runner.m_tpLocalSsmV, c.ssmStateSize, c.rmsEps)); !ok) {
            return ok;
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
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t startPos = posBatch.first;
        const std::size_t batch = posBatch.second;
        if (!sh.hasQsa) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, startPos, batch, attnScale, runner.m_options.kvCacheType));
        }
        const std::size_t cr = c.indexerCompressRatio;
        const std::size_t maxSel = (c.indexerTopK / cr) * cr + (cr - 1);
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchIdxKRaw, sh.indexKProj, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaAppendAndPoolKeys(sh.idxKPoolCache, sh.idxKRawRing, dev.bufBatchIdxKRaw, sh.indexKNorm.id, startPos, batch, c.indexerKeyLength, cr, 0, c.ropeFreqBase, c.ropeDim, c.rmsEps)); !ok) {
            return ok;
        }
        if (startPos + batch <= c.indexerTopK) {
            return detail::wrapCompute(dev.backend->gqaAttentionBatch(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, startPos, batch, attnScale, runner.m_options.kvCacheType));
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchIdxQ, sh.indexQProj, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchIdxQ, dev.bufBatchIdxQ, sh.indexQNorm.id, c.indexerHeadCount, c.indexerKeyLength, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->qsaScoreAndSelectTopK(dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, dev.bufBatchIdxQ, sh.idxKPoolCache, startPos, batch, c.indexerHeadCount, c.indexerKeyLength, cr, c.indexerTopK)); !ok) {
            return ok;
        }
        return detail::wrapCompute(dev.backend->gqaAttentionBatchSparse(dev.bufBatchAttnOut, dev.bufBatchQ, sh.kCache, sh.vCache, dev.bufBatchQsaSelIdx, dev.bufBatchQsaSelCnt, maxSel, runner.m_tpLocalQHeads, runner.m_tpLocalKVHeads, c.headDim, batch, attnScale, runner.m_options.kvCacheType));
    }

    /// @brief Runs batched sharded GQA/QSA attention sublayer on one TP rank (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> runBatchAttentionRank(
        const Qwen4ExpModelRunner& runner,
        DeviceSlot& dev,
        LayerShard& sh,
        std::pair<std::size_t, std::size_t> posBatch,
        float attnScale) noexcept
    {
        const Qwen4ExpConfig& c = runner.m_config;
        const std::size_t startPos = posBatch.first;
        const std::size_t batch = posBatch.second;
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchQFull, sh.attnQ, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchK, sh.attnK, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.matMat(dev, dev.bufBatchV, sh.attnV, dev.bufBatchMixed, batch); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->splitInterleaved(dev.bufBatchQ, dev.bufBatchQGate, dev.bufBatchQFull, batch * runner.m_tpLocalQHeads, c.headDim)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->headRmsNormRope(dev.bufBatchQ, dev.bufBatchQ, sh.attnQNorm.id, runner.m_tpLocalQHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->kNormRopeKvStore(sh.kCache, sh.vCache, dev.bufBatchK, dev.bufBatchV, sh.attnKNorm.id, runner.m_tpLocalKVHeads, c.headDim, startPos, c.ropeFreqBase, c.ropeDim, batch, c.rmsEps, runner.m_options.kvCacheType)); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = runBatchAttentionCoreRank(runner, dev, sh, posBatch, attnScale); !ok) {
            return ok;
        }
        if (const std::expected<void, herald::types::APIError> ok = detail::wrapCompute(dev.backend->sigmoidMul(dev.bufBatchAttnOut, dev.bufBatchAttnOut, dev.bufBatchQGate, batch * runner.m_tpLocalQHeads * c.headDim)); !ok) {
            return ok;
        }
        return runner.matMat(dev, dev.bufBatchBlockOut, sh.attnOutput, dev.bufBatchAttnOut, batch);
    }

    /// @brief Runs optional single-token PLE layer on rank 0 and broadcasts residual (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runPleSingleTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& l,
        std::uint32_t tokenId,
        bool normReady)
    {
        if (!l.hasPle) {
            return normReady;
        }
        DeviceSlot& dev0 = runner.m_devices[0];
        if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev0.backend->download(dev0.bufResHc, std::as_writable_bytes(std::span(runner.m_hResHc)))); !d) {
            return std::unexpected(d.error());
        }
        if (const std::expected<void, herald::types::APIError> p = runner.runPleLayer(dev0, runner.m_hResHc, l, tokenId); !p) {
            return std::unexpected(p.error());
        }
        if (const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hResHc, false); !b) {
            return std::unexpected(b.error());
        }
        return false;
    }

    /// @brief Runs optional batched PLE layer on rank 0 and broadcasts residual (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runPleBatchTp(
        Qwen4ExpModelRunner& runner,
        LayerWeights& l,
        std::span<const std::uint32_t> tokens,
        bool normReady)
    {
        if (!l.hasPle) {
            return normReady;
        }
        DeviceSlot& dev0 = runner.m_devices[0];
        if (const std::expected<void, herald::types::APIError> d = detail::wrapCompute(dev0.backend->download(dev0.bufBatchResHc, std::as_writable_bytes(std::span(runner.m_hBatchResHc)))); !d) {
            return std::unexpected(d.error());
        }
        if (const std::expected<void, herald::types::APIError> p = runner.runPleLayerBatch(dev0, runner.m_hBatchResHc, l, tokens); !p) {
            return std::unexpected(p.error());
        }
        if (const std::expected<void, herald::types::APIError> b = broadcastHostResidual(runner, runner.m_hBatchResHc, true); !b) {
            return std::unexpected(b.error());
        }
        return false;
    }

    /// @brief Executes one full single-token TP layer (both sublayers + residual fusion) (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runSingleLayerTp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::uint32_t tokenId,
        std::size_t position,
        std::pair<bool, bool> flags)
    {
        LayerWeights& l = runner.m_layers[il];
        const std::expected<bool, herald::types::APIError> nr = runPleSingleTp(runner, l, tokenId, flags.first);
        if (!nr) {
            return nr;
        }
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(runner.m_config.headDim));
        if (const std::expected<void, herald::types::APIError> s1 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                LayerShard& sh = l.shards[r];
                const std::expected<void, herald::types::APIError> h = *nr
                    ? runner.runHcMixPostNormDevice(dev, sh.hcAttnDownInject, sh.hcAttnUp)
                    : runner.runHcMixDevice(dev, sh.hcAttnNormDev, sh.hcAttnNormElems, sh.hcAttnDownInject, sh.hcAttnUp);
                if (!h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> sub = l.isRecurrent
                    ? runRecurrentRank(runner, dev, sh)
                    : runAttentionRank(runner, dev, sh, position, attnScale);
                return sub ? detail::wrapCompute(dev.backend->flush()) : sub;
            });
            !s1) {
            return std::unexpected(s1.error());
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(1); !ar) {
            return std::unexpected(ar.error());
        }
        return runSingleLayerFfnAndFuse(runner, il, flags.second);
    }

    /// @brief Runs single-token TP MoE FFN sublayer and fuses residual + next norm (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runSingleLayerFfnAndFuse(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        bool computeLogits)
    {
        LayerWeights& l = runner.m_layers[il];
        const Qwen4ExpConfig& c = runner.m_config;
        if (const std::expected<void, herald::types::APIError> s2 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                LayerShard& sh = l.shards[r];
                if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount)); !rn) {
                    return rn;
                }
                if (const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormDevice(dev, sh.hcFfnDownInject, sh.hcFfnUp); !h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> m = runner.runMoeFfnShard(dev, l, sh);
                return m ? detail::wrapCompute(dev.backend->flush()) : m;
            });
            !s2) {
            return std::unexpected(s2.error());
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(1); !ar) {
            return std::unexpected(ar.error());
        }
        const bool fuseNext = (il + 1 < runner.m_layers.size() && !runner.m_layers[il + 1].hasPle);
        const bool fuseOut = (il + 1 == runner.m_layers.size() && computeLogits);
        if (const std::expected<void, herald::types::APIError> fu = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                if (fuseNext) {
                    const LayerShard& next = runner.m_layers[il + 1].shards[r];
                    return detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, next.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, next.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount));
                }
                if (fuseOut) {
                    return detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufResHc, dev.bufHcIn, dev.bufBlockOut, dev.bufHcLo, runner.m_outputHcNormShards[r], c.hcLowRank, c.hcCount, c.hiddenDim, runner.m_outputHcNormElems == c.hiddenDim, c.rmsEps, c.hcCount));
                }
                return detail::wrapCompute(dev.backend->hcResidualInject(dev.bufResHc, dev.bufBlockOut, dev.bufHcLo, c.hcLowRank, c.hcCount, c.hiddenDim));
            });
            !fu) {
            return std::unexpected(fu.error());
        }
        return fuseNext || fuseOut;
    }

    /// @brief Executes one full batched TP layer (both sublayers + residual fusion) (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runBatchLayerTp(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool normReady)
    {
        LayerWeights& l = runner.m_layers[il];
        const std::size_t batch = tokens.size();
        const std::expected<bool, herald::types::APIError> nr = runPleBatchTp(runner, l, tokens, normReady);
        if (!nr) {
            return nr;
        }
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(runner.m_config.headDim));
        if (const std::expected<void, herald::types::APIError> s1 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                LayerShard& sh = l.shards[r];
                const std::expected<void, herald::types::APIError> h = *nr
                    ? runner.runHcMixPostNormBatch(dev, sh.hcAttnDownInject, sh.hcAttnUp, batch)
                    : runner.runHcMixBatch(dev, Qwen4ExpModelRunner::HcMixWeights { sh.hcAttnNormDev, sh.hcAttnNormElems, &sh.hcAttnDownInject, &sh.hcAttnUp }, batch);
                if (!h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> sub = l.isRecurrent
                    ? runBatchRecurrentRank(runner, dev, sh, batch)
                    : runBatchAttentionRank(runner, dev, sh, { startPos, batch }, attnScale);
                return sub ? detail::wrapCompute(dev.backend->flush()) : sub;
            });
            !s1) {
            return std::unexpected(s1.error());
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(batch); !ar) {
            return std::unexpected(ar.error());
        }
        return runBatchLayerFfnAndFuse(runner, il, batch);
    }

    /// @brief Runs batched TP MoE FFN sublayer and fuses residual + next norm (`REQ-019-06`).
    [[nodiscard]] static std::expected<bool, herald::types::APIError> runBatchLayerFfnAndFuse(
        Qwen4ExpModelRunner& runner,
        std::size_t il,
        std::size_t batch)
    {
        LayerWeights& l = runner.m_layers[il];
        const Qwen4ExpConfig& c = runner.m_config;
        if (const std::expected<void, herald::types::APIError> s2 = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                LayerShard& sh = l.shards[r];
                if (const std::expected<void, herald::types::APIError> rn = detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, sh.hcFfnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, sh.hcFfnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch)); !rn) {
                    return rn;
                }
                if (const std::expected<void, herald::types::APIError> h = runner.runHcMixPostNormBatch(dev, sh.hcFfnDownInject, sh.hcFfnUp, batch); !h) {
                    return h;
                }
                const std::expected<void, herald::types::APIError> m = runner.runMoeFfnBatchShard(dev, l, sh, batch);
                return m ? detail::wrapCompute(dev.backend->flush()) : m;
            });
            !s2) {
            return std::unexpected(s2.error());
        }
        if (const std::expected<void, herald::types::APIError> ar = runner.allReduceBlockOut(batch); !ar) {
            return std::unexpected(ar.error());
        }
        const bool fuseNext = (il + 1 < runner.m_layers.size() && !runner.m_layers[il + 1].hasPle);
        if (const std::expected<void, herald::types::APIError> fu = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                DeviceSlot& dev = runner.m_devices[r];
                if (fuseNext) {
                    const LayerShard& next = runner.m_layers[il + 1].shards[r];
                    return detail::wrapCompute(dev.backend->hcResidualInjectAndNorm(dev.bufBatchResHc, dev.bufBatchHcIn, dev.bufBatchBlockOut, dev.bufBatchHcLo, next.hcAttnNormDev, c.hcLowRank, c.hcCount, c.hiddenDim, next.hcAttnNormElems == c.hiddenDim, c.rmsEps, c.hcCount, batch));
                }
                return detail::wrapCompute(dev.backend->hcResidualInject(dev.bufBatchResHc, dev.bufBatchBlockOut, dev.bufBatchHcLo, c.hcLowRank, c.hcCount, c.hiddenDim, batch));
            });
            !fu) {
            return std::unexpected(fu.error());
        }
        return fuseNext;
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
        if (const std::expected<void, herald::types::APIError> g = runner.matVec(dev, dev.bufShGate, shard.gateShexp, dev.bufMixed); !g) {
            return g;
        }
        if (const std::expected<void, herald::types::APIError> u = runner.matVec(dev, dev.bufShUp, shard.upShexp, dev.bufMixed); !u) {
            return u;
        }
        return detail::wrapCompute(dev.backend->siluMul(dev.bufShGate, dev.bufShGate, dev.bufShUp, runner.m_tpLocalShFfn));
    }

    /// @brief Ensures batch buffers and uploads embedded prompt batch to all TP ranks (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> prepareTpBatchResiduals(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens)
    {
        const std::size_t batch = tokens.size();
        const std::size_t hidden = runner.m_config.hiddenDim;
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * hidden;
        for (std::size_t r = 0; r < runner.m_tpSize; ++r) {
            const bool needsPle = (r == 0) && std::any_of(runner.m_layers.begin(), runner.m_layers.end(), [](const LayerWeights& l) { return l.hasPle; });
            if (const std::expected<void, herald::types::APIError> ok = runner.ensureBatchBuffers(runner.m_devices[r], needsPle); !ok) {
                return ok;
            }
        }
        runner.m_hBatchResHc.resize(batch * hcDim);
        for (std::size_t t = 0; t < batch; ++t) {
            if (tokens[t] >= runner.m_config.vocabSize) {
                return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
            }
            float* dst = runner.m_hBatchResHc.data() + t * hcDim;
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

    /// @brief Finalizes TP single-token logits and MTP hidden state carry (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeTpSingleOutput(
        Qwen4ExpModelRunner& runner,
        std::uint32_t tokenId,
        std::size_t position,
        bool computeLogits,
        bool normReady)
    {
        if (computeLogits) {
            if (const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                    DeviceSlot& dev = runner.m_devices[r];
                    const std::expected<void, herald::types::APIError> h = normReady
                        ? runner.runHcMixPostNormDevice(dev, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r])
                        : runner.runHcMixDevice(dev, runner.m_outputHcNormShards[r], runner.m_outputHcNormElems, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r]);
                    if (!h) {
                        return h;
                    }
                    const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed);
                    return m ? detail::wrapCompute(dev.backend->flush()) : m;
                });
                !ok) {
                return ok;
            }
        }
        if (!runner.m_mtpActive || !runner.m_mtp) {
            return { };
        }
        const std::size_t hcBytes = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim * sizeof(float);
        if (const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpChainHidden, runner.m_devices[r].bufResHc, hcBytes)); }); !ok) {
            return ok;
        }
        if (position > 0) {
            if (const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { std::span(&tokenId, 1), false, false, position - 1, position, false }); !m) {
                return m;
            }
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpLastHidden, runner.m_devices[r].bufMtpChainHidden, hcBytes)); });
    }

    /// @brief Finalizes TP batched logits and MTP hidden state carry (`REQ-019-06`).
    [[nodiscard]] static std::expected<void, herald::types::APIError> finalizeTpBatchOutput(
        Qwen4ExpModelRunner& runner,
        std::span<const std::uint32_t> tokens,
        std::size_t startPos,
        bool computeLogits)
    {
        const std::size_t batch = tokens.size();
        const std::size_t hcDim = static_cast<std::size_t>(runner.m_config.hcCount) * runner.m_config.hiddenDim;
        const std::size_t lastOffset = (batch - 1) * hcDim;
        if (computeLogits) {
            if (const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> {
                    DeviceSlot& dev = runner.m_devices[r];
                    if (const std::expected<void, herald::types::APIError> c = detail::wrapCompute(dev.backend->copyFloatSlice(dev.bufResHc, dev.bufBatchResHc, lastOffset, hcDim)); !c) {
                        return c;
                    }
                    if (const std::expected<void, herald::types::APIError> h = runner.runHcMixDevice(dev, runner.m_outputHcNormShards[r], runner.m_outputHcNormElems, runner.m_outputHcDownShards[r], runner.m_outputHcUpShards[r]); !h) {
                        return h;
                    }
                    const std::expected<void, herald::types::APIError> m = runner.matVec(dev, dev.bufLogits, runner.m_lmHeadShards[r], dev.bufMixed);
                    return m ? detail::wrapCompute(dev.backend->flush()) : m;
                });
                !ok) {
                return ok;
            }
        }
        if (!runner.m_mtpActive || !runner.m_mtp) {
            return { };
        }
        if (const std::expected<void, herald::types::APIError> ok = runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyFloatSlice(runner.m_devices[r].bufMtpChainHidden, runner.m_devices[r].bufBatchResHc, lastOffset, hcDim)); }); !ok) {
            return ok;
        }
        if (startPos > 0) {
            if (const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(0, 1), false, false, startPos - 1, startPos, false }); !m) {
                return m;
            }
        }
        if (batch > 1) {
            const std::size_t ropeBase = (startPos == 0) ? 1 : (startPos + 1);
            if (const std::expected<void, herald::types::APIError> m = runner.runMtpForward(Qwen4ExpModelRunner::MtpForwardArgs { tokens.subspan(1), false, false, startPos, ropeBase, false }); !m) {
                return m;
            }
        }
        return runner.parallelDevices([&](std::size_t r) -> std::expected<void, herald::types::APIError> { return detail::wrapCompute(runner.m_devices[r].backend->copyBuffer(runner.m_devices[r].bufMtpLastHidden, runner.m_devices[r].bufMtpChainHidden, hcDim * sizeof(float))); });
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
    const LayerShard& shard) noexcept
{
    if (!shard.moeOnDevice) {
        return std::unexpected(detail::runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));
    }
    const Qwen4ExpConfig& c = m_config;
    if (const std::expected<void, herald::types::APIError> r = matVec(dev, dev.bufRouterLogits, shard.routerWeightDev, dev.bufMixed); !r) {
        return r;
    }
    if (const std::expected<void, herald::types::APIError> tk = detail::wrapCompute(dev.backend->moeTopKRouter(dev.bufExpIds, dev.bufExpWeights, dev.bufRouterLogits, c.expertCount, c.expertUsedCount)); !tk) {
        return tk;
    }
    const std::expected<void, herald::types::APIError> ex = supportsFusedMoeSwiGluTp(layer.gateExps.type, layer.upExps.type)
        ? detail::wrapCompute(dev.backend->moeFusedSwiGlu(dev.bufMoeGate, shard.gateExpsDev, shard.upExpsDev, layer.gateExps.type, dev.bufMixed, dev.bufExpIds, m_tpLocalExpFfn, c.hiddenDim, c.expertUsedCount))
        : TpOps::runUnfusedMoeShard(dev, layer, shard, { c.hiddenDim, m_tpLocalExpFfn }, c.expertUsedCount);
    if (!ex) {
        return ex;
    }
    if (const std::expected<void, herald::types::APIError> dn = detail::wrapCompute(dev.backend->moeMatVec(dev.bufMoeOut, shard.downExpsDev, layer.downExps.type, dev.bufMoeGate, dev.bufExpIds, c.hiddenDim, m_tpLocalExpFfn, c.expertUsedCount, true)); !dn) {
        return dn;
    }
    if (const std::expected<void, herald::types::APIError> sh = TpOps::runSharedExpertShard(*this, dev, shard); !sh) {
        return sh;
    }
    if (const std::expected<void, herald::types::APIError> d = matVec(dev, dev.bufBlockOut, shard.downShexp, dev.bufShGate); !d) {
        return d;
    }
    if (const std::expected<void, herald::types::APIError> sg = matVec(dev, dev.bufShGateScalar, shard.sharedGateWeightDev, dev.bufMixed); !sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine(dev.bufBlockOut, dev.bufMoeOut, dev.bufExpWeights, dev.bufBlockOut, dev.bufShGateScalar, c.hiddenDim, c.expertUsedCount));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::runMoeFfnBatchShard(
    DeviceSlot& dev,
    const LayerWeights& layer,
    const LayerShard& shard,
    std::size_t batch) noexcept
{
    if (!shard.moeOnDevice) {
        return std::unexpected(detail::runnerError("TP mode requires GPU-resident MoE expert shards", "tp_cpu_moe_unsupported"));
    }
    const Qwen4ExpConfig& c = m_config;
    const std::size_t active = batch * c.expertUsedCount;
    if (const std::expected<void, herald::types::APIError> r = matMat(dev, dev.bufBatchRouterLogits, shard.routerWeightDev, dev.bufBatchMixed, batch); !r) {
        return r;
    }
    if (const std::expected<void, herald::types::APIError> tk = detail::wrapCompute(dev.backend->moeTopKRouter(dev.bufBatchExpIds, dev.bufBatchExpWeights, dev.bufBatchRouterLogits, c.expertCount, c.expertUsedCount, batch)); !tk) {
        return tk;
    }
    const std::expected<void, herald::types::APIError> ex = (batch >= 2)
        ? TpOps::runBatchMoeGrouped(*this, dev, layer, shard, active)
        : TpOps::runBatchMoeSingle(*this, dev, layer, shard, active);
    if (!ex) {
        return ex;
    }
    if (const std::expected<void, herald::types::APIError> g = matMat(dev, dev.bufBatchShGate, shard.gateShexp, dev.bufBatchMixed, batch); !g) {
        return g;
    }
    if (const std::expected<void, herald::types::APIError> u = matMat(dev, dev.bufBatchShUp, shard.upShexp, dev.bufBatchMixed, batch); !u) {
        return u;
    }
    if (const std::expected<void, herald::types::APIError> sm = detail::wrapCompute(dev.backend->siluMul(dev.bufBatchShGate, dev.bufBatchShGate, dev.bufBatchShUp, batch * m_tpLocalShFfn)); !sm) {
        return sm;
    }
    if (const std::expected<void, herald::types::APIError> d = matMat(dev, dev.bufBatchBlockOut, shard.downShexp, dev.bufBatchShGate, batch); !d) {
        return d;
    }
    if (const std::expected<void, herald::types::APIError> sg = matMat(dev, dev.bufBatchShGateScalar, shard.sharedGateWeightDev, dev.bufBatchMixed, batch); !sg) {
        return sg;
    }
    return detail::wrapCompute(dev.backend->moeWeightedCombine(dev.bufBatchBlockOut, dev.bufBatchMoeOut, dev.bufBatchExpWeights, dev.bufBatchBlockOut, dev.bufBatchShGateScalar, c.hiddenDim, c.expertUsedCount, batch));
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardTokenTp(
    std::uint32_t tokenId,
    std::size_t position,
    bool computeLogits)
{
    if (tokenId >= m_config.vocabSize) {
        return std::unexpected(detail::runnerError("Token ID out of range", "invalid_token"));
    }
    if (const std::expected<void, herald::types::APIError> kv = ensureKvCapacity(position + 1); !kv) {
        return kv;
    }
    const std::size_t hidden = m_config.hiddenDim;
    const std::byte* embRow = m_tokEmbd.data + static_cast<std::size_t>(tokenId) * m_tokEmbd.rowBytes;
    if (!detail::dequantizeRow(embRow, m_tokEmbd.type, hidden, m_hResHc.data())) {
        return std::unexpected(detail::runnerError("Unsupported token_embd type", "unsupported_type"));
    }
    for (std::size_t s = 1; s < m_config.hcCount; ++s) {
        std::memcpy(m_hResHc.data() + s * hidden, m_hResHc.data(), hidden * sizeof(float));
    }
    if (const std::expected<void, herald::types::APIError> b = TpOps::broadcastHostResidual(*this, m_hResHc, false); !b) {
        return b;
    }
    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = TpOps::runSingleLayerTp(*this, il, tokenId, position, { normReady, computeLogits });
        if (!next) {
            return std::unexpected(next.error());
        }
        normReady = *next;
    }
    m_tokHistory.push_back(tokenId);
    if (!computeLogits && !m_mtpActive) {
        return { };
    }
    return TpOps::finalizeTpSingleOutput(*this, tokenId, position, computeLogits, normReady);
}

std::expected<void, herald::types::APIError> Qwen4ExpModelRunner::forwardPrefillBatchTp(
    std::span<const std::uint32_t> tokens,
    std::size_t startPos,
    bool computeLogits)
{
    const std::size_t batch = tokens.size();
    if (batch == 0 || batch > kMaxPrefillBatch) {
        return std::unexpected(detail::runnerError("Invalid prefill batch size", "invalid_batch"));
    }
    if (batch == 1) {
        return forwardTokenTp(tokens[0], startPos, computeLogits);
    }
    if (const std::expected<void, herald::types::APIError> prep = TpOps::prepareTpBatchResiduals(*this, tokens); !prep) {
        return prep;
    }
    bool normReady = false;
    for (std::size_t il = 0; il < m_layers.size(); ++il) {
        const std::expected<bool, herald::types::APIError> next = TpOps::runBatchLayerTp(*this, il, tokens, startPos, normReady);
        if (!next) {
            return std::unexpected(next.error());
        }
        normReady = *next;
    }
    for (const std::uint32_t tok : tokens) {
        m_tokHistory.push_back(tok);
    }
    if (!computeLogits && !m_mtpActive) {
        return { };
    }
    return TpOps::finalizeTpBatchOutput(*this, tokens, startPos, computeLogits);
}

} // namespace herald::runner
