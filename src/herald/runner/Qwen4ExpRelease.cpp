// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "RunnerInitOps.hpp"

namespace herald::runner {

/// @cond INTERNAL
/// @brief Releases one backend buffer via the shared HAL wrapper (`REQ-008`, `REQ-019-01`).
auto RunnerInitOps::freeBuf(compute::Backend& backend, BufId& id) noexcept -> void
{
    herald::runner::releaseComputeBuffer(backend, id);
}

/// @brief Releases HC and attention buffers of one `LayerShard` (`REQ-019-01`).
auto RunnerInitOps::releaseShardHcAndAttn(compute::Backend& b, LayerShard& sh) noexcept -> void
{
    freeBuf(b, sh.hcAttnNormDev);
    freeBuf(b, sh.hcAttnDownInject.id);
    freeBuf(b, sh.hcAttnUp.id);
    freeBuf(b, sh.hcFfnNormDev);
    freeBuf(b, sh.hcFfnDownInject.id);
    freeBuf(b, sh.hcFfnUp.id);
    freeBuf(b, sh.attnQkvGate.id);
    freeBuf(b, sh.attnQkv.id);
    freeBuf(b, sh.attnGate.id);
    freeBuf(b, sh.ssmBetaAlpha.id);
    freeBuf(b, sh.ssmConv1d.id);
    freeBuf(b, sh.ssmDtBias.id);
    freeBuf(b, sh.ssmA.id);
    freeBuf(b, sh.ssmNorm.id);
    freeBuf(b, sh.ssmOut.id);
    freeBuf(b, sh.convState);
    freeBuf(b, sh.ssmState);
    for (BufId& snap : sh.convStateSnaps) {
        freeBuf(b, snap);
    }
    for (BufId& snap : sh.ssmStateSnaps) {
        freeBuf(b, snap);
    }
    freeBuf(b, sh.attnQ.id);
    freeBuf(b, sh.attnK.id);
    freeBuf(b, sh.attnV.id);
    freeBuf(b, sh.attnOutput.id);
    freeBuf(b, sh.attnQNorm.id);
    freeBuf(b, sh.attnKNorm.id);
    freeBuf(b, sh.kCache);
    freeBuf(b, sh.vCache);
}

/// @brief Releases QSA and MoE buffers of one `LayerShard` (`REQ-019-01`).
auto RunnerInitOps::releaseShardQsaAndMoe(compute::Backend& b, LayerShard& sh) noexcept -> void
{
    freeBuf(b, sh.indexKProj.id);
    freeBuf(b, sh.indexQProj.id);
    freeBuf(b, sh.indexKNorm.id);
    freeBuf(b, sh.indexQNorm.id);
    freeBuf(b, sh.idxKRawRing);
    freeBuf(b, sh.idxKPoolCache);
    freeBuf(b, sh.routerWeightDev.id);
    freeBuf(b, sh.sharedGateWeightDev.id);
    freeBuf(b, sh.gateExpsDev);
    freeBuf(b, sh.upExpsDev);
    freeBuf(b, sh.downExpsDev);
    freeBuf(b, sh.gateShexp.id);
    freeBuf(b, sh.upShexp.id);
    freeBuf(b, sh.downShexp.id);
}

/// @brief Releases HC, PLE, and attention buffers of one PP `LayerWeights` (`REQ-019-01`).
auto RunnerInitOps::releaseLayerHcAndAttn(compute::Backend& b, LayerWeights& layer) noexcept -> void
{
    freeBuf(b, layer.hcAttnNormDev);
    freeBuf(b, layer.hcAttnDownInject.id);
    freeBuf(b, layer.hcAttnUp.id);
    freeBuf(b, layer.hcFfnNormDev);
    freeBuf(b, layer.hcFfnDownInject.id);
    freeBuf(b, layer.hcFfnUp.id);
    freeBuf(b, layer.pleKey.id);
    freeBuf(b, layer.pleValue.id);
    freeBuf(b, layer.pleNormKeyDev);
    freeBuf(b, layer.pleNormQueryDev);
    freeBuf(b, layer.pleNormConvDev);
    freeBuf(b, layer.pleConv1dDev);
    freeBuf(b, layer.pleConvRingDev);
    freeBuf(b, layer.pleConvRingPrevDev);
    freeBuf(b, layer.attnQkvGate.id);
    freeBuf(b, layer.attnQkv.id);
    freeBuf(b, layer.attnGate.id);
    freeBuf(b, layer.ssmBetaAlpha.id);
    freeBuf(b, layer.ssmConv1d.id);
    freeBuf(b, layer.ssmDtBias.id);
    freeBuf(b, layer.ssmA.id);
    freeBuf(b, layer.ssmNorm.id);
    freeBuf(b, layer.ssmOut.id);
    freeBuf(b, layer.convState);
    freeBuf(b, layer.ssmState);
    for (BufId& snap : layer.convStateSnaps) {
        freeBuf(b, snap);
    }
    for (BufId& snap : layer.ssmStateSnaps) {
        freeBuf(b, snap);
    }
    freeBuf(b, layer.attnQ.id);
    freeBuf(b, layer.attnK.id);
    freeBuf(b, layer.attnV.id);
    freeBuf(b, layer.attnOutput.id);
    freeBuf(b, layer.attnQNorm.id);
    freeBuf(b, layer.attnKNorm.id);
    freeBuf(b, layer.kCache);
    freeBuf(b, layer.vCache);
}

/// @brief Releases QSA and MoE buffers of one PP `LayerWeights` (`REQ-019-01`).
auto RunnerInitOps::releaseLayerQsaAndMoe(compute::Backend& b, LayerWeights& layer) noexcept -> void
{
    freeBuf(b, layer.indexKProj.id);
    freeBuf(b, layer.indexQProj.id);
    freeBuf(b, layer.indexKNorm.id);
    freeBuf(b, layer.indexQNorm.id);
    freeBuf(b, layer.idxKRawRing);
    freeBuf(b, layer.idxKPoolCache);
    freeBuf(b, layer.routerWeightDev.id);
    freeBuf(b, layer.sharedGateWeightDev.id);
    if (layer.gateExpsHost != layer.gateExpsDev) {
        freeBuf(b, layer.gateExpsHost);
    }
    if (layer.upExpsHost != layer.upExpsDev) {
        freeBuf(b, layer.upExpsHost);
    }
    if (layer.downExpsHost != layer.downExpsDev) {
        freeBuf(b, layer.downExpsHost);
    }
    freeBuf(b, layer.gateExpsDev);
    freeBuf(b, layer.upExpsDev);
    freeBuf(b, layer.downExpsDev);
    freeBuf(b, layer.expertRemapDev);
    freeBuf(b, layer.gateShexp.id);
    freeBuf(b, layer.upShexp.id);
    freeBuf(b, layer.downShexp.id);
}

/// @brief Releases replicated TP MTP head shards (`REQ-019-01`).
auto RunnerInitOps::releaseTpMtpHeadShards(Qwen4ExpModelRunner& runner, MtpBlock& mtp) noexcept -> void
{
    for (std::size_t r = 0; r < runner.m_devices.size(); ++r) {
        if (!runner.m_devices[r].backend) {
            continue;
        }
        compute::Backend& b = *runner.m_devices[r].backend;
        if (r < mtp.eNormShards.size()) {
            freeBuf(b, mtp.eNormShards[r]);
        }
        if (r < mtp.hNormShards.size()) {
            freeBuf(b, mtp.hNormShards[r]);
        }
        if (r < mtp.ehProjShards.size()) {
            freeBuf(b, mtp.ehProjShards[r].id);
        }
        if (r < mtp.hcHeadNormShards.size()) {
            freeBuf(b, mtp.hcHeadNormShards[r]);
        }
        if (r < mtp.hcHeadDownShards.size()) {
            freeBuf(b, mtp.hcHeadDownShards[r].id);
        }
        if (r < mtp.hcHeadUpShards.size()) {
            freeBuf(b, mtp.hcHeadUpShards[r].id);
        }
    }
}

/// @brief Releases replicated and sharded buffers of `MtpBlock` (`REQ-019-01`).
auto RunnerInitOps::releaseMtpBlock(Qwen4ExpModelRunner& runner) noexcept -> void
{
    if (!runner.m_mtp) {
        return;
    }
    MtpBlock& mtp = *runner.m_mtp;
    if (runner.m_tensorParallel) {
        releaseTpMtpHeadShards(runner, mtp);
        for (LayerShard& sh : mtp.layer.shards) {
            if ((sh.deviceIdx < runner.m_devices.size()) && (runner.m_devices[sh.deviceIdx].backend != nullptr)) {
                releaseShardHcAndAttn(*runner.m_devices[sh.deviceIdx].backend, sh);
                releaseShardQsaAndMoe(*runner.m_devices[sh.deviceIdx].backend, sh);
            }
        }
    } else if ((mtp.layer.deviceIdx < runner.m_devices.size()) && (runner.m_devices[mtp.layer.deviceIdx].backend != nullptr)) {
        compute::Backend& b = *runner.m_devices[mtp.layer.deviceIdx].backend;
        freeBuf(b, mtp.eNormDev);
        freeBuf(b, mtp.hNormDev);
        freeBuf(b, mtp.ehProj.id);
        freeBuf(b, mtp.hcHeadNormDev);
        freeBuf(b, mtp.hcHeadDown.id);
        freeBuf(b, mtp.hcHeadUp.id);
        releaseLayerHcAndAttn(b, mtp.layer);
        releaseLayerQsaAndMoe(b, mtp.layer);
    } else {
        // No valid device backend owns MTP buffers; nothing to release.
    }
    runner.m_mtp.reset();
}

/// @brief Releases output logits, sampling, and penalty buffers on `slot` (`REQ-019-01`).
auto RunnerInitOps::releaseDeviceOutputScratch(compute::Backend& b, DeviceSlot& d) noexcept -> void
{
    freeBuf(b, d.vocabularyTail.id);
    freeBuf(b, d.bufLogits);
    freeBuf(b, d.bufArgmaxVal);
    freeBuf(b, d.bufArgmaxIdx);
    freeBuf(b, d.bufTopKVals);
    freeBuf(b, d.bufTopKIds);
    freeBuf(b, d.bufVerifyLogits);
    freeBuf(b, d.bufVerifyTopKVals);
    freeBuf(b, d.bufVerifyTopKIds);
    freeBuf(b, d.bufSeenTokens);
    d.seenTokensCap     = 0;
    d.uploadedSeenCount = 0;
}

/// @brief Releases single-token scratch buffers on one `DeviceSlot` (`REQ-019-01`).
auto RunnerInitOps::releaseDeviceCoreScratch(compute::Backend& b, DeviceSlot& d) noexcept -> void
{
    freeBuf(b, d.bufResHc);
    freeBuf(b, d.bufHcIn);
    freeBuf(b, d.bufHcLo);
    freeBuf(b, d.bufHcGate);
    freeBuf(b, d.bufMixed);
    freeBuf(b, d.bufBlockOut);
    freeBuf(b, d.bufRouterLogits);
    freeBuf(b, d.bufExpIds);
    freeBuf(b, d.bufExpWeights);
    freeBuf(b, d.bufShGateScalar);
    freeBuf(b, d.bufMoeGate);
    freeBuf(b, d.bufMoeUp);
    freeBuf(b, d.bufMoeOut);
    freeBuf(b, d.bufQkvGate);
    freeBuf(b, d.bufQkv);
    freeBuf(b, d.bufZGate);
    freeBuf(b, d.bufBetaAlpha);
    freeBuf(b, d.bufBetaRaw);
    freeBuf(b, d.bufAlphaRaw);
    freeBuf(b, d.bufConvOut);
    freeBuf(b, d.bufGdnQ);
    freeBuf(b, d.bufGdnK);
    freeBuf(b, d.bufGdnV);
    freeBuf(b, d.bufDecay);
    freeBuf(b, d.bufBeta);
    freeBuf(b, d.bufGdnOut);
    freeBuf(b, d.bufQFull);
    freeBuf(b, d.bufQ);
    freeBuf(b, d.bufQGate);
    freeBuf(b, d.bufK);
    freeBuf(b, d.bufV);
    freeBuf(b, d.bufAttnOut);
    freeBuf(b, d.bufShGate);
    freeBuf(b, d.bufShUp);
    freeBuf(b, d.bufPleEmb);
    freeBuf(b, d.bufPleKey);
    freeBuf(b, d.bufPleVal);
    freeBuf(b, d.bufPleGated);
    freeBuf(b, d.bufPleConvIn);
    releaseDeviceOutputScratch(b, d);
}

/// @brief Releases batched prefill scratch buffers on one `DeviceSlot` (`REQ-019-01`).
auto RunnerInitOps::releaseDeviceBatchScratch(compute::Backend& b, DeviceSlot& d) noexcept -> void
{
    freeBuf(b, d.bufBatchResHc);
    freeBuf(b, d.bufBatchHcIn);
    freeBuf(b, d.bufBatchHcLo);
    freeBuf(b, d.bufBatchHcLoOnly);
    freeBuf(b, d.bufBatchHcGate);
    freeBuf(b, d.bufBatchMixed);
    freeBuf(b, d.bufBatchBlockOut);
    freeBuf(b, d.bufBatchRouterLogits);
    freeBuf(b, d.bufBatchExpIds);
    freeBuf(b, d.bufBatchExpOffsets);
    freeBuf(b, d.bufBatchSortedSlots);
    freeBuf(b, d.bufBatchExpWeights);
    freeBuf(b, d.bufBatchShGateScalar);
    freeBuf(b, d.bufBatchMoeGate);
    freeBuf(b, d.bufBatchMoeUp);
    freeBuf(b, d.bufBatchMoeOut);
    freeBuf(b, d.bufBatchQkvGate);
    freeBuf(b, d.bufBatchQkv);
    freeBuf(b, d.bufBatchZGate);
    freeBuf(b, d.bufBatchBetaAlpha);
    freeBuf(b, d.bufBatchBetaRaw);
    freeBuf(b, d.bufBatchAlphaRaw);
    freeBuf(b, d.bufBatchConvOut);
    freeBuf(b, d.bufBatchGdnQ);
    freeBuf(b, d.bufBatchGdnK);
    freeBuf(b, d.bufBatchGdnV);
    freeBuf(b, d.bufBatchDecay);
    freeBuf(b, d.bufBatchBeta);
    freeBuf(b, d.bufBatchGdnOut);
    freeBuf(b, d.bufBatchQFull);
    freeBuf(b, d.bufBatchQ);
    freeBuf(b, d.bufBatchQGate);
    freeBuf(b, d.bufBatchK);
    freeBuf(b, d.bufBatchV);
    freeBuf(b, d.bufBatchAttnOut);
    freeBuf(b, d.bufBatchShGate);
    freeBuf(b, d.bufBatchShUp);
    freeBuf(b, d.bufBatchPleEmb);
    freeBuf(b, d.bufBatchPleKey);
    freeBuf(b, d.bufBatchPleVal);
    freeBuf(b, d.bufBatchPleGated);
    freeBuf(b, d.bufBatchPleConvIn);
    freeBuf(b, d.bufBatchAllReduceF16);
    freeBuf(b, d.bufSsmSnapF16);
    d.batchAllocated = false;
}

/// @brief Releases staging, MTP, QSA, and DFlash2 scratch buffers on one `DeviceSlot` (`REQ-019-01`).
auto RunnerInitOps::releaseDeviceAuxScratch(compute::Backend& b, DeviceSlot& d) noexcept -> void
{
    for (std::size_t s = 0; s < 2; ++s) {
        freeBuf(b, d.stageGate[s]);
        freeBuf(b, d.stageUp[s]);
        freeBuf(b, d.stageDown[s]);
    }
    freeBuf(b, d.bufMtpLastHidden);
    freeBuf(b, d.bufMtpChainHidden);
    freeBuf(b, d.bufMtpBatchH);
    freeBuf(b, d.bufMtpENorm);
    freeBuf(b, d.bufMtpEhIn);
    freeBuf(b, d.bufBatchMtpENorm);
    freeBuf(b, d.bufBatchMtpEhIn);
    freeBuf(b, d.bufIdxKRaw);
    freeBuf(b, d.bufIdxQ);
    freeBuf(b, d.bufQsaSelIdx);
    freeBuf(b, d.bufQsaSelCnt);
    freeBuf(b, d.bufBatchIdxKRaw);
    freeBuf(b, d.bufBatchIdxQ);
    freeBuf(b, d.bufBatchQsaSelIdx);
    freeBuf(b, d.bufBatchQsaSelCnt);
    freeBuf(b, d.bufDflashMeanTmp);
    freeBuf(b, d.bufDflashConcat);
    d.dflashBufBatchCap = 0;
}
/// @endcond

} // namespace herald::runner
