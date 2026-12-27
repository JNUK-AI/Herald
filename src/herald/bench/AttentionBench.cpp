// REQ-007-01, REQ-008.
#include "Benchmark.hpp"

namespace herald::bench {

/// @brief Attention head configuration for dense vs QSA benchmarks.
/// @satisfies REQ-022-06
struct AttnCfg {
    std::string_view label; ///< Display label.
    std::size_t qHeads; ///< Query head count.
    std::size_t kvHeads; ///< Key/value head count.
};

/// @brief Device buffers allocated for one attention configuration sweep.
/// @satisfies REQ-022-06
struct AttnBuffers {
    compute::BufferId kCache { compute::invalidBufferId }; ///< Quantised key cache.
    compute::BufferId vCache { compute::invalidBufferId }; ///< Quantised value cache.
    compute::BufferId qDec { compute::invalidBufferId }; ///< Decode query vector.
    compute::BufferId outDec { compute::invalidBufferId }; ///< Decode output vector.
    compute::BufferId qPre { compute::invalidBufferId }; ///< Prefill query matrix.
    compute::BufferId outPre { compute::invalidBufferId }; ///< Prefill output matrix.
    compute::BufferId idxKRaw { compute::invalidBufferId }; ///< Raw QSA index keys.
    compute::BufferId idxQPre { compute::invalidBufferId }; ///< Prefill QSA index queries.
    compute::BufferId idxKNorm { compute::invalidBufferId }; ///< QSA key norm weights.
    compute::BufferId idxRing { compute::invalidBufferId }; ///< QSA pooling ring buffer.
    compute::BufferId idxPool { compute::invalidBufferId }; ///< Pooled QSA key buffer.
    compute::BufferId selIdx { compute::invalidBufferId }; ///< Selected sparse block indices.
    compute::BufferId selCnt { compute::invalidBufferId }; ///< Selected sparse block counts.
};

/// @brief Releases all buffers inside `AttnBuffers`.
/// @param[in,out] backend Active compute backend.
/// @param[in] b Buffer bundle.
/// @throws None (noexcept).
/// @satisfies REQ-022-02
void freeAttnBuffers(compute::Backend& backend, const AttnBuffers& b) noexcept
{
    const std::array<compute::BufferId, 13> all {
        b.kCache, b.vCache, b.qDec, b.outDec, b.qPre, b.outPre,
        b.idxKRaw, b.idxQPre, b.idxKNorm, b.idxRing, b.idxPool, b.selIdx, b.selCnt
    };
    releaseComputeBuffers(backend, all);
}

/// @brief Checks whether every handle in `AttnBuffers` is valid.
/// @param[in] b Buffer bundle.
/// @return `true` when all 13 buffers are allocated.
/// @throws None (noexcept).
/// @satisfies REQ-022-02
[[nodiscard]] bool attnBuffersValid(const AttnBuffers& b) noexcept
{
    const std::array<compute::BufferId, 13> all {
        b.kCache, b.vCache, b.qDec, b.outDec, b.qPre, b.outPre,
        b.idxKRaw, b.idxQPre, b.idxKNorm, b.idxRing, b.idxPool, b.selIdx, b.selCnt
    };
    return std::all_of(all.begin(), all.end(), [](compute::BufferId id) noexcept { return id != compute::invalidBufferId; });
}

/// @brief Runs decode attention kernels for one `(cfg, sl)` point.
/// @param[in,out] backend Active compute backend.
/// @param[in] cfg Attention head configuration.
/// @param[in] b Allocated attention buffers.
/// @param[in] sl Sequence length.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if formatting shape labels fails.
/// @satisfies REQ-022-06
void benchAttentionDecode(
    compute::Backend& backend,
    const AttnCfg& cfg,
    const AttnBuffers& b,
    std::size_t sl,
    BenchReport& report)
{
    constexpr std::size_t headDim = 256;
    constexpr std::size_t cr      = 4;
    constexpr std::size_t topK    = 2048;
    constexpr std::size_t maxSel  = (topK / cr) * cr + (cr - 1);
    const std::size_t rowBytes    = compute::kvCacheRowBytes(compute::KvCacheType::Q4_0, cfg.kvHeads * headDim);
    const float scale             = 1.0F / std::sqrt(static_cast<float>(headDim));
    const std::string sh          = std::string(cfg.label) + "_s" + std::to_string(sl);
    const double dUs              = timeKernelBurst(backend, b.outDec, 2, 10, [&]() {
        return backend.gqaAttention({ b.outDec, b.qDec, b.kCache, b.vCache, cfg.qHeads, cfg.kvHeads, headDim, sl, scale, compute::KvCacheType::Q4_0 }).has_value();
    });
    if (dUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "decode_dense_q4_0", .shape = sh, .batch = 1, .usPerIter = dUs, .gbps = (static_cast<double>(sl * rowBytes) * 2.0) / (dUs * 1e-6) / 1e9 });
    }
    const double qsUs = timeKernelBurst(backend, b.selCnt, 2, 10, [&]() {
        return backend.qsaScoreAndSelectTopK({ b.selIdx, b.selCnt, b.idxQPre, b.idxPool, sl - 1, 1, 4, 128, cr, topK }).has_value();
    });
    if (qsUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_score_topk_dec", .shape = sh, .batch = 1, .usPerIter = qsUs });
    }
    const double spUs = timeKernelBurst(backend, b.outDec, 2, 10, [&]() {
        return backend.gqaAttentionSparse({ b.outDec, b.qDec, b.kCache, b.vCache, b.selIdx, b.selCnt, cfg.qHeads, cfg.kvHeads, headDim, maxSel, scale, compute::KvCacheType::Q4_0 }).has_value();
    });
    if (spUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "decode_sparse_q4_0", .shape = sh, .batch = 1, .usPerIter = spUs, .gbps = (static_cast<double>(topK * rowBytes) * 2.0) / (spUs * 1e-6) / 1e9 });
    }
}

/// @brief Runs prefill attention kernels for one `(cfg, sl)` point.
/// @param[in,out] backend Active compute backend.
/// @param[in] cfg Attention head configuration.
/// @param[in] b Allocated attention buffers.
/// @param[in] sl Sequence length.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if formatting shape labels fails.
/// @satisfies REQ-022-06
void benchAttentionPrefill(
    compute::Backend& backend,
    const AttnCfg& cfg,
    const AttnBuffers& b,
    std::size_t sl,
    BenchReport& report)
{
    constexpr std::size_t headDim = 256;
    constexpr std::size_t cr      = 4;
    constexpr std::size_t topK    = 2048;
    constexpr std::size_t maxSel  = (topK / cr) * cr + (cr - 1);
    const float scale             = 1.0F / std::sqrt(static_cast<float>(headDim));
    const std::string sh          = std::string(cfg.label) + "_s" + std::to_string(sl);
    const double pdUs             = timeKernelBurst(backend, b.outPre, 1, 3, [&]() {
        return backend.gqaAttentionBatch({ b.outPre, b.qPre, b.kCache, b.vCache, cfg.qHeads, cfg.kvHeads, headDim, sl, 512, scale, compute::KvCacheType::Q4_0 }).has_value();
    });
    if (pdUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "prefill_dense_q4_0", .shape = sh, .batch = 512, .usPerIter = pdUs });
    }
    const double ppUs = timeKernelBurst(backend, b.idxPool, 1, 5, [&]() {
        return backend.qsaAppendAndPoolKeys({ b.idxPool, b.idxRing, b.idxKRaw, b.idxKNorm, sl, 512, 128, cr, 0, 10000000.0F, 64, 1e-6F }).has_value();
    });
    if (ppUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_pool_keys", .shape = sh, .batch = 512, .usPerIter = ppUs });
    }
    const double psUs = timeKernelBurst(backend, b.selCnt, 1, 3, [&]() {
        return backend.qsaScoreAndSelectTopK({ b.selIdx, b.selCnt, b.idxQPre, b.idxPool, sl, 512, 4, 128, cr, topK }).has_value();
    });
    if (psUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_score_topk_pre", .shape = sh, .batch = 512, .usPerIter = psUs });
    }
    const double pSpUs = timeKernelBurst(backend, b.outPre, 1, 3, [&]() {
        return backend.gqaAttentionBatchSparse({ b.outPre, b.qPre, b.kCache, b.vCache, b.selIdx, b.selCnt, maxSel, cfg.qHeads, cfg.kvHeads, headDim, 512, scale, compute::KvCacheType::Q4_0 }).has_value();
    });
    if (pSpUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "prefill_sparse_q4_0", .shape = sh, .batch = 512, .usPerIter = pSpUs });
    }
}

/// @brief Runs decode and prefill attention kernels for one `(cfg, sl)` point.
/// @param[in,out] backend Active compute backend.
/// @param[in] cfg Attention head configuration.
/// @param[in] b Allocated attention buffers.
/// @param[in] sl Sequence length.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if formatting shape labels fails.
/// @satisfies REQ-022-06
void benchAttentionPoint(
    compute::Backend& backend,
    const AttnCfg& cfg,
    const AttnBuffers& b,
    std::size_t sl,
    BenchReport& report)
{
    benchAttentionDecode(backend, cfg, b, sl, report);
    benchAttentionPrefill(backend, cfg, b, sl, report);
}

/// @brief Benchmarks dense vs QSA sparse attention decode and prefill stage breakdown (`headDim = 256`).
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-06
void runAttentionSuite(compute::Backend& backend, BenchReport& report)
{
    constexpr std::size_t headDim  = 256;
    constexpr std::size_t idxHeads = 4;
    constexpr std::size_t idxDim   = 128;
    constexpr std::size_t cr       = 4;
    constexpr std::size_t maxSel   = (2048 / cr) * cr + (cr - 1);
    constexpr std::size_t maxSeq   = static_cast<unsigned long>(32768 + 512);
    constexpr std::size_t maxPools = maxSeq / cr + 1;
    static constexpr std::array<AttnCfg, 2> cfgs { { { "pp_16q2kv", 16, 2 }, { "tp_8q1kv", 8, 1 } } };
    static constexpr std::array<std::size_t, 3> seqLens { 8192, 16384, 32768 };

    for (const AttnCfg& cfg : cfgs) {
        const std::size_t rowBytes = compute::kvCacheRowBytes(compute::KvCacheType::Q4_0, cfg.kvHeads * headDim);
        const AttnBuffers b {
            .kCache   = allocFilledWeights(backend, gguf::TensorType::Q4_0, maxSeq * rowBytes),
            .vCache   = allocFilledWeights(backend, gguf::TensorType::Q4_0, maxSeq * rowBytes),
            .qDec     = allocFilledFloats(backend, cfg.qHeads * headDim, 0.1F),
            .outDec   = backend.allocate(cfg.qHeads * headDim * sizeof(float)).value_or(compute::invalidBufferId),
            .qPre     = allocFilledFloats(backend, 512 * cfg.qHeads * headDim, 0.1F),
            .outPre   = backend.allocate(512 * cfg.qHeads * headDim * sizeof(float)).value_or(compute::invalidBufferId),
            .idxKRaw  = allocFilledFloats(backend, 512 * idxDim, 0.1F),
            .idxQPre  = allocFilledFloats(backend, 512 * idxHeads * idxDim, 0.1F),
            .idxKNorm = allocFilledFloats(backend, idxDim, 1.0F),
            .idxRing  = allocFilledFloats(backend, 16 * idxDim, 0.1F),
            .idxPool  = allocFilledWeights(backend, gguf::TensorType::F16, maxPools * idxDim * sizeof(std::uint16_t)),
            .selIdx   = backend.allocate(512 * maxSel * sizeof(std::uint32_t)).value_or(compute::invalidBufferId),
            .selCnt   = backend.allocate(512 * sizeof(std::uint32_t)).value_or(compute::invalidBufferId),
        };
        if (attnBuffersValid(b)) {
            for (const std::size_t sl : seqLens) {
                benchAttentionPoint(backend, cfg, b, sl, report);
            }
        }
        freeAttnBuffers(backend, b);
    }
}

/// @brief Benchmarks Gated DeltaNet for one head count.
/// @param[in,out] backend Active compute backend.
/// @param[in] nh Head count.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-07
void benchDeltaNetHeads(compute::Backend& backend, std::size_t nh, BenchReport& report)
{
    constexpr std::size_t headDim = 128;
    static constexpr std::array<std::size_t, 4> batches { 1, 4, 64, 512 };
    const std::size_t maxB        = batches.back();
    const compute::BufferId state = allocFilledFloats(backend, nh * headDim * headDim, 0.05F);
    const compute::BufferId q     = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
    const compute::BufferId k     = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
    const compute::BufferId v     = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
    const compute::BufferId dec   = allocFilledFloats(backend, maxB * nh, 0.9F);
    const compute::BufferId beta  = allocFilledFloats(backend, maxB * nh, 0.2F);
    const compute::BufferId out   = backend.allocate(maxB * nh * headDim * sizeof(float)).value_or(compute::invalidBufferId);
    const std::array<compute::BufferId, 7> all { state, q, k, v, dec, beta, out };
    if (std::all_of(all.begin(), all.end(), [](compute::BufferId id) noexcept { return id != compute::invalidBufferId; })) {
        const std::string sh = std::to_string(nh) + "hxd" + std::to_string(headDim);
        for (const std::size_t b : batches) {
            const double us = timeKernelBurst(backend, out, 2, (b >= 64) ? 5U : 20U, [&]() {
                return (b == 1)
                    ? backend.gatedDeltaNetStep({ out, state, q, k, v, dec, beta, nh, headDim }).has_value()
                    : backend.gatedDeltaNetBatch({ out, state, q, k, v, dec, beta, nh, headDim, b }).has_value();
            });
            if (us > 0.0) {
                const double stateBytes = static_cast<double>(nh * headDim * headDim * sizeof(float)) * 2.0;
                recordAndPrint(report, BenchRecord { .suite = "deltanet", .name = (b == 1) ? "gdn_step" : "gdn_batch", .shape = sh, .batch = b, .usPerIter = us, .gbps = stateBytes / (us * 1e-6) / 1e9 });
            }
        }
    }
    releaseComputeBuffers(backend, all);
}

/// @brief Benchmarks Gated DeltaNet recurrent step and chunkwise WY prefill.
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-07
void runDeltaNetSuite(compute::Backend& backend, BenchReport& report)
{
    benchDeltaNetHeads(backend, 32, report);
    benchDeltaNetHeads(backend, 16, report);
}

} // namespace herald::bench
