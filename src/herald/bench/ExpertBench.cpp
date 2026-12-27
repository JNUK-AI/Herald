// REQ-007-01, REQ-008.
#include "Benchmark.hpp"

namespace herald::bench {

/// @brief Shape descriptor for MoE sweeps.
/// @satisfies REQ-022-05
struct MoeShape {
    std::string_view label; ///< Display label.
    std::size_t rows; ///< Per-expert output rows.
    std::size_t cols; ///< Per-expert input columns.
    bool isGateUp; ///< `true` for gate+up fused SwiGLU.
};

/// @brief Device buffers allocated for one MoE shape sweep.
/// @satisfies REQ-022-02
struct MoeBuffers {
    compute::BufferId x { compute::invalidBufferId }; ///< Input activations.
    compute::BufferId dst { compute::invalidBufferId }; ///< Output activations.
    compute::BufferId expIds { compute::invalidBufferId }; ///< Expert ID table.
    compute::BufferId expOff { compute::invalidBufferId }; ///< CSR expert offsets.
    compute::BufferId sortedSlots { compute::invalidBufferId }; ///< CSR sorted slot map.
};

/// @brief Parameters bundled for one MoE `(shape, type)` sweep.
/// @satisfies REQ-022-05
struct MoeSweepParams {
    const MoeShape* shape { nullptr }; ///< MoE shape descriptor.
    const MoeBuffers* bufs { nullptr }; ///< Shared device buffers.
    gguf::TensorType type { gguf::TensorType::Q4_K }; ///< Quantization format.
    compute::BufferId wGate { compute::invalidBufferId }; ///< Gate weight buffer.
    compute::BufferId wUp { compute::invalidBufferId }; ///< Optional up weight buffer.
    const std::vector<std::uint32_t>* idsHost { nullptr }; ///< Host expert assignment table.
    std::size_t targetBytes { 0 }; ///< Target memory traffic per burst.
};

/// @brief Counts distinct expert indices in the first `active` entries of `ids`.
/// @param[in] ids Host expert assignments.
/// @param[in] active Active assignment count.
/// @param[in] nExp Total expert count.
/// @return Number of unique experts touched.
/// @throws std::bad_alloc if bitset vector allocation fails.
/// @satisfies REQ-022-05
[[nodiscard]] std::size_t countUniqueExperts(const std::vector<std::uint32_t>& ids, std::size_t active, std::size_t nExp)
{
    std::vector<bool> seen(nExp, false);
    std::size_t uniqueExp = 0;
    for (std::size_t i = 0; i < active; ++i) {
        if (!seen[ids[i]]) {
            seen[ids[i]] = true;
            ++uniqueExp;
        }
    }
    return uniqueExp;
}

/// @brief Times one `(shape, type, batch)` sweep in the MoE benchmark.
/// @param[in,out] backend Active compute backend.
/// @param[in] p Bundled sweep parameters.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host tracking fails.
/// @satisfies REQ-022-05
void benchMoeTypeBatch(compute::Backend& backend, const MoeSweepParams& p, BenchReport& report)
{
    constexpr std::size_t nExp = 256;
    constexpr std::size_t topK = 8;
    static constexpr std::array<std::size_t, 5> batches { 1, 2, 4, 8, 128 };
    const MoeShape& sh            = *p.shape;
    const MoeBuffers& bufs        = *p.bufs;
    const std::size_t oneExpBytes = sh.rows * tensorRowBytes(p.type, sh.cols);
    for (const std::size_t b : batches) {
        const std::size_t active    = b * topK;
        const std::size_t readBytes = countUniqueExperts(*p.idsHost, active, nExp) * oneExpBytes * (sh.isGateUp ? 2ULL : 1ULL);
        const std::size_t iters     = itersFor(readBytes, p.targetBytes, 3, 60);
        if (b >= 2) {
            (void)backend.moeBuildExpertSchedule(bufs.expOff, bufs.sortedSlots, bufs.expIds, active, nExp);
        }
        const double us = timeKernelBurst(backend, bufs.dst, 2, iters, [&]() {
            if (b == 1) {
                return sh.isGateUp
                    ? backend.moeFusedSwiGlu({ bufs.dst, p.wGate, p.wUp, p.type, bufs.x, bufs.expIds, sh.rows, sh.cols, active, topK }).has_value()
                    : backend.moeMatVec({ bufs.dst, p.wGate, p.type, bufs.x, bufs.expIds, sh.rows, sh.cols, active, true, 1 }).has_value();
            }
            return sh.isGateUp
                ? backend.moeGroupedFusedSwiGlu({ bufs.dst, p.wGate, p.wUp, p.type, bufs.x, bufs.expIds, bufs.expOff, bufs.sortedSlots, sh.rows, sh.cols, nExp, active, topK }).has_value()
                : backend.moeGroupedMatMul({ bufs.dst, p.wGate, p.type, bufs.x, bufs.expIds, bufs.expOff, bufs.sortedSlots, sh.rows, sh.cols, nExp, active, 1 }).has_value();
        });
        if (us > 0.0) {
            const double gbps  = static_cast<double>(readBytes) / (us * 1e-6) / 1e9;
            const double flops = 2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols) * static_cast<double>(active) * (sh.isGateUp ? 2.0 : 1.0);
            recordAndPrint(report, BenchRecord { .suite = "moe", .name = std::string(typeLabel(p.type)) + (sh.isGateUp ? "_swiglu" : "_down"), .shape = std::string(sh.label), .batch = b, .usPerIter = us, .gbps = gbps, .gflops = flops / (us * 1e-6) / 1e9 });
        }
    }
}

/// @brief Runs all quantization sweeps for one MoE shape.
/// @param[in,out] backend Active compute backend.
/// @param[in] sh MoE shape descriptor.
/// @param[in] idsHost Deterministic expert assignments.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-05
void benchMoeShape(
    compute::Backend& backend,
    const MoeShape& sh,
    const std::vector<std::uint32_t>& idsHost,
    std::size_t targetBytes,
    BenchReport& report)
{
    constexpr std::size_t nExp      = 256;
    constexpr std::size_t maxBatch  = 128;
    constexpr std::size_t maxActive = maxBatch * 8;
    static constexpr std::array<gguf::TensorType, 4> types {
        gguf::TensorType::Q4_K, gguf::TensorType::Q5_K, gguf::TensorType::Q6_K, gguf::TensorType::IQ4_XS
    };
    const MoeBuffers bufs {
        .x           = allocFilledFloats(backend, (sh.isGateUp ? maxBatch : maxActive) * sh.cols, 0.1F),
        .dst         = backend.allocate(maxActive * sh.rows * sizeof(float)).value_or(compute::invalidBufferId),
        .expIds      = backend.allocate(maxActive * sizeof(std::uint32_t)).value_or(compute::invalidBufferId),
        .expOff      = backend.allocate((nExp + 1) * sizeof(std::uint32_t)).value_or(compute::invalidBufferId),
        .sortedSlots = backend.allocate(maxActive * sizeof(std::uint32_t)).value_or(compute::invalidBufferId),
    };
    const std::array<compute::BufferId, 5> toFree { bufs.x, bufs.dst, bufs.expIds, bufs.expOff, bufs.sortedSlots };
    if (std::any_of(toFree.begin(), toFree.end(), [](compute::BufferId id) noexcept { return id == compute::invalidBufferId; })) {
        releaseComputeBuffers(backend, toFree);
        return;
    }
    (void)backend.upload(bufs.expIds, std::as_bytes(std::span(idsHost)));
    for (const gguf::TensorType ty : types) {
        if (sh.isGateUp && (ty == gguf::TensorType::Q6_K)) {
            continue;
        }
        const std::size_t totalW      = nExp * sh.rows * tensorRowBytes(ty, sh.cols);
        const compute::BufferId wGate = allocFilledWeights(backend, ty, totalW);
        const compute::BufferId wUp   = sh.isGateUp ? allocFilledWeights(backend, ty, totalW) : compute::invalidBufferId;
        if (wGate != compute::invalidBufferId && (!sh.isGateUp || wUp != compute::invalidBufferId)) {
            const MoeSweepParams p { .shape = &sh, .bufs = &bufs, .type = ty, .wGate = wGate, .wUp = wUp, .idsHost = &idsHost, .targetBytes = targetBytes };
            benchMoeTypeBatch(backend, p, report);
        }
        const std::array<compute::BufferId, 2> wFree { wGate, wUp };
        releaseComputeBuffers(backend, wFree);
    }
    releaseComputeBuffers(backend, toFree);
}

/// @brief Sweeps Sparse MoE decode and CSR-grouped small-batch/prefill kernels.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target total bytes per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-05
void runMoeSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t nExp      = 256;
    constexpr std::size_t topK      = 8;
    constexpr std::size_t maxActive = 128 * topK;
    static constexpr std::array<MoeShape, 4> shapes { {
        { "pp_gu_512x2048", 512, 2048, true },
        { "pp_dn_2048x512", 2048, 512, false },
        { "tp_gu_256x2048", 256, 2048, true },
        { "tp_dn_2048x256", 2048, 256, false },
    } };
    std::vector<std::uint32_t> idsHost(maxActive);
    for (std::size_t i = 0; i < maxActive; ++i) {
        idsHost[i] = static_cast<std::uint32_t>((i * 37U + (i / topK) * 13U) % nExp);
    }
    for (const MoeShape& sh : shapes) {
        benchMoeShape(backend, sh, idsHost, targetBytes, report);
    }
}

/// @brief Benchmarks tiered `Q4_K` MoE decode (VRAM vs 50% pinned host).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Benchmark report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-05
void benchTieredMoeDecode(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t numExp   = 256;
    constexpr std::size_t topK     = 8;
    constexpr std::size_t rows     = 512;
    constexpr std::size_t cols     = 2048;
    constexpr std::size_t expBytes = rows * (cols / 256) * 144ULL;
    constexpr std::size_t halfExp  = numExp / 2;
    const compute::BufferId wVram  = allocFilledWeights(backend, gguf::TensorType::Q4_K, halfExp * expBytes);
    const compute::BufferId wHost  = backend.allocateTiered(halfExp * expBytes, compute::MemoryTier::PinnedHostZeroCopy, true).value_or(compute::invalidBufferId);
    const compute::BufferId x      = allocFilledFloats(backend, cols);
    const compute::BufferId y      = backend.allocate(topK * rows * sizeof(float)).value_or(compute::invalidBufferId);
    const compute::BufferId idsBuf = backend.allocate(topK * sizeof(std::uint32_t)).value_or(compute::invalidBufferId);
    const compute::BufferId rmBuf  = backend.allocate(numExp * sizeof(std::int32_t)).value_or(compute::invalidBufferId);
    const std::array<compute::BufferId, 6> all { wVram, wHost, x, y, idsBuf, rmBuf };
    if (std::all_of(all.begin(), all.end(), [](compute::BufferId id) noexcept { return id != compute::invalidBufferId; })) {
        std::vector<std::byte> tmp(halfExp * expBytes);
        fillDeterministicPattern(tmp);
        (void)backend.upload(wHost, tmp);
        const std::array<std::uint32_t, topK> eids { 0U, 10U, 42U, 120U, 130U, 160U, 200U, 250U };
        std::vector<std::int32_t> remap(numExp);
        for (std::size_t e = 0; e < numExp; ++e) {
            remap[e] = (e < halfExp) ? static_cast<std::int32_t>(e) : -static_cast<std::int32_t>(e - halfExp + 1);
        }
        (void)backend.upload(idsBuf, std::as_bytes(std::span(eids)));
        (void)backend.upload(rmBuf, std::as_bytes(std::span(remap)));
        const std::size_t traffic = topK * expBytes + (cols + topK * rows) * sizeof(float);
        const double us           = timeKernelBurst(backend, y, 3, itersFor(traffic, targetBytes, 5, 100), [&]() {
            return backend.moeMatVecTiered({ y, wVram, wHost, rmBuf, gguf::TensorType::Q4_K, x, idsBuf, rows, cols, topK, false }).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "ple_moe", .name = "moe_tiered_decode", .shape = "256e_50pct_Q4K", .batch = topK, .usPerIter = us, .gbps = static_cast<double>(traffic) / (us * 1e-6) / 1e9 });
        }
    }
    releaseComputeBuffers(backend, all);
}

/// @brief Benchmarks tiered `Q4_K` MoE decode and on-device PLE (`REQ-008`, `REQ-019-01`).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst in bytes.
/// @param[in,out] report Benchmark report collecting results.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-05
void runTieredPleSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    benchTieredMoeDecode(backend, targetBytes, report);
    constexpr std::size_t hc      = 4;
    constexpr std::size_t h       = 2048;
    constexpr std::size_t hcDim   = hc * h;
    constexpr std::size_t kern    = 4;
    constexpr std::size_t dil     = 3;
    constexpr std::size_t histLen = (kern - 1) * dil;
    static constexpr std::array<std::size_t, 2> batches { 1, 512 };
    for (const std::size_t batch : batches) {
        const compute::BufferId resHc  = allocFilledFloats(backend, batch * hcDim);
        const compute::BufferId key    = allocFilledFloats(backend, batch * hcDim);
        const compute::BufferId val    = allocFilledFloats(backend, batch * h);
        const compute::BufferId kn     = allocFilledFloats(backend, hcDim);
        const compute::BufferId qn     = allocFilledFloats(backend, hcDim);
        const compute::BufferId gated  = backend.allocate(batch * hcDim * sizeof(float)).value_or(compute::invalidBufferId);
        const compute::BufferId convIn = allocFilledFloats(backend, batch * hcDim);
        const compute::BufferId ring   = allocFilledFloats(backend, histLen * hcDim);
        const compute::BufferId cw     = allocFilledFloats(backend, hcDim * kern);
        const std::array<compute::BufferId, 9> all { resHc, key, val, kn, qn, gated, convIn, ring, cw };
        if (std::all_of(all.begin(), all.end(), [](compute::BufferId id) noexcept { return id != compute::invalidBufferId; })) {
            const std::size_t traffic = (batch * hcDim * 6 + hcDim * kern + histLen * hcDim) * sizeof(float);
            const double us           = timeKernelBurst(backend, resHc, 3, itersFor(traffic, targetBytes, 5, 100), [&]() {
                return backend.pleNormGate({ gated, resHc, key, val, kn, qn, hc, h, batch, 1e-6F }).has_value()
                    && backend.pleCircularConv1dAdd({ resHc, gated, convIn, ring, cw, hcDim, histLen, 0, kern, dil, batch }).has_value();
            });
            if (us > 0.0) {
                recordAndPrint(report, BenchRecord { .suite = "ple_moe", .name = "ple_on_device", .shape = "4x2048_k4d3", .batch = batch, .usPerIter = us, .gbps = static_cast<double>(traffic) / (us * 1e-6) / 1e9 });
            }
        }
        releaseComputeBuffers(backend, all);
    }
}

} // namespace herald::bench
