// REQ-007-01, REQ-008.
#include "Benchmark.hpp"

namespace herald::bench {

/// @brief Dispatches a single dense `matVec` call (`batch == 1`).
/// @param[in,out] backend Active compute backend.
/// @param[in] args Dispatch parameters.
/// @return `true` if backend dispatch succeeded.
/// @throws None (noexcept).
/// @satisfies REQ-022-03
[[nodiscard]] bool dispatchDenseVec(compute::Backend& backend, const DenseDispatchArgs& args) noexcept
{
    switch (args.type) {
    case gguf::TensorType::F32:
        return backend.matVecF32(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case gguf::TensorType::Q4_K:
        return backend.matVecQ4K(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case gguf::TensorType::Q5_K:
        return backend.matVecQ5K(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case gguf::TensorType::Q6_K:
        return backend.matVecQ6K(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case gguf::TensorType::Q8_0:
        return backend.matVecQ80(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    default:
        return false;
    }
}

/// @brief Dispatches a single dense `matMat` call (`batch > 1`).
/// @param[in,out] backend Active compute backend.
/// @param[in] args Dispatch parameters.
/// @return `true` if backend dispatch succeeded.
/// @throws None (noexcept).
/// @satisfies REQ-022-03
[[nodiscard]] bool dispatchDenseMat(compute::Backend& backend, const DenseDispatchArgs& args) noexcept
{
    switch (args.type) {
    case gguf::TensorType::F32:
        return backend.matMatF32({ args.dst, args.weights, args.input, args.rows, args.cols, args.batch }).has_value();
    case gguf::TensorType::Q4_K:
        return backend.matMatQ4K({ args.dst, args.weights, args.input, args.rows, args.cols, args.batch }).has_value();
    case gguf::TensorType::Q5_K:
        return backend.matMatQ5K({ args.dst, args.weights, args.input, args.rows, args.cols, args.batch }).has_value();
    case gguf::TensorType::Q6_K:
        return backend.matMatQ6K({ args.dst, args.weights, args.input, args.rows, args.cols, args.batch }).has_value();
    case gguf::TensorType::Q8_0:
        return backend.matMatQ80({ args.dst, args.weights, args.input, args.rows, args.cols, args.batch }).has_value();
    default:
        return false;
    }
}

/// @brief Dispatches a single dense `matVec` or `matMat` call according to `args.batch`.
/// @param[in,out] backend Active compute backend.
/// @param[in] args Dispatch parameters.
/// @return `true` if backend dispatch succeeded.
/// @throws None (noexcept).
/// @satisfies REQ-022-03
[[nodiscard]] bool dispatchDense(compute::Backend& backend, const DenseDispatchArgs& args) noexcept
{
    return (args.batch == 1) ? dispatchDenseVec(backend, args) : dispatchDenseMat(backend, args);
}

/// @brief Sweeps batch sizes for one dense shape and quantization type.
/// @param[in,out] backend Active compute backend.
/// @param[in] sh Matrix shape.
/// @param[in] ty Quantization format.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-04
void benchDenseTypeSweep(
    compute::Backend& backend,
    const MatrixShape& sh,
    gguf::TensorType ty,
    std::size_t targetBytes,
    BenchReport& report)
{
    static constexpr std::array<std::size_t, 6> batches { 1, 2, 4, 8, 32, 128 };
    const std::string shapeStr                                   = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
    const std::size_t wBytes                                     = sh.rows * tensorRowBytes(ty, sh.cols);
    const compute::BufferId x                                    = allocFilledFloats(backend, batches.back() * sh.cols, 0.1F);
    const std::expected<compute::BufferId, compute::ErrorCode> y = backend.allocate(batches.back() * sh.rows * sizeof(float));
    const compute::BufferId w                                    = allocFilledWeights(backend, ty, wBytes);
    if ((x == compute::invalidBufferId) || !y || (w == compute::invalidBufferId)) {
        const std::array<compute::BufferId, 3> toFree { x, y.value_or(compute::invalidBufferId), w };
        releaseComputeBuffers(backend, toFree);
        return;
    }
    for (const std::size_t b : batches) {
        const std::size_t iters = itersFor(wBytes, targetBytes, 3, 60);
        const DenseDispatchArgs args { .dst = *y, .weights = w, .input = x, .type = ty, .rows = sh.rows, .cols = sh.cols, .batch = b };
        const double us = timeKernelBurst(backend, *y, 2, iters, [&]() {
            return dispatchDense(backend, args);
        });
        if (us > 0.0) {
            const double sec    = us * 1e-6;
            const double gbps   = static_cast<double>(wBytes) / sec / 1e9;
            const double gflops = (2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols) * static_cast<double>(b)) / sec / 1e9;
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = std::string(typeLabel(ty)) + (b == 1 ? "_matvec" : "_matmat"), .shape = shapeStr, .batch = b, .usPerIter = us, .gbps = gbps, .gflops = gflops });
        }
    }
    const std::array<compute::BufferId, 3> toFree { w, x, *y };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Benchmarks a single decode-only `matVec` shape for `F32` or `Q8_0`.
/// @param[in,out] backend Active compute backend.
/// @param[in] sh Matrix shape.
/// @param[in] ty Quantization format (`F32` or `Q8_0`).
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-04
void benchDenseSingleDecode(
    compute::Backend& backend,
    const MatrixShape& sh,
    gguf::TensorType ty,
    std::size_t targetBytes,
    BenchReport& report)
{
    const std::size_t wBytes                                     = (ty == gguf::TensorType::F32)
        ? (sh.rows * sh.cols * sizeof(float))
        : (sh.rows * tensorRowBytes(ty, sh.cols));
    const compute::BufferId w                                    = allocFilledWeights(backend, ty, wBytes);
    const compute::BufferId x                                    = allocFilledFloats(backend, sh.cols, 0.1F);
    const std::expected<compute::BufferId, compute::ErrorCode> y = backend.allocate(sh.rows * sizeof(float));
    if ((w == compute::invalidBufferId) || (x == compute::invalidBufferId) || !y) {
        const std::array<compute::BufferId, 3> toFree { w, x, y.value_or(compute::invalidBufferId) };
        releaseComputeBuffers(backend, toFree);
        return;
    }
    const std::size_t maxIters = (sh.rows > 100000) ? 20U : 120U;
    const std::size_t minIters = (sh.rows > 100000) ? 3U : 10U;
    const std::size_t iters    = itersFor(wBytes, (sh.rows > 100000) ? (targetBytes * 2) : targetBytes, minIters, maxIters);

    const DenseDispatchArgs args { .dst = *y, .weights = w, .input = x, .type = ty, .rows = sh.rows, .cols = sh.cols, .batch = 1 };

    const double us = timeKernelBurst(backend, *y, (sh.rows > 100000) ? 2U : 4U, iters, [&]() {
        return dispatchDenseVec(backend, args);
    });
    if (us > 0.0) {
        const double sec           = us * 1e-6;
        const double gbps          = static_cast<double>(wBytes) / sec / 1e9;
        const double gflops        = (2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols)) / sec / 1e9;
        const std::string shapeStr = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
        recordAndPrint(report, BenchRecord { .suite = "dense", .name = std::string(typeLabel(ty)) + "_matvec", .shape = shapeStr, .batch = 1, .usPerIter = us, .gbps = gbps, .gflops = gflops });
    }
    const std::array<compute::BufferId, 3> toFree { w, x, *y };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Benchmarks `fusedSwiGluQ80` (`512x2048`).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-04
void benchFusedSwiGluQ80(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t rows                                   = 512;
    constexpr std::size_t cols                                   = 2048;
    const std::size_t wBytes                                     = rows * tensorRowBytes(gguf::TensorType::Q8_0, cols);
    const compute::BufferId wg                                   = allocFilledWeights(backend, gguf::TensorType::Q8_0, wBytes);
    const compute::BufferId wu                                   = allocFilledWeights(backend, gguf::TensorType::Q8_0, wBytes);
    const compute::BufferId x                                    = allocFilledFloats(backend, cols, 0.1F);
    const std::expected<compute::BufferId, compute::ErrorCode> y = backend.allocate(rows * sizeof(float));
    if ((wg != compute::invalidBufferId) && (wu != compute::invalidBufferId) && (x != compute::invalidBufferId) && y.has_value()) {
        const std::size_t iters = itersFor(wBytes * 2, targetBytes, 10, 120);
        const double us         = timeKernelBurst(backend, *y, 4, iters, [&]() {
            return backend.fusedSwiGluQ80({ *y, wg, wu, x, rows, cols }).has_value();
        });
        if (us > 0.0) {
            const double sec    = us * 1e-6;
            const double gbps   = static_cast<double>(wBytes * 2) / sec / 1e9;
            const double gflops = (4.0 * static_cast<double>(rows) * static_cast<double>(cols)) / sec / 1e9;
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "Q8_0_fused_swiglu", .shape = "512x2048", .batch = 1, .usPerIter = us, .gbps = gbps, .gflops = gflops });
        }
    }
    const std::array<compute::BufferId, 4> toFree { wg, wu, x, y.value_or(compute::invalidBufferId) };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Benchmarks Qwen4 Hyper-Connection Q8_0 up-combine, MoE router, HC norm, and argmax.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-04
void benchDenseWave2Ops(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t hc                                       = 4;
    constexpr std::size_t hidden                                   = 2048;
    constexpr std::size_t loDim                                    = 256;
    const std::size_t upBytes                                      = hc * hidden * tensorRowBytes(gguf::TensorType::Q8_0, loDim);
    const compute::BufferId resHc                                  = allocFilledFloats(backend, hc * hidden, 0.1F);
    const compute::BufferId loInj                                  = allocFilledFloats(backend, loDim + hc, 0.1F);
    const compute::BufferId upW                                    = allocFilledWeights(backend, gguf::TensorType::Q8_0, upBytes);
    const std::expected<compute::BufferId, compute::ErrorCode> dst = backend.allocate(hidden * sizeof(float));
    if ((resHc != compute::invalidBufferId) && (loInj != compute::invalidBufferId) && (upW != compute::invalidBufferId) && dst.has_value()) {
        const double us = timeKernelBurst(backend, *dst, 4, itersFor(upBytes, targetBytes, 10, 120), [&]() {
            return backend.hcUpCombineQ80({ *dst, resHc, upW, loInj, hc, hidden, loDim, 1 }).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "hc_up_combine_q8_0", .shape = "4x2048x256", .batch = 1, .usPerIter = us, .gbps = static_cast<double>(upBytes) / (us * 1e-6) / 1e9 });
        }
    }
    const std::array<compute::BufferId, 4> hcFree { resHc, loInj, upW, dst.value_or(compute::invalidBufferId) };
    releaseComputeBuffers(backend, hcFree);

    constexpr std::size_t nExp                                      = 256;
    constexpr std::size_t topK                                      = 8;
    const compute::BufferId rLogits                                 = allocFilledFloats(backend, nExp, 1.0F);
    const std::expected<compute::BufferId, compute::ErrorCode> rIds = backend.allocate(topK * sizeof(std::uint32_t));
    const std::expected<compute::BufferId, compute::ErrorCode> rWs  = backend.allocate(topK * sizeof(float));
    if ((rLogits != compute::invalidBufferId) && rIds.has_value() && rWs.has_value()) {
        const double us = timeKernelBurst(backend, *rWs, 8, 200, [&]() {
            return backend.moeTopKRouter({ *rIds, *rWs, rLogits, nExp, topK, 1 }).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "moe_topk_router", .shape = "256->8", .batch = 1, .usPerIter = us });
        }
    }
    const std::array<compute::BufferId, 3> rFree { rLogits, rIds.value_or(compute::invalidBufferId), rWs.value_or(compute::invalidBufferId) };
    releaseComputeBuffers(backend, rFree);
}

/// @brief Benchmarks `hcResidualInjectAndNorm` and vocabulary `argmax`.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-07
void benchDenseNormAndArgmax(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t hc                                           = 4;
    constexpr std::size_t hidden                                       = 2048;
    constexpr std::size_t loDim                                        = 256;
    const compute::BufferId resHc                                      = allocFilledFloats(backend, hc * hidden, 0.05F);
    const std::expected<compute::BufferId, compute::ErrorCode> normOut = backend.allocate(hc * hidden * sizeof(float));
    const compute::BufferId blkOut                                     = allocFilledFloats(backend, hidden, 0.05F);
    const compute::BufferId loInj                                      = allocFilledFloats(backend, loDim + hc, 0.05F);
    const compute::BufferId nw                                         = allocFilledFloats(backend, hc * hidden, 0.5F);
    if ((resHc != compute::invalidBufferId) && normOut.has_value() && (blkOut != compute::invalidBufferId) && (loInj != compute::invalidBufferId) && (nw != compute::invalidBufferId)) {
        const std::size_t bytes = (hc * hidden * 3 + hidden) * sizeof(float);
        const double us         = timeKernelBurst(backend, *normOut, 8, 200, [&]() {
            return backend.hcResidualInjectAndNorm({ *normOut, *normOut, blkOut, loInj, nw, loDim, hc, hidden, false, 1e-6F, hc, 1 }).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "hc_inj_and_norm", .shape = "4x2048", .batch = 1, .usPerIter = us, .gbps = static_cast<double>(bytes) / (us * 1e-6) / 1e9 });
        }
    }
    const std::array<compute::BufferId, 5> nFree { resHc, normOut.value_or(compute::invalidBufferId), blkOut, loInj, nw };
    releaseComputeBuffers(backend, nFree);

    constexpr std::size_t vocab                                       = 248320;
    const compute::BufferId logits                                    = allocFilledFloats(backend, vocab, 0.25F);
    const std::expected<compute::BufferId, compute::ErrorCode> outVal = backend.allocate(sizeof(float));
    const std::expected<compute::BufferId, compute::ErrorCode> outIdx = backend.allocate(sizeof(std::uint32_t));
    if ((logits != compute::invalidBufferId) && outVal.has_value() && outIdx.has_value()) {
        const std::size_t bytes = vocab * sizeof(float);
        const double us         = timeKernelBurst(backend, *outIdx, 4, itersFor(bytes, targetBytes, 10, 120), [&]() {
            return backend.argmax(*outVal, *outIdx, logits, vocab).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "argmax", .shape = "248320", .batch = 1, .usPerIter = us, .gbps = static_cast<double>(bytes) / (us * 1e-6) / 1e9 });
        }
    }
    const std::array<compute::BufferId, 3> aFree { logits, outVal.value_or(compute::invalidBufferId), outIdx.value_or(compute::invalidBufferId) };
    releaseComputeBuffers(backend, aFree);
}

/// @brief Sweeps dense quantized GEMV/GEMM kernels across representative LLM shapes and batch sizes.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target total bytes per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-04
void runDenseSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    static constexpr std::array<MatrixShape, 3> shapes { { { 4096, 2048 }, { 8192, 2048 }, { 32768, 2048 } } };
    static constexpr std::array<gguf::TensorType, 4> types {
        gguf::TensorType::Q4_K, gguf::TensorType::Q5_K, gguf::TensorType::Q6_K, gguf::TensorType::Q8_0
    };
    for (const MatrixShape& sh : shapes) {
        for (const gguf::TensorType ty : types) {
            benchDenseTypeSweep(backend, sh, ty, targetBytes, report);
        }
    }
    static constexpr std::array<MatrixShape, 8> q8DecodeShapes { {
        { 260, 8192 },
        { 8192, 256 },
        { 512, 2048 },
        { 2048, 512 },
        { 64, 2048 },
        { 2048, 4096 },
        { 12288, 2048 },
        { 248320, 2048 },
    } };
    for (const MatrixShape& sh : q8DecodeShapes) {
        benchDenseSingleDecode(backend, sh, gguf::TensorType::Q8_0, targetBytes, report);
    }
    benchFusedSwiGluQ80(backend, targetBytes, report);
    benchDenseSingleDecode(backend, MatrixShape { 256, 2048 }, gguf::TensorType::F32, targetBytes, report);
    benchDenseSingleDecode(backend, MatrixShape { 1, 2048 }, gguf::TensorType::F32, targetBytes, report);
    benchDenseWave2Ops(backend, targetBytes, report);
    benchDenseNormAndArgmax(backend, targetBytes, report);
}

/// @brief Benchmarks a single native `F16` GEMV/GEMM shape.
/// @param[in,out] backend Active compute backend.
/// @param[in] sh Matrix shape.
/// @param[in] batch Batch size.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Benchmark report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-04
void benchF16Shape(
    compute::Backend& backend,
    const MatrixShape& sh,
    std::size_t batch,
    std::size_t targetBytes,
    BenchReport& report)
{
    const std::size_t wBytes  = sh.rows * sh.cols * sizeof(std::uint16_t);
    const compute::BufferId w = allocFilledWeights(backend, gguf::TensorType::F16, wBytes);
    const compute::BufferId x = allocFilledFloats(backend, batch * sh.cols);
    const compute::BufferId y = backend.allocate(batch * sh.rows * sizeof(float)).value_or(compute::invalidBufferId);
    const std::array<compute::BufferId, 3> all { w, x, y };
    if (w != compute::invalidBufferId && x != compute::invalidBufferId && y != compute::invalidBufferId) {
        const std::size_t traffic = wBytes + (batch * (sh.cols + sh.rows) * sizeof(float));
        const double flops        = 2.0 * static_cast<double>(batch) * static_cast<double>(sh.rows) * static_cast<double>(sh.cols);
        const double us           = timeKernelBurst(backend, y, 3, itersFor(traffic, targetBytes, 5, 200), [&]() {
            return (batch == 1)
                ? backend.matVecF16(y, w, x, sh.rows, sh.cols).has_value()
                : backend.matMatF16({ y, w, x, sh.rows, sh.cols, batch }).has_value();
        });
        if (us > 0.0) {
            const double sec        = us * 1e-6;
            const double gbps       = static_cast<double>(traffic) / sec / 1e9;
            const std::string label = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
            recordAndPrint(report, BenchRecord { .suite = "f16hc", .name = (batch == 1 ? "matvec_f16" : "matmat_f16"), .shape = label, .batch = batch, .usPerIter = us, .gbps = gbps, .gflops = flops / sec / 1e9 });
        }
    }
    releaseComputeBuffers(backend, all);
}

/// @brief Benchmarks native `F16` GEMV/GEMM and fused `hcUpCombine` on Qwen4-35B-A3B shapes (`REQ-008`, `REQ-019-01`).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst in bytes.
/// @param[in,out] report Benchmark report collecting results.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-04
void runF16HcSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    benchF16Shape(backend, MatrixShape { 2048, 2048 }, 1, targetBytes, report);
    benchF16Shape(backend, MatrixShape { 2048, 2048 }, 512, targetBytes, report);
    benchF16Shape(backend, MatrixShape { 8192, 2048 }, 512, targetBytes, report);

    constexpr std::size_t hcCount   = 4;
    constexpr std::size_t hiddenDim = 2048;
    constexpr std::size_t loDim     = 32;
    constexpr std::size_t loStride  = 36;
    static constexpr std::array<std::size_t, 2> batches { 1, 512 };
    for (const std::size_t batch : batches) {
        const std::size_t wBytes    = hcCount * hiddenDim * loDim * sizeof(std::uint16_t);
        const compute::BufferId w   = allocFilledWeights(backend, gguf::TensorType::F16, wBytes);
        const compute::BufferId rh  = allocFilledFloats(backend, batch * hcCount * hiddenDim);
        const compute::BufferId lo  = allocFilledFloats(backend, batch * loStride);
        const compute::BufferId dst = backend.allocate(batch * hiddenDim * sizeof(float)).value_or(compute::invalidBufferId);
        const std::array<compute::BufferId, 4> all { w, rh, lo, dst };
        if (w != compute::invalidBufferId && rh != compute::invalidBufferId && lo != compute::invalidBufferId && dst != compute::invalidBufferId) {
            const std::size_t traffic = wBytes + (batch * (hcCount + 1) * hiddenDim + batch * loDim) * sizeof(float);
            const double flops        = 2.0 * static_cast<double>(batch) * static_cast<double>(hcCount) * static_cast<double>(hiddenDim) * static_cast<double>(loDim);
            const double us           = timeKernelBurst(backend, dst, 3, itersFor(traffic, targetBytes, 5, 200), [&]() {
                return backend.hcUpCombine({ dst, rh, w, lo, hcCount, hiddenDim, loDim, loStride, batch }).has_value();
            });
            if (us > 0.0) {
                const double sec = us * 1e-6;
                recordAndPrint(report, BenchRecord { .suite = "f16hc", .name = "hc_up_combine", .shape = "4x2048x32", .batch = batch, .usPerIter = us, .gbps = static_cast<double>(traffic) / sec / 1e9, .gflops = flops / sec / 1e9 });
            }
        }
        releaseComputeBuffers(backend, all);
    }
}

} // namespace herald::bench
