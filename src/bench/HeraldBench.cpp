// REQ-007-01, REQ-008.
#include "compute/Backend.hpp"
#include "compute/CpuBackend.hpp"
#include "gguf/Quant.hpp"
#include "opencl/OpenCLBackend.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

/// @brief Standalone HAL-level roofline microbenchmark over `Compute::Backend` (`REQ-007-01`, `REQ-008`).
namespace {

using SteadyClock = std::chrono::steady_clock;

/// @brief Requested compute backend selection mode.
enum class BackendMode : std::uint8_t {
    Auto, ///< Prefer OpenCL, falling back to CPU.
    OpenCL, ///< Require OpenCL backend.
    Cpu ///< Force CPU reference backend.
};

/// @brief Parsed command-line options for `herald_bench`.
struct BenchOptions {
    BackendMode backendMode { BackendMode::Auto }; ///< Backend selection mode.
    Compute::KernelProfile kernelProfile { Compute::KernelProfile::Auto }; ///< Kernel hierarchy mode.
    std::string profileOverride { }; ///< Optional explicit profile override string.
    std::size_t deviceIndex { 0 }; ///< OpenCL device index.
    std::size_t targetMib { 256 }; ///< Target bytes read per timed burst.
    std::string suite { "all" }; ///< Suite filter (`all|bw|dense|moe|attn|deltanet|pcie`).
    std::optional<std::string> jsonPath { }; ///< Optional JSON output file path.
    bool showHelp { false }; ///< Print usage and exit cleanly when `true`.
};

/// @brief Single recorded microbenchmark measurement row.
struct BenchRecord {
    std::string suite { }; ///< Benchmark suite name.
    std::string name { }; ///< Kernel or operation label.
    std::string shape { }; ///< Shape description string.
    std::size_t batch { 1 }; ///< Active batch size.
    double usPerIter { 0.0 }; ///< Average microseconds per iteration.
    double gbps { 0.0 }; ///< Effective bandwidth in GB/s (`1e9` bytes/s).
    double pctBwMax { 0.0 }; ///< Fraction of measured `bw_max` (0..100+).
    double gflops { 0.0 }; ///< Achieved GFLOP/s (when applicable).
};

/// @brief Collection of all benchmark results and host metadata.
struct BenchReport {
    std::string backendName { }; ///< Active backend name.
    std::string deviceName { }; ///< Active device name.
    std::string kernelProfile { }; ///< Active kernel profile name.
    double bwMaxCopyGbps { 0.0 }; ///< Measured `copyBuffer` DRAM floor (GB/s).
    double bwMaxAddGbps { 0.0 }; ///< Measured `add` DRAM floor (GB/s).
    double bwMaxGbps { 0.0 }; ///< Peak measured DRAM floor (`max(copy, add)`).
    std::vector<BenchRecord> records; ///< All timed rows.
};

/// @brief Prints CLI usage for `herald_bench`.
/// @throws None.
void printUsage()
{
    std::cout << "Usage: herald_bench [--backend auto|opencl|cpu] "
                 "[--kernel-profile auto|generic|x86_64/generic|amd/zen3|amd/gfx1200] "
                 "[--device <idx>] [--target-mib <N>] "
                 "[--suite all|bw|dense|moe|attn|deltanet|pcie] [--json <path>]\n";
}

/// @brief Parses CLI arguments into `BenchOptions`.
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return Parsed `BenchOptions`, or `std::nullopt` on invalid flag/value.
/// @throws std::bad_alloc if string copies fail.
[[nodiscard]] std::optional<BenchOptions> parseArgs(int argc, char* argv[])
{
    BenchOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            opts.showHelp = true;
            return opts;
        }
        if (arg == "--backend" && i + 1 < argc) {
            const std::string_view mode(argv[++i]);
            if (mode == "auto")
                opts.backendMode = BackendMode::Auto;
            else if (mode == "opencl")
                opts.backendMode = BackendMode::OpenCL;
            else if (mode == "cpu")
                opts.backendMode = BackendMode::Cpu;
            else
                return std::nullopt;
        } else if (arg == "--kernel-profile" && i + 1 < argc) {
            const std::string_view prof(argv[++i]);
            if (prof == "auto") {
                opts.kernelProfile = Compute::KernelProfile::Auto;
                opts.profileOverride.clear();
            } else if (prof == "generic") {
                opts.kernelProfile = Compute::KernelProfile::Generic;
                opts.profileOverride = "generic";
            } else if (prof == "x86_64/generic" || prof == "amd/zen3" || prof == "amd/gfx1200") {
                opts.kernelProfile = Compute::KernelProfile::Auto;
                opts.profileOverride = std::string(prof);
            } else {
                return std::nullopt;
            }
        } else if (arg == "--device" && i + 1 < argc) {
            const std::string_view s(argv[++i]);
            std::size_t val = 0;
            const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
            if (ec != std::errc { } || ptr != s.data() + s.size())
                return std::nullopt;
            opts.deviceIndex = val;
        } else if (arg == "--target-mib" && i + 1 < argc) {
            const std::string_view s(argv[++i]);
            std::size_t val = 0;
            const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
            if (ec != std::errc { } || ptr != s.data() + s.size() || val == 0)
                return std::nullopt;
            opts.targetMib = val;
        } else if (arg == "--suite" && i + 1 < argc) {
            opts.suite = argv[++i];
        } else if (arg == "--json" && i + 1 < argc) {
            opts.jsonPath = argv[++i];
        } else {
            return std::nullopt;
        }
    }
    return opts;
}

/// @brief Computes byte size of a quantized block row (`cols` elements).
/// @param[in] type Tensor quantization type.
/// @param[in] cols Inner dimension.
/// @return Row byte size, or `0` if unsupported.
/// @throws None (noexcept).
[[nodiscard]] std::size_t tensorRowBytes(Gguf::TensorType type, std::size_t cols) noexcept
{
    const auto sz = Gguf::computeTensorByteSize(type, std::array<std::uint64_t, 1> { cols });
    return sz.value_or(0);
}

/// @brief Returns a short display label for `Gguf::TensorType`.
/// @param[in] type Quantization type.
/// @return Static string view.
/// @throws None (noexcept).
[[nodiscard]] std::string_view typeLabel(Gguf::TensorType type) noexcept
{
    switch (type) {
    case Gguf::TensorType::F32:
        return "F32";
    case Gguf::TensorType::F16:
        return "F16";
    case Gguf::TensorType::BF16:
        return "BF16";
    case Gguf::TensorType::Q4_0:
        return "Q4_0";
    case Gguf::TensorType::Q4_1:
        return "Q4_1";
    case Gguf::TensorType::Q5_0:
        return "Q5_0";
    case Gguf::TensorType::Q5_1:
        return "Q5_1";
    case Gguf::TensorType::Q8_0:
        return "Q8_0";
    case Gguf::TensorType::Q8_1:
        return "Q8_1";
    case Gguf::TensorType::Q2_K:
        return "Q2_K";
    case Gguf::TensorType::Q3_K:
        return "Q3_K";
    case Gguf::TensorType::Q4_K:
        return "Q4_K";
    case Gguf::TensorType::Q5_K:
        return "Q5_K";
    case Gguf::TensorType::Q6_K:
        return "Q6_K";
    case Gguf::TensorType::Q8_K:
        return "Q8_K";
    case Gguf::TensorType::IQ4_NL:
        return "IQ4_NL";
    case Gguf::TensorType::IQ4_XS:
        return "IQ4_XS";
    }
    return "UNKNOWN";
}

/// @brief Checks whether `targetSuite` is selected by `filter`.
/// @param[in] filter Comma-separated suite filter or `"all"`.
/// @param[in] targetSuite Suite identifier to test.
/// @return `true` when selected.
/// @throws None (noexcept).
[[nodiscard]] bool suiteEnabled(std::string_view filter, std::string_view targetSuite) noexcept
{
    if (filter == "all")
        return true;
    std::size_t pos = 0;
    while (pos <= filter.size()) {
        const std::size_t comma = filter.find(',', pos);
        const std::string_view tok = (comma == std::string_view::npos)
            ? filter.substr(pos)
            : filter.substr(pos, comma - pos);
        if (tok == targetSuite)
            return true;
        if (comma == std::string_view::npos)
            break;
        pos = comma + 1;
    }
    return false;
}

/// @brief Chooses an iteration count that reads roughly `targetBytes` per burst.
/// @param[in] bytesPerIter Bytes transferred per iteration.
/// @param[in] targetBytes Target total bytes per burst.
/// @param[in] minIters Minimum iteration count.
/// @param[in] maxIters Maximum iteration count.
/// @return Clamped iteration count.
/// @throws None (noexcept).
[[nodiscard]] std::size_t itersFor(std::size_t bytesPerIter, std::size_t targetBytes, std::size_t minIters = 3, std::size_t maxIters = 200) noexcept
{
    if (bytesPerIter == 0)
        return minIters;
    return std::clamp<std::size_t>(targetBytes / bytesPerIter, minIters, maxIters);
}

/// @brief Fills a host byte vector with a deterministic non-zero pattern valid for float/quant data.
/// @param[in,out] bytes Destination byte buffer.
/// @throws None (noexcept).
void fillDeterministicPattern(std::vector<std::byte>& bytes) noexcept
{
    // Fill with small positive FP16-friendly bytes so super-block scales remain finite and non-NaN.
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::byte>(0x24U + (i % 7U));
}

/// @brief Uploads a deterministic float vector of length `count` to `backend`.
/// @param[in,out] backend Active compute backend.
/// @param[in] count Number of floats.
/// @param[in] scale Value amplitude.
/// @return Allocated `BufferId` on success, or `invalidBufferId` on error.
/// @throws std::bad_alloc if host staging allocation fails.
[[nodiscard]] Compute::BufferId allocFilledFloats(Compute::Backend& backend, std::size_t count, float scale = 0.1F)
{
    std::vector<float> host(count);
    for (std::size_t i = 0; i < count; ++i)
        host[i] = scale * std::sin(static_cast<float>(i % 1021U) * 0.031F + 0.17F);
    auto id = backend.allocate(count * sizeof(float));
    if (!id)
        return Compute::invalidBufferId;
    if (!backend.upload(*id, std::as_bytes(std::span(host)))) {
        (void)backend.free(*id);
        return Compute::invalidBufferId;
    }
    return *id;
}

/// @brief Allocates and uploads a valid synthetic quantized weight buffer.
/// @param[in,out] backend Active compute backend.
/// @param[in] type Quantization type.
/// @param[in] totalBytes Total encoded byte count.
/// @return Allocated `BufferId` on success, or `invalidBufferId` on error.
/// @throws std::bad_alloc if host staging allocation fails.
[[nodiscard]] Compute::BufferId allocFilledWeights(Compute::Backend& backend, Gguf::TensorType type, std::size_t totalBytes)
{
    std::vector<std::byte> host(totalBytes);
    if (type == Gguf::TensorType::F32) {
        auto* fp = reinterpret_cast<float*>(host.data());
        const std::size_t n = totalBytes / sizeof(float);
        for (std::size_t i = 0; i < n; ++i)
            fp[i] = 0.02F * std::cos(static_cast<float>(i % 997U) * 0.019F);
    } else {
        fillDeterministicPattern(host);
    }
    auto id = backend.allocate(totalBytes);
    if (!id)
        return Compute::invalidBufferId;
    if (!backend.upload(*id, host)) {
        (void)backend.free(*id);
        return Compute::invalidBufferId;
    }
    return *id;
}

/// @brief Times `iters` back-to-back device enqueues synced with a single 4-byte readback.
/// @tparam Fn Callable returning `bool` (`true` on enqueue success).
/// @param[in,out] backend Active compute backend.
/// @param[in] syncBuf Buffer downloaded (4 bytes) to synchronize the command queue.
/// @param[in] warmupIters Discarded warm-up iterations to ramp GPU clocks.
/// @param[in] timedIters Measured iterations.
/// @param[in] fn Operation callback invoked once per iteration.
/// @return Average microseconds per timed iteration, or `-1.0` on error.
/// @throws None (assumes `fn` does not throw).
template <typename Fn>
[[nodiscard]] double timeKernelBurst(
    Compute::Backend& backend,
    Compute::BufferId syncBuf,
    std::size_t warmupIters,
    std::size_t timedIters,
    Fn&& fn) noexcept
{
    std::array<std::byte, 4> sink { };
    for (std::size_t i = 0; i < warmupIters; ++i) {
        if (!fn())
            return -1.0;
    }
    if (!backend.flush() || !backend.download(syncBuf, sink))
        return -1.0;

    const auto t0 = SteadyClock::now();
    for (std::size_t i = 0; i < timedIters; ++i) {
        if (!fn())
            return -1.0;
    }
    if (!backend.flush() || !backend.download(syncBuf, sink))
        return -1.0;
    const auto t1 = SteadyClock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return us / static_cast<double>(timedIters);
}

/// @brief Prints a formatted benchmark row and appends it to `report`.
/// @param[in,out] report Benchmark report accumulator.
/// @param[in] rec Measurement row (`pctBwMax` filled automatically from `report.bwMaxGbps`).
/// @throws std::bad_alloc if vector push fails.
void recordAndPrint(BenchReport& report, BenchRecord rec)
{
    if (report.bwMaxGbps > 0.0 && rec.gbps > 0.0)
        rec.pctBwMax = (rec.gbps / report.bwMaxGbps) * 100.0;
    std::cout << std::left << std::setw(10) << rec.suite
              << std::setw(26) << rec.name
              << std::setw(22) << rec.shape
              << std::right << std::setw(5) << rec.batch
              << std::setw(11) << std::fixed << std::setprecision(1) << rec.usPerIter << " us"
              << std::setw(10) << std::fixed << std::setprecision(1) << rec.gbps << " GB/s"
              << std::setw(7) << std::fixed << std::setprecision(1) << rec.pctBwMax << "%"
              << std::setw(10) << std::fixed << std::setprecision(1) << rec.gflops << " GF/s\n";
    report.records.push_back(std::move(rec));
}

/// @brief Measures the DRAM memory bandwidth floor (`copyBuffer` and `add` over 64 MiB).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target total bytes per burst.
/// @param[in,out] report Report accumulator receiving `bwMaxGbps`.
/// @throws std::bad_alloc if staging allocation fails.
void runBandwidthSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t bufBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr std::size_t elems = bufBytes / sizeof(float);
    auto a = allocFilledFloats(backend, elems, 0.25F);
    auto b = allocFilledFloats(backend, elems, 0.5F);
    auto c = backend.allocate(bufBytes);
    if (a == Compute::invalidBufferId || b == Compute::invalidBufferId || !c) {
        std::cerr << "bw suite: allocation failed\n";
        return;
    }

    const std::size_t copyIters = itersFor(bufBytes * 2, targetBytes * 4, 4, 64);
    const double copyUs = timeKernelBurst(backend, *c, 2, copyIters, [&]() {
        return backend.copyBuffer(*c, a, bufBytes).has_value();
    });
    if (copyUs > 0.0) {
        report.bwMaxCopyGbps = (static_cast<double>(bufBytes * 2) / (copyUs * 1e-6)) / 1e9;
        recordAndPrint(report, BenchRecord { .suite = "bw", .name = "copyBuffer", .shape = "64MiB", .batch = 1, .usPerIter = copyUs, .gbps = report.bwMaxCopyGbps });
    }

    const std::size_t addIters = itersFor(bufBytes * 3, targetBytes * 4, 4, 64);
    const double addUs = timeKernelBurst(backend, *c, 2, addIters, [&]() {
        return backend.add(*c, a, b, elems).has_value();
    });
    if (addUs > 0.0) {
        report.bwMaxAddGbps = (static_cast<double>(bufBytes * 3) / (addUs * 1e-6)) / 1e9;
        recordAndPrint(report, BenchRecord { .suite = "bw", .name = "add", .shape = "64MiB", .batch = 1, .usPerIter = addUs, .gbps = report.bwMaxAddGbps });
    }

    report.bwMaxGbps = std::max(report.bwMaxCopyGbps, report.bwMaxAddGbps);
    (void)backend.free(a);
    (void)backend.free(b);
    (void)backend.free(*c);
}

/// @brief Dispatches a single dense `matVec` or `matMat` call according to `type` and `batch`.
/// @param[in,out] backend Active compute backend.
/// @param[out] dst Output buffer.
/// @param[in] weights Weight buffer.
/// @param[in] input Input buffer.
/// @param[in] type Quantization format.
/// @param[in] rows Output row count.
/// @param[in] cols Input column count.
/// @param[in] batch Batch size.
/// @return `true` if backend dispatch succeeded.
/// @throws None (noexcept).
[[nodiscard]] bool dispatchDense(
    Compute::Backend& backend,
    Compute::BufferId dst,
    Compute::BufferId weights,
    Compute::BufferId input,
    Gguf::TensorType type,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (batch == 1) {
        switch (type) {
        case Gguf::TensorType::F32:
            return backend.matVecF32(dst, weights, input, rows, cols).has_value();
        case Gguf::TensorType::Q4_K:
            return backend.matVecQ4K(dst, weights, input, rows, cols).has_value();
        case Gguf::TensorType::Q5_K:
            return backend.matVecQ5K(dst, weights, input, rows, cols).has_value();
        case Gguf::TensorType::Q6_K:
            return backend.matVecQ6K(dst, weights, input, rows, cols).has_value();
        case Gguf::TensorType::Q8_0:
            return backend.matVecQ80(dst, weights, input, rows, cols).has_value();
        case Gguf::TensorType::F16:
        case Gguf::TensorType::BF16:
        case Gguf::TensorType::Q4_0:
        case Gguf::TensorType::Q4_1:
        case Gguf::TensorType::Q5_0:
        case Gguf::TensorType::Q5_1:
        case Gguf::TensorType::Q8_1:
        case Gguf::TensorType::Q2_K:
        case Gguf::TensorType::Q3_K:
        case Gguf::TensorType::Q8_K:
        case Gguf::TensorType::IQ4_NL:
        case Gguf::TensorType::IQ4_XS:
            return false;
        }
        return false;
    }
    switch (type) {
    case Gguf::TensorType::F32:
        return backend.matMatF32(dst, weights, input, rows, cols, batch).has_value();
    case Gguf::TensorType::Q4_K:
        return backend.matMatQ4K(dst, weights, input, rows, cols, batch).has_value();
    case Gguf::TensorType::Q5_K:
        return backend.matMatQ5K(dst, weights, input, rows, cols, batch).has_value();
    case Gguf::TensorType::Q6_K:
        return backend.matMatQ6K(dst, weights, input, rows, cols, batch).has_value();
    case Gguf::TensorType::Q8_0:
        return backend.matMatQ80(dst, weights, input, rows, cols, batch).has_value();
    case Gguf::TensorType::F16:
    case Gguf::TensorType::BF16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
    case Gguf::TensorType::IQ4_XS:
        return false;
    }
    return false;
}

/// @brief Sweeps dense quantized GEMV/GEMM kernels across representative LLM shapes and batch sizes.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target total bytes per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
void runDenseSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    struct Shape {
        std::size_t rows;
        std::size_t cols;
    };
    const std::array<Shape, 3> shapes { {
        { 4096, 2048 },
        { 8192, 2048 },
        { 32768, 2048 },
    } };
    const std::array<Gguf::TensorType, 4> types {
        Gguf::TensorType::Q4_K,
        Gguf::TensorType::Q5_K,
        Gguf::TensorType::Q6_K,
        Gguf::TensorType::Q8_0
    };
    const std::array<std::size_t, 6> batches { 1, 2, 4, 8, 32, 128 };
    const std::size_t maxBatch = batches.back();

    for (const auto& sh : shapes) {
        const std::string shapeStr = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
        auto x = allocFilledFloats(backend, maxBatch * sh.cols, 0.1F);
        auto y = backend.allocate(maxBatch * sh.rows * sizeof(float));
        if (x == Compute::invalidBufferId || !y)
            continue;
        for (const auto ty : types) {
            const std::size_t wBytes = sh.rows * tensorRowBytes(ty, sh.cols);
            auto w = allocFilledWeights(backend, ty, wBytes);
            if (w == Compute::invalidBufferId)
                continue;
            for (const std::size_t b : batches) {
                const std::size_t iters = itersFor(wBytes, targetBytes, 3, 60);
                const double us = timeKernelBurst(backend, *y, 2, iters, [&]() {
                    return dispatchDense(backend, *y, w, x, ty, sh.rows, sh.cols, b);
                });
                if (us > 0.0) {
                    const double sec = us * 1e-6;
                    const double gbps = static_cast<double>(wBytes) / sec / 1e9;
                    const double gflops = (2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols) * static_cast<double>(b)) / sec / 1e9;
                    recordAndPrint(report, BenchRecord { .suite = "dense", .name = std::string(typeLabel(ty)) + (b == 1 ? "_matvec" : "_matmat"), .shape = shapeStr, .batch = b, .usPerIter = us, .gbps = gbps, .gflops = gflops });
                }
            }
            (void)backend.free(w);
        }
        (void)backend.free(x);
        (void)backend.free(*y);
    }

    // Qwen4-35B-A3B Wave 1 decode shapes: Q8_0 split-K/packed4, fusedSwiGluQ80, and F32 router/gate.
    const std::array<Shape, 7> q8DecodeShapes { {
        { 260, 8192 },
        { 8192, 256 },
        { 512, 2048 },
        { 2048, 512 },
        { 64, 2048 },
        { 2048, 4096 },
        { 12288, 2048 },
    } };
    for (const auto& sh : q8DecodeShapes) {
        const std::string shapeStr = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
        const std::size_t wBytes = sh.rows * tensorRowBytes(Gguf::TensorType::Q8_0, sh.cols);
        auto w = allocFilledWeights(backend, Gguf::TensorType::Q8_0, wBytes);
        auto x = allocFilledFloats(backend, sh.cols, 0.1F);
        auto y = backend.allocate(sh.rows * sizeof(float));
        if (w == Compute::invalidBufferId || x == Compute::invalidBufferId || !y)
            continue;
        const std::size_t iters = itersFor(wBytes, targetBytes, 10, 120);
        const double us = timeKernelBurst(backend, *y, 4, iters, [&]() {
            return backend.matVecQ80(*y, w, x, sh.rows, sh.cols).has_value();
        });
        if (us > 0.0) {
            const double sec = us * 1e-6;
            const double gbps = static_cast<double>(wBytes) / sec / 1e9;
            const double gflops = (2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols)) / sec / 1e9;
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "Q8_0_matvec", .shape = shapeStr, .batch = 1, .usPerIter = us, .gbps = gbps, .gflops = gflops });
        }
        (void)backend.free(w);
        (void)backend.free(x);
        (void)backend.free(*y);
    }
    {
        const std::size_t rows = 512;
        const std::size_t cols = 2048;
        const std::size_t wBytes = rows * tensorRowBytes(Gguf::TensorType::Q8_0, cols);
        auto wg = allocFilledWeights(backend, Gguf::TensorType::Q8_0, wBytes);
        auto wu = allocFilledWeights(backend, Gguf::TensorType::Q8_0, wBytes);
        auto x = allocFilledFloats(backend, cols, 0.1F);
        auto y = backend.allocate(rows * sizeof(float));
        if (wg != Compute::invalidBufferId && wu != Compute::invalidBufferId && x != Compute::invalidBufferId && y) {
            const std::size_t iters = itersFor(wBytes * 2, targetBytes, 10, 120);
            const double us = timeKernelBurst(backend, *y, 4, iters, [&]() {
                return backend.fusedSwiGluQ80(*y, wg, wu, x, rows, cols).has_value();
            });
            if (us > 0.0) {
                const double sec = us * 1e-6;
                const double gbps = static_cast<double>(wBytes * 2) / sec / 1e9;
                const double gflops = (4.0 * static_cast<double>(rows) * static_cast<double>(cols)) / sec / 1e9;
                recordAndPrint(report, BenchRecord { .suite = "dense", .name = "Q8_0_fused_swiglu", .shape = "512x2048", .batch = 1, .usPerIter = us, .gbps = gbps, .gflops = gflops });
            }
        }
        if (wg != Compute::invalidBufferId)
            (void)backend.free(wg);
        if (wu != Compute::invalidBufferId)
            (void)backend.free(wu);
        if (x != Compute::invalidBufferId)
            (void)backend.free(x);
        if (y)
            (void)backend.free(*y);
    }
    const std::array<Shape, 2> f32DecodeShapes { { { 256, 2048 }, { 1, 2048 } } };
    for (const auto& sh : f32DecodeShapes) {
        const std::string shapeStr = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
        const std::size_t wBytes = sh.rows * sh.cols * sizeof(float);
        auto w = allocFilledWeights(backend, Gguf::TensorType::F32, wBytes);
        auto x = allocFilledFloats(backend, sh.cols, 0.1F);
        auto y = backend.allocate(sh.rows * sizeof(float));
        if (w == Compute::invalidBufferId || x == Compute::invalidBufferId || !y)
            continue;
        const std::size_t iters = itersFor(wBytes, targetBytes, 10, 120);
        const double us = timeKernelBurst(backend, *y, 4, iters, [&]() {
            return backend.matVecF32(*y, w, x, sh.rows, sh.cols).has_value();
        });
        if (us > 0.0) {
            const double sec = us * 1e-6;
            const double gbps = static_cast<double>(wBytes) / sec / 1e9;
            const double gflops = (2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols)) / sec / 1e9;
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "F32_matvec", .shape = shapeStr, .batch = 1, .usPerIter = us, .gbps = gbps, .gflops = gflops });
        }
        (void)backend.free(w);
        (void)backend.free(x);
        (void)backend.free(*y);
    }

    // Wave 2 decode benchmarks: output.weight (248320x2048), hc_up_combine_q8_0, moe_topk_router, hc_residual_inject_and_norm.
    {
        constexpr std::size_t outRows = 248320;
        constexpr std::size_t outCols = 2048;
        const std::size_t wBytes = outRows * tensorRowBytes(Gguf::TensorType::Q8_0, outCols);
        auto w = allocFilledWeights(backend, Gguf::TensorType::Q8_0, wBytes);
        auto x = allocFilledFloats(backend, outCols, 0.1F);
        auto y = backend.allocate(outRows * sizeof(float));
        if (w != Compute::invalidBufferId && x != Compute::invalidBufferId && y) {
            const std::size_t iters = itersFor(wBytes, targetBytes * 2, 3, 20);
            const double us = timeKernelBurst(backend, *y, 2, iters, [&]() {
                return backend.matVecQ80(*y, w, x, outRows, outCols).has_value();
            });
            if (us > 0.0) {
                const double sec = us * 1e-6;
                const double gbps = static_cast<double>(wBytes) / sec / 1e9;
                const double gflops = (2.0 * static_cast<double>(outRows) * static_cast<double>(outCols)) / sec / 1e9;
                recordAndPrint(report, BenchRecord { .suite = "dense", .name = "Q8_0_matvec", .shape = "248320x2048", .batch = 1, .usPerIter = us, .gbps = gbps, .gflops = gflops });
            }
        }
        if (w != Compute::invalidBufferId)
            (void)backend.free(w);
        if (x != Compute::invalidBufferId)
            (void)backend.free(x);
        if (y)
            (void)backend.free(*y);
    }
    {
        constexpr std::size_t hc = 4;
        constexpr std::size_t hidden = 2048;
        constexpr std::size_t loDim = 256;
        const std::size_t wBytes = hc * hidden * tensorRowBytes(Gguf::TensorType::Q8_0, loDim);
        auto resHc = allocFilledFloats(backend, hc * hidden, 0.1F);
        auto loInj = allocFilledFloats(backend, loDim + hc, 0.1F);
        auto upW = allocFilledWeights(backend, Gguf::TensorType::Q8_0, wBytes);
        auto dst = backend.allocate(hidden * sizeof(float));
        if (resHc != Compute::invalidBufferId && loInj != Compute::invalidBufferId && upW != Compute::invalidBufferId && dst) {
            const std::size_t iters = itersFor(wBytes, targetBytes, 10, 120);
            const double us = timeKernelBurst(backend, *dst, 4, iters, [&]() {
                return backend.hcUpCombineQ80(*dst, resHc, upW, loInj, hc, hidden, loDim, 1).has_value();
            });
            if (us > 0.0) {
                const double gbps = static_cast<double>(wBytes) / (us * 1e-6) / 1e9;
                recordAndPrint(report, BenchRecord { .suite = "dense", .name = "hc_up_combine_q8_0", .shape = "4x2048x256", .batch = 1, .usPerIter = us, .gbps = gbps });
            }
        }
        if (resHc != Compute::invalidBufferId)
            (void)backend.free(resHc);
        if (loInj != Compute::invalidBufferId)
            (void)backend.free(loInj);
        if (upW != Compute::invalidBufferId)
            (void)backend.free(upW);
        if (dst)
            (void)backend.free(*dst);
    }
    {
        constexpr std::size_t nExp = 256;
        constexpr std::size_t topK = 8;
        auto logits = allocFilledFloats(backend, nExp, 1.0F);
        auto ids = backend.allocate(topK * sizeof(std::uint32_t));
        auto ws = backend.allocate(topK * sizeof(float));
        if (logits != Compute::invalidBufferId && ids && ws) {
            const double us = timeKernelBurst(backend, *ws, 8, 200, [&]() {
                return backend.moeTopKRouter(*ids, *ws, logits, nExp, topK, 1).has_value();
            });
            if (us > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "dense", .name = "moe_topk_router", .shape = "256->8", .batch = 1, .usPerIter = us });
        }
        if (logits != Compute::invalidBufferId)
            (void)backend.free(logits);
        if (ids)
            (void)backend.free(*ids);
        if (ws)
            (void)backend.free(*ws);
    }
    {
        constexpr std::size_t hc = 4;
        constexpr std::size_t hidden = 2048;
        constexpr std::size_t loDim = 256;
        auto resHc = allocFilledFloats(backend, hc * hidden, 0.05F);
        auto normOut = backend.allocate(hc * hidden * sizeof(float));
        auto blkOut = allocFilledFloats(backend, hidden, 0.05F);
        auto loInj = allocFilledFloats(backend, loDim + hc, 0.05F);
        auto nw = allocFilledFloats(backend, hc * hidden, 0.5F);
        if (resHc != Compute::invalidBufferId && normOut && blkOut != Compute::invalidBufferId && loInj != Compute::invalidBufferId && nw != Compute::invalidBufferId) {
            const std::size_t bytes = (hc * hidden * 3 + hidden) * sizeof(float);
            const double us = timeKernelBurst(backend, *normOut, 8, 200, [&]() {
                return backend.hcResidualInjectAndNorm(*normOut, *normOut, blkOut, loInj, nw, loDim, hc, hidden, false, 1e-6F, hc, 1).has_value();
            });
            if (us > 0.0) {
                const double gbps = static_cast<double>(bytes) / (us * 1e-6) / 1e9;
                recordAndPrint(report, BenchRecord { .suite = "dense", .name = "hc_inj_and_norm", .shape = "4x2048", .batch = 1, .usPerIter = us, .gbps = gbps });
            }
        }
        if (resHc != Compute::invalidBufferId)
            (void)backend.free(resHc);
        if (normOut)
            (void)backend.free(*normOut);
        if (blkOut != Compute::invalidBufferId)
            (void)backend.free(blkOut);
        if (loInj != Compute::invalidBufferId)
            (void)backend.free(loInj);
        if (nw != Compute::invalidBufferId)
            (void)backend.free(nw);
    }
    {
        constexpr std::size_t vocab = 248320;
        auto logits = allocFilledFloats(backend, vocab, 0.25F);
        auto outVal = backend.allocate(sizeof(float));
        auto outIdx = backend.allocate(sizeof(std::uint32_t));
        if (logits != Compute::invalidBufferId && outVal && outIdx) {
            const std::size_t bytes = vocab * sizeof(float);
            const std::size_t iters = itersFor(bytes, targetBytes, 10, 120);
            const double us = timeKernelBurst(backend, *outIdx, 4, iters, [&]() {
                return backend.argmax(*outVal, *outIdx, logits, vocab).has_value();
            });
            if (us > 0.0) {
                const double gbps = static_cast<double>(bytes) / (us * 1e-6) / 1e9;
                recordAndPrint(report, BenchRecord { .suite = "dense", .name = "argmax", .shape = "248320", .batch = 1, .usPerIter = us, .gbps = gbps });
            }
        }
        if (logits != Compute::invalidBufferId)
            (void)backend.free(logits);
        if (outVal)
            (void)backend.free(*outVal);
        if (outIdx)
            (void)backend.free(*outIdx);
    }
}

/// @brief Sweeps Sparse MoE decode and CSR-grouped small-batch/prefill kernels.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target total bytes per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
void runMoeSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t nExp = 256;
    constexpr std::size_t topK = 8;
    struct MoeShape {
        std::string label;
        std::size_t rows;
        std::size_t cols;
    };
    const std::array<MoeShape, 4> shapes { {
        { "pp_gu_512x2048", 512, 2048 },
        { "pp_dn_2048x512", 2048, 512 },
        { "tp_gu_256x2048", 256, 2048 },
        { "tp_dn_2048x256", 2048, 256 },
    } };
    const std::array<Gguf::TensorType, 4> types {
        Gguf::TensorType::Q4_K,
        Gguf::TensorType::Q5_K,
        Gguf::TensorType::Q6_K,
        Gguf::TensorType::IQ4_XS
    };
    const std::array<std::size_t, 5> batches { 1, 2, 4, 8, 128 };
    const std::size_t maxActive = batches.back() * topK;

    for (const auto& sh : shapes) {
        const bool isGateUp = (sh.label.find("_gu_") != std::string::npos);
        auto x = allocFilledFloats(backend, (isGateUp ? batches.back() : maxActive) * sh.cols, 0.1F);
        auto dst = backend.allocate(maxActive * sh.rows * sizeof(float));
        auto expIds = backend.allocate(maxActive * sizeof(std::uint32_t));
        auto expOff = backend.allocate((nExp + 1) * sizeof(std::uint32_t));
        auto sortedSlots = backend.allocate(maxActive * sizeof(std::uint32_t));
        if (x == Compute::invalidBufferId || !dst || !expIds || !expOff || !sortedSlots)
            continue;
        // Spread active assignments deterministically across experts.
        std::vector<std::uint32_t> idsHost(maxActive);
        for (std::size_t i = 0; i < maxActive; ++i)
            idsHost[i] = static_cast<std::uint32_t>((i * 37U + (i / topK) * 13U) % nExp);
        (void)backend.upload(*expIds, std::as_bytes(std::span(idsHost)));

        for (const auto ty : types) {
            if (isGateUp && ty == Gguf::TensorType::Q6_K)
                continue;
            const std::size_t oneExpBytes = sh.rows * tensorRowBytes(ty, sh.cols);
            const std::size_t totalWBytes = nExp * oneExpBytes;
            auto wGate = allocFilledWeights(backend, ty, totalWBytes);
            auto wUp = isGateUp ? allocFilledWeights(backend, ty, totalWBytes) : Compute::invalidBufferId;
            if (wGate == Compute::invalidBufferId || (isGateUp && wUp == Compute::invalidBufferId)) {
                if (wGate != Compute::invalidBufferId)
                    (void)backend.free(wGate);
                continue;
            }

            for (const std::size_t b : batches) {
                const std::size_t active = b * topK;
                std::vector<bool> seen(nExp, false);
                std::size_t uniqueExp = 0;
                for (std::size_t i = 0; i < active; ++i) {
                    if (!seen[idsHost[i]]) {
                        seen[idsHost[i]] = true;
                        ++uniqueExp;
                    }
                }
                const std::size_t readBytes = uniqueExp * oneExpBytes * (isGateUp ? 2ULL : 1ULL);
                const std::size_t iters = itersFor(readBytes, targetBytes, 3, 60);
                if (b >= 2)
                    (void)backend.moeBuildExpertSchedule(*expOff, *sortedSlots, *expIds, active, nExp);

                const double us = timeKernelBurst(backend, *dst, 2, iters, [&]() {
                    if (b == 1) {
                        if (isGateUp)
                            return backend.moeFusedSwiGlu(*dst, wGate, wUp, ty, x, *expIds, sh.rows, sh.cols, active, topK).has_value();
                        return backend.moeMatVec(*dst, wGate, ty, x, *expIds, sh.rows, sh.cols, active, true, 1).has_value();
                    }
                    if (isGateUp)
                        return backend.moeGroupedFusedSwiGlu(*dst, wGate, wUp, ty, x, *expIds, *expOff, *sortedSlots, sh.rows, sh.cols, nExp, active, topK).has_value();
                    return backend.moeGroupedMatMul(*dst, wGate, ty, x, *expIds, *expOff, *sortedSlots, sh.rows, sh.cols, nExp, active, isGateUp ? topK : 1).has_value();
                });
                if (us > 0.0) {
                    const double gbps = static_cast<double>(readBytes) / (us * 1e-6) / 1e9;
                    const double flops = 2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols) * static_cast<double>(active) * (isGateUp ? 2.0 : 1.0);
                    const double gflops = flops / (us * 1e-6) / 1e9;
                    recordAndPrint(report, BenchRecord { .suite = "moe", .name = std::string(typeLabel(ty)) + (isGateUp ? "_swiglu" : "_down"), .shape = sh.label, .batch = b, .usPerIter = us, .gbps = gbps, .gflops = gflops });
                }
            }
            (void)backend.free(wGate);
            if (wUp != Compute::invalidBufferId)
                (void)backend.free(wUp);
        }
        (void)backend.free(x);
        (void)backend.free(*dst);
        (void)backend.free(*expIds);
        (void)backend.free(*expOff);
        (void)backend.free(*sortedSlots);
    }
}

/// @brief Benchmarks dense vs QSA sparse attention decode and prefill stage breakdown (`headDim = 256`).
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
void runAttentionSuite(Compute::Backend& backend, BenchReport& report)
{
    constexpr std::size_t headDim = 256;
    constexpr std::size_t idxHeads = 4;
    constexpr std::size_t idxDim = 128;
    constexpr std::size_t cr = 4;
    constexpr std::size_t topK = 2048;
    constexpr std::size_t topPools = topK / cr;
    constexpr std::size_t maxSel = topPools * cr + (cr - 1);
    constexpr std::size_t maxSeq = 32768 + 512;
    constexpr std::size_t maxPools = maxSeq / cr + 1;
    constexpr float eps = 1e-6F;
    constexpr float ropeBase = 10000000.0F;
    constexpr std::size_t ropeDim = 64;
    const float scale = 1.0F / std::sqrt(static_cast<float>(headDim));

    struct HeadCfg {
        std::string label;
        std::size_t qHeads;
        std::size_t kvHeads;
    };
    const std::array<HeadCfg, 2> cfgs { {
        { "pp_16q2kv", 16, 2 },
        { "tp_8q1kv", 8, 1 },
    } };
    const std::array<std::size_t, 3> seqLens { 8192, 16384, 32768 };

    for (const auto& cfg : cfgs) {
        const std::size_t kvDim = cfg.kvHeads * headDim;
        const std::size_t rowBytes = Compute::kvCacheRowBytes(Compute::KvCacheType::Q4_0, kvDim);
        auto kCache = allocFilledWeights(backend, Gguf::TensorType::Q4_0, maxSeq * rowBytes);
        auto vCache = allocFilledWeights(backend, Gguf::TensorType::Q4_0, maxSeq * rowBytes);
        auto qDec = allocFilledFloats(backend, cfg.qHeads * headDim, 0.1F);
        auto outDec = backend.allocate(cfg.qHeads * headDim * sizeof(float));
        auto qPre = allocFilledFloats(backend, 512 * cfg.qHeads * headDim, 0.1F);
        auto outPre = backend.allocate(512 * cfg.qHeads * headDim * sizeof(float));
        auto idxKRaw = allocFilledFloats(backend, 512 * idxDim, 0.1F);
        auto idxQPre = allocFilledFloats(backend, 512 * idxHeads * idxDim, 0.1F);
        auto idxKNorm = allocFilledFloats(backend, idxDim, 1.0F);
        auto idxRing = allocFilledFloats(backend, 16 * idxDim, 0.1F);
        auto idxPool = allocFilledWeights(backend, Gguf::TensorType::F16, maxPools * idxDim * sizeof(std::uint16_t));
        auto selIdx = backend.allocate(512 * maxSel * sizeof(std::uint32_t));
        auto selCnt = backend.allocate(512 * sizeof(std::uint32_t));
        if (kCache == Compute::invalidBufferId || vCache == Compute::invalidBufferId || qDec == Compute::invalidBufferId
            || !outDec || qPre == Compute::invalidBufferId || !outPre || idxKRaw == Compute::invalidBufferId
            || idxQPre == Compute::invalidBufferId || idxKNorm == Compute::invalidBufferId || idxRing == Compute::invalidBufferId
            || idxPool == Compute::invalidBufferId || !selIdx || !selCnt) {
            continue;
        }

        for (const std::size_t sl : seqLens) {
            const std::string sh = cfg.label + "_s" + std::to_string(sl);
            // Decode (B = 1): dense vs QSA score+select + sparse.
            const double dUs = timeKernelBurst(backend, *outDec, 2, 10, [&]() {
                return backend.gqaAttention(*outDec, qDec, kCache, vCache, cfg.qHeads, cfg.kvHeads, headDim, sl, scale, Compute::KvCacheType::Q4_0).has_value();
            });
            const double kvDecBytes = static_cast<double>(sl) * static_cast<double>(rowBytes) * 2.0;
            if (dUs > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "attn", .name = "decode_dense_q4_0", .shape = sh, .batch = 1, .usPerIter = dUs, .gbps = kvDecBytes / (dUs * 1e-6) / 1e9 });

            const double qsUs = timeKernelBurst(backend, *selCnt, 2, 10, [&]() {
                return backend.qsaScoreAndSelectTopK(*selIdx, *selCnt, idxQPre, idxPool, sl - 1, 1, idxHeads, idxDim, cr, topK).has_value();
            });
            if (qsUs > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_score_topk_dec", .shape = sh, .batch = 1, .usPerIter = qsUs, .gbps = 0.0 });

            const double spUs = timeKernelBurst(backend, *outDec, 2, 10, [&]() {
                return backend.gqaAttentionSparse(*outDec, qDec, kCache, vCache, *selIdx, *selCnt, cfg.qHeads, cfg.kvHeads, headDim, maxSel, scale, Compute::KvCacheType::Q4_0).has_value();
            });
            const double spKvBytes = static_cast<double>(topK) * static_cast<double>(rowBytes) * 2.0;
            if (spUs > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "attn", .name = "decode_sparse_q4_0", .shape = sh, .batch = 1, .usPerIter = spUs, .gbps = spKvBytes / (spUs * 1e-6) / 1e9 });

            // Prefill (B = 512): individual stage breakdown.
            const double pDenseUs = timeKernelBurst(backend, *outPre, 1, 3, [&]() {
                return backend.gqaAttentionBatch(*outPre, qPre, kCache, vCache, cfg.qHeads, cfg.kvHeads, headDim, sl, 512, scale, Compute::KvCacheType::Q4_0).has_value();
            });
            if (pDenseUs > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "attn", .name = "prefill_dense_q4_0", .shape = sh, .batch = 512, .usPerIter = pDenseUs, .gbps = 0.0 });

            const double pPoolUs = timeKernelBurst(backend, idxPool, 1, 5, [&]() {
                return backend.qsaAppendAndPoolKeys(idxPool, idxRing, idxKRaw, idxKNorm, sl, 512, idxDim, cr, 0, ropeBase, ropeDim, eps).has_value();
            });
            if (pPoolUs > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_pool_keys", .shape = sh, .batch = 512, .usPerIter = pPoolUs, .gbps = 0.0 });

            const double pScoreUs = timeKernelBurst(backend, *selCnt, 1, 3, [&]() {
                return backend.qsaScoreAndSelectTopK(*selIdx, *selCnt, idxQPre, idxPool, sl, 512, idxHeads, idxDim, cr, topK).has_value();
            });
            if (pScoreUs > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_score_topk_pre", .shape = sh, .batch = 512, .usPerIter = pScoreUs, .gbps = 0.0 });

            const double pSpUs = timeKernelBurst(backend, *outPre, 1, 3, [&]() {
                return backend.gqaAttentionBatchSparse(*outPre, qPre, kCache, vCache, *selIdx, *selCnt, maxSel, cfg.qHeads, cfg.kvHeads, headDim, 512, scale, Compute::KvCacheType::Q4_0).has_value();
            });
            if (pSpUs > 0.0)
                recordAndPrint(report, BenchRecord { .suite = "attn", .name = "prefill_sparse_q4_0", .shape = sh, .batch = 512, .usPerIter = pSpUs, .gbps = 0.0 });
        }

        for (auto id : { kCache, vCache, qDec, *outDec, qPre, *outPre, idxKRaw, idxQPre, idxKNorm, idxRing, idxPool, *selIdx, *selCnt })
            (void)backend.free(id);
    }
}

/// @brief Benchmarks Gated DeltaNet recurrent step and chunkwise WY prefill.
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
void runDeltaNetSuite(Compute::Backend& backend, BenchReport& report)
{
    constexpr std::size_t headDim = 128;
    const std::array<std::size_t, 2> headCounts { 32, 16 };
    const std::array<std::size_t, 4> batches { 1, 4, 64, 512 };
    for (const std::size_t nh : headCounts) {
        const std::size_t maxB = batches.back();
        auto state = allocFilledFloats(backend, nh * headDim * headDim, 0.05F);
        auto q = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
        auto k = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
        auto v = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
        auto dec = allocFilledFloats(backend, maxB * nh, 0.9F);
        auto beta = allocFilledFloats(backend, maxB * nh, 0.2F);
        auto out = backend.allocate(maxB * nh * headDim * sizeof(float));
        if (state == Compute::invalidBufferId || q == Compute::invalidBufferId || k == Compute::invalidBufferId
            || v == Compute::invalidBufferId || dec == Compute::invalidBufferId || beta == Compute::invalidBufferId || !out) {
            continue;
        }
        const std::string sh = std::to_string(nh) + "hxd" + std::to_string(headDim);
        for (const std::size_t b : batches) {
            const double us = timeKernelBurst(backend, *out, 2, (b >= 64) ? 5 : 20, [&]() {
                if (b == 1)
                    return backend.gatedDeltaNetStep(*out, state, q, k, v, dec, beta, nh, headDim).has_value();
                return backend.gatedDeltaNetBatch(*out, state, q, k, v, dec, beta, nh, headDim, b).has_value();
            });
            if (us > 0.0) {
                const double stateBytes = static_cast<double>(nh * headDim * headDim * sizeof(float)) * 2.0;
                recordAndPrint(report, BenchRecord { .suite = "deltanet", .name = (b == 1) ? "gdn_step" : "gdn_batch", .shape = sh, .batch = b, .usPerIter = us, .gbps = stateBytes / (us * 1e-6) / 1e9 });
            }
        }
        for (auto id : { state, q, k, v, dec, beta, *out })
            (void)backend.free(id);
    }
}

/// @brief Benchmarks host-device PCIe upload and download latency/bandwidth.
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
void runPcieSuite(Compute::Backend& backend, BenchReport& report)
{
    const std::array<std::size_t, 6> sizes {
        8ULL * 1024ULL,
        32ULL * 1024ULL,
        256ULL * 1024ULL,
        1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL
    };
    for (const std::size_t sz : sizes) {
        std::vector<std::byte> host(sz, std::byte { 0x42 });
        auto dev = backend.allocate(sz);
        if (!dev)
            continue;
        const std::size_t iters = (sz <= 256ULL * 1024ULL) ? 100 : ((sz <= 1024ULL * 1024ULL) ? 40 : 10);
        const std::string label = (sz < 1024ULL * 1024ULL)
            ? (std::to_string(sz / 1024ULL) + "KiB")
            : (std::to_string(sz / (1024ULL * 1024ULL)) + "MiB");

        (void)backend.upload(*dev, host);
        const auto u0 = SteadyClock::now();
        for (std::size_t i = 0; i < iters; ++i)
            (void)backend.upload(*dev, host);
        const auto u1 = SteadyClock::now();
        const double uUs = std::chrono::duration<double, std::micro>(u1 - u0).count() / static_cast<double>(iters);
        recordAndPrint(report, BenchRecord { .suite = "pcie", .name = "upload", .shape = label, .batch = 1, .usPerIter = uUs, .gbps = static_cast<double>(sz) / (uUs * 1e-6) / 1e9 });

        (void)backend.download(*dev, host);
        const auto d0 = SteadyClock::now();
        for (std::size_t i = 0; i < iters; ++i)
            (void)backend.download(*dev, host);
        const auto d1 = SteadyClock::now();
        const double dUs = std::chrono::duration<double, std::micro>(d1 - d0).count() / static_cast<double>(iters);
        recordAndPrint(report, BenchRecord { .suite = "pcie", .name = "download", .shape = label, .batch = 1, .usPerIter = dUs, .gbps = static_cast<double>(sz) / (dUs * 1e-6) / 1e9 });

        (void)backend.free(*dev);
    }
}

/// @brief Benchmarks native `F16` GEMV/GEMM and fused `hcUpCombine` on Qwen4-35B-A3B shapes (`REQ-008`, `REQ-019-01`).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst in bytes.
/// @param[in,out] report Benchmark report collecting results.
/// @throws std::bad_alloc if host staging allocation fails.
void runF16HcSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    auto benchF16 = [&](std::size_t rows, std::size_t cols, std::size_t batch, std::string_view label) {
        const std::size_t wBytes = rows * cols * sizeof(std::uint16_t);
        auto w = allocFilledWeights(backend, Gguf::TensorType::F16, wBytes);
        auto x = allocFilledFloats(backend, batch * cols);
        auto y = backend.allocate(batch * rows * sizeof(float));
        if (w == Compute::invalidBufferId || x == Compute::invalidBufferId || !y) {
            if (w != Compute::invalidBufferId)
                (void)backend.free(w);
            if (x != Compute::invalidBufferId)
                (void)backend.free(x);
            if (y)
                (void)backend.free(*y);
            return;
        }
        const std::size_t traffic = wBytes + (batch * (cols + rows) * sizeof(float));
        const double flops = 2.0 * static_cast<double>(batch) * static_cast<double>(rows) * static_cast<double>(cols);
        const std::size_t iters = itersFor(traffic, targetBytes, 5, 200);
        auto runOnce = [&]() -> bool {
            if (batch == 1)
                return backend.matVecF16(*y, w, x, rows, cols).has_value();
            return backend.matMatF16(*y, w, x, rows, cols, batch).has_value();
        };
        const double us = timeKernelBurst(backend, *y, 3, iters, runOnce);
        if (us > 0.0) {
            const double sec = us * 1e-6;
            const double gbps = static_cast<double>(traffic) / sec / 1e9;
            const double pct = report.bwMaxGbps > 0.0 ? (gbps / report.bwMaxGbps) * 100.0 : 0.0;
            recordAndPrint(report, BenchRecord { .suite = "f16hc", .name = (batch == 1 ? "matvec_f16" : "matmat_f16"), .shape = std::string(label), .batch = batch, .usPerIter = us, .gbps = gbps, .pctBwMax = pct, .gflops = flops / sec / 1e9 });
        }
        (void)backend.free(w);
        (void)backend.free(x);
        (void)backend.free(*y);
    };

    benchF16(2048, 2048, 1, "2048x2048");
    benchF16(2048, 2048, 512, "2048x2048");
    benchF16(8192, 2048, 512, "8192x2048");

    // Fused Hyper-Connection up-projection + stream combine (4x2048x32).
    const std::size_t hcCount = 4;
    const std::size_t hiddenDim = 2048;
    const std::size_t loDim = 32;
    const std::size_t loStride = 36;
    for (const std::size_t batch : { std::size_t { 1 }, std::size_t { 512 } }) {
        const std::size_t wBytes = hcCount * hiddenDim * loDim * sizeof(std::uint16_t);
        auto w = allocFilledWeights(backend, Gguf::TensorType::F16, wBytes);
        auto rh = allocFilledFloats(backend, batch * hcCount * hiddenDim);
        auto lo = allocFilledFloats(backend, batch * loStride);
        auto dst = backend.allocate(batch * hiddenDim * sizeof(float));
        if (w != Compute::invalidBufferId && rh != Compute::invalidBufferId && lo != Compute::invalidBufferId && dst) {
            const std::size_t traffic = wBytes + (batch * (hcCount + 1) * hiddenDim + batch * loDim) * sizeof(float);
            const double flops = 2.0 * static_cast<double>(batch) * static_cast<double>(hcCount) * static_cast<double>(hiddenDim) * static_cast<double>(loDim);
            const std::size_t iters = itersFor(traffic, targetBytes, 5, 200);
            const double us = timeKernelBurst(backend, *dst, 3, iters, [&]() {
                return backend.hcUpCombine(*dst, rh, w, lo, hcCount, hiddenDim, loDim, loStride, batch).has_value();
            });
            if (us > 0.0) {
                const double sec = us * 1e-6;
                const double gbps = static_cast<double>(traffic) / sec / 1e9;
                const double pct = report.bwMaxGbps > 0.0 ? (gbps / report.bwMaxGbps) * 100.0 : 0.0;
                recordAndPrint(report, BenchRecord { .suite = "f16hc", .name = "hc_up_combine", .shape = "4x2048x32", .batch = batch, .usPerIter = us, .gbps = gbps, .pctBwMax = pct, .gflops = flops / sec / 1e9 });
            }
        }
        if (w != Compute::invalidBufferId)
            (void)backend.free(w);
        if (rh != Compute::invalidBufferId)
            (void)backend.free(rh);
        if (lo != Compute::invalidBufferId)
            (void)backend.free(lo);
        if (dst)
            (void)backend.free(*dst);
    }
}

/// @brief Benchmarks tiered `Q4_K` MoE decode (VRAM vs 50% pinned host) and on-device PLE (`REQ-008`, `REQ-019-01`).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst in bytes.
/// @param[in,out] report Benchmark report collecting results.
/// @throws std::bad_alloc if host staging allocation fails.
void runTieredPleSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    // 1. Tiered Q4_K MoE decode: 256 experts, top-8 active, 512x2048.
    {
        const std::size_t numExp = 256;
        const std::size_t topK = 8;
        const std::size_t rows = 512;
        const std::size_t cols = 2048;
        const std::size_t expBytes = rows * (cols / 256) * 144ULL;
        const std::size_t halfExp = numExp / 2;
        auto wVram = allocFilledWeights(backend, Gguf::TensorType::Q4_K, halfExp * expBytes);
        auto wHost = backend.allocateTiered(halfExp * expBytes, Compute::MemoryTier::PinnedHostZeroCopy, true);
        auto x = allocFilledFloats(backend, cols);
        auto y = backend.allocate(topK * rows * sizeof(float));
        auto idsBuf = backend.allocate(topK * sizeof(std::uint32_t));
        auto rmBuf = backend.allocate(numExp * sizeof(std::int32_t));
        if (wVram != Compute::invalidBufferId && wHost && x != Compute::invalidBufferId && y && idsBuf && rmBuf) {
            std::vector<std::byte> tmp(halfExp * expBytes);
            fillDeterministicPattern(tmp);
            (void)backend.upload(*wHost, tmp);
            const std::vector<std::uint32_t> eids { 0U, 10U, 42U, 120U, 130U, 160U, 200U, 250U };
            std::vector<std::int32_t> remap(numExp);
            for (std::size_t e = 0; e < numExp; ++e)
                remap[e] = (e < halfExp) ? static_cast<std::int32_t>(e) : -static_cast<std::int32_t>(e - halfExp + 1);
            (void)backend.upload(*idsBuf, std::as_bytes(std::span(eids)));
            (void)backend.upload(*rmBuf, std::as_bytes(std::span(remap)));
            const std::size_t traffic = topK * expBytes + (cols + topK * rows) * sizeof(float);
            const std::size_t iters = itersFor(traffic, targetBytes, 5, 100);
            const double us = timeKernelBurst(backend, *y, 3, iters, [&]() {
                return backend.moeMatVecTiered(*y, wVram, *wHost, *rmBuf, Gguf::TensorType::Q4_K, x, *idsBuf, rows, cols, topK, false).has_value();
            });
            if (us > 0.0) {
                const double sec = us * 1e-6;
                const double gbps = static_cast<double>(traffic) / sec / 1e9;
                const double pct = report.bwMaxGbps > 0.0 ? (gbps / report.bwMaxGbps) * 100.0 : 0.0;
                recordAndPrint(report, BenchRecord { .suite = "ple_moe", .name = "moe_tiered_decode", .shape = "256e_50pct_Q4K", .batch = topK, .usPerIter = us, .gbps = gbps, .pctBwMax = pct, .gflops = 0.0 });
            }
        }
        if (wVram != Compute::invalidBufferId)
            (void)backend.free(wVram);
        if (wHost)
            (void)backend.free(*wHost);
        if (x != Compute::invalidBufferId)
            (void)backend.free(x);
        if (y)
            (void)backend.free(*y);
        if (idsBuf)
            (void)backend.free(*idsBuf);
        if (rmBuf)
            (void)backend.free(*rmBuf);
    }

    // 2. Exact Qwen4 on-device PLE (pleNormGate + pleCircularConv1dAdd).
    const std::size_t hc = 4;
    const std::size_t h = 2048;
    const std::size_t hcDim = hc * h;
    const std::size_t kern = 4;
    const std::size_t dil = 3;
    const std::size_t histLen = (kern - 1) * dil;
    for (const std::size_t batch : { std::size_t { 1 }, std::size_t { 512 } }) {
        auto resHc = allocFilledFloats(backend, batch * hcDim);
        auto key = allocFilledFloats(backend, batch * hcDim);
        auto val = allocFilledFloats(backend, batch * h);
        auto kn = allocFilledFloats(backend, hcDim);
        auto qn = allocFilledFloats(backend, hcDim);
        auto gated = backend.allocate(batch * hcDim * sizeof(float));
        auto convIn = allocFilledFloats(backend, batch * hcDim);
        auto ring = allocFilledFloats(backend, histLen * hcDim);
        auto cw = allocFilledFloats(backend, hcDim * kern);
        if (resHc != Compute::invalidBufferId && key != Compute::invalidBufferId && val != Compute::invalidBufferId
            && kn != Compute::invalidBufferId && qn != Compute::invalidBufferId && gated
            && convIn != Compute::invalidBufferId && ring != Compute::invalidBufferId && cw != Compute::invalidBufferId) {
            const std::size_t traffic = (batch * hcDim * 6 + hcDim * kern + histLen * hcDim) * sizeof(float);
            const std::size_t iters = itersFor(traffic, targetBytes, 5, 100);
            const double us = timeKernelBurst(backend, resHc, 3, iters, [&]() {
                return backend.pleNormGate(*gated, resHc, key, val, kn, qn, hc, h, batch, 1e-6F).has_value()
                    && backend.pleCircularConv1dAdd(resHc, *gated, convIn, ring, cw, hcDim, histLen, 0, kern, dil, batch).has_value();
            });
            if (us > 0.0) {
                const double sec = us * 1e-6;
                const double gbps = static_cast<double>(traffic) / sec / 1e9;
                const double pct = report.bwMaxGbps > 0.0 ? (gbps / report.bwMaxGbps) * 100.0 : 0.0;
                recordAndPrint(report, BenchRecord { .suite = "ple_moe", .name = "ple_on_device", .shape = "4x2048_k4d3", .batch = batch, .usPerIter = us, .gbps = gbps, .pctBwMax = pct, .gflops = 0.0 });
            }
        }
        for (auto id : { resHc, key, val, kn, qn, convIn, ring, cw }) {
            if (id != Compute::invalidBufferId)
                (void)backend.free(id);
        }
        if (gated)
            (void)backend.free(*gated);
    }
}

/// @brief Writes `BenchReport` as formatted JSON.
/// @param[in] report Report to serialize.
/// @param[in] path Output file path.
/// @return `true` on success.
/// @throws std::ios_base::failure never thrown (checked explicitly).
[[nodiscard]] bool writeJson(const BenchReport& report, const std::string& path)
{
    std::ofstream ofs(path);
    if (!ofs)
        return false;
    ofs << "{\n"
        << "  \"backend\": \"" << report.backendName << "\",\n"
        << "  \"device\": \"" << report.deviceName << "\",\n"
        << "  \"kernel_profile\": \"" << report.kernelProfile << "\",\n"
        << "  \"bw_max_copy_gbps\": " << std::fixed << std::setprecision(2) << report.bwMaxCopyGbps << ",\n"
        << "  \"bw_max_add_gbps\": " << std::fixed << std::setprecision(2) << report.bwMaxAddGbps << ",\n"
        << "  \"bw_max_gbps\": " << std::fixed << std::setprecision(2) << report.bwMaxGbps << ",\n"
        << "  \"records\": [\n";
    for (std::size_t i = 0; i < report.records.size(); ++i) {
        const auto& r = report.records[i];
        ofs << "    {\"suite\":\"" << r.suite
            << "\",\"name\":\"" << r.name
            << "\",\"shape\":\"" << r.shape
            << "\",\"batch\":" << r.batch
            << ",\"us_per_iter\":" << std::fixed << std::setprecision(2) << r.usPerIter
            << ",\"gbps\":" << std::fixed << std::setprecision(2) << r.gbps
            << ",\"pct_bw_max\":" << std::fixed << std::setprecision(2) << r.pctBwMax
            << ",\"gflops\":" << std::fixed << std::setprecision(2) << r.gflops << "}"
            << (i + 1 < report.records.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

} // namespace

/// @brief Entry point for `herald_bench` HAL roofline microbenchmark (`REQ-007-01`, `REQ-008`).
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return `EXIT_SUCCESS` on completion, `EXIT_FAILURE` on invalid args or backend failure.
/// @throws None.
int main(int argc, char* argv[])
{
    const auto opts = parseArgs(argc, argv);
    if (!opts) {
        printUsage();
        return EXIT_FAILURE;
    }
    if (opts->showHelp) {
        printUsage();
        return EXIT_SUCCESS;
    }

    std::shared_ptr<Compute::Backend> backend;
    if (opts->backendMode != BackendMode::Cpu) {
        const OpenCL::DeviceSelection sel {
            .deviceIndex = opts->deviceIndex,
            .kernelProfile = opts->kernelProfile,
            .profileOverride = opts->profileOverride
        };
        if (auto ocl = OpenCL::OpenCLBackend::create(sel); ocl) {
            backend = std::move(*ocl);
        } else if (opts->backendMode == BackendMode::OpenCL) {
            std::cerr << "OpenCL backend requested but unavailable\n";
            return EXIT_FAILURE;
        }
    }
    if (!backend) {
        backend = std::make_shared<Compute::CpuBackend>(Compute::CpuOptions {
            .profile = opts->kernelProfile,
            .profileOverride = opts->profileOverride });
    }

    BenchReport report;
    report.backendName = backend->info().name;
    report.deviceName = backend->info().deviceName;
    report.kernelProfile = backend->info().kernelProfile;

    std::cout << "herald_bench backend=" << report.backendName
              << " device=" << report.deviceName
              << " profile=" << report.kernelProfile
              << " target_mib=" << opts->targetMib << "\n\n";

    std::cout << std::left << std::setw(10) << "SUITE"
              << std::setw(26) << "NAME"
              << std::setw(22) << "SHAPE"
              << std::right << std::setw(5) << "B"
              << std::setw(14) << "TIME"
              << std::setw(15) << "BANDWIDTH"
              << std::setw(8) << "%MAX"
              << std::setw(15) << "COMPUTE" << "\n";

    const std::size_t targetBytes = opts->targetMib * 1024ULL * 1024ULL;
    if (suiteEnabled(opts->suite, "bw"))
        runBandwidthSuite(*backend, targetBytes, report);
    if (suiteEnabled(opts->suite, "dense"))
        runDenseSuite(*backend, targetBytes, report);
    if (suiteEnabled(opts->suite, "f16hc") || suiteEnabled(opts->suite, "dense"))
        runF16HcSuite(*backend, targetBytes, report);
    if (suiteEnabled(opts->suite, "ple_moe") || suiteEnabled(opts->suite, "moe"))
        runTieredPleSuite(*backend, targetBytes, report);
    if (suiteEnabled(opts->suite, "moe"))
        runMoeSuite(*backend, targetBytes, report);
    if (suiteEnabled(opts->suite, "attn"))
        runAttentionSuite(*backend, report);
    if (suiteEnabled(opts->suite, "deltanet"))
        runDeltaNetSuite(*backend, report);
    if (suiteEnabled(opts->suite, "pcie"))
        runPcieSuite(*backend, report);

    if (opts->jsonPath && !writeJson(report, *opts->jsonPath)) {
        std::cerr << "Failed to write JSON report to " << *opts->jsonPath << '\n';
        return EXIT_FAILURE;
    }

    std::size_t leaked = 0;
    if (auto* ocl = dynamic_cast<OpenCL::OpenCLBackend*>(backend.get()))
        leaked = ocl->liveBufferCount();
    else if (auto* cpu = dynamic_cast<Compute::CpuBackend*>(backend.get()))
        leaked = cpu->liveBufferCount();
    if (leaked != 0) {
        std::cerr << "WARNING: leaked " << leaked << " backend buffers\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
