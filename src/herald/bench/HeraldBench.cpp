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
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// @brief Standalone HAL-level roofline microbenchmark over `Compute::Backend` (`REQ-007-01`, `REQ-008`).
namespace herald::bench {

/// @brief Monotonic clock alias for benchmark latency timing (`REQ-008`).
using SteadyClock = std::chrono::steady_clock;

/// @brief Releases a `Compute::Backend` device buffer and resets its handle (`REQ-008`).
/// @param[in,out] backend Active compute backend owning the buffer.
/// @param[in,out] id Buffer identifier to release; reset to `Compute::invalidBufferId`.
/// @throws None (noexcept).
inline void releaseComputeBuffer(Compute::Backend& backend, Compute::BufferId& id) noexcept
{
    if (id != Compute::invalidBufferId) {
        // misra-cpp23-exempt: MISRA-M23-004 (compute-hal-buffer-free) - Compute::Backend HAL virtual method
        (void)backend.free(id);
        id = Compute::invalidBufferId;
    }
}

/// @brief Releases a `Compute::Backend` device buffer passed by value (`REQ-008`).
/// @param[in,out] backend Active compute backend owning the buffer.
/// @param[in] id Buffer identifier to release if valid.
/// @throws None (noexcept).
inline void releaseComputeBufferId(Compute::Backend& backend, Compute::BufferId id) noexcept
{
    Compute::BufferId localId = id;
    releaseComputeBuffer(backend, localId);
}

/// @brief Releases every valid buffer handle in a span.
/// @param[in,out] backend Active compute backend.
/// @param[in] ids Buffer handles to release.
/// @throws None (noexcept).
inline void releaseComputeBuffers(Compute::Backend& backend, std::span<const Compute::BufferId> ids) noexcept
{
    for (const Compute::BufferId id : ids) {
        releaseComputeBufferId(backend, id);
    }
}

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

/// @brief Matrix dimensions for dense kernel sweeps.
struct MatrixShape {
    std::size_t rows { 0 }; ///< Output row count.
    std::size_t cols { 0 }; ///< Input column count.
};

/// @brief Arguments for a single dense `matVec` or `matMat` dispatch.
struct DenseDispatchArgs {
    Compute::BufferId dst { Compute::invalidBufferId }; ///< Output buffer.
    Compute::BufferId weights { Compute::invalidBufferId }; ///< Weight buffer.
    Compute::BufferId input { Compute::invalidBufferId }; ///< Input buffer.
    Gguf::TensorType type { Gguf::TensorType::F32 }; ///< Quantization format.
    std::size_t rows { 0 }; ///< Output row count.
    std::size_t cols { 0 }; ///< Input column count.
    std::size_t batch { 1 }; ///< Batch size.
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

/// @brief Parses a `--backend` value into `opts.backendMode`.
/// @param[in] mode Raw flag value.
/// @param[in,out] opts Destination options struct.
/// @return `true` if `mode` is valid.
/// @throws None (noexcept).
[[nodiscard]] bool parseBackendMode(std::string_view mode, BenchOptions& opts) noexcept
{
    if (mode == "auto") {
        opts.backendMode = BackendMode::Auto;
        return true;
    }
    if (mode == "opencl") {
        opts.backendMode = BackendMode::OpenCL;
        return true;
    }
    if (mode == "cpu") {
        opts.backendMode = BackendMode::Cpu;
        return true;
    }
    return false;
}

/// @brief Parses a `--kernel-profile` value into `opts`.
/// @param[in] prof Raw flag value.
/// @param[in,out] opts Destination options struct.
/// @return `true` if `prof` is valid.
/// @throws std::bad_alloc if string assignment fails.
[[nodiscard]] bool parseKernelProfile(std::string_view prof, BenchOptions& opts)
{
    if (prof == "auto") {
        opts.kernelProfile = Compute::KernelProfile::Auto;
        opts.profileOverride.clear();
        return true;
    }
    if (prof == "generic") {
        opts.kernelProfile = Compute::KernelProfile::Generic;
        opts.profileOverride = "generic";
        return true;
    }
    if (prof == "x86_64/generic" || prof == "amd/zen3" || prof == "amd/gfx1200") {
        opts.kernelProfile = Compute::KernelProfile::Auto;
        opts.profileOverride = std::string(prof);
        return true;
    }
    return false;
}

/// @brief Parses an unsigned integer flag value into `out`.
/// @param[in] text Raw decimal string.
/// @param[in] requirePositive Rejects `0` when `true`.
/// @param[out] out Parsed value on success.
/// @return `true` if parsing succeeded and met bounds.
/// @throws None (noexcept).
[[nodiscard]] bool parseSizeValue(std::string_view text, bool requirePositive, std::size_t& out) noexcept
{
    std::size_t val = 0;
    const std::from_chars_result res = std::from_chars(text.data(), text.data() + text.size(), val);
    if (res.ec != std::errc { } || res.ptr != text.data() + text.size()) {
        return false;
    }
    if (requirePositive && val == 0) {
        return false;
    }
    out = val;
    return true;
}

/// @brief Applies one valued CLI flag pair `(arg, val)` to `opts`.
/// @param[in] arg Flag name.
/// @param[in] val Flag value.
/// @param[in,out] opts Destination options struct.
/// @return `true` if valid and consumed.
/// @throws std::bad_alloc if string assignment fails.
[[nodiscard]] bool parseValuedArg(std::string_view arg, std::string_view val, BenchOptions& opts)
{
    if (arg == "--backend") {
        return parseBackendMode(val, opts);
    }
    if (arg == "--kernel-profile") {
        return parseKernelProfile(val, opts);
    }
    if (arg == "--device") {
        return parseSizeValue(val, false, opts.deviceIndex);
    }
    if (arg == "--target-mib") {
        return parseSizeValue(val, true, opts.targetMib);
    }
    if (arg == "--suite") {
        opts.suite = std::string(val);
        return true;
    }
    if (arg == "--json") {
        opts.jsonPath = std::string(val);
        return true;
    }
    return false;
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
        if (i + 1 >= argc) {
            return std::nullopt;
        }
        const std::string_view val(argv[++i]);
        if (!parseValuedArg(arg, val, opts)) {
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
    const std::expected<std::uint64_t, Gguf::ErrorCode> sz = Gguf::computeTensorByteSize(type, std::array<std::uint64_t, 1> { cols });
    return sz.value_or(0);
}

/// @brief Returns a short display label for `Gguf::TensorType`.
/// @param[in] type Quantization type.
/// @return Static string view.
/// @throws None (noexcept).
[[nodiscard]] std::string_view typeLabel(Gguf::TensorType type) noexcept
{
    static constexpr std::array<std::pair<Gguf::TensorType, std::string_view>, 17> labels { {
        { Gguf::TensorType::F32, "F32" },
        { Gguf::TensorType::F16, "F16" },
        { Gguf::TensorType::BF16, "BF16" },
        { Gguf::TensorType::Q4_0, "Q4_0" },
        { Gguf::TensorType::Q4_1, "Q4_1" },
        { Gguf::TensorType::Q5_0, "Q5_0" },
        { Gguf::TensorType::Q5_1, "Q5_1" },
        { Gguf::TensorType::Q8_0, "Q8_0" },
        { Gguf::TensorType::Q8_1, "Q8_1" },
        { Gguf::TensorType::Q2_K, "Q2_K" },
        { Gguf::TensorType::Q3_K, "Q3_K" },
        { Gguf::TensorType::Q4_K, "Q4_K" },
        { Gguf::TensorType::Q5_K, "Q5_K" },
        { Gguf::TensorType::Q6_K, "Q6_K" },
        { Gguf::TensorType::Q8_K, "Q8_K" },
        { Gguf::TensorType::IQ4_NL, "IQ4_NL" },
        { Gguf::TensorType::IQ4_XS, "IQ4_XS" },
    } };
    for (const std::pair<Gguf::TensorType, std::string_view>& entry : labels) {
        if (entry.first == type) {
            return entry.second;
        }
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
    if (filter == "all") {
        return true;
    }
    std::size_t pos = 0;
    while (pos <= filter.size()) {
        const std::size_t comma = filter.find(',', pos);
        const std::string_view tok = (comma == std::string_view::npos)
            ? filter.substr(pos)
            : filter.substr(pos, comma - pos);
        if (tok == targetSuite) {
            return true;
        }
        if (comma == std::string_view::npos) {
            break;
        }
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
    if (bytesPerIter == 0) {
        return minIters;
    }
    return std::clamp<std::size_t>(targetBytes / bytesPerIter, minIters, maxIters);
}

/// @brief Fills a host byte vector with a deterministic non-zero pattern valid for float/quant data.
/// @param[in,out] bytes Destination byte buffer.
/// @throws None (noexcept).
void fillDeterministicPattern(std::vector<std::byte>& bytes) noexcept
{
    // Fill with small positive FP16-friendly bytes so super-block scales remain finite and non-NaN.
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::byte>(0x24U + (i % 7U));
    }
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
    for (std::size_t i = 0; i < count; ++i) {
        host[i] = scale * std::sin(static_cast<float>(i % 1021U) * 0.031F + 0.17F);
    }
    const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(count * sizeof(float));
    if (!id) {
        return Compute::invalidBufferId;
    }
    if (!backend.upload(*id, std::as_bytes(std::span(host)))) {
        releaseComputeBufferId(backend, *id);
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
        const std::size_t n = totalBytes / sizeof(float);
        for (std::size_t i = 0; i < n; ++i) {
            const float val = 0.02F * std::cos(static_cast<float>(i % 997U) * 0.019F);
            std::memcpy(host.data() + i * sizeof(float), &val, sizeof(float));
        }
    } else {
        fillDeterministicPattern(host);
    }
    const std::expected<Compute::BufferId, Compute::ErrorCode> id = backend.allocate(totalBytes);
    if (!id) {
        return Compute::invalidBufferId;
    }
    if (!backend.upload(*id, host)) {
        releaseComputeBufferId(backend, *id);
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
        if (!fn()) {
            return -1.0;
        }
    }
    if (!backend.flush() || !backend.download(syncBuf, sink)) {
        return -1.0;
    }

    const SteadyClock::time_point t0 = SteadyClock::now();
    for (std::size_t i = 0; i < timedIters; ++i) {
        if (!fn()) {
            return -1.0;
        }
    }
    if (!backend.flush() || !backend.download(syncBuf, sink)) {
        return -1.0;
    }
    const SteadyClock::time_point t1 = SteadyClock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return us / static_cast<double>(timedIters);
}

/// @brief Prints a formatted benchmark row and appends it to `report`.
/// @param[in,out] report Benchmark report accumulator.
/// @param[in] rec Measurement row (`pctBwMax` filled automatically from `report.bwMaxGbps`).
/// @throws std::bad_alloc if vector push fails.
void recordAndPrint(BenchReport& report, BenchRecord rec)
{
    if (report.bwMaxGbps > 0.0 && rec.gbps > 0.0) {
        rec.pctBwMax = (rec.gbps / report.bwMaxGbps) * 100.0;
    }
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
    const Compute::BufferId a = allocFilledFloats(backend, elems, 0.25F);
    const Compute::BufferId b = allocFilledFloats(backend, elems, 0.5F);
    const std::expected<Compute::BufferId, Compute::ErrorCode> c = backend.allocate(bufBytes);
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
    const std::array<Compute::BufferId, 3> toFree { a, b, *c };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Dispatches a single dense `matVec` call (`batch == 1`).
/// @param[in,out] backend Active compute backend.
/// @param[in] args Dispatch parameters.
/// @return `true` if backend dispatch succeeded.
/// @throws None (noexcept).
[[nodiscard]] bool dispatchDenseVec(Compute::Backend& backend, const DenseDispatchArgs& args) noexcept
{
    switch (args.type) {
    case Gguf::TensorType::F32:
        return backend.matVecF32(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case Gguf::TensorType::Q4_K:
        return backend.matVecQ4K(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case Gguf::TensorType::Q5_K:
        return backend.matVecQ5K(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case Gguf::TensorType::Q6_K:
        return backend.matVecQ6K(args.dst, args.weights, args.input, args.rows, args.cols).has_value();
    case Gguf::TensorType::Q8_0:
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
[[nodiscard]] bool dispatchDenseMat(Compute::Backend& backend, const DenseDispatchArgs& args) noexcept
{
    switch (args.type) {
    case Gguf::TensorType::F32:
        return backend.matMatF32(args.dst, args.weights, args.input, args.rows, args.cols, args.batch).has_value();
    case Gguf::TensorType::Q4_K:
        return backend.matMatQ4K(args.dst, args.weights, args.input, args.rows, args.cols, args.batch).has_value();
    case Gguf::TensorType::Q5_K:
        return backend.matMatQ5K(args.dst, args.weights, args.input, args.rows, args.cols, args.batch).has_value();
    case Gguf::TensorType::Q6_K:
        return backend.matMatQ6K(args.dst, args.weights, args.input, args.rows, args.cols, args.batch).has_value();
    case Gguf::TensorType::Q8_0:
        return backend.matMatQ80(args.dst, args.weights, args.input, args.rows, args.cols, args.batch).has_value();
    default:
        return false;
    }
}

/// @brief Dispatches a single dense `matVec` or `matMat` call according to `args.batch`.
/// @param[in,out] backend Active compute backend.
/// @param[in] args Dispatch parameters.
/// @return `true` if backend dispatch succeeded.
/// @throws None (noexcept).
[[nodiscard]] bool dispatchDense(Compute::Backend& backend, const DenseDispatchArgs& args) noexcept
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
void benchDenseTypeSweep(
    Compute::Backend& backend,
    const MatrixShape& sh,
    Gguf::TensorType ty,
    std::size_t targetBytes,
    BenchReport& report)
{
    static constexpr std::array<std::size_t, 6> batches { 1, 2, 4, 8, 32, 128 };
    const std::string shapeStr = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
    const std::size_t wBytes = sh.rows * tensorRowBytes(ty, sh.cols);
    const Compute::BufferId x = allocFilledFloats(backend, batches.back() * sh.cols, 0.1F);
    const std::expected<Compute::BufferId, Compute::ErrorCode> y = backend.allocate(batches.back() * sh.rows * sizeof(float));
    const Compute::BufferId w = allocFilledWeights(backend, ty, wBytes);
    if (x == Compute::invalidBufferId || !y || w == Compute::invalidBufferId) {
        const std::array<Compute::BufferId, 3> toFree { x, y.value_or(Compute::invalidBufferId), w };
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
            const double sec = us * 1e-6;
            const double gbps = static_cast<double>(wBytes) / sec / 1e9;
            const double gflops = (2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols) * static_cast<double>(b)) / sec / 1e9;
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = std::string(typeLabel(ty)) + (b == 1 ? "_matvec" : "_matmat"), .shape = shapeStr, .batch = b, .usPerIter = us, .gbps = gbps, .gflops = gflops });
        }
    }
    const std::array<Compute::BufferId, 3> toFree { w, x, *y };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Benchmarks a single decode-only `matVec` shape for `F32` or `Q8_0`.
/// @param[in,out] backend Active compute backend.
/// @param[in] sh Matrix shape.
/// @param[in] ty Quantization format (`F32` or `Q8_0`).
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
void benchDenseSingleDecode(
    Compute::Backend& backend,
    const MatrixShape& sh,
    Gguf::TensorType ty,
    std::size_t targetBytes,
    BenchReport& report)
{
    const std::size_t wBytes = (ty == Gguf::TensorType::F32)
        ? (sh.rows * sh.cols * sizeof(float))
        : (sh.rows * tensorRowBytes(ty, sh.cols));
    const Compute::BufferId w = allocFilledWeights(backend, ty, wBytes);
    const Compute::BufferId x = allocFilledFloats(backend, sh.cols, 0.1F);
    const std::expected<Compute::BufferId, Compute::ErrorCode> y = backend.allocate(sh.rows * sizeof(float));
    if (w == Compute::invalidBufferId || x == Compute::invalidBufferId || !y) {
        const std::array<Compute::BufferId, 3> toFree { w, x, y.value_or(Compute::invalidBufferId) };
        releaseComputeBuffers(backend, toFree);
        return;
    }
    const std::size_t maxIters = (sh.rows > 100000) ? 20U : 120U;
    const std::size_t minIters = (sh.rows > 100000) ? 3U : 10U;
    const std::size_t iters = itersFor(wBytes, (sh.rows > 100000) ? (targetBytes * 2) : targetBytes, minIters, maxIters);
    const DenseDispatchArgs args { .dst = *y, .weights = w, .input = x, .type = ty, .rows = sh.rows, .cols = sh.cols, .batch = 1 };
    const double us = timeKernelBurst(backend, *y, (sh.rows > 100000) ? 2U : 4U, iters, [&]() {
        return dispatchDenseVec(backend, args);
    });
    if (us > 0.0) {
        const double sec = us * 1e-6;
        const double gbps = static_cast<double>(wBytes) / sec / 1e9;
        const double gflops = (2.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.cols)) / sec / 1e9;
        const std::string shapeStr = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
        recordAndPrint(report, BenchRecord { .suite = "dense", .name = std::string(typeLabel(ty)) + "_matvec", .shape = shapeStr, .batch = 1, .usPerIter = us, .gbps = gbps, .gflops = gflops });
    }
    const std::array<Compute::BufferId, 3> toFree { w, x, *y };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Benchmarks `fusedSwiGluQ80` (`512x2048`).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
void benchFusedSwiGluQ80(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t rows = 512;
    constexpr std::size_t cols = 2048;
    const std::size_t wBytes = rows * tensorRowBytes(Gguf::TensorType::Q8_0, cols);
    const Compute::BufferId wg = allocFilledWeights(backend, Gguf::TensorType::Q8_0, wBytes);
    const Compute::BufferId wu = allocFilledWeights(backend, Gguf::TensorType::Q8_0, wBytes);
    const Compute::BufferId x = allocFilledFloats(backend, cols, 0.1F);
    const std::expected<Compute::BufferId, Compute::ErrorCode> y = backend.allocate(rows * sizeof(float));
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
    const std::array<Compute::BufferId, 4> toFree { wg, wu, x, y.value_or(Compute::invalidBufferId) };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Benchmarks Qwen4 Hyper-Connection Q8_0 up-combine, MoE router, HC norm, and argmax.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
void benchDenseWave2Ops(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t hc = 4;
    constexpr std::size_t hidden = 2048;
    constexpr std::size_t loDim = 256;
    const std::size_t upBytes = hc * hidden * tensorRowBytes(Gguf::TensorType::Q8_0, loDim);
    const Compute::BufferId resHc = allocFilledFloats(backend, hc * hidden, 0.1F);
    const Compute::BufferId loInj = allocFilledFloats(backend, loDim + hc, 0.1F);
    const Compute::BufferId upW = allocFilledWeights(backend, Gguf::TensorType::Q8_0, upBytes);
    const std::expected<Compute::BufferId, Compute::ErrorCode> dst = backend.allocate(hidden * sizeof(float));
    if (resHc != Compute::invalidBufferId && loInj != Compute::invalidBufferId && upW != Compute::invalidBufferId && dst) {
        const double us = timeKernelBurst(backend, *dst, 4, itersFor(upBytes, targetBytes, 10, 120), [&]() {
            return backend.hcUpCombineQ80(*dst, resHc, upW, loInj, hc, hidden, loDim, 1).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "hc_up_combine_q8_0", .shape = "4x2048x256", .batch = 1, .usPerIter = us, .gbps = static_cast<double>(upBytes) / (us * 1e-6) / 1e9 });
        }
    }
    const std::array<Compute::BufferId, 4> hcFree { resHc, loInj, upW, dst.value_or(Compute::invalidBufferId) };
    releaseComputeBuffers(backend, hcFree);

    constexpr std::size_t nExp = 256;
    constexpr std::size_t topK = 8;
    const Compute::BufferId rLogits = allocFilledFloats(backend, nExp, 1.0F);
    const std::expected<Compute::BufferId, Compute::ErrorCode> rIds = backend.allocate(topK * sizeof(std::uint32_t));
    const std::expected<Compute::BufferId, Compute::ErrorCode> rWs = backend.allocate(topK * sizeof(float));
    if (rLogits != Compute::invalidBufferId && rIds && rWs) {
        const double us = timeKernelBurst(backend, *rWs, 8, 200, [&]() {
            return backend.moeTopKRouter(*rIds, *rWs, rLogits, nExp, topK, 1).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "moe_topk_router", .shape = "256->8", .batch = 1, .usPerIter = us });
        }
    }
    const std::array<Compute::BufferId, 3> rFree { rLogits, rIds.value_or(Compute::invalidBufferId), rWs.value_or(Compute::invalidBufferId) };
    releaseComputeBuffers(backend, rFree);
}

/// @brief Benchmarks `hcResidualInjectAndNorm` and vocabulary `argmax`.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
void benchDenseNormAndArgmax(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t hc = 4;
    constexpr std::size_t hidden = 2048;
    constexpr std::size_t loDim = 256;
    const Compute::BufferId resHc = allocFilledFloats(backend, hc * hidden, 0.05F);
    const std::expected<Compute::BufferId, Compute::ErrorCode> normOut = backend.allocate(hc * hidden * sizeof(float));
    const Compute::BufferId blkOut = allocFilledFloats(backend, hidden, 0.05F);
    const Compute::BufferId loInj = allocFilledFloats(backend, loDim + hc, 0.05F);
    const Compute::BufferId nw = allocFilledFloats(backend, hc * hidden, 0.5F);
    if (resHc != Compute::invalidBufferId && normOut && blkOut != Compute::invalidBufferId && loInj != Compute::invalidBufferId && nw != Compute::invalidBufferId) {
        const std::size_t bytes = (hc * hidden * 3 + hidden) * sizeof(float);
        const double us = timeKernelBurst(backend, *normOut, 8, 200, [&]() {
            return backend.hcResidualInjectAndNorm(*normOut, *normOut, blkOut, loInj, nw, loDim, hc, hidden, false, 1e-6F, hc, 1).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "hc_inj_and_norm", .shape = "4x2048", .batch = 1, .usPerIter = us, .gbps = static_cast<double>(bytes) / (us * 1e-6) / 1e9 });
        }
    }
    const std::array<Compute::BufferId, 5> nFree { resHc, normOut.value_or(Compute::invalidBufferId), blkOut, loInj, nw };
    releaseComputeBuffers(backend, nFree);

    constexpr std::size_t vocab = 248320;
    const Compute::BufferId logits = allocFilledFloats(backend, vocab, 0.25F);
    const std::expected<Compute::BufferId, Compute::ErrorCode> outVal = backend.allocate(sizeof(float));
    const std::expected<Compute::BufferId, Compute::ErrorCode> outIdx = backend.allocate(sizeof(std::uint32_t));
    if (logits != Compute::invalidBufferId && outVal && outIdx) {
        const std::size_t bytes = vocab * sizeof(float);
        const double us = timeKernelBurst(backend, *outIdx, 4, itersFor(bytes, targetBytes, 10, 120), [&]() {
            return backend.argmax(*outVal, *outIdx, logits, vocab).has_value();
        });
        if (us > 0.0) {
            recordAndPrint(report, BenchRecord { .suite = "dense", .name = "argmax", .shape = "248320", .batch = 1, .usPerIter = us, .gbps = static_cast<double>(bytes) / (us * 1e-6) / 1e9 });
        }
    }
    const std::array<Compute::BufferId, 3> aFree { logits, outVal.value_or(Compute::invalidBufferId), outIdx.value_or(Compute::invalidBufferId) };
    releaseComputeBuffers(backend, aFree);
}

/// @brief Sweeps dense quantized GEMV/GEMM kernels across representative LLM shapes and batch sizes.
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target total bytes per burst.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
void runDenseSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    static constexpr std::array<MatrixShape, 3> shapes { { { 4096, 2048 }, { 8192, 2048 }, { 32768, 2048 } } };
    static constexpr std::array<Gguf::TensorType, 4> types {
        Gguf::TensorType::Q4_K, Gguf::TensorType::Q5_K, Gguf::TensorType::Q6_K, Gguf::TensorType::Q8_0
    };
    for (const MatrixShape& sh : shapes) {
        for (const Gguf::TensorType ty : types) {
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
        benchDenseSingleDecode(backend, sh, Gguf::TensorType::Q8_0, targetBytes, report);
    }
    benchFusedSwiGluQ80(backend, targetBytes, report);
    benchDenseSingleDecode(backend, MatrixShape { 256, 2048 }, Gguf::TensorType::F32, targetBytes, report);
    benchDenseSingleDecode(backend, MatrixShape { 1, 2048 }, Gguf::TensorType::F32, targetBytes, report);
    benchDenseWave2Ops(backend, targetBytes, report);
    benchDenseNormAndArgmax(backend, targetBytes, report);
}

/// @brief Shape descriptor for MoE sweeps.
struct MoeShape {
    std::string_view label; ///< Display label.
    std::size_t rows; ///< Per-expert output rows.
    std::size_t cols; ///< Per-expert input columns.
    bool isGateUp; ///< `true` for gate+up fused SwiGLU.
};

/// @brief Device buffers allocated for one MoE shape sweep.
struct MoeBuffers {
    Compute::BufferId x { Compute::invalidBufferId }; ///< Input activations.
    Compute::BufferId dst { Compute::invalidBufferId }; ///< Output activations.
    Compute::BufferId expIds { Compute::invalidBufferId }; ///< Expert ID table.
    Compute::BufferId expOff { Compute::invalidBufferId }; ///< CSR expert offsets.
    Compute::BufferId sortedSlots { Compute::invalidBufferId }; ///< CSR sorted slot map.
};

/// @brief Parameters bundled for one MoE `(shape, type)` sweep.
struct MoeSweepParams {
    const MoeShape* shape { nullptr }; ///< MoE shape descriptor.
    const MoeBuffers* bufs { nullptr }; ///< Shared device buffers.
    Gguf::TensorType type { Gguf::TensorType::Q4_K }; ///< Quantization format.
    Compute::BufferId wGate { Compute::invalidBufferId }; ///< Gate weight buffer.
    Compute::BufferId wUp { Compute::invalidBufferId }; ///< Optional up weight buffer.
    const std::vector<std::uint32_t>* idsHost { nullptr }; ///< Host expert assignment table.
    std::size_t targetBytes { 0 }; ///< Target memory traffic per burst.
};

/// @brief Counts distinct expert indices in the first `active` entries of `ids`.
/// @param[in] ids Host expert assignments.
/// @param[in] active Active assignment count.
/// @param[in] nExp Total expert count.
/// @return Number of unique experts touched.
/// @throws std::bad_alloc if bitset vector allocation fails.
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
void benchMoeTypeBatch(Compute::Backend& backend, const MoeSweepParams& p, BenchReport& report)
{
    constexpr std::size_t nExp = 256;
    constexpr std::size_t topK = 8;
    static constexpr std::array<std::size_t, 5> batches { 1, 2, 4, 8, 128 };
    const MoeShape& sh = *p.shape;
    const MoeBuffers& bufs = *p.bufs;
    const std::size_t oneExpBytes = sh.rows * tensorRowBytes(p.type, sh.cols);
    for (const std::size_t b : batches) {
        const std::size_t active = b * topK;
        const std::size_t readBytes = countUniqueExperts(*p.idsHost, active, nExp) * oneExpBytes * (sh.isGateUp ? 2ULL : 1ULL);
        const std::size_t iters = itersFor(readBytes, p.targetBytes, 3, 60);
        if (b >= 2) {
            (void)backend.moeBuildExpertSchedule(bufs.expOff, bufs.sortedSlots, bufs.expIds, active, nExp);
        }
        const double us = timeKernelBurst(backend, bufs.dst, 2, iters, [&]() {
            if (b == 1) {
                return sh.isGateUp
                    ? backend.moeFusedSwiGlu(bufs.dst, p.wGate, p.wUp, p.type, bufs.x, bufs.expIds, sh.rows, sh.cols, active, topK).has_value()
                    : backend.moeMatVec(bufs.dst, p.wGate, p.type, bufs.x, bufs.expIds, sh.rows, sh.cols, active, true, 1).has_value();
            }
            return sh.isGateUp
                ? backend.moeGroupedFusedSwiGlu(bufs.dst, p.wGate, p.wUp, p.type, bufs.x, bufs.expIds, bufs.expOff, bufs.sortedSlots, sh.rows, sh.cols, nExp, active, topK).has_value()
                : backend.moeGroupedMatMul(bufs.dst, p.wGate, p.type, bufs.x, bufs.expIds, bufs.expOff, bufs.sortedSlots, sh.rows, sh.cols, nExp, active, 1).has_value();
        });
        if (us > 0.0) {
            const double gbps = static_cast<double>(readBytes) / (us * 1e-6) / 1e9;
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
void benchMoeShape(
    Compute::Backend& backend,
    const MoeShape& sh,
    const std::vector<std::uint32_t>& idsHost,
    std::size_t targetBytes,
    BenchReport& report)
{
    constexpr std::size_t nExp = 256;
    constexpr std::size_t maxBatch = 128;
    constexpr std::size_t maxActive = maxBatch * 8;
    static constexpr std::array<Gguf::TensorType, 4> types {
        Gguf::TensorType::Q4_K, Gguf::TensorType::Q5_K, Gguf::TensorType::Q6_K, Gguf::TensorType::IQ4_XS
    };
    const MoeBuffers bufs {
        .x = allocFilledFloats(backend, (sh.isGateUp ? maxBatch : maxActive) * sh.cols, 0.1F),
        .dst = backend.allocate(maxActive * sh.rows * sizeof(float)).value_or(Compute::invalidBufferId),
        .expIds = backend.allocate(maxActive * sizeof(std::uint32_t)).value_or(Compute::invalidBufferId),
        .expOff = backend.allocate((nExp + 1) * sizeof(std::uint32_t)).value_or(Compute::invalidBufferId),
        .sortedSlots = backend.allocate(maxActive * sizeof(std::uint32_t)).value_or(Compute::invalidBufferId),
    };
    const std::array<Compute::BufferId, 5> toFree { bufs.x, bufs.dst, bufs.expIds, bufs.expOff, bufs.sortedSlots };
    if (std::any_of(toFree.begin(), toFree.end(), [](Compute::BufferId id) noexcept { return id == Compute::invalidBufferId; })) {
        releaseComputeBuffers(backend, toFree);
        return;
    }
    (void)backend.upload(bufs.expIds, std::as_bytes(std::span(idsHost)));
    for (const Gguf::TensorType ty : types) {
        if (sh.isGateUp && ty == Gguf::TensorType::Q6_K) {
            continue;
        }
        const std::size_t totalW = nExp * sh.rows * tensorRowBytes(ty, sh.cols);
        const Compute::BufferId wGate = allocFilledWeights(backend, ty, totalW);
        const Compute::BufferId wUp = sh.isGateUp ? allocFilledWeights(backend, ty, totalW) : Compute::invalidBufferId;
        if (wGate != Compute::invalidBufferId && (!sh.isGateUp || wUp != Compute::invalidBufferId)) {
            const MoeSweepParams p { .shape = &sh, .bufs = &bufs, .type = ty, .wGate = wGate, .wUp = wUp, .idsHost = &idsHost, .targetBytes = targetBytes };
            benchMoeTypeBatch(backend, p, report);
        }
        const std::array<Compute::BufferId, 2> wFree { wGate, wUp };
        releaseComputeBuffers(backend, wFree);
    }
    releaseComputeBuffers(backend, toFree);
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

/// @brief Attention head configuration for dense vs QSA benchmarks.
struct AttnCfg {
    std::string_view label; ///< Display label.
    std::size_t qHeads; ///< Query head count.
    std::size_t kvHeads; ///< Key/value head count.
};

/// @brief Device buffers allocated for one attention configuration sweep.
struct AttnBuffers {
    Compute::BufferId kCache { Compute::invalidBufferId }; ///< Quantised key cache.
    Compute::BufferId vCache { Compute::invalidBufferId }; ///< Quantised value cache.
    Compute::BufferId qDec { Compute::invalidBufferId }; ///< Decode query vector.
    Compute::BufferId outDec { Compute::invalidBufferId }; ///< Decode output vector.
    Compute::BufferId qPre { Compute::invalidBufferId }; ///< Prefill query matrix.
    Compute::BufferId outPre { Compute::invalidBufferId }; ///< Prefill output matrix.
    Compute::BufferId idxKRaw { Compute::invalidBufferId }; ///< Raw QSA index keys.
    Compute::BufferId idxQPre { Compute::invalidBufferId }; ///< Prefill QSA index queries.
    Compute::BufferId idxKNorm { Compute::invalidBufferId }; ///< QSA key norm weights.
    Compute::BufferId idxRing { Compute::invalidBufferId }; ///< QSA pooling ring buffer.
    Compute::BufferId idxPool { Compute::invalidBufferId }; ///< Pooled QSA key buffer.
    Compute::BufferId selIdx { Compute::invalidBufferId }; ///< Selected sparse block indices.
    Compute::BufferId selCnt { Compute::invalidBufferId }; ///< Selected sparse block counts.
};

/// @brief Releases all buffers inside `AttnBuffers`.
/// @param[in,out] backend Active compute backend.
/// @param[in] b Buffer bundle.
/// @throws None (noexcept).
void freeAttnBuffers(Compute::Backend& backend, const AttnBuffers& b) noexcept
{
    const std::array<Compute::BufferId, 13> all {
        b.kCache, b.vCache, b.qDec, b.outDec, b.qPre, b.outPre,
        b.idxKRaw, b.idxQPre, b.idxKNorm, b.idxRing, b.idxPool, b.selIdx, b.selCnt
    };
    releaseComputeBuffers(backend, all);
}

/// @brief Checks whether every handle in `AttnBuffers` is valid.
/// @param[in] b Buffer bundle.
/// @return `true` when all 13 buffers are allocated.
/// @throws None (noexcept).
[[nodiscard]] bool attnBuffersValid(const AttnBuffers& b) noexcept
{
    const std::array<Compute::BufferId, 13> all {
        b.kCache, b.vCache, b.qDec, b.outDec, b.qPre, b.outPre,
        b.idxKRaw, b.idxQPre, b.idxKNorm, b.idxRing, b.idxPool, b.selIdx, b.selCnt
    };
    return std::all_of(all.begin(), all.end(), [](Compute::BufferId id) noexcept { return id != Compute::invalidBufferId; });
}

/// @brief Runs decode attention kernels for one `(cfg, sl)` point.
/// @param[in,out] backend Active compute backend.
/// @param[in] cfg Attention head configuration.
/// @param[in] b Allocated attention buffers.
/// @param[in] sl Sequence length.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if formatting shape labels fails.
void benchAttentionDecode(
    Compute::Backend& backend,
    const AttnCfg& cfg,
    const AttnBuffers& b,
    std::size_t sl,
    BenchReport& report)
{
    constexpr std::size_t headDim = 256;
    constexpr std::size_t cr = 4;
    constexpr std::size_t topK = 2048;
    constexpr std::size_t maxSel = (topK / cr) * cr + (cr - 1);
    const std::size_t rowBytes = Compute::kvCacheRowBytes(Compute::KvCacheType::Q4_0, cfg.kvHeads * headDim);
    const float scale = 1.0F / std::sqrt(static_cast<float>(headDim));
    const std::string sh = std::string(cfg.label) + "_s" + std::to_string(sl);
    const double dUs = timeKernelBurst(backend, b.outDec, 2, 10, [&]() {
        return backend.gqaAttention(b.outDec, b.qDec, b.kCache, b.vCache, cfg.qHeads, cfg.kvHeads, headDim, sl, scale, Compute::KvCacheType::Q4_0).has_value();
    });
    if (dUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "decode_dense_q4_0", .shape = sh, .batch = 1, .usPerIter = dUs, .gbps = (static_cast<double>(sl * rowBytes) * 2.0) / (dUs * 1e-6) / 1e9 });
    }
    const double qsUs = timeKernelBurst(backend, b.selCnt, 2, 10, [&]() {
        return backend.qsaScoreAndSelectTopK(b.selIdx, b.selCnt, b.idxQPre, b.idxPool, sl - 1, 1, 4, 128, cr, topK).has_value();
    });
    if (qsUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_score_topk_dec", .shape = sh, .batch = 1, .usPerIter = qsUs });
    }
    const double spUs = timeKernelBurst(backend, b.outDec, 2, 10, [&]() {
        return backend.gqaAttentionSparse(b.outDec, b.qDec, b.kCache, b.vCache, b.selIdx, b.selCnt, cfg.qHeads, cfg.kvHeads, headDim, maxSel, scale, Compute::KvCacheType::Q4_0).has_value();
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
void benchAttentionPrefill(
    Compute::Backend& backend,
    const AttnCfg& cfg,
    const AttnBuffers& b,
    std::size_t sl,
    BenchReport& report)
{
    constexpr std::size_t headDim = 256;
    constexpr std::size_t cr = 4;
    constexpr std::size_t topK = 2048;
    constexpr std::size_t maxSel = (topK / cr) * cr + (cr - 1);
    const float scale = 1.0F / std::sqrt(static_cast<float>(headDim));
    const std::string sh = std::string(cfg.label) + "_s" + std::to_string(sl);
    const double pdUs = timeKernelBurst(backend, b.outPre, 1, 3, [&]() {
        return backend.gqaAttentionBatch(b.outPre, b.qPre, b.kCache, b.vCache, cfg.qHeads, cfg.kvHeads, headDim, sl, 512, scale, Compute::KvCacheType::Q4_0).has_value();
    });
    if (pdUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "prefill_dense_q4_0", .shape = sh, .batch = 512, .usPerIter = pdUs });
    }
    const double ppUs = timeKernelBurst(backend, b.idxPool, 1, 5, [&]() {
        return backend.qsaAppendAndPoolKeys(b.idxPool, b.idxRing, b.idxKRaw, b.idxKNorm, sl, 512, 128, cr, 0, 10000000.0F, 64, 1e-6F).has_value();
    });
    if (ppUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_pool_keys", .shape = sh, .batch = 512, .usPerIter = ppUs });
    }
    const double psUs = timeKernelBurst(backend, b.selCnt, 1, 3, [&]() {
        return backend.qsaScoreAndSelectTopK(b.selIdx, b.selCnt, b.idxQPre, b.idxPool, sl, 512, 4, 128, cr, topK).has_value();
    });
    if (psUs > 0.0) {
        recordAndPrint(report, BenchRecord { .suite = "attn", .name = "qsa_score_topk_pre", .shape = sh, .batch = 512, .usPerIter = psUs });
    }
    const double pSpUs = timeKernelBurst(backend, b.outPre, 1, 3, [&]() {
        return backend.gqaAttentionBatchSparse(b.outPre, b.qPre, b.kCache, b.vCache, b.selIdx, b.selCnt, maxSel, cfg.qHeads, cfg.kvHeads, headDim, 512, scale, Compute::KvCacheType::Q4_0).has_value();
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
void benchAttentionPoint(
    Compute::Backend& backend,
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
void runAttentionSuite(Compute::Backend& backend, BenchReport& report)
{
    constexpr std::size_t headDim = 256;
    constexpr std::size_t idxHeads = 4;
    constexpr std::size_t idxDim = 128;
    constexpr std::size_t cr = 4;
    constexpr std::size_t maxSel = (2048 / cr) * cr + (cr - 1);
    constexpr std::size_t maxSeq = 32768 + 512;
    constexpr std::size_t maxPools = maxSeq / cr + 1;
    static constexpr std::array<AttnCfg, 2> cfgs { { { "pp_16q2kv", 16, 2 }, { "tp_8q1kv", 8, 1 } } };
    static constexpr std::array<std::size_t, 3> seqLens { 8192, 16384, 32768 };

    for (const AttnCfg& cfg : cfgs) {
        const std::size_t rowBytes = Compute::kvCacheRowBytes(Compute::KvCacheType::Q4_0, cfg.kvHeads * headDim);
        const AttnBuffers b {
            .kCache = allocFilledWeights(backend, Gguf::TensorType::Q4_0, maxSeq * rowBytes),
            .vCache = allocFilledWeights(backend, Gguf::TensorType::Q4_0, maxSeq * rowBytes),
            .qDec = allocFilledFloats(backend, cfg.qHeads * headDim, 0.1F),
            .outDec = backend.allocate(cfg.qHeads * headDim * sizeof(float)).value_or(Compute::invalidBufferId),
            .qPre = allocFilledFloats(backend, 512 * cfg.qHeads * headDim, 0.1F),
            .outPre = backend.allocate(512 * cfg.qHeads * headDim * sizeof(float)).value_or(Compute::invalidBufferId),
            .idxKRaw = allocFilledFloats(backend, 512 * idxDim, 0.1F),
            .idxQPre = allocFilledFloats(backend, 512 * idxHeads * idxDim, 0.1F),
            .idxKNorm = allocFilledFloats(backend, idxDim, 1.0F),
            .idxRing = allocFilledFloats(backend, 16 * idxDim, 0.1F),
            .idxPool = allocFilledWeights(backend, Gguf::TensorType::F16, maxPools * idxDim * sizeof(std::uint16_t)),
            .selIdx = backend.allocate(512 * maxSel * sizeof(std::uint32_t)).value_or(Compute::invalidBufferId),
            .selCnt = backend.allocate(512 * sizeof(std::uint32_t)).value_or(Compute::invalidBufferId),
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
void benchDeltaNetHeads(Compute::Backend& backend, std::size_t nh, BenchReport& report)
{
    constexpr std::size_t headDim = 128;
    static constexpr std::array<std::size_t, 4> batches { 1, 4, 64, 512 };
    const std::size_t maxB = batches.back();
    const Compute::BufferId state = allocFilledFloats(backend, nh * headDim * headDim, 0.05F);
    const Compute::BufferId q = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
    const Compute::BufferId k = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
    const Compute::BufferId v = allocFilledFloats(backend, maxB * nh * headDim, 0.1F);
    const Compute::BufferId dec = allocFilledFloats(backend, maxB * nh, 0.9F);
    const Compute::BufferId beta = allocFilledFloats(backend, maxB * nh, 0.2F);
    const Compute::BufferId out = backend.allocate(maxB * nh * headDim * sizeof(float)).value_or(Compute::invalidBufferId);
    const std::array<Compute::BufferId, 7> all { state, q, k, v, dec, beta, out };
    if (std::all_of(all.begin(), all.end(), [](Compute::BufferId id) noexcept { return id != Compute::invalidBufferId; })) {
        const std::string sh = std::to_string(nh) + "hxd" + std::to_string(headDim);
        for (const std::size_t b : batches) {
            const double us = timeKernelBurst(backend, out, 2, (b >= 64) ? 5U : 20U, [&]() {
                return (b == 1)
                    ? backend.gatedDeltaNetStep(out, state, q, k, v, dec, beta, nh, headDim).has_value()
                    : backend.gatedDeltaNetBatch(out, state, q, k, v, dec, beta, nh, headDim, b).has_value();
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
void runDeltaNetSuite(Compute::Backend& backend, BenchReport& report)
{
    benchDeltaNetHeads(backend, 32, report);
    benchDeltaNetHeads(backend, 16, report);
}

/// @brief Benchmarks host-device PCIe upload and download latency/bandwidth.
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
void runPcieSuite(Compute::Backend& backend, BenchReport& report)
{
    static constexpr std::array<std::size_t, 6> sizes {
        8ULL * 1024ULL, 32ULL * 1024ULL, 256ULL * 1024ULL,
        1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL, 16ULL * 1024ULL * 1024ULL
    };
    for (const std::size_t sz : sizes) {
        std::vector<std::byte> host(sz, std::byte { 0x42 });
        const std::expected<Compute::BufferId, Compute::ErrorCode> dev = backend.allocate(sz);
        if (!dev) {
            continue;
        }
        const std::size_t iters = (sz <= 256ULL * 1024ULL) ? 100U : ((sz <= 1024ULL * 1024ULL) ? 40U : 10U);
        const std::string label = (sz < 1024ULL * 1024ULL)
            ? (std::to_string(sz / 1024ULL) + "KiB")
            : (std::to_string(sz / (1024ULL * 1024ULL)) + "MiB");

        (void)backend.upload(*dev, host);
        const SteadyClock::time_point u0 = SteadyClock::now();
        for (std::size_t i = 0; i < iters; ++i) {
            (void)backend.upload(*dev, host);
        }
        const double uUs = std::chrono::duration<double, std::micro>(SteadyClock::now() - u0).count() / static_cast<double>(iters);
        recordAndPrint(report, BenchRecord { .suite = "pcie", .name = "upload", .shape = label, .batch = 1, .usPerIter = uUs, .gbps = static_cast<double>(sz) / (uUs * 1e-6) / 1e9 });

        (void)backend.download(*dev, host);
        const SteadyClock::time_point d0 = SteadyClock::now();
        for (std::size_t i = 0; i < iters; ++i) {
            (void)backend.download(*dev, host);
        }
        const double dUs = std::chrono::duration<double, std::micro>(SteadyClock::now() - d0).count() / static_cast<double>(iters);
        recordAndPrint(report, BenchRecord { .suite = "pcie", .name = "download", .shape = label, .batch = 1, .usPerIter = dUs, .gbps = static_cast<double>(sz) / (dUs * 1e-6) / 1e9 });
        releaseComputeBufferId(backend, *dev);
    }
}

/// @brief Benchmarks a single native `F16` GEMV/GEMM shape.
/// @param[in,out] backend Active compute backend.
/// @param[in] sh Matrix shape.
/// @param[in] batch Batch size.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Benchmark report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
void benchF16Shape(
    Compute::Backend& backend,
    const MatrixShape& sh,
    std::size_t batch,
    std::size_t targetBytes,
    BenchReport& report)
{
    const std::size_t wBytes = sh.rows * sh.cols * sizeof(std::uint16_t);
    const Compute::BufferId w = allocFilledWeights(backend, Gguf::TensorType::F16, wBytes);
    const Compute::BufferId x = allocFilledFloats(backend, batch * sh.cols);
    const Compute::BufferId y = backend.allocate(batch * sh.rows * sizeof(float)).value_or(Compute::invalidBufferId);
    const std::array<Compute::BufferId, 3> all { w, x, y };
    if (w != Compute::invalidBufferId && x != Compute::invalidBufferId && y != Compute::invalidBufferId) {
        const std::size_t traffic = wBytes + (batch * (sh.cols + sh.rows) * sizeof(float));
        const double flops = 2.0 * static_cast<double>(batch) * static_cast<double>(sh.rows) * static_cast<double>(sh.cols);
        const double us = timeKernelBurst(backend, y, 3, itersFor(traffic, targetBytes, 5, 200), [&]() {
            return (batch == 1)
                ? backend.matVecF16(y, w, x, sh.rows, sh.cols).has_value()
                : backend.matMatF16(y, w, x, sh.rows, sh.cols, batch).has_value();
        });
        if (us > 0.0) {
            const double sec = us * 1e-6;
            const double gbps = static_cast<double>(traffic) / sec / 1e9;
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
void runF16HcSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    benchF16Shape(backend, MatrixShape { 2048, 2048 }, 1, targetBytes, report);
    benchF16Shape(backend, MatrixShape { 2048, 2048 }, 512, targetBytes, report);
    benchF16Shape(backend, MatrixShape { 8192, 2048 }, 512, targetBytes, report);

    constexpr std::size_t hcCount = 4;
    constexpr std::size_t hiddenDim = 2048;
    constexpr std::size_t loDim = 32;
    constexpr std::size_t loStride = 36;
    static constexpr std::array<std::size_t, 2> batches { 1, 512 };
    for (const std::size_t batch : batches) {
        const std::size_t wBytes = hcCount * hiddenDim * loDim * sizeof(std::uint16_t);
        const Compute::BufferId w = allocFilledWeights(backend, Gguf::TensorType::F16, wBytes);
        const Compute::BufferId rh = allocFilledFloats(backend, batch * hcCount * hiddenDim);
        const Compute::BufferId lo = allocFilledFloats(backend, batch * loStride);
        const Compute::BufferId dst = backend.allocate(batch * hiddenDim * sizeof(float)).value_or(Compute::invalidBufferId);
        const std::array<Compute::BufferId, 4> all { w, rh, lo, dst };
        if (w != Compute::invalidBufferId && rh != Compute::invalidBufferId && lo != Compute::invalidBufferId && dst != Compute::invalidBufferId) {
            const std::size_t traffic = wBytes + (batch * (hcCount + 1) * hiddenDim + batch * loDim) * sizeof(float);
            const double flops = 2.0 * static_cast<double>(batch) * static_cast<double>(hcCount) * static_cast<double>(hiddenDim) * static_cast<double>(loDim);
            const double us = timeKernelBurst(backend, dst, 3, itersFor(traffic, targetBytes, 5, 200), [&]() {
                return backend.hcUpCombine(dst, rh, w, lo, hcCount, hiddenDim, loDim, loStride, batch).has_value();
            });
            if (us > 0.0) {
                const double sec = us * 1e-6;
                recordAndPrint(report, BenchRecord { .suite = "f16hc", .name = "hc_up_combine", .shape = "4x2048x32", .batch = batch, .usPerIter = us, .gbps = static_cast<double>(traffic) / sec / 1e9, .gflops = flops / sec / 1e9 });
            }
        }
        releaseComputeBuffers(backend, all);
    }
}

/// @brief Benchmarks tiered `Q4_K` MoE decode (VRAM vs 50% pinned host).
/// @param[in,out] backend Active compute backend.
/// @param[in] targetBytes Target memory traffic per burst.
/// @param[in,out] report Benchmark report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
void benchTieredMoeDecode(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t numExp = 256;
    constexpr std::size_t topK = 8;
    constexpr std::size_t rows = 512;
    constexpr std::size_t cols = 2048;
    constexpr std::size_t expBytes = rows * (cols / 256) * 144ULL;
    constexpr std::size_t halfExp = numExp / 2;
    const Compute::BufferId wVram = allocFilledWeights(backend, Gguf::TensorType::Q4_K, halfExp * expBytes);
    const Compute::BufferId wHost = backend.allocateTiered(halfExp * expBytes, Compute::MemoryTier::PinnedHostZeroCopy, true).value_or(Compute::invalidBufferId);
    const Compute::BufferId x = allocFilledFloats(backend, cols);
    const Compute::BufferId y = backend.allocate(topK * rows * sizeof(float)).value_or(Compute::invalidBufferId);
    const Compute::BufferId idsBuf = backend.allocate(topK * sizeof(std::uint32_t)).value_or(Compute::invalidBufferId);
    const Compute::BufferId rmBuf = backend.allocate(numExp * sizeof(std::int32_t)).value_or(Compute::invalidBufferId);
    const std::array<Compute::BufferId, 6> all { wVram, wHost, x, y, idsBuf, rmBuf };
    if (std::all_of(all.begin(), all.end(), [](Compute::BufferId id) noexcept { return id != Compute::invalidBufferId; })) {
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
        const double us = timeKernelBurst(backend, y, 3, itersFor(traffic, targetBytes, 5, 100), [&]() {
            return backend.moeMatVecTiered(y, wVram, wHost, rmBuf, Gguf::TensorType::Q4_K, x, idsBuf, rows, cols, topK, false).has_value();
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
void runTieredPleSuite(Compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    benchTieredMoeDecode(backend, targetBytes, report);
    constexpr std::size_t hc = 4;
    constexpr std::size_t h = 2048;
    constexpr std::size_t hcDim = hc * h;
    constexpr std::size_t kern = 4;
    constexpr std::size_t dil = 3;
    constexpr std::size_t histLen = (kern - 1) * dil;
    static constexpr std::array<std::size_t, 2> batches { 1, 512 };
    for (const std::size_t batch : batches) {
        const Compute::BufferId resHc = allocFilledFloats(backend, batch * hcDim);
        const Compute::BufferId key = allocFilledFloats(backend, batch * hcDim);
        const Compute::BufferId val = allocFilledFloats(backend, batch * h);
        const Compute::BufferId kn = allocFilledFloats(backend, hcDim);
        const Compute::BufferId qn = allocFilledFloats(backend, hcDim);
        const Compute::BufferId gated = backend.allocate(batch * hcDim * sizeof(float)).value_or(Compute::invalidBufferId);
        const Compute::BufferId convIn = allocFilledFloats(backend, batch * hcDim);
        const Compute::BufferId ring = allocFilledFloats(backend, histLen * hcDim);
        const Compute::BufferId cw = allocFilledFloats(backend, hcDim * kern);
        const std::array<Compute::BufferId, 9> all { resHc, key, val, kn, qn, gated, convIn, ring, cw };
        if (std::all_of(all.begin(), all.end(), [](Compute::BufferId id) noexcept { return id != Compute::invalidBufferId; })) {
            const std::size_t traffic = (batch * hcDim * 6 + hcDim * kern + histLen * hcDim) * sizeof(float);
            const double us = timeKernelBurst(backend, resHc, 3, itersFor(traffic, targetBytes, 5, 100), [&]() {
                return backend.pleNormGate(gated, resHc, key, val, kn, qn, hc, h, batch, 1e-6F).has_value()
                    && backend.pleCircularConv1dAdd(resHc, gated, convIn, ring, cw, hcDim, histLen, 0, kern, dil, batch).has_value();
            });
            if (us > 0.0) {
                recordAndPrint(report, BenchRecord { .suite = "ple_moe", .name = "ple_on_device", .shape = "4x2048_k4d3", .batch = batch, .usPerIter = us, .gbps = static_cast<double>(traffic) / (us * 1e-6) / 1e9 });
            }
        }
        releaseComputeBuffers(backend, all);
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
    if (!ofs) {
        return false;
    }
    ofs << "{\n"
        << "  \"backend\": \"" << report.backendName << "\",\n"
        << "  \"device\": \"" << report.deviceName << "\",\n"
        << "  \"kernel_profile\": \"" << report.kernelProfile << "\",\n"
        << "  \"bw_max_copy_gbps\": " << std::fixed << std::setprecision(2) << report.bwMaxCopyGbps << ",\n"
        << "  \"bw_max_add_gbps\": " << std::fixed << std::setprecision(2) << report.bwMaxAddGbps << ",\n"
        << "  \"bw_max_gbps\": " << std::fixed << std::setprecision(2) << report.bwMaxGbps << ",\n"
        << "  \"records\": [\n";
    for (std::size_t i = 0; i < report.records.size(); ++i) {
        const BenchRecord& r = report.records[i];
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

/// @brief Creates the requested OpenCL or CPU compute backend.
/// @param[in] opts Parsed benchmark options.
/// @return Shared backend handle, or `nullptr` if OpenCL was required but unavailable.
/// @throws std::bad_alloc if backend allocation fails.
[[nodiscard]] std::shared_ptr<Compute::Backend> createBenchBackend(const BenchOptions& opts)
{
    if (opts.backendMode != BackendMode::Cpu) {
        const OpenCL::DeviceSelection sel {
            .deviceIndex = opts.deviceIndex,
            .kernelProfile = opts.kernelProfile,
            .profileOverride = opts.profileOverride
        };
        std::expected<std::unique_ptr<OpenCL::OpenCLBackend>, Compute::ErrorCode> ocl = OpenCL::OpenCLBackend::create(sel);
        if (ocl) {
            return std::shared_ptr<Compute::Backend>(std::move(*ocl));
        }
        if (opts.backendMode == BackendMode::OpenCL) {
            std::cerr << "OpenCL backend requested but unavailable\n";
            return nullptr;
        }
    }
    return std::make_shared<Compute::CpuBackend>(Compute::CpuOptions {
        .profile = opts.kernelProfile,
        .profileOverride = opts.profileOverride });
}

/// @brief Runs all suites enabled by `opts.suite`.
/// @param[in] opts Parsed CLI options.
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Benchmark report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
void runSelectedSuites(const BenchOptions& opts, Compute::Backend& backend, BenchReport& report)
{
    const std::size_t targetBytes = opts.targetMib * 1024ULL * 1024ULL;
    if (suiteEnabled(opts.suite, "bw")) {
        runBandwidthSuite(backend, targetBytes, report);
    }
    if (suiteEnabled(opts.suite, "dense")) {
        runDenseSuite(backend, targetBytes, report);
    }
    if (suiteEnabled(opts.suite, "f16hc") || suiteEnabled(opts.suite, "dense")) {
        runF16HcSuite(backend, targetBytes, report);
    }
    if (suiteEnabled(opts.suite, "ple_moe") || suiteEnabled(opts.suite, "moe")) {
        runTieredPleSuite(backend, targetBytes, report);
    }
    if (suiteEnabled(opts.suite, "moe")) {
        runMoeSuite(backend, targetBytes, report);
    }
    if (suiteEnabled(opts.suite, "attn")) {
        runAttentionSuite(backend, report);
    }
    if (suiteEnabled(opts.suite, "deltanet")) {
        runDeltaNetSuite(backend, report);
    }
    if (suiteEnabled(opts.suite, "pcie")) {
        runPcieSuite(backend, report);
    }
}

/// @brief Returns the leaked buffer count for known concrete backends.
/// @param[in] backend Active compute backend.
/// @return Count of still-live device buffers.
/// @throws None (noexcept).
[[nodiscard]] std::size_t leakedBufferCount(Compute::Backend& backend) noexcept
{
    if (OpenCL::OpenCLBackend* const ocl = dynamic_cast<OpenCL::OpenCLBackend*>(&backend)) {
        return ocl->liveBufferCount();
    }
    if (Compute::CpuBackend* const cpu = dynamic_cast<Compute::CpuBackend*>(&backend)) {
        return cpu->liveBufferCount();
    }
    return 0;
}

} // namespace herald::bench

/// @brief Entry point for `herald_bench` HAL roofline microbenchmark (`REQ-007-01`, `REQ-008`).
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return `EXIT_SUCCESS` on completion, `EXIT_FAILURE` on invalid args or backend failure.
/// @throws None.
int main(int argc, char* argv[])
{
    const std::optional<herald::bench::BenchOptions> opts = herald::bench::parseArgs(argc, argv);
    if (!opts || opts->showHelp) {
        herald::bench::printUsage();
        return opts ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    std::shared_ptr<Compute::Backend> backend = herald::bench::createBenchBackend(*opts);
    if (!backend) {
        return EXIT_FAILURE;
    }
    herald::bench::BenchReport report;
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
    herald::bench::runSelectedSuites(*opts, *backend, report);
    if (opts->jsonPath && !herald::bench::writeJson(report, *opts->jsonPath)) {
        std::cerr << "Failed to write JSON report to " << *opts->jsonPath << '\n';
        return EXIT_FAILURE;
    }
    if (herald::bench::leakedBufferCount(*backend) != 0) {
        std::cerr << "WARNING: leaked backend buffers\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
