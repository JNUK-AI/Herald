#pragma once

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

/// @brief Standalone HAL-level roofline microbenchmark over `compute::Backend` (`REQ-007-01`, `REQ-008`).
namespace herald::bench {

/// @brief Monotonic clock alias for benchmark latency timing (`REQ-008`).
using SteadyClock = std::chrono::steady_clock;

/// @brief Releases a `compute::Backend` device buffer and resets its handle (`REQ-008`).
/// @param[in,out] backend Active compute backend owning the buffer.
/// @param[in,out] id Buffer identifier to release; reset to `compute::invalidBufferId`.
/// @throws None (noexcept).
/// @satisfies REQ-022-02
inline void releaseComputeBuffer(compute::Backend& backend, compute::BufferId& id) noexcept
{
    if (id != compute::invalidBufferId) {
        // misra-cpp23-exempt: MISRA-M23-004 (compute-hal-buffer-free) - compute::Backend HAL virtual method
        (void)backend.free(id);
        id = compute::invalidBufferId;
    }
}

/// @brief Releases a `compute::Backend` device buffer passed by value (`REQ-008`).
/// @param[in,out] backend Active compute backend owning the buffer.
/// @param[in] id Buffer identifier to release if valid.
/// @throws None (noexcept).
/// @satisfies REQ-022-02
inline void releaseComputeBufferId(compute::Backend& backend, compute::BufferId id) noexcept
{
    compute::BufferId localId = id;
    releaseComputeBuffer(backend, localId);
}

/// @brief Releases every valid buffer handle in a span.
/// @param[in,out] backend Active compute backend.
/// @param[in] ids Buffer handles to release.
/// @throws None (noexcept).
/// @satisfies REQ-022-02
inline void releaseComputeBuffers(compute::Backend& backend, std::span<const compute::BufferId> ids) noexcept
{
    for (const compute::BufferId id : ids) {
        releaseComputeBufferId(backend, id);
    }
}

/// @brief Requested compute backend selection mode.
/// @satisfies REQ-022-01
enum class BackendMode : std::uint8_t {
    Auto, ///< Prefer OpenCL, falling back to CPU.
    OpenCL, ///< Require OpenCL backend.
    Cpu ///< Force CPU reference backend.
};

/// @brief Parsed command-line options for `herald_bench`.
/// @satisfies REQ-022-01
struct BenchOptions {
    BackendMode backendMode { BackendMode::Auto }; ///< Backend selection mode.
    compute::KernelProfile kernelProfile { compute::KernelProfile::Auto }; ///< Kernel hierarchy mode.
    std::string profileOverride { }; ///< Optional explicit profile override string.
    std::size_t deviceIndex { 0 }; ///< OpenCL device index.
    std::size_t targetMib { 256 }; ///< Target bytes read per timed burst.
    std::string suite { "all" }; ///< Suite filter (`all|bw|dense|moe|attn|deltanet|pcie`).
    std::optional<std::string> jsonPath { }; ///< Optional JSON output file path.
    bool showHelp { false }; ///< Print usage and exit cleanly when `true`.
};

/// @brief Single recorded microbenchmark measurement row.
/// @satisfies REQ-022-09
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
/// @satisfies REQ-022-09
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
/// @satisfies REQ-022-04
struct MatrixShape {
    std::size_t rows { 0 }; ///< Output row count.
    std::size_t cols { 0 }; ///< Input column count.
};

/// @brief Arguments for a single dense `matVec` or `matMat` dispatch.
/// @satisfies REQ-022-04
struct DenseDispatchArgs {
    compute::BufferId dst { compute::invalidBufferId }; ///< Output buffer.
    compute::BufferId weights { compute::invalidBufferId }; ///< Weight buffer.
    compute::BufferId input { compute::invalidBufferId }; ///< Input buffer.
    gguf::TensorType type { gguf::TensorType::F32 }; ///< Quantization format.
    std::size_t rows { 0 }; ///< Output row count.
    std::size_t cols { 0 }; ///< Input column count.
    std::size_t batch { 1 }; ///< Batch size.
};

/// @brief Times `iters` back-to-back device enqueues synced with a single 4-byte readback.
/// @tparam Fn Callable returning `bool` (`true` on enqueue success).
/// @param[in,out] backend Active compute backend.
/// @param[in] syncBuf Buffer downloaded (4 bytes) to synchronize the command queue.
/// @param[in] warmupIters Discarded warm-up iterations to ramp GPU clocks.
/// @param[in] timedIters Measured iterations.
/// @param[in] fn Operation callback invoked once per iteration.
/// @return Average microseconds per timed iteration, or `-1.0` on error.
/// @throws None (assumes `fn` does not throw).
/// @satisfies REQ-022-03
template <typename Fn>
[[nodiscard]] double timeKernelBurst(
    compute::Backend& backend,
    compute::BufferId syncBuf,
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
    const double us                  = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return us / static_cast<double>(timedIters);
}
[[nodiscard]] std::size_t tensorRowBytes(gguf::TensorType type, std::size_t cols) noexcept;
[[nodiscard]] std::string_view typeLabel(gguf::TensorType type) noexcept;
[[nodiscard]] std::size_t itersFor(std::size_t bytesPerIter, std::size_t targetBytes, std::size_t minIters = 3, std::size_t maxIters = 200) noexcept;
void fillDeterministicPattern(std::vector<std::byte>& bytes) noexcept;
[[nodiscard]] compute::BufferId allocFilledFloats(compute::Backend& backend, std::size_t count, float scale = 0.1F);
[[nodiscard]] compute::BufferId allocFilledWeights(compute::Backend& backend, gguf::TensorType type, std::size_t totalBytes);
void recordAndPrint(BenchReport& report, BenchRecord rec);
void runDenseSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report);
void runMoeSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report);
void runAttentionSuite(compute::Backend& backend, BenchReport& report);
void runDeltaNetSuite(compute::Backend& backend, BenchReport& report);
void runPcieSuite(compute::Backend& backend, BenchReport& report);
void runF16HcSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report);
void runTieredPleSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report);

} // namespace herald::bench
