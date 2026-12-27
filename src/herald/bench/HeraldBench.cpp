// REQ-007-01, REQ-008.
#include "Benchmark.hpp"

namespace herald::bench {

/// @brief Prints CLI usage for `herald_bench`.
/// @throws None.
/// @satisfies REQ-022-01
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
/// @satisfies REQ-022-01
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
/// @satisfies REQ-022-01
[[nodiscard]] bool parseKernelProfile(std::string_view prof, BenchOptions& opts)
{
    if (prof == "auto") {
        opts.kernelProfile = compute::KernelProfile::Auto;
        opts.profileOverride.clear();
        return true;
    }
    if (prof == "generic") {
        opts.kernelProfile   = compute::KernelProfile::Generic;
        opts.profileOverride = "generic";
        return true;
    }
    if ((prof == "x86_64/generic") || (prof == "amd/zen3") || (prof == "amd/gfx1200")) {
        opts.kernelProfile   = compute::KernelProfile::Auto;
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
/// @satisfies REQ-022-01
[[nodiscard]] bool parseSizeValue(std::string_view text, bool requirePositive, std::size_t& out) noexcept
{
    std::size_t val                  = 0;
    const std::from_chars_result res = std::from_chars(text.data(), text.data() + text.size(), val);
    if ((res.ec != std::errc { }) || (res.ptr != text.data() + text.size())) {
        return false;
    }
    if (requirePositive && (val == 0)) {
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
/// @satisfies REQ-022-01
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
/// @satisfies REQ-022-01
[[nodiscard]] std::optional<BenchOptions> parseArgs(int argc, char* argv[])
{
    BenchOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if ((arg == "--help") || (arg == "-h")) {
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
/// @satisfies REQ-022-02
[[nodiscard]] std::size_t tensorRowBytes(gguf::TensorType type, std::size_t cols) noexcept
{
    const std::expected<std::uint64_t, gguf::ErrorCode> sz = gguf::computeTensorByteSize(type, std::array<std::uint64_t, 1> { cols });
    return sz.value_or(0);
}

/// @brief Returns a short display label for `gguf::TensorType`.
/// @param[in] type Quantization type.
/// @return Static string view.
/// @throws None (noexcept).
/// @satisfies REQ-022-09
[[nodiscard]] std::string_view typeLabel(gguf::TensorType type) noexcept
{
    static constexpr std::array<std::pair<gguf::TensorType, std::string_view>, 17> labels { {
        { gguf::TensorType::F32, "F32" },
        { gguf::TensorType::F16, "F16" },
        { gguf::TensorType::BF16, "BF16" },
        { gguf::TensorType::Q4_0, "Q4_0" },
        { gguf::TensorType::Q4_1, "Q4_1" },
        { gguf::TensorType::Q5_0, "Q5_0" },
        { gguf::TensorType::Q5_1, "Q5_1" },
        { gguf::TensorType::Q8_0, "Q8_0" },
        { gguf::TensorType::Q8_1, "Q8_1" },
        { gguf::TensorType::Q2_K, "Q2_K" },
        { gguf::TensorType::Q3_K, "Q3_K" },
        { gguf::TensorType::Q4_K, "Q4_K" },
        { gguf::TensorType::Q5_K, "Q5_K" },
        { gguf::TensorType::Q6_K, "Q6_K" },
        { gguf::TensorType::Q8_K, "Q8_K" },
        { gguf::TensorType::IQ4_NL, "IQ4_NL" },
        { gguf::TensorType::IQ4_XS, "IQ4_XS" },
    } };
    for (const std::pair<gguf::TensorType, std::string_view>& entry : labels) {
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
/// @satisfies REQ-022-01
[[nodiscard]] bool suiteEnabled(std::string_view filter, std::string_view targetSuite) noexcept
{
    if (filter == "all") {
        return true;
    }
    std::size_t pos = 0;
    while (pos <= filter.size()) {
        const std::size_t comma    = filter.find(',', pos);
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
/// @satisfies REQ-022-03
[[nodiscard]] std::size_t itersFor(std::size_t bytesPerIter, std::size_t targetBytes, std::size_t minIters, std::size_t maxIters) noexcept
{
    if (bytesPerIter == 0) {
        return minIters;
    }
    return std::clamp<std::size_t>(targetBytes / bytesPerIter, minIters, maxIters);
}

/// @brief Fills a host byte vector with a deterministic non-zero pattern valid for float/quant data.
/// @param[in,out] bytes Destination byte buffer.
/// @throws None (noexcept).
/// @satisfies REQ-022-03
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
/// @satisfies REQ-022-02
[[nodiscard]] compute::BufferId allocFilledFloats(compute::Backend& backend, std::size_t count, float scale)
{
    std::vector<float> host(count);
    for (std::size_t i = 0; i < count; ++i) {
        host[i] = scale * std::sin(static_cast<float>(i % 1021U) * 0.031F + 0.17F);
    }
    const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(count * sizeof(float));
    if (!id) {
        return compute::invalidBufferId;
    }
    if (!backend.upload(*id, std::as_bytes(std::span(host)))) {
        releaseComputeBufferId(backend, *id);
        return compute::invalidBufferId;
    }
    return *id;
}

/// @brief Allocates and uploads a valid synthetic quantized weight buffer.
/// @param[in,out] backend Active compute backend.
/// @param[in] type Quantization type.
/// @param[in] totalBytes Total encoded byte count.
/// @return Allocated `BufferId` on success, or `invalidBufferId` on error.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-02
[[nodiscard]] compute::BufferId allocFilledWeights(compute::Backend& backend, gguf::TensorType type, std::size_t totalBytes)
{
    std::vector<std::byte> host(totalBytes);
    if (type == gguf::TensorType::F32) {
        const std::size_t n = totalBytes / sizeof(float);
        for (std::size_t i = 0; i < n; ++i) {
            const float val = 0.02F * std::cos(static_cast<float>(i % 997U) * 0.019F);
            std::memcpy(host.data() + i * sizeof(float), &val, sizeof(float));
        }
    } else {
        fillDeterministicPattern(host);
    }
    const std::expected<compute::BufferId, compute::ErrorCode> id = backend.allocate(totalBytes);
    if (!id) {
        return compute::invalidBufferId;
    }
    if (!backend.upload(*id, host)) {
        releaseComputeBufferId(backend, *id);
        return compute::invalidBufferId;
    }
    return *id;
}

/// @brief Prints a formatted benchmark row and appends it to `report`.
/// @param[in,out] report Benchmark report accumulator.
/// @param[in] rec Measurement row (`pctBwMax` filled automatically from `report.bwMaxGbps`).
/// @throws std::bad_alloc if vector push fails.
/// @satisfies REQ-022-09
void recordAndPrint(BenchReport& report, BenchRecord rec)
{
    if ((report.bwMaxGbps > 0.0) && (rec.gbps > 0.0)) {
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
/// @satisfies REQ-022-08
void runBandwidthSuite(compute::Backend& backend, std::size_t targetBytes, BenchReport& report)
{
    constexpr std::size_t bufBytes                               = 64ULL * 1024ULL * 1024ULL;
    constexpr std::size_t elems                                  = bufBytes / sizeof(float);
    const compute::BufferId a                                    = allocFilledFloats(backend, elems, 0.25F);
    const compute::BufferId b                                    = allocFilledFloats(backend, elems, 0.5F);
    const std::expected<compute::BufferId, compute::ErrorCode> c = backend.allocate(bufBytes);
    if ((a == compute::invalidBufferId) || (b == compute::invalidBufferId) || !c) {
        std::cerr << "bw suite: allocation failed\n";
        return;
    }

    const std::size_t copyIters = itersFor(bufBytes * 2, targetBytes * 4, 4, 64);
    const double copyUs         = timeKernelBurst(backend, *c, 2, copyIters, [&]() {
        return backend.copyBuffer(*c, a, bufBytes).has_value();
    });
    if (copyUs > 0.0) {
        report.bwMaxCopyGbps = (static_cast<double>(bufBytes * 2) / (copyUs * 1e-6)) / 1e9;
        recordAndPrint(report, BenchRecord { .suite = "bw", .name = "copyBuffer", .shape = "64MiB", .batch = 1, .usPerIter = copyUs, .gbps = report.bwMaxCopyGbps });
    }

    const std::size_t addIters = itersFor(bufBytes * 3, targetBytes * 4, 4, 64);
    const double addUs         = timeKernelBurst(backend, *c, 2, addIters, [&]() {
        return backend.add(*c, a, b, elems).has_value();
    });
    if (addUs > 0.0) {
        report.bwMaxAddGbps = (static_cast<double>(bufBytes * 3) / (addUs * 1e-6)) / 1e9;
        recordAndPrint(report, BenchRecord { .suite = "bw", .name = "add", .shape = "64MiB", .batch = 1, .usPerIter = addUs, .gbps = report.bwMaxAddGbps });
    }

    report.bwMaxGbps = std::max(report.bwMaxCopyGbps, report.bwMaxAddGbps);
    const std::array<compute::BufferId, 3> toFree { a, b, *c };
    releaseComputeBuffers(backend, toFree);
}

/// @brief Benchmarks host-device PCIe upload and download latency/bandwidth.
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Report accumulator.
/// @throws std::bad_alloc if host staging allocation fails.
/// @satisfies REQ-022-08
void runPcieSuite(compute::Backend& backend, BenchReport& report)
{
    static constexpr std::array<std::size_t, 6> sizes {
        8ULL * 1024ULL, 32ULL * 1024ULL, 256ULL * 1024ULL,
        1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL, 16ULL * 1024ULL * 1024ULL
    };
    for (const std::size_t sz : sizes) {
        std::vector<std::byte> host(sz, std::byte { 0x42 });
        const std::expected<compute::BufferId, compute::ErrorCode> dev = backend.allocate(sz);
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

/// @brief Writes `BenchReport` as formatted JSON.
/// @param[in] report Report to serialize.
/// @param[in] path Output file path.
/// @return `true` on success.
/// @throws std::ios_base::failure never thrown (checked explicitly).
/// @satisfies REQ-022-09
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
/// @satisfies REQ-022-01
[[nodiscard]] std::shared_ptr<compute::Backend> createBenchBackend(const BenchOptions& opts)
{
    if (opts.backendMode != BackendMode::Cpu) {
        const opencl::DeviceSelection sel {
            .deviceIndex     = opts.deviceIndex,
            .kernelProfile   = opts.kernelProfile,
            .profileOverride = opts.profileOverride
        };
        std::expected<std::unique_ptr<opencl::OpenCLBackend>, compute::ErrorCode> ocl = opencl::OpenCLBackend::create(sel);
        if (ocl) {
            return std::shared_ptr<compute::Backend>(std::move(*ocl));
        }
        if (opts.backendMode == BackendMode::OpenCL) {
            std::cerr << "OpenCL backend requested but unavailable\n";
            return nullptr;
        }
    }
    return std::make_shared<compute::CpuBackend>(compute::CpuOptions {
        .profile         = opts.kernelProfile,
        .profileOverride = opts.profileOverride });
}

/// @brief Runs all suites enabled by `opts.suite`.
/// @param[in] opts Parsed CLI options.
/// @param[in,out] backend Active compute backend.
/// @param[in,out] report Benchmark report accumulator.
/// @throws std::bad_alloc if staging allocation fails.
/// @satisfies REQ-022-09
void runSelectedSuites(const BenchOptions& opts, compute::Backend& backend, BenchReport& report)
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
/// @satisfies REQ-022-02
[[nodiscard]] std::size_t leakedBufferCount(const compute::Backend& backend) noexcept
{
    const opencl::OpenCLBackend* const ocl = dynamic_cast<const opencl::OpenCLBackend*>(&backend);
    if (ocl != nullptr) {
        return ocl->liveBufferCount();
    }
    const compute::CpuBackend* const cpu = dynamic_cast<const compute::CpuBackend*>(&backend);
    if (cpu != nullptr) {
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
/// @satisfies REQ-022-09
int main(int argc, char* argv[])
{
    const std::optional<herald::bench::BenchOptions> opts = herald::bench::parseArgs(argc, argv);
    if (!opts || opts->showHelp) {
        herald::bench::printUsage();
        return opts ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    std::shared_ptr<compute::Backend> backend = herald::bench::createBenchBackend(*opts);
    if (!backend) {
        return EXIT_FAILURE;
    }
    herald::bench::BenchReport report;
    report.backendName   = backend->info().name;
    report.deviceName    = backend->info().deviceName;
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
    if (opts->jsonPath.has_value() && !herald::bench::writeJson(report, *opts->jsonPath)) {
        std::cerr << "Failed to write JSON report to " << *opts->jsonPath << '\n';
        return EXIT_FAILURE;
    }
    if (herald::bench::leakedBufferCount(*backend) != 0) {
        std::cerr << "WARNING: leaked backend buffers\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
