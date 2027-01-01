// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-01, REQ-008, REQ-009, REQ-018-07, REQ-019-02, REQ-020-03, REQ-021-03.
#include "CommandLine.hpp"

namespace herald::app {

/// @brief Active `TcpServer` pointer signalled by `SIGINT`/`SIGTERM` (async-signal-safe).
// misra-cpp23-exempt: MISRA-M23-015 (posix-signal-atomic) - async-signal-safe POSIX shutdown handle
std::atomic<herald::server::TcpServer*> gTcpServer { nullptr };

/// @brief Async-signal-safe handler requesting graceful `TcpServer` shutdown (`POSIX.1-2024`).
/// @param[in] signum Received POSIX signal number (unused).
/// @throws None (noexcept).
/// @satisfies REQ-014-03
void handleShutdownSignal(int signum) noexcept
{
    (void)signum;
    herald::server::TcpServer* const server = gTcpServer.load(std::memory_order_acquire);
    if (server != nullptr) {
        server->requestStop();
    }
}

/// @brief Probes the `general.architecture` metadata string of a GGUF file (`REQ-019-02`).
/// @param[in] path Filesystem path to the GGUF file.
/// @return Architecture string, or empty string if unreadable.
/// @throws std::bad_alloc if copying the architecture string fails.
/// @satisfies REQ-023-03
[[nodiscard]] std::string detectGgufArchitecture(const std::string& path)
{
    std::expected<gguf::MappedFile, gguf::ErrorCode> probeMap = gguf::MappedFile::openReadOnly(path);
    if (!probeMap) {
        return { };
    }
    std::expected<gguf::FileView, gguf::ErrorCode> probeView = gguf::FileView::parse(probeMap->bytes());
    if (!probeView) {
        return { };
    }
    std::optional<std::string_view> archVal = probeView->getString("general.architecture");
    return archVal ? std::string(*archVal) : std::string { };
}

/// @brief Logs selected compute backends and optional PCIe/VRAM topology (`REQ-008`).
/// @param[in] arch Detected GGUF architecture string.
/// @param[in] backends Initialised compute backend list.
/// @throws None.
/// @satisfies REQ-023-03
void logBackends(std::string_view arch, const std::vector<std::shared_ptr<compute::Backend>>& backends)
{
    for (std::size_t d = 0; d < backends.size(); ++d) {
        const std::shared_ptr<compute::Backend>& b = backends[d];
        const compute::DeviceTopologyInfo topo     = b->deviceTopology();
        std::cout << "Using backend";
        if ((arch == "qwen4exp") && (backends.size() > 1)) {
            std::cout << '[' << d << ']';
        }
        std::cout << ": " << b->info().name << " (" << b->info().deviceName << ", profile=" << b->info().kernelProfile;
        if (!topo.pciBdf.empty()) {
            const std::size_t totalMB = topo.totalMemBytes / (1000ULL * 1000ULL);
            const std::size_t freeMB  = topo.freeMemBytes / (1000ULL * 1000ULL);
            std::cout << ", pci=" << topo.pciBdf << ", vram_free=" << freeMB << '/' << totalMB << " MB, pcie_bw=" << topo.estPcieBandwidthGBps << " GB/s";
        }
        std::cout << ")\n";
    }
}

/// @brief Probes and opens OpenCL backends for the selected architecture (`REQ-008`).
/// @param[in] opts Parsed CLI options.
/// @param[in] arch Detected GGUF architecture.
/// @return Opened OpenCL backends (empty if unavailable or failed).
/// @throws std::bad_alloc if backend vector growth fails.
/// @satisfies REQ-023-03
[[nodiscard]] std::vector<std::shared_ptr<compute::Backend>> probeOpenClBackends(const CliOptions& opts, std::string_view arch)
{
    std::vector<std::shared_ptr<compute::Backend>> backends;
    const opencl::DeviceSelection probeSel { .kernelProfile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride };

    const std::size_t availGpus  = opencl::OpenCLBackend::enumerateDeviceCount(probeSel);
    const std::size_t maxForArch = (arch == "qwen4exp") ? opts.maxGpus.value_or(availGpus) : 1;
    const std::size_t targetGpus = std::min(availGpus, maxForArch);
    for (std::size_t d = 0; d < targetGpus; ++d) {
        const opencl::DeviceSelection sel { .deviceIndex = d, .kernelProfile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride };
        std::expected<std::unique_ptr<opencl::OpenCLBackend>, compute::ErrorCode> ocl = opencl::OpenCLBackend::create(sel);
        if (ocl.has_value()) {
            backends.push_back(std::shared_ptr<compute::Backend>(std::move(*ocl)));
        } else if ((d == 0) && (opts.backendMode == BackendMode::OpenCL)) {
            return { };
        } else {
            break;
        }
    }
    if ((arch == "qwen4exp") && !opts.maxGpus.has_value() && (backends.size() > 1)) {
        std::stable_sort(backends.begin(), backends.end(), [](const std::shared_ptr<compute::Backend>& lhs, const std::shared_ptr<compute::Backend>& rhs) {
            const compute::DeviceTopologyInfo lt = lhs->deviceTopology();
            const compute::DeviceTopologyInfo rt = rhs->deviceTopology();
            const std::size_t lFree              = (lt.freeMemBytes > 0) ? lt.freeMemBytes : lt.totalMemBytes;
            const std::size_t rFree              = (rt.freeMemBytes > 0) ? rt.freeMemBytes : rt.totalMemBytes;
            return (lFree != rFree) ? (lFree < rFree) : (lt.estPcieBandwidthGBps < rt.estPcieBandwidthGBps);
        });
    }
    return backends;
}

/// @brief Enumerates and creates OpenCL backends or falls back to CPU (`REQ-008`).
/// @param[in] opts Parsed CLI options.
/// @param[in] arch Detected GGUF architecture.
/// @return Non-empty backend list, or empty when `--backend opencl` fails.
/// @throws std::bad_alloc if backend vector growth fails.
/// @satisfies REQ-023-03
[[nodiscard]] std::vector<std::shared_ptr<compute::Backend>> initialiseBackends(const CliOptions& opts, std::string_view arch)
{
    std::vector<std::shared_ptr<compute::Backend>> backends;
    if (opts.backendMode != BackendMode::Cpu) {
        backends = probeOpenClBackends(opts, arch);
        logBackends(arch, backends);
        if (backends.empty() && (opts.backendMode == BackendMode::OpenCL)) {
            std::cerr << "OpenCL backend requested (--backend opencl) but unavailable\n";
            return { };
        }
        if (backends.empty()) {
            std::cout << "OpenCL unavailable; falling back to CPU backend\n";
        }
    }
    if (backends.empty()) {
        std::shared_ptr<compute::CpuBackend> cpu = std::make_shared<compute::CpuBackend>(compute::CpuOptions { .profile = opts.kernelProfile, .profileOverride = opts.kernelProfileOverride });
        std::cout << "Using backend: " << cpu->info().name << " (" << cpu->info().deviceName << ", profile=" << cpu->info().kernelProfile << ")\n";
        backends.push_back(std::move(cpu));
    }
    return backends;
}

/// @brief Resolves whether multi-GPU execution uses tensor parallelism (`REQ-019-06`).
/// @param[in] opts Parsed CLI options.
/// @param[in] backends Initialised compute backends.
/// @return `true` when tensor parallelism should be enabled.
/// @throws std::bad_alloc if collecting topology records fails.
/// @satisfies REQ-019-06
[[nodiscard]] bool resolveTensorParallelFlag(
    const CliOptions& opts,
    const std::vector<std::shared_ptr<compute::Backend>>& backends)
{
    if (opts.splitMode != SplitMode::Auto) {
        return opts.tensorParallel;
    }
    std::vector<compute::DeviceTopologyInfo> topos;
    topos.reserve(backends.size());
    std::size_t totalVram = 0U;
    for (const std::shared_ptr<compute::Backend>& b : backends) {
        const compute::DeviceTopologyInfo topo = b->deviceTopology();
        totalVram += (topo.freeMemBytes > 0U) ? topo.freeMemBytes : b->deviceGlobalMemBytes();
        topos.push_back(topo);
    }
    if (opts.modelPath.has_value() && (totalVram > 0U)) {
        std::error_code ec;
        const std::uintmax_t shardBytes = std::filesystem::file_size(*opts.modelPath, ec);
        if (!ec && (static_cast<long double>(shardBytes) > static_cast<long double>(totalVram) * 0.82L)) {
            return false;
        }
    }
    return herald::runner::shouldUseAutoTensorParallel(topos, !opts.dflashModelPath.empty());
}

/// @brief Loads a Qwen4Exp model runner and logs its active configuration (`REQ-019-02`).
/// @param[in] opts Parsed CLI options.
/// @param[in] specCfg Validated draftless speculation config.
/// @param[in] backends Initialised compute backends.
/// @return Owning runner on success, or `nullptr` on failure.
/// @throws std::bad_alloc if formatting startup logs fails.
/// @satisfies REQ-023-04
[[nodiscard]] std::unique_ptr<herald::runner::Qwen4ExpModelRunner> loadQwen4Exp(
    const CliOptions& opts,
    const speculative::NgramConfig& specCfg,
    std::vector<std::shared_ptr<compute::Backend>> backends)
{
    herald::runner::Qwen4ExpRunnerOptions q4Opts;
    q4Opts.maxQueued                                                                                    = opts.maxQueued;
    q4Opts.queueTimeoutMs                                                                               = opts.queueTimeoutMs;
    q4Opts.maxContextTokens                                                                             = opts.maxContextTokens;
    q4Opts.defaultMaxTokens                                                                             = opts.defaultMaxTokens;
    q4Opts.kvGrow                                                                                       = opts.kvGrow;
    q4Opts.kvStreaming                                                                                  = opts.kvStreaming;
    q4Opts.pleIoMode                                                                                    = opts.pleIoMode;
    q4Opts.enableThinking                                                                               = opts.enableThinking;
    q4Opts.kvCacheType                                                                                  = opts.kvCacheType;
    q4Opts.prefixCacheSlots                                                                             = opts.prefixCacheSlots;
    q4Opts.prefixCachePrecision                                                                         = opts.prefixCachePrecision;
    q4Opts.gpuMoeLayers                                                                                 = opts.gpuMoeLayers;
    q4Opts.maxPrefillBatch                                                                              = opts.ubatch;
    q4Opts.moeProfilePath                                                                               = opts.moeProfilePath;
    q4Opts.moeProfileOutPath                                                                            = opts.moeProfileOutPath;
    q4Opts.pcieFrac                                                                                     = opts.pcieFrac;
    q4Opts.tensorParallel                                                                               = resolveTensorParallelFlag(opts, backends);
    q4Opts.enableMtp                                                                                    = specCfg.enabled() ? false : opts.enableMtp;
    q4Opts.mtpDraftTokens                                                                               = opts.mtpDraftTokens;
    q4Opts.mtpPMin                                                                                      = opts.mtpPMin;
    q4Opts.pipelineWindows                                                                              = opts.pipelineWindows;
    q4Opts.dflashModelPath                                                                              = opts.dflashModelPath;
    q4Opts.enableQsa                                                                                    = opts.enableQsa;
    q4Opts.specConfig                                                                                   = specCfg;
    std::expected<std::unique_ptr<herald::runner::Qwen4ExpModelRunner>, herald::types::APIError> loaded = herald::runner::Qwen4ExpModelRunner::loadFromFile(*opts.modelPath, std::move(backends), q4Opts);
    if (!loaded) {
        std::cerr << "Failed to load Qwen4Exp model: " << loaded.error().message << '\n';
        return nullptr;
    }
    const std::string_view pleTag   = ((*loaded)->config().pleNgramSize > 0U) ? pleIoModeLabel((*loaded)->activePleIoMode()) : "";
    const std::string_view splitTag = ((*loaded)->deviceCount() >= 2U) ? ((*loaded)->tensorParallelActive() ? ", split=tp" : ", split=pp") : "";
    std::cout << "Loaded Qwen4Exp GGUF v3 model (" << (*loaded)->config().numLayers << " trunk layers, gpus=" << (*loaded)->deviceCount()
              << splitTag << ", kv_cache=" << kvTypeLabel(opts.kvCacheType) << ", prefix_cache=" << opts.prefixCacheSlots << "x" << precisionLabel(opts.prefixCachePrecision)
              << ", MTP=" << ((*loaded)->mtpActive() ? "enabled" : "disabled") << ((*loaded)->dflashActive() ? ", DFlash2=enabled" : "") << pleTag << ")\n";
    // REQ-019-08: use the resolved runner configuration after placement and TP clamping.
    std::cout << "Qwen4Exp placement " << (*loaded)->placementSummary() << '\n'
              << std::flush;
    return std::move(*loaded);
}

/// @brief Loads a Qwen3.5 model runner and logs its active configuration (`REQ-009`).
/// @param[in] opts Parsed CLI options.
/// @param[in] specCfg Validated draftless speculation config.
/// @param[in] backend Primary compute backend.
/// @return Owning runner on success, or `nullptr` on failure.
/// @throws std::bad_alloc if formatting startup logs fails.
/// @satisfies REQ-023-04
[[nodiscard]] std::unique_ptr<herald::runner::Qwen35ModelRunner> loadQwen35(
    const CliOptions& opts,
    const speculative::NgramConfig& specCfg,
    std::shared_ptr<compute::Backend> backend)
{
    herald::runner::Qwen35RunnerOptions runnerOpts;
    runnerOpts.maxQueued                                                                              = opts.maxQueued;
    runnerOpts.queueTimeoutMs                                                                         = opts.queueTimeoutMs;
    runnerOpts.maxContextTokens                                                                       = opts.maxContextTokens;
    runnerOpts.defaultMaxTokens                                                                       = opts.defaultMaxTokens;
    runnerOpts.enableThinking                                                                         = opts.enableThinking;
    runnerOpts.enableMtp                                                                              = specCfg.enabled() ? false : opts.enableMtp;
    runnerOpts.mtpDraftTokens                                                                         = opts.mtpDraftTokens;
    runnerOpts.specConfig                                                                             = specCfg;
    runnerOpts.prefixCacheSlots                                                                       = opts.prefixCacheSlots;
    runnerOpts.prefixCachePrecision                                                                   = opts.prefixCachePrecision;
    runnerOpts.kvCacheType                                                                            = opts.kvCacheType;
    std::expected<std::unique_ptr<herald::runner::Qwen35ModelRunner>, herald::types::APIError> loaded = herald::runner::Qwen35ModelRunner::loadFromFile(*opts.modelPath, std::move(backend), runnerOpts);
    if (!loaded) {
        std::cerr << "Failed to load Qwen3.5 model: " << loaded.error().message << '\n';
        return nullptr;
    }
    std::cout << "Loaded Qwen3.5 GGUF v3 model (" << (*loaded)->config().numLayers << " trunk layers, kv_cache=" << kvTypeLabel(opts.kvCacheType)
              << ", prefix_cache=" << opts.prefixCacheSlots << "x" << precisionLabel(opts.prefixCachePrecision)
              << ", MTP=" << ((*loaded)->mtpActive() ? "enabled" : "disabled") << ")\n";
    return std::move(*loaded);
}

/// @brief Installs a POSIX signal handler with an empty signal mask (`REQ-001-01`).
/// @param[in] signum POSIX signal number.
/// @param[in] handler Signal disposition callback.
/// @throws None (noexcept).
/// @satisfies REQ-014-03
void installSignalHandler(int signum, void (*const handler)(int)) noexcept
{
    struct sigaction action { };
    action.sa_handler = handler;
    sigemptyset(&action.sa_mask);
    (void)::sigaction(signum, &action, nullptr);
}

/// @brief Instantiates the configured GGUF model runner (Qwen4Exp or Qwen3.5) (`REQ-009`, `REQ-019-02`).
/// @param[in] opts Parsed CLI options.
/// @param[out] qwenRunner Receives Qwen3.5 runner if selected.
/// @param[out] qwen4Runner Receives Qwen4Exp runner if selected.
/// @return Non-null pointer to the loaded runner, or `nullptr` on failure.
/// @throws std::bad_alloc if loading logs or buffers fails.
/// @satisfies REQ-023-04
[[nodiscard]] herald::runner::ModelRunner* loadConfiguredRunner(
    const CliOptions& opts,
    std::unique_ptr<herald::runner::Qwen35ModelRunner>& qwenRunner,
    std::unique_ptr<herald::runner::Qwen4ExpModelRunner>& qwen4Runner)
{
    const std::string arch                                  = detectGgufArchitecture(*opts.modelPath);
    std::vector<std::shared_ptr<compute::Backend>> backends = initialiseBackends(opts, arch);
    if (backends.empty()) {
        return nullptr;
    }
    const speculative::NgramConfig specCfg = speculative::NgramConfig {
        .kind = opts.specType, .n = opts.specN.value_or(speculative::defaultKeyLength(opts.specType)), .m = opts.specM, .minHits = opts.specMinHits, .specK = opts.specK
    }
                                                 .validated();
    if (arch == "qwen4exp") {
        qwen4Runner = loadQwen4Exp(opts, specCfg, std::move(backends));
        return qwen4Runner.get();
    }
    qwenRunner = loadQwen35(opts, specCfg, backends.front());
    return qwenRunner.get();
}

/// @brief Loads a Qwen3 embedding runner and logs its active configuration (`REQ-025-06`).
/// @param[in] opts Parsed CLI options.
/// @param[in] embedPath Resolved embedding GGUF v3 path.
/// @return Owning embedding runner, or `nullptr` on failure.
/// @throws std::bad_alloc if formatting startup logs fails.
/// @satisfies REQ-025-06
[[nodiscard]] std::unique_ptr<herald::runner::Qwen3EmbeddingRunner> loadQwen3Embedding(
    const CliOptions& opts,
    const std::string& embedPath)
{
    CliOptions backendOpts                                  = opts;
    backendOpts.backendMode                                 = opts.embedBackendMode.value_or(opts.backendMode);
    std::vector<std::shared_ptr<compute::Backend>> backends = initialiseBackends(backendOpts, "qwen3");
    if (backends.empty()) {
        return nullptr;
    }
    herald::runner::Qwen3EmbeddingOptions embedOpts;
    embedOpts.maxConcurrent  = 1U;
    embedOpts.maxQueued      = opts.maxQueued;
    embedOpts.queueTimeoutMs = opts.queueTimeoutMs;
    if (opts.maxContextExplicit) {
        embedOpts.maxContextTokens = opts.maxContextTokens;
    }
    std::expected<std::unique_ptr<herald::runner::Qwen3EmbeddingRunner>, herald::types::APIError> loaded = herald::runner::Qwen3EmbeddingRunner::loadFromFile(embedPath, backends.front(), embedOpts);
    if (!loaded) {
        std::cerr << "Failed to load Qwen3 embedding model: " << loaded.error().message << '\n';
        return nullptr;
    }
    std::cout << "Loaded Qwen3 embedding GGUF v3 model (" << (*loaded)->config().numLayers << " layers, dim=" << (*loaded)->embeddingDim()
              << ", ctx=" << (*loaded)->maxContextTokens() << ", add_eos=" << ((*loaded)->config().addEosToken ? "true" : "false") << ")\n";
    return std::move(*loaded);
}

/// @brief Resolves standalone or co-hosted chat and embedding runners (`REQ-023-04`, `REQ-025-06`).
/// @param[in,out] resolvedOpts Resolved CLI options.
/// @param[out] embedModelPathOut Optional resolved embedding model path.
/// @return `true` when paths resolved successfully.
/// @throws std::bad_alloc if path allocation fails.
/// @satisfies REQ-025-06
[[nodiscard]] bool resolveStartupModelPaths(
    CliOptions& resolvedOpts,
    std::optional<std::string>& embedModelPathOut)
{
    if (resolvedOpts.modelPath.has_value()) {
        const std::expected<std::string, herald::types::APIError> resolved = herald::runner::resolveModelPath(*resolvedOpts.modelPath);
        if (!resolved) {
            std::cerr << "Failed to resolve model path: " << resolved.error().message << '\n';
            return false;
        }
        resolvedOpts.modelPath = *resolved;
    }
    if (resolvedOpts.embedModelPath.has_value()) {
        const std::expected<std::string, herald::types::APIError> resolved = herald::runner::resolveModelPath(*resolvedOpts.embedModelPath);
        if (!resolved) {
            std::cerr << "Failed to resolve embedding model path: " << resolved.error().message << '\n';
            return false;
        }
        embedModelPathOut = *resolved;
    }
    return true;
}

/// @brief Builds `ServerConfig` and runs the TCP accept loop until stopped (`REQ-001-01`, `REQ-025-06`).
/// @param[in] resolvedOpts Resolved CLI options.
/// @param[in,out] activeRunner Active chat model runner.
/// @param[in,out] embedRunner Optional active embedding runner.
/// @param[in] chatAndEmbed Flags and resolved embedding path `{chatEnabled, embedPath}`.
/// @return Process exit code.
/// @throws std::bad_alloc if constructing server buffers fails.
/// @satisfies REQ-025-06
[[nodiscard]] int serveConfiguredModels(
    const CliOptions& resolvedOpts,
    herald::runner::ModelRunner& activeRunner,
    herald::runner::EmbeddingRunner* embedRunner,
    std::pair<bool, const std::optional<std::string>*> chatAndEmbed)
{
    herald::server::ServerConfig config;
    config.bearerToken = resolvedOpts.apiKey;
    config.corsOrigin  = resolvedOpts.corsOrigin;
    config.logRequests = resolvedOpts.logRequests;
    config.logErrors   = true;
    config.chatEnabled = chatAndEmbed.first;
    config.modelId     = (resolvedOpts.modelId.has_value() && !resolvedOpts.modelId->empty()) ? *resolvedOpts.modelId
                                                                                              : (resolvedOpts.modelPath.has_value() ? std::filesystem::path(*resolvedOpts.modelPath).stem().string() : std::string("herald-deterministic"));
    if (chatAndEmbed.second->has_value()) {
        config.embedModelId = (resolvedOpts.embedModelId.has_value() && !resolvedOpts.embedModelId->empty())
            ? *resolvedOpts.embedModelId
            : std::filesystem::path(**chatAndEmbed.second).stem().string();
    }
    herald::server::InferenceServer server(activeRunner, std::move(config), embedRunner);
    herald::server::TcpServerConfig tcpCfg { .host = resolvedOpts.host, .port = resolvedOpts.port, .maxConnections = resolvedOpts.maxConnections, .readTimeoutMs = resolvedOpts.readTimeoutMs, .maxKeepAliveRequests = resolvedOpts.maxKeepAliveRequests, .keepAliveTimeoutMs = resolvedOpts.keepAliveTimeoutMs };
    std::expected<std::unique_ptr<herald::server::TcpServer>, std::string> tcpServer = herald::server::TcpServer::bind(server, std::move(tcpCfg));
    if (!tcpServer.has_value()) {
        std::cerr << tcpServer.error() << '\n';
        return EXIT_FAILURE;
    }
    gTcpServer.store(tcpServer->get(), std::memory_order_release);
    installSignalHandler(SIGINT, handleShutdownSignal);
    installSignalHandler(SIGTERM, handleShutdownSignal);
    const std::string_view primaryRoute = chatAndEmbed.first ? "/v1/chat/completions" : "/v1/embeddings";
    std::cout << "Herald listening on http://" << resolvedOpts.host << ':' << tcpServer->get()->boundPort() << primaryRoute << '\n' // sec-allow
              << std::flush;
    tcpServer->get()->serve();
    gTcpServer.store(nullptr, std::memory_order_release);
    return EXIT_SUCCESS;
}

/// @brief Runs the configured Herald inference server until signalled to stop (`REQ-001-01`, `REQ-025-06`).
/// @param[in] opts Parsed CLI options.
/// @return Process exit code (`EXIT_SUCCESS` or `EXIT_FAILURE`).
/// @throws std::bad_alloc if constructing server buffers fails.
/// @satisfies REQ-023-04
[[nodiscard]] int runServer(const CliOptions& opts)
{
    installSignalHandler(SIGPIPE, SIG_IGN);
    CliOptions resolvedOpts = opts;
    std::optional<std::string> resolvedEmbedPath;
    if (!resolveStartupModelPaths(resolvedOpts, resolvedEmbedPath)) {
        return EXIT_FAILURE;
    }
    bool chatEnabled = true;
    if (resolvedOpts.modelPath.has_value() && !resolvedEmbedPath.has_value() && (detectGgufArchitecture(*resolvedOpts.modelPath) == "qwen3")) {
        resolvedEmbedPath = resolvedOpts.modelPath;
        if (!resolvedOpts.embedModelId.has_value()) {
            resolvedOpts.embedModelId = resolvedOpts.modelId;
        }
        resolvedOpts.modelPath.reset();
        chatEnabled = false;
    }
    herald::runner::DeterministicModelRunner deterministicRunner(4, "Hello from Herald.", resolvedOpts.maxQueued, resolvedOpts.queueTimeoutMs);
    std::unique_ptr<herald::runner::Qwen35ModelRunner> qwenRunner;
    std::unique_ptr<herald::runner::Qwen4ExpModelRunner> qwen4Runner;
    std::unique_ptr<herald::runner::Qwen3EmbeddingRunner> embedRunner;
    herald::runner::ModelRunner* activeRunner = &deterministicRunner;
    if (resolvedOpts.modelPath.has_value()) {
        activeRunner = loadConfiguredRunner(resolvedOpts, qwenRunner, qwen4Runner);
        if (activeRunner == nullptr) {
            return EXIT_FAILURE;
        }
    }
    if (resolvedEmbedPath.has_value()) {
        embedRunner = loadQwen3Embedding(resolvedOpts, *resolvedEmbedPath);
        if (!embedRunner) {
            return EXIT_FAILURE;
        }
    }
    return serveConfiguredModels(resolvedOpts, *activeRunner, embedRunner.get(), { chatEnabled, &resolvedEmbedPath });
}

} // namespace herald::app

/// @brief Entry point for the Herald OpenAI-compatible GGUF inference server (`REQ-001-01`..`REQ-021-03`).
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return `EXIT_SUCCESS` on clean exit, `EXIT_FAILURE` on startup error.
/// @throws None (catches fatal startup errors as exit codes).
/// @satisfies REQ-007-02
int main(int argc, char* argv[])
{
    const std::optional<herald::app::CliOptions> opts = herald::app::parseArgs(argc, argv);
    if (!opts) {
        herald::app::printUsage();
        return EXIT_FAILURE;
    }
    if (opts->showHelp) {
        herald::app::printUsage();
        return EXIT_SUCCESS;
    }
    return herald::app::runServer(*opts);
}
