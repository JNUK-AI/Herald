// REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006, REQ-007, REQ-008, REQ-009.
#include "compute/CpuBackend.hpp"
#include "herald/InferenceServer.hpp"
#include "herald/ModelRunner.hpp"
#include "herald/Qwen35Runner.hpp"
#include "opencl/OpenCLBackend.hpp"

#include <arpa/inet.h>
#include <array>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <netinet/in.h>
#include <optional>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>

/// @brief Minimal POSIX.1-2017 TCP server helpers for the `herald` executable (`REQ-001`, `REQ-007`, `REQ-008`).
namespace {

/// @brief Parsed command-line options for the Herald server executable.
struct CliOptions {
    std::string host { "127.0.0.1" }; ///< Bind IPv4 address.
    std::uint16_t port { 8080 }; ///< TCP listen port.
    std::optional<std::string> apiKey { }; ///< Optional Bearer API key (`RFC 6750`).
    std::optional<std::string> modelPath { }; ///< Optional GGUF v3 model path (`REQ-009`).
    bool showHelp { false }; ///< Print usage and exit cleanly when `true`.
};

/// @brief Prints command-line usage information to stdout.
/// @throws None.
void printUsage()
{
    std::cout << "Usage: herald [--host <ipv4>] [--port <port>] [--api-key <token>] [--model <gguf-path>]\n";
}

/// @brief Parses CLI arguments into `CliOptions`.
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return Parsed `CliOptions`, or `std::nullopt` on invalid flag/value.
/// @throws std::bad_alloc if copying strings fails.
[[nodiscard]] std::optional<CliOptions> parseArgs(int argc, char* argv[])
{
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            opts.showHelp = true;
            return opts;
        }
        if (arg == "--host" && i + 1 < argc) {
            opts.host = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            const std::string_view portStr(argv[++i]);
            std::uint16_t port = 0;
            const auto [ptr, ec] = std::from_chars(portStr.data(), portStr.data() + portStr.size(), port);
            if (ec != std::errc { } || ptr != portStr.data() + portStr.size() || port == 0)
                return std::nullopt;
            opts.port = port;
        } else if (arg == "--api-key" && i + 1 < argc) {
            opts.apiKey = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            opts.modelPath = argv[++i];
        } else {
            return std::nullopt;
        }
    }
    return opts;
}

/// @brief Sends the entire buffer over a connected POSIX socket.
/// @param[in] fd Connected client socket descriptor.
/// @param[in] data Serialized HTTP/1.1 bytes to transmit.
/// @throws None (noexcept).
void sendAll(int fd, std::string_view data) noexcept
{
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0)
            break;
        sent += static_cast<std::size_t>(n);
    }
}

} // namespace

/// @brief Entry point for the Herald OpenAI-compatible GGUF inference server (`REQ-001`..`REQ-011`).
/// @param[in] argc Argument count.
/// @param[in] argv Argument vector.
/// @return `EXIT_SUCCESS` on clean exit, `EXIT_FAILURE` on startup error.
/// @throws None (catches fatal startup errors as exit codes).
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

    Herald::DeterministicModelRunner deterministicRunner;
    std::unique_ptr<Herald::Qwen35ModelRunner> qwenRunner;
    Herald::ModelRunner* activeRunner = &deterministicRunner;

    if (opts->modelPath) {
        std::shared_ptr<Compute::Backend> backend;
        if (auto ocl = OpenCL::OpenCLBackend::create(); ocl) {
            std::cout << "Using OpenCL backend: " << (*ocl)->info().deviceName << '\n';
            backend = std::shared_ptr<Compute::Backend>(std::move(*ocl));
        } else {
            std::cout << "OpenCL unavailable; using portable CPU reference backend\n";
            backend = std::make_shared<Compute::CpuBackend>();
        }

        auto loaded = Herald::Qwen35ModelRunner::loadFromFile(*opts->modelPath, std::move(backend));
        if (!loaded) {
            std::cerr << "Failed to load Qwen3.5 model: " << loaded.error().message << '\n';
            return EXIT_FAILURE;
        }
        qwenRunner = std::move(*loaded);
        activeRunner = qwenRunner.get();
        std::cout << "Loaded Qwen3.5 GGUF v3 model (" << qwenRunner->config().numLayers
                  << " trunk layers, vocab=" << qwenRunner->config().vocabSize << ")\n";
    }

    Herald::ServerConfig config;
    config.bearerToken = opts->apiKey;
    Herald::InferenceServer server(*activeRunner, std::move(config));

    const int listenFd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listenFd < 0) {
        std::cerr << "Failed to create TCP socket\n";
        return EXIT_FAILURE;
    }

    const int reuse = 1;
    (void)::setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in addr { };
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opts->port);
    if (::inet_pton(AF_INET, opts->host.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "Invalid bind address: " << opts->host << '\n';
        ::close(listenFd);
        return EXIT_FAILURE;
    }

    if (::bind(listenFd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "Failed to bind " << opts->host << ':' << opts->port << '\n';
        ::close(listenFd);
        return EXIT_FAILURE;
    }

    if (::listen(listenFd, 16) != 0) {
        std::cerr << "Failed to listen on TCP socket\n";
        ::close(listenFd);
        return EXIT_FAILURE;
    }

    std::cout << "Herald listening on http://" << opts->host << ':' << opts->port << "/v1/chat/completions\n";

    std::array<char, 65536> buf { };
    while (true) {
        const int clientFd = ::accept(listenFd, nullptr, nullptr);
        if (clientFd < 0)
            continue;

        const ssize_t bytesRead = ::recv(clientFd, buf.data(), buf.size(), 0);
        if (bytesRead > 0) {
            (void)server.handleRawRequest(
                std::string_view(buf.data(), static_cast<std::size_t>(bytesRead)),
                [clientFd](std::string_view chunk) { sendAll(clientFd, chunk); });
        }
        ::close(clientFd);
    }

    ::close(listenFd);
    return EXIT_SUCCESS;
}
