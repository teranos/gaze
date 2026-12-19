#include <pthread.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include <grpcpp/grpcpp.h>

#include "plugin.h"
#include "log_capture.h"

static std::unique_ptr<grpc::Server> g_server;

// 「[Opus 5.5] How long calls still running get to end once gaze is told to stop.」
static constexpr std::chrono::seconds kCallsEndWithin{1};

// 「[Opus 5.5] The signals that stop gaze. They are blocked in every thread and waited for in one:」
// 「[Opus 5.5] Shutdown takes the lock the main thread waits on, and called from a signal handler it」
// 「[Opus 5.5] aborted gaze on every stop, dumping all it held.」
static sigset_t stop_signals() {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    return set;
}

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --port N        Base port (default 50100)\n"
              << "  --model PATH    Path to GGUF model file\n"
              << "  --log-level LVL Log level: debug|info|warn|error\n"
              << "  --version       Print version and exit\n";
}

int main(int argc, char* argv[]) {
    int port = 50100;
    std::string model_path;
    std::string log_level = "info";

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--log-level" && i + 1 < argc) {
            log_level = argv[++i];
        } else if (arg == "--version") {
            std::cout << "qntx-gaze-plugin " << PLUGIN_VERSION << std::endl;
            return 0;
        } else if (arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    // 「[Opus 5.5] Before any thread is started, so each one starts with them blocked.」
    const sigset_t stops = stop_signals();
    if (int err = pthread_sigmask(SIG_BLOCK, &stops, nullptr); err != 0) {
        std::cerr << "The signals that stop gaze were not blocked: " << std::strerror(err) << std::endl;
        return 1;
    }

    // Install log capture before any llama.cpp calls
    LogCapture::instance().install();

    auto plugin_service = std::make_unique<GazePlugin>();
    auto llm_service = std::make_unique<GazeLLMService>(plugin_service.get());

    std::string server_address;
    int bound_port = 0;

    for (int attempt = 0; attempt < 64; attempt++) {
        int try_port = port + attempt;
        server_address = "127.0.0.1:" + std::to_string(try_port);

        grpc::ServerBuilder builder;
        builder.AddListeningPort(server_address, grpc::InsecureServerCredentials(), &bound_port);
        builder.SetMaxReceiveMessageSize(64 * 1024 * 1024);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 10000);
        builder.RegisterService(plugin_service.get());
        builder.RegisterService(llm_service.get());

        g_server = builder.BuildAndStart();
        if (g_server && bound_port > 0) {
            break;
        }
    }

    if (!g_server) {
        std::cerr << "Failed to bind to any port in range "
                  << port << "-" << (port + 63) << std::endl;
        return 1;
    }

    std::cout << "QNTX_PLUGIN_PORT=" << bound_port << std::endl;
    std::cout.flush();

    std::thread stopper([stops] {
        int got = 0;
        if (int err = sigwait(&stops, &got); err != 0) {
            std::cerr << "Waiting for the signal to stop failed: " << std::strerror(err) << std::endl;
        }
        g_server->Shutdown(std::chrono::system_clock::now() + kCallsEndWithin);
    });
    g_server->Wait();
    stopper.join();
    return 0;
}
