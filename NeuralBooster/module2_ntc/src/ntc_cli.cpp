#include "NtcDecoder.hpp"
#include "Logger.hpp"

#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <iostream>

int wmain(int argc, wchar_t* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: NeuralNtcTool.exe <fichier.nbtc> [iterations=50]\n";
        return 1;
    }

    const std::filesystem::path nbtcPath = argv[1];
    const int iterations = (argc >= 3) ? std::stoi(argv[2]) : 50;

    neural::Logger::Instance().Initialize(std::filesystem::current_path() / L"logs" / L"NeuralNtcTool.log", true);

    neural::ntc::NtcGpuTexture tex;
    std::string err;
    if (!neural::ntc::NtcDecoder::LoadFromFile(nbtcPath, tex, err)) {
        std::cerr << "[ERREUR] " << err << "\n";
        return 2;
    }

    const uint64_t compBytes = tex.CompressedBytes();
    const uint64_t rawBytes  = tex.VirtualRawBytes();
    const double savings     = (1.0 - static_cast<double>(compBytes) / static_cast<double>(rawBytes)) * 100.0;
    std::cout << std::format(
        "[OK] Texture NTC : {}x{} (ds={}) | Compresse: {:.2f} Ko | Brut RGBA8: {:.2f} Ko | Reduction: {:.2f}%\n",
        tex.header.width, tex.header.height, tex.header.downscale,
        static_cast<double>(compBytes) / 1024.0,
        static_cast<double>(rawBytes) / 1024.0,
        savings
    );

    uchar4* dOut = nullptr;
    if (cudaMalloc(&dOut, static_cast<size_t>(rawBytes)) != cudaSuccess) {
        std::cerr << "[ERREUR] cudaMalloc sortie RGBA8 echoue.\n";
        return 3;
    }

    cudaStream_t stream{};
    cudaStreamCreate(&stream);
    cudaEvent_t evtStart{}, evtStop{};
    cudaEventCreate(&evtStart);
    cudaEventCreate(&evtStop);

    // Prechauffage GPU
    neural::ntc::NtcDecoder::DecodeToRgba8(tex, dOut, nullptr, stream);
    cudaStreamSynchronize(stream);

    cudaEventRecord(evtStart, stream);
    for (int i = 0; i < iterations; ++i) {
        if (!neural::ntc::NtcDecoder::DecodeToRgba8(tex, dOut, nullptr, stream)) {
            std::cerr << "[ERREUR] DecodeToRgba8 echoue.\n";
            cudaFree(dOut);
            return 4;
        }
    }
    cudaEventRecord(evtStop, stream);
    cudaEventSynchronize(evtStop);

    float totalMs = 0.0f;
    cudaEventElapsedTime(&totalMs, evtStart, evtStop);
    std::cout << std::format(
        "[BENCH] {} decodages GPU CUDA : {:.3f} ms / texture ({:.1f} MPix/s)\n",
        iterations,
        totalMs / static_cast<float>(iterations),
        (static_cast<double>(tex.header.width) * tex.header.height * iterations) / (totalMs * 1000.0)
    );

    cudaEventDestroy(evtStart);
    cudaEventDestroy(evtStop);
    cudaStreamDestroy(stream);
    cudaFree(dOut);
    return 0;
}
