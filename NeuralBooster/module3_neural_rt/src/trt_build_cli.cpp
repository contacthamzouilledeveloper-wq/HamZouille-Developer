#include "Logger.hpp"
#include "TensorRtEngine.hpp"

#include <filesystem>
#include <iostream>
#include <string>

int wmain(int argc, wchar_t* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: NeuralTrtBuilder.exe <model.onnx> <output.engine> [--fp16 | --int8]\n";
        return 1;
    }

    const std::filesystem::path onnxPath   = argv[1];
    const std::filesystem::path enginePath = argv[2];

    neural::rt::TensorRtBuildOptions opts{};
    opts.precision = neural::rt::TensorPrecision::FP16;

    for (int i = 3; i < argc; ++i) {
        const std::wstring flag = argv[i];
        if (flag == L"--int8") {
            opts.precision = neural::rt::TensorPrecision::INT8;
        } else if (flag == L"--fp16") {
            opts.precision = neural::rt::TensorPrecision::FP16;
        } else {
            std::cerr << "[ERREUR] Option inconnue.\n";
            return 1;
        }
    }

    neural::Logger::Instance().Initialize(std::filesystem::current_path() / L"logs" / L"NeuralTrtBuilder.log", true);

    std::string err;
    if (!neural::rt::TensorRtEngine::BuildEngineFromOnnx(onnxPath, enginePath, opts, err)) {
        std::cerr << "[ERREUR] " << err << "\n";
        return 2;
    }

    std::cout << "[OK] Moteur TensorRT compile avec succes : " << enginePath.string() << "\n";
    return 0;
}
