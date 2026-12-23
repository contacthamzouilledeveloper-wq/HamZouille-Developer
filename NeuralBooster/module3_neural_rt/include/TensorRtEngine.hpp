#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#ifdef NEURAL_WITH_TENSORRT
#include <NvInfer.h>
#endif

namespace neural::rt {

enum class TensorPrecision : uint32_t {
    FP16 = 0,
    INT8 = 1
};

struct TensorRtBuildOptions {
    TensorPrecision precision      = TensorPrecision::FP16;
    size_t          workspaceBytes = 1ull << 30; // 1 Go workspace pour la compilation TRT
    uint32_t        minWidth       = 640;
    uint32_t        minHeight      = 360;
    uint32_t        optWidth       = 1280;
    uint32_t        optHeight      = 720;
    uint32_t        maxWidth       = 1920;
    uint32_t        maxHeight      = 1080;
};

struct NeuralIoBuffers {
    void* d_currentColor   = nullptr; // [1, 3, H, W] FP16
    void* d_depthNormals   = nullptr; // [1, 4, H, W] FP16
    void* d_prevNeural     = nullptr; // [1, 3, H, W] FP16
    void* d_enhancedColor  = nullptr; // [1, 3, H, W] FP16
};

class TensorRtEngine {
public:
    TensorRtEngine() = default;
    ~TensorRtEngine();

    TensorRtEngine(const TensorRtEngine&) = delete;
    TensorRtEngine& operator=(const TensorRtEngine&) = delete;

    // Compile un modele ONNX vers un plan TensorRT serialise (.engine) en FP16/INT8
    static bool BuildEngineFromOnnx(
        const std::filesystem::path& onnxPath,
        const std::filesystem::path& engineOutPath,
        const TensorRtBuildOptions& options,
        std::string& outError
    );

    // Charge un moteur TensorRT 10.x pre-compile (.engine / .plan)
    bool LoadEngine(const std::filesystem::path& enginePath, std::string& outError);
    void Unload();

    // Configure la resolution interne dynamique et execute l'inference asynchrone via enqueueV3
    bool EnqueueInference(
        const NeuralIoBuffers& buffers,
        uint32_t width,
        uint32_t height,
        cudaStream_t stream
    );

    [[nodiscard]] bool IsLoaded() const noexcept { return m_loaded; }

private:
    bool     m_loaded   = false;
    uint32_t m_lastW    = 0;
    uint32_t m_lastH    = 0;

#ifdef NEURAL_WITH_TENSORRT
    std::unique_ptr<nvinfer1::IRuntime>          m_runtime;
    std::unique_ptr<nvinfer1::ICudaEngine>       m_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> m_context;
#endif
};

} // namespace neural::rt
