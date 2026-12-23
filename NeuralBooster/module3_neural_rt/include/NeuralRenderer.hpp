#pragma once

#include "CommonTypes.hpp"
#include "TensorRtEngine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>

namespace neural::rt {

struct NeuralFrameParams {
    cudaArray_t     colorArray       = nullptr;
    cudaArray_t     depthArray       = nullptr;
    cudaStream_t    stream           = nullptr;
    uint32_t        width            = 0;
    uint32_t        height           = 0;
    DXGI_FORMAT     colorFormat      = DXGI_FORMAT_UNKNOWN;
    bool            depthValid       = false;
    bool            invertedZ        = false;
    float           strength         = 0.75f;
    PerformanceMode perfMode         = PerformanceMode::Balanced;
    bool            splitScreen      = false;
    float           splitPosition    = 0.50f;
};

struct NeuralTimings {
    float preprocessMs = 0.0f;
    float inferenceMs  = 0.0f;
    float composeMs    = 0.0f;
    float totalMs      = 0.0f;
};

class NeuralRenderer {
public:
    NeuralRenderer() = default;
    ~NeuralRenderer() { Shutdown(); }

    NeuralRenderer(const NeuralRenderer&) = delete;
    NeuralRenderer& operator=(const NeuralRenderer&) = delete;

    bool Initialize(const std::filesystem::path& enginePath);
    void Shutdown();

    // Execute le pipeline complet 100% en VRAM :
    //   cudaArray_t Color/Depth -> Preprocess FP16 -> TensorRT enqueueV3 -> Temporal Clamp -> Write Surface
    bool ProcessFrame(const NeuralFrameParams& params, NeuralTimings& outTimings);

    [[nodiscard]] bool IsReady() const noexcept { return m_engine.IsLoaded(); }
    void ResetTemporalHistory() noexcept { m_historyValid = false; }

private:
    bool EnsureBuffers(uint32_t infW, uint32_t infH, cudaStream_t stream);
    void ReleaseBuffers();
    static void ComputeInternalResolution(uint32_t srcW, uint32_t srcH, PerformanceMode mode, uint32_t& outW, uint32_t& outH) noexcept;

    TensorRtEngine m_engine;

    // Tenseurs d'entree/sortie FP16 NCHW residant en VRAM
    __half* m_dCurrColor      = nullptr; // [1, 3, H, W]
    __half* m_dDepthNormal    = nullptr; // [1, 4, H, W]
    __half* m_dPrevNeural     = nullptr; // [1, 3, H, W]
    __half* m_dRawEnhanced    = nullptr; // [1, 3, H, W]
    __half* m_dStabilizedOut  = nullptr; // [1, 3, H, W]
    float*  m_dCurrLinDepth   = nullptr; // [H * W]
    float*  m_dPrevLinDepth   = nullptr; // [H * W]

    uint32_t m_infWidth     = 0;
    uint32_t m_infHeight    = 0;
    bool     m_historyValid = false;

    cudaEvent_t m_evt0 = nullptr;
    cudaEvent_t m_evt1 = nullptr;
    cudaEvent_t m_evt2 = nullptr;
    cudaEvent_t m_evt3 = nullptr;
};

} // namespace neural::rt
