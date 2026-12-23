#pragma once

#include "CommonTypes.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace neural::fg {

struct FrameGenParams {
    cudaArray_t  colorArray      = nullptr;
    cudaArray_t  depthArray      = nullptr;
    cudaStream_t stream          = nullptr;
    uint32_t     width           = 0;
    uint32_t     height          = 0;
    DXGI_FORMAT  colorFormat     = DXGI_FORMAT_UNKNOWN;
    bool         depthValid      = false;
    bool         invertedZ       = false;
    bool         enableUpscale   = true;
    bool         enableFrameGen  = true;
    float        rcasSharpness   = 0.35f; // [0.0, 1.0]
};

struct FrameGenTimings {
    float flowMs    = 0.0f;
    float upscaleMs = 0.0f;
    float interpMs  = 0.0f;
    float totalMs   = 0.0f;
};

class OpticalFlowEngine {
public:
    OpticalFlowEngine() = default;
    ~OpticalFlowEngine() { Shutdown(); }

    OpticalFlowEngine(const OpticalFlowEngine&) = delete;
    OpticalFlowEngine& operator=(const OpticalFlowEngine&) = delete;

    bool Initialize();
    void Shutdown();
    void ResetHistory() noexcept { m_historyValid = false; }

    // 1. Capture la frame N courante dans le tampon interne, applique l'upscale Catmull-Rom + RCAS
    //    et calcule le champ de vecteurs de mouvement hierarchique (Optical Flow GPU N-1 -> N).
    // 2. Si enableFrameGen est actif et qu'une frame N-1 existe, synthetise la frame intermediaire (t=0.5).
    bool ProcessFrame(
        const FrameGenParams& params,
        bool& outHasIntermediate,
        FrameGenTimings& outTimings
    );

    // Ecrit la frame intermediaire (N-0.5) dans colorArray pour presentation immediate
    bool WriteIntermediateToArray(
        cudaArray_t colorArray,
        uint32_t width,
        uint32_t height,
        DXGI_FORMAT colorFormat,
        cudaStream_t stream
    );

    // Ecrit la frame courante finale (N, apres RCAS/upscale) dans colorArray
    bool WriteCurrentToArray(
        cudaArray_t colorArray,
        uint32_t width,
        uint32_t height,
        DXGI_FORMAT colorFormat,
        cudaStream_t stream
    );

    [[nodiscard]] bool HasHistory() const noexcept { return m_historyValid; }

private:
    bool EnsureBuffers(uint32_t w, uint32_t h, cudaStream_t stream);
    void ReleaseBuffers();

    uint32_t m_width   = 0;
    uint32_t m_height  = 0;
    uint32_t m_halfW   = 0;
    uint32_t m_halfH   = 0;
    uint32_t m_qtrW    = 0;
    uint32_t m_qtrH    = 0;

    // Pyramide luminance (1/2 et 1/4 res) pour Optical Flow rapide (< 1 ms)
    float*  m_dLumaCurrHalf  = nullptr;
    float*  m_dLumaPrevHalf  = nullptr;
    float*  m_dLumaCurrQtr   = nullptr;
    float*  m_dLumaPrevQtr   = nullptr;

    // Vecteurs de mouvement (coarse 1/4 -> refine Lucas-Kanade 1/2 -> median filtered)
    float2* m_dFlowCoarse    = nullptr;
    float2* m_dFlowFineRaw   = nullptr;
    float2* m_dFlowFineClean = nullptr;

    // Frames couleur lineaires RGBA float4 en VRAM (N-1, N, N-0.5)
    float4* m_dPrevColor     = nullptr;
    float4* m_dCurrColor     = nullptr;
    float4* m_dCurrUpscaled  = nullptr;
    float4* m_dInterpolated  = nullptr;

    // Historique profondeur normalisee (1/2 res) pour rejet de desocclusion
    float*  m_dDepthCurrHalf = nullptr;
    float*  m_dDepthPrevHalf = nullptr;

    bool        m_initialized  = false;
    bool        m_historyValid = false;
    cudaEvent_t m_evt0 = nullptr;
    cudaEvent_t m_evt1 = nullptr;
    cudaEvent_t m_evt2 = nullptr;
    cudaEvent_t m_evt3 = nullptr;
};

// Declarations des launchers CUDA (.cu)
cudaError_t LaunchReadColorAndLumaPyramid(
    cudaSurfaceObject_t srcSurface,
    float4* d_currColor,
    float* d_lumaHalf,
    float* d_lumaQtr,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    uint32_t qtrW,
    uint32_t qtrH,
    uint32_t dxgiFmt,
    cudaStream_t stream
);

cudaError_t LaunchExtractHalfDepth(
    cudaTextureObject_t depthTex,
    float* d_depthHalf,
    uint32_t halfW,
    uint32_t halfH,
    bool invertedZ,
    cudaStream_t stream
);

cudaError_t LaunchHierarchicalOpticalFlow(
    const float* d_lumaPrevQtr,
    const float* d_lumaCurrQtr,
    const float* d_lumaPrevHalf,
    const float* d_lumaCurrHalf,
    float2* d_flowCoarse,
    float2* d_flowFineRaw,
    float2* d_flowFineClean,
    uint32_t qtrW,
    uint32_t qtrH,
    uint32_t halfW,
    uint32_t halfH,
    cudaStream_t stream
);

cudaError_t LaunchRcasSharpen(
    const float4* d_srcColor,
    float4* d_dstColor,
    uint32_t width,
    uint32_t height,
    float sharpness,
    cudaStream_t stream
);

cudaError_t LaunchBidirectionalInterpolate(
    const float4* d_prevColor,
    const float4* d_currColor,
    const float2* d_flowHalf,
    const float* d_depthPrevHalf,
    const float* d_depthCurrHalf,
    float4* d_outIntermediate,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    bool depthValid,
    cudaStream_t stream
);

cudaError_t LaunchWriteRgbaBufferToSurface(
    const float4* d_srcColor,
    cudaSurfaceObject_t dstSurface,
    uint32_t width,
    uint32_t height,
    uint32_t dxgiFmt,
    cudaStream_t stream
);

} // namespace neural::fg
