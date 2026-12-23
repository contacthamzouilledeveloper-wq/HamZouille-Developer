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
    float        rcasSharpness   = 0.45f; // [0.0, 1.0]

    // Pipeline visuel CUDA temps reel (sans dependance TensorRT)
    bool         enableEnhance   = true;
    float        enhanceStrength = 0.80f; // [0.0, 1.0]
    uint32_t     toneMapper      = 1u;    // 0=Neutre, 1=ACES Filmic, 2=AgX Doux
    float        exposureEv      = 0.0f;  // [-1.5, 1.5]
    float        contrast        = 1.14f; // [0.5, 1.8]
    float        vibrance        = 0.28f; // [-1.0, 1.0]
    float        bloomStrength   = 0.20f; // [0.0, 1.0]
    float        clarityStrength = 0.40f; // [0.0, 1.0]
    float        ssaoStrength    = 0.65f; // [0.0, 1.0]
    bool         splitScreen     = false;
    float        splitPosition   = 0.50f;
    uint32_t     debugView       = 0u;    // 0=Normal, 1=Z-Buffer, 2=Carte SSAO
};

struct FrameGenTimings {
    float enhanceMs = 0.0f;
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

    // 1. Capture la frame brute N, execute le pipeline visuel CUDA (Clarity, Bloom, SSAO Z-Buffer,
    //    Exposition, Contraste, Vibrance, Tone Mapping ACES/AgX, Split-screen / Debug Z-Buffer).
    // 2. Calcule l'Optical Flow hierarchique sur la frame amelioree et applique RCAS.
    // 3. Si enableFrameGen est actif (hors split-screen / debug), synthetise la frame intermediaire (t=0.5).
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

    // Ecrit la frame courante finale (N, apres rendu + RCAS) dans colorArray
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

    // Frames couleur RGBA float4 en VRAM (raw N, N-1 amelioree, N amelioree, N+RCAS, N-0.5)
    float4* m_dRawColor      = nullptr;
    float4* m_dPrevColor     = nullptr;
    float4* m_dCurrColor     = nullptr;
    float4* m_dCurrUpscaled  = nullptr;
    float4* m_dInterpolated  = nullptr;

    // Historique profondeur normalisee (1/2 res) pour SSAO et rejet de desocclusion
    float*  m_dDepthCurrHalf = nullptr;
    float*  m_dDepthPrevHalf = nullptr;

    bool        m_initialized  = false;
    bool        m_historyValid = false;
    cudaEvent_t m_evt0 = nullptr;
    cudaEvent_t m_evt1 = nullptr;
    cudaEvent_t m_evt2 = nullptr;
    cudaEvent_t m_evt3 = nullptr;
    cudaEvent_t m_evt4 = nullptr;
};

// Declarations des launchers CUDA (.cu)
cudaError_t LaunchReadColorToBuffer(
    cudaSurfaceObject_t srcSurface,
    float4* d_dstColor,
    uint32_t width,
    uint32_t height,
    uint32_t dxgiFmt,
    cudaStream_t stream
);

cudaError_t LaunchBuildLumaPyramid(
    const float4* d_srcColor,
    float* d_lumaHalf,
    float* d_lumaQtr,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    uint32_t qtrW,
    uint32_t qtrH,
    cudaStream_t stream
);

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

cudaError_t LaunchVisualEnhance(
    const float4* d_rawColor,
    const float* d_depthHalf,
    float4* d_outColor,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    bool depthValid,
    float enhanceStrength,
    uint32_t toneMapper,
    float exposureEv,
    float contrast,
    float vibrance,
    float bloomStrength,
    float clarityStrength,
    float ssaoStrength,
    bool splitScreen,
    float splitPosition,
    uint32_t debugView,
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
    bool splitScreen,
    float splitPosition,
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
