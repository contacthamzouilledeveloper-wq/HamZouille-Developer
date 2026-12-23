#pragma once

#include "CommonTypes.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace neural::rt {

struct PreprocessConfig {
    uint32_t    srcWidth    = 0;
    uint32_t    srcHeight   = 0;
    uint32_t    infWidth    = 0;
    uint32_t    infHeight   = 0;
    DXGI_FORMAT colorFormat = DXGI_FORMAT_UNKNOWN;
    bool        depthValid  = false;
    bool        invertedZ   = false;
    float       zNear       = 0.1f;
    float       zFar        = 1000.0f;
};

struct TemporalComposeConfig {
    uint32_t    dstWidth         = 0;
    uint32_t    dstHeight        = 0;
    uint32_t    infWidth         = 0;
    uint32_t    infHeight        = 0;
    DXGI_FORMAT colorFormat      = DXGI_FORMAT_UNKNOWN;
    bool        depthValid       = false;
    bool        invertedZ        = false;
    bool        resetHistory     = false;
    float       strength         = 0.75f; // [0.0, 1.0] niveau de photorealisme
    float       temporalAlpha    = 0.80f; // poids EMA sur la frame N-1 (clamp anti-ghosting)
    float       depthRejectEps   = 0.04f; // seuil de desocclusion Z-Buffer
    bool        splitScreen      = false;
    float       splitPosition    = 0.50f; // [0.0, 1.0] position de la ligne avant/apres
};

// Tous les tenseurs d'inférence sont en FP16 NCHW en VRAM (zero copie CPU) :
//   d_currColor   : [1, 3, infH, infW] range [-1, 1]
//   d_depthNormal : [1, 4, infH, infW] (depth linearise + normale 3D reconstruite)
//   d_prevDepth   : [infH * infW] float (historique Z pour detection de desocclusion)
cudaError_t LaunchPreprocessKernel(
    cudaTextureObject_t colorTex,
    cudaTextureObject_t depthTex,
    __half* d_currColor,
    __half* d_depthNormal,
    float* d_currLinearDepth,
    const PreprocessConfig& cfg,
    cudaStream_t stream
);

// Stabilisation temporelle (neighborhood variance clamp 3x3 + rejet desocclusion Z)
// puis composition residuelle avant/apres directement dans la cudaSurfaceObject_t du backbuffer mirror.
cudaError_t LaunchTemporalBlendAndComposeKernel(
    cudaTextureObject_t originalColorTex,
    cudaSurfaceObject_t outColorSurface,
    const __half* d_rawNeuralOut,
    const __half* d_prevNeural,
    __half* d_stabilizedOut,
    const float* d_currLinearDepth,
    const float* d_prevLinearDepth,
    const TemporalComposeConfig& cfg,
    cudaStream_t stream
);

// Copie rapide FP16 GPU->GPU (d_stabilizedOut -> d_prevNeural) et profondeur pour N+1
cudaError_t LaunchUpdateTemporalHistory(
    const __half* d_stabilizedOut,
    __half* d_prevNeural,
    const float* d_currLinearDepth,
    float* d_prevLinearDepth,
    uint32_t infWidth,
    uint32_t infHeight,
    cudaStream_t stream
);

} // namespace neural::rt
