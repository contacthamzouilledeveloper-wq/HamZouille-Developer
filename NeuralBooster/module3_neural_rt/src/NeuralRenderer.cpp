#include "NeuralRenderer.hpp"

#include "ErrorUtils.hpp"
#include "Logger.hpp"
#include "NeuralPrePost.hpp"

#include <algorithm>
#include <format>

namespace neural::rt {

namespace {

cudaTextureObject_t CreateArrayTexture(cudaArray_t array, bool filterLinear) {
    cudaResourceDesc resDesc{};
    resDesc.resType         = cudaResourceTypeArray;
    resDesc.res.array.array = array;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0]   = cudaAddressModeClamp;
    texDesc.addressMode[1]   = cudaAddressModeClamp;
    texDesc.filterMode       = filterLinear ? cudaFilterModeLinear : cudaFilterModePoint;
    texDesc.readMode         = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    cudaTextureObject_t texObj = 0;
    if (cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr) != cudaSuccess) {
        return 0;
    }
    return texObj;
}

cudaSurfaceObject_t CreateArraySurface(cudaArray_t array) {
    cudaResourceDesc resDesc{};
    resDesc.resType         = cudaResourceTypeArray;
    resDesc.res.array.array = array;

    cudaSurfaceObject_t surfObj = 0;
    if (cudaCreateSurfaceObject(&surfObj, &resDesc) != cudaSuccess) {
        return 0;
    }
    return surfObj;
}

} // namespace

bool NeuralRenderer::Initialize(const std::filesystem::path& enginePath) {
    Shutdown();

    std::string err;
    if (!m_engine.LoadEngine(enginePath, err)) {
        NB_LOG_ERROR(std::format("NeuralRenderer::Initialize echoue : {}", err));
        return false;
    }

    if (!NB_CHECK_CUDA(cudaEventCreate(&m_evt0)) ||
        !NB_CHECK_CUDA(cudaEventCreate(&m_evt1)) ||
        !NB_CHECK_CUDA(cudaEventCreate(&m_evt2)) ||
        !NB_CHECK_CUDA(cudaEventCreate(&m_evt3))) {
        Shutdown();
        return false;
    }

    m_historyValid = false;
    NB_LOG_INFO("NeuralRenderer pret (pipeline TensorRT + coherence temporelle VRAM actif).");
    return true;
}

void NeuralRenderer::Shutdown() {
    ReleaseBuffers();
    if (m_evt0) { cudaEventDestroy(m_evt0); m_evt0 = nullptr; }
    if (m_evt1) { cudaEventDestroy(m_evt1); m_evt1 = nullptr; }
    if (m_evt2) { cudaEventDestroy(m_evt2); m_evt2 = nullptr; }
    if (m_evt3) { cudaEventDestroy(m_evt3); m_evt3 = nullptr; }
    m_engine.Unload();
}

void NeuralRenderer::ComputeInternalResolution(uint32_t srcW, uint32_t srcH, PerformanceMode mode, uint32_t& outW, uint32_t& outH) noexcept {
    float scale = 0.67f;
    switch (mode) {
        case PerformanceMode::Quality:  scale = 0.75f; break;
        case PerformanceMode::Balanced: scale = 0.67f; break;
        case PerformanceMode::UltraFps: scale = 0.50f; break;
    }

    // Alignement multiple de 16 requis par les blocs U-Net / Tensor Cores
    auto align16 = [](uint32_t v) -> uint32_t {
        return std::max<uint32_t>(64u, (v + 8u) & ~15u);
    };
    outW = std::min<uint32_t>(1920u, align16(static_cast<uint32_t>(static_cast<float>(srcW) * scale)));
    outH = std::min<uint32_t>(1080u, align16(static_cast<uint32_t>(static_cast<float>(srcH) * scale)));
}

bool NeuralRenderer::EnsureBuffers(uint32_t infW, uint32_t infH, cudaStream_t stream) {
    if (m_infWidth == infW && m_infHeight == infH && m_dCurrColor != nullptr) {
        return true;
    }

    ReleaseBuffers();
    const size_t pixels = static_cast<size_t>(infW) * infH;
    const size_t bytes3 = pixels * 3 * sizeof(__half);
    const size_t bytes4 = pixels * 4 * sizeof(__half);
    const size_t bytesZ = pixels * sizeof(float);

    if (!NB_CHECK_CUDA(cudaMalloc(&m_dCurrColor, bytes3)) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dDepthNormal, bytes4)) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dPrevNeural, bytes3)) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dRawEnhanced, bytes3)) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dStabilizedOut, bytes3)) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dCurrLinDepth, bytesZ)) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dPrevLinDepth, bytesZ))) {
        ReleaseBuffers();
        return false;
    }

    cudaMemsetAsync(m_dPrevNeural, 0, bytes3, stream);
    cudaMemsetAsync(m_dPrevLinDepth, 0, bytesZ, stream);

    m_infWidth     = infW;
    m_infHeight    = infH;
    m_historyValid = false;

    NB_LOG_INFO(std::format("Tenseurs VRAM NeuralRenderer alloues : {}x{} (FP16 NCHW).", m_infWidth, m_infHeight));
    return true;
}

void NeuralRenderer::ReleaseBuffers() {
    if (m_dCurrColor)     { cudaFree(m_dCurrColor);     m_dCurrColor     = nullptr; }
    if (m_dDepthNormal)   { cudaFree(m_dDepthNormal);   m_dDepthNormal   = nullptr; }
    if (m_dPrevNeural)    { cudaFree(m_dPrevNeural);    m_dPrevNeural    = nullptr; }
    if (m_dRawEnhanced)   { cudaFree(m_dRawEnhanced);   m_dRawEnhanced   = nullptr; }
    if (m_dStabilizedOut) { cudaFree(m_dStabilizedOut); m_dStabilizedOut = nullptr; }
    if (m_dCurrLinDepth)  { cudaFree(m_dCurrLinDepth);  m_dCurrLinDepth  = nullptr; }
    if (m_dPrevLinDepth)  { cudaFree(m_dPrevLinDepth);  m_dPrevLinDepth  = nullptr; }
    m_infWidth     = 0;
    m_infHeight    = 0;
    m_historyValid = false;
}

bool NeuralRenderer::ProcessFrame(const NeuralFrameParams& params, NeuralTimings& outTimings) {
    outTimings = {};
    if (!m_engine.IsLoaded() || params.colorArray == nullptr || params.width == 0 || params.height == 0) {
        return false;
    }
    if (params.strength <= 0.001f && !params.splitScreen) {
        return true;
    }

    uint32_t infW = 0, infH = 0;
    ComputeInternalResolution(params.width, params.height, params.perfMode, infW, infH);
    if (!EnsureBuffers(infW, infH, params.stream)) {
        return false;
    }

    // Lecture en point (compatible cudaReadModeElementType sur tous les DXGI_FORMAT y compris half4/packed)
    const cudaTextureObject_t colorTex  = CreateArrayTexture(params.colorArray, false);
    const cudaSurfaceObject_t colorSurf = CreateArraySurface(params.colorArray);
    const cudaTextureObject_t depthTex = (params.depthValid && params.depthArray != nullptr)
        ? CreateArrayTexture(params.depthArray, false)
        : 0;

    if (colorTex == 0 || colorSurf == 0) {
        if (colorTex)  cudaDestroyTextureObject(colorTex);
        if (colorSurf) cudaDestroySurfaceObject(colorSurf);
        if (depthTex)  cudaDestroyTextureObject(depthTex);
        return false;
    }

    cudaEventRecord(m_evt0, params.stream);

    // 1. Pretraitement Color + reconstruction Normales 3D depuis Z-Buffer
    PreprocessConfig preCfg{};
    preCfg.srcWidth    = params.width;
    preCfg.srcHeight   = params.height;
    preCfg.infWidth    = infW;
    preCfg.infHeight   = infH;
    preCfg.colorFormat = params.colorFormat;
    preCfg.depthValid  = (depthTex != 0);
    preCfg.invertedZ   = params.invertedZ;
    bool ok = NB_CHECK_CUDA(LaunchPreprocessKernel(
        colorTex, depthTex, m_dCurrColor, m_dDepthNormal, m_dCurrLinDepth, preCfg, params.stream
    ));

    cudaEventRecord(m_evt1, params.stream);

    // 2. Inference TensorRT FP16/INT8 en VRAM via enqueueV3
    if (ok) {
        NeuralIoBuffers io{};
        io.d_currentColor  = m_dCurrColor;
        io.d_depthNormals  = m_dDepthNormal;
        io.d_prevNeural    = m_dPrevNeural;
        io.d_enhancedColor = m_dRawEnhanced;
        ok = m_engine.EnqueueInference(io, infW, infH, params.stream);
    }

    cudaEventRecord(m_evt2, params.stream);

    // 3. Stabilisation temporelle (clamping 3x3 + rejet Z) + injection Surface VRAM
    if (ok) {
        TemporalComposeConfig cmpCfg{};
        cmpCfg.dstWidth       = params.width;
        cmpCfg.dstHeight      = params.height;
        cmpCfg.infWidth       = infW;
        cmpCfg.infHeight      = infH;
        cmpCfg.colorFormat    = params.colorFormat;
        cmpCfg.depthValid     = (depthTex != 0);
        cmpCfg.invertedZ      = params.invertedZ;
        cmpCfg.resetHistory   = !m_historyValid;
        cmpCfg.strength       = params.strength;
        cmpCfg.splitScreen    = params.splitScreen;
        cmpCfg.splitPosition  = params.splitPosition;

        ok = NB_CHECK_CUDA(LaunchTemporalBlendAndComposeKernel(
            colorTex, colorSurf,
            m_dRawEnhanced, m_dPrevNeural, m_dStabilizedOut,
            m_dCurrLinDepth, m_dPrevLinDepth,
            cmpCfg, params.stream
        ));
    }

    if (ok) {
        ok = NB_CHECK_CUDA(LaunchUpdateTemporalHistory(
            m_dStabilizedOut, m_dPrevNeural, m_dCurrLinDepth, m_dPrevLinDepth, infW, infH, params.stream
        ));
        m_historyValid = ok;
    }

    cudaEventRecord(m_evt3, params.stream);

    // Mesure non-bloquante : retourne les temps de la derniere frame terminee
    if (cudaEventQuery(m_evt3) == cudaSuccess) {
        cudaEventElapsedTime(&outTimings.preprocessMs, m_evt0, m_evt1);
        cudaEventElapsedTime(&outTimings.inferenceMs, m_evt1, m_evt2);
        cudaEventElapsedTime(&outTimings.composeMs, m_evt2, m_evt3);
        cudaEventElapsedTime(&outTimings.totalMs, m_evt0, m_evt3);
    }

    cudaDestroyTextureObject(colorTex);
    cudaDestroySurfaceObject(colorSurf);
    if (depthTex) {
        cudaDestroyTextureObject(depthTex);
    }
    return ok;
}

} // namespace neural::rt
