#include "OpticalFlowEngine.hpp"

#include "ErrorUtils.hpp"
#include "Logger.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace neural::fg {

namespace {

cudaSurfaceObject_t MakeSurface(cudaArray_t arr) {
    cudaResourceDesc desc{};
    desc.resType         = cudaResourceTypeArray;
    desc.res.array.array = arr;
    cudaSurfaceObject_t surf = 0;
    if (cudaCreateSurfaceObject(&surf, &desc) != cudaSuccess) {
        return 0;
    }
    return surf;
}

cudaTextureObject_t MakePointTexture(cudaArray_t arr) {
    cudaResourceDesc res{};
    res.resType         = cudaResourceTypeArray;
    res.res.array.array = arr;

    cudaTextureDesc tex{};
    tex.addressMode[0]   = cudaAddressModeClamp;
    tex.addressMode[1]   = cudaAddressModeClamp;
    tex.filterMode       = cudaFilterModePoint;
    tex.readMode         = cudaReadModeElementType;
    tex.normalizedCoords = 1;

    cudaTextureObject_t obj = 0;
    if (cudaCreateTextureObject(&obj, &res, &tex, nullptr) != cudaSuccess) {
        return 0;
    }
    return obj;
}

} // namespace

bool OpticalFlowEngine::Initialize() {
    Shutdown();
    if (!NB_CHECK_CUDA(cudaEventCreate(&m_evt0)) ||
        !NB_CHECK_CUDA(cudaEventCreate(&m_evt1)) ||
        !NB_CHECK_CUDA(cudaEventCreate(&m_evt2)) ||
        !NB_CHECK_CUDA(cudaEventCreate(&m_evt3)) ||
        !NB_CHECK_CUDA(cudaEventCreate(&m_evt4))) {
        Shutdown();
        return false;
    }
    m_initialized  = true;
    m_historyValid = false;
    NB_LOG_INFO("Module 4 OpticalFlowEngine initialise (Pipeline visuel CUDA + Optical Flow + RCAS + FrameGen).");
    return true;
}

void OpticalFlowEngine::Shutdown() {
    ReleaseBuffers();
    if (m_evt0) { cudaEventDestroy(m_evt0); m_evt0 = nullptr; }
    if (m_evt1) { cudaEventDestroy(m_evt1); m_evt1 = nullptr; }
    if (m_evt2) { cudaEventDestroy(m_evt2); m_evt2 = nullptr; }
    if (m_evt3) { cudaEventDestroy(m_evt3); m_evt3 = nullptr; }
    if (m_evt4) { cudaEventDestroy(m_evt4); m_evt4 = nullptr; }
    m_initialized  = false;
    m_historyValid = false;
}

bool OpticalFlowEngine::EnsureBuffers(uint32_t w, uint32_t h, cudaStream_t stream) {
    if (m_width == w && m_height == h && m_dCurrColor != nullptr) {
        return true;
    }
    ReleaseBuffers();

    const uint32_t halfW = std::max<uint32_t>(16u, (w + 1u) / 2u);
    const uint32_t halfH = std::max<uint32_t>(16u, (h + 1u) / 2u);
    const uint32_t qtrW  = std::max<uint32_t>(8u, (halfW + 1u) / 2u);
    const uint32_t qtrH  = std::max<uint32_t>(8u, (halfH + 1u) / 2u);

    const size_t fullPx = static_cast<size_t>(w) * h;
    const size_t halfPx = static_cast<size_t>(halfW) * halfH;
    const size_t qtrPx  = static_cast<size_t>(qtrW) * qtrH;

    if (!NB_CHECK_CUDA(cudaMalloc(&m_dLumaCurrHalf, halfPx * sizeof(float))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dLumaPrevHalf, halfPx * sizeof(float))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dLumaCurrQtr, qtrPx * sizeof(float))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dLumaPrevQtr, qtrPx * sizeof(float))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dFlowCoarse, qtrPx * sizeof(float2))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dFlowFineRaw, halfPx * sizeof(float2))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dFlowFineClean, halfPx * sizeof(float2))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dRawColor, fullPx * sizeof(float4))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dPrevColor, fullPx * sizeof(float4))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dCurrColor, fullPx * sizeof(float4))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dCurrUpscaled, fullPx * sizeof(float4))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dInterpolated, fullPx * sizeof(float4))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dDepthCurrHalf, halfPx * sizeof(float))) ||
        !NB_CHECK_CUDA(cudaMalloc(&m_dDepthPrevHalf, halfPx * sizeof(float)))) {
        ReleaseBuffers();
        return false;
    }

    cudaMemsetAsync(m_dFlowCoarse, 0, qtrPx * sizeof(float2), stream);
    cudaMemsetAsync(m_dFlowFineClean, 0, halfPx * sizeof(float2), stream);
    cudaMemsetAsync(m_dDepthPrevHalf, 0, halfPx * sizeof(float), stream);

    m_width        = w;
    m_height       = h;
    m_halfW        = halfW;
    m_halfH        = halfH;
    m_qtrW         = qtrW;
    m_qtrH         = qtrH;
    m_historyValid = false;

    NB_LOG_INFO(std::format("OpticalFlowEngine VRAM alloue : {}x{} (flow {}x{} / coarse {}x{}).", w, h, halfW, halfH, qtrW, qtrH));
    return true;
}

void OpticalFlowEngine::ReleaseBuffers() {
    auto safeFree = [](auto*& p) {
        if (p != nullptr) {
            cudaFree(p);
            p = nullptr;
        }
    };
    safeFree(m_dLumaCurrHalf);
    safeFree(m_dLumaPrevHalf);
    safeFree(m_dLumaCurrQtr);
    safeFree(m_dLumaPrevQtr);
    safeFree(m_dFlowCoarse);
    safeFree(m_dFlowFineRaw);
    safeFree(m_dFlowFineClean);
    safeFree(m_dRawColor);
    safeFree(m_dPrevColor);
    safeFree(m_dCurrColor);
    safeFree(m_dCurrUpscaled);
    safeFree(m_dInterpolated);
    safeFree(m_dDepthCurrHalf);
    safeFree(m_dDepthPrevHalf);

    m_width = m_height = m_halfW = m_halfH = m_qtrW = m_qtrH = 0;
    m_historyValid = false;
}

bool OpticalFlowEngine::ProcessFrame(
    const FrameGenParams& params,
    bool& outHasIntermediate,
    FrameGenTimings& outTimings
) {
    outHasIntermediate = false;
    outTimings         = {};
    if (!m_initialized || params.colorArray == nullptr || params.width < 64 || params.height < 64) {
        return false;
    }
    const bool wantEnhancePass = params.enableEnhance || params.splitScreen || (params.debugView != 0u);
    if (!params.enableUpscale && !params.enableFrameGen && !wantEnhancePass) {
        return false;
    }

    if (!EnsureBuffers(params.width, params.height, params.stream)) {
        return false;
    }

    const cudaSurfaceObject_t colorSurf = MakeSurface(params.colorArray);
    if (colorSurf == 0) {
        return false;
    }
    const cudaTextureObject_t depthTex = (params.depthValid && params.depthArray != nullptr)
        ? MakePointTexture(params.depthArray)
        : 0;

    // Rotation O(1) des pointeurs d'historique avant la capture courante (zero memcpy!)
    if (m_historyValid) {
        std::swap(m_dPrevColor, m_dCurrColor);
        std::swap(m_dLumaPrevHalf, m_dLumaCurrHalf);
        std::swap(m_dLumaPrevQtr, m_dLumaCurrQtr);
        std::swap(m_dDepthPrevHalf, m_dDepthCurrHalf);
    }

    cudaEventRecord(m_evt0, params.stream);

    bool ok = true;
    if (wantEnhancePass) {
        ok = NB_CHECK_CUDA(LaunchReadColorToBuffer(
            colorSurf, m_dRawColor, m_width, m_height,
            static_cast<uint32_t>(params.colorFormat), params.stream
        ));
    } else {
        ok = NB_CHECK_CUDA(LaunchReadColorToBuffer(
            colorSurf, m_dCurrColor, m_width, m_height,
            static_cast<uint32_t>(params.colorFormat), params.stream
        ));
    }

    if (ok && depthTex != 0) {
        ok = NB_CHECK_CUDA(LaunchExtractHalfDepth(depthTex, m_dDepthCurrHalf, m_halfW, m_halfH, params.invertedZ, params.stream));
    }

    if (ok && wantEnhancePass) {
        ok = NB_CHECK_CUDA(LaunchVisualEnhance(
            m_dRawColor,
            (depthTex != 0) ? m_dDepthCurrHalf : nullptr,
            m_dCurrColor,
            m_width, m_height, m_halfW, m_halfH,
            (depthTex != 0),
            params.enableEnhance ? params.enhanceStrength : 0.0f,
            params.toneMapper,
            params.exposureEv,
            params.contrast,
            params.vibrance,
            params.bloomStrength,
            params.clarityStrength,
            params.ssaoStrength,
            params.splitScreen,
            params.splitPosition,
            params.debugView,
            params.stream
        ));
    }

    cudaEventRecord(m_evt1, params.stream);

    const bool runFrameGen = params.enableFrameGen && !params.splitScreen && (params.debugView == 0u);
    if (ok && runFrameGen) {
        ok = NB_CHECK_CUDA(LaunchBuildLumaPyramid(
            m_dCurrColor, m_dLumaCurrHalf, m_dLumaCurrQtr,
            m_width, m_height, m_halfW, m_halfH, m_qtrW, m_qtrH, params.stream
        ));
        if (ok && m_historyValid) {
            ok = NB_CHECK_CUDA(LaunchHierarchicalOpticalFlow(
                m_dLumaPrevQtr, m_dLumaCurrQtr,
                m_dLumaPrevHalf, m_dLumaCurrHalf,
                m_dFlowCoarse, m_dFlowFineRaw, m_dFlowFineClean,
                m_qtrW, m_qtrH, m_halfW, m_halfH, params.stream
            ));
        }
    }

    cudaEventRecord(m_evt2, params.stream);

    if (ok && params.enableUpscale && params.debugView == 0u) {
        ok = NB_CHECK_CUDA(LaunchRcasSharpen(
            m_dCurrColor, m_dCurrUpscaled, m_width, m_height,
            params.rcasSharpness, params.splitScreen, params.splitPosition, params.stream
        ));
    } else if (ok) {
        ok = NB_CHECK_CUDA(cudaMemcpyAsync(
            m_dCurrUpscaled, m_dCurrColor,
            static_cast<size_t>(m_width) * m_height * sizeof(float4),
            cudaMemcpyDeviceToDevice, params.stream
        ));
    }

    cudaEventRecord(m_evt3, params.stream);

    if (ok && runFrameGen && m_historyValid) {
        ok = NB_CHECK_CUDA(LaunchBidirectionalInterpolate(
            m_dPrevColor, m_dCurrColor, m_dFlowFineClean,
            m_dDepthPrevHalf, m_dDepthCurrHalf,
            m_dInterpolated,
            m_width, m_height, m_halfW, m_halfH,
            (depthTex != 0), params.stream
        ));
        outHasIntermediate = ok;
    }

    cudaEventRecord(m_evt4, params.stream);

    if (cudaEventQuery(m_evt4) == cudaSuccess) {
        cudaEventElapsedTime(&outTimings.enhanceMs, m_evt0, m_evt1);
        cudaEventElapsedTime(&outTimings.flowMs,    m_evt1, m_evt2);
        cudaEventElapsedTime(&outTimings.upscaleMs, m_evt2, m_evt3);
        cudaEventElapsedTime(&outTimings.interpMs,  m_evt3, m_evt4);
        cudaEventElapsedTime(&outTimings.totalMs,   m_evt0, m_evt4);
    }

    if (depthTex) cudaDestroyTextureObject(depthTex);
    cudaDestroySurfaceObject(colorSurf);

    if (ok) {
        m_historyValid = true;
    }
    return ok;
}

bool OpticalFlowEngine::WriteIntermediateToArray(
    cudaArray_t colorArray,
    uint32_t width,
    uint32_t height,
    DXGI_FORMAT colorFormat,
    cudaStream_t stream
) {
    if (!m_historyValid || m_dInterpolated == nullptr || colorArray == nullptr || width != m_width || height != m_height) {
        return false;
    }
    const cudaSurfaceObject_t surf = MakeSurface(colorArray);
    if (surf == 0) return false;
    const bool ok = NB_CHECK_CUDA(LaunchWriteRgbaBufferToSurface(m_dInterpolated, surf, width, height, static_cast<uint32_t>(colorFormat), stream));
    cudaDestroySurfaceObject(surf);
    return ok;
}

bool OpticalFlowEngine::WriteCurrentToArray(
    cudaArray_t colorArray,
    uint32_t width,
    uint32_t height,
    DXGI_FORMAT colorFormat,
    cudaStream_t stream
) {
    if (m_dCurrUpscaled == nullptr || colorArray == nullptr || width != m_width || height != m_height) {
        return false;
    }
    const cudaSurfaceObject_t surf = MakeSurface(colorArray);
    if (surf == 0) return false;
    const bool ok = NB_CHECK_CUDA(LaunchWriteRgbaBufferToSurface(m_dCurrUpscaled, surf, width, height, static_cast<uint32_t>(colorFormat), stream));
    cudaDestroySurfaceObject(surf);
    return ok;
}

} // namespace neural::fg
