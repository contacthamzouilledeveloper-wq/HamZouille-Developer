#pragma once

#include "CommonTypes.hpp"
#include "CudaInterop.hpp"

#include <Windows.h>
#include <d3d11.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>

namespace neural::hook {

class Dx11Backend {
public:
    Dx11Backend() = default;
    ~Dx11Backend() { Shutdown(); }

    Dx11Backend(const Dx11Backend&) = delete;
    Dx11Backend& operator=(const Dx11Backend&) = delete;

    bool Initialize(IDXGISwapChain* swapChain);
    void Shutdown();
    void OnResizeBuffers();

    // Appele depuis les hooks ID3D11DeviceContext
    void OnOMSetRenderTargets(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv);
    void OnClearDepthStencilView(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv, UINT clearFlags, FLOAT depth);

    using FrameProcessFn = std::function<bool(const CudaMappedFrame&, bool& outHasIntermediate)>;
    using WriteCurrentFn = std::function<bool(const CudaMappedFrame&)>;
    using PresentMidFn   = std::function<void()>;

    // Appele dans Present : capture Color + Depth, execute M3+M4 en VRAM, presente N-0.5 si actif puis reinjecte N
    bool CaptureFrame(
        IDXGISwapChain* swapChain,
        CudaInterop& cuda,
        FrameMetadata& outMeta,
        const FrameProcessFn& processFn = {},
        const WriteCurrentFn& writeCurrentFn = {},
        const PresentMidFn& presentMidFn = {}
    );

    [[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }

private:
    struct DepthCandidate {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
        uint32_t    width        = 0;
        uint32_t    height       = 0;
        uint32_t    sampleCount  = 1;
        DXGI_FORMAT rawFormat    = DXGI_FORMAT_UNKNOWN;
        DXGI_FORMAT srvFormat    = DXGI_FORMAT_UNKNOWN;
        uint64_t    bindHits     = 0;
        uint64_t    clearHits    = 0;
        bool        invertedZ    = false;
        bool        hasSrvFlag   = false;
    };

    bool EnsureInteropResources(const D3D11_TEXTURE2D_DESC& backDesc, CudaInterop& cuda);
    bool CompileDepthComputeShaders();
    bool ExtractNormalizedDepth(const DepthCandidate& candidate);
    void ClearDepthCandidates();

    Microsoft::WRL::ComPtr<ID3D11Device>        m_device;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> m_context;

    // Miroirs VRAM enregistres avec CUDA (zero copie CPU)
    Microsoft::WRL::ComPtr<ID3D11Texture2D>           m_colorMirror;
    Microsoft::WRL::ComPtr<ID3D11Texture2D>           m_depthMirrorR32F;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> m_depthMirrorUav;

    // Intermediaire optionnel si le Z-Buffer du jeu n'a pas D3D11_BIND_SHADER_RESOURCE
    Microsoft::WRL::ComPtr<ID3D11Texture2D>          m_depthCopyStage;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> m_depthCopySrv;
    uint32_t    m_depthStageW    = 0;
    uint32_t    m_depthStageH    = 0;
    uint32_t    m_depthStageMsaa = 1;
    DXGI_FORMAT m_depthStageFmt  = DXGI_FORMAT_UNKNOWN;

    // Compute Shaders de normalisation Z-Buffer (standard & MSAA)
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> m_depthCsSingle;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> m_depthCsMsaa;
    Microsoft::WRL::ComPtr<ID3D11Buffer>        m_depthParamsCb;

    std::mutex m_depthMutex;
    std::unordered_map<ID3D11Texture2D*, DepthCandidate> m_depthCandidates;

    uint32_t    m_width       = 0;
    uint32_t    m_height      = 0;
    DXGI_FORMAT m_colorFormat = DXGI_FORMAT_UNKNOWN;
    uint64_t    m_frameIndex  = 0;
    bool        m_initialized = false;
    bool        m_cudaBound   = false;
};

} // namespace neural::hook
