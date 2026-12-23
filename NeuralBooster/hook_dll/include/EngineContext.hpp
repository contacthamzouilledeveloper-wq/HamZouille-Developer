#pragma once

#include "CommonTypes.hpp"
#include "CudaInterop.hpp"
#include "Dx11Backend.hpp"
#include "Dx12Backend.hpp"
#include "SharedConfig.hpp"

#include <Windows.h>
#include <d3d11.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <atomic>
#include <memory>
#include <mutex>

#ifdef NEURAL_WITH_MODULE2_NTC
#include "NtcDecoder.hpp"
#endif

#ifdef NEURAL_WITH_MODULE3_RT
#include "NeuralRenderer.hpp"
#endif

#ifdef NEURAL_WITH_MODULE4_FG
#include "OpticalFlowEngine.hpp"
#endif

#ifdef NEURAL_WITH_MODULE5_IMGUI
#include "OverlayManager.hpp"
#endif

#include <chrono>

namespace neural::hook {

class EngineContext {
public:
    static EngineContext& Instance() noexcept;

    bool Initialize(HMODULE selfModule);
    void Shutdown();

    void OnPresent(IDXGISwapChain* swapChain);
    void OnResizeBuffers(IDXGISwapChain* swapChain);

    // Callbacks DX11
    void OnD3D11OMSetRenderTargets(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv);
    void OnD3D11ClearDepthStencilView(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv, UINT clearFlags, FLOAT depth);

    // Callbacks DX12
    void OnD3D12ExecuteCommandLists(ID3D12CommandQueue* queue);
    void OnD3D12CreateDepthStencilView(ID3D12Device* device, ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE dest, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc);
    void OnD3D12ResourceBarrier(UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers);
    void OnD3D12OMSetRenderTargets(const D3D12_CPU_DESCRIPTOR_HANDLE* dsvHandle);
    void OnD3D12ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle, D3D12_CLEAR_FLAGS clearFlags, FLOAT depth);

    [[nodiscard]] bool IsUnloadRequested() const noexcept;
    [[nodiscard]] HMODULE GetSelfModule() const noexcept { return m_selfModule; }

    EngineContext(const EngineContext&) = delete;
    EngineContext& operator=(const EngineContext&) = delete;

private:
    EngineContext() = default;
    ~EngineContext() = default;

    GraphicsApi DetectSwapChainApi(IDXGISwapChain* swapChain);
    void PublishTelemetry(const FrameMetadata& meta);

    HMODULE             m_selfModule  = nullptr;
    SharedConfigMapping m_ipc;
    CudaInterop         m_cuda;
    Dx11Backend         m_dx11;
    Dx12Backend         m_dx12;

#ifdef NEURAL_WITH_MODULE2_NTC
    std::unique_ptr<neural::ntc::NtcTextureManager> m_ntcManager;
#endif

#ifdef NEURAL_WITH_MODULE3_RT
    std::unique_ptr<neural::rt::NeuralRenderer> m_neuralRenderer;
#endif

#ifdef NEURAL_WITH_MODULE4_FG
    std::unique_ptr<neural::fg::OpticalFlowEngine> m_opticalFlow;
#endif

    std::mutex               m_frameMutex;
    std::atomic<GraphicsApi> m_activeApi{GraphicsApi::Unknown};
    std::atomic<bool>        m_shuttingDown{false};
    double                   m_avgLatencyMs = 0.0;
    float                    m_fpsRaw       = 0.0f;
    float                    m_fpsEffective = 0.0f;
    float                    m_lastM3Ms     = 0.0f;
    float                    m_lastM4Ms     = 0.0f;
    float                    m_lastEnhanceMs = 0.0f;
    std::chrono::steady_clock::time_point m_lastPresentTime{};
};

} // namespace neural::hook
