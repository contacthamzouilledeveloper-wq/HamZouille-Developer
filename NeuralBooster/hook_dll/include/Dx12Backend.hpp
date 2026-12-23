#pragma once

#include "CommonTypes.hpp"
#include "CudaInterop.hpp"

#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace neural::hook {

class Dx12Backend {
public:
    Dx12Backend() = default;
    ~Dx12Backend() { Shutdown(); }

    Dx12Backend(const Dx12Backend&) = delete;
    Dx12Backend& operator=(const Dx12Backend&) = delete;

    bool Initialize(IDXGISwapChain* swapChain);
    void Shutdown();
    void OnResizeBuffers();

    // Appele depuis les hooks D3D12
    void OnExecuteCommandLists(ID3D12CommandQueue* queue);
    void OnCreateDepthStencilView(ID3D12Device* device, ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE destDescriptor, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc);
    void OnResourceBarrier(UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers);
    void OnOMSetRenderTargets(const D3D12_CPU_DESCRIPTOR_HANDLE* dsvHandle);
    void OnClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle, D3D12_CLEAR_FLAGS clearFlags, FLOAT depth);

    using FrameProcessFn = std::function<bool(const CudaMappedFrame&, bool& outHasIntermediate)>;
    using WriteCurrentFn = std::function<bool(const CudaMappedFrame&)>;
    using PresentMidFn   = std::function<void()>;

    // Appele dans Present : copie Color + Depth -> Fence -> CUDA (M3+M4) -> Present N-0.5 si actif -> reinjection N
    bool CaptureFrame(
        IDXGISwapChain* swapChain,
        CudaInterop& cuda,
        FrameMetadata& outMeta,
        const FrameProcessFn& processFn = {},
        const WriteCurrentFn& writeCurrentFn = {},
        const PresentMidFn& presentMidFn = {}
    );

    [[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }
    [[nodiscard]] ID3D12CommandQueue* GetDirectQueue() const noexcept { return m_directQueue.Get(); }

private:
    struct DsvEntry {
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        DXGI_FORMAT rawFormat    = DXGI_FORMAT_UNKNOWN;
        DXGI_FORMAT srvFormat    = DXGI_FORMAT_UNKNOWN;
        uint32_t    width        = 0;
        uint32_t    height       = 0;
        uint32_t    sampleCount  = 1;
        bool        allowSrv     = false;
        uint64_t    bindHits     = 0;
        uint64_t    clearHits    = 0;
        bool        invertedZ    = false;
        uint64_t    lastSeenFrame = 0;
    };

    bool EnsureSharedResources(const D3D12_RESOURCE_DESC& backDesc, CudaInterop& cuda);
    bool EnsureDepthComputePipeline();
    bool EnsureDepthStagingResource(const DsvEntry& candidate);
    bool WaitForCaptureFenceCpu(uint64_t value);
    void ReleaseSharedResources();
    void ClearTrackedDepthResources();

    Microsoft::WRL::ComPtr<ID3D12Device>              m_device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue>        m_directQueue;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator>    m_cmdAllocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> m_cmdList;

    // Ressources partagees en VRAM (D3D12_HEAP_FLAG_SHARED -> cudaImportExternalMemory)
    Microsoft::WRL::ComPtr<ID3D12Resource> m_sharedColor;
    Microsoft::WRL::ComPtr<ID3D12Resource> m_sharedDepthR32F;
    HANDLE                                 m_sharedColorHandle = nullptr;
    HANDLE                                 m_sharedDepthHandle = nullptr;

    // Ressource de staging interne si le DSV du jeu interdit NON_PIXEL_SHADER_RESOURCE
    Microsoft::WRL::ComPtr<ID3D12Resource> m_depthStage;
    uint32_t    m_depthStageW    = 0;
    uint32_t    m_depthStageH    = 0;
    uint32_t    m_depthStageMsaa = 1;
    DXGI_FORMAT m_depthStageFmt  = DXGI_FORMAT_UNKNOWN;

    // Fence partage D3D12 <-> CUDA
    Microsoft::WRL::ComPtr<ID3D12Fence> m_sharedFence;
    HANDLE                              m_sharedFenceHandle = nullptr;
    HANDLE                              m_cpuFenceEvent     = nullptr;
    uint64_t                            m_fenceValue        = 0;
    uint64_t                            m_pendingFenceValue = 0;

    // Pipeline Compute HLSL (normalisation Depth -> R32_FLOAT sans d3dx12.h)
    Microsoft::WRL::ComPtr<ID3D12RootSignature>  m_depthRootSig;
    Microsoft::WRL::ComPtr<ID3D12PipelineState>  m_depthPsoSingle;
    Microsoft::WRL::ComPtr<ID3D12PipelineState>  m_depthPsoMsaa;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_srvUavHeap;
    UINT                                         m_descIncSize = 0;

    // Suivi thread-safe des queues, DSV et etats de barriere (actif meme avant la premiere frame)
    std::mutex m_stateMutex;
    std::vector<Microsoft::WRL::ComPtr<ID3D12CommandQueue>> m_pendingQueues;
    std::unordered_map<SIZE_T, DsvEntry>                    m_dsvRegistry;
    std::unordered_map<ID3D12Resource*, D3D12_RESOURCE_STATES> m_resourceStates;

    uint32_t    m_width        = 0;
    uint32_t    m_height       = 0;
    DXGI_FORMAT m_colorFormat  = DXGI_FORMAT_UNKNOWN;
    uint64_t    m_frameIndex   = 0;
    bool        m_initialized  = false;
    bool        m_cudaImported = false;
};

} // namespace neural::hook
