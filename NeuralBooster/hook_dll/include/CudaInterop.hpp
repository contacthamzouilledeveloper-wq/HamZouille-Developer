#pragma once

#include "CommonTypes.hpp"

#include <Windows.h>
#include <d3d11.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <cstdint>

namespace neural::hook {

struct CudaMappedFrame {
    cudaArray_t  colorArray      = nullptr;
    cudaArray_t  depthArray      = nullptr;
    cudaStream_t stream          = nullptr;
    uint32_t     width           = 0;
    uint32_t     height          = 0;
    DXGI_FORMAT  colorFormat     = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT  depthFormat     = DXGI_FORMAT_UNKNOWN;
    bool         depthValid      = false;
    bool         depthInvertedZ  = false;
};

class CudaInterop {
public:
    CudaInterop() = default;
    ~CudaInterop();

    CudaInterop(const CudaInterop&) = delete;
    CudaInterop& operator=(const CudaInterop&) = delete;

    // Selectionne le GPU CUDA correspondant exactement a l'adapter DirectX
    bool InitializeForD3D11(IDXGIAdapter* adapter);
    bool InitializeForD3D12(const LUID& adapterLuid);
    void Shutdown();

    [[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }
    [[nodiscard]] int  GetDeviceId() const noexcept { return m_deviceId; }
    [[nodiscard]] cudaStream_t GetStream() const noexcept { return m_stream; }

    // --- Interoperabilite DirectX 11 (cudaGraphicsD3D11RegisterResource) ---
    bool RegisterD3D11Color(ID3D11Texture2D* colorTex);
    bool RegisterD3D11Depth(ID3D11Texture2D* depthR32FTex);
    void UnregisterD3D11Resources();

    bool MapD3D11Frame(
        bool mapDepth,
        uint32_t width,
        uint32_t height,
        DXGI_FORMAT colorFormat,
        bool depthInvertedZ,
        CudaMappedFrame& outFrame
    );
    void UnmapD3D11Frame();

    // --- Interoperabilite DirectX 12 (cudaImportExternalMemory + Fence) ---
    bool ImportD3D12Color(
        HANDLE sharedHandle,
        uint64_t allocationSizeBytes,
        uint32_t width,
        uint32_t height,
        DXGI_FORMAT format
    );
    bool ImportD3D12Depth(
        HANDLE sharedHandle,
        uint64_t allocationSizeBytes,
        uint32_t width,
        uint32_t height
    );
    bool ImportD3D12Fence(HANDLE sharedFenceHandle);
    void ReleaseD3D12ExternalResources();

    bool WaitD3D12FenceAsync(uint64_t fenceValue);
    bool SignalD3D12FenceAsync(uint64_t fenceValue);
    bool GetD3D12MappedFrame(
        bool depthValid,
        uint32_t width,
        uint32_t height,
        DXGI_FORMAT colorFormat,
        bool depthInvertedZ,
        CudaMappedFrame& outFrame
    ) const;

    // Mesure de latence GPU cote CUDA (non bloquante apres la frame precedente)
    void RecordStartEvent();
    float RecordStopEventAndQueryMs();

    [[nodiscard]] static bool DxgiFormatToCudaChannelDesc(DXGI_FORMAT fmt, cudaChannelFormatDesc& outDesc) noexcept;

private:
    bool EnsureStreamAndEvents();

    int          m_deviceId    = -1;
    bool         m_initialized = false;
    cudaStream_t m_stream      = nullptr;
    cudaEvent_t  m_evtStart    = nullptr;
    cudaEvent_t  m_evtStop     = nullptr;
    bool         m_evtStarted  = false;

    // Etat D3D11
    cudaGraphicsResource_t m_d3d11ColorRes = nullptr;
    cudaGraphicsResource_t m_d3d11DepthRes = nullptr;
    int                    m_mappedCount   = 0;

    // Etat D3D12
    cudaExternalMemory_t    m_d3d12ColorExtMem   = nullptr;
    cudaMipmappedArray_t    m_d3d12ColorMipArray = nullptr;
    cudaArray_t             m_d3d12ColorArray    = nullptr;

    cudaExternalMemory_t    m_d3d12DepthExtMem   = nullptr;
    cudaMipmappedArray_t    m_d3d12DepthMipArray = nullptr;
    cudaArray_t             m_d3d12DepthArray    = nullptr;

    cudaExternalSemaphore_t m_d3d12ExtSemaphore  = nullptr;
};

} // namespace neural::hook
