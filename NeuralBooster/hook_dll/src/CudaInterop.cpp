#include "CudaInterop.hpp"

#include "ErrorUtils.hpp"
#include "Logger.hpp"

#include <cstring>
#include <format>

namespace neural::hook {

CudaInterop::~CudaInterop() {
    Shutdown();
}

bool CudaInterop::DxgiFormatToCudaChannelDesc(DXGI_FORMAT fmt, cudaChannelFormatDesc& outDesc) noexcept {
    switch (StripSrgbFormat(fmt)) {
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_B8G8R8A8_UNORM:
        case DXGI_FORMAT_B8G8R8X8_UNORM:
            outDesc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
            return true;

        case DXGI_FORMAT_R10G10B10A2_UNORM:
            outDesc = cudaCreateChannelDesc(10, 10, 10, 2, cudaChannelFormatKindUnsigned);
            return true;

        case DXGI_FORMAT_R16G16B16A16_FLOAT:
            outDesc = cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat);
            return true;

        case DXGI_FORMAT_R11G11B10_FLOAT:
            // Format compact 32 bits : expose en mot uint32 brut pour conversion dans le kernel CUDA
            outDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
            return true;

        case DXGI_FORMAT_R32_FLOAT:
            outDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
            return true;

        case DXGI_FORMAT_R16_UNORM:
            outDesc = cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindUnsigned);
            return true;

        default:
            return false;
    }
}

bool CudaInterop::EnsureStreamAndEvents() {
    if (m_stream == nullptr) {
        if (!NB_CHECK_CUDA(cudaStreamCreateWithFlags(&m_stream, cudaStreamNonBlocking))) {
            return false;
        }
    }
    if (m_evtStart == nullptr) {
        if (!NB_CHECK_CUDA(cudaEventCreate(&m_evtStart))) {
            return false;
        }
    }
    if (m_evtStop == nullptr) {
        if (!NB_CHECK_CUDA(cudaEventCreate(&m_evtStop))) {
            return false;
        }
    }
    return true;
}

bool CudaInterop::InitializeForD3D11(IDXGIAdapter* adapter) {
    Shutdown();
    if (adapter == nullptr) {
        NB_LOG_ERROR("CudaInterop::InitializeForD3D11 : adapter DXGI nul.");
        return false;
    }

    int cudaDev = -1;
    if (!NB_CHECK_CUDA(cudaD3D11GetDevice(&cudaDev, adapter))) {
        return false;
    }
    if (!NB_CHECK_CUDA(cudaSetDevice(cudaDev))) {
        return false;
    }

    m_deviceId = cudaDev;
    if (!EnsureStreamAndEvents()) {
        Shutdown();
        return false;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, m_deviceId) == cudaSuccess) {
        NB_LOG_INFO(std::format(
            "CUDA Interop D3D11 initialise sur GPU {} : '{}' (CC {}.{})",
            m_deviceId, prop.name, prop.major, prop.minor
        ));
    }

    m_initialized = true;
    return true;
}

bool CudaInterop::InitializeForD3D12(const LUID& adapterLuid) {
    Shutdown();

    int deviceCount = 0;
    if (!NB_CHECK_CUDA(cudaGetDeviceCount(&deviceCount)) || deviceCount <= 0) {
        NB_LOG_ERROR("Aucun GPU CUDA compatible detecte.");
        return false;
    }

    int matchedDev = -1;
    for (int dev = 0; dev < deviceCount; ++dev) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            continue;
        }
        if (std::memcmp(prop.luid, &adapterLuid, sizeof(LUID)) == 0 && (prop.luidDeviceNodeMask & 1u) != 0u) {
            matchedDev = dev;
            NB_LOG_INFO(std::format(
                "CUDA Interop D3D12 apparie par LUID au GPU {} : '{}' (CC {}.{})",
                dev, prop.name, prop.major, prop.minor
            ));
            break;
        }
    }

    if (matchedDev < 0) {
        NB_LOG_ERROR("Impossible d'apparier l'adapter DX12 (LUID) a un peripherique CUDA.");
        return false;
    }

    if (!NB_CHECK_CUDA(cudaSetDevice(matchedDev))) {
        return false;
    }

    m_deviceId = matchedDev;
    if (!EnsureStreamAndEvents()) {
        Shutdown();
        return false;
    }

    m_initialized = true;
    return true;
}

void CudaInterop::Shutdown() {
    if (m_initialized && m_deviceId >= 0) {
        cudaSetDevice(m_deviceId);
        if (m_stream != nullptr) {
            cudaStreamSynchronize(m_stream);
        }
    }

    UnmapD3D11Frame();
    UnregisterD3D11Resources();
    ReleaseD3D12ExternalResources();

    if (m_evtStart != nullptr) {
        cudaEventDestroy(m_evtStart);
        m_evtStart = nullptr;
    }
    if (m_evtStop != nullptr) {
        cudaEventDestroy(m_evtStop);
        m_evtStop = nullptr;
    }
    if (m_stream != nullptr) {
        cudaStreamDestroy(m_stream);
        m_stream = nullptr;
    }

    m_evtStarted  = false;
    m_deviceId    = -1;
    m_initialized = false;
}

bool CudaInterop::RegisterD3D11Color(ID3D11Texture2D* colorTex) {
    if (!m_initialized || colorTex == nullptr) {
        return false;
    }
    cudaSetDevice(m_deviceId);
    if (m_d3d11ColorRes != nullptr) {
        cudaGraphicsUnregisterResource(m_d3d11ColorRes);
        m_d3d11ColorRes = nullptr;
    }
    return NB_CHECK_CUDA(cudaGraphicsD3D11RegisterResource(
        &m_d3d11ColorRes,
        colorTex,
        cudaGraphicsRegisterFlagsSurfaceLoadStore
    ));
}

bool CudaInterop::RegisterD3D11Depth(ID3D11Texture2D* depthR32FTex) {
    if (!m_initialized || depthR32FTex == nullptr) {
        return false;
    }
    cudaSetDevice(m_deviceId);
    if (m_d3d11DepthRes != nullptr) {
        cudaGraphicsUnregisterResource(m_d3d11DepthRes);
        m_d3d11DepthRes = nullptr;
    }
    return NB_CHECK_CUDA(cudaGraphicsD3D11RegisterResource(
        &m_d3d11DepthRes,
        depthR32FTex,
        cudaGraphicsRegisterFlagsReadOnly
    ));
}

void CudaInterop::UnregisterD3D11Resources() {
    if (m_deviceId >= 0) {
        cudaSetDevice(m_deviceId);
    }
    if (m_d3d11ColorRes != nullptr) {
        cudaGraphicsUnregisterResource(m_d3d11ColorRes);
        m_d3d11ColorRes = nullptr;
    }
    if (m_d3d11DepthRes != nullptr) {
        cudaGraphicsUnregisterResource(m_d3d11DepthRes);
        m_d3d11DepthRes = nullptr;
    }
}

bool CudaInterop::MapD3D11Frame(
    bool mapDepth,
    uint32_t width,
    uint32_t height,
    DXGI_FORMAT colorFormat,
    bool depthInvertedZ,
    CudaMappedFrame& outFrame
) {
    outFrame = {};
    if (!m_initialized || m_d3d11ColorRes == nullptr) {
        return false;
    }

    cudaSetDevice(m_deviceId);
    cudaGraphicsResource_t resources[2]{ m_d3d11ColorRes, nullptr };
    int count = 1;
    if (mapDepth && m_d3d11DepthRes != nullptr) {
        resources[1] = m_d3d11DepthRes;
        count = 2;
    }

    if (!NB_CHECK_CUDA(cudaGraphicsMapResources(count, resources, m_stream))) {
        return false;
    }
    m_mappedCount = count;

    if (!NB_CHECK_CUDA(cudaGraphicsSubResourceGetMappedArray(&outFrame.colorArray, m_d3d11ColorRes, 0, 0))) {
        UnmapD3D11Frame();
        return false;
    }

    if (count == 2) {
        if (NB_CHECK_CUDA(cudaGraphicsSubResourceGetMappedArray(&outFrame.depthArray, m_d3d11DepthRes, 0, 0))) {
            outFrame.depthValid  = true;
            outFrame.depthFormat = DXGI_FORMAT_R32_FLOAT;
        }
    }

    outFrame.stream         = m_stream;
    outFrame.width          = width;
    outFrame.height         = height;
    outFrame.colorFormat    = colorFormat;
    outFrame.depthInvertedZ = depthInvertedZ;
    return true;
}

void CudaInterop::UnmapD3D11Frame() {
    if (m_mappedCount <= 0) {
        return;
    }
    cudaSetDevice(m_deviceId);
    cudaGraphicsResource_t resources[2]{ m_d3d11ColorRes, m_d3d11DepthRes };
    cudaGraphicsUnmapResources(m_mappedCount, resources, m_stream);
    m_mappedCount = 0;
}

bool CudaInterop::ImportD3D12Color(
    HANDLE sharedHandle,
    uint64_t allocationSizeBytes,
    uint32_t width,
    uint32_t height,
    DXGI_FORMAT format
) {
    if (!m_initialized || sharedHandle == nullptr || allocationSizeBytes == 0) {
        return false;
    }
    cudaSetDevice(m_deviceId);

    cudaChannelFormatDesc chanDesc{};
    if (!DxgiFormatToCudaChannelDesc(format, chanDesc)) {
        NB_LOG_ERROR(std::format("Format DXGI {} non supporte pour l'import CUDA D3D12.", DxgiFormatToString(format)));
        return false;
    }

    if (m_d3d12ColorMipArray != nullptr) {
        cudaFreeMipmappedArray(m_d3d12ColorMipArray);
        m_d3d12ColorMipArray = nullptr;
        m_d3d12ColorArray    = nullptr;
    }
    if (m_d3d12ColorExtMem != nullptr) {
        cudaDestroyExternalMemory(m_d3d12ColorExtMem);
        m_d3d12ColorExtMem = nullptr;
    }

    cudaExternalMemoryHandleDesc memDesc{};
    memDesc.type                = cudaExternalMemoryHandleTypeD3D12Resource;
    memDesc.handle.win32.handle = sharedHandle;
    memDesc.size                = allocationSizeBytes;
    memDesc.flags               = cudaExternalMemoryDedicated;

    if (!NB_CHECK_CUDA(cudaImportExternalMemory(&m_d3d12ColorExtMem, &memDesc))) {
        return false;
    }

    cudaExternalMemoryMipmappedArrayDesc mipDesc{};
    mipDesc.offset     = 0;
    mipDesc.formatDesc = chanDesc;
    mipDesc.extent     = make_cudaExtent(width, height, 0);
    mipDesc.flags      = cudaArraySurfaceLoadStore;
    mipDesc.numLevels  = 1;

    if (!NB_CHECK_CUDA(cudaExternalMemoryGetMappedMipmappedArray(&m_d3d12ColorMipArray, m_d3d12ColorExtMem, &mipDesc))) {
        cudaDestroyExternalMemory(m_d3d12ColorExtMem);
        m_d3d12ColorExtMem = nullptr;
        return false;
    }

    if (!NB_CHECK_CUDA(cudaGetMipmappedArrayLevel(&m_d3d12ColorArray, m_d3d12ColorMipArray, 0))) {
        cudaFreeMipmappedArray(m_d3d12ColorMipArray);
        m_d3d12ColorMipArray = nullptr;
        cudaDestroyExternalMemory(m_d3d12ColorExtMem);
        m_d3d12ColorExtMem = nullptr;
        return false;
    }
    return true;
}

bool CudaInterop::ImportD3D12Depth(
    HANDLE sharedHandle,
    uint64_t allocationSizeBytes,
    uint32_t width,
    uint32_t height
) {
    if (!m_initialized || sharedHandle == nullptr || allocationSizeBytes == 0) {
        return false;
    }
    cudaSetDevice(m_deviceId);

    if (m_d3d12DepthMipArray != nullptr) {
        cudaFreeMipmappedArray(m_d3d12DepthMipArray);
        m_d3d12DepthMipArray = nullptr;
        m_d3d12DepthArray    = nullptr;
    }
    if (m_d3d12DepthExtMem != nullptr) {
        cudaDestroyExternalMemory(m_d3d12DepthExtMem);
        m_d3d12DepthExtMem = nullptr;
    }

    cudaExternalMemoryHandleDesc memDesc{};
    memDesc.type                = cudaExternalMemoryHandleTypeD3D12Resource;
    memDesc.handle.win32.handle = sharedHandle;
    memDesc.size                = allocationSizeBytes;
    memDesc.flags               = cudaExternalMemoryDedicated;

    if (!NB_CHECK_CUDA(cudaImportExternalMemory(&m_d3d12DepthExtMem, &memDesc))) {
        return false;
    }

    cudaExternalMemoryMipmappedArrayDesc mipDesc{};
    mipDesc.offset     = 0;
    mipDesc.formatDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    mipDesc.extent     = make_cudaExtent(width, height, 0);
    mipDesc.flags      = cudaArraySurfaceLoadStore;
    mipDesc.numLevels  = 1;

    if (!NB_CHECK_CUDA(cudaExternalMemoryGetMappedMipmappedArray(&m_d3d12DepthMipArray, m_d3d12DepthExtMem, &mipDesc))) {
        cudaDestroyExternalMemory(m_d3d12DepthExtMem);
        m_d3d12DepthExtMem = nullptr;
        return false;
    }

    if (!NB_CHECK_CUDA(cudaGetMipmappedArrayLevel(&m_d3d12DepthArray, m_d3d12DepthMipArray, 0))) {
        cudaFreeMipmappedArray(m_d3d12DepthMipArray);
        m_d3d12DepthMipArray = nullptr;
        cudaDestroyExternalMemory(m_d3d12DepthExtMem);
        m_d3d12DepthExtMem = nullptr;
        return false;
    }
    return true;
}

bool CudaInterop::ImportD3D12Fence(HANDLE sharedFenceHandle) {
    if (!m_initialized || sharedFenceHandle == nullptr) {
        return false;
    }
    cudaSetDevice(m_deviceId);

    if (m_d3d12ExtSemaphore != nullptr) {
        cudaDestroyExternalSemaphore(m_d3d12ExtSemaphore);
        m_d3d12ExtSemaphore = nullptr;
    }

    cudaExternalSemaphoreHandleDesc semDesc{};
    semDesc.type                = cudaExternalSemaphoreHandleTypeD3D12Fence;
    semDesc.handle.win32.handle = sharedFenceHandle;
    semDesc.flags               = 0;

    return NB_CHECK_CUDA(cudaImportExternalSemaphore(&m_d3d12ExtSemaphore, &semDesc));
}

void CudaInterop::ReleaseD3D12ExternalResources() {
    if (m_deviceId >= 0) {
        cudaSetDevice(m_deviceId);
    }
    if (m_d3d12ColorMipArray != nullptr) {
        cudaFreeMipmappedArray(m_d3d12ColorMipArray);
        m_d3d12ColorMipArray = nullptr;
        m_d3d12ColorArray    = nullptr;
    }
    if (m_d3d12ColorExtMem != nullptr) {
        cudaDestroyExternalMemory(m_d3d12ColorExtMem);
        m_d3d12ColorExtMem = nullptr;
    }
    if (m_d3d12DepthMipArray != nullptr) {
        cudaFreeMipmappedArray(m_d3d12DepthMipArray);
        m_d3d12DepthMipArray = nullptr;
        m_d3d12DepthArray    = nullptr;
    }
    if (m_d3d12DepthExtMem != nullptr) {
        cudaDestroyExternalMemory(m_d3d12DepthExtMem);
        m_d3d12DepthExtMem = nullptr;
    }
    if (m_d3d12ExtSemaphore != nullptr) {
        cudaDestroyExternalSemaphore(m_d3d12ExtSemaphore);
        m_d3d12ExtSemaphore = nullptr;
    }
}

bool CudaInterop::WaitD3D12FenceAsync(uint64_t fenceValue) {
    if (!m_initialized || m_d3d12ExtSemaphore == nullptr) {
        return false;
    }
    cudaSetDevice(m_deviceId);
    cudaExternalSemaphoreWaitParams waitParams{};
    waitParams.params.fence.value = fenceValue;
    return NB_CHECK_CUDA(cudaWaitExternalSemaphoresAsync(&m_d3d12ExtSemaphore, &waitParams, 1, m_stream));
}

bool CudaInterop::SignalD3D12FenceAsync(uint64_t fenceValue) {
    if (!m_initialized || m_d3d12ExtSemaphore == nullptr) {
        return false;
    }
    cudaSetDevice(m_deviceId);
    cudaExternalSemaphoreSignalParams sigParams{};
    sigParams.params.fence.value = fenceValue;
    return NB_CHECK_CUDA(cudaSignalExternalSemaphoresAsync(&m_d3d12ExtSemaphore, &sigParams, 1, m_stream));
}

bool CudaInterop::GetD3D12MappedFrame(
    bool depthValid,
    uint32_t width,
    uint32_t height,
    DXGI_FORMAT colorFormat,
    bool depthInvertedZ,
    CudaMappedFrame& outFrame
) const {
    outFrame = {};
    if (!m_initialized || m_d3d12ColorArray == nullptr) {
        return false;
    }
    outFrame.colorArray     = m_d3d12ColorArray;
    outFrame.depthArray     = (depthValid && m_d3d12DepthArray != nullptr) ? m_d3d12DepthArray : nullptr;
    outFrame.stream         = m_stream;
    outFrame.width          = width;
    outFrame.height         = height;
    outFrame.colorFormat    = colorFormat;
    outFrame.depthFormat    = outFrame.depthArray != nullptr ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_UNKNOWN;
    outFrame.depthValid     = (outFrame.depthArray != nullptr);
    outFrame.depthInvertedZ = depthInvertedZ;
    return true;
}

void CudaInterop::RecordStartEvent() {
    if (!m_initialized || m_evtStart == nullptr) {
        return;
    }
    cudaSetDevice(m_deviceId);
    cudaEventRecord(m_evtStart, m_stream);
    m_evtStarted = true;
}

float CudaInterop::RecordStopEventAndQueryMs() {
    if (!m_initialized || !m_evtStarted || m_evtStop == nullptr) {
        return 0.0f;
    }
    cudaSetDevice(m_deviceId);
    cudaEventRecord(m_evtStop, m_stream);
    m_evtStarted = false;

    if (cudaEventQuery(m_evtStop) == cudaSuccess) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, m_evtStart, m_evtStop) == cudaSuccess) {
            return ms;
        }
    }
    return 0.0f;
}

} // namespace neural::hook
