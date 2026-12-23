#include "Dx12Backend.hpp"

#include "ErrorUtils.hpp"
#include "Logger.hpp"

#include <d3dcompiler.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

namespace neural::hook {

namespace {

using Microsoft::WRL::ComPtr;

constexpr const char* kDx12DepthNormalizeSingleHlsl = R"HLSL(
Texture2D<float> gDepthIn : register(t0);
RWTexture2D<float> gDepthOut : register(u0);

cbuffer DepthParams : register(b0) {
    uint gWidth;
    uint gHeight;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) {
        return;
    }
    float d = gDepthIn.Load(int3(dtid.xy, 0));
    gDepthOut[dtid.xy] = saturate(d);
}
)HLSL";

constexpr const char* kDx12DepthNormalizeMsaaHlsl = R"HLSL(
Texture2DMS<float> gDepthIn : register(t0);
RWTexture2D<float> gDepthOut : register(u0);

cbuffer DepthParams : register(b0) {
    uint gWidth;
    uint gHeight;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gWidth || dtid.y >= gHeight) {
        return;
    }
    float d = gDepthIn.Load(int2(dtid.xy), 0);
    gDepthOut[dtid.xy] = saturate(d);
}
)HLSL";

D3D12_RESOURCE_BARRIER MakeTransitionBarrier(
    ID3D12Resource* res,
    D3D12_RESOURCE_STATES before,
    D3D12_RESOURCE_STATES after
) noexcept {
    D3D12_RESOURCE_BARRIER b{};
    b.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Flags                  = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.Transition.pResource   = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter  = after;
    return b;
}

D3D12_HEAP_PROPERTIES MakeDefaultHeapProps() noexcept {
    D3D12_HEAP_PROPERTIES props{};
    props.Type                 = D3D12_HEAP_TYPE_DEFAULT;
    props.CPUPageProperty      = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    props.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    props.CreationNodeMask     = 1;
    props.VisibleNodeMask      = 1;
    return props;
}

DXGI_FORMAT DepthFormatToTypeless(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
        case DXGI_FORMAT_D32_FLOAT:            return DXGI_FORMAT_R32_TYPELESS;
        case DXGI_FORMAT_D24_UNORM_S8_UINT:    return DXGI_FORMAT_R24G8_TYPELESS;
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32G8X24_TYPELESS;
        case DXGI_FORMAT_D16_UNORM:            return DXGI_FORMAT_R16_TYPELESS;
        default:                               return fmt;
    }
}

} // namespace

bool Dx12Backend::Initialize(IDXGISwapChain* swapChain) {
    if (swapChain == nullptr) {
        return false;
    }

    ComPtr<ID3D12Device> dev;
    if (!NB_CHECK_HR(swapChain->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(dev.GetAddressOf())))) {
        return false;
    }
    m_device = dev;

    if (!NB_CHECK_HR(m_device->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            IID_PPV_ARGS(m_cmdAllocator.ReleaseAndGetAddressOf())))) {
        return false;
    }

    if (!NB_CHECK_HR(m_device->CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            m_cmdAllocator.Get(),
            nullptr,
            IID_PPV_ARGS(m_cmdList.ReleaseAndGetAddressOf())))) {
        return false;
    }
    if (!NB_CHECK_HR(m_cmdList->Close())) {
        return false;
    }

    if (!NB_CHECK_HR(m_device->CreateFence(
            0,
            D3D12_FENCE_FLAG_SHARED,
            IID_PPV_ARGS(m_sharedFence.ReleaseAndGetAddressOf())))) {
        return false;
    }

    if (!NB_CHECK_HR(m_device->CreateSharedHandle(
            m_sharedFence.Get(),
            nullptr,
            GENERIC_ALL,
            nullptr,
            &m_sharedFenceHandle))) {
        return false;
    }

    m_cpuFenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (m_cpuFenceEvent == nullptr) {
        NB_LOG_ERROR("Dx12Backend : CreateEventW echoue.");
        return false;
    }

    if (!EnsureDepthComputePipeline()) {
        return false;
    }

    // Apparie immediatement une CommandQueue DIRECT capturee avant le premier Present
    {
        std::lock_guard<std::mutex> lock(m_stateMutex);
        for (const auto& q : m_pendingQueues) {
            ComPtr<ID3D12Device> qDev;
            if (SUCCEEDED(q->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(qDev.GetAddressOf()))) &&
                qDev.Get() == m_device.Get()) {
                m_directQueue = q;
                NB_LOG_INFO("Dx12Backend : CommandQueue DIRECT associee depuis le cache de demarrage.");
                break;
            }
        }
        m_pendingQueues.clear();
    }

    m_initialized = true;
    NB_LOG_INFO("Dx12Backend initialise avec succes (Fence partage + pipeline Compute Z-Buffer prets).");
    return true;
}

bool Dx12Backend::EnsureDepthComputePipeline() {
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType                         = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors                    = 1;
    srvRange.BaseShaderRegister                = 0;
    srvRange.RegisterSpace                     = 0;
    srvRange.OffsetInDescriptorsFromTableStart = 0;

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType                         = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors                    = 1;
    uavRange.BaseShaderRegister                = 0;
    uavRange.RegisterSpace                     = 0;
    uavRange.OffsetInDescriptorsFromTableStart = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType                       = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].ShaderVisibility                    = D3D12_SHADER_VISIBILITY_ALL;
    params[0].DescriptorTable.NumDescriptorRanges = 1;
    params[0].DescriptorTable.pDescriptorRanges   = &srvRange;

    params[1].ParameterType                       = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].ShaderVisibility                    = D3D12_SHADER_VISIBILITY_ALL;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges   = &uavRange;

    params[2].ParameterType            = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].ShaderVisibility         = D3D12_SHADER_VISIBILITY_ALL;
    params[2].Constants.ShaderRegister = 0;
    params[2].Constants.RegisterSpace  = 0;
    params[2].Constants.Num32BitValues = 2;

    D3D12_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.NumParameters = static_cast<UINT>(std::size(params));
    rsDesc.pParameters   = params;
    rsDesc.Flags         = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ComPtr<ID3DBlob> rsBlob;
    ComPtr<ID3DBlob> errBlob;
    if (FAILED(D3D12SerializeRootSignature(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1_0, rsBlob.GetAddressOf(), errBlob.GetAddressOf()))) {
        const char* msg = errBlob ? static_cast<const char*>(errBlob->GetBufferPointer()) : "inconnue";
        NB_LOG_ERROR(std::format("D3D12SerializeRootSignature echoue : {}", msg));
        return false;
    }

    if (!NB_CHECK_HR(m_device->CreateRootSignature(
            0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(),
            IID_PPV_ARGS(m_depthRootSig.ReleaseAndGetAddressOf())))) {
        return false;
    }

    auto buildPso = [&](const char* hlsl, const char* name, ComPtr<ID3D12PipelineState>& outPso) -> bool {
        ComPtr<ID3DBlob> csBlob;
        ComPtr<ID3DBlob> csErr;
        if (FAILED(D3DCompile(hlsl, std::strlen(hlsl), name, nullptr, nullptr, "main", "cs_5_0",
                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, csBlob.GetAddressOf(), csErr.GetAddressOf()))) {
            const char* msg = csErr ? static_cast<const char*>(csErr->GetBufferPointer()) : "inconnue";
            NB_LOG_ERROR(std::format("Compilation HLSL DX12 '{}' echouee : {}", name, msg));
            return false;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
        psoDesc.pRootSignature = m_depthRootSig.Get();
        psoDesc.CS.pShaderBytecode = csBlob->GetBufferPointer();
        psoDesc.CS.BytecodeLength  = csBlob->GetBufferSize();
        return NB_CHECK_HR(m_device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(outPso.ReleaseAndGetAddressOf())));
    };

    if (!buildPso(kDx12DepthNormalizeSingleHlsl, "DX12DepthCS", m_depthPsoSingle) ||
        !buildPso(kDx12DepthNormalizeMsaaHlsl, "DX12DepthMsaaCS", m_depthPsoMsaa)) {
        return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
    heapDesc.Type           = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.NumDescriptors = 2; // [0] = SRV Depth source, [1] = UAV Depth R32F output
    heapDesc.Flags          = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (!NB_CHECK_HR(m_device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(m_srvUavHeap.ReleaseAndGetAddressOf())))) {
        return false;
    }
    m_descIncSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return true;
}

void Dx12Backend::Shutdown() {
    if (m_pendingFenceValue > 0 && m_sharedFence) {
        WaitForCaptureFenceCpu(m_pendingFenceValue);
    }

    ClearTrackedDepthResources();
    ReleaseSharedResources();

    if (m_sharedFenceHandle != nullptr) {
        CloseHandle(m_sharedFenceHandle);
        m_sharedFenceHandle = nullptr;
    }
    if (m_cpuFenceEvent != nullptr) {
        CloseHandle(m_cpuFenceEvent);
        m_cpuFenceEvent = nullptr;
    }

    m_sharedFence.Reset();
    m_srvUavHeap.Reset();
    m_depthPsoSingle.Reset();
    m_depthPsoMsaa.Reset();
    m_depthRootSig.Reset();
    m_cmdList.Reset();
    m_cmdAllocator.Reset();
    m_directQueue.Reset();
    m_device.Reset();
    m_initialized = false;
}

void Dx12Backend::OnResizeBuffers() {
    if (m_pendingFenceValue > 0 && m_sharedFence) {
        WaitForCaptureFenceCpu(m_pendingFenceValue);
    }
    ClearTrackedDepthResources();
    ReleaseSharedResources();
    m_width        = 0;
    m_height       = 0;
    m_cudaImported = false;
}

void Dx12Backend::ReleaseSharedResources() {
    m_depthStage.Reset();
    m_depthStageW    = 0;
    m_depthStageH    = 0;
    m_depthStageMsaa = 1;
    m_depthStageFmt  = DXGI_FORMAT_UNKNOWN;

    m_sharedColor.Reset();
    m_sharedDepthR32F.Reset();
    if (m_sharedColorHandle != nullptr) {
        CloseHandle(m_sharedColorHandle);
        m_sharedColorHandle = nullptr;
    }
    if (m_sharedDepthHandle != nullptr) {
        CloseHandle(m_sharedDepthHandle);
        m_sharedDepthHandle = nullptr;
    }
}

void Dx12Backend::ClearTrackedDepthResources() {
    std::lock_guard<std::mutex> lock(m_stateMutex);
    m_dsvRegistry.clear();
    m_resourceStates.clear();
    m_pendingQueues.clear();
}

bool Dx12Backend::WaitForCaptureFenceCpu(uint64_t value) {
    if (!m_sharedFence || value == 0 || m_cpuFenceEvent == nullptr) {
        return true;
    }
    if (m_sharedFence->GetCompletedValue() >= value) {
        return true;
    }
    if (!NB_CHECK_HR(m_sharedFence->SetEventOnCompletion(value, m_cpuFenceEvent))) {
        return false;
    }
    return WaitForSingleObject(m_cpuFenceEvent, 500) == WAIT_OBJECT_0;
}

void Dx12Backend::OnExecuteCommandLists(ID3D12CommandQueue* queue) {
    if (queue == nullptr || queue->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT) {
        return;
    }

    if (!m_initialized || !m_device) {
        std::lock_guard<std::mutex> lock(m_stateMutex);
        bool exists = false;
        for (const auto& existing : m_pendingQueues) {
            if (existing.Get() == queue) {
                exists = true;
                break;
            }
        }
        if (!exists && m_pendingQueues.size() < 16) {
            m_pendingQueues.emplace_back(queue);
        }
        return;
    }

    if (m_directQueue.Get() == queue) {
        return;
    }

    ComPtr<ID3D12Device> queueDev;
    if (SUCCEEDED(queue->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(queueDev.GetAddressOf())))) {
        if (queueDev.Get() == m_device.Get()) {
            m_directQueue = queue;
            NB_LOG_INFO("Dx12Backend : CommandQueue DIRECT principale capturee.");
        }
    }
}

void Dx12Backend::OnCreateDepthStencilView(
    ID3D12Device* device,
    ID3D12Resource* resource,
    D3D12_CPU_DESCRIPTOR_HANDLE destDescriptor,
    const D3D12_DEPTH_STENCIL_VIEW_DESC* desc
) {
    if (resource == nullptr || (m_device && device != m_device.Get())) {
        return;
    }

    const D3D12_RESOURCE_DESC resDesc = resource->GetDesc();
    if (resDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || resDesc.Width < 256 || resDesc.Height < 256) {
        return;
    }

    const DXGI_FORMAT effectiveFmt = (desc != nullptr && desc->Format != DXGI_FORMAT_UNKNOWN) ? desc->Format : resDesc.Format;
    const DXGI_FORMAT srvFmt       = DepthFormatToTypeless(resDesc.Format);
    const DXGI_FORMAT finalSrvFmt  = DepthResourceToSrvFormat(srvFmt != DXGI_FORMAT_UNKNOWN ? srvFmt : effectiveFmt);
    if (finalSrvFmt == DXGI_FORMAT_UNKNOWN) {
        return;
    }

    std::lock_guard<std::mutex> lock(m_stateMutex);
    DsvEntry entry{};
    entry.resource      = resource;
    entry.rawFormat     = resDesc.Format;
    entry.srvFormat     = finalSrvFmt;
    entry.width         = static_cast<uint32_t>(resDesc.Width);
    entry.height        = resDesc.Height;
    entry.sampleCount   = resDesc.SampleDesc.Count;
    entry.allowSrv      = (resDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0;
    entry.lastSeenFrame = m_frameIndex;
    m_dsvRegistry[destDescriptor.ptr] = std::move(entry);
}

void Dx12Backend::OnResourceBarrier(UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) {
    if (barriers == nullptr || numBarriers == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(m_stateMutex);
    for (UINT i = 0; i < numBarriers; ++i) {
        const auto& b = barriers[i];
        if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && b.Transition.pResource != nullptr) {
            if (b.Transition.Subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || b.Transition.Subresource == 0) {
                m_resourceStates[b.Transition.pResource] = b.Transition.StateAfter;
            }
        }
    }
}

void Dx12Backend::OnOMSetRenderTargets(const D3D12_CPU_DESCRIPTOR_HANDLE* dsvHandle) {
    if (!m_initialized || dsvHandle == nullptr || dsvHandle->ptr == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(m_stateMutex);
    auto it = m_dsvRegistry.find(dsvHandle->ptr);
    if (it != m_dsvRegistry.end()) {
        ++it->second.bindHits;
        it->second.lastSeenFrame = m_frameIndex;
    }
}

void Dx12Backend::OnClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle, D3D12_CLEAR_FLAGS clearFlags, FLOAT depth) {
    if (!m_initialized || (clearFlags & D3D12_CLEAR_FLAG_DEPTH) == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(m_stateMutex);
    auto it = m_dsvRegistry.find(dsvHandle.ptr);
    if (it != m_dsvRegistry.end()) {
        ++it->second.clearHits;
        it->second.invertedZ     = (depth <= 0.001f);
        it->second.lastSeenFrame = m_frameIndex;
    }
}

bool Dx12Backend::EnsureSharedResources(const D3D12_RESOURCE_DESC& backDesc, CudaInterop& cuda) {
    const uint32_t w        = static_cast<uint32_t>(backDesc.Width);
    const uint32_t h        = backDesc.Height;
    const DXGI_FORMAT fmt   = StripSrgbFormat(backDesc.Format);

    if (m_sharedColor && m_sharedDepthR32F &&
        m_width == w && m_height == h && m_colorFormat == fmt && m_cudaImported) {
        return true;
    }

    if (m_pendingFenceValue > 0 && m_sharedFence) {
        WaitForCaptureFenceCpu(m_pendingFenceValue);
    }

    cuda.ReleaseD3D12ExternalResources();
    ReleaseSharedResources();
    m_cudaImported = false;

    const D3D12_HEAP_PROPERTIES heapProps = MakeDefaultHeapProps();

    D3D12_FEATURE_DATA_FORMAT_SUPPORT fmtSupport{};
    fmtSupport.Format = fmt;
    D3D12_RESOURCE_FLAGS colorFlags = D3D12_RESOURCE_FLAG_NONE;
    if (SUCCEEDED(m_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fmtSupport, sizeof(fmtSupport))) &&
        (fmtSupport.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0) {
        colorFlags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }

    D3D12_RESOURCE_DESC colorDesc{};
    colorDesc.Dimension        = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    colorDesc.Width            = w;
    colorDesc.Height           = h;
    colorDesc.DepthOrArraySize = 1;
    colorDesc.MipLevels        = 1;
    colorDesc.Format           = fmt;
    colorDesc.SampleDesc.Count = 1;
    colorDesc.Layout           = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    colorDesc.Flags            = colorFlags;

    if (!NB_CHECK_HR(m_device->CreateCommittedResource(
            &heapProps,
            D3D12_HEAP_FLAG_SHARED,
            &colorDesc,
            D3D12_RESOURCE_STATE_COMMON,
            nullptr,
            IID_PPV_ARGS(m_sharedColor.ReleaseAndGetAddressOf())))) {
        return false;
    }

    D3D12_RESOURCE_DESC depthDesc = colorDesc;
    depthDesc.Format = DXGI_FORMAT_R32_FLOAT;
    depthDesc.Flags  = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    if (!NB_CHECK_HR(m_device->CreateCommittedResource(
            &heapProps,
            D3D12_HEAP_FLAG_SHARED,
            &depthDesc,
            D3D12_RESOURCE_STATE_COMMON,
            nullptr,
            IID_PPV_ARGS(m_sharedDepthR32F.ReleaseAndGetAddressOf())))) {
        return false;
    }

    if (!NB_CHECK_HR(m_device->CreateSharedHandle(m_sharedColor.Get(), nullptr, GENERIC_ALL, nullptr, &m_sharedColorHandle)) ||
        !NB_CHECK_HR(m_device->CreateSharedHandle(m_sharedDepthR32F.Get(), nullptr, GENERIC_ALL, nullptr, &m_sharedDepthHandle))) {
        return false;
    }

    // Creation de l'UAV sur le slot 1 du Descriptor Heap
    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
    uavDesc.Format               = DXGI_FORMAT_R32_FLOAT;
    uavDesc.ViewDimension        = D3D12_UAV_DIMENSION_TEXTURE2D;
    uavDesc.Texture2D.MipSlice   = 0;
    uavDesc.Texture2D.PlaneSlice = 0;

    D3D12_CPU_DESCRIPTOR_HANDLE uavCpu = m_srvUavHeap->GetCPUDescriptorHandleForHeapStart();
    uavCpu.ptr += m_descIncSize;
    m_device->CreateUnorderedAccessView(m_sharedDepthR32F.Get(), nullptr, &uavDesc, uavCpu);

    if (!cuda.IsInitialized()) {
        const LUID luid = m_device->GetAdapterLuid();
        if (!cuda.InitializeForD3D12(luid)) {
            return false;
        }
    }

    const D3D12_RESOURCE_ALLOCATION_INFO colorAlloc = m_device->GetResourceAllocationInfo(0, 1, &colorDesc);
    const D3D12_RESOURCE_ALLOCATION_INFO depthAlloc = m_device->GetResourceAllocationInfo(0, 1, &depthDesc);

    if (!cuda.ImportD3D12Color(m_sharedColorHandle, colorAlloc.SizeInBytes, w, h, fmt) ||
        !cuda.ImportD3D12Depth(m_sharedDepthHandle, depthAlloc.SizeInBytes, w, h) ||
        !cuda.ImportD3D12Fence(m_sharedFenceHandle)) {
        return false;
    }

    m_width        = w;
    m_height       = h;
    m_colorFormat  = fmt;
    m_cudaImported = true;

    NB_LOG_INFO(std::format(
        "Ressources partagees DX12<->CUDA creees : {}x{} ({}, colorAlloc={} Mo, depthAlloc={} Mo)",
        m_width, m_height, DxgiFormatToString(m_colorFormat),
        colorAlloc.SizeInBytes / (1024 * 1024),
        depthAlloc.SizeInBytes / (1024 * 1024)
    ));
    return true;
}

bool Dx12Backend::EnsureDepthStagingResource(const DsvEntry& candidate) {
    const DXGI_FORMAT typelessFmt = DepthFormatToTypeless(candidate.rawFormat);
    if (m_depthStage &&
        m_depthStageW == candidate.width &&
        m_depthStageH == candidate.height &&
        m_depthStageMsaa == candidate.sampleCount &&
        m_depthStageFmt == typelessFmt) {
        return true;
    }

    m_depthStage.Reset();

    const D3D12_HEAP_PROPERTIES heapProps = MakeDefaultHeapProps();
    D3D12_RESOURCE_DESC stageDesc{};
    stageDesc.Dimension        = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    stageDesc.Width            = candidate.width;
    stageDesc.Height           = candidate.height;
    stageDesc.DepthOrArraySize = 1;
    stageDesc.MipLevels        = 1;
    stageDesc.Format           = typelessFmt;
    stageDesc.SampleDesc.Count = candidate.sampleCount;
    stageDesc.Layout           = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    stageDesc.Flags            = D3D12_RESOURCE_FLAG_NONE;

    if (!NB_CHECK_HR(m_device->CreateCommittedResource(
            &heapProps,
            D3D12_HEAP_FLAG_NONE,
            &stageDesc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            nullptr,
            IID_PPV_ARGS(m_depthStage.ReleaseAndGetAddressOf())))) {
        return false;
    }

    // Creation du SRV sur le slot 0 du Descriptor Heap
    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.Format                  = candidate.srvFormat;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (candidate.sampleCount > 1) {
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
    } else {
        srvDesc.ViewDimension             = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MostDetailedMip = 0;
        srvDesc.Texture2D.MipLevels       = 1;
        srvDesc.Texture2D.PlaneSlice      = 0;
    }

    m_device->CreateShaderResourceView(m_depthStage.Get(), &srvDesc, m_srvUavHeap->GetCPUDescriptorHandleForHeapStart());

    m_depthStageW    = candidate.width;
    m_depthStageH    = candidate.height;
    m_depthStageMsaa = candidate.sampleCount;
    m_depthStageFmt  = typelessFmt;
    return true;
}

bool Dx12Backend::CaptureFrame(
    IDXGISwapChain* swapChain,
    CudaInterop& cuda,
    FrameMetadata& outMeta,
    const FrameProcessFn& processFn,
    const WriteCurrentFn& writeCurrentFn,
    const PresentMidFn& presentMidFn
) {
    outMeta = {};
    if (!m_initialized || swapChain == nullptr || !m_directQueue) {
        return false;
    }

    const auto cpuStart = std::chrono::high_resolution_clock::now();

    ComPtr<IDXGISwapChain3> sc3;
    if (!NB_CHECK_HR(swapChain->QueryInterface(IID_PPV_ARGS(sc3.GetAddressOf())))) {
        return false;
    }

    const UINT backIdx = sc3->GetCurrentBackBufferIndex();
    ComPtr<ID3D12Resource> backBuffer;
    if (!NB_CHECK_HR(sc3->GetBuffer(backIdx, IID_PPV_ARGS(backBuffer.GetAddressOf())))) {
        return false;
    }

    const D3D12_RESOURCE_DESC backDesc = backBuffer->GetDesc();
    if (backDesc.Width < 256 || backDesc.Height < 256) {
        return false;
    }
    if (!EnsureSharedResources(backDesc, cuda)) {
        return false;
    }

    // Attente de fin d'execution de la precedente command list de capture avant Reset
    if (m_pendingFenceValue > 0 && !WaitForCaptureFenceCpu(m_pendingFenceValue)) {
        return false;
    }

    // Selection du meilleur Z-Buffer DSV et nettoyage des entrees inactives
    DsvEntry bestDepth{};
    D3D12_RESOURCE_STATES bestDepthState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    bool hasDepth = false;
    const float targetAspect = static_cast<float>(m_width) / static_cast<float>(m_height);
    {
        std::lock_guard<std::mutex> lock(m_stateMutex);
        uint64_t bestScore = 0;
        for (auto it = m_dsvRegistry.begin(); it != m_dsvRegistry.end(); ) {
            if (m_frameIndex > it->second.lastSeenFrame + 180) {
                it = m_dsvRegistry.erase(it);
                continue;
            }
            const float aspect = static_cast<float>(it->second.width) / static_cast<float>(it->second.height);
            if (std::fabs(aspect - targetAspect) <= 0.08f) {
                const bool exactMatch = (it->second.width == m_width && it->second.height == m_height);
                const uint64_t score = (exactMatch ? 1000000ull : 0ull) + it->second.bindHits * 10ull + it->second.clearHits * 50ull;
                if (score > bestScore) {
                    bestScore = score;
                    bestDepth = it->second;
                    hasDepth  = true;
                }
            }
            it->second.bindHits  = 0;
            it->second.clearHits = 0;
            ++it;
        }
        if (hasDepth && bestDepth.resource) {
            auto stIt = m_resourceStates.find(bestDepth.resource.Get());
            if (stIt != m_resourceStates.end()) {
                bestDepthState = stIt->second;
            }
        }
    }

    const bool stageDepthReady = hasDepth && bestDepth.resource && EnsureDepthStagingResource(bestDepth);

    if (!NB_CHECK_HR(m_cmdAllocator->Reset()) || !NB_CHECK_HR(m_cmdList->Reset(m_cmdAllocator.Get(), nullptr))) {
        return false;
    }

    // 1. Copie VRAM -> VRAM du Color Buffer (SwapChain backbuffer est garanti en PRESENT)
    D3D12_RESOURCE_BARRIER colorPreBarriers[2]{
        MakeTransitionBarrier(backBuffer.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
        MakeTransitionBarrier(m_sharedColor.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)
    };
    m_cmdList->ResourceBarrier(2, colorPreBarriers);
    m_cmdList->CopyResource(m_sharedColor.Get(), backBuffer.Get());

    D3D12_RESOURCE_BARRIER colorPostBarriers[2]{
        MakeTransitionBarrier(backBuffer.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT),
        MakeTransitionBarrier(m_sharedColor.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)
    };
    m_cmdList->ResourceBarrier(2, colorPostBarriers);

    // 2. Copie + Normalisation Compute du Z-Buffer en VRAM vers m_sharedDepthR32F
    if (stageDepthReady) {
        if (bestDepthState != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            const D3D12_RESOURCE_BARRIER dPre = MakeTransitionBarrier(
                bestDepth.resource.Get(), bestDepthState, D3D12_RESOURCE_STATE_COPY_SOURCE
            );
            m_cmdList->ResourceBarrier(1, &dPre);
        }

        m_cmdList->CopyResource(m_depthStage.Get(), bestDepth.resource.Get());

        if (bestDepthState != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            const D3D12_RESOURCE_BARRIER dRestore = MakeTransitionBarrier(
                bestDepth.resource.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, bestDepthState
            );
            m_cmdList->ResourceBarrier(1, &dRestore);
        }

        D3D12_RESOURCE_BARRIER csPre[2]{
            MakeTransitionBarrier(m_depthStage.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            MakeTransitionBarrier(m_sharedDepthR32F.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        };
        m_cmdList->ResourceBarrier(2, csPre);

        ID3D12DescriptorHeap* heaps[] = { m_srvUavHeap.Get() };
        m_cmdList->SetDescriptorHeaps(1, heaps);
        m_cmdList->SetComputeRootSignature(m_depthRootSig.Get());
        m_cmdList->SetPipelineState((bestDepth.sampleCount > 1) ? m_depthPsoMsaa.Get() : m_depthPsoSingle.Get());

        D3D12_GPU_DESCRIPTOR_HANDLE srvGpu = m_srvUavHeap->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE uavGpu = srvGpu;
        uavGpu.ptr += m_descIncSize;

        m_cmdList->SetComputeRootDescriptorTable(0, srvGpu);
        m_cmdList->SetComputeRootDescriptorTable(1, uavGpu);
        const UINT dims[2] = { m_width, m_height };
        m_cmdList->SetComputeRoot32BitConstants(2, 2, dims, 0);

        m_cmdList->Dispatch((m_width + 7u) / 8u, (m_height + 7u) / 8u, 1);

        D3D12_RESOURCE_BARRIER csPost[2]{
            MakeTransitionBarrier(m_depthStage.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            MakeTransitionBarrier(m_sharedDepthR32F.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)
        };
        m_cmdList->ResourceBarrier(2, csPost);
    }

    if (!NB_CHECK_HR(m_cmdList->Close())) {
        return false;
    }

    ID3D12CommandList* lists[] = { m_cmdList.Get() };
    m_directQueue->ExecuteCommandLists(1, lists);

    // 3. Synchronisation Fence partage D3D12 -> CUDA (aucune copie CPU)
    const uint64_t signalVal = ++m_fenceValue;
    if (!NB_CHECK_HR(m_directQueue->Signal(m_sharedFence.Get(), signalVal))) {
        return false;
    }
    m_pendingFenceValue = signalVal;

    auto copySharedToBackBuffer = [&](ID3D12Resource* targetBack, uint64_t waitCpuVal, uint64_t waitGpuVal) -> bool {
        if (waitGpuVal > 0) {
            m_directQueue->Wait(m_sharedFence.Get(), waitGpuVal);
        }
        if (waitCpuVal > 0 && !WaitForCaptureFenceCpu(waitCpuVal)) {
            return false;
        }
        if (FAILED(m_cmdAllocator->Reset()) || FAILED(m_cmdList->Reset(m_cmdAllocator.Get(), nullptr))) {
            return false;
        }
        D3D12_RESOURCE_BARRIER preInj[2]{
            MakeTransitionBarrier(m_sharedColor.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
            MakeTransitionBarrier(targetBack, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)
        };
        m_cmdList->ResourceBarrier(2, preInj);
        m_cmdList->CopyResource(targetBack, m_sharedColor.Get());
        D3D12_RESOURCE_BARRIER postInj[2]{
            MakeTransitionBarrier(m_sharedColor.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
            MakeTransitionBarrier(targetBack, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)
        };
        m_cmdList->ResourceBarrier(2, postInj);
        if (FAILED(m_cmdList->Close())) {
            return false;
        }
        ID3D12CommandList* injLists[] = { m_cmdList.Get() };
        m_directQueue->ExecuteCommandLists(1, injLists);
        const uint64_t doneVal = ++m_fenceValue;
        m_directQueue->Signal(m_sharedFence.Get(), doneVal);
        m_pendingFenceValue = doneVal;
        return true;
    };

    float cudaMs = 0.0f;
    bool injected = false;
    bool hasIntermediate = false;
    if (cuda.WaitD3D12FenceAsync(signalVal)) {
        CudaMappedFrame mapped{};
        if (cuda.GetD3D12MappedFrame(stageDepthReady, m_width, m_height, m_colorFormat, bestDepth.invertedZ, mapped)) {
            cuda.RecordStartEvent();
            if (processFn) {
                injected = processFn(mapped, hasIntermediate);
            }
            cudaMs = cuda.RecordStopEventAndQueryMs();

            if (hasIntermediate && presentMidFn) {
                const uint64_t midReadyVal = ++m_fenceValue;
                if (cuda.SignalD3D12FenceAsync(midReadyVal) &&
                    copySharedToBackBuffer(backBuffer.Get(), signalVal, midReadyVal)) {
                    presentMidFn();
                    const uint32_t nextIdx = sc3->GetCurrentBackBufferIndex();
                    ComPtr<ID3D12Resource> nextBack;
                    if (SUCCEEDED(sc3->GetBuffer(nextIdx, IID_PPV_ARGS(nextBack.GetAddressOf())))) {
                        backBuffer = nextBack;
                    }
                    if (writeCurrentFn && cuda.WaitD3D12FenceAsync(m_pendingFenceValue)) {
                        injected = writeCurrentFn(mapped) || injected;
                    }
                }
            }

            if (injected) {
                const uint64_t cudaDoneVal = ++m_fenceValue;
                if (cuda.SignalD3D12FenceAsync(cudaDoneVal)) {
                    copySharedToBackBuffer(backBuffer.Get(), m_pendingFenceValue, cudaDoneVal);
                }
            }
        }
    }

    const auto cpuEnd  = std::chrono::high_resolution_clock::now();
    const double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

    outMeta.frameIndex     = ++m_frameIndex;
    outMeta.width          = m_width;
    outMeta.height         = m_height;
    outMeta.colorFormat    = m_colorFormat;
    outMeta.depthFormat    = stageDepthReady ? bestDepth.rawFormat : DXGI_FORMAT_UNKNOWN;
    outMeta.api            = GraphicsApi::DX12;
    outMeta.depthValid     = stageDepthReady;
    outMeta.depthInvertedZ = bestDepth.invertedZ;
    outMeta.captureTimeMs  = cpuMs + static_cast<double>(cudaMs);
    return true;
}

} // namespace neural::hook
