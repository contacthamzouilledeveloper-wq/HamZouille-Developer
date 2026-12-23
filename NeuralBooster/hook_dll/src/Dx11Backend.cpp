#include "Dx11Backend.hpp"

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

constexpr const char* kDepthNormalizeCsSingleHlsl = R"HLSL(
Texture2D<float> gDepthIn : register(t0);
RWTexture2D<float> gDepthOut : register(u0);

cbuffer DepthParams : register(b0) {
    uint gWidth;
    uint gHeight;
    uint gPad0;
    uint gPad1;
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

constexpr const char* kDepthNormalizeCsMsaaHlsl = R"HLSL(
Texture2DMS<float> gDepthIn : register(t0);
RWTexture2D<float> gDepthOut : register(u0);

cbuffer DepthParams : register(b0) {
    uint gWidth;
    uint gHeight;
    uint gPad0;
    uint gPad1;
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

struct alignas(16) DepthParamsCB {
    uint32_t width;
    uint32_t height;
    uint32_t pad0;
    uint32_t pad1;
};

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

bool Dx11Backend::Initialize(IDXGISwapChain* swapChain) {
    if (swapChain == nullptr) {
        return false;
    }

    ComPtr<ID3D11Device> dev;
    if (!NB_CHECK_HR(swapChain->GetDevice(__uuidof(ID3D11Device), reinterpret_cast<void**>(dev.GetAddressOf())))) {
        return false;
    }

    m_device = dev;
    m_device->GetImmediateContext(m_context.ReleaseAndGetAddressOf());
    if (!m_context) {
        NB_LOG_ERROR("Dx11Backend : impossible de recuperer ID3D11DeviceContext immediat.");
        return false;
    }

    if (!CompileDepthComputeShaders()) {
        return false;
    }

    D3D11_BUFFER_DESC cbDesc{};
    cbDesc.ByteWidth      = sizeof(DepthParamsCB);
    cbDesc.Usage          = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (!NB_CHECK_HR(m_device->CreateBuffer(&cbDesc, nullptr, m_depthParamsCb.ReleaseAndGetAddressOf()))) {
        return false;
    }

    m_initialized = true;
    NB_LOG_INFO("Dx11Backend initialise avec succes (shaders de normalisation Z-Buffer prets).");
    return true;
}

bool Dx11Backend::CompileDepthComputeShaders() {
    auto compile = [&](const char* source, const char* debugName, ComPtr<ID3D11ComputeShader>& outCs) -> bool {
        ComPtr<ID3DBlob> bytecode;
        ComPtr<ID3DBlob> errors;
        const HRESULT hr = D3DCompile(
            source,
            std::strlen(source),
            debugName,
            nullptr,
            nullptr,
            "main",
            "cs_5_0",
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            bytecode.GetAddressOf(),
            errors.GetAddressOf()
        );
        if (FAILED(hr)) {
            const char* errText = errors ? static_cast<const char*>(errors->GetBufferPointer()) : "inconnue";
            NB_LOG_ERROR(std::format("Compilation HLSL '{}' echouee : {}", debugName, errText));
            return false;
        }
        return NB_CHECK_HR(m_device->CreateComputeShader(
            bytecode->GetBufferPointer(),
            bytecode->GetBufferSize(),
            nullptr,
            outCs.ReleaseAndGetAddressOf()
        ));
    };

    return compile(kDepthNormalizeCsSingleHlsl, "DepthNormalizeCS", m_depthCsSingle) &&
           compile(kDepthNormalizeCsMsaaHlsl, "DepthNormalizeMsaaCS", m_depthCsMsaa);
}

void Dx11Backend::Shutdown() {
    ClearDepthCandidates();
    m_depthCopySrv.Reset();
    m_depthCopyStage.Reset();
    m_depthMirrorUav.Reset();
    m_depthMirrorR32F.Reset();
    m_colorMirror.Reset();
    m_depthParamsCb.Reset();
    m_depthCsSingle.Reset();
    m_depthCsMsaa.Reset();
    m_context.Reset();
    m_device.Reset();

    m_width       = 0;
    m_height      = 0;
    m_colorFormat = DXGI_FORMAT_UNKNOWN;
    m_cudaBound   = false;
    m_initialized = false;
}

void Dx11Backend::OnResizeBuffers() {
    ClearDepthCandidates();
    m_depthCopySrv.Reset();
    m_depthCopyStage.Reset();
    m_depthMirrorUav.Reset();
    m_depthMirrorR32F.Reset();
    m_colorMirror.Reset();
    m_width          = 0;
    m_height         = 0;
    m_depthStageW    = 0;
    m_depthStageH    = 0;
    m_depthStageMsaa = 1;
    m_depthStageFmt  = DXGI_FORMAT_UNKNOWN;
    m_cudaBound      = false;
}

void Dx11Backend::ClearDepthCandidates() {
    std::lock_guard<std::mutex> lock(m_depthMutex);
    m_depthCandidates.clear();
}

void Dx11Backend::OnOMSetRenderTargets(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv) {
    if (!m_initialized || dsv == nullptr) {
        return;
    }

    ComPtr<ID3D11Resource> res;
    dsv->GetResource(res.GetAddressOf());
    if (!res) {
        return;
    }

    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(res.As(&tex))) {
        return;
    }

    D3D11_TEXTURE2D_DESC desc{};
    tex->GetDesc(&desc);
    const DXGI_FORMAT srvFmt = DepthResourceToSrvFormat(desc.Format);
    if (srvFmt == DXGI_FORMAT_UNKNOWN || desc.Width < 256 || desc.Height < 256) {
        return;
    }

    std::lock_guard<std::mutex> lock(m_depthMutex);
    auto& entry = m_depthCandidates[tex.Get()];
    if (!entry.texture) {
        entry.texture     = tex;
        entry.width       = desc.Width;
        entry.height      = desc.Height;
        entry.sampleCount = desc.SampleDesc.Count;
        entry.rawFormat   = desc.Format;
        entry.srvFormat   = srvFmt;
        entry.hasSrvFlag  = (desc.BindFlags & D3D11_BIND_SHADER_RESOURCE) != 0;
    }
    ++entry.bindHits;
}

void Dx11Backend::OnClearDepthStencilView(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv, UINT clearFlags, FLOAT depth) {
    if (!m_initialized || dsv == nullptr || (clearFlags & D3D11_CLEAR_DEPTH) == 0) {
        return;
    }

    ComPtr<ID3D11Resource> res;
    dsv->GetResource(res.GetAddressOf());
    if (!res) {
        return;
    }

    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(res.As(&tex))) {
        return;
    }

    D3D11_TEXTURE2D_DESC desc{};
    tex->GetDesc(&desc);
    const DXGI_FORMAT srvFmt = DepthResourceToSrvFormat(desc.Format);
    if (srvFmt == DXGI_FORMAT_UNKNOWN || desc.Width < 256 || desc.Height < 256) {
        return;
    }

    std::lock_guard<std::mutex> lock(m_depthMutex);
    auto& entry = m_depthCandidates[tex.Get()];
    if (!entry.texture) {
        entry.texture     = tex;
        entry.width       = desc.Width;
        entry.height      = desc.Height;
        entry.sampleCount = desc.SampleDesc.Count;
        entry.rawFormat   = desc.Format;
        entry.srvFormat   = srvFmt;
        entry.hasSrvFlag  = (desc.BindFlags & D3D11_BIND_SHADER_RESOURCE) != 0;
    }
    ++entry.clearHits;
    entry.invertedZ = (depth <= 0.001f);
}

bool Dx11Backend::EnsureInteropResources(const D3D11_TEXTURE2D_DESC& backDesc, CudaInterop& cuda) {
    const DXGI_FORMAT colorFmt = StripSrgbFormat(backDesc.Format);
    if (m_colorMirror && m_depthMirrorR32F &&
        m_width == backDesc.Width && m_height == backDesc.Height &&
        m_colorFormat == colorFmt && m_cudaBound) {
        return true;
    }

    cuda.UnregisterD3D11Resources();
    m_colorMirror.Reset();
    m_depthMirrorR32F.Reset();
    m_depthMirrorUav.Reset();
    m_cudaBound = false;

    UINT formatSupport = 0;
    UINT colorBindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    if (SUCCEEDED(m_device->CheckFormatSupport(colorFmt, &formatSupport)) &&
        (formatSupport & D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW) != 0) {
        colorBindFlags |= D3D11_BIND_UNORDERED_ACCESS;
    }

    D3D11_TEXTURE2D_DESC colorDesc{};
    colorDesc.Width              = backDesc.Width;
    colorDesc.Height             = backDesc.Height;
    colorDesc.MipLevels          = 1;
    colorDesc.ArraySize          = 1;
    colorDesc.Format             = colorFmt;
    colorDesc.SampleDesc.Count   = 1;
    colorDesc.SampleDesc.Quality = 0;
    colorDesc.Usage              = D3D11_USAGE_DEFAULT;
    colorDesc.BindFlags          = colorBindFlags;

    if (!NB_CHECK_HR(m_device->CreateTexture2D(&colorDesc, nullptr, m_colorMirror.ReleaseAndGetAddressOf()))) {
        return false;
    }

    D3D11_TEXTURE2D_DESC depthDesc = colorDesc;
    depthDesc.Format    = DXGI_FORMAT_R32_FLOAT;
    depthDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

    if (!NB_CHECK_HR(m_device->CreateTexture2D(&depthDesc, nullptr, m_depthMirrorR32F.ReleaseAndGetAddressOf()))) {
        return false;
    }

    D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
    uavDesc.Format             = DXGI_FORMAT_R32_FLOAT;
    uavDesc.ViewDimension      = D3D11_UAV_DIMENSION_TEXTURE2D;
    uavDesc.Texture2D.MipSlice = 0;
    if (!NB_CHECK_HR(m_device->CreateUnorderedAccessView(m_depthMirrorR32F.Get(), &uavDesc, m_depthMirrorUav.ReleaseAndGetAddressOf()))) {
        return false;
    }

    if (!cuda.IsInitialized()) {
        ComPtr<IDXGIDevice> dxgiDevice;
        ComPtr<IDXGIAdapter> adapter;
        if (NB_CHECK_HR(m_device.As(&dxgiDevice)) && NB_CHECK_HR(dxgiDevice->GetAdapter(adapter.GetAddressOf()))) {
            if (!cuda.InitializeForD3D11(adapter.Get())) {
                return false;
            }
        } else {
            return false;
        }
    }

    if (!cuda.RegisterD3D11Color(m_colorMirror.Get()) || !cuda.RegisterD3D11Depth(m_depthMirrorR32F.Get())) {
        return false;
    }

    m_width       = backDesc.Width;
    m_height      = backDesc.Height;
    m_colorFormat = colorFmt;
    m_cudaBound   = true;

    NB_LOG_INFO(std::format(
        "Ressources interop DX11<->CUDA creees : {}x{} ({})",
        m_width, m_height, DxgiFormatToString(m_colorFormat)
    ));
    return true;
}

bool Dx11Backend::ExtractNormalizedDepth(const DepthCandidate& candidate) {
    if (!candidate.texture || !m_depthMirrorUav) {
        return false;
    }

    // Copie GPU vers une texture de staging interne avec BIND_SHADER_RESOURCE
    // Elimine tout conflit DSV/SRV sur le contexte immediat et fonctionne meme si le jeu n'expose pas SRV.
    const DXGI_FORMAT typelessFmt = DepthFormatToTypeless(candidate.rawFormat);
    if (!m_depthCopyStage ||
        m_depthStageW != candidate.width ||
        m_depthStageH != candidate.height ||
        m_depthStageMsaa != candidate.sampleCount ||
        m_depthStageFmt != typelessFmt) {
        m_depthCopySrv.Reset();
        m_depthCopyStage.Reset();

        D3D11_TEXTURE2D_DESC stageDesc{};
        stageDesc.Width              = candidate.width;
        stageDesc.Height             = candidate.height;
        stageDesc.MipLevels          = 1;
        stageDesc.ArraySize          = 1;
        stageDesc.Format             = typelessFmt;
        stageDesc.SampleDesc.Count   = candidate.sampleCount;
        stageDesc.SampleDesc.Quality = 0;
        stageDesc.Usage              = D3D11_USAGE_DEFAULT;
        stageDesc.BindFlags          = D3D11_BIND_SHADER_RESOURCE;

        if (!NB_CHECK_HR(m_device->CreateTexture2D(&stageDesc, nullptr, m_depthCopyStage.ReleaseAndGetAddressOf()))) {
            return false;
        }

        D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
        srvDesc.Format = candidate.srvFormat;
        if (candidate.sampleCount > 1) {
            srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMS;
        } else {
            srvDesc.ViewDimension             = D3D11_SRV_DIMENSION_TEXTURE2D;
            srvDesc.Texture2D.MostDetailedMip = 0;
            srvDesc.Texture2D.MipLevels       = 1;
        }

        if (!NB_CHECK_HR(m_device->CreateShaderResourceView(m_depthCopyStage.Get(), &srvDesc, m_depthCopySrv.ReleaseAndGetAddressOf()))) {
            return false;
        }

        m_depthStageW    = candidate.width;
        m_depthStageH    = candidate.height;
        m_depthStageMsaa = candidate.sampleCount;
        m_depthStageFmt  = typelessFmt;
    }

    m_context->CopyResource(m_depthCopyStage.Get(), candidate.texture.Get());

    // Mise a jour des dimensions dans le Constant Buffer
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (!NB_CHECK_HR(m_context->Map(m_depthParamsCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        return false;
    }
    auto* params = static_cast<DepthParamsCB*>(mapped.pData);
    params->width  = m_width;
    params->height = m_height;
    params->pad0   = 0;
    params->pad1   = 0;
    m_context->Unmap(m_depthParamsCb.Get(), 0);

    // Sauvegarde de l'etat Compute Shader du jeu
    ComPtr<ID3D11ComputeShader>       prevCs;
    ComPtr<ID3D11ShaderResourceView>  prevSrv;
    ComPtr<ID3D11UnorderedAccessView> prevUav;
    ComPtr<ID3D11Buffer>              prevCb;
    m_context->CSGetShader(prevCs.GetAddressOf(), nullptr, nullptr);
    m_context->CSGetShaderResources(0, 1, prevSrv.GetAddressOf());
    m_context->CSGetUnorderedAccessViews(0, 1, prevUav.GetAddressOf());
    m_context->CSGetConstantBuffers(0, 1, prevCb.GetAddressOf());

    ID3D11ShaderResourceView*  srv = m_depthCopySrv.Get();
    ID3D11UnorderedAccessView* uav = m_depthMirrorUav.Get();
    ID3D11Buffer*              cb  = m_depthParamsCb.Get();
    ID3D11ComputeShader*       cs  = (candidate.sampleCount > 1) ? m_depthCsMsaa.Get() : m_depthCsSingle.Get();

    m_context->CSSetShader(cs, nullptr, 0);
    m_context->CSSetConstantBuffers(0, 1, &cb);
    m_context->CSSetShaderResources(0, 1, &srv);
    m_context->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);

    const UINT groupX = (m_width + 7u) / 8u;
    const UINT groupY = (m_height + 7u) / 8u;
    m_context->Dispatch(groupX, groupY, 1);

    // Restauration propre de l'etat CS du jeu
    ID3D11ShaderResourceView*  nullSrv = nullptr;
    ID3D11UnorderedAccessView* nullUav = nullptr;
    m_context->CSSetShaderResources(0, 1, &nullSrv);
    m_context->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);

    ID3D11ShaderResourceView*  restoreSrv = prevSrv.Get();
    ID3D11UnorderedAccessView* restoreUav = prevUav.Get();
    ID3D11Buffer*              restoreCb  = prevCb.Get();
    m_context->CSSetShader(prevCs.Get(), nullptr, 0);
    m_context->CSSetShaderResources(0, 1, &restoreSrv);
    m_context->CSSetUnorderedAccessViews(0, 1, &restoreUav, nullptr);
    m_context->CSSetConstantBuffers(0, 1, &restoreCb);

    return true;
}

bool Dx11Backend::CaptureFrame(
    IDXGISwapChain* swapChain,
    CudaInterop& cuda,
    FrameMetadata& outMeta,
    const FrameProcessFn& processFn,
    const WriteCurrentFn& writeCurrentFn,
    const PresentMidFn& presentMidFn
) {
    outMeta = {};
    if (!m_initialized || swapChain == nullptr) {
        return false;
    }

    const auto cpuStart = std::chrono::high_resolution_clock::now();

    ComPtr<ID3D11Texture2D> backBuffer;
    if (!NB_CHECK_HR(swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(backBuffer.GetAddressOf())))) {
        return false;
    }

    D3D11_TEXTURE2D_DESC backDesc{};
    backBuffer->GetDesc(&backDesc);
    if (backDesc.Width < 256 || backDesc.Height < 256) {
        return false;
    }

    if (!EnsureInteropResources(backDesc, cuda)) {
        return false;
    }

    // 1. Extraction Color Buffer (VRAM -> VRAM uniquement)
    if (backDesc.SampleDesc.Count > 1) {
        m_context->ResolveSubresource(m_colorMirror.Get(), 0, backBuffer.Get(), 0, m_colorFormat);
    } else {
        m_context->CopyResource(m_colorMirror.Get(), backBuffer.Get());
    }

    // 2. Selection du meilleur Z-Buffer de la frame (ratio d'aspect et resolution proches de la SwapChain)
    DepthCandidate bestDepth{};
    bool hasDepthCandidate = false;
    const float targetAspect = static_cast<float>(m_width) / static_cast<float>(m_height);
    {
        std::lock_guard<std::mutex> lock(m_depthMutex);
        uint64_t bestScore = 0;
        for (const auto& [ptr, cand] : m_depthCandidates) {
            const float aspect = static_cast<float>(cand.width) / static_cast<float>(cand.height);
            if (std::fabs(aspect - targetAspect) > 0.08f) {
                continue;
            }
            const bool exactMatch = (cand.width == m_width && cand.height == m_height);
            const uint64_t score = (exactMatch ? 1000000ull : 0ull) + cand.bindHits * 10ull + cand.clearHits * 50ull;
            if (score > bestScore) {
                bestScore         = score;
                bestDepth         = cand;
                hasDepthCandidate = true;
            }
        }
        m_depthCandidates.clear();
    }

    bool depthExtracted = false;
    if (hasDepthCandidate) {
        depthExtracted = ExtractNormalizedDepth(bestDepth);
    }

    // 3. Mapping VRAM direct dans CUDA + execution Modules 3 & 4
    CudaMappedFrame mapped{};
    if (cuda.MapD3D11Frame(depthExtracted, m_width, m_height, m_colorFormat, bestDepth.invertedZ, mapped)) {
        cuda.RecordStartEvent();
        bool injected        = false;
        bool hasIntermediate = false;
        if (processFn) {
            injected = processFn(mapped, hasIntermediate);
        }
        const float cudaMs = cuda.RecordStopEventAndQueryMs();
        cuda.UnmapD3D11Frame();

        // 4a. Frame Generation x2 : presente d'abord la frame intermediaire N-0.5 puis reinjecte N
        if (hasIntermediate && presentMidFn && backDesc.SampleDesc.Count == 1) {
            m_context->CopyResource(backBuffer.Get(), m_colorMirror.Get());
            presentMidFn();

            ComPtr<ID3D11Texture2D> nextBack;
            if (SUCCEEDED(swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(nextBack.GetAddressOf())))) {
                backBuffer = nextBack;
            }
            if (writeCurrentFn) {
                CudaMappedFrame writeFrame{};
                if (cuda.MapD3D11Frame(false, m_width, m_height, m_colorFormat, bestDepth.invertedZ, writeFrame)) {
                    injected = writeCurrentFn(writeFrame) || injected;
                    cuda.UnmapD3D11Frame();
                }
            }
        }

        // 4b. Reinjection directe en VRAM de la frame N finale dans le backbuffer SwapChain
        if (injected && backDesc.SampleDesc.Count == 1) {
            m_context->CopyResource(backBuffer.Get(), m_colorMirror.Get());
        }

        const auto cpuEnd = std::chrono::high_resolution_clock::now();
        const double cpuMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

        outMeta.frameIndex     = ++m_frameIndex;
        outMeta.width          = m_width;
        outMeta.height         = m_height;
        outMeta.colorFormat    = m_colorFormat;
        outMeta.depthFormat    = depthExtracted ? bestDepth.rawFormat : DXGI_FORMAT_UNKNOWN;
        outMeta.api            = GraphicsApi::DX11;
        outMeta.depthValid     = mapped.depthValid;
        outMeta.depthInvertedZ = bestDepth.invertedZ;
        outMeta.captureTimeMs  = cpuMs + static_cast<double>(cudaMs);
        return true;
    }

    return false;
}

} // namespace neural::hook
