#include "DxgiHooks.hpp"

#include "EngineContext.hpp"
#include "ErrorUtils.hpp"
#include "Logger.hpp"

#include <MinHook.h>
#include <wrl/client.h>
#include <format>

namespace neural::hook {

namespace {

using Microsoft::WRL::ComPtr;

// Signatures COM exactes
using PFN_Present       = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using PFN_Present1      = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
using PFN_ResizeBuffers = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT);

using PFN_D3D11OMSetRenderTargets    = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, ID3D11RenderTargetView* const*, ID3D11DepthStencilView*);
using PFN_D3D11ClearDepthStencilView = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11DepthStencilView*, UINT, FLOAT, UINT8);

using PFN_D3D12CreateDSV           = void(STDMETHODCALLTYPE*)(ID3D12Device*, ID3D12Resource*, const D3D12_DEPTH_STENCIL_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE);
using PFN_D3D12ExecuteCommandLists = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
using PFN_D3D12ResourceBarrier     = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
using PFN_D3D12OMSetRenderTargets  = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL, const D3D12_CPU_DESCRIPTOR_HANDLE*);
using PFN_D3D12ClearDSV            = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, FLOAT, UINT8, UINT, const D3D12_RECT*);

// Pointeurs originaux (trampolines MinHook)
PFN_Present                    oPresent                  = nullptr;
PFN_Present1                   oPresent1                 = nullptr;
PFN_ResizeBuffers              oResizeBuffers            = nullptr;
PFN_D3D11OMSetRenderTargets    oD3D11OMSetRenderTargets  = nullptr;
PFN_D3D11ClearDepthStencilView oD3D11ClearDSV            = nullptr;
PFN_D3D12CreateDSV             oD3D12CreateDSV            = nullptr;
PFN_D3D12ExecuteCommandLists   oD3D12ExecuteCommandLists = nullptr;
PFN_D3D12ResourceBarrier       oD3D12ResourceBarrier     = nullptr;
PFN_D3D12OMSetRenderTargets    oD3D12OMSetRenderTargets  = nullptr;
PFN_D3D12ClearDSV              oD3D12ClearDSV            = nullptr;

thread_local bool t_inPresentHook = false;

bool HookVtableSlot(void* targetObj, size_t slotIndex, void* detour, void** original, const char* name) {
    if (targetObj == nullptr || detour == nullptr || original == nullptr) {
        return false;
    }
    void** vtable = *reinterpret_cast<void***>(targetObj);
    void*  addr   = vtable[slotIndex];

    const MH_STATUS st = MH_CreateHook(addr, detour, original);
    if (st != MH_OK) {
        NB_LOG_ERROR(std::format("MH_CreateHook('{}', slot {}) echoue : {}", name, slotIndex, MH_StatusToString(st)));
        return false;
    }
    NB_LOG_INFO(std::format("Hook prepare : {} (slot {}, addr=0x{:X})", name, slotIndex, reinterpret_cast<uintptr_t>(addr)));
    return true;
}

// ============================================================================
// Detours DXGI
// ============================================================================
HRESULT STDMETHODCALLTYPE hkPresent(IDXGISwapChain* swapChain, UINT syncInterval, UINT flags) {
    if (!t_inPresentHook) {
        t_inPresentHook = true;
        EngineContext::Instance().OnPresent(swapChain);
        t_inPresentHook = false;
    }
    return oPresent(swapChain, syncInterval, flags);
}

HRESULT STDMETHODCALLTYPE hkPresent1(IDXGISwapChain1* swapChain, UINT syncInterval, UINT presentFlags, const DXGI_PRESENT_PARAMETERS* params) {
    if (!t_inPresentHook) {
        t_inPresentHook = true;
        EngineContext::Instance().OnPresent(swapChain);
        t_inPresentHook = false;
    }
    return oPresent1(swapChain, syncInterval, presentFlags, params);
}

HRESULT STDMETHODCALLTYPE hkResizeBuffers(
    IDXGISwapChain* swapChain,
    UINT bufferCount,
    UINT width,
    UINT height,
    DXGI_FORMAT newFormat,
    UINT swapChainFlags
) {
    EngineContext::Instance().OnResizeBuffers(swapChain);
    return oResizeBuffers(swapChain, bufferCount, width, height, newFormat, swapChainFlags);
}

// ============================================================================
// Detours DirectX 11
// ============================================================================
void STDMETHODCALLTYPE hkD3D11OMSetRenderTargets(
    ID3D11DeviceContext* ctx,
    UINT numViews,
    ID3D11RenderTargetView* const* rtvs,
    ID3D11DepthStencilView* dsv
) {
    EngineContext::Instance().OnD3D11OMSetRenderTargets(ctx, dsv);
    oD3D11OMSetRenderTargets(ctx, numViews, rtvs, dsv);
}

void STDMETHODCALLTYPE hkD3D11ClearDepthStencilView(
    ID3D11DeviceContext* ctx,
    ID3D11DepthStencilView* dsv,
    UINT clearFlags,
    FLOAT depth,
    UINT8 stencil
) {
    EngineContext::Instance().OnD3D11ClearDepthStencilView(ctx, dsv, clearFlags, depth);
    oD3D11ClearDepthStencilView(ctx, dsv, clearFlags, depth, stencil);
}

// ============================================================================
// Detours DirectX 12
// ============================================================================
void STDMETHODCALLTYPE hkD3D12CreateDepthStencilView(
    ID3D12Device* device,
    ID3D12Resource* resource,
    const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
    D3D12_CPU_DESCRIPTOR_HANDLE destDescriptor
) {
    oD3D12CreateDSV(device, resource, desc, destDescriptor);
    EngineContext::Instance().OnD3D12CreateDepthStencilView(device, resource, destDescriptor, desc);
}

void STDMETHODCALLTYPE hkD3D12ExecuteCommandLists(
    ID3D12CommandQueue* queue,
    UINT numCommandLists,
    ID3D12CommandList* const* commandLists
) {
    EngineContext::Instance().OnD3D12ExecuteCommandLists(queue);
    oD3D12ExecuteCommandLists(queue, numCommandLists, commandLists);
}

void STDMETHODCALLTYPE hkD3D12ResourceBarrier(
    ID3D12GraphicsCommandList* cmdList,
    UINT numBarriers,
    const D3D12_RESOURCE_BARRIER* barriers
) {
    EngineContext::Instance().OnD3D12ResourceBarrier(numBarriers, barriers);
    oD3D12ResourceBarrier(cmdList, numBarriers, barriers);
}

void STDMETHODCALLTYPE hkD3D12OMSetRenderTargets(
    ID3D12GraphicsCommandList* cmdList,
    UINT numRtvDescriptors,
    const D3D12_CPU_DESCRIPTOR_HANDLE* rtvDescriptors,
    BOOL rtsSingleHandleToDescriptorRange,
    const D3D12_CPU_DESCRIPTOR_HANDLE* dsvDescriptor
) {
    EngineContext::Instance().OnD3D12OMSetRenderTargets(dsvDescriptor);
    oD3D12OMSetRenderTargets(cmdList, numRtvDescriptors, rtvDescriptors, rtsSingleHandleToDescriptorRange, dsvDescriptor);
}

void STDMETHODCALLTYPE hkD3D12ClearDepthStencilView(
    ID3D12GraphicsCommandList* cmdList,
    D3D12_CPU_DESCRIPTOR_HANDLE dsv,
    D3D12_CLEAR_FLAGS clearFlags,
    FLOAT depth,
    UINT8 stencil,
    UINT numRects,
    const D3D12_RECT* rects
) {
    EngineContext::Instance().OnD3D12ClearDepthStencilView(dsv, clearFlags, depth);
    oD3D12ClearDSV(cmdList, dsv, clearFlags, depth, stencil, numRects, rects);
}

// ============================================================================
// Fenetre temporaire pour instancier les interfaces dummy
// ============================================================================
struct DummyWindow {
    WNDCLASSEXW wc{};
    HWND        hwnd = nullptr;

    DummyWindow() {
        wc.cbSize        = sizeof(wc);
        wc.lpfnWndProc   = DefWindowProcW;
        wc.hInstance     = GetModuleHandleW(nullptr);
        wc.lpszClassName = L"NeuralBoosterDummyWindowClass";
        RegisterClassExW(&wc);
        hwnd = CreateWindowExW(
            0, wc.lpszClassName, L"", WS_OVERLAPPEDWINDOW,
            0, 0, 64, 64, nullptr, nullptr, wc.hInstance, nullptr
        );
    }
    ~DummyWindow() {
        if (hwnd != nullptr) {
            DestroyWindow(hwnd);
        }
        UnregisterClassW(wc.lpszClassName, wc.hInstance);
    }
};

} // namespace

bool DxgiHooks::InstallD3D11AndDxgiHooks(HWND dummyHwnd) {
    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount                        = 1;
    sd.BufferDesc.Width                   = 64;
    sd.BufferDesc.Height                  = 64;
    sd.BufferDesc.Format                  = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage                        = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow                       = dummyHwnd;
    sd.SampleDesc.Count                   = 1;
    sd.Windowed                           = TRUE;
    sd.SwapEffect                         = DXGI_SWAP_EFFECT_DISCARD;

    ComPtr<IDXGISwapChain>      swapChain;
    ComPtr<ID3D11Device>        device;
    ComPtr<ID3D11DeviceContext> context;
    D3D_FEATURE_LEVEL           featureLevel{};
    const D3D_FEATURE_LEVEL     requestedLevels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };

    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        0,
        requestedLevels,
        static_cast<UINT>(std::size(requestedLevels)),
        D3D11_SDK_VERSION,
        &sd,
        swapChain.GetAddressOf(),
        device.GetAddressOf(),
        &featureLevel,
        context.GetAddressOf()
    );
    if (FAILED(hr)) {
        // Fallback WARP uniquement pour lire les adresses vtable si le pilote bloque un device HW secondaire
        hr = D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0,
            requestedLevels, static_cast<UINT>(std::size(requestedLevels)),
            D3D11_SDK_VERSION, &sd,
            swapChain.GetAddressOf(), device.GetAddressOf(), &featureLevel, context.GetAddressOf()
        );
        if (!NB_CHECK_HR(hr)) {
            return false;
        }
    }

    bool ok = true;
    ok &= HookVtableSlot(swapChain.Get(), vtable_idx::SwapChain_Present, reinterpret_cast<void*>(&hkPresent), reinterpret_cast<void**>(&oPresent), "IDXGISwapChain::Present");
    ok &= HookVtableSlot(swapChain.Get(), vtable_idx::SwapChain_ResizeBuffers, reinterpret_cast<void*>(&hkResizeBuffers), reinterpret_cast<void**>(&oResizeBuffers), "IDXGISwapChain::ResizeBuffers");

    ComPtr<IDXGISwapChain1> swapChain1;
    if (SUCCEEDED(swapChain.As(&swapChain1))) {
        HookVtableSlot(swapChain1.Get(), vtable_idx::SwapChain1_Present1, reinterpret_cast<void*>(&hkPresent1), reinterpret_cast<void**>(&oPresent1), "IDXGISwapChain1::Present1");
    }

    ok &= HookVtableSlot(context.Get(), vtable_idx::D3D11Ctx_OMSetRenderTargets, reinterpret_cast<void*>(&hkD3D11OMSetRenderTargets), reinterpret_cast<void**>(&oD3D11OMSetRenderTargets), "ID3D11DeviceContext::OMSetRenderTargets");
    ok &= HookVtableSlot(context.Get(), vtable_idx::D3D11Ctx_ClearDepthStencilView, reinterpret_cast<void*>(&hkD3D11ClearDepthStencilView), reinterpret_cast<void**>(&oD3D11ClearDSV), "ID3D11DeviceContext::ClearDepthStencilView");
    return ok;
}

bool DxgiHooks::InstallD3D12Hooks(HWND) {
    if (GetModuleHandleW(L"d3d12.dll") == nullptr) {
        NB_LOG_INFO("d3d12.dll non charge dans le processus : hooks D3D12 ignores (mode DX11 actif).");
        return true;
    }

    ComPtr<ID3D12Device> device;
    if (!NB_CHECK_HR(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(device.GetAddressOf())))) {
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qDesc{};
    qDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    if (!NB_CHECK_HR(device->CreateCommandQueue(&qDesc, IID_PPV_ARGS(queue.GetAddressOf())))) {
        return false;
    }

    ComPtr<ID3D12CommandAllocator> allocator;
    if (!NB_CHECK_HR(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(allocator.GetAddressOf())))) {
        return false;
    }

    ComPtr<ID3D12GraphicsCommandList> cmdList;
    if (!NB_CHECK_HR(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(cmdList.GetAddressOf())))) {
        return false;
    }
    cmdList->Close();

    bool ok = true;
    ok &= HookVtableSlot(device.Get(), vtable_idx::D3D12Device_CreateDepthStencilView, reinterpret_cast<void*>(&hkD3D12CreateDepthStencilView), reinterpret_cast<void**>(&oD3D12CreateDSV), "ID3D12Device::CreateDepthStencilView");
    ok &= HookVtableSlot(queue.Get(), vtable_idx::D3D12Queue_ExecuteCommandLists, reinterpret_cast<void*>(&hkD3D12ExecuteCommandLists), reinterpret_cast<void**>(&oD3D12ExecuteCommandLists), "ID3D12CommandQueue::ExecuteCommandLists");
    ok &= HookVtableSlot(cmdList.Get(), vtable_idx::D3D12CmdList_ResourceBarrier, reinterpret_cast<void*>(&hkD3D12ResourceBarrier), reinterpret_cast<void**>(&oD3D12ResourceBarrier), "ID3D12GraphicsCommandList::ResourceBarrier");
    ok &= HookVtableSlot(cmdList.Get(), vtable_idx::D3D12CmdList_OMSetRenderTargets, reinterpret_cast<void*>(&hkD3D12OMSetRenderTargets), reinterpret_cast<void**>(&oD3D12OMSetRenderTargets), "ID3D12GraphicsCommandList::OMSetRenderTargets");
    ok &= HookVtableSlot(cmdList.Get(), vtable_idx::D3D12CmdList_ClearDepthStencilView, reinterpret_cast<void*>(&hkD3D12ClearDepthStencilView), reinterpret_cast<void**>(&oD3D12ClearDSV), "ID3D12GraphicsCommandList::ClearDepthStencilView");
    return ok;
}

bool DxgiHooks::Install() {
    const MH_STATUS initSt = MH_Initialize();
    if (initSt != MH_OK && initSt != MH_ERROR_ALREADY_INITIALIZED) {
        NB_LOG_ERROR(std::format("MH_Initialize echoue : {}", MH_StatusToString(initSt)));
        return false;
    }

    DummyWindow dummy;
    if (dummy.hwnd == nullptr) {
        NB_LOG_ERROR("Impossible de creer la fenetre factice pour la resolution des vtables.");
        return false;
    }

    const bool dx11Ok = InstallD3D11AndDxgiHooks(dummy.hwnd);
    const bool dx12Ok = InstallD3D12Hooks(dummy.hwnd);

    if (!dx11Ok && !dx12Ok) {
        NB_LOG_ERROR("Aucun hook DXGI/D3D11/D3D12 n'a pu etre installe.");
        return false;
    }

    const MH_STATUS enSt = MH_EnableHook(MH_ALL_HOOKS);
    if (enSt != MH_OK) {
        NB_LOG_ERROR(std::format("MH_EnableHook(MH_ALL_HOOKS) echoue : {}", MH_StatusToString(enSt)));
        return false;
    }

    NB_LOG_INFO("Tous les hooks graphiques MinHook sont actifs.");
    return true;
}

void DxgiHooks::Remove() {
    MH_DisableHook(MH_ALL_HOOKS);
    MH_Uninitialize();
    NB_LOG_INFO("Hooks graphiques MinHook retires proprement.");
}

HRESULT DxgiHooks::PresentOriginal(IDXGISwapChain* swapChain, UINT syncInterval, UINT flags) {
    if (oPresent != nullptr && swapChain != nullptr) {
        return oPresent(swapChain, syncInterval, flags);
    }
    return E_FAIL;
}

} // namespace neural::hook
