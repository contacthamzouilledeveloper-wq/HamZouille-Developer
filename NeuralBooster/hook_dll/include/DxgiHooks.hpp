#pragma once

#include <Windows.h>
#include <d3d11.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstddef>

namespace neural::hook {

// Indices ABI COM officiels (Windows SDK d3d11.h / d3d12.h / dxgi.h / dxgi1_2.h)
namespace vtable_idx {
    // IDXGISwapChain / IDXGISwapChain1
    inline constexpr size_t SwapChain_Present       = 8;
    inline constexpr size_t SwapChain_ResizeBuffers = 13;
    inline constexpr size_t SwapChain1_Present1     = 22;

    // ID3D11DeviceContext
    inline constexpr size_t D3D11Ctx_OMSetRenderTargets     = 33;
    inline constexpr size_t D3D11Ctx_ClearDepthStencilView  = 53;

    // ID3D12Device
    inline constexpr size_t D3D12Device_CreateDepthStencilView = 21;

    // ID3D12CommandQueue
    inline constexpr size_t D3D12Queue_ExecuteCommandLists = 10;

    // ID3D12GraphicsCommandList
    inline constexpr size_t D3D12CmdList_ResourceBarrier       = 26;
    inline constexpr size_t D3D12CmdList_OMSetRenderTargets    = 46;
    inline constexpr size_t D3D12CmdList_ClearDepthStencilView = 47;
}

class DxgiHooks {
public:
    static bool Install();
    static void Remove();
    // Appelle le Present original sans repasser par les hooks (pour la frame intermediaire N-0.5)
    static HRESULT PresentOriginal(IDXGISwapChain* swapChain, UINT syncInterval, UINT flags);

private:
    static bool InstallD3D11AndDxgiHooks(HWND dummyHwnd);
    static bool InstallD3D12Hooks(HWND dummyHwnd);
};

} // namespace neural::hook
