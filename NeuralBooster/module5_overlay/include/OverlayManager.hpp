#pragma once

#include "CommonTypes.hpp"
#include "ProfileManager.hpp"
#include "SharedConfig.hpp"

#include <Windows.h>
#include <d3d11.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace neural::overlay {

class OverlayManager {
public:
    static OverlayManager& Instance() noexcept;

    void SetProfilePath(const std::filesystem::path& profilePath);

    bool InitializeForD3D11(IDXGISwapChain* swapChain);
    bool InitializeForD3D12(IDXGISwapChain* swapChain, ID3D12CommandQueue* directQueue);

    void RenderD3D11(IDXGISwapChain* swapChain, SharedConfig* cfg);
    void RenderD3D12(IDXGISwapChain* swapChain, SharedConfig* cfg);

    void OnResizeBuffers();
    void Shutdown();

    [[nodiscard]] bool IsVisible() const noexcept { return m_visible.load(std::memory_order_relaxed); }
    void ToggleVisible() noexcept;
    [[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }

    // Appele par le hook WndProc interne
    LRESULT HandleWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

    OverlayManager(const OverlayManager&) = delete;
    OverlayManager& operator=(const OverlayManager&) = delete;

private:
    OverlayManager() = default;
    ~OverlayManager() { Shutdown(); }

    void InstallWndProcHook(HWND hwnd);
    void RemoveWndProcHook();
    void ApplyTheme();
    void BuildUi(SharedConfig* cfg);

    // DX11 helpers
    void CreateD3D11RenderTarget(IDXGISwapChain* swapChain);
    void CleanupD3D11RenderTarget();

    // DX12 helpers + allocateur SRV free-list (sans API legacy ImGui)
    bool CreateD3D12Resources(IDXGISwapChain* swapChain);
    void CleanupD3D12Resources();
    void AllocateD3D12Srv(D3D12_CPU_DESCRIPTOR_HANDLE* outCpu, D3D12_GPU_DESCRIPTOR_HANDLE* outGpu);
    void FreeD3D12Srv(D3D12_CPU_DESCRIPTOR_HANDLE cpu, D3D12_GPU_DESCRIPTOR_HANDLE gpu);

    static constexpr UINT kMaxSrvDescriptors = 64;

    GraphicsApi           m_api         = GraphicsApi::Unknown;
    HWND                  m_hwnd        = nullptr;
    WNDPROC               m_origWndProc = nullptr;
    std::atomic<bool>     m_visible{false};
    bool                  m_initialized = false;
    std::filesystem::path m_profilePath;
    std::string           m_statusBanner;
    double                m_statusTimer = 0.0;

    // Ressources DX11
    Microsoft::WRL::ComPtr<ID3D11Device>           m_d3d11Device;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext>    m_d3d11Context;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> m_d3d11Rtv;

    // Ressources DX12
    Microsoft::WRL::ComPtr<ID3D12Device>              m_d3d12Device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue>        m_d3d12Queue;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap>      m_d3d12RtvHeap;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap>      m_d3d12SrvHeap;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator>    m_d3d12Alloc;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> m_d3d12CmdList;
    Microsoft::WRL::ComPtr<ID3D12Fence>               m_d3d12Fence;
    HANDLE                                            m_d3d12FenceEvent = nullptr;
    uint64_t                                          m_d3d12FenceValue = 0;
    std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> m_d3d12BackBuffers;
    std::vector<D3D12_CPU_DESCRIPTOR_HANDLE>            m_d3d12RtvHandles;
    std::vector<UINT>                                   m_freeSrvIndices;
    UINT                                                m_srvIncSize = 0;
    UINT                                                m_rtvIncSize = 0;
};

} // namespace neural::overlay
