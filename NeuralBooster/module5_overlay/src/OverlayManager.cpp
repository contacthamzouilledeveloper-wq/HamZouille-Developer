#include "OverlayManager.hpp"

#include "Logger.hpp"

#include <imgui.h>
#include <imgui_impl_dx11.h>
#include <imgui_impl_dx12.h>
#include <imgui_impl_win32.h>
#include <format>

// Declaration officielle de imgui_impl_win32.h
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace neural::overlay {

namespace {

LRESULT CALLBACK StaticWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    return OverlayManager::Instance().HandleWndProc(hwnd, msg, wParam, lParam);
}

} // namespace

OverlayManager& OverlayManager::Instance() noexcept {
    static OverlayManager s_instance;
    return s_instance;
}

void OverlayManager::SetProfilePath(const std::filesystem::path& profilePath) {
    m_profilePath = profilePath;
}

void OverlayManager::ToggleVisible() noexcept {
    const bool next = !m_visible.load(std::memory_order_relaxed);
    m_visible.store(next, std::memory_order_relaxed);
    if (m_initialized) {
        ImGuiIO& io = ImGui::GetIO();
        io.MouseDrawCursor = next;
    }
}

void OverlayManager::InstallWndProcHook(HWND hwnd) {
    if (hwnd == nullptr || m_origWndProc != nullptr) {
        return;
    }
    m_hwnd        = hwnd;
    m_origWndProc = reinterpret_cast<WNDPROC>(SetWindowLongPtrW(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&StaticWndProc)));
    NB_LOG_INFO("OverlayManager : hook WndProc installe (touche INSERT ou F8 pour afficher/masquer le menu).");
}

void OverlayManager::RemoveWndProcHook() {
    if (m_hwnd != nullptr && m_origWndProc != nullptr) {
        SetWindowLongPtrW(m_hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(m_origWndProc));
        m_origWndProc = nullptr;
    }
}

LRESULT OverlayManager::HandleWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == WM_KEYDOWN && (wParam == VK_INSERT || wParam == VK_F8)) {
        if ((lParam & (1LL << 30)) == 0) { // ignore l'auto-repetition clavier
            ToggleVisible();
        }
        return 0;
    }

    if (m_initialized && m_visible.load(std::memory_order_relaxed)) {
        if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wParam, lParam)) {
            return TRUE;
        }
        const ImGuiIO& io = ImGui::GetIO();
        switch (msg) {
            case WM_MOUSEMOVE:
            case WM_LBUTTONDOWN:
            case WM_LBUTTONUP:
            case WM_RBUTTONDOWN:
            case WM_RBUTTONUP:
            case WM_MBUTTONDOWN:
            case WM_MBUTTONUP:
            case WM_MOUSEWHEEL:
                if (io.WantCaptureMouse) return 0;
                break;
            case WM_KEYDOWN:
            case WM_KEYUP:
            case WM_CHAR:
                if (io.WantCaptureKeyboard) return 0;
                break;
            default:
                break;
        }
    }

    if (m_origWndProc != nullptr) {
        return CallWindowProcW(m_origWndProc, hwnd, msg, wParam, lParam);
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

void OverlayManager::ApplyTheme() {
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding    = 6.0f;
    style.FrameRounding     = 4.0f;
    style.GrabRounding      = 4.0f;
    style.WindowBorderSize  = 1.0f;
    style.ItemSpacing       = ImVec2(8.0f, 6.0f);
    style.WindowPadding     = ImVec2(14.0f, 12.0f);

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg]         = ImVec4(0.07f, 0.08f, 0.11f, 0.92f);
    c[ImGuiCol_Border]           = ImVec4(0.22f, 0.30f, 0.42f, 0.70f);
    c[ImGuiCol_TitleBg]          = ImVec4(0.09f, 0.12f, 0.17f, 1.00f);
    c[ImGuiCol_TitleBgActive]    = ImVec4(0.12f, 0.22f, 0.35f, 1.00f);
    c[ImGuiCol_FrameBg]          = ImVec4(0.13f, 0.16f, 0.21f, 1.00f);
    c[ImGuiCol_FrameBgHovered]   = ImVec4(0.18f, 0.24f, 0.33f, 1.00f);
    c[ImGuiCol_Button]           = ImVec4(0.16f, 0.27f, 0.42f, 1.00f);
    c[ImGuiCol_ButtonHovered]    = ImVec4(0.22f, 0.37f, 0.56f, 1.00f);
    c[ImGuiCol_ButtonActive]     = ImVec4(0.14f, 0.48f, 0.72f, 1.00f);
    c[ImGuiCol_SliderGrab]       = ImVec4(0.26f, 0.62f, 0.92f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.36f, 0.74f, 1.00f, 1.00f);
    c[ImGuiCol_CheckMark]        = ImVec4(0.30f, 0.75f, 0.98f, 1.00f);
    c[ImGuiCol_Header]           = ImVec4(0.16f, 0.27f, 0.42f, 0.85f);
    c[ImGuiCol_HeaderHovered]    = ImVec4(0.22f, 0.37f, 0.56f, 0.95f);
    c[ImGuiCol_Separator]        = ImVec4(0.24f, 0.30f, 0.38f, 0.70f);
}

void OverlayManager::CreateD3D11RenderTarget(IDXGISwapChain* swapChain) {
    CleanupD3D11RenderTarget();
    Microsoft::WRL::ComPtr<ID3D11Texture2D> backBuffer;
    if (SUCCEEDED(swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(backBuffer.GetAddressOf())))) {
        m_d3d11Device->CreateRenderTargetView(backBuffer.Get(), nullptr, m_d3d11Rtv.ReleaseAndGetAddressOf());
    }
}

void OverlayManager::CleanupD3D11RenderTarget() {
    m_d3d11Rtv.Reset();
}

bool OverlayManager::InitializeForD3D11(IDXGISwapChain* swapChain) {
    if (m_initialized) return (m_api == GraphicsApi::DX11);
    if (swapChain == nullptr) return false;

    DXGI_SWAP_CHAIN_DESC sd{};
    if (FAILED(swapChain->GetDesc(&sd)) || sd.OutputWindow == nullptr) return false;

    if (FAILED(swapChain->GetDevice(__uuidof(ID3D11Device), reinterpret_cast<void**>(m_d3d11Device.ReleaseAndGetAddressOf())))) {
        return false;
    }
    m_d3d11Device->GetImmediateContext(m_d3d11Context.ReleaseAndGetAddressOf());
    CreateD3D11RenderTarget(swapChain);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ApplyTheme();

    ImGui_ImplWin32_Init(sd.OutputWindow);
    ImGui_ImplDX11_Init(m_d3d11Device.Get(), m_d3d11Context.Get());
    InstallWndProcHook(sd.OutputWindow);

    m_api         = GraphicsApi::DX11;
    m_initialized = true;
    NB_LOG_INFO("OverlayManager Dear ImGui initialise (backend DirectX 11).");
    return true;
}

void OverlayManager::AllocateD3D12Srv(D3D12_CPU_DESCRIPTOR_HANDLE* outCpu, D3D12_GPU_DESCRIPTOR_HANDLE* outGpu) {
    if (m_freeSrvIndices.empty() || !m_d3d12SrvHeap) {
        *outCpu = {};
        *outGpu = {};
        return;
    }
    const UINT idx = m_freeSrvIndices.back();
    m_freeSrvIndices.pop_back();
    outCpu->ptr = m_d3d12SrvHeap->GetCPUDescriptorHandleForHeapStart().ptr + static_cast<SIZE_T>(idx) * m_srvIncSize;
    outGpu->ptr = m_d3d12SrvHeap->GetGPUDescriptorHandleForHeapStart().ptr + static_cast<UINT64>(idx) * m_srvIncSize;
}

void OverlayManager::FreeD3D12Srv(D3D12_CPU_DESCRIPTOR_HANDLE cpu, D3D12_GPU_DESCRIPTOR_HANDLE) {
    if (!m_d3d12SrvHeap || m_srvIncSize == 0) return;
    const SIZE_T base = m_d3d12SrvHeap->GetCPUDescriptorHandleForHeapStart().ptr;
    if (cpu.ptr < base) return;
    const UINT idx = static_cast<UINT>((cpu.ptr - base) / m_srvIncSize);
    if (idx < kMaxSrvDescriptors) {
        m_freeSrvIndices.push_back(idx);
    }
}

bool OverlayManager::CreateD3D12Resources(IDXGISwapChain* swapChain) {
    CleanupD3D12Resources();

    DXGI_SWAP_CHAIN_DESC sd{};
    if (FAILED(swapChain->GetDesc(&sd)) || sd.BufferCount == 0) return false;

    D3D12_DESCRIPTOR_HEAP_DESC rtvHeapDesc{};
    rtvHeapDesc.Type           = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtvHeapDesc.NumDescriptors = sd.BufferCount;
    rtvHeapDesc.Flags          = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    if (FAILED(m_d3d12Device->CreateDescriptorHeap(&rtvHeapDesc, IID_PPV_ARGS(m_d3d12RtvHeap.ReleaseAndGetAddressOf())))) {
        return false;
    }
    m_rtvIncSize = m_d3d12Device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

    m_d3d12BackBuffers.resize(sd.BufferCount);
    m_d3d12RtvHandles.resize(sd.BufferCount);
    D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = m_d3d12RtvHeap->GetCPUDescriptorHandleForHeapStart();
    for (UINT i = 0; i < sd.BufferCount; ++i) {
        if (FAILED(swapChain->GetBuffer(i, IID_PPV_ARGS(m_d3d12BackBuffers[i].ReleaseAndGetAddressOf())))) {
            return false;
        }
        m_d3d12Device->CreateRenderTargetView(m_d3d12BackBuffers[i].Get(), nullptr, rtvHandle);
        m_d3d12RtvHandles[i] = rtvHandle;
        rtvHandle.ptr += m_rtvIncSize;
    }
    return true;
}

void OverlayManager::CleanupD3D12Resources() {
    if (m_d3d12Fence && m_d3d12FenceEvent && m_d3d12Fence->GetCompletedValue() < m_d3d12FenceValue) {
        m_d3d12Fence->SetEventOnCompletion(m_d3d12FenceValue, m_d3d12FenceEvent);
        WaitForSingleObject(m_d3d12FenceEvent, 500);
    }
    m_d3d12BackBuffers.clear();
    m_d3d12RtvHandles.clear();
    m_d3d12RtvHeap.Reset();
}

bool OverlayManager::InitializeForD3D12(IDXGISwapChain* swapChain, ID3D12CommandQueue* directQueue) {
    if (m_initialized) return (m_api == GraphicsApi::DX12);
    if (swapChain == nullptr || directQueue == nullptr) return false;

    DXGI_SWAP_CHAIN_DESC sd{};
    if (FAILED(swapChain->GetDesc(&sd)) || sd.OutputWindow == nullptr) return false;

    if (FAILED(swapChain->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(m_d3d12Device.ReleaseAndGetAddressOf())))) {
        return false;
    }
    m_d3d12Queue = directQueue;

    D3D12_DESCRIPTOR_HEAP_DESC srvHeapDesc{};
    srvHeapDesc.Type           = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    srvHeapDesc.NumDescriptors = kMaxSrvDescriptors;
    srvHeapDesc.Flags          = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(m_d3d12Device->CreateDescriptorHeap(&srvHeapDesc, IID_PPV_ARGS(m_d3d12SrvHeap.ReleaseAndGetAddressOf())))) {
        return false;
    }
    m_srvIncSize = m_d3d12Device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    m_freeSrvIndices.clear();
    for (UINT i = kMaxSrvDescriptors; i > 0; --i) {
        m_freeSrvIndices.push_back(i - 1);
    }

    if (FAILED(m_d3d12Device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(m_d3d12Alloc.ReleaseAndGetAddressOf()))) ||
        FAILED(m_d3d12Device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_d3d12Alloc.Get(), nullptr, IID_PPV_ARGS(m_d3d12CmdList.ReleaseAndGetAddressOf()))) ||
        FAILED(m_d3d12Device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(m_d3d12Fence.ReleaseAndGetAddressOf())))) {
        return false;
    }
    m_d3d12CmdList->Close();
    m_d3d12FenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    if (!CreateD3D12Resources(swapChain)) {
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ApplyTheme();

    ImGui_ImplWin32_Init(sd.OutputWindow);

    ImGui_ImplDX12_InitInfo initInfo{};
    initInfo.Device            = m_d3d12Device.Get();
    initInfo.CommandQueue      = m_d3d12Queue.Get();
    initInfo.NumFramesInFlight = static_cast<int>(sd.BufferCount);
    initInfo.RTVFormat         = sd.BufferDesc.Format;
    initInfo.DSVFormat         = DXGI_FORMAT_UNKNOWN;
    initInfo.SrvDescriptorHeap = m_d3d12SrvHeap.Get();
    initInfo.UserData          = this;
    initInfo.SrvDescriptorAllocFn = [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE* outCpu, D3D12_GPU_DESCRIPTOR_HANDLE* outGpu) {
        static_cast<OverlayManager*>(info->UserData)->AllocateD3D12Srv(outCpu, outGpu);
    };
    initInfo.SrvDescriptorFreeFn = [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE cpu, D3D12_GPU_DESCRIPTOR_HANDLE gpu) {
        static_cast<OverlayManager*>(info->UserData)->FreeD3D12Srv(cpu, gpu);
    };

    if (!ImGui_ImplDX12_Init(&initInfo)) {
        ImGui_ImplWin32_Shutdown();
        ImGui::DestroyContext();
        return false;
    }

    InstallWndProcHook(sd.OutputWindow);
    m_api         = GraphicsApi::DX12;
    m_initialized = true;
    NB_LOG_INFO("OverlayManager Dear ImGui initialise (backend DirectX 12).");
    return true;
}

void OverlayManager::BuildUi(SharedConfig* cfg) {
    ImGui::SetNextWindowSize(ImVec2(390.0f, 0.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(ImVec2(24.0f, 24.0f), ImGuiCond_FirstUseEver);

    bool open = m_visible.load(std::memory_order_relaxed);
    if (!ImGui::Begin("NeuralBooster Control Center  [INSERT / F8]", &open, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::End();
        if (!open) ToggleVisible();
        return;
    }
    if (!open) {
        ToggleVisible();
    }

    if (cfg != nullptr) {
        bool enabled = (cfg->engineEnabled != 0);
        if (ImGui::Checkbox("Activer le moteur neuronal", &enabled)) {
            cfg->engineEnabled = enabled ? 1u : 0u;
        }
        ImGui::Separator();

        // 1. Niveau de photorealisme (0% - 100%)
        float pct = cfg->photorealismStrength * 100.0f;
        if (ImGui::SliderFloat("Photoréalisme", &pct, 0.0f, 100.0f, "%.0f %%")) {
            cfg->photorealismStrength = pct / 100.0f;
        }

        // 2. Mode de performance (Qualité / Équilibré / Ultra-FPS)
        const char* modes[] = { "Qualité (75 %)", "Équilibré (67 %)", "Ultra-FPS (50 %)" };
        int modeIdx = static_cast<int>(cfg->performanceMode);
        if (ImGui::Combo("Mode Performance", &modeIdx, modes, IM_ARRAYSIZE(modes))) {
            const EngineProfile preset = ProfileManager::MakePreset(static_cast<PerformanceMode>(modeIdx));
            cfg->performanceMode      = static_cast<uint32_t>(preset.performanceMode);
            cfg->photorealismStrength = preset.photorealismStrength;
            cfg->rcasSharpness        = preset.rcasSharpness;
        }

        // 3. Upscaling RCAS & Frame Generation (Optical Flow x2)
        ImGui::Separator();
        bool fg = (cfg->frameGenEnabled != 0);
        if (ImGui::Checkbox("Frame Generation x2 (Optical Flow)", &fg)) {
            cfg->frameGenEnabled = fg ? 1u : 0u;
        }
        float rcasPct = cfg->rcasSharpness * 100.0f;
        if (ImGui::SliderFloat("Netteté RCAS", &rcasPct, 0.0f, 100.0f, "%.0f %%")) {
            cfg->rcasSharpness = rcasPct / 100.0f;
        }

        // 4. Toggle avant/après en écran scindé en temps réel
        ImGui::Separator();
        bool split = (cfg->splitScreenEnabled != 0);
        if (ImGui::Checkbox("Écran scindé Avant / Après", &split)) {
            cfg->splitScreenEnabled = split ? 1u : 0u;
        }
        if (split) {
            float splitPct = cfg->splitScreenPosition * 100.0f;
            if (ImGui::SliderFloat("Position séparation", &splitPct, 5.0f, 95.0f, "%.0f %%")) {
                cfg->splitScreenPosition = splitPct / 100.0f;
            }
        }

        // 5. Profils persistants
        ImGui::Separator();
        if (ImGui::Button("Sauvegarder profil")) {
            const EngineProfile prof = ProfileManager::ReadFromConfig(*cfg);
            if (!m_profilePath.empty() && ProfileManager::SaveToFile(prof, m_profilePath)) {
                m_statusBanner = "Profil sauvegardé.";
                m_statusTimer  = 2.5;
            } else {
                m_statusBanner = "Échec sauvegarde profil.";
                m_statusTimer  = 2.5;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Recharger profil")) {
            EngineProfile prof = ProfileManager::ReadFromConfig(*cfg);
            if (!m_profilePath.empty() && ProfileManager::LoadFromFile(m_profilePath, prof)) {
                ProfileManager::ApplyToConfig(prof, *cfg);
                m_statusBanner = "Profil rechargé.";
                m_statusTimer  = 2.5;
            }
        }

        if (m_statusTimer > 0.0) {
            ImGui::TextColored(ImVec4(0.35f, 0.90f, 0.55f, 1.0f), "%s", m_statusBanner.c_str());
            m_statusTimer -= ImGui::GetIO().DeltaTime;
        }

        // 6. Télémétrie temps réel
        ImGui::Separator();
        ImGui::Text("API : %s | %ux%u | Z-Buffer : %s",
            GraphicsApiToString(static_cast<GraphicsApi>(cfg->activeApi)).data(),
            cfg->width, cfg->height,
            cfg->depthCaptured ? (cfg->depthInvertedZ ? "RevZ OK" : "StdZ OK") : "Inactif");
        ImGui::Text("FPS brut : %.1f  |  FPS effectif : %.1f", cfg->fpsRaw, cfg->fpsEffective);
        ImGui::Text("Latence M1: %.2f ms | M3 TRT: %.2f ms | M4 OF: %.2f ms",
            cfg->captureLatencyMs, cfg->module3LatencyMs, cfg->module4LatencyMs);
        if (cfg->ntcTextureCount > 0) {
            ImGui::Text("NTC : %u textures (économie VRAM %.1f %%)", cfg->ntcTextureCount, cfg->ntcVramSavingsPct);
        }
    }

    ImGui::End();
}

void OverlayManager::RenderD3D11(IDXGISwapChain* swapChain, SharedConfig* cfg) {
    if (!m_initialized || m_api != GraphicsApi::DX11 || !m_visible.load(std::memory_order_relaxed)) {
        return;
    }
    if (!m_d3d11Rtv) {
        CreateD3D11RenderTarget(swapChain);
        if (!m_d3d11Rtv) return;
    }

    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    BuildUi(cfg);
    ImGui::Render();

    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> prevRtv;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilView> prevDsv;
    m_d3d11Context->OMGetRenderTargets(1, prevRtv.GetAddressOf(), prevDsv.GetAddressOf());

    ID3D11RenderTargetView* rtv = m_d3d11Rtv.Get();
    m_d3d11Context->OMSetRenderTargets(1, &rtv, nullptr);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

    ID3D11RenderTargetView* restoreRtv = prevRtv.Get();
    m_d3d11Context->OMSetRenderTargets(1, &restoreRtv, prevDsv.Get());
}

void OverlayManager::RenderD3D12(IDXGISwapChain* swapChain, SharedConfig* cfg) {
    if (!m_initialized || m_api != GraphicsApi::DX12 || !m_visible.load(std::memory_order_relaxed)) {
        return;
    }

    Microsoft::WRL::ComPtr<IDXGISwapChain3> sc3;
    if (FAILED(swapChain->QueryInterface(IID_PPV_ARGS(sc3.GetAddressOf())))) return;
    const UINT idx = sc3->GetCurrentBackBufferIndex();
    if (idx >= m_d3d12BackBuffers.size()) {
        if (!CreateD3D12Resources(swapChain) || idx >= m_d3d12BackBuffers.size()) return;
    }

    if (m_d3d12Fence->GetCompletedValue() < m_d3d12FenceValue) {
        m_d3d12Fence->SetEventOnCompletion(m_d3d12FenceValue, m_d3d12FenceEvent);
        WaitForSingleObject(m_d3d12FenceEvent, 200);
    }

    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    BuildUi(cfg);
    ImGui::Render();

    if (FAILED(m_d3d12Alloc->Reset()) || FAILED(m_d3d12CmdList->Reset(m_d3d12Alloc.Get(), nullptr))) {
        return;
    }

    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource   = m_d3d12BackBuffers[idx].Get();
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_RENDER_TARGET;
    m_d3d12CmdList->ResourceBarrier(1, &barrier);

    m_d3d12CmdList->OMSetRenderTargets(1, &m_d3d12RtvHandles[idx], FALSE, nullptr);
    ID3D12DescriptorHeap* heaps[] = { m_d3d12SrvHeap.Get() };
    m_d3d12CmdList->SetDescriptorHeaps(1, heaps);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), m_d3d12CmdList.Get());

    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_PRESENT;
    m_d3d12CmdList->ResourceBarrier(1, &barrier);

    if (SUCCEEDED(m_d3d12CmdList->Close())) {
        ID3D12CommandList* lists[] = { m_d3d12CmdList.Get() };
        m_d3d12Queue->ExecuteCommandLists(1, lists);
        m_d3d12Queue->Signal(m_d3d12Fence.Get(), ++m_d3d12FenceValue);
    }
}

void OverlayManager::OnResizeBuffers() {
    if (!m_initialized) return;
    if (m_api == GraphicsApi::DX11) {
        CleanupD3D11RenderTarget();
    } else if (m_api == GraphicsApi::DX12) {
        CleanupD3D12Resources();
    }
}

void OverlayManager::Shutdown() {
    RemoveWndProcHook();
    if (m_initialized) {
        if (m_api == GraphicsApi::DX11) {
            ImGui_ImplDX11_Shutdown();
            CleanupD3D11RenderTarget();
            m_d3d11Context.Reset();
            m_d3d11Device.Reset();
        } else if (m_api == GraphicsApi::DX12) {
            CleanupD3D12Resources();
            ImGui_ImplDX12_Shutdown();
            if (m_d3d12FenceEvent != nullptr) {
                CloseHandle(m_d3d12FenceEvent);
                m_d3d12FenceEvent = nullptr;
            }
            m_d3d12Fence.Reset();
            m_d3d12CmdList.Reset();
            m_d3d12Alloc.Reset();
            m_d3d12SrvHeap.Reset();
            m_d3d12Queue.Reset();
            m_d3d12Device.Reset();
        }
        ImGui_ImplWin32_Shutdown();
        ImGui::DestroyContext();
        m_initialized = false;
        m_api         = GraphicsApi::Unknown;
        NB_LOG_INFO("OverlayManager arrete proprement.");
    }
}

} // namespace neural::overlay
