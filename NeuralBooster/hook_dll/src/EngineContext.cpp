#include "EngineContext.hpp"

#include "DxgiHooks.hpp"
#include "Logger.hpp"

#include <wrl/client.h>
#include <filesystem>
#include <format>

namespace neural::hook {

using Microsoft::WRL::ComPtr;

EngineContext& EngineContext::Instance() noexcept {
    static EngineContext s_instance;
    return s_instance;
}

bool EngineContext::Initialize(HMODULE selfModule) {
    m_selfModule   = selfModule;
    m_shuttingDown = false;

    wchar_t dllPath[MAX_PATH * 4]{};
    GetModuleFileNameW(selfModule, dllPath, static_cast<DWORD>(std::size(dllPath)));
    const std::filesystem::path dllDir  = std::filesystem::path(dllPath).parent_path();
    const std::filesystem::path logFile = dllDir / L"logs" / L"NeuralBoosterHook.log";
    Logger::Instance().Initialize(logFile, false);

    if (m_ipc.OpenOrCreate(false)) {
        m_ipc.Get()->hookAttached = 1;
        m_ipc.Get()->targetPid    = GetCurrentProcessId();
        NB_LOG_INFO("IPC memoire partagee ouvert avec succes.");
    } else {
        NB_LOG_WARN("Impossible d'ouvrir l'IPC memoire partagee (la DLL continuera en mode autonome).");
    }

#ifdef NEURAL_WITH_MODULE5_IMGUI
    const std::filesystem::path profilePath = dllDir / L"profiles" / L"default.ini";
    neural::overlay::OverlayManager::Instance().SetProfilePath(profilePath);
    if (m_ipc.IsOpen()) {
        neural::overlay::EngineProfile loaded = neural::overlay::ProfileManager::ReadFromConfig(*m_ipc.Get());
        if (neural::overlay::ProfileManager::LoadFromFile(profilePath, loaded)) {
            neural::overlay::ProfileManager::ApplyToConfig(loaded, *m_ipc.Get());
        }
    }
#endif

#ifdef NEURAL_WITH_MODULE2_NTC
    m_ntcManager = std::make_unique<neural::ntc::NtcTextureManager>();
    const std::filesystem::path ntcDir = dllDir / L"textures_ntc";
    std::error_code ec;
    if (std::filesystem::is_directory(ntcDir, ec) && m_ntcManager->LoadPackDirectory(ntcDir)) {
        const auto stats = m_ntcManager->GetStats();
        if (m_ipc.IsOpen()) {
            m_ipc.Get()->ntcTextureCount   = static_cast<uint32_t>(stats.textureCount);
            m_ipc.Get()->ntcVramSavingsPct = static_cast<float>(stats.savingsPercent);
        }
        NB_LOG_INFO(std::format(
            "Module 2 NTC : {} textures chargees ({:.1f} Mo VRAM, economie {:.1f}%).",
            stats.textureCount,
            static_cast<double>(stats.compressedBytes) / (1024.0 * 1024.0),
            stats.savingsPercent
        ));
    }
#endif

#ifdef NEURAL_WITH_MODULE3_RT
    m_neuralRenderer = std::make_unique<neural::rt::NeuralRenderer>();
    const std::filesystem::path enginePath = dllDir / L"models" / L"neural_rt_fp16.engine";
    std::error_code rtEc;
    if (std::filesystem::is_regular_file(enginePath, rtEc)) {
        if (!m_neuralRenderer->Initialize(enginePath)) {
            NB_LOG_WARN("Module 3 : echec d'initialisation du moteur TensorRT (mode capture maintenu).");
        }
    } else {
        NB_LOG_INFO("Module 3 actif : deposez models/neural_rt_fp16.engine a cote de la DLL.");
    }
#endif

#ifdef NEURAL_WITH_MODULE4_FG
    m_opticalFlow = std::make_unique<neural::fg::OpticalFlowEngine>();
    if (!m_opticalFlow->Initialize()) {
        NB_LOG_WARN("Module 4 : echec d'initialisation OpticalFlowEngine.");
        m_opticalFlow.reset();
    }
#endif

    m_lastPresentTime = std::chrono::steady_clock::now();
    NB_LOG_INFO(std::format("EngineContext initialise dans le processus PID {}.", GetCurrentProcessId()));
    return true;
}

void EngineContext::Shutdown() {
    m_shuttingDown = true;
    std::lock_guard<std::mutex> lock(m_frameMutex);

#ifdef NEURAL_WITH_MODULE5_IMGUI
    neural::overlay::OverlayManager::Instance().Shutdown();
#endif

#ifdef NEURAL_WITH_MODULE4_FG
    if (m_opticalFlow) {
        m_opticalFlow->Shutdown();
        m_opticalFlow.reset();
    }
#endif

#ifdef NEURAL_WITH_MODULE3_RT
    if (m_neuralRenderer) {
        m_neuralRenderer->Shutdown();
        m_neuralRenderer.reset();
    }
#endif

#ifdef NEURAL_WITH_MODULE2_NTC
    if (m_ntcManager) {
        m_ntcManager->Clear();
        m_ntcManager.reset();
    }
#endif

    m_dx11.Shutdown();
    m_dx12.Shutdown();
    m_cuda.Shutdown();

    if (m_ipc.IsOpen()) {
        m_ipc.Get()->hookAttached      = 0;
        m_ipc.Get()->cudaInteropActive = 0;
        m_ipc.Close();
    }

    NB_LOG_INFO("EngineContext arrete proprement.");
}

bool EngineContext::IsUnloadRequested() const noexcept {
    return m_ipc.IsOpen() && m_ipc.Get()->unloadRequested != 0;
}

GraphicsApi EngineContext::DetectSwapChainApi(IDXGISwapChain* swapChain) {
    if (swapChain == nullptr) return GraphicsApi::Unknown;

    ComPtr<ID3D12Device> dev12;
    if (SUCCEEDED(swapChain->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(dev12.GetAddressOf())))) {
        return GraphicsApi::DX12;
    }

    ComPtr<ID3D11Device> dev11;
    if (SUCCEEDED(swapChain->GetDevice(__uuidof(ID3D11Device), reinterpret_cast<void**>(dev11.GetAddressOf())))) {
        return GraphicsApi::DX11;
    }
    return GraphicsApi::Unknown;
}

void EngineContext::PublishTelemetry(const FrameMetadata& meta) {
    const auto now = std::chrono::steady_clock::now();
    const double dtSec = std::chrono::duration<double>(now - m_lastPresentTime).count();
    m_lastPresentTime = now;
    if (dtSec > 0.0001 && dtSec < 2.0) {
        const float instFps = static_cast<float>(1.0 / dtSec);
        m_fpsRaw = (m_fpsRaw <= 0.1f) ? instFps : (m_fpsRaw * 0.90f + instFps * 0.10f);
    }

    const bool fgActive = m_ipc.IsOpen() &&
                          (m_ipc.Get()->frameGenEnabled != 0) &&
                          (m_ipc.Get()->splitScreenEnabled == 0) &&
                          (m_ipc.Get()->debugView == 0u);
#ifdef NEURAL_WITH_MODULE4_FG
    m_fpsEffective = (fgActive && m_opticalFlow && m_opticalFlow->HasHistory()) ? (m_fpsRaw * 2.0f) : m_fpsRaw;
#else
    (void)fgActive;
    m_fpsEffective = m_fpsRaw;
#endif

    if (!m_ipc.IsOpen()) return;

    if (m_avgLatencyMs <= 0.0) {
        m_avgLatencyMs = meta.captureTimeMs;
    } else {
        m_avgLatencyMs = m_avgLatencyMs * 0.92 + meta.captureTimeMs * 0.08;
    }

    SharedConfig* cfg        = m_ipc.Get();
    cfg->activeApi           = static_cast<uint32_t>(meta.api);
    cfg->width               = meta.width;
    cfg->height              = meta.height;
    cfg->colorFormat         = static_cast<uint32_t>(meta.colorFormat);
    cfg->depthFormat         = static_cast<uint32_t>(meta.depthFormat);
    cfg->depthCaptured       = meta.depthValid ? 1u : 0u;
    cfg->depthInvertedZ      = meta.depthInvertedZ ? 1u : 0u;
    cfg->cudaInteropActive   = m_cuda.IsInitialized() ? 1u : 0u;
    cfg->frameCount          = meta.frameIndex;
    cfg->captureLatencyMs    = meta.captureTimeMs;
    cfg->avgCaptureLatencyMs = m_avgLatencyMs;
    cfg->fpsRaw                 = m_fpsRaw;
    cfg->fpsEffective           = m_fpsEffective;
    cfg->module3LatencyMs       = m_lastM3Ms;
    cfg->module4LatencyMs       = m_lastM4Ms;
    cfg->moduleEnhanceLatencyMs = m_lastEnhanceMs;
}

void EngineContext::OnPresent(IDXGISwapChain* swapChain) {
    if (m_shuttingDown.load(std::memory_order_relaxed) || swapChain == nullptr) {
        return;
    }

    DXGI_SWAP_CHAIN_DESC scDesc{};
    if (FAILED(swapChain->GetDesc(&scDesc)) || scDesc.BufferDesc.Width < 256 || scDesc.BufferDesc.Height < 256) {
        return;
    }

    std::lock_guard<std::mutex> lock(m_frameMutex);
    GraphicsApi api = m_activeApi.load(std::memory_order_relaxed);
    if (api == GraphicsApi::Unknown) {
        api = DetectSwapChainApi(swapChain);
        if (api == GraphicsApi::Unknown) return;
        m_activeApi.store(api, std::memory_order_relaxed);
        NB_LOG_INFO(std::format("API SwapChain detectee automatiquement : {}", GraphicsApiToString(api)));
    }

    const bool engineOn = !m_ipc.IsOpen() || (m_ipc.Get()->engineEnabled != 0);

    if (engineOn) {
        auto processFrame = [this](const CudaMappedFrame& frame, bool& outHasIntermediate) -> bool {
            outHasIntermediate = false;
            bool modified = false;

#ifdef NEURAL_WITH_MODULE3_RT
            if (m_neuralRenderer && m_neuralRenderer->IsReady()) {
                neural::rt::NeuralFrameParams np{};
                np.colorArray    = frame.colorArray;
                np.depthArray    = frame.depthArray;
                np.stream        = frame.stream;
                np.width         = frame.width;
                np.height        = frame.height;
                np.colorFormat   = frame.colorFormat;
                np.depthValid    = frame.depthValid;
                np.invertedZ     = frame.depthInvertedZ;
                np.strength      = m_ipc.IsOpen() ? m_ipc.Get()->photorealismStrength : 0.75f;
                np.perfMode      = m_ipc.IsOpen() ? static_cast<PerformanceMode>(m_ipc.Get()->performanceMode) : PerformanceMode::Balanced;
                np.splitScreen   = m_ipc.IsOpen() && (m_ipc.Get()->splitScreenEnabled != 0);
                np.splitPosition = m_ipc.IsOpen() ? m_ipc.Get()->splitScreenPosition : 0.50f;

                neural::rt::NeuralTimings t3{};
                if (m_neuralRenderer->ProcessFrame(np, t3)) {
                    modified   = true;
                    m_lastM3Ms = t3.totalMs;
                }
            }
#endif

#ifdef NEURAL_WITH_MODULE4_FG
            const SharedConfig* cfg   = m_ipc.IsOpen() ? m_ipc.Get() : nullptr;
            const bool wantFg         = cfg ? (cfg->frameGenEnabled != 0) : true;
            const float rcasVal       = cfg ? cfg->rcasSharpness : 0.45f;
            const bool wantEnhance    = cfg ? (cfg->shaderEnhanceEnabled != 0 && cfg->photorealismStrength > 0.001f) : true;
            const bool splitOn        = cfg ? (cfg->splitScreenEnabled != 0) : false;
            const uint32_t debugView  = cfg ? cfg->debugView : 0u;
            const bool needPass       = wantFg || (rcasVal > 0.01f) || wantEnhance || splitOn || (debugView != 0u);

            if (m_opticalFlow && needPass) {
                neural::fg::FrameGenParams fg{};
                fg.colorArray      = frame.colorArray;
                fg.depthArray      = frame.depthArray;
                fg.stream          = frame.stream;
                fg.width           = frame.width;
                fg.height          = frame.height;
                fg.colorFormat     = frame.colorFormat;
                fg.depthValid      = frame.depthValid;
                fg.invertedZ       = frame.depthInvertedZ;
                fg.enableUpscale   = (rcasVal > 0.01f);
                fg.enableFrameGen  = wantFg;
                fg.rcasSharpness   = rcasVal;
                fg.enableEnhance   = wantEnhance;
                fg.enhanceStrength = cfg ? cfg->photorealismStrength : 0.80f;
                fg.toneMapper      = cfg ? cfg->toneMapper : 1u;
                fg.exposureEv      = cfg ? cfg->exposureEv : 0.0f;
                fg.contrast        = cfg ? cfg->contrast : 1.14f;
                fg.vibrance        = cfg ? cfg->vibrance : 0.28f;
                fg.bloomStrength   = cfg ? cfg->bloomStrength : 0.20f;
                fg.clarityStrength = cfg ? cfg->clarityStrength : 0.40f;
                fg.ssaoStrength    = cfg ? cfg->ssaoStrength : 0.65f;
                fg.splitScreen     = splitOn;
                fg.splitPosition   = cfg ? cfg->splitScreenPosition : 0.50f;
                fg.debugView       = debugView;

                neural::fg::FrameGenTimings t4{};
                if (m_opticalFlow->ProcessFrame(fg, outHasIntermediate, t4)) {
                    m_lastEnhanceMs = t4.enhanceMs;
                    m_lastM4Ms      = t4.totalMs;
                    if (outHasIntermediate) {
                        m_opticalFlow->WriteIntermediateToArray(frame.colorArray, frame.width, frame.height, frame.colorFormat, frame.stream);
                        modified = true;
                    } else if (fg.enableUpscale || fg.enableEnhance || fg.splitScreen || fg.debugView != 0u) {
                        modified = m_opticalFlow->WriteCurrentToArray(frame.colorArray, frame.width, frame.height, frame.colorFormat, frame.stream) || modified;
                    }
                }
            } else {
                m_lastEnhanceMs = 0.0f;
                m_lastM4Ms      = 0.0f;
            }
#endif
            return modified;
        };

        auto writeCurrent = [this](const CudaMappedFrame& frame) -> bool {
#ifdef NEURAL_WITH_MODULE4_FG
            if (m_opticalFlow) {
                return m_opticalFlow->WriteCurrentToArray(frame.colorArray, frame.width, frame.height, frame.colorFormat, frame.stream);
            }
#endif
            (void)frame;
            return false;
        };

        auto presentMid = [swapChain]() {
            DxgiHooks::PresentOriginal(swapChain, 0, 0);
        };

        FrameMetadata meta{};
        bool captured = false;

        if (api == GraphicsApi::DX11) {
            if (!m_dx11.IsInitialized() && !m_dx11.Initialize(swapChain)) return;
            captured = m_dx11.CaptureFrame(swapChain, m_cuda, meta, processFrame, writeCurrent, presentMid);
        } else if (api == GraphicsApi::DX12) {
            if (!m_dx12.IsInitialized() && !m_dx12.Initialize(swapChain)) return;
            captured = m_dx12.CaptureFrame(swapChain, m_cuda, meta, processFrame, writeCurrent, presentMid);
        }

        if (captured) {
            PublishTelemetry(meta);
        }
    }

    // Rendu de l'overlay Dear ImGui en dernier (jamais floute/interpole par M3/M4)
#ifdef NEURAL_WITH_MODULE5_IMGUI
    auto& overlay = neural::overlay::OverlayManager::Instance();
    if (api == GraphicsApi::DX11) {
        if (!overlay.IsInitialized()) overlay.InitializeForD3D11(swapChain);
        overlay.RenderD3D11(swapChain, m_ipc.Get());
    } else if (api == GraphicsApi::DX12 && m_dx12.GetDirectQueue() != nullptr) {
        if (!overlay.IsInitialized()) overlay.InitializeForD3D12(swapChain, m_dx12.GetDirectQueue());
        overlay.RenderD3D12(swapChain, m_ipc.Get());
    }
#endif
}

void EngineContext::OnResizeBuffers(IDXGISwapChain*) {
    std::lock_guard<std::mutex> lock(m_frameMutex);
#ifdef NEURAL_WITH_MODULE5_IMGUI
    neural::overlay::OverlayManager::Instance().OnResizeBuffers();
#endif
#ifdef NEURAL_WITH_MODULE4_FG
    if (m_opticalFlow) m_opticalFlow->ResetHistory();
#endif
#ifdef NEURAL_WITH_MODULE3_RT
    if (m_neuralRenderer) m_neuralRenderer->ResetTemporalHistory();
#endif
    if (m_dx11.IsInitialized()) m_dx11.OnResizeBuffers();
    if (m_dx12.IsInitialized()) m_dx12.OnResizeBuffers();
    NB_LOG_INFO("ResizeBuffers detecte : ressources interop, historique et overlay reinitialises.");
}

void EngineContext::OnD3D11OMSetRenderTargets(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv) {
    if (!m_shuttingDown.load(std::memory_order_relaxed) && m_dx11.IsInitialized()) {
        m_dx11.OnOMSetRenderTargets(ctx, dsv);
    }
}

void EngineContext::OnD3D11ClearDepthStencilView(ID3D11DeviceContext* ctx, ID3D11DepthStencilView* dsv, UINT clearFlags, FLOAT depth) {
    if (!m_shuttingDown.load(std::memory_order_relaxed) && m_dx11.IsInitialized()) {
        m_dx11.OnClearDepthStencilView(ctx, dsv, clearFlags, depth);
    }
}

void EngineContext::OnD3D12ExecuteCommandLists(ID3D12CommandQueue* queue) {
    if (!m_shuttingDown.load(std::memory_order_relaxed)) {
        m_dx12.OnExecuteCommandLists(queue);
    }
}

void EngineContext::OnD3D12CreateDepthStencilView(
    ID3D12Device* device,
    ID3D12Resource* resource,
    D3D12_CPU_DESCRIPTOR_HANDLE dest,
    const D3D12_DEPTH_STENCIL_VIEW_DESC* desc
) {
    if (!m_shuttingDown.load(std::memory_order_relaxed)) {
        m_dx12.OnCreateDepthStencilView(device, resource, dest, desc);
    }
}

void EngineContext::OnD3D12ResourceBarrier(UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) {
    if (!m_shuttingDown.load(std::memory_order_relaxed)) {
        m_dx12.OnResourceBarrier(numBarriers, barriers);
    }
}

void EngineContext::OnD3D12OMSetRenderTargets(const D3D12_CPU_DESCRIPTOR_HANDLE* dsvHandle) {
    if (!m_shuttingDown.load(std::memory_order_relaxed) && m_dx12.IsInitialized()) {
        m_dx12.OnOMSetRenderTargets(dsvHandle);
    }
}

void EngineContext::OnD3D12ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle, D3D12_CLEAR_FLAGS clearFlags, FLOAT depth) {
    if (!m_shuttingDown.load(std::memory_order_relaxed) && m_dx12.IsInitialized()) {
        m_dx12.OnClearDepthStencilView(dsvHandle, clearFlags, depth);
    }
}

} // namespace neural::hook
