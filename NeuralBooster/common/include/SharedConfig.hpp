#pragma once

#include "CommonTypes.hpp"

#include <Windows.h>
#include <cstdint>
#include <type_traits>

namespace neural {

inline constexpr wchar_t  kSharedMemoryName[] = L"Local\\NeuralBooster_SharedConfig_v1";
inline constexpr uint32_t kSharedConfigMagic  = 0x4E425354u; // "NBST"
inline constexpr uint32_t kSharedConfigVer    = 2u;

struct alignas(64) SharedConfig {
    uint32_t magic;
    uint32_t version;

    // Etat publie par la DLL injectee
    uint32_t hookAttached;          // 0 ou 1
    uint32_t activeApi;             // GraphicsApi
    uint32_t width;
    uint32_t height;
    uint32_t colorFormat;           // DXGI_FORMAT
    uint32_t depthFormat;           // DXGI_FORMAT
    uint32_t depthCaptured;         // 0 ou 1
    uint32_t depthInvertedZ;        // 0 ou 1
    uint32_t cudaInteropActive;     // 0 ou 1
    uint32_t targetPid;
    uint64_t frameCount;
    double   captureLatencyMs;
    double   avgCaptureLatencyMs;

    // Commandes pilotees par le lanceur / overlay Dear ImGui
    uint32_t engineEnabled;         // 0 ou 1
    uint32_t unloadRequested;       // 0 ou 1
    float    photorealismStrength;  // [0.0f, 1.0f] intensite globale du rendu ameliore
    uint32_t performanceMode;       // PerformanceMode
    uint32_t splitScreenEnabled;    // 0 ou 1
    float    splitScreenPosition;   // [0.0f, 1.0f]
    uint32_t frameGenEnabled;       // 0 ou 1 (Optical Flow Frame Generation x2)
    float    rcasSharpness;         // [0.0f, 1.0f] netteté RCAS upscaling

    // Pipeline de rendu CUDA temps reel (actif sans modele TensorRT externe)
    uint32_t shaderEnhanceEnabled;  // 0 ou 1
    uint32_t toneMapper;            // 0=Neutre, 1=ACES Filmic, 2=AgX Doux
    float    exposureEv;            // [-1.5f, 1.5f]
    float    contrast;              // [0.5f, 1.8f]
    float    vibrance;              // [-1.0f, 1.0f]
    float    bloomStrength;         // [0.0f, 1.0f]
    float    clarityStrength;       // [0.0f, 1.0f]
    float    ssaoStrength;          // [0.0f, 1.0f]
    uint32_t debugView;             // 0=Normal, 1=Z-Buffer Profondeur, 2=Carte SSAO

    // Telemetrie temps reel Modules 2, 3 et 4
    float    fpsRaw;
    float    fpsEffective;
    float    module3LatencyMs;
    float    module4LatencyMs;
    float    moduleEnhanceLatencyMs;
    uint32_t ntcTextureCount;
    float    ntcVramSavingsPct;
};

static_assert(std::is_trivially_copyable_v<SharedConfig>, "SharedConfig doit rester trivially copyable (IPC).");

class SharedConfigMapping {
public:
    SharedConfigMapping() = default;
    ~SharedConfigMapping() { Close(); }

    SharedConfigMapping(const SharedConfigMapping&) = delete;
    SharedConfigMapping& operator=(const SharedConfigMapping&) = delete;

    bool OpenOrCreate(bool initializeDefaults) {
        Close();
        m_handle = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            nullptr,
            PAGE_READWRITE,
            0,
            static_cast<DWORD>(sizeof(SharedConfig)),
            kSharedMemoryName
        );
        if (m_handle == nullptr) {
            return false;
        }

        const bool alreadyExists = (GetLastError() == ERROR_ALREADY_EXISTS);
        m_view = static_cast<SharedConfig*>(MapViewOfFile(
            m_handle,
            FILE_MAP_ALL_ACCESS,
            0,
            0,
            sizeof(SharedConfig)
        ));
        if (m_view == nullptr) {
            CloseHandle(m_handle);
            m_handle = nullptr;
            return false;
        }

        if (!alreadyExists || initializeDefaults || m_view->magic != kSharedConfigMagic || m_view->version != kSharedConfigVer) {
            SharedConfig init{};
            init.magic                = kSharedConfigMagic;
            init.version              = kSharedConfigVer;
            init.engineEnabled        = 1;
            init.photorealismStrength = 0.80f;
            init.performanceMode      = static_cast<uint32_t>(PerformanceMode::Balanced);
            init.splitScreenPosition  = 0.50f;
            init.frameGenEnabled      = 1;
            init.rcasSharpness        = 0.45f;
            init.shaderEnhanceEnabled = 1;
            init.toneMapper           = 1;
            init.exposureEv           = 0.0f;
            init.contrast             = 1.14f;
            init.vibrance             = 0.28f;
            init.bloomStrength        = 0.20f;
            init.clarityStrength      = 0.40f;
            init.ssaoStrength         = 0.65f;
            init.debugView            = 0;
            *m_view = init;
        }
        return true;
    }

    void Close() noexcept {
        if (m_view != nullptr) {
            UnmapViewOfFile(m_view);
            m_view = nullptr;
        }
        if (m_handle != nullptr) {
            CloseHandle(m_handle);
            m_handle = nullptr;
        }
    }

    [[nodiscard]] SharedConfig* Get() noexcept { return m_view; }
    [[nodiscard]] const SharedConfig* Get() const noexcept { return m_view; }
    [[nodiscard]] bool IsOpen() const noexcept { return m_view != nullptr; }

private:
    HANDLE        m_handle = nullptr;
    SharedConfig* m_view   = nullptr;
};

} // namespace neural
