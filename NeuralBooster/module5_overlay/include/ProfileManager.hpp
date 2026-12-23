#pragma once

#include "CommonTypes.hpp"
#include "SharedConfig.hpp"

#include <filesystem>
#include <string>

namespace neural::overlay {

struct EngineProfile {
    bool            engineEnabled        = true;
    float           photorealismStrength = 0.80f;
    PerformanceMode performanceMode      = PerformanceMode::Balanced;
    bool            splitScreenEnabled   = false;
    float           splitScreenPosition  = 0.50f;
    bool            frameGenEnabled      = true;
    float           rcasSharpness        = 0.45f;

    // Reglages reels du pipeline GPU CUDA
    bool            shaderEnhanceEnabled = true;
    uint32_t        toneMapper           = 1u;    // 0=Neutre, 1=ACES Filmic, 2=AgX Doux
    float           exposureEv           = 0.0f;
    float           contrast             = 1.14f;
    float           vibrance             = 0.28f;
    float           bloomStrength        = 0.20f;
    float           clarityStrength      = 0.40f;
    float           ssaoStrength         = 0.65f;
    uint32_t        debugView            = 0u;
};

class ProfileManager {
public:
    static EngineProfile MakePreset(PerformanceMode mode) noexcept;
    static void ApplyToConfig(const EngineProfile& profile, SharedConfig& cfg) noexcept;
    static EngineProfile ReadFromConfig(const SharedConfig& cfg) noexcept;

    static bool SaveToFile(const EngineProfile& profile, const std::filesystem::path& path);
    static bool LoadFromFile(const std::filesystem::path& path, EngineProfile& outProfile);
};

} // namespace neural::overlay
