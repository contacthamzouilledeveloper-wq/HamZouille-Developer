#pragma once

#include "CommonTypes.hpp"
#include "SharedConfig.hpp"

#include <filesystem>
#include <string>

namespace neural::overlay {

struct EngineProfile {
    bool            engineEnabled        = true;
    float           photorealismStrength = 0.75f;
    PerformanceMode performanceMode      = PerformanceMode::Balanced;
    bool            splitScreenEnabled   = false;
    float           splitScreenPosition  = 0.50f;
    bool            frameGenEnabled      = true;
    float           rcasSharpness        = 0.35f;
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
