#include "ProfileManager.hpp"

#include "Logger.hpp"

#include <algorithm>
#include <format>
#include <fstream>
#include <sstream>

namespace neural::overlay {

EngineProfile ProfileManager::MakePreset(PerformanceMode mode) noexcept {
    EngineProfile p{};
    p.engineEnabled   = true;
    p.performanceMode = mode;
    switch (mode) {
        case PerformanceMode::Quality:
            p.photorealismStrength = 0.90f;
            p.frameGenEnabled      = true;
            p.rcasSharpness        = 0.30f;
            break;
        case PerformanceMode::Balanced:
            p.photorealismStrength = 0.75f;
            p.frameGenEnabled      = true;
            p.rcasSharpness        = 0.40f;
            break;
        case PerformanceMode::UltraFps:
            p.photorealismStrength = 0.55f;
            p.frameGenEnabled      = true;
            p.rcasSharpness        = 0.55f;
            break;
    }
    return p;
}

void ProfileManager::ApplyToConfig(const EngineProfile& profile, SharedConfig& cfg) noexcept {
    cfg.engineEnabled        = profile.engineEnabled ? 1u : 0u;
    cfg.photorealismStrength = std::clamp(profile.photorealismStrength, 0.0f, 1.0f);
    cfg.performanceMode      = static_cast<uint32_t>(profile.performanceMode);
    cfg.splitScreenEnabled   = profile.splitScreenEnabled ? 1u : 0u;
    cfg.splitScreenPosition  = std::clamp(profile.splitScreenPosition, 0.0f, 1.0f);
    cfg.frameGenEnabled      = profile.frameGenEnabled ? 1u : 0u;
    cfg.rcasSharpness        = std::clamp(profile.rcasSharpness, 0.0f, 1.0f);
}

EngineProfile ProfileManager::ReadFromConfig(const SharedConfig& cfg) noexcept {
    EngineProfile p{};
    p.engineEnabled        = cfg.engineEnabled != 0;
    p.photorealismStrength = std::clamp(cfg.photorealismStrength, 0.0f, 1.0f);
    p.performanceMode      = static_cast<PerformanceMode>(std::min<uint32_t>(cfg.performanceMode, 2u));
    p.splitScreenEnabled   = cfg.splitScreenEnabled != 0;
    p.splitScreenPosition  = std::clamp(cfg.splitScreenPosition, 0.0f, 1.0f);
    p.frameGenEnabled      = cfg.frameGenEnabled != 0;
    p.rcasSharpness        = std::clamp(cfg.rcasSharpness, 0.0f, 1.0f);
    return p;
}

bool ProfileManager::SaveToFile(const EngineProfile& profile, const std::filesystem::path& path) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path, std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        NB_LOG_ERROR(std::format("ProfileManager : impossible d'ecrire '{}'.", path.string()));
        return false;
    }

    file << "[NeuralBooster]\n";
    file << "engineEnabled=" << (profile.engineEnabled ? 1 : 0) << "\n";
    file << "photorealismStrength=" << std::clamp(profile.photorealismStrength, 0.0f, 1.0f) << "\n";
    file << "performanceMode=" << static_cast<uint32_t>(profile.performanceMode) << "\n";
    file << "splitScreenEnabled=" << (profile.splitScreenEnabled ? 1 : 0) << "\n";
    file << "splitScreenPosition=" << std::clamp(profile.splitScreenPosition, 0.0f, 1.0f) << "\n";
    file << "frameGenEnabled=" << (profile.frameGenEnabled ? 1 : 0) << "\n";
    file << "rcasSharpness=" << std::clamp(profile.rcasSharpness, 0.0f, 1.0f) << "\n";
    file.flush();
    NB_LOG_INFO(std::format("Profil sauvegarde : {}", path.string()));
    return true;
}

bool ProfileManager::LoadFromFile(const std::filesystem::path& path, EngineProfile& outProfile) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return false;
    }

    EngineProfile p = outProfile;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '[' || line[0] == '#' || line[0] == ';') {
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);
        try {
            if (key == "engineEnabled")             p.engineEnabled        = (std::stoi(val) != 0);
            else if (key == "photorealismStrength") p.photorealismStrength = std::clamp(std::stof(val), 0.0f, 1.0f);
            else if (key == "performanceMode")      p.performanceMode      = static_cast<PerformanceMode>(std::min<uint32_t>(static_cast<uint32_t>(std::stoul(val)), 2u));
            else if (key == "splitScreenEnabled")   p.splitScreenEnabled   = (std::stoi(val) != 0);
            else if (key == "splitScreenPosition")  p.splitScreenPosition  = std::clamp(std::stof(val), 0.0f, 1.0f);
            else if (key == "frameGenEnabled")      p.frameGenEnabled      = (std::stoi(val) != 0);
            else if (key == "rcasSharpness")        p.rcasSharpness        = std::clamp(std::stof(val), 0.0f, 1.0f);
        } catch (...) {
            NB_LOG_WARN(std::format("Profil : valeur invalide pour cle '{}'='{}'.", key, val));
        }
    }

    outProfile = p;
    NB_LOG_INFO(std::format("Profil charge : {}", path.string()));
    return true;
}

} // namespace neural::overlay
