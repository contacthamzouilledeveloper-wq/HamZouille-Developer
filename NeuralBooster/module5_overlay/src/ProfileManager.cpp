#include "ProfileManager.hpp"

#include "Logger.hpp"

#include <algorithm>
#include <format>
#include <fstream>
#include <sstream>

namespace neural::overlay {

EngineProfile ProfileManager::MakePreset(PerformanceMode mode) noexcept {
    EngineProfile p{};
    p.engineEnabled        = true;
    p.shaderEnhanceEnabled = true;
    p.performanceMode      = mode;
    p.debugView            = 0u;
    switch (mode) {
        case PerformanceMode::Quality:
            p.photorealismStrength = 0.92f;
            p.frameGenEnabled      = true;
            p.rcasSharpness        = 0.38f;
            p.toneMapper           = 1u; // ACES Filmic
            p.exposureEv           = 0.05f;
            p.contrast             = 1.18f;
            p.vibrance             = 0.32f;
            p.bloomStrength        = 0.24f;
            p.clarityStrength      = 0.48f;
            p.ssaoStrength         = 0.78f;
            break;
        case PerformanceMode::Balanced:
            p.photorealismStrength = 0.80f;
            p.frameGenEnabled      = true;
            p.rcasSharpness        = 0.45f;
            p.toneMapper           = 1u; // ACES Filmic
            p.exposureEv           = 0.0f;
            p.contrast             = 1.14f;
            p.vibrance             = 0.28f;
            p.bloomStrength        = 0.20f;
            p.clarityStrength      = 0.40f;
            p.ssaoStrength         = 0.65f;
            break;
        case PerformanceMode::UltraFps:
            p.photorealismStrength = 0.65f;
            p.frameGenEnabled      = true;
            p.rcasSharpness        = 0.58f;
            p.toneMapper           = 2u; // AgX Doux
            p.exposureEv           = 0.0f;
            p.contrast             = 1.10f;
            p.vibrance             = 0.22f;
            p.bloomStrength        = 0.0f; // coupe le bloom pour un cout GPU minimal
            p.clarityStrength      = 0.28f;
            p.ssaoStrength         = 0.0f; // coupe le SSAO pour un cout GPU minimal
            break;
    }
    return p;
}

void ProfileManager::ApplyToConfig(const EngineProfile& profile, SharedConfig& cfg) noexcept {
    cfg.engineEnabled        = profile.engineEnabled ? 1u : 0u;
    cfg.photorealismStrength = std::clamp(profile.photorealismStrength, 0.0f, 1.0f);
    cfg.performanceMode      = static_cast<uint32_t>(std::min<uint32_t>(static_cast<uint32_t>(profile.performanceMode), 2u));
    cfg.splitScreenEnabled   = profile.splitScreenEnabled ? 1u : 0u;
    cfg.splitScreenPosition  = std::clamp(profile.splitScreenPosition, 0.05f, 0.95f);
    cfg.frameGenEnabled      = profile.frameGenEnabled ? 1u : 0u;
    cfg.rcasSharpness        = std::clamp(profile.rcasSharpness, 0.0f, 1.0f);
    cfg.shaderEnhanceEnabled = profile.shaderEnhanceEnabled ? 1u : 0u;
    cfg.toneMapper           = std::min<uint32_t>(profile.toneMapper, 2u);
    cfg.exposureEv           = std::clamp(profile.exposureEv, -1.5f, 1.5f);
    cfg.contrast             = std::clamp(profile.contrast, 0.5f, 1.8f);
    cfg.vibrance             = std::clamp(profile.vibrance, -1.0f, 1.0f);
    cfg.bloomStrength        = std::clamp(profile.bloomStrength, 0.0f, 1.0f);
    cfg.clarityStrength      = std::clamp(profile.clarityStrength, 0.0f, 1.0f);
    cfg.ssaoStrength         = std::clamp(profile.ssaoStrength, 0.0f, 1.0f);
    cfg.debugView            = std::min<uint32_t>(profile.debugView, 2u);
}

EngineProfile ProfileManager::ReadFromConfig(const SharedConfig& cfg) noexcept {
    EngineProfile p{};
    p.engineEnabled        = cfg.engineEnabled != 0;
    p.photorealismStrength = std::clamp(cfg.photorealismStrength, 0.0f, 1.0f);
    p.performanceMode      = static_cast<PerformanceMode>(std::min<uint32_t>(cfg.performanceMode, 2u));
    p.splitScreenEnabled   = cfg.splitScreenEnabled != 0;
    p.splitScreenPosition  = std::clamp(cfg.splitScreenPosition, 0.05f, 0.95f);
    p.frameGenEnabled      = cfg.frameGenEnabled != 0;
    p.rcasSharpness        = std::clamp(cfg.rcasSharpness, 0.0f, 1.0f);
    p.shaderEnhanceEnabled = cfg.shaderEnhanceEnabled != 0;
    p.toneMapper           = std::min<uint32_t>(cfg.toneMapper, 2u);
    p.exposureEv           = std::clamp(cfg.exposureEv, -1.5f, 1.5f);
    p.contrast             = std::clamp(cfg.contrast, 0.5f, 1.8f);
    p.vibrance             = std::clamp(cfg.vibrance, -1.0f, 1.0f);
    p.bloomStrength        = std::clamp(cfg.bloomStrength, 0.0f, 1.0f);
    p.clarityStrength      = std::clamp(cfg.clarityStrength, 0.0f, 1.0f);
    p.ssaoStrength         = std::clamp(cfg.ssaoStrength, 0.0f, 1.0f);
    p.debugView            = std::min<uint32_t>(cfg.debugView, 2u);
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
    file << "splitScreenPosition=" << std::clamp(profile.splitScreenPosition, 0.05f, 0.95f) << "\n";
    file << "frameGenEnabled=" << (profile.frameGenEnabled ? 1 : 0) << "\n";
    file << "rcasSharpness=" << std::clamp(profile.rcasSharpness, 0.0f, 1.0f) << "\n";
    file << "shaderEnhanceEnabled=" << (profile.shaderEnhanceEnabled ? 1 : 0) << "\n";
    file << "toneMapper=" << std::min<uint32_t>(profile.toneMapper, 2u) << "\n";
    file << "exposureEv=" << std::clamp(profile.exposureEv, -1.5f, 1.5f) << "\n";
    file << "contrast=" << std::clamp(profile.contrast, 0.5f, 1.8f) << "\n";
    file << "vibrance=" << std::clamp(profile.vibrance, -1.0f, 1.0f) << "\n";
    file << "bloomStrength=" << std::clamp(profile.bloomStrength, 0.0f, 1.0f) << "\n";
    file << "clarityStrength=" << std::clamp(profile.clarityStrength, 0.0f, 1.0f) << "\n";
    file << "ssaoStrength=" << std::clamp(profile.ssaoStrength, 0.0f, 1.0f) << "\n";
    file << "debugView=" << std::min<uint32_t>(profile.debugView, 2u) << "\n";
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
            else if (key == "splitScreenPosition")  p.splitScreenPosition  = std::clamp(std::stof(val), 0.05f, 0.95f);
            else if (key == "frameGenEnabled")      p.frameGenEnabled      = (std::stoi(val) != 0);
            else if (key == "rcasSharpness")        p.rcasSharpness        = std::clamp(std::stof(val), 0.0f, 1.0f);
            else if (key == "shaderEnhanceEnabled") p.shaderEnhanceEnabled = (std::stoi(val) != 0);
            else if (key == "toneMapper")           p.toneMapper           = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(val)), 2u);
            else if (key == "exposureEv")           p.exposureEv           = std::clamp(std::stof(val), -1.5f, 1.5f);
            else if (key == "contrast")             p.contrast             = std::clamp(std::stof(val), 0.5f, 1.8f);
            else if (key == "vibrance")             p.vibrance             = std::clamp(std::stof(val), -1.0f, 1.0f);
            else if (key == "bloomStrength")        p.bloomStrength        = std::clamp(std::stof(val), 0.0f, 1.0f);
            else if (key == "clarityStrength")      p.clarityStrength      = std::clamp(std::stof(val), 0.0f, 1.0f);
            else if (key == "ssaoStrength")         p.ssaoStrength         = std::clamp(std::stof(val), 0.0f, 1.0f);
            else if (key == "debugView")            p.debugView            = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(val)), 2u);
        } catch (...) {
            NB_LOG_WARN(std::format("Profil : valeur invalide pour cle '{}'='{}'.", key, val));
        }
    }

    outProfile = p;
    NB_LOG_INFO(std::format("Profil charge : {}", path.string()));
    return true;
}

} // namespace neural::overlay
