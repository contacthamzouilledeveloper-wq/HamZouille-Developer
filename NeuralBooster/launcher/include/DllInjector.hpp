#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace neural::launcher {

struct InjectionResult {
    bool        success      = false;
    uint32_t    win32Error   = 0;
    std::string message;
};

class DllInjector {
public:
    [[nodiscard]] static bool EnableDebugPrivilege();
    [[nodiscard]] static InjectionResult InjectDll(uint32_t targetPid, const std::filesystem::path& dllPath);
};

} // namespace neural::launcher
