#pragma once

#include "CommonTypes.hpp"

#include <Windows.h>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace neural::launcher {

struct ProcessInfo {
    uint32_t     pid          = 0;
    std::wstring name;
    std::wstring fullPath;
    GraphicsApi  detectedApi  = GraphicsApi::Unknown;
    bool         hasDxgi      = false;
    bool         is64Bit      = false;
    bool         accessible   = false;
};

class ProcessManager {
public:
    [[nodiscard]] static std::vector<ProcessInfo> EnumerateGraphicsProcesses(bool includeAll64Bit = false);
    [[nodiscard]] static std::optional<ProcessInfo> FindByName(const std::wstring& exeName);
    [[nodiscard]] static std::optional<ProcessInfo> QueryProcess(uint32_t pid);
    [[nodiscard]] static bool IsProcess64Bit(HANDLE hProcess);
    [[nodiscard]] static bool IsModuleLoaded(uint32_t pid, const std::wstring& moduleFileName);
    [[nodiscard]] static std::string WideToUtf8(const std::wstring& wide);
};

} // namespace neural::launcher
