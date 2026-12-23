#include "ProcessManager.hpp"

#include <TlHelp32.h>
#include <algorithm>
#include <cwctype>

namespace neural::launcher {

namespace {

using PFN_IsWow64Process2 = BOOL(WINAPI*)(HANDLE, USHORT*, USHORT*);

std::wstring ToLower(std::wstring str) {
    std::transform(str.begin(), str.end(), str.begin(), [](wchar_t c) {
        return static_cast<wchar_t>(std::towlower(c));
    });
    return str;
}

bool EndsWithInsensitive(const std::wstring& value, const std::wstring& suffix) {
    if (value.size() < suffix.size()) {
        return false;
    }
    return ToLower(value.substr(value.size() - suffix.size())) == ToLower(suffix);
}

void InspectLoadedGraphicsModules(uint32_t pid, ProcessInfo& info) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
    if (snap == INVALID_HANDLE_VALUE) {
        return;
    }

    bool hasD3D11  = false;
    bool hasD3D12  = false;
    bool hasVulkan = false;

    MODULEENTRY32W me{};
    me.dwSize = sizeof(me);
    if (Module32FirstW(snap, &me)) {
        do {
            const std::wstring modName = ToLower(me.szModule);
            if (modName == L"dxgi.dll") {
                info.hasDxgi = true;
            } else if (modName == L"d3d12.dll" || modName == L"d3d12core.dll") {
                hasD3D12 = true;
            } else if (modName == L"d3d11.dll") {
                hasD3D11 = true;
            } else if (modName == L"vulkan-1.dll") {
                hasVulkan = true;
            }
        } while (Module32NextW(snap, &me));
    }

    CloseHandle(snap);

    if (hasD3D12) {
        info.detectedApi = GraphicsApi::DX12;
    } else if (hasD3D11) {
        info.detectedApi = GraphicsApi::DX11;
    } else if (hasVulkan) {
        info.detectedApi = GraphicsApi::Vulkan;
    }
}

} // namespace

std::string ProcessManager::WideToUtf8(const std::wstring& wide) {
    if (wide.empty()) {
        return {};
    }
    const int size = WideCharToMultiByte(
        CP_UTF8, 0,
        wide.data(), static_cast<int>(wide.size()),
        nullptr, 0, nullptr, nullptr
    );
    if (size <= 0) {
        return {};
    }
    std::string out(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(
        CP_UTF8, 0,
        wide.data(), static_cast<int>(wide.size()),
        out.data(), size, nullptr, nullptr
    );
    return out;
}

bool ProcessManager::IsProcess64Bit(HANDLE hProcess) {
    static const auto s_isWow64Process2 = reinterpret_cast<PFN_IsWow64Process2>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "IsWow64Process2")
    );

    if (s_isWow64Process2 != nullptr) {
        USHORT processMachine = IMAGE_FILE_MACHINE_UNKNOWN;
        USHORT nativeMachine  = IMAGE_FILE_MACHINE_UNKNOWN;
        if (s_isWow64Process2(hProcess, &processMachine, &nativeMachine)) {
            if (processMachine == IMAGE_FILE_MACHINE_UNKNOWN) {
                return (nativeMachine == IMAGE_FILE_MACHINE_AMD64 || nativeMachine == IMAGE_FILE_MACHINE_ARM64);
            }
            return false;
        }
    }

    BOOL isWow64 = FALSE;
    if (IsWow64Process(hProcess, &isWow64)) {
        return !isWow64;
    }
    return false;
}

std::optional<ProcessInfo> ProcessManager::QueryProcess(uint32_t pid) {
    if (pid == 0 || pid == GetCurrentProcessId()) {
        return std::nullopt;
    }

    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        return std::nullopt;
    }

    std::optional<ProcessInfo> result;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    if (Process32FirstW(snap, &pe)) {
        do {
            if (pe.th32ProcessID == pid) {
                ProcessInfo info{};
                info.pid  = pid;
                info.name = pe.szExeFile;

                HANDLE hProc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
                if (hProc != nullptr) {
                    info.accessible = true;
                    info.is64Bit    = IsProcess64Bit(hProc);

                    wchar_t pathBuf[MAX_PATH * 4]{};
                    DWORD pathLen = static_cast<DWORD>(std::size(pathBuf));
                    if (QueryFullProcessImageNameW(hProc, 0, pathBuf, &pathLen)) {
                        info.fullPath.assign(pathBuf, pathLen);
                    }
                    CloseHandle(hProc);
                }

                if (info.is64Bit) {
                    InspectLoadedGraphicsModules(pid, info);
                }
                result = std::move(info);
                break;
            }
        } while (Process32NextW(snap, &pe));
    }

    CloseHandle(snap);
    return result;
}

std::vector<ProcessInfo> ProcessManager::EnumerateGraphicsProcesses(bool includeAll64Bit) {
    std::vector<ProcessInfo> list;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        return list;
    }

    const DWORD selfPid = GetCurrentProcessId();
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    if (Process32FirstW(snap, &pe)) {
        do {
            if (pe.th32ProcessID <= 4 || pe.th32ProcessID == selfPid) {
                continue;
            }

            HANDLE hProc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pe.th32ProcessID);
            if (hProc == nullptr) {
                continue;
            }

            const bool is64 = IsProcess64Bit(hProc);
            if (!is64) {
                CloseHandle(hProc);
                continue;
            }

            ProcessInfo info{};
            info.pid        = pe.th32ProcessID;
            info.name       = pe.szExeFile;
            info.is64Bit    = true;
            info.accessible = true;

            wchar_t pathBuf[MAX_PATH * 4]{};
            DWORD pathLen = static_cast<DWORD>(std::size(pathBuf));
            if (QueryFullProcessImageNameW(hProc, 0, pathBuf, &pathLen)) {
                info.fullPath.assign(pathBuf, pathLen);
            }
            CloseHandle(hProc);

            InspectLoadedGraphicsModules(info.pid, info);

            if (includeAll64Bit || info.detectedApi != GraphicsApi::Unknown) {
                list.push_back(std::move(info));
            }
        } while (Process32NextW(snap, &pe));
    }

    CloseHandle(snap);

    std::sort(list.begin(), list.end(), [](const ProcessInfo& a, const ProcessInfo& b) {
        const bool aGfx = (a.detectedApi != GraphicsApi::Unknown);
        const bool bGfx = (b.detectedApi != GraphicsApi::Unknown);
        if (aGfx != bGfx) {
            return aGfx > bGfx;
        }
        return ToLower(a.name) < ToLower(b.name);
    });
    return list;
}

std::optional<ProcessInfo> ProcessManager::FindByName(const std::wstring& exeName) {
    const std::wstring needle = ToLower(exeName);
    const auto processes = EnumerateGraphicsProcesses(true);
    for (const auto& proc : processes) {
        if (ToLower(proc.name) == needle || EndsWithInsensitive(proc.fullPath, needle)) {
            return proc;
        }
    }
    return std::nullopt;
}

bool ProcessManager::IsModuleLoaded(uint32_t pid, const std::wstring& moduleFileName) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
    if (snap == INVALID_HANDLE_VALUE) {
        return false;
    }

    const std::wstring targetLower = ToLower(moduleFileName);
    bool found = false;
    MODULEENTRY32W me{};
    me.dwSize = sizeof(me);
    if (Module32FirstW(snap, &me)) {
        do {
            if (ToLower(me.szModule) == targetLower || EndsWithInsensitive(me.szExePath, targetLower)) {
                found = true;
                break;
            }
        } while (Module32NextW(snap, &me));
    }

    CloseHandle(snap);
    return found;
}

} // namespace neural::launcher
