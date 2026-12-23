#include "DllInjector.hpp"

#include "ErrorUtils.hpp"
#include "Logger.hpp"
#include "ProcessManager.hpp"

#include <Windows.h>
#include <format>

namespace neural::launcher {

namespace {

struct HandleGuard {
    HANDLE handle = nullptr;
    explicit HandleGuard(HANDLE h) noexcept : handle(h) {}
    ~HandleGuard() {
        if (handle != nullptr && handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
        }
    }
    HandleGuard(const HandleGuard&) = delete;
    HandleGuard& operator=(const HandleGuard&) = delete;
};

struct RemoteMemoryGuard {
    HANDLE process = nullptr;
    void*  address = nullptr;
    RemoteMemoryGuard(HANDLE p, void* addr) noexcept : process(p), address(addr) {}
    ~RemoteMemoryGuard() {
        if (process != nullptr && address != nullptr) {
            VirtualFreeEx(process, address, 0, MEM_RELEASE);
        }
    }
    RemoteMemoryGuard(const RemoteMemoryGuard&) = delete;
    RemoteMemoryGuard& operator=(const RemoteMemoryGuard&) = delete;
};

} // namespace

bool DllInjector::EnableDebugPrivilege() {
    HANDLE rawToken = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &rawToken)) {
        return false;
    }
    HandleGuard token(rawToken);

    LUID luid{};
    if (!LookupPrivilegeValueW(nullptr, SE_DEBUG_NAME, &luid)) {
        return false;
    }

    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount           = 1;
    tp.Privileges[0].Luid       = luid;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;

    if (!AdjustTokenPrivileges(token.handle, FALSE, &tp, sizeof(tp), nullptr, nullptr)) {
        return false;
    }
    return GetLastError() == ERROR_SUCCESS;
}

InjectionResult DllInjector::InjectDll(uint32_t targetPid, const std::filesystem::path& dllPath) {
    InjectionResult res{};

    std::error_code ec;
    const std::filesystem::path canonicalDll = std::filesystem::canonical(dllPath, ec);
    if (ec || !std::filesystem::is_regular_file(canonicalDll)) {
        res.win32Error = ERROR_FILE_NOT_FOUND;
        res.message    = std::format("DLL introuvable : {}", dllPath.string());
        NB_LOG_ERROR(res.message);
        return res;
    }

    const std::wstring dllWide     = canonicalDll.wstring();
    const std::wstring dllFileName = canonicalDll.filename().wstring();

    if (ProcessManager::IsModuleLoaded(targetPid, dllFileName)) {
        res.success = true;
        res.message = std::format("La DLL '{}' est deja chargee dans le PID {}.", ProcessManager::WideToUtf8(dllFileName), targetPid);
        NB_LOG_WARN(res.message);
        return res;
    }

    const DWORD access =
        PROCESS_CREATE_THREAD |
        PROCESS_QUERY_INFORMATION |
        PROCESS_QUERY_LIMITED_INFORMATION |
        PROCESS_VM_OPERATION |
        PROCESS_VM_WRITE |
        PROCESS_VM_READ;

    HandleGuard process(OpenProcess(access, FALSE, targetPid));
    if (process.handle == nullptr) {
        res.win32Error = GetLastError();
        res.message    = std::format("OpenProcess({}) echoue : {}", targetPid, FormatWin32Error(res.win32Error));
        NB_LOG_ERROR(res.message);
        return res;
    }

    if (!ProcessManager::IsProcess64Bit(process.handle)) {
        res.win32Error = ERROR_BAD_EXE_FORMAT;
        res.message    = std::format("Le processus PID {} est 32 bits (x86). Seuls les jeux x64 sont supportes.", targetPid);
        NB_LOG_ERROR(res.message);
        return res;
    }

    const size_t bytesToWrite = (dllWide.size() + 1) * sizeof(wchar_t);
    void* remotePath = VirtualAllocEx(process.handle, nullptr, bytesToWrite, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (remotePath == nullptr) {
        res.win32Error = GetLastError();
        res.message    = std::format("VirtualAllocEx echoue : {}", FormatWin32Error(res.win32Error));
        NB_LOG_ERROR(res.message);
        return res;
    }
    RemoteMemoryGuard memGuard(process.handle, remotePath);

    SIZE_T bytesWritten = 0;
    if (!WriteProcessMemory(process.handle, remotePath, dllWide.c_str(), bytesToWrite, &bytesWritten) ||
        bytesWritten != bytesToWrite) {
        res.win32Error = GetLastError();
        res.message    = std::format("WriteProcessMemory echoue : {}", FormatWin32Error(res.win32Error));
        NB_LOG_ERROR(res.message);
        return res;
    }

    HMODULE kernel32 = GetModuleHandleW(L"kernel32.dll");
    if (kernel32 == nullptr) {
        res.win32Error = GetLastError();
        res.message    = std::format("GetModuleHandleW(kernel32.dll) echoue : {}", FormatWin32Error(res.win32Error));
        NB_LOG_ERROR(res.message);
        return res;
    }

    FARPROC loadLibraryAddr = GetProcAddress(kernel32, "LoadLibraryW");
    if (loadLibraryAddr == nullptr) {
        res.win32Error = GetLastError();
        res.message    = std::format("GetProcAddress(LoadLibraryW) echoue : {}", FormatWin32Error(res.win32Error));
        NB_LOG_ERROR(res.message);
        return res;
    }

    HandleGuard remoteThread(CreateRemoteThread(
        process.handle,
        nullptr,
        0,
        reinterpret_cast<LPTHREAD_START_ROUTINE>(loadLibraryAddr),
        remotePath,
        0,
        nullptr
    ));
    if (remoteThread.handle == nullptr) {
        res.win32Error = GetLastError();
        res.message    = std::format("CreateRemoteThread echoue : {}", FormatWin32Error(res.win32Error));
        NB_LOG_ERROR(res.message);
        return res;
    }

    const DWORD waitResult = WaitForSingleObject(remoteThread.handle, 15000);
    if (waitResult != WAIT_OBJECT_0) {
        res.win32Error = (waitResult == WAIT_TIMEOUT) ? WAIT_TIMEOUT : GetLastError();
        res.message    = std::format("Attente du thread distant LoadLibraryW echouee : {}", FormatWin32Error(res.win32Error));
        NB_LOG_ERROR(res.message);
        return res;
    }

    // Verification fiable 64 bits via snapshot des modules (evite la troncature 32 bits de GetExitCodeThread)
    if (!ProcessManager::IsModuleLoaded(targetPid, dllFileName)) {
        res.win32Error = ERROR_MOD_NOT_FOUND;
        res.message    = "LoadLibraryW s'est termine mais la DLL n'est pas presente dans le processus cible (dependance manquante ou DllMain a retourne FALSE).";
        NB_LOG_ERROR(res.message);
        return res;
    }

    res.success = true;
    res.message = std::format("Injection reussie de '{}' dans PID {}.", ProcessManager::WideToUtf8(dllFileName), targetPid);
    NB_LOG_INFO(res.message);
    return res;
}

} // namespace neural::launcher
