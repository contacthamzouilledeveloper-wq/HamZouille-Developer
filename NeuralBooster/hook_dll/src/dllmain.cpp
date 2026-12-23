#include "DxgiHooks.hpp"
#include "EngineContext.hpp"
#include "Logger.hpp"

#include <Windows.h>

namespace {

DWORD WINAPI InitWorkerThread(LPVOID lpParam) {
    HMODULE selfModule = static_cast<HMODULE>(lpParam);

    if (!neural::hook::EngineContext::Instance().Initialize(selfModule)) {
        FreeLibraryAndExitThread(selfModule, 1);
    }

    if (!neural::hook::DxgiHooks::Install()) {
        neural::hook::EngineContext::Instance().Shutdown();
        neural::Logger::Instance().Shutdown();
        FreeLibraryAndExitThread(selfModule, 2);
    }

    // Boucle legere de surveillance pour dechargement propre demande par le lanceur
    while (!neural::hook::EngineContext::Instance().IsUnloadRequested()) {
        Sleep(200);
    }

    neural::hook::DxgiHooks::Remove();
    Sleep(100); // Laisse les appels Present/ExecuteCommandLists en vol se terminer
    neural::hook::EngineContext::Instance().Shutdown();
    neural::Logger::Instance().Shutdown();

    FreeLibraryAndExitThread(selfModule, 0);
}

} // namespace

BOOL APIENTRY DllMain(HMODULE hModule, DWORD ulReasonForCall, LPVOID) {
    if (ulReasonForCall == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hModule);
        HANDLE hThread = CreateThread(nullptr, 0, InitWorkerThread, hModule, 0, nullptr);
        if (hThread != nullptr) {
            CloseHandle(hThread);
        }
    }
    return TRUE;
}
