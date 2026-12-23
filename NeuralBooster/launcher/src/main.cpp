#include "CommonTypes.hpp"
#include "DllInjector.hpp"
#include "Logger.hpp"
#include "ProcessManager.hpp"
#include "SharedConfig.hpp"

#include <Windows.h>
#include <chrono>
#include <conio.h>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <thread>

namespace {

using namespace neural;
using namespace neural::launcher;

std::filesystem::path GetExecutableDirectory() {
    wchar_t buf[MAX_PATH * 4]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
    if (len == 0) {
        return std::filesystem::current_path();
    }
    return std::filesystem::path(buf, buf + len).parent_path();
}

void PrintBanner() {
    std::cout << "====================================================================\n";
    std::cout << "  NeuralBooster Launcher v1.0 (Module 1: DX11/DX12 + CUDA Interop)\n";
    std::cout << "====================================================================\n\n";
}

void PrintUsage() {
    std::cout << "Usage:\n"
              << "  NeuralBoosterLauncher.exe                       (Mode interactif)\n"
              << "  NeuralBoosterLauncher.exe --pid <PID>           [--dll <chemin>]\n"
              << "  NeuralBoosterLauncher.exe --process <jeu.exe>   [--wait] [--dll <chemin>]\n"
              << "  NeuralBoosterLauncher.exe --list                (Liste les processus 3D x64)\n";
}

std::filesystem::path ResolveDefaultDllPath() {
    return GetExecutableDirectory() / L"NeuralBoosterHook.dll";
}

uint32_t PromptSelectProcess() {
    const auto procs = ProcessManager::EnumerateGraphicsProcesses(false);
    if (procs.empty()) {
        std::cout << "[INFO] Aucun processus x64 avec D3D11/D3D12/Vulkan detecte.\n";
        std::cout << "Entrez manuellement un PID cible (0 pour quitter) : ";
        uint32_t pid = 0;
        std::cin >> pid;
        return pid;
    }

    std::cout << "Processus graphiques x64 detectes :\n";
    std::cout << "--------------------------------------------------------------------\n";
    std::cout << "  Idx |   PID   | API        | Executable\n";
    std::cout << "--------------------------------------------------------------------\n";
    for (size_t i = 0; i < procs.size(); ++i) {
        std::cout << std::format(
            "  [{:2}] | {:7} | {:10} | {}\n",
            i,
            procs[i].pid,
            GraphicsApiToString(procs[i].detectedApi),
            ProcessManager::WideToUtf8(procs[i].name)
        );
    }
    std::cout << "--------------------------------------------------------------------\n";
    std::cout << "Selectionnez un index (ou tapez 'p <PID>' / 'q' pour quitter) : ";

    std::string input;
    if (!(std::cin >> input) || input == "q" || input == "Q") {
        return 0;
    }
    if (input == "p" || input == "P") {
        uint32_t manualPid = 0;
        std::cin >> manualPid;
        return manualPid;
    }

    try {
        const size_t idx = std::stoul(input);
        if (idx < procs.size()) {
            return procs[idx].pid;
        }
    } catch (...) {
    }
    std::cout << "[ERREUR] Selection invalide.\n";
    return 0;
}

void MonitorSharedState(SharedConfigMapping& ipc, uint32_t targetPid) {
    std::cout << "\n[MONITOR] Connecte a l'IPC. Commandes: [E] Toggle Moteur | [U] Decharger DLL | [Q] Quitter\n\n";

    uint64_t lastFrame = 0;
    bool running = true;
    while (running) {
        if (_kbhit()) {
            const int ch = _getch();
            if (ch == 'q' || ch == 'Q') {
                running = false;
                break;
            }
            if ((ch == 'e' || ch == 'E') && ipc.IsOpen()) {
                ipc.Get()->engineEnabled = ipc.Get()->engineEnabled ? 0u : 1u;
                std::cout << "\n[CMD] Capture/Pipeline = " << (ipc.Get()->engineEnabled ? "ACTIF" : "PAUSE") << "\n";
            }
            if ((ch == 'u' || ch == 'U') && ipc.IsOpen()) {
                ipc.Get()->unloadRequested = 1u;
                std::cout << "\n[CMD] Demande de dechargement propre envoyee a la DLL.\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                running = false;
                break;
            }
        }

        // Verification si le jeu tourne toujours
        HANDLE hCheck = OpenProcess(SYNCHRONIZE, FALSE, targetPid);
        if (hCheck == nullptr) {
            std::cout << "\n[INFO] Le processus cible n'est plus accessible / ferme.\n";
            break;
        }
        const DWORD exitWait = WaitForSingleObject(hCheck, 0);
        CloseHandle(hCheck);
        if (exitWait == WAIT_OBJECT_0) {
            std::cout << "\n[INFO] Le processus cible s'est ferme.\n";
            break;
        }

        if (ipc.IsOpen()) {
            const SharedConfig* cfg = ipc.Get();
            if (cfg->frameCount != lastFrame) {
                lastFrame = cfg->frameCount;
                std::cout << std::format(
                    "\r[LIVE] API:{:<10} | {}x{} | Color:{:<20} | Depth:{:<18} ({}) | CUDA:{} | Lat:{:.2f}ms (moy {:.2f}ms) | Frame:{}   ",
                    GraphicsApiToString(static_cast<GraphicsApi>(cfg->activeApi)),
                    cfg->width,
                    cfg->height,
                    DxgiFormatToString(static_cast<DXGI_FORMAT>(cfg->colorFormat)),
                    cfg->depthCaptured ? DxgiFormatToString(static_cast<DXGI_FORMAT>(cfg->depthFormat)) : "AUCUN",
                    cfg->depthInvertedZ ? "RevZ" : "StdZ",
                    cfg->cudaInteropActive ? "OK" : "OFF",
                    cfg->captureLatencyMs,
                    cfg->avgCaptureLatencyMs,
                    cfg->frameCount
                ) << std::flush;
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    std::cout << "\n";
}

} // namespace

int wmain(int argc, wchar_t* argv[]) {
    SetConsoleOutputCP(CP_UTF8);
    PrintBanner();

    const std::filesystem::path logPath = GetExecutableDirectory() / L"logs" / L"NeuralBoosterLauncher.log";
    Logger::Instance().Initialize(logPath, false);

    uint32_t              targetPid = 0;
    std::wstring          targetName;
    std::filesystem::path dllPath   = ResolveDefaultDllPath();
    bool                  waitMode  = false;
    bool                  listOnly  = false;

    for (int i = 1; i < argc; ++i) {
        const std::wstring arg = argv[i];
        if (arg == L"--help" || arg == L"-h") {
            PrintUsage();
            return 0;
        } else if (arg == L"--list") {
            listOnly = true;
        } else if (arg == L"--wait") {
            waitMode = true;
        } else if (arg == L"--pid" && i + 1 < argc) {
            targetPid = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == L"--process" && i + 1 < argc) {
            targetName = argv[++i];
        } else if (arg == L"--dll" && i + 1 < argc) {
            dllPath = argv[++i];
        } else {
            std::cerr << "[ERREUR] Argument inconnu : " << ProcessManager::WideToUtf8(arg) << "\n";
            PrintUsage();
            return 1;
        }
    }

    if (listOnly) {
        const auto procs = ProcessManager::EnumerateGraphicsProcesses(false);
        for (const auto& p : procs) {
            std::cout << std::format(
                "PID {:7} | {:10} | {}\n",
                p.pid,
                GraphicsApiToString(p.detectedApi),
                ProcessManager::WideToUtf8(p.name)
            );
        }
        return 0;
    }

    if (DllInjector::EnableDebugPrivilege()) {
        NB_LOG_INFO("SeDebugPrivilege active.");
    }

    if (targetPid == 0 && !targetName.empty()) {
        std::cout << "[INFO] Recherche du processus : " << ProcessManager::WideToUtf8(targetName) << "...\n";
        do {
            const auto found = ProcessManager::FindByName(targetName);
            if (found.has_value()) {
                targetPid = found->pid;
                std::cout << std::format(
                    "[OK] Trouve : {} (PID {}, API: {})\n",
                    ProcessManager::WideToUtf8(found->name),
                    found->pid,
                    GraphicsApiToString(found->detectedApi)
                );
                break;
            }
            if (waitMode) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        } while (waitMode);

        if (targetPid == 0) {
            std::cerr << "[ERREUR] Processus cible introuvable.\n";
            return 2;
        }
    } else if (targetPid == 0) {
        targetPid = PromptSelectProcess();
        if (targetPid == 0) {
            return 0;
        }
    }

    SharedConfigMapping ipc;
    if (!ipc.OpenOrCreate(true)) {
        std::cerr << "[ERREUR] Impossible de creer le segment de memoire partagee IPC.\n";
        return 3;
    }
    ipc.Get()->targetPid = targetPid;

    std::cout << "[INFO] Injection de : " << dllPath.string() << "\n";
    const InjectionResult inj = DllInjector::InjectDll(targetPid, dllPath);
    if (!inj.success) {
        std::cerr << "[ERREUR] " << inj.message << "\n";
        return 4;
    }

    std::cout << "[OK] " << inj.message << "\n";
    MonitorSharedState(ipc, targetPid);

    Logger::Instance().Shutdown();
    return 0;
}
