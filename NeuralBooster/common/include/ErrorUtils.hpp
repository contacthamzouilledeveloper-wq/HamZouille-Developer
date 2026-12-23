#pragma once

#include "Logger.hpp"

#include <Windows.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <format>
#include <string>

namespace neural {

[[nodiscard]] inline std::string FormatWin32Error(DWORD errorCode) {
    if (errorCode == 0) {
        return "Aucune erreur (0)";
    }
    LPWSTR rawBuffer = nullptr;
    const DWORD size = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr,
        errorCode,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPWSTR>(&rawBuffer),
        0,
        nullptr
    );

    std::string result;
    if (size > 0 && rawBuffer != nullptr) {
        const int utf8Len = WideCharToMultiByte(CP_UTF8, 0, rawBuffer, static_cast<int>(size), nullptr, 0, nullptr, nullptr);
        if (utf8Len > 0) {
            result.resize(static_cast<size_t>(utf8Len));
            WideCharToMultiByte(CP_UTF8, 0, rawBuffer, static_cast<int>(size), result.data(), utf8Len, nullptr, nullptr);
        }
        LocalFree(rawBuffer);
        while (!result.empty() && (result.back() == '\r' || result.back() == '\n' || result.back() == ' ')) {
            result.pop_back();
        }
    } else {
        result = "Message systeme indisponible";
    }
    return std::format("0x{:08X} ({})", static_cast<uint32_t>(errorCode), result);
}

[[nodiscard]] inline bool CheckHR(HRESULT hr, const char* expr, const char* file, int line) {
    if (SUCCEEDED(hr)) {
        return true;
    }
    Logger::Instance().Log(
        LogLevel::Error,
        std::format("HRESULT ECHEC [{} @ {}:{}] -> {}", expr, file, line, FormatWin32Error(static_cast<DWORD>(hr)))
    );
    return false;
}

[[nodiscard]] inline bool CheckCuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) {
        return true;
    }
    Logger::Instance().Log(
        LogLevel::Error,
        std::format("CUDA ECHEC [{} @ {}:{}] -> {} ({})", expr, file, line, cudaGetErrorName(err), cudaGetErrorString(err))
    );
    return false;
}

[[nodiscard]] inline bool CheckCudaDrv(CUresult res, const char* expr, const char* file, int line) {
    if (res == CUDA_SUCCESS) {
        return true;
    }
    const char* name = "UNKNOWN";
    const char* desc = "Erreur CUDA Driver";
    cuGetErrorName(res, &name);
    cuGetErrorString(res, &desc);
    Logger::Instance().Log(
        LogLevel::Error,
        std::format("CUDA DRIVER ECHEC [{} @ {}:{}] -> {} ({})", expr, file, line, name, desc)
    );
    return false;
}

} // namespace neural

#define NB_CHECK_HR(expr)      (::neural::CheckHR((expr), #expr, __FILE__, __LINE__))
#define NB_CHECK_CUDA(expr)    (::neural::CheckCuda((expr), #expr, __FILE__, __LINE__))
#define NB_CHECK_CUDRV(expr)   (::neural::CheckCudaDrv((expr), #expr, __FILE__, __LINE__))
