#include "Logger.hpp"

#include <Windows.h>
#include <chrono>
#include <format>
#include <iostream>

namespace neural {

Logger& Logger::Instance() noexcept {
    static Logger s_instance;
    return s_instance;
}

Logger::~Logger() {
    Shutdown();
}

void Logger::Initialize(const std::filesystem::path& logFilePath, bool mirrorToStdout) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_file.is_open()) {
        m_file.close();
    }

    std::error_code ec;
    if (logFilePath.has_parent_path()) {
        std::filesystem::create_directories(logFilePath.parent_path(), ec);
    }

    m_file.open(logFilePath, std::ios::out | std::ios::app);
    m_mirrorStdout = mirrorToStdout;
    m_initialized  = true;

    if (m_file.is_open()) {
        m_file << "===== NeuralBooster Log Session Started (PID " << GetCurrentProcessId() << ") =====\n";
        m_file.flush();
    }
}

void Logger::Shutdown() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_file.is_open()) {
        m_file << "===== NeuralBooster Log Session Ended =====\n";
        m_file.flush();
        m_file.close();
    }
    m_initialized = false;
}

const char* Logger::LevelTag(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO ";
        case LogLevel::Warn:  return "WARN ";
        case LogLevel::Error: return "ERROR";
        default:              return "INFO ";
    }
}

void Logger::Log(LogLevel level, std::string_view message) {
    SYSTEMTIME st{};
    GetLocalTime(&st);

    const std::string line = std::format(
        "[{:02}:{:02}:{:02}.{:03}] [{}] [T{:05}] {}\n",
        st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
        LevelTag(level),
        GetCurrentThreadId(),
        message
    );

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_file.is_open()) {
        m_file << line;
        if (level == LogLevel::Error || level == LogLevel::Warn) {
            m_file.flush();
        }
    }
    if (m_mirrorStdout) {
        std::cout << line;
    }
    OutputDebugStringA(line.c_str());
}

} // namespace neural
