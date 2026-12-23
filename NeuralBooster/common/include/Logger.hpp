#pragma once

#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>

namespace neural {

enum class LogLevel {
    Debug,
    Info,
    Warn,
    Error
};

class Logger {
public:
    static Logger& Instance() noexcept;

    void Initialize(const std::filesystem::path& logFilePath, bool mirrorToStdout = false);
    void Shutdown();
    void Log(LogLevel level, std::string_view message);

    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

private:
    Logger() = default;
    ~Logger();

    static const char* LevelTag(LogLevel level) noexcept;

    std::mutex    m_mutex;
    std::ofstream m_file;
    bool          m_mirrorStdout = false;
    bool          m_initialized  = false;
};

} // namespace neural

#define NB_LOG_DEBUG(msg) ::neural::Logger::Instance().Log(::neural::LogLevel::Debug, (msg))
#define NB_LOG_INFO(msg)  ::neural::Logger::Instance().Log(::neural::LogLevel::Info,  (msg))
#define NB_LOG_WARN(msg)  ::neural::Logger::Instance().Log(::neural::LogLevel::Warn,  (msg))
#define NB_LOG_ERROR(msg) ::neural::Logger::Instance().Log(::neural::LogLevel::Error, (msg))
