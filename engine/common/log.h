#pragma once

#include <memory>
#include <string_view>

#include <spdlog/spdlog.h>

namespace doli::log {

// Process-wide logger. Hot paths (per-token code) must not log; they report
// through telemetry instead.
std::shared_ptr<spdlog::logger> get();

// Accepts trace, debug, info, warn, error, critical, off. Unknown names keep
// the current level and return false.
bool set_level(std::string_view level);

template <typename... Args>
void info(spdlog::format_string_t<Args...> fmt, Args&&... args) {
  get()->info(fmt, std::forward<Args>(args)...);
}
template <typename... Args>
void warn(spdlog::format_string_t<Args...> fmt, Args&&... args) {
  get()->warn(fmt, std::forward<Args>(args)...);
}
template <typename... Args>
void error(spdlog::format_string_t<Args...> fmt, Args&&... args) {
  get()->error(fmt, std::forward<Args>(args)...);
}
template <typename... Args>
void debug(spdlog::format_string_t<Args...> fmt, Args&&... args) {
  get()->debug(fmt, std::forward<Args>(args)...);
}

}  // namespace doli::log
