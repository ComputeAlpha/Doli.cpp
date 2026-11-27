#include "common/log.h"

#include <cstdlib>
#include <string>

#include <spdlog/sinks/stdout_color_sinks.h>

namespace doli::log {

std::shared_ptr<spdlog::logger> get() {
  static std::shared_ptr<spdlog::logger> logger = [] {
    auto l = spdlog::stderr_color_mt("doli");
    l->set_pattern("%Y-%m-%d %H:%M:%S.%e %^%-5l%$ %v");
    if (const char* env = std::getenv("DOLI_LOG_LEVEL")) {
      l->set_level(spdlog::level::from_str(env));
    } else {
      l->set_level(spdlog::level::info);
    }
    return l;
  }();
  return logger;
}

bool set_level(std::string_view level) {
  const auto parsed = spdlog::level::from_str(std::string(level));
  // from_str maps unknown names to "off"; only accept "off" when asked for.
  if (parsed == spdlog::level::off && level != "off") {
    return false;
  }
  get()->set_level(parsed);
  return true;
}

}  // namespace doli::log
