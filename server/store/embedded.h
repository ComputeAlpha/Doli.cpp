#pragma once
// Files compiled into the server (cmake/DoliEmbedFiles.cmake): the
// evaluation set (eval/doli) and the minimal chat page (server/web).

#include <cstddef>
#include <string_view>

namespace doli::server {

struct EmbeddedFile {
  const char* path;  // relative to the embedded directory
  const char* text;
};

}  // namespace doli::server
