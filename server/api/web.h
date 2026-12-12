#pragma once
// The web app (web/, spec 9): the files of its build (`npm run build`, web/dist)
// served from config web_root, read into memory at start-up.
//
//   /assets/*      hashed file names: cached for a year, immutable
//   other files    as they are, revalidated on every load
//   anything else  outside /api: index.html (the app routes on the client)
//   /api/...       no route: a JSON 404
//
// Rebuilding the app needs a server restart. Without a build, GET / answers
// 503 with a page saying how to build it.

#include <filesystem>
#include <map>
#include <optional>
#include <string>

#include "api/http.h"

namespace doli::server {

class WebFiles {
 public:
  struct File {
    std::string body;
    std::string content_type;
    bool immutable = false;  // under assets/: the name changes with the content
  };

  // Reads every regular file under `root` (throws std::runtime_error on read
  // errors). An empty or missing root gives an empty set.
  static WebFiles load(const std::filesystem::path& root);

  bool empty() const { return files_.empty(); }
  std::size_t size() const { return files_.size(); }
  std::size_t bytes() const;

  // The file for a request path ("/assets/x.js"), the app's index.html for a
  // client route ("/chats/3"), or nothing (404). Paths under /api never
  // resolve. Query strings must be stripped first.
  const File* resolve(const std::string& path) const;

 private:
  std::map<std::string, File, std::less<>> files_;  // "assets/x.js"
};

void register_web_routes(AppContext& ctx);

}  // namespace doli::server
