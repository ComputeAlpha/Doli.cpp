#include "api/web.h"

#include <drogon/HttpAppFramework.h>

#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "common/log.h"

namespace doli::server {

namespace fs = std::filesystem;
namespace log = doli::log;

namespace {

std::string content_type(const fs::path& p) {
  static const std::map<std::string, std::string, std::less<>> types{
      {".html", "text/html; charset=utf-8"},
      {".js", "text/javascript; charset=utf-8"},
      {".mjs", "text/javascript; charset=utf-8"},
      {".css", "text/css; charset=utf-8"},
      {".json", "application/json"},
      {".map", "application/json"},
      {".webmanifest", "application/manifest+json"},
      {".svg", "image/svg+xml"},
      {".png", "image/png"},
      {".jpg", "image/jpeg"},
      {".ico", "image/x-icon"},
      {".woff2", "font/woff2"},
      {".wasm", "application/wasm"},
      {".txt", "text/plain; charset=utf-8"},
  };
  const auto it = types.find(p.extension().string());
  return it == types.end() ? "application/octet-stream" : it->second;
}

// The last path segment has a dot: a file was asked for, not an app route.
bool looks_like_file(const std::string& path) {
  const auto slash = path.rfind('/');
  return path.find('.', slash == std::string::npos ? 0 : slash) != std::string::npos;
}

// The app's Content-Security-Policy. Same origin only. 'unsafe-eval': regl
// compiles its draw commands with new Function (dashboard). Inline styles:
// React sets style attributes. blob: images are local previews of uploads.
constexpr const char* kCsp =
    "default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; connect-src 'self'; worker-src 'self'; font-src 'self' data:; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'";

constexpr const char* kNotBuilt = R"(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Doli.cpp</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 40rem; margin: 4rem auto; line-height: 1.5">
<h1>The Doli.cpp web app is not installed</h1>
<p>The server is running and the API answers under <code>/api</code>, but it found no web build.</p>
<p>Build it with <code>npm ci &amp;&amp; npm run build</code> in <code>web/</code>, or install it under
<code>share/doli/web</code> next to the binaries, or point <code>web_root</code> in the server
configuration at a build. Then restart <code>doli-server</code>.</p>
</body></html>
)";

}  // namespace

WebFiles WebFiles::load(const fs::path& root) {
  WebFiles w;
  std::error_code ec;
  if (root.empty() || !fs::is_directory(root, ec)) return w;
  for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::none, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const fs::path rel = fs::relative(it->path(), root, ec);
    if (ec || rel.empty()) continue;
    std::ifstream f(it->path(), std::ios::binary);
    if (!f) throw std::runtime_error("web_root: cannot read " + it->path().string());
    std::ostringstream ss;
    ss << f.rdbuf();
    File file;
    file.body = ss.str();
    file.content_type = content_type(rel);
    file.immutable = *rel.begin() == "assets";
    w.files_.emplace(rel.generic_string(), std::move(file));
  }
  if (ec) throw std::runtime_error("web_root: " + root.string() + ": " + ec.message());
  return w;
}

std::size_t WebFiles::bytes() const {
  std::size_t n = 0;
  for (const auto& [_, f] : files_) n += f.body.size();
  return n;
}

const WebFiles::File* WebFiles::resolve(const std::string& path) const {
  if (path.empty() || path.front() != '/') return nullptr;
  if (path == "/api" || path.starts_with("/api/") || path == "/v1" || path.starts_with("/v1/")) return nullptr;
  // Exact names only: "..", "//" and the like never match a stored key.
  if (const auto it = files_.find(std::string_view(path).substr(1)); it != files_.end()) return &it->second;
  if (looks_like_file(path)) return nullptr;
  const auto index = files_.find("index.html");
  return index == files_.end() ? nullptr : &index->second;
}

void register_web_routes(AppContext& ctx) {
  auto files = std::make_shared<const WebFiles>(WebFiles::load(ctx.config.web_root));
  if (files->empty()) {
    log::warn("web: no app build in \"{}\"; GET / explains how to build it", ctx.config.web_root.string());
  } else if (!files->resolve("/")) {
    log::warn("web: \"{}\" has no index.html", ctx.config.web_root.string());
  } else {
    log::info("web: serving {} files ({} KiB) from {}", files->size(), files->bytes() / 1024,
              ctx.config.web_root.string());
  }

  auto& app = drogon::app();
  // Unmatched requests go to Drogon's static file router, which by default
  // serves files from the working directory. Give it a root that does not
  // exist so that everything falls through to this handler. Its multipart
  // temporary directory would otherwise be ./uploads as well.
  if (!ctx.config.upload_dir.empty()) app.setUploadPath(ctx.config.upload_dir.string());
  app.setDocumentRoot("/nonexistent/doli-server-static-root");
  app.setFileTypes({});
  app.setImplicitPageEnable(false);
  app.setDefaultHandler([files](const drogon::HttpRequestPtr& req, Callback&& cb) {
    const std::string& path = req->path();
    const bool api = path == "/api" || path.starts_with("/api/") || path == "/v1" || path.starts_with("/v1/");
    if (api) {
      cb(json_error(drogon::k404NotFound, "not_found", "no route " + path));
      return;
    }
    if (req->method() != drogon::Get && req->method() != drogon::Head) {
      cb(json_error(drogon::k405MethodNotAllowed, "method_not_allowed", "the web app is read only"));
      return;
    }
    auto r = drogon::HttpResponse::newHttpResponse();
    r->addHeader("X-Content-Type-Options", "nosniff");
    r->addHeader("Referrer-Policy", "no-referrer");
    // Drogon's router turns "/" into "/index.html" before this handler.
    if (files->empty() && (path == "/index.html" || !looks_like_file(path))) {
      r->setStatusCode(drogon::k503ServiceUnavailable);
      r->setContentTypeString("text/html; charset=utf-8");
      r->addHeader("Cache-Control", "no-store");
      r->setBody(kNotBuilt);
      cb(r);
      return;
    }
    const WebFiles::File* f = files->resolve(path);
    if (!f) {
      r->setStatusCode(drogon::k404NotFound);
      r->setContentTypeString("text/plain; charset=utf-8");
      r->setBody("not found\n");
      cb(r);
      return;
    }
    r->setContentTypeString(f->content_type);
    r->addHeader("Cache-Control", f->immutable ? "public, max-age=31536000, immutable" : "no-cache");
    if (f->content_type.starts_with("text/html")) r->addHeader("Content-Security-Policy", kCsp);
    r->setBody(f->body);
    cb(r);
  });
}

}  // namespace doli::server
