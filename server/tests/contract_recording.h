#pragma once
// Records every request()/request_as() exchange of server/tests/http_client.h
// as one JSON line, for server/tests/check_api_contract.py.

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "common/json.h"
#include "http_client.h"

namespace doli::server::test {

class Recording {
 public:
  explicit Recording(const std::filesystem::path& file) : out_(file) {
    recorder() = [this](const std::string& method, const std::string& path, const std::string& ctype,
                              const std::string& body, const Response& r) { add(method, path, ctype, body, r); };
  }
  ~Recording() { recorder() = nullptr; }
  int count() const { return n_; }

 private:
  void add(const std::string& method, const std::string& path, const std::string& ctype, const std::string& body,
           const Response& r) {
    json::Value x = json::Object{};
    x.set("method", method);
    x.set("path", path);
    json::Value req = json::Object{};
    req.set("content_type", ctype);
    if (ctype == "application/json" && !body.empty()) {
      try {
        req.set("json", json::parse(body));
      } catch (const std::exception&) {
        req.set("raw", body.substr(0, 200));  // deliberately malformed
      }
    } else if (!body.empty()) {
      req.set("bytes", static_cast<std::int64_t>(body.size()));
    }
    x.set("request", req);
    x.set("status", r.status);
    json::Value h = json::Object{};
    for (const auto& [k, v] : r.headers)
      if (k == "content-type" || k.rfind("x-", 0) == 0 || k == "cache-control" || k == "content-security-policy")
        h.set(k, v);
    x.set("headers", h);
    const auto ct = r.headers.count("content-type") ? r.headers.at("content-type") : std::string();
    if (ct.rfind("text/event-stream", 0) == 0) {
      json::Value ev = json::Array{};
      for (const auto& e : r.events) {
        json::Value o = json::Object{};
        o.set("event", e.event);
        o.set("data", e.data);
        ev.push_back(o);
      }
      x.set("events", ev);
    } else if (ct.rfind("application/json", 0) == 0 && !r.body.empty()) {
      x.set("json", json::parse(r.body));
    } else {
      x.set("bytes", static_cast<std::int64_t>(r.body.size()));
    }
    out_ << json::dump(x) << "\n";
    out_.flush();
    ++n_;
  }
  std::ofstream out_;
  int n_ = 0;
};

// Runs the contract checker on a recording; returns its exit status.
// `partial`: the recording calls only some operations.
inline int check_contract(const std::filesystem::path& exchanges, bool partial = false) {
  const std::string cmd = std::string("python3 '" DOLI_SOURCE_DIR "/server/tests/check_api_contract.py' ") +
                          (partial ? "--partial '" : "'") + DOLI_SOURCE_DIR
                          "/docs/contracts/openapi.yaml' '" +
                          exchanges.string() + "'";
  return std::system(cmd.c_str());
}

inline bool contract_checker_available() {
  return std::system("python3 -c 'import jsonschema, yaml' 2>/dev/null") == 0;
}

}  // namespace doli::server::test
