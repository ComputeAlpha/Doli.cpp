#pragma once
// A small HTTP/1.1 client with SSE support for the server's HTTP tests:
// reads responses as a browser would (chunked transfer, SSE framing).
// Every exchange can be recorded (set_recorder) for the API contract check.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server::test {

// --- A small HTTP/1.1 client with SSE support -------------------------------------

struct SseEvent {
  std::string event;
  json::Value data;
};

struct Response {
  int status = 0;
  std::map<std::string, std::string> headers;  // lower-case names
  std::string body;                            // de-chunked
  std::vector<SseEvent> events;
};

class Conn {
 public:
  explicit Conn(int port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::connect(fd_, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
      ::close(fd_);
      fd_ = -1;
    }
    timeval tv{20, 0};
    if (fd_ >= 0) ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  }
  ~Conn() { close(); }
  void close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }
  bool ok() const { return fd_ >= 0; }

  void send(const std::string& method, const std::string& path, const std::string& body,
            const std::string& ctype = "application/json") {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty() || method == "POST" || method == "PUT" || method == "PATCH") {
      req += "Content-Type: " + ctype + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    ::send(fd_, req.data(), req.size(), MSG_NOSIGNAL);
  }

  // Reads the response. For SSE, on_event is called per event and may stop
  // reading (return false); reading also stops after `done` or `error`.
  Response read(const std::function<bool(const SseEvent&)>& on_event = {}) {
    Response r;
    std::string raw;
    // Headers.
    while (raw.find("\r\n\r\n") == std::string::npos) {
      if (!fill(raw)) return r;
    }
    const auto sep = raw.find("\r\n\r\n");
    std::istringstream hs(raw.substr(0, sep));
    std::string line;
    std::getline(hs, line);
    if (line.size() >= 12) r.status = std::atoi(line.substr(9, 3).c_str());
    while (std::getline(hs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      const auto c = line.find(':');
      if (c == std::string::npos) continue;
      std::string k = line.substr(0, c);
      for (auto& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      r.headers[k] = line.substr(line.find_first_not_of(' ', c + 1));
    }
    raw.erase(0, sep + 4);
    if (r.status == 204 || r.status == 304) return r;  // never a body
    if (const auto cl = r.headers.find("content-length"); cl != r.headers.end()) {
      const std::size_t want = std::stoul(cl->second);
      while (raw.size() < want && fill(raw)) {
      }
      r.body = raw.substr(0, want);
      return r;
    }
    const bool chunked = r.headers["transfer-encoding"] == "chunked";
    const bool sse = r.headers["content-type"].rfind("text/event-stream", 0) == 0;
    std::string text;  // decoded body not yet parsed as SSE
    bool ended = false;
    for (;;) {
      if (chunked) {
        // Decode whole chunks from raw; the zero-length chunk ends the body.
        for (;;) {
          const auto nl = raw.find("\r\n");
          if (nl == std::string::npos) break;
          const std::size_t len = std::stoul(raw.substr(0, nl), nullptr, 16);
          if (len == 0) {
            ended = true;
            break;
          }
          if (raw.size() < nl + 2 + len + 2) break;
          text += raw.substr(nl + 2, len);
          raw.erase(0, nl + 2 + len + 2);
        }
      } else {
        text += raw;
        raw.clear();
      }
      if (sse) {
        for (;;) {
          const auto end = text.find("\n\n");
          if (end == std::string::npos) break;
          const std::string block = text.substr(0, end);
          r.body += text.substr(0, end + 2);
          text.erase(0, end + 2);
          SseEvent ev;
          std::istringstream bs(block);
          std::string l;
          bool has = false;
          while (std::getline(bs, l)) {
            if (l.rfind("event: ", 0) == 0) ev.event = l.substr(7);
            if (l.rfind("data: ", 0) == 0) {
              // OpenAI streams end with a bare "data: [DONE]" (/v1/chat/completions).
              if (l.substr(6) == "[DONE]") ev.event = "done";
              else ev.data = json::parse(l.substr(6));
              has = true;
            }
          }
          if (!has) continue;  // a comment
          r.events.push_back(ev);
          if ((on_event && !on_event(ev)) || ev.event == "done" || ev.event == "error") return r;
        }
      }
      if (ended || !fill(raw)) {
        r.body += text;
        return r;
      }
    }
  }

 private:
  bool fill(std::string& raw) {
    char buf[8192];
    ssize_t n;
    do {
      n = ::recv(fd_, buf, sizeof buf, 0);
    } while (n < 0 && errno == EINTR);  // a signal (e.g. SIGCHLD of a child process) is not the end
    if (n <= 0) return false;
    raw.append(buf, static_cast<std::size_t>(n));
    return true;
  }
  int fd_ = -1;
};

// Called after every request()/request_as() with the exchange.
using Recorder = std::function<void(const std::string& method, const std::string& path, const std::string& ctype,
                                    const std::string& body, const Response& r)>;
inline Recorder& recorder() {
  static Recorder r;
  return r;
}

inline Response request(int port, const std::string& method, const std::string& path, const std::string& body = {},
                 const std::function<bool(const SseEvent&)>& on_event = {}) {
  Conn c(port);
  if (!c.ok()) return {};
  const auto t0 = std::chrono::steady_clock::now();
  c.send(method, path, body);
  auto r = c.read(on_event);
  if (recorder()) recorder()(method, path, body.empty() && method == "GET" ? "" : "application/json", body, r);
  const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (ms > 2000 && !on_event) std::printf("[slow: %s %s -> %d in %.0f ms]\n", method.c_str(), path.c_str(), r.status, ms);
  return r;
}

// A request with its own content type (multipart bodies).
inline Response request_as(int port, const std::string& method, const std::string& path, const std::string& body,
                    const std::string& ctype) {
  Conn c(port);
  if (!c.ok()) return {};
  c.send(method, path, body, ctype);
  auto r = c.read();
  if (recorder()) recorder()(method, path, ctype, body, r);
  return r;
}

inline json::Value J(const Response& r) { return json::parse(r.body); }

inline std::string last_text(const Response& r, const std::string& event) {
  std::string s;
  for (const auto& e : r.events)
    if (e.event == event) s += e.data.at("text").as_string();
  return s;
}

inline const SseEvent* find_event(const Response& r, const std::string& name) {
  for (const auto& e : r.events)
    if (e.event == name) return &e;
  return nullptr;
}

}  // namespace doli::server::test
