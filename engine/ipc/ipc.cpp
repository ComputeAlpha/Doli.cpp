#include "ipc/ipc.h"

#include <cerrno>
#include <cstring>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace doli::ipc {

namespace {

sockaddr_un address(const std::string& path) {
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  if (path.empty() || path.size() >= sizeof(a.sun_path)) {
    throw IpcError("socket path empty or too long: " + path);
  }
  std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
  return a;
}

std::string sys_error(const std::string& what) { return what + ": " + std::strerror(errno); }

// Reads exactly n bytes. False on EOF before the first byte; throws on EOF
// in the middle or on an error.
bool read_exact(int fd, void* buf, std::size_t n) {
  auto* p = static_cast<char*>(buf);
  std::size_t got = 0;
  while (got < n) {
    const ssize_t r = ::recv(fd, p + got, n - got, 0);
    if (r == 0) {
      if (got == 0) return false;
      throw IpcError("connection closed inside a frame");
    }
    if (r < 0) {
      if (errno == EINTR) continue;
      if (errno == EBADF || errno == ECONNRESET || errno == EINVAL) return false;
      throw IpcError(sys_error("recv"));
    }
    got += static_cast<std::size_t>(r);
  }
  return true;
}

bool write_all(int fd, const char* p, std::size_t n) {
  while (n > 0) {
    const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    p += w;
    n -= static_cast<std::size_t>(w);
  }
  return true;
}

// Expected length of a UTF-8 sequence from its lead byte (0: invalid lead).
int utf8_len(unsigned char c) {
  if (c < 0x80) return 1;
  if ((c & 0xE0) == 0xC0) return c >= 0xC2 ? 2 : 0;
  if ((c & 0xF0) == 0xE0) return 3;
  if ((c & 0xF8) == 0xF0) return c <= 0xF4 ? 4 : 0;
  return 0;
}

}  // namespace

Connection::~Connection() {
  close();
  ::close(fd_);
}

void Connection::close() noexcept {
  if (!closed_.exchange(true)) ::shutdown(fd_, SHUT_RDWR);
}

std::optional<json::Value> Connection::read() {
  unsigned char hdr[4];
  if (!read_exact(fd_, hdr, 4)) return std::nullopt;
  const std::uint32_t n = static_cast<std::uint32_t>(hdr[0]) | (static_cast<std::uint32_t>(hdr[1]) << 8) |
                          (static_cast<std::uint32_t>(hdr[2]) << 16) |
                          (static_cast<std::uint32_t>(hdr[3]) << 24);
  if (n > kMaxFrameBytes) throw IpcError("frame of " + std::to_string(n) + " bytes exceeds the limit");
  std::string body(n, '\0');
  if (n > 0 && !read_exact(fd_, body.data(), n)) throw IpcError("connection closed inside a frame");
  json::Value v;
  try {
    v = json::parse(body);
  } catch (const json::ParseError& e) {
    throw IpcError(std::string("frame is not JSON: ") + e.what());
  }
  if (!v.is_object()) throw IpcError("frame is not a JSON object");
  return v;
}

bool Connection::send(const json::Value& msg) {
  if (closed_.load()) return false;
  const std::string body = json::dump(msg);
  if (body.size() > kMaxFrameBytes) throw IpcError("message exceeds the frame limit");
  const auto n = static_cast<std::uint32_t>(body.size());
  const char hdr[4] = {static_cast<char>(n & 0xFF), static_cast<char>((n >> 8) & 0xFF),
                       static_cast<char>((n >> 16) & 0xFF), static_cast<char>((n >> 24) & 0xFF)};
  std::lock_guard lock(write_mu_);
  if (!write_all(fd_, hdr, 4) || !write_all(fd_, body.data(), body.size())) {
    close();
    return false;
  }
  return true;
}

std::unique_ptr<Connection> connect(const std::string& path) {
  const sockaddr_un a = address(path);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) throw IpcError(sys_error("socket"));
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0) {
    const std::string msg = sys_error("connect " + path);
    ::close(fd);
    throw IpcError(msg);
  }
  return std::make_unique<Connection>(fd);
}

Server::Server(std::string path, OnMessage on_message, OnClose on_close)
    : path_(std::move(path)), on_message_(std::move(on_message)), on_close_(std::move(on_close)) {
  const sockaddr_un a = address(path_);
  // A socket file nobody listens on is stale; one that accepts is in use.
  struct stat st {};
  if (::lstat(path_.c_str(), &st) == 0) {
    if (!S_ISSOCK(st.st_mode)) throw IpcError(path_ + " exists and is not a socket");
    try {
      connect(path_);
      throw IpcError("another engine is listening on " + path_);
    } catch (const IpcError& e) {
      if (std::string(e.what()).rfind("another engine", 0) == 0) throw;
      ::unlink(path_.c_str());
    }
  }
  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listen_fd_ < 0) throw IpcError(sys_error("socket"));
  const mode_t old = ::umask(0177);
  const int b = ::bind(listen_fd_, reinterpret_cast<const sockaddr*>(&a), sizeof a);
  ::umask(old);
  if (b != 0 || ::listen(listen_fd_, 8) != 0) {
    const std::string msg = sys_error("bind/listen " + path_);
    ::close(listen_fd_);
    throw IpcError(msg);
  }
  if (::pipe2(wake_, O_CLOEXEC) != 0) {
    ::close(listen_fd_);
    throw IpcError(sys_error("pipe"));
  }
}

Server::~Server() {
  stop();
  for (auto& t : threads_) {
    if (t.joinable()) t.join();
  }
  ::close(listen_fd_);
  ::close(wake_[0]);
  ::close(wake_[1]);
  ::unlink(path_.c_str());
}

void Server::stop() noexcept {
  if (stopping_.exchange(true)) return;
  const char c = 1;
  [[maybe_unused]] const auto w = ::write(wake_[1], &c, 1);
  std::lock_guard lock(mu_);
  for (auto& c2 : conns_) c2->close();
}

void Server::serve(std::shared_ptr<Connection> c) {
  try {
    while (auto msg = c->read()) on_message_(c, *msg);
  } catch (const std::exception& e) {
    c->send(error(nullptr, "bad_frame", e.what()));
  }
  c->close();
  if (on_close_) on_close_(c);
  std::lock_guard lock(mu_);
  std::erase(conns_, c);
}

void Server::run() {
  while (!stopping_.load()) {
    pollfd fds[2] = {{listen_fd_, POLLIN, 0}, {wake_[0], POLLIN, 0}};
    if (::poll(fds, 2, -1) < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (fds[1].revents) break;
    if (!(fds[0].revents & POLLIN)) continue;
    const int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) continue;
    auto c = std::make_shared<Connection>(fd);
    std::lock_guard lock(mu_);
    if (stopping_.load()) {
      c->close();
      break;
    }
    conns_.push_back(c);
    threads_.emplace_back([this, c] { serve(c); });
  }
  std::vector<std::thread> threads;
  {
    std::lock_guard lock(mu_);
    for (auto& c : conns_) c->close();
    threads.swap(threads_);
  }
  for (auto& t : threads) t.join();
}

json::Value make(std::string_view type, const json::Value& id) {
  json::Value v = json::Object{};
  v.set("type", std::string(type));
  v.set("id", id);
  return v;
}

json::Value error(const json::Value& id, std::string_view code, std::string_view message) {
  json::Value v = make("error", id);
  v.set("code", std::string(code));
  v.set("message", std::string(message));
  return v;
}

std::string Utf8Stream::push(std::string_view bytes) {
  pending_.append(bytes);
  std::string out;
  std::size_t i = 0;
  while (i < pending_.size()) {
    const auto c = static_cast<unsigned char>(pending_[i]);
    const int len = utf8_len(c);
    if (len == 0) {
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    if (i + static_cast<std::size_t>(len) > pending_.size()) {
      // Incomplete: keep it if what is there so far is a valid start.
      bool ok = true;
      for (std::size_t k = i + 1; k < pending_.size(); ++k) {
        if ((static_cast<unsigned char>(pending_[k]) & 0xC0) != 0x80) ok = false;
      }
      if (ok) break;
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    bool ok = true;
    for (int k = 1; k < len; ++k) {
      if ((static_cast<unsigned char>(pending_[i + static_cast<std::size_t>(k)]) & 0xC0) != 0x80) ok = false;
    }
    if (!ok) {
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    out.append(pending_, i, static_cast<std::size_t>(len));
    i += static_cast<std::size_t>(len);
  }
  pending_.erase(0, i);
  return out;
}

std::string Utf8Stream::flush() {
  std::string out;
  for (std::size_t i = 0; i < pending_.size(); ++i) out += "\xEF\xBF\xBD";
  pending_.clear();
  return out;
}

namespace {
constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
}  // namespace

std::string base64_encode(std::string_view in) {
  std::string out;
  out.reserve((in.size() + 2) / 3 * 4);
  std::size_t i = 0;
  for (; i + 3 <= in.size(); i += 3) {
    const auto v = (static_cast<unsigned>(static_cast<unsigned char>(in[i])) << 16) |
                   (static_cast<unsigned>(static_cast<unsigned char>(in[i + 1])) << 8) |
                   static_cast<unsigned char>(in[i + 2]);
    out += kB64[(v >> 18) & 63];
    out += kB64[(v >> 12) & 63];
    out += kB64[(v >> 6) & 63];
    out += kB64[v & 63];
  }
  if (i < in.size()) {
    unsigned v = static_cast<unsigned>(static_cast<unsigned char>(in[i])) << 16;
    if (i + 1 < in.size()) v |= static_cast<unsigned>(static_cast<unsigned char>(in[i + 1])) << 8;
    out += kB64[(v >> 18) & 63];
    out += kB64[(v >> 12) & 63];
    out += i + 1 < in.size() ? kB64[(v >> 6) & 63] : '=';
    out += '=';
  }
  return out;
}

std::string base64_decode(std::string_view in) {
  if (in.size() % 4 != 0) throw IpcError("base64: length is not a multiple of 4");
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::string out;
  out.reserve(in.size() / 4 * 3);
  for (std::size_t i = 0; i < in.size(); i += 4) {
    const bool last = i + 4 == in.size();
    const int pad = last ? (in[i + 3] == '=') + (in[i + 2] == '=') : 0;
    if (pad == 1 && in[i + 2] == '=') throw IpcError("base64: bad padding");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {
      const int d = k >= 4 - pad ? 0 : val(in[i + static_cast<std::size_t>(k)]);
      if (d < 0) throw IpcError("base64: invalid character");
      v = (v << 6) | static_cast<unsigned>(d);
    }
    out += static_cast<char>((v >> 16) & 0xFF);
    if (pad < 2) out += static_cast<char>((v >> 8) & 0xFF);
    if (pad < 1) out += static_cast<char>(v & 0xFF);
  }
  return out;
}

}  // namespace doli::ipc
