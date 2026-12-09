#pragma once

// Unix-socket protocol between doli-server and doli-engine (spec 4, 5.8;
// contract: docs/contracts/ipc.md).
//
// A connection carries frames in both directions. A frame is a 4-byte
// little-endian body length followed by the body, one JSON object in UTF-8.
// Every message has "type"; requests carry a client-chosen "id" that every
// reply and event for that request echoes.
//
// This module is transport only: framing, sockets, the accept loop and the
// connection threads. The engine roles (tools/doli_engine.cpp) implement the
// operations.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common/json.h"

namespace doli::ipc {

inline constexpr int kProtocolVersion = 1;
inline constexpr std::uint32_t kMaxFrameBytes = 64u << 20;

class IpcError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// One end of a connection. send() may be called from any thread; read()
// from one thread at a time.
class Connection {
 public:
  explicit Connection(int fd) noexcept : fd_(fd) {}
  ~Connection();
  Connection(const Connection&) = delete;
  Connection& operator=(const Connection&) = delete;

  // The next message, or nullopt when the peer closed the connection.
  // Throws IpcError on a malformed frame or a read error.
  std::optional<json::Value> read();
  // Sends one message. Returns false when the connection is closed.
  bool send(const json::Value& msg);
  // Unblocks a reader and makes later sends fail.
  void close() noexcept;
  bool closed() const noexcept { return closed_.load(); }
  int fd() const noexcept { return fd_; }

 private:
  int fd_;
  std::mutex write_mu_;
  std::atomic<bool> closed_{false};
};

// Connects to a listening socket (throws IpcError).
std::unique_ptr<Connection> connect(const std::string& path);

// Accepts connections on a Unix socket and runs one reader thread per
// connection. on_message runs on that thread; it must not block for long
// (hand long work to another thread). on_close runs once per connection.
class Server {
 public:
  using OnMessage = std::function<void(const std::shared_ptr<Connection>&, const json::Value&)>;
  using OnClose = std::function<void(const std::shared_ptr<Connection>&)>;

  // Binds and listens (mode 0600). A stale socket file at `path` is removed;
  // a live one (another engine) is an error.
  Server(std::string path, OnMessage on_message, OnClose on_close = {});
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  // Accepts until stop(). Returns after every connection thread ended.
  void run();
  // Stops accepting and closes every connection (thread-safe).
  void stop() noexcept;
  const std::string& path() const noexcept { return path_; }

 private:
  void serve(std::shared_ptr<Connection> c);

  std::string path_;
  int listen_fd_ = -1;
  int wake_[2] = {-1, -1};  // self-pipe that unblocks accept on stop()
  OnMessage on_message_;
  OnClose on_close_;
  std::atomic<bool> stopping_{false};
  std::mutex mu_;
  std::vector<std::shared_ptr<Connection>> conns_;
  std::vector<std::thread> threads_;
};

// Builders for the common replies.
json::Value make(std::string_view type, const json::Value& id);
json::Value error(const json::Value& id, std::string_view code, std::string_view message);

// Joins token texts into valid UTF-8: bytes of an incomplete trailing
// sequence wait for the next piece. flush() returns what is left, with
// invalid bytes replaced by U+FFFD.
class Utf8Stream {
 public:
  std::string push(std::string_view bytes);
  std::string flush();

 private:
  std::string pending_;
};

// Base64 (RFC 4648, standard alphabet, padded) for binary payloads such as
// image pixels. decode throws IpcError on malformed input.
std::string base64_encode(std::string_view bytes);
std::string base64_decode(std::string_view text);

}  // namespace doli::ipc
