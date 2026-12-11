#pragma once

// Client side of the engine IPC protocol (docs/contracts/ipc.md, version 1).
//
// One EngineClient owns one connection to one engine role. Any number of
// requests can be in flight; each gets a fresh integer id and a handler that
// receives every message the engine sends for it. A reader thread routes
// messages by id. Handlers run on that thread and must not block: hand the
// message to another thread or event loop.
//
// Every request ends with exactly one final message: `result`, `hello`,
// `pong`, `done` or `error`. When the connection drops, each request still
// open gets a synthesised `error` with code `engine_disconnected`.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "common/json.h"

namespace doli::ipc {
class Connection;
}

namespace doli::server {

// An engine `error` reply, or a client-side failure with one of the codes
// below.
class EngineError : public std::runtime_error {
 public:
  EngineError(std::string code, const std::string& message)
      : std::runtime_error(code + ": " + message), code_(std::move(code)) {}
  const std::string& code() const noexcept { return code_; }

 private:
  std::string code_;
};

// Client-side error codes (the engine's own codes are in the contract).
inline constexpr const char* kErrConnect = "engine_unavailable";        // could not connect
inline constexpr const char* kErrDisconnected = "engine_disconnected";  // connection lost
inline constexpr const char* kErrTimeout = "engine_timeout";            // call() timed out
inline constexpr const char* kErrProtocol = "engine_protocol";          // unusable hello

class EngineClient : public std::enable_shared_from_this<EngineClient> {
 public:
  using RequestId = std::int64_t;
  // (message, final). Called once per message for the request; `final` is
  // true for the last one.
  using Handler = std::function<void(const json::Value& msg, bool final)>;

  // Connects, sends `hello` and checks the protocol version and role
  // (empty `expect_role` accepts any). Throws EngineError.
  static std::shared_ptr<EngineClient> connect(const std::string& socket_path,
                                               const std::string& expect_role,
                                               std::chrono::milliseconds timeout);
  ~EngineClient();
  EngineClient(const EngineClient&) = delete;
  EngineClient& operator=(const EngineClient&) = delete;

  // The engine's `hello` reply.
  const json::Value& hello() const noexcept { return hello_; }
  const std::string& role() const noexcept { return role_; }
  // Process id of the engine on the other end (SO_PEERCRED), or -1.
  int peer_pid() const noexcept;

  // Sends a request (`msg` must not carry an id; one is assigned). The
  // handler gets every message for it. When the client is already closed,
  // the handler gets the disconnect error before submit returns.
  RequestId submit(json::Value msg, Handler handler);

  // Sends a request and waits for its final message. Returns the `result`
  // (or `hello` / `pong` / `done`); throws EngineError for `error`, a
  // disconnect or a timeout. Not for streaming jobs whose events matter.
  json::Value call(json::Value msg, std::chrono::milliseconds timeout);

  // Asks the engine to cancel `target` (a request of this client). The
  // target's own stream then ends with `done` (`stop_reason: cancelled`).
  // Returns false when the client is closed.
  bool cancel(RequestId target);

  // Stops routing for `id` without telling the engine (e.g. after a timeout).
  void forget(RequestId id);

  bool connected() const noexcept { return !closed_.load(); }
  std::size_t pending() const;
  // Closes the connection: the engine cancels this client's jobs, and every
  // open request gets the disconnect error.
  void close();

 private:
  EngineClient() = default;
  void read_loop();
  void fail_all(const std::string& code, const std::string& message);

  std::unique_ptr<ipc::Connection> conn_;
  json::Value hello_;
  std::string role_;
  std::thread reader_;
  std::atomic<bool> closed_{false};
  std::atomic<RequestId> next_id_{0};
  mutable std::mutex mu_;
  std::map<RequestId, Handler> handlers_;
};

// True for message types that end a request.
bool is_final_message(const json::Value& msg);

}  // namespace doli::server
