#include "supervisor/engine_client.h"

#include <sys/socket.h>

#include <future>
#include <vector>

#include "common/log.h"
#include "ipc/ipc.h"

namespace doli::server {

bool is_final_message(const json::Value& msg) {
  const auto* t = msg.find("type");
  if (t == nullptr || !t->is_string()) return false;
  const auto& s = t->as_string();
  return s == "result" || s == "error" || s == "done" || s == "hello" || s == "pong";
}

namespace {
json::Value error_message(EngineClient::RequestId id, const std::string& code, const std::string& message) {
  json::Value e = json::Object{};
  e.set("type", "error");
  e.set("id", id);
  e.set("code", code);
  e.set("message", message);
  return e;
}
}  // namespace

std::shared_ptr<EngineClient> EngineClient::connect(const std::string& socket_path,
                                                    const std::string& expect_role,
                                                    std::chrono::milliseconds timeout) {
  std::shared_ptr<EngineClient> c(new EngineClient());
  try {
    c->conn_ = ipc::connect(socket_path);
  } catch (const ipc::IpcError& e) {
    throw EngineError(kErrConnect, e.what());
  }
  c->reader_ = std::thread([raw = c.get()] { raw->read_loop(); });

  json::Value hello = json::Object{};
  hello.set("type", "hello");
  c->hello_ = c->call(std::move(hello), timeout);

  const auto& h = c->hello_;
  const auto* type = h.find("type");
  const auto* protocol = h.find("protocol");
  const auto* role = h.find("role");
  if (type == nullptr || !type->is_string() || type->as_string() != "hello" || protocol == nullptr ||
      !protocol->is_int() || role == nullptr || !role->is_string()) {
    c->close();
    throw EngineError(kErrProtocol, "unexpected hello reply: " + json::dump(h));
  }
  if (protocol->as_int() != ipc::kProtocolVersion) {
    c->close();
    throw EngineError(kErrProtocol, "engine speaks protocol " + std::to_string(protocol->as_int()) +
                                        ", this server speaks " + std::to_string(ipc::kProtocolVersion));
  }
  if (!expect_role.empty() && role->as_string() != expect_role) {
    c->close();
    throw EngineError(kErrProtocol, "expected role " + expect_role + ", engine has role " + role->as_string());
  }
  c->role_ = role->as_string();
  return c;
}

EngineClient::~EngineClient() {
  close();
  if (reader_.joinable()) {
    if (reader_.get_id() == std::this_thread::get_id()) {
      reader_.detach();  // the last reference was dropped inside a handler
    } else {
      reader_.join();
    }
  }
}

EngineClient::RequestId EngineClient::submit(json::Value msg, Handler handler) {
  const RequestId id = ++next_id_;
  msg.set("id", id);
  {
    std::lock_guard lk(mu_);
    if (!closed_.load()) {
      handlers_.emplace(id, std::move(handler));
      handler = nullptr;
    }
  }
  if (handler) {  // already closed
    handler(error_message(id, kErrDisconnected, "connection to the engine is closed"), true);
    return id;
  }
  if (!conn_->send(msg)) {
    Handler h;
    {
      std::lock_guard lk(mu_);
      auto it = handlers_.find(id);
      if (it != handlers_.end()) {
        h = std::move(it->second);
        handlers_.erase(it);
      }
    }
    if (h) h(error_message(id, kErrDisconnected, "connection to the engine is closed"), true);
  }
  return id;
}

json::Value EngineClient::call(json::Value msg, std::chrono::milliseconds timeout) {
  auto promise = std::make_shared<std::promise<json::Value>>();
  auto future = promise->get_future();
  const auto id = submit(std::move(msg), [promise](const json::Value& m, bool final) {
    if (final) promise->set_value(m);
  });
  if (future.wait_for(timeout) != std::future_status::ready) {
    forget(id);
    throw EngineError(kErrTimeout, "no reply within " + std::to_string(timeout.count()) + " ms");
  }
  json::Value r = future.get();
  if (r.at("type").as_string() == "error") {
    const auto* code = r.find("code");
    const auto* message = r.find("message");
    throw EngineError(code != nullptr && code->is_string() ? code->as_string() : "internal",
                      message != nullptr && message->is_string() ? message->as_string() : "");
  }
  return r;
}

bool EngineClient::cancel(RequestId target) {
  if (closed_.load()) return false;
  json::Value m = json::Object{};
  m.set("type", "cancel");
  m.set("target", target);
  submit(std::move(m), [](const json::Value&, bool) {});
  return true;
}

void EngineClient::forget(RequestId id) {
  std::lock_guard lk(mu_);
  handlers_.erase(id);
}

int EngineClient::peer_pid() const noexcept {
  ucred cred{};
  socklen_t len = sizeof cred;
  if (!conn_ || ::getsockopt(conn_->fd(), SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0) return -1;
  return cred.pid;
}

std::size_t EngineClient::pending() const {
  std::lock_guard lk(mu_);
  return handlers_.size();
}

void EngineClient::close() {
  if (conn_) conn_->close();
  fail_all(kErrDisconnected, "connection to the engine was closed");
}

void EngineClient::fail_all(const std::string& code, const std::string& message) {
  std::map<RequestId, Handler> open;
  {
    std::lock_guard lk(mu_);
    closed_.store(true);
    open.swap(handlers_);
  }
  for (auto& [id, h] : open) h(error_message(id, code, message), true);
}

void EngineClient::read_loop() {
  std::string why = "the engine closed the connection";
  try {
    for (;;) {
      auto msg = conn_->read();
      if (!msg) break;
      const auto* id = msg->find("id");
      if (id == nullptr || !id->is_int()) {
        // Only bad_frame errors carry id null; the engine closes after them.
        log::warn("engine ({}): message without a request id: {}", role_, json::dump(*msg));
        continue;
      }
      const bool final = is_final_message(*msg);
      Handler h;
      {
        std::lock_guard lk(mu_);
        auto it = handlers_.find(id->as_int());
        if (it == handlers_.end()) continue;  // forgotten (timed out) request
        if (final) {
          h = std::move(it->second);
          handlers_.erase(it);
        } else {
          h = it->second;  // copy: the handler may be called again
        }
      }
      h(*msg, final);
    }
  } catch (const std::exception& e) {
    why = e.what();
  }
  conn_->close();
  fail_all(kErrDisconnected, why);
}

}  // namespace doli::server
