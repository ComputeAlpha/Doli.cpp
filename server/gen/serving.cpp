#include "gen/serving.h"

#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>

#include "supervisor/supervisor.h"

namespace doli::server {

namespace {

std::string fnv_hex(const std::string& s) {
  std::uint64_t h = 1469598103934665603ULL;
  for (const unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
  return std::string(buf, 8);
}

}  // namespace

std::optional<LlmState> wait_for_llm(Serving& s, std::chrono::milliseconds timeout,
                                     const std::function<bool()>& cancelled,
                                     const std::function<void(const json::Value&)>& waiting) {
  EngineProcess* p = s.supervisor ? s.supervisor->get("llm") : nullptr;
  if (!p || !s.config.engines.llm.enabled) throw EngineError(kErrConnect, "the LLM engine is disabled");
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  bool told = false;
  for (;;) {
    if (cancelled && cancelled()) return std::nullopt;
    auto client = p->client();
    if (client && client->connected()) {
      try {
        const json::Value st = client->call(json::Value(json::Object{{"type", "status"}}), std::chrono::seconds(5));
        LlmState out;
        out.client = client;
        if (const auto* m = st.find("mode"); m && m->is_string()) out.mode = m->as_string();
        if (const auto* m = st.find("max_ctx"); m && m->is_number()) out.max_ctx = m->as_int();
        if (const auto* m = st.find("vision"); m && m->is_bool()) out.vision = m->as_bool();
        if (const auto* m = st.find("engine_build"); m && m->is_string()) out.engine_build = m->as_string();
        const json::Value* plan = st.find("plan");
        out.plan_id = out.mode + "-" + fnv_hex(plan ? json::dump(*plan, {.sort_keys = true}) : std::string());
        out.model = std::make_shared<const ModelInfo>(ModelInfo::from_hello(s.config.profile(), client->hello()));
        return out;
      } catch (const EngineError&) {
        // Restarting under us: wait for the next one.
      }
    }
    const EngineStatus st = p->status();
    if (st.state == EngineState::kFailed) {
      throw EngineError(kErrConnect, "the LLM engine failed: " +
                                         (st.last_error.empty() ? st.last_exit : st.last_error));
    }
    if (st.state == EngineState::kStopped) throw EngineError(kErrConnect, "the LLM engine is stopped");
    if (std::chrono::steady_clock::now() >= deadline) {
      throw EngineError(kErrConnect, "the LLM engine is not ready (" + std::string(to_string(st.state)) + ")");
    }
    if (!told && waiting) {
      json::Value w = json::Object{};
      w.set("engine", to_string(st.state));
      waiting(w);
      told = true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

struct EngineStream::Shared {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<json::Value> msgs;
  bool final_seen = false;    // the reader thread delivered the final message
  bool final_taken = false;   // next() returned it
};

EngineStream::EngineStream(std::shared_ptr<EngineClient> client)
    : client_(std::move(client)), sh_(std::make_shared<Shared>()) {}

EngineStream::~EngineStream() {
  if (id_ >= 0 && client_) {
    std::lock_guard lock(sh_->mu);
    if (!sh_->final_seen) client_->forget(id_);
  }
}

void EngineStream::start(json::Value msg) {
  auto sh = sh_;
  id_ = client_->submit(std::move(msg), [sh](const json::Value& m, bool final) {
    {
      std::lock_guard lock(sh->mu);
      sh->msgs.push_back(m);
      if (final) sh->final_seen = true;
    }
    sh->cv.notify_all();
  });
}

std::optional<json::Value> EngineStream::next(std::chrono::milliseconds timeout) {
  std::unique_lock lock(sh_->mu);
  if (sh_->final_taken) return std::nullopt;
  if (!sh_->cv.wait_for(lock, timeout, [this] { return !sh_->msgs.empty(); })) return std::nullopt;
  json::Value m = std::move(sh_->msgs.front());
  sh_->msgs.pop_front();
  if (sh_->msgs.empty() && sh_->final_seen) sh_->final_taken = true;
  return m;
}

bool EngineStream::finished() const {
  std::lock_guard lock(sh_->mu);
  return sh_->final_taken;
}

void EngineStream::cancel() {
  if (cancel_sent_ || id_ < 0) return;
  cancel_sent_ = true;
  client_->cancel(id_);
}

ModelInfo current_model(const Serving& s) {
  const ModelProfile& p = s.config.profile();
  if (EngineProcess* e = s.supervisor ? s.supervisor->get("llm") : nullptr) {
    if (auto c = e->client(); c && c->connected()) return ModelInfo::from_hello(p, c->hello());
  }
  return ModelInfo::from_profile(p);
}

std::vector<std::string> llm_engine_args(const json::Value& s, const ModelProfile& p) {
  std::vector<std::string> a;
  if (!p.model.empty()) a.insert(a.end(), {"--model", p.model.string()});
  if (!p.drafter.empty()) a.insert(a.end(), {"--drafter", p.drafter.string()});
  if (!p.mmproj.empty()) a.insert(a.end(), {"--mmproj", p.mmproj.string()});
  a.insert(a.end(), {"--profile", p.id});
  a.insert(a.end(), p.args.begin(), p.args.end());
  a.insert(a.end(), {"--mode", s.at("context_mode").as_string(), "--tier-b",
                     std::to_string(s.at("telemetry").at("tier_b_every").as_int())});
  if (s.at("drafter").is_bool()) a.push_back(s.at("drafter").as_bool() ? "--drafter-on" : "--no-drafter");
  if (const auto& kv = s.at("kv_precision").as_string(); kv != "auto") a.insert(a.end(), {"--kv", kv});
  return a;
}

}  // namespace doli::server
