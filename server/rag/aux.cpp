#include "rag/aux.h"

#include <cstdio>
#include <thread>

#include "common/json.h"
#include "gen/serving.h"
#include "supervisor/engine_client.h"
#include "supervisor/supervisor.h"

namespace doli::server::rag {

namespace {

// Runs one aux job to its `result`; nullopt when cancelled.
std::optional<json::Value> run_job(const std::shared_ptr<EngineClient>& c, json::Value msg,
                                   const std::function<bool()>& cancelled) {
  EngineStream es(c);
  es.start(std::move(msg));
  for (;;) {
    if (cancelled && cancelled()) es.cancel();
    auto m = es.next(std::chrono::milliseconds(20));
    if (!m) {
      if (es.finished()) throw EngineError(kErrDisconnected, "the aux engine stream ended");
      continue;
    }
    const std::string& type = m->at("type").as_string();
    if (type == "result") return *m;
    if (type == "error") {
      const std::string code = m->find("code") ? m->at("code").as_string() : std::string("engine_error");
      if (code == "cancelled") return std::nullopt;
      throw EngineError(code, m->find("message") ? m->at("message").as_string() : code);
    }
    if (type == "done") {  // a cancelled job ends with done
      return std::nullopt;
    }
  }
}

}  // namespace

std::shared_ptr<EngineClient> aux_client(Supervisor* s, std::chrono::milliseconds timeout,
                                         const std::function<bool()>& cancelled) {
  EngineProcess* p = s ? s->get("aux") : nullptr;
  if (!p) return nullptr;
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  for (;;) {
    const EngineStatus st = p->status();
    if (st.state == EngineState::kReady) {
      auto c = p->client();
      if (c && c->connected()) return c;
    }
    if (st.state == EngineState::kStopped || st.state == EngineState::kFailed) return nullptr;
    if (std::chrono::steady_clock::now() >= deadline || (cancelled && cancelled())) return nullptr;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

int AuxModels::count_tokens(const std::string& text) {
  json::Value req = json::Object{};
  req.set("type", "tokenize");
  req.set("text", text);
  req.set("special", false);
  return static_cast<int>(c_->call(req, std::chrono::seconds(30)).at("tokens").size());
}

std::optional<std::vector<std::vector<float>>> AuxModels::embed(const std::vector<std::string>& texts,
                                                                const std::function<bool()>& cancelled) {
  json::Value req = json::Object{};
  req.set("type", "embed");
  json::Value arr = json::Array{};
  for (const auto& t : texts) arr.push_back(t);
  req.set("texts", arr);
  const auto r = run_job(c_, req, cancelled);
  if (!r) return std::nullopt;
  const auto& embs = r->at("embeddings");
  if (!embs.is_array() || embs.size() != texts.size())
    throw EngineError(kErrProtocol, "embed returned " + std::to_string(embs.size()) + " vectors for " +
                                        std::to_string(texts.size()) + " texts");
  std::vector<std::vector<float>> out;
  out.reserve(texts.size());
  for (const auto& e : embs.as_array()) {
    std::vector<float> v;
    v.reserve(e.size());
    for (const auto& x : e.as_array()) v.push_back(static_cast<float>(x.as_double()));
    out.push_back(std::move(v));
  }
  return out;
}

std::optional<std::vector<double>> AuxModels::rerank(const std::string& query, const std::vector<std::string>& documents,
                                                     const std::function<bool()>& cancelled) {
  json::Value req = json::Object{};
  req.set("type", "rerank");
  req.set("query", query);
  json::Value arr = json::Array{};
  for (const auto& d : documents) arr.push_back(d);
  req.set("documents", arr);
  const auto r = run_job(c_, req, cancelled);
  if (!r) return std::nullopt;
  const auto& sc = r->at("scores");
  if (!sc.is_array() || sc.size() != documents.size())
    throw EngineError(kErrProtocol, "rerank returned " + std::to_string(sc.size()) + " scores for " +
                                        std::to_string(documents.size()) + " documents");
  std::vector<double> out;
  for (const auto& x : sc.as_array()) out.push_back(x.as_double());
  return out;
}

std::string vector_literal(const std::vector<float>& v) {
  std::string s = "[";
  char buf[32];
  for (std::size_t i = 0; i < v.size(); ++i) {
    std::snprintf(buf, sizeof buf, i ? ",%.7g" : "%.7g", static_cast<double>(v[i]));
    s += buf;
  }
  s += "]";
  return s;
}

}  // namespace doli::server::rag
