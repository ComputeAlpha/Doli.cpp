// Contract tests: the server's IPC client and supervisor against the real
// doli-engine (docs/contracts/ipc.md). Built twice: with
// DOLI_CONTRACT_ROLE_AUX (label cpu-model, Qwen3 models) and with
// DOLI_CONTRACT_ROLE_LLM (label gpu, Inkling 2 Mini on both cards).

#include <gtest/gtest.h>

#include <cmath>
#include <future>
#include <mutex>

#include "supervisor/engine_client.h"
#include "supervisor/supervisor.h"
#include "test_support.h"
#include "tests/model_paths.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

json::Value msg(const std::string& type) {
  json::Value m = json::Object{};
  m.set("type", type);
  return m;
}

[[maybe_unused]] json::Value user_messages(const std::string& text) {
  json::Value m = json::Object{};
  m.set("role", "user");
  m.set("content", text);
  return json::Array{m};
}

[[maybe_unused]] std::vector<std::int64_t> ints(const json::Value& a) {
  std::vector<std::int64_t> out;
  for (const auto& v : a.as_array()) out.push_back(v.as_int());
  return out;
}
[[maybe_unused]] json::Value int_array(const std::vector<std::int64_t>& v) {
  json::Array a;
  for (auto x : v) a.emplace_back(x);
  return a;
}

struct Stream {
  std::mutex mu;
  std::vector<json::Value> msgs;
  std::promise<json::Value> final_msg;
  std::shared_future<json::Value> fut = final_msg.get_future().share();
  EngineClient::Handler handler() {
    return [this](const json::Value& m, bool final) {
      {
        std::lock_guard lk(mu);
        msgs.push_back(m);
      }
      if (final) final_msg.set_value(m);
    };
  }
  std::size_t tokens() {
    std::lock_guard lk(mu);
    std::size_t n = 0;
    for (const auto& m : msgs) n += m.at("type").as_string() == "token";
    return n;
  }
  json::Value wait(std::chrono::milliseconds t) {
    if (fut.wait_for(t) != std::future_status::ready) throw std::runtime_error("no final message");
    return fut.get();
  }
};

// One supervised engine for the whole suite: loading is the slow part.
class Contract : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    dir_ = new test::TempDir();
    cfg_ = new EnginesConfig();
    cfg_->binary = test::engine_bin();
    cfg_->socket_dir = dir_->path();
    cfg_->log_dir = dir_->path() / "logs";
    cfg_->runs_dir = dir_->path() / "runs";
    cfg_->ping_interval = 1000ms;
    cfg_->ping_timeout = 500ms;
    cfg_->restart.backoff_initial = 100ms;
    cfg_->llm.enabled = role() == "llm";
    cfg_->aux.enabled = role() == "aux";
    cfg_->llm.startup_timeout = 300'000ms;
    cfg_->aux.startup_timeout = 60'000ms;
    proc_ = new EngineProcess(*cfg_, role() == "llm" ? cfg_->llm : cfg_->aux);
  }
  static void TearDownTestSuite() {
    delete proc_;
    delete cfg_;
    delete dir_;
  }
  void SetUp() override {
    if (!models_present()) GTEST_SKIP() << "model files missing under " << doli::test::model_dir();
    if (!started_) {
      proc_->start();
      started_ = true;
    }
    ASSERT_TRUE(proc_->wait_ready(role() == "llm" ? 300s : 60s)) << json::dump(proc_->status().to_json());
    client_ = proc_->client();
    ASSERT_TRUE(client_);
  }

  static std::string role() {
#ifdef DOLI_CONTRACT_ROLE_LLM
    return "llm";
#else
    return "aux";
#endif
  }
  static bool models_present() {
    namespace fs = std::filesystem;
    if (role() == "llm") return fs::exists(doli::test::inkling_q4_path());
    return fs::exists(doli::test::qwen3_embed_path()) && fs::exists(doli::test::qwen3_rerank_path());
  }

  static inline test::TempDir* dir_ = nullptr;
  static inline EnginesConfig* cfg_ = nullptr;
  static inline EngineProcess* proc_ = nullptr;
  static inline bool started_ = false;
  std::shared_ptr<EngineClient> client_;
};

#ifdef DOLI_CONTRACT_ROLE_AUX

TEST_F(Contract, AuxHello) {
  const auto& h = client_->hello();
  EXPECT_EQ(h.at("role").as_string(), "aux");
  EXPECT_EQ(h.at("protocol").as_int(), 1);
  EXPECT_EQ(h.at("embedding_dim").as_int(), 1024);
  EXPECT_EQ(client_->peer_pid(), proc_->status().pid);
}

TEST_F(Contract, AuxEmbed) {
  auto m = msg("embed");
  m.set("texts", json::Array{"The cat sat on the mat.", "Doli runs on two GPUs."});
  const auto r = client_->call(m, 30s);
  const auto& e = r.at("embeddings");
  ASSERT_EQ(e.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_EQ(e.at(i).size(), 1024u);
    double norm = 0;
    for (const auto& x : e.at(i).as_array()) norm += x.as_double() * x.as_double();
    EXPECT_NEAR(std::sqrt(norm), 1.0, 1e-3);
  }
  EXPECT_EQ(r.at("tokens").size(), 2u);
}

TEST_F(Contract, AuxRerankPrefersTheRelevantDocument) {
  auto m = msg("rerank");
  m.set("query", "How long does the LLM engine take to restart?");
  m.set("documents", json::Array{"Bananas are rich in potassium.",
                                 "The LLM engine restarts in about 3.6 seconds after a crash.",
                                 "PostgreSQL stores the chat history."});
  const auto r = client_->call(m, 60s);
  const auto& s = r.at("scores");
  ASSERT_EQ(s.size(), 3u);
  for (const auto& x : s.as_array()) {
    EXPECT_GE(x.as_double(), 0.0);
    EXPECT_LE(x.as_double(), 1.0);
  }
  EXPECT_GT(s.at(1).as_double(), s.at(0).as_double());
  EXPECT_GT(s.at(1).as_double(), s.at(2).as_double());
}

TEST_F(Contract, AuxRejectsLlmOps) {
  try {
    client_->call(msg("generate"), 5s);
    FAIL();
  } catch (const EngineError& e) {
    EXPECT_EQ(e.code(), "unknown_op");
  }
}

TEST_F(Contract, AuxCancelQueuedJob) {
  std::vector<json::Value> texts;
  for (int i = 0; i < 64; ++i) texts.emplace_back(std::string(400, static_cast<char>('a' + i % 26)));
  auto big = msg("embed");
  big.set("texts", json::Array(texts.begin(), texts.end()));
  Stream first, second;
  client_->submit(big, first.handler());
  const auto id2 = client_->submit(big, second.handler());
  client_->cancel(id2);
  const auto d = second.wait(30s);
  EXPECT_EQ(d.at("type").as_string(), "done");
  EXPECT_EQ(d.at("stop_reason").as_string(), "cancelled");
  EXPECT_EQ(first.wait(120s).at("type").as_string(), "result");
}

TEST_F(Contract, AuxKillAndRestart) {
  const auto before = proc_->status();
  const auto t0 = Clock::now();
  ::kill(before.pid, SIGKILL);
  ASSERT_TRUE(test::eventually([&] { return !client_->connected(); }, 2000ms));
  ASSERT_TRUE(test::eventually(
      [&] {
        auto s = proc_->status();
        return s.state == EngineState::kReady && s.pid != before.pid;
      },
      30'000ms));
  const double s = std::chrono::duration<double>(Clock::now() - t0).count();
  std::printf("[ metric ] aux kill -9 to ready: %.2f s\n", s);
  EXPECT_EQ(proc_->status().starts, before.starts + 1);
  auto fresh = proc_->client();
  ASSERT_TRUE(fresh);
  EXPECT_EQ(fresh->call(msg("ping"), 2s).at("type").as_string(), "pong");
}

#endif  // DOLI_CONTRACT_ROLE_AUX

#ifdef DOLI_CONTRACT_ROLE_LLM

TEST_F(Contract, LlmHello) {
  const auto& h = client_->hello();
  EXPECT_EQ(h.at("role").as_string(), "llm");
  EXPECT_EQ(h.at("protocol").as_int(), 1);
  EXPECT_GT(h.at("max_ctx").as_int(), 0);
  EXPECT_TRUE(h.find("eos") != nullptr);
  std::printf("[ metric ] llm load (spawn to hello): %.2f s, mode %s\n", proc_->status().load_s,
              json::dump(h.at("mode")).c_str());
}

TEST_F(Contract, LlmGenerateStreamsAndReusesThePrefix) {
  auto render = msg("render");
  render.set("messages", user_messages("Name three primary colours."));
  const auto prompt = ints(client_->call(render, 10s).at("tokens"));
  ASSERT_FALSE(prompt.empty());

  auto sampling = json::Value(json::Object{});
  sampling.set("temperature", 0.0);
  auto g = msg("generate");
  g.set("prompt", int_array(prompt));
  g.set("max_tokens", 24);
  g.set("sampling", sampling);
  Stream s1;
  client_->submit(g, s1.handler());
  const auto d1 = s1.wait(120s);
  ASSERT_EQ(d1.at("type").as_string(), "done") << json::dump(d1);
  const auto out = ints(d1.at("output"));
  EXPECT_EQ(s1.tokens(), out.size());
  EXPECT_GT(d1.at("timings").at("decode_tps").as_double(), 0.0);
  {
    std::lock_guard lk(s1.mu);
    EXPECT_EQ(s1.msgs.front().at("type").as_string(), "started");
    EXPECT_EQ(s1.msgs.front().at("prompt_tokens").as_int(), static_cast<std::int64_t>(prompt.size()));
  }

  // Next turn: previous prompt + previous output + new tokens (contract,
  // "Prefix reuse").
  auto tok = msg("tokenize");
  tok.set("text", "\nThanks.");
  const auto extra = ints(client_->call(tok, 5s).at("tokens"));
  std::vector<std::int64_t> next = prompt;
  next.insert(next.end(), out.begin(), out.end());
  next.insert(next.end(), extra.begin(), extra.end());
  auto g2 = msg("generate");
  g2.set("prompt", int_array(next));
  g2.set("max_tokens", 4);
  g2.set("sampling", sampling);
  Stream s2;
  client_->submit(g2, s2.handler());
  const auto d2 = s2.wait(120s);
  ASSERT_EQ(d2.at("type").as_string(), "done") << json::dump(d2);
  EXPECT_GE(d2.at("reused_tokens").as_int(), static_cast<std::int64_t>(prompt.size() + out.size() - 1));
}

TEST_F(Contract, LlmCancelWithinOneToken) {
  auto g = msg("generate");
  g.set("messages", user_messages("Write a long story about a lighthouse keeper."));
  g.set("max_tokens", 2000);
  g.set("reuse_prefix", false);
  Stream s;
  const auto id = client_->submit(g, s.handler());
  ASSERT_TRUE(test::eventually([&] { return s.tokens() >= 5; }, 120'000ms));
  const auto at_cancel = s.tokens();
  const auto t0 = Clock::now();
  client_->cancel(id);
  const auto d = s.wait(5s);
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  ASSERT_EQ(d.at("type").as_string(), "done");
  EXPECT_EQ(d.at("stop_reason").as_string(), "cancelled");
  EXPECT_LE(s.tokens() - at_cancel, 3u);
  EXPECT_LT(ms, 500.0);
  std::printf("[ metric ] llm cancel to done: %.1f ms, %zu token(s) after cancel\n", ms, s.tokens() - at_cancel);
}

TEST_F(Contract, LlmControlOpsAnswerDuringGeneration) {
  auto g = msg("generate");
  g.set("messages", user_messages("Count from one to one hundred in words."));
  g.set("max_tokens", 400);
  Stream s;
  const auto id = client_->submit(g, s.handler());
  ASSERT_TRUE(test::eventually([&] { return s.tokens() >= 2; }, 120'000ms));
  const auto t0 = Clock::now();
  const auto pong = client_->call(msg("ping"), 2s);
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  EXPECT_EQ(pong.at("state").as_string(), "busy");
  std::printf("[ metric ] llm ping while decoding: %.2f ms\n", ms);
  client_->cancel(id);
  s.wait(5s);
}

TEST_F(Contract, LlmDisconnectCancelsTheJob) {
  // A second connection, as a chat request would use; closing it must free
  // the engine.
  auto other = EngineClient::connect(cfg_->socket_path("llm").string(), "llm", 5s);
  auto g = msg("generate");
  g.set("messages", user_messages("Describe the ocean in great detail."));
  g.set("max_tokens", 2000);
  Stream s;
  other->submit(g, s.handler());
  ASSERT_TRUE(test::eventually([&] { return s.tokens() >= 2; }, 120'000ms));
  other->close();
  EXPECT_EQ(s.wait(1s).at("code").as_string(), kErrDisconnected);
  ASSERT_TRUE(test::eventually(
      [&] { return client_->call(msg("ping"), 2s).at("state").as_string() == "idle"; }, 2000ms));
}

TEST_F(Contract, LlmKillMidGenerationAndRestart) {
  auto g = msg("generate");
  g.set("messages", user_messages("Tell me about the history of bread."));
  g.set("max_tokens", 2000);
  Stream s;
  client_->submit(g, s.handler());
  ASSERT_TRUE(test::eventually([&] { return s.tokens() >= 2; }, 120'000ms));
  const auto before = proc_->status();
  const auto t0 = Clock::now();
  ::kill(before.pid, SIGKILL);
  const auto d = s.wait(2s);
  EXPECT_EQ(d.at("type").as_string(), "error");
  EXPECT_EQ(d.at("code").as_string(), kErrDisconnected);
  ASSERT_TRUE(test::eventually(
      [&] {
        auto st = proc_->status();
        return st.state == EngineState::kReady && st.pid != before.pid;
      },
      300'000ms));
  const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
  std::printf("[ metric ] llm kill -9 to ready: %.2f s\n", sec);
  auto fresh = proc_->client();
  ASSERT_TRUE(fresh);
  auto g2 = msg("generate");
  g2.set("messages", user_messages("Say OK."));
  g2.set("max_tokens", 4);
  Stream s2;
  fresh->submit(g2, s2.handler());
  EXPECT_EQ(s2.wait(60s).at("type").as_string(), "done");
}

#endif  // DOLI_CONTRACT_ROLE_LLM

}  // namespace
}  // namespace doli::server
