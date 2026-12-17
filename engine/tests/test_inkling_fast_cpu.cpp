// Fast CPU session (plan H0) on the real model: against the llama.cpp oracle
// on a short chat, against the CPU reference on a longer prompt, and for
// determinism across thread counts and chunk shapes.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <filesystem>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cpu_session.h"
#include "graph/inkling2_loop/fast_cpu_session.h"
#include "graph/inkling2_loop/model.h"
#include "model_paths.h"

namespace json = doli::json;
namespace ink = doli::inkling;
namespace cpu = doli::cpu;

namespace {

double log_softmax_at(const std::vector<float>& l, std::size_t off, std::size_t n, int id) {
  float mx = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, l[off + i]);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::exp(static_cast<double>(l[off + i]) - mx);
  return l[off + static_cast<std::size_t>(id)] - mx - std::log(s);
}

int argmax(const std::vector<float>& l) {
  return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
}

std::vector<std::int32_t> tokens_of(const json::Value& v) {
  std::vector<std::int32_t> out;
  for (const auto& t : v.as_array()) out.push_back(static_cast<std::int32_t>(t.as_int()));
  return out;
}

class FastCpu : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const auto path = doli::test::inkling_q4_path();
    if (!std::filesystem::exists(path)) return;
    file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(path));
    model_ = new ink::Model(ink::Model::load(*file_));
    pool_ = new cpu::ThreadPool(0, {cpu::core_cpus(), 200});
  }
  static void TearDownTestSuite() {
    delete pool_;
    delete model_;
    delete file_;
  }
  void SetUp() override {
    if (!model_) GTEST_SKIP() << "model not found";
  }
  static json::Value generation(const char* name) {
    return json::parse(doli::test::read_file(doli::test::oracle_dir() / "generations" / (std::string(name) + ".json")));
  }
  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline ink::Model* model_ = nullptr;
  static inline cpu::ThreadPool* pool_ = nullptr;
};

}  // namespace

// Same bounds as the CPU reference's oracle test (test_inkling_cpu).
TEST_F(FastCpu, ChatHelloMatchesOracle) {
  const auto g = generation("chat_hello");
  const auto prompt = tokens_of(g.at("prompt_tokens"));
  constexpr int kSteps = 6;
  ink::FastCpuSession::Options o;
  o.max_ctx = static_cast<std::int64_t>(prompt.size()) + kSteps;
  ink::FastCpuSession session(*model_, *pool_, o);
  auto logits = session.decode(prompt);
  const auto& steps = g.at("steps").as_array();
  for (int s = 0; s < kSteps; ++s) {
    const auto& st = steps[static_cast<std::size_t>(s)];
    const int oracle = static_cast<int>(st.at("id").as_int());
    EXPECT_EQ(argmax(logits), oracle) << "step " << s;
    const double ref = st.at("top").at(0).at(1).as_double();
    const double tol = ref > -1e-3 ? 1e-3 : 0.6;
    EXPECT_NEAR(log_softmax_at(logits, 0, logits.size(), oracle), ref, tol) << "step " << s;
    const std::int32_t next = oracle;
    if (s + 1 < kSteps) logits = session.decode(std::span<const std::int32_t>(&next, 1));
  }
}

// Teacher-forced log-probabilities against the CPU reference over a prompt
// that spans several chunks and wraps the local rings.
TEST_F(FastCpu, MatchesReferenceOverChunks) {
  const auto g = generation("chat_tool_result");
  auto prompt = tokens_of(g.at("prompt_tokens"));
  const auto n = static_cast<std::int64_t>(prompt.size());
  ink::CpuSession::Options ro;
  ro.max_ctx = n + 8;
  ro.ubatch = 64;
  ink::CpuSession ref(*model_, *pool_, ro);
  ink::FastCpuSession::Options fo;
  fo.max_ctx = n + 8;
  fo.ubatch = 48;  // other chunk boundaries than the reference
  ink::FastCpuSession fast(*model_, *pool_, fo);

  // Prefill all but the last 6 tokens, then teacher-force them one by one.
  const std::int64_t split = n - 6;
  std::span<const std::int32_t> all(prompt);
  auto lr = ref.decode(all.subspan(0, static_cast<std::size_t>(split)));
  auto lf = fast.decode(all.subspan(0, static_cast<std::size_t>(split)));
  const auto V = lr.size();
  double worst = 0;
  for (std::int64_t i = split; i <= n; ++i) {
    const int id = argmax(lr);
    const double d = std::abs(log_softmax_at(lf, 0, V, id) - log_softmax_at(lr, 0, V, id));
    if (const char* dbg = std::getenv("DOLI_DEBUG_FASTCPU"); dbg && *dbg) {
      auto sorted = lr;
      std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<>());
      std::printf("pos %ld ref %d fast %d ref-gap %.3f diff %.3f\n", static_cast<long>(i), id,
                  argmax(lf), static_cast<double>(sorted[0] - sorted[1]), d);
    }
    // The M1.1 gate: no decisive flips (reference lead >= 1 nat); near ties
    // may flip. Deviation <= 0.6 on the likely token.
    if (argmax(lf) != id) {
      auto sorted = lr;
      std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<>());
      EXPECT_LT(sorted[0] - sorted[1], 1.0f) << "decisive flip at position " << i;
    }
    worst = std::max(worst, d);
    if (i == n) break;
    lr = ref.decode(all.subspan(static_cast<std::size_t>(i), 1));
    lf = fast.decode(all.subspan(static_cast<std::size_t>(i), 1));
  }
  RecordProperty("worst_logprob_diff", std::to_string(worst));
  EXPECT_LT(worst, 0.6);
}

// The thread count and the decode attention split do not change results.
TEST_F(FastCpu, DeterministicAcrossThreadCounts) {
  const auto prompt = tokens_of(generation("chat_hello").at("prompt_tokens"));
  ink::FastCpuSession::Options o;
  o.max_ctx = static_cast<std::int64_t>(prompt.size()) + 4;
  auto run = [&](cpu::ThreadPool& pool) {
    ink::FastCpuSession s(*model_, pool, o);
    auto l = s.decode(prompt);
    const std::int32_t t = static_cast<std::int32_t>(argmax(l));
    auto l2 = s.decode(std::span<const std::int32_t>(&t, 1));
    l.insert(l.end(), l2.begin(), l2.end());
    return l;
  };
  const auto a = run(*pool_);
  cpu::ThreadPool three(3);
  const auto b = run(three);
  ASSERT_EQ(a.size(), b.size());
  EXPECT_TRUE(a == b) << "results depend on the thread count";
}

TEST_F(FastCpu, StepReturnsTopKOfDecode) {
  const auto prompt = tokens_of(generation("chat_hello").at("prompt_tokens"));
  ink::FastCpuSession::Options o;
  o.max_ctx = static_cast<std::int64_t>(prompt.size()) + 4;
  ink::FastCpuSession a(*model_, *pool_, o), b(*model_, *pool_, o);
  const std::span<const std::int32_t> p(prompt);
  a.decode(p.first(p.size() - 1));
  b.decode(p.first(p.size() - 1));
  const auto logits = a.decode(p.last(1));
  const auto top = b.step(p.back(), 8);
  ASSERT_EQ(top.ids.size(), 8u);
  EXPECT_EQ(top.ids[0], argmax(logits));
  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(top.logprobs[i], log_softmax_at(logits, 0, logits.size(), top.ids[i]), 1e-4);
    if (i > 0) {
      EXPECT_GE(top.logprobs[i - 1], top.logprobs[i]);
    }
  }
  EXPECT_THROW(b.verify(p.last(1), 4), std::logic_error);
}

// Token frames (spec 6.1): one per single-token step, none for prefill;
// routing as the step's own routing (gates normalised to the expert scale),
// entropies in range, Tier B on schedule.
TEST_F(FastCpu, TelemetryFramesOnSteps) {
  namespace tel = doli::telemetry;
  const auto& hp = model_->hp;
  const auto prompt = tokens_of(generation("chat_hello").at("prompt_tokens"));
  ink::FastCpuSession::Options o;
  o.max_ctx = static_cast<std::int64_t>(prompt.size()) + 8;
  o.telemetry = true;
  o.tier_b_every = 3;
  ink::FastCpuSession s(*model_, *pool_, o);
  s.decode(prompt);
  EXPECT_TRUE(s.frames().empty()) << "prefill rows carry no frames";
  std::int32_t tok = 1000;
  int tier_b = 0;
  for (int i = 0; i < 6; ++i) {
    const auto top = s.step(tok, 4);
    ASSERT_EQ(s.frames().size(), 1u);
    const auto& f = s.frames()[0];
    EXPECT_EQ(f.magic, tel::kFrameMagic);
    EXPECT_EQ(f.token, tok);
    EXPECT_EQ(f.pos, s.n_past() - 1);
    EXPECT_EQ(f.kv_rows, s.n_past());
    EXPECT_GT(f.round_ms, 0.0f);
    float stages = 0;
    for (int k = 0; k <= tel::kHead; ++k) stages += f.stage_ms[k];
    EXPECT_GT(stages, 0.0f);
    EXPECT_LE(stages, f.round_ms * 1.01f);
    for (int v = 0; v < tel::kVisits; ++v) {
      double g = 0;
      for (int k = 0; k < tel::kExpertsUsed; ++k) {
        EXPECT_LT(f.expert[v][k], hp.n_expert);
        g += tel::half_to_float(f.gate[v][k]);
        for (int k2 = 0; k2 < k; ++k2) EXPECT_NE(f.expert[v][k], f.expert[v][k2]) << "visit " << v;
      }
      EXPECT_NEAR(g, hp.expert_weights_scale, 0.01 * hp.expert_weights_scale) << "visit " << v;
      const float h = tel::half_to_float(f.router_entropy[v]);
      EXPECT_GT(h, 0.0f);
      EXPECT_LE(h, std::log(static_cast<float>(hp.n_expert)) + 1e-2f);
    }
    if (f.flags & tel::kTierB) {
      ++tier_b;
      for (int v = 0; v < tel::kVisits; ++v) EXPECT_GT(f.resid_norm[v], 0.0f) << "visit " << v;
      for (int p = 0; p < tel::kLoopDeltas; ++p)
        for (int l = 0; l < tel::kCoreLayers; ++l) EXPECT_GT(f.loop_delta[p][l], 0.0f);
      const float hmax = std::log(static_cast<float>(f.kv_rows + 1)) + 1e-2f;  // keys and the sink
      for (int gv = 0; gv < tel::kGlobalVisits; ++gv) {
        for (int h = 0; h < tel::kHeads; ++h) {
          const float e = tel::half_to_float(f.attn_entropy[gv][h]);
          EXPECT_GE(e, -1e-3f);
          EXPECT_LE(e, hmax) << "global visit " << gv << " head " << h;
        }
      }
    }
    tok = top.ids[0];
  }
  EXPECT_EQ(tier_b, 2);
  s.set_telemetry(false);
  EXPECT_TRUE(s.frames().empty());
  s.step(tok, 4);
  EXPECT_TRUE(s.frames().empty());
}
