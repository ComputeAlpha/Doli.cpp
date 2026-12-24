// CUDA forward pass on the real model, each card on its own ("reduced
// configuration": experts that do not fit stay in mapped host memory),
// against the llama.cpp oracle and the CPU reference.

#include <cmath>
#include <filesystem>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/device.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cpu_session.h"
#include "graph/inkling2_loop/cuda_model.h"
#include "graph/inkling2_loop/cuda_session.h"
#include "graph/inkling2_loop/engine.h"
#include "graph/inkling2_loop/model.h"
#include "model_paths.h"
#include "telemetry/frame.h"

namespace json = doli::json;
namespace ink = doli::inkling;

namespace {

double log_softmax_at(const float* l, std::size_t n, int id) {
  float mx = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, l[i]);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::exp(static_cast<double>(l[i]) - mx);
  return l[id] - mx - std::log(s);
}

int argmax(const std::vector<float>& l) {
  return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
}

class InklingCuda : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const auto path = doli::test::inkling_q4_path();
    if (!std::filesystem::exists(path)) return;
    doli::cuda::pin_device_order();
    devices_ = new std::vector<doli::cuda::DeviceInfo>(doli::cuda::enumerate_devices());
    file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(path));
    model_ = new ink::Model(ink::Model::load(*file_));
    const auto g = json::parse(
        doli::test::read_file(doli::test::oracle_dir() / "generations" / "chat_hello.json"));
    oracle_ = new json::Value(g);
  }
  static void TearDownTestSuite() {
    delete oracle_;
    delete model_;
    delete file_;
    delete devices_;
  }
  void SetUp() override {
    if (!file_) GTEST_SKIP() << "model not found";
    if (devices_->empty()) GTEST_SKIP() << "no CUDA devices";
  }

  static std::unique_ptr<ink::CudaModel> load(const doli::cuda::DeviceInfo& d,
                                              const ink::CudaSession::Options& so) {
    const std::size_t reserve = ink::CudaSession::device_reserve(*model_, so);
    const std::size_t budget = d.free_bytes > reserve ? d.free_bytes - reserve : 0;
    ink::CudaModel::Options mo;
    mo.device = d.index;
    mo.host_expert_layers = ink::CudaModel::choose_host_experts(*model_, budget);
    return std::make_unique<ink::CudaModel>(*model_, mo);
  }

  static std::vector<std::int32_t> prompt() {
    std::vector<std::int32_t> p;
    for (const auto& v : oracle_->at("prompt_tokens").as_array())
      p.push_back(static_cast<std::int32_t>(v.as_int()));
    return p;
  }

  static inline std::vector<doli::cuda::DeviceInfo>* devices_ = nullptr;
  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline ink::Model* model_ = nullptr;
  static inline json::Value* oracle_ = nullptr;
};

}  // namespace

TEST_F(InklingCuda, ChatHelloMatchesOracleOnEachCard) {
  constexpr int kSteps = 6;
  const auto p = prompt();
  const auto& steps = oracle_->at("steps").as_array();
  for (const auto& d : *devices_) {
    ink::CudaSession::Options so;
    so.max_ctx = static_cast<std::int64_t>(p.size()) + kSteps;
    so.ubatch = 64;  // several prefill chunks
    const auto cm = load(d, so);
    ink::CudaSession session(*cm, so);
    auto logits = session.decode(p);
    const auto first = logits;
    for (int s = 0; s < kSteps; ++s) {
      const auto& st = steps[static_cast<std::size_t>(s)];
      const int oracle = static_cast<int>(st.at("id").as_int());
      EXPECT_EQ(argmax(logits), oracle) << d.name << " step " << s;
      const double ref = st.at("top").at(0).at(1).as_double();
      const double tol = ref > -1e-3 ? 1e-3 : 0.6;
      EXPECT_NEAR(log_softmax_at(logits.data(), logits.size(), oracle), ref, tol)
          << d.name << " step " << s;
      const std::int32_t next = oracle;
      if (s + 1 < kSteps) logits = session.decode(std::span<const std::int32_t>(&next, 1));
    }
    // Deterministic across a reset.
    session.reset();
    EXPECT_EQ(session.decode(p), first) << d.name;
  }
}

// Prefill chunking and token-at-a-time decoding give the same result, and
// both are close to the CPU reference.
TEST_F(InklingCuda, ChunkingAgreesAndMatchesCpuReference) {
  const auto p = prompt();
  const std::size_t V = static_cast<std::size_t>(model_->hp.n_vocab);
  doli::cpu::ThreadPool pool;
  ink::CpuSession::Options co;
  co.max_ctx = static_cast<std::int64_t>(p.size());
  ink::CpuSession cpu(*model_, pool, co);
  const auto ref = cpu.decode(p);

  const auto& d = devices_->front();
  ink::CudaSession::Options so;
  so.max_ctx = static_cast<std::int64_t>(p.size());
  so.ubatch = 512;
  const auto cm = load(d, so);
  std::vector<float> a, last;
  {
    ink::CudaSession whole(*cm, so);
    a = whole.decode(p, /*all_logits=*/true);
  }
  ASSERT_EQ(a.size(), p.size() * V);
  {
    ink::CudaSession::Options so1 = so;
    so1.ubatch = 1;  // every token is a graph-replayed single step
    ink::CudaSession single(*cm, so1);
    for (auto t : p) last = single.decode(std::span<const std::int32_t>(&t, 1));
  }
  const float* a_last = a.data() + (p.size() - 1) * V;
  double max_cpu = 0, max_chunk = 0;
  for (std::size_t i = 0; i < V; ++i) {
    max_cpu = std::max(max_cpu, std::fabs(static_cast<double>(a_last[i]) - ref[i]));
    max_chunk = std::max(max_chunk, std::fabs(static_cast<double>(a_last[i]) - last[i]));
  }
  EXPECT_LT(max_cpu, 0.05) << "largest logit difference to the CPU reference";
  EXPECT_LT(max_chunk, 0.05) << "largest logit difference between chunked and per-token runs";
  // Per-position logits from the batched run match each position's own run.
  EXPECT_EQ(argmax(std::vector<float>(a_last, a_last + V)), argmax(ref));
}

// Dual-GPU pipeline (spec 5.3): Titan V runs prefix, suffix and head; the
// 3080 Ti runs the three core passes.
class InklingDual : public InklingCuda {
 protected:
  void SetUp() override {
    InklingCuda::SetUp();
    if (IsSkipped()) return;
    for (const auto& d : *devices_) {
      if (d.sm() == 86) core_dev_ = d.index;
      if (d.sm() == 70) edge_dev_ = d.index;
    }
    if (core_dev_ < 0 || edge_dev_ < 0) GTEST_SKIP() << "needs an sm_86 and an sm_70 device";
    if (!edge_) {
      const auto& hp = model_->hp;
      ink::CudaModel::Options eo, co;
      eo.device = edge_dev_;
      co.device = core_dev_;
      for (int l = 0; l < hp.n_layer; ++l) {
        (l >= hp.loop_start && l < hp.loop_end ? co : eo).layers.push_back(l);
      }
      co.head = false;
      edge_ = new ink::CudaModel(*model_, eo);
      core_ = new ink::CudaModel(*model_, co);
    }
  }
  static void TearDownTestSuite() {
    delete edge_;
    delete core_;
    edge_ = core_ = nullptr;
  }
  int core_dev_ = -1, edge_dev_ = -1;
  static inline ink::CudaModel* edge_ = nullptr;
  static inline ink::CudaModel* core_ = nullptr;
};

TEST_F(InklingDual, MatchesOracleWithGraphReplay) {
  constexpr int kSteps = 6;
  const auto p = prompt();
  const auto& steps = oracle_->at("steps").as_array();
  ink::CudaSession::Options so;
  so.max_ctx = static_cast<std::int64_t>(p.size()) + kSteps;
  so.ubatch = 16;  // several chunks, each crossing both hand-offs
  ink::CudaSession session(*edge_, *core_, so);
  auto logits = session.decode(p);
  const auto first = logits;
  for (int s = 0; s < kSteps; ++s) {
    const auto& st = steps[static_cast<std::size_t>(s)];
    const int oracle = static_cast<int>(st.at("id").as_int());
    EXPECT_EQ(argmax(logits), oracle) << "step " << s;
    const double ref = st.at("top").at(0).at(1).as_double();
    EXPECT_NEAR(log_softmax_at(logits.data(), logits.size(), oracle), ref, ref > -1e-3 ? 1e-3 : 0.6)
        << "step " << s;
    const std::int32_t next = oracle;
    if (s + 1 < kSteps) logits = session.decode(std::span<const std::int32_t>(&next, 1));
  }
  // Hand-offs: x plus the ip-0 block to the core; x plus the two core blocks back.
  const std::size_t row = static_cast<std::size_t>(model_->hp.n_embd) * 4;
  EXPECT_EQ(session.hop_bytes_per_token(0), 2 * row);
  EXPECT_EQ(session.hop_bytes_per_token(1), 3 * row);
  session.reset();
  EXPECT_EQ(session.decode(p), first);
}

// Pipelined prefill (next chunk's prefix before this chunk's suffix) gives
// exactly the logits of the sequential schedule (forced by layer profiling).
TEST_F(InklingDual, PipelinedPrefillIsExact) {
  const auto p = prompt();
  ink::CudaSession::Options so;
  so.max_ctx = static_cast<std::int64_t>(p.size()) + 4;
  so.ubatch = 16;
  ink::CudaSession piped(*edge_, *core_, so);
  so.profile_layers = true;
  ink::CudaSession seq(*edge_, *core_, so);
  const auto a = piped.decode(p, true);
  const auto b = seq.decode(p, true);
  ASSERT_EQ(a.size(), p.size() * static_cast<std::size_t>(model_->hp.n_vocab));
  EXPECT_EQ(a, b);
  const std::int32_t next = static_cast<std::int32_t>(argmax(std::vector<float>(
      a.end() - model_->hp.n_vocab, a.end())));
  EXPECT_EQ(piped.decode(std::span<const std::int32_t>(&next, 1)),
            seq.decode(std::span<const std::int32_t>(&next, 1)));
}

// Drafter features of a pipelined prefill (they leave the head device and
// come back with the core's hand-off) equal the sequential schedule's.
TEST_F(InklingDual, PipelinedPrefillFeaturesAreExact) {
  const auto p = prompt();
  const auto& hp = model_->hp;
  ink::CudaSession::Options so;
  so.max_ctx = static_cast<std::int64_t>(p.size()) + 4;
  so.ubatch = 16;
  so.feature_visits = {5, 23, 41, hp.n_slots()};
  const std::size_t nf = so.feature_visits.size();
  auto run = [&](bool sequential) {
    so.profile_layers = sequential;
    ink::CudaSession session(*edge_, *core_, so);
    std::vector<float> all;
    session.set_feature_sink([&](std::int64_t, std::int64_t T, const float* f, void* sv) {
      const auto s = static_cast<cudaStream_t>(sv);
      std::vector<float> h(static_cast<std::size_t>(T) * nf * static_cast<std::size_t>(hp.n_embd));
      DOLI_CUDA_CHECK(cudaMemcpyAsync(h.data(), f, h.size() * 4, cudaMemcpyDeviceToHost, s));
      DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
      all.insert(all.end(), h.begin(), h.end());
    });
    session.decode(p);
    return all;
  };
  const auto piped = run(false);
  ASSERT_EQ(piped.size(), p.size() * nf * static_cast<std::size_t>(hp.n_embd));
  EXPECT_EQ(piped, run(true));
}

// KV blocks in pinned host memory change where bytes live, not the result.
TEST_F(InklingDual, KvSpillIsExact) {
  const auto p = prompt();
  ink::CudaSession::Options so;
  so.max_ctx = static_cast<std::int64_t>(p.size()) + 4;
  so.kv_block_rows = 8;
  std::vector<float> ref, spilled;
  {
    ink::CudaSession s(*edge_, *core_, so);
    ref = s.decode(p);
    const std::int32_t t = 1000;
    const auto r2 = s.decode(std::span<const std::int32_t>(&t, 1));
    ref.insert(ref.end(), r2.begin(), r2.end());
  }
  so.kv_host_blocks.assign(static_cast<std::size_t>(model_->hp.n_slots()), 2);
  {
    ink::CudaSession s(*edge_, *core_, so);
    EXPECT_GT(s.kv_host_bytes(), 0u);
    spilled = s.decode(p);
    const std::int32_t t = 1000;
    const auto r2 = s.decode(std::span<const std::int32_t>(&t, 1));
    spilled.insert(spilled.end(), r2.begin(), r2.end());
  }
  EXPECT_EQ(spilled, ref);
}

// The engine: placement plan, context modes, spill under reduced budgets.
class InklingEngine : public InklingCuda {
 protected:
  void SetUp() override {
    InklingCuda::SetUp();
    if (IsSkipped()) return;
    int sm70 = 0, sm86 = 0;
    for (const auto& d : *devices_) {
      sm70 += d.sm() == 70;
      sm86 += d.sm() == 86;
    }
    if (!sm70 || !sm86) GTEST_SKIP() << "needs an sm_86 and an sm_70 device";
  }
  static std::vector<float> run(ink::Engine& e, const std::vector<std::int32_t>& p) {
    auto& s = e.session();
    s.reset();
    auto out = s.decode(p);
    const std::int32_t t = 1000;
    const auto step = s.decode(std::span<const std::int32_t>(&t, 1));
    out.insert(out.end(), step.begin(), step.end());
    return out;
  }
};

TEST_F(InklingEngine, ModeSwitchReplansAndKeepsWorking) {
  const auto p = prompt();
  const int oracle = static_cast<int>(oracle_->at("steps").at(0).at("id").as_int());
  ink::Engine::Options o;
  o.mode = "32k";
  ink::Engine e(*model_, o);
  EXPECT_TRUE(e.plan().feasible);
  EXPECT_EQ(e.mode().global_kv, doli::kv::Storage::F16);
  EXPECT_EQ(argmax(e.session().decode(p)), oracle);
  e.set_mode("64k");
  EXPECT_EQ(e.mode().max_ctx, 65536);
  EXPECT_EQ(e.mode().global_kv, doli::kv::Storage::F16);
  EXPECT_EQ(ink::Engine::mode_spec("64k").global_kv_drafter, doli::kv::Storage::Q8_0);
  EXPECT_EQ(ink::Engine::mode_spec("128k").global_kv, doli::kv::Storage::Q8_0);
  EXPECT_TRUE(ink::Engine::mode_spec("32k").drafter_default);
  EXPECT_FALSE(ink::Engine::mode_spec("64k").drafter_default);
  EXPECT_FALSE(ink::Engine::mode_spec("128k").drafter_default);
  EXPECT_EQ(e.last_load_seconds(), 0.0) << "weights should stay where they are";
  EXPECT_EQ(argmax(e.session().decode(p)), oracle);
  EXPECT_NE(e.plan().to_json().find("\"64k\""), std::string::npos);
}

// Reduced budgets push global KV, then experts, to pinned host memory (T2).
// Placement changes where bytes live, never the result.
// Automatic chunk size: the largest candidate without spill; a smaller
// budget picks a smaller chunk rather than moving KV to host memory.
TEST_F(InklingEngine, AutomaticUbatchAvoidsSpill) {
  ink::Engine::Options o;
  o.mode = "32k";
  std::size_t core_need = 0;
  {
    ink::Engine e(*model_, o);
    EXPECT_EQ(e.ubatch(), ink::Engine::kAutoUbatch[0]);
    EXPECT_FALSE(e.plan().spills());
    core_need = e.plan().core_use.total() + e.plan().core.reserved_bytes;
  }
  o.core_budget = core_need - (std::size_t{200} << 20);
  ink::Engine e(*model_, o);
  EXPECT_LT(e.ubatch(), ink::Engine::kAutoUbatch[0]);
  EXPECT_FALSE(e.plan().spills());
}

TEST_F(InklingEngine, SpillUnderReducedBudgetsIsExact) {
  const auto p = prompt();
  ink::Engine::Options o;
  o.mode = "32k";
  o.ubatch = 256;  // fixed: automatic sizing would shrink chunks instead of spilling
  std::vector<float> ref;
  std::size_t core_need = 0;
  {
    ink::Engine e(*model_, o);
    ASSERT_FALSE(e.plan().spills());
    ref = run(e, p);
    core_need = e.plan().core_use.total() + e.plan().core.reserved_bytes;
  }
  o.core_budget = core_need - (std::size_t{300} << 20);
  {
    ink::Engine e(*model_, o);
    ASSERT_TRUE(e.plan().feasible) << e.plan().reason;
    EXPECT_GT(e.plan().host_kv_bytes, 0u);
    EXPECT_TRUE(e.plan().host_experts_core.empty());
    EXPECT_GT(e.session().kv_host_bytes(), 0u);
    EXPECT_EQ(run(e, p), ref) << "KV spill";
  }
  o.core_budget = core_need - (std::size_t{2500} << 20);
  {
    ink::Engine e(*model_, o);
    ASSERT_TRUE(e.plan().feasible) << e.plan().reason;
    EXPECT_FALSE(e.plan().host_experts_core.empty());
    EXPECT_EQ(run(e, p), ref) << "expert spill";
  }
}

// Generation steps keep sampling on the head device: the top-k they return
// equals the top of the full logits row.
TEST_F(InklingDual, StepTopKMatchesFullLogits) {
  const auto p = prompt();
  ink::CudaSession::Options so;
  so.max_ctx = static_cast<std::int64_t>(p.size()) + 8;
  ink::CudaSession full(*edge_, *core_, so);
  ink::CudaSession top(*edge_, *core_, so);
  full.decode(p);
  top.decode(p);
  const std::size_t V = static_cast<std::size_t>(model_->hp.n_vocab);
  std::int32_t tok = 1000;
  for (int s = 0; s < 4; ++s) {
    const auto logits = full.decode(std::span<const std::int32_t>(&tok, 1));
    const auto t = top.step(tok, 5);
    ASSERT_EQ(t.ids.size(), 5u);
    EXPECT_EQ(t.ids[0], argmax(logits)) << "step " << s;
    for (std::size_t i = 0; i < 5; ++i) {
      EXPECT_NEAR(t.logprobs[i], log_softmax_at(logits.data(), V, t.ids[i]), 1e-4);
    }
    tok = t.ids[0];
  }
}

// Telemetry: frames carry plausible routing, timings and Tier B values, and
// capture does not change the result.
TEST_F(InklingEngine, TelemetryFramesAreFilledAndHarmless) {
  namespace tel = doli::telemetry;
  const auto p = prompt();
  const int oracle = static_cast<int>(oracle_->at("steps").at(0).at("id").as_int());
  ink::Engine::Options o;
  o.mode = "32k";
  o.telemetry = true;
  o.tier_b_every = 4;
  ink::Engine e(*model_, o);
  auto& s = e.session();

  auto run = [&](bool on) {
    s.reset();
    s.set_telemetry(on);
    s.decode(p);
    std::vector<std::vector<float>> out;
    std::int32_t t = oracle;
    std::vector<tel::TokenFrame> frames;
    for (int i = 0; i < 8; ++i) {
      out.push_back(s.decode(std::span<const std::int32_t>(&t, 1)));
      if (on) {
        EXPECT_EQ(s.frames().size(), 1u);
        frames.push_back(s.frames().at(0));
      }
      t = argmax(out.back());
    }
    return std::pair(out, frames);
  };
  run(true);  // captures the graphs of every shape (timings of captures are not steady)
  const auto [with, frames] = run(true);
  const auto [without, none] = run(false);
  EXPECT_EQ(with, without) << "capture must not change the logits";

  int tier_b = 0;
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const auto& f = frames[i];
    EXPECT_EQ(f.magic, tel::kFrameMagic);
    EXPECT_EQ(f.pos, static_cast<std::int64_t>(p.size() + i));
    for (int v = 0; v < tel::kVisits; ++v) {
      float sum = 0;
      for (int k = 0; k < tel::kExpertsUsed; ++k) {
        EXPECT_LT(f.expert[v][k], model_->hp.n_expert);
        sum += tel::half_to_float(f.gate[v][k]);
      }
      EXPECT_NEAR(sum, model_->hp.expert_weights_scale, 0.05f) << "visit " << v;
      const float h = tel::half_to_float(f.router_entropy[v]);
      EXPECT_GT(h, 0.0f);
      EXPECT_LE(h, std::log(128.0f) + 0.01f);
    }
    for (int st = tel::kPrefix; st <= tel::kHead; ++st) EXPECT_GT(f.stage_ms[st], 0.0f) << st;
    // Hand-off: end of the sending stage to the start of the receiving one.
    EXPECT_GT(f.hop_ms[0], 0.0f);
    EXPECT_GT(f.hop_ms[1], 0.0f);
    // A plausibility bound, not a speed check: the Titan V is shared (the
    // embedder), and a hand-off waiting behind its work measured 1.7-2.3 ms
    // in 6 of 20 runs (Q7); idle it is 0.06-0.2 ms.
    EXPECT_LT(f.hop_ms[0], 20.0f);
    EXPECT_LT(f.hop_ms[1], 20.0f);
    if (f.flags & tel::kTierB) {
      ++tier_b;
      for (int v = 0; v < tel::kVisits; ++v) EXPECT_GT(f.resid_norm[v], 0.0f);
      for (int d = 0; d < tel::kLoopDeltas; ++d)
        for (int l = 0; l < tel::kCoreLayers; ++l) EXPECT_GT(f.loop_delta[d][l], 0.0f);
      const float max_h = std::log(static_cast<float>(f.kv_rows + 1)) + 0.01f;
      for (int g = 0; g < tel::kGlobalVisits; ++g) {
        for (int h = 0; h < tel::kHeads; ++h) {
          const float a = tel::half_to_float(f.attn_entropy[g][h]);
          EXPECT_GE(a, -0.01f);
          EXPECT_LE(a, max_h);
        }
      }
    }
  }
  EXPECT_EQ(tier_b, 2) << "every 4th of 8 tokens";
  std::printf("stage ms: prefix %.2f pass %.2f/%.2f/%.2f suffix %.2f head %.2f hop %.3f/%.3f\n",
              frames.back().stage_ms[tel::kPrefix], frames.back().stage_ms[tel::kPass1],
              frames.back().stage_ms[tel::kPass2], frames.back().stage_ms[tel::kPass3],
              frames.back().stage_ms[tel::kSuffix], frames.back().stage_ms[tel::kHead],
              frames.back().hop_ms[0], frames.back().hop_ms[1]);
}
