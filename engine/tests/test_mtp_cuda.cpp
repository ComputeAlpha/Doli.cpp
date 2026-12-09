// Speculative decoding on both GPUs: the CUDA drafter against the CPU
// reference, verify/commit against sequential decoding, and the full
// draft-verify loop against plain greedy decoding.

#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/device.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cpu_session.h"
#include "graph/inkling2_loop/engine.h"
#include "graph/inkling2_loop/model.h"
#include "model_paths.h"
#include "mtp/cpu_drafter.h"
#include "mtp/cuda_drafter.h"
#include "mtp/draft_model.h"
#include "mtp/speculative.h"
#include "runtime/generator.h"

namespace json = doli::json;
namespace ink = doli::inkling;
namespace mtp = doli::mtp;

namespace {

std::filesystem::path drafter_path() {
  return doli::test::model_dir() / "inkling-2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf";
}

std::vector<float> log_softmax(const float* l, std::size_t n) {
  float mx = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, l[i]);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::exp(static_cast<double>(l[i]) - mx);
  std::vector<float> out(n);
  const double lse = mx + std::log(s);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<float>(l[i] - lse);
  return out;
}

class Spec : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!std::filesystem::exists(doli::test::inkling_q4_path()) ||
        !std::filesystem::exists(drafter_path()))
      return;
    doli::cuda::pin_device_order();
    if (doli::cuda::enumerate_devices().size() < 2) return;
    tf_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(doli::test::inkling_q4_path()));
    df_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(drafter_path()));
    target_ = new ink::Model(ink::Model::load(*tf_));
    dm_ = new mtp::DraftModel(mtp::DraftModel::load(*df_, *target_));
    const auto g = json::parse(
        doli::test::read_file(doli::test::oracle_dir() / "generations" / "chat_code.json"));
    for (const auto& v : g.at("prompt_tokens").as_array())
      prompt_.push_back(static_cast<std::int32_t>(v.as_int()));
    for (const auto& st : g.at("steps").as_array())
      oracle_.push_back(static_cast<std::int32_t>(st.at("id").as_int()));
  }
  static void TearDownTestSuite() {
    delete dm_;
    delete target_;
    delete df_;
    delete tf_;
  }
  void SetUp() override {
    if (!dm_) GTEST_SKIP() << "model files or two GPUs not available";
  }

  static ink::Engine::Options engine_options(std::int64_t max_ctx = 32768) {
    ink::Engine::Options o;
    o.mode = "32k";
    o.drafter = true;
    o.feature_visits = dm_->hp.target_layers;
    o.verify_max = dm_->hp.block_size;
    mtp::CudaDrafter::Options d;
    d.max_ctx = max_ctx;
    o.edge_reserved = mtp::CudaDrafter::device_bytes(*dm_, target_->hp, d);
    return o;
  }

  static inline doli::gguf::GgufFile* tf_ = nullptr;
  static inline doli::gguf::GgufFile* df_ = nullptr;
  static inline ink::Model* target_ = nullptr;
  static inline mtp::DraftModel* dm_ = nullptr;
  static inline std::vector<std::int32_t> prompt_, oracle_;
};

}  // namespace

// Same features into both drafters: the CUDA drafter's logits match the CPU
// reference's.
TEST_F(Spec, CudaDrafterMatchesCpuOnSameFeatures) {
  const auto& hp = dm_->hp;
  const std::int64_t E = hp.n_embd, NF = hp.n_features();
  doli::cpu::ThreadPool pool;
  ink::CpuSession::Options so;
  so.max_ctx = 1024;
  so.ubatch = 256;
  ink::CpuSession cpu(*target_, pool, so);
  std::vector<float> feats;
  cpu.set_trace([&](const char* stage, int visit, const float* data, std::int64_t T) {
    if (feats.size() != static_cast<std::size_t>(T * NF * E)) feats.assign(T * NF * E, 0.0f);
    int f = -1;
    if (std::string(stage) == "l_out") f = dm_->feature_of_visit(visit + 1);
    if (std::string(stage) == "result_norm") f = dm_->feature_of_visit(visit);
    if (f < 0) return;
    for (std::int64_t t = 0; t < T; ++t)
      std::copy(data + t * E, data + (t + 1) * E, feats.begin() + (t * NF + f) * E);
  });
  cpu.decode(prompt_);
  const auto n = static_cast<std::int64_t>(prompt_.size());

  mtp::CpuDrafter cd(*dm_, *target_, pool, so.max_ctx);
  cd.inject(0, n, feats.data());

  ink::Engine engine(*target_, engine_options(so.max_ctx));
  mtp::CudaDrafter::Options dopt;
  dopt.max_ctx = so.max_ctx;
  mtp::CudaDrafter gd(*dm_, engine.head_model(), dopt);
  const auto st = engine.session().head_stream();
  doli::cuda::DeviceBuffer dev(gd.device(), feats.size() * 4);
  DOLI_CUDA_CHECK(cudaMemcpy(dev.data(), feats.data(), feats.size() * 4, cudaMemcpyHostToDevice));
  gd.inject(0, n, dev.as<float>(), st);

  const int nd = hp.max_draft();
  const auto anchor = oracle_[0];
  const auto c = cd.draft(anchor, n, nd);
  const auto g = gd.draft(anchor, n, nd, st);
  const auto gl = gd.last_logits(st);
  const auto V = static_cast<std::size_t>(target_->hp.n_vocab);
  double worst = 0;
  for (int i = 0; i < nd; ++i) {
    const auto a = log_softmax(c.logits.data() + static_cast<std::size_t>(i) * V, V);
    const auto b = log_softmax(gl.data() + static_cast<std::size_t>(i) * V, V);
    for (std::size_t t = 0; t < V; ++t) {
      if (a[t] > -5.0f) worst = std::max(worst, static_cast<double>(std::fabs(a[t] - b[t])));
    }
  }
  std::cout << "worst |dlogp| over tokens with logp > -5: " << worst << '\n';
  EXPECT_LT(worst, 0.02);
  EXPECT_EQ(c.tokens, g);
}

// verify() then commit(k) leaves the session where decoding the k tokens one
// by one would.
TEST_F(Spec, VerifyCommitMatchesSequential) {
  ink::Engine engine(*target_, engine_options());
  auto& s = engine.session();
  std::vector<std::int32_t> block(oracle_.begin(), oracle_.begin() + 8);
  const int keep = 3;

  s.decode(prompt_);
  const auto rows = s.verify(block, 8);
  ASSERT_EQ(rows.size(), block.size());
  for (std::size_t j = 0; j + 1 < block.size(); ++j)
    EXPECT_EQ(rows[j].ids[0], block[j + 1]) << "row " << j;
  s.commit(keep);
  EXPECT_EQ(s.n_past(), static_cast<std::int64_t>(prompt_.size()) + keep);
  const auto after = s.decode(std::span(block.data() + keep, 1));

  s.reset();
  s.decode(prompt_);
  for (int i = 0; i < keep; ++i) s.decode(std::span(block.data() + i, 1));
  const auto ref = s.decode(std::span(block.data() + keep, 1));

  const auto a = log_softmax(after.data(), after.size());
  const auto b = log_softmax(ref.data(), ref.size());
  double worst = 0;
  for (std::size_t t = 0; t < a.size(); ++t) {
    if (b[t] > -5.0f) worst = std::max(worst, static_cast<double>(std::fabs(a[t] - b[t])));
  }
  std::cout << "worst |dlogp| after commit vs sequential: " << worst << '\n';
  EXPECT_LT(worst, 0.01);
}

// The draft-verify loop emits the tokens plain greedy decoding emits.
TEST_F(Spec, GreedyLoopMatchesPlainDecoding) {
  ink::Engine engine(*target_, engine_options());
  auto& s = engine.session();
  mtp::CudaDrafter::Options dopt;
  dopt.max_ctx = s.max_ctx();
  mtp::CudaDrafter d(*dm_, engine.head_model(), dopt);
  const auto greedy = [](const ink::CudaSession::TopK& t) { return t.ids[0]; };
  const int n_gen = 48;

  std::vector<std::int32_t> plain;
  {
    s.decode(prompt_);
    std::int32_t last = oracle_[0];
    plain.push_back(last);
    while (static_cast<int>(plain.size()) < n_gen) {
      last = s.step(last, 1).ids[0];
      plain.push_back(last);
    }
  }
  s.reset();

  mtp::SpecOptions so;
  so.fixed = 7;  // always draft, so the comparison exercises verify and commit
  mtp::Speculator sp(s, &d, so);
  sp.prefill(prompt_);
  std::vector<std::int32_t> spec{oracle_[0]};
  while (static_cast<int>(spec.size()) < n_gen) {
    const auto out = sp.next(spec.back(), greedy);
    spec.insert(spec.end(), out.begin(), out.end());
  }
  spec.resize(static_cast<std::size_t>(n_gen));
  const auto& st = sp.stats();
  std::cout << "rounds " << st.rounds << " acceptance " << st.acceptance() << " tokens/round "
            << static_cast<double>(st.emitted) / static_cast<double>(st.rounds) << '\n';
  EXPECT_EQ(st.spec_rounds, st.rounds);
  EXPECT_EQ(spec, plain);
  EXPECT_GT(st.acceptance(), 0.3);
}

// A prefill chunk larger than the drafter's ubatch is injected in pieces
// (the engine prefills 1024 rows per chunk; the drafter's default is 256).
TEST_F(Spec, InjectionLargerThanDrafterUbatch) {
  ink::Engine engine(*target_, engine_options());
  auto& s = engine.session();
  const auto greedy = [](const ink::CudaSession::TopK& t) { return t.ids[0]; };
  const int n_gen = 32;
  auto run = [&](int drafter_ubatch) {
    mtp::CudaDrafter::Options dopt;
    dopt.max_ctx = s.max_ctx();
    dopt.ubatch = drafter_ubatch;
    mtp::CudaDrafter d(*dm_, engine.head_model(), dopt);
    s.reset();
    mtp::SpecOptions so;
    so.fixed = 7;
    mtp::Speculator sp(s, &d, so);
    sp.prefill(prompt_);
    std::vector<std::int32_t> out{oracle_[0]};
    while (static_cast<int>(out.size()) < n_gen) {
      const auto o = sp.next(out.back(), greedy);
      out.insert(out.end(), o.begin(), o.end());
    }
    out.resize(static_cast<std::size_t>(n_gen));
    return std::pair{out, sp.stats().acceptance()};
  };
  ASSERT_GT(prompt_.size(), 8u);
  const auto [whole, acc_whole] = run(256);
  const auto [pieces, acc_pieces] = run(8);  // the prompt is injected in pieces of 8
  std::cout << "acceptance whole " << acc_whole << ", in pieces " << acc_pieces << '\n';
  EXPECT_EQ(pieces, whole);
  EXPECT_NEAR(acc_pieces, acc_whole, 0.05);
}

// A sampled run with speculative rounds, replayed from its record without the
// drafter, emits the same tokens (spec 5.9 deterministic mode, M1.4 exit).
TEST_F(Spec, ReplayReproducesSampledRun) {
  auto o = engine_options();
  o.telemetry = true;
  ink::Engine engine(*target_, o);
  auto& s = engine.session();
  mtp::CudaDrafter::Options dopt;
  dopt.max_ctx = s.max_ctx();
  mtp::CudaDrafter d(*dm_, engine.head_model(), dopt);

  doli::runtime::GenerateOptions go;
  go.sampling.temperature = 0.9f;
  go.sampling.top_p = 0.95f;
  go.sampling.seed = 1234;
  go.max_tokens = 64;
  doli::runtime::RunRecord rec;
  std::size_t spec_rounds = 0;
  {
    doli::runtime::Generator gen(s, &d);
    rec = gen.generate(prompt_, go);
    spec_rounds = static_cast<std::size_t>(gen.speculator().stats().spec_rounds);
  }
  ASSERT_EQ(rec.output.size(), 64u);
  EXPECT_GT(spec_rounds, 0u);
  const auto again = doli::runtime::RunRecord::from_json(rec.to_json());
  EXPECT_EQ(again.rounds, rec.rounds);

  doli::runtime::Generator replayer(s, nullptr);
  EXPECT_EQ(replayer.replay(again), rec.output);
}

// Prefix reuse (spec 5.8): after a run the session holds the prompt and the
// output minus its last token, also when a speculative round stops early
// (length limit inside a round); a follow-up prompt that extends it
// prefills only the new tokens and continues like a fresh prefill.
TEST_F(Spec, PrefixReuseContinuesLikeAFreshPrefill) {
  ink::Engine engine(*target_, engine_options());
  auto& s = engine.session();
  mtp::CudaDrafter::Options dopt;
  dopt.max_ctx = s.max_ctx();
  mtp::CudaDrafter d(*dm_, engine.head_model(), dopt);
  doli::runtime::Generator gen(s, &d);

  doli::runtime::GenerateOptions go;
  go.sampling.temperature = 0.0f;
  for (int max : {7, 13, 29}) {  // lengths that end inside rounds
    gen.forget();
    go.max_tokens = max;
    const auto rec = gen.generate(prompt_, go);
    ASSERT_EQ(static_cast<int>(rec.output.size()), max);
    EXPECT_EQ(rec.reused, 0);
    std::vector<std::int32_t> held = prompt_;
    held.insert(held.end(), rec.output.begin(), rec.output.end() - 1);
    EXPECT_EQ(gen.resident(), held) << max;
    EXPECT_EQ(s.n_past(), static_cast<std::int64_t>(held.size())) << max;
  }

  // Follow-up: a run on the first part of the oracle prompt (one output
  // token, so the session holds exactly that part), then the whole prompt.
  const std::vector<std::int32_t> head(prompt_.begin(), prompt_.end() - 12);
  go.max_tokens = 1;
  gen.generate(head, go);
  ASSERT_EQ(gen.resident(), head);
  go.max_tokens = 24;
  const auto reused = gen.generate(prompt_, go);
  EXPECT_EQ(reused.reused, static_cast<std::int64_t>(head.size()));

  go.reuse_prefix = false;
  const auto fresh = gen.generate(prompt_, go);
  EXPECT_EQ(fresh.reused, 0);
  // Different chunk shapes round differently; greedy picks agree here, and
  // with the oracle's.
  EXPECT_EQ(reused.output, fresh.output);
  const std::vector<std::int32_t> want(oracle_.begin(), oracle_.begin() + 24);
  EXPECT_EQ(reused.output, want);

  // A prompt that diverges from what the session holds is prefilled in full.
  go.reuse_prefix = true;
  auto other = prompt_;
  other[other.size() / 2] ^= 1;
  const auto diverged = gen.generate(other, go);
  EXPECT_EQ(diverged.reused, 0);
}

// Cancellation polled before each pick ends the run within the round.
TEST_F(Spec, CancellationStopsWithinARound) {
  ink::Engine engine(*target_, engine_options());
  auto& s = engine.session();
  mtp::CudaDrafter::Options dopt;
  dopt.max_ctx = s.max_ctx();
  mtp::CudaDrafter d(*dm_, engine.head_model(), dopt);
  doli::runtime::Generator gen(s, &d);
  doli::runtime::GenerateOptions go;
  go.sampling.temperature = 0.0f;
  go.max_tokens = 200;
  int picks = 0;
  go.accept = [&](std::int32_t) { ++picks; };
  go.cancelled = [&] { return picks >= 10; };
  const auto rec = gen.generate(prompt_, go);
  EXPECT_EQ(rec.stop_reason, "cancelled");
  EXPECT_EQ(rec.output.size(), 10u);
  EXPECT_EQ(s.n_past(), static_cast<std::int64_t>(prompt_.size() + 9));
}
