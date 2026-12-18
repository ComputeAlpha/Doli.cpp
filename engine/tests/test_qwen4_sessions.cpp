// Qwen4 sessions on the GPU (spec qwen4 8, Q5): speculative verify and
// commit, snapshots and rewind, parked sessions, and the MTP drafter.
// Needs the model (and, for the drafter, the MTP sidecar) under the model
// directory; skips otherwise.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cuda/device.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/engine.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/mtp_drafter.h"
#include "model_paths.h"
#include "mtp/speculative.h"
#include "runtime/generator.h"

namespace {

namespace fs = std::filesystem;
namespace q4 = doli::qwen4;
namespace json = doli::json;
using i64 = std::int64_t;

fs::path qwen4_path() { return doli::test::model_dir() / "qwen4" / "Qwen4-35B-A3B-Q4_K_M.gguf"; }
fs::path mtp_path() { return doli::test::model_dir() / "qwen4" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"; }
fs::path oracle_dir() { return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b13415-qwen4-cpu"; }

std::vector<double> log_softmax(const float* l, std::size_t n) {
  const double mx = *std::max_element(l, l + n);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::exp(l[i] - mx);
  const double z = mx + std::log(s);
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = l[i] - z;
  return out;
}

// Largest |log-prob difference| over tokens the reference gives >= -5.
double worst_plausible(const std::vector<float>& ref, const std::vector<float>& got) {
  const auto a = log_softmax(ref.data(), ref.size());
  const auto b = log_softmax(got.data(), got.size());
  double w = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i] >= -5.0) w = std::max(w, std::fabs(a[i] - b[i]));
  return w;
}

std::int32_t argmax(const std::vector<float>& l) {
  return static_cast<std::int32_t>(std::max_element(l.begin(), l.end()) - l.begin());
}

class Qwen4Sessions : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!fs::exists(qwen4_path())) return;
    file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(qwen4_path()));
    model_ = new q4::Model(q4::Model::load(*file_));
    if (fs::exists(mtp_path())) {
      mtp_file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(mtp_path()));
      mtp_ = new q4::MtpWeights(q4::MtpWeights::load(*mtp_file_, model_->hp));
    }
    const auto g = json::parse(doli::test::read_file(oracle_dir() / "generations" / "chat_hello.json"));
    for (const auto& v : g.at("prompt_tokens").as_array()) prompt_.push_back(static_cast<std::int32_t>(v.as_int()));
    for (const auto& st : g.at("steps").as_array()) forced_.push_back(static_cast<std::int32_t>(st.at("id").as_int()));
  }
  static void TearDownTestSuite() {
    engine_.reset();
    delete mtp_;
    delete mtp_file_;
    delete model_;
    delete file_;
    mtp_ = nullptr;
    mtp_file_ = nullptr;
    model_ = nullptr;
    file_ = nullptr;
  }
  void SetUp() override {
    if (!file_) GTEST_SKIP() << "model not found: " << qwen4_path();
    if (doli::cuda::enumerate_devices().empty()) GTEST_SKIP() << "no CUDA devices";
  }

  // An engine (`64k` mode sized for the test, T3) with the MTP block when
  // the sidecar is there: on the given cards in pipeline order.
  static std::unique_ptr<q4::Engine> make_engine(std::vector<int> devices) {
    q4::Engine::Options eo;
    eo.mode = "64k";
    eo.max_ctx = 2048;
    eo.ubatch = 512;
    eo.devices = std::move(devices);
    eo.t2_min_tokens = 0;
    eo.mtp = mtp_;
    return std::make_unique<q4::Engine>(*model_, eo);
  }
  // The suite's engine on the first card.
  static q4::Engine& engine() {
    if (!engine_) engine_ = make_engine({doli::cuda::enumerate_devices().front().index});
    return *engine_;
  }

  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline doli::gguf::GgufFile* mtp_file_ = nullptr;
  static inline q4::Model* model_ = nullptr;
  static inline q4::MtpWeights* mtp_ = nullptr;
  static inline std::vector<std::int32_t> prompt_, forced_;
  static inline std::unique_ptr<q4::Engine> engine_;
};

}  // namespace

// verify() then commit(k) leaves the session where decoding the k tokens
// one at a time would; each verified row's best token is the one a single
// step picks.
static void check_verify_commit(q4::CudaSession& s, const std::vector<std::int32_t>& prompt_,
                         const std::vector<std::int32_t>& forced_) {
  const std::vector<std::int32_t> block(forced_.begin(), forced_.begin() + 8);
  for (const int keep : {1, 3, 8}) {
    s.reset();
    s.decode(prompt_);
    const auto rows = s.verify(block, 4);
    ASSERT_EQ(rows.size(), block.size());
    s.commit(keep);
    EXPECT_EQ(s.n_past(), static_cast<i64>(prompt_.size()) + keep);
    const std::int32_t next = block[static_cast<std::size_t>(keep % 8)];
    const auto after = s.decode(std::span<const std::int32_t>(&next, 1));

    s.reset();
    s.decode(prompt_);
    std::vector<std::int32_t> seq_best;
    for (int i = 0; i < keep; ++i) seq_best.push_back(argmax(s.decode(std::span(block.data() + i, 1))));
    const auto ref = s.decode(std::span<const std::int32_t>(&next, 1));
    for (int i = 0; i < keep; ++i)
      EXPECT_EQ(rows[static_cast<std::size_t>(i)].ids[0], seq_best[static_cast<std::size_t>(i)]) << "row " << i;
    const double w = worst_plausible(ref, after);
    std::printf("keep %d: worst |dlogp| after commit vs sequential %.5f (%s)\n", keep, w,
                after == ref ? "bit-identical" : "differs");
    EXPECT_LT(w, 0.02);
  }
}

TEST_F(Qwen4Sessions, VerifyCommitMatchesSequential) { check_verify_commit(engine().session(), prompt_, forced_); }

// A snapshot restores the session bit for bit; one whose positions were
// rewritten after a rewind below it is refused.
static void check_snapshot(q4::CudaSession& s, const std::vector<std::int32_t>& prompt_,
                    const std::vector<std::int32_t>& forced_) {
  s.reset();
  s.decode(prompt_);
  const auto snap = s.snapshot();
  ASSERT_TRUE(snap);
  EXPECT_EQ(snap->position(), static_cast<i64>(prompt_.size()));
  std::printf("snapshot: %.1f MiB\n", static_cast<double>(snap->bytes()) / (1 << 20));
  auto run = [&] {
    std::vector<std::vector<float>> out;
    for (int i = 0; i < 6; ++i) out.push_back(s.decode(std::span(forced_.data() + i, 1)));
    return out;
  };
  const auto a = run();
  const auto later = s.snapshot();
  s.restore(*snap);
  EXPECT_EQ(s.n_past(), static_cast<i64>(prompt_.size()));
  const auto b = run();
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) EXPECT_TRUE(a[i] == b[i]) << "step " << i;

  // `later` sits past a rewind: its positions were written again (the
  // session does not compare tokens; the generator does), so it is refused.
  // `snap` itself stays valid.
  EXPECT_FALSE(s.can_restore(*later));
  EXPECT_THROW(s.restore(*later), std::logic_error);
  EXPECT_TRUE(s.can_restore(*snap));
  // A snapshot taken after the rewind is valid until the next one below it.
  const auto again = s.snapshot();
  EXPECT_TRUE(s.can_restore(*again));
  s.restore(*snap);
  EXPECT_FALSE(s.can_restore(*again));
  EXPECT_TRUE(s.can_restore(*snap));
}

TEST_F(Qwen4Sessions, SnapshotRestoreIsExact) { check_snapshot(engine().session(), prompt_, forced_); }

// A parked session comes back bit for bit after another sequence ran.
static void check_park(q4::CudaSession& s, const std::vector<std::int32_t>& prompt_,
                const std::vector<std::int32_t>& forced_) {
  s.reset();
  s.decode(prompt_);
  for (int i = 0; i < 3; ++i) s.decode(std::span(forced_.data() + i, 1));
  auto cont = [&] {
    std::vector<std::vector<float>> out;
    for (int i = 3; i < 9; ++i) out.push_back(s.decode(std::span(forced_.data() + i, 1)));
    return out;
  };
  const auto parked = s.park();
  ASSERT_TRUE(parked);
  std::printf("parked: %.1f MiB at %lld positions\n", static_cast<double>(parked->bytes()) / (1 << 20),
              static_cast<long long>(parked->position()));
  const auto a = cont();
  // Something else entirely.
  s.reset();
  std::vector<std::int32_t> other(forced_.rbegin(), forced_.rend());
  s.decode(other);
  s.restore(*parked);
  const auto b = cont();
  for (std::size_t i = 0; i < a.size(); ++i) EXPECT_TRUE(a[i] == b[i]) << "step " << i;
}

TEST_F(Qwen4Sessions, ParkRestoreIsExact) { check_park(engine().session(), prompt_, forced_); }

// The draft-verify loop with the MTP block emits what plain greedy decoding
// emits.
static void check_mtp_loop(q4::CudaSession& s, const std::vector<std::int32_t>& prompt_) {
  const auto greedy = [](const doli::graph::TopK& t) { return t.ids[0]; };
  // Up to the end of the turn (llama.cpp's greedy run: 38 tokens with it;
  // its MTP accepted 26 of 36 drafts at up to 3 per round).
  constexpr std::int32_t kEndOfTurn = 248046;
  const auto final = [](std::int32_t t) { return t == kEndOfTurn; };
  int n_gen = 96;
  std::vector<std::int32_t> plain;
  {
    s.reset();
    auto l = s.decode(prompt_);
    std::int32_t last = argmax(l);
    plain.push_back(last);
    while (static_cast<int>(plain.size()) < n_gen && last != kEndOfTurn) {
      last = s.step(last, 1).ids[0];
      plain.push_back(last);
    }
    n_gen = static_cast<int>(plain.size());
    std::printf("plain: %d tokens\n", n_gen);
  }
  for (const int fixed : {1, 3}) {
    s.reset();
    q4::MtpDrafter d(s);
    doli::mtp::SpecOptions so;
    so.fixed = fixed;
    doli::mtp::Speculator sp(s, &d, so);
    sp.prefill(prompt_);
    // The first token comes from the prompt's logits (as plain decoding).
    std::vector<std::int32_t> spec{plain[0]};
    while (static_cast<int>(spec.size()) < n_gen && spec.back() != kEndOfTurn) {
      const auto out = sp.next(spec.back(), greedy, final);
      spec.insert(spec.end(), out.begin(), out.end());
    }
    if (static_cast<int>(spec.size()) > n_gen) spec.resize(static_cast<std::size_t>(n_gen));
    const auto& st = sp.stats();
    std::printf("draft %d: rounds %lld, acceptance %.3f, tokens per round %.2f\n", fixed,
                static_cast<long long>(st.rounds), st.acceptance(),
                static_cast<double>(st.emitted) / static_cast<double>(st.rounds));
    EXPECT_EQ(spec, plain) << "draft " << fixed;
    EXPECT_GT(st.acceptance(), 0.4) << "draft " << fixed;
  }
}

TEST_F(Qwen4Sessions, MtpGreedyLoopMatchesPlainDecoding) {
  if (!mtp_) GTEST_SKIP() << "MTP sidecar not found: " << mtp_path();
  check_mtp_loop(engine().session(), prompt_);
}

// The same on both cards: the stages commit, save and restore their own
// state, and the MTP on the second card gets the embeddings handed over.
TEST_F(Qwen4Sessions, BothCards) {
  const auto devs = doli::cuda::enumerate_devices();
  if (devs.size() < 2) GTEST_SKIP() << "needs two cards";
  engine_.reset();
  const auto en = make_engine({});
  ASSERT_EQ(en->n_stages(), 2u);
  auto& s = en->session();
  check_verify_commit(s, prompt_, forced_);
  check_snapshot(s, prompt_, forced_);
  check_park(s, prompt_, forced_);
  if (mtp_) check_mtp_loop(s, prompt_);
}

// The MTP's cache follows rewinds: drafting after restoring a snapshot
// proposes what it proposed at that point before.
TEST_F(Qwen4Sessions, MtpDraftsAfterRestore) {
  if (!mtp_) GTEST_SKIP() << "MTP sidecar not found: " << mtp_path();
  auto& s = engine().session();
  s.reset();
  s.decode(prompt_);
  const auto snap = s.snapshot();
  const auto a = s.mtp_draft(forced_[0], 3);
  for (int i = 0; i < 5; ++i) s.decode(std::span(forced_.data() + i, 1));
  s.restore(*snap);
  const auto b = s.mtp_draft(forced_[0], 3);
  EXPECT_EQ(a, b);
  std::printf("drafts after the prompt: %d %d %d (forced %d %d %d)\n", a[0], a[1], a[2], forced_[1], forced_[2],
              forced_[3]);
}

// ---------------------------------------------------------------------------
// Generator: rewind points and parked sequences (spec 8.2, 8.3)
// ---------------------------------------------------------------------------

namespace {

doli::runtime::GenerateOptions greedy_options(int max_tokens) {
  doli::runtime::GenerateOptions go;
  go.sampling.temperature = 0.0f;
  go.max_tokens = max_tokens;
  return go;
}

}  // namespace

// A request that keeps only the system part of the previous one resumes
// from the rewind point there, and emits what a fresh run cut at the same
// place emits.
TEST_F(Qwen4Sessions, GeneratorRewindsToSnapshot) {
  auto& s = engine().session();
  doli::runtime::SessionCacheOptions co;
  co.park_max = 0;
  doli::runtime::Generator gen(s, nullptr, {}, nullptr, co);
  const std::int64_t k0 = 16;
  auto go = greedy_options(12);
  go.snapshot_at = {k0};
  const auto a = gen.generate(prompt_, go);
  EXPECT_EQ(a.reuse_from, "");
  EXPECT_EQ(a.prefill_splits, std::vector<std::int64_t>{k0});
  // The same system part, then something else.
  std::vector<std::int32_t> b_prompt(prompt_.begin(), prompt_.begin() + k0);
  b_prompt.insert(b_prompt.end(), forced_.begin(), forced_.begin() + 10);
  const auto b = gen.generate(b_prompt, go);
  EXPECT_EQ(b.reuse_from, "snapshot");
  EXPECT_EQ(b.reused, k0);
  gen.forget();
  const auto fresh = gen.generate(b_prompt, go);
  EXPECT_EQ(fresh.reuse_from, "");
  EXPECT_EQ(b.output, fresh.output);
  const auto st = gen.cache_stats();
  std::printf("rewind points: %d (%.1f MiB)\n", st.snapshots, static_cast<double>(st.snapshot_bytes) / (1 << 20));
}

// Retrying the same prompt resumes at its end (the point keeps the
// candidates of the next position): nothing is prefilled again.
TEST_F(Qwen4Sessions, GeneratorRetriesWithoutPrefill) {
  auto& s = engine().session();
  doli::runtime::Generator gen(s, nullptr);
  const auto go = greedy_options(12);
  const auto a = gen.generate(prompt_, go);
  const auto b = gen.generate(prompt_, go);
  EXPECT_EQ(b.reuse_from, "snapshot");
  EXPECT_EQ(b.reused, static_cast<std::int64_t>(prompt_.size()));
  EXPECT_EQ(a.output, b.output);
  std::printf("retry: prefill %.1f ms (first run %.1f ms)\n", b.prefill_ms, a.prefill_ms);
}

// A conversation interrupted by an unrelated one is parked and resumed:
// the continuation equals the uninterrupted one bit for bit.
TEST_F(Qwen4Sessions, GeneratorParksAndResumes) {
  auto& s = engine().session();
  doli::runtime::SessionCacheOptions co;
  co.park_min_tokens = 8;
  const auto go = greedy_options(10);
  auto next_prompt = [&](const doli::runtime::RunRecord& r) {
    std::vector<std::int32_t> p = r.prompt;
    p.insert(p.end(), r.output.begin(), r.output.end());
    p.insert(p.end(), forced_.begin(), forced_.begin() + 6);
    return p;
  };
  std::vector<std::int32_t> straight;
  {
    doli::runtime::Generator gen(s, nullptr, {}, nullptr, co);
    const auto a = gen.generate(prompt_, go);
    const auto c = gen.generate(next_prompt(a), go);
    EXPECT_EQ(c.reuse_from, "resident");
    straight = c.output;
  }
  doli::runtime::Generator gen(s, nullptr, {}, nullptr, co);
  const auto a = gen.generate(prompt_, go);
  std::vector<std::int32_t> other(forced_.rbegin(), forced_.rend());
  const auto x = gen.generate(other, go);
  EXPECT_EQ(x.reuse_from, "");
  EXPECT_EQ(gen.cache_stats().parked, 1);
  const auto c = gen.generate(next_prompt(a), go);
  EXPECT_EQ(c.reuse_from, "parked");
  EXPECT_EQ(c.reused, static_cast<std::int64_t>(a.prompt.size() + a.output.size() - 1));
  EXPECT_EQ(c.output, straight);
  // The unrelated sequence was parked in turn.
  EXPECT_EQ(gen.cache_stats().parked, 1);
}
