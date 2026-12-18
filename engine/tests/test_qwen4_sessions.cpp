// Qwen4 sessions on the GPU (spec qwen4 8, Q5): speculative verify and
// commit, snapshots and rewind, parked sessions, and the MTP drafter.
// Needs the model (and, for the drafter, the MTP sidecar) under the model
// directory; skips otherwise.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include "backend/cuda/device.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/engine.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/mtp_drafter.h"
#include "model_paths.h"
#include "mtp/speculative.h"
#include "runtime/generator.h"
#include "telemetry/recorder.h"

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
    // Telemetry allocated (frame version 2), capture off unless a test
    // turns it on.
    eo.telemetry = true;
    eo.tier_b_every = 4;
    auto en = std::make_unique<q4::Engine>(*model_, eo);
    en->session().set_telemetry(false);
    return en;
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

// An image in the prompt (Q6): rewinding to a snapshot after it, and the
// draft-verify loop with the MTP block, keep its M-RoPE positions.
TEST_F(Qwen4Sessions, ImagePositionsSurviveRewindAndDrafting) {
  if (!mtp_) GTEST_SKIP() << "MTP sidecar not found: " << mtp_path();
  auto& s = engine().session();
  const auto& hp = model_->hp;
  const i64 E = hp.n_embd, at = 5, gw = 8, n_img = 48;
  std::vector<std::int32_t> seq(prompt_.begin(), prompt_.begin() + at);
  seq.insert(seq.end(), n_img, 248056);  // <|image_pad|>
  seq.insert(seq.end(), prompt_.begin() + at, prompt_.end());
  std::vector<float> img(static_cast<std::size_t>(n_img * E));
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  for (auto& v : img) v = nd(rng);
  const doli::graph::Session::InputRows rows[] = {{at, n_img, img.data(), static_cast<int>(gw)}};
  constexpr std::int32_t kEndOfTurn = 248046;
  const int n_gen = 48;

  s.reset();
  std::int32_t last = argmax(s.decode_with_rows(seq, rows));
  const auto snap = s.snapshot();
  std::vector<std::int32_t> plain{last};
  while (static_cast<int>(plain.size()) < n_gen && last != kEndOfTurn) plain.push_back(last = s.step(last, 1).ids[0]);

  // Back to the snapshot, then parked across an unrelated text sequence.
  s.restore(*snap);
  std::vector<std::int32_t> again{plain[0]};
  while (again.size() < plain.size()) again.push_back(s.step(again.back(), 1).ids[0]);
  EXPECT_EQ(again, plain);
  s.restore(*snap);
  const auto parked = s.park();
  s.reset();
  s.decode(prompt_);
  s.restore(*parked);
  std::vector<std::int32_t> resumed{plain[0]};
  while (resumed.size() < plain.size()) resumed.push_back(s.step(resumed.back(), 1).ids[0]);
  EXPECT_EQ(resumed, plain);

  // Drafting from the image prompt.
  s.reset();
  s.decode_with_rows(seq, rows);
  q4::MtpDrafter d(s);
  doli::mtp::SpecOptions so;
  so.fixed = 3;
  doli::mtp::Speculator sp(s, &d, so);
  const auto greedy = [](const doli::graph::TopK& t) { return t.ids[0]; };
  const auto final = [](std::int32_t t) { return t == kEndOfTurn; };
  std::vector<std::int32_t> spec{plain[0]};
  while (spec.size() < plain.size() && spec.back() != kEndOfTurn) {
    const auto out = sp.next(spec.back(), greedy, final);
    spec.insert(spec.end(), out.begin(), out.end());
  }
  if (spec.size() > plain.size()) spec.resize(plain.size());
  std::printf("image prompt: %zu tokens, drafter acceptance %.3f\n", plain.size(), sp.stats().acceptance());
  EXPECT_EQ(spec, plain);
  EXPECT_GT(sp.stats().acceptance(), 0.3);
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

// ---------------------------------------------------------------------------
// Telemetry (frame version 2, spec qwen4 12)
// ---------------------------------------------------------------------------

namespace {

namespace tel = doli::telemetry;

struct TelRun {
  std::vector<doli::graph::TopK> out;   // every step and verify row, in order
  std::vector<tel::TokenFrameV2> frames;  // frames of steps and committed verify rows
  std::vector<std::vector<float>> router;  // [step][layer * n_expert] router logits (trace)
  std::vector<std::size_t> verify_frames;  // frames().size() right after verify
};

// Prompt, six steps, two drafts (MTP), a verify of four tokens kept to two,
// one more step. With `on`, frames are collected (and the router logits
// traced for the steps).
TelRun tel_run(q4::CudaSession& s, const q4::HParams& hp, const std::vector<std::int32_t>& prompt,
               const std::vector<std::int32_t>& forced, bool on, bool trace) {
  TelRun r;
  s.set_telemetry(on);
  s.reset();
  bool tracing = false;
  std::vector<float> cur;
  if (trace) {
    s.set_trace([&](const char* stage, int layer, float* d, i64 rows, i64 width) {
      if (!tracing || std::string(stage) != "ffn_moe_logits" || layer >= hp.n_layer || rows != 1) return;
      std::copy(d, d + width, cur.begin() + static_cast<std::ptrdiff_t>(layer) * width);
    });
  }
  s.decode(prompt);
  EXPECT_TRUE(s.frames().empty()) << "prefill rows carry no frames";
  auto take = [&] {
    for (const auto& f : s.frames()) r.frames.push_back(tel::as_v2(f));
  };
  std::size_t at = 0;
  for (int i = 0; i < 6; ++i) {
    cur.assign(static_cast<std::size_t>(hp.n_layer) * hp.n_expert, 0.0f);
    tracing = true;
    r.out.push_back(s.step(forced[at++], 4));
    tracing = false;
    if (on) { EXPECT_EQ(s.frames().size(), 1u); }
    take();
    r.router.push_back(cur);
  }
  s.set_trace({});
  if (s.has_mtp()) (void)s.mtp_draft(forced[at], 2);
  const std::vector<std::int32_t> block(forced.begin() + static_cast<std::ptrdiff_t>(at),
                                        forced.begin() + static_cast<std::ptrdiff_t>(at) + 4);
  const auto rows = s.verify(block, 4);
  r.out.insert(r.out.end(), rows.begin(), rows.end());
  r.verify_frames.push_back(s.frames().size());
  s.commit(2);
  take();
  at += 2;
  r.out.push_back(s.step(forced[at], 4));
  take();
  s.set_telemetry(false);
  return r;
}

void check_frames(const TelRun& r, const q4::HParams& hp, i64 n_prompt, bool both_cards, bool mtp,
                  const q4::Plan& plan) {
  const int cold_experts = plan.host_experts;
  const double ln256 = std::log(256.0);
  ASSERT_EQ(r.frames.size(), 6u + 2u + 1u);
  ASSERT_EQ(r.verify_frames.size(), 1u);
  EXPECT_EQ(r.verify_frames[0], 4u) << "a verify chunk has a frame per row";
  int tier_b = 0, cold_total = 0;
  for (std::size_t i = 0; i < r.frames.size(); ++i) {
    const auto& f = r.frames[i];
    SCOPED_TRACE("frame " + std::to_string(i));
    EXPECT_EQ(f.magic, tel::kFrameMagic);
    EXPECT_EQ(f.version, tel::kFrameVersion2);
    EXPECT_EQ(f.model, tel::kModelQwen4_35B_A3B);
    EXPECT_EQ(f.pos, n_prompt + static_cast<i64>(i));
    EXPECT_EQ(f.kv_rows, f.pos + 1);
    EXPECT_EQ(f.kv_rows_vram, 10 * f.kv_rows) << "64k: every row in VRAM";
    EXPECT_EQ(f.kv_rows_host, 0);
    EXPECT_EQ(f.kv_host_blocks, 0);
    const bool verified = i >= 6 && i < 8;
    // Stage times.
    EXPECT_GT(f.stage_ms[tel::kStage1], 0.0f);
    EXPECT_GT(f.stage_ms[tel::kHeadV2], 0.0f);
    EXPECT_LT(f.stage_ms[tel::kStage1] + f.stage_ms[tel::kStage2] + f.stage_ms[tel::kHeadV2], f.round_ms + 1.0f);
    if (both_cards) {
      EXPECT_GT(f.stage_ms[tel::kStage2], 0.0f);
      EXPECT_GT(f.hop_ms[0], 0.0f);
      EXPECT_LT(f.hop_ms[0], 50.0f);
    } else {
      EXPECT_EQ(f.stage_ms[tel::kStage2], 0.0f);
      EXPECT_EQ(f.hop_ms[0], 0.0f);
    }
    EXPECT_EQ(f.hop_ms[1], 0.0f);
    if (mtp && verified) { EXPECT_GT(f.stage_ms[tel::kMtpDraft], 0.0f); }
    if (!verified) { EXPECT_EQ(f.stage_ms[tel::kMtpDraft], 0.0f); }
    if (cold_experts == 0) { EXPECT_EQ(f.stage_ms[tel::kCpuExperts], 0.0f); }
    // Tier A.
    for (int v = 0; v < tel::kQwen4Visits; ++v) {
      float gsum = 0;
      for (int j = 0; j < tel::kExpertsUsed; ++j) {
        EXPECT_LT(f.expert[v][j], hp.n_expert);
        gsum += tel::half_to_float(f.gate[v][j]);
        for (int k = 0; k < j; ++k) EXPECT_NE(f.expert[v][j], f.expert[v][k]);
      }
      EXPECT_NEAR(gsum, 1.0f, 4e-3f) << "visit " << v;
      const float h = tel::half_to_float(f.router_entropy[v]);
      EXPECT_TRUE(std::isfinite(h) && h >= 0.0f && h <= ln256 + 1e-2) << "visit " << v << ": " << h;
      int cold = 0;  // the picks the plan leaves in host memory
      for (int j = 0; j < tel::kExpertsUsed; ++j)
        cold += plan.resident[static_cast<std::size_t>(v)][f.expert[v][j]] ? 0 : 1;
      EXPECT_EQ(f.cold[v], cold) << "visit " << v;
      cold_total += f.cold[v];
    }
    for (int q = 0; q < tel::kQsaLayers; ++q) EXPECT_EQ(f.qsa_host_rows[q], 0u);
    // Tier B: every 4th token; a verify chunk's rows all carry it.
    if (verified) { EXPECT_TRUE(f.flags & tel::kTierB); }
    if (f.flags & tel::kTierB) {
      ++tier_b;
      for (int v = 0; v < tel::kQwen4Visits; ++v)
        EXPECT_TRUE(std::isfinite(f.resid_norm[v]) && f.resid_norm[v] > 0.0f) << "visit " << v;
      const double max_h = std::log(static_cast<double>(f.pos + 1));
      for (int q = 0; q < tel::kQsaLayers; ++q) {
        float share = 0;
        for (int b = 0; b < tel::kQsaDistBins; ++b) share += tel::half_to_float(f.qsa_select[q][b]);
        EXPECT_NEAR(share, 1.0f, 2e-3f) << "QSA layer " << q;
        EXPECT_EQ(tel::half_to_float(f.qsa_select[q][0]), 1.0f) << "context below 4K";
        for (int h = 0; h < tel::kQsaHeads; ++h) {
          const float e = tel::half_to_float(f.attn_entropy[q][h]);
          EXPECT_TRUE(std::isfinite(e) && e >= 0.0f && e <= max_h + 1e-2) << q << "/" << h << ": " << e;
        }
      }
    } else {
      EXPECT_EQ(f.resid_norm[0], 0.0f);
    }
  }
  EXPECT_EQ(tier_b, 3) << "step 4 and the two kept verify rows";
  if (cold_experts == 0) { EXPECT_EQ(cold_total, 0); }
  std::printf("telemetry: %zu frames, %d with Tier B, %d cold picks; step 0: stage1 %.2f stage2 %.2f head %.2f "
              "cpu %.2f hop %.3f round %.2f ms\n",
              r.frames.size(), tier_b, cold_total, r.frames[0].stage_ms[0], r.frames[0].stage_ms[1],
              r.frames[0].stage_ms[2], r.frames[0].stage_ms[3], r.frames[0].hop_ms[0], r.frames[0].round_ms);
}

// The steps' routing in the frames is that of the router logits (traced):
// softmax over the 256 experts, the eight largest (ties at FP32 apart),
// weights renormalised, entropy of the full softmax.
void check_routing(const TelRun& r, const q4::HParams& hp) {
  int checked = 0, tie_skips = 0;
  for (std::size_t i = 0; i < r.router.size(); ++i) {
    for (int v = 0; v < hp.n_layer; ++v) {
      const float* l = r.router[i].data() + static_cast<std::size_t>(v) * hp.n_expert;
      const double mx = *std::max_element(l, l + hp.n_expert);
      std::vector<double> p(static_cast<std::size_t>(hp.n_expert));
      double z = 0;
      for (int e = 0; e < hp.n_expert; ++e) z += p[static_cast<std::size_t>(e)] = std::exp(l[e] - mx);
      double h = 0;
      for (auto& x : p) {
        x /= z;
        if (x > 0) h -= x * std::log(x);
      }
      std::vector<std::pair<double, int>> by_p;  // (-p, expert): ascending = by p, lower index on ties
      for (int e = 0; e < hp.n_expert; ++e) by_p.emplace_back(-p[static_cast<std::size_t>(e)], e);
      std::sort(by_p.begin(), by_p.end());
      std::vector<int> order;
      for (const auto& pe : by_p) order.push_back(pe.second);
      const auto& f = r.frames[i];
      // Near-ties at the cut or within the eight may order differently.
      const double gap = p[static_cast<std::size_t>(order[7])] - p[static_cast<std::size_t>(order[8])];
      bool tie = gap < 1e-6;
      for (int j = 0; j + 1 < 8; ++j)
        tie = tie || p[static_cast<std::size_t>(order[j])] - p[static_cast<std::size_t>(order[j + 1])] < 1e-6;
      EXPECT_NEAR(tel::half_to_float(f.router_entropy[v]), h, 2e-3 + 1e-3 * h) << "step " << i << " visit " << v;
      if (tie) {
        ++tie_skips;
        continue;
      }
      double sum = 0;
      for (int j = 0; j < 8; ++j) sum += p[static_cast<std::size_t>(order[j])];
      for (int j = 0; j < 8; ++j) {
        EXPECT_EQ(f.expert[v][j], order[j]) << "step " << i << " visit " << v << " pick " << j;
        EXPECT_NEAR(tel::half_to_float(f.gate[v][j]), p[static_cast<std::size_t>(order[j])] / sum, 1e-3);
      }
      ++checked;
    }
  }
  std::printf("routing: %d visits compared with the traced router logits, %d near-ties skipped\n", checked,
              tie_skips);
  EXPECT_GT(checked, 200);
}

void check_telemetry(q4::Engine& en, const q4::HParams& hp, const std::vector<std::int32_t>& prompt,
                     const std::vector<std::int32_t>& forced, bool both_cards) {
  auto& s = en.session();
  const auto off = tel_run(s, hp, prompt, forced, false, false);
  EXPECT_TRUE(off.frames.empty());
  const auto on = tel_run(s, hp, prompt, forced, true, true);
  // Capture does not change results: every row's top-k, bit for bit.
  ASSERT_EQ(on.out.size(), off.out.size());
  for (std::size_t i = 0; i < on.out.size(); ++i) {
    EXPECT_EQ(on.out[i].ids, off.out[i].ids) << "row " << i;
    EXPECT_EQ(on.out[i].logprobs, off.out[i].logprobs) << "row " << i;
  }
  check_frames(on, hp, static_cast<i64>(prompt.size()), both_cards, s.has_mtp(), en.plan());
  check_routing(on, hp);
}

}  // namespace

TEST_F(Qwen4Sessions, TelemetryFramesOneCard) {
  check_telemetry(engine(), model_->hp, prompt_, forced_, false);
}

TEST_F(Qwen4Sessions, TelemetryFramesBothCards) {
  const auto devs = doli::cuda::enumerate_devices();
  if (devs.size() < 2) GTEST_SKIP() << "needs two cards";
  engine_.reset();
  const auto en = make_engine({});
  ASSERT_EQ(en->n_stages(), 2u);
  check_telemetry(*en, model_->hp, prompt_, forced_, true);
}

// Through the generator and the recorder: the trace holds version 2 frames
// with the header fields the generator adds.
TEST_F(Qwen4Sessions, TelemetryThroughGenerator) {
  auto& s = engine().session();
  s.set_telemetry(true);
  const auto path = fs::temp_directory_path() / ("doli-q4-tel-" + std::to_string(::getpid()) + ".trace");
  {
    tel::Recorder::Options ro;
    ro.trace = path;
    ro.meta_json = R"({"model":{"id":"qwen4-35b-a3b"}})";
    tel::Recorder rec(ro);
    std::unique_ptr<q4::MtpDrafter> d;
    if (mtp_) d = std::make_unique<q4::MtpDrafter>(s);
    doli::mtp::SpecOptions so;
    so.fixed = mtp_ ? 2 : 0;
    doli::runtime::Generator gen(s, d.get(), so, &rec);
    const auto run = gen.generate(prompt_, greedy_options(12));
    rec.flush();
    s.set_telemetry(false);
    tel::TraceReader rd(path);
    EXPECT_EQ(rd.meta(), R"({"model":{"id":"qwen4-35b-a3b"}})");
    std::size_t n = 0;
    bool spec = false;
    while (const auto fr = rd.next()) {
      const auto f = tel::as_v2(*fr);
      EXPECT_EQ(f.version, tel::kFrameVersion2);
      EXPECT_EQ(f.model, tel::kModelQwen4_35B_A3B);
      // Frame n is the row that ran output token n - 1 (the first output
      // token comes from the prompt) and picked output token n.
      if (n + 1 < run.output.size()) {
        EXPECT_EQ(f.token, run.output[n]);
        EXPECT_EQ(f.next, run.output[n + 1]);
      }
      EXPECT_GE(f.stage_ms[tel::kSample], 0.0f);
      spec = spec || (f.flags & tel::kSpeculative);
      ++n;
    }
    EXPECT_GE(n + 1, run.output.size());
    if (mtp_) { EXPECT_TRUE(spec); }
  }
  fs::remove(path);
}
