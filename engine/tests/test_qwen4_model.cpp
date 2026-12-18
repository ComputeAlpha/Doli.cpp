// Qwen4 on the real model file (spec qwen4 14, Q1): tokenizer and prompt
// tokens against the b13415 oracle, the loaded hyperparameters, the CPU
// reference graph (chunking invariance, the oracle's first step), and the
// fast CPU session against the reference (H1: identical logits).

#include <algorithm>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/fast_cpu_session.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/runtime.h"
#include "model_paths.h"
#include "tokenizer/qwen4_chat.h"
#include "tokenizer/tokenizer.h"

namespace json = doli::json;
namespace tok = doli::tok;
namespace fs = std::filesystem;
namespace q4 = doli::qwen4;

namespace {

fs::path qwen4_path() { return doli::test::model_dir() / "qwen4" / "Qwen4-35B-A3B-Q4_K_M.gguf"; }
fs::path oracle_dir() { return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b13415-qwen4-cpu"; }

std::vector<std::int32_t> ids(const json::Value& arr) {
  std::vector<std::int32_t> out;
  for (const auto& v : arr.as_array()) out.push_back(static_cast<std::int32_t>(v.as_int()));
  return out;
}

std::vector<double> log_softmax(const std::vector<float>& l) {
  const double mx = *std::max_element(l.begin(), l.end());
  double s = 0;
  for (float v : l) s += std::exp(v - mx);
  const double z = mx + std::log(s);
  std::vector<double> out(l.size());
  for (std::size_t i = 0; i < l.size(); ++i) out[i] = l[i] - z;
  return out;
}

class Qwen4Model : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!fs::exists(qwen4_path())) return;
    file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(qwen4_path()));
    tokenizer_ = new tok::Tokenizer(tok::Tokenizer::from_gguf(*file_));
    model_ = new q4::Model(q4::Model::load(*file_));
    pool_ = new doli::cpu::ThreadPool(0);
  }
  static void TearDownTestSuite() {
    delete pool_;
    delete model_;
    delete tokenizer_;
    delete file_;
    pool_ = nullptr;
    model_ = nullptr;
    tokenizer_ = nullptr;
    file_ = nullptr;
  }
  void SetUp() override {
    if (!file_) GTEST_SKIP() << "model not found: " << qwen4_path();
  }

  static json::Value generation(const std::string& id) {
    return json::parse(doli::test::read_file(oracle_dir() / "generations" / (id + ".json")));
  }

  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline tok::Tokenizer* tokenizer_ = nullptr;
  static inline q4::Model* model_ = nullptr;
  static inline doli::cpu::ThreadPool* pool_ = nullptr;
};

}  // namespace

TEST_F(Qwen4Model, HyperParameters) {
  const auto& hp = model_->hp;
  EXPECT_EQ(hp.n_layer, 40);
  EXPECT_EQ(hp.n_embd, 2048);
  EXPECT_EQ(hp.n_vocab, 248320);
  EXPECT_EQ(hp.hc, 4);
  EXPECT_EQ(hp.n_expert, 256);
  EXPECT_EQ(hp.n_expert_used, 8);
  EXPECT_EQ(hp.ple_layer, 1);
  EXPECT_EQ(hp.n_ple_heads(), 16);
  for (int il = 0; il < hp.n_layer; ++il)
    EXPECT_EQ(hp.is_recurrent[static_cast<std::size_t>(il)], il % 4 != 3) << il;
}

TEST_F(Qwen4Model, TokenizerStringsMatchOracle) {
  const auto cases = json::parse(doli::test::read_file(oracle_dir() / "tokenizer.json"));
  ASSERT_GE(cases.size(), 30u);
  for (const auto& c : cases.as_array()) {
    const std::string& text = c.at("text").as_string();
    const auto id = c.at("id").as_string();
    EXPECT_EQ(tokenizer_->encode(text, false), ids(c.at("plain").at("ids"))) << id;
    EXPECT_EQ(tokenizer_->encode(text, true), ids(c.at("parse_special").at("ids"))) << id;
    if (c.at("plain_roundtrip_ok").as_bool()) {
      EXPECT_EQ(tokenizer_->decode(tokenizer_->encode(text, false), true), text) << id;
    }
  }
}

TEST_F(Qwen4Model, PromptTokensMatchOracle) {
  int checked = 0;
  for (const auto& e : fs::directory_iterator(oracle_dir() / "generations")) {
    const auto g = json::parse(doli::test::read_file(e.path()));
    EXPECT_EQ(tokenizer_->encode(g.at("prompt_text").as_string(), true), ids(g.at("prompt_tokens")))
        << e.path().filename();
    ++checked;
  }
  EXPECT_GE(checked, 14);
}

// One prefill, uneven chunks and token-by-token decoding compute the same
// thing: the recurrent, convolution, n-gram and indexer state carries across
// chunk boundaries (kpool 4: chunks of 3 split indexer blocks).
TEST_F(Qwen4Model, ChunkingDoesNotChangeLogits) {
  const auto g = generation("chat_arithmetic");
  auto toks = ids(g.at("prompt_tokens"));
  ASSERT_GT(toks.size(), 20u);
  const auto run = [&](int ubatch, bool one_by_one) {
    q4::CpuSession::Options so;
    so.max_ctx = 256;
    so.ubatch = ubatch;
    q4::CpuSession s(*model_, *pool_, so);
    if (!one_by_one) return s.decode(toks);
    std::vector<float> l;
    for (const auto t : toks) l = s.decode(std::vector<std::int32_t>{t});
    return l;
  };
  const auto whole = run(512, false);
  ASSERT_EQ(whole.size(), static_cast<std::size_t>(model_->hp.n_vocab));
  for (const auto& [ubatch, one] : {std::pair{3, false}, std::pair{1, true}}) {
    const auto other = run(ubatch, one);
    double max_d = 0;
    for (std::size_t i = 0; i < whole.size(); ++i) max_d = std::max(max_d, double{std::fabs(whole[i] - other[i])});
    EXPECT_LT(max_d, 1e-3) << "ubatch " << ubatch;
  }
}

// The first step of a short case against llama.cpp's CPU run: same arg-max,
// the likely band within the main spec's 0.6 nats. (Later steps drift: the
// report qwen4 Q1 measures how far, beside llama.cpp's own CPU-GPU spread.)
TEST_F(Qwen4Model, FirstStepMatchesOracle) {
  for (const char* id : {"chat_arithmetic", "chat_reasoning_high", "raw_completion"}) {
    const auto g = generation(id);
    q4::CpuSession::Options so;
    so.max_ctx = 512;
    q4::CpuSession s(*model_, *pool_, so);
    const auto lp = log_softmax(s.decode(ids(g.at("prompt_tokens"))));
    const auto& top = g.at("steps").as_array().at(0).at("top").as_array();
    const auto first = static_cast<std::size_t>(top.at(0).as_array().at(0).as_int());
    EXPECT_EQ(static_cast<std::size_t>(std::max_element(lp.begin(), lp.end()) - lp.begin()), first) << id;
    for (const auto& t : top) {
      const double want = t.as_array().at(1).as_double();
      if (want < -2) continue;
      const auto tid = static_cast<std::size_t>(t.as_array().at(0).as_int());
      EXPECT_NEAR(lp[tid], want, 0.6) << id << " token " << tid;
    }
  }
}

namespace {

// Prompt tokens of the oracle cases, repeated to n tokens.
std::vector<std::int32_t> long_prompt(const json::Value& g, std::size_t n) {
  const auto base = ids(g.at("prompt_tokens"));
  std::vector<std::int32_t> out;
  while (out.size() < n) out.insert(out.end(), base.begin(), base.end());
  out.resize(n);
  return out;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

// The fast session computes what the reference computes, value for value:
// a prompt past the indexer's selection threshold (2,048 tokens), then
// decode steps through the chunked parallel selection (sel_chunk lowered),
// and step()'s top-k agrees with the logits.
TEST_F(Qwen4Model, FastCpuSessionMatchesReferenceExactly) {
  const auto toks = long_prompt(generation("chat_multiturn"), 2600);
  q4::CpuSession::Options ro;
  ro.max_ctx = 2700;
  q4::CpuSession ref(*model_, *pool_, ro);
  q4::FastCpuSession::Options fo;
  fo.max_ctx = 2700;
  fo.sel_chunk = 64;  // 2,600 tokens: 650 blocks, eleven chunks
  q4::FastCpuSession fast(*model_, *pool_, fo);
  ASSERT_TRUE(same(ref.decode(toks), fast.decode(toks)));
  std::int32_t t = 1000;
  for (int i = 0; i < 4; ++i) {
    const auto lr = ref.decode(std::vector<std::int32_t>{t});
    const auto top = fast.step(t, 4);
    const auto best = static_cast<std::int32_t>(std::max_element(lr.begin(), lr.end()) - lr.begin());
    ASSERT_EQ(top.ids[0], best) << "step " << i;
    ASSERT_GE(top.logprobs[0], top.logprobs[1]);
    t = best;
  }
  EXPECT_EQ(fast.n_past(), ref.n_past());
}

// Decode-sized chunks (three tokens: the per-dimension paths) and five
// (the per-token paths) agree with the reference run the same way.
TEST_F(Qwen4Model, FastCpuSessionSmallChunksMatchReference) {
  const auto toks = long_prompt(generation("chat_arithmetic"), 64);
  for (const int ubatch : {3, 5}) {
    q4::CpuSession::Options ro;
    ro.max_ctx = 128;
    ro.ubatch = ubatch;
    q4::CpuSession ref(*model_, *pool_, ro);
    q4::FastCpuSession::Options fo;
    fo.max_ctx = 128;
    fo.ubatch = ubatch;
    q4::FastCpuSession fast(*model_, *pool_, fo);
    EXPECT_TRUE(same(ref.decode(toks, true), fast.decode(toks, true))) << "ubatch " << ubatch;
  }
}

// The timing fill continues from the position given, and decode runs there.
TEST_F(Qwen4Model, FastCpuSessionTimingFill) {
  q4::FastCpuSession::Options fo;
  fo.max_ctx = 20000;
  q4::FastCpuSession fast(*model_, *pool_, fo);
  fast.set_position_for_timing(16384);
  EXPECT_EQ(fast.n_past(), 16384);
  const auto top = fast.step(1000, 2);
  EXPECT_EQ(fast.n_past(), 16385);
  EXPECT_EQ(top.ids.size(), 2u);
  EXPECT_TRUE(std::isfinite(top.logprobs[0]));
  EXPECT_THROW(fast.set_position_for_timing(20000), std::length_error);
}

// Rewind (spec 8.2): back to a snapshot inside a pooled block, then a
// different continuation, equals a fresh prefill bit for bit; a snapshot
// past the rewritten positions is refused. Parking (8.3): a parked
// sequence comes back exactly after another one overwrote the caches.
TEST_F(Qwen4Model, FastCpuSessionSnapshotsAndParking) {
  const auto toks = long_prompt(generation("chat_multiturn"), 90);
  q4::FastCpuSession::Options fo;
  fo.max_ctx = 256;
  q4::FastCpuSession s(*model_, *pool_, fo);
  const std::span<const std::int32_t> all(toks);
  s.decode(all.subspan(0, 34));
  const auto snap = s.snapshot();
  ASSERT_TRUE(snap);
  s.decode(all.subspan(34, 30));
  const auto later = s.snapshot();
  s.restore(*snap);
  EXPECT_EQ(s.n_past(), 34);
  const std::vector<std::int32_t> other(toks.rbegin(), toks.rbegin() + 40);
  const auto a = s.decode(other, true);
  EXPECT_FALSE(s.can_restore(*later));
  std::vector<std::int32_t> fresh_toks(toks.begin(), toks.begin() + 34);
  fresh_toks.insert(fresh_toks.end(), other.begin(), other.end());
  q4::FastCpuSession f(*model_, *pool_, fo);
  const auto full = f.decode(fresh_toks, true);
  const std::size_t V = static_cast<std::size_t>(model_->hp.n_vocab);
  EXPECT_TRUE(same(a, std::vector<float>(full.end() - static_cast<std::ptrdiff_t>(40 * V), full.end())));

  // Park the 74-token sequence, run an unrelated one, come back.
  const auto parked = s.park();
  std::printf("snapshot %.1f MiB, parked %.1f MiB at %lld\n", static_cast<double>(snap->bytes()) / (1 << 20),
              static_cast<double>(parked->bytes()) / (1 << 20), static_cast<long long>(parked->position()));
  s.reset();
  s.decode(all.subspan(0, 80));
  s.restore(*parked);
  const auto b = s.decode(all.subspan(80, 6), true);
  f.reset();
  fresh_toks.insert(fresh_toks.end(), toks.begin() + 80, toks.begin() + 86);
  const auto full2 = f.decode(fresh_toks, true);
  EXPECT_TRUE(same(b, std::vector<float>(full2.end() - static_cast<std::ptrdiff_t>(6 * V), full2.end())));
}

// Image rows with M-RoPE positions (Q6): the fast session agrees with the
// reference bit for bit; the grid changes the result (positions are not
// the slots); a snapshot taken after an image restores exactly.
TEST_F(Qwen4Model, ImageRowsTakeMropePositions) {
  const auto toks = long_prompt(generation("chat_multiturn"), 120);
  const auto& hp = model_->hp;
  const std::int64_t E = hp.n_embd, at = 21, gw = 8, gh = 6, n_img = gw * gh;
  std::vector<float> img(static_cast<std::size_t>(n_img * E));
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  for (auto& v : img) v = nd(rng);
  using Rows = doli::graph::Session::InputRows;
  const Rows grid[] = {{at, n_img, img.data(), static_cast<int>(gw)}};
  const Rows flat[] = {{at, n_img, img.data(), 0}};
  const std::size_t V = static_cast<std::size_t>(hp.n_vocab);
  const std::span<const std::int32_t> all(toks);

  q4::CpuSession::Options ro;
  ro.max_ctx = 256;
  ro.ubatch = 50;  // chunks split the image
  q4::CpuSession ref(*model_, *pool_, ro);
  q4::FastCpuSession::Options fo;
  fo.max_ctx = 256;
  fo.ubatch = 50;
  q4::FastCpuSession fast(*model_, *pool_, fo);
  const auto a = ref.decode_with_rows(all.subspan(0, 100), grid, true);
  const auto b = fast.decode_with_rows(all.subspan(0, 100), grid, true);
  EXPECT_TRUE(same(a, b));
  const auto a2 = ref.decode(all.subspan(100, 6), true);
  const auto b2 = fast.decode(all.subspan(100, 6), true);
  EXPECT_TRUE(same(a2, b2));

  // Without the grid the image rows sit at their slots: different logits
  // from the image on, the same before it.
  ref.reset();
  const auto c = ref.decode_with_rows(all.subspan(0, 100), flat, true);
  EXPECT_TRUE(std::equal(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(at * V), c.begin()));
  EXPECT_FALSE(std::equal(a.end() - static_cast<std::ptrdiff_t>(V), a.end(), c.end() - static_cast<std::ptrdiff_t>(V)));

  // Snapshot after the image, run on, rewind, run the same tokens again.
  fast.reset();
  fast.decode_with_rows(all.subspan(0, 90), grid);
  const auto snap = fast.snapshot();
  const auto first = fast.decode(all.subspan(90, 16), true);
  fast.restore(*snap);
  const auto again = fast.decode(all.subspan(90, 16), true);
  EXPECT_TRUE(same(first, again));
  EXPECT_TRUE(same(std::vector<float>(first.end() - static_cast<std::ptrdiff_t>(6 * V), first.end()), b2));
  // Back before the image, text only: as a fresh text-only sequence.
  fast.reset();
  fast.decode(all.subspan(0, 20));
  const auto text_snap = fast.snapshot();
  const Rows later[] = {{at - 20, n_img, img.data(), static_cast<int>(gw)}};
  fast.decode_with_rows(all.subspan(20, 80), later);
  fast.restore(*text_snap);
  const auto t1 = fast.decode(all.subspan(20, 4), true);
  q4::FastCpuSession plain(*model_, *pool_, fo);
  const auto t2 = plain.decode(all.subspan(0, 24), true);
  EXPECT_TRUE(same(t1, std::vector<float>(t2.end() - static_cast<std::ptrdiff_t>(4 * V), t2.end())));
}

// Decision 2026-12-18 (H1): `1m` is not offered on the CPU.
TEST_F(Qwen4Model, RuntimeRefusesOneMillionOnTheCpu) {
  q4::Runtime::Options ro;
  ro.devices = "cpu";
  ro.mode = "1m";
  EXPECT_THROW(q4::Runtime(*model_, ro), std::invalid_argument);
}
