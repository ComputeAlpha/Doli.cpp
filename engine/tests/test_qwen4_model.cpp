// Qwen4 on the real model file (spec qwen4 14, Q1): tokenizer and prompt
// tokens against the b13415 oracle, the loaded hyperparameters, and the CPU
// reference graph (chunking invariance, the oracle's first step).

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/model.h"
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
