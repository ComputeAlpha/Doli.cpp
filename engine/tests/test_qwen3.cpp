// Qwen3 aux models (graph/qwen3) against llama.cpp b12779 reference outputs
// (eval/oracle/llamacpp-b12779/qwen3.json, bench/oracle/capture_aux.py).

#include <cmath>
#include <filesystem>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "common/json.h"
#include "graph/qwen3/qwen3.h"
#include "model_paths.h"

namespace json = doli::json;
namespace q3 = doli::graph::qwen3;
namespace tok = doli::tok;

namespace {

std::vector<tok::Token> ids(const json::Value& arr) {
  std::vector<tok::Token> out;
  for (const auto& v : arr.as_array()) {
    out.push_back(static_cast<tok::Token>(v.is_object() ? v.at("id").as_int() : v.as_int()));
  }
  return out;
}

const json::Value& oracle() {
  static const json::Value v =
      json::parse(doli::test::read_file(doli::test::oracle_dir() / "qwen3.json"));
  return v;
}

class Qwen3Embed : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (std::filesystem::exists(doli::test::qwen3_embed_path())) {
      model_ = q3::Model::load(doli::test::qwen3_embed_path()).release();
    }
  }
  static void TearDownTestSuite() {
    delete model_;
    model_ = nullptr;
  }
  void SetUp() override {
    if (!model_) GTEST_SKIP() << "model not found: " << doli::test::qwen3_embed_path();
  }
  static inline q3::Model* model_ = nullptr;
};

class Qwen3Rerank : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (std::filesystem::exists(doli::test::qwen3_rerank_path())) {
      model_ = q3::Model::load(doli::test::qwen3_rerank_path()).release();
    }
  }
  static void TearDownTestSuite() {
    delete model_;
    model_ = nullptr;
  }
  void SetUp() override {
    if (!model_) GTEST_SKIP() << "model not found: " << doli::test::qwen3_rerank_path();
  }
  static inline q3::Model* model_ = nullptr;
};

double cosine(const std::vector<float>& a, const std::vector<double>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    ab += a[i] * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += b[i] * b[i];
  }
  return ab / std::sqrt(aa * bb);
}

double logit(double p) {
  p = std::clamp(p, 1e-12, 1.0 - 1e-12);
  return std::log(p / (1.0 - p));
}

}  // namespace

TEST_F(Qwen3Embed, ConfigFromGguf) {
  const auto& c = model_->config();
  EXPECT_EQ(c.n_layer, 28);
  EXPECT_EQ(c.n_embd, 1024);
  EXPECT_EQ(c.n_head, 16);
  EXPECT_EQ(c.n_head_kv, 8);
  EXPECT_EQ(c.head_dim, 128);
  EXPECT_EQ(c.n_ff, 3072);
  EXPECT_EQ(c.pooling, q3::Pooling::kLast);
  EXPECT_EQ(model_->tokenizer().pre_split_kind(), tok::PreSplit::kQwen2);
}

TEST_F(Qwen3Embed, TokenizerMatchesOracle) {
  const auto& t = model_->tokenizer();
  for (const auto& c : oracle().at("tokenizer").as_array()) {
    const std::string& text = c.at("text").as_string();
    const auto id = c.at("id").as_string();
    EXPECT_EQ(t.encode(text, false), ids(c.at("plain"))) << id;
    EXPECT_EQ(t.encode(text, true), ids(c.at("parse_special"))) << id;
  }
}

TEST_F(Qwen3Embed, EmbeddingsMatchOracle) {
  std::vector<std::vector<tok::Token>> seqs;
  std::vector<std::vector<double>> want;
  std::vector<std::string> names;
  for (const auto& c : oracle().at("embed").as_array()) {
    const auto toks = model_->embed_tokens(c.at("text").as_string());
    EXPECT_EQ(toks, ids(c.at("tokens"))) << c.at("id").as_string();
    seqs.push_back(toks);
    std::vector<double> e;
    for (const auto& v : c.at("embedding").as_array()) e.push_back(v.as_double());
    want.push_back(std::move(e));
    names.push_back(c.at("id").as_string());
  }
  const auto got = model_->run(seqs);
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_EQ(got[i].size(), want[i].size());
    const double cs = cosine(got[i], want[i]);
    EXPECT_GT(cs, 0.999) << names[i];
    RecordProperty(names[i], std::to_string(cs));
  }
}

TEST_F(Qwen3Embed, BatchingDoesNotChangeResults) {
  const std::vector<std::string> texts = {"first input text", "a second, longer input about caches",
                                          "third"};
  const auto together = model_->embed(texts);
  for (std::size_t i = 0; i < texts.size(); ++i) {
    const auto alone = model_->embed(std::span(&texts[i], 1));
    ASSERT_EQ(alone[0].size(), together[i].size());
    for (std::size_t k = 0; k < alone[0].size(); ++k) EXPECT_EQ(alone[0][k], together[i][k]) << i;
  }
}

TEST_F(Qwen3Rerank, ScoresMatchOracle) {
  EXPECT_EQ(model_->config().pooling, q3::Pooling::kRank);
  EXPECT_EQ(model_->config().n_cls_out, 2);
  for (const auto& c : oracle().at("rerank").as_array()) {
    std::vector<std::string> docs;
    for (const auto& d : c.at("documents").as_array()) docs.push_back(d.as_string());
    const auto scores = model_->rerank(c.at("query").as_string(), docs);
    const auto& want = c.at("scores").as_array();
    ASSERT_EQ(scores.size(), want.size());
    for (std::size_t i = 0; i < scores.size(); ++i) {
      EXPECT_NEAR(logit(scores[i]), logit(want[i].as_double()), 0.25)
          << c.at("id").as_string() << " doc " << i << ": " << scores[i] << " vs " << want[i].as_double();
    }
  }
}
