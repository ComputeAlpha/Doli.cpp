// Qwen4 pieces that need no model file (spec qwen4 14, Q1): the chat render
// against the b13415 oracle's /apply-template text, and the n-gram (PLE) row
// hash.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/json.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/model.h"
#include "model_paths.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/qwen4_chat.h"

namespace json = doli::json;
namespace tok = doli::tok;
namespace fs = std::filesystem;

namespace {

fs::path qwen4_oracle_dir() {
  return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b13415-qwen4";
}

tok::Qwen4ChatOptions options_of(const json::Value& c) {
  tok::Qwen4ChatOptions o;
  if (const auto* e = c.find("reasoning_effort")) o.reasoning_effort = *e;
  if (const auto* e = c.find("enable_thinking")) o.enable_thinking = *e;
  if (const auto* t = c.find("tools")) o.tools = *t;
  return o;
}

json::Value parse(const std::string& s) { return json::parse(s); }

}  // namespace

TEST(Qwen4Chat, RenderMatchesOracleForEveryCase) {
  int checked = 0;
  for (const auto& e : fs::directory_iterator(qwen4_oracle_dir() / "generations")) {
    const auto g = json::parse(doli::test::read_file(e.path()));
    const auto& c = g.at("case");
    if (c.at("kind").as_string() != "chat") continue;
    bool long_input = false;  // content loaded from a file at capture time
    for (const auto& m : c.at("messages").as_array()) long_input |= m.at("content").is_object();
    if (long_input) continue;
    const auto opts = options_of(c);
    const std::string& want = g.at("prompt_text").as_string();
    EXPECT_EQ(tok::render_qwen4_chat(c.at("messages"), opts), want) << e.path().filename();
    // The parts concatenate to the same text.
    std::string joined;
    for (const auto& p : tok::render_qwen4_chat_parts(c.at("messages"), opts)) joined += p.text;
    EXPECT_EQ(joined, want) << e.path().filename();
    ++checked;
  }
  EXPECT_GE(checked, 12);
}

TEST(Qwen4Chat, EffortAndThinkingOptions) {
  const auto msgs = parse(R"([{"role":"user","content":"hi"}])");
  tok::Qwen4ChatOptions o;
  EXPECT_EQ(tok::qwen4_effort(o), "high");
  o.enable_thinking = json::Value(false);
  EXPECT_EQ(tok::qwen4_effort(o), "off");
  o.reasoning_effort = json::Value(std::string("off"));
  EXPECT_NO_THROW(tok::render_qwen4_chat(msgs, o));
  o.enable_thinking = json::Value(true);
  EXPECT_THROW(tok::render_qwen4_chat(msgs, o), tok::ChatError);  // conflicting settings
  tok::Qwen4ChatOptions bad;
  bad.reasoning_effort = json::Value(std::string("maximum"));
  EXPECT_THROW(tok::render_qwen4_chat(msgs, bad), tok::ChatError);
}

TEST(Qwen4Chat, RejectsMalformedMessages) {
  EXPECT_THROW(tok::render_qwen4_chat(parse(R"({"role":"user"})")), tok::ChatError);
  EXPECT_THROW(tok::render_qwen4_chat(parse(R"([{"role":"wizard","content":"x"}])")), tok::ChatError);
  tok::Qwen4ChatOptions o;
  o.tools = parse(R"({"name":"not an array"})");
  EXPECT_THROW(tok::render_qwen4_chat(parse(R"([{"role":"user","content":"x"}])"), o), tok::ChatError);
}

// The n-gram rows on small, hand-checked parameters: 2 heads per n-gram
// order, orders 2 and 3, EOS 99.
TEST(Qwen4Ngram, RowsFollowTheHash) {
  doli::qwen4::HParams hp;
  hp.ple_ngram = 3;
  hp.ple_heads_per_ngram = 2;
  hp.ple_eos = 99;
  hp.ple_multipliers = {3, 5, 7};
  hp.ple_vocab = {11, 13, 17, 19};
  hp.ple_offsets = {0, 11, 24, 41};
  using Rows = std::vector<std::int32_t>;
  const auto rows = [&](Rows h) { return doli::qwen4::CpuSession::ngram_rows(hp, h); };
  // 30*3 ^ 20*5 = 62 (bigram), 62 ^ 10*7 = 120 (trigram); row = mixed % vocab + offset.
  EXPECT_EQ(rows({10, 20, 30}), (Rows{7, 21, 25, 47}));
  // The start of the sequence reads as EOS: 30*3 ^ 99*5 = 437, 437 ^ 99*7 = 768.
  EXPECT_EQ(rows({30}), (Rows{8, 19, 27, 49}));
  // An EOS predecessor cuts the window: the same as the start.
  EXPECT_EQ(rows({10, 99, 30}), (Rows{8, 19, 27, 49}));
  // The token's own EOS keeps its context: 99*3 ^ 20*5 = 333, 333 ^ 70 = 267.
  EXPECT_EQ(rows({10, 20, 99}), (Rows{3, 19, 36, 42}));
  // Only the last ple_ngram tokens count.
  EXPECT_EQ(rows({1, 2, 3, 10, 20, 30}), rows({10, 20, 30}));
  EXPECT_THROW(rows({}), std::invalid_argument);
}

// The multiplies wrap modulo 2^64 (llama.cpp's uint64_t arithmetic).
TEST(Qwen4Ngram, MultipliesWrap) {
  doli::qwen4::HParams hp;
  hp.ple_ngram = 2;
  hp.ple_heads_per_ngram = 1;
  hp.ple_eos = 0;
  hp.ple_multipliers = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full};
  hp.ple_vocab = {1000003};
  hp.ple_offsets = {5};
  const std::uint64_t mixed = std::uint64_t{248000} * hp.ple_multipliers[0] ^
                              std::uint64_t{17} * hp.ple_multipliers[1];
  const std::vector<std::int32_t> h{17, 248000};
  EXPECT_EQ(doli::qwen4::CpuSession::ngram_rows(hp, h),
            (std::vector<std::int32_t>{static_cast<std::int32_t>(mixed % 1000003 + 5)}));
}
