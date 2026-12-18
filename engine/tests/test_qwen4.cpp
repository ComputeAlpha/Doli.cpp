// Qwen4 pieces that need no model file (spec qwen4 14, Q1): the chat render
// against the b13415 oracle's /apply-template text, and the n-gram (PLE) row
// hash.

#include <array>
#include <cstdint>
#include <stdexcept>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/json.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/placement.h"
#include "graph/qwen4/positions.h"
#include "graph/qwen4/runtime.h"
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

// Placement (spec qwen4 6.2): synthetic sizes, 4 layers of 8 experts of
// 10 bytes; a stage costs 100 bytes plus 10 per layer (and 50 for the head).
namespace {
doli::qwen4::PlanRequest plan_request(std::size_t budget0, std::size_t budget1) {
  doli::qwen4::PlanRequest r;
  r.n_layer = 4;
  r.n_expert = 8;
  r.expert_bytes = 10;
  r.stage_bytes = [](int l0, int l1, bool head) {
    return std::size_t{100} + std::size_t(l1 - l0) * 10 + (head ? 50 : 0);
  };
  r.devices = {{1, "first", budget0}, {0, "last", budget1}};
  return r;
}
}  // namespace

TEST(Qwen4Placement, FirstStageTakesWholeLayersThenRanksExperts) {
  // First stage: 100 + 2 x (10 + 80) = 280 fits two whole layers, not three (370).
  auto r = plan_request(300, 100 + 20 + 50 + 70);  // last stage: room for 7 experts
  doli::qwen4::UsageTable u = doli::qwen4::UsageTable::uniform(4, 8);
  u.prefill.assign(32, 0.0);
  // Layer 2: experts 5 and 6 busiest; layer 3: expert 1 above everything.
  u.decode[2 * 8 + 5] = 50;
  u.decode[2 * 8 + 6] = 40;
  u.decode[3 * 8 + 1] = 90;
  u.prefill[3 * 8 + 4] = 1000;  // prefill only breaks ties
  r.usage = &u;
  const auto p = doli::qwen4::make_plan(r);
  ASSERT_EQ(p.stages.size(), 2u);
  EXPECT_EQ(p.stages[0].l0, 0);
  EXPECT_EQ(p.stages[0].l1, 2);
  EXPECT_EQ(p.stages[0].resident_experts, 16);
  EXPECT_FALSE(p.stages[0].head);
  EXPECT_TRUE(p.stages[1].head);
  EXPECT_EQ(p.stages[1].resident_experts, 7);
  EXPECT_EQ(p.host_experts, 9);
  EXPECT_EQ(p.host_expert_bytes, 90u);
  // The best scores across the last stage's layers, prefill as tie-break.
  EXPECT_TRUE(p.resident[3][1]);
  EXPECT_TRUE(p.resident[2][5]);
  EXPECT_TRUE(p.resident[2][6]);
  EXPECT_TRUE(p.resident[3][4]);
  for (int l = 0; l < 2; ++l)
    for (int e = 0; e < 8; ++e) EXPECT_TRUE(p.resident[l][e]) << l << " " << e;
}

TEST(Qwen4Placement, FixedSplitAndErrors) {
  auto r = plan_request(1000, 1000);
  r.split = 1;
  const auto p = doli::qwen4::make_plan(r);
  EXPECT_EQ(p.stages[0].l1, 1);
  EXPECT_EQ(p.host_experts, 0);
  EXPECT_EQ(p.resident_decode_share, 1.0);
  // A first stage that cannot hold its layers whole is an error.
  auto bad = plan_request(150, 1000);
  bad.split = 2;
  EXPECT_THROW(doli::qwen4::make_plan(bad), std::runtime_error);
  // So is a last stage without room for its fixed part.
  EXPECT_THROW(doli::qwen4::make_plan(plan_request(1000, 100)), std::runtime_error);
}

// Start-up selection (H1): the --devices grammar, the CPU configuration
// regardless of the cards, the modes and each configuration's default.
TEST(Qwen4Runtime, DevicesAndModes) {
  EXPECT_EQ(doli::qwen4::Runtime::resolve("cpu"), "cpu");
  for (const char* bad : {"", "0,", ",1", "a", "0,0", "0,1,2", "-1"}) {
    EXPECT_THROW(doli::qwen4::Runtime::resolve(bad), std::invalid_argument) << bad;
  }
  EXPECT_EQ(doli::qwen4::Runtime::default_mode("cpu"), "64k");
  EXPECT_EQ(doli::qwen4::Runtime::default_mode("gpu0"), "256k");
  EXPECT_EQ(doli::qwen4::Runtime::default_mode("dual"), "256k");
  EXPECT_EQ(doli::qwen4::Runtime::mode_ctx("64k"), 65536);
  EXPECT_EQ(doli::qwen4::Runtime::mode_ctx("256k"), 262144);
  EXPECT_EQ(doli::qwen4::Runtime::mode_ctx("1m"), 1048576);
  EXPECT_THROW(doli::qwen4::Runtime::mode_ctx("32k"), std::invalid_argument);
}

// M-RoPE positions as llama.cpp's mtmd assigns them: an image of gw x gh
// merged tokens at running position q0 takes (q0, q0 + i / gw, q0 + i % gw)
// and moves the running position on by max(gw, gh).
TEST(Qwen4Positions, ImagesFollowMtmd) {
  doli::qwen4::Positions p;
  EXPECT_TRUE(p.empty());
  EXPECT_EQ(p.at(7), (std::array<std::int64_t, 3>{7, 7, 7}));
  p.add_image(10, 12, 4);  // 4 wide, 3 high at slots 10..21
  EXPECT_EQ(p.at(9), (std::array<std::int64_t, 3>{9, 9, 9}));
  EXPECT_EQ(p.at(10), (std::array<std::int64_t, 3>{10, 10, 10}));
  EXPECT_EQ(p.at(15), (std::array<std::int64_t, 3>{10, 11, 11}));
  EXPECT_EQ(p.at(21), (std::array<std::int64_t, 3>{10, 12, 13}));
  EXPECT_EQ(p.at(22), (std::array<std::int64_t, 3>{14, 14, 14}));  // 10 + max(4, 3)
  p.add_image(25, 6, 2);  // 2 wide, 3 high; q0 = 17
  EXPECT_EQ(p.at(25), (std::array<std::int64_t, 3>{17, 17, 17}));
  EXPECT_EQ(p.at(30), (std::array<std::int64_t, 3>{17, 19, 18}));
  EXPECT_EQ(p.at(31), (std::array<std::int64_t, 3>{20, 20, 20}));
  std::vector<std::int32_t> f(6);
  p.fill(29, 31, f.data());
  EXPECT_EQ(f, (std::vector<std::int32_t>{17, 19, 17, 17, 19, 18}));
  p.truncate(25);
  EXPECT_EQ(p.at(31), (std::array<std::int64_t, 3>{23, 23, 23}));
  EXPECT_THROW(p.add_image(20, 4, 2), std::invalid_argument);  // overlaps the first image
  EXPECT_THROW(p.add_image(40, 5, 2), std::invalid_argument);  // not whole rows
  p.clear();
  EXPECT_TRUE(p.empty());
}
