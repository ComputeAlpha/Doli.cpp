// Chat formats (spec qwen4 9.2): rendering through the interface, the
// output parsers, the tool-call grammars and the turn recipe, with the real
// tokenizers of both models.

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chat/format.h"
#include "chat/qwen4.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "model_paths.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/qwen4_chat.h"
#include "tokenizer/tokenizer.h"

namespace fs = std::filesystem;
namespace json = doli::json;
namespace chat = doli::chat;
namespace tok = doli::tok;

namespace {

fs::path qwen4_path() { return doli::test::model_dir() / "qwen4" / "Qwen4-35B-A3B-Q4_K_M.gguf"; }
fs::path inkling_path() { return doli::test::model_dir() / "inkling-2-mini" / "Inkling-2-Mini-UD-Q4_K_M.gguf"; }

std::unique_ptr<tok::Tokenizer> load_tokenizer(const fs::path& p) {
  if (!fs::exists(p)) return nullptr;
  const auto f = doli::gguf::GgufFile::open(p);
  return std::make_unique<tok::Tokenizer>(tok::Tokenizer::from_gguf(f));
}

const json::Value kTools = json::parse(R"([
  {"type": "function", "function": {"name": "get_weather", "description": "Weather",
   "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                                   "units": {"type": "string"}}}}},
  {"type": "function", "function": {"name": "search", "parameters": {"type": "object",
   "properties": {"query": {"type": "string"}, "filters": {"type": "object"}}}}}
])");

// Output tokens from text with control tokens spelled out, as the model
// would produce them.
std::vector<std::int32_t> output_ids(const tok::Tokenizer& t, const std::vector<std::string>& parts) {
  std::vector<std::int32_t> ids;
  for (const auto& p : parts) {
    if (const auto id = t.find(p); id && t.is_control(*id)) {
      ids.push_back(*id);
    } else {
      const auto e = t.encode(p, false);
      ids.insert(ids.end(), e.begin(), e.end());
    }
  }
  return ids;
}

struct Fed {
  std::string reasoning, text, names, args;
  std::vector<chat::Delta> deltas;
};

Fed feed(const tok::Tokenizer& t, chat::Parser& p, const std::vector<std::int32_t>& ids) {
  Fed f;
  for (const auto id : ids) p.feed(id, t.piece(id, true), f.deltas);
  p.finish({}, f.deltas);
  for (const auto& d : f.deltas) {
    if (d.channel == chat::Channel::kReasoning) f.reasoning += d.text;
    if (d.channel == chat::Channel::kText) f.text += d.text;
    if (d.channel == chat::Channel::kToolCall) {
      f.names += d.name;
      f.args += d.arguments_delta;
    }
  }
  return f;
}

class Qwen4Chat : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    tok_ = load_tokenizer(qwen4_path()).release();
    if (tok_) fmt_ = chat::make_format("qwen4exp", *tok_).release();
  }
  static void TearDownTestSuite() {
    delete fmt_;
    delete tok_;
  }
  void SetUp() override {
    if (!tok_) GTEST_SKIP() << "model not found: " << qwen4_path();
  }
  static inline tok::Tokenizer* tok_ = nullptr;
  static inline chat::Format* fmt_ = nullptr;
};

}  // namespace

TEST_F(Qwen4Chat, RenderMatchesTemplateAndMarksPrefix) {
  const auto msgs = json::parse(R"([{"role": "system", "content": "You are terse."},
                                    {"role": "user", "content": "Weather in Paris?"}])");
  chat::RenderOptions o;
  o.tools = kTools;
  const auto p = fmt_->render(msgs, o);
  tok::Qwen4ChatOptions q;
  q.tools = kTools;
  EXPECT_EQ(p.tokens, tok::encode_qwen4_chat(*tok_, msgs, q));
  EXPECT_TRUE(p.starts_in_reasoning);
  ASSERT_EQ(p.prefix_ends.size(), 2u);
  // The first ends the effort line and tools, the second the caller's system
  // message: each right after "<|im_end|>\n".
  const std::string a = tok_->decode({p.tokens.begin(), p.tokens.begin() + p.prefix_ends[0]}, true);
  const std::string b = tok_->decode({p.tokens.begin(), p.tokens.begin() + p.prefix_ends[1]}, true);
  EXPECT_TRUE(a.ends_with("</tool_call><|im_end|>\n")) << a.substr(a.size() - 40);
  EXPECT_TRUE(b.ends_with("You are terse.<|im_end|>\n"));
  EXPECT_EQ(fmt_->render_text(msgs, o), tok::render_qwen4_chat(msgs, q));

  chat::RenderOptions off;
  off.reasoning_effort = "off";
  EXPECT_FALSE(fmt_->render(msgs, off).starts_in_reasoning);
}

TEST_F(Qwen4Chat, ParsesReasoningTextAndToolCalls) {
  chat::RenderOptions o;
  o.tools = kTools;
  chat::Prompt pr;
  pr.starts_in_reasoning = true;
  auto p = fmt_->parser(pr, o);
  const auto ids = output_ids(*tok_, {"\nThe user wants weather.\n", "</think>", "\n\nChecking now.", "<tool_call>",
                                      "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
                                      "<parameter=days>\n3\n</parameter>\n</function>\n",
                                      "</tool_call>", "<tool_call>",
                                      "\n<function=search>\n<parameter=query>\nrain 42\n</parameter>\n"
                                      "<parameter=filters>\n{\"region\": \"EU\"}\n</parameter>\n</function>\n",
                                      "</tool_call>", "<|im_end|>"});
  const auto f = feed(*tok_, *p, ids);
  EXPECT_EQ(f.reasoning, "The user wants weather.");
  EXPECT_EQ(f.text, "Checking now.");
  EXPECT_EQ(p->reasoning(), f.reasoning);
  EXPECT_EQ(p->text(), f.text);
  ASSERT_EQ(p->tool_calls().size(), 2u);
  const auto& c0 = p->tool_calls()[0];
  EXPECT_TRUE(c0.valid);
  EXPECT_EQ(c0.id, "call_1");
  EXPECT_EQ(c0.name, "get_weather");
  EXPECT_EQ(json::dump(c0.arguments), R"({"city":"Paris","days":3})");
  const auto& c1 = p->tool_calls()[1];
  EXPECT_EQ(json::dump(c1.arguments), R"({"query":"rain 42","filters":{"region":"EU"}})");
  EXPECT_EQ(f.names, "get_weathersearch");  // one name delta per call, before its arguments
  EXPECT_EQ(f.args, json::dump(c0.arguments) + json::dump(c1.arguments));
  // The name delta comes before the call closes.
  std::size_t name_at = 0, args_at = 0;
  for (std::size_t i = 0; i < f.deltas.size(); ++i) {
    if (f.deltas[i].index == 0 && !f.deltas[i].name.empty()) name_at = i;
    if (f.deltas[i].index == 0 && !f.deltas[i].arguments_delta.empty()) args_at = i;
  }
  EXPECT_LT(name_at, args_at);
  const auto m = p->message();
  EXPECT_EQ(m.at("tool_calls").size(), 2u);
  EXPECT_EQ(p->channels().size(), ids.size());

  // Rendered back into history, the parsed message reproduces the format.
  json::Value calls = json::Array{};
  for (const auto& c : p->tool_calls())
    calls.push_back(json::Value(json::Object{{"id", c.id}, {"type", "function"},
                                             {"function", json::Value(json::Object{{"name", c.name}, {"arguments", c.arguments}})}}));
  const json::Value hist = json::Array{
      json::Value(json::Object{{"role", "user"}, {"content", "q"}}),
      json::Value(json::Object{{"role", "assistant"}, {"reasoning_content", p->reasoning()}, {"content", p->text()},
                               {"tool_calls", calls}})};
  tok::Qwen4ChatOptions q;
  q.add_generation_prompt = false;
  const std::string text = tok::render_qwen4_chat(hist, q);
  EXPECT_NE(text.find("<think>The user wants weather.</think>Checking now.<tool_call>\n<function=get_weather>\n"
                      "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"),
            std::string::npos)
      << text;
}

TEST_F(Qwen4Chat, OffEffortStartsInTextAndUnfinishedCallsAreDropped) {
  chat::Prompt pr;  // starts_in_reasoning false
  auto p = fmt_->parser(pr, {});
  const auto f = feed(*tok_, *p, output_ids(*tok_, {"Hi there.  ", "<tool_call>", "\n<function=x>\n<parameter="}));
  EXPECT_EQ(f.reasoning, "");
  EXPECT_EQ(f.text, "Hi there.");
  EXPECT_TRUE(p->tool_calls().empty());
}

TEST_F(Qwen4Chat, UndeclaredOrMalformedCallsAreInvalid) {
  chat::RenderOptions o;
  o.tools = kTools;
  auto p = fmt_->parser({}, o);
  feed(*tok_, *p,
       output_ids(*tok_, {"<tool_call>", "\n<function=delete_all>\n</function>\n", "</tool_call>", "<tool_call>",
                          "\n<function=get_weather>\n<parameter=city>\nParis", "</tool_call>"}));
  ASSERT_EQ(p->tool_calls().size(), 2u);
  EXPECT_FALSE(p->tool_calls()[0].valid);
  EXPECT_FALSE(p->tool_calls()[1].valid);
  EXPECT_FALSE(p->tool_calls()[1].raw.empty());
}

TEST(Qwen4CallSyntax, FollowsTheFormat) {
  const auto tools = chat::Qwen4Format::tools_of(kTools);
  auto ok = [&](const std::string& s) {
    chat::Qwen4CallSyntax x(&tools);
    for (char c : s)
      if (!x.feed(c)) return false;
    return true;
  };
  auto closes = [&](const std::string& s) {
    chat::Qwen4CallSyntax x(&tools);
    for (char c : s)
      if (!x.feed(c)) return false;
    return x.can_close();
  };
  EXPECT_TRUE(ok("\n<function=get_w"));
  EXPECT_FALSE(ok("\n<function=delete"));
  EXPECT_FALSE(ok("\n<funktion"));
  EXPECT_TRUE(ok("\n<function=get_weather>\n<parameter=ci"));
  EXPECT_FALSE(ok("\n<function=get_weather>\n<parameter=country"));
  EXPECT_TRUE(ok("\n<function=get_weather>\n<parameter=days>\n12"));
  EXPECT_FALSE(ok("\n<function=get_weather>\n<parameter=days>\nthree"));
  EXPECT_FALSE(ok("\n<function=get_weather>\n<parameter=days>\n\n</parameter>"));  // empty JSON
  EXPECT_TRUE(ok("\n<function=get_weather>\n<parameter=city>\nNew\n<York>\n</parameter>"));  // string: anything
  EXPECT_FALSE(closes("\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n"));
  EXPECT_TRUE(closes("\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n"));
  EXPECT_TRUE(closes("\n<function=search>\n<parameter=filters>\n{\"a\": [1, 2]}\n</parameter>\n</function>"));
  EXPECT_FALSE(ok("\n<function=search>\n<parameter=filters>\n{\"a\": ]"));
}

TEST_F(Qwen4Chat, GrammarFiltersCandidates) {
  auto g = fmt_->grammar(kTools);
  ASSERT_TRUE(g);
  const std::int32_t call = *tok_->find("<tool_call>"), call_end = *tok_->find("</tool_call>"),
                     im_end = *tok_->find("<|im_end|>");
  // Outside a call nothing is constrained.
  std::vector<std::int32_t> ids = {im_end, call, 100};
  std::vector<float> lp = {-0.1f, -1.0f, -2.0f};
  g->constrain(ids, lp);
  EXPECT_EQ(ids.size(), 3u);
  g->accept(call);
  for (const auto id : tok_->encode("\n<function=get_weather>\n<parameter=days>\n", false)) g->accept(id);
  const auto digits = tok_->encode("7", false);
  const auto word = tok_->encode("seven", false);
  ASSERT_EQ(digits.size(), 1u);
  ids = {word[0], call_end, digits[0], im_end};
  lp = {-0.1f, -0.2f, -0.3f, -0.4f};
  g->constrain(ids, lp);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], digits[0]);
  EXPECT_FLOAT_EQ(lp[0], -0.3f);
  g->accept(digits[0]);
  for (const auto id : tok_->encode("\n</parameter>\n</function>\n", false)) g->accept(id);
  ids = {im_end, call_end};
  lp = {-0.1f, -0.2f};
  g->constrain(ids, lp);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], call_end);
  g->accept(call_end);
  ids = {im_end};
  lp = {-0.1f};
  g->constrain(ids, lp);
  EXPECT_EQ(ids.size(), 1u);
  EXPECT_EQ(g->violations(), 0);
  // No qualifying candidate: all kept, counted.
  g->accept(call);
  ids = {im_end};
  g->constrain(ids, lp);
  EXPECT_EQ(ids.size(), 1u);
  EXPECT_EQ(g->violations(), 1);
}

TEST_F(Qwen4Chat, Recipe) {
  const auto stops = fmt_->stop_tokens();
  EXPECT_EQ(stops.front(), *tok_->find("<|im_end|>"));
  EXPECT_EQ(fmt_->image_token(), *tok_->find("<|image_pad|>"));
  EXPECT_EQ(fmt_->reasoning().at("default").as_string(), "high");
  EXPECT_EQ(fmt_->grammar(json::Value()), nullptr);
}

// Inkling: the same results as the server's parser it replaces
// (server/tests/test_serving_units.cpp, OutputParser cases).
TEST(Inkling2Chat, ParserAndRender) {
  const auto t = load_tokenizer(inkling_path());
  if (!t) GTEST_SKIP() << "model not found: " << inkling_path();
  const auto f = chat::make_format("inkling2_loop", *t);
  EXPECT_STREQ(f->name(), "inkling2");
  const auto msgs = json::parse(R"([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])");
  const auto pr = f->render(msgs, {});
  EXPECT_EQ(pr.tokens, tok::encode_chat(*t, msgs));
  ASSERT_EQ(pr.prefix_ends.size(), 1u);
  EXPECT_TRUE(t->decode({pr.tokens.begin(), pr.tokens.begin() + pr.prefix_ends[0]}, true).ends_with("Be brief.<|end_message|>"));

  auto p = f->parser(pr, {});
  const auto r = feed(*t, *p,
                      output_ids(*t, {"<|message_model|>", "<|content_thinking|>", "Compute 17*3.", "<|end_message|>",
                                      "<|message_model|>", "<|content_text|>", "51", "<|end_message|>",
                                      "<|message_model|>", "lookup", "<|content_invoke_tool_json|>",
                                      R"({"name":"lookup","args":{"q":"x"}})", "<|end_message|>",
                                      "<|content_model_end_sampling|>"}));
  EXPECT_EQ(r.reasoning, "Compute 17*3.");
  EXPECT_EQ(r.text, "51");
  ASSERT_EQ(p->tool_calls().size(), 1u);
  EXPECT_TRUE(p->tool_calls()[0].valid);
  EXPECT_EQ(r.names, "lookup");
  EXPECT_EQ(r.args, R"({"q":"x"})");
  EXPECT_EQ(f->image_token(), *t->find(tok::chat_tokens::kImagePlaceholder));
  EXPECT_NE(f->grammar(kTools), nullptr);
}
