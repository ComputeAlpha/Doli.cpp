// Tokenizer pieces that need no model file: the pre-tokenizer split and the
// chat format, checked against text llama.cpp rendered (eval/oracle).

#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/json.h"
#include "model_paths.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"

namespace tok = doli::tok;
namespace json = doli::json;

namespace {

std::vector<std::string> split(std::string_view s) {
  std::vector<std::string> out;
  for (auto p : tok::pre_split(s)) out.emplace_back(p);
  return out;
}

using V = std::vector<std::string>;

}  // namespace

TEST(PreSplit, Words) {
  EXPECT_EQ(split("Hello, world!"), (V{"Hello", ",", " world", "!"}));
  EXPECT_EQ(split("HTTPServer isOK"), (V{"HTTPServer", " is", "OK"}));
  EXPECT_EQ(split("camelCaseWord"), (V{"camel", "Case", "Word"}));
  EXPECT_EQ(split("ALLCAPS"), (V{"ALLCAPS"}));
}

TEST(PreSplit, Contractions) {
  EXPECT_EQ(split("don't we'LL I'm"), (V{"don't", " we'LL", " I'm"}));
  EXPECT_EQ(split("'s"), (V{"'s"}));
}

TEST(PreSplit, NumbersInGroupsOfThree) {
  EXPECT_EQ(split("1234567"), (V{"123", "456", "7"}));
  EXPECT_EQ(split("x=42;"), (V{"x", "=", "42", ";"}));
}

TEST(PreSplit, Whitespace) {
  EXPECT_EQ(split("a  b"), (V{"a", " ", " b"}));
  EXPECT_EQ(split("   x"), (V{"  ", " x"}));
  EXPECT_EQ(split("a\n\n\nb"), (V{"a", "\n\n\n", "b"}));
  EXPECT_EQ(split("d \n e"), (V{"d", " \n", " e"}));
  EXPECT_EQ(split("end  "), (V{"end", "  "}));
}

TEST(PreSplit, PunctuationRuns) {
  EXPECT_EQ(split("a ...\n/b"), (V{"a", " ...\n/", "b"}));
  EXPECT_EQ(split("{\"k\":1}"), (V{"{\"", "k", "\":", "1", "}"}));
}

TEST(PreSplit, NonAscii) {
  // Non-ASCII letters count as both "upper" and "lower" (collapsed category).
  EXPECT_EQ(split("caf\xc3\xa9 na\xc3\xafve"), (V{"caf\xc3\xa9", " na\xc3\xafve"}));
  // CJK has no spaces: one run.
  EXPECT_EQ(split("\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e"),
            (V{"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e"}));
  // Concatenation always reproduces the input, even for invalid UTF-8.
  const std::string bad =
      "ok\xff\xfe"
      "z\xe2\x82";
  std::string joined;
  for (auto p : tok::pre_split(bad)) joined += p;
  EXPECT_EQ(joined, bad);
}

TEST(ByteLevel, RoundTrip) {
  std::string all;
  for (int b = 0; b < 256; ++b) all += static_cast<char>(b);
  EXPECT_EQ(tok::byte_decode(tok::byte_encode(all)), all);
  EXPECT_EQ(tok::byte_encode(" a\n"),
            "\xc4\xa0"
            "a"
            "\xc4\x8a");  // Ġ a Ċ
}

// --- Chat format -----------------------------------------------------------

TEST(ChatTemplate, MatchesOracleRendering) {
  const auto dir = doli::test::oracle_dir() / "generations";
  int checked = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const auto g = json::parse(doli::test::read_file(entry.path()));
    const auto& c = g.at("case");
    if (c.at("kind").as_string() != "chat") continue;
    bool long_input = false;
    for (const auto& m : c.at("messages").as_array()) {
      if (m.at("content").is_object()) long_input = true;  // expanded by capture.py
    }
    if (long_input) continue;
    tok::ChatOptions opts;
    if (const auto* e = c.find("reasoning_effort")) opts.reasoning_effort = *e;
    if (const auto* t = c.find("tools")) opts.tools = *t;
    EXPECT_EQ(tok::render_chat(c.at("messages"), opts), g.at("prompt_text").as_string())
        << entry.path().filename();
    ++checked;
  }
  EXPECT_GE(checked, 10);
}

TEST(ChatTemplate, EffortValues) {
  const auto msgs = json::parse(R"([{"role":"user","content":"hi"}])");
  auto effort_line = [&](json::Value e) {
    tok::ChatOptions o;
    o.reasoning_effort = std::move(e);
    const std::string s = tok::render_chat(msgs, o);
    const auto b = s.find("level: ") + 7;
    return s.substr(b, s.find('<', b) - b);
  };
  EXPECT_EQ(effort_line(json::Value()), "0.9");
  EXPECT_EQ(effort_line("none"), "0");
  EXPECT_EQ(effort_line(" medium "), "0.7");
  EXPECT_EQ(effort_line("max"), "0.99");
  EXPECT_EQ(effort_line(0), "0");
  EXPECT_EQ(effort_line(0.25), "0.25");
  EXPECT_THROW(effort_line("extreme"), tok::ChatError);
  EXPECT_THROW(effort_line(1.0), tok::ChatError);
}

TEST(ChatTemplate, ToolCallsAndImages) {
  const auto msgs = json::parse(R"([
    {"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"x"}}]},
    {"role":"assistant","content":null,"reasoning_content":"think",
     "tool_calls":[{"id":"c1","function":{"name":"f","arguments":{"z":1,"a":{"q":"é","b":[1,2]}}}}]},
    {"role":"tool","tool_call_id":"c1","content":"ok"}
  ])");
  const std::string s = tok::render_chat(msgs);
  const std::string expect =
      "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
      "<|message_user|><|content_text|>look<|end_message|>"
      "<|message_user|><|content_image|><|unused_200054|><|end_message|>"
      "<|message_model|><|content_thinking|>think<|end_message|>"
      "<|message_model|>f<|content_invoke_tool_json|>"
      "{\"name\":\"f\",\"args\":{\"a\":{\"q\":\"\xc3\xa9\",\"b\":[1,2]},\"z\":1}}<|end_message|>"
      "<|content_model_end_sampling|>"
      "<|message_tool|>f<|content_text|>ok<|end_message|>";
  EXPECT_EQ(s, expect);

  EXPECT_THROW(tok::render_chat(json::parse(R"([{"role":"robot","content":"x"}])")),
               tok::ChatError);
  EXPECT_THROW(
      tok::render_chat(json::parse(R"([{"role":"assistant","content":[{"type":"image"}]}])")),
      tok::ChatError);
  EXPECT_THROW(
      tok::render_chat(json::parse(
          R"([{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}])")),
      tok::ChatError);
}
