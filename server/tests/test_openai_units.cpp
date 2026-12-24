// The Chat Completions translation (chat/openai.h; label unit): requests to
// engine messages, structured output to chunks and completions.
#include <gtest/gtest.h>

#include "chat/openai.h"
#include "common/json.h"

namespace doli::server::openai {
namespace {

json::Value J(const std::string& s) { return json::parse(s); }

std::string content_of(const std::vector<json::Value>& chunks) {
  std::string out;
  for (const auto& c : chunks) {
    if (c.at("choices").size() == 0) continue;
    if (const auto* x = c.at("choices").at(0).at("delta").find("content")) out += x->as_string();
  }
  return out;
}

TEST(OpenAiParse, RolesBecomeEngineMessages) {
  const auto r = parse_chat_request(J(R"({"messages": [
      {"role": "developer", "content": [{"type": "text", "text": "Be brief."}]},
      {"role": "user", "content": "hi"},
      {"role": "assistant", "content": null, "reasoning_content": "think",
       "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}}]},
      {"role": "tool", "tool_call_id": "c1", "content": "file text"}]})"));
  ASSERT_EQ(r.messages.size(), 4u);
  EXPECT_EQ(r.messages.at(0).at("role").as_string(), "system");
  EXPECT_EQ(r.messages.at(0).at("content").as_string(), "Be brief.");
  EXPECT_EQ(r.messages.at(1).at("content").as_string(), "hi");
  const auto& a = r.messages.at(2);
  EXPECT_EQ(a.at("content").as_string(), "");
  EXPECT_EQ(a.at("reasoning_content").as_string(), "think");
  EXPECT_EQ(a.at("tool_calls").at(0).at("function").at("arguments").at("path").as_string(), "a");
  // The tool result carries the call's name, looked up from its id.
  EXPECT_EQ(r.messages.at(3).at("name").as_string(), "read");
  EXPECT_FALSE(r.stream);
}

TEST(OpenAiParse, KeepsTheNewestEightImages) {
  std::string parts;
  for (int i = 0; i < 10; ++i) {
    // A 1x1 PNG; the bytes are not decoded here.
    parts += std::string(i ? "," : "") +
             R"({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}})";
  }
  const auto r = parse_chat_request(J(R"({"messages": [{"role": "user", "content": [)" + parts + "]}]}"));
  EXPECT_EQ(r.images.size(), kMaxImages);
  EXPECT_EQ(r.images_omitted, 2);
  const auto& c = r.messages.at(0).at("content");
  EXPECT_EQ(c.at(0).at("type").as_string(), "text");  // the oldest became notes
  EXPECT_EQ(c.at(2).at("type").as_string(), "image");
}

TEST(OpenAiParse, SamplingAndLimits) {
  const auto r = parse_chat_request(J(R"({"messages": [{"role": "user", "content": "x"}],
      "temperature": 0.2, "top_p": 0.9, "max_completion_tokens": 100, "max_tokens": 50, "stop": "END",
      "reasoning_effort": "low", "stream": true, "stream_options": {"include_usage": true},
      "tool_choice": "none", "tools": [{"type": "function", "function": {"name": "f"}}]})"));
  EXPECT_DOUBLE_EQ(r.sampling.at("temperature").as_double(), 0.2);
  EXPECT_EQ(*r.max_tokens, 100);  // max_completion_tokens wins
  ASSERT_EQ(r.stop.size(), 1u);
  EXPECT_EQ(r.effort.as_string(), "low");
  EXPECT_TRUE(r.stream && r.include_usage);
  EXPECT_TRUE(r.tools.is_null());  // tool_choice none drops the tools
}

TEST(OpenAiParse, Errors) {
  auto param = [](const std::string& body) {
    try {
      parse_chat_request(J(body));
    } catch (const ApiError& e) {
      EXPECT_EQ(e.status(), 400);
      return e.body().at("error").at("param").is_null() ? std::string() : e.body().at("error").at("param").as_string();
    }
    return std::string("<no error>");
  };
  EXPECT_EQ(param(R"({"messages": "x"})"), "messages");
  EXPECT_EQ(param(R"({"messages": [{"role": "user", "content": 5}]})"), "messages[0].content");
  EXPECT_EQ(param(R"({"messages": [{"role": "user", "content": "x"}], "top_p": 0})"), "top_p");
  EXPECT_EQ(param(R"({"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "web"}]})"), "tools[0].type");
  EXPECT_EQ(param(R"({"messages": [{"role": "user", "content": [{"type": "image_url",
             "image_url": {"url": "file:///etc/passwd"}}]}]})"),
            "messages[0].content[0].image_url.url");
}

TEST(OpenAiBuilder, StopSequenceSplitAcrossDeltas) {
  CompletionBuilder b("id", 1, "m", {"STOP"});
  std::vector<json::Value> all;
  for (const char* piece : {"abc S", "T", "OP def"}) {
    auto c = b.text(piece);
    all.insert(all.end(), c.begin(), c.end());
  }
  EXPECT_TRUE(b.stopped());
  EXPECT_EQ(content_of(all), "abc ");
  auto f = b.finish("cancelled", J("{}"), false);
  EXPECT_EQ(f.back().at("choices").at(0).at("finish_reason").as_string(), "stop");
}

TEST(OpenAiBuilder, HeldTextIsFlushedAndUtf8IsNotSplit) {
  CompletionBuilder b("id", 1, "m", {"xyz"});
  auto c = b.text("caf\xC3\xA9");  // holds 2 bytes: the é must not be cut
  for (const auto& x : c) {
    const auto s = x.at("choices").at(0).at("delta").at("content").as_string();
    EXPECT_NE(static_cast<unsigned char>(s.back()), 0xC3);
  }
  auto f = b.finish("end_of_turn", J("{}"), false);
  c.insert(c.end(), f.begin(), f.end());
  EXPECT_EQ(content_of(c), "caf\xC3\xA9");
}

TEST(OpenAiBuilder, ToolCallsAndInvalidCalls) {
  CompletionBuilder b("id", 7, "m", {});
  auto first = b.reasoning("hmm");
  EXPECT_EQ(first.at(0).at("choices").at(0).at("delta").at("role").as_string(), "assistant");
  ToolCall ok{"call_1", "read", J(R"({"path":"a"})"), "", true};
  auto c = b.tool_call(ok);
  const auto& tc = c.at(0).at("choices").at(0).at("delta").at("tool_calls").at(0);
  EXPECT_EQ(tc.at("index").as_int(), 0);
  EXPECT_EQ(tc.at("function").at("arguments").as_string(), R"({"path":"a"})");
  EXPECT_FALSE(c.at(0).at("choices").at(0).at("delta").find("role"));  // only on the first chunk
  ToolCall broken{"call_2", "read", json::Value(), "{\"name\":\"read\",", false};
  EXPECT_EQ(content_of(b.tool_call(broken)), "{\"name\":\"read\",");
  const auto done = b.completion("end_of_turn", J("{}"));
  const auto& msg = done.at("choices").at(0).at("message");
  EXPECT_EQ(msg.at("tool_calls").size(), 1u);
  EXPECT_EQ(msg.at("reasoning_content").as_string(), "hmm");
  EXPECT_EQ(done.at("choices").at(0).at("finish_reason").as_string(), "tool_calls");
  EXPECT_EQ(b.finish_reason("length"), "length");
}

TEST(OpenAiMemo, RestoresOmittedReasoning) {
  ReasoningMemo memo(2);
  memo.remember("call:c1", "first");
  memo.remember("text:Done.", "second");
  json::Value msgs = J(R"([{"role": "user", "content": "x"},
      {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {}}}]},
      {"role": "tool", "name": "f", "content": "r"},
      {"role": "assistant", "content": "Done."},
      {"role": "assistant", "content": "Other.", "reasoning_content": "kept"}])");
  EXPECT_EQ(memo.restore(msgs), 2);
  EXPECT_EQ(msgs.at(1).at("reasoning_content").as_string(), "first");
  EXPECT_EQ(msgs.at(3).at("reasoning_content").as_string(), "second");
  EXPECT_EQ(msgs.at(4).at("reasoning_content").as_string(), "kept");
  memo.remember("text:third", "t");  // capacity 2: c1 goes
  json::Value again = J(R"([{"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}])");
  EXPECT_EQ(memo.restore(again), 0);
}

TEST(OpenAiUsage, FromTheDoneEvent) {
  const auto u = usage_json(J(R"({"prompt_tokens": 100, "output": [1,2,3,4], "reused_tokens": 60,
                                  "token_channels": "rrtt"})"));
  EXPECT_EQ(u.at("total_tokens").as_int(), 104);
  EXPECT_EQ(u.at("prompt_tokens_details").at("cached_tokens").as_int(), 60);
  EXPECT_EQ(u.at("completion_tokens_details").at("reasoning_tokens").as_int(), 2);
}

}  // namespace
}  // namespace doli::server::openai
