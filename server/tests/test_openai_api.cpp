// /v1/chat/completions and /v1/models end to end (label db; qwen4_spec 9.3,
// V0): the real server binary with the fake engine and a throw-away
// database. Streams are read as a client would; the shapes follow OpenAI's
// Chat Completions format (docs/contracts/openai.md).
#include <gtest/gtest.h>

#include <string>

#include "chat/images.h"
#include "common/json.h"
#include "db/pg.h"
#include "http_client.h"
#include "server_fixture.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using test::J;
using test::request;
using test::Server;

class OpenAiApi : public ::testing::Test {
 protected:
  void SetUp() override { DOLI_REQUIRE_DB(); }
};

std::string user_body(const std::string& text, const std::string& extra = "") {
  json::Value msg = json::Object{};
  msg.set("role", "user");
  msg.set("content", text);
  return R"({"model": "anything", "messages": [)" + json::dump(msg) + "]" + extra + "}";
}

// A 2x2 PNG as a data: URL.
std::string png_data_url() {
  static const char* kPng =
      "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg==";
  return std::string("data:image/png;base64,") + kPng;
}

TEST_F(OpenAiApi, ModelsListsTheServedModel) {
  Server s;
  const auto r = request(s.port, "GET", "/v1/models");
  ASSERT_EQ(r.status, 200) << r.body;
  const auto j = J(r);
  EXPECT_EQ(j.at("object").as_string(), "list");
  ASSERT_EQ(j.at("data").size(), 1u);
  EXPECT_EQ(j.at("data").at(0).at("id").as_string(), "inkling-2-mini");
  EXPECT_EQ(request(s.port, "GET", "/v1/models/inkling-2-mini").status, 200);
  const auto nf = request(s.port, "GET", "/v1/models/gpt-9");
  EXPECT_EQ(nf.status, 404);
  EXPECT_EQ(J(nf).at("error").at("code").as_string(), "model_not_found");
  // Unknown /v1 paths are JSON 404s, not the web app.
  EXPECT_EQ(request(s.port, "GET", "/v1/nope").status, 404);
}

TEST_F(OpenAiApi, NonStreamingCompletionIsRecordedAsAnApiRun) {
  Server s;
  const auto r = request(s.port, "POST", "/v1/chat/completions", user_body("hello there"));
  ASSERT_EQ(r.status, 200) << r.body;
  const auto j = J(r);
  EXPECT_EQ(j.at("object").as_string(), "chat.completion");
  EXPECT_EQ(j.at("model").as_string(), "anything");  // echoed
  EXPECT_EQ(j.at("id").as_string().rfind("chatcmpl-", 0), 0u);
  const auto& choice = j.at("choices").at(0);
  EXPECT_EQ(choice.at("finish_reason").as_string(), "stop");
  EXPECT_EQ(choice.at("message").at("role").as_string(), "assistant");
  EXPECT_EQ(choice.at("message").at("content").as_string(), "Echo: hello there");
  EXPECT_EQ(choice.at("message").at("reasoning_content").as_string(), "The user wrote 11 bytes.");
  const auto& u = j.at("usage");
  EXPECT_GT(u.at("prompt_tokens").as_int(), 0);
  EXPECT_GT(u.at("completion_tokens").as_int(), 0);
  EXPECT_EQ(u.at("total_tokens").as_int(), u.at("prompt_tokens").as_int() + u.at("completion_tokens").as_int());
  EXPECT_GT(u.at("completion_tokens_details").at("reasoning_tokens").as_int(), 0);

  // A run with source api and no chat; no chat rows.
  db::PgConnection c(s.db.conninfo());
  const auto run = c.exec("SELECT source, chat_id IS NULL, model_id, kind FROM runs");
  ASSERT_EQ(run.rows(), 1);
  EXPECT_EQ(run.at(0, 0), "api");
  EXPECT_EQ(run.at(0, 1), "t");
  EXPECT_EQ(run.at(0, 2), "inkling-2-mini");
  EXPECT_EQ(run.at(0, 3), "chat");
  EXPECT_EQ(c.exec("SELECT count(*) FROM chats").at(0, 0), "0");
  // It shows in the runs list with its source.
  const auto runs = s.get("/api/runs");
  EXPECT_EQ(runs.at("runs").at(0).at("source").as_string(), "api");
}

TEST_F(OpenAiApi, StreamSendsRoleThenDeltasThenFinishUsageAndDone) {
  Server s;
  const auto r = request(s.port, "POST", "/v1/chat/completions",
                         user_body("stream me", R"(, "stream": true, "stream_options": {"include_usage": true})"));
  ASSERT_EQ(r.status, 200) << r.body;
  EXPECT_EQ(r.headers.at("content-type").rfind("text/event-stream", 0), 0u);
  ASSERT_GE(r.events.size(), 4u) << r.body;
  EXPECT_EQ(r.events.back().event, "done");  // data: [DONE]
  std::string content, reasoning;
  std::string finish;
  bool usage = false;
  for (std::size_t i = 0; i + 1 < r.events.size(); ++i) {
    const auto& d = r.events[i].data;
    EXPECT_EQ(d.at("object").as_string(), "chat.completion.chunk");
    if (d.at("choices").size() == 0) {
      usage = true;
      EXPECT_GT(d.at("usage").at("completion_tokens").as_int(), 0);
      continue;
    }
    const auto& ch = d.at("choices").at(0);
    if (i == 0) {
      EXPECT_EQ(ch.at("delta").at("role").as_string(), "assistant");
    }
    if (const auto* c = ch.at("delta").find("content")) content += c->as_string();
    if (const auto* c = ch.at("delta").find("reasoning_content")) reasoning += c->as_string();
    if (!ch.at("finish_reason").is_null()) finish = ch.at("finish_reason").as_string();
  }
  EXPECT_EQ(content, "Echo: stream me");
  EXPECT_EQ(reasoning, "The user wrote 9 bytes.");
  EXPECT_EQ(finish, "stop");
  EXPECT_TRUE(usage);
}

TEST_F(OpenAiApi, ToolCallRoundTrip) {
  Server s;
  const std::string tools =
      R"(, "tools": [{"type": "function", "function": {"name": "lookup", "description": "Looks up.",
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}])";
  const auto r1 = request(s.port, "POST", "/v1/chat/completions",
                          user_body(R"(find it [call lookup {"q":"doli"}])", tools));
  ASSERT_EQ(r1.status, 200) << r1.body;
  const auto j1 = J(r1);
  const auto& c1 = j1.at("choices").at(0);
  EXPECT_EQ(c1.at("finish_reason").as_string(), "tool_calls");
  ASSERT_EQ(c1.at("message").at("tool_calls").size(), 1u);
  const auto call = c1.at("message").at("tool_calls").at(0);
  EXPECT_EQ(call.at("type").as_string(), "function");
  EXPECT_EQ(call.at("function").at("name").as_string(), "lookup");
  // Arguments are a JSON string, as in OpenAI's format.
  EXPECT_EQ(json::parse(call.at("function").at("arguments").as_string()).at("q").as_string(), "doli");
  EXPECT_TRUE(c1.at("message").at("content").is_null());

  // The tool's answer, referenced by the call's id.
  json::Value msgs = json::Array{};
  json::Value u = json::Object{};
  u.set("role", "user");
  u.set("content", R"(find it [call lookup {"q":"doli"}])");
  msgs.push_back(u);
  // Sent back without its reasoning, as agent clients do: the server puts
  // the reasoning back, so the prefix still matches what the engine holds.
  json::Value a = json::Object{};
  for (const auto& [k, v] : c1.at("message").as_object())
    if (k != "reasoning_content") a.set(k, v);
  msgs.push_back(a);
  json::Value t = json::Object{};
  t.set("role", "tool");
  t.set("tool_call_id", call.at("id"));
  t.set("content", "Doli is a local LLM server.");
  msgs.push_back(t);
  const auto r2 = request(s.port, "POST", "/v1/chat/completions",
                          R"({"model": "m", "messages": )" + json::dump(msgs) + tools + "}");
  ASSERT_EQ(r2.status, 200) << r2.body;
  const auto j2 = J(r2);
  const auto& c2 = j2.at("choices").at(0);
  EXPECT_EQ(c2.at("finish_reason").as_string(), "stop");
  EXPECT_NE(c2.at("message").at("content").as_string().find("Doli is a local LLM server."), std::string::npos)
      << r2.body;
  // The second request reused the first one's prefix.
  EXPECT_GT(J(r2).at("usage").at("prompt_tokens_details").at("cached_tokens").as_int(), 0);

  // Both requests are one agent session (migration 0008): the second carries
  // the first's call, so it continues the first run's session, in round 2.
  const auto runs = J(request(s.port, "GET", "/api/runs?source=api")).at("runs");
  ASSERT_EQ(runs.size(), 2u);
  const auto first = runs.at(1).at("id").as_int();
  EXPECT_EQ(runs.at(1).at("session_of").as_int(), first);
  EXPECT_EQ(runs.at(1).at("round").as_int(), 1);
  EXPECT_EQ(runs.at(0).at("session_of").as_int(), first);
  EXPECT_EQ(runs.at(0).at("round").as_int(), 2);
  EXPECT_EQ(J(request(s.port, "GET", "/api/runs?session_of=" + std::to_string(first))).at("runs").size(), 2u);
  EXPECT_EQ(J(request(s.port, "GET", "/api/runs?source=web")).at("runs").size(), 0u);
  const auto detail = J(request(s.port, "GET", "/api/runs/" + std::to_string(first)));
  EXPECT_EQ(detail.at("session_runs").as_int(), 2);
  EXPECT_TRUE(detail.at("timings").find("reasoning_tokens") != nullptr);
  // A new conversation is a new session.
  const auto r3 = request(s.port, "POST", "/v1/chat/completions", user_body("something else"));
  ASSERT_EQ(r3.status, 200) << r3.body;
  const auto newest = J(request(s.port, "GET", "/api/runs?source=api&limit=1")).at("runs").at(0);
  EXPECT_EQ(newest.at("session_of").as_int(), newest.at("id").as_int());
}

TEST_F(OpenAiApi, StreamedToolCallHasIndexIdAndArguments) {
  Server s;
  const std::string tools =
      R"(, "stream": true, "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}])";
  const auto r = request(s.port, "POST", "/v1/chat/completions", user_body(R"([call lookup {"q": 1}])", tools));
  ASSERT_EQ(r.status, 200) << r.body;
  int calls = 0;
  std::string finish;
  for (const auto& e : r.events) {
    if (e.event == "done" || e.data.at("choices").size() == 0) continue;
    const auto& ch = e.data.at("choices").at(0);
    if (const auto* tc = ch.at("delta").find("tool_calls")) {
      ++calls;
      EXPECT_EQ(tc->at(0).at("index").as_int(), 0);
      EXPECT_FALSE(tc->at(0).at("id").as_string().empty());
      EXPECT_EQ(tc->at(0).at("function").at("arguments").as_string(), R"({"q":1})");
    }
    if (!ch.at("finish_reason").is_null()) finish = ch.at("finish_reason").as_string();
  }
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(finish, "tool_calls");
}

TEST_F(OpenAiApi, ImagesFromDataUrlsAndRefusedRemoteUrls) {
  Server s;
  const std::string body = R"({"messages": [{"role": "user", "content": [
      {"type": "text", "text": "what is this?"},
      {"type": "image_url", "image_url": {"url": ")" + png_data_url() + R"("}}]}]})";
  const auto r = request(s.port, "POST", "/v1/chat/completions", body);
  ASSERT_EQ(r.status, 200) << r.body;
  db::PgConnection c(s.db.conninfo());
  EXPECT_GT(std::stoll(c.exec("SELECT (timings->>'image_tokens')::int FROM runs").at(0, 0)), 0);

  const auto remote = request(s.port, "POST", "/v1/chat/completions",
                              R"({"messages": [{"role": "user", "content": [{"type": "image_url",
                                  "image_url": {"url": "https://example.com/a.png"}}]}]})");
  EXPECT_EQ(remote.status, 400);
  EXPECT_EQ(J(remote).at("error").at("param").as_string(), "messages[0].content[0].image_url.url");
}

TEST_F(OpenAiApi, StopSequenceEndsTheAnswer) {
  Server s;
  const auto r = request(s.port, "POST", "/v1/chat/completions", user_body("alpha beta gamma", R"(, "stop": ["beta"])"));
  ASSERT_EQ(r.status, 200) << r.body;
  const auto j = J(r);
  const auto& ch = j.at("choices").at(0);
  EXPECT_EQ(ch.at("message").at("content").as_string(), "Echo: alpha ");
  EXPECT_EQ(ch.at("finish_reason").as_string(), "stop");
}

TEST_F(OpenAiApi, MaxTokensGivesLength) {
  Server s;
  const auto r = request(s.port, "POST", "/v1/chat/completions", user_body("[long] go", R"(, "max_tokens": 20)"));
  ASSERT_EQ(r.status, 200) << r.body;
  EXPECT_EQ(J(r).at("choices").at(0).at("finish_reason").as_string(), "length");
  EXPECT_EQ(J(r).at("usage").at("completion_tokens").as_int(), 20);
}

TEST_F(OpenAiApi, ClientDisconnectCancelsTheGeneration) {
  Server s(5);
  int seen = 0;
  // Leave after the third chunk of an endless answer.
  request(s.port, "POST", "/v1/chat/completions", user_body("[long] go", R"(, "stream": true, "max_tokens": 4000)"),
          [&](const test::SseEvent&) { return ++seen < 3; });
  db::PgConnection c(s.db.conninfo());
  EXPECT_TRUE(test::eventually([&] { return c.exec("SELECT count(*) FROM runs").at(0, 0) == "1"; }, 10s));
  const auto run = c.exec("SELECT stop_reason, output_tokens FROM runs");
  EXPECT_EQ(run.at(0, 0), "cancelled");
  EXPECT_LT(std::stoll(run.at(0, 1)), 4000);
  // The engine is free for the next request.
  EXPECT_EQ(request(s.port, "POST", "/v1/chat/completions", user_body("next")).status, 200);
}

TEST_F(OpenAiApi, BadRequestsGetOpenAiErrors) {
  Server s;
  auto bad = [&](const std::string& body, const std::string& param) {
    const auto r = request(s.port, "POST", "/v1/chat/completions", body);
    EXPECT_EQ(r.status, 400) << body << " -> " << r.body;
    if (r.status == 400) {
      const auto e = J(r).at("error");
      EXPECT_EQ(e.at("type").as_string(), "invalid_request_error");
      if (!param.empty()) {
        EXPECT_EQ(e.at("param").as_string(), param) << r.body;
      }
    }
  };
  bad("not json", "");
  bad(R"({"messages": []})", "messages");
  bad(R"({"messages": [{"role": "wizard", "content": "x"}]})", "messages[0].role");
  bad(user_body("x", R"(, "n": 2)"), "n");
  bad(user_body("x", R"(, "temperature": 9)"), "temperature");
  bad(user_body("x", R"(, "colour": "red")"), "colour");
  bad(user_body("x", R"(, "stop": ["a","b","c","d","e"])"), "stop");
  bad(R"({"messages": [{"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
       "function": {"name": "f", "arguments": "{not json"}}]}]})",
      "messages[0].tool_calls[0].function.arguments");
}

TEST_F(OpenAiApi, AgentRequestsSwitchTheEngineUpToTheApiMode) {
  Server s;
  // The settings default is 64k; Inkling's API mode is its largest, 128k.
  EXPECT_EQ(s.get("/api/settings").at("api").at("context_mode").as_string(), "128k");
  const auto r = request(s.port, "POST", "/v1/chat/completions", user_body("hi"));
  ASSERT_EQ(r.status, 200) << r.body;
  EXPECT_EQ(s.get("/api/system").at("context_mode").as_string(), "128k");
  // The chats' default is untouched.
  EXPECT_EQ(s.get("/api/settings").at("context_mode").as_string(), "64k");
  db::PgConnection c(s.db.conninfo());
  EXPECT_EQ(c.exec("SELECT context_mode FROM runs").at(0, 0), "128k");
}

}  // namespace
}  // namespace doli::server
