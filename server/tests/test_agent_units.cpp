// Agent pieces without a database or engine (label unit): argument
// schemas, CSV loading, the effort / budget / summary policy, the web
// tools against a scripted client and libcurl against a loopback server.

#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <thread>

#include "agent/policy.h"
#include "agent/schema.h"
#include "agent/tables.h"
#include "agent/tools.h"
#include "agent/web.h"
#include "store/settings.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
json::Value J(const char* s) { return json::parse(s); }

// --- Schema ----------------------------------------------------------------------------

TEST(AgentSchema, ChecksTheDeclarationSubset) {
  const auto s = J(R"({"type": "object", "properties": {
      "q": {"type": "string", "minLength": 1, "maxLength": 5},
      "n": {"type": "integer", "minimum": 1, "maximum": 10},
      "mode": {"enum": ["a", "b"]},
      "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
      "x": {"type": ["number", "null"]}},
    "required": ["q"], "additionalProperties": false})");
  EXPECT_EQ(schema_error(J(R"({"q": "abc", "n": 3})"), s), "");
  EXPECT_EQ(schema_error(J(R"({"q": "abc", "n": 3.0})"), s), "");  // integral number
  EXPECT_EQ(schema_error(J(R"({"q": "abc", "x": null})"), s), "");
  EXPECT_EQ(schema_error(J(R"({})"), s), "args.q: is required");
  EXPECT_EQ(schema_error(J(R"({"q": 1})"), s), "args.q: must be string, not an integer");
  EXPECT_EQ(schema_error(J(R"({"q": ""})"), s), "args.q: must be at least 1 characters");
  EXPECT_EQ(schema_error(J(R"({"q": "héllo!"})"), s), "args.q: must be at most 5 characters");
  EXPECT_EQ(schema_error(J(R"({"q": "a", "n": 2.5})"), s), "args.n: must be integer, not a number");
  EXPECT_EQ(schema_error(J(R"({"q": "a", "n": 11})"), s), "args.n: must be at most 10");
  EXPECT_EQ(schema_error(J(R"({"q": "a", "mode": "c"})"), s), R"(args.mode: must be one of "a", "b")");
  EXPECT_EQ(schema_error(J(R"({"q": "a", "tags": ["x", 2]})"), s), "args.tags[1]: must be string, not an integer");
  EXPECT_EQ(schema_error(J(R"({"q": "a", "tags": ["x", "y", "z"]})"), s), "args.tags: takes at most 2 items");
  EXPECT_EQ(schema_error(J(R"({"q": "a", "zzz": 1})"), s), "args.zzz: unknown argument");
  EXPECT_EQ(schema_error(J(R"([1])"), s), "args: must be object, not an array");
}

TEST(AgentTools, ClipKeepsUtf8AndSaysHowMuchWasCut) {
  std::string s = "aé" + std::string(10, 'x');  // é is 2 bytes at [1, 2]
  EXPECT_TRUE(clip_text(s, 2));
  EXPECT_EQ(s.rfind("a\n[... ", 0), 0u);
  EXPECT_NE(s.find("12 more characters"), std::string::npos);
  std::string t = "short";
  EXPECT_FALSE(clip_text(t, 10));
  EXPECT_EQ(t, "short");
}

// --- CSV -------------------------------------------------------------------------------

TEST(AgentTables, ParsesCsvVariants) {
  auto c = parse_csv("\xEF\xBB\xBFname,amount,note\r\n\"Smith, J\",12,\"line1\nline2\"\r\nLee,,\"say \"\"hi\"\"\"\r\n\r\n");
  ASSERT_EQ(c.header.size(), 3u);
  EXPECT_EQ(c.header[0], "name");
  ASSERT_EQ(c.rows.size(), 2u);
  EXPECT_EQ(*c.rows[0][0], "Smith, J");
  EXPECT_EQ(*c.rows[0][2], "line1\nline2");
  EXPECT_FALSE(c.rows[1][1].has_value());
  EXPECT_EQ(*c.rows[1][2], "say \"hi\"");

  auto semi = parse_csv("a;b\n1;2\n3");  // short last row is padded
  EXPECT_EQ(semi.delimiter, ';');
  ASSERT_EQ(semi.rows.size(), 2u);
  EXPECT_FALSE(semi.rows[1][1].has_value());
  EXPECT_EQ(parse_csv("a\tb\n1\t2\n").delimiter, '\t');

  EXPECT_THROW(parse_csv(""), TableError);
  EXPECT_THROW(parse_csv("a,b\n1,2,3\n"), TableError);
  EXPECT_THROW(parse_csv("a,b\n\"open,2\n"), TableError);
}

TEST(AgentTables, InfersTypesAndNames) {
  auto c = parse_csv(
      "Region,Amount (EUR),Count,Paid,Day,At,Select,Region,1st\n"
      "North,1.5,3,yes,2024-01-02,2024-01-02T10:00:00Z,x,a,\n"
      "South,2,-4,no,2024-02-29,2024-01-02 11:30:00+01:00,y,b,\n");
  const auto cols = infer_columns(c);
  ASSERT_EQ(cols.size(), 9u);
  EXPECT_EQ(cols[0].name, "region");
  EXPECT_EQ(cols[0].type, "text");
  EXPECT_EQ(cols[1].name, "amount_eur");
  EXPECT_EQ(cols[1].type, "double precision");
  EXPECT_EQ(cols[2].type, "bigint");
  EXPECT_EQ(cols[3].type, "boolean");
  EXPECT_EQ(cols[4].type, "date");
  EXPECT_EQ(cols[5].type, "timestamptz");
  EXPECT_EQ(cols[6].name, "select_");    // keyword
  EXPECT_EQ(cols[7].name, "region_2");   // duplicate
  EXPECT_EQ(cols[8].name, "c_1st");      // leading digit
  EXPECT_EQ(cols[8].type, "text");       // all empty
  EXPECT_EQ(cols[1].source_name, "Amount (EUR)");
  EXPECT_EQ(sanitize_identifier("  ", "fallback"), "fallback");
  EXPECT_EQ(sanitize_identifier("Sales Q1-2024.csv", "t"), "sales_q1_2024_csv");
}

// --- Policy ----------------------------------------------------------------------------

TEST(AgentPolicy, EffortPrecedence) {
  const auto s = settings::defaults();
  EXPECT_EQ(choose_effort(json::Value(), false, json::Value(), false, s).source, "adhoc");
  EXPECT_EQ(choose_effort(json::Value(), false, json::Value(), false, s).effort.as_string(), "low");
  EXPECT_EQ(choose_effort(json::Value(), false, json::Value(), true, s).effort.as_string(), "medium");
  EXPECT_EQ(choose_effort(json::Value(), false, "max", true, s).source, "chat");
  const auto th = choose_effort(json::Value(), true, "minimal", true, s);
  EXPECT_EQ(th.source, "think_harder");
  EXPECT_EQ(th.effort.as_string(), "high");
  const auto m = choose_effort(0.25, true, "max", true, s);
  EXPECT_EQ(m.source, "message");
  EXPECT_DOUBLE_EQ(m.effort.as_double(), 0.25);
}

TEST(AgentPolicy, BudgetAtEachMode) {
  const auto s = settings::defaults();
  const auto b64 = make_budget(65536, 8192, s);
  EXPECT_EQ(b64.system_tools, 3072);
  EXPECT_EQ(b64.retrieved, 12288);
  EXPECT_EQ(b64.history, 65536 - 3072 - 12288 - 8192);
  EXPECT_EQ(make_budget(32768, 8192, s).retrieved, 6144);
  EXPECT_EQ(make_budget(131072, 8192, s).retrieved, 24576);
  EXPECT_EQ(make_budget(1000, 8192, s).history, 0);
}

TEST(AgentPolicy, SummarySplitKeepsRecentTurnsFromAUserMessage) {
  using M = SummaryMessage;
  // u a u a t a u  (t: tool)
  std::vector<M> msgs = {{1, "user", 800}, {2, "assistant", 300}, {3, "user", 100}, {4, "assistant", 50},
                         {5, "tool", 200},  {6, "assistant", 100}, {7, "user", 100}};
  EXPECT_FALSE(summary_split(msgs, 2000).has_value());  // 1650 fits
  // Budget 900, keep <= 450: 7(100) + 6(100) + 5(200) = 400, + 4(50) = 450, + 3 = 550 > 450.
  // The kept part must start at a user message: only 7 qualifies within 450.
  auto s = summary_split(msgs, 900);
  ASSERT_TRUE(s.has_value());
  EXPECT_EQ(*s, 6u);
  // Budget 1200, keep <= 600: 3 (user) fits at 550.
  s = summary_split(msgs, 1200);
  ASSERT_TRUE(s.has_value());
  EXPECT_EQ(*s, 2u);
  // Only the current message: nothing to summarise.
  EXPECT_FALSE(summary_split({{1, "user", 5000}}, 10).has_value());
}

TEST(AgentPolicy, TranscriptLabelsAndClips) {
  const auto t = transcript("Earlier.", {{"user", "hi", "", 1},
                                         {"assistant", "hello", "", 0},
                                         {"assistant", "", "", 0},
                                         {"tool", std::string(3000, 'r'), "web_search", 0}});
  EXPECT_EQ(t.rfind("Summary so far:\nEarlier.\n\nConversation:\n", 0), 0u);
  EXPECT_NE(t.find("User: [image] hi\n"), std::string::npos);
  EXPECT_NE(t.find("Doli: hello\n"), std::string::npos);
  EXPECT_EQ(t.find("Doli: \n"), std::string::npos);  // empty tool-call rounds are skipped
  EXPECT_NE(t.find("Tool web_search: rrr"), std::string::npos);
  EXPECT_NE(t.find("more characters not shown"), std::string::npos);
}

TEST(AgentTools, DeclarationsTakeDescriptionOverrides) {
  class Dummy : public Tool {
   public:
    std::string name() const override { return "dummy"; }
    std::string description() const override { return "built-in"; }
    json::Value parameters() const override { return J(R"({"type": "object"})"); }
    ToolResult run(const json::Value&, const ToolContext&) override { return {}; }
  };
  Toolset ts;
  ts.add(std::make_shared<Dummy>());
  auto d = ts.declarations();
  EXPECT_EQ(d.at(0).at("function").at("description").as_string(), "built-in");
  EXPECT_EQ(d.at(0).at("type").as_string(), "function");
  d = ts.declarations(J(R"({"dummy": "custom"})"));
  EXPECT_EQ(d.at(0).at("function").at("description").as_string(), "custom");
  EXPECT_NE(ts.find("dummy"), nullptr);
  EXPECT_EQ(ts.find("other"), nullptr);
}

// --- Web tools, scripted ---------------------------------------------------------------

class ScriptedWeb : public WebClient {
 public:
  std::vector<HttpResult> replies;
  std::vector<std::pair<std::string, json::Value>> calls;
  std::string bearer;
  HttpResult post_json(const std::string& url, const std::string& body, const std::string& b,
                       std::chrono::milliseconds, const std::function<bool()>&) override {
    calls.emplace_back(url, json::parse(body));
    bearer = b;
    if (replies.empty()) return {500, "{}", "", -1};
    auto r = replies.front();
    replies.erase(replies.begin());
    return r;
  }
};

ToolContext web_ctx(const std::string& key = "k123") {
  ToolContext c;
  auto s = settings::defaults();
  s = settings::merge(s, J(("{\"web_search\": {\"api_key\": \"" + key + "\", \"base_url\": \"https://example.test/\"}}").c_str()));
  c.settings = s;
  c.max_chars = 4000;
  return c;
}

TEST(AgentWeb, SearchSendsTheQueryAndFormatsResults) {
  auto web = std::make_shared<ScriptedWeb>();
  web->replies.push_back({200,
                          R"({"results": [{"title": "Doli", "url": "https://a.test", "content": "A local assistant."},
                                          {"title": "Other", "url": "https://b.test", "content": "More."}]})",
                          "", -1});
  auto tool = make_web_search_tool(web);
  const auto r = tool->run(J(R"({"query": "doli"})"), web_ctx());
  ASSERT_TRUE(r.ok) << r.content;
  ASSERT_EQ(web->calls.size(), 1u);
  EXPECT_EQ(web->calls[0].first, "https://example.test/api/web_search");
  EXPECT_EQ(web->calls[0].second.at("query").as_string(), "doli");
  EXPECT_EQ(web->calls[0].second.at("max_results").as_int(), 5);
  EXPECT_EQ(web->bearer, "k123");
  EXPECT_EQ(r.content.rfind("[1] Doli\nhttps://a.test\nA local assistant.", 0), 0u);
  EXPECT_EQ(r.data.at("results").size(), 2u);
}

TEST(AgentWeb, RetriesOneRateLimitThenGivesUp) {
  auto web = std::make_shared<ScriptedWeb>();
  web->replies.push_back({429, "", "", 0.05});
  web->replies.push_back({200, R"({"results": []})", "", -1});
  auto tool = make_web_search_tool(web);
  auto r = tool->run(J(R"({"query": "x"})"), web_ctx());
  EXPECT_TRUE(r.ok);
  EXPECT_EQ(r.content, "No results.");
  web->replies = {{429, "", "", 0.01}, {429, "", "", 0.01}};
  r = tool->run(J(R"({"query": "x"})"), web_ctx());
  EXPECT_FALSE(r.ok);
  EXPECT_EQ(r.error_code, "rate_limited");
}

TEST(AgentWeb, ErrorsTheModelCanActOn) {
  auto web = std::make_shared<ScriptedWeb>();
  auto search = make_web_search_tool(web);
  EXPECT_EQ(search->run(J(R"({"query": "x"})"), web_ctx("")).error_code, "unavailable");  // no key
  EXPECT_TRUE(web->calls.empty());
  web->replies = {{401, "", "", -1}};
  EXPECT_EQ(search->run(J(R"({"query": "x"})"), web_ctx()).error_code, "unavailable");
  web->replies = {{502, R"({"error": "upstream"})", "", -1}};
  const auto r = search->run(J(R"({"query": "x"})"), web_ctx());
  EXPECT_EQ(r.error_code, "failed");
  EXPECT_NE(r.content.find("502: upstream"), std::string::npos);
  web->replies = {{200, "not json", "", -1}};
  EXPECT_EQ(search->run(J(R"({"query": "x"})"), web_ctx()).error_code, "failed");
}

TEST(AgentWeb, FetchClipsAndListsLinks) {
  auto web = std::make_shared<ScriptedWeb>();
  web->replies.push_back(
      {200, "{\"title\": \"Page\", \"content\": \"" + std::string(10000, 'c') + "\", \"links\": [\"https://x.test\"]}", "",
       -1});
  auto fetch = make_web_fetch_tool(web);
  const auto r = fetch->run(J(R"({"url": "example.test/page"})"), web_ctx());
  ASSERT_TRUE(r.ok);
  EXPECT_EQ(web->calls[0].second.at("url").as_string(), "https://example.test/page");
  EXPECT_LE(r.content.size(), 4100u);
  EXPECT_TRUE(r.data.at("truncated").as_bool());
  EXPECT_EQ(fetch->run(J(R"({"url": "ftp://x"})"), web_ctx()).error_code, "bad_arguments");
}

// --- libcurl against a loopback server -------------------------------------------------

class TinyHttp {
 public:
  explicit TinyHttp(std::string reply) : reply_(std::move(reply)) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof a);
    socklen_t len = sizeof a;
    ::getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    ::listen(fd_, 4);
    th_ = std::thread([this] {
      const int c = ::accept(fd_, nullptr, nullptr);
      if (c < 0) return;
      std::string req;
      char buf[4096];
      while (req.find("\r\n\r\n") == std::string::npos) {
        const auto n = ::recv(c, buf, sizeof buf, 0);
        if (n <= 0) break;
        req.append(buf, static_cast<std::size_t>(n));
      }
      const auto cl = req.find("Content-Length: ");
      const std::size_t want = cl == std::string::npos ? 0 : std::stoul(req.substr(cl + 16));
      while (req.size() - req.find("\r\n\r\n") - 4 < want) {
        const auto n = ::recv(c, buf, sizeof buf, 0);
        if (n <= 0) break;
        req.append(buf, static_cast<std::size_t>(n));
      }
      request_ = req;
      if (!reply_.empty()) ::send(c, reply_.data(), reply_.size(), MSG_NOSIGNAL);
      else std::this_thread::sleep_for(3s);  // never answers
      ::close(c);
    });
  }
  ~TinyHttp() {
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    th_.join();
  }
  int port() const { return port_; }
  std::string request_;

 private:
  std::string reply_;
  int fd_ = -1, port_ = 0;
  std::thread th_;
};

TEST(AgentWeb, CurlPostsJsonWithBearerAndReadsRetryAfter) {
  TinyHttp srv("HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
  auto c = make_curl_client();
  const auto r = c->post_json("http://127.0.0.1:" + std::to_string(srv.port()) + "/api/web_search", R"({"query":"q"})",
                              "secret", 5s, [] { return false; });
  EXPECT_EQ(r.status, 429);
  EXPECT_DOUBLE_EQ(r.retry_after_s, 3.0);
  EXPECT_NE(srv.request_.find("POST /api/web_search HTTP/1.1"), std::string::npos);
  EXPECT_NE(srv.request_.find("Authorization: Bearer secret"), std::string::npos);
  EXPECT_NE(srv.request_.find(R"({"query":"q"})"), std::string::npos);
}

TEST(AgentWeb, CurlGivesUpWhenCancelled) {
  TinyHttp srv("");
  auto c = make_curl_client();
  std::atomic<bool> stop{false};
  std::thread t([&] {
    std::this_thread::sleep_for(100ms);
    stop = true;
  });
  const auto t0 = std::chrono::steady_clock::now();
  const auto r = c->post_json("http://127.0.0.1:" + std::to_string(srv.port()) + "/x", "{}", "k", 10s,
                              [&] { return stop.load(); });
  t.join();
  EXPECT_EQ(r.status, 0);
  EXPECT_EQ(r.error, "cancelled");
  EXPECT_LT(std::chrono::steady_clock::now() - t0, 2s);
}

}  // namespace
}  // namespace doli::server
