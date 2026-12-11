// IPC transport (framing, sockets, UTF-8 streaming) and the tool-call grammar.

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "common/json.h"
#include "ipc/ipc.h"
#include "sampler/grammar.h"

namespace json = doli::json;
namespace ipc = doli::ipc;
namespace smp = doli::sampler;

namespace {

std::string temp_socket(const char* name) {
  const char* dir = std::getenv("TMPDIR");
  return std::string(dir ? dir : "/tmp") + "/doli-test-" + std::to_string(::getpid()) + "-" + name + ".sock";
}

json::Value msg(std::string type, std::int64_t id) {
  json::Value v = json::Object{};
  v.set("type", std::move(type));
  v.set("id", id);
  return v;
}

}  // namespace

TEST(Ipc, FramesRoundTripOverASocketPair) {
  int fds[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  ipc::Connection a(fds[0]), b(fds[1]);
  json::Value m = msg("generate", 7);
  m.set("text", "héllo \xF0\x9F\x9A\x80");
  ASSERT_TRUE(a.send(m));
  const auto got = b.read();
  ASSERT_TRUE(got.has_value());
  EXPECT_EQ(json::dump(*got), json::dump(m));
  a.close();
  EXPECT_FALSE(b.read().has_value());  // clean EOF
}

TEST(Ipc, RejectsMalformedFrames) {
  int fds[2];
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  ipc::Connection b(fds[1]);
  const std::string body = "[1,2]";
  const unsigned char hdr[4] = {static_cast<unsigned char>(body.size()), 0, 0, 0};
  ASSERT_EQ(::write(fds[0], hdr, 4), 4);
  ASSERT_EQ(::write(fds[0], body.data(), body.size()), static_cast<ssize_t>(body.size()));
  EXPECT_THROW(b.read(), ipc::IpcError);  // not an object
  const unsigned char big[4] = {0xFF, 0xFF, 0xFF, 0x7F};
  ASSERT_EQ(::write(fds[0], big, 4), 4);
  EXPECT_THROW(b.read(), ipc::IpcError);  // over the frame limit
  ::close(fds[0]);
}

TEST(Ipc, ServerAnswersAndCleansUp) {
  const auto path = temp_socket("srv");
  std::atomic<int> closed{0};
  ipc::Server server(
      path,
      [](const std::shared_ptr<ipc::Connection>& c, const json::Value& m) {
        json::Value r = ipc::make("pong", *m.find("id"));
        c->send(r);
      },
      [&](const std::shared_ptr<ipc::Connection>&) { ++closed; });
  std::thread t([&] { server.run(); });
  {
    auto c1 = ipc::connect(path);
    auto c2 = ipc::connect(path);
    for (int i = 0; i < 50; ++i) {
      ASSERT_TRUE(c1->send(msg("ping", i)));
      ASSERT_TRUE(c2->send(msg("ping", 100 + i)));
    }
    for (int i = 0; i < 50; ++i) {
      EXPECT_EQ(c1->read()->at("id").as_int(), i);
      EXPECT_EQ(c2->read()->at("id").as_int(), 100 + i);
    }
    // A second server on a live socket is refused.
    EXPECT_THROW(ipc::Server(path, [](auto&, auto&) {}), ipc::IpcError);
  }
  // The server thread sees the three closes asynchronously; under load it
  // can lag behind (stopping first made this test flaky under ctest -j8).
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (closed.load() < 3 && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  server.stop();
  t.join();
  EXPECT_EQ(closed.load(), 3);  // two clients and the second server's probe
}

TEST(Ipc, StaleSocketIsReplaced) {
  const auto path = temp_socket("stale");
  {
    // Leave a socket file nobody listens on.
    const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path.c_str());
    ASSERT_EQ(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a), 0);
    ::close(fd);
  }
  ASSERT_TRUE(std::filesystem::exists(path));
  ipc::Server server(path, [](auto&, auto&) {});
  std::thread t([&] { server.run(); });
  EXPECT_NO_THROW(ipc::connect(path));
  server.stop();
  t.join();
}

TEST(Ipc, Utf8StreamHoldsSplitSequences) {
  ipc::Utf8Stream u;
  const std::string rocket = "\xF0\x9F\x9A\x80";
  EXPECT_EQ(u.push("a" + rocket.substr(0, 2)), "a");
  EXPECT_EQ(u.push(rocket.substr(2)), rocket);
  EXPECT_EQ(u.push("\xFF" "b"), "\xEF\xBF\xBD" "b");  // invalid byte
  EXPECT_EQ(u.push("\xE6\x9D"), "");
  EXPECT_EQ(u.flush(), "\xEF\xBF\xBD\xEF\xBF\xBD");
}

TEST(Ipc, Base64RoundTrips) {
  EXPECT_EQ(ipc::base64_encode(""), "");
  EXPECT_EQ(ipc::base64_encode("f"), "Zg==");
  EXPECT_EQ(ipc::base64_encode("fo"), "Zm8=");
  EXPECT_EQ(ipc::base64_encode("foobar"), "Zm9vYmFy");
  std::string all;
  for (int i = 0; i < 256; ++i) all += static_cast<char>(i);
  for (std::size_t n = 0; n < all.size(); n += 37) {
    EXPECT_EQ(ipc::base64_decode(ipc::base64_encode(all.substr(0, n))), all.substr(0, n));
  }
  EXPECT_THROW(ipc::base64_decode("Zg="), ipc::IpcError);
  EXPECT_THROW(ipc::base64_decode("Z!=="), ipc::IpcError);
  EXPECT_THROW(ipc::base64_decode("Z=g="), ipc::IpcError);
}

TEST(Grammar, JsonPrefixAcceptsValidAndRejectsInvalid) {
  for (const char* ok : {"{}", "{\"a\":1}", "{\"a\":[1,2.5e-3,-0,true,null,\"x\\u00e9\\n\"],\"b\":{}}",
                         " { \"k\" : [ ] } ", "[0.5]", "\"s\"", "-12"}) {
    smp::JsonPrefix j;
    EXPECT_TRUE(j.feed(ok)) << ok;
  }
  for (const char* bad : {"{,", "{\"a\" 1", "[01]", "{\"a\":tru e}", "[1,]", "{}x", "\"\\x\"", "[-]"}) {
    smp::JsonPrefix j;
    EXPECT_FALSE(j.feed(bad)) << bad;
  }
  smp::JsonPrefix j;
  EXPECT_TRUE(j.feed("{\"a\":"));
  EXPECT_FALSE(j.complete());
  EXPECT_TRUE(j.feed("[1]}"));
  EXPECT_TRUE(j.complete());
}

TEST(Grammar, ToolCallConstraintFiltersCandidates) {
  // Token ids: 0..N-1 text pieces, 100 = invoke, 101 = end_message, 102 = other control.
  const std::vector<std::string> pieces = {"{\"", "name", "\":\"", "rag", "_search", "web", "\",\"",
                                           "args", "\":", "{}", "}", "{\"q\":\"x\"}", "hello", " "};
  auto piece = [&](std::int32_t id) -> std::string {
    if (id == 100) return "<|content_invoke_tool_json|>";
    if (id == 101) return "<|end_message|>";
    if (id == 102) return "<|message_user|>";
    return pieces[static_cast<std::size_t>(id)];
  };
  auto special = [](std::int32_t id) { return id >= 100; };
  smp::ToolCallGrammar g({100, 101}, {"rag_search"}, piece, special);

  auto filter = [&](std::vector<std::int32_t> ids) {
    std::vector<float> lp(ids.size(), -1.0f);
    g.constrain(ids, lp);
    return ids;
  };
  // Outside a call nothing is constrained.
  EXPECT_EQ(filter({12, 102, 0}), (std::vector<std::int32_t>{12, 102, 0}));
  g.accept(12);
  g.accept(100);
  EXPECT_TRUE(g.inside());
  EXPECT_EQ(filter({12, 0, 101, 102}), (std::vector<std::int32_t>{0}));
  for (int id : {0, 1, 2}) g.accept(id);
  // Only the declared tool name continues.
  EXPECT_EQ(filter({5, 3, 12}), (std::vector<std::int32_t>{3}));
  for (int id : {3, 4, 6, 7, 8}) g.accept(id);
  // Arguments must be an object.
  EXPECT_EQ(filter({12, 9, 11}), (std::vector<std::int32_t>{9, 11}));
  g.accept(11);
  EXPECT_EQ(filter({101, 10}), (std::vector<std::int32_t>{10}));  // not closed yet
  g.accept(10);
  EXPECT_EQ(filter({12, 13, 101}), (std::vector<std::int32_t>{13, 101}));
  g.accept(101);
  EXPECT_FALSE(g.inside());
  EXPECT_EQ(g.violations(), 0);

  // No qualifying candidate: left as is, counted.
  g.accept(100);
  EXPECT_EQ(filter({12, 102}), (std::vector<std::int32_t>{12, 102}));
  EXPECT_EQ(g.violations(), 1);
}
