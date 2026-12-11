// Unit tests for the serving core pieces that need neither a database nor
// an engine: the output parser, images, settings, the generation queue and
// run analytics.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

#include "chat/images.h"
#include "chat/output_parser.h"
#include "gen/caches.h"
#include "gen/queue.h"
#include "store/settings.h"
#include "telemetry/analytics.h"
#include "telemetry/live.h"
#include "telemetry/recorder.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
namespace tel = doli::telemetry;

// --- Output parser -------------------------------------------------------------

struct Fed {
  std::string reasoning, answer;
  std::vector<ToolCall> calls;
};

// Feeds a string split into "<|...|>" control tokens (ids >= 200000) and
// one-character text tokens.
Fed parse(const std::string& s, OutputParser* keep = nullptr) {
  Fed f;
  OutputParser p({.reasoning = [&](const std::string& t) { f.reasoning += t; },
                  .answer = [&](const std::string& t) { f.answer += t; },
                  .tool_call = [&](const ToolCall& c) { f.calls.push_back(c); }});
  for (std::size_t i = 0; i < s.size();) {
    if (s.compare(i, 2, "<|") == 0) {
      const auto e = s.find("|>", i);
      p.feed(200001, s.substr(i, e + 2 - i));
      i = e + 2;
    } else {
      p.feed(1000, s.substr(i, 1));
      ++i;
    }
  }
  p.finish();
  if (keep) *keep = p;
  return f;
}

TEST(OutputParser, SplitsReasoningAndAnswer) {
  OutputParser p;
  const auto f = parse(
      "<|message_model|><|content_thinking|>Compute 17*3.<|end_message|>"
      "<|message_model|><|content_text|>51<|end_message|><|content_model_end_sampling|>",
      &p);
  EXPECT_EQ(f.reasoning, "Compute 17*3.");
  EXPECT_EQ(f.answer, "51");
  EXPECT_TRUE(f.calls.empty());
  EXPECT_TRUE(p.ended());
  EXPECT_EQ(p.reasoning(), "Compute 17*3.");
  EXPECT_EQ(p.answer(), "51");
  // Classes: control tokens, 13 reasoning chars, 2 answer chars.
  int r = 0, a = 0, c = 0;
  for (auto k : p.classes()) {
    r += k == TokenClass::kReasoning;
    a += k == TokenClass::kAnswer;
    c += k == TokenClass::kControl;
  }
  EXPECT_EQ(r, 13);
  EXPECT_EQ(a, 2);
  EXPECT_EQ(c, 7);
}

TEST(OutputParser, ToolCall) {
  const auto f = parse(
      "<|message_model|><|content_thinking|>Look it up.<|end_message|>"
      "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"x\"}}"
      "<|end_message|><|content_model_end_sampling|>");
  ASSERT_EQ(f.calls.size(), 1u);
  EXPECT_EQ(f.calls[0].id, "call_1");
  EXPECT_EQ(f.calls[0].name, "lookup");
  EXPECT_TRUE(f.calls[0].valid);
  EXPECT_EQ(f.calls[0].arguments.at("q").as_string(), "x");
  EXPECT_EQ(f.answer, "");
}

TEST(OutputParser, InvalidToolCallIsReportedNotDropped) {
  const auto f = parse("<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"other\",\"args\":{}}"
                       "<|end_message|><|message_model|>x<|content_invoke_tool_json|>{oops<|end_message|>");
  ASSERT_EQ(f.calls.size(), 2u);
  EXPECT_FALSE(f.calls[0].valid);  // name mismatch
  EXPECT_FALSE(f.calls[1].valid);  // not JSON
  EXPECT_EQ(f.calls[1].raw, "{oops");
  EXPECT_EQ(f.calls[1].to_json().at("raw").as_string(), "{oops");
}

TEST(OutputParser, TextWithoutHeaderIsAnswer) {
  EXPECT_EQ(parse("plain<|end_message|>").answer, "plain");
  // A header with text but no content marker, cut short.
  EXPECT_EQ(parse("<|message_model|>partial").answer, "partial");
  // An unfinished tool call is not reported.
  EXPECT_TRUE(parse("<|message_model|>f<|content_invoke_tool_json|>{\"na").calls.empty());
}

TEST(OutputParser, ControlDetectionNeedsSpecialId) {
  EXPECT_TRUE(OutputParser::is_control(200005, "<|end_message|>"));
  EXPECT_FALSE(OutputParser::is_control(1234, "<|end_message|>"));  // literal text
  EXPECT_FALSE(OutputParser::is_control(200005, "<|"));
}

// --- Images ------------------------------------------------------------------------

TEST(Images, TokensAndFit) {
  EXPECT_EQ(image_tokens(40, 40), 1);
  EXPECT_EQ(image_tokens(41, 40), 2);
  EXPECT_EQ(image_tokens(640, 488), 16 * 13);
  int w = 0, h = 0;
  fit_image_size(640, 488, 1024, w, h);
  EXPECT_EQ(w, 640);  // fits already
  EXPECT_EQ(h, 488);
  fit_image_size(4000, 3000, 1024, w, h);
  EXPECT_LE(image_tokens(w, h), 1024);
  EXPECT_GT(image_tokens(w, h), 900);  // not needlessly small
  EXPECT_NEAR(static_cast<double>(w) / h, 4.0 / 3.0, 0.02);
  fit_image_size(100000, 10, 4, w, h);
  EXPECT_LE(image_tokens(w, h), 4);
  EXPECT_GE(h, 1);
}

TEST(Images, ResizeAveragesAreas) {
  RgbImage in;
  in.width = 4;
  in.height = 2;
  // Left half black, right half white.
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 4; ++x)
      for (int c = 0; c < 3; ++c) in.rgb.push_back(x < 2 ? 0 : 255);
  const auto out = resize_image(in, 2, 1);
  ASSERT_EQ(out.rgb.size(), 6u);
  EXPECT_EQ(out.rgb[0], 0);
  EXPECT_EQ(out.rgb[3], 255);
  const auto one = resize_image(in, 1, 1);
  EXPECT_NEAR(one.rgb[0], 128, 1);
}

TEST(Images, Base64RoundTrip) {
  for (const std::string& s : {std::string(), std::string("a"), std::string("ab"), std::string("abc"),
                              std::string("\x00\xff\x10 binary", 10)}) {
    EXPECT_EQ(base64_decode(base64_encode(s)), s);
  }
  EXPECT_EQ(base64_encode("Man"), "TWFu");
  EXPECT_EQ(base64_decode("data:image/png;base64,TWFu"), "Man");
  EXPECT_THROW(base64_decode("TW*u"), ImageError);
}

// Fixtures made with Python (zlib for the PNG, Pillow for the JPEG).
// 2x1 RGB PNG: red, blue.
constexpr const char* kPng2x1 =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGP4zwAE/wEHAAH/4iOeWQAAAABJRU5ErkJggg==";
// 64x48 JPEG, uniform (200, 30, 30).
constexpr const char* kJpeg64x48 =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQ"
    "ERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBQUFBQUFBT/wAARCAAwAEADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAA"
    "AgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6"
    "Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREA"
    "AgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5"
    "OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPE"
    "xcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDwKiiivzI/uMKKKKACiiigAooooAKKKKAC"
    "iiigAooooAKKKKACiiigAooooAKKKKACiiigD//Z";

TEST(Images, DecodesPng) {
  const std::string bytes = base64_decode(kPng2x1);
  EXPECT_EQ(sniff_image_type(bytes), "image/png");
  const auto img = decode_image(bytes);
  EXPECT_EQ(img.width, 2);
  EXPECT_EQ(img.height, 1);
  ASSERT_EQ(img.rgb.size(), 6u);
  EXPECT_EQ(img.rgb[0], 255);
  EXPECT_EQ(img.rgb[1], 0);
  EXPECT_EQ(img.rgb[5], 255);
  const auto j = engine_image_json(img);
  EXPECT_EQ(j.at("width").as_int(), 2);
  EXPECT_EQ(base64_decode(j.at("rgb").as_string()).size(), 6u);
}

TEST(Images, DecodesJpegAndPrepares) {
  const std::string bytes = base64_decode(kJpeg64x48);
  EXPECT_EQ(sniff_image_type(bytes), "image/jpeg");
  const auto img = decode_image(bytes);
  EXPECT_EQ(img.width, 64);
  EXPECT_EQ(img.height, 48);
  EXPECT_NEAR(img.rgb[0], 200, 3);
  EXPECT_NEAR(img.rgb[1], 30, 3);
  const auto small = prepare_image(bytes, 1);  // one 40x40 tile
  EXPECT_EQ(image_tokens(small.width, small.height), 1);
  EXPECT_NEAR(small.rgb[0], 200, 3);
}

TEST(Images, RejectsOtherFormats) {
  EXPECT_THROW(decode_image("GIF89a...."), ImageError);
  EXPECT_THROW(decode_image(std::string("\xFF\xD8\xFF garbage", 11)), ImageError);
  EXPECT_THROW(decode_image(base64_decode(kPng2x1).substr(0, 30)), ImageError);
}

// --- Settings ------------------------------------------------------------------------

json::Value J(const std::string& s) { return json::parse(s); }

TEST(Settings, MergeValidatesShapeTypesAndRanges) {
  const auto d = settings::defaults();
  auto m = settings::merge(d, J(R"({"sampler": {"temperature": 0.7}, "max_tokens": 4096})"));
  EXPECT_DOUBLE_EQ(m.at("sampler").at("temperature").as_double(), 0.7);
  EXPECT_DOUBLE_EQ(m.at("sampler").at("top_p").as_double(), 1.0);  // untouched
  EXPECT_EQ(m.at("max_tokens").as_int(), 4096);

  auto err = [&](const std::string& patch) -> std::string {
    try {
      settings::merge(d, J(patch));
    } catch (const SettingsError& e) {
      return e.what();
    }
    return "accepted";
  };
  EXPECT_EQ(err(R"({"nope": 1})"), "nope: unknown setting");
  EXPECT_EQ(err(R"({"sampler": {"tempo": 1}})"), "sampler.tempo: unknown setting");
  EXPECT_EQ(err(R"({"sampler": {"temperature": "hot"}})"), "sampler.temperature: must be a number");
  EXPECT_EQ(err(R"({"sampler": {"temperature": 9}})"), "sampler.temperature: must be in [0.0, 5.0]");
  EXPECT_EQ(err(R"({"max_tokens": 1.5})"), "max_tokens: must be an integer");
  EXPECT_EQ(err(R"({"context_mode": "16k"})"), "context_mode: must be 32k, 64k or 128k");
  EXPECT_EQ(err(R"({"reasoning_effort": {"adhoc": "huge"}})").rfind("reasoning_effort.adhoc:", 0), 0u);
  EXPECT_EQ(err(R"({"drafter": 3})"), "drafter: must be true, false or null");
  EXPECT_EQ(err(R"({"drafter": true})"), "accepted");
  EXPECT_EQ(err(R"({"reasoning_effort": {"project": 0.5}})"), "accepted");
}

TEST(Settings, PublicViewHidesTheKey) {
  auto m = settings::merge(settings::defaults(), J(R"({"web_search": {"api_key": "secret"}})"));
  const auto v = settings::public_view(m);
  EXPECT_TRUE(v.at("web_search").at("api_key_set").as_bool());
  EXPECT_EQ(v.at("web_search").find("api_key"), nullptr);
  EXPECT_EQ(json::dump(v).find("secret"), std::string::npos);
}

TEST(Settings, SamplingOverrides) {
  const auto d = settings::defaults();
  const auto o = J(R"({"temperature": 0.2, "seed": 7})");
  const auto s = settings::sampling(d, &o);
  EXPECT_DOUBLE_EQ(s.at("temperature").as_double(), 0.2);
  EXPECT_EQ(s.at("seed").as_int(), 7);
  const auto bad = J(R"({"temperature": -1})");
  EXPECT_THROW(settings::sampling(d, &bad), SettingsError);
  const auto badseed = J(R"({"seed": "x"})");
  EXPECT_THROW(settings::sampling(d, &badseed), SettingsError);
}

// --- Queue --------------------------------------------------------------------------

struct TestJob : Job {
  std::string name;
  std::vector<std::string>* log;
  std::mutex* mu;
  std::chrono::milliseconds dur;
  std::vector<int> positions;
  bool was_dropped = false;
  TestJob(std::string n, std::vector<std::string>* l, std::mutex* m, std::chrono::milliseconds d)
      : name(std::move(n)), log(l), mu(m), dur(d) {}
  const char* kind() const override { return "test"; }
  void run() override {
    {
      std::lock_guard lk(*mu);
      log->push_back("start " + name);
    }
    const auto end = Clock::now() + dur;
    while (Clock::now() < end && !cancelled()) std::this_thread::sleep_for(1ms);
    std::lock_guard lk(*mu);
    log->push_back((cancelled() ? "cancelled " : "end ") + name);
  }
  void queued(int position, int) override {
    std::lock_guard lk(*mu);
    positions.push_back(position);
  }
  void dropped() override { was_dropped = true; }
};

TEST(GenerationQueue, OneAtATimeFifoWithPositions) {
  std::vector<std::string> log;
  std::mutex mu;
  GenerationQueue q;
  q.start();
  auto a = std::make_shared<TestJob>("a", &log, &mu, 100ms);
  auto b = std::make_shared<TestJob>("b", &log, &mu, 10ms);
  auto c = std::make_shared<TestJob>("c", &log, &mu, 10ms);
  q.submit(a);
  ASSERT_TRUE(test::eventually([&] { return q.snapshot().at("active").is_object(); }, 2000ms));
  q.submit(b);
  q.submit(c);
  const auto snap = q.snapshot();
  EXPECT_EQ(snap.at("waiting").size(), 2u);
  EXPECT_EQ(snap.at("waiting").at(0).at("position").as_int(), 1);
  ASSERT_TRUE(q.wait_idle(5000ms));
  EXPECT_EQ(log, (std::vector<std::string>{"start a", "end a", "start b", "end b", "start c", "end c"}));
  // b was told 1; c was told 2, then 1.
  EXPECT_EQ(b->positions, (std::vector<int>{1}));
  EXPECT_EQ(c->positions, (std::vector<int>{2, 1}));
  q.stop();
}

TEST(GenerationQueue, CancelWaitingAndActive) {
  std::vector<std::string> log;
  std::mutex mu;
  GenerationQueue q;
  q.start();
  auto a = std::make_shared<TestJob>("a", &log, &mu, 10s);
  auto b = std::make_shared<TestJob>("b", &log, &mu, 10ms);
  auto c = std::make_shared<TestJob>("c", &log, &mu, 10ms);
  const auto ia = q.submit(a);
  ASSERT_TRUE(test::eventually([&] { return q.busy() && q.waiting() == 0; }, 2000ms));
  const auto ib = q.submit(b);
  q.submit(c);
  EXPECT_TRUE(q.cancel(ib));  // waiting: removed
  EXPECT_TRUE(b->was_dropped);
  EXPECT_EQ(c->positions.back(), 1);
  EXPECT_FALSE(q.cancel(999));
  EXPECT_EQ(q.cancel_active(), ia);
  ASSERT_TRUE(q.wait_idle(5000ms));
  EXPECT_EQ(log, (std::vector<std::string>{"start a", "cancelled a", "start c", "end c"}));
  q.stop();
}

TEST(GenerationQueue, StopDropsWaitingAndCancelsActive) {
  std::vector<std::string> log;
  std::mutex mu;
  auto q = std::make_unique<GenerationQueue>();
  q->start();
  auto a = std::make_shared<TestJob>("a", &log, &mu, 10s);
  auto b = std::make_shared<TestJob>("b", &log, &mu, 10ms);
  q->submit(a);
  ASSERT_TRUE(test::eventually([&] { return q->waiting() == 0 && q->busy(); }, 2000ms));
  q->submit(b);
  q->stop();
  EXPECT_TRUE(b->was_dropped);
  EXPECT_EQ(log.back(), "cancelled a");
  auto late = std::make_shared<TestJob>("late", &log, &mu, 10ms);
  q->submit(late);
  EXPECT_TRUE(late->was_dropped);
}

// --- Caches ---------------------------------------------------------------------------

TEST(Caches, TokenCacheLru) {
  TokenCache c(2);
  c.put(1, CachedConversation{{1, 2}, 10, 2, "k"});
  c.put(2, CachedConversation{{3}, 20, 2, "k"});
  ASSERT_TRUE(c.get(1));  // 1 is now most recent
  c.put(3, CachedConversation{{4}, 30, 2, "k"});
  EXPECT_TRUE(c.get(1));
  EXPECT_FALSE(c.get(2));
  EXPECT_TRUE(c.get(3));
  c.erase(1);
  EXPECT_FALSE(c.get(1));
}

TEST(Caches, BusyChats) {
  BusyChats b;
  EXPECT_TRUE(b.claim(5));
  EXPECT_FALSE(b.claim(5));
  EXPECT_TRUE(b.busy(5));
  b.release(5);
  EXPECT_TRUE(b.claim(5));
}

// --- Analytics ------------------------------------------------------------------------------

tel::TokenFrame frame(std::int64_t pos, int salt, bool tier_b, std::uint8_t mtp_row = 0, std::uint8_t mtp_len = 0) {
  tel::TokenFrame f{};
  f.magic = tel::kFrameMagic;
  f.version = tel::kFrameVersion;
  f.pos = pos;
  f.mtp_row = mtp_row;
  f.mtp_len = mtp_len;
  f.mtp_accepted = mtp_len;
  for (int s = 0; s < tel::kNumStages; ++s) f.stage_ms[s] = 1.0f;
  f.round_ms = 8.0f;
  for (int v = 0; v < tel::kVisits; ++v) {
    for (int e = 0; e < tel::kExpertsUsed; ++e) f.expert[v][e] = static_cast<std::uint8_t>((e + salt) % 128);
    f.router_entropy[v] = 0x4000;  // 2.0
  }
  if (tier_b) {
    f.flags = tel::kTierB;
    for (int l = 0; l < tel::kCoreLayers; ++l) {
      f.loop_delta[0][l] = 4.0f;
      f.loop_delta[1][l] = 2.0f;
    }
  }
  return f;
}

TEST(Analytics, VisitLayers) {
  int l = 0, p = 0;
  analytics::visit_layer(5, l, p);
  EXPECT_EQ(l, 5);
  EXPECT_EQ(p, 0);
  analytics::visit_layer(6, l, p);
  EXPECT_EQ(l, 6);
  EXPECT_EQ(p, 1);
  analytics::visit_layer(29, l, p);
  EXPECT_EQ(l, 17);
  EXPECT_EQ(p, 2);
  analytics::visit_layer(47, l, p);
  EXPECT_EQ(l, 23);
  EXPECT_EQ(p, 0);
}

TEST(Analytics, TraceIndexRangesAndAggregates) {
  test::TempDir dir;
  const auto path = dir.path() / "frames.trace";
  std::vector<tel::TokenFrame> frames = {frame(10, 0, true), frame(11, 0, false), frame(12, 1, false, 0, 1),
                                         frame(13, 1, false, 1, 1)};
  {
    tel::TraceWriter w(path, R"({"prompt_tokens":10})");
    w.write(frames);
  }
  // A partial frame at the end is ignored.
  { std::ofstream(path, std::ios::app) << "partial"; }
  const auto idx = analytics::index_trace(path);
  EXPECT_EQ(idx.frame_count, 4);
  EXPECT_EQ(idx.meta.at("prompt_tokens").as_int(), 10);
  EXPECT_EQ(idx.frames_offset, 24 + static_cast<std::int64_t>(std::strlen(R"({"prompt_tokens":10})")));
  const auto bytes = analytics::read_frame_bytes(idx, 1, 2);
  ASSERT_EQ(bytes.size(), 2u * 2000);
  tel::TokenFrame f1;
  std::memcpy(&f1, bytes.data(), sizeof f1);
  EXPECT_EQ(f1.pos, 11);
  EXPECT_EQ(analytics::read_frame_bytes(idx, 3, 100).size(), 2000u);  // clipped
  EXPECT_EQ(analytics::read_frame_bytes(idx, 9, 1).size(), 0u);

  // Classes per output token: token k+1 classes frame k.
  const std::vector<TokenClass> classes = {TokenClass::kControl, TokenClass::kReasoning, TokenClass::kReasoning,
                                           TokenClass::kAnswer, TokenClass::kAnswer};
  const auto read = analytics::read_frames(path);
  ASSERT_EQ(read.size(), 4u);
  const auto agg = analytics::aggregate_run(read, classes);
  const auto& eh = agg.expert_hist;
  EXPECT_EQ(eh.at("tokens").at("all").as_int(), 4);
  EXPECT_EQ(eh.at("tokens").at("reasoning").as_int(), 2);
  EXPECT_EQ(eh.at("tokens").at("answer").as_int(), 2);
  const auto& all = eh.at("classes").at("all");
  ASSERT_EQ(all.size(), 48u * 128u);
  // Visit 0: frames 0-1 use experts 0..7, frames 2-3 use 1..8.
  EXPECT_EQ(all.at(0).as_int(), 2);
  EXPECT_EQ(all.at(1).as_int(), 4);
  EXPECT_EQ(all.at(8).as_int(), 2);
  const auto& ls = agg.loop_stats;
  EXPECT_EQ(ls.at("tier_b_frames").as_int(), 1);
  EXPECT_DOUBLE_EQ(ls.at("loop_delta").at("pass12").at(0).as_double(), 4.0);
  EXPECT_DOUBLE_EQ(ls.at("loop_delta").at("pass23").at(0).as_double(), 2.0);
  EXPECT_DOUBLE_EQ(ls.at("router_entropy").at(0).as_double(), 2.0);
  EXPECT_DOUBLE_EQ(ls.at("routing_overlap").at("pass12").at(0).as_double(), 1.0);  // same experts every pass
  const auto& tp = agg.throughput_breakdown;
  EXPECT_EQ(tp.at("tokens").as_int(), 4);
  EXPECT_EQ(tp.at("rounds").as_int(), 3);  // the last two rows share a round
  EXPECT_DOUBLE_EQ(tp.at("ms_per_token").at("pass1").as_double(), 0.75);
  EXPECT_EQ(tp.at("speculative").at("drafted").as_int(), 1);

  // Merging two copies doubles counts and keeps means.
  const auto m = analytics::merge_expert_hist({eh, eh});
  EXPECT_EQ(m.at("runs").as_int(), 2);
  EXPECT_EQ(m.at("classes").at("all").at(1).as_int(), 8);
  EXPECT_EQ(m.at("tokens").at("reasoning").as_int(), 4);
  const auto ml = analytics::merge_loop_stats({ls, ls});
  EXPECT_DOUBLE_EQ(ml.at("loop_delta").at("pass12").at(3).as_double(), 4.0);
  const auto mt = analytics::merge_throughput({tp, tp});
  EXPECT_EQ(mt.at("tokens").as_int(), 8);
  EXPECT_DOUBLE_EQ(mt.at("ms_per_token").at("pass1").as_double(), 0.75);
  EXPECT_NEAR(mt.at("tokens_per_s").as_double(), 8 * 1000.0 / (2 * 24.0), 1e-9);

  const auto co = analytics::coactivation({path, dir.path() / "missing.trace"}, 0, 5);
  EXPECT_EQ(co.at("frames").as_int(), 4);
  EXPECT_EQ(co.at("pairs").size(), 5u);
  // Pairs among 1..7 appear in all four frames.
  EXPECT_EQ(co.at("pairs").at(0).at(2).as_int(), 4);
  EXPECT_THROW(analytics::coactivation({path}, 48, 5), analytics::TraceError);
}

TEST(Analytics, FrameJsonHasTierBOnlyWhenFlagged) {
  const auto a = frame_json(frame(5, 0, false));
  EXPECT_EQ(a.find("loop_delta"), nullptr);
  EXPECT_EQ(a.at("experts").size(), 48u);
  EXPECT_EQ(a.at("experts").at(0).size(), 8u);
  const auto b = frame_json(frame(5, 0, true));
  EXPECT_DOUBLE_EQ(b.at("loop_delta").at(0).at(0).as_double(), 4.0);
}

}  // namespace
}  // namespace doli::server
