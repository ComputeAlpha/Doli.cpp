// Telemetry export: trace files and the shared-memory ring.

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>

#include <gtest/gtest.h>
#include <unistd.h>

#include "telemetry/recorder.h"

namespace tel = doli::telemetry;

namespace {

tel::TokenFrame frame(std::int64_t pos) {
  tel::TokenFrame f{};
  f.magic = tel::kFrameMagic;
  f.version = tel::kFrameVersion;
  f.pos = pos;
  f.token = static_cast<std::int32_t>(pos * 7);
  f.expert[3][2] = static_cast<std::uint8_t>(pos & 0x7F);
  f.kv_rows = pos + 1;
  return f;
}

std::string unique_name(const char* tag) {
  return std::string("doli-test-") + tag + "-" + std::to_string(::getpid());
}

}  // namespace

TEST(Telemetry, FrameIsFixedSize) { EXPECT_EQ(sizeof(tel::TokenFrame), 2000u); }

TEST(Telemetry, TraceRoundTrip) {
  const auto path = std::filesystem::temp_directory_path() / (unique_name("trace") + ".trace");
  {
    tel::TraceWriter w(path, R"({"run":"x"})");
    std::vector<tel::TokenFrame> fs;
    for (int i = 0; i < 5; ++i) fs.push_back(frame(i));
    w.write(fs);
    EXPECT_EQ(w.frames_written(), 5u);
  }
  tel::TraceReader r(path);
  EXPECT_EQ(r.meta(), R"({"run":"x"})");
  for (int i = 0; i < 5; ++i) {
    const auto f = r.next();
    ASSERT_TRUE(f.has_value());
    EXPECT_EQ(f->pos, i);
    EXPECT_EQ(f->expert[3][2], i);
  }
  EXPECT_FALSE(r.next().has_value());
  std::filesystem::remove(path);
}

TEST(Telemetry, ShmRingKeepsTheNewestFrames) {
  const auto name = unique_name("ring");
  auto producer = tel::ShmRing::create(name, 4);
  auto consumer = tel::ShmRing::open(name);
  EXPECT_EQ(consumer.capacity(), 4u);
  for (int i = 0; i < 6; ++i) producer.push(frame(i));
  EXPECT_EQ(consumer.head(), 6u);
  EXPECT_FALSE(consumer.read(1).has_value()) << "overwritten";
  for (std::uint64_t i = 2; i < 6; ++i) {
    const auto f = consumer.read(i);
    ASSERT_TRUE(f.has_value()) << i;
    EXPECT_EQ(f->pos, static_cast<std::int64_t>(i));
  }
  EXPECT_FALSE(consumer.read(6).has_value()) << "not written yet";
  producer.unlink();
}

// Version 2 (Qwen4): the same 2,000 bytes, the header where version 1 has
// it, carried through trace files and the ring unchanged.
TEST(Telemetry, FrameVersion2Layout) {
  EXPECT_EQ(sizeof(tel::TokenFrameV2), 2000u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, model), 30u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, stage_ms), offsetof(tel::TokenFrame, stage_ms));
  EXPECT_EQ(offsetof(tel::TokenFrameV2, round_ms), offsetof(tel::TokenFrame, round_ms));
  EXPECT_EQ(offsetof(tel::TokenFrameV2, expert), offsetof(tel::TokenFrame, expert));
  EXPECT_EQ(offsetof(tel::TokenFrameV2, gate), 392u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, router_entropy), 1032u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, cold), 1112u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, qsa_host_rows), 1152u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, resid_norm), 1192u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, attn_entropy), 1352u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, qsa_select), 1672u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, kv_rows_vram), 1752u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, kv_rows_host), 1760u);
  EXPECT_EQ(offsetof(tel::TokenFrameV2, kv_rows), 1992u);

  tel::TokenFrameV2 v{};
  v.magic = tel::kFrameMagic;
  v.version = tel::kFrameVersion2;
  v.model = tel::kModelQwen4_35B_A3B;
  v.pos = 41;
  v.expert[39][7] = 255;
  v.qsa_host_rows[9] = 123456;
  v.kv_rows = 42;
  // The generator's header writes through the version 1 view.
  tel::TokenFrame f = tel::from_v2(v);
  f.next = 9;
  f.stage_ms[tel::kSample] = 0.5f;
  f.mtp_len = 3;
  const auto back = tel::as_v2(f);
  EXPECT_EQ(back.next, 9);
  EXPECT_EQ(back.stage_ms[tel::kSample], 0.5f);
  EXPECT_EQ(back.mtp_len, 3);
  EXPECT_EQ(back.model, tel::kModelQwen4_35B_A3B);
  EXPECT_EQ(back.expert[39][7], 255);
  EXPECT_EQ(back.qsa_host_rows[9], 123456u);

  const auto path = std::filesystem::temp_directory_path() / (unique_name("trace-v2") + ".trace");
  {
    tel::TraceWriter w(path, R"({"model":{"id":"qwen4-35b-a3b"}})");
    w.write(std::span<const tel::TokenFrame>(&f, 1));
  }
  {
    tel::TraceReader r(path);
    const auto got = r.next();
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(std::memcmp(&*got, &f, sizeof f), 0);
    EXPECT_EQ(got->version, tel::kFrameVersion2);
  }
  std::filesystem::remove(path);
  const auto name = unique_name("ring-v2");
  auto producer = tel::ShmRing::create(name, 4);
  producer.push(f);
  const auto got = tel::ShmRing::open(name).read(0);
  ASSERT_TRUE(got.has_value());
  EXPECT_EQ(tel::as_v2(*got).qsa_host_rows[9], 123456u);
  producer.unlink();
}
