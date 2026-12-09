// Telemetry export: trace files and the shared-memory ring.

#include <filesystem>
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
