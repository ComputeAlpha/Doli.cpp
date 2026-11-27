#include <gtest/gtest.h>

#include "common/build_info.h"
#include "common/log.h"

TEST(BuildInfo, IsPopulated) {
  const auto& b = doli::build_info();
  EXPECT_FALSE(b.version.empty());
  EXPECT_FALSE(b.git_revision.empty());
  EXPECT_FALSE(b.cxx_compiler.empty());
  EXPECT_FALSE(b.cpu_arch.empty());
#ifdef DOLI_WITH_CUDA
  EXPECT_FALSE(b.cuda_version.empty());
  EXPECT_NE(b.cuda_archs.find("70"), std::string_view::npos);
  EXPECT_NE(b.cuda_archs.find("86"), std::string_view::npos);
#endif
}

TEST(Log, SetLevel) {
  EXPECT_TRUE(doli::log::set_level("debug"));
  EXPECT_EQ(doli::log::get()->level(), spdlog::level::debug);
  EXPECT_FALSE(doli::log::set_level("not-a-level"));
  EXPECT_EQ(doli::log::get()->level(), spdlog::level::debug);
  EXPECT_TRUE(doli::log::set_level("off"));
  EXPECT_EQ(doli::log::get()->level(), spdlog::level::off);
  EXPECT_TRUE(doli::log::set_level("info"));
}
