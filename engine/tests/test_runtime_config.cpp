// Configuration selection (qwen4 spec 17.1): --devices parsing and modes.

#include <stdexcept>

#include <gtest/gtest.h>

#include "backend/cpu/cpu_features.h"
#include "graph/inkling2_loop/runtime.h"

namespace ink = doli::inkling;

TEST(RuntimeConfig, CpuIsAlwaysAvailable) { EXPECT_EQ(ink::Runtime::resolve("cpu"), "cpu"); }

TEST(RuntimeConfig, RejectsMalformedDevices) {
  for (const char* bad : {"", "gpu", "0,", ",1", "0,0", "0,1,2", "-1", "a"}) {
    EXPECT_THROW(ink::Runtime::resolve(bad), std::invalid_argument) << bad;
  }
  EXPECT_THROW(ink::Runtime::resolve("97"), std::invalid_argument);  // no such device
}

TEST(RuntimeConfig, ModesPerConfiguration) {
  EXPECT_EQ(ink::Runtime::default_mode("dual"), "64k");
  EXPECT_EQ(ink::Runtime::default_mode("gpu1"), "32k");
  EXPECT_EQ(ink::Runtime::default_mode("cpu"), "32k");
  EXPECT_EQ(ink::Runtime::mode_spec("128k", "gpu0").global_kv, doli::kv::Storage::Q8_0);
  EXPECT_EQ(ink::Runtime::mode_spec("128k", "cpu").global_kv, doli::kv::Storage::F16);
  EXPECT_EQ(ink::Runtime::mode_spec("64k", "cpu").max_ctx, 65536);
  EXPECT_THROW(ink::Runtime::mode_spec("1m", "cpu"), std::invalid_argument);
}

TEST(RuntimeConfig, BaselineNamesWhatIsMissing) {
  doli::cpu::CpuFeatures none;
  EXPECT_FALSE(none.meets_engine_baseline());
  EXPECT_NE(none.missing().find("avx512vnni"), std::string::npos);
  EXPECT_NE(none.missing().find("avx512vbmi"), std::string::npos);
  EXPECT_TRUE(doli::cpu::detect_features().meets_engine_baseline())
      << "missing: " << doli::cpu::detect_features().missing();
}
