#include <gtest/gtest.h>

#include "backend/cpu/cpu_features.h"

TEST(CpuFeatures, DetectionIsStable) {
  const auto& a = doli::cpu::detect_features();
  const auto& b = doli::cpu::detect_features();
  EXPECT_EQ(&a, &b);
}

// The build uses -march with AVX-512, so if this binary runs at all the
// baseline must hold. A failure here means the build flags and the runtime
// check disagree.
TEST(CpuFeatures, MeetsEngineBaseline) {
  const auto& f = doli::cpu::detect_features();
  EXPECT_TRUE(f.meets_engine_baseline()) << "detected: " << f.to_string();
}
