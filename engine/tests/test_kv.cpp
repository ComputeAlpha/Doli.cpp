// KV layout arithmetic for Inkling 2 Mini's 48 layer evaluations.

#include <gtest/gtest.h>

#include "kv/kv.h"

namespace kv = doli::kv;

namespace {

// Inkling 2 Mini: 24 layers, global at 5/11/17/23, layers 6..17 looped 3 times.
kv::LayoutParams inkling(std::int64_t ctx, kv::Storage global, std::int64_t ubatch) {
  kv::LayoutParams p;
  for (int s = 0; s < 48; ++s) p.slot_layer.push_back(s < 24 ? s : 6 + (s - 24) % 12);
  p.layer_is_swa.assign(24, true);
  for (int l : {5, 11, 17, 23}) p.layer_is_swa[static_cast<std::size_t>(l)] = false;
  p.n_values = 8 * 128;
  p.max_ctx = ctx;
  p.n_swa = 1024;
  p.ubatch = ubatch;
  p.global = global;
  return p;
}

constexpr std::size_t kMiB = 1 << 20;

}  // namespace

TEST(Kv, RowBytes) {
  EXPECT_EQ(kv::row_bytes(kv::Storage::F16, 1024), 2048u);
  EXPECT_EQ(kv::row_bytes(kv::Storage::Q8_0, 1024), 1088u);  // 32 blocks of 34 bytes
  EXPECT_THROW(kv::row_bytes(kv::Storage::Q8_0, 1000), std::invalid_argument);
}

// Spec 3.2: eight global evaluations; 1,088 MiB of 8-bit global KV at 64K,
// as llama.cpp measured.
TEST(Kv, InklingGlobalCachesMatchSpec) {
  const auto l = kv::make_layout(inkling(65536, kv::Storage::Q8_0, 256));
  ASSERT_EQ(l.caches.size(), 48u);
  int global = 0;
  for (const auto& c : l.caches) global += !c.swa;
  EXPECT_EQ(global, 8);
  EXPECT_EQ(l.global_bytes(), 1088 * kMiB);
  EXPECT_EQ(kv::make_layout(inkling(131072, kv::Storage::Q8_0, 256)).global_bytes(), 2176 * kMiB);
  EXPECT_EQ(kv::make_layout(inkling(65536, kv::Storage::F16, 256)).global_bytes(), 2048 * kMiB);
}

// Local rings hold n_swa + ubatch rows: 40 local evaluations x 1,280 rows x
// 4 KiB (K and V, FP16) = 200 MiB at ubatch 256.
TEST(Kv, LocalRingsIncludeOneChunk) {
  const auto l = kv::make_layout(inkling(65536, kv::Storage::Q8_0, 256));
  for (const auto& c : l.caches) {
    if (c.swa) {
      EXPECT_EQ(c.cap, 1024 + 256);
    } else {
      EXPECT_EQ(c.cap, 65536);
    }
  }
  EXPECT_EQ(l.local_bytes(), 200 * kMiB);
  // A short context caps the ring at the context length.
  for (const auto& c : kv::make_layout(inkling(512, kv::Storage::F16, 256)).caches)
    EXPECT_EQ(c.cap, 512);
}
