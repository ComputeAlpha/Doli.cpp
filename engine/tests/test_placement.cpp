// Placement planner on Inkling-shaped sizes (spec 5.4, 5.5).

#include <gtest/gtest.h>

#include "placement/placement.h"

namespace pl = doli::placement;

namespace {

constexpr std::size_t MiB = std::size_t{1} << 20;
constexpr std::size_t kBlock = std::size_t{4096} * 1088 * 2;  // 4,096 rows of K and V, 8-bit

// 24 layers: 28.6 MiB base (37.7 in the core), experts 547 MiB (790 for 20-23);
// 8 global caches of 16 blocks x 8.5 MiB (64K, 8-bit), 40 local rings of 5 MiB.
pl::Request inkling(std::size_t core_free_mib, std::size_t edge_free_mib) {
  pl::Request r;
  r.loop_start = 6;
  r.loop_end = 18;
  for (int l = 0; l < 24; ++l) {
    const bool core = l >= 6 && l < 18;
    r.layers.push_back(
        {static_cast<std::size_t>((core ? 37.7 : 28.6) * MiB), (l >= 20 ? 790 : 547) * MiB});
  }
  r.head_bytes = 469 * MiB;
  for (int s = 0; s < 48; ++s) {
    const int layer = s < 24 ? s : 6 + (s - 24) % 12;
    pl::KvSlot k;
    k.slot = s;
    k.segment = layer < 6 ? 0 : layer < 18 ? 1 : 2;
    k.global = layer == 5 || layer == 11 || layer == 17 || layer == 23;
    if (k.global) {
      k.n_blocks = 16;
      k.block_bytes = kBlock;
    } else {
      k.fixed_bytes = 5 * MiB;
    }
    r.kv.push_back(k);
  }
  r.scratch_bytes = 500 * MiB;
  r.staging_bytes = 790 * MiB;
  r.expert_fraction = 8.0 / 128;
  r.core_passes = 3;
  r.core = {0, "3080 Ti", 86, core_free_mib * MiB, 0};
  r.edge = {1, "Titan V", 70, edge_free_mib * MiB, 0};
  r.mode = "64k";
  return r;
}

}  // namespace

TEST(Placement, InklingAt64kFitsWithoutSpill) {
  const auto p = pl::make_plan(inkling(11175, 10525));
  ASSERT_TRUE(p.feasible) << p.reason;
  EXPECT_FALSE(p.spills());
  EXPECT_FALSE(p.head_on_core);
  EXPECT_EQ(p.core_layers.size(), 12u);
  EXPECT_EQ(p.edge_layers.size(), 12u);
  EXPECT_EQ(p.core_use.kv, 6 * 16 * kBlock + 30 * 5 * MiB);  // 966 MiB
  EXPECT_EQ(p.edge_use.head, 469 * MiB);
  EXPECT_NE(p.to_json().find("unused"), std::string::npos);
}

TEST(Placement, CoreShortSpillsCoreKvFirst) {
  // About 300 MiB short on the core device.
  auto r = inkling(11175, 10525);
  const auto full = pl::make_plan(r);
  r.core.free_bytes = full.core_use.total() - 300 * MiB;
  const auto p = pl::make_plan(r);
  ASSERT_TRUE(p.feasible) << p.reason;
  EXPECT_GT(p.host_kv_bytes, 0u);
  EXPECT_TRUE(p.host_experts_core.empty());
  // Only core global caches spill, one block per cache per round (6 x 8.5 MiB):
  // 300 MiB takes 6 rounds.
  EXPECT_EQ(p.host_kv_bytes, 6 * 6 * kBlock);
  for (int s : {5, 23}) EXPECT_EQ(p.kv_host_blocks[static_cast<std::size_t>(s)], 0);
  EXPECT_EQ(p.kv_host_blocks[11], 6);
}

TEST(Placement, CoreFarShortMovesExpertsToHost) {
  auto r = inkling(11175, 10525);
  r.core.free_bytes = 5000 * MiB;
  const auto p = pl::make_plan(r);
  ASSERT_TRUE(p.feasible) << p.reason;
  EXPECT_FALSE(p.host_experts_core.empty());
  EXPECT_GT(p.core_use.staging, 0u);
  EXPECT_GT(p.t2_bytes_per_token, 0u);
}

TEST(Placement, EdgeShortMovesHeadToCore) {
  auto r = inkling(11175, 10525);
  const auto full = pl::make_plan(r);
  r.edge.free_bytes = full.edge_use.total() - 200 * MiB;
  const auto p = pl::make_plan(r);
  ASSERT_TRUE(p.feasible) << p.reason;
  EXPECT_TRUE(p.head_on_core);
  EXPECT_FALSE(p.spills());
}

TEST(Placement, ReportsInfeasible) {
  const auto p = pl::make_plan(inkling(1000, 1000));
  EXPECT_FALSE(p.feasible);
  EXPECT_FALSE(p.reason.empty());
}
