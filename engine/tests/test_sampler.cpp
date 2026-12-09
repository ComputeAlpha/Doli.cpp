#include <cmath>
#include <map>
#include <vector>

#include <gtest/gtest.h>

#include "sampler/sampler.h"

namespace sp = doli::sampler;

TEST(Sampler, GreedyPicksArgmaxAndLowestIdOnTies) {
  sp::Params p;
  p.temperature = 0.0f;
  sp::Sampler s(p);
  EXPECT_EQ(s.sample(std::vector<float>{0.1f, 2.0f, -1.0f}), 1);
  EXPECT_EQ(s.sample(std::vector<float>{3.0f, 3.0f}), 0);
  EXPECT_EQ(sp::Sampler::argmax(std::vector<float>{-5.0f, -4.0f, -4.5f}), 1);
}

TEST(Sampler, RepeatPenaltyChangesGreedyChoice) {
  sp::Params p;
  p.temperature = 0.0f;
  p.repeat_penalty = 2.0f;
  sp::Sampler s(p);
  const std::vector<float> logits{1.0f, 1.5f};
  const std::vector<sp::Token> hist{1};
  EXPECT_EQ(s.sample(logits, hist), 0);  // 1.5 / 2 < 1.0
  EXPECT_EQ(s.sample(logits, {}), 1);
}

TEST(Sampler, SameSeedSameDraws) {
  sp::Params p;
  p.seed = 42;
  std::vector<float> logits(50);
  for (std::size_t i = 0; i < logits.size(); ++i) logits[i] = std::sin(static_cast<float>(i));
  sp::Sampler a(p), b(p);
  for (int i = 0; i < 100; ++i) EXPECT_EQ(a.sample(logits), b.sample(logits));
}

TEST(Sampler, DistributionFollowsSoftmax) {
  sp::Params p;
  p.seed = 7;
  sp::Sampler s(p);
  const std::vector<float> logits{0.0f, std::log(3.0f)};  // p = 0.25 / 0.75
  int ones = 0;
  constexpr int kN = 20000;
  for (int i = 0; i < kN; ++i) ones += s.sample(logits) == 1;
  EXPECT_NEAR(static_cast<double>(ones) / kN, 0.75, 0.015);
}

TEST(Sampler, TopKTopPMinPRestrictSupport) {
  const std::vector<float> logits{std::log(0.5f), std::log(0.3f), std::log(0.15f), std::log(0.05f)};
  auto support = [&](sp::Params p) {
    sp::Sampler s(p);
    std::map<int, int> seen;
    for (int i = 0; i < 3000; ++i) seen[s.sample(logits)]++;
    return seen.size();
  };
  sp::Params k;
  k.top_k = 2;
  EXPECT_EQ(support(k), 2u);
  sp::Params tp;
  tp.top_p = 0.79f;  // 0.5 + 0.3 reaches it
  EXPECT_EQ(support(tp), 2u);
  sp::Params mp;
  mp.min_p = 0.25f;  // keeps p >= 0.125
  EXPECT_EQ(support(mp), 3u);
}

TEST(Sampler, RejectsBadParams) {
  sp::Params p;
  p.top_p = 0.0f;
  EXPECT_THROW(sp::Sampler{p}, std::invalid_argument);
  sp::Params q;
  q.min_p = 1.0f;
  EXPECT_THROW(sp::Sampler{q}, std::invalid_argument);
}

// Sampling from a candidate set equals sampling from the full logits when
// every other token has negligible probability, draw for draw.
TEST(Sampler, CandidateSetMatchesFullLogits) {
  doli::sampler::Params p;
  p.temperature = 0.8f;
  p.top_p = 0.9f;
  p.seed = 77;
  std::vector<float> full(1000, -1e4f);
  const std::vector<doli::sampler::Token> ids = {5, 900, 42, 7};
  const std::vector<float> l = {2.0f, 1.5f, 1.2f, 0.1f};
  for (std::size_t i = 0; i < ids.size(); ++i) full[static_cast<std::size_t>(ids[i])] = l[i];
  doli::sampler::Sampler a(p), b(p);
  for (int i = 0; i < 200; ++i) EXPECT_EQ(a.sample(ids, l), b.sample(full));
  // Greedy: the largest logit, lowest id on ties.
  doli::sampler::Params g;
  g.temperature = 0.0f;
  doli::sampler::Sampler gs(g);
  EXPECT_EQ(gs.sample(std::vector<doli::sampler::Token>{9, 3}, std::vector<float>{1.0f, 1.0f}), 3);
}
