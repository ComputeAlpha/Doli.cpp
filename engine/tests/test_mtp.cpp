// The DSpark drafter on the real model files: binding, and the CPU reference
// drafting along the llama.cpp oracle's greedy continuation (teacher forced).

#include <filesystem>
#include <iostream>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cpu_session.h"
#include "graph/inkling2_loop/model.h"
#include "model_paths.h"
#include "mtp/cpu_drafter.h"
#include "mtp/draft_model.h"

namespace json = doli::json;
namespace ink = doli::inkling;
namespace mtp = doli::mtp;

namespace {

std::filesystem::path drafter_path() {
  return doli::test::model_dir() / "inkling-2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf";
}

// Collects the drafter's target features of every decoded position.
struct FeatureTap {
  const mtp::DraftModel& dm;
  std::int64_t E;
  std::vector<float> rows;  // [n][n_features * E] of the last decode() call
  void attach(ink::CpuSession& s) {
    s.set_trace([this](const char* stage, int visit, const float* data, std::int64_t T) {
      const int NF = dm.hp.n_features();
      if (rows.size() != static_cast<std::size_t>(T * NF * E)) rows.assign(T * NF * E, 0.0f);
      int f = -1;
      if (std::string(stage) == "l_out") f = dm.feature_of_visit(visit + 1);
      if (std::string(stage) == "result_norm") f = dm.feature_of_visit(visit);
      if (f < 0) return;
      for (std::int64_t t = 0; t < T; ++t)
        std::copy(data + t * E, data + (t + 1) * E, rows.begin() + (t * NF + f) * E);
    });
  }
};

}  // namespace

TEST(Drafter, BindsAgainstTarget) {
  if (!std::filesystem::exists(drafter_path()) ||
      !std::filesystem::exists(doli::test::inkling_q4_path()))
    GTEST_SKIP() << "model files not found";
  const auto tf = doli::gguf::GgufFile::open(doli::test::inkling_q4_path());
  const auto df = doli::gguf::GgufFile::open(drafter_path());
  const auto target = ink::Model::load(tf);
  const auto dm = mtp::DraftModel::load(df, target);
  EXPECT_EQ(dm.hp.n_layer, 3);
  EXPECT_EQ(dm.hp.block_size, 8);
  EXPECT_EQ(dm.hp.rank, 256);
  EXPECT_EQ(dm.hp.target_layers, (std::vector<int>{5, 23, 41, 48}));
  EXPECT_EQ(dm.feature_of_visit(target.hp.n_slots()), 3);
  EXPECT_TRUE(dm.hp.is_swa[0] && !dm.hp.is_swa[1] && dm.hp.is_swa[2]);
  EXPECT_LT(dm.weight_bytes(), std::size_t{500} << 20);
}

// Teacher-forced along the oracle's greedy output: at each step the drafter
// proposes 7 tokens after the newest token; count how many the target's
// greedy continuation would accept.
TEST(Drafter, CpuDraftsFollowTheTarget) {
  if (!std::filesystem::exists(drafter_path()) ||
      !std::filesystem::exists(doli::test::inkling_q4_path()))
    GTEST_SKIP() << "model files not found";
  const auto tf = doli::gguf::GgufFile::open(doli::test::inkling_q4_path());
  const auto df = doli::gguf::GgufFile::open(drafter_path());
  const auto target = ink::Model::load(tf);
  const auto dm = mtp::DraftModel::load(df, target);
  doli::cpu::ThreadPool pool;
  const auto g = json::parse(
      doli::test::read_file(doli::test::oracle_dir() / "generations" / "chat_code.json"));
  std::vector<std::int32_t> seq;
  for (const auto& v : g.at("prompt_tokens").as_array())
    seq.push_back(static_cast<std::int32_t>(v.as_int()));
  const std::size_t n_prompt = seq.size();
  for (const auto& st : g.at("steps").as_array())
    seq.push_back(static_cast<std::int32_t>(st.at("id").as_int()));

  ink::CpuSession::Options so;
  so.max_ctx = 1024;
  so.ubatch = 256;
  ink::CpuSession s(target, pool, so);
  FeatureTap tap{dm, target.hp.n_embd, {}};
  tap.attach(s);
  mtp::CpuDrafter d(dm, target, pool, so.max_ctx);

  s.decode(std::span(seq.data(), n_prompt));
  d.inject(0, static_cast<std::int64_t>(n_prompt), tap.rows.data());

  const int kRounds = 12, kDraft = dm.hp.max_draft();
  int accepted = 0;
  for (int r = 0; r < kRounds; ++r) {
    const std::size_t pos0 = n_prompt + static_cast<std::size_t>(r);
    const auto out = d.draft(seq[pos0], static_cast<std::int64_t>(pos0), kDraft);
    int a = 0;
    while (a < kDraft && pos0 + 1 + static_cast<std::size_t>(a) < seq.size() &&
           out.tokens[static_cast<std::size_t>(a)] == seq[pos0 + 1 + static_cast<std::size_t>(a)])
      ++a;
    accepted += a;
    std::cout << "round " << r << " accept " << a << " draft";
    for (auto t : out.tokens) std::cout << ' ' << t;
    std::cout << " | target";
    for (int i = 1; i <= kDraft && pos0 + static_cast<std::size_t>(i) < seq.size(); ++i)
      std::cout << ' ' << seq[pos0 + static_cast<std::size_t>(i)];
    std::cout << '\n';
    // Commit the anchor: the target processes it, its features are injected.
    s.decode(std::span(seq.data() + pos0, 1));
    d.inject(static_cast<std::int64_t>(pos0), 1, tap.rows.data());
  }
  std::cout << "mean accepted per round: " << static_cast<double>(accepted) / kRounds << '\n';
  // A drafter with wrong semantics proposes noise (about 0 accepted).
  EXPECT_GE(accepted, kRounds);
}
