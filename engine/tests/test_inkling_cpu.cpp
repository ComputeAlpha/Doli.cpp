// CPU reference forward pass on the real model against the llama.cpp oracle.
// Short case only (a few seconds); doli-validate covers the whole prompt set.

#include <cmath>
#include <filesystem>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cpu_session.h"
#include "graph/inkling2_loop/model.h"
#include "model_paths.h"

namespace json = doli::json;
namespace ink = doli::inkling;

namespace {

double log_softmax_at(const std::vector<float>& l, int id) {
  float mx = -std::numeric_limits<float>::infinity();
  for (float v : l) mx = std::max(mx, v);
  double s = 0;
  for (float v : l) s += std::exp(static_cast<double>(v) - mx);
  return l[static_cast<std::size_t>(id)] - mx - std::log(s);
}

int argmax(const std::vector<float>& l) {
  return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
}

}  // namespace

TEST(InklingCpu, ModelBindsAllTensors) {
  const auto path = doli::test::inkling_q4_path();
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "model not found";
  const auto file = doli::gguf::GgufFile::open(path);
  const auto m = ink::Model::load(file);
  EXPECT_EQ(m.hp.n_slots(), 48);
  EXPECT_EQ(m.hp.n_conv_channels(), 6656);
  EXPECT_EQ(m.slot_layer(23), 23);
  EXPECT_EQ(m.slot_layer(24), 6);
  EXPECT_EQ(m.slot_layer(47), 17);
  EXPECT_EQ(m.layers[20].gate_up_scale, nullptr);  // Q5_K experts have no per-expert scale
  EXPECT_NE(m.layers[19].gate_up_scale, nullptr);
}

TEST(InklingCpu, ChatHelloMatchesOracle) {
  const auto path = doli::test::inkling_q4_path();
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "model not found";
  const auto file = doli::gguf::GgufFile::open(path);
  const auto model = ink::Model::load(file);
  doli::cpu::ThreadPool pool;
  const auto g = json::parse(
      doli::test::read_file(doli::test::oracle_dir() / "generations" / "chat_hello.json"));

  std::vector<std::int32_t> prompt;
  for (const auto& v : g.at("prompt_tokens").as_array())
    prompt.push_back(static_cast<std::int32_t>(v.as_int()));
  constexpr int kSteps = 6;
  ink::CpuSession::Options o;
  o.max_ctx = static_cast<std::int64_t>(prompt.size()) + kSteps;
  ink::CpuSession session(model, pool, o);

  auto logits = session.decode(prompt);
  std::vector<float> first_logits = logits;
  const auto& steps = g.at("steps").as_array();
  for (int s = 0; s < kSteps; ++s) {
    const auto& st = steps[static_cast<std::size_t>(s)];
    const int oracle = static_cast<int>(st.at("id").as_int());
    EXPECT_EQ(argmax(logits), oracle) << "step " << s;
    // Confident steps agree almost exactly; others within the cross-backend band.
    const double ref = st.at("top").at(0).at(1).as_double();
    const double tol = ref > -1e-3 ? 1e-3 : 0.6;
    EXPECT_NEAR(log_softmax_at(logits, oracle), ref, tol) << "step " << s;
    const std::int32_t next = oracle;
    if (s + 1 < kSteps) logits = session.decode(std::span<const std::int32_t>(&next, 1));
  }
  EXPECT_EQ(session.n_past(), static_cast<std::int64_t>(prompt.size()) + kSteps - 1);

  // Deterministic: a reset session reproduces the prefill logits exactly.
  session.reset();
  EXPECT_EQ(session.decode(prompt), first_logits);
}
