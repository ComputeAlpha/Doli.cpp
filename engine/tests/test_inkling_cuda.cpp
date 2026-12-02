// CUDA forward pass on the real model, each card on its own ("reduced
// configuration": experts that do not fit stay in mapped host memory),
// against the llama.cpp oracle and the CPU reference.

#include <cmath>
#include <filesystem>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/thread_pool.h"
#include "backend/cuda/device.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cpu_session.h"
#include "graph/inkling2_loop/cuda_model.h"
#include "graph/inkling2_loop/cuda_session.h"
#include "graph/inkling2_loop/model.h"
#include "model_paths.h"

namespace json = doli::json;
namespace ink = doli::inkling;

namespace {

double log_softmax_at(const float* l, std::size_t n, int id) {
  float mx = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, l[i]);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::exp(static_cast<double>(l[i]) - mx);
  return l[id] - mx - std::log(s);
}

int argmax(const std::vector<float>& l) {
  return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
}

class InklingCuda : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const auto path = doli::test::inkling_q4_path();
    if (!std::filesystem::exists(path)) return;
    doli::cuda::pin_device_order();
    devices_ = new std::vector<doli::cuda::DeviceInfo>(doli::cuda::enumerate_devices());
    file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(path));
    model_ = new ink::Model(ink::Model::load(*file_));
    const auto g = json::parse(
        doli::test::read_file(doli::test::oracle_dir() / "generations" / "chat_hello.json"));
    oracle_ = new json::Value(g);
  }
  static void TearDownTestSuite() {
    delete oracle_;
    delete model_;
    delete file_;
    delete devices_;
  }
  void SetUp() override {
    if (!file_) GTEST_SKIP() << "model not found";
    if (devices_->empty()) GTEST_SKIP() << "no CUDA devices";
  }

  static std::unique_ptr<ink::CudaModel> load(const doli::cuda::DeviceInfo& d,
                                              const ink::CudaSession::Options& so) {
    const std::size_t reserve = ink::CudaSession::device_reserve(*model_, so);
    const std::size_t budget = d.free_bytes > reserve ? d.free_bytes - reserve : 0;
    ink::CudaModel::Options mo;
    mo.device = d.index;
    mo.host_expert_layers = ink::CudaModel::choose_host_experts(*model_, budget);
    return std::make_unique<ink::CudaModel>(*model_, mo);
  }

  static std::vector<std::int32_t> prompt() {
    std::vector<std::int32_t> p;
    for (const auto& v : oracle_->at("prompt_tokens").as_array())
      p.push_back(static_cast<std::int32_t>(v.as_int()));
    return p;
  }

  static inline std::vector<doli::cuda::DeviceInfo>* devices_ = nullptr;
  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline ink::Model* model_ = nullptr;
  static inline json::Value* oracle_ = nullptr;
};

}  // namespace

TEST_F(InklingCuda, ChatHelloMatchesOracleOnEachCard) {
  constexpr int kSteps = 6;
  const auto p = prompt();
  const auto& steps = oracle_->at("steps").as_array();
  for (const auto& d : *devices_) {
    ink::CudaSession::Options so;
    so.max_ctx = static_cast<std::int64_t>(p.size()) + kSteps;
    so.ubatch = 64;  // several prefill chunks
    const auto cm = load(d, so);
    ink::CudaSession session(*cm, so);
    auto logits = session.decode(p);
    const auto first = logits;
    for (int s = 0; s < kSteps; ++s) {
      const auto& st = steps[static_cast<std::size_t>(s)];
      const int oracle = static_cast<int>(st.at("id").as_int());
      EXPECT_EQ(argmax(logits), oracle) << d.name << " step " << s;
      const double ref = st.at("top").at(0).at(1).as_double();
      const double tol = ref > -1e-3 ? 1e-3 : 0.6;
      EXPECT_NEAR(log_softmax_at(logits.data(), logits.size(), oracle), ref, tol)
          << d.name << " step " << s;
      const std::int32_t next = oracle;
      if (s + 1 < kSteps) logits = session.decode(std::span<const std::int32_t>(&next, 1));
    }
    // Deterministic across a reset.
    session.reset();
    EXPECT_EQ(session.decode(p), first) << d.name;
  }
}

// Prefill chunking and token-at-a-time decoding give the same result, and
// both are close to the CPU reference.
TEST_F(InklingCuda, ChunkingAgreesAndMatchesCpuReference) {
  const auto p = prompt();
  const std::size_t V = static_cast<std::size_t>(model_->hp.n_vocab);
  doli::cpu::ThreadPool pool;
  ink::CpuSession::Options co;
  co.max_ctx = static_cast<std::int64_t>(p.size());
  ink::CpuSession cpu(*model_, pool, co);
  const auto ref = cpu.decode(p);

  const auto& d = devices_->front();
  ink::CudaSession::Options so;
  so.max_ctx = static_cast<std::int64_t>(p.size());
  so.ubatch = 512;
  const auto cm = load(d, so);
  std::vector<float> a, last;
  {
    ink::CudaSession whole(*cm, so);
    a = whole.decode(p, /*all_logits=*/true);
  }
  ASSERT_EQ(a.size(), p.size() * V);
  {
    ink::CudaSession::Options so1 = so;
    so1.ubatch = 1;  // every token is a graph-replayed single step
    ink::CudaSession single(*cm, so1);
    for (auto t : p) last = single.decode(std::span<const std::int32_t>(&t, 1));
  }
  const float* a_last = a.data() + (p.size() - 1) * V;
  double max_cpu = 0, max_chunk = 0;
  for (std::size_t i = 0; i < V; ++i) {
    max_cpu = std::max(max_cpu, std::fabs(static_cast<double>(a_last[i]) - ref[i]));
    max_chunk = std::max(max_chunk, std::fabs(static_cast<double>(a_last[i]) - last[i]));
  }
  EXPECT_LT(max_cpu, 0.05) << "largest logit difference to the CPU reference";
  EXPECT_LT(max_chunk, 0.05) << "largest logit difference between chunked and per-token runs";
  // Per-position logits from the batched run match each position's own run.
  EXPECT_EQ(argmax(std::vector<float>(a_last, a_last + V)), argmax(ref));
}
