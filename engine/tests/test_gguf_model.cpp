// Facts about the Inkling 2 Mini Q4_K_M file the engine is built for.
// Label: cpu-model. Skips when the file is not present (see model_paths.h).
//
// These values are recorded in docs/inventory/ and docs/doli_spec.md 3;
// a failure means the file on disk is not the one the engine targets.

#include <cmath>
#include <cstring>
#include <filesystem>

#include <gtest/gtest.h>

#include "gguf/gguf.h"
#include "model_paths.h"

namespace {

using doli::gguf::GgmlType;
using doli::gguf::GgufFile;

class InklingQ4 : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const auto path = doli::test::inkling_q4_path();
    if (std::filesystem::exists(path)) file_ = new GgufFile(GgufFile::open(path));
  }
  static void TearDownTestSuite() {
    delete file_;
    file_ = nullptr;
  }
  void SetUp() override {
    if (file_ == nullptr) GTEST_SKIP() << "model not found: " << doli::test::inkling_q4_path();
  }
  static const GgufFile& f() { return *file_; }

 private:
  static inline GgufFile* file_ = nullptr;
};

}  // namespace

TEST_F(InklingQ4, Directory) {
  EXPECT_EQ(f().version(), 3u);
  EXPECT_EQ(f().tensors().size(), 744u);
  EXPECT_EQ(f().metadata().size(), 59u);
  std::uint64_t total = 0;
  for (const auto& t : f().tensors()) total += t.n_bytes;
  EXPECT_EQ(total, 16598564864ULL);  // 15,829.75 MiB (llama.cpp reported 15,829 MiB)
}

TEST_F(InklingQ4, Architecture) {
  EXPECT_EQ(f().require_string("general.architecture"), "inkling2_loop");
  EXPECT_EQ(f().require_int("inkling2_loop.block_count"), 24);
  EXPECT_EQ(f().require_int("inkling2_loop.embedding_length"), 2304);
  EXPECT_EQ(f().require_int("inkling2_loop.expert_count"), 128);
  EXPECT_EQ(f().require_int("inkling2_loop.expert_used_count"), 8);
  EXPECT_EQ(f().require_int("inkling2_loop.loop.start"), 6);
  EXPECT_EQ(f().require_int("inkling2_loop.loop.end"), 18);  // exclusive
  EXPECT_EQ(f().require_int("inkling2_loop.loop.count"), 3);
  EXPECT_EQ(f().require_int("inkling2_loop.attention.sliding_window"), 1024);
  EXPECT_EQ(f().require_int("inkling2_loop.rope.dimension_count"), 0);
  EXPECT_DOUBLE_EQ(f().require_float("inkling2_loop.final_logit_softcapping"), 30.0);
  EXPECT_EQ(f().require_int("inkling2_loop.vocab_size"), 201024);
}

TEST_F(InklingQ4, GlobalLayersAre5_11_17_23) {
  const auto pattern =
      f().require_array("inkling2_loop.attention.sliding_window_pattern").as_bools();
  ASSERT_TRUE(pattern.has_value());
  ASSERT_EQ(pattern->size(), 24u);
  for (std::size_t l = 0; l < 24; ++l) {
    const bool global = l == 5 || l == 11 || l == 17 || l == 23;
    EXPECT_EQ((*pattern)[l], !global) << "layer " << l;
  }
}

TEST_F(InklingQ4, Tokenizer) {
  EXPECT_EQ(f().require_string("tokenizer.ggml.model"), "gpt2");
  EXPECT_EQ(f().require_string("tokenizer.ggml.pre"), "inkling2");
  EXPECT_EQ(f().require_array("tokenizer.ggml.tokens").strings.size(), 200058u);
  EXPECT_EQ(f().require_array("tokenizer.ggml.merges").strings.size(), 424413u);
  EXPECT_EQ(f().require_int("tokenizer.ggml.eos_token_id"), 200006);
  EXPECT_FALSE(f().require_string("tokenizer.chat_template").empty());
}

TEST_F(InklingQ4, StorageTypes) {
  // LM head is its own tensor, not tied to the embedding table.
  const auto* embd = f().find_tensor("token_embd.weight");
  const auto* head = f().find_tensor("output.weight");
  ASSERT_NE(embd, nullptr);
  ASSERT_NE(head, nullptr);
  EXPECT_NE(embd->offset, head->offset);
  EXPECT_EQ(head->type, GgmlType::Q8_0);

  // Experts are NVFP4 in layers 0-19. Layers 20-23 use Q5_K for gate/up and
  // Q8_0 for down (the "UD" mixed quantisation).
  for (int l = 0; l < 24; ++l) {
    const auto prefix = "blk." + std::to_string(l) + ".";
    const auto* down = f().find_tensor(prefix + "ffn_down_exps.weight");
    const auto* gate_up = f().find_tensor(prefix + "ffn_gate_up_exps.weight");
    ASSERT_NE(down, nullptr);
    ASSERT_NE(gate_up, nullptr);
    EXPECT_EQ(down->type, l >= 20 ? GgmlType::Q8_0 : GgmlType::NVFP4) << l;
    EXPECT_EQ(gate_up->type, l >= 20 ? GgmlType::Q5_K : GgmlType::NVFP4) << l;
    EXPECT_EQ(gate_up->ne[2], 128);
  }
}

TEST_F(InklingQ4, NormWeightsAreFinite) {
  const auto* t = f().find_tensor("output_norm.weight");
  ASSERT_NE(t, nullptr);
  ASSERT_EQ(t->type, GgmlType::F32);
  for (std::int64_t i = 0; i < t->n_elements(); ++i) {
    float v;
    std::memcpy(&v, t->data + i * 4, 4);
    ASSERT_TRUE(std::isfinite(v)) << i;
  }
}
