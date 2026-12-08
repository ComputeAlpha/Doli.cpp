#pragma once

// Dense Qwen3 graph on the CPU for the aux role: Qwen3-Embedding-0.6B
// (pooling = last token, L2-normalised) and Qwen3-Reranker-0.6B (pooling =
// rank: last token through the yes/no head, softmax, score = p(yes)).
//
// Matches llama.cpp build 12779 (src/models/qwen3.cpp, llm_graph_context::
// build_pooling, tools/server rerank formatting). Projections run on the int8
// GEMM (backend/cpu/q8_gemm.h) with ggml's Q8_0 activation quantization;
// attention and norms run in FP32.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace doli::graph::qwen3 {

class Qwen3Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class Pooling { kLast, kRank };

struct Config {
  int n_layer = 0;
  int n_embd = 0;
  int n_head = 0;
  int n_head_kv = 0;
  int head_dim = 0;
  int n_ff = 0;
  int n_ctx_train = 0;
  float rope_base = 0;
  float rms_eps = 0;
  Pooling pooling = Pooling::kLast;
  int n_cls_out = 0;  // rank pooling: classifier outputs (2 for yes/no)
};

struct Options {
  int n_threads = 0;          // <= 0: physical cores
  int max_batch_tokens = 4096;  // tokens per forward call when batching sequences
};

class Model {
 public:
  static std::unique_ptr<Model> load(const std::filesystem::path& path, const Options& opt = {});
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const Config& config() const noexcept;
  const tok::Tokenizer& tokenizer() const noexcept;
  std::string name() const;

  // Tokens of an embedding input: text with special tokens parsed, plus the
  // BOS/EOS the model asks for (Qwen3-Embedding appends <|endoftext|>).
  std::vector<tok::Token> embed_tokens(std::string_view text) const;
  // Tokens of a rerank pair: the model's rerank template filled in.
  std::vector<tok::Token> rerank_tokens(std::string_view query, std::string_view document) const;

  // Pooled output of each sequence: the normalised embedding (last pooling)
  // or the classifier probabilities (rank pooling). Sequences are batched up
  // to Options::max_batch_tokens per forward pass.
  std::vector<std::vector<float>> run(std::span<const std::vector<tok::Token>> seqs);

  // Convenience wrappers.
  std::vector<std::vector<float>> embed(std::span<const std::string> texts);
  std::vector<float> rerank(std::string_view query, std::span<const std::string> documents);

  // Final-normed hidden state of the last token of each sequence (before
  // pooling heads). Exposed for tests.
  std::vector<std::vector<float>> last_hidden(std::span<const std::vector<tok::Token>> seqs);

  struct Impl;

 private:
  Model() = default;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::graph::qwen3
