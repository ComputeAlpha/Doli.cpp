#pragma once

// Token sampling from logits. The chain follows llama.cpp's default order:
// penalties -> top-k -> top-p -> min-p -> temperature -> draw.
// Temperature <= 0 means greedy (arg-max, lowest id on ties).
//
// Grammar / JSON constraints for tool calls are not implemented yet
// (docs/doli_plan.md, M1.1 status).

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace doli::sampler {

using Token = std::int32_t;

struct Params {
  float temperature = 1.0f;        // Inkling 2 default (GGUF general.sampling.temp)
  int top_k = 0;                   // 0: off
  float top_p = 1.0f;              // 1: off
  float min_p = 0.0f;              // 0: off
  float repeat_penalty = 1.0f;     // 1: off; divides positive logits, multiplies negative ones
  float presence_penalty = 0.0f;   // subtracted once per token seen
  float frequency_penalty = 0.0f;  // subtracted per occurrence
  int penalty_last_n = 64;         // window of recent tokens the penalties look at
  std::uint64_t seed = 0;
};

class Sampler {
 public:
  explicit Sampler(Params p);

  // `history` is the sequence so far (prompt and generated tokens); only the
  // last penalty_last_n entries are used.
  Token sample(std::span<const float> logits, std::span<const Token> history = {});
  // The same chain over a candidate set (for instance the top-k the GPU
  // returns): ids[i] has logit (or log-probability) logits[i]. Tokens outside
  // the set are treated as having zero probability.
  Token sample(std::span<const Token> ids, std::span<const float> logits,
               std::span<const Token> history = {});

  const Params& params() const noexcept { return p_; }

  static Token argmax(std::span<const float> logits);

 private:
  struct Cand {
    Token id;
    float logit;
  };

  Token sample_impl(const Token* ids, std::span<const float> logits,
                    std::span<const Token> history);

  Params p_;
  std::mt19937_64 rng_;
  std::vector<Cand> cands_;
};

}  // namespace doli::sampler
