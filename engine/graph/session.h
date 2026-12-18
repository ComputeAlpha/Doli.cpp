#pragma once

// A single-sequence forward-pass session: the model-neutral part shared by
// every graph (spec qwen4 5.1). Each model's CPU reference and engine
// sessions implement it; the generation loop uses DecodeSession
// (graph/decode_session.h), which extends it.

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace doli::graph {

class Session {
 public:
  virtual ~Session() = default;

  // Appends tokens and returns soft-capped logits ([n_vocab] floats per
  // returned position): for the last token, or every token when all_logits.
  virtual std::vector<float> decode(std::span<const std::int32_t> tokens,
                                    bool all_logits = false) = 0;
  virtual void reset() = 0;
  virtual std::int64_t n_past() const noexcept = 0;

  // Input embeddings given directly (image tokens): rows replace the token
  // embedding lookup and its norm for tokens [offset, offset + count) of one
  // decode call. The token ids at those positions are placeholders.
  struct InputRows {
    std::int64_t offset = 0, count = 0;
    const float* rows = nullptr;  // [count][n_embd]
    // Image rows of a merged grid this many tokens wide (Qwen4's M-RoPE
    // positions, qwen4/positions.h); 0: sequential positions.
    int grid_w = 0;
  };
  // decode() with some positions fed from `rows` (sorted, disjoint, inside
  // the call's tokens).
  std::vector<float> decode_with_rows(std::span<const std::int32_t> tokens,
                                      std::span<const InputRows> rows, bool all_logits = false) {
    if (!rows.empty() && n_embd_rows() == 0) throw std::logic_error("session takes no input rows");
    std::int64_t end = 0;
    for (const auto& r : rows) {
      if (r.offset < end || r.count < 0 || !r.rows ||
          r.offset + r.count > static_cast<std::int64_t>(tokens.size())) {
        throw std::invalid_argument("input rows out of order or outside the tokens");
      }
      end = r.offset + r.count;
    }
    struct Clear {
      Session* s;
      ~Clear() { s->rows_ = {}; }
    } clear{this};
    rows_ = rows;
    return decode(tokens, all_logits);
  }

 protected:
  // Row for token i of the current decode call, or null.
  const float* input_row(std::int64_t i) const noexcept {
    for (const auto& r : rows_) {
      if (i >= r.offset && i < r.offset + r.count) return r.rows + (i - r.offset) * n_embd_rows();
    }
    return nullptr;
  }
  // The current decode call's input rows.
  std::span<const InputRows> input_rows() const noexcept { return rows_; }
  // Row width; 0 when the session does not support input rows.
  virtual std::int64_t n_embd_rows() const noexcept { return 0; }

 private:
  std::span<const InputRows> rows_;
};

}  // namespace doli::graph
