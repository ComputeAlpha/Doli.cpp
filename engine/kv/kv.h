#pragma once

// KV cache layout: one cache per layer evaluation ("slot"), ring buffers for
// sliding-window layers, FP16 or 8-bit (Q8_0 blocks) storage. Host-side
// arithmetic only; backends allocate from the layout. The placement planner
// (M1.3) uses the same numbers for its budgets.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace doli::kv {

enum class Storage { F16, Q8_0 };

const char* name(Storage s) noexcept;

// Bytes for one row of n values (n a multiple of 32 for Q8_0).
std::size_t row_bytes(Storage s, std::int64_t n);

struct CacheSpec {
  int slot = 0;
  int layer = 0;
  bool swa = false;
  std::int64_t cap = 0;       // rows (positions) held
  std::int64_t n_values = 0;  // values per row (n_head_kv * head_dim)
  Storage storage = Storage::F16;

  std::size_t k_bytes() const {
    return static_cast<std::size_t>(cap) * row_bytes(storage, n_values);
  }
  std::size_t bytes() const { return 2 * k_bytes(); }  // K and V
};

struct Layout {
  std::vector<CacheSpec> caches;
  std::size_t total_bytes() const;
  std::size_t global_bytes() const;
  std::size_t local_bytes() const;
};

struct LayoutParams {
  std::vector<int> slot_layer;     // physical layer of each slot
  std::vector<bool> layer_is_swa;  // per physical layer
  std::int64_t n_values = 0;       // per row
  std::int64_t max_ctx = 0;        // global cache length
  std::int64_t n_swa = 0;          // window
  std::int64_t ubatch = 0;         // largest chunk written at once
  Storage global = Storage::F16;
  Storage local = Storage::F16;
};

// Local caches hold n_swa + ubatch rows: a chunk writes its rows before
// attending, and its first token still needs the n_swa - 1 rows before it.
Layout make_layout(const LayoutParams& p);

}  // namespace doli::kv
