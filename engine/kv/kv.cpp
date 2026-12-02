#include "kv/kv.h"

#include <algorithm>
#include <stdexcept>

namespace doli::kv {

const char* name(Storage s) noexcept { return s == Storage::F16 ? "f16" : "q8_0"; }

std::size_t row_bytes(Storage s, std::int64_t n) {
  if (s == Storage::F16) return static_cast<std::size_t>(n) * 2;
  if (n % 32 != 0) throw std::invalid_argument("kv: Q8_0 rows need a multiple of 32 values");
  return static_cast<std::size_t>(n / 32) * 34;
}

std::size_t Layout::total_bytes() const {
  std::size_t s = 0;
  for (const auto& c : caches) s += c.bytes();
  return s;
}

std::size_t Layout::global_bytes() const {
  std::size_t s = 0;
  for (const auto& c : caches) s += c.swa ? 0 : c.bytes();
  return s;
}

std::size_t Layout::local_bytes() const { return total_bytes() - global_bytes(); }

Layout make_layout(const LayoutParams& p) {
  if (p.max_ctx <= 0 || p.n_values <= 0 || p.ubatch <= 0)
    throw std::invalid_argument("kv: bad layout parameters");
  Layout out;
  out.caches.reserve(p.slot_layer.size());
  for (std::size_t s = 0; s < p.slot_layer.size(); ++s) {
    CacheSpec c;
    c.slot = static_cast<int>(s);
    c.layer = p.slot_layer[s];
    c.swa = p.layer_is_swa.at(static_cast<std::size_t>(c.layer));
    c.n_values = p.n_values;
    c.storage = c.swa ? p.local : p.global;
    c.cap = c.swa ? std::min(p.max_ctx, p.n_swa + p.ubatch) : p.max_ctx;
    out.caches.push_back(c);
  }
  return out;
}

}  // namespace doli::kv
