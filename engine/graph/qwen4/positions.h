#pragma once

// Rotary positions of a Qwen4 sequence (spec qwen4 3, 10): interleaved
// M-RoPE with three axes (time, height, width). The caches stay in slot
// order (one slot per token, causal by slot), but the positions the rotary
// embedding uses part from the slots once an image is in the sequence, as
// in llama.cpp's mtmd:
//   text token        (q, q, q)            q: the running position
//   image token i     (q0, q0 + i / gw, q0 + i % gw)   q0: position at the image
//   after an image    the running position advances by max(gw, gh), not by
//                     the gw * gh rows the image takes
// A pooled indexer key is rotated to its block's first member's position.
// Without images positions equal slots, and the sessions keep their text
// path unchanged.

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace doli::qwen4 {

class Positions {
 public:
  using i64 = std::int64_t;
  struct Span {
    i64 slot = 0, n = 0;  // image rows at slots [slot, slot + n)
    int grid_w = 0;
    i64 base = 0;         // running position at the image (q0)
    i64 after = 0;        // slot - position offset for text after it
  };

  bool empty() const noexcept { return spans_.empty(); }
  const std::vector<Span>& spans() const noexcept { return spans_; }

  // Registers image rows (grid_w per row of the merged grid) at slots
  // [slot, slot + n); spans must come in slot order.
  void add_image(i64 slot, i64 n, int grid_w) {
    if (n <= 0 || grid_w <= 0 || n % grid_w != 0) throw std::invalid_argument("qwen4 positions: bad image grid");
    if (!spans_.empty() && slot < spans_.back().slot + spans_.back().n)
      throw std::invalid_argument("qwen4 positions: images out of order");
    Span s;
    s.slot = slot;
    s.n = n;
    s.grid_w = grid_w;
    s.base = slot - offset_before(slot);
    const i64 gh = n / grid_w;
    s.after = offset_before(slot) + n - std::max<i64>(grid_w, gh);
    spans_.push_back(s);
  }

  // Forgets images from slot n on (the session went back to n).
  void truncate(i64 n) {
    while (!spans_.empty() && spans_.back().slot >= n) spans_.pop_back();
  }
  void clear() { spans_.clear(); }

  // (t, h, w) of a slot.
  std::array<i64, 3> at(i64 slot) const {
    // Last span starting at or before the slot.
    auto it = std::upper_bound(spans_.begin(), spans_.end(), slot, [](i64 v, const Span& s) { return v < s.slot; });
    if (it == spans_.begin()) return {slot, slot, slot};
    const Span& s = *(it - 1);
    if (slot < s.slot + s.n) {
      const i64 i = slot - s.slot;
      return {s.base, s.base + i / s.grid_w, s.base + i % s.grid_w};
    }
    const i64 q = slot - s.after;
    return {q, q, q};
  }

  // Fills out[3 * k ..] with the positions of slots [a, b), as int32.
  void fill(i64 a, i64 b, std::int32_t* out) const {
    for (i64 p = a; p < b; ++p) {
      const auto v = at(p);
      out[3 * (p - a)] = static_cast<std::int32_t>(v[0]);
      out[3 * (p - a) + 1] = static_cast<std::int32_t>(v[1]);
      out[3 * (p - a) + 2] = static_cast<std::int32_t>(v[2]);
    }
  }

 private:
  // slot - position offset of text just before `slot`.
  i64 offset_before(i64 slot) const {
    i64 off = 0;
    for (const auto& s : spans_)
      if (s.slot + s.n <= slot) off = s.after;
    return off;
  }

  std::vector<Span> spans_;
};

}  // namespace doli::qwen4
