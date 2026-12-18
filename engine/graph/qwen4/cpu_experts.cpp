#include "graph/qwen4/cpu_experts.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "backend/cpu/qmatmul.h"

namespace doli::qwen4 {

namespace {

using i64 = std::int64_t;
inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

struct Task {
  int e;
  i64 r0, r1;
};

// Rows per task: enough tasks to balance the pool, in whole kernel tiles.
i64 rows_per_task(i64 total_rows, int threads) {
  const i64 want = std::max<i64>(1, total_rows / (i64{threads} * 4));
  const i64 rt = (want + cpu::kQmmRowTile - 1) / cpu::kQmmRowTile * cpu::kQmmRowTile;
  return std::clamp<i64>(rt, cpu::kQmmRowTile * 4, 256);
}

// The rounding residual of q's rows: r = x - dequant(q).
void residual(const float* x, i64 n, i64 stride, i64 width, const cpu::QuantizedActs& q, std::vector<float>& r) {
  r.resize(sz(n * width));
  for (i64 t = 0; t < n; ++t) {
    const std::int8_t* qs = q.q(t);
    const float* d = q.d(t);
    for (i64 k = 0; k < width; ++k) r[sz(t * width + k)] = x[t * stride + k] - d[k / 32] * static_cast<float>(qs[k]);
  }
}

cpu::Weight at(const cpu::Weight& shape, const std::byte* p) {
  cpu::Weight w = shape;
  w.data = p;
  return w;
}

}  // namespace

int HostExperts::count() const noexcept {
  int n = 0;
  for (const auto* p : gate_p) n += p != nullptr;
  return n;
}

int CpuExperts::apply(cpu::ThreadPool& pool, const HParams& hp, const HostExperts& x, const float* h,
                      i64 T, const int* sel, const float* wsel, float* out, int skip_min_tokens) {
  const i64 E = hp.n_embd, KU = hp.n_expert_used, FF = hp.n_ff_exp, NE = hp.n_expert;
  std::memset(out, 0, sz(T * E) * sizeof(float));
  // Group the slots held here by expert: rows [first_[e], first_[e+1]).
  first_.assign(sz(NE + 1), 0);
  for (i64 p = 0; p < T * KU; ++p) {
    if (x.has(sel[p])) ++first_[sz(sel[p] + 1)];
  }
  // Held here and not left to another path.
  held_.assign(sz(NE), 0);
  for (i64 e = 0; e < NE; ++e) {
    const int c = first_[sz(e + 1)];
    if (skip_min_tokens > 0 && c >= skip_min_tokens) {
      first_[sz(e + 1)] = 0;
    } else if (c > 0) {
      held_[sz(e)] = 1;
    }
  }
  for (i64 e = 0; e < NE; ++e) first_[sz(e + 1)] += first_[sz(e)];
  const i64 N = first_[sz(NE)];
  if (N == 0) return 0;
  toks_.resize(sz(N));
  slot_of_row_.resize(sz(N));
  order_.assign(sz(T * KU), -1);
  {
    std::vector<std::int32_t> fill(first_.begin(), first_.end() - 1);
    for (i64 p = 0; p < T * KU; ++p) {
      const int e = sel[p];
      if (!held_[sz(e)]) continue;
      const i64 row = fill[sz(e)]++;
      toks_[sz(row)] = static_cast<std::int32_t>(p / KU);
      slot_of_row_[sz(row)] = static_cast<std::int32_t>(p);
      order_[sz(p)] = static_cast<std::int32_t>(row);
    }
  }
  // Row tiles of every expert are tasks: parallel even for one slot.
  const bool par = pool.size() > 1;
  const bool q8 = precision != Precision::kF32;
  const int levels = precision == Precision::kQ8x3 ? 3 : precision == Precision::kQ8x2 ? 2 : 1;
  // Each level quantizes the previous level's rounding residual.
  auto quantize_levels = [&](const float* xs, i64 n, i64 stride, i64 width, std::vector<cpu::QuantizedActs>& q,
                             std::vector<std::vector<float>>& r) {
    q.resize(sz(levels));
    r.resize(sz(levels));
    q[0].quantize(n > 8 ? &pool : nullptr, xs, n, stride, width);
    for (int lv = 1; lv < levels; ++lv) {
      const bool first = lv == 1;
      residual(first ? xs : r[sz(lv - 1)].data(), n, first ? stride : width, width, q[sz(lv - 1)], r[sz(lv)]);
      q[sz(lv)].quantize(n > 8 ? &pool : nullptr, r[sz(lv)].data(), n, width, width);
    }
  };
  if (q8) {
    quantize_levels(h, T, E, E, qh_, hr_);
  } else {
    // The routed rows of h in expert order, so each expert's rows are
    // contiguous for the f32 kernel.
    xg_.resize(sz(N * E));
    for (i64 r = 0; r < N; ++r) std::memcpy(xg_.data() + r * E, h + i64{toks_[sz(r)]} * E, sz(E) * sizeof(float));
  }
  g_.resize(sz(N * FF));
  u_.resize(sz(N * FF));
  if (levels > 1) lo_.resize(sz(N * std::max(FF, E)));
  act_.resize(sz(N * FF));
  dn_.resize(sz(N * E));

  std::vector<Task> tasks;
  auto plan = [&](i64 rows) {
    tasks.clear();
    const i64 rt = rows_per_task(N * rows, pool.size());
    for (int e = 0; e < NE; ++e) {
      if (first_[sz(e + 1)] == first_[sz(e)]) continue;
      for (i64 r = 0; r < rows; r += rt) tasks.push_back({e, r, std::min(rows, r + rt)});
    }
  };
  auto run = [&](const auto& body) {
    if (par) {
      pool.parallel_for(static_cast<i64>(tasks.size()), 1, [&](i64 b, i64 e2, int) {
        for (i64 i = b; i < e2; ++i) body(tasks[sz(i)]);
      });
    } else {
      for (const auto& tk : tasks) body(tk);
    }
  };

  // gate and up over the same quantized input; then SiLU(gate) * up.
  plan(FF);
  // y = sum over levels of W q_level for rows [r0, r1); the later levels
  // through a scratch, added smallest last.
  auto q_rows = [&](const cpu::Weight& w, const float* x0, i64 x_stride, const std::vector<cpu::QuantizedActs>& q,
                    const std::vector<std::vector<float>>& r, const std::int32_t* tk_ids, i64 n, i64 r0, i64 r1,
                    float* y, i64 y_stride, float* scratch) {
    cpu::qmm_rows(w, cpu::QmmInput{x0, x_stride, &q[0]}, tk_ids, n, r0, r1, y, y_stride);
    for (int lv = 1; lv < levels; ++lv) {
      const cpu::QmmInput in{r[sz(lv)].data(), q[sz(lv)].n_in(), &q[sz(lv)]};
      cpu::qmm_rows(w, in, tk_ids, n, r0, r1, scratch, y_stride);
      for (i64 i = 0; i < n; ++i)
        for (i64 c = r0; c < r1; ++c) y[i * y_stride + c] += scratch[i * y_stride + c];
    }
  };
  // Rows [r0, r1) of w (one expert) for n gathered f32 inputs.
  auto f32_rows = [&](const cpu::Weight& w, const float* xin, i64 n, i64 r0, i64 r1, float* y, i64 y_stride) {
    cpu::Weight sub = w;
    sub.data = w.row(r0);
    sub.n_out = r1 - r0;
    cpu::matmul_serial(sub, xin, n, w.n_in, y + r0, y_stride);
  };
  run([&](const Task& tk) {
    const i64 f = first_[sz(tk.e)], n = first_[sz(tk.e + 1)] - f;
    const auto e = static_cast<std::size_t>(tk.e);
    if (q8) {
      q_rows(at(x.gate, x.gate_p[e]), h, E, qh_, hr_, toks_.data() + f, n, tk.r0, tk.r1, g_.data() + f * FF, FF,
             lo_.data() + f * FF);
      q_rows(at(x.up, x.up_p[e]), h, E, qh_, hr_, toks_.data() + f, n, tk.r0, tk.r1, u_.data() + f * FF, FF,
             lo_.data() + f * FF);
    } else {
      f32_rows(at(x.gate, x.gate_p[e]), xg_.data() + f * E, n, tk.r0, tk.r1, g_.data() + f * FF, FF);
      f32_rows(at(x.up, x.up_p[e]), xg_.data() + f * E, n, tk.r0, tk.r1, u_.data() + f * FF, FF);
    }
    for (i64 r = f; r < f + n; ++r) {
      for (i64 c = tk.r0; c < tk.r1; ++c) {
        const float g = g_[sz(r * FF + c)];
        act_[sz(r * FF + c)] = g / (1.0f + std::exp(-g)) * u_[sz(r * FF + c)];
      }
    }
  });
  if (q8) quantize_levels(act_.data(), N, FF, FF, qact_, ar_);

  // down: [rows][E].
  plan(E);
  ident_.resize(sz(N));
  std::iota(ident_.begin(), ident_.end(), 0);

  run([&](const Task& tk) {
    const i64 f = first_[sz(tk.e)], n = first_[sz(tk.e + 1)] - f;
    const auto w = at(x.down, x.down_p[static_cast<std::size_t>(tk.e)]);
    if (q8) {
      q_rows(w, act_.data(), FF, qact_, ar_, ident_.data() + f, n, tk.r0, tk.r1, dn_.data() + f * E, E,
             lo_.data() + f * E);
    } else {
      f32_rows(w, act_.data() + f * FF, n, tk.r0, tk.r1, dn_.data() + f * E, E);
    }
  });

  // Weighted sum per token, in routing-slot order.
  auto combine = [&](i64 t0, i64 t1, int) {
    for (i64 t = t0; t < t1; ++t) {
      float* o = out + t * E;
      for (i64 k = 0; k < KU; ++k) {
        const i64 p = t * KU + k;
        const i64 row = order_[sz(p)];
        if (row < 0) continue;
        const float w = wsel[p];
        const float* y = dn_.data() + row * E;
        for (i64 d = 0; d < E; ++d) o[d] += y[d] * w;
      }
    }
  };
  if (T > 4) {
    pool.parallel_for(T, 1, combine);
  } else {
    combine(0, T, 0);
  }
  return static_cast<int>(N);
}

}  // namespace doli::qwen4
