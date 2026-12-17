#include "graph/inkling2_loop/cpu_moe.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "backend/cpu/ops.h"
#include "backend/cpu/qmatmul.h"

namespace doli::inkling {

namespace {

using i64 = std::int64_t;
inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

struct Task {
  int e;
  i64 r0, r1;
};

// Rows per task: enough tasks to balance the pool, in whole kernel tiles.
i64 rows_per_task(i64 total_rows, int threads) {
  const i64 want = std::max<i64>(1, total_rows / (i64{threads} * 16));
  const i64 rt = (want + cpu::kQmmRowTile - 1) / cpu::kQmmRowTile * cpu::kQmmRowTile;
  return std::clamp<i64>(rt, cpu::kQmmRowTile, 256);
}

}  // namespace

void CpuMoe::apply(cpu::ThreadPool& pool, const HParams& hp, const LayerWeights& L, const float* h,
                   i64 T, const int* sel, const float* wsel, float* out,
                   const std::function<bool(int)>& run) {
  const i64 E = hp.n_embd, KU = hp.n_expert_used, FF = hp.n_ff_exp, NE = hp.n_expert;
  // Group the routing slots that run by expert: rows [first_[e], first_[e+1]).
  first_.assign(sz(NE + 1), 0);
  for (i64 p = 0; p < T * KU; ++p) {
    if (!run || run(sel[p])) ++first_[sz(sel[p] + 1)];
  }
  for (i64 e = 0; e < NE; ++e) first_[sz(e + 1)] += first_[sz(e)];
  const i64 N = first_[sz(NE)];
  if (N == 0) return;
  toks_.resize(sz(N));
  pair_of_row_.resize(sz(N));
  order_.assign(sz(T * KU), -1);  // row of each slot, -1 when not run
  {
    std::vector<std::int32_t> fill(first_.begin(), first_.end() - 1);
    for (i64 p = 0; p < T * KU; ++p) {
      const int e = sel[p];
      if (run && !run(e)) continue;
      const i64 row = fill[sz(e)]++;
      toks_[sz(row)] = static_cast<std::int32_t>(p / KU);
      pair_of_row_[sz(row)] = static_cast<std::int32_t>(p);
      order_[sz(p)] = static_cast<std::int32_t>(row);
    }
  }

  qh_.quantize(T > 8 ? &pool : nullptr, h, T, E, E);
  gu_.resize(sz(N * 2 * FF));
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

  // gate_up: [rows][2 FF], rows of one expert contiguous.
  plan(2 * FF);
  const cpu::QmmInput hin{h, E, &qh_};
  pool.parallel_for(static_cast<i64>(tasks.size()), 1, [&](i64 b, i64 e2, int) {
    for (i64 i = b; i < e2; ++i) {
      const auto& tk = tasks[sz(i)];
      const i64 f = first_[sz(tk.e)], n = first_[sz(tk.e + 1)] - f;
      cpu::qmm_rows(LayerWeights::expert(L.gate_up_exps, tk.e), hin, toks_.data() + f, n, tk.r0,
                    tk.r1, gu_.data() + f * 2 * FF, 2 * FF);
    }
  });

  // SITU activation.
  const float beta = hp.situ_beta, lb = hp.situ_linear_beta;
  auto activate = [&](i64 r0, i64 r1, int) {
    for (i64 row = r0; row < r1; ++row) {
      const int e = sel[pair_of_row_[sz(row)]];
      const float s = L.gate_up_scale ? L.gate_up_scale[e] : 1.0f;
      const float* gu = gu_.data() + row * 2 * FF;
      float* a = act_.data() + row * FF;
      for (i64 f = 0; f < FF; ++f) {
        const float g = gu[f] * s;
        float u = gu[FF + f] * s;
        if (lb > 0.0f) u = lb * std::tanh(u / lb);
        a[f] = beta * std::tanh(g / beta) * cpu::sigmoid(g) * u;
      }
    }
  };
  if (N > 16) {
    pool.parallel_for(N, 4, activate);
  } else {
    activate(0, N, 0);
  }
  qact_.quantize(N > 16 ? &pool : nullptr, act_.data(), N, FF, FF);

  // down: [rows][E].
  plan(E);
  std::vector<std::int32_t> ident(sz(N));
  std::iota(ident.begin(), ident.end(), 0);
  const cpu::QmmInput ain{act_.data(), FF, &qact_};
  pool.parallel_for(static_cast<i64>(tasks.size()), 1, [&](i64 b, i64 e2, int) {
    for (i64 i = b; i < e2; ++i) {
      const auto& tk = tasks[sz(i)];
      const i64 f = first_[sz(tk.e)], n = first_[sz(tk.e + 1)] - f;
      cpu::qmm_rows(LayerWeights::expert(L.down_exps, tk.e), ain, ident.data() + f, n, tk.r0,
                    tk.r1, dn_.data() + f * E, E);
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
        const int e = sel[p];
        const float w = wsel[p] * (L.down_scale ? L.down_scale[e] : 1.0f);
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
}

}  // namespace doli::inkling
