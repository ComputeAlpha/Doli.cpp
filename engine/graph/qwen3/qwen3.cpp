#include "graph/qwen3/qwen3.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include <immintrin.h>

#include "backend/cpu/ops.h"
#include "backend/cpu/q8_gemm.h"
#include "backend/cpu/quant.h"
#include "backend/cpu/simd.h"
#include "backend/cpu/thread_pool.h"
#include "gguf/gguf.h"

namespace doli::graph::qwen3 {

using cpu::PackedQ8;
using cpu::QuantizedActs;
using cpu::Weight;
using gguf::GgmlType;

namespace {

std::string blk(int il, const char* name) {
  return "blk." + std::to_string(il) + "." + name + ".weight";
}

const gguf::TensorInfo& tensor(const gguf::GgufFile& f, const std::string& name) {
  const auto* t = f.find_tensor(name);
  if (!t) throw Qwen3Error("missing tensor " + name);
  return *t;
}

Weight weight(const gguf::GgufFile& f, const std::string& name) {
  const auto& t = tensor(f, name);
  Weight w;
  w.type = t.type;
  w.n_in = t.ne[0];
  w.n_out = t.ne[1];
  w.row_stride = cpu::row_bytes(t.type, t.ne[0]);
  w.data = t.data;
  return w;
}

const float* f32_vector(const gguf::GgufFile& f, const std::string& name, std::int64_t n) {
  const auto& t = tensor(f, name);
  if (t.type != GgmlType::F32 || t.n_elements() != n) {
    throw Qwen3Error(name + ": expected F32[" + std::to_string(n) + "]");
  }
  return reinterpret_cast<const float*>(t.data);
}

PackedQ8 pack(const gguf::GgufFile& f, const std::string& name, std::int64_t n_in,
              std::int64_t n_out) {
  const Weight w = weight(f, name);
  if (w.n_in != n_in || w.n_out != n_out) throw Qwen3Error(name + ": unexpected shape");
  if (!PackedQ8::packable(w)) throw Qwen3Error(name + ": only Q8_0 projections are supported");
  return PackedQ8::pack(w);
}

struct Layer {
  const float* attn_norm;
  const float* q_norm;
  const float* k_norm;
  const float* ffn_norm;
  PackedQ8 wq, wk, wv, wo, gate, up, down;
};

// Scratch for one forward pass of T tokens.
struct Buffers {
  std::vector<float> x, h, q, k, v, kt, att, g, u, o;
  QuantizedActs qa;
  void resize(std::int64_t T, const Config& c) {
    const auto t = static_cast<std::size_t>(T);
    const auto E = static_cast<std::size_t>(c.n_embd);
    const auto Q = static_cast<std::size_t>(c.n_head * c.head_dim);
    const auto KV = static_cast<std::size_t>(c.n_head_kv * c.head_dim);
    const auto F = static_cast<std::size_t>(c.n_ff);
    x.resize(t * E);
    h.resize(t * E);
    o.resize(t * E);
    q.resize(t * Q);
    k.resize(t * KV);
    v.resize(t * KV);
    att.resize(t * Q);
    g.resize(t * F);
    u.resize(t * F);
  }
};

}  // namespace

struct Model::Impl {
  std::unique_ptr<gguf::GgufFile> file;
  Config cfg;
  std::string name;
  tok::Tokenizer tokenizer;
  std::string rerank_template;
  Weight tok_embd;
  const float* output_norm = nullptr;
  Weight cls_out;
  std::vector<Layer> layers;
  Options opt;
  std::unique_ptr<cpu::ThreadPool> pool;
  Buffers buf;

  explicit Impl(tok::Tokenizer t) : tokenizer(std::move(t)) {}

  // RoPE table for positions [0, n): cos and sin per pair, NEOX layout.
  std::vector<float> rope_cos, rope_sin;
  void rope_table(std::int64_t n) {
    const int half = cfg.head_dim / 2;
    if (static_cast<std::int64_t>(rope_cos.size()) >= n * half) return;
    rope_cos.resize(static_cast<std::size_t>(n * half));
    rope_sin.resize(static_cast<std::size_t>(n * half));
    // ggml_rope_cache_init: theta accumulates in float.
    const float theta_scale = std::pow(cfg.rope_base, -2.0f / static_cast<float>(cfg.head_dim));
    for (std::int64_t p = 0; p < n; ++p) {
      float theta = static_cast<float>(p);
      for (int i = 0; i < half; ++i) {
        rope_cos[static_cast<std::size_t>(p * half + i)] = std::cos(theta);
        rope_sin[static_cast<std::size_t>(p * half + i)] = std::sin(theta);
        theta *= theta_scale;
      }
    }
  }

  void forward(std::span<const std::vector<tok::Token>> seqs, std::vector<std::vector<float>>& out);
  void attention(const std::vector<std::int64_t>& start, std::int64_t T);
};

Model::~Model() = default;

std::unique_ptr<Model> Model::load(const std::filesystem::path& path, const Options& opt) {
  auto file = std::make_unique<gguf::GgufFile>(gguf::GgufFile::open(path));
  const auto& f = *file;
  if (f.require_string("general.architecture") != "qwen3") throw Qwen3Error("not a qwen3 model");

  auto impl = std::make_unique<Impl>(tok::Tokenizer::from_gguf(f));
  Config& c = impl->cfg;
  c.n_layer = static_cast<int>(f.require_int("qwen3.block_count"));
  c.n_embd = static_cast<int>(f.require_int("qwen3.embedding_length"));
  c.n_head = static_cast<int>(f.require_int("qwen3.attention.head_count"));
  c.n_head_kv = static_cast<int>(f.require_int("qwen3.attention.head_count_kv"));
  c.head_dim = static_cast<int>(f.require_int("qwen3.attention.key_length"));
  if (f.require_int("qwen3.attention.value_length") != c.head_dim) {
    throw Qwen3Error("K and V head sizes differ");
  }
  c.n_ff = static_cast<int>(f.require_int("qwen3.feed_forward_length"));
  c.n_ctx_train = static_cast<int>(f.require_int("qwen3.context_length"));
  c.rope_base = static_cast<float>(f.require_float("qwen3.rope.freq_base"));
  c.rms_eps = static_cast<float>(f.require_float("qwen3.attention.layer_norm_rms_epsilon"));
  if (c.head_dim % 32 != 0 || c.n_head % c.n_head_kv != 0) throw Qwen3Error("unsupported head shape");
  if (c.head_dim > 256) throw Qwen3Error("head size above 256 is not supported");

  const auto pooling = f.get_int("qwen3.pooling_type").value_or(3);
  if (pooling == 3) {
    c.pooling = Pooling::kLast;
  } else if (pooling == 4) {
    c.pooling = Pooling::kRank;
  } else {
    throw Qwen3Error("unsupported pooling type " + std::to_string(pooling));
  }
  impl->name = std::string(f.get_string("general.name").value_or("qwen3"));

  const int E = c.n_embd;
  const int Q = c.n_head * c.head_dim;
  const int KV = c.n_head_kv * c.head_dim;
  impl->tok_embd = weight(f, "token_embd.weight");
  if (impl->tok_embd.n_in != E || !cpu::can_dequantize(impl->tok_embd.type)) {
    throw Qwen3Error("token_embd: unexpected shape or type");
  }
  impl->output_norm = f32_vector(f, "output_norm.weight", E);
  if (c.pooling == Pooling::kRank) {
    impl->cls_out = weight(f, "cls.output.weight");
    if (impl->cls_out.n_in != E || !cpu::can_dequantize(impl->cls_out.type)) {
      throw Qwen3Error("cls.output: unexpected shape or type");
    }
    c.n_cls_out = static_cast<int>(impl->cls_out.n_out);
    const auto tmpl = f.get_string("tokenizer.chat_template.rerank");
    if (!tmpl) throw Qwen3Error("reranker without tokenizer.chat_template.rerank");
    impl->rerank_template = std::string(*tmpl);
  }

  impl->layers.reserve(static_cast<std::size_t>(c.n_layer));
  for (int il = 0; il < c.n_layer; ++il) {
    Layer L;
    L.attn_norm = f32_vector(f, blk(il, "attn_norm"), E);
    L.q_norm = f32_vector(f, blk(il, "attn_q_norm"), c.head_dim);
    L.k_norm = f32_vector(f, blk(il, "attn_k_norm"), c.head_dim);
    L.ffn_norm = f32_vector(f, blk(il, "ffn_norm"), E);
    L.wq = pack(f, blk(il, "attn_q"), E, Q);
    L.wk = pack(f, blk(il, "attn_k"), E, KV);
    L.wv = pack(f, blk(il, "attn_v"), E, KV);
    L.wo = pack(f, blk(il, "attn_output"), Q, E);
    L.gate = pack(f, blk(il, "ffn_gate"), E, c.n_ff);
    L.up = pack(f, blk(il, "ffn_up"), E, c.n_ff);
    L.down = pack(f, blk(il, "ffn_down"), c.n_ff, E);
    impl->layers.push_back(std::move(L));
  }
  impl->opt = opt;
  impl->opt.max_batch_tokens = std::max(1, opt.max_batch_tokens);
  impl->pool = std::make_unique<cpu::ThreadPool>(opt.n_threads);
  impl->file = std::move(file);

  std::unique_ptr<Model> m(new Model());
  m->impl_ = std::move(impl);
  return m;
}

const Config& Model::config() const noexcept { return impl_->cfg; }
const tok::Tokenizer& Model::tokenizer() const noexcept { return impl_->tokenizer; }
std::string Model::name() const { return impl_->name; }

std::vector<tok::Token> Model::embed_tokens(std::string_view text) const {
  const auto& t = impl_->tokenizer;
  std::vector<tok::Token> out;
  if (t.add_bos() && t.bos() >= 0) out.push_back(t.bos());
  const auto body = t.encode(text, true);
  out.insert(out.end(), body.begin(), body.end());
  if (t.add_eos() && t.eos() >= 0) out.push_back(t.eos());
  return out;
}

std::vector<tok::Token> Model::rerank_tokens(std::string_view query,
                                             std::string_view document) const {
  if (impl_->cfg.pooling != Pooling::kRank) throw Qwen3Error("not a reranker model");
  // format_rerank_template: replace {query} and {document}.
  std::string s = impl_->rerank_template;
  auto replace = [&](std::string_view key, std::string_view value) {
    for (std::size_t pos = 0; (pos = s.find(key, pos)) != std::string::npos; pos += value.size()) {
      s.replace(pos, key.size(), value);
    }
  };
  replace("{query}", query);
  replace("{document}", document);
  return impl_->tokenizer.encode(s, true);
}

void Model::Impl::attention(const std::vector<std::int64_t>& start, std::int64_t T) {
  const int H = cfg.n_head;
  const int D = cfg.head_dim;
  const int HKV = cfg.n_head_kv;
  const int G = H / HKV;
  const std::int64_t QS = static_cast<std::int64_t>(H) * D;
  const std::int64_t KS = static_cast<std::int64_t>(HKV) * D;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  constexpr std::int64_t kRows = 4;    // query rows per micro-tile
  constexpr std::int64_t kTask = 32;   // query rows per task
  constexpr std::int64_t kKeys = 32;   // keys per micro-tile (2 zmm)

  // K transposed per KV head: kt[(h * D + d) * T + t].
  buf.kt.resize(static_cast<std::size_t>(KS * T));
  pool->parallel_for(T, 64, [&](std::int64_t a, std::int64_t b, int) {
    for (std::int64_t t = a; t < b; ++t) {
      const float* kr = buf.k.data() + t * KS;
      for (std::int64_t c = 0; c < KS; ++c) buf.kt[static_cast<std::size_t>(c * T + t)] = kr[c];
    }
  });

  // Tasks: (sequence, head, block of query rows), longest blocks first.
  struct Task {
    std::int64_t s0, r0, r1;
    int head;
  };
  std::vector<Task> tasks;
  for (std::size_t s = 0; s + 1 < start.size(); ++s) {
    for (std::int64_t r = start[s]; r < start[s + 1]; r += kTask) {
      for (int hd = 0; hd < H; ++hd) tasks.push_back({start[s], r, std::min(start[s + 1], r + kTask), hd});
    }
  }
  std::stable_sort(tasks.begin(), tasks.end(),
                   [](const Task& x, const Task& y) { return x.r1 - x.s0 > y.r1 - y.s0; });

  pool->parallel_for(static_cast<std::int64_t>(tasks.size()), 1,
                     [&](std::int64_t i0, std::int64_t i1, int) {
    thread_local std::vector<float> sc;  // kRows rows of scores
    const int nv = D / 16;
    for (std::int64_t ti = i0; ti < i1; ++ti) {
      const Task& tk = tasks[static_cast<std::size_t>(ti)];
      const int kvh = tk.head / G;
      const float* kt = buf.kt.data() + static_cast<std::int64_t>(kvh) * D * T;
      const float* vb = buf.v.data() + static_cast<std::int64_t>(kvh) * D;
      const std::int64_t width = tk.r1 - tk.s0 + kKeys;
      sc.resize(static_cast<std::size_t>(kRows * width));
      for (std::int64_t r = tk.r0; r < tk.r1; r += kRows) {
        const std::int64_t nr = std::min(kRows, tk.r1 - r);
        const std::int64_t n_keys = r + nr - tk.s0;  // causal: keys of the last row
        const float* q[kRows];
        for (std::int64_t i = 0; i < kRows; ++i) {
          q[i] = buf.q.data() + (r + std::min(i, nr - 1)) * QS + static_cast<std::int64_t>(tk.head) * D;
        }
        // Scores, kKeys keys at a time.
        for (std::int64_t j = 0; j < n_keys; j += kKeys) {
          const std::int64_t left = n_keys - j;
          const __mmask16 m0 = cpu::lane_mask(left);
          const __mmask16 m1 = cpu::lane_mask(left - 16);
          __m512 acc[kRows][2];
          for (auto& a : acc) a[0] = a[1] = _mm512_setzero_ps();
          const float* kp = kt + tk.s0 + j;
          for (int d = 0; d < D; ++d) {
            const __m512 k0 = _mm512_maskz_loadu_ps(m0, kp + static_cast<std::int64_t>(d) * T);
            const __m512 k1 = _mm512_maskz_loadu_ps(m1, kp + static_cast<std::int64_t>(d) * T + 16);
            for (std::int64_t i = 0; i < kRows; ++i) {
              const __m512 qv = _mm512_set1_ps(q[i][d]);
              acc[i][0] = _mm512_fmadd_ps(qv, k0, acc[i][0]);
              acc[i][1] = _mm512_fmadd_ps(qv, k1, acc[i][1]);
            }
          }
          const __m512 vs = _mm512_set1_ps(scale);
          for (std::int64_t i = 0; i < kRows; ++i) {
            _mm512_storeu_ps(sc.data() + i * width + j, _mm512_mul_ps(acc[i][0], vs));
            _mm512_storeu_ps(sc.data() + i * width + j + 16, _mm512_mul_ps(acc[i][1], vs));
          }
        }
        // Causal softmax per row; probabilities beyond a row's keys are 0.
        for (std::int64_t i = 0; i < nr; ++i) {
          float* row = sc.data() + i * width;
          const std::int64_t n = r + i - tk.s0 + 1;
          __m512 mx = _mm512_set1_ps(-INFINITY);
          std::int64_t j = 0;
          for (; j + 16 <= n; j += 16) mx = _mm512_max_ps(mx, _mm512_loadu_ps(row + j));
          if (j < n) {
            const auto m = cpu::lane_mask(n - j);
            mx = _mm512_mask_max_ps(mx, m, mx, _mm512_maskz_loadu_ps(m, row + j));
          }
          const __m512 vmax = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
          __m512 sum = _mm512_setzero_ps();
          for (j = 0; j < n_keys; j += 16) {
            const std::int64_t left = n - j;
            const __mmask16 m = cpu::lane_mask(left);
            const __m512 e = _mm512_maskz_mov_ps(m, cpu::v_expf(_mm512_sub_ps(_mm512_loadu_ps(row + j), vmax)));
            _mm512_storeu_ps(row + j, e);
            sum = _mm512_add_ps(sum, e);
          }
          const float inv = 1.0f / _mm512_reduce_add_ps(sum);
          for (j = 0; j < n_keys; j += 16) {
            _mm512_storeu_ps(row + j, _mm512_mul_ps(_mm512_loadu_ps(row + j), _mm512_set1_ps(inv)));
          }
        }
        // Output: P V, half a head (64 dims) at a time.
        for (int c0 = 0; c0 < nv; c0 += 4) {
          __m512 acc[kRows][4];
          for (auto& a : acc) a[0] = a[1] = a[2] = a[3] = _mm512_setzero_ps();
          for (std::int64_t j = 0; j < n_keys; ++j) {
            const float* vj = vb + (tk.s0 + j) * KS + 16 * c0;
            __m512 vv[4];
            for (int c = 0; c < 4; ++c) vv[c] = c0 + c < nv ? _mm512_loadu_ps(vj + 16 * c) : _mm512_setzero_ps();
            for (std::int64_t i = 0; i < kRows; ++i) {
              const __m512 p = _mm512_set1_ps(sc[static_cast<std::size_t>(i * width + j)]);
              for (int c = 0; c < 4; ++c) acc[i][c] = _mm512_fmadd_ps(p, vv[c], acc[i][c]);
            }
          }
          for (std::int64_t i = 0; i < nr; ++i) {
            float* o = buf.att.data() + (r + i) * QS + static_cast<std::int64_t>(tk.head) * D + 16 * c0;
            for (int c = 0; c < 4 && c0 + c < nv; ++c) _mm512_storeu_ps(o + 16 * c, acc[i][c]);
          }
        }
      }
    }
  });
}

void Model::Impl::forward(std::span<const std::vector<tok::Token>> seqs,
                          std::vector<std::vector<float>>& out) {
  const int E = cfg.n_embd;
  const int D = cfg.head_dim;
  const int half = D / 2;
  const std::int64_t QS = static_cast<std::int64_t>(cfg.n_head) * D;
  const std::int64_t KS = static_cast<std::int64_t>(cfg.n_head_kv) * D;
  const std::int64_t F = cfg.n_ff;

  std::vector<std::int64_t> start{0};
  std::int64_t max_len = 0;
  for (const auto& s : seqs) {
    if (s.empty()) throw Qwen3Error("empty sequence");
    if (static_cast<std::int64_t>(s.size()) > cfg.n_ctx_train) {
      throw Qwen3Error("sequence of " + std::to_string(s.size()) + " tokens exceeds the context of " +
                       std::to_string(cfg.n_ctx_train));
    }
    start.push_back(start.back() + static_cast<std::int64_t>(s.size()));
    max_len = std::max<std::int64_t>(max_len, static_cast<std::int64_t>(s.size()));
  }
  const std::int64_t T = start.back();
  buf.resize(T, cfg);
  rope_table(max_len);
  const auto n_vocab = tok_embd.n_out;

  // Token embeddings.
  {
    std::vector<std::pair<std::int64_t, tok::Token>> rows;
    rows.reserve(static_cast<std::size_t>(T));
    for (std::size_t s = 0; s < seqs.size(); ++s) {
      for (std::size_t i = 0; i < seqs[s].size(); ++i) {
        const tok::Token id = seqs[s][i];
        if (id < 0 || id >= n_vocab) throw Qwen3Error("token id out of range: " + std::to_string(id));
        rows.emplace_back(start[s] + static_cast<std::int64_t>(i), id);
      }
    }
    pool->parallel_for(T, 16, [&](std::int64_t a, std::int64_t b, int) {
      for (std::int64_t r = a; r < b; ++r) {
        const auto& [t, id] = rows[static_cast<std::size_t>(r)];
        cpu::dequantize_row(tok_embd.type, tok_embd.row(id), buf.x.data() + t * E, E);
      }
    });
  }

  auto norm_rows = [&](const float* src, const float* w, float* dst) {
    pool->parallel_for(T, 32, [&](std::int64_t a, std::int64_t b, int) {
      for (std::int64_t t = a; t < b; ++t) cpu::rms_norm(src + t * E, w, dst + t * E, E, cfg.rms_eps);
    });
  };

  for (const Layer& L : layers) {
    // Attention block.
    norm_rows(buf.x.data(), L.attn_norm, buf.h.data());
    buf.qa.quantize(*pool, buf.h.data(), T, E, E);
    cpu::gemm_q8(*pool, L.wq, buf.qa, buf.q.data(), QS);
    cpu::gemm_q8(*pool, L.wk, buf.qa, buf.k.data(), KS);
    cpu::gemm_q8(*pool, L.wv, buf.qa, buf.v.data(), KS);
    // Per-head Q/K norm, then NEOX RoPE at each token's position.
    pool->parallel_for(T, 16, [&](std::int64_t a, std::int64_t b, int) {
      float tmp[256];
      for (std::int64_t t = a; t < b; ++t) {
        const auto it = std::upper_bound(start.begin(), start.end(), t);
        const std::int64_t pos = t - *(it - 1);
        const float* cs = rope_cos.data() + pos * half;
        const float* sn = rope_sin.data() + pos * half;
        auto rope_head = [&](float* x, const float* w) {
          cpu::rms_norm(x, w, tmp, D, cfg.rms_eps);
          for (int i = 0; i < half; ++i) {
            const float x0 = tmp[i];
            const float x1 = tmp[i + half];
            x[i] = x0 * cs[i] - x1 * sn[i];
            x[i + half] = x0 * sn[i] + x1 * cs[i];
          }
        };
        for (int hd = 0; hd < cfg.n_head; ++hd) rope_head(buf.q.data() + t * QS + hd * D, L.q_norm);
        for (int hd = 0; hd < cfg.n_head_kv; ++hd) rope_head(buf.k.data() + t * KS + hd * D, L.k_norm);
      }
    });
    attention(start, T);
    buf.qa.quantize(*pool, buf.att.data(), T, QS, QS);
    cpu::gemm_q8(*pool, L.wo, buf.qa, buf.o.data(), E);
    pool->parallel_for(T * E, 1 << 14, [&](std::int64_t a, std::int64_t b, int) {
      for (std::int64_t i = a; i < b; ++i) buf.x[static_cast<std::size_t>(i)] += buf.o[static_cast<std::size_t>(i)];
    });

    // Feed-forward block.
    norm_rows(buf.x.data(), L.ffn_norm, buf.h.data());
    buf.qa.quantize(*pool, buf.h.data(), T, E, E);
    cpu::gemm_q8(*pool, L.gate, buf.qa, buf.g.data(), F);
    cpu::gemm_q8(*pool, L.up, buf.qa, buf.u.data(), F);
    pool->parallel_for(T * F / 16, 1 << 10, [&](std::int64_t a, std::int64_t b, int) {
      for (std::int64_t i = a; i < b; ++i) {
        float* g = buf.g.data() + 16 * i;
        const float* u = buf.u.data() + 16 * i;
        _mm512_storeu_ps(g, _mm512_mul_ps(cpu::v_silu(_mm512_loadu_ps(g)), _mm512_loadu_ps(u)));
      }
    });
    buf.qa.quantize(*pool, buf.g.data(), T, F, F);
    cpu::gemm_q8(*pool, L.down, buf.qa, buf.o.data(), E);
    pool->parallel_for(T * E, 1 << 14, [&](std::int64_t a, std::int64_t b, int) {
      for (std::int64_t i = a; i < b; ++i) buf.x[static_cast<std::size_t>(i)] += buf.o[static_cast<std::size_t>(i)];
    });
  }

  for (std::size_t s = 0; s < seqs.size(); ++s) {
    std::vector<float> h(static_cast<std::size_t>(E));
    cpu::rms_norm(buf.x.data() + (start[s + 1] - 1) * E, output_norm, h.data(), E, cfg.rms_eps);
    out.push_back(std::move(h));
  }
}

std::vector<std::vector<float>> Model::last_hidden(std::span<const std::vector<tok::Token>> seqs) {
  std::vector<std::vector<float>> out;
  out.reserve(seqs.size());
  std::size_t i = 0;
  while (i < seqs.size()) {
    std::size_t j = i;
    std::int64_t n = 0;
    while (j < seqs.size() &&
           (j == i || n + static_cast<std::int64_t>(seqs[j].size()) <= impl_->opt.max_batch_tokens)) {
      n += static_cast<std::int64_t>(seqs[j].size());
      ++j;
    }
    impl_->forward(seqs.subspan(i, j - i), out);
    i = j;
  }
  return out;
}

std::vector<std::vector<float>> Model::run(std::span<const std::vector<tok::Token>> seqs) {
  auto out = last_hidden(seqs);
  const auto& c = impl_->cfg;
  for (auto& h : out) {
    if (c.pooling == Pooling::kLast) {
      // common_embd_normalize, Euclidean.
      double sum = 0.0;
      for (float v : h) sum += static_cast<double>(v) * v;
      const float scale = sum > 0.0 ? static_cast<float>(1.0 / std::sqrt(sum)) : 0.0f;
      for (float& v : h) v *= scale;
    } else {
      std::vector<float> logits(static_cast<std::size_t>(c.n_cls_out));
      cpu::matmul_serial(impl_->cls_out, h.data(), 1, c.n_embd, logits.data(), c.n_cls_out);
      cpu::softmax(logits.data(), c.n_cls_out);
      h = std::move(logits);
    }
  }
  return out;
}

std::vector<std::vector<float>> Model::embed(std::span<const std::string> texts) {
  if (impl_->cfg.pooling != Pooling::kLast) throw Qwen3Error("not an embedding model");
  std::vector<std::vector<tok::Token>> seqs;
  seqs.reserve(texts.size());
  for (const auto& t : texts) seqs.push_back(embed_tokens(t));
  return run(seqs);
}

std::vector<float> Model::rerank(std::string_view query, std::span<const std::string> documents) {
  std::vector<std::vector<tok::Token>> seqs;
  seqs.reserve(documents.size());
  for (const auto& d : documents) seqs.push_back(rerank_tokens(query, d));
  const auto probs = run(seqs);
  std::vector<float> scores;
  scores.reserve(probs.size());
  for (const auto& p : probs) scores.push_back(p[0]);
  return scores;
}

}  // namespace doli::graph::qwen3
