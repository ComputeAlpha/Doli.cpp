#include "graph/inkling2_loop/cuda_model.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>

#include "backend/cuda/cuda_check.h"

namespace doli::inkling {

namespace {

using cuda::Arena;

// Two passes over the same binding code: the first measures, the second
// allocates from the arenas and copies.
class Uploader {
 public:
  bool commit = false;
  std::size_t dev_size = 0, host_size = 0;
  Arena dev, host;

  const void* place(const void* src, std::size_t bytes, bool on_host) {
    if (!src) return nullptr;
    if (!commit) {
      (on_host ? host_size : dev_size) += Arena::round_up(bytes);
      return nullptr;
    }
    void* dst = on_host ? host.alloc(bytes) : dev.alloc(bytes);
    if (on_host) {
      std::memcpy(dst, src, bytes);
    } else {
      DOLI_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    }
    return dst;
  }

  cuda::Weight weight(const cpu::Weight& w, std::int64_t n_stack = 1, bool on_host = false) {
    cuda::Weight d;
    if (!w.data) return d;
    d.type = w.type;
    d.n_in = w.n_in;
    d.n_out = w.n_out;
    d.row_stride = w.row_stride;
    d.expert_stride = static_cast<std::size_t>(w.n_out) * w.row_stride;
    d.data = place(w.data, static_cast<std::size_t>(n_stack) * d.expert_stride, on_host);
    if (!cuda::supports(w.type)) {
      throw ModelError("CUDA backend cannot read weight type " +
                       std::string(gguf::type_traits(w.type).name));
    }
    return d;
  }

  const float* f32(const float* p, std::int64_t n, bool on_host = false) {
    return static_cast<const float*>(
        place(p, static_cast<std::size_t>(n) * sizeof(float), on_host));
  }
};

struct Selection {
  std::set<int> layers;  // resident on the device
  std::set<int> host;    // experts in host memory
  bool head = true;
};

void bind_weights(const Model& m, const Selection& sel, Uploader& u, CudaBindings& out) {
  const auto& hp = m.hp;
  const std::int64_t E = hp.n_embd, H = hp.n_head, D = hp.head_dim, Hkv = hp.n_embd_kv();
  const std::int64_t K = hp.n_conv, NE = hp.n_expert;
  const auto& host_layers = sel.host;

  out.output = {};
  out.output_norm = out.output_res_query = nullptr;
  if (sel.head) {
    out.output = u.weight(m.output);
    out.output_norm = u.f32(m.output_norm, E);
    out.output_res_query = u.f32(m.output_res_query, E);
  }

  out.layers.assign(m.layers.size(), {});
  for (std::size_t il = 0; il < m.layers.size(); ++il) {
    if (!sel.layers.count(static_cast<int>(il))) continue;
    const auto& L = m.layers[il];
    auto& C = out.layers[il];
    C.present = true;
    const bool on_host = host_layers.count(static_cast<int>(il)) > 0;
    const std::int64_t extent = L.is_swa ? hp.n_swa : hp.rel_extent;
    C.is_swa = L.is_swa;
    C.experts_on_host = on_host;
    C.wq = u.weight(L.wq);
    C.wk = u.weight(L.wk);
    C.wv = u.weight(L.wv);
    C.wo = u.weight(L.wo);
    C.w_gate = u.weight(L.w_gate);
    C.w_rel = u.weight(L.w_rel);
    C.w_sink = u.weight(L.w_sink);
    C.w_k_conv_proj = u.weight(L.w_k_conv_proj);
    C.w_v_conv_proj = u.weight(L.w_v_conv_proj);
    C.q_clip = u.f32(L.q_clip, H * D);
    C.rel_bias = u.f32(L.rel_bias, extent * hp.n_rel);
    C.rel_clip = u.f32(L.rel_clip, H * hp.n_rel);
    C.k_conv = u.f32(L.k_conv, Hkv * K);
    C.v_conv = u.f32(L.v_conv, Hkv * K);
    C.attn_post_conv = u.f32(L.attn_post_conv, E * K);
    C.ffn_post_conv = u.f32(L.ffn_post_conv, E * K);
    C.attn_norm = u.f32(L.attn_norm, E);
    C.q_inp_norm = u.f32(L.q_inp_norm, E);
    C.k_inp_norm = u.f32(L.k_inp_norm, E);
    C.v_inp_norm = u.f32(L.v_inp_norm, E);
    C.attn_res_n_q = L.attn_res_n_q;
    C.attn_res_query = u.f32(L.attn_res_query, L.attn_res_n_q * E);
    C.ffn_res_query = u.f32(L.ffn_res_query, E);
    C.ffn_norm = u.f32(L.ffn_norm, E);
    C.router = u.weight(L.router);
    C.expert_bias = u.f32(L.expert_bias, NE);
    C.gate_up_exps = u.weight(L.gate_up_exps, NE, on_host);
    C.down_exps = u.weight(L.down_exps, NE, on_host);
    C.gate_up_scale = u.f32(L.gate_up_scale, NE);
    C.down_scale = u.f32(L.down_scale, NE);
  }

  out.loop.assign(m.loop.size(), {});
  for (std::size_t i = 0; i < m.loop.size(); ++i) {
    if (!sel.layers.count(hp.loop_start + static_cast<int>(i))) continue;
    const auto& lw = m.loop[i];
    auto& C = out.loop[i];
    C.msg_query = u.f32(lw.msg_query, 4 * E);
    for (std::size_t c = 0; c < 4; ++c) {
      C.ctrl_down[c] = u.weight(lw.ctrl_down[c]);
      C.ctrl_gain[c] = u.weight(lw.ctrl_gain[c]);
      C.ctrl_forget[c] = u.weight(lw.ctrl_forget[c]);
    }
  }
}

std::set<int> as_set(const Model& m, const std::vector<int>& layers) {
  std::set<int> s;
  for (int l : layers) {
    if (l < 0 || l >= m.hp.n_layer) throw std::out_of_range("layer " + std::to_string(l));
    s.insert(l);
  }
  return s;
}

Selection make_selection(const Model& m, const WeightSelection& w) {
  Selection s;
  if (w.layers.empty()) {
    for (int l = 0; l < m.hp.n_layer; ++l) s.layers.insert(l);
  } else {
    s.layers = as_set(m, w.layers);
  }
  s.host = as_set(m, w.host_expert_layers);
  s.head = w.head;
  return s;
}

}  // namespace

std::vector<std::size_t> CudaModel::expert_bytes(const Model& m) {
  std::vector<std::size_t> out;
  for (const auto& L : m.layers) {
    const auto n = static_cast<std::size_t>(m.hp.n_expert);
    out.push_back(n * static_cast<std::size_t>(L.gate_up_exps.n_out) * L.gate_up_exps.row_stride +
                  n * static_cast<std::size_t>(L.down_exps.n_out) * L.down_exps.row_stride);
  }
  return out;
}

std::size_t CudaModel::device_bytes_for(const Model& m,
                                        const std::vector<int>& host_expert_layers) {
  WeightSelection w;
  w.host_expert_layers = host_expert_layers;
  return device_bytes_for(m, w);
}

std::size_t CudaModel::device_bytes_for(const Model& m, const WeightSelection& sel) {
  Uploader u;
  CudaBindings b;
  bind_weights(m, make_selection(m, sel), u, b);
  return u.dev_size;
}

std::size_t CudaModel::host_bytes_for(const Model& m, const WeightSelection& sel) {
  Uploader u;
  CudaBindings b;
  bind_weights(m, make_selection(m, sel), u, b);
  return u.host_size;
}

std::vector<int> CudaModel::choose_host_experts(const Model& m, std::size_t budget) {
  return choose_host_experts(m, budget, {});
}

std::vector<int> CudaModel::choose_host_experts(const Model& m, std::size_t budget,
                                                const std::vector<int>& first) {
  const auto& hp = m.hp;
  std::vector<int> order = first;
  auto add = [&](int l) {
    if (std::find(order.begin(), order.end(), l) == order.end()) order.push_back(l);
  };
  for (int l = hp.n_layer - 1; l >= hp.loop_end; --l) add(l);
  for (int l = 0; l < hp.loop_start; ++l) add(l);
  for (int l = hp.loop_end - 1; l >= hp.loop_start; --l) add(l);
  std::vector<int> chosen;
  while (device_bytes_for(m, chosen) > budget) {
    if (chosen.size() == order.size()) {
      throw ModelError("model does not fit: non-expert weights alone exceed the device budget");
    }
    chosen.push_back(order[chosen.size()]);
  }
  return chosen;
}

CudaModel::CudaModel(const Model& host_model, Options options)
    : host(host_model), device(options.device) {
  WeightSelection ws;
  ws.layers = options.layers;
  ws.head = options.head;
  ws.host_expert_layers = options.host_expert_layers;
  const Selection sel = make_selection(host, ws);
  Uploader u;
  bind_weights(host, sel, u, *this);
  dev_ = cuda::DeviceBuffer(device, u.dev_size);
  if (u.host_size) pinned_ = cuda::PinnedBuffer(u.host_size);
  u.commit = true;
  u.dev = Arena(dev_.data(), dev_.size());
  u.host = Arena(pinned_.data(), pinned_.size());
  cuda::DeviceGuard g(device);
  bind_weights(host, sel, u, *this);
  device_bytes = u.dev_size;
  host_bytes = u.host_size;
}

}  // namespace doli::inkling
