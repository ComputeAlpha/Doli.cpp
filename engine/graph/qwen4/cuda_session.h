#pragma once

// Qwen4-35B-A3B on one CUDA device (spec qwen4 14, Q2): the reduced
// configuration. Every tensor is copied to device memory except
//   - the expert tensors of the layers in host_expert_layers, which go to
//     mapped pinned host memory (tier T2) and are read by the kernels across
//     PCIe, so the model runs on a single 12 GB card;
//   - the token embedding and n-gram tables, which stay in the host mmap and
//     are gathered on the CPU (a handful of rows per token).
// Activations f32, K/V and indexer keys FP16, recurrent state f32: the CPU
// reference's precisions (cpu_session.h), which it is checked against.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backend/cuda/buffer.h"
#include "backend/cuda/kernels.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/model.h"
#include "graph/session.h"

namespace doli::qwen4 {

struct CudaLayer {
  bool recurrent = true;
  bool experts_on_host = false;
  const float* hc_attn_norm = nullptr;
  const float* hc_ffn_norm = nullptr;
  cuda::Weight hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up;
  // GDN
  cuda::Weight qkv_gate, ssm_beta_alpha, ssm_out;
  const float* ssm_conv1d = nullptr;
  const float* ssm_dt_bias = nullptr;
  const float* ssm_a = nullptr;
  const float* ssm_norm = nullptr;
  // QSA
  cuda::Weight wq, wk, wv, wo, idx_q, idx_k;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* idx_q_norm = nullptr;
  const float* idx_k_norm = nullptr;
  // N-gram path (ple_layer only)
  cuda::Weight ple_key, ple_value;
  const float* ple_norm_key = nullptr;
  const float* ple_norm_query = nullptr;
  const float* ple_norm_conv = nullptr;
  const float* ple_conv1d = nullptr;
  // MoE; gate_inp_shexp as a one-row F32 matrix
  cuda::Weight gate_inp, gate_exps, up_exps, down_exps;
  cuda::Weight gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
};

class CudaModel {
 public:
  struct Options {
    int device = 0;
    std::vector<int> host_expert_layers;  // layers whose experts stay in host memory
    // Prefill GEMMs take the activations at about f32 precision
    // (cuda::Weight::split_x). Off: rounded to FP16, as for Inkling.
    bool split_activations = true;
  };
  // Copies the weights. `host` (and its GGUF file) must outlive this object.
  CudaModel(const Model& host, Options options);

  // Bytes of one layer's expert tensors.
  static std::size_t expert_bytes(const Model& m, int layer);
  // Bytes of everything placed on the device apart from experts.
  static std::size_t fixed_bytes(const Model& m);
  // Layers whose experts go to host memory so the device part fits in
  // `budget` bytes: the last layers first (all layers cost the same).
  static std::vector<int> choose_host_experts(const Model& m, std::size_t budget);

  const Model& host;
  int device = 0;
  std::vector<CudaLayer> layers;
  const float* out_hc_norm = nullptr;
  cuda::Weight out_hc_down, out_hc_up, output;
  std::vector<int> host_expert_layers;
  bool split_activations = true;
  std::size_t device_bytes = 0;
  std::size_t host_bytes = 0;

 private:
  cuda::DeviceBuffer dev_;
  cuda::PinnedBuffer pinned_;
};

class CudaSession final : public graph::Session {
 public:
  struct Options {
    std::int64_t max_ctx = 8192;  // K/V cache length
    int ubatch = 512;             // tokens per forward chunk
  };
  // Same stages as CpuSession::Trace (data copied to the host and, for
  // "l_out", back after the hook).
  using Trace = CpuSession::Trace;

  CudaSession(const CudaModel& model, Options options);
  ~CudaSession() override;

  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;
  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }

  void set_trace(Trace t) { trace_ = std::move(t); }

  // Device bytes a session with these options allocates (state and scratch).
  static std::size_t device_reserve(const HParams& hp, const Options& options);

 protected:
  std::int64_t n_embd_rows() const noexcept override { return model_.host.hp.n_embd; }

 private:
  struct Impl;
  enum class Rows { kNone, kLast, kAll };
  std::vector<float> forward(std::span<const std::int32_t> tokens, std::int64_t first, Rows rows);

  const CudaModel& model_;
  Options opt_;
  std::int64_t n_past_ = 0;
  Trace trace_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::qwen4
