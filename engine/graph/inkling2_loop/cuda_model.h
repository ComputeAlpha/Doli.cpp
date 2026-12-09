#pragma once

// Inkling 2 weights on one CUDA device. Every tensor is copied to device
// memory except the expert tensors of the layers listed in
// host_expert_layers, which go to mapped pinned host memory (tier T2) and are
// read by the kernels across PCIe. That is how the full model runs on a
// single 12 GB card ("reduced configuration", plan M1.2). The token embedding
// table stays in host RAM (the mmap) and is gathered on the CPU.

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "backend/cuda/buffer.h"
#include "backend/cuda/kernels.h"
#include "graph/inkling2_loop/model.h"

namespace doli::inkling {

struct CudaLayer {
  bool present = false;  // uploaded to this device (see CudaModel::Options::layers)
  bool is_swa = true;
  bool experts_on_host = false;
  cuda::Weight wq, wk, wv, wo, w_gate, w_rel, w_sink, w_k_conv_proj, w_v_conv_proj;
  const float* q_clip = nullptr;
  const float* rel_bias = nullptr;
  const float* rel_clip = nullptr;
  const float* k_conv = nullptr;
  const float* v_conv = nullptr;
  const float* attn_post_conv = nullptr;
  const float* ffn_post_conv = nullptr;
  const float* attn_norm = nullptr;
  const float* q_inp_norm = nullptr;
  const float* k_inp_norm = nullptr;
  const float* v_inp_norm = nullptr;
  const float* attn_res_query = nullptr;
  int attn_res_n_q = 0;
  const float* ffn_res_query = nullptr;
  const float* ffn_norm = nullptr;
  cuda::Weight router;
  const float* expert_bias = nullptr;
  cuda::Weight gate_up_exps, down_exps;
  const float* gate_up_scale = nullptr;
  const float* down_scale = nullptr;
};

struct CudaLoop {
  const float* msg_query = nullptr;
  std::array<cuda::Weight, 4> ctrl_down, ctrl_gain, ctrl_forget;
};

struct CudaBindings {
  std::vector<CudaLayer> layers;  // indexed by physical layer; absent ones have present == false
  std::vector<CudaLoop> loop;
  cuda::Weight output;  // data == nullptr when the head is not on this device
  const float* output_norm = nullptr;
  const float* output_res_query = nullptr;
};

// Which parts of the model a device holds.
struct WeightSelection {
  std::vector<int> layers;              // physical layers; empty: all
  bool head = true;                     // output norm, depth-mix query and LM head
  std::vector<int> host_expert_layers;  // of those, layers whose experts stay in host RAM
};

class CudaModel : public CudaBindings {
 public:
  struct Options {
    int device = 0;
    std::vector<int> host_expert_layers;  // physical layers whose experts stay in host RAM
    std::vector<int> layers;              // physical layers to upload; empty: all
    bool head = true;                     // upload the output head
  };

  // Copies the weights. `host` (and its GGUF file) must outlive this object.
  CudaModel(const Model& host, Options options);

  // Bytes of expert tensors per physical layer.
  static std::vector<std::size_t> expert_bytes(const Model& m);
  // Bytes this model would place on the device / in host memory.
  static std::size_t device_bytes_for(const Model& m, const std::vector<int>& host_expert_layers);
  static std::size_t device_bytes_for(const Model& m, const WeightSelection& sel);
  static std::size_t host_bytes_for(const Model& m, const WeightSelection& sel);
  // Chooses which layers' experts to keep in host memory so that the device
  // part fits in `budget` bytes. Order: suffix layers, then prefix layers,
  // then core layers (core experts are read three times per token).
  static std::vector<int> choose_host_experts(const Model& m, std::size_t budget);
  // Same, taking layers from `order` first (then the default order).
  static std::vector<int> choose_host_experts(const Model& m, std::size_t budget,
                                              const std::vector<int>& order);

  bool serves(int layer) const { return layers[static_cast<std::size_t>(layer)].present; }
  bool has_head() const { return output.data != nullptr; }

  const Model& host;
  int device = 0;
  std::size_t device_bytes = 0;
  std::size_t host_bytes = 0;

 private:
  cuda::DeviceBuffer dev_;
  cuda::PinnedBuffer pinned_;
};

}  // namespace doli::inkling
