#pragma once

// Qwen4 vision tower (projector qwen3vl_merger) on one CUDA device: the
// encoder blocks, post-LN and the merger MLP of engine/vision's CPU path
// (vision.h), from the patch matrix on. Preprocessing (resize, patch
// extraction) stays on the CPU.
//
// Weights stay in pinned host memory (about 0.9 GB, packed per block at
// construction) and are streamed through a two-slot device buffer, one
// chunk (an encoder block, about 31 MB) ahead of the compute, so the device
// holds no weights between calls. encode() allocates its workspace (the
// slots and the activations, device_bytes()) and frees it before returning.
//
// Arithmetic: FP32 activations against the F16 weights on the tensor cores.
// Each FP32 activation is split into a high and a low FP16 part (together
// about 22 significant bits), both multiplied with the (exact) FP16 weight;
// each K block of 32 goes into a fresh accumulator that is added to the
// running FP32 total in IEEE f32. The low-part products are 2^-11 of the
// result: on sm_80+ they accumulate in FP16 within the K block (half the
// MMA cost on GA102), on sm_70 in FP32. Attention is flash-style (64-key
// tiles, online softmax, no score matrix): Q and P split the same way, K and
// V rounded to FP16 as in llama.cpp's (and the CPU path's) flash attention.
// A value that FP16 cannot hold (|x| > 65504) where an activation is split
// raises VisionOverflow; the caller then uses the CPU encoder.
//
// Device memory per encode: two weight slots (2 x 31 MB) plus activations,
// about 250 MB at the default cap of 2116 merged tokens (device_bytes()).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace doli::cuda {

class VisionOverflow : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Host pointers into the mmproj (ggml layout: matrix row r is output r, its
// n_in values contiguous). Only read by the constructor.
struct QwenVisionWeights {
  int n_layer = 0, n_embd = 0, n_head = 0, head_dim = 0, n_ff = 0, patch = 0, pos_side = 0;
  int n_mm = 0, n_out = 0;  // merger widths: n_embd * 4 and the LM's
  float eps = 1e-6f, rope_theta = 1e4f;
  const std::uint16_t *patch_w0 = nullptr, *patch_w1 = nullptr;  // F16 [n_embd][3 * patch^2]
  const float* patch_b = nullptr;                                // [n_embd]
  const float* pos = nullptr;                                    // [pos_side^2][n_embd]
  struct Layer {
    const float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;
    const std::uint16_t *qkv_w = nullptr, *o_w = nullptr, *up_w = nullptr, *down_w = nullptr;  // F16
    const float *qkv_b = nullptr, *o_b = nullptr, *up_b = nullptr, *down_b = nullptr;
  };
  std::vector<Layer> layers;
  const float *post_w = nullptr, *post_b = nullptr;
  const std::uint16_t *mm0_w = nullptr, *mm2_w = nullptr;  // F16 [n_mm][n_mm], [n_out][n_mm]
  const float *mm0_b = nullptr, *mm2_b = nullptr;
  const float* gelu_table = nullptr;  // [65536]: ggml's FP16 GELU table by FP16 bit pattern
};

class QwenVisionTower {
 public:
  // Packs the weights into pinned host memory and creates the streams on
  // `device`. Throws CudaError (or std::invalid_argument for a shape this
  // path does not handle: head_dim 72, merge 2, widths multiple of 64).
  QwenVisionTower(int device, const QwenVisionWeights& w);
  ~QwenVisionTower();
  QwenVisionTower(const QwenVisionTower&) = delete;
  QwenVisionTower& operator=(const QwenVisionTower&) = delete;

  int device() const noexcept;
  // patches: [4 * grid_w * grid_h][3 * patch^2] FP16 bit patterns in merge
  // order (each 2x2 group contiguous, dx fastest, groups row-major over the
  // merged grid). out: [grid_w * grid_h][n_out]. Blocks until done; keeps
  // the caller's current device. Throws CudaError (e.g. out of memory) or
  // VisionOverflow.
  void encode(const std::uint16_t* patches, int grid_w, int grid_h, float* out);
  // Device bytes encode() allocates for an image of n_patches patches.
  std::size_t device_bytes(std::int64_t n_patches) const;
  // Wall time of the last encode() in ms (upload, compute, download).
  double last_ms() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::cuda
