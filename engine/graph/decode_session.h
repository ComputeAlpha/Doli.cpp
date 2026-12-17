#pragma once

// What the generation loop (runtime::Generator, mtp::Speculator) needs from
// a session, whatever the model and backend (spec qwen4 5.1): prefill
// through Session::decode, single steps that return only the top-k,
// speculative verify and commit, drafter features and telemetry frames.
//
// The interface is virtual at chunk and step granularity only; nothing per
// layer or per kernel goes through it.
//
// Backends: a CUDA session runs the head on a device and hands features to
// a drafter as device pointers ordered on that device's stream; a CPU
// session reports head_device() == -1 and a null stream, and its features
// (if any) are host pointers.

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "graph/session.h"
#include "telemetry/frame.h"

namespace doli::graph {

// Largest top-k a session must return from step() and verify().
inline constexpr int kMaxTopK = 32;

// The k most likely next tokens with their log-probabilities (softmax over
// the whole vocabulary), highest first.
struct TopK {
  std::vector<std::int32_t> ids;
  std::vector<float> logprobs;
};

class DecodeSession : public Session {
 public:
  // Longest sequence the session holds.
  virtual std::int64_t max_ctx() const noexcept = 0;

  // Generation step: appends one token and returns the top-k (k <= kMaxTopK)
  // of the next-token distribution.
  virtual TopK step(std::int32_t token, int k) = 0;

  // Speculative verification: appends tokens and returns the top-k after
  // each of them. commit(n_keep) then keeps the first n_keep (1..size) and
  // rewinds the rest. Sessions built without verify support throw.
  virtual std::vector<TopK> verify(std::span<const std::int32_t> tokens, int k) = 0;
  virtual void commit(int n_keep) = 0;

  // Drafter link. The sink sees the features of every chunk except verify()
  // chunks: positions p0 .. p0+T-1, on the head device's stream (`stream`;
  // null on the CPU). After verify(), features() holds the verified rows
  // until the next forward pass. Sessions without feature capture never
  // call the sink and return null.
  using FeatureSink =
      std::function<void(std::int64_t p0, std::int64_t T, const float* features, void* stream)>;
  virtual void set_feature_sink(FeatureSink sink) = 0;
  virtual const float* features() const noexcept = 0;
  // Device running the head and sampling (-1: the CPU), and the stream its
  // work is ordered on (opaque; a cudaStream_t for CUDA sessions).
  virtual int head_device() const noexcept = 0;
  virtual void* head_stream_handle() const noexcept = 0;

  // Telemetry frames of the rows of the last single step or verify chunk
  // (after commit(), of the kept rows). Sessions without telemetry return an
  // empty vector.
  virtual const std::vector<telemetry::TokenFrame>& frames() const noexcept = 0;
  virtual void set_telemetry(bool on) = 0;
};

}  // namespace doli::graph
