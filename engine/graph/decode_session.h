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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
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

  // Rewind points (spec qwen4 8.2). A snapshot holds the sequence state at
  // the session's current position, in host memory; restore() returns the
  // session to that position and drops every later one. Only a session
  // whose state can be saved supports it (Inkling's cannot, main 5.8): the
  // others return null from snapshot(). A snapshot is restored only into the
  // session that took it.
  class Snapshot {
   public:
    virtual ~Snapshot() = default;
    virtual std::int64_t position() const noexcept = 0;
    virtual std::size_t bytes() const noexcept = 0;
  };
  virtual std::unique_ptr<Snapshot> snapshot() { return nullptr; }
  // A parked session (spec qwen4 8.3): a snapshot that also holds every
  // cache row, so it can be restored whatever the session ran since. Null
  // when the session cannot park.
  virtual std::unique_ptr<Snapshot> park() { return nullptr; }
  virtual void restore(const Snapshot& /*s*/) {
    throw std::logic_error("this session cannot restore a snapshot");
  }
  // Whether restore(s) would succeed now: a snapshot (not parked) is
  // refused once the session went back below its position and wrote again.
  virtual bool can_restore(const Snapshot& /*s*/) const { return false; }
};

}  // namespace doli::graph
