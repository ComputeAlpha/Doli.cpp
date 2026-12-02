#pragma once

// Generation loop on the dual-GPU engine: prefill, sampling, speculative
// rounds, stop handling and telemetry export, with a run record that a
// deterministic replay follows (spec 5.9, 6.1 Tier C, 6.2 "Run").
//
// Deterministic mode: kernels are chosen by chunk shape only and use no
// floating-point atomics, so the same chunk shapes give the same results bit
// for bit. A run record stores what fixes the shapes and the random draws:
// the prompt (prefilled in ubatch chunks), the draft tokens of every round
// (each round is one verify chunk of 1 + draft tokens, or a single step), the
// sampler settings and seed, and the number of candidates the sampler sees.
// Replay re-runs exactly that and must emit the same tokens.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "graph/inkling2_loop/cuda_session.h"
#include "mtp/speculative.h"
#include "sampler/sampler.h"
#include "telemetry/recorder.h"

namespace doli::runtime {

struct GenerateOptions {
  sampler::Params sampling;
  int max_tokens = 256;
  std::vector<std::int32_t> stop;  // stop after any of these (included in the output)
  int candidates = 32;             // top-k of each position the sampler sees (<= 32)
};

struct RunRecord {
  int version = 1;
  std::string id;
  std::string engine_build;
  std::string model, drafter;  // file names
  std::string mode, global_kv;
  int ubatch = 0;
  int candidates = 32;
  sampler::Params sampling;
  std::vector<std::int32_t> prompt, output;
  // Per round: the draft tokens it verified (empty: a plain step). The first
  // output token comes from the prompt and has no round.
  std::vector<std::vector<std::int32_t>> rounds;
  std::string stop_reason;  // "stop", "length"
  double prefill_ms = 0, generate_ms = 0;

  std::string to_json() const;
  static RunRecord from_json(std::string_view text);
};

class Generator {
 public:
  // drafter may be null (plain steps). recorder may be null (no telemetry
  // export); with one, the session should have Options::telemetry.
  Generator(inkling::CudaSession& session, mtp::CudaDrafter* drafter, mtp::SpecOptions spec = {},
            telemetry::Recorder* recorder = nullptr);

  // Generates after `prompt`. on_token sees each emitted token; returning
  // false stops the run (cancellation).
  RunRecord generate(const std::vector<std::int32_t>& prompt, const GenerateOptions& o,
                     const std::function<bool(std::int32_t)>& on_token = {});

  // Re-runs a record (same prefill chunks, same rounds, same draws) and
  // returns the tokens it emits; equal to rec.output when deterministic.
  // after_round runs once each round's forward passes are complete.
  std::vector<std::int32_t> replay(const RunRecord& rec,
                                   const std::function<void()>& after_round = {});

  mtp::Speculator& speculator() noexcept { return spec_; }

 private:
  std::int32_t first_token(const std::vector<float>& logits, sampler::Sampler& smp,
                           const std::vector<std::int32_t>& history, int candidates) const;
  void export_frames(const mtp::Speculator::Round& r, std::int64_t round_index);

  inkling::CudaSession& s_;
  mtp::Speculator spec_;
  telemetry::Recorder* rec_;
};

}  // namespace doli::runtime
