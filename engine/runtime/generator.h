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

// Embedding rows given for prompt positions [pos, pos + rows) (an encoded
// image). The prompt holds placeholder ids there. `key` identifies the
// content (a hash) so prefix reuse only matches the same image.
struct InputImage {
  std::int64_t pos = 0;
  std::int64_t rows = 0;
  const float* embd = nullptr;  // [rows][n_embd]
  std::string key;
};

struct GenerateOptions {
  sampler::Params sampling;
  // Images in the prompt, sorted by position, not overlapping.
  std::vector<InputImage> images;
  int max_tokens = 256;
  std::vector<std::int32_t> stop;  // stop after any of these (included in the output)
  int candidates = 32;             // top-k of each position the sampler sees (<= 32)
  // Prefix reuse (spec 5.8): when the tokens the session holds are a prefix
  // of the new prompt, only the rest is prefilled. A run that reused a
  // prefix replays from a fresh prefill, which is close but not bit-exact;
  // set false for runs that must replay exactly.
  bool reuse_prefix = true;
  // Polled before every pick; true ends the run ("cancelled") at the token
  // being picked, so cancellation takes effect within one token.
  std::function<bool()> cancelled;
  // Constrains picks (grammar for tool calls): given the candidate ids,
  // returns which may be picked. Empty: no constraint.
  std::function<void(std::vector<std::int32_t>& ids, std::vector<float>& logprobs)> constrain;
  // Told about every picked token (after constrain), in order.
  std::function<void(std::int32_t)> accept;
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
  std::string stop_reason;  // "stop", "length", "cancelled", "context"
  double prefill_ms = 0, generate_ms = 0;
  std::int64_t reused = 0;  // prompt tokens taken from the session (not prefilled)
  // Images in the prompt: position, rows and key. A record with images
  // cannot be replayed from the record alone.
  struct Image {
    std::int64_t pos = 0, rows = 0;
    std::string key;
  };
  std::vector<Image> images;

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
  // false stops the run (cancellation; prefer GenerateOptions::cancelled,
  // which stops within the round). Afterwards the session holds the prompt
  // and every output token except the last.
  RunRecord generate(const std::vector<std::int32_t>& prompt, const GenerateOptions& o,
                     const std::function<bool(std::int32_t)>& on_token = {});

  // Re-runs a record (same prefill chunks, same rounds, same draws) and
  // returns the tokens it emits; equal to rec.output when deterministic.
  // after_round runs once each round's forward passes are complete.
  std::vector<std::int32_t> replay(const RunRecord& rec,
                                   const std::function<void()>& after_round = {});

  mtp::Speculator& speculator() noexcept { return spec_; }
  // Tokens the session holds, as far as the generator knows (empty after a
  // reset or when unknown).
  const std::vector<std::int32_t>& resident() const noexcept { return resident_; }
  // Forgets the session's contents (call after the session was rebuilt).
  void forget() noexcept {
    resident_.clear();
    resident_images_.clear();
  }

 private:
  static std::pair<std::vector<std::int32_t>, std::vector<float>> top_candidates(
      const std::vector<float>& logits, int candidates);
  std::int32_t first_token(const std::vector<float>& logits, sampler::Sampler& smp,
                           const std::vector<std::int32_t>& history, int candidates) const;
  void export_frames(const mtp::Speculator::Round& r, std::int64_t round_index);

  inkling::CudaSession& s_;
  mtp::Speculator spec_;
  telemetry::Recorder* rec_;
  std::vector<std::int32_t> resident_;
  std::vector<RunRecord::Image> resident_images_;  // images inside resident_
};

}  // namespace doli::runtime
