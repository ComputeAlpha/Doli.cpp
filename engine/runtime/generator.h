#pragma once

// Generation loop over any DecodeSession (GPU or CPU): prefill, sampling, speculative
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

#include "graph/decode_session.h"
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
  int grid_w = 0;  // merged tokens per row, for M-RoPE positions (Qwen4); 0: none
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
  // Prompt positions worth a rewind point (the end of the system prompt and
  // tool list), for sessions that take snapshots.
  std::vector<std::int64_t> snapshot_at;
};

// Rewind points and parked sessions (spec qwen4 8.2, 8.3), used with
// sessions that can save their state (DecodeSession::snapshot, park); with
// others the generator keeps only append-style prefix reuse.
struct SessionCacheOptions {
  int ring = 16;                       // snapshots kept for the resident sequence
  std::int64_t snapshot_every = 8192;  // prompt positions between snapshots in long prefills
  std::size_t park_budget = std::size_t{8} << 30;
  int park_max = 4;
  // The resident sequence is parked when a request keeps less than half of
  // it and it holds at least this many tokens.
  std::int64_t park_min_tokens = 512;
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
  // Where they came from: "" (none), "resident" (appended), "snapshot" (a
  // rewind point), "parked" (a parked sequence).
  std::string reuse_from;
  // Positions where the prefill was cut to take a snapshot; replay cuts at
  // the same places so chunk shapes match.
  std::vector<std::int64_t> prefill_splits;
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
  Generator(graph::DecodeSession& session, mtp::Drafter* drafter, mtp::SpecOptions spec = {},
            telemetry::Recorder* recorder = nullptr, SessionCacheOptions cache = {});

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
  // Forgets the session's contents, rewind points and parked sequences
  // (call after the session was rebuilt).
  void forget() noexcept {
    drop_resident();
    parked_.clear();
  }

  struct CacheStats {
    int snapshots = 0, parked = 0;
    std::size_t snapshot_bytes = 0, parked_bytes = 0;
  };
  CacheStats cache_stats() const;

  // The draft-and-verify loop's measurements (spec qwen4 8.4).
  const mtp::SpecStats& spec_stats() const noexcept { return spec_.stats(); }
  // Whether the drafter pays for its memory: false once enough rounds were
  // measured and plain steps stay the fastest (the engine then reports
  // that the drafter should be off at the next start).
  bool drafter_pays() const { return spec_.stats().rounds < 256 || spec_.best_length() > 0; }

 private:
  static std::pair<std::vector<std::int32_t>, std::vector<float>> top_candidates(
      const std::vector<float>& logits, int candidates);
  std::int32_t first_token(const std::vector<float>& logits, sampler::Sampler& smp,
                           const std::vector<std::int32_t>& history, int candidates) const;
  void export_frames(const mtp::Speculator::Round& r, std::int64_t round_index);

  // A rewind point of the resident sequence, with the top candidates of the
  // next position when the prefill ended there.
  struct Point {
    std::unique_ptr<graph::DecodeSession::Snapshot> snap;
    std::vector<std::int32_t> ids;
    std::vector<float> logprobs;
    std::uint64_t used = 0;
  };
  struct Parked {
    std::vector<std::int32_t> tokens;
    std::vector<RunRecord::Image> images;
    std::unique_ptr<graph::DecodeSession::Snapshot> snap;
    std::uint64_t used = 0;
  };
  void drop_resident() noexcept {
    resident_.clear();
    resident_images_.clear();
    ring_.clear();
  }
  void take_point(std::vector<float>* logits);
  void park_resident();

  graph::DecodeSession& s_;
  mtp::Speculator spec_;
  telemetry::Recorder* rec_;
  SessionCacheOptions cache_;
  std::vector<std::int32_t> resident_;
  std::vector<RunRecord::Image> resident_images_;  // images inside resident_
  std::vector<Point> ring_;
  std::vector<Parked> parked_;
  std::uint64_t clock_ = 0;
  bool snapshots_ = true;  // false once the session returned no snapshot
};

}  // namespace doli::runtime
