#pragma once

// Draft-and-verify generation loop (spec 5.7).
//
// One round, from `last` (the newest token, sampled but not yet run):
//   1. the drafter proposes d1..dn after `last`;
//   2. the target verifies [last, d1..dn] in one forward pass;
//   3. tokens are picked from the verified rows in order: while the pick
//      equals the draft the draft is accepted; the first pick that differs
//      (or the pick after the last draft) ends the round as the new `last`;
//   4. the target keeps `last` and the accepted drafts (commit), and their
//      features go to the drafter.
// The picks are exactly the tokens plain decoding would pick from the same
// rows, so the output does not depend on the drafter, only the speed does.
//
// Draft length (adaptive): each verified token costs the target close to a
// full set of extra expert reads (8 of 128 experts per evaluation, little
// overlap between neighbouring tokens), so long drafts rarely pay. The loop
// keeps the measured wall time of a round for every draft length n (n = 0
// is a plain single-token step) and the acceptance rate of each draft
// position given the earlier ones, and drafts the n with the most expected
// tokens per millisecond:
//   E(n) = 1 + sum_{k<=n} prod_{j<=k} p_j,   n* = argmax E(n) / cost(n).
// Choosing n = 0 is the auto-disable of spec 5.7. Every explore_every rounds
// a neighbour of n* is tried so the estimates stay current.

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "graph/decode_session.h"
#include "mtp/drafter.h"

namespace doli::mtp {

inline constexpr int kMaxDraft = 7;

struct SpecOptions {
  int n_max = kMaxDraft;   // longest draft (<= block_size - 1)
  int fixed = -1;          // >= 0: always draft this many (0: never), no adaptation
  int top_k = 8;           // candidates per verified row passed to `pick`
  int explore_every = 16;  // rounds between tries of a neighbouring length
};

struct SpecStats {
  std::int64_t rounds = 0;                       // calls of next()
  std::int64_t spec_rounds = 0;                  // rounds that drafted
  std::int64_t drafted = 0;                      // draft tokens proposed
  std::int64_t accepted = 0;                     // draft tokens accepted
  std::int64_t emitted = 0;                      // tokens returned
  int last_n = 0;                                // draft length of the last round
  std::array<double, kMaxDraft + 1> cost_ms{};   // per draft length (0: plain step)
  std::array<double, kMaxDraft + 1> p_accept{};  // [k]: position k accepted given k-1 were
  double draft_ms = 0, verify_ms = 0;            // speculative rounds (exponential averages)

  double acceptance() const {
    return drafted ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
  }
  // Expected tokens of a round drafting n (from p_accept).
  double expected_tokens(int n) const;
  // Estimated speed-up of drafting n over plain steps (0 if unmeasured).
  double speedup(int n) const;
};

class Speculator {
 public:
  // Picks the next token from the target's top-k of one position.
  using Pick = std::function<std::int32_t(const graph::TopK&)>;
  // Whether a picked token ends the run (stop token, length, cancellation).
  // A round stops picking after it and keeps no draft beyond it, so the
  // session then holds exactly the tokens before the final one.
  using Final = std::function<bool(std::int32_t)>;

  // Installs the feature sink on the session (works with any backend whose
  // drafter runs on the head device); the session must have been
  // built with the drafter's feature visits and verify_max >= n_max + 1.
  // Without a drafter every round is a plain step (replay still works).
  Speculator(graph::DecodeSession& session, Drafter* drafter, SpecOptions options);
  ~Speculator();
  Speculator(const Speculator&) = delete;
  Speculator& operator=(const Speculator&) = delete;

  // Runs the prompt through the target (and its features into the drafter).
  void prefill(const std::vector<std::int32_t>& prompt);

  // Emits at least one token after `last` (which must not have been run
  // yet); the last returned token is the new `last`.
  std::vector<std::int32_t> next(std::int32_t last, const Pick& pick, const Final& final = {});

  // The round next() just ran (for run records and telemetry).
  struct Round {
    std::vector<std::int32_t> draft;  // empty: a plain step
    int accepted = 0;
    std::vector<std::int32_t> out;
    double draft_ms = 0, verify_ms = 0, pick_ms = 0, total_ms = 0;
  };
  const Round& last_round() const noexcept { return round_; }

  // Replay: runs one recorded round with the given draft tokens (empty: a
  // plain step) instead of asking the drafter. Same forward-pass shapes, so
  // the same picks.
  std::vector<std::int32_t> replay(std::int32_t last, const Pick& pick,
                                   const std::vector<std::int32_t>& draft, const Final& final = {});

  // Starts a new sequence. Cost estimates carry over; acceptance restarts.
  void reset();
  const SpecStats& stats() const noexcept { return stats_; }
  // The draft length with the best measured rate (0: plain steps).
  int best_length() const;

 private:
  std::vector<std::int32_t> round(std::int32_t last, const Pick& pick, const Final& final,
                                  int n_draft, const std::vector<std::int32_t>* given = nullptr);
  std::vector<std::int32_t> plain(std::int32_t last, const Pick& pick);
  int choose(int room);

  graph::DecodeSession& s_;
  Drafter* d_;
  SpecOptions opt_;
  SpecStats stats_;
  Round round_;
  // Decayed acceptance counts per draft position (1-based).
  std::array<double, kMaxDraft + 1> tried_{}, ok_{};
};

}  // namespace doli::mtp
