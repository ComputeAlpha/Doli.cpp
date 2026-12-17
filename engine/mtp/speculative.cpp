#include "mtp/speculative.h"

#include <algorithm>
#include <chrono>
#include <span>
#include <stdexcept>

namespace doli::mtp {

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void ema(double& v, double x, double a = 0.2) { v = v > 0 ? (1 - a) * v + a * x : x; }

// Acceptance counts forget within a request (about 30 rounds) and start
// from the prior (0.5) for each request; content decides acceptance.
constexpr double kDecay = 0.97;
constexpr int kInitialLengths = 3;  // lengths 0..3 are measured up front

}  // namespace

double SpecStats::expected_tokens(int n) const {
  double e = 1.0, run = 1.0;
  for (int k = 1; k <= n; ++k) {
    run *= p_accept[static_cast<std::size_t>(k)];
    e += run;
  }
  return e;
}

double SpecStats::speedup(int n) const {
  const double c = cost_ms[static_cast<std::size_t>(n)], c0 = cost_ms[0];
  if (c <= 0 || c0 <= 0) return 0.0;
  return expected_tokens(n) / c * c0;
}

Speculator::Speculator(graph::DecodeSession& session, Drafter* drafter, SpecOptions options)
    : s_(session), d_(drafter), opt_(options) {
  if (opt_.n_max < 0 || opt_.n_max > kMaxDraft || opt_.top_k < 1)
    throw std::invalid_argument("speculator options");
  if (d_ && d_->device() != session.head_device())
    throw std::invalid_argument("drafter must run on the target's head device");
  if (d_) {
    s_.set_feature_sink([this](std::int64_t p0, std::int64_t T, const float* f, void* st) {
      d_->inject(p0, T, f, st);
    });
  }
  for (std::size_t k = 0; k < stats_.p_accept.size(); ++k) stats_.p_accept[k] = 0.5;
}

Speculator::~Speculator() {
  if (d_) s_.set_feature_sink({});
}

// A new sequence: cost estimates (properties of the engine) carry over;
// acceptance rates restart from the prior.
void Speculator::reset() {
  s_.reset();
  if (d_) d_->reset();
  tried_.fill(0.0);
  ok_.fill(0.0);
  for (std::size_t k = 0; k < stats_.p_accept.size(); ++k) stats_.p_accept[k] = 0.5;
}

void Speculator::prefill(const std::vector<std::int32_t>& prompt) { s_.decode(prompt); }

int Speculator::best_length() const {
  int best = 0;
  double best_rate = 0;
  for (int n = 0; n <= opt_.n_max; ++n) {
    const double c = stats_.cost_ms[static_cast<std::size_t>(n)];
    if (c <= 0) continue;
    const double rate = stats_.expected_tokens(n) / c;
    if (rate > best_rate) {
      best_rate = rate;
      best = n;
    }
  }
  return best;
}

int Speculator::choose(int room) {
  const int cap = std::max(0, std::min(opt_.n_max, room));
  if (opt_.fixed >= 0) return std::min(opt_.fixed, cap);
  // Measure the short lengths once first; longer ones are reached by
  // exploring next to the best.
  for (int n = 0; n <= std::min(cap, kInitialLengths); ++n) {
    if (stats_.cost_ms[static_cast<std::size_t>(n)] <= 0) return n;
  }
  int best = std::min(best_length(), cap);
  if (opt_.explore_every > 0 && stats_.rounds % opt_.explore_every == opt_.explore_every - 1) {
    const bool up = (stats_.rounds / opt_.explore_every) % 2 == 0;
    best = std::clamp(best + (up ? 1 : -1), 0, cap);
  }
  return best;
}

std::vector<std::int32_t> Speculator::plain(std::int32_t last, const Pick& pick) {
  const auto t0 = Clock::now();
  const auto top = s_.step(last, opt_.top_k);
  const auto t1 = Clock::now();
  const std::int32_t next = pick(top);
  const auto t2 = Clock::now();
  ema(stats_.cost_ms[0], ms_between(t0, t2));
  round_ = {};
  round_.out = {next};
  round_.verify_ms = ms_between(t0, t1);
  round_.pick_ms = ms_between(t1, t2);
  round_.total_ms = ms_between(t0, t2);
  return round_.out;
}

std::vector<std::int32_t> Speculator::round(std::int32_t last, const Pick& pick,
                                            const Final& final, int n_draft,
                                            const std::vector<std::int32_t>* given) {
  const auto t0 = Clock::now();
  const std::int64_t pos0 = s_.n_past();
  const auto draft = given ? *given : d_->draft(last, pos0, n_draft, s_.head_stream_handle());
  const auto t1 = Clock::now();

  std::vector<std::int32_t> block;
  block.reserve(draft.size() + 1);
  block.push_back(last);
  block.insert(block.end(), draft.begin(), draft.end());
  const auto rows = s_.verify(block, opt_.top_k);
  const auto t2 = Clock::now();

  std::vector<std::int32_t> out;
  int accepted = 0;
  for (std::size_t j = 0; j < rows.size(); ++j) {
    const std::int32_t t = pick(rows[j]);
    out.push_back(t);
    if (final && final(t)) break;
    if (j < draft.size() && t == draft[j]) {
      ++accepted;
      continue;
    }
    break;
  }
  const auto t3 = Clock::now();
  const int keep = 1 + accepted;  // `last` and the accepted drafts
  s_.commit(keep);
  if (!given) d_->inject(pos0, keep, s_.features(), s_.head_stream_handle());
  round_.draft = draft;
  round_.accepted = accepted;
  round_.out = out;
  round_.draft_ms = ms_between(t0, t1);
  round_.verify_ms = ms_between(t1, t2);
  round_.pick_ms = ms_between(t2, t3);
  round_.total_ms = ms_between(t0, Clock::now());
  if (given) return out;

  for (std::size_t k = 1; k <= static_cast<std::size_t>(kMaxDraft); ++k) {
    tried_[k] *= kDecay;
    ok_[k] *= kDecay;
  }
  for (int k = 1; k <= std::min(n_draft, accepted + 1); ++k) {
    tried_[static_cast<std::size_t>(k)] += 1;
    if (k <= accepted) ok_[static_cast<std::size_t>(k)] += 1;
  }
  for (std::size_t k = 1; k <= static_cast<std::size_t>(kMaxDraft); ++k)
    stats_.p_accept[k] = (ok_[k] + 1.0) / (tried_[k] + 2.0);

  ++stats_.spec_rounds;
  stats_.drafted += n_draft;
  stats_.accepted += accepted;
  ema(stats_.draft_ms, ms_between(t0, t1));
  ema(stats_.verify_ms, ms_between(t1, t2));
  ema(stats_.cost_ms[static_cast<std::size_t>(n_draft)], ms_between(t0, Clock::now()));
  return out;
}

std::vector<std::int32_t> Speculator::replay(std::int32_t last, const Pick& pick,
                                             const std::vector<std::int32_t>& draft,
                                             const Final& final) {
  if (draft.empty()) return plain(last, pick);
  return round(last, pick, final, static_cast<int>(draft.size()), &draft);
}

std::vector<std::int32_t> Speculator::next(std::int32_t last, const Pick& pick,
                                           const Final& final) {
  // The block must fit the context; the first position needs a predecessor.
  const std::int64_t room = s_.n_past() >= 1 ? s_.max_ctx() - s_.n_past() - 1 : 0;
  const int n = d_ ? choose(static_cast<int>(std::min<std::int64_t>(room, kMaxDraft))) : 0;
  auto out = n > 0 ? round(last, pick, final, n) : plain(last, pick);
  ++stats_.rounds;
  stats_.last_n = n;
  stats_.emitted += static_cast<std::int64_t>(out.size());
  return out;
}

}  // namespace doli::mtp
