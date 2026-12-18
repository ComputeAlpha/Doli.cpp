#include "runtime/generator.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <tuple>

#include "common/json.h"

namespace doli::runtime {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

json::Value tokens_json(const std::vector<std::int32_t>& v) {
  json::Array a;
  a.reserve(v.size());
  for (auto t : v) a.emplace_back(static_cast<std::int64_t>(t));
  return a;
}

std::vector<std::int32_t> tokens_of(const json::Value& v) {
  std::vector<std::int32_t> out;
  for (const auto& x : v.as_array()) out.push_back(static_cast<std::int32_t>(x.as_int()));
  return out;
}

}  // namespace

std::string RunRecord::to_json() const {
  json::Value s = json::Object{};
  s.set("temperature", static_cast<double>(sampling.temperature));
  s.set("top_k", sampling.top_k);
  s.set("top_p", static_cast<double>(sampling.top_p));
  s.set("min_p", static_cast<double>(sampling.min_p));
  s.set("repeat_penalty", static_cast<double>(sampling.repeat_penalty));
  s.set("presence_penalty", static_cast<double>(sampling.presence_penalty));
  s.set("frequency_penalty", static_cast<double>(sampling.frequency_penalty));
  s.set("penalty_last_n", sampling.penalty_last_n);
  s.set("seed", static_cast<std::int64_t>(sampling.seed));
  json::Value r = json::Object{};
  r.set("version", version);
  r.set("id", id);
  r.set("engine_build", engine_build);
  r.set("model", model);
  r.set("drafter", drafter);
  r.set("mode", mode);
  r.set("global_kv", global_kv);
  r.set("ubatch", ubatch);
  r.set("candidates", candidates);
  r.set("sampling", s);
  r.set("prompt_tokens", tokens_json(prompt));
  r.set("output_tokens", tokens_json(output));
  json::Array rs;
  for (const auto& d : rounds) rs.push_back(tokens_json(d));
  r.set("rounds", rs);
  r.set("stop_reason", stop_reason);
  r.set("prefill_ms", prefill_ms);
  r.set("generate_ms", generate_ms);
  r.set("reused", reused);
  if (!reuse_from.empty()) r.set("reuse_from", reuse_from);
  if (!prefill_splits.empty()) {
    json::Array a;
    for (const auto p : prefill_splits) a.push_back(p);
    r.set("prefill_splits", a);
  }
  if (!images.empty()) {
    json::Array ims;
    for (const auto& im : images) {
      json::Value v = json::Object{};
      v.set("pos", im.pos);
      v.set("rows", im.rows);
      v.set("key", im.key);
      ims.push_back(std::move(v));
    }
    r.set("images", ims);
  }
  return json::dump(r);
}

RunRecord RunRecord::from_json(std::string_view text) {
  const auto r = json::parse(text);
  RunRecord o;
  o.version = static_cast<int>(r.at("version").as_int());
  if (o.version != 1) throw std::runtime_error("unsupported run record version");
  o.id = r.at("id").as_string();
  o.engine_build = r.at("engine_build").as_string();
  o.model = r.at("model").as_string();
  o.drafter = r.at("drafter").as_string();
  o.mode = r.at("mode").as_string();
  o.global_kv = r.at("global_kv").as_string();
  o.ubatch = static_cast<int>(r.at("ubatch").as_int());
  o.candidates = static_cast<int>(r.at("candidates").as_int());
  const auto& s = r.at("sampling");
  o.sampling.temperature = static_cast<float>(s.at("temperature").as_double());
  o.sampling.top_k = static_cast<int>(s.at("top_k").as_int());
  o.sampling.top_p = static_cast<float>(s.at("top_p").as_double());
  o.sampling.min_p = static_cast<float>(s.at("min_p").as_double());
  o.sampling.repeat_penalty = static_cast<float>(s.at("repeat_penalty").as_double());
  o.sampling.presence_penalty = static_cast<float>(s.at("presence_penalty").as_double());
  o.sampling.frequency_penalty = static_cast<float>(s.at("frequency_penalty").as_double());
  o.sampling.penalty_last_n = static_cast<int>(s.at("penalty_last_n").as_int());
  o.sampling.seed = static_cast<std::uint64_t>(s.at("seed").as_int());
  o.prompt = tokens_of(r.at("prompt_tokens"));
  o.output = tokens_of(r.at("output_tokens"));
  for (const auto& d : r.at("rounds").as_array()) o.rounds.push_back(tokens_of(d));
  o.stop_reason = r.at("stop_reason").as_string();
  o.prefill_ms = r.at("prefill_ms").as_double();
  o.generate_ms = r.at("generate_ms").as_double();
  if (const auto* v = r.find("reused")) o.reused = v->as_int();
  if (const auto* v = r.find("reuse_from")) o.reuse_from = v->as_string();
  if (const auto* v = r.find("prefill_splits"))
    for (const auto& p : v->as_array()) o.prefill_splits.push_back(p.as_int());
  if (const auto* v = r.find("images")) {
    for (const auto& im : v->as_array()) {
      o.images.push_back({im.at("pos").as_int(), im.at("rows").as_int(), im.at("key").as_string()});
    }
  }
  return o;
}

Generator::Generator(graph::DecodeSession& session, mtp::Drafter* drafter,
                     mtp::SpecOptions spec, telemetry::Recorder* recorder, SessionCacheOptions cache)
    : s_(session),
      spec_(session, drafter,
            [&] {
              spec.top_k = std::max(spec.top_k, 1);
              return spec;
            }()),
      rec_(recorder),
      cache_(cache) {}

Generator::CacheStats Generator::cache_stats() const {
  CacheStats c;
  for (const auto& p : ring_) {
    ++c.snapshots;
    c.snapshot_bytes += p.snap->bytes();
  }
  for (const auto& p : parked_) {
    ++c.parked;
    c.parked_bytes += p.snap->bytes();
  }
  return c;
}

// A rewind point at the session's position; `logits` (the last position's,
// when the prefill ended here) keeps its top candidates for a request that
// ends at the same place.
void Generator::take_point(std::vector<float>* logits) {
  if (!snapshots_ || cache_.ring <= 0) return;
  auto snap = s_.snapshot();
  if (!snap) {
    snapshots_ = false;
    return;
  }
  Point pt;
  pt.snap = std::move(snap);
  pt.used = ++clock_;
  if (logits && !logits->empty()) std::tie(pt.ids, pt.logprobs) = top_candidates(*logits, graph::kMaxTopK);
  // One point per position (the newer replaces it), then the least recently
  // used beyond the ring's size.
  const auto pos = pt.snap->position();
  ring_.erase(std::remove_if(ring_.begin(), ring_.end(), [&](const Point& q) { return q.snap->position() == pos; }),
              ring_.end());
  ring_.push_back(std::move(pt));
  while (static_cast<int>(ring_.size()) > cache_.ring) {
    auto lru = std::min_element(ring_.begin(), ring_.end(), [](const Point& a, const Point& b) { return a.used < b.used; });
    ring_.erase(lru);
  }
}

// Copies the resident sequence (caches included) to host memory, within the
// parking budget; the least recently used parked sequences make room.
void Generator::park_resident() {
  if (resident_.empty() || static_cast<std::int64_t>(resident_.size()) < cache_.park_min_tokens ||
      cache_.park_max <= 0 || static_cast<std::int64_t>(resident_.size()) != s_.n_past())
    return;
  auto snap = s_.park();
  if (!snap || snap->bytes() > cache_.park_budget) return;
  auto total = [&] {
    std::size_t n = 0;
    for (const auto& p : parked_) n += p.snap->bytes();
    return n;
  };
  while (!parked_.empty() &&
         (static_cast<int>(parked_.size()) >= cache_.park_max || total() + snap->bytes() > cache_.park_budget)) {
    auto lru = std::min_element(parked_.begin(), parked_.end(),
                                [](const Parked& a, const Parked& b) { return a.used < b.used; });
    parked_.erase(lru);
  }
  parked_.push_back({resident_, resident_images_, std::move(snap), ++clock_});
}

// The first token comes from the prompt's last logits, restricted to the
// same number of candidates the later positions offer.
std::pair<std::vector<std::int32_t>, std::vector<float>> Generator::top_candidates(
    const std::vector<float>& logits, int candidates) {
  std::vector<std::int32_t> ids(logits.size());
  std::iota(ids.begin(), ids.end(), 0);
  const auto k = static_cast<std::size_t>(std::min<std::size_t>(candidates, ids.size()));
  std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k), ids.end(),
                    [&](std::int32_t a, std::int32_t b) {
                      const float la = logits[static_cast<std::size_t>(a)],
                                  lb = logits[static_cast<std::size_t>(b)];
                      return la > lb || (la == lb && a < b);
                    });
  ids.resize(k);
  std::vector<float> l(k);
  for (std::size_t i = 0; i < k; ++i) l[i] = logits[static_cast<std::size_t>(ids[i])];
  return {std::move(ids), std::move(l)};
}

std::int32_t Generator::first_token(const std::vector<float>& logits, sampler::Sampler& smp,
                                    const std::vector<std::int32_t>& history,
                                    int candidates) const {
  const auto [ids, l] = top_candidates(logits, candidates);
  return smp.sample(ids, l, history);
}

void Generator::export_frames(const mtp::Speculator::Round& r, std::int64_t round_index) {
  (void)round_index;
  if (!rec_) return;
  auto frames = s_.frames();  // the kept rows of this round
  for (std::size_t j = 0; j < frames.size() && j < r.out.size(); ++j) {
    auto& f = frames[j];
    f.next = r.out[j];
    if (!r.draft.empty()) f.flags |= telemetry::kSpeculative;
    f.mtp_len = static_cast<std::uint8_t>(r.draft.size());
    f.mtp_accepted = static_cast<std::uint8_t>(r.accepted);
    f.mtp_row = static_cast<std::uint8_t>(j);
    f.stage_ms[telemetry::kSample] = static_cast<float>(r.pick_ms);
    f.round_ms = static_cast<float>(r.total_ms);
  }
  rec_->push(frames);
}

RunRecord Generator::generate(const std::vector<std::int32_t>& prompt, const GenerateOptions& o,
                              const std::function<bool(std::int32_t)>& on_token) {
  if (prompt.empty()) throw std::invalid_argument("generate: empty prompt");
  if (o.candidates < 1 || o.candidates > graph::kMaxTopK)
    throw std::invalid_argument("generate: candidates out of range");
  if (o.max_tokens < 1) throw std::invalid_argument("generate: max_tokens must be >= 1");
  if (static_cast<std::int64_t>(prompt.size()) >= s_.max_ctx())
    throw std::length_error("generate: prompt of " + std::to_string(prompt.size()) +
                            " tokens does not fit the context of " + std::to_string(s_.max_ctx()));
  RunRecord rec;
  rec.prompt = prompt;
  rec.sampling = o.sampling;
  rec.candidates = o.candidates;

  sampler::Sampler smp(o.sampling);
  std::vector<std::int32_t> history = prompt;
  auto choose = [&](std::vector<std::int32_t> ids, std::vector<float> l) {
    if (o.constrain) o.constrain(ids, l);
    if (ids.empty()) throw std::runtime_error("generate: the constraint rejected every candidate");
    const auto tok = smp.sample(ids, l, history);
    history.push_back(tok);
    if (o.accept) o.accept(tok);
    return tok;
  };
  // Output count including picks of the current round not yet appended.
  std::size_t pending = 0;
  bool cancelled = false;
  auto pick = [&](const graph::TopK& t) {
    const auto n = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(t.logprobs.size()), o.candidates);
    ++pending;
    return choose(std::vector<std::int32_t>(t.ids.begin(), t.ids.begin() + n),
                  std::vector<float>(t.logprobs.begin(), t.logprobs.begin() + n));
  };
  auto stops = [&](std::int32_t t) {
    return std::find(o.stop.begin(), o.stop.end(), t) != o.stop.end();
  };
  auto final = [&](std::int32_t t) {
    if (o.cancelled && o.cancelled()) cancelled = true;
    return cancelled || stops(t) || static_cast<int>(rec.output.size() + pending) >= o.max_tokens;
  };

  // Prefix reuse: the session holds resident_ (prompt and output of earlier
  // runs, minus each run's last token).
  std::int64_t end_img = 0;
  for (const auto& im : o.images) {
    if (im.pos < end_img || im.rows <= 0 || !im.embd ||
        im.pos + im.rows > static_cast<std::int64_t>(prompt.size())) {
      throw std::invalid_argument("images out of order or outside the prompt");
    }
    end_img = im.pos + im.rows;
    rec.images.push_back({im.pos, im.rows, im.key});
  }
  // Common prefix of a held sequence and the prompt. Placeholder ids match
  // for any image: it ends at the first held image that is not the same
  // image at the same place.
  auto common = [&](const std::vector<std::int32_t>& held, const std::vector<RunRecord::Image>& held_images) {
    std::size_t lcp = 0;
    while (lcp < held.size() && lcp < prompt.size() && held[lcp] == prompt[lcp]) ++lcp;
    for (const auto& ri : held_images) {
      if (ri.pos >= static_cast<std::int64_t>(lcp)) break;
      const bool same = std::any_of(o.images.begin(), o.images.end(), [&](const InputImage& im) {
        return im.pos == ri.pos && im.rows == ri.rows && !im.key.empty() && im.key == ri.key;
      });
      if (!same) return static_cast<std::size_t>(ri.pos);
    }
    return lcp;
  };
  // A position inside one of the prompt's images cannot start a prefill.
  auto inside_image = [&](std::int64_t p) {
    return std::any_of(o.images.begin(), o.images.end(),
                       [&](const InputImage& im) { return p > im.pos && p < im.pos + im.rows; });
  };
  const auto n_prompt = static_cast<std::int64_t>(prompt.size());
  // resident_ holds the tokens of positions [0, resident_.size()); after a
  // run that ended inside a round the session may hold a few more, which
  // rules out appending but not a rewind point.
  if (static_cast<std::int64_t>(resident_.size()) > s_.n_past()) drop_resident();
  const bool exact_resident = static_cast<std::int64_t>(resident_.size()) == s_.n_past();

  // The longest usable prefix: the resident sequence (appending, or from a
  // rewind point at or before the divergence), or a parked sequence that
  // the prompt extends. A point at the prompt's end needs its candidates.
  enum class From { kNone, kResident, kPoint, kParked } from = From::kNone;
  std::int64_t start = 0;
  Point* point = nullptr;
  std::size_t parked_i = 0;
  if (o.reuse_prefix) {
    const std::size_t lcp = resident_.empty() ? 0 : common(resident_, resident_images_);
    if (exact_resident && lcp > 0 && lcp == resident_.size() && static_cast<std::int64_t>(lcp) < n_prompt) {
      from = From::kResident;
      start = static_cast<std::int64_t>(lcp);
    }
    for (auto& pt : ring_) {
      const auto q = pt.snap->position();
      if (q <= start || q > static_cast<std::int64_t>(lcp) || inside_image(q) || !s_.can_restore(*pt.snap)) continue;
      if (q == n_prompt && pt.ids.empty()) continue;
      from = From::kPoint;
      start = q;
      point = &pt;
    }
    for (std::size_t k = 0; k < parked_.size(); ++k) {
      const auto& pk = parked_[k];
      const auto q = static_cast<std::int64_t>(pk.tokens.size());
      if (q <= start || q >= n_prompt || common(pk.tokens, pk.images) != pk.tokens.size() || inside_image(q)) continue;
      from = From::kParked;
      start = q;
      parked_i = k;
    }
    // A switch away from most of the resident sequence parks it first
    // (a sub-agent sharing only the system prompt keeps the main loop).
    if (from != From::kResident && lcp * 2 < resident_.size()) park_resident();
  }

  const auto t0 = Clock::now();
  std::vector<float> logits;
  bool have_first = false;
  std::vector<std::int32_t> first_ids;
  std::vector<float> first_l;
  switch (from) {
    case From::kResident:
      rec.reuse_from = "resident";
      break;
    case From::kPoint:
      s_.restore(*point->snap);
      point->used = ++clock_;
      if (start == n_prompt) {
        have_first = true;
        first_ids = point->ids;
        first_l = point->logprobs;
      }
      // Later points belong to the abandoned continuation.
      ring_.erase(std::remove_if(ring_.begin(), ring_.end(),
                                 [&](const Point& q) { return q.snap->position() > start; }),
                  ring_.end());
      rec.reuse_from = "snapshot";
      break;
    case From::kParked: {
      auto pk = std::move(parked_[parked_i]);
      parked_.erase(parked_.begin() + static_cast<std::ptrdiff_t>(parked_i));
      ring_.clear();
      s_.restore(*pk.snap);
      rec.reuse_from = "parked";
      break;
    }
    case From::kNone:
      ring_.clear();
      spec_.reset();
      break;
  }
  rec.reused = start;
  // Prefill from `start`, cut at rewind points (every snapshot_every
  // positions and the caller's, never inside an image), each taken as the
  // prefill passes; the last at the prompt's end keeps its candidates.
  if (!have_first) {
    std::vector<std::int64_t> cuts;
    if (snapshots_ && cache_.ring > 0) {
      if (cache_.snapshot_every > 0)
        for (std::int64_t q = (start / cache_.snapshot_every + 1) * cache_.snapshot_every; q < n_prompt;
             q += cache_.snapshot_every)
          cuts.push_back(q);
      for (const auto q : o.snapshot_at)
        if (q > start && q < n_prompt) cuts.push_back(q);
      std::sort(cuts.begin(), cuts.end());
      cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
      cuts.erase(std::remove_if(cuts.begin(), cuts.end(), inside_image), cuts.end());
    }
    cuts.push_back(n_prompt);
    std::int64_t a = start;
    for (const auto b : cuts) {
      std::vector<graph::Session::InputRows> rows;
      for (const auto& im : o.images)
        if (im.pos >= a && im.pos + im.rows <= b) rows.push_back({im.pos - a, im.rows, im.embd, im.grid_w});
      logits = s_.decode_with_rows(std::span<const std::int32_t>(prompt).subspan(static_cast<std::size_t>(a),
                                                                                 static_cast<std::size_t>(b - a)),
                                   rows);
      if (b < n_prompt) rec.prefill_splits.push_back(b);
      resident_.assign(prompt.begin(), prompt.begin() + b);
      take_point(&logits);
      a = b;
    }
  }
  resident_ = prompt;
  resident_images_ = rec.images;
  rec.prefill_ms = ms_since(t0);

  const auto t1 = Clock::now();
  std::int32_t last;
  {
    if (have_first) {
      const auto n = std::min<std::size_t>(first_ids.size(), static_cast<std::size_t>(o.candidates));
      first_ids.resize(n);
      first_l.resize(n);
      last = choose(std::move(first_ids), std::move(first_l));
    } else {
      auto [ids, l] = top_candidates(logits, o.candidates);
      last = choose(std::move(ids), std::move(l));
    }
  }
  rec.output.push_back(last);
  rec.stop_reason = "length";
  bool go = true;
  if (o.cancelled && o.cancelled()) {
    rec.stop_reason = "cancelled";
    go = false;
  }
  if (go && on_token && !on_token(last)) {
    rec.stop_reason = "cancelled";
    go = false;
  }
  if (go && stops(last)) {
    rec.stop_reason = "stop";
    go = false;
  }
  bool exact = true;  // the session holds resident_ + output[:-1]
  while (go && static_cast<int>(rec.output.size()) < o.max_tokens) {
    if (s_.n_past() + 1 >= s_.max_ctx()) {
      rec.stop_reason = "context";
      break;
    }
    pending = 0;
    const auto out = spec_.next(last, pick, final);
    if (!cancelled && o.cancelled && o.cancelled()) cancelled = true;  // applies to out.back()
    const auto& r = spec_.last_round();
    rec.rounds.push_back(r.draft);
    export_frames(r, static_cast<std::int64_t>(rec.rounds.size()) - 1);
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto t = out[i];
      rec.output.push_back(t);
      const bool is_last = i + 1 == out.size();
      if (on_token && !on_token(t)) {
        go = false;
        rec.stop_reason = "cancelled";
        exact = is_last;
        break;
      }
      if (is_last && cancelled) {
        go = false;
        rec.stop_reason = "cancelled";
      } else if (stops(t)) {
        go = false;
        rec.stop_reason = "stop";
        exact = is_last;
        break;
      }
      if (static_cast<int>(rec.output.size()) >= o.max_tokens) {
        go = false;
        exact = is_last;
        break;
      }
    }
    last = out.back();
  }
  rec.generate_ms = ms_since(t1);
  if (exact) {
    resident_.insert(resident_.end(), rec.output.begin(), rec.output.end() - 1);
    if (static_cast<std::int64_t>(resident_.size()) != s_.n_past()) {
      drop_resident();
    } else if (resident_.size() > prompt.size()) {
      take_point(nullptr);  // the end of the turn
    }
  }
  // Otherwise resident_ stays the prompt: its rewind points remain usable.
  if (rec_) rec_->flush();
  return rec;
}

std::vector<std::int32_t> Generator::replay(const RunRecord& rec,
                                            const std::function<void()>& after_round) {
  if (!rec.images.empty()) throw std::invalid_argument("runs with images cannot be replayed from the record");
  sampler::Sampler smp(rec.sampling);
  std::vector<std::int32_t> history = rec.prompt;
  auto pick = [&](const graph::TopK& t) {
    const std::vector<float> l(
        t.logprobs.begin(),
        t.logprobs.begin() + std::min<std::ptrdiff_t>(
                                 static_cast<std::ptrdiff_t>(t.logprobs.size()), rec.candidates));
    const std::vector<std::int32_t> ids(t.ids.begin(),
                                        t.ids.begin() + static_cast<std::ptrdiff_t>(l.size()));
    const auto tok = smp.sample(ids, l, history);
    history.push_back(tok);
    return tok;
  };
  spec_.reset();
  std::vector<float> logits;
  {
    std::int64_t a = 0;
    auto cuts = rec.prefill_splits;
    cuts.push_back(static_cast<std::int64_t>(rec.prompt.size()));
    for (const auto b : cuts) {
      logits = s_.decode(std::span<const std::int32_t>(rec.prompt).subspan(static_cast<std::size_t>(a),
                                                                           static_cast<std::size_t>(b - a)));
      a = b;
    }
  }
  std::vector<std::int32_t> out;
  std::int32_t last = first_token(logits, smp, history, rec.candidates);
  history.push_back(last);
  out.push_back(last);
  // The run's last round stopped picking at its final token.
  auto final = [&](std::int32_t) { return history.size() >= rec.prompt.size() + rec.output.size(); };
  for (std::size_t i = 0; i < rec.rounds.size(); ++i) {
    const auto o = spec_.replay(last, pick, rec.rounds[i], final);
    export_frames(spec_.last_round(), static_cast<std::int64_t>(i));
    if (after_round) after_round();
    out.insert(out.end(), o.begin(), o.end());
    last = o.back();
  }
  // The record ends where generation stopped, possibly inside a round.
  if (out.size() > rec.output.size()) out.resize(rec.output.size());
  return out;
}

}  // namespace doli::runtime
