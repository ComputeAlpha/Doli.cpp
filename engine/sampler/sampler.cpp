#include "sampler/sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace doli::sampler {

Sampler::Sampler(Params p) : p_(p), rng_(p.seed) {
  if (p_.top_p <= 0.0f || p_.top_p > 1.0f) throw std::invalid_argument("top_p must be in (0, 1]");
  if (p_.min_p < 0.0f || p_.min_p >= 1.0f) throw std::invalid_argument("min_p must be in [0, 1)");
  if (p_.top_k < 0) throw std::invalid_argument("top_k must be >= 0");
  if (p_.repeat_penalty <= 0.0f) throw std::invalid_argument("repeat_penalty must be > 0");
}

Token Sampler::argmax(std::span<const float> logits) {
  if (logits.empty()) throw std::invalid_argument("empty logits");
  std::size_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[best]) best = i;
  }
  return static_cast<Token>(best);
}

Token Sampler::sample(std::span<const float> logits, std::span<const Token> history) {
  if (logits.empty()) throw std::invalid_argument("empty logits");
  const auto n = logits.size();

  // Penalties act on a copy of the affected logits only.
  std::unordered_map<Token, int> counts;
  const bool penalise =
      p_.repeat_penalty != 1.0f || p_.presence_penalty != 0.0f || p_.frequency_penalty != 0.0f;
  if (penalise && p_.penalty_last_n != 0) {
    const std::size_t window =
        p_.penalty_last_n < 0
            ? history.size()
            : std::min<std::size_t>(history.size(), static_cast<std::size_t>(p_.penalty_last_n));
    for (std::size_t i = history.size() - window; i < history.size(); ++i) {
      if (history[i] >= 0 && static_cast<std::size_t>(history[i]) < n) counts[history[i]]++;
    }
  }
  auto adjusted = [&](Token id) {
    float l = logits[static_cast<std::size_t>(id)];
    const auto it = counts.find(id);
    if (it == counts.end()) return l;
    l = l > 0.0f ? l / p_.repeat_penalty : l * p_.repeat_penalty;
    return l - static_cast<float>(it->second) * p_.frequency_penalty - p_.presence_penalty;
  };

  if (p_.temperature <= 0.0f) {
    Token best = 0;
    float best_l = adjusted(0);
    for (std::size_t i = 1; i < n; ++i) {
      const float l = adjusted(static_cast<Token>(i));
      if (l > best_l) {
        best_l = l;
        best = static_cast<Token>(i);
      }
    }
    return best;
  }

  cands_.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    cands_[i] = {static_cast<Token>(i), adjusted(static_cast<Token>(i))};
  auto by_logit = [](const Cand& a, const Cand& b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
  };

  // top-k
  std::size_t keep = n;
  if (p_.top_k > 0 && static_cast<std::size_t>(p_.top_k) < n) {
    keep = static_cast<std::size_t>(p_.top_k);
    std::partial_sort(cands_.begin(), cands_.begin() + static_cast<std::ptrdiff_t>(keep),
                      cands_.end(), by_logit);
  } else {
    std::sort(cands_.begin(), cands_.end(), by_logit);
  }
  cands_.resize(keep);

  // Probabilities at temperature 1 for top-p / min-p (llama.cpp filters before scaling).
  auto probs = [&](float temp) {
    std::vector<double> p(cands_.size());
    const double mx = cands_.front().logit;
    double sum = 0;
    for (std::size_t i = 0; i < cands_.size(); ++i) {
      p[i] = std::exp((static_cast<double>(cands_[i].logit) - mx) / temp);
      sum += p[i];
    }
    for (auto& v : p) v /= sum;
    return p;
  };

  if (p_.top_p < 1.0f) {
    const auto p = probs(1.0f);
    double cum = 0;
    std::size_t k = 0;
    while (k < p.size()) {
      cum += p[k++];
      if (cum >= p_.top_p) break;
    }
    cands_.resize(std::max<std::size_t>(1, k));
  }
  if (p_.min_p > 0.0f) {
    const auto p = probs(1.0f);
    const double floor = p.front() * p_.min_p;
    std::size_t k = 0;
    while (k < p.size() && p[k] >= floor) ++k;
    cands_.resize(std::max<std::size_t>(1, k));
  }

  const auto p = probs(p_.temperature);
  std::discrete_distribution<std::size_t> dist(p.begin(), p.end());
  return cands_[dist(rng_)].id;
}

}  // namespace doli::sampler
