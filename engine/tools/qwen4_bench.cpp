// doli-bench for Qwen4 (spec qwen4 13, Q3; configurations 17, H1): the
// configuration --devices selects (auto: both cards here; cpu, N or N,M),
// through qwen4::Runtime.
//
//   decode   tokens/s at each context fill in --fill (positions reached with
//            CudaSession::set_position_for_timing), median of --tokens steps
//            after a warm-up, plus the T3 share and selection statistics.
//   prefill  --prefill N: a real prompt of N tokens (docs text), tokens/s.
//            --prefill-at F,...: eight ubatch chunks after a timing fill of F.
//   passkey  --passkey N[,F...]: an N-token prompt with a passkey at each
//            fraction F of it (default 0.5); greedy answer must hold it.
//            --together: one prompt holding all the passkeys, the answer
//            must list every one (one long prefill instead of several).
//   ab       --ab KV:IDX[,KV:IDX...]: cache formats against F16:F16 on the
//            same weights, two sessions in lockstep over --ab-tokens of the
//            repository's docs and of its C++ sources (teacher-forced, every
//            position): mean KL(F16 || format) of the next-token
//            distribution, the change in mean NLL of the actual next token,
//            and top-1 agreement; apart below and above 2,048 positions (the
//            indexer selects only beyond).
//
//   spec     --mtp FILE --spec N[,N...]: greedy generation on three chat
//            prompts (code, a summary of the docs, prose) with draft length
//            N (0: plain steps, -1: adaptive), --spec-tokens tokens each:
//            tokens/s, acceptance and tokens per round; every run must emit
//            the plain run's tokens.
//
//   telemetry --telemetry-ab REPS: decode steps at the last --fill with frame
//            capture and export (trace file and shared-memory ring) on and
//            off, alternating step by step; a repetition is two passes of
//            --tokens steps with the pattern inverted (spec qwen4 12:
//            overhead <= 1%); medians and trimmed means.
//
//   doli-bench <qwen4.gguf> [--mode 64k|256k|1m] [--ctx N] [--fill 0,32768,...]
//              [--tokens N] [--prefill N] [--passkey N[,F,...]] [--device N]...
//              [--cold t3|t2] [--budget-mib N]... [--vram-rows N] [--kv f16|q8|nvfp4] [--idx f16|fp8] [--usage FILE]
//              [--ubatch N] [--t3 f32|q8x3|q8x2|q8] [--json FILE]
//              [--devices auto|cpu|N|N,M] [--threads N] [--history]
//
// --decode-text: decode steps feed the repository's docs text (teacher
// forcing) instead of the synthetic token stream, so expert routing (and
// with it the share served from VRAM on one card) is that of real text.
// --history appends one line per decode fill to bench/history.csv (tool
// "doli-bench-qwen4", the configuration named as Inkling's are). On the CPU
// the A/B and the T3 statistics do not apply.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common/build_info.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/engine.h"
#include "graph/qwen4/fast_cpu_session.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/mtp_drafter.h"
#include "telemetry/recorder.h"
#include "graph/qwen4/runtime.h"
#include "mtp/speculative.h"
#include "tokenizer/qwen4_chat.h"
#include "tokenizer/tokenizer.h"

namespace fs = std::filesystem;
namespace json = doli::json;
namespace q4 = doli::qwen4;

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::vector<std::int64_t> int_list(const std::string& s) {
  std::vector<std::int64_t> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) v.push_back(std::stoll(item));
  return v;
}

std::string slurp(const fs::path& p) {
  std::ifstream in(p);
  if (!in) throw std::runtime_error("cannot open " + p.string());
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Filler text: the repository's docs, concatenated.
std::string filler() {
  std::string t;
  for (const char* f : {"docs/doli_spec.md", "docs/qwen4_spec.md"}) t += slurp(fs::path(DOLI_SOURCE_DIR) / f) + "\n\n";
  return t;
}

// The C++ sources under engine/graph, concatenated.
std::string code_text() {
  std::vector<fs::path> files;
  for (const auto& e : fs::recursive_directory_iterator(fs::path(DOLI_SOURCE_DIR) / "engine"))
    if (e.is_regular_file() && (e.path().extension() == ".cpp" || e.path().extension() == ".h")) files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::string t;
  for (const auto& f : files) t += "// " + f.filename().string() + "\n" + slurp(f) + "\n";
  return t;
}

// Reports and specs under docs/, concatenated.
std::string docs_text() {
  std::vector<fs::path> files;
  for (const auto& e : fs::recursive_directory_iterator(fs::path(DOLI_SOURCE_DIR) / "docs"))
    if (e.is_regular_file() && e.path().extension() == ".md") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::string t;
  for (const auto& f : files) t += slurp(f) + "\n\n";
  return t;
}

struct AbAcc {
  double kl = 0, nll_ref = 0, nll = 0;
  long n = 0, top1 = 0;
  void add(const AbAcc& o) {
    kl += o.kl, nll_ref += o.nll_ref, nll += o.nll, n += o.n, top1 += o.top1;
  }
};

// Rows [r0, r1) of two [T][V] logit blocks; next[r] is the actual next token.
AbAcc ab_rows(const float* a, const float* b, std::size_t V, std::int64_t r0, std::int64_t r1, const std::int32_t* next) {
  AbAcc acc;
  for (std::int64_t r = r0; r < r1; ++r) {
    const float* x = a + static_cast<std::size_t>(r) * V;
    const float* y = b + static_cast<std::size_t>(r) * V;
    const float mx = *std::max_element(x, x + V), my = *std::max_element(y, y + V);
    double sx = 0, sy = 0;
    for (std::size_t i = 0; i < V; ++i) {
      sx += std::exp(double{x[i]} - mx);
      sy += std::exp(double{y[i]} - my);
    }
    const double lx = mx + std::log(sx), ly = my + std::log(sy);
    double kl = 0;
    for (std::size_t i = 0; i < V; ++i) {
      const double px = std::exp(double{x[i]} - lx);
      if (px > 1e-12) kl += px * ((double{x[i]} - lx) - (double{y[i]} - ly));
    }
    acc.kl += std::max(kl, 0.0);
    acc.nll_ref += lx - x[next[r - r0]];
    acc.nll += ly - y[next[r - r0]];
    acc.top1 += (std::max_element(x, x + V) - x) == (std::max_element(y, y + V) - y);
    ++acc.n;
  }
  return acc;
}

void print_stats(const q4::CudaSession::Stats& st, double steps) {
  const unsigned long long tot = st.selected_by_distance[0] + st.selected_by_distance[1] +
                                 st.selected_by_distance[2] + st.selected_by_distance[3];
  if (tot > 0)
    std::printf("    selections by distance: <4K %.1f%%, <32K %.1f%%, <256K %.1f%%, beyond %.1f%%\n",
                100.0 * double(st.selected_by_distance[0]) / double(tot),
                100.0 * double(st.selected_by_distance[1]) / double(tot),
                100.0 * double(st.selected_by_distance[2]) / double(tot),
                100.0 * double(st.selected_by_distance[3]) / double(tot));
  if (st.cpu_visits > 0)
    std::printf("    T3: %.1f expert evals and %.2f ms CPU per step\n", double(st.cpu_expert_evals) / steps,
                1e3 * st.cpu_expert_seconds / steps);
  if (st.host_rows_read || st.rolled_out || st.promoted)
    std::printf("    1m: %.0f host rows read per step, %llu rolled out, %llu promoted\n",
                double(st.host_rows_read) / steps, st.rolled_out, st.promoted);
  if (st.staged_rows || st.unstaged_rows)
    std::printf("    1m: %llu host rows staged for prefill, %llu beyond the stage\n", st.staged_rows, st.unstaged_rows);
}

}  // namespace

int run_qwen4_bench(int argc, char** argv) {
  std::string model_path;
  q4::Engine::Options eo;
  std::vector<std::int64_t> fills, prefill_at;
  int tokens = 64;
  std::int64_t prefill = 0, passkey = 0;
  std::vector<double> fractions;
  bool together = false;
  fs::path json_out;
  std::vector<std::pair<std::string, std::string>> ab;
  std::int64_t ab_tokens = 16384;
  std::string devices = "auto";
  bool mode_set = false, history = false, decode_text = false;
  int threads = 0, ubatch_arg = 0;
  std::string mtp_path;
  std::vector<std::int64_t> spec;
  int spec_tokens = 256;
  int tel_ab = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(s + " needs a value");
      return argv[++i];
    };
    if (s == "--mode") {
      eo.mode = next();
      mode_set = true;
    } else if (s == "--devices") {
      devices = next();
    } else if (s == "--threads") {
      threads = std::stoi(next());
    } else if (s == "--history") {
      history = true;
    } else if (s == "--decode-text") {
      decode_text = true;
    } else if (s == "--ctx") {
      eo.max_ctx = std::stoll(next());
    } else if (s == "--fill") {
      fills = int_list(next());
    } else if (s == "--prefill-at") {
      prefill_at = int_list(next());
    } else if (s == "--tokens") {
      tokens = std::stoi(next());
    } else if (s == "--prefill") {
      prefill = std::stoll(next());
    } else if (s == "--passkey") {
      std::stringstream ss(next());
      std::string item;
      std::getline(ss, item, ',');
      passkey = std::stoll(item);
      while (std::getline(ss, item, ',')) fractions.push_back(std::stod(item));
    } else if (s == "--device") {
      eo.devices.push_back(std::stoi(next()));
    } else if (s == "--cold") {
      eo.cold = next() == "t2" ? q4::ColdPath::kT2 : q4::ColdPath::kT3;
    } else if (s == "--budget-mib") {
      eo.budgets.push_back(std::stoull(next()) << 20);
    } else if (s == "--vram-rows") {
      eo.vram_rows = std::stoll(next());
    } else if (s == "--kv") {
      eo.kv = next();
    } else if (s == "--idx") {
      eo.idx = next();
    } else if (s == "--usage") {
      eo.usage = next();
    } else if (s == "--ubatch") {
      eo.ubatch = ubatch_arg = std::stoi(next());
    } else if (s == "--split") {
      eo.split = std::stoi(next());
    } else if (s == "--t3") {  // q8x2 | q8 | f32
      const auto v = next();
      eo.t3_precision = v == "q8" ? q4::CpuExperts::Precision::kQ8
                        : v == "q8x3" ? q4::CpuExperts::Precision::kQ8x3
                        : v == "q8x2" ? q4::CpuExperts::Precision::kQ8x2
                                      : q4::CpuExperts::Precision::kF32;
    } else if (s == "--t3-threads") {
      eo.t3_threads = std::stoi(next());
    } else if (s == "--t3-spin-us") {
      eo.t3_spin_us = std::stoi(next());
    } else if (s == "--t2-min-tokens") {
      eo.t2_min_tokens = std::stoi(next());
    } else if (s == "--json") {
      json_out = next();
    } else if (s == "--ab") {
      std::stringstream ss(next());
      std::string item;
      while (std::getline(ss, item, ',')) {
        const auto c = item.find(':');
        ab.emplace_back(item.substr(0, c), c == std::string::npos ? "fp8" : item.substr(c + 1));
      }
    } else if (s == "--together") {
      together = true;
    } else if (s == "--ab-tokens") {
      ab_tokens = std::stoll(next());
    } else if (s == "--mtp") {
      mtp_path = next();
    } else if (s == "--spec") {
      spec = int_list(next());
    } else if (s == "--spec-tokens") {
      spec_tokens = std::stoi(next());
    } else if (s == "--telemetry-ab") {
      tel_ab = std::stoi(next());
      eo.telemetry = tel_ab > 0;
    } else if (!s.empty() && s[0] == '-') {
      std::cerr << "unknown option " << s << "\n";
      return 2;
    } else {
      model_path = s;
    }
  }
  if (fills.empty() && prefill == 0 && passkey == 0 && ab.empty() && prefill_at.empty() && spec.empty() &&
      tel_ab == 0)
    fills = {0};
  if (std::any_of(spec.begin(), spec.end(), [](std::int64_t n) { return n != 0; }) && mtp_path.empty()) {
    std::cerr << "--spec with drafts needs --mtp FILE\n";
    return 2;
  }
  if (!ab.empty()) {
    // The reference session in F16, room for a second session beside it.
    eo.kv = "f16";
    eo.idx = "f16";
    if (eo.max_ctx == 0) eo.max_ctx = ab_tokens + 16;
    eo.reserve = std::size_t{2600} << 20;
  }
  // Placement ranks on Doli's own usage table unless told otherwise.
  if (eo.usage.empty()) {
    const auto def = fs::path(DOLI_SOURCE_DIR) / "bench" / "calibration" / "qwen4-usage-doli.json";
    if (fs::exists(def)) eo.usage = def.string();
  } else if (eo.usage == "uniform") {
    eo.usage.clear();
  }
  if (passkey > 0 && fractions.empty()) fractions = {0.5};
  eo.selection_stats = true;

  const auto file = doli::gguf::GgufFile::open(model_path);
  const auto model = q4::Model::load(file);
  std::unique_ptr<doli::gguf::GgufFile> mtp_file;
  std::unique_ptr<q4::MtpWeights> mtp;
  if (!mtp_path.empty()) {
    mtp_file = std::make_unique<doli::gguf::GgufFile>(doli::gguf::GgufFile::open(mtp_path));
    mtp = std::make_unique<q4::MtpWeights>(q4::MtpWeights::load(*mtp_file, model.hp));
    eo.mtp = mtp.get();
  }
  const auto tok = doli::tok::Tokenizer::from_gguf(file);
  const auto t_load = Clock::now();
  // --device N (repeatable) names the cards in pipeline order.
  if (!eo.devices.empty() && devices == "auto") {
    devices.clear();
    for (const int d : eo.devices) devices += (devices.empty() ? "" : ",") + std::to_string(d);
  }
  q4::Runtime::Options ro;
  ro.devices = devices;
  if (mode_set) ro.mode = eo.mode;
  ro.max_ctx = eo.max_ctx;
  ro.threads = threads;
  if (ubatch_arg > 0) ro.cpu_ubatch = ubatch_arg;
  ro.engine = eo;
  q4::Runtime rt(model, ro);
  auto& s = rt.session();
  q4::Engine* const engine = rt.engine();
  q4::FastCpuSession* const cpu = rt.cpu_session();
  const int ubatch = engine ? engine->session_options().ubatch : ro.cpu_ubatch;
  auto set_position = [&](std::int64_t p) {
    if (engine) engine->session().set_position_for_timing(p);
    else cpu->set_position_for_timing(p);
  };
  auto take_stats = [&]() {
    if (engine) return engine->session().take_stats();
    q4::CudaSession::Stats st;
    st.cpu_expert_evals = cpu->take_expert_evals();
    return st;
  };
  auto host_blocks = [&]() -> std::int64_t { return engine ? engine->session().host_blocks_in_use() : 0; };
  // The configuration as recorded in bench/history.csv: one card is named,
  // since device indices change when other cards are hidden.
  std::string config_label = rt.configuration();
  if (engine && engine->plan().stages.size() == 1) config_label += " " + engine->plan().stages[0].device.name;
  if (engine) {
    std::printf("configuration %s, mode %s, max_ctx %lld, load %.1f s, %d experts on the %s, resident decode share "
                "%.3f (%s)\n",
                config_label.c_str(), engine->mode().name.c_str(), static_cast<long long>(s.max_ctx()), since(t_load),
                engine->plan().host_experts, eo.cold == q4::ColdPath::kT3 ? "CPU (T3)" : "host (T2)",
                engine->plan().resident_decode_share, engine->plan().usage_source.c_str());
    std::printf("ubatch %d, T2 prefill threshold %d tokens%s\n", engine->session_options().ubatch,
                engine->session_options().t2_min_tokens,
                engine->link_gbps() > 0 ? (" (host link " + std::to_string(engine->link_gbps()).substr(0, 4) +
                                           " GB/s)").c_str()
                                        : "");
  } else {
    std::printf("configuration cpu, mode %s, max_ctx %lld, load %.1f s, %d threads, every expert on the CPU\n",
                rt.mode().c_str(), static_cast<long long>(s.max_ctx()), since(t_load), rt.cpu_pool()->size());
  }
  std::cerr << "plan " << rt.plan_json() << "\n";

  json::Value rec{json::Object{}};
  rec.set("configuration", config_label);
  rec.set("mode", rt.mode());
  rec.set("build", std::string(doli::build_info().git_revision));
  rec.set("plan", json::parse(rt.plan_json()));
  json::Array dec_out;
  std::vector<std::pair<std::int64_t, double>> hist_rows;  // (fill, decode tok/s)
  double prefill_tps = 0;

  // --- Cache format A/B --------------------------------------------------------
  if (!ab.empty() && !engine) {
    std::cerr << "--ab needs a GPU configuration\n";
    return 2;
  }
  if (!ab.empty()) {
    const std::size_t V = static_cast<std::size_t>(model.hp.n_vocab);
    const std::vector<std::pair<std::string, std::string>> texts{{"docs", docs_text()}, {"code", code_text()}};
    json::Array ab_out;
    for (const auto& [kvf, idxf] : ab) {
      auto so = engine->session_options();
      so.mode.kv = kvf == "q8" ? doli::cuda::KvFormat::Q8
                   : kvf == "nvfp4" ? doli::cuda::KvFormat::NVFP4
                                    : doli::cuda::KvFormat::F16;
      so.mode.idx = idxf == "fp8" ? doli::cuda::IdxFormat::FP8 : doli::cuda::IdxFormat::F16;
      q4::CudaSession test(engine->stages(), so);
      for (const auto& [tname, text] : texts) {
        auto ids = tok.encode(text, false);
        ids.resize(static_cast<std::size_t>(std::min<std::int64_t>(ab_tokens, static_cast<std::int64_t>(ids.size()))));
        s.reset();
        test.reset();
        AbAcc near, far;
        const std::int64_t n = static_cast<std::int64_t>(ids.size()), chunk = 512;
        const unsigned nt = std::max(1u, std::thread::hardware_concurrency() / 2);
        for (std::int64_t p = 0; p + 1 < n; p += chunk) {
          const std::int64_t T = std::min(chunk, n - 1 - p);
          const std::span<const std::int32_t> c(ids.data() + p, static_cast<std::size_t>(T));
          const auto la = s.decode(c, true);
          const auto lb = test.decode(c, true);
          std::vector<AbAcc> parts(nt);
          std::vector<std::thread> th;
          for (unsigned w = 0; w < nt; ++w)
            th.emplace_back([&, w] {
              const std::int64_t r0 = T * w / nt, r1 = T * (w + 1) / nt;
              parts[w] = ab_rows(la.data(), lb.data(), V, r0, r1, ids.data() + p + 1 + r0);
            });
          for (auto& t : th) t.join();
          for (unsigned w = 0; w < nt; ++w) (p < 2048 ? near : far).add(parts[w]);
        }
        auto show = [&](const char* what, const AbAcc& a) {
          if (a.n == 0) return;
          std::printf("ab %s:%s %s %s: %ld positions, KL %.4f, NLL %.4f -> %.4f (%+.4f), top-1 agree %.2f%%\n",
                      kvf.c_str(), idxf.c_str(), tname.c_str(), what, a.n, a.kl / double(a.n), a.nll_ref / double(a.n),
                      a.nll / double(a.n), (a.nll - a.nll_ref) / double(a.n), 100.0 * double(a.top1) / double(a.n));
          json::Value r{json::Object{}};
          r.set("kv", kvf);
          r.set("idx", idxf);
          r.set("text", tname);
          r.set("range", std::string(what));
          r.set("positions", static_cast<std::int64_t>(a.n));
          r.set("kl", a.kl / double(a.n));
          r.set("nll_ref", a.nll_ref / double(a.n));
          r.set("nll", a.nll / double(a.n));
          r.set("top1", double(a.top1) / double(a.n));
          ab_out.push_back(std::move(r));
        };
        show("<2048", near);
        show(">=2048", far);
        std::fflush(stdout);
      }
    }
    rec.set("ab", std::move(ab_out));
  }

  // --- Decode at each fill --------------------------------------------------
  using graph_topk = doli::graph::TopK;
  const auto text_ids = tok.encode(filler(), false);
  for (const auto fill : fills) {
    if (fill + tokens + 8 > s.max_ctx()) {
      std::printf("fill %lld: beyond max_ctx\n", static_cast<long long>(fill));
      continue;
    }
    set_position(fill);
    std::int32_t t = 198;
    std::size_t text_i = 0;
    auto next_token = [&](const graph_topk& top) {
      if (decode_text) return text_ids[text_i++ % text_ids.size()];
      return top.ids[0] % 1000 + 1000;
    };
    for (int i = 0; i < 4; ++i) t = next_token(s.step(t, 1));  // warm-up
    take_stats();
    std::vector<double> ms;
    for (int i = 0; i < tokens; ++i) {
      const auto t0 = Clock::now();
      const auto top = s.step(t, 1);
      ms.push_back(1e3 * since(t0));
      t = next_token(top);
    }
    const auto st = take_stats();
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    const double med = sorted[sorted.size() / 2];
    double mean = 0;
    for (double v : ms) mean += v;
    mean /= double(ms.size());
    std::printf("decode @%lld: %.1f tok/s (median %.2f ms, mean %.2f ms, p90 %.2f ms)\n",
                static_cast<long long>(fill), 1e3 / med, med, mean, sorted[sorted.size() * 9 / 10]);
    print_stats(st, double(tokens));
    // Placement (17.6): routed evaluations served from VRAM and on the CPU.
    const double evals = double(tokens) * model.hp.n_layer * model.hp.n_expert_used;
    const double cpu_share = std::min(1.0, double(st.cpu_expert_evals) / evals);
    std::printf("    experts: %.1f%% from VRAM, %.1f%% on the CPU (%s tokens)\n", 100 * (1 - cpu_share), 100 * cpu_share,
                decode_text ? "text" : "synthetic");
    hist_rows.emplace_back(fill, 1e3 / med);
    json::Value d{json::Object{}};
    d.set("fill", fill);
    d.set("tok_s", 1e3 / med);
    d.set("median_ms", med);
    d.set("mean_ms", mean);
    d.set("cpu_ms_per_step", 1e3 * st.cpu_expert_seconds / tokens);
    d.set("cpu_expert_share", cpu_share);
    d.set("decode_tokens", std::string(decode_text ? "text" : "synthetic"));
    json::Array dist;
    for (auto v : st.selected_by_distance) dist.push_back(static_cast<std::int64_t>(v));
    d.set("selected_by_distance", std::move(dist));
    d.set("host_rows_per_step", double(st.host_rows_read) / tokens);
    dec_out.push_back(std::move(d));
  }
  rec.set("decode", std::move(dec_out));
  int missing = 0;

  // --- Telemetry overhead -------------------------------------------------------
  if (tel_ab > 0) {
    if (!engine) {
      std::cerr << "--telemetry-ab needs a GPU configuration (the CPU produces no frames)\n";
      return 2;
    }
    auto& cs = engine->session();
    const auto trace = fs::temp_directory_path() / "doli-bench-q4-ab.trace";
    doli::telemetry::Recorder::Options tro;
    tro.trace = trace;
    tro.shm_name = "doli-bench-q4-ab";
    doli::telemetry::Recorder trec(tro);
    const std::int64_t fill = fills.empty() ? 0 : fills.back();
    cs.set_position_for_timing(fill);
    std::int32_t t = 198;
    std::size_t text_i = 0;
    auto next_token = [&](const graph_topk& top) {
      if (decode_text) return text_ids[text_i++ % text_ids.size()];
      return top.ids[0] % 1000 + 1000;
    };
    // Steps alternate between capture on and off (the order flipped each
    // pair), so drift on the shared machine affects both alike. A
    // repetition is two passes from the fill over the same tokens with the
    // pattern inverted, so every position (and token: which experts run on
    // the CPU, which steps complete an indexer block) runs once each way.
    // On-steps include the export (trace and ring).
    auto robust = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      const std::size_t cut = v.size() / 10;  // 10% trimmed mean
      double sum = 0;
      for (std::size_t i = cut; i < v.size() - cut; ++i) sum += v[i];
      return std::pair<double, double>{v[v.size() / 2], sum / double(v.size() - 2 * cut)};
    };
    std::vector<double> all_on, all_off;
    json::Array pairs;
    for (int r = 0; r < tel_ab; ++r) {
      std::vector<double> on_ms, off_ms;
      for (int pass = 0; pass < 2; ++pass) {
        cs.set_position_for_timing(fill);
        t = 198;
        text_i = 0;
        cs.set_telemetry(false);
        for (int i = 0; i < 4; ++i) t = next_token(cs.step(t, 1));  // warm-up
        for (int i = 0; i < tokens; ++i) {
          const bool on = ((i % 2 == 0) != ((i / 2) % 2 == 1)) != (pass == 1);
          cs.set_telemetry(on);
          const auto t0 = Clock::now();
          t = next_token(cs.step(t, 1));
          if (on) trec.push(cs.frames());
          (on ? on_ms : off_ms).push_back(1e3 * since(t0));
        }
      }
      const auto [on_med, on_tm] = robust(on_ms);
      const auto [off_med, off_tm] = robust(off_ms);
      all_on.insert(all_on.end(), on_ms.begin(), on_ms.end());
      all_off.insert(all_off.end(), off_ms.begin(), off_ms.end());
      std::printf("telemetry rep %d: on median %.3f trimmed %.3f ms, off median %.3f trimmed %.3f ms: %+.2f%% "
                  "(median), %+.2f%% (trimmed mean)\n",
                  r, on_med, on_tm, off_med, off_tm, 100.0 * (on_med / off_med - 1.0), 100.0 * (on_tm / off_tm - 1.0));
      std::fflush(stdout);
      json::Value pj{json::Object{}};
      pj.set("on_median_ms", on_med);
      pj.set("off_median_ms", off_med);
      pj.set("on_trimmed_ms", on_tm);
      pj.set("off_trimmed_ms", off_tm);
      pairs.push_back(std::move(pj));
    }
    cs.set_telemetry(false);
    const auto [on_med, on_tm] = robust(all_on);
    const auto [off_med, off_tm] = robust(all_off);
    const double overhead = on_tm / off_tm - 1.0;
    std::printf("telemetry A/B at fill %lld, %zu steps each: on %.3f ms/token, off %.3f ms/token (trimmed means), "
                "overhead %+.2f%% (medians %+.2f%%), %llu frames recorded\n",
                static_cast<long long>(fill), all_on.size(), on_tm, off_tm, 100.0 * overhead,
                100.0 * (on_med / off_med - 1.0), static_cast<unsigned long long>(trec.frames()));
    json::Value tj{json::Object{}};
    tj.set("fill", fill);
    tj.set("overhead", overhead);
    tj.set("repetitions", std::move(pairs));
    rec.set("telemetry_ab", std::move(tj));
    fs::remove(trace);
  }

  // --- Speculative decoding with the MTP block ----------------------------------
  if (!spec.empty()) {
    if (!engine) {
      std::cerr << "--spec needs a GPU configuration\n";
      return 2;
    }
    auto& cs = engine->session();
    const auto eos = tok.find("<|im_end|>").value_or(tok.eos());
    std::string docs = docs_text();
    {
      const auto ids = tok.encode(docs, false);
      docs = tok.decode(std::vector<std::int32_t>(ids.begin(), ids.begin() + std::min<std::size_t>(ids.size(), 1500)));
    }
    const std::vector<std::pair<std::string, std::string>> prompts{
        {"code", "Write a C++17 function that splits one line of CSV into fields, handling quoted fields with "
                 "embedded commas and doubled quotes. Add short comments and a small usage example."},
        {"summary", "Summarise the following text in about 200 words.\n\n" + docs},
        {"prose", "Explain how a hash table resolves collisions. Compare chaining with open addressing and say "
                  "when each is the better choice."}};
    json::Array spec_out;
    const auto greedy = [](const graph_topk& t) { return t.ids[0]; };
    const auto final = [&](std::int32_t t) { return t == eos; };
    for (const auto& [pname, text] : prompts) {
      json::Value msg{json::Object{}};
      msg.set("role", "user");
      msg.set("content", text);
      json::Value messages{json::Array{}};
      messages.push_back(msg);
      doli::tok::Qwen4ChatOptions co;
      co.reasoning_effort = "off";
      co.enable_thinking = false;
      const auto ids = doli::tok::encode_qwen4_chat(tok, messages, co);
      std::vector<std::int32_t> plain_out;
      double plain_tps = 0;
      for (const auto n : spec) {
        cs.reset();
        std::unique_ptr<q4::MtpDrafter> drafter;
        if (n != 0) drafter = std::make_unique<q4::MtpDrafter>(cs);
        doli::mtp::SpecOptions so;
        so.fixed = n >= 0 ? static_cast<int>(n) : -1;
        doli::mtp::Speculator sp(cs, drafter.get(), so);
        auto logits = cs.decode(ids);
        std::vector<std::int32_t> out{
            static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin())};
        const auto t0 = Clock::now();
        while (static_cast<int>(out.size()) < spec_tokens && out.back() != eos) {
          const auto o = sp.next(out.back(), greedy, final);
          out.insert(out.end(), o.begin(), o.end());
        }
        const double secs = since(t0);
        if (static_cast<int>(out.size()) > spec_tokens) out.resize(static_cast<std::size_t>(spec_tokens));
        // The first token came from the prompt's logits.
        const double tps = double(out.size() - 1) / secs;
        const auto& st = sp.stats();
        bool same = true;
        if (n == 0 || plain_out.empty()) {
          if (n == 0) {
            plain_out = out;
            plain_tps = tps;
          }
        } else {
          same = out == plain_out;
        }
        std::printf("spec %s, draft %s: %zu tokens, %.1f tok/s%s, acceptance %.3f, %.2f tokens per round, best "
                    "length %d%s\n",
                    pname.c_str(), n < 0 ? "adaptive" : std::to_string(n).c_str(), out.size(), tps,
                    plain_tps > 0 && n != 0 ? (" (" + std::to_string(tps / plain_tps).substr(0, 4) + "x)").c_str() : "",
                    st.acceptance(), st.rounds ? double(st.emitted) / double(st.rounds) : 1.0, sp.best_length(),
                    same ? "" : ", OUTPUT DIFFERS FROM PLAIN");
        if (!same) ++missing;
        if (n != 0) {
          std::printf("    draft %.2f ms, verify %.2f ms per round; round cost by length:", st.draft_ms, st.verify_ms);
          for (int k = 0; k <= doli::mtp::kMaxDraft; ++k)
            if (st.cost_ms[static_cast<std::size_t>(k)] > 0) std::printf(" %d: %.2f ms", k, st.cost_ms[static_cast<std::size_t>(k)]);
          std::printf("\n");
        }
        std::fflush(stdout);
        json::Value r{json::Object{}};
        r.set("prompt", pname);
        r.set("draft", n);
        r.set("tokens", static_cast<std::int64_t>(out.size()));
        r.set("tok_s", tps);
        r.set("acceptance", st.acceptance());
        r.set("tokens_per_round", st.rounds ? double(st.emitted) / double(st.rounds) : 1.0);
        r.set("same_as_plain", same);
        spec_out.push_back(std::move(r));
      }
    }
    rec.set("spec", std::move(spec_out));
  }

  // --- Prefill rate at depth: one ubatch chunk after a timing fill ---------------
  if (!prefill_at.empty()) {
    // Eight chunks after the fill, so the two stages pipeline as in a real
    // prompt (one chunk alone leaves one card idle half the time).
    constexpr std::int64_t kChunks = 8;
    const auto chunk_ids = tok.encode(filler(), false);
    std::vector<std::int32_t> c(chunk_ids.begin(), chunk_ids.begin() + kChunks * ubatch);
    json::Array pa;
    for (const auto fill : prefill_at) {
      if (fill + 2 * std::int64_t(c.size()) > s.max_ctx()) continue;
      set_position(fill);
      s.decode(std::span<const std::int32_t>(c.data(), static_cast<std::size_t>(ubatch)));  // warm-up chunk
      take_stats();
      const auto t0 = Clock::now();
      s.decode(c);
      const double secs = since(t0);
      std::printf("prefill @%lld: %lld tokens in %.3f s, %.0f tok/s\n", static_cast<long long>(fill),
                  static_cast<long long>(c.size()), secs, double(c.size()) / secs);
      print_stats(take_stats(), double(kChunks));
      json::Value v{json::Object{}};
      v.set("fill", fill);
      v.set("tok_s", double(c.size()) / secs);
      pa.push_back(std::move(v));
    }
    rec.set("prefill_at", std::move(pa));
  }

  // --- Prefill -----------------------------------------------------------------
  if (prefill > 0) {
    const std::string text = filler();
    std::vector<std::int32_t> ids;
    const auto chunk = tok.encode(text, false);
    while (static_cast<std::int64_t>(ids.size()) < prefill) ids.insert(ids.end(), chunk.begin(), chunk.end());
    ids.resize(static_cast<std::size_t>(prefill));
    s.reset();
    const auto t0 = Clock::now();
    s.decode(ids);
    const double secs = since(t0);
    const auto st = take_stats();
    std::printf("prefill %lld tokens: %.1f s, %.0f tok/s\n", static_cast<long long>(prefill), secs,
                double(prefill) / secs);
    print_stats(st, double(prefill) / ubatch);
    json::Value p{json::Object{}};
    p.set("tokens", prefill);
    p.set("seconds", secs);
    p.set("tok_s", double(prefill) / secs);
    p.set("cpu_seconds", st.cpu_expert_seconds);
    prefill_tps = double(prefill) / secs;
    rec.set("prefill", std::move(p));
  }

  // --- Passkeys ----------------------------------------------------------------
  if (passkey > 0) {
    const std::string text = filler();
    const auto chunk = tok.encode(text, false);
    json::Array pk_out;
    // Prompt groups: each fraction alone, or all of them in one prompt.
    std::vector<std::vector<double>> groups;
    if (together) {
      groups.push_back(fractions);
    } else {
      for (const double f : fractions) groups.push_back({f});
    }
    for (const auto& group : groups) {
      const std::int64_t body = passkey - 100;
      std::vector<std::string> keys;
      std::vector<std::int64_t> ats;
      for (const double f : group) {
        keys.push_back(std::to_string(10000 + (static_cast<int>(f * 77777) + 13 * static_cast<int>(keys.size())) % 89999));
        ats.push_back(static_cast<std::int64_t>(f * double(body)));
      }
      // Filler tokens up to each needle, then to the end.
      std::string content = group.size() > 1 ? "There are " + std::to_string(group.size()) +
                                                   " passkeys hidden in the text below.\n\n"
                                             : "There is a passkey hidden in the text below.\n\n";
      const auto per = static_cast<std::int64_t>(chunk.size());
      std::int64_t pos = 0;
      auto fill_to = [&](std::int64_t to) {
        std::vector<std::int32_t> part;
        while (pos < to) {
          const std::int64_t off = pos % per, n = std::min(per - off, to - pos);
          part.insert(part.end(), chunk.begin() + off, chunk.begin() + off + n);
          pos += n;
        }
        content += tok.decode(part);
      };
      for (std::size_t k = 0; k < keys.size(); ++k) {
        fill_to(ats[k]);
        content += "\n\nIMPORTANT: passkey " + (group.size() > 1 ? std::string(1, char('A' + k)) + " " : "") + "is " +
                   keys[k] + ". Remember it.\n\n";
      }
      fill_to(body);
      content += group.size() > 1 ? "\n\nWhat are the passkeys, in order? Reply with only the numbers."
                                  : "\n\nWhat is the passkey? Reply with only the number.";
      json::Value msg{json::Object{}};
      msg.set("role", "user");
      msg.set("content", content);
      json::Value messages{json::Array{}};
      messages.push_back(msg);
      doli::tok::Qwen4ChatOptions co;
      co.reasoning_effort = "off";
      co.enable_thinking = false;
      const auto ids = doli::tok::encode_qwen4_chat(tok, messages, co);
      const auto n = static_cast<std::int64_t>(ids.size());
      if (n + 48 > s.max_ctx()) {
        std::printf("passkey: %lld-token prompt does not fit max_ctx %lld\n", static_cast<long long>(n),
                    static_cast<long long>(s.max_ctx()));
        ++missing;
        continue;
      }
      s.reset();
      const auto t0 = Clock::now();
      auto logits = s.decode(ids);
      const double secs = since(t0);
      const auto st = take_stats();
      std::vector<std::int32_t> out;
      const auto eos = tok.find("<|im_end|>").value_or(tok.eos());
      auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      const auto t1 = Clock::now();
      for (int i = 0; i < 40 && id != eos; ++i) {
        out.push_back(id);
        id = s.step(id, 1).ids[0];
      }
      const double dsecs = since(t1);
      const auto st2 = take_stats();
      const std::string answer = tok.decode(out, false);
      int found_n = 0;
      std::string where;
      for (std::size_t k = 0; k < keys.size(); ++k) {
        const bool f = answer.find(keys[k]) != std::string::npos;
        found_n += f;
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s%s at %.0f%% (token %lld) %s", k ? ", " : "", keys[k].c_str(),
                      100 * group[k], static_cast<long long>(ats[k]), f ? "found" : "MISSING");
        where += buf;
      }
      const bool found = found_n == static_cast<int>(keys.size());
      if (!found) ++missing;
      std::printf("passkey prompt %lld tokens: prefill %.1f s (%.0f tok/s); %s; answer \"%s\" %s\n",
                  static_cast<long long>(n), secs, double(n) / secs, where.c_str(), answer.c_str(),
                  found ? "PASS" : "FAIL");
      print_stats(st, double(n) / ubatch);
      if (!out.empty()) {
        std::printf("  answer decode: %.1f tok/s, %lld K/V blocks in host memory (all QSA layers)\n", double(out.size()) / dsecs,
                    static_cast<long long>(host_blocks()));
        print_stats(st2, double(out.size()));
      }
      json::Value p{json::Object{}};
      p.set("tokens", n);
      json::Array fr;
      for (const double f : group) fr.push_back(f);
      p.set("fractions", std::move(fr));
      p.set("prefill_s", secs);
      p.set("answer", answer);
      p.set("found", found);
      p.set("decode_tok_s", out.empty() ? 0.0 : double(out.size()) / dsecs);
      p.set("host_blocks", host_blocks());
      json::Array dist;
      for (auto v : st.selected_by_distance) dist.push_back(static_cast<std::int64_t>(v));
      p.set("prefill_selected_by_distance", std::move(dist));
      json::Array dist2;
      for (auto v : st2.selected_by_distance) dist2.push_back(static_cast<std::int64_t>(v));
      p.set("decode_selected_by_distance", std::move(dist2));
      p.set("decode_host_rows", static_cast<std::int64_t>(st2.host_rows_read));
      pk_out.push_back(std::move(p));
    }
    rec.set("passkey", std::move(pk_out));
  }
  if (!json_out.empty()) std::ofstream(json_out) << json::dump(rec) << "\n";
  if (history && !hist_rows.empty()) {
    const fs::path hist = fs::path(DOLI_SOURCE_DIR) / "bench" / "history.csv";
    const bool fresh = !fs::exists(hist);
    std::ofstream out(hist, std::ios::app);
    if (fresh) out << "time,build,tool,mode,kv,fill,decode_tok_s,prefill_tokens,prefill_tok_s,t2_mib,config\n";
    char when[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
    const std::string kv = engine ? (engine->mode().kv == doli::cuda::KvFormat::F16  ? "f16"
                                     : engine->mode().kv == doli::cuda::KvFormat::Q8 ? "q8"
                                                                                     : "nvfp4")
                                  : "f16";
    for (const auto& [fill, tps] : hist_rows) {
      out << when << ',' << doli::build_info().git_revision << ",doli-bench-qwen4," << rt.mode() << ',' << kv << ','
          << fill << ',' << tps << ',' << prefill << ',' << prefill_tps << ",0," << config_label << '\n';
    }
  }
  return missing > 0 ? 1 : 0;
}
