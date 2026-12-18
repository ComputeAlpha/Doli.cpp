// doli-validate: runs the CPU reference or the CUDA engine against the
// captured llama.cpp oracle.
//
// For every case in <oracle>/generations:
//   1. renders the prompt (chat format) and tokenizes it; both must match the
//      oracle exactly;
//   2. prefills the oracle's prompt tokens, then feeds the oracle's output
//      tokens one by one (teacher forcing) for --steps steps;
//   3. at each step checks that the arg-max agrees and compares the
//      log-probabilities of the oracle's top-k tokens in three bands:
//        likely   (oracle logprob >= -2): must agree within --tol (0.6 nats)
//        plausible (>= -5):               mean over the steps within
//                                         --tol-plausible-mean (0.3), and every
//                                         step within --tol-plausible (1.2)
//                                         [decision 2026-12-08, was max 0.8]
//        tail     (>= -20):               reported only
//      An arg-max that differs from the oracle's token fails the case only
//      when the oracle preferred its token by at least --min-margin (1.0 nat);
//      flips on closer calls are counted as near-ties. llama.cpp's own CPU and
//      GPU backends disagree at such near-ties; the bounds are about twice
//      their measured spread (docs/reports/m1.1-cpu-reference.md).
//
// Usage:
//   doli-validate <model.gguf> [--oracle DIR] [--case ID]... [--steps N]
//                 [--max-prompt N] [--threads N] [--tol X] [--tol-plausible X] [--json FILE]
//                 [--backend cpu|fastcpu|cuda|dual] [--device N] [--t3] [--kv f16|q8_0] [--ubatch N]
//                 [--mode 32k|64k|128k] [--core-budget-mib N] [--edge-budget-mib N]
//
// The dual backend runs the two-GPU engine (placement plan, pipeline, context
// mode; budgets cap the memory the planner may use, to exercise spill).
// The CUDA backend runs the whole model on one device; expert tensors that do
// not fit stay in mapped host memory (plan M1.2, reduced configuration).
// The fastcpu backend is the CPU runtime (FastCpuSession; Inkling plan H0:
// quantized VNNI kernels on a pinned pool of one thread per physical core;
// Qwen4 plan H1: the reference's arithmetic, so identical logits).
//
// The model's general.architecture picks the graph: inkling2_loop (every
// backend), or qwen4exp (cpu, fastcpu, cuda, dual; its oracle defaults to
// eval/oracle/llamacpp-b13415-qwen4-cpu, the -dev none capture).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "backend/cpu/ops.h"
#include "backend/cpu/thread_pool.h"
#include "common/build_info.h"
#include "common/json.h"
#include "common/json_writer.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cpu_session.h"
#include "graph/inkling2_loop/fast_cpu_session.h"
#include "graph/inkling2_loop/model.h"
#include "graph/inkling2_loop/session.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/fast_cpu_session.h"
#ifdef DOLI_WITH_CUDA
#include "graph/qwen4/cuda_session.h"
#include "graph/qwen4/engine.h"
#endif
#include "graph/qwen4/model.h"
#ifdef DOLI_WITH_CUDA
#include "backend/cuda/device.h"
#include "graph/inkling2_loop/cuda_model.h"
#include "graph/inkling2_loop/cuda_session.h"
#include "graph/inkling2_loop/engine.h"
#endif
#include "tokenizer/chat_template.h"
#include "tokenizer/qwen4_chat.h"
#include "tokenizer/tokenizer.h"

namespace fs = std::filesystem;
namespace json = doli::json;

namespace {

struct Args {
  fs::path model;
  fs::path oracle;
  std::vector<std::string> cases;
  int steps = 16;
  long max_prompt = 1024;
  int threads = 0;
  double tol = 0.6;            // likely band
  double tol_plausible = 1.2;       // plausible band, per step
  double tol_plausible_mean = 0.3;  // plausible band, mean over the case's steps
  double min_margin = 1.0;     // oracle top-1 lead that makes an arg-max flip a failure
  fs::path json_out;
  std::string dump_layers;  // raw text: print per-layer stats instead of validating
  fs::path dump_dir;        // with --dump-layers (qwen4exp): also write each stage as raw f32
  bool dump_special = false;  // with --dump-layers: parse special tokens in TEXT
  fs::path dump_inject;       // with --dump-layers (qwen4exp): l_last-N.f32 from tensor_dump
  std::string backend = "cpu";
  std::string reference = "oracle";  // "cpu": judge against the CPU reference instead
  int device = 0;
  std::string kv = "f16";
  bool kv_set = false;  // dual backend: override the mode's KV precision
  int ubatch = 0;       // 0: backend default
  bool t3 = false;      // cuda backend: CPU-executed experts for host-resident layers
  std::string mode = "64k";
  bool mode_set = false;
  long core_budget_mib = 0, edge_budget_mib = 0;
  // qwen4exp (Q3)
  std::string usage_table;  // expert usage ranking for placement
  std::string idx;          // qwen4exp: indexer key format (f16, fp8; default the mode's)
  std::string cold = "t3";  // cold experts: t3 (CPU) or t2 (read across PCIe)
  int split = -1;
  long vram_rows = -1;
  bool selection_stats = false;
};

[[noreturn]] void usage() {
  std::cerr
      << "usage: doli-validate <model.gguf> [--oracle DIR] [--case ID]... [--steps N]\n"
         "                     [--max-prompt N] [--threads N] [--tol X] [--tol-plausible X]\n"
         "                     [--tol-plausible-mean X] [--min-margin X] [--json FILE]\n"
         "                     [--reference oracle|cpu]\n"
         "                     [--backend cpu|fastcpu|cuda|dual] [--device N] [--t3] [--kv f16|q8_0] [--ubatch "
         "N]\n"
         "                     [--mode 32k|64k|128k] [--core-budget-mib N] [--edge-budget-mib N]\n"
         "                     qwen4exp: [--mode 64k|256k|1m] [--kv f16|q8|nvfp4] [--idx f16|fp8]\n"
         "                               [--usage FILE] [--cold t3|t2] [--split N]\n"
         "                               [--vram-rows N] [--selection-stats]\n"
         "       doli-validate <model.gguf> --dump-layers TEXT   (per-layer sums, slot order "
         "as llama.cpp)\n"
         "                     [--dump-dir DIR] [--dump-special] (qwen4exp: raw f32 per stage;\n"
         "                                                       special tokens in TEXT)\n"
         "                     [--dump-inject DIR]  (qwen4exp: each layer reads DIR/l_last-N.f32,\n"
         "                                           llama.cpp's residual, to test layers singly)\n";
  std::exit(2);
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (s == "--oracle") {
      a.oracle = next();
    } else if (s == "--case") {
      a.cases.push_back(next());
    } else if (s == "--steps") {
      a.steps = std::stoi(next());
    } else if (s == "--max-prompt") {
      a.max_prompt = std::stol(next());
    } else if (s == "--threads") {
      a.threads = std::stoi(next());
    } else if (s == "--tol") {
      a.tol = std::stod(next());
    } else if (s == "--min-margin") {
      a.min_margin = std::stod(next());
    } else if (s == "--tol-plausible") {
      a.tol_plausible = std::stod(next());
    } else if (s == "--tol-plausible-mean") {
      a.tol_plausible_mean = std::stod(next());
    } else if (s == "--reference") {
      a.reference = next();
      if (a.reference != "oracle" && a.reference != "cpu") usage();
    } else if (s == "--json") {
      a.json_out = next();
    } else if (s == "--mode") {
      a.mode = next();
      a.mode_set = true;
    } else if (s == "--usage") {
      a.usage_table = next();
    } else if (s == "--cold") {
      a.cold = next();
      if (a.cold != "t2" && a.cold != "t3") usage();
    } else if (s == "--split") {
      a.split = std::stoi(next());
    } else if (s == "--vram-rows") {
      a.vram_rows = std::stol(next());
    } else if (s == "--selection-stats") {
      a.selection_stats = true;
    } else if (s == "--core-budget-mib") {
      a.core_budget_mib = std::stol(next());
    } else if (s == "--edge-budget-mib") {
      a.edge_budget_mib = std::stol(next());
    } else if (s == "--backend") {
      a.backend = next();
    } else if (s == "--device") {
      a.device = std::stoi(next());
    } else if (s == "--kv") {
      a.kv = next();
      a.kv_set = true;
    } else if (s == "--idx") {
      a.idx = next();
    } else if (s == "--t3") {
      a.t3 = true;
    } else if (s == "--ubatch") {
      a.ubatch = std::stoi(next());
    } else if (s == "--dump-layers") {
      a.dump_layers = next();
    } else if (s == "--dump-dir") {
      a.dump_dir = next();
    } else if (s == "--dump-special") {
      a.dump_special = true;
    } else if (s == "--dump-inject") {
      a.dump_inject = next();
    } else if (!s.empty() && s[0] == '-') {
      usage();
    } else if (a.model.empty()) {
      a.model = s;
    } else {
      usage();
    }
  }
  if (a.model.empty()) usage();
  if (a.backend != "cpu" && a.backend != "fastcpu" && a.backend != "cuda" && a.backend != "dual") usage();
  if (a.kv != "f16" && a.kv != "q8_0" && a.kv != "q8" && a.kv != "nvfp4") usage();
  return a;
}

// The captured oracle for a model architecture (--oracle overrides).
fs::path default_oracle(const std::string& arch) {
  const fs::path root = fs::path(DOLI_SOURCE_DIR) / "eval" / "oracle";
  return arch == "qwen4exp" ? root / "llamacpp-b13415-qwen4-cpu" : root / "llamacpp-b12779";
}

std::vector<fs::path> case_files(const fs::path& oracle) {
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(oracle / "generations")) files.push_back(e.path());
  std::sort(files.begin(), files.end());
  return files;
}

std::string read_file(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// A session owned elsewhere (the dual engine's), reset for each case.
class Borrowed final : public doli::graph::Session {
 public:
  explicit Borrowed(doli::graph::Session& s) : s_(s) { s_.reset(); }
  std::vector<float> decode(std::span<const std::int32_t> t, bool all) override {
    return s_.decode(t, all);
  }
  void reset() override { s_.reset(); }
  std::int64_t n_past() const noexcept override { return s_.n_past(); }

 private:
  doli::graph::Session& s_;
};

std::vector<std::int32_t> ids(const json::Value& arr) {
  std::vector<std::int32_t> out;
  for (const auto& v : arr.as_array()) out.push_back(static_cast<std::int32_t>(v.as_int()));
  return out;
}

// log-softmax of the logits at the given ids.
struct LogProbs {
  std::vector<float> logits;
  double log_z = 0;
  int argmax = 0;

  explicit LogProbs(std::vector<float> l) : logits(std::move(l)) {
    float mx = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
      if (logits[i] > mx) {
        mx = logits[i];
        argmax = static_cast<int>(i);
      }
    }
    double s = 0;
    for (float v : logits) s += std::exp(static_cast<double>(v) - mx);
    log_z = mx + std::log(s);
  }
  double at(int id) const { return logits[static_cast<std::size_t>(id)] - log_z; }
};

struct StepResult {
  int oracle_token = 0;
  int our_argmax = 0;
  double d_likely = 0, d_plausible = 0, d_tail = 0;  // max |delta| per band
  double top1_delta = 0;  // our logprob - oracle logprob of the oracle's top token
  std::vector<std::pair<int, double>> ours_top;  // our logprob of each oracle top-k id
};

struct CaseResult {
  std::string id;
  bool prompt_text_ok = true;
  bool prompt_tokens_ok = true;
  std::string skipped;
  long n_prompt = 0;
  double prefill_s = 0;
  double decode_s_per_token = 0;
  std::vector<StepResult> steps;
  int first_mismatch = -1;  // first step whose arg-max differs from the oracle's token
  int near_tie_flips = 0;   // arg-max flips where the oracle's lead was < min_margin
  int decisive_flips = 0;   // arg-max flips where it was >= min_margin
  double worst_likely = 0, worst_plausible = 0, worst_tail = 0;
  double mean_plausible = 0;
};

// Renders a case's chat messages with the model's chat format.
using Renderer = std::function<std::string(const json::Value& c)>;
using SessionFactory = std::function<std::unique_ptr<doli::graph::Session>(std::int64_t max_ctx)>;

// Runs every selected case: prompt checks, prefill, teacher-forced steps.
// make_ref (optional): the --reference cpu session that replaces the oracle.
std::vector<CaseResult> run_cases(const Args& args, const std::vector<fs::path>& files,
                                  const doli::tok::Tokenizer& tokenizer, const Renderer& render,
                                  const SessionFactory& make_session,
                                  const SessionFactory& make_ref, bool& all_ok) {
  all_ok = true;
  std::vector<CaseResult> results;
  for (const auto& path : files) {
    const auto g = json::parse(read_file(path));
    const auto& c = g.at("case");
    CaseResult r;
    r.id = c.at("id").as_string();
    if (!args.cases.empty() &&
        std::find(args.cases.begin(), args.cases.end(), r.id) == args.cases.end())
      continue;

    // 1. Prompt text and tokens.
    const std::string& oracle_text = g.at("prompt_text").as_string();
    if (c.at("kind").as_string() == "chat") {
      bool long_input = false;
      for (const auto& m : c.at("messages").as_array()) long_input |= m.at("content").is_object();
      if (!long_input) r.prompt_text_ok = render(c) == oracle_text;
    } else {
      r.prompt_text_ok = c.at("text").as_string() == oracle_text;
    }
    const auto prompt = ids(g.at("prompt_tokens"));
    r.prompt_tokens_ok = tokenizer.encode(oracle_text, true) == prompt;
    r.n_prompt = static_cast<long>(prompt.size());

    // 2-3. Logits.
    if (r.n_prompt > args.max_prompt) {
      r.skipped = "prompt longer than --max-prompt";
    } else {
      const auto& steps = g.at("steps").as_array();
      const int n_steps = std::min<int>(args.steps, static_cast<int>(steps.size()));
      const auto session_ptr = make_session(r.n_prompt + n_steps + 1);
      auto& session = *session_ptr;

      const auto t0 = std::chrono::steady_clock::now();
      auto logits = session.decode(prompt);
      const auto t1 = std::chrono::steady_clock::now();
      r.prefill_s = std::chrono::duration<double>(t1 - t0).count();

      // --reference cpu: the same teacher-forced steps on the CPU reference;
      // its log-probs of the oracle's top-k ids replace the oracle's values.
      std::unique_ptr<doli::graph::Session> ref_session;
      std::vector<float> ref_logits;
      if (make_ref) {
        ref_session = make_ref(r.n_prompt + n_steps + 1);
        ref_logits = ref_session->decode(prompt);
      }

      for (int s = 0; s < n_steps; ++s) {
        const auto& st = steps[static_cast<std::size_t>(s)];
        const LogProbs lp(std::move(logits));
        StepResult sr;
        sr.oracle_token = static_cast<int>(st.at("id").as_int());
        sr.our_argmax = lp.argmax;
        json::Value ref_top_v;
        if (ref_session) {
          const LogProbs rp(std::move(ref_logits));
          std::vector<std::pair<int, double>> v;
          for (const auto& e : st.at("top").as_array()) {
            const int id = static_cast<int>(e.at(0).as_int());
            v.emplace_back(id, rp.at(id));
          }
          if (std::none_of(v.begin(), v.end(), [&](const auto& e) { return e.first == rp.argmax; }))
            v.emplace_back(rp.argmax, rp.at(rp.argmax));
          std::sort(v.begin(), v.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });
          json::Array arr;
          for (const auto& [id, l] : v) arr.push_back(json::Array{json::Value(id), json::Value(l)});
          ref_top_v = json::Value(std::move(arr));
          sr.oracle_token = rp.argmax;  // judged against the reference's pick
        }
        const auto& top = ref_session ? ref_top_v.as_array() : st.at("top").as_array();
        for (std::size_t k = 0; k < top.size(); ++k) {
          const int id = static_cast<int>(top[k].at(0).as_int());
          const double d = lp.at(id) - top[k].at(1).as_double();
          sr.ours_top.emplace_back(id, lp.at(id));
          if (k == 0) sr.top1_delta = d;
          // Ignore tokens the oracle itself puts below e^-20: their exact value
          // carries no information and depends on accumulation order.
          const double ref = top[k].at(1).as_double();
          if (ref >= -2.0) sr.d_likely = std::max(sr.d_likely, std::abs(d));
          if (ref >= -5.0) sr.d_plausible = std::max(sr.d_plausible, std::abs(d));
          if (ref >= -20.0) sr.d_tail = std::max(sr.d_tail, std::abs(d));
        }
        if (sr.our_argmax != sr.oracle_token) {
          if (r.first_mismatch < 0) r.first_mismatch = s;
          const double margin =
              top.size() > 1 ? top[0].at(1).as_double() - top[1].at(1).as_double() : 99.0;
          (margin >= args.min_margin ? r.decisive_flips : r.near_tie_flips)++;
        }
        r.worst_likely = std::max(r.worst_likely, sr.d_likely);
        r.worst_plausible = std::max(r.worst_plausible, sr.d_plausible);
        r.worst_tail = std::max(r.worst_tail, sr.d_tail);
        r.steps.push_back(sr);
        if (s + 1 < n_steps) {
          const auto next = static_cast<std::int32_t>(st.at("id").as_int());  // teacher forcing
          logits = session.decode(std::span<const std::int32_t>(&next, 1));
          if (ref_session)
            ref_logits = ref_session->decode(std::span<const std::int32_t>(&next, 1));
        }
      }
      const auto t2 = std::chrono::steady_clock::now();
      if (n_steps > 1)
        r.decode_s_per_token = std::chrono::duration<double>(t2 - t1).count() / (n_steps - 1);
    }

    if (!r.steps.empty()) {
      double sum = 0;
      for (const auto& st : r.steps) sum += st.d_plausible;
      r.mean_plausible = sum / static_cast<double>(r.steps.size());
    }
    const bool ok = r.prompt_text_ok && r.prompt_tokens_ok &&
                    (!r.skipped.empty() || (r.decisive_flips == 0 && r.worst_likely <= args.tol &&
                                            r.worst_plausible <= args.tol_plausible &&
                                            r.mean_plausible <= args.tol_plausible_mean));
    all_ok &= ok;
    std::fprintf(stderr, "%-22s %s  prompt %5ld tok  text %s  tokens %s", r.id.c_str(),
                 ok ? "PASS" : "FAIL", r.n_prompt, r.prompt_text_ok ? "ok" : "DIFF",
                 r.prompt_tokens_ok ? "ok" : "DIFF");
    if (!r.skipped.empty()) {
      std::fprintf(stderr, "  (logits skipped: %s)\n", r.skipped.c_str());
    } else {
      std::fprintf(stderr,
                   "  steps %zu  argmax %s  |dlogp| likely %.3f plausible %.3f (mean %.3f) tail "
                   "%.3f  prefill "
                   "%.1fs  decode %.2fs/tok\n",
                   r.steps.size(),
                   r.first_mismatch < 0 ? "all match"
                                        : ("first flip at " + std::to_string(r.first_mismatch) +
                                           " (" + std::to_string(r.near_tie_flips) + " near-tie, " +
                                           std::to_string(r.decisive_flips) + " decisive)")
                                              .c_str(),
                   r.worst_likely, r.worst_plausible, r.mean_plausible, r.worst_tail, r.prefill_s,
                   r.decode_s_per_token);
    }
    results.push_back(std::move(r));
  }

  return results;
}

// Writes --json: settings, then per case and step.
void write_json(const Args& args, const std::vector<CaseResult>& results,
                const std::function<void(doli::JsonWriter&)>& extra) {
  if (!args.json_out.empty()) {
    doli::JsonWriter w;
    w.begin_object();
    w.field("tool", "doli-validate");
    w.field("build", doli::build_info().git_revision);
    w.field("backend", args.backend);
    w.field("reference", args.reference);
    if (extra) extra(w);
    if (args.backend == "cuda") {
      w.field("device", args.device);
      w.field("kv", args.kv);
    }
    w.field("tol_likely", args.tol);
    w.field("tol_plausible", args.tol_plausible);
    w.field("tol_plausible_mean", args.tol_plausible_mean);
    w.field("min_margin", args.min_margin);
    w.key("cases").begin_array();
    for (const auto& r : results) {
      w.begin_object();
      w.field("id", r.id);
      w.field("prompt_text_ok", r.prompt_text_ok);
      w.field("prompt_tokens_ok", r.prompt_tokens_ok);
      w.field("n_prompt", static_cast<std::int64_t>(r.n_prompt));
      if (!r.skipped.empty()) w.field("skipped", r.skipped);
      w.field("first_mismatch", r.first_mismatch);
      w.field("near_tie_flips", r.near_tie_flips);
      w.field("decisive_flips", r.decisive_flips);
      w.field("max_delta_likely", r.worst_likely);
      w.field("max_delta_plausible", r.worst_plausible);
      w.field("mean_delta_plausible", r.mean_plausible);
      w.field("max_delta_tail", r.worst_tail);
      w.field("prefill_s", r.prefill_s);
      w.field("decode_s_per_token", r.decode_s_per_token);
      w.key("steps").begin_array();
      for (const auto& s : r.steps) {
        w.begin_object();
        w.field("oracle", s.oracle_token);
        w.field("ours", s.our_argmax);
        w.field("d_likely", s.d_likely);
        w.field("d_plausible", s.d_plausible);
        w.field("d_tail", s.d_tail);
        w.field("top1_delta", s.top1_delta);
        w.key("ours_top").begin_array();
        for (const auto& [id, l] : s.ours_top) w.begin_array().value(id).value(l).end_array();
        w.end_array();
        w.end_object();
      }
      w.end_array();
      w.end_object();
    }
    w.end_array();
    w.end_object();
    std::ofstream(args.json_out) << w.str() << "\n";
  }
}

// Qwen4 (spec qwen4 14, Q1): the CPU reference against the b13415 oracle.
int run_qwen4(const Args& args, const doli::gguf::GgufFile& file,
              const doli::tok::Tokenizer& tokenizer) {
  if (args.backend != "cpu" && args.backend != "fastcpu" && args.backend != "cuda" && args.backend != "dual") {
    std::cerr << "qwen4exp: --backend cpu, fastcpu, cuda or dual\n";
    return 2;
  }
  const auto model = doli::qwen4::Model::load(file);
  doli::cpu::ThreadPool pool(args.threads);
  std::cerr << "qwen4exp, threads: " << pool.size() << "\n";
  // DOLI_QWEN4_GGML_ROUNDING (debug): round activations as llama.cpp's CPU
  // backend does (CpuSession::Options::ggml_rounding).
  const bool ggml_rounding = std::getenv("DOLI_QWEN4_GGML_ROUNDING") != nullptr;
  if (ggml_rounding) std::cerr << "qwen4exp: ggml activation rounding on (debug, cpu only)\n";
  const auto make_cpu = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::graph::Session> {
    doli::qwen4::CpuSession::Options so;
    so.max_ctx = max_ctx;
    if (args.ubatch > 0) so.ubatch = args.ubatch;
    so.ggml_rounding = ggml_rounding;
    return std::make_unique<doli::qwen4::CpuSession>(model, pool, so);
  };
  // The fast CPU session (configuration D, H1): the reference's arithmetic.
  const auto make_fast = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::graph::Session> {
    doli::qwen4::FastCpuSession::Options so;
    so.max_ctx = max_ctx;
    if (args.ubatch > 0) so.ubatch = args.ubatch;
    return std::make_unique<doli::qwen4::FastCpuSession>(model, pool, so);
  };

#ifdef DOLI_WITH_CUDA
  // CUDA (Q3): the engine plans the stages (--backend cuda: one card,
  // --device; dual: Titan V then 3080 Ti) and the per-expert placement for
  // the mode's cache formats, sized for the longest case of the run (or the
  // dump prompt). Cold experts run on the CPU (--cold t3) or are read
  // across PCIe (t2).
  std::unique_ptr<doli::qwen4::Engine> engine;
  const auto ensure_engine = [&](std::int64_t max_ctx, int ubatch) {
    if (engine) return;
    doli::qwen4::Engine::Options eo;
    eo.mode = args.mode_set ? args.mode : "64k";
    eo.max_ctx = max_ctx;
    eo.vram_rows = args.vram_rows;
    if (args.kv_set) eo.kv = args.kv;
    eo.idx = args.idx;
    eo.ubatch = ubatch;
    if (args.backend == "cuda") eo.devices = {args.device};
    eo.split = args.split;
    // Doli's own usage table by default; "uniform" for none.
    eo.usage = args.usage_table;
    if (eo.usage.empty()) {
      const auto def = fs::path(DOLI_SOURCE_DIR) / "bench" / "calibration" / "qwen4-usage-doli.json";
      if (fs::exists(def)) eo.usage = def.string();
    } else if (eo.usage == "uniform") {
      eo.usage.clear();
    }
    eo.cold = args.cold == "t2" ? doli::qwen4::ColdPath::kT2 : doli::qwen4::ColdPath::kT3;
    // DOLI_QWEN4_FP16_ACTIVATIONS (comparison): prefill GEMMs round the
    // activations to FP16, as Inkling's do (CudaModel::Options).
    eo.split_activations = std::getenv("DOLI_QWEN4_FP16_ACTIVATIONS") == nullptr;
    eo.selection_stats = args.selection_stats;
    if (args.backend == "cuda") {
      eo.budgets = {static_cast<std::size_t>(args.core_budget_mib) << 20};
    } else {
      eo.budgets = {static_cast<std::size_t>(args.edge_budget_mib) << 20,
                    static_cast<std::size_t>(args.core_budget_mib) << 20};
    }
    engine = std::make_unique<doli::qwen4::Engine>(model, eo);
    std::cerr << "mode " << engine->mode().name << ", ctx " << engine->session().max_ctx() << ", ubatch "
              << engine->session_options().ubatch << ", cold experts " << args.cold << ", prefill activations "
              << (eo.split_activations ? "split (f32)" : "fp16") << ", load " << engine->load_seconds()
              << " s\nplan " << engine->plan().to_json() << "\n";
  };
  std::int64_t cuda_ctx = 0;  // the session size the engine was planned for
  const auto make_cuda = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::graph::Session> {
    ensure_engine(std::max(max_ctx, cuda_ctx), args.ubatch);  // 0: the engine's choice
    if (engine->session().max_ctx() < max_ctx) throw std::runtime_error("qwen4: case longer than the engine's context");
    return std::make_unique<Borrowed>(engine->session());
  };
#endif
#ifdef DOLI_WITH_CUDA
  const SessionFactory make_session = args.backend == "cuda" || args.backend == "dual" ? SessionFactory(make_cuda)
                                      : args.backend == "fastcpu"                     ? SessionFactory(make_fast)
                                                                                      : SessionFactory(make_cpu);
#else
  if (args.backend == "cuda" || args.backend == "dual") {
    std::cerr << "built without CUDA\n";
    return 2;
  }
  const SessionFactory make_session = args.backend == "fastcpu" ? SessionFactory(make_fast) : SessionFactory(make_cpu);
#endif

  if (!args.dump_layers.empty()) {
    // Per-layer stats of the hc residual, to set beside llama.cpp's eval
    // callback (l_last-N, result_norm) when hunting a mismatch.
    const auto toks = tokenizer.encode(args.dump_layers, args.dump_special);
    if (!args.dump_dir.empty()) fs::create_directories(args.dump_dir);
    const auto hook = [&](const char* stage, int layer, float* x, std::int64_t T, std::int64_t W) {
      if (!args.dump_dir.empty()) {
        // <stage>-<layer>.f32: T rows of W floats, the layout llama.cpp's
        // tensors have (bench/oracle/tensor_dump.cpp --out writes the same).
        std::ofstream f(args.dump_dir / (std::string(stage) + "-" + std::to_string(layer) + ".f32"),
                        std::ios::binary);
        f.write(reinterpret_cast<const char*>(x), static_cast<std::streamsize>(T * W * sizeof(float)));
      }
      if (!args.dump_inject.empty() && std::strcmp(stage, "l_out") == 0) {
        // Replace this layer's output with llama.cpp's (after it was dumped
        // above), so the next layer runs on the oracle's input. llama.cpp
        // keeps only the last token at its final layer: skipped there.
        std::ifstream f(args.dump_inject / ("l_last-" + std::to_string(layer) + ".f32"), std::ios::binary);
        std::vector<float> in(static_cast<std::size_t>(T * W));
        if (f.read(reinterpret_cast<char*>(in.data()), static_cast<std::streamsize>(in.size() * sizeof(float))))
          std::copy(in.begin(), in.end(), x);
      }
      double sum = 0;
      for (std::int64_t i = 0; i < T * W; ++i) sum += x[i];
      const float* last = x + (T - 1) * W;
      std::printf("%s %d sum %.6f first %.4f %.4f %.4f last %.4f %.4f %.4f\n", stage, layer, sum, x[0],
                  x[1], x[2], last[W - 3], last[W - 2], last[W - 1]);
    };
    const auto n = static_cast<std::int64_t>(toks.size());
#ifdef DOLI_WITH_CUDA
    if (args.backend == "cuda" || args.backend == "dual") {
      // One chunk, so each stage is traced once over every token.
      ensure_engine(n + 1, static_cast<int>(n));
      engine->session().set_trace(hook);
      engine->session().decode(toks);
      return 0;
    }
#endif
    {
      doli::qwen4::CpuSession::Options so;
      so.max_ctx = n + 1;
      so.ubatch = static_cast<int>(n);
      so.ggml_rounding = ggml_rounding;
      doli::qwen4::CpuSession session(model, pool, so);
      session.set_trace(hook);
      session.decode(toks);
    }
    return 0;
  }

  const Renderer render = [](const json::Value& c) {
    doli::tok::Qwen4ChatOptions o;
    if (const auto* e = c.find("reasoning_effort")) o.reasoning_effort = *e;
    if (const auto* e = c.find("enable_thinking")) o.enable_thinking = *e;
    if (const auto* t = c.find("tools")) o.tools = *t;
    return doli::tok::render_qwen4_chat(c.at("messages"), o);
  };
  const auto files = case_files(args.oracle.empty() ? default_oracle("qwen4exp") : args.oracle);
#ifdef DOLI_WITH_CUDA
  // The largest context any selected case needs decides the session size
  // the weights are planned around.
  for (const auto& path : files) {
    const auto g = json::parse(read_file(path));
    const auto id = g.at("case").at("id").as_string();
    if (!args.cases.empty() && std::find(args.cases.begin(), args.cases.end(), id) == args.cases.end()) continue;
    const auto n = static_cast<std::int64_t>(g.at("prompt_tokens").as_array().size());
    if (n <= args.max_prompt) cuda_ctx = std::max(cuda_ctx, n + args.steps + 1);
  }
#endif
  bool all_ok = true;
  const auto results =
      run_cases(args, files, tokenizer, render, make_session,
                args.reference == "cpu" ? SessionFactory(make_cpu) : nullptr, all_ok);
  if (!args.json_out.empty()) {
    write_json(args, results, [&](doli::JsonWriter& w) {
      w.field("model", "qwen4exp");
#ifdef DOLI_WITH_CUDA
      if (engine) {
        w.field("mode", engine->mode().name);
        w.field("kv_format", std::string(engine->mode().kv == doli::cuda::KvFormat::F16  ? "f16"
                                         : engine->mode().kv == doli::cuda::KvFormat::Q8 ? "q8"
                                                                                         : "nvfp4"));
        w.field("idx_format", std::string(engine->mode().idx == doli::cuda::IdxFormat::FP8 ? "fp8" : "f16"));
        w.field("host_experts", static_cast<std::int64_t>(engine->plan().host_experts));
        w.field("resident_decode_share", engine->plan().resident_decode_share);
        w.field("cold", args.cold);
      }
#endif
    });
  }
  std::cerr << (all_ok ? "ALL PASS" : "FAILURES") << "\n";
  return all_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse_args(argc, argv);
  std::cerr << "doli-validate " << doli::build_info().version << " ("
            << doli::build_info().git_revision << ")\n";

  const auto file = doli::gguf::GgufFile::open(args.model);
  const auto tokenizer = doli::tok::Tokenizer::from_gguf(file);
  if (file.require_string("general.architecture") == "qwen4exp") return run_qwen4(args, file, tokenizer);
  const auto model = doli::inkling::Model::load(file);
  doli::cpu::ThreadPool pool(args.threads);
  std::cerr << "threads: " << pool.size() << "\n";

  if (!args.dump_layers.empty()) {
    const auto toks = tokenizer.encode(args.dump_layers, args.dump_special);
    doli::inkling::CpuSession::Options so;
    so.max_ctx = static_cast<std::int64_t>(toks.size()) + 1;
    so.ubatch = static_cast<int>(toks.size());
    doli::inkling::CpuSession session(model, pool, so);
    const auto& hp = model.hp;
    session.set_trace([&](const char* stage, int visit, const float* x, std::int64_t T) {
      // Visit order -> llama.cpp cache slot (its l_out-N numbering).
      int slot = visit;
      const int core_end = hp.loop_end, len = hp.loop_len();
      if (visit >= core_end && visit < core_end + (hp.loop_passes - 1) * len) {
        slot = hp.n_layer + (visit - core_end);
      } else if (visit >= core_end + (hp.loop_passes - 1) * len) {
        slot = core_end + (visit - core_end - (hp.loop_passes - 1) * len);
      }
      // llama.cpp keeps only the last token's row for result_norm.
      const bool last_only = std::string(stage) == "result_norm";
      if (last_only) {
        x += (T - 1) * hp.n_embd;
        T = 1;
      }
      double sum = 0;
      for (std::int64_t i = 0; i < T * hp.n_embd; ++i) sum += x[i];
      const float* last = x + (T - 1) * hp.n_embd;
      std::printf("%s %d visit %d sum %.6f first %.4f %.4f %.4f last %.4f %.4f %.4f\n", stage, slot,
                  visit, sum, x[0], x[1], x[2], last[hp.n_embd - 3], last[hp.n_embd - 2],
                  last[hp.n_embd - 1]);
    });
    session.decode(toks);
    return 0;
  }

  const auto files = case_files(args.oracle.empty() ? default_oracle("inkling2_loop") : args.oracle);

  // Session factory for the chosen backend.
  std::function<std::unique_ptr<doli::inkling::Session>(std::int64_t)> make_session;
#ifdef DOLI_WITH_CUDA
  std::unique_ptr<doli::inkling::CudaModel> cuda_model;
  doli::inkling::CudaSession::Options cuda_opt;
  std::unique_ptr<doli::inkling::Engine> engine;
#endif
  if (args.backend == "dual") {
#ifdef DOLI_WITH_CUDA
    doli::inkling::Engine::Options eo;
    eo.mode = args.mode;
    if (args.kv_set)
      eo.global_kv = args.kv == "q8_0" ? doli::kv::Storage::Q8_0 : doli::kv::Storage::F16;
    if (args.ubatch > 0) eo.ubatch = args.ubatch;
    eo.core_budget = static_cast<std::size_t>(args.core_budget_mib) << 20;
    eo.edge_budget = static_cast<std::size_t>(args.edge_budget_mib) << 20;
    engine = std::make_unique<doli::inkling::Engine>(model, eo);
    std::cerr << "plan: " << engine->plan().to_json() << "\n";
    std::cerr << "loaded in " << engine->last_load_seconds() << " s\n";
    make_session = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::inkling::Session> {
      if (max_ctx > engine->mode().max_ctx)
        throw std::length_error("case exceeds the context mode");
      return std::make_unique<Borrowed>(engine->session());
    };
#else
    std::cerr << "this build has no CUDA backend\n";
    return 2;
#endif
  } else if (args.backend == "fastcpu") {
    // The CPU runtime (plan H0): its own pinned pool, one thread per core.
    static doli::cpu::ThreadPool fast_pool(0, {doli::cpu::core_cpus(), 200});
    make_session = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::inkling::Session> {
      doli::inkling::FastCpuSession::Options so;
      so.max_ctx = max_ctx;
      if (args.ubatch > 0) so.ubatch = args.ubatch;
      return std::make_unique<doli::inkling::FastCpuSession>(model, fast_pool, so);
    };
  } else if (args.backend == "cpu") {
    make_session = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::inkling::Session> {
      doli::inkling::CpuSession::Options so;
      so.max_ctx = max_ctx;
      if (args.ubatch > 0) so.ubatch = args.ubatch;
      return std::make_unique<doli::inkling::CpuSession>(model, pool, so);
    };
  } else {
#ifdef DOLI_WITH_CUDA
    // Largest context any selected case needs decides the KV reservation.
    std::int64_t ctx_needed = 1;
    for (const auto& path : files) {
      const auto g = json::parse(read_file(path));
      const auto id = g.at("case").at("id").as_string();
      if (!args.cases.empty() &&
          std::find(args.cases.begin(), args.cases.end(), id) == args.cases.end())
        continue;
      const auto n = static_cast<std::int64_t>(g.at("prompt_tokens").as_array().size());
      if (n <= args.max_prompt) ctx_needed = std::max(ctx_needed, n + args.steps + 1);
    }
    doli::cuda::pin_device_order();
    const auto devs = doli::cuda::enumerate_devices();
    if (args.device < 0 || args.device >= static_cast<int>(devs.size())) {
      std::cerr << "no CUDA device " << args.device << "\n";
      return 2;
    }
    const auto& dev = devs[static_cast<std::size_t>(args.device)];
    cuda_opt.max_ctx = ctx_needed;
    if (args.ubatch > 0) cuda_opt.ubatch = args.ubatch;
    cuda_opt.global_kv = args.kv == "q8_0" ? doli::kv::Storage::Q8_0 : doli::kv::Storage::F16;
    static std::unique_ptr<doli::cpu::ThreadPool> t3_pool;
    if (args.t3) {
      t3_pool = std::make_unique<doli::cpu::ThreadPool>(
          0, doli::cpu::ThreadPool::Options{doli::cpu::core_cpus(), 200});
      cuda_opt.t3_pool = t3_pool.get();
      cuda_opt.stage_min_tokens = cuda_opt.ubatch + 1;  // every chunk, as the runtime does
    }
    {
      const std::size_t reserve = doli::inkling::CudaSession::device_reserve(model, cuda_opt);
      const std::size_t budget = dev.free_bytes > reserve ? dev.free_bytes - reserve : 0;
      doli::inkling::CudaModel::Options mo;
      mo.device = dev.index;
      mo.host_expert_layers = doli::inkling::CudaModel::choose_host_experts(model, budget);
      cuda_model = std::make_unique<doli::inkling::CudaModel>(model, mo);
      std::cerr << "device " << dev.index << ": " << dev.name << ", weights "
                << (cuda_model->device_bytes >> 20) << " MiB on device, "
                << (cuda_model->host_bytes >> 20) << " MiB in host memory (experts of layers";
      for (int l : mo.host_expert_layers) std::cerr << " " << l;
      std::cerr << "), kv " << args.kv << ", ubatch " << cuda_opt.ubatch << "\n";
    }
    make_session = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::inkling::Session> {
      auto o = cuda_opt;
      o.max_ctx = max_ctx;
      return std::make_unique<doli::inkling::CudaSession>(*cuda_model, o);
    };
#else
    std::cerr << "this build has no CUDA backend\n";
    return 2;
#endif
  }

  bool all_ok = true;
  const Renderer render = [](const json::Value& c) {
    doli::tok::ChatOptions o;
    if (const auto* e = c.find("reasoning_effort")) o.reasoning_effort = *e;
    if (const auto* t = c.find("tools")) o.tools = *t;
    return doli::tok::render_chat(c.at("messages"), o);
  };
  SessionFactory make_ref;
  if (args.reference == "cpu") {
    make_ref = [&](std::int64_t max_ctx) -> std::unique_ptr<doli::graph::Session> {
      doli::inkling::CpuSession::Options so;
      so.max_ctx = max_ctx;
      return std::make_unique<doli::inkling::CpuSession>(model, pool, so);
    };
  }
  const auto results = run_cases(args, files, tokenizer, render, make_session, make_ref, all_ok);
  if (!args.json_out.empty()) {
    write_json(args, results, [&](doli::JsonWriter& w) {
      if (args.backend == "dual") {
#ifdef DOLI_WITH_CUDA
        w.field("mode", args.mode);
        w.key("plan").raw(engine->plan().to_json());
#endif
      }
    });
  }
  std::cerr << (all_ok ? "ALL PASS" : "FAILURES") << "\n";
  return all_ok ? 0 : 1;
}
