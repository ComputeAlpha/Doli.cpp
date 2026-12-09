// doli-spec: speculative decoding with the DSpark drafter on both GPUs
// (plan M1.4). For each prompt of the oracle set: greedy-decode --tokens
// tokens plainly and with draft-and-verify, check that both emit the same
// tokens, and report tokens/s, acceptance and speed-up.
//
//   doli-spec <model.gguf> [--drafter FILE] [--mode 32k|64k] [--tokens N]
//             [--n-draft N] [--cases a,b,...] [--json FILE]
//
// --n-draft N fixes the draft length (0: never draft); without it the loop
// chooses the length per round (mtp/speculative.h).

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/build_info.h"
#include "common/json.h"
#include "common/json_writer.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/engine.h"
#include "graph/inkling2_loop/model.h"
#include "mtp/cuda_drafter.h"
#include "mtp/draft_model.h"
#include "mtp/speculative.h"

namespace fs = std::filesystem;
namespace ink = doli::inkling;
namespace mtp = doli::mtp;
namespace json = doli::json;

namespace {

struct Args {
  fs::path model, drafter;
  std::string mode = "64k";
  int tokens = 128;
  int n_draft = -1;  // -1: adaptive
  std::vector<std::string> cases;
  fs::path json;
};

[[noreturn]] void usage() {
  std::cerr << "usage: doli-spec <model.gguf> [--drafter FILE] [--mode 32k|64k] [--tokens N]\n"
               "                 [--n-draft N] [--cases a,b] [--json FILE]\n";
  std::exit(2);
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (s == "--drafter") {
      a.drafter = next();
    } else if (s == "--mode") {
      a.mode = next();
    } else if (s == "--tokens") {
      a.tokens = std::stoi(next());
    } else if (s == "--n-draft") {
      a.n_draft = std::stoi(next());
    } else if (s == "--cases") {
      std::stringstream ss(next());
      std::string item;
      while (std::getline(ss, item, ',')) a.cases.push_back(item);
    } else if (s == "--json") {
      a.json = next();
    } else if (!s.empty() && s[0] == '-') {
      usage();
    } else if (a.model.empty()) {
      a.model = s;
    } else {
      usage();
    }
  }
  if (a.model.empty() || a.tokens < 2) usage();
  if (a.drafter.empty()) a.drafter = a.model.parent_path() / "dspark-Inkling-2-Mini-Q8_0.gguf";
  return a;
}

fs::path source_dir() { return DOLI_SOURCE_DIR; }

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  std::cerr << "doli-spec " << doli::build_info().version << " (" << doli::build_info().git_revision
            << ")\n";
  const auto tf = doli::gguf::GgufFile::open(args.model);
  const auto df = doli::gguf::GgufFile::open(args.drafter);
  const auto target = ink::Model::load(tf);
  const auto dm = mtp::DraftModel::load(df, target);

  const auto spec = ink::Engine::mode_spec(args.mode);
  ink::Engine::Options eo;
  eo.mode = args.mode;
  eo.drafter = true;
  eo.feature_visits = dm.hp.target_layers;
  eo.verify_max = dm.hp.block_size;
  mtp::CudaDrafter::Options dopt;
  dopt.max_ctx = spec.max_ctx;
  eo.edge_reserved = mtp::CudaDrafter::device_bytes(dm, target.hp, dopt);
  ink::Engine engine(target, eo);
  auto& s = engine.session();
  mtp::CudaDrafter drafter(dm, engine.head_model(), dopt);
  std::cerr << "plan: " << engine.plan().to_json() << "\n";
  std::cerr << "drafter: " << (eo.edge_reserved >> 20) << " MiB on device " << drafter.device()
            << "; global KV " << doli::kv::name(engine.mode().global_kv) << "\n";

  const fs::path gen_dir = source_dir() / "eval" / "oracle" / "llamacpp-b12779" / "generations";
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(gen_dir)) files.push_back(e.path());
  std::sort(files.begin(), files.end());

  const auto greedy = [](const ink::CudaSession::TopK& t) { return t.ids[0]; };
  doli::JsonWriter w;
  w.begin_object();
  w.key("engine_build").value(std::string(doli::build_info().git_revision));
  w.key("mode").value(args.mode);
  w.key("n_draft").value(static_cast<std::int64_t>(args.n_draft));  // -1: adaptive
  w.key("tokens").value(static_cast<std::int64_t>(args.tokens));
  w.key("cases").begin_array();
  std::unique_ptr<mtp::Speculator> sp;
  double sum_plain = 0, sum_spec = 0;
  int n_cases = 0, mismatches = 0;
  for (const auto& f : files) {
    const std::string id = f.stem().string();
    if (!args.cases.empty() &&
        std::find(args.cases.begin(), args.cases.end(), id) == args.cases.end())
      continue;
    std::ifstream in(f);
    std::stringstream ss;
    ss << in.rdbuf();
    const auto g = json::parse(ss.str());
    std::vector<std::int32_t> prompt;
    for (const auto& v : g.at("prompt_tokens").as_array())
      prompt.push_back(static_cast<std::int32_t>(v.as_int()));
    if (static_cast<std::int64_t>(prompt.size()) + args.tokens + 16 > spec.max_ctx) continue;

    // Plain greedy; the first token comes from the prompt's logits.
    s.reset();
    drafter.reset();
    const auto logits = s.decode(prompt);
    const std::int32_t first =
        static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<std::int32_t> plain{first};
    std::vector<float> margin{0.0f};  // top-1 minus top-2 log-prob of each plain pick
    double t0 = now_s();
    while (static_cast<int>(plain.size()) < args.tokens) {
      const auto top = s.step(plain.back(), 2);
      plain.push_back(top.ids[0]);
      margin.push_back(top.logprobs[0] - top.logprobs[1]);
    }
    const double plain_s = now_s() - t0;

    // Draft and verify (one speculator for all cases: its cost estimates
    // carry over, as in a running engine).
    if (!sp) {
      mtp::SpecOptions so;
      so.fixed = args.n_draft;
      sp = std::make_unique<mtp::Speculator>(s, &drafter, so);
    }
    sp->reset();
    const auto before = sp->stats();
    sp->prefill(prompt);
    std::vector<std::int32_t> out{first};
    t0 = now_s();
    while (static_cast<int>(out.size()) < args.tokens) {
      const auto o = sp->next(out.back(), greedy);
      out.insert(out.end(), o.begin(), o.end());
    }
    const double spec_s = now_s() - t0;
    out.resize(static_cast<std::size_t>(args.tokens));
    int same = 0;
    while (same < args.tokens &&
           out[static_cast<std::size_t>(same)] == plain[static_cast<std::size_t>(same)])
      ++same;
    if (same != args.tokens) ++mismatches;

    // This case's share of the running totals.
    mtp::SpecStats st = sp->stats();
    st.rounds -= before.rounds;
    st.spec_rounds -= before.spec_rounds;
    st.drafted -= before.drafted;
    st.accepted -= before.accepted;
    st.emitted -= before.emitted;
    const double n = args.tokens - 1;
    std::cout << id << ": prompt " << prompt.size() << ", plain " << n / plain_s << " tok/s, spec "
              << n / spec_s << " tok/s (x" << plain_s / spec_s << "), acceptance "
              << st.acceptance() << ", rounds " << st.rounds << " (" << st.spec_rounds
              << " drafting), draft " << st.draft_ms << " ms, verify " << st.verify_ms << " ms"
              << (same == args.tokens
                      ? ""
                      : ", DIVERGES at " + std::to_string(same) + " (plain margin " +
                            std::to_string(margin[static_cast<std::size_t>(same)]) + " nats)")
              << "\n";
    std::cout << "    cost ms by length:";
    for (int k = 0; k <= mtp::kMaxDraft; ++k)
      std::cout << ' ' << st.cost_ms[static_cast<std::size_t>(k)];
    std::cout << "\n    p(accept) by position:";
    for (int k = 1; k <= mtp::kMaxDraft; ++k)
      std::cout << ' ' << st.p_accept[static_cast<std::size_t>(k)];
    std::cout << "\n    best length " << sp->best_length() << "\n";
    sum_plain += plain_s;
    sum_spec += spec_s;
    ++n_cases;
    w.begin_object();
    w.key("id").value(id);
    w.key("prompt_tokens").value(static_cast<std::int64_t>(prompt.size()));
    w.key("plain_tok_s").value(n / plain_s);
    w.key("spec_tok_s").value(n / spec_s);
    w.key("acceptance").value(st.acceptance());
    w.key("rounds").value(st.rounds);
    w.key("spec_rounds").value(st.spec_rounds);
    w.key("best_length").value(static_cast<std::int64_t>(sp->best_length()));
    w.key("same_tokens").value(static_cast<std::int64_t>(same));
    w.end_object();
  }
  w.end_array();
  w.key("speedup_total").value(sum_spec > 0 ? sum_plain / sum_spec : 0.0);
  w.end_object();
  std::cout << "total: x" << (sum_spec > 0 ? sum_plain / sum_spec : 0.0) << " over " << n_cases
            << " cases, " << mismatches << " diverging\n";
  if (!args.json.empty()) {
    std::ofstream o(args.json);
    o << w.str() << "\n";
  }
  return mismatches ? 1 : 0;
}
