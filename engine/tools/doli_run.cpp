// doli-run: one generation on the dual-GPU engine with telemetry, written as a
// run directory that doli-replay can reproduce (plan M1.4).
//
//   doli-run <model.gguf> (--prompt TEXT | --case ID) [--effort LEVEL] [--mode 32k|64k|128k]
//            [--max N] [--temp T] [--top-p P] [--top-k K] [--min-p P] [--seed S]
//            [--drafter-on | --no-drafter] [--out DIR] [--shm NAME]
//
// The drafter follows the mode's default (on at 32k, off at 64k/128k) unless
// --drafter-on or --no-drafter is given.
//
// --case takes the prompt tokens of eval/oracle/llamacpp-b12779/generations/<ID>.json.
// The run directory holds run.json (the run record) and frames.trace
// (Tier A/B telemetry, docs/contracts/telemetry.md). --shm also publishes the
// frames on a shared-memory ring.

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "common/build_info.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/engine.h"
#include "graph/inkling2_loop/model.h"
#include "mtp/cuda_drafter.h"
#include "mtp/draft_model.h"
#include "runtime/generator.h"
#include "telemetry/recorder.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"

namespace fs = std::filesystem;
namespace ink = doli::inkling;
namespace mtp = doli::mtp;

namespace {

struct Args {
  fs::path model, drafter, out;
  std::string prompt, case_id, effort = "none", mode = "64k", shm;
  int max_tokens = 256;
  doli::sampler::Params sampling;
  std::optional<bool> use_drafter;  // unset: the mode's default
};

[[noreturn]] void usage() {
  std::cerr
      << "usage: doli-run <model.gguf> (--prompt TEXT | --case ID) [--effort LEVEL]\n"
         "                [--mode 32k|64k|128k] [--max N] [--temp T] [--top-p P] [--top-k K]\n"
         "                [--min-p P] [--seed S] [--drafter-on | --no-drafter] [--out DIR]\n"
         "                [--shm NAME]\n";
  std::exit(2);
}

Args parse(int argc, char** argv) {
  Args a;
  a.sampling.temperature = 0.0f;  // greedy unless --temp
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (s == "--prompt")
      a.prompt = next();
    else if (s == "--case")
      a.case_id = next();
    else if (s == "--effort")
      a.effort = next();
    else if (s == "--mode")
      a.mode = next();
    else if (s == "--max")
      a.max_tokens = std::stoi(next());
    else if (s == "--temp")
      a.sampling.temperature = std::stof(next());
    else if (s == "--top-p")
      a.sampling.top_p = std::stof(next());
    else if (s == "--top-k")
      a.sampling.top_k = std::stoi(next());
    else if (s == "--min-p")
      a.sampling.min_p = std::stof(next());
    else if (s == "--seed")
      a.sampling.seed = std::stoull(next());
    else if (s == "--no-drafter")
      a.use_drafter = false;
    else if (s == "--drafter-on")
      a.use_drafter = true;
    else if (s == "--drafter")
      a.drafter = next();
    else if (s == "--out")
      a.out = next();
    else if (s == "--shm")
      a.shm = next();
    else if (!s.empty() && s[0] == '-')
      usage();
    else if (a.model.empty())
      a.model = s;
    else
      usage();
  }
  if (a.model.empty() || (a.prompt.empty() == a.case_id.empty()) || a.max_tokens < 1) usage();
  if (a.drafter.empty()) a.drafter = a.model.parent_path() / "dspark-Inkling-2-Mini-Q8_0.gguf";
  if (a.out.empty()) {
    char when[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(when, sizeof when, "%Y%m%d-%H%M%S", std::localtime(&now));
    a.out = fs::path("runs") / when;
  }
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  const auto tf = doli::gguf::GgufFile::open(args.model);
  const auto target = ink::Model::load(tf);
  const auto tokenizer = doli::tok::Tokenizer::from_gguf(tf);

  std::vector<std::int32_t> prompt;
  if (!args.case_id.empty()) {
    std::ifstream in(fs::path(DOLI_SOURCE_DIR) / "eval/oracle/llamacpp-b12779/generations" /
                     (args.case_id + ".json"));
    if (!in) {
      std::cerr << "unknown case " << args.case_id << "\n";
      return 2;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const auto g = doli::json::parse(ss.str());
    for (const auto& v : g.at("prompt_tokens").as_array())
      prompt.push_back(static_cast<std::int32_t>(v.as_int()));
  } else {
    doli::json::Value msg = doli::json::Object{};
    msg.set("role", "user");
    msg.set("content", args.prompt);
    doli::json::Value messages = doli::json::Array{};
    messages.push_back(msg);
    doli::tok::ChatOptions co;
    co.reasoning_effort = args.effort;
    prompt = tokenizer.encode(doli::tok::render_chat(messages, co), true);
  }

  std::unique_ptr<doli::gguf::GgufFile> df;
  std::unique_ptr<mtp::DraftModel> dm;
  ink::Engine::Options eo;
  eo.mode = args.mode;
  eo.telemetry = true;
  mtp::CudaDrafter::Options dopt;
  dopt.max_ctx = ink::Engine::mode_spec(args.mode).max_ctx;
  const bool want_drafter =
      args.use_drafter.value_or(ink::Engine::mode_spec(args.mode).drafter_default);
  if (want_drafter && !fs::exists(args.drafter))
    std::cerr << "drafter " << args.drafter << " not found; running without it\n";
  if (want_drafter && fs::exists(args.drafter)) {
    df = std::make_unique<doli::gguf::GgufFile>(doli::gguf::GgufFile::open(args.drafter));
    dm = std::make_unique<mtp::DraftModel>(mtp::DraftModel::load(*df, target));
    eo.drafter = true;
    eo.feature_visits = dm->hp.target_layers;
    eo.verify_max = dm->hp.block_size;
    eo.edge_reserved = mtp::CudaDrafter::device_bytes(*dm, target.hp, dopt);
  }
  std::unique_ptr<ink::Engine> engine;
  try {
    engine = std::make_unique<ink::Engine>(target, eo);
  } catch (const std::exception& e) {
    if (!dm) throw;
    std::cerr << "drafter does not fit (" << e.what() << "); running without it\n";
    dm.reset();
    eo.drafter = false;
    eo.feature_visits.clear();
    eo.verify_max = 0;
    eo.edge_reserved = 0;
    engine = std::make_unique<ink::Engine>(target, eo);
  }
  std::unique_ptr<mtp::CudaDrafter> drafter;
  if (dm) drafter = std::make_unique<mtp::CudaDrafter>(*dm, engine->head_model(), dopt);

  doli::runtime::RunRecord rec;
  fs::create_directories(args.out);
  doli::telemetry::Recorder::Options ro;
  ro.trace = args.out / "frames.trace";
  ro.shm_name = args.shm;
  {
    doli::json::Value meta = doli::json::Object{};
    meta.set("engine_build", std::string(doli::build_info().git_revision));
    meta.set("mode", args.mode);
    meta.set("prompt_tokens", static_cast<std::int64_t>(prompt.size()));
    ro.meta_json = doli::json::dump(meta);
  }
  doli::telemetry::Recorder recorder(ro);
  doli::runtime::Generator gen(engine->session(), drafter.get(), {}, &recorder);

  doli::runtime::GenerateOptions go;
  go.sampling = args.sampling;
  go.max_tokens = args.max_tokens;
  go.stop = {tokenizer.eos()};
  std::vector<std::int32_t> streamed;
  rec = gen.generate(prompt, go, [&](std::int32_t t) {
    streamed.push_back(t);
    return true;
  });
  rec.id = args.out.filename().string();
  rec.engine_build = doli::build_info().git_revision;
  rec.model = args.model.filename().string();
  rec.drafter = drafter ? args.drafter.filename().string() : "";
  rec.mode = args.mode;
  rec.global_kv = doli::kv::name(engine->mode().global_kv);
  rec.ubatch = engine->ubatch();
  std::ofstream(args.out / "run.json") << rec.to_json() << "\n";

  const auto& st = gen.speculator().stats();
  std::cout << tokenizer.decode(rec.output, false) << "\n\n";
  std::cerr << "prompt " << prompt.size() << " tokens, prefill " << rec.prefill_ms << " ms; "
            << rec.output.size() << " tokens in " << rec.generate_ms << " ms ("
            << 1000.0 * static_cast<double>(rec.output.size() - 1) / rec.generate_ms
            << " tok/s); drafting " << st.spec_rounds << "/" << st.rounds << " rounds, acceptance "
            << st.acceptance() << "; " << recorder.frames() << " frames; stop: " << rec.stop_reason
            << "\nwrote " << args.out.string() << "\n";
  return 0;
}
