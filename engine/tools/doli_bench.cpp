// doli-bench: end-to-end speed of the dual-GPU engine (plan M1.3 exit).
//
//   decode   tokens/s at each context fill in --fill. Positions are reached
//            with CudaSession::set_position_for_timing (attention runs over
//            that many cache rows; the costs do not depend on their values).
//   prefill  tokens/s for a real prompt of --prefill tokens.
//
// Writes a JSON record (--json) and appends one line per fill to
// bench/history.csv.
//
// Usage:
//   doli-bench <model.gguf> [--mode 32k|64k|128k] [--kv f16|q8_0] [--fill 0,32768,65000]
//              [--tokens N] [--prefill N] [--core-budget-mib N] [--edge-budget-mib N]
//              [--json FILE] [--no-history] [--profile]
//
// --profile adds per-segment GPU time (stream launches, events per layer).
// --passkey R: functional long-context check. Builds the long_passkey prompt
// of eval/engine_prompts with docs/doli_spec.md repeated R times (about 10.7K
// tokens each), prefills it for real and decodes greedily; the answer must
// contain the passkey.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "common/build_info.h"
#include "common/json.h"
#include "common/json_writer.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/engine.h"
#include "graph/inkling2_loop/model.h"
#include "telemetry/recorder.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"

namespace fs = std::filesystem;
namespace ink = doli::inkling;

namespace {

struct Args {
  fs::path model;
  std::string mode = "64k";
  std::string kv;  // empty: the mode's default
  std::vector<std::int64_t> fill = {0, 32768};
  int tokens = 64;
  int prefill = 4096;
  long core_budget_mib = 0, edge_budget_mib = 0;
  fs::path json;
  bool history = true;
  bool profile = false;
  int passkey = 0;          // repeats of the spec document around a passkey; 0: off
  std::vector<int> chunks;  // verify-style chunk sizes to time at each fill
  bool graphs = true;
  int telemetry_ab = 0;  // A/B pairs of telemetry on/off blocks; 0: off
  int ubatch = 0;        // prefill chunk size; 0: the engine default
};

[[noreturn]] void usage() {
  std::cerr << "usage: doli-bench <model.gguf> [--mode 32k|64k|128k] [--kv f16|q8_0]\n"
               "                  [--fill 0,32768,65000] [--tokens N] [--prefill N]\n"
               "                  [--core-budget-mib N] [--edge-budget-mib N] [--json FILE]\n"
               "                  [--no-history] [--profile] [--passkey REPEAT]\n"
               "                  [--chunks 1,2,4,8] [--telemetry-ab PAIRS] [--ubatch N]\n";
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
    if (s == "--mode") {
      a.mode = next();
    } else if (s == "--kv") {
      a.kv = next();
    } else if (s == "--fill") {
      a.fill.clear();
      std::stringstream ss(next());
      std::string item;
      while (std::getline(ss, item, ',')) a.fill.push_back(std::stoll(item));
    } else if (s == "--tokens") {
      a.tokens = std::stoi(next());
    } else if (s == "--prefill") {
      a.prefill = std::stoi(next());
    } else if (s == "--core-budget-mib") {
      a.core_budget_mib = std::stol(next());
    } else if (s == "--edge-budget-mib") {
      a.edge_budget_mib = std::stol(next());
    } else if (s == "--json") {
      a.json = next();
    } else if (s == "--passkey") {
      a.passkey = std::stoi(next());
    } else if (s == "--chunks") {
      std::stringstream ss(next());
      std::string item;
      while (std::getline(ss, item, ',')) a.chunks.push_back(std::stoi(item));
    } else if (s == "--telemetry-ab") {
      a.telemetry_ab = std::stoi(next());
    } else if (s == "--no-graphs") {
      a.graphs = false;
    } else if (s == "--ubatch") {
      a.ubatch = std::stoi(next());
    } else if (s == "--profile") {
      a.profile = true;
    } else if (s == "--no-history") {
      a.history = false;
    } else if (!s.empty() && s[0] == '-') {
      usage();
    } else if (a.model.empty()) {
      a.model = s;
    } else {
      usage();
    }
  }
  if (a.model.empty() || a.tokens < 1 || (!a.kv.empty() && a.kv != "f16" && a.kv != "q8_0"))
    usage();
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  std::cerr << "doli-bench " << doli::build_info().version << " ("
            << doli::build_info().git_revision << ")\n";
  const auto file = doli::gguf::GgufFile::open(args.model);
  const auto model = ink::Model::load(file);

  ink::Engine::Options eo;
  eo.mode = args.mode;
  if (!args.kv.empty())
    eo.global_kv = args.kv == "f16" ? doli::kv::Storage::F16 : doli::kv::Storage::Q8_0;
  eo.core_budget = static_cast<std::size_t>(args.core_budget_mib) << 20;
  eo.edge_budget = static_cast<std::size_t>(args.edge_budget_mib) << 20;
  eo.telemetry = args.telemetry_ab > 0;
  if (args.ubatch > 0) eo.ubatch = args.ubatch;
  ink::Engine engine(model, eo);
  const std::string kv_name = doli::kv::name(engine.mode().global_kv);
  std::cerr << "plan: " << engine.plan().to_json() << "\nloaded in " << engine.last_load_seconds()
            << " s\n";
  auto& session = engine.session();
  session.set_cuda_graphs(args.graphs);

  std::vector<std::int32_t> text_tokens;
  auto chunk_text = [&]() -> const std::vector<std::int32_t>& {
    if (text_tokens.empty()) {
      std::ifstream in(fs::path(DOLI_SOURCE_DIR) /
                       "eval/oracle/llamacpp-b12779/generations/long_spec_8k.json");
      std::stringstream ss;
      ss << in.rdbuf();
      const auto g = doli::json::parse(ss.str());
      for (const auto& v : g.at("prompt_tokens").as_array())
        text_tokens.push_back(static_cast<std::int32_t>(v.as_int()));
    }
    return text_tokens;
  };
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> tok(0, model.hp.n_vocab - 1);
  auto one = [&] {
    const std::int32_t t = tok(rng);
    return session.decode(std::span<const std::int32_t>(&t, 1));
  };

  struct Row {
    std::int64_t fill;
    double ms_per_token;
  };
  std::vector<Row> rows;
  for (std::int64_t fill : args.fill) {
    if (fill + args.tokens + 16 >= engine.mode().max_ctx) {
      std::cerr << "fill " << fill << " does not fit the " << args.mode << " mode\n";
      return 2;
    }
    session.reset();
    session.set_position_for_timing(fill);
    for (int i = 0; i < 8; ++i) one();  // warm-up (first step captures the graphs)
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < args.tokens; ++i) one();
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        args.tokens;
    rows.push_back({fill, ms});
    std::printf("decode  fill %-7lld %7.2f ms/token  %6.1f tok/s\n", static_cast<long long>(fill),
                ms, 1000.0 / ms);
    // Chunks of T consecutive tokens of real text (speculative verification
    // cost); expert routing of text is correlated, unlike random ids.
    for (int T : args.chunks) {
      const auto& text = chunk_text();
      const int reps = 16;
      double total = 0;
      for (int r = 0; r < reps + 2; ++r) {
        session.set_position_for_timing(fill);
        const auto off = static_cast<std::size_t>((r * 37) % static_cast<int>(text.size() - 16));
        const auto c0 = std::chrono::steady_clock::now();
        session.decode(
            std::span<const std::int32_t>(text.data() + off, static_cast<std::size_t>(T)));
        const double c =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0)
                .count();
        if (r >= 2) total += c;
      }
      std::printf("        chunk %2d tokens %7.2f ms (%.2f x one step)\n", T, total / reps,
                  total / reps / ms);
    }
    if (args.profile) {
      const auto& hp = model.hp;
      session.set_profile_layers(true);
      std::vector<double> sum(static_cast<std::size_t>(hp.n_slots() + 1), 0.0);
      const int n = 8;
      for (int i = 0; i < n; ++i) {
        one();
        const auto& v = session.last_visit_ms();
        for (std::size_t k = 0; k < sum.size(); ++k) sum[k] += v[k] / n;
      }
      session.set_profile_layers(false);
      auto range = [&](int a, int b) {
        double x = 0;
        for (int k = a; k < b; ++k) x += sum[static_cast<std::size_t>(k)];
        return x;
      };
      const int c0 = hp.loop_start, L = hp.loop_len();
      std::printf("        prefix %.2f  core %.2f / %.2f / %.2f  suffix %.2f  head %.2f ms (GPU)\n",
                  range(0, c0), range(c0, c0 + L), range(c0 + L, c0 + 2 * L),
                  range(c0 + 2 * L, c0 + 3 * L), range(c0 + 3 * L, hp.n_slots()),
                  range(hp.n_slots(), hp.n_slots() + 1));
    }
  }

  // Telemetry overhead (spec 6, exit criterion of M1.4): blocks of steps with
  // capture and export on and off, interleaved so drift affects both alike.
  double tel_overhead = 0;
  if (args.telemetry_ab > 0) {
    const auto trace = fs::temp_directory_path() / "doli-bench-ab.trace";
    doli::telemetry::Recorder::Options ro;
    ro.trace = trace;
    ro.shm_name = "doli-bench-ab";
    doli::telemetry::Recorder rec(ro);
    const std::int64_t fill = args.fill.empty() ? 0 : args.fill.back();
    session.reset();
    session.set_position_for_timing(fill);
    std::int32_t t = 0;
    auto block = [&](bool on) {
      session.set_telemetry(on);
      for (int i = 0; i < 4; ++i) t = session.step(t, 8).ids[0];  // graphs, warm-up
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < args.tokens; ++i) {
        t = session.step(t, 8).ids[0];
        if (on) rec.push(session.frames());
      }
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                 .count() /
             args.tokens;
    };
    std::vector<double> ratios;
    double on_sum = 0, off_sum = 0;
    for (int r = 0; r < args.telemetry_ab; ++r) {
      // Alternate which mode goes first.
      const bool first_on = r % 2 == 0;
      const double a = block(first_on), b = block(!first_on);
      const double on = first_on ? a : b, off = first_on ? b : a;
      on_sum += on;
      off_sum += off;
      ratios.push_back(on / off);
      if (session.n_past() + 2 * (args.tokens + 4) + 16 >= engine.mode().max_ctx) {
        session.reset();
        session.set_position_for_timing(fill);
      }
    }
    std::sort(ratios.begin(), ratios.end());
    const double median = ratios[ratios.size() / 2];
    tel_overhead = on_sum / off_sum - 1.0;
    std::printf(
        "telemetry A/B at fill %lld: on %.3f ms/token, off %.3f ms/token, overhead %+.2f%% "
        "(median pair %+.2f%%, %zu pairs, %llu frames recorded)\n",
        static_cast<long long>(fill), on_sum / args.telemetry_ab, off_sum / args.telemetry_ab,
        100.0 * tel_overhead, 100.0 * (median - 1.0), ratios.size(),
        static_cast<unsigned long long>(rec.frames()));
    session.set_telemetry(false);
    fs::remove(trace);
  }

  double prefill_tps = 0;
  if (args.prefill > 0) {
    std::vector<std::int32_t> prompt(static_cast<std::size_t>(args.prefill));
    for (auto& t : prompt) t = tok(rng);
    session.reset();
    const auto t0 = std::chrono::steady_clock::now();
    session.decode(prompt);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    prefill_tps = args.prefill / s;
    std::printf("prefill %d tokens  %.1f s  %.0f tok/s  (chunks of %d)\n", args.prefill, s,
                prefill_tps, engine.ubatch());
  }
  struct Passkey {
    long tokens = 0;
    double prefill_s = 0;
    std::string answer;
    bool found = false;
  } pk;
  if (args.passkey > 0) {
    const auto tokenizer = doli::tok::Tokenizer::from_gguf(file);
    std::ifstream in(fs::path(DOLI_SOURCE_DIR) / "docs" / "doli_spec.md");
    std::stringstream ss;
    ss << in.rdbuf();
    std::vector<std::string> parts(static_cast<std::size_t>(args.passkey), ss.str());
    const std::string needle = "IMPORTANT: the passkey is 48213. Remember it.";
    parts.insert(parts.begin() + static_cast<std::ptrdiff_t>(parts.size() / 2), needle);
    std::string body;
    for (std::size_t i = 0; i < parts.size(); ++i) body += (i ? "\n\n" : "") + parts[i];
    const std::string content = "There is a passkey hidden in the text below.\n\n" + body +
                                "\n\nWhat is the passkey? Reply with only the number.";
    doli::json::Value msg = doli::json::Object{};
    msg.set("role", "user");
    msg.set("content", content);
    doli::json::Value messages = doli::json::Array{};
    messages.push_back(msg);
    doli::tok::ChatOptions co;
    co.reasoning_effort = "none";
    const auto toks = tokenizer.encode(doli::tok::render_chat(messages, co), true);
    pk.tokens = static_cast<long>(toks.size());
    if (pk.tokens + 80 > engine.mode().max_ctx) {
      std::cerr << "passkey prompt (" << pk.tokens << " tokens) does not fit the mode\n";
      return 2;
    }
    session.reset();
    const auto t0 = std::chrono::steady_clock::now();
    auto logits = session.decode(toks);
    pk.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<std::int32_t> out;
    for (int i = 0; i < 64; ++i) {
      const auto id = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                logits.begin());
      if (id == tokenizer.eos()) break;
      out.push_back(id);
      logits = session.decode(std::span<const std::int32_t>(&id, 1));
    }
    pk.answer = tokenizer.decode(out, false);
    pk.found = pk.answer.find("48213") != std::string::npos;
    std::printf("passkey: %ld-token prompt, prefill %.1f s (%.0f tok/s), answer %s: \"%s\"\n",
                pk.tokens, pk.prefill_s, static_cast<double>(pk.tokens) / pk.prefill_s,
                pk.found ? "FOUND" : "MISSING", pk.answer.c_str());
  }
  std::printf("hand-offs per token: %zu bytes to the core, %zu back\n",
              session.hop_bytes_per_token(0), session.hop_bytes_per_token(1));

  char when[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
  if (!args.json.empty()) {
    doli::JsonWriter w;
    w.begin_object();
    w.field("tool", "doli-bench");
    w.field("build", doli::build_info().git_revision);
    w.field("time", std::string(when));
    w.field("mode", args.mode);
    w.field("kv", kv_name);
    w.key("plan").raw(engine.plan().to_json());
    w.key("decode").begin_array();
    for (const auto& r : rows) {
      w.begin_object();
      w.field("fill", r.fill);
      w.field("ms_per_token", r.ms_per_token);
      w.field("tokens_per_s", 1000.0 / r.ms_per_token);
      w.end_object();
    }
    w.end_array();
    w.field("prefill_tokens", args.prefill);
    w.field("ubatch", engine.ubatch());
    w.field("prefill_tokens_per_s", prefill_tps);
    w.field("hop_bytes_to_core", static_cast<std::uint64_t>(session.hop_bytes_per_token(0)));
    w.field("hop_bytes_to_edge", static_cast<std::uint64_t>(session.hop_bytes_per_token(1)));
    if (args.passkey > 0) {
      w.key("passkey").begin_object();
      w.field("prompt_tokens", static_cast<std::int64_t>(pk.tokens));
      w.field("prefill_s", pk.prefill_s);
      w.field("answer", pk.answer);
      w.field("found", pk.found);
      w.end_object();
    }
    w.end_object();
    std::ofstream(args.json) << w.str() << "\n";
  }
  if (args.history) {
    const fs::path hist = fs::path(DOLI_SOURCE_DIR) / "bench" / "history.csv";
    const bool fresh = !fs::exists(hist);
    std::ofstream out(hist, std::ios::app);
    if (fresh)
      out << "time,build,tool,mode,kv,fill,decode_tok_s,prefill_tokens,prefill_tok_s,t2_mib\n";
    for (const auto& r : rows) {
      out << when << ',' << doli::build_info().git_revision << ",doli-bench," << args.mode << ','
          << kv_name << ',' << r.fill << ',' << 1000.0 / r.ms_per_token << ',' << args.prefill
          << ',' << prefill_tps << ','
          << ((engine.plan().host_kv_bytes + engine.plan().host_expert_bytes) >> 20) << '\n';
    }
  }
  return args.passkey > 0 && !pk.found ? 1 : 0;
}
