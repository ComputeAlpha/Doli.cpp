// doli-calibrate --usage: Qwen4's expert-usage table (spec qwen4 6.2, Q3).
//
// Runs prompts on the CUDA engine (both cards by default), greedy
// generation after each, and counts the 8 routed experts every layer
// selects, per token, for the prompt tokens (prefill) and the generated
// tokens (decode) apart, per prompt. The output has the layout of
// bench/oracle/expert_usage.cpp's (bench/oracle/usage_report.py reads
// both); the placement planner ranks on "decode".
//
//   doli-calibrate <qwen4.gguf> --usage [--prompts FILE.jsonl]... [--steps N]
//                  [--out FILE] [--mode 64k] [--ctx N]
//
// Prompts: JSONL as eval/engine_prompts/qwen4 (kind raw or chat; cases
// whose content needs expanding are skipped); "tools_from": ID takes the
// tools of that case from the same directory's prompts.jsonl. Default:
// eval/engine_prompts/qwen4/calibration.jsonl.

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "common/build_info.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/engine.h"
#include "graph/qwen4/model.h"
#include "tokenizer/qwen4_chat.h"
#include "tokenizer/tokenizer.h"

namespace fs = std::filesystem;
namespace json = doli::json;
namespace q4 = doli::qwen4;

namespace {

std::string slurp(const fs::path& p) {
  std::ifstream in(p);
  if (!in) throw std::runtime_error("cannot open " + p.string());
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<json::Value> read_jsonl(const fs::path& p) {
  std::vector<json::Value> out;
  std::istringstream in(slurp(p));
  std::string line;
  while (std::getline(in, line)) {
    const auto b = line.find_first_not_of(" \t\r");
    if (b == std::string::npos || line.compare(b, 2, "//") == 0) continue;
    out.push_back(json::parse(line));
  }
  return out;
}

bool needs_expansion(const json::Value& c) {
  if (const auto* m = c.find("messages"))
    for (const auto& msg : m->as_array())
      if (const auto* content = msg.find("content"); content && content->is_object()) return true;
  return false;
}

json::Value counts_json(const std::vector<std::int64_t>& c, int n_layer, int n_expert) {
  json::Array layers;
  for (int l = 0; l < n_layer; ++l) {
    json::Array row;
    for (int e = 0; e < n_expert; ++e) row.push_back(c[static_cast<std::size_t>(l * n_expert + e)]);
    layers.push_back(std::move(row));
  }
  return layers;
}

}  // namespace

int run_qwen4_usage(int argc, char** argv) {
  std::string model_path, mode = "64k";
  std::vector<fs::path> prompt_files;
  fs::path out = fs::path(DOLI_SOURCE_DIR) / "bench" / "calibration" / "qwen4-usage-doli.json";
  int steps = 0;
  std::int64_t ctx = 16384;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(s + " needs a value");
      return argv[++i];
    };
    if (s == "--usage") {
    } else if (s == "--prompts") {
      prompt_files.push_back(next());
    } else if (s == "--steps") {
      steps = std::stoi(next());
    } else if (s == "--out") {
      out = next();
    } else if (s == "--mode") {
      mode = next();
    } else if (s == "--ctx") {
      ctx = std::stoll(next());
    } else if (!s.empty() && s[0] == '-') {
      std::cerr << "usage: doli-calibrate <qwen4.gguf> --usage [--prompts FILE]... [--steps N] [--out FILE]"
                   " [--mode M] [--ctx N]\n";
      return 2;
    } else {
      model_path = s;
    }
  }
  const fs::path prompt_dir = fs::path(DOLI_SOURCE_DIR) / "eval" / "engine_prompts" / "qwen4";
  if (prompt_files.empty()) prompt_files.push_back(prompt_dir / "calibration.jsonl");

  const auto file = doli::gguf::GgufFile::open(model_path);
  const auto model = q4::Model::load(file);
  const auto tok = doli::tok::Tokenizer::from_gguf(file);
  const auto& hp = model.hp;
  // Tools referenced by tools_from.
  std::map<std::string, json::Value> tools;
  for (const auto& c : read_jsonl(prompt_dir / "prompts.jsonl"))
    if (const auto* t = c.find("tools")) tools[c.at("id").as_string()] = *t;

  q4::Engine::Options eo;
  eo.mode = mode;
  eo.max_ctx = ctx;
  eo.count_routing = true;
  q4::Engine engine(model, eo);
  auto& s = engine.session();
  std::cerr << "plan " << engine.plan().to_json() << "\n";
  const auto eos = tok.find("<|im_end|>").value_or(tok.eos());

  const std::size_t n = static_cast<std::size_t>(hp.n_layer) * static_cast<std::size_t>(hp.n_expert);
  std::vector<std::int64_t> tot_dec(n, 0), tot_pre(n, 0);
  json::Array prompts_out;
  std::int64_t all_gen = 0, all_prompt = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (const auto& pf : prompt_files) {
    for (const auto& c : read_jsonl(pf)) {
      const std::string id = c.at("id").as_string();
      if (needs_expansion(c)) {
        std::cerr << "skip " << id << " (content to expand)\n";
        continue;
      }
      std::vector<std::int32_t> prompt;
      if (c.at("kind").as_string() == "raw") {
        prompt = tok.encode(c.at("text").as_string(), false);
      } else {
        doli::tok::Qwen4ChatOptions o;
        if (const auto* e = c.find("reasoning_effort")) o.reasoning_effort = *e;
        if (const auto* e = c.find("enable_thinking")) o.enable_thinking = *e;
        if (const auto* t = c.find("tools")) o.tools = *t;
        if (const auto* t = c.find("tools_from")) o.tools = tools.at(t->as_string());
        prompt = doli::tok::encode_qwen4_chat(tok, c.at("messages"), o);
      }
      int n_predict = c.find("n_predict") ? static_cast<int>(c.at("n_predict").as_int()) : 256;
      if (steps > 0) n_predict = std::min(n_predict, steps);
      if (static_cast<std::int64_t>(prompt.size()) + n_predict > s.max_ctx()) {
        std::cerr << "skip " << id << " (longer than --ctx)\n";
        continue;
      }
      s.reset();
      const auto logits = s.decode(prompt);
      std::int32_t next = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      int gen = 0;
      while (gen < n_predict && next != eos) {
        const auto top = s.step(next, 1);
        ++gen;
        next = top.ids[0];
      }
      std::vector<std::int64_t> dec, pre;
      s.take_routing(dec, pre);
      for (std::size_t i = 0; i < n; ++i) {
        tot_dec[i] += dec[i];
        tot_pre[i] += pre[i];
      }
      all_gen += gen;
      all_prompt += static_cast<std::int64_t>(prompt.size());
      json::Value p{json::Object{}};
      p.set("id", id);
      p.set("prefill_tokens", static_cast<std::int64_t>(prompt.size()));
      p.set("decode_tokens", static_cast<std::int64_t>(gen));
      p.set("prefill", counts_json(pre, hp.n_layer, hp.n_expert));
      p.set("decode", counts_json(dec, hp.n_layer, hp.n_expert));
      prompts_out.push_back(std::move(p));
      std::cerr << id << ": prompt " << prompt.size() << ", generated " << gen << "\n";
    }
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  json::Value v{json::Object{}};
  v.set("model", fs::path(model_path).filename().string());
  v.set("generator", "doli-calibrate --usage " + std::string(doli::build_info().version) + " (" +
                         std::string(doli::build_info().git_revision) + ")");
  v.set("n_layer", hp.n_layer);
  v.set("n_expert", hp.n_expert);
  v.set("k", hp.n_expert_used);
  v.set("prompts", std::move(prompts_out));
  v.set("prefill", counts_json(tot_pre, hp.n_layer, hp.n_expert));
  v.set("decode", counts_json(tot_dec, hp.n_layer, hp.n_expert));
  fs::create_directories(out.parent_path());
  std::ofstream(out) << json::dump(v) << "\n";
  std::cerr << "wrote " << out << ": " << all_prompt << " prompt tokens, " << all_gen << " generated, " << secs
            << " s\n";
  return 0;
}
