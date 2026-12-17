// Routed-expert usage from llama.cpp (oracle side of spec qwen4 6.2 / Q0).
//
// For each rendered prompt: prefill it, then greedy-decode n_predict tokens,
// and count which routed experts every layer selects (the ids of llama.cpp's
// "ffn_moe_topk-<layer>" tensor), separately for prefill and decode tokens.
// Writes one JSON document:
//   {"model":..., "n_layer":L, "n_expert":E, "k":K,
//    "prompts":[{"id":..., "prefill_tokens":n, "decode_tokens":m,
//                "prefill":[[count per expert] per layer], "decode":[[...]]}],
//    "prefill":[[count per expert] per layer], "decode":[[...] per layer]}
// (the top-level counts are the sums over the prompts).
//
// Input: JSON lines {"id": "...", "prompt": "<rendered text>", "n_predict": N},
// rendered with the model's own template (bench/oracle/render_prompts.py).
//
// Build against the b13415 release binaries in L (deploy/models.md), with the
// public headers of the same tag in L/include:
//   g++ -O2 -std=c++17 -Wno-deprecated-declarations expert_usage.cpp -I$L/include
//       -L$L -lllama -lggml -lggml-base -Wl,-rpath,$L -o expert_usage
//   expert_usage --model M.gguf --prompts rendered.jsonl --out usage.json --backends $L
//                [--ngl N] [--ctx N]

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

namespace {

struct Usage {
  int n_layer = 0, n_expert = 0, k = 0;
  bool decoding = false;
  std::vector<std::vector<std::uint64_t>> prefill, decode;
  std::vector<std::int32_t> buf;
};

// "ffn_moe_topk-12" -> 12, else -1
int topk_layer(const char* name) {
  static const char kPrefix[] = "ffn_moe_topk-";
  if (std::strncmp(name, kPrefix, sizeof(kPrefix) - 1) != 0) return -1;
  return std::atoi(name + sizeof(kPrefix) - 1);
}

bool on_eval(ggml_tensor* t, bool ask, void* user) {
  auto* u = static_cast<Usage*>(user);
  const int il = topk_layer(t->name);
  if (ask) return il >= 0;
  if (il < 0 || il >= u->n_layer || t->type != GGML_TYPE_I32) return true;
  // [k, n_tokens], possibly a view: read row by row
  const std::int64_t k = t->ne[0], n = t->ne[1];
  u->buf.resize(static_cast<std::size_t>(k));
  auto& counts = (u->decoding ? u->decode : u->prefill)[static_cast<std::size_t>(il)];
  for (std::int64_t r = 0; r < n; ++r) {
    ggml_backend_tensor_get(t, u->buf.data(), static_cast<std::size_t>(r) * t->nb[1],
                            static_cast<std::size_t>(k) * sizeof(std::int32_t));
    for (std::int32_t e : u->buf) {
      if (e >= 0 && e < u->n_expert) ++counts[static_cast<std::size_t>(e)];
    }
  }
  return true;
}

// Minimal extraction of a string / integer field from one JSON line.
std::string json_string(const std::string& line, const std::string& key) {
  const std::string pat = "\"" + key + "\"";
  auto p = line.find(pat);
  if (p == std::string::npos) return {};
  p = line.find('"', line.find(':', p + pat.size()) + 1);
  std::string out;
  for (++p; p < line.size() && line[p] != '"'; ++p) {
    if (line[p] != '\\') {
      out += line[p];
      continue;
    }
    const char c = line[++p];
    switch (c) {
      case 'n': out += '\n'; break;
      case 't': out += '\t'; break;
      case 'r': out += '\r'; break;
      case 'b': out += '\b'; break;
      case 'f': out += '\f'; break;
      case 'u': {
        unsigned cp = std::stoul(line.substr(p + 1, 4), nullptr, 16);
        p += 4;
        if (cp >= 0xD800 && cp < 0xDC00 && line.compare(p + 1, 2, "\\u") == 0) {
          const unsigned lo = std::stoul(line.substr(p + 3, 4), nullptr, 16);
          cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          p += 6;
        }
        if (cp < 0x80) {
          out += static_cast<char>(cp);
        } else if (cp < 0x800) {
          out += static_cast<char>(0xC0 | (cp >> 6));
          out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
          out += static_cast<char>(0xE0 | (cp >> 12));
          out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
          out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
          out += static_cast<char>(0xF0 | (cp >> 18));
          out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
          out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
          out += static_cast<char>(0x80 | (cp & 0x3F));
        }
        break;
      }
      default: out += c;
    }
  }
  return out;
}

int json_int(const std::string& line, const std::string& key, int def) {
  const std::string pat = "\"" + key + "\"";
  const auto p = line.find(pat);
  if (p == std::string::npos) return def;
  return std::atoi(line.c_str() + line.find(':', p + pat.size()) + 1);
}

void write_counts(std::ostream& o, const std::vector<std::vector<std::uint64_t>>& c) {
  o << "[";
  for (std::size_t l = 0; l < c.size(); ++l) {
    o << (l ? ",\n  [" : "\n  [");
    for (std::size_t e = 0; e < c[l].size(); ++e) o << (e ? "," : "") << c[l][e];
    o << "]";
  }
  o << "]";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, prompts_path, out_path, backends;
  int ngl = 0, n_ctx = 40960;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--prompts" && i + 1 < argc) prompts_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--ngl" && i + 1 < argc) ngl = std::atoi(argv[++i]);
    else if (a == "--backends" && i + 1 < argc) backends = argv[++i];
    else if (a == "--ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    else {
      std::cerr << "usage: expert_usage --model M --prompts P.jsonl --out U.json [--ngl N] [--ctx N]"
                   " [--backends DIR]\n";
      return 2;
    }
  }
  if (model_path.empty() || prompts_path.empty() || out_path.empty()) return 2;

  llama_backend_init();
  // Release builds load the CPU and CUDA backends at run time, from the
  // directory they ship in (default: next to this executable).
  if (backends.empty()) {
    ggml_backend_load_all();
  } else {
    ggml_backend_load_all_from_path(backends.c_str());
  }
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = ngl;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (!model) return 3;
  const llama_vocab* vocab = llama_model_get_vocab(model);

  Usage u;
  char buf[64] = {};
  const std::string arch = [&] {
    llama_model_meta_val_str(model, "general.architecture", buf, sizeof buf);
    return std::string(buf);
  }();
  auto meta_int = [&](const std::string& key) {
    char v[64] = {};
    if (llama_model_meta_val_str(model, (arch + "." + key).c_str(), v, sizeof v) < 0) return 0;
    return std::atoi(v);
  };
  u.n_layer = meta_int("block_count");
  u.n_expert = meta_int("expert_count");
  u.k = meta_int("expert_used_count");
  u.prefill.assign(static_cast<std::size_t>(u.n_layer), std::vector<std::uint64_t>(u.n_expert));
  u.decode = u.prefill;
  auto total_prefill = u.prefill, total_decode = u.decode;

  auto cp = llama_context_default_params();
  cp.n_ctx = static_cast<std::uint32_t>(n_ctx);
  cp.n_batch = 2048;
  cp.n_ubatch = 512;
  cp.cb_eval = on_eval;
  cp.cb_eval_user_data = &u;

  std::ostringstream per_prompt;
  std::ifstream in(prompts_path);
  std::string line;
  bool first = true;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] != '{') continue;
    const std::string id = json_string(line, "id");
    const std::string prompt = json_string(line, "prompt");
    const int n_predict = json_int(line, "n_predict", 64);

    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    int n = -llama_tokenize(vocab, prompt.c_str(), static_cast<int>(prompt.size()), nullptr, 0,
                            false, true);
    std::vector<llama_token> toks(static_cast<std::size_t>(n));
    llama_tokenize(vocab, prompt.c_str(), static_cast<int>(prompt.size()), toks.data(), n, false,
                   true);

    u.decoding = false;
    for (int i = 0; i < n; i += static_cast<int>(cp.n_batch)) {
      const int m = std::min<int>(static_cast<int>(cp.n_batch), n - i);
      if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, m)) != 0) return 5;
    }
    llama_sampler* smpl = llama_sampler_init_greedy();
    u.decoding = true;
    int decoded = 0;
    for (; decoded < n_predict; ++decoded) {
      llama_token t = llama_sampler_sample(smpl, ctx, -1);
      if (llama_vocab_is_eog(vocab, t)) break;
      if (llama_decode(ctx, llama_batch_get_one(&t, 1)) != 0) return 5;
    }
    llama_sampler_free(smpl);
    llama_free(ctx);
    std::cerr << id << ": prefill " << n << ", decode " << decoded << "\n";
    per_prompt << (first ? "\n  " : ",\n  ") << "{\"id\":\"" << id << "\",\"prefill_tokens\":" << n
                << ",\"decode_tokens\":" << decoded << ",\"prefill\":";
    write_counts(per_prompt, u.prefill);
    per_prompt << ",\"decode\":";
    write_counts(per_prompt, u.decode);
    per_prompt << "}";
    for (std::size_t l = 0; l < u.prefill.size(); ++l) {
      for (std::size_t e = 0; e < u.prefill[l].size(); ++e) {
        total_prefill[l][e] += u.prefill[l][e];
        total_decode[l][e] += u.decode[l][e];
        u.prefill[l][e] = u.decode[l][e] = 0;
      }
    }
    first = false;
  }

  std::ofstream o(out_path);
  o << "{\"model\":\"" << model_path << "\",\"n_layer\":" << u.n_layer
    << ",\"n_expert\":" << u.n_expert << ",\"k\":" << u.k << ",\n\"prompts\":["
    << per_prompt.str() << "],\n\"prefill\":";
  write_counts(o, total_prefill);
  o << ",\n\"decode\":";
  write_counts(o, total_decode);
  o << "}\n";
  llama_model_free(model);
  llama_backend_free();
  return o ? 0 : 1;
}
