// tensor_dump: prints statistics of llama.cpp's intermediate tensors for one
// prompt, to set beside doli-validate --dump-layers when a forward pass
// disagrees with the oracle (spec qwen4 14, Q1 and Q2).
//
// Build against the oracle release (deploy/models.md), as expert_usage:
//   L=~/llama.cpp-qwen4-bin
//   g++ -O2 -std=c++17 -Wno-deprecated-declarations tensor_dump.cpp -I$L/include -L$L
//       -lllama -lggml -lggml-base -Wl,-rpath,$L -o tensor_dump
//
//   tensor_dump --model M.gguf --backends $L --text "Hello" [--filter REGEX] [--ngl N]
//               (--ngl 0, the default: CPU only, as the -dev none oracle server)
//               [--out DIR] [--special] [--ctx N] [--threads N] [--fa on|off|auto]
//               [--split N] [--before TEXT]
//
// The text is tokenized (special tokens parsed with --special, as a chat
// prompt needs), then evaluated as one batch. For every tensor whose name matches the filter (default
// "^(l_last|result_norm)"), prints: name, shape, sum, sum of |x|, the first
// three values and the last three. With --out, also writes each as raw f32
// to DIR/<name>.f32 (<name>#2.f32 for its second appearance), to compare whole
// tensors with doli-validate --dump-layers TEXT --dump-dir.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <regex>
#include <map>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

namespace {

struct Dump {
  std::regex filter;
  std::string out;
  std::map<std::string, int> seen;
  std::vector<float> buf;
};

bool cb_eval(struct ggml_tensor* t, bool ask, void* user) {
  auto* d = static_cast<Dump*>(user);
  const bool want = std::regex_search(t->name, d->filter) && t->type == GGML_TYPE_F32;
  if (ask) return want;
  if (!want) return true;
  const int64_t n = ggml_nelements(t);
  d->buf.resize(static_cast<size_t>(n));
  if (ggml_is_contiguous(t)) {
    ggml_backend_tensor_get(t, d->buf.data(), 0, static_cast<size_t>(n) * sizeof(float));
  } else {
    std::printf("%s: not contiguous, skipped\n", t->name);
    return true;
  }
  if (!d->out.empty()) {
    // A name seen again (hc_mixed: attention, then FFN) gets #2, #3, ...
    const int k = ++d->seen[t->name];
    const std::string name = k == 1 ? std::string(t->name) : t->name + ("#" + std::to_string(k));
    std::ofstream f(d->out + "/" + name + ".f32", std::ios::binary);
    f.write(reinterpret_cast<const char*>(d->buf.data()), static_cast<std::streamsize>(n * sizeof(float)));
  }
  double sum = 0, asum = 0;
  for (float v : d->buf) {
    sum += v;
    asum += std::fabs(v);
  }
  const float* x = d->buf.data();
  std::printf("%s [%lld %lld %lld %lld] sum %.6f asum %.6f first %.4f %.4f %.4f last %.4f %.4f %.4f\n",
              t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
              (long long)t->ne[3], sum, asum, x[0], n > 1 ? x[1] : 0.f, n > 2 ? x[2] : 0.f,
              x[n - 3 >= 0 ? n - 3 : 0], x[n - 2 >= 0 ? n - 2 : 0], x[n - 1]);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, text, backends, out, filter = "^(l_last|result_norm)";
  int ngl = 0, n_ctx = 0, threads = 0;
  std::string fa = "auto";
  int split = 0;
  std::string before;
  bool special = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_path = argv[++i];
    else if (a == "--text" && i + 1 < argc) text = argv[++i];
    else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
    else if (a == "--backends" && i + 1 < argc) backends = argv[++i];
    else if (a == "--ngl" && i + 1 < argc) ngl = std::atoi(argv[++i]);
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else if (a == "--special") special = true;
    else if (a == "--ctx" && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    else if (a == "--fa" && i + 1 < argc) fa = argv[++i];
    else if (a == "--split" && i + 1 < argc) split = std::atoi(argv[++i]);
    else if (a == "--before" && i + 1 < argc) before = argv[++i];
    else {
      std::cerr << "usage: tensor_dump --model M --text T [--filter REGEX] [--backends DIR] [--ngl N] [--out DIR] [--special]\n"
                   "       [--ctx N] [--threads N] [--fa on|off|auto] [--split N]\n"
                   "       [--before TEXT]\n";
      return 2;
    }
  }
  if (model_path.empty() || text.empty()) return 2;

  llama_backend_init();
  if (backends.empty()) ggml_backend_load_all();
  else ggml_backend_load_all_from_path(backends.c_str());

  auto mp = llama_model_default_params();
  mp.n_gpu_layers = ngl;
  // --ngl 0 means no GPU at all (llama-server -dev none): with a GPU device
  // present, llama.cpp offloads batches of 32+ tokens to it even for
  // CPU-resident weights, which changes the arithmetic of a "CPU" dump.
  ggml_backend_dev_t no_devices[] = {nullptr};
  if (ngl == 0) mp.devices = no_devices;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (!model) return 3;
  const llama_vocab* vocab = llama_model_get_vocab(model);

  std::vector<llama_token> toks(text.size() + 16);
  const int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), toks.data(),
                               static_cast<int32_t>(toks.size()), false, special);
  if (n < 0) return 4;
  toks.resize(static_cast<size_t>(n));
  std::printf("tokens %d:", n);
  for (auto t : toks) std::printf(" %d", t);
  std::printf("\n");

  Dump d{std::regex(filter), out, {}, {}};
  auto cp = llama_context_default_params();
  // The context size changes the K/V cells flash attention walks (and so
  // llama.cpp's result): pass the oracle server's -c to reproduce a capture.
  cp.n_ctx = static_cast<uint32_t>(n_ctx > 0 ? n_ctx : n + 16);
  if (threads > 0) cp.n_threads = cp.n_threads_batch = threads;
  cp.flash_attn_type = fa == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                     : LLAMA_FLASH_ATTN_TYPE_AUTO;
  cp.n_batch = static_cast<uint32_t>(n);
  cp.n_ubatch = static_cast<uint32_t>(n);
  cp.cb_eval = cb_eval;
  cp.cb_eval_user_data = &d;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx) return 5;
  // --before TEXT: decode TEXT first, then clear the memory, as llama-server
  // does between two requests on one slot; a result that changes shows state
  // kept outside the memory. Tensors of the TEXT run are written too: name
  // them apart with --filter if that matters.
  if (!before.empty()) {
    std::vector<llama_token> bt(before.size() + 16);
    const int nb = llama_tokenize(vocab, before.c_str(), static_cast<int32_t>(before.size()), bt.data(),
                                  static_cast<int32_t>(bt.size()), false, special);
    if (nb <= 0 || nb > static_cast<int>(cp.n_batch)) return 7;
    if (llama_decode(ctx, llama_batch_get_one(bt.data(), nb)) != 0) return 6;
    llama_memory_clear(llama_get_memory(ctx), true);
  }
  // --split N: decode all but the last N tokens first, then those N (as
  // llama-server does for a hybrid model, to keep a context checkpoint).
  // Tensors of the second call are written with #2 names.
  const int first = split > 0 && split < n ? n - split : n;
  if (llama_decode(ctx, llama_batch_get_one(toks.data(), first)) != 0) return 6;
  if (first < n && llama_decode(ctx, llama_batch_get_one(toks.data() + first, n - first)) != 0) return 6;
  llama_free(ctx);
  llama_model_free(model);
  return 0;
}
