// Reference image embeddings from llama.cpp's mtmd (oracle for engine/vision).
//
// For each binary PPM (P6) image: encodes it with the mmproj and writes the
// projected embeddings, row-major [n_tokens][n_embd], as little-endian FP16
// to <out>/<name>.f16, and one JSON line per image to stdout with the token
// grid and row norms (FP32).
//
// Build against a llama.cpp checkout (L), as in docs/reports/m1.6-vision-aux-ipc.md:
//   g++ -O2 -std=c++17 mtmd_dump.cpp -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//       -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o mtmd_dump
//   mtmd_dump --model inkling.gguf --mmproj mmproj-F16.gguf [--cpu] --out DIR img1.ppm ...
//
// Against a binary release (B, e.g. b13415 for Qwen4) use B/include plus
// tools/mtmd from the same tag's source tree, and link B's shared libraries;
// run it from B (the CPU backend is loaded from the executable's or the
// current directory), and with --cpu also set CUDA_VISIBLE_DEVICES= so no
// device is visible.
// --n-embd sets the output width when the vocab-only text model does not
// report it (Qwen4: 2048); --image-max-tokens is mtmd's image_max_tokens;
// --no-fa turns flash attention off (it is on by default where supported).

#include <cmath>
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
#include "mtmd.h"

static bool read_ppm(const std::string& path, int& w, int& h, std::vector<unsigned char>& rgb) {
  std::ifstream f(path, std::ios::binary);
  std::string magic;
  int maxv = 0;
  f >> magic >> w >> h >> maxv;
  if (magic != "P6" || maxv != 255) return false;
  f.get();
  rgb.resize(static_cast<size_t>(w) * h * 3);
  f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  return static_cast<size_t>(f.gcount()) == rgb.size();
}

int main(int argc, char** argv) {
  std::string model, mmproj, out = ".";
  bool cpu = false;
  int threads = 6;
  int n_embd_arg = 0;
  int image_max_tokens = -1;
  bool no_fa = false;
  std::vector<std::string> images;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model") model = argv[++i];
    else if (a == "--mmproj") mmproj = argv[++i];
    else if (a == "--out") out = argv[++i];
    else if (a == "--cpu") cpu = true;
    else if (a == "--threads") threads = std::stoi(argv[++i]);
    else if (a == "--n-embd") n_embd_arg = std::stoi(argv[++i]);
    else if (a == "--image-max-tokens") image_max_tokens = std::stoi(argv[++i]);
    else if (a == "--no-fa") no_fa = true;
    else images.push_back(a);
  }
  ggml_backend_load_all();  // release builds load the CPU backend dynamically
  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.vocab_only = true;
  llama_model* m = llama_model_load_from_file(model.c_str(), mp);
  if (!m) return 1;
  auto cp = mtmd_context_params_default();
  cp.use_gpu = !cpu;
  cp.n_threads = threads;
  cp.print_timings = false;
  cp.warmup = false;
  if (image_max_tokens > 0) cp.image_max_tokens = image_max_tokens;
  if (no_fa) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), m, cp);
  if (!ctx) return 1;
  // The text model is loaded vocab-only, so its width is not known here.
  int n_embd = n_embd_arg > 0 ? n_embd_arg : llama_model_n_embd_inp(m);
  if (n_embd <= 0) n_embd = 2304;

  for (const auto& path : images) {
    int w = 0, h = 0;
    std::vector<unsigned char> rgb;
    if (!read_ppm(path, w, h, rgb)) {
      std::cerr << "bad ppm " << path << "\n";
      return 1;
    }
    mtmd_bitmap* bm = mtmd_bitmap_init(w, h, rgb.data());
    const std::string text = std::string("x") + mtmd_default_marker() + "y";
    mtmd_input_text it{text.c_str(), text.size(), false, true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bms[1] = {bm};
    if (mtmd_tokenize(ctx, chunks, &it, bms, 1) != 0) return 1;
    std::ostringstream toks;
    const mtmd_input_chunk* img = nullptr;
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
      const auto* ch = mtmd_input_chunks_get(chunks, c);
      if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        size_t n = 0;
        const llama_token* t = mtmd_input_chunk_get_tokens_text(ch, &n);
        for (size_t k = 0; k < n; ++k) toks << (toks.tellp() > 0 ? "," : "") << t[k];
      } else {
        img = ch;
        toks << (toks.tellp() > 0 ? "," : "") << "\"IMG\"";
      }
    }
    const size_t n_tok = mtmd_input_chunk_get_n_tokens(img);
    const auto* itok = mtmd_input_chunk_get_tokens_image(img);
    const auto pos = mtmd_image_tokens_get_n_pos(itok);
    const auto gx = mtmd_image_tokens_get_nx(itok);
    const auto gy = mtmd_image_tokens_get_ny(itok);
    if (mtmd_encode_chunk(ctx, img) != 0) return 1;
    const float* e = mtmd_get_output_embd(ctx);
    std::string name = path.substr(path.find_last_of('/') + 1);
    name = name.substr(0, name.find_last_of('.'));
    std::vector<ggml_fp16_t> h16(n_tok * n_embd);
    ggml_fp32_to_fp16_row(e, h16.data(), static_cast<int64_t>(h16.size()));
    std::ofstream(out + "/" + name + ".f16", std::ios::binary)
        .write(reinterpret_cast<const char*>(h16.data()), static_cast<std::streamsize>(h16.size() * 2));
    std::cout << "{\"name\":\"" << name << "\",\"width\":" << w << ",\"height\":" << h
              << ",\"n_tokens\":" << n_tok << ",\"n_pos\":" << pos << ",\"grid_w\":" << gx << ",\"grid_h\":" << gy << ",\"n_embd\":" << n_embd
              << ",\"tokens\":[" << toks.str() << "],\"row_norms\":[";
    for (size_t t = 0; t < n_tok; ++t) {
      double s = 0;
      for (int k = 0; k < n_embd; ++k) s += double(e[t * n_embd + k]) * e[t * n_embd + k];
      char buf[32];
      std::snprintf(buf, sizeof buf, "%s%.6g", t ? "," : "", std::sqrt(s));
      std::cout << buf;
    }
    std::cout << "]}" << std::endl;
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bm);
  }
  mtmd_free(ctx);
  llama_model_free(m);
  return 0;
}
