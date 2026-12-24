// doli-vision: encodes PPM images with the vision tower and reports timing;
// with --oracle DIR compares against reference embeddings (FP16 files
// written by bench/oracle/mtmd_dump.cpp).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "backend/cpu/quant.h"
#include "vision/vision.h"

namespace vis = doli::vision;

int main(int argc, char** argv) {
  std::string mmproj, oracle;
  vis::Encoder::Options opt;
  std::vector<std::string> images;
  int reps = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--mmproj" && i + 1 < argc) mmproj = argv[++i];
    else if (a == "--oracle" && i + 1 < argc) oracle = argv[++i];
    else if (a == "--threads" && i + 1 < argc) opt.n_threads = std::stoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
    else if (a == "--q8") opt.precision = vis::Precision::kQ8;
    else if (a == "--gpu" && i + 1 < argc) opt.gpu_device = std::stoi(argv[++i]);
    else if (a == "-h" || a == "--help") {
      std::cout << "usage: doli-vision --mmproj FILE [--q8] [--gpu N] [--threads N] [--reps N] [--oracle DIR] IMG.ppm...\n";
      return 0;
    } else images.push_back(a);
  }
  if (mmproj.empty() || images.empty()) {
    std::cerr << "doli-vision: --mmproj and at least one image are required\n";
    return 2;
  }
  try {
    const auto t0 = std::chrono::steady_clock::now();
    auto enc = vis::Encoder::load(mmproj, opt);
    std::printf("load %.2f s (%s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                opt.precision == vis::Precision::kQ8 ? "q8" : "f32");
    for (const auto& path : images) {
      const auto im = vis::read_ppm(path);
      vis::Encoded e;
      double best = 1e9;
      for (int r = 0; r < reps; ++r) {
        const auto t = std::chrono::steady_clock::now();
        e = enc->encode(im);
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
      }
      std::string name = path.substr(path.find_last_of('/') + 1);
      name = name.substr(0, name.find_last_of('.'));
      std::printf("%-12s %4dx%-4d -> %2dx%-2d = %4lld tokens  %8.1f ms", name.c_str(), im.width, im.height,
                  e.grid_w, e.grid_h, static_cast<long long>(e.n_tokens()), best * 1e3);
      if (!oracle.empty()) {
        std::ifstream f(oracle + "/" + name + ".f16", std::ios::binary);
        std::vector<std::uint16_t> ref(e.embd.size());
        f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * 2));
        if (static_cast<std::size_t>(f.gcount()) != ref.size() * 2) {
          std::printf("  (oracle size mismatch)\n");
          continue;
        }
        double cmin = 1, csum = 0, maxabs = 0;
        for (std::int64_t t = 0; t < e.n_tokens(); ++t) {
          double ab = 0, aa = 0, bb = 0;
          for (int i = 0; i < e.n_out; ++i) {
            const double a = e.row(t)[i];
            const double b = doli::cpu::fp16_to_fp32(ref[static_cast<std::size_t>(t * e.n_out + i)]);
            ab += a * b;
            aa += a * a;
            bb += b * b;
            maxabs = std::max(maxabs, std::abs(a - b));
          }
          const double cs = ab / std::sqrt(aa * bb);
          cmin = std::min(cmin, cs);
          csum += cs;
        }
        std::printf("  cos min %.6f mean %.6f  max|d| %.4f", cmin, csum / static_cast<double>(e.n_tokens()), maxabs);
      }
      std::printf("\n");
    }
  } catch (const std::exception& ex) {
    std::cerr << "doli-vision: " << ex.what() << "\n";
    return 1;
  }
  return 0;
}
