// doli-calibrate: per-device cost table for the placement planner (spec 5.5)
// and the single-device kernel timings of plan M1.2.
//
// For each device it measures the GPU time of every layer evaluation
// ("visit": 6 prefix, 3 x 12 core, 6 suffix, then the output head):
//   - decode: one token at a time at each context length in --ctx;
//   - prefill: one chunk of --ubatch tokens at each context length.
// A visit is only timed while its layer's experts are in device memory, so
// the tool loads the model several times with different layers' experts in
// host memory until every layer has been covered. Context positions are
// reached with CudaSession::set_position_for_timing (the caches hold stale
// rows; costs do not depend on the values).
//
// It also times the decode mat-vec for each weight format at Inkling's
// shapes and reports the achieved read bandwidth next to a device-to-device
// copy, which answers plan item P1-g (NVFP4 decode speed on sm_70).
//
// With --usage (Qwen4): the expert-usage table instead (qwen4_usage.cpp).
//
// Usage:
//   doli-calibrate <model.gguf> [--device N]... [--ctx 0,8192,32768] [--tokens N]
//                  [--ubatch N] [--kv f16|q8_0] [--out DIR] [--no-graphs]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/device.h"
#include "backend/cuda/kernels.h"
#include "common/build_info.h"
#include "common/json_writer.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/cuda_model.h"
#include "graph/inkling2_loop/cuda_session.h"
#include "graph/inkling2_loop/model.h"

namespace fs = std::filesystem;
namespace ink = doli::inkling;
namespace cu = doli::cuda;

namespace {

struct Args {
  fs::path model;
  std::vector<int> devices;
  std::vector<std::int64_t> ctx = {0, 8192, 32768};
  int tokens = 8;
  int ubatch = 256;
  std::string kv = "f16";
  fs::path out;
  bool graphs = true;
};

[[noreturn]] void usage() {
  std::cerr << "usage: doli-calibrate <model.gguf> [--device N]... [--ctx 0,8192,32768] "
               "[--tokens N]\n"
               "                      [--ubatch N] [--kv f16|q8_0] [--out DIR] [--no-graphs]\n";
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
    if (s == "--device") {
      a.devices.push_back(std::stoi(next()));
    } else if (s == "--ctx") {
      a.ctx.clear();
      std::stringstream ss(next());
      std::string item;
      while (std::getline(ss, item, ',')) a.ctx.push_back(std::stoll(item));
    } else if (s == "--tokens") {
      a.tokens = std::stoi(next());
    } else if (s == "--ubatch") {
      a.ubatch = std::stoi(next());
    } else if (s == "--kv") {
      a.kv = next();
    } else if (s == "--no-graphs") {  // skip the graph vs stream comparison
      a.graphs = false;
    } else if (s == "--out") {
      a.out = next();
    } else if (!s.empty() && s[0] == '-') {
      usage();
    } else if (a.model.empty()) {
      a.model = s;
    } else {
      usage();
    }
  }
  if (a.model.empty() || a.ctx.empty() || a.tokens < 1) usage();
  if (a.kv != "f16" && a.kv != "q8_0") usage();
  if (a.out.empty()) a.out = fs::path(DOLI_SOURCE_DIR) / "bench" / "calibration";
  std::sort(a.ctx.begin(), a.ctx.end());
  return a;
}

// Physical layer of each visit (schedule order), -1 for the head.
int visit_layer(const ink::HParams& hp, int v) {
  if (v < hp.loop_start) return v;
  const int core_visits = hp.loop_passes * hp.loop_len();
  if (v < hp.loop_start + core_visits) return hp.loop_start + (v - hp.loop_start) % hp.loop_len();
  if (v < hp.n_slots()) return hp.loop_end + (v - hp.loop_start - core_visits);
  return -1;
}

std::string visit_label(const ink::HParams& hp, int v) {
  if (v >= hp.n_slots()) return "head";
  const int l = visit_layer(hp, v);
  if (v < hp.loop_start) return "prefix L" + std::to_string(l);
  if (v < hp.loop_start + hp.loop_passes * hp.loop_len()) {
    const int pass = (v - hp.loop_start) / hp.loop_len() + 1;
    return "core p" + std::to_string(pass) + " L" + std::to_string(l);
  }
  return "suffix L" + std::to_string(l);
}

struct VisitTimes {
  // [ctx index][visit] milliseconds; NaN-free only where measured.
  std::vector<std::vector<std::optional<double>>> decode_ms;   // per token
  std::vector<std::vector<std::optional<double>>> prefill_ms;  // per chunk of ubatch tokens
};

struct KernelTime {
  std::string what;
  std::string type;
  std::int64_t n_in = 0, n_out = 0;
  double bytes = 0, us = 0;
  double flops = 0;  // prefill GEMMs
  double gbps() const { return bytes / (us * 1e3); }
  double tflops() const { return flops / (us * 1e6); }
};

double copy_bandwidth_gbps(int device) {
  cu::DeviceGuard g(device);
  const std::size_t n = std::size_t{256} << 20;
  cu::DeviceBuffer a(device, n), b(device, n);
  cu::Event e0(device), e1(device);
  DOLI_CUDA_CHECK(cudaMemcpy(b.data(), a.data(), n, cudaMemcpyDeviceToDevice));
  e0.record(nullptr);
  const int reps = 10;
  for (int i = 0; i < reps; ++i)
    DOLI_CUDA_CHECK(cudaMemcpyAsync(b.data(), a.data(), n, cudaMemcpyDeviceToDevice, nullptr));
  e1.record(nullptr);
  const double ms = cu::Event::elapsed_ms(e0, e1);
  return 2.0 * static_cast<double>(n) * reps / (ms * 1e6);  // read + write
}

KernelTime time_matvec(int device, const std::string& what, const cu::Weight& w) {
  cu::DeviceGuard g(device);
  cu::DeviceBuffer x(device, static_cast<std::size_t>(w.n_in) * 4),
      y(device, static_cast<std::size_t>(w.n_out) * 4);
  DOLI_CUDA_CHECK(cudaMemset(x.data(), 0, x.size()));
  cu::Event e0(device), e1(device);
  cu::mat_mul(w, x.as<float>(), 1, w.n_in, y.as<float>(), w.n_out, nullptr);
  const int reps = 50;
  e0.record(nullptr);
  for (int i = 0; i < reps; ++i)
    cu::mat_mul(w, x.as<float>(), 1, w.n_in, y.as<float>(), w.n_out, nullptr);
  e1.record(nullptr);
  KernelTime k;
  k.what = what;
  k.type = std::string(doli::gguf::type_traits(w.type).name);
  k.n_in = w.n_in;
  k.n_out = w.n_out;
  k.bytes = static_cast<double>(w.row_stride) * static_cast<double>(w.n_out);
  k.us = cu::Event::elapsed_ms(e0, e1) * 1e3 / reps;
  return k;
}

// Prefill GEMM over T tokens: dense, or one stacked expert tensor with each
// token routed to k distinct random experts.
KernelTime time_gemm(int device, const std::string& what, const cu::Weight& w, int T, int k,
                     int n_expert, std::mt19937& rng) {
  cu::DeviceGuard g(device);
  const bool experts = k > 0;
  const int rows = experts ? T * k : T;
  cu::DeviceBuffer x(device, static_cast<std::size_t>(T) * w.n_in * 4),
      y(device, static_cast<std::size_t>(rows) * w.n_out * 4);
  DOLI_CUDA_CHECK(cudaMemset(x.data(), 0, x.size()));
  cu::MoeRows mr;
  std::vector<cu::DeviceBuffer> bufs;
  if (experts) {
    std::vector<int> sel;
    std::vector<int> perm(static_cast<std::size_t>(n_expert));
    for (int t = 0; t < T; ++t) {
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), rng);
      sel.insert(sel.end(), perm.begin(), perm.begin() + k);
    }
    auto ibuf = [&](std::size_t n) -> int* {
      bufs.emplace_back(device, n * 4);
      return bufs.back().as<int>();
    };
    const auto mt = static_cast<std::size_t>(cu::moe_max_tiles(rows, n_expert));
    int* dsel = ibuf(sel.size());
    DOLI_CUDA_CHECK(cudaMemcpy(dsel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
    cu::MoeSortOut so{ibuf(sel.size()),
                      ibuf(sel.size()),
                      ibuf(sel.size()),
                      ibuf(static_cast<std::size_t>(n_expert)),
                      ibuf(static_cast<std::size_t>(n_expert)),
                      ibuf(mt),
                      ibuf(mt),
                      ibuf(1)};
    cu::moe_sort(dsel, T, k, n_expert, so, nullptr);
    mr = cu::moe_rows(so, T, k, n_expert);
  }
  auto run = [&] {
    if (experts) {
      cu::mat_mul_experts(w, x.as<float>(), w.n_in, mr, y.as<float>(), w.n_out, nullptr);
    } else {
      cu::mat_mul(w, x.as<float>(), T, w.n_in, y.as<float>(), w.n_out, nullptr);
    }
  };
  run();
  cu::Event e0(device), e1(device);
  const int reps = 5;
  e0.record(nullptr);
  for (int i = 0; i < reps; ++i) run();
  e1.record(nullptr);
  KernelTime kt;
  kt.what = what;
  kt.type = std::string(doli::gguf::type_traits(w.type).name);
  kt.n_in = w.n_in;
  kt.n_out = w.n_out;
  kt.us = cu::Event::elapsed_ms(e0, e1) * 1e3 / reps;
  kt.flops = 2.0 * rows * static_cast<double>(w.n_in) * static_cast<double>(w.n_out);
  return kt;
}

cu::Weight one_expert(const cu::Weight& stacked, int e) {
  cu::Weight w = stacked;
  w.data =
      static_cast<const char*>(stacked.data) + static_cast<std::size_t>(e) * stacked.expert_stride;
  return w;
}

}  // namespace

int run_qwen4_usage(int argc, char** argv);  // qwen4_usage.cpp

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--usage") return run_qwen4_usage(argc, argv);
  const Args args = parse_args(argc, argv);
  std::cerr << "doli-calibrate " << doli::build_info().version << " ("
            << doli::build_info().git_revision << ")\n";
  const auto file = doli::gguf::GgufFile::open(args.model);
  const auto model = ink::Model::load(file);
  const auto& hp = model.hp;
  const int n_visits = hp.n_slots() + 1;  // + head

  cu::pin_device_order();
  const auto all_devs = cu::enumerate_devices();
  std::vector<int> dev_ids = args.devices;
  if (dev_ids.empty()) {
    for (const auto& d : all_devs) dev_ids.push_back(d.index);
  }

  fs::create_directories(args.out);
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> tok(0, hp.n_vocab - 1);
  auto random_tokens = [&](int n) {
    std::vector<std::int32_t> t(static_cast<std::size_t>(n));
    for (auto& v : t) v = tok(rng);
    return t;
  };

  for (int dev_id : dev_ids) {
    if (dev_id < 0 || dev_id >= static_cast<int>(all_devs.size())) {
      std::cerr << "no device " << dev_id << "\n";
      return 2;
    }
    const auto& dev = all_devs[static_cast<std::size_t>(dev_id)];
    std::cerr << "\n== device " << dev.index << ": " << dev.name << " (sm_" << dev.sm() << "), "
              << (dev.free_bytes >> 20) << " MiB free\n";

    ink::CudaSession::Options so;
    so.max_ctx = args.ctx.back() + args.ubatch + 4 * args.tokens + 16;
    so.ubatch = args.ubatch;
    so.global_kv = args.kv == "q8_0" ? doli::kv::Storage::Q8_0 : doli::kv::Storage::F16;
    so.profile_layers = true;
    const std::size_t reserve = ink::CudaSession::device_reserve(model, so);
    const std::size_t budget = dev.free_bytes > reserve ? dev.free_bytes - reserve : 0;

    VisitTimes vt;
    vt.decode_ms.assign(args.ctx.size(), std::vector<std::optional<double>>(n_visits));
    vt.prefill_ms.assign(args.ctx.size(), std::vector<std::optional<double>>(n_visits));
    std::vector<double> wall_graph(args.ctx.size(), 0.0), wall_stream(args.ctx.size(), 0.0);
    std::int64_t kv_mib = 0, scratch_mib = 0;
    std::vector<KernelTime> kernels, gemms;
    std::set<std::string> kernels_done, gemms_done;
    std::set<int> covered;
    int runs = 0;
    while (static_cast<int>(covered.size()) < hp.n_layer) {
      // Layers already measured go to host memory first.
      std::vector<int> first(covered.begin(), covered.end());
      const auto host = ink::CudaModel::choose_host_experts(model, budget, first);
      const std::set<int> host_set(host.begin(), host.end());
      std::vector<int> resident;
      for (int l = 0; l < hp.n_layer; ++l) {
        if (!host_set.count(l) && !covered.count(l)) resident.push_back(l);
      }
      if (resident.empty()) {
        std::cerr << "cannot make the remaining layers resident within the budget\n";
        break;
      }
      ++runs;
      std::cerr << "run " << runs << ": experts in host memory for layers";
      for (int l : host) std::cerr << " " << l;
      std::cerr << "\n";
      const auto t_load = std::chrono::steady_clock::now();
      ink::CudaModel::Options mo;
      mo.device = dev.index;
      mo.host_expert_layers = host;
      ink::CudaModel cm(model, mo);
      ink::CudaSession session(cm, so);
      std::cerr << "  loaded in "
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count()
                << " s; weights " << (cm.device_bytes >> 20) << " MiB on device, "
                << (cm.host_bytes >> 20) << " MiB in host memory; session: kv "
                << (session.kv_bytes() >> 20) << " MiB, scratch " << (session.scratch_bytes() >> 20)
                << " MiB\n";
      kv_mib = static_cast<std::int64_t>(session.kv_bytes() >> 20);
      scratch_mib = static_cast<std::int64_t>(session.scratch_bytes() >> 20);

      const auto warm = random_tokens(args.ubatch);
      session.decode(warm);  // warm-up
      for (std::size_t ci = 0; ci < args.ctx.size(); ++ci) {
        const std::int64_t ctx = args.ctx[ci];
        // Prefill chunk at this position.
        session.reset();
        session.set_position_for_timing(ctx);
        session.decode(random_tokens(args.ubatch));
        const auto pf = session.last_visit_ms();
        // Decode tokens.
        std::vector<double> acc(static_cast<std::size_t>(n_visits), 0.0);
        for (int t = 0; t < args.tokens + 1; ++t) {
          const auto one = random_tokens(1);
          session.decode(one);
          if (t == 0) continue;  // first token after a chunk: warm-up
          const auto& ms = session.last_visit_ms();
          for (int v = 0; v < n_visits; ++v)
            acc[static_cast<std::size_t>(v)] += ms[static_cast<std::size_t>(v)];
        }
        // End-to-end decode with and without graph replay, for this run's
        // placement (host-memory experts included): the difference is the
        // host launch cost that graphs remove.
        if (args.graphs && runs == 1) {
          session.set_profile_layers(false);
          for (bool g : {true, false}) {
            session.set_cuda_graphs(g);
            session.decode(random_tokens(1));
            const auto w0 = std::chrono::steady_clock::now();
            for (int t = 0; t < args.tokens; ++t) session.decode(random_tokens(1));
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0)
                    .count() /
                args.tokens;
            (g ? wall_graph : wall_stream)[ci] = ms;
          }
          session.set_cuda_graphs(true);
          session.set_profile_layers(true);
        }
        for (int v = 0; v < n_visits; ++v) {
          const int l = visit_layer(hp, v);
          const bool ok = l < 0 || !host_set.count(l);
          if (!ok) continue;
          auto& d = vt.decode_ms[ci][static_cast<std::size_t>(v)];
          auto& p = vt.prefill_ms[ci][static_cast<std::size_t>(v)];
          if (!d) d = acc[static_cast<std::size_t>(v)] / args.tokens;
          if (!p) p = pf[static_cast<std::size_t>(v)];
        }
      }

      // Kernel timings for weights resident in this run.
      auto bench = [&](const std::string& key, const cu::Weight& w, int layer) {
        if (kernels_done.count(key) || (layer >= 0 && host_set.count(layer))) return;
        kernels.push_back(time_matvec(dev.index, key, w));
        kernels_done.insert(key);
      };
      const int core = hp.loop_start + 4, q5 = hp.n_layer - 2;
      bench("attn_q (Q8_0)", cm.layers[static_cast<std::size_t>(core)].wq, -1);
      bench("attn_sink (BF16)", cm.layers[static_cast<std::size_t>(core)].w_sink, -1);
      bench("router (F32)", cm.layers[static_cast<std::size_t>(core)].router, -1);
      bench("expert gate_up (NVFP4)",
            one_expert(cm.layers[static_cast<std::size_t>(core)].gate_up_exps, 3), core);
      bench("expert down (NVFP4)",
            one_expert(cm.layers[static_cast<std::size_t>(core)].down_exps, 3), core);
      bench("expert gate_up (Q5_K)",
            one_expert(cm.layers[static_cast<std::size_t>(q5)].gate_up_exps, 3), q5);
      bench("expert down (Q8_0)", one_expert(cm.layers[static_cast<std::size_t>(q5)].down_exps, 3),
            q5);
      bench("lm head (Q8_0)", cm.output, -1);
      auto bench_gemm = [&](const std::string& key, const cu::Weight& w, int layer, int k) {
        if (gemms_done.count(key) || (layer >= 0 && host_set.count(layer))) return;
        gemms.push_back(time_gemm(dev.index, key, w, args.ubatch, k, hp.n_expert, rng));
        gemms_done.insert(key);
      };
      const auto& Lc = cm.layers[static_cast<std::size_t>(core)];
      const auto& Lq = cm.layers[static_cast<std::size_t>(q5)];
      bench_gemm("attn_q (Q8_0)", Lc.wq, -1, 0);
      bench_gemm("experts gate_up (NVFP4)", Lc.gate_up_exps, core, hp.n_expert_used);
      bench_gemm("experts down (NVFP4)", Lc.down_exps, core, hp.n_expert_used);
      bench_gemm("experts gate_up (Q5_K)", Lq.gate_up_exps, q5, hp.n_expert_used);
      bench_gemm("experts down (Q8_0)", Lq.down_exps, q5, hp.n_expert_used);

      for (int l : resident) covered.insert(l);
    }

    // Summary.
    const double copy_gbps = copy_bandwidth_gbps(dev.index);
    std::printf("\n%s (sm_%d), kv %s, ubatch %d, %d load run(s)\n", dev.name.c_str(), dev.sm(),
                args.kv.c_str(), args.ubatch, runs);
    std::printf("device-to-device copy: %.0f GB/s\n", copy_gbps);
    std::printf("%-26s %-6s %10s %8s %9s %6s\n", "decode mat-vec", "type", "MiB", "us", "GB/s",
                "%copy");
    for (const auto& k : kernels) {
      std::printf("%-26s %-6s %10.2f %8.1f %9.0f %5.0f%%\n", k.what.c_str(), k.type.c_str(),
                  k.bytes / (1 << 20), k.us, k.gbps(), 100.0 * k.gbps() / copy_gbps);
    }
    std::printf("%-26s %-6s %8s %10s   (prefill, %d tokens)\n", "prefill GEMM", "type", "ms",
                "TFLOP/s", args.ubatch);
    for (const auto& k : gemms) {
      std::printf("%-26s %-6s %8.3f %10.2f\n", k.what.c_str(), k.type.c_str(), k.us / 1e3,
                  k.tflops());
    }
    auto group_sum = [&](const std::vector<std::optional<double>>& ms, int v0, int v1) {
      double s = 0;
      bool all = true;
      for (int v = v0; v < v1; ++v) {
        if (ms[static_cast<std::size_t>(v)]) {
          s += *ms[static_cast<std::size_t>(v)];
        } else {
          all = false;
        }
      }
      return std::make_pair(s, all);
    };
    const int c0 = hp.loop_start, c1 = c0 + hp.loop_passes * hp.loop_len();
    bool any_missing = false;
    std::printf("\n%-8s %9s %9s %9s %9s %9s %9s %10s   %s\n", "ctx", "prefix", "core p1", "core p2",
                "core p3", "suffix", "head", "decode", "prefill (all layers on this card)");
    for (std::size_t ci = 0; ci < args.ctx.size(); ++ci) {
      const auto& d = vt.decode_ms[ci];
      const auto pre = group_sum(d, 0, c0);
      const auto p1 = group_sum(d, c0, c0 + hp.loop_len());
      const auto p2 = group_sum(d, c0 + hp.loop_len(), c0 + 2 * hp.loop_len());
      const auto p3 = group_sum(d, c0 + 2 * hp.loop_len(), c1);
      const auto suf = group_sum(d, c1, hp.n_slots());
      const auto head = group_sum(d, hp.n_slots(), n_visits);
      const auto all = group_sum(d, 0, n_visits);
      const auto pf = group_sum(vt.prefill_ms[ci], 0, n_visits);
      any_missing |= !all.second || !pf.second;
      std::printf("%-8lld %9.2f %9.2f %9.2f %9.2f %9.2f %9.2f %7.2f ms%s  %.0f tok/s%s\n",
                  static_cast<long long>(args.ctx[ci]), pre.first, p1.first, p2.first, p3.first,
                  suf.first, head.first, all.first, all.second ? "" : "*",
                  args.ubatch / (pf.first / 1e3), pf.second ? "" : "*");
    }
    if (any_missing) std::printf("(* some visits not measured)\n");
    if (args.graphs) {
      std::printf("\nend-to-end decode in run 1 (its host-memory experts included):\n");
      for (std::size_t ci = 0; ci < args.ctx.size(); ++ci) {
        std::printf("  ctx %-6lld graph %.2f ms/token, stream launches %.2f ms/token\n",
                    static_cast<long long>(args.ctx[ci]), wall_graph[ci], wall_stream[ci]);
      }
    }

    // JSON.
    doli::JsonWriter w;
    w.begin_object();
    w.field("tool", "doli-calibrate");
    w.field("build", doli::build_info().git_revision);
    {
      const std::time_t now = std::time(nullptr);
      char buf[32];
      std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
      w.field("time", std::string(buf));
    }
    w.field("model", args.model.filename().string());
    w.key("device").begin_object();
    w.field("name", dev.name);
    w.field("sm", dev.sm());
    w.field("pci_bus_id", dev.pci_bus_id);
    w.field("free_mib", static_cast<std::int64_t>(dev.free_bytes >> 20));
    w.end_object();
    w.field("kv", args.kv);
    w.key("run1_decode_wall_ms").begin_array();
    for (std::size_t ci = 0; ci < args.ctx.size(); ++ci) {
      w.begin_object();
      w.field("ctx", args.ctx[ci]);
      w.field("graph", wall_graph[ci]);
      w.field("stream", wall_stream[ci]);
      w.end_object();
    }
    w.end_array();
    w.field("ubatch", args.ubatch);
    w.field("max_ctx", so.max_ctx);
    w.field("kv_mib", kv_mib);
    w.field("scratch_mib", scratch_mib);
    w.field("decode_tokens_averaged", args.tokens);
    w.field("copy_gbps", copy_gbps);
    w.key("kernels").begin_array();
    for (const auto& k : kernels) {
      w.begin_object();
      w.field("what", k.what);
      w.field("type", k.type);
      w.field("n_in", k.n_in);
      w.field("n_out", k.n_out);
      w.field("bytes", k.bytes);
      w.field("us", k.us);
      w.field("gbps", k.gbps());
      w.end_object();
    }
    w.end_array();
    w.key("prefill_gemms").begin_array();
    for (const auto& k : gemms) {
      w.begin_object();
      w.field("what", k.what);
      w.field("type", k.type);
      w.field("tokens", args.ubatch);
      w.field("us", k.us);
      w.field("tflops", k.tflops());
      w.end_object();
    }
    w.end_array();
    w.key("visits").begin_array();
    for (int v = 0; v < n_visits; ++v) w.value(visit_label(hp, v));
    w.end_array();
    w.key("cost").begin_array();
    for (std::size_t ci = 0; ci < args.ctx.size(); ++ci) {
      w.begin_object();
      w.field("ctx", args.ctx[ci]);
      w.key("decode_ms").begin_array();
      for (const auto& m : vt.decode_ms[ci]) m ? w.value(*m) : w.null();
      w.end_array();
      w.key("prefill_chunk_ms").begin_array();
      for (const auto& m : vt.prefill_ms[ci]) m ? w.value(*m) : w.null();
      w.end_array();
      w.end_object();
    }
    w.end_array();
    w.end_object();
    std::string safe = dev.name;
    for (auto& c : safe) {
      if (!std::isalnum(static_cast<unsigned char>(c))) c = '-';
    }
    const fs::path out =
        args.out / ("sm" + std::to_string(dev.sm()) + "-" + safe + "-kv" + args.kv + ".json");
    std::ofstream(out) << w.str() << "\n";
    std::cerr << "wrote " << out << "\n";
  }
  return 0;
}
