// doli-replay: deterministic replay of a doli-run directory (spec 6.1 Tier C,
// plan M1.4 exit: "replay reproduces a run token for token").
//
//   doli-replay <model.gguf> <run-dir> [--tierc] [--attention V1,V2,...] [--out DIR]
//
// Rebuilds the engine with the run's mode and KV precision, re-runs the
// recorded prefill and rounds, and checks that the emitted tokens and the
// Tier A routing of every frame equal the original run's.
//
// --tierc also writes, for every generated position (into <run-dir>/tierc
// unless --out):
//   logit_lens.jsonl     top-5 tokens of every layer visit: the output norm
//                        and LM head applied to the visit's residual
//   expert_norms.jsonl   per visit and routed expert: [id, ||output||,
//                        ||contribution||] (contribution = output * routing
//                        weight * the expert's down scale)
//   attention_v<V>.f32   attention probabilities of visit V, per position
//                        [24 heads][pos + 1 keys] (index in attention.json)

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/kernels.h"
#include "common/build_info.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/engine.h"
#include "graph/inkling2_loop/model.h"
#include "runtime/generator.h"
#include "telemetry/recorder.h"

namespace fs = std::filesystem;
namespace ink = doli::inkling;
namespace tel = doli::telemetry;
namespace cu = doli::cuda;

namespace {

struct Args {
  fs::path model, run, out;
  bool tierc = false;
  std::vector<int> attention;
};

[[noreturn]] void usage() {
  std::cerr
      << "usage: doli-replay <model.gguf> <run-dir> [--tierc] [--attention V1,V2] [--out DIR]\n";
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
    if (s == "--tierc") {
      a.tierc = true;
    } else if (s == "--attention") {
      a.tierc = true;
      std::stringstream ss(next());
      std::string item;
      while (std::getline(ss, item, ',')) a.attention.push_back(std::stoi(item));
    } else if (s == "--out") {
      a.out = next();
    } else if (!s.empty() && s[0] == '-') {
      usage();
    } else if (a.model.empty()) {
      a.model = s;
    } else if (a.run.empty()) {
      a.run = s;
    } else {
      usage();
    }
  }
  if (a.model.empty() || a.run.empty()) usage();
  if (a.out.empty()) a.out = a.run / "tierc";
  return a;
}

// Tier C capture: per generated position, data of each visit.
struct Capture {
  static constexpr int kTop = 5;
  const ink::Model& m;
  const ink::CudaModel& head;
  std::int64_t first_pos;  // positions before this belong to the prompt
  std::vector<int> attention;
  // Pending copies of the round in flight (host buffers filled in stream order).
  struct Pending {
    int visit;
    std::int64_t p0, T;
    std::shared_ptr<cu::PinnedBuffer> x, norms, pos, sel, gate, attn;
    int layer = 0;
    std::int64_t keys = 0;
  };
  std::vector<Pending> pending;
  std::map<int, std::shared_ptr<cu::DeviceBuffer>> norm_dev, attn_dev;  // by device
  // Results by position.
  std::map<std::int64_t, std::vector<std::vector<float>>> x_by_pos;  // [48][E]
  struct ExpertNorm {
    int id;
    float out, contribution;
  };
  std::map<std::int64_t, std::vector<std::vector<ExpertNorm>>> experts;
  std::map<std::pair<int, std::int64_t>, std::vector<float>>
      attn_maps;  // (visit, pos) -> [H][pos+1]

  void hook(const ink::CudaSession::VisitTap& t) {
    if (t.p0 + t.T <= first_pos) return;  // prompt chunks
    const auto E = static_cast<std::size_t>(m.hp.n_embd);
    const auto T = static_cast<std::size_t>(t.T);
    const auto KU = static_cast<std::size_t>(m.hp.n_expert_used);
    cu::DeviceGuard g(t.device);
    Pending p;
    p.visit = t.visit;
    p.p0 = t.p0;
    p.T = t.T;
    p.x = std::make_shared<cu::PinnedBuffer>(T * E * 4);
    DOLI_CUDA_CHECK(cudaMemcpyAsync(p.x->data(), t.x, T * E * 4, cudaMemcpyDeviceToHost, t.stream));
    auto& nd = norm_dev[t.device];
    if (!nd || nd->size() < T * KU * 4)
      nd = std::make_shared<cu::DeviceBuffer>(t.device, T * KU * 4);
    cu::row_norms(t.expert_out, static_cast<std::int64_t>(T * KU), static_cast<std::int64_t>(E),
                  nd->as<float>(), 1, t.stream);
    p.norms = std::make_shared<cu::PinnedBuffer>(T * KU * 4);
    p.pos = std::make_shared<cu::PinnedBuffer>(T * KU * 4);
    p.sel = std::make_shared<cu::PinnedBuffer>(T * KU * 4);
    p.gate = std::make_shared<cu::PinnedBuffer>(T * KU * 4);
    p.layer = t.layer;
    DOLI_CUDA_CHECK(
        cudaMemcpyAsync(p.gate->data(), t.gate, T * KU * 4, cudaMemcpyDeviceToHost, t.stream));
    DOLI_CUDA_CHECK(
        cudaMemcpyAsync(p.norms->data(), nd->data(), T * KU * 4, cudaMemcpyDeviceToHost, t.stream));
    DOLI_CUDA_CHECK(cudaMemcpyAsync(p.pos->data(), t.pos_of_pair, T * KU * 4,
                                    cudaMemcpyDeviceToHost, t.stream));
    DOLI_CUDA_CHECK(
        cudaMemcpyAsync(p.sel->data(), t.sel, T * KU * 4, cudaMemcpyDeviceToHost, t.stream));
    if (std::find(attention.begin(), attention.end(), t.visit) != attention.end()) {
      p.keys = t.p0 + t.T;
      const std::size_t bytes = T * static_cast<std::size_t>(m.hp.n_head * p.keys) * 4;
      auto& ad = attn_dev[t.device];
      if (!ad || ad->size() < bytes) ad = std::make_shared<cu::DeviceBuffer>(t.device, bytes);
      cu::attention_probs(t.attn, ad->as<float>(), p.keys, t.stream);
      p.attn = std::make_shared<cu::PinnedBuffer>(bytes);
      DOLI_CUDA_CHECK(
          cudaMemcpyAsync(p.attn->data(), ad->data(), bytes, cudaMemcpyDeviceToHost, t.stream));
    }
    pending.push_back(std::move(p));
  }

  // The round's forward passes are complete: file the data by position (a
  // later round's rows replace rejected ones at the same positions).
  void collect() {
    const auto E = static_cast<std::size_t>(m.hp.n_embd);
    const auto KU = static_cast<std::size_t>(m.hp.n_expert_used);
    const auto H = static_cast<std::size_t>(m.hp.n_head);
    for (const auto& p : pending) {
      for (std::int64_t r = 0; r < p.T; ++r) {
        const std::int64_t pos = p.p0 + r;
        if (pos < first_pos) continue;
        auto& xs = x_by_pos[pos];
        xs.resize(48);
        const float* xr = p.x->as<float>() + static_cast<std::size_t>(r) * E;
        xs[static_cast<std::size_t>(p.visit)].assign(xr, xr + E);
        auto& ex = experts[pos];
        ex.resize(48);
        auto& row = ex[static_cast<std::size_t>(p.visit)];
        row.clear();
        for (std::size_t k = 0; k < KU; ++k) {
          const std::size_t pair = static_cast<std::size_t>(r) * KU + k;
          const int sorted = p.pos->as<int>()[pair];
          const int id = p.sel->as<int>()[pair];
          const float n = p.norms->as<float>()[sorted];
          const float* ds = m.layers[static_cast<std::size_t>(p.layer)].down_scale;
          const float scale = ds ? ds[id] : 1.0f;
          row.push_back({id, n, n * p.gate->as<float>()[pair] * scale});
        }
        if (p.attn) {
          const auto keys = static_cast<std::size_t>(pos + 1);
          std::vector<float> a(H * keys);
          for (std::size_t h = 0; h < H; ++h) {
            const float* src = p.attn->as<float>() + (static_cast<std::size_t>(r) * H + h) *
                                                         static_cast<std::size_t>(p.keys);
            std::copy(src, src + keys, a.begin() + static_cast<std::ptrdiff_t>(h * keys));
          }
          attn_maps[{p.visit, pos}] = std::move(a);
        }
      }
    }
    pending.clear();
  }

  // Logit lens on the head device, 16 rows at a time.
  void write(const fs::path& dir, const std::vector<std::int32_t>& tokens_by_pos) {
    fs::create_directories(dir);
    const auto E = static_cast<std::int64_t>(m.hp.n_embd);
    const auto V = static_cast<std::int64_t>(m.hp.n_vocab);
    cu::DeviceGuard g(head.device);
    cu::Stream st(head.device);
    constexpr int kRows = 16;
    cu::DeviceBuffer xin(head.device, kRows * E * 4), logits(head.device, kRows * V * 4),
        ids(head.device, kRows * cu::kMaxTopK * 4), lp(head.device, kRows * cu::kMaxTopK * 4);
    std::ofstream lens(dir / "logit_lens.jsonl"), norms(dir / "expert_norms.jsonl");
    for (const auto& [pos, xs] : x_by_pos) {
      std::vector<std::vector<int>> top_ids(48);
      std::vector<std::vector<float>> top_lp(48);
      for (int v0 = 0; v0 < 48; v0 += kRows) {
        std::vector<float> host(static_cast<std::size_t>(kRows * E), 0.0f);
        for (int v = v0; v < v0 + kRows; ++v)
          std::copy(xs[static_cast<std::size_t>(v)].begin(), xs[static_cast<std::size_t>(v)].end(),
                    host.begin() + (v - v0) * E);
        DOLI_CUDA_CHECK(cudaMemcpyAsync(xin.data(), host.data(), host.size() * 4,
                                        cudaMemcpyHostToDevice, st.get()));
        cu::rms_norm(xin.as<float>(), E, head.output_norm, xin.as<float>(), E, kRows, E,
                     m.hp.rms_eps, st.get());
        cu::mat_mul(head.output, xin.as<float>(), kRows, E, logits.as<float>(), V, st.get());
        if (m.hp.logit_softcap > 0)
          cu::softcap(logits.as<float>(), kRows * V, m.hp.logit_softcap, st.get());
        cu::top_k_logprobs_rows(logits.as<float>(), kRows, V, V, kTop, ids.as<int>(),
                                lp.as<float>(), cu::kMaxTopK, st.get());
        std::vector<int> hi(kRows * cu::kMaxTopK);
        std::vector<float> hl(kRows * cu::kMaxTopK);
        DOLI_CUDA_CHECK(cudaMemcpyAsync(hi.data(), ids.data(), hi.size() * 4,
                                        cudaMemcpyDeviceToHost, st.get()));
        DOLI_CUDA_CHECK(
            cudaMemcpyAsync(hl.data(), lp.data(), hl.size() * 4, cudaMemcpyDeviceToHost, st.get()));
        st.synchronize();
        for (int v = v0; v < v0 + kRows; ++v) {
          const auto o = static_cast<std::size_t>((v - v0) * cu::kMaxTopK);
          top_ids[static_cast<std::size_t>(v)].assign(
              hi.begin() + static_cast<std::ptrdiff_t>(o),
              hi.begin() + static_cast<std::ptrdiff_t>(o + kTop));
          top_lp[static_cast<std::size_t>(v)].assign(
              hl.begin() + static_cast<std::ptrdiff_t>(o),
              hl.begin() + static_cast<std::ptrdiff_t>(o + kTop));
        }
      }
      doli::json::Value line = doli::json::Object{};
      line.set("pos", pos);
      const auto ti = static_cast<std::size_t>(pos);
      line.set("token", ti < tokens_by_pos.size() ? tokens_by_pos[ti] : -1);
      doli::json::Array vis;
      for (int v = 0; v < 48; ++v) {
        doli::json::Array pair;
        doli::json::Array a, b;
        for (int k = 0; k < kTop; ++k) {
          a.emplace_back(top_ids[static_cast<std::size_t>(v)][static_cast<std::size_t>(k)]);
          b.emplace_back(static_cast<double>(
              top_lp[static_cast<std::size_t>(v)][static_cast<std::size_t>(k)]));
        }
        pair.emplace_back(a);
        pair.emplace_back(b);
        vis.emplace_back(pair);
      }
      line.set("visits", vis);
      lens << doli::json::dump(line) << "\n";

      doli::json::Value nl = doli::json::Object{};
      nl.set("pos", pos);
      doli::json::Array ev;
      for (const auto& row : experts[pos]) {
        doli::json::Array r;
        for (const auto& e : row)
          r.emplace_back(doli::json::Array{e.id, static_cast<double>(e.out),
                                           static_cast<double>(e.contribution)});
        ev.emplace_back(r);
      }
      nl.set("experts", ev);
      norms << doli::json::dump(nl) << "\n";
    }
    if (!attn_maps.empty()) {
      doli::json::Value index = doli::json::Object{};
      std::map<int, std::ofstream> files;
      std::map<int, std::int64_t> offsets;
      doli::json::Value entries = doli::json::Array{};
      for (const auto& [key, a] : attn_maps) {
        const auto [visit, pos] = key;
        auto& f = files[visit];
        if (!f.is_open())
          f.open(dir / ("attention_v" + std::to_string(visit) + ".f32"), std::ios::binary);
        doli::json::Value e = doli::json::Object{};
        e.set("visit", visit);
        e.set("pos", pos);
        e.set("offset_floats", offsets[visit]);
        e.set("heads", m.hp.n_head);
        e.set("keys", pos + 1);
        entries.push_back(e);
        f.write(reinterpret_cast<const char*>(a.data()),
                static_cast<std::streamsize>(a.size() * 4));
        offsets[visit] += static_cast<std::int64_t>(a.size());
      }
      index.set("maps", entries);
      std::ofstream(dir / "attention.json") << doli::json::dump(index) << "\n";
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  std::ifstream in(args.run / "run.json");
  if (!in) {
    std::cerr << "no run.json in " << args.run << "\n";
    return 2;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  const auto rec = doli::runtime::RunRecord::from_json(ss.str());
  if (rec.engine_build != doli::build_info().git_revision)
    std::cerr << "note: recorded with build " << rec.engine_build << ", replaying with "
              << doli::build_info().git_revision << "\n";

  const auto tf = doli::gguf::GgufFile::open(args.model);
  const auto target = ink::Model::load(tf);
  ink::Engine::Options eo;
  eo.mode = rec.mode;
  eo.ubatch = rec.ubatch;
  eo.global_kv = rec.global_kv == "f16" ? doli::kv::Storage::F16 : doli::kv::Storage::Q8_0;
  eo.verify_max = 8;
  eo.telemetry = true;
  ink::Engine engine(target, eo);
  auto& s = engine.session();

  const auto trace_path = fs::temp_directory_path() / ("doli-replay-" + rec.id + ".trace");
  doli::telemetry::Recorder::Options ro;
  ro.trace = trace_path;
  auto recorder = std::make_unique<doli::telemetry::Recorder>(ro);
  doli::runtime::Generator gen(s, nullptr, {}, recorder.get());

  std::unique_ptr<Capture> cap;
  if (args.tierc) {
    cap = std::make_unique<Capture>(Capture{target,
                                            engine.head_model(),
                                            static_cast<std::int64_t>(rec.prompt.size()),
                                            args.attention,
                                            {},
                                            {},
                                            {},
                                            {},
                                            {},
                                            {}});
    s.set_visit_hook([&](const ink::CudaSession::VisitTap& t) { cap->hook(t); });
  }
  const auto out = gen.replay(rec, [&] {
    if (cap) cap->collect();
  });
  recorder.reset();  // flush

  std::size_t same = 0;
  while (same < out.size() && same < rec.output.size() && out[same] == rec.output[same]) ++same;
  const bool tokens_ok = same == rec.output.size() && out.size() == rec.output.size();
  std::cout << "tokens: " << same << "/" << rec.output.size() << " reproduced"
            << (tokens_ok ? "" : " (DIVERGES at " + std::to_string(same) + ")") << "\n";

  // Tier A routing, frame by frame.
  std::size_t frames = 0, routing_same = 0;
  {
    tel::TraceReader a(args.run / "frames.trace"), b(trace_path);
    while (true) {
      const auto fa = a.next(), fb = b.next();
      if (!fa || !fb) break;
      ++frames;
      // Readers select the layout by the frame's version (1: Inkling, 2: Qwen4).
      bool routing = fa->version == fb->version;
      if (routing && fa->version == tel::kFrameVersion2) {
        const auto va = tel::as_v2(*fa), vb = tel::as_v2(*fb);
        routing = std::memcmp(va.expert, vb.expert, sizeof va.expert) == 0 &&
                  std::memcmp(va.gate, vb.gate, sizeof va.gate) == 0;
      } else if (routing) {
        routing = std::memcmp(fa->expert, fb->expert, sizeof fa->expert) == 0 &&
                  std::memcmp(fa->gate, fb->gate, sizeof fa->gate) == 0;
      }
      if (fa->pos == fb->pos && fa->token == fb->token && fa->next == fb->next && routing) ++routing_same;
    }
  }
  fs::remove(trace_path);
  std::cout << "frames: " << routing_same << "/" << frames
            << " with identical routing (expert ids and gate weights)\n";

  if (cap) {
    std::vector<std::int32_t> by_pos = rec.prompt;
    by_pos.insert(by_pos.end(), rec.output.begin(), rec.output.end());
    cap->collect();
    cap->write(args.out, by_pos);
    std::cout << "tier C: " << cap->x_by_pos.size() << " positions written to " << args.out.string()
              << "\n";
  }
  return tokens_ok && routing_same == frames ? 0 : 1;
}
