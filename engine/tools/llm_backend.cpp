#include "tools/llm_backend.h"

#include <iostream>
#include <stdexcept>

#include "gguf/gguf.h"
#include "graph/inkling2_loop/model.h"
#include "graph/inkling2_loop/runtime.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/runtime.h"
#include "kv/kv.h"
#include "mtp/draft_model.h"

#ifdef DOLI_WITH_CUDA
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/device.h"
#include "graph/inkling2_loop/engine.h"
#include "graph/qwen4/mtp_drafter.h"
#include "mtp/cuda_drafter.h"
#endif

namespace fs = std::filesystem;

namespace doli::engine {

namespace ink = doli::inkling;
namespace q4 = doli::qwen4;

namespace {

// "Qwen4-35B-A3B-Q4_K_M.gguf" -> "Q4_K_M": the last dash-separated part of
// the file name (the convention of every file the profiles use).
std::string quant_of(const fs::path& p) {
  const std::string s = p.stem().string();
  const auto d = s.rfind('-');
  return d == std::string::npos ? std::string() : s.substr(d + 1);
}

json::Value base_capabilities(const chat::Format& f) {
  json::Value c = json::Object{};
  c.set("vision", false);
  c.set("drafter", false);
  c.set("structured_output", true);
  c.set("rewind", false);
  c.set("parked_sessions", false);
  c.set("reasoning", f.reasoning());
  c.set("tool_calls", true);
  return c;
}

// ---------------------------------------------------------------------------
// Inkling 2
// ---------------------------------------------------------------------------

class InklingBackend final : public LlmBackend {
 public:
  InklingBackend(const BackendArgs& a, std::unique_ptr<gguf::GgufFile> file) : args_(a), file_(std::move(file)) {
    model_ = std::make_unique<ink::Model>(ink::Model::load(*file_));
    tok_ = std::make_unique<tok::Tokenizer>(tok::Tokenizer::from_gguf(*file_));
    format_ = chat::make_format("inkling2_loop", *tok_);
    if (args_.drafter.empty()) args_.drafter = args_.model.parent_path() / "dspark-Inkling-2-Mini-Q8_0.gguf";
  }

  void validate_mode(const std::string& mode) const override {
    ink::Runtime::mode_spec(mode, config());
  }

  void build(const std::string& mode, std::optional<bool> use_drafter) override {
    drafter_.reset();
    runtime_.reset();
    dm_.reset();
    df_.reset();
    const std::string m = mode.empty() ? ink::Runtime::default_mode(config()) : mode;
    ink::Runtime::Options ro;
    ro.devices = args_.devices;
    ro.mode = m;
    if (!args_.kv.empty()) ro.global_kv = args_.kv == "q8_0" ? kv::Storage::Q8_0 : kv::Storage::F16;
    ro.telemetry = args_.telemetry;
    ro.tier_b_every = args_.tier_b_every;
    ro.threads = args_.threads;
#ifdef DOLI_WITH_CUDA
    mtp::CudaDrafter::Options dopt;
    dopt.max_ctx = ink::Runtime::mode_spec(m, config()).max_ctx;
    // The drafter runs in the dual configuration only (on one card its
    // VRAM would displace experts; the CPU session has no verify path).
    const bool default_on = ink::Engine::mode_spec(m).drafter_default;
    const bool want = config() == "dual" && use_drafter.value_or(default_on);
    if (want && fs::exists(args_.drafter)) {
      df_ = std::make_unique<gguf::GgufFile>(gguf::GgufFile::open(args_.drafter));
      dm_ = std::make_unique<mtp::DraftModel>(mtp::DraftModel::load(*df_, *model_));
      ro.drafter = true;
      ro.feature_visits = dm_->hp.target_layers;
      ro.verify_max = dm_->hp.block_size;
      ro.drafter_bytes = mtp::CudaDrafter::device_bytes(*dm_, model_->hp, dopt);
    }
    try {
      runtime_ = std::make_unique<ink::Runtime>(*model_, ro);
    } catch (const cuda::CudaError&) {
      throw;
    } catch (const std::exception& e) {
      if (!dm_) throw;
      std::cerr << "doli-engine: drafter does not fit (" << e.what() << "); running without it\n";
      dm_.reset();
      df_.reset();
      ro.drafter = false;
      ro.feature_visits.clear();
      ro.verify_max = 0;
      ro.drafter_bytes = 0;
      runtime_ = std::make_unique<ink::Runtime>(*model_, ro);
    }
    if (dm_) drafter_ = std::make_unique<mtp::CudaDrafter>(*dm_, *runtime_->head_model(), dopt);
#else
    (void)use_drafter;
    runtime_ = std::make_unique<ink::Runtime>(*model_, ro);
#endif
  }

  const tok::Tokenizer& tokenizer() const override { return *tok_; }
  const chat::Format& format() const override { return *format_; }
  graph::DecodeSession& session() override { return runtime_->session(); }
  mtp::Drafter* drafter() override { return drafter_.get(); }
  int n_vocab() const override { return model_->hp.n_vocab; }
  int n_embd() const override { return model_->hp.n_embd; }
  std::string mode() const override { return runtime_->mode().name; }
  std::string configuration() const override { return runtime_->configuration(); }
  std::vector<int> devices() const override { return runtime_->devices(); }
  std::string plan_json() const override { return runtime_->plan_json(); }
  std::string kv_name() const override { return kv::name(runtime_->mode().global_kv); }
  int ubatch() const override { return runtime_->ubatch(); }
  std::string drafter_file() const override { return drafter_ ? args_.drafter.filename().string() : ""; }
  bool telemetry() const override { return args_.telemetry; }

  json::Value model_info() const override {
    json::Value m = json::Object{};
    m.set("id", args_.profile.empty() ? std::string("inkling-2-mini") : args_.profile);
    m.set("architecture", "inkling2_loop");
    m.set("file", args_.model.filename().string());
    m.set("quant", quant_of(args_.model));
    return m;
  }
  json::Value modes() const override {
    json::Value out = json::Array{};
    for (const char* n : {"32k", "64k", "128k"}) {
      try {
        const auto s = ink::Runtime::mode_spec(n, config());
        json::Value v = json::Object{};
        v.set("name", s.name);
        v.set("max_ctx", s.max_ctx);
        v.set("kv", std::string(kv::name(s.global_kv)));
        out.push_back(v);
      } catch (const std::exception&) {
      }
    }
    return out;
  }
  json::Value layout() const override {
    const auto& hp = model_->hp;
    json::Value l = json::Object{};
    l.set("layers", hp.n_layer);
    l.set("visits", hp.n_slots());
    l.set("experts", hp.n_expert);
    l.set("experts_used", hp.n_expert_used);
    json::Value g = json::Array{};
    for (int i = 0; i < hp.n_layer; ++i)
      if (!hp.is_swa[static_cast<std::size_t>(i)]) g.push_back(i);
    l.set("attention_layers", g);
    json::Value loop = json::Object{};
    loop.set("start", hp.loop_start);
    loop.set("end", hp.loop_end);
    loop.set("passes", hp.loop_passes);
    l.set("loop", loop);
    return l;
  }
  json::Value capabilities() const override {
    auto c = base_capabilities(*format_);
    c.set("drafter", fs::exists(args_.drafter) && config() == "dual");
    return c;
  }

 private:
  const std::string& config() const {
    if (config_.empty()) config_ = ink::Runtime::resolve(args_.devices);
    return config_;
  }

  BackendArgs args_;
  std::unique_ptr<gguf::GgufFile> file_, df_;
  std::unique_ptr<ink::Model> model_;
  std::unique_ptr<tok::Tokenizer> tok_;
  std::unique_ptr<chat::Format> format_;
  std::unique_ptr<mtp::DraftModel> dm_;
  std::unique_ptr<ink::Runtime> runtime_;
  std::unique_ptr<mtp::Drafter> drafter_;
  mutable std::string config_;
};

// ---------------------------------------------------------------------------
// Qwen4
// ---------------------------------------------------------------------------

class Qwen4Backend final : public LlmBackend {
 public:
  Qwen4Backend(const BackendArgs& a, std::unique_ptr<gguf::GgufFile> file) : args_(a), file_(std::move(file)) {
    model_ = std::make_unique<q4::Model>(q4::Model::load(*file_));
    tok_ = std::make_unique<tok::Tokenizer>(tok::Tokenizer::from_gguf(*file_));
    format_ = chat::make_format("qwen4exp", *tok_);
    if (args_.drafter.empty()) {
      // The MTP sidecar next to the model: mtp-<model name>-Q8_0.gguf (Q5
      // decision 2: the Q8_0 block).
      std::string stem = args_.model.stem().string();
      if (const auto d = stem.rfind('-'); d != std::string::npos) stem = stem.substr(0, d);
      args_.drafter = args_.model.parent_path() / ("mtp-" + stem + "-Q8_0.gguf");
    }
    if (args_.usage.empty()) args_.usage = fs::path(DOLI_SOURCE_DIR) / "bench" / "calibration" / "qwen4-usage-doli.json";
  }

  void validate_mode(const std::string& mode) const override {
    q4::Runtime::mode_ctx(mode);
    if (config() == "cpu" && mode == "1m") throw std::invalid_argument("mode 1m is not offered on the CPU (64k or 256k)");
  }

  // Q5 decision 1: the drafter is on by default on both cards and on a card
  // of compute capability 8.0 or later alone (the 3080 Ti); off on the
  // Titan V alone until measured, and on the CPU (no CPU drafter, decision 4).
  bool drafter_default() const {
    if (config() == "dual") return true;
#ifdef DOLI_WITH_CUDA
    if (config().starts_with("gpu")) {
      const int dev = std::stoi(config().substr(3));
      for (const auto& d : cuda::enumerate_devices())
        if (d.index == dev) return d.sm() >= 80;
    }
#endif
    return false;
  }

  void build(const std::string& mode, std::optional<bool> use_drafter) override {
    drafter_.reset();
    runtime_.reset();
    mtp_.reset();
    mf_.reset();
    q4::Runtime::Options ro;
    ro.devices = args_.devices;
    ro.mode = mode;
    ro.threads = args_.threads;
#ifdef DOLI_WITH_CUDA
    if (fs::exists(args_.usage)) ro.engine.usage = args_.usage.string();
    ro.engine.telemetry = args_.telemetry && config() != "cpu";
    ro.engine.tier_b_every = args_.tier_b_every;
    const bool want = config() != "cpu" && use_drafter.value_or(drafter_default());
    if (want && fs::exists(args_.drafter)) {
      mf_ = std::make_unique<gguf::GgufFile>(gguf::GgufFile::open(args_.drafter));
      mtp_ = std::make_unique<q4::MtpWeights>(q4::MtpWeights::load(*mf_, model_->hp));
      ro.engine.mtp = mtp_.get();
    }
    try {
      runtime_ = std::make_unique<q4::Runtime>(*model_, ro);
    } catch (const cuda::CudaError&) {
      throw;
    } catch (const std::invalid_argument&) {
      throw;
    } catch (const std::exception& e) {
      if (!mtp_) throw;
      std::cerr << "doli-engine: MTP drafter does not fit (" << e.what() << "); running without it\n";
      mtp_.reset();
      mf_.reset();
      ro.engine.mtp = nullptr;
      runtime_ = std::make_unique<q4::Runtime>(*model_, ro);
    }
    if (mtp_) drafter_ = std::make_unique<q4::MtpDrafter>(runtime_->engine()->session());
#else
    (void)use_drafter;
    runtime_ = std::make_unique<q4::Runtime>(*model_, ro);
#endif
  }

  const tok::Tokenizer& tokenizer() const override { return *tok_; }
  const chat::Format& format() const override { return *format_; }
  graph::DecodeSession& session() override { return runtime_->session(); }
  mtp::Drafter* drafter() override { return drafter_.get(); }
  int n_vocab() const override { return model_->hp.n_vocab; }
  int n_embd() const override { return model_->hp.n_embd; }
  std::string mode() const override { return runtime_->mode(); }
  std::string configuration() const override { return runtime_->configuration(); }
  std::vector<int> devices() const override { return runtime_->devices(); }
  std::string plan_json() const override { return runtime_->plan_json(); }
  std::string kv_name() const override { return kv_of(runtime_->mode()); }
  int ubatch() const override {
#ifdef DOLI_WITH_CUDA
    if (auto* e = const_cast<q4::Runtime&>(*runtime_).engine()) return e->session_options().ubatch;
#endif
    return 512;
  }
  std::string drafter_file() const override { return drafter_ ? args_.drafter.filename().string() : ""; }
  // Frame version 2 (spec qwen4 12) on the cards; the CPU configuration
  // produces no frames.
  bool telemetry() const override { return args_.telemetry && config() != "cpu"; }

  json::Value model_info() const override {
    json::Value m = json::Object{};
    m.set("id", args_.profile.empty() ? std::string("qwen4-35b-a3b") : args_.profile);
    m.set("architecture", "qwen4exp");
    m.set("file", args_.model.filename().string());
    m.set("quant", quant_of(args_.model));
    return m;
  }
  json::Value modes() const override {
    json::Value out = json::Array{};
    for (const char* n : {"64k", "256k", "1m"}) {
      if (config() == "cpu" && std::string(n) == "1m") continue;
      json::Value v = json::Object{};
      v.set("name", n);
      v.set("max_ctx", q4::Runtime::mode_ctx(n));
      v.set("kv", kv_of(n));
      out.push_back(v);
    }
    return out;
  }
  json::Value layout() const override {
    const auto& hp = model_->hp;
    json::Value l = json::Object{};
    l.set("layers", hp.n_layer);
    l.set("visits", hp.n_layer);
    l.set("experts", hp.n_expert);
    l.set("experts_used", hp.n_expert_used);
    json::Value a = json::Array{};
    for (int i = 0; i < hp.n_layer; ++i)
      if (!hp.is_recurrent[static_cast<std::size_t>(i)]) a.push_back(i);
    l.set("attention_layers", a);
    if (runtime_) {
      const auto plan = json::parse(runtime_->plan_json());
      if (const auto* st = plan.find("stages")) l.set("stages", *st);
    }
    return l;
  }
  json::Value capabilities() const override {
    auto c = base_capabilities(*format_);
    c.set("drafter", fs::exists(args_.drafter) && config() != "cpu");
    c.set("rewind", true);
    c.set("parked_sessions", true);
    return c;
  }

 private:
  const std::string& config() const {
    if (config_.empty()) config_ = q4::Runtime::resolve(args_.devices);
    return config_;
  }
  std::string kv_of(const std::string& mode) const {
    if (config() == "cpu") return "f16";
#ifdef DOLI_WITH_CUDA
    switch (q4::ModeSpec::named(mode).kv) {
      case cuda::KvFormat::F16: return "f16";
      case cuda::KvFormat::Q8: return "q8";
      case cuda::KvFormat::NVFP4: return "nvfp4";
    }
#endif
    (void)mode;
    return "f16";
  }

  BackendArgs args_;
  std::unique_ptr<gguf::GgufFile> file_, mf_;
  std::unique_ptr<q4::Model> model_;
  std::unique_ptr<tok::Tokenizer> tok_;
  std::unique_ptr<chat::Format> format_;
  std::unique_ptr<q4::MtpWeights> mtp_;
  std::unique_ptr<q4::Runtime> runtime_;
  std::unique_ptr<mtp::Drafter> drafter_;
  mutable std::string config_;
};

}  // namespace

std::unique_ptr<LlmBackend> open_backend(const BackendArgs& args) {
  auto file = std::make_unique<gguf::GgufFile>(gguf::GgufFile::open(args.model));
  const std::string arch(file->require_string("general.architecture"));
  if (arch == "inkling2_loop") return std::make_unique<InklingBackend>(args, std::move(file));
  if (arch == "qwen4exp") return std::make_unique<Qwen4Backend>(args, std::move(file));
  throw std::runtime_error("architecture '" + arch +
                           "' is not supported by this build (supported: inkling2_loop, qwen4exp)");
}

}  // namespace doli::engine
