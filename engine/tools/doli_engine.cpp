// doli-engine: the engine process that doli-server supervises (spec 4).
//
//   doli-engine --role llm --socket PATH [--model FILE] [--drafter FILE] [--mode MODE] [--kv f16|q8_0]
//               [--profile NAME] [--usage FILE]
//               [--devices auto|cpu|N|N,M] [--threads N]
//               [--drafter-on | --no-drafter] [--runs DIR] [--shm NAME] [--tier-b N]
//
// The model file's architecture picks the backend (tools/llm_backend.h):
// Inkling 2 (modes 32k, 64k, 128k; --drafter the DSpark file) or Qwen4
// (modes 64k, 256k, 1m; --drafter the MTP sidecar, default
// mtp-<model>-Q8_0.gguf next to the model; --usage the expert-usage table).
//
// --devices picks the hardware configuration (qwen4 spec 17.1): both cards,
// one card (experts that do not fit run on the CPU during decode), or the
// CPU alone. "auto" uses what the machine and the build provide. Builds
// without CUDA serve the llm role on the CPU.
//   doli-engine --role aux --socket PATH [--embed FILE] [--rerank FILE] [--threads N]
//
// Protocol: docs/contracts/ipc.md. One job runs at a time (generate,
// set_mode, embed, rerank); others wait in a FIFO queue. ping, status,
// cancel, tokenize, detokenize and shutdown are answered at once, also while
// a job runs.
//
// Exit status (for the supervisor):
//   0  shut down on request (shutdown message, SIGTERM, SIGINT)
//   2  bad command line
//   3  a model failed to load
//   4  CUDA fault: the device state is lost; restart the process
//   5  the socket could not be opened

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>

#include "common/build_info.h"
#include "common/json.h"
#include "backend/cpu/cpu_features.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/model.h"
#include "graph/inkling2_loop/runtime.h"
#include "graph/qwen3/qwen3.h"
#include "ipc/ipc.h"
#include "mtp/draft_model.h"
#include "mtp/drafter.h"
#include "runtime/generator.h"
#include "sampler/grammar.h"
#include "telemetry/recorder.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision.h"
#include "tools/llm_backend.h"
#include "chat/format.h"

#ifdef DOLI_WITH_CUDA
#include "backend/cuda/cuda_check.h"
#include "graph/inkling2_loop/engine.h"
#include "mtp/cuda_drafter.h"
#endif

namespace fs = std::filesystem;
namespace json = doli::json;
namespace ipc = doli::ipc;

namespace {

enum Exit { kOk = 0, kUsage = 2, kLoad = 3, kCuda = 4, kSocket = 5 };

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

fs::path model_dir() {
  if (const char* d = std::getenv("DOLI_MODEL_DIR")) return d;
  const char* home = std::getenv("HOME");
  return fs::path(home ? home : "/") / "models";
}

struct Args {
  std::string role, socket, mode, shm;  // mode empty: the configuration's default
  std::string devices = "auto";
  fs::path model, drafter, embed, rerank, runs, mmproj, usage;
  std::string profile;  // model profile name reported in hello (empty: the architecture's)
  std::optional<bool> use_drafter;
  std::string kv;  // global KV storage, f16 or q8_0; empty: the mode's
  bool vision = true;
  int threads = 0;
  int tier_b_every = 16;  // Tier B telemetry on every Nth token; 0: off
};

[[noreturn]] void usage(const std::string& why = {}) {
  if (!why.empty()) std::cerr << "doli-engine: " << why << "\n";
  std::cerr << "usage: doli-engine --role llm --socket PATH [--model FILE] [--drafter FILE]\n"
               "                   [--mode MODE] [--drafter-on | --no-drafter] [--kv f16|q8_0]\n"
               "                   [--profile NAME] [--usage FILE]\n"
               "                   [--devices auto|cpu|N|N,M] [--threads N]\n"
               "                   [--runs DIR] [--shm NAME] [--tier-b N] [--mmproj FILE | --no-vision]\n"
               "       doli-engine --role aux --socket PATH [--embed FILE] [--rerank FILE]\n"
               "                   [--threads N]\n";
  std::exit(kUsage);
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage("missing value for " + s);
      return argv[++i];
    };
    if (s == "--role") a.role = next();
    else if (s == "--socket") a.socket = next();
    else if (s == "--model") a.model = next();
    else if (s == "--drafter") a.drafter = next();
    else if (s == "--mode") a.mode = next();
    else if (s == "--devices") a.devices = next();
    else if (s == "--drafter-on") a.use_drafter = true;
    else if (s == "--no-drafter") a.use_drafter = false;
    else if (s == "--kv") {
      a.kv = next();
      if (a.kv != "f16" && a.kv != "q8_0") usage("--kv must be f16 or q8_0");
    }
    else if (s == "--runs") a.runs = next();
    else if (s == "--shm") a.shm = next();
    else if (s == "--mmproj") a.mmproj = next();
    else if (s == "--no-vision") a.vision = false;
    else if (s == "--profile") a.profile = next();
    else if (s == "--usage") a.usage = next();
    else if (s == "--embed") a.embed = next();
    else if (s == "--rerank") a.rerank = next();
    else if (s == "--threads") a.threads = std::stoi(next());
    else if (s == "--tier-b") {
      const std::string v = next();
      try {
        a.tier_b_every = std::stoi(v);
      } catch (...) {
        usage("--tier-b: not a number: " + v);
      }
      if (a.tier_b_every < 0) usage("--tier-b must be >= 0");
    }
    else usage("unknown argument " + s);
  }
  if (a.role != "llm" && a.role != "aux") usage("--role must be llm or aux");
  if (a.socket.empty()) usage("--socket is required");
  if (a.model.empty()) a.model = model_dir() / "inkling-2-mini" / "Inkling-2-Mini-UD-Q4_K_M.gguf";
  if (a.mmproj.empty()) a.mmproj = a.model.parent_path() / "mmproj-F16.gguf";
  if (a.embed.empty()) a.embed = model_dir() / "qwen3" / "Qwen3-Embedding-0.6B-Q8_0.gguf";
  if (a.rerank.empty()) a.rerank = model_dir() / "qwen3" / "qwen3-reranker-0.6b-q8_0.gguf";
  return a;
}

// A queued operation.
struct Job {
  json::Value id;
  std::shared_ptr<ipc::Connection> conn;
  json::Value req;
  std::string op;
  Clock::time_point queued_at = Clock::now();
  std::atomic<bool> cancel{false};
};

class BadRequest : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

std::vector<std::int32_t> token_list(const json::Value& v) {
  if (!v.is_array()) throw BadRequest("expected an array of token ids");
  std::vector<std::int32_t> out;
  out.reserve(v.size());
  for (const auto& t : v.as_array()) out.push_back(static_cast<std::int32_t>(t.as_int()));
  return out;
}

json::Value token_json(const std::vector<std::int32_t>& v) {
  json::Array a;
  a.reserve(v.size());
  for (auto t : v) a.emplace_back(static_cast<std::int64_t>(t));
  return a;
}

std::string str_field(const json::Value& req, std::string_view key) {
  const auto* v = req.find(key);
  if (!v || !v->is_string()) throw BadRequest(std::string(key) + " must be a string");
  return v->as_string();
}

// --------------------------------------------------------------------------
// Roles
// --------------------------------------------------------------------------

class Role {
 public:
  virtual ~Role() = default;
  virtual json::Value hello() const = 0;
  virtual json::Value status() const = 0;
  virtual bool is_job(const std::string& op) const = 0;
  // Runs a job on the worker thread; sends its replies.
  virtual void run(Job& job) = 0;
  virtual const doli::tok::Tokenizer& tokenizer(const json::Value& req) const = 0;
  virtual json::Value render(const json::Value&) const {
    throw BadRequest("render is an llm-role operation");
  }
};

class AuxRole final : public Role {
 public:
  explicit AuxRole(const Args& a) {
    namespace q3 = doli::graph::qwen3;
    q3::Options o;
    o.n_threads = a.threads;
    const auto t0 = Clock::now();
    embed_ = q3::Model::load(a.embed, o);
    rerank_ = q3::Model::load(a.rerank, o);
    load_s_ = seconds_since(t0);
    embed_path_ = a.embed.filename().string();
    rerank_path_ = a.rerank.filename().string();
  }

  json::Value hello() const override {
    json::Value v = json::Object{};
    json::Value models = json::Array{};
    models.push_back(embed_path_);
    models.push_back(rerank_path_);
    v.set("models", models);
    v.set("embedding_dim", embed_->config().n_embd);
    v.set("load_s", load_s_);
    return v;
  }
  json::Value status() const override { return hello(); }
  bool is_job(const std::string& op) const override { return op == "embed" || op == "rerank"; }
  const doli::tok::Tokenizer& tokenizer(const json::Value& req) const override {
    const auto* m = req.find("model");
    if (m && m->is_string() && m->as_string() == "rerank") return rerank_->tokenizer();
    return embed_->tokenizer();
  }

  void run(Job& job) override {
    const auto t0 = Clock::now();
    json::Value r = ipc::make("result", job.id);
    if (job.op == "embed") {
      const auto* texts = job.req.find("texts");
      if (!texts || !texts->is_array()) throw BadRequest("texts must be an array of strings");
      std::vector<std::vector<std::int32_t>> seqs;
      json::Value counts = json::Array{};
      for (const auto& t : texts->as_array()) {
        if (!t.is_string()) throw BadRequest("texts must be an array of strings");
        seqs.push_back(embed_->embed_tokens(t.as_string()));
        counts.push_back(static_cast<std::int64_t>(seqs.back().size()));
      }
      const auto vecs = embed_->run(seqs);
      json::Value out = json::Array{};
      for (const auto& e : vecs) {
        json::Array row;
        row.reserve(e.size());
        for (float f : e) row.emplace_back(static_cast<double>(f));
        out.push_back(std::move(row));
      }
      r.set("embeddings", out);
      r.set("tokens", counts);
    } else {
      const std::string query = str_field(job.req, "query");
      const auto* docs = job.req.find("documents");
      if (!docs || !docs->is_array()) throw BadRequest("documents must be an array of strings");
      std::vector<std::vector<std::int32_t>> seqs;
      std::int64_t n_tokens = 0;
      for (const auto& d : docs->as_array()) {
        if (!d.is_string()) throw BadRequest("documents must be an array of strings");
        seqs.push_back(rerank_->rerank_tokens(query, d.as_string()));
        n_tokens += static_cast<std::int64_t>(seqs.back().size());
      }
      const auto probs = rerank_->run(seqs);
      json::Value scores = json::Array{};
      for (const auto& p : probs) scores.push_back(static_cast<double>(p[0]));
      r.set("scores", scores);
      r.set("tokens", n_tokens);
    }
    r.set("ms", seconds_since(t0) * 1e3);
    job.conn->send(r);
  }

 private:
  std::unique_ptr<doli::graph::qwen3::Model> embed_, rerank_;
  std::string embed_path_, rerank_path_;
  double load_s_ = 0;
};

namespace ink = doli::inkling;
namespace mtp = doli::mtp;

class LlmRole final : public Role {
 public:
  explicit LlmRole(const Args& a) : args_(a) {
    const auto t0 = Clock::now();
    if (!a.shm.empty() || !a.runs.empty()) {
      doli::telemetry::Recorder::Options ro;
      ro.shm_name = a.shm;  // may be empty: trace files only
      recorder_ = std::make_unique<doli::telemetry::Recorder>(ro);
    }
    doli::engine::BackendArgs ba;
    ba.model = a.model;
    ba.drafter = a.drafter;
    ba.devices = a.devices;
    ba.kv = a.kv;
    ba.profile = a.profile;
    ba.usage = a.usage;
    ba.telemetry = recorder_ != nullptr;
    ba.tier_b_every = a.tier_b_every;
    ba.threads = a.threads;
    // The file's architecture picks the backend (spec qwen4 4); one this
    // build does not ship is a load failure (exit 3), never a fallback.
    be_ = doli::engine::open_backend(ba);
    build(a.mode, a.use_drafter);
    const auto& tok = be_->tokenizer();
    if (a.vision && fs::exists(a.mmproj)) {
      // Qwen4's tower runs on the configuration's first card (the 3080 Ti in
      // dual and gpu0, the Titan V in gpu1), falling back to the CPU when
      // the card cannot take it; the CPU configuration encodes on the CPU.
      doli::vision::Encoder::Options vo;
      if (const auto devs = be_->devices(); !devs.empty()) vo.gpu_device = devs.front();
      vision_ = doli::vision::Encoder::load(a.mmproj, vo);
      if (vision_->gpu_device() >= 0)
        std::cerr << "doli-engine: vision encoder on CUDA device " << vision_->gpu_device() << "\n";
      // Qwen4 places image rows on M-RoPE positions from their grid.
      mrope_images_ = vision_->config().projector == doli::vision::Projector::kQwen3vl;
      if (vision_->config().n_out != be_->n_embd()) {
        throw std::runtime_error("mmproj output width does not match the model");
      }
      image_token_ = be_->format().image_token();
      if (image_token_ < 0) throw std::runtime_error("model has no image placeholder token");
    }
    (void)tok;
    load_s_ = seconds_since(t0);
    snapshot();
  }

  // hello and status come from snapshots the worker thread takes after each
  // job, so connection threads never touch the engine while it runs.
  json::Value hello() const override {
    std::lock_guard lock(snap_mu_);
    return hello_;
  }
  json::Value status() const override {
    std::lock_guard lock(snap_mu_);
    return status_;
  }

  bool is_job(const std::string& op) const override {
    return op == "generate" || op == "set_mode";
  }
  // The chat format, for clients that build prompts from token ids.
  json::Value render(const json::Value& req) const override {
    const auto* msgs = req.find("messages");
    if (!msgs) throw BadRequest("render needs messages");
    const auto ro = doli::chat::RenderOptions::from_request(req);
    std::string text;
    doli::chat::Prompt p;
    try {
      text = be_->format().render_text(*msgs, ro);
      p = be_->format().render(*msgs, ro);
    } catch (const doli::tok::ChatError& e) {
      throw BadRequest(std::string("messages: ") + e.what());
    }
    json::Value r = json::Object{};
    r.set("text", text);
    r.set("tokens", token_json(p.tokens));
    json::Value ends = json::Array{};
    for (auto e : p.prefix_ends) ends.push_back(e);
    r.set("prefix_ends", ends);
    return r;
  }
  const doli::tok::Tokenizer& tokenizer(const json::Value&) const override { return be_->tokenizer(); }

  void run(Job& job) override {
    if (job.op == "set_mode") {
      const std::string mode = str_field(job.req, "mode");
      std::optional<bool> drafter;
      if (const auto* d = job.req.find("drafter"); d && d->is_bool()) drafter = d->as_bool();
      try {
        be_->validate_mode(mode);
      } catch (const std::invalid_argument& e) {
        throw BadRequest(e.what());
      }
      const auto t0 = Clock::now();
      build(mode, drafter);
      last_load_s_ = seconds_since(t0);
      snapshot();
      json::Value r = ipc::make("result", job.id);
      r.set("mode", be_->mode());
      r.set("drafter", be_->drafter() != nullptr);
      r.set("global_kv", be_->kv_name());
      r.set("load_s", last_load_s_);
      job.conn->send(r);
      return;
    }
    try {
      generate(job);
    } catch (...) {
      snapshot();
      throw;
    }
    snapshot();
  }

 private:
  void snapshot() {
    json::Value h = json::Object{};
    json::Value models = json::Array{};
    models.push_back(args_.model.filename().string());
    h.set("models", models);
    h.set("mode", be_->mode());
    h.set("configuration", be_->configuration());
    json::Value devs = json::Array{};
    for (int dv : be_->devices()) devs.push_back(static_cast<std::int64_t>(dv));
    h.set("devices", devs);
    h.set("max_ctx", be_->session().max_ctx());
    h.set("drafter", be_->drafter() != nullptr);
    h.set("eos", static_cast<std::int64_t>(be_->tokenizer().eos()));
    h.set("vision", vision_ != nullptr);
    h.set("tier_b_every", args_.tier_b_every);
    h.set("load_s", load_s_);
    // Spec qwen4 9.1 (additive).
    h.set("model", be_->model_info());
    h.set("modes", be_->modes());
    h.set("chat_format", std::string(be_->format().name()));
    {
      json::Value tc = json::Array{};
      for (const auto t : be_->format().turn_close()) tc.push_back(static_cast<std::int64_t>(t));
      h.set("turn_close", tc);
    }
    auto caps = be_->capabilities();
    caps.set("vision", vision_ != nullptr);
    h.set("capabilities", caps);
    h.set("layout", be_->layout());
    if (vision_) {
      const auto& vc = vision_->config();
      json::Value im = json::Object{};
      im.set("max_tokens", vc.max_tokens);
      im.set("patch", vc.patch);
      im.set("merge", vc.merge);
      im.set("pixels_per_token", vc.patch * vc.merge);
      if (vc.min_tokens > 0) im.set("min_tokens", vc.min_tokens);
      // Larger images: Qwen4 resizes them down, Inkling rejects them.
      im.set("oversize", mrope_images_ ? "resized" : "rejected");
      // How a side becomes tokens: "pad" (up to a multiple of
      // pixels_per_token) or "nearest" (to the nearest multiple, at least one).
      im.set("resize", mrope_images_ ? "nearest" : "pad");
      h.set("image", im);
    }
    json::Value st = h;
    st.set("global_kv", be_->kv_name());
    st.set("ubatch", be_->ubatch());
    st.set("resident_tokens", static_cast<std::int64_t>(gen_->resident().size()));
    st.set("plan", json::parse(be_->plan_json()));
    st.set("last_load_s", last_load_s_);
    const auto cs = gen_->cache_stats();
    json::Value cache = json::Object{};
    cache.set("snapshots", cs.snapshots);
    cache.set("snapshot_bytes", static_cast<std::int64_t>(cs.snapshot_bytes));
    cache.set("parked", cs.parked);
    cache.set("parked_bytes", static_cast<std::int64_t>(cs.parked_bytes));
    st.set("session_cache", cache);
    if (be_->drafter()) {
      const auto& sp = gen_->spec_stats();
      json::Value d = json::Object{};
      d.set("rounds", sp.rounds);
      d.set("acceptance", sp.acceptance());
      d.set("best_length", gen_->speculator().best_length());
      d.set("pays", gen_->drafter_pays());  // false: disable it at the next start (spec qwen4 8.4)
      st.set("drafter_stats", d);
    }
    std::lock_guard lock(snap_mu_);
    hello_ = std::move(h);
    status_ = std::move(st);
  }

  void build(const std::string& mode, std::optional<bool> use_drafter) {
    gen_.reset();
    be_->build(mode, use_drafter);
    gen_ = std::make_unique<doli::runtime::Generator>(be_->session(), be_->drafter(), doli::mtp::SpecOptions{},
                                                      be_->telemetry() ? recorder_.get() : nullptr);
  }

  static doli::sampler::Params sampling(const json::Value& req) {
    doli::sampler::Params p;
    const auto* s = req.find("sampling");
    if (!s) return p;
    if (!s->is_object()) throw BadRequest("sampling must be an object");
    auto num = [&](const char* k, auto& field) {
      if (const auto* v = s->find(k)) {
        if (!v->is_number()) throw BadRequest(std::string("sampling.") + k + " must be a number");
        field = static_cast<std::remove_reference_t<decltype(field)>>(v->as_double());
      }
    };
    num("temperature", p.temperature);
    num("top_k", p.top_k);
    num("top_p", p.top_p);
    num("min_p", p.min_p);
    num("repeat_penalty", p.repeat_penalty);
    num("presence_penalty", p.presence_penalty);
    num("frequency_penalty", p.frequency_penalty);
    num("penalty_last_n", p.penalty_last_n);
    if (const auto* v = s->find("seed")) p.seed = static_cast<std::uint64_t>(v->as_int());
    return p;
  }

  doli::chat::Prompt prompt_of(const json::Value& req, const doli::chat::RenderOptions& ro) const {
    if (const auto* p = req.find("prompt")) {
      doli::chat::Prompt out;
      out.tokens = token_list(*p);
      // Token prompts: the caller's channel state (default: the format's
      // generation prompt opens reasoning only when it ends with it).
      out.starts_in_reasoning = std::string(be_->format().name()) == "qwen4" && !out.tokens.empty() &&
                                be_->tokenizer().find("<think>") == std::optional<std::int32_t>(out.tokens.back());
      return out;
    }
    const auto* msgs = req.find("messages");
    if (!msgs) throw BadRequest("generate needs prompt (token ids) or messages");
    try {
      return be_->format().render(*msgs, ro);
    } catch (const doli::tok::ChatError& e) {
      throw BadRequest(std::string("messages: ") + e.what());
    }
  }

  // An encoded image, cached by content key (chat clients resend the images
  // of earlier turns; the cache keeps their encodings).
  struct Encoded {
    std::string key;
    doli::vision::Encoded e;
  };

  // Decodes the request's images, encodes them (or takes them from the
  // cache), and expands each image placeholder of the prompt into one
  // placeholder per image row. Returns the GenerateOptions images.
  std::vector<doli::runtime::InputImage> images(const json::Value& req, std::vector<std::int32_t>& prompt,
                                                double& vision_ms) {
    std::vector<doli::runtime::InputImage> out;
    const auto* list = req.find("images");
    const auto n_slots = image_token_ < 0 ? 0 : std::count(prompt.begin(), prompt.end(), image_token_);
    if (!list || !list->is_array() || list->size() == 0) {
      if (vision_ && n_slots > 0) throw BadRequest("the prompt has image placeholders but no images were sent");
      return out;
    }
    if (!vision_) throw BadRequest("images were sent but vision is not loaded");
    if (list->size() > kImageCache) throw BadRequest("at most " + std::to_string(kImageCache) + " images per request");
    if (static_cast<std::size_t>(n_slots) != list->size()) {
      throw BadRequest("the prompt has " + std::to_string(n_slots) + " image placeholders for " +
                       std::to_string(list->size()) + " images");
    }
    const auto t0 = Clock::now();
    std::vector<const Encoded*> enc;
    for (const auto& im : list->as_array()) {
      if (!im.is_object()) throw BadRequest("images: expected objects");
      const auto* w = im.find("width");
      const auto* h = im.find("height");
      const auto* rgb = im.find("rgb");
      if (!w || !h || !rgb || !w->is_number() || !h->is_number() || !rgb->is_string()) {
        throw BadRequest("images: each needs width, height and rgb (base64)");
      }
      doli::vision::Image img;
      img.width = static_cast<int>(w->as_int());
      img.height = static_cast<int>(h->as_int());
      std::string bytes;
      try {
        bytes = ipc::base64_decode(rgb->as_string());
      } catch (const ipc::IpcError& e) {
        throw BadRequest(std::string("images: ") + e.what());
      }
      if (img.width <= 0 || img.height <= 0 ||
          bytes.size() != static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height) * 3) {
        throw BadRequest("images: rgb must hold width * height * 3 bytes");
      }
      // Content key: FNV-1a 64 over size and pixels.
      std::uint64_t hsh = 1469598103934665603ull;
      auto mix = [&](unsigned char c) { hsh = (hsh ^ c) * 1099511628211ull; };
      for (char c : std::to_string(img.width) + "x" + std::to_string(img.height) + ":") mix(static_cast<unsigned char>(c));
      for (char c : bytes) mix(static_cast<unsigned char>(c));
      char key[17];
      std::snprintf(key, sizeof key, "%016llx", static_cast<unsigned long long>(hsh));
      auto it = std::find_if(cache_.begin(), cache_.end(), [&](const Encoded& e) { return e.key == key; });
      if (it == cache_.end()) {
        try {
          vision_->grid(img.width, img.height);
        } catch (const doli::vision::VisionError& e) {
          throw BadRequest(std::string("images: ") + e.what());
        }
        img.rgb.assign(bytes.begin(), bytes.end());
        cache_.push_front(Encoded{key, vision_->encode(img)});
        while (cache_.size() > kImageCache) cache_.pop_back();
        it = cache_.begin();
      }
      enc.push_back(&*it);
    }
    // Expand placeholders.
    std::vector<std::int32_t> expanded;
    std::size_t k = 0;
    for (auto t : prompt) {
      if (t != image_token_) {
        expanded.push_back(t);
        continue;
      }
      const auto& e = *enc[k++];
      out.push_back({static_cast<std::int64_t>(expanded.size()), e.e.n_tokens(), e.e.embd.data(), e.key,
                     mrope_images_ ? e.e.grid_w : 0});
      expanded.insert(expanded.end(), static_cast<std::size_t>(e.e.n_tokens()), image_token_);
    }
    prompt = std::move(expanded);
    vision_ms = seconds_since(t0) * 1e3;
    return out;
  }

  void generate(Job& job) {
    const auto& req = job.req;
    const auto ro = doli::chat::RenderOptions::from_request(req);
    auto pr = prompt_of(req, ro);
    auto& prompt = pr.tokens;
    if (prompt.empty()) throw BadRequest("empty prompt");
    double vision_ms = 0;
    const auto n_before = static_cast<std::int64_t>(prompt.size());
    auto imgs = images(req, prompt, vision_ms);
    if (static_cast<std::int64_t>(prompt.size()) >= be_->session().max_ctx()) {
      throw BadRequest("prompt of " + std::to_string(prompt.size()) + " tokens does not fit the context");
    }
    for (auto t : prompt) {
      if (t < 0 || t >= be_->n_vocab()) throw BadRequest("token id out of range: " + std::to_string(t));
    }
    doli::runtime::GenerateOptions go;
    // Rewind points at the end of the system part and tool list (Q5
    // decision 3), moved past any image rows expanded before them.
    for (auto e : pr.prefix_ends) {
      std::int64_t shift = 0;
      for (const auto& im : imgs)
        if (im.pos < e + shift) shift += im.rows - 1;
      if (e < n_before) go.snapshot_at.push_back(e + shift);
    }
    go.images = std::move(imgs);
    go.sampling = sampling(req);
    if (const auto* v = req.find("max_tokens")) go.max_tokens = static_cast<int>(v->as_int());
    if (go.max_tokens < 1) throw BadRequest("max_tokens must be >= 1");
    go.stop = be_->format().stop_tokens();
    if (const auto* v = req.find("stop")) go.stop = token_list(*v);
    if (const auto* v = req.find("reuse_prefix"); v && v->is_bool()) go.reuse_prefix = v->as_bool();
    go.cancelled = [&job] { return job.cancel.load(std::memory_order_relaxed); };

    // Tool-call grammar: on when tools are declared, unless "grammar": "none".
    std::unique_ptr<doli::chat::Grammar> grammar;
    const auto* g = req.find("grammar");
    const bool grammar_off = g && g->is_string() && g->as_string() == "none";
    if (!grammar_off) {
      json::Value tools = ro.tools;
      if (!tools.truthy() && g && g->is_string() && g->as_string() == "tool_calls") tools = json::Array{json::Value()};
      grammar = be_->format().grammar(tools);
      if (grammar) {
        go.constrain = [&](std::vector<std::int32_t>& ids, std::vector<float>& lp) { grammar->constrain(ids, lp); };
        go.accept = [&](std::int32_t id) { grammar->accept(id); };
      }
    }

    // Structured events (spec qwen4 9.2): channel deltas instead of tokens.
    const auto* ev = req.find("events");
    const bool structured = ev && ev->is_string() && ev->as_string() == "structured";
    if (ev && !(ev->is_string() && (ev->as_string() == "structured" || ev->as_string() == "tokens")))
      throw BadRequest("events must be \"tokens\" or \"structured\"");
    std::unique_ptr<doli::chat::Parser> parser;
    if (structured) parser = be_->format().parser(pr, ro);

    const double queue_ms = seconds_since(job.queued_at) * 1e3;
    {
      json::Value e = ipc::make("started", job.id);
      e.set("prompt_tokens", static_cast<std::int64_t>(prompt.size()));
      e.set("queue_ms", queue_ms);
      if (!go.images.empty()) {
        std::int64_t n = 0;
        for (const auto& im : go.images) n += im.rows;
        e.set("image_tokens", n);
        e.set("vision_ms", vision_ms);
      }
      job.conn->send(e);
    }

    // Per-run trace and record.
    std::string run_id;
    fs::path run_dir;
    if (!args_.runs.empty()) {
      char when[32];
      const std::time_t now = std::time(nullptr);
      std::strftime(when, sizeof when, "%Y%m%d-%H%M%S", std::localtime(&now));
      run_id = std::string(when) + "-" + std::to_string(++run_counter_);
      run_dir = args_.runs / run_id;
      fs::create_directories(run_dir);
      if (recorder_ && be_->telemetry()) {
        json::Value meta = json::Object{};
        meta.set("engine_build", std::string(doli::build_info().git_revision));
        meta.set("model", be_->model_info());
        meta.set("mode", be_->mode());
        meta.set("prompt_tokens", static_cast<std::int64_t>(prompt.size()));
        recorder_->begin_trace(run_dir / "frames.trace", json::dump(meta));
      }
    }

    const auto spec0 = gen_->speculator().stats();
    ipc::Utf8Stream utf8;
    long fault_in = injected_fault();
    const auto& tok = be_->tokenizer();
    std::vector<doli::chat::Delta> deltas;
    auto send_deltas = [&] {
      for (const auto& d : deltas) {
        json::Value e = ipc::make("delta", job.id);
        const json::Value body = d.to_json();
        for (const auto& [k, v] : body.as_object()) e.set(k, v);
        job.conn->send(e);
      }
      deltas.clear();
    };
    auto rec = gen_->generate(prompt, go, [&](std::int32_t t) {
#ifdef DOLI_WITH_CUDA
      if (fault_in >= 0 && fault_in-- == 0)
        throw doli::cuda::CudaError(cudaErrorIllegalAddress, "injected fault (DOLI_INJECT_CUDA_FAULT_FILE)", __FILE__,
                                    __LINE__);
#else
      (void)fault_in;
#endif
      const std::string text = utf8.push(tok.piece(t, true));
      if (parser) {
        parser->feed(t, text, deltas);
        send_deltas();
        return true;
      }
      json::Value e = ipc::make("token", job.id);
      e.set("token", static_cast<std::int64_t>(t));
      e.set("text", text);
      return job.conn->send(e) || true;  // a closed connection cancels via the job flag
    });
    if (recorder_ && be_->telemetry() && !run_id.empty()) recorder_->end_trace();

    const auto& spec = gen_->speculator().stats();
    json::Value d = ipc::make("done", job.id);
    d.set("stop_reason", rec.stop_reason);
    d.set("output", token_json(rec.output));
    const std::string tail = utf8.flush();
    d.set("text_tail", tail);
    if (parser) {
      parser->finish(tail, deltas);
      send_deltas();
      d.set("message", parser->message());
      // One letter per output token: c control, r reasoning, t text, k tool
      // call (the server's per-class telemetry).
      std::string ch;
      ch.reserve(parser->channels().size());
      for (const int c : parser->channels())
        ch.push_back(c < 0 ? 'c' : c == static_cast<int>(doli::chat::Channel::kReasoning) ? 'r'
                               : c == static_cast<int>(doli::chat::Channel::kToolCall)    ? 'k'
                                                                                    : 't');
      d.set("token_channels", ch);
    }
    d.set("prompt_tokens", static_cast<std::int64_t>(prompt.size()));
    d.set("reused_tokens", rec.reused);
    if (!rec.reuse_from.empty()) d.set("reused_from", rec.reuse_from);
    json::Value t = json::Object{};
    t.set("queue_ms", queue_ms);
    if (!go.images.empty()) t.set("vision_ms", vision_ms);
    t.set("prefill_ms", rec.prefill_ms);
    t.set("generate_ms", rec.generate_ms);
    const auto prefilled = static_cast<double>(prompt.size()) - static_cast<double>(rec.reused);
    t.set("prefill_tps", rec.prefill_ms > 0 ? prefilled * 1e3 / rec.prefill_ms : 0.0);
    t.set("decode_tps", rec.output.size() > 1 && rec.generate_ms > 0
                            ? static_cast<double>(rec.output.size() - 1) * 1e3 / rec.generate_ms
                            : 0.0);
    d.set("timings", t);
    json::Value s = json::Object{};
    s.set("drafted", spec.drafted - spec0.drafted);
    s.set("accepted", spec.accepted - spec0.accepted);
    d.set("speculative", s);
    if (grammar) d.set("grammar_violations", grammar->violations());
    if (!run_id.empty()) {
      rec.id = run_id;
      rec.engine_build = doli::build_info().git_revision;
      rec.model = args_.model.filename().string();
      rec.drafter = be_->drafter_file();
      rec.mode = be_->mode();
      rec.global_kv = be_->kv_name();
      rec.ubatch = be_->ubatch();
      std::ofstream(run_dir / "run.json") << rec.to_json() << "\n";
      d.set("run_id", run_id);
    }
    job.conn->send(d);
  }

  Args args_;
  std::unique_ptr<doli::engine::LlmBackend> be_;
  std::unique_ptr<doli::vision::Encoder> vision_;
  std::int32_t image_token_ = -1;
  bool mrope_images_ = false;
  static constexpr std::size_t kImageCache = 8;
  std::deque<Encoded> cache_;
  std::unique_ptr<doli::telemetry::Recorder> recorder_;
  std::unique_ptr<doli::runtime::Generator> gen_;
  double load_s_ = 0, last_load_s_ = 0;
  int run_counter_ = 0;
  mutable std::mutex snap_mu_;
  json::Value hello_, status_;

  // Failure injection for the hardening tests (M3.5): when the environment
  // names a file and that file exists at the start of a generation, the file
  // is removed and the generation fails like a lost device after the number
  // of tokens the file holds (0 if empty). The process then exits with 4, as
  // after a real CUDA fault. One file, one fault.
  static long injected_fault() {
    static const char* path = std::getenv("DOLI_INJECT_CUDA_FAULT_FILE");
    if (path == nullptr || *path == '\0') return -1;
    std::ifstream f(path);
    if (!f) return -1;
    long n = 0;
    f >> n;
    f.close();
    std::error_code ec;
    fs::remove(path, ec);
    std::cerr << "doli-engine: fault injection: CUDA fault after " << n << " tokens\n";
    return n < 0 ? 0 : n;
  }
};

// --------------------------------------------------------------------------
// The process: queue, worker, dispatch
// --------------------------------------------------------------------------

class Process {
 public:
  explicit Process(std::string role_name) : role_name_(std::move(role_name)) {}
  void set_role(std::unique_ptr<Role> role) { role_ = std::move(role); }

  void attach(ipc::Server* server) { server_ = server; }

  // Connection thread.
  void on_message(const std::shared_ptr<ipc::Connection>& c, const json::Value& msg) {
    const json::Value id = msg.find("id") ? *msg.find("id") : json::Value();
    const auto* type = msg.find("type");
    if (!type || !type->is_string()) {
      c->send(ipc::error(id, "bad_request", "message without a string \"type\""));
      return;
    }
    const std::string op = type->as_string();
    try {
      if (op == "hello") {
        json::Value r = role_->hello();
        r.set("type", "hello");
        r.set("id", id);
        r.set("protocol", ipc::kProtocolVersion);
        r.set("role", role_name_);
        r.set("engine_build", std::string(doli::build_info().git_revision));
        c->send(r);
      } else if (op == "ping") {
        json::Value r = ipc::make("pong", id);
        std::lock_guard lock(mu_);
        r.set("state", active_ ? "busy" : "idle");
        r.set("queued", static_cast<std::int64_t>(queue_.size()));
        r.set("active", active_ ? active_->id : json::Value());
        r.set("uptime_s", seconds_since(started_));
        c->send(r);
      } else if (op == "status") {
        json::Value r = role_->status();
        r.set("type", "result");
        r.set("id", id);
        c->send(r);
      } else if (op == "cancel") {
        const auto* target = msg.find("target");
        if (!target) throw BadRequest("cancel needs target (the request id)");
        c->send(cancel(c, *target, id));
      } else if (op == "tokenize") {
        const auto& t = role_->tokenizer(msg);
        const auto* special = msg.find("special");
        const auto ids = t.encode(str_field(msg, "text"), special && special->is_bool() && special->as_bool());
        json::Value r = ipc::make("result", id);
        r.set("tokens", token_json(ids));
        c->send(r);
      } else if (op == "detokenize") {
        const auto& t = role_->tokenizer(msg);
        const auto ids = token_list(msg.find("tokens") ? *msg.find("tokens") : json::Value());
        for (auto x : ids) {
          if (x < 0 || static_cast<std::size_t>(x) >= t.vocab_size()) throw BadRequest("token id out of range");
        }
        const auto* special = msg.find("special");
        ipc::Utf8Stream u;
        std::string text = u.push(t.decode(ids, special && special->is_bool() && special->as_bool()));
        text += u.flush();
        json::Value r = ipc::make("result", id);
        r.set("text", text);
        c->send(r);
      } else if (op == "render") {
        json::Value r = role_->render(msg);
        r.set("type", "result");
        r.set("id", id);
        c->send(r);
      } else if (op == "shutdown") {
        c->send(ipc::make("result", id));
        shutdown();
      } else if (role_->is_job(op)) {
        auto job = std::make_shared<Job>();
        job->id = id;
        job->conn = c;
        job->req = msg;
        job->op = op;
        {
          std::lock_guard lock(mu_);
          if (stopping_) {
            c->send(ipc::error(id, "shutting_down", "the engine is shutting down"));
            return;
          }
          queue_.push_back(job);
        }
        cv_.notify_one();
      } else {
        c->send(ipc::error(id, "unknown_op", "unknown message type " + op + " for role " + role_name_));
      }
    } catch (const BadRequest& e) {
      c->send(ipc::error(id, "bad_request", e.what()));
    } catch (const std::exception& e) {
      c->send(ipc::error(id, "bad_request", e.what()));
    }
  }

  // Connection closed: its jobs are cancelled.
  void on_close(const std::shared_ptr<ipc::Connection>& c) {
    std::lock_guard lock(mu_);
    if (active_ && active_->conn == c) active_->cancel = true;
    std::erase_if(queue_, [&](const auto& j) { return j->conn == c; });
  }

  json::Value cancel(const std::shared_ptr<ipc::Connection>& c, const json::Value& target,
                     const json::Value& id) {
    json::Value r = ipc::make("result", id);
    std::shared_ptr<Job> removed;
    {
      std::lock_guard lock(mu_);
      const auto key = json::dump(target);
      if (active_ && json::dump(active_->id) == key && active_->conn == c) {
        active_->cancel = true;
        r.set("cancelled", "active");
        return r;
      }
      for (auto it = queue_.begin(); it != queue_.end(); ++it) {
        if (json::dump((*it)->id) == key && (*it)->conn == c) {
          removed = *it;
          queue_.erase(it);
          break;
        }
      }
    }
    if (removed) {
      json::Value d = ipc::make("done", removed->id);
      d.set("stop_reason", "cancelled");
      d.set("output", json::Array{});
      removed->conn->send(d);
      r.set("cancelled", "queued");
    } else {
      r.set("cancelled", json::Value());
    }
    return r;
  }

  void shutdown() {
    {
      std::lock_guard lock(mu_);
      stopping_ = true;
      if (active_) active_->cancel = true;
      for (auto& j : queue_) {
        json::Value d = ipc::make("done", j->id);
        d.set("stop_reason", "cancelled");
        d.set("output", json::Array{});
        j->conn->send(d);
      }
      queue_.clear();
    }
    cv_.notify_all();
  }

  // Worker thread. Returns the exit status.
  int work() {
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_) break;
        job = queue_.front();
        queue_.pop_front();
        active_ = job;
      }
      int fatal = 0;
      try {
        role_->run(*job);
      } catch (const BadRequest& e) {
        job->conn->send(ipc::error(job->id, "bad_request", e.what()));
      } catch (const std::length_error& e) {
        job->conn->send(ipc::error(job->id, "context_overflow", e.what()));
#ifdef DOLI_WITH_CUDA
      } catch (const doli::cuda::CudaError& e) {
        job->conn->send(ipc::error(job->id, "cuda_fault", e.what()));
        std::cerr << "doli-engine: CUDA fault: " << e.what() << "\n";
        fatal = kCuda;
#endif
      } catch (const std::exception& e) {
        job->conn->send(ipc::error(job->id, "internal", e.what()));
      }
      {
        std::lock_guard lock(mu_);
        active_.reset();
      }
      if (fatal) {
        exit_ = fatal;
        shutdown();
        break;
      }
    }
    if (server_) server_->stop();
    return exit_;
  }

 private:
  std::string role_name_;
  std::unique_ptr<Role> role_;
  ipc::Server* server_ = nullptr;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::shared_ptr<Job> active_;
  bool stopping_ = false;
  int exit_ = kOk;
  Clock::time_point started_ = Clock::now();
};

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  std::cerr << "doli-engine " << doli::build_info().version << " ("
            << doli::build_info().git_revision << "), role " << args.role << "\n";

  // SIGINT/SIGTERM are handled by a thread (sigwait), not asynchronously.
  sigset_t sigs;
  sigemptyset(&sigs);
  sigaddset(&sigs, SIGINT);
  sigaddset(&sigs, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &sigs, nullptr);
  std::signal(SIGPIPE, SIG_IGN);

  // Bind first: a live engine on the socket is refused before any loading.
  // Clients that connect during the load are answered once it is done.
  Process proc(args.role);
  std::unique_ptr<ipc::Server> server;
  try {
    server = std::make_unique<ipc::Server>(
        args.socket,
        [&](const std::shared_ptr<ipc::Connection>& c, const json::Value& m) { proc.on_message(c, m); },
        [&](const std::shared_ptr<ipc::Connection>& c) { proc.on_close(c); });
  } catch (const std::exception& e) {
    std::cerr << "doli-engine: " << e.what() << "\n";
    return kSocket;
  }

  std::unique_ptr<Role> role;
  const auto t0 = Clock::now();
  try {
    if (args.role == "aux") {
      role = std::make_unique<AuxRole>(args);
    } else {
      role = std::make_unique<LlmRole>(args);
    }
  } catch (const std::exception& e) {
    std::cerr << "doli-engine: load failed: " << e.what() << "\n";
    return kLoad;
  }
  std::cerr << "doli-engine: loaded in " << seconds_since(t0) << " s\n";
  proc.set_role(std::move(role));
  proc.attach(server.get());

  std::thread signals([&] {
    int sig = 0;
    sigwait(&sigs, &sig);
    if (sig != 0) proc.shutdown();
  });
  signals.detach();

  int status = kOk;
  std::thread worker([&] { status = proc.work(); });
  std::cerr << "doli-engine: listening on " << args.socket << "\n";
  server->run();
  proc.shutdown();
  worker.join();
  server.reset();
  std::cerr << "doli-engine: exit " << status << "\n";
  // Skip static destructors of CUDA state after a fault.
  std::fflush(nullptr);
  std::_Exit(status);
}
