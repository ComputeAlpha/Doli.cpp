// doli-cli: test client that drives doli-engine purely over IPC
// (docs/contracts/ipc.md). It does what the Phase 2 server will do: chat with
// prefix reuse, streaming, cancellation, mode switches, embeddings, rerank.
//
//   doli-cli [--socket PATH] hello | ping | status | shutdown
//   doli-cli [--socket PATH] gen TEXT [--max N] [--temp T] [--seed S] [--effort E]
//                                     [--cancel-after N] [--no-reuse] [--raw]
//                                     [--image FILE.ppm]...
//   doli-cli [--socket PATH] chat [--max N] [--temp T] [--effort E]
//   doli-cli [--socket PATH] mode 32k|64k|128k [--drafter-on | --no-drafter]
//   doli-cli [--socket PATH] tokenize TEXT [--special] [--model embed|rerank]
//   doli-cli [--socket PATH] embed TEXT...
//   doli-cli [--socket PATH] rerank QUERY DOC...
//
// The default socket is $XDG_RUNTIME_DIR/doli-llm.sock (doli-aux.sock for
// embed, rerank and tokenize --model), /tmp when XDG_RUNTIME_DIR is unset.
//
// chat keeps the conversation as token ids: each new turn's prompt is the
// previous prompt, the previous output and the new user turn, so the engine
// reuses everything it already holds. Lines starting with / are commands:
// /reset, /mode NAME, /image FILE.ppm (attached to the next message), /quit.
// Images go as raw RGB (binary PPM files); every request carries all images
// of the conversation, in order.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "common/json.h"
#include "ipc/ipc.h"

namespace json = doli::json;
namespace ipc = doli::ipc;

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::string default_socket(const std::string& role) {
  const char* dir = std::getenv("XDG_RUNTIME_DIR");
  return std::string(dir ? dir : "/tmp") + "/doli-" + role + ".sock";
}

[[noreturn]] void usage() {
  std::cerr << "usage: doli-cli [--socket PATH] <hello|ping|status|shutdown|gen|chat|mode|tokenize|"
               "embed|rerank> ...\n(see the header of engine/tools/doli_cli.cpp)\n";
  std::exit(2);
}

class Client {
 public:
  explicit Client(const std::string& path) : c_(ipc::connect(path)) {}

  std::int64_t send(json::Value msg) {
    const std::int64_t id = ++next_id_;
    msg.set("id", id);
    if (!c_->send(msg)) throw std::runtime_error("engine closed the connection");
    return id;
  }
  void send_raw(const json::Value& msg) { c_->send(msg); }
  json::Value read() {
    auto m = c_->read();
    if (!m) throw std::runtime_error("engine closed the connection");
    return *m;
  }
  // Sends a request and waits for its result (or error, which throws).
  json::Value call(json::Value msg) {
    const auto id = send(std::move(msg));
    for (;;) {
      auto r = read();
      const auto* rid = r.find("id");
      if (!rid || !rid->is_int() || rid->as_int() != id) continue;
      const auto& type = r.at("type").as_string();
      if (type == "error") {
        throw std::runtime_error(r.at("code").as_string() + ": " + r.at("message").as_string());
      }
      return r;
    }
  }

 private:
  std::unique_ptr<ipc::Connection> c_;
  std::int64_t next_id_ = 0;
};

json::Value object(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}

std::vector<std::int32_t> ids(const json::Value& v) {
  std::vector<std::int32_t> out;
  for (const auto& t : v.as_array()) out.push_back(static_cast<std::int32_t>(t.as_int()));
  return out;
}

json::Value id_array(const std::vector<std::int32_t>& v) {
  json::Array a;
  for (auto t : v) a.emplace_back(static_cast<std::int64_t>(t));
  return a;
}

// A binary PPM as an IPC image object (width, height, base64 RGB).
json::Value ppm_image(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::string magic;
  int w = 0, h = 0, maxv = 0;
  f >> magic >> w >> h >> maxv;
  if (!f || magic != "P6" || maxv != 255 || w <= 0 || h <= 0) {
    throw std::runtime_error(path + ": not a binary 8-bit PPM (convert with e.g. `convert in.jpg out.ppm`)");
  }
  f.get();
  std::string rgb(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3, '\0');
  f.read(rgb.data(), static_cast<std::streamsize>(rgb.size()));
  if (static_cast<std::size_t>(f.gcount()) != rgb.size()) throw std::runtime_error(path + ": truncated");
  return object({{"width", w}, {"height", h}, {"rgb", ipc::base64_encode(rgb)}});
}

struct GenOptions {
  json::Value images = json::Array{};  // every image of the prompt, in order
  int max_tokens = 512;
  double temperature = 0.0;
  std::int64_t seed = 0;
  std::string effort = "none";
  int cancel_after = 0;  // > 0: cancel once this many tokens arrived
  bool reuse = true;
  bool raw = false;      // print control tokens
};

struct GenResult {
  json::Value done;
  double cancel_ms = -1;     // cancel sent -> done received
  int after_cancel = 0;      // tokens that arrived after the cancel
};

// Runs one generate request, streaming text to stdout.
GenResult generate(Client& cl, const std::vector<std::int32_t>& prompt, const GenOptions& o) {
  json::Value req = object({{"type", "generate"},
                            {"prompt", id_array(prompt)},
                            {"max_tokens", o.max_tokens},
                            {"reuse_prefix", o.reuse}});
  req.set("sampling", object({{"temperature", o.temperature}, {"seed", o.seed}}));
  if (o.images.size() > 0) req.set("images", o.images);
  const auto id = cl.send(req);
  GenResult res;
  int n = 0;
  bool cancel_sent = false;
  Clock::time_point cancel_at;
  for (;;) {
    auto m = cl.read();
    const auto* rid = m.find("id");
    if (!rid || !rid->is_int() || rid->as_int() != id) continue;
    const auto& type = m.at("type").as_string();
    if (type == "started") {
      if (const auto* it = m.find("image_tokens")) {
        std::fprintf(stderr, "[%lld image tokens, vision %.0f ms]\n", static_cast<long long>(it->as_int()),
                     m.at("vision_ms").as_double());
      }
    } else if (type == "token") {
      ++n;
      if (cancel_sent) ++res.after_cancel;
      std::string text = m.at("text").as_string();
      if (!o.raw) {
        // Hide control tokens (they render as <|...|>).
        const auto t = m.at("token").as_int();
        if (t >= 200000 && text.rfind("<|", 0) == 0) text.clear();
      }
      std::cout << text << std::flush;
      if (o.cancel_after > 0 && n == o.cancel_after && !cancel_sent) {
        cl.send(object({{"type", "cancel"}, {"target", id}}));
        cancel_sent = true;
        cancel_at = Clock::now();
      }
    } else if (type == "done") {
      if (cancel_sent) res.cancel_ms = ms_since(cancel_at);
      std::cout << m.at("text_tail").as_string() << "\n";
      res.done = m;
      return res;
    } else if (type == "error") {
      throw std::runtime_error(m.at("code").as_string() + ": " + m.at("message").as_string());
    }
  }
}

void print_stats(const GenResult& r) {
  const auto& d = r.done;
  const auto& t = d.at("timings");
  std::fprintf(stderr,
               "[stop %s | prompt %lld (reused %lld) | out %zu | prefill %.0f ms (%.0f tok/s) | "
               "decode %.1f tok/s | drafted %lld accepted %lld]\n",
               d.at("stop_reason").as_string().c_str(),
               static_cast<long long>(d.at("prompt_tokens").as_int()),
               static_cast<long long>(d.at("reused_tokens").as_int()), d.at("output").size(),
               t.at("prefill_ms").as_double(), t.at("prefill_tps").as_double(),
               t.at("decode_tps").as_double(),
               static_cast<long long>(d.at("speculative").at("drafted").as_int()),
               static_cast<long long>(d.at("speculative").at("accepted").as_int()));
  if (r.cancel_ms >= 0) {
    std::fprintf(stderr, "[cancel: done after %.1f ms, %d token(s) after the cancel]\n", r.cancel_ms,
                 r.after_cancel);
  }
}

json::Value user_msg(const std::string& text, int n_images = 0) {
  if (n_images == 0) return object({{"role", "user"}, {"content", text}});
  json::Value parts = json::Array{};
  for (int i = 0; i < n_images; ++i) parts.push_back(object({{"type", "image"}}));
  parts.push_back(object({{"type", "text"}, {"text", text}}));
  return object({{"role", "user"}, {"content", parts}});
}

// Text the chat template adds for one more user turn after `history`, which
// ends with a (placeholder) assistant turn. The template is append-only, so
// this is the difference of the two renderings.
std::string user_turn_text(Client& cl, const json::Value& history, const json::Value& msg,
                           const std::string& effort) {
  const auto before =
      cl.call(object({{"type", "render"}, {"messages", history}, {"reasoning_effort", effort}}))
          .at("text").as_string();
  json::Value h = history;
  h.push_back(msg);
  const auto after =
      cl.call(object({{"type", "render"}, {"messages", h}, {"reasoning_effort", effort}}))
          .at("text").as_string();
  if (after.compare(0, before.size(), before) != 0) throw std::runtime_error("template is not append-only");
  return after.substr(before.size());
}

int chat(Client& cl, GenOptions o) {
  json::Value history = json::Array{};  // user turns, assistant turns as placeholders
  int pending_images = 0;               // attached to the next message
  std::vector<std::int32_t> tokens;     // the conversation as the engine holds it
  std::string line;
  std::cerr << "chat: type a message, /image FILE.ppm, /reset, /mode NAME or /quit\n";
  while (std::cerr << "> " && std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line == "/quit") break;
    if (line == "/reset") {
      history = json::Array{};
      tokens.clear();
      o.images = json::Array{};
      pending_images = 0;
      continue;
    }
    if (line.rfind("/image ", 0) == 0) {
      try {
        o.images.push_back(ppm_image(line.substr(7)));
        ++pending_images;
      } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
      }
      continue;
    }
    if (line.rfind("/mode ", 0) == 0) {
      const auto r = cl.call(object({{"type", "set_mode"}, {"mode", line.substr(6)}}));
      std::cerr << "mode " << r.at("mode").as_string() << ", load " << r.at("load_s").as_double() << " s\n";
      history = json::Array{};
      tokens.clear();
      o.images = json::Array{};
      pending_images = 0;
      continue;
    }
    const json::Value msg = user_msg(line, pending_images);
    pending_images = 0;
    std::vector<std::int32_t> prompt;
    if (tokens.empty()) {
      json::Value msgs = json::Array{};
      msgs.push_back(msg);
      prompt = ids(cl.call(object({{"type", "render"}, {"messages", msgs}, {"reasoning_effort", o.effort}}))
                       .at("tokens"));
    } else {
      const auto suffix = user_turn_text(cl, history, msg, o.effort);
      prompt = tokens;
      const auto st = ids(cl.call(object({{"type", "tokenize"}, {"text", suffix}, {"special", true}}))
                              .at("tokens"));
      prompt.insert(prompt.end(), st.begin(), st.end());
    }
    const auto res = generate(cl, prompt, o);
    print_stats(res);
    tokens = prompt;
    const auto out = ids(res.done.at("output"));
    tokens.insert(tokens.end(), out.begin(), out.end());
    if (res.done.at("stop_reason").as_string() != "stop") {
      // Close the unfinished model turn the way the template does.
      const auto close = ids(cl.call(object({{"type", "tokenize"},
                                             {"text", "<|end_message|><|content_model_end_sampling|>"},
                                             {"special", true}}))
                                 .at("tokens"));
      tokens.insert(tokens.end(), close.begin(), close.end());
    }
    // The assistant turn's real tokens are in `tokens`; the placeholder only
    // keeps the rendering of later turns right.
    history.push_back(msg);
    history.push_back(object({{"role", "assistant"}, {"content", "."}}));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<std::string> a(argv + 1, argv + argc);
  std::string socket;
  if (a.size() >= 2 && a[0] == "--socket") {
    socket = a[1];
    a.erase(a.begin(), a.begin() + 2);
  }
  if (a.empty()) usage();
  const std::string cmd = a[0];
  a.erase(a.begin());

  GenOptions go;
  bool special = false, drafter_on = false, drafter_off = false;
  std::string model;
  std::vector<std::string> pos;
  for (std::size_t i = 0; i < a.size(); ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= a.size()) usage();
      return a[++i];
    };
    if (a[i] == "--max") go.max_tokens = std::stoi(next());
    else if (a[i] == "--temp") go.temperature = std::stod(next());
    else if (a[i] == "--seed") go.seed = std::stoll(next());
    else if (a[i] == "--effort") go.effort = next();
    else if (a[i] == "--cancel-after") go.cancel_after = std::stoi(next());
    else if (a[i] == "--no-reuse") go.reuse = false;
    else if (a[i] == "--raw") go.raw = true;
    else if (a[i] == "--image") go.images.push_back(ppm_image(next()));
    else if (a[i] == "--special") special = true;
    else if (a[i] == "--model") model = next();
    else if (a[i] == "--drafter-on") drafter_on = true;
    else if (a[i] == "--no-drafter") drafter_off = true;
    else pos.push_back(a[i]);
  }
  const bool aux = cmd == "embed" || cmd == "rerank" || !model.empty();
  if (socket.empty()) socket = default_socket(aux ? "aux" : "llm");
  Client cl(socket);

  if (cmd == "hello" || cmd == "status") {
    std::cout << json::dump(cl.call(object({{"type", cmd}}))) << "\n";
  } else if (cmd == "ping") {
    const auto t0 = Clock::now();
    const auto r = cl.call(object({{"type", "ping"}}));
    std::cout << json::dump(r) << "  (" << ms_since(t0) << " ms)\n";
  } else if (cmd == "shutdown") {
    cl.call(object({{"type", "shutdown"}}));
  } else if (cmd == "gen") {
    if (pos.size() != 1) usage();
    json::Value msgs = json::Array{};
    msgs.push_back(user_msg(pos[0], static_cast<int>(go.images.size())));
    const auto prompt = ids(cl.call(object({{"type", "render"}, {"messages", msgs}, {"reasoning_effort", go.effort}}))
                                .at("tokens"));
    print_stats(generate(cl, prompt, go));
  } else if (cmd == "chat") {
    return chat(cl, go);
  } else if (cmd == "mode") {
    if (pos.size() != 1) usage();
    json::Value req = object({{"type", "set_mode"}, {"mode", pos[0]}});
    if (drafter_on) req.set("drafter", true);
    if (drafter_off) req.set("drafter", false);
    std::cout << json::dump(cl.call(req)) << "\n";
  } else if (cmd == "tokenize") {
    if (pos.size() != 1) usage();
    json::Value req = object({{"type", "tokenize"}, {"text", pos[0]}, {"special", special}});
    if (!model.empty()) req.set("model", model);
    std::cout << json::dump(cl.call(req).at("tokens")) << "\n";
  } else if (cmd == "embed") {
    if (pos.empty()) usage();
    json::Value texts = json::Array{};
    for (const auto& p : pos) texts.push_back(p);
    const auto r = cl.call(object({{"type", "embed"}, {"texts", texts}}));
    const auto& e = r.at("embeddings").as_array();
    for (std::size_t i = 0; i < e.size(); ++i) {
      const auto& v = e[i].as_array();
      std::printf("[%zu] %zu dims, %lld tokens: %.5f %.5f %.5f ...\n", i, v.size(),
                  static_cast<long long>(r.at("tokens").at(i).as_int()), v[0].as_double(), v[1].as_double(),
                  v[2].as_double());
    }
    for (std::size_t i = 0; i < e.size(); ++i) {
      for (std::size_t j = i + 1; j < e.size(); ++j) {
        double d = 0;
        for (std::size_t k = 0; k < e[i].size(); ++k) d += e[i].at(k).as_double() * e[j].at(k).as_double();
        std::printf("cos(%zu,%zu) = %.4f\n", i, j, d);
      }
    }
    std::printf("%.1f ms\n", r.at("ms").as_double());
  } else if (cmd == "rerank") {
    if (pos.size() < 2) usage();
    json::Value docs = json::Array{};
    for (std::size_t i = 1; i < pos.size(); ++i) docs.push_back(pos[i]);
    const auto r = cl.call(object({{"type", "rerank"}, {"query", pos[0]}, {"documents", docs}}));
    for (std::size_t i = 0; i < docs.size(); ++i) {
      std::printf("%.5f  %s\n", r.at("scores").at(i).as_double(), pos[i + 1].c_str());
    }
    std::printf("%.1f ms\n", r.at("ms").as_double());
  } else {
    usage();
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "doli-cli: " << e.what() << "\n";
  return 1;
}
