// doli-fake-engine: a stand-in for doli-engine in server tests. It speaks
// the same protocol (docs/contracts/ipc.md) through the same transport
// (engine/ipc) with canned behaviour, so the IPC client, the supervisor and
// the whole chat path can be tested without models.
//
//   doli-fake-engine --role llm|aux --socket PATH
//       [--load-ms N]           sleep before listening counts as ready (default 0)
//       [--protocol N]          protocol in hello (default 1)
//       [--exit-after-ms N --exit-code C]   exit with C, N ms after ready
//       [--fail-times N --state-file F --fail-code C]
//                               exit with C at start-up for the first N runs
//                               (the count is kept in F)
//       [--hang-after-ms N]     stop answering anything N ms after ready
//       [--token-ms N]          delay between generated tokens (default 5)
//       [--aux-ms N]            aux role: time per embedded text or reranked document
//       [--mode 32k|64k|128k] [--max-ctx N]   context (default 64k = 65536)
//       [--runs DIR] [--shm NAME] [--tier-b N]   run records, frames, ring
//       [--args-file F]         append the command line to F (tests check it)
//
// The LLM role has a toy model with the real wire shapes:
//   * tokens: bytes are ids 1000..1255; control tokens "<|name|>" are ids
//     >= 200000 (tokenize with special=true parses them).
//   * render: the Inkling 2 message structure (system/user/model headers,
//     content markers, <|end_message|>, the effort system message), append-only.
//   * generate: replies to the last user text with a reasoning message and
//     an answer "Echo: <text>". Markers in the user text:
//       [tool]   the reply is a tool call lookup {"q": "x"}
//       [call NAME {args}]   the reply calls NAME with {args} (several allowed);
//                once the prompt ends with tool results, the reply is
//                "Tool results: <each result>" instead
//       [loop NAME {args}]   calls NAME every round, results or not
//       [cite]   the answer ends with " See [<id>]." for the first passage id
//                ([3:12]) in the tool results after the last user message
//     A summariser prompt (its user message starts with "Summary so far:" or
//     "Conversation:") gets "Summary: <n> lines; first: <first line>".
//       [long]   the answer never ends (runs to max_tokens)
//       [crash]  the process exits with status 4 after 3 tokens
//     Prefix reuse, images (one placeholder each), context limits, cancel
//     and run records (run.json + frames.trace with synthetic frames)
//     behave like the real engine.
//
// The aux role: embed gives 1024-dim bag-of-words vectors (each word, in
// lower case, hashed to a dimension; L2-normalised; the text after
// "Query: " when there is one), so texts sharing words are close; rerank
// scores the share of the query's words (3+ letters) found in a document.
// Both check cancel between items.
//
// Ops: hello, ping, status, cancel, shutdown, sleep {ms}, tokenize,
// detokenize, render; jobs: generate, set_mode, embed, rerank.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "common/json.h"
#include "fake_chat.h"
#include "ipc/ipc.h"
#include "telemetry/recorder.h"

namespace json = doli::json;
namespace ipc = doli::ipc;
namespace tel = doli::telemetry;
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace {

struct Opts {
  std::string role = "llm", socket, mode = "64k", shm, args_file, kv;
  std::string profile = "inkling-2-mini";  // hello.model.id (--profile)
  int load_ms = 0, protocol = 1, exit_after_ms = -1, exit_code = 0;
  int fail_times = 0, fail_code = 3, hang_after_ms = -1, token_ms = 5, tier_b = 16, aux_ms = 0;
  std::int64_t max_ctx = 0;
  std::string state_file;
  fs::path runs;
};

std::atomic<bool> g_stop{false};
std::atomic<bool> g_hung{false};
ipc::Server* g_server = nullptr;

struct Job {
  std::shared_ptr<ipc::Connection> conn;
  json::Value msg;
  std::atomic<bool> cancel{false};
};

std::mutex g_mu;
std::condition_variable g_cv;
std::deque<std::shared_ptr<Job>> g_queue;
std::shared_ptr<Job> g_active;

// Engine state (the worker thread owns it; snapshots under g_mu).
std::string g_mode = "64k";
std::int64_t g_max_ctx = 65536;
std::vector<std::int32_t> g_held;  // prompt + output except the last token
int g_run_seq = 0;
std::unique_ptr<tel::Recorder> g_rec;

// --- Toy tokenizer ---------------------------------------------------------------

const std::vector<std::string> kControl = {
    "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>",
    "<|content_text|>", "<|content_thinking|>", "<|content_image|>", "<|unused_200054|>",
    "<|content_xml|>", "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>"};
constexpr std::int32_t kControlBase = 200000;
constexpr std::int32_t kByteBase = 1000;

std::int32_t control_id(const std::string& s) {
  for (std::size_t i = 0; i < kControl.size(); ++i)
    if (kControl[i] == s) return kControlBase + static_cast<std::int32_t>(i);
  return -1;
}
const std::int32_t kImageToken = control_id("<|unused_200054|>");
const std::int32_t kEos = control_id("<|content_model_end_sampling|>");

std::vector<std::int32_t> tokenize(const std::string& text, bool special) {
  std::vector<std::int32_t> out;
  for (std::size_t i = 0; i < text.size();) {
    if (special && text.compare(i, 2, "<|") == 0) {
      const auto end = text.find("|>", i);
      if (end != std::string::npos) {
        const auto id = control_id(text.substr(i, end + 2 - i));
        if (id >= 0) {
          out.push_back(id);
          i = end + 2;
          continue;
        }
      }
    }
    out.push_back(kByteBase + static_cast<unsigned char>(text[i]));
    ++i;
  }
  return out;
}

std::string token_text(std::int32_t t) {
  if (t >= kControlBase && t < kControlBase + static_cast<std::int32_t>(kControl.size()))
    return kControl[static_cast<std::size_t>(t - kControlBase)];
  if (t >= kByteBase && t < kByteBase + 256) return std::string(1, static_cast<char>(t - kByteBase));
  return "";
}

std::string detokenize(const std::vector<std::int32_t>& ts) {
  std::string s;
  for (auto t : ts) s += token_text(t);
  return s;
}

// Complete UTF-8 prefix of buf (the rest stays for later), like the engine.
std::string take_utf8(std::string& buf) {
  std::size_t n = buf.size();
  // Back off an incomplete trailing sequence.
  std::size_t i = buf.size();
  int back = 0;
  while (i > 0 && back < 4) {
    --i;
    ++back;
    const auto c = static_cast<unsigned char>(buf[i]);
    if ((c & 0xC0) != 0x80) {
      const int need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
      if (back < need) n = i;
      break;
    }
  }
  std::string out = buf.substr(0, n);
  buf.erase(0, n);
  return out;
}

// --- Toy template ------------------------------------------------------------------

std::string effort_text(const json::Value& e) {
  std::string v = "0.9";
  if (e.is_string()) {
    static const std::map<std::string, std::string> kMap = {{"none", "0"},    {"minimal", "0.1"}, {"low", "0.2"},
                                                            {"medium", "0.7"}, {"high", "0.9"},   {"xhigh", "0.99"},
                                                            {"max", "0.99"}};
    const auto it = kMap.find(e.as_string());
    if (it == kMap.end()) throw std::runtime_error("Unknown reasoning_effort: " + e.as_string());
    v = it->second;
  } else if (e.is_number()) {
    v = json::format_double(e.as_double());
  }
  return "<|message_system|><|content_text|>Thinking effort level: " + v + "<|end_message|>";
}

std::string render(const json::Value& msgs, const json::Value& effort) {
  std::string out;
  bool effort_done = false;
  for (const auto& m : msgs.as_array()) {
    const std::string role = m.at("role").as_string();
    if (!effort_done && role != "system") {
      out += effort_text(effort);
      effort_done = true;
    }
    std::string head = role == "user"        ? "<|message_user|>"
                       : role == "assistant" ? "<|message_model|>"
                       : role == "tool"      ? "<|message_tool|>"
                                             : "<|message_system|>";
    if (role == "tool") {
      if (const auto* n = m.find("name"); n && n->is_string()) head += n->as_string();
    }
    if (role == "assistant") {
      if (const auto* r = m.find("reasoning_content"); r && r->is_string() && !r->as_string().empty())
        out += head + "<|content_thinking|>" + r->as_string() + "<|end_message|>";
    }
    const json::Value& c = m.at("content");
    if (c.is_string()) {
      const bool has_calls = m.find("tool_calls") != nullptr;
      if (!c.as_string().empty() || role != "assistant" || !has_calls)
        out += head + "<|content_text|>" + c.as_string() + "<|end_message|>";
    } else {
      for (const auto& p : c.as_array()) {
        const std::string t = p.at("type").as_string();
        if (t == "image") out += head + "<|content_image|><|unused_200054|><|end_message|>";
        else out += head + "<|content_text|>" + p.at("text").as_string() + "<|end_message|>";
      }
    }
    if (role == "assistant") {
      if (const auto* calls = m.find("tool_calls")) {
        for (const auto& tc : calls->as_array()) {
          const auto& fn = tc.at("function");
          out += "<|message_model|>" + fn.at("name").as_string() + "<|content_invoke_tool_json|>" +
                 "{\"name\":" + json::dump(fn.at("name")) + ",\"args\":" + json::dump(fn.at("arguments")) +
                 "}<|end_message|>";
        }
      }
      out += "<|content_model_end_sampling|>";
    }
  }
  if (!effort_done) out += effort_text(effort);
  return out;
}

// The last user text in a prompt.
std::string last_user_text(const std::vector<std::int32_t>& prompt) {
  const std::string s = detokenize(prompt);
  const std::string open = "<|message_user|><|content_text|>";
  const auto p = s.rfind(open);
  if (p == std::string::npos) return "";
  const auto b = p + open.size();
  const auto e = s.find("<|end_message|>", b);
  return s.substr(b, e == std::string::npos ? std::string::npos : e - b);
}

// Tool results after the last user message, in order.
std::vector<std::string> trailing_tool_results(const std::vector<std::int32_t>& prompt) {
  const std::string s = detokenize(prompt);
  std::vector<std::string> out;
  auto p = s.rfind("<|message_user|>");
  if (p == std::string::npos) p = 0;
  const std::string open = "<|message_tool|>", text = "<|content_text|>", end = "<|end_message|>";
  for (;;) {
    p = s.find(open, p);
    if (p == std::string::npos) break;
    const auto b = s.find(text, p);
    if (b == std::string::npos) break;
    const auto e = s.find(end, b);
    out.push_back(s.substr(b + text.size(), e == std::string::npos ? std::string::npos : e - b - text.size()));
    p = b;
  }
  return out;
}

// [call NAME {json}] / [loop NAME {json}] markers: (name, args JSON text).
std::vector<std::pair<std::string, std::string>> markers(const std::string& user, const std::string& kind) {
  std::vector<std::pair<std::string, std::string>> out;
  const std::string open = "[" + kind + " ";
  for (std::size_t p = user.find(open); p != std::string::npos; p = user.find(open, p + 1)) {
    const auto name_b = p + open.size();
    const auto sp = user.find(' ', name_b);
    if (sp == std::string::npos) break;
    // The JSON object: balanced braces.
    int depth = 0;
    std::size_t e = sp + 1;
    for (; e < user.size(); ++e) {
      if (user[e] == '{') ++depth;
      if (user[e] == '}' && --depth == 0) break;
    }
    if (e >= user.size()) break;
    out.emplace_back(user.substr(name_b, sp - name_b), user.substr(sp + 1, e - sp));
  }
  return out;
}

// --- Synthetic frames --------------------------------------------------------------

std::uint16_t f16(float x) {
  // Positive normal values only (the fields here are small positive numbers).
  if (x <= 0) return 0;
  std::uint32_t b;
  std::memcpy(&b, &x, 4);
  const int e = static_cast<int>((b >> 23) & 0xFF) - 127 + 15;
  if (e <= 0) return 0;
  return static_cast<std::uint16_t>((e << 10) | ((b >> 13) & 0x3FF));
}

tel::TokenFrame make_frame(std::int64_t pos, std::int32_t token, std::int32_t next, int tier_b, std::int64_t k) {
  tel::TokenFrame f{};
  f.magic = tel::kFrameMagic;
  f.version = tel::kFrameVersion;
  f.pos = pos;
  f.token = token;
  f.next = next;
  const float stages[tel::kNumStages] = {1.0f, 2.0f, 2.0f, 2.0f, 1.0f, 0.5f, 0.1f};
  for (int s = 0; s < tel::kNumStages; ++s) f.stage_ms[s] = stages[s];
  f.hop_ms[0] = 0.2f;
  f.hop_ms[1] = 0.2f;
  f.round_ms = 9.0f;
  for (int v = 0; v < tel::kVisits; ++v) {
    for (int e = 0; e < tel::kExpertsUsed; ++e) {
      // Expert e*16 + (token + visit) % 16: eight distinct experts per visit.
      f.expert[v][e] = static_cast<std::uint8_t>(e * 16 + (token + v) % 16);
      f.gate[v][e] = f16(0.125f);
    }
    f.router_entropy[v] = f16(2.0f);
  }
  if (tier_b > 0 && k % tier_b == 0) {
    f.flags |= tel::kTierB;
    for (int v = 0; v < tel::kVisits; ++v) f.resid_norm[v] = 10.0f + static_cast<float>(v);
    for (int p = 0; p < tel::kLoopDeltas; ++p)
      for (int l = 0; l < tel::kCoreLayers; ++l) f.loop_delta[p][l] = p == 0 ? 2.0f : 1.0f;
    f.kv_rows = pos + 1;
  }
  return f;
}

// --- Jobs ----------------------------------------------------------------------------

void send_error(const Job& j, const std::string& code, const std::string& msg) {
  j.conn->send(ipc::error(j.msg.at("id"), code, msg));
}

std::int64_t mode_ctx(const std::string& m) {
  return m == "32k" ? 32768 : m == "128k" ? 131072 : 65536;
}

void run_generate(const std::shared_ptr<Job>& j, const Opts& o) {
  const auto& id = j->msg.at("id");
  const auto t0 = Clock::now();
  std::vector<std::int32_t> prompt;
  bool legacy = false;
  if (const auto* p = j->msg.find("prompt")) {
    for (const auto& t : p->as_array()) prompt.push_back(static_cast<std::int32_t>(t.as_int()));
  } else if (const auto* m = j->msg.find("messages")) {
    const json::Value* e = j->msg.find("reasoning_effort");
    prompt = tokenize(render(*m, e ? *e : json::Value()), true);
  } else {
    // No prompt at all (client tests): a 3-token prompt and an endless reply.
    prompt = {kByteBase + 'a', kByteBase + 'b', kByteBase + 'c'};
    legacy = true;
  }
  const auto* mt = j->msg.find("max_tokens");
  const std::int64_t max = mt != nullptr ? mt->as_int() : 256;

  // Images: one per placeholder.
  int placeholders = 0;
  for (auto t : prompt) placeholders += t == kImageToken;
  std::int64_t image_rows = 0;
  int images = 0;
  if (const auto* im = j->msg.find("images")) {
    for (const auto& img : im->as_array()) {
      const auto w = img.at("width").as_int(), h = img.at("height").as_int();
      const auto rgb_len = img.at("rgb").as_string().size();
      if (rgb_len != static_cast<std::size_t>((w * h * 3 + 2) / 3 * 4)) {
        send_error(*j, "bad_request", "image rgb size does not match width x height");
        return;
      }
      image_rows += ((w + 39) / 40) * ((h + 39) / 40);
      ++images;
    }
  }
  if (images != placeholders) {
    send_error(*j, "bad_request", "images: " + std::to_string(images) + " given, " +
                                      std::to_string(placeholders) + " placeholders in the prompt");
    return;
  }
  const std::int64_t prompt_tokens = static_cast<std::int64_t>(prompt.size()) - placeholders + image_rows;
  if (prompt_tokens >= g_max_ctx) {
    send_error(*j, "context_overflow", "prompt of " + std::to_string(prompt_tokens) + " tokens does not fit");
    return;
  }

  // Prefix reuse, as in the engine: exactly the held tokens at the start.
  const bool reuse = !j->msg.find("reuse_prefix") || j->msg.at("reuse_prefix").as_bool();
  std::int64_t reused = 0;
  if (reuse && !g_held.empty() && prompt.size() > g_held.size() &&
      std::equal(g_held.begin(), g_held.end(), prompt.begin())) {
    reused = static_cast<std::int64_t>(g_held.size());
  }

  // The reply.
  const std::string user = last_user_text(prompt);
  std::vector<std::int32_t> reply;
  auto add = [&](const std::string& s) {
    const auto t = tokenize(s, true);
    reply.insert(reply.end(), t.begin(), t.end());
  };
  const auto results = trailing_tool_results(prompt);
  const auto calls = markers(user, "call");
  // The [call] markers were answered already when the model part of the
  // prompt after the last user message invoked the first of them (a project
  // chat's retrieval puts a rag_search result there before any call).
  // (Compared with the marker's own arguments: a round 0 rag_search has others.)
  bool called = false;
  if (!calls.empty()) {
    const std::string s = detokenize(prompt);
    const auto u = s.rfind("<|message_user|>");
    // As generated (the reused prefix) or as rendered from the stored call.
    std::vector<std::string> forms{calls[0].second};
    try {
      forms.push_back(json::dump(json::parse(calls[0].second)));
    } catch (...) {
    }
    for (const auto& args : forms) {
      called = called || s.find("<|content_invoke_tool_json|>{\"name\":\"" + calls[0].first + "\",\"args\":" + args +
                                    "}",
                                u == std::string::npos ? 0 : u) != std::string::npos;
    }
  }
  const auto loops = markers(user, "loop");
  auto add_calls = [&](const std::vector<std::pair<std::string, std::string>>& cs) {
    add("<|message_model|><|content_thinking|>Calling " + std::to_string(cs.size()) + " tool(s).<|end_message|>");
    for (const auto& [name, args] : cs) {
      add("<|message_model|>" + name + "<|content_invoke_tool_json|>{\"name\":\"" + name + "\",\"args\":" + args +
          "}<|end_message|>");
    }
    add("<|content_model_end_sampling|>");
  };
  if (user.rfind("Summary so far:", 0) == 0 || user.rfind("Conversation:", 0) == 0) {
    std::size_t lines = 0;
    for (char c : user) lines += c == '\n';
    const auto first = user.find("User: ");
    std::string head = first == std::string::npos ? "" : user.substr(first, user.find('\n', first) - first);
    add("<|message_model|><|content_text|>Summary: " + std::to_string(lines) + " lines; first: " + head +
        "<|end_message|><|content_model_end_sampling|>");
  } else if (!loops.empty()) {
    add_calls(loops);
  } else if (!calls.empty() && !called) {
    add_calls(calls);
  } else if (!calls.empty()) {
    std::string text = "Tool results:";
    for (const auto& r : results) text += " <" + r.substr(0, 120) + ">";
    add("<|message_model|><|content_text|>" + text + "<|end_message|><|content_model_end_sampling|>");
  } else if (user.find("[tool]") != std::string::npos) {
    add("<|message_model|><|content_thinking|>Need a lookup.<|end_message|>");
    add("<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"x\"}}<|end_message|>");
    add("<|content_model_end_sampling|>");
  } else {
    add("<|message_model|><|content_thinking|>The user wrote " + std::to_string(user.size()) +
        " bytes.<|end_message|>");
    add("<|message_model|><|content_text|>Echo: " + user);
    // [cite]: cite the first passage id ([3:12]) of the tool results.
    if (user.find("[cite]") != std::string::npos) {
      bool cited = false;
      for (const auto& r : results) {
        for (auto b = r.find('['); b != std::string::npos && !cited; b = r.find('[', b + 1)) {
          const auto e = r.find(']', b);
          if (e == std::string::npos) break;
          const std::string cite = r.substr(b + 1, e - b - 1);
          if (cite.find(':') != std::string::npos && cite.find_first_not_of("0123456789:") == std::string::npos) {
            add(" See [" + cite + "].");
            cited = true;
          }
        }
        if (cited) break;
      }
    }
    if (legacy || user.find("[long]") != std::string::npos) {
      for (std::int64_t i = 0; i < max; ++i) add(" more");
    }
    add("<|end_message|><|content_model_end_sampling|>");
  }

  auto started = ipc::make("started", id);
  started.set("prompt_tokens", prompt_tokens);
  started.set("queue_ms", 0.0);
  if (images > 0) {
    started.set("image_tokens", image_rows);
    started.set("vision_ms", 1.0);
  }
  j->conn->send(started);
  const auto t_gen = Clock::now();

  std::string run_id;
  fs::path run_dir;
  if (!o.runs.empty()) {
    run_id = "fake-" + std::to_string(::getpid()) + "-" + std::to_string(++g_run_seq);
    run_dir = o.runs / run_id;
    fs::create_directories(run_dir);
  }
  if (g_rec && !run_dir.empty()) {
    json::Value meta = json::Object{};
    meta.set("engine_build", "fake");
    meta.set("mode", g_mode);
    meta.set("prompt_tokens", prompt_tokens);
    g_rec->begin_trace(run_dir / "frames.trace", json::dump(meta));
  }

  std::vector<std::int32_t> output;
  std::string utf8;
  std::string reason = "length";
  const bool crash = user.find("[crash]") != std::string::npos;
  const json::Value* evs = j->msg.find("events");
  const bool structured = evs && evs->is_string() && evs->as_string() == "structured";
  doli::fake::ChatModule chat;
  std::vector<json::Value> deltas;
  auto send_deltas = [&] {
    for (auto& d : deltas) {
      auto ev = ipc::make("delta", id);
      for (const auto& [k, v] : d.as_object()) ev.set(k, v);
      j->conn->send(ev);
    }
    deltas.clear();
  };
  for (std::size_t k = 0; static_cast<std::int64_t>(k) < max; ++k) {
    if (j->cancel.load() || j->conn->closed() || g_stop.load()) {
      reason = "cancelled";
      break;
    }
    if (prompt_tokens + static_cast<std::int64_t>(k) >= g_max_ctx) {
      reason = "context";
      break;
    }
    if (crash && k == 3) std::_Exit(4);
    const std::int32_t t = k < reply.size() ? reply[k] : kByteBase + '.';
    output.push_back(t);
    // The frame of the previous token (it ran now, producing t).
    if (g_rec && k > 0) {
      g_rec->push(std::vector<tel::TokenFrame>{
          make_frame(prompt_tokens + static_cast<std::int64_t>(k) - 1, output[k - 1], t, o.tier_b,
                     static_cast<std::int64_t>(k) - 1)});
    }
    auto ev = ipc::make("token", id);
    ev.set("token", static_cast<std::int64_t>(t));
    if (t >= kControlBase) {
      ev.set("text", token_text(t));
    } else {
      utf8 += token_text(t);
      ev.set("text", take_utf8(utf8));
    }
    if (structured) {
      chat.feed(t >= kControlBase, ev.at("text").as_string(), deltas);
      send_deltas();
    } else {
      j->conn->send(ev);
    }
    if (t == kEos) {
      reason = "stop";
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(o.token_ms));
  }
  if (g_rec && !run_dir.empty()) {
    g_rec->flush();
    g_rec->end_trace();
  }
  const double prefill_ms = std::chrono::duration<double, std::milli>(t_gen - t0).count();
  const double gen_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_gen).count();

  if (!run_dir.empty()) {
    json::Value rec = json::Object{};
    rec.set("version", 1);
    rec.set("id", run_id);
    rec.set("engine_build", "fake");
    rec.set("mode", g_mode);
    json::Array pt, ot;
    for (auto t : prompt) pt.emplace_back(static_cast<std::int64_t>(t));
    for (auto t : output) ot.emplace_back(static_cast<std::int64_t>(t));
    rec.set("prompt_tokens", json::Value(std::move(pt)));
    rec.set("output_tokens", json::Value(std::move(ot)));
    rec.set("sampling", j->msg.find("sampling") ? j->msg.at("sampling") : json::Value(json::Object{}));
    rec.set("stop_reason", reason);
    rec.set("reused", reused);
    if (images > 0) rec.set("images", json::Array{});
    std::ofstream(run_dir / "run.json") << json::dump(rec);
  }

  // Held for the next prompt: everything but the last output token.
  g_held = prompt;
  if (!output.empty()) g_held.insert(g_held.end(), output.begin(), output.end() - 1);

  auto d = ipc::make("done", id);
  d.set("stop_reason", reason);
  json::Array out;
  for (auto t : output) out.emplace_back(static_cast<std::int64_t>(t));
  d.set("output", json::Value(std::move(out)));
  const std::string tail = take_utf8(utf8) + utf8;
  d.set("text_tail", tail);
  if (structured) {
    chat.finish(tail, deltas);
    send_deltas();
    d.set("message", chat.message());
    d.set("token_channels", chat.channels());
  }
  d.set("prompt_tokens", prompt_tokens);
  d.set("reused_tokens", reused);
  json::Value tm = json::Object{};
  tm.set("queue_ms", 0.0);
  tm.set("prefill_ms", prefill_ms);
  tm.set("generate_ms", gen_ms);
  tm.set("prefill_tps", prefill_ms > 0 ? static_cast<double>(prompt_tokens - reused) * 1000.0 / prefill_ms : 0.0);
  tm.set("decode_tps", gen_ms > 0 ? static_cast<double>(output.size()) * 1000.0 / gen_ms : 0.0);
  d.set("timings", tm);
  json::Value sp = json::Object{};
  sp.set("drafted", 0);
  sp.set("accepted", 0);
  d.set("speculative", sp);
  d.set("generated", static_cast<std::int64_t>(output.size()));
  if (!run_id.empty()) d.set("run_id", run_id);
  j->conn->send(d);
}

void run_job(const std::shared_ptr<Job>& j, const Opts& o) {
  const auto& id = j->msg.at("id");
  const std::string type = j->msg.at("type").as_string();
  if (type == "embed" || type == "rerank") {
    auto r = ipc::make("result", id);
    auto words = [](const std::string& text, std::size_t min_len) {
      std::vector<std::string> w;
      std::string cur;
      for (char ch : text + " ") {
        const auto u = static_cast<unsigned char>(ch);
        if (std::isalnum(u) || u >= 0x80) {
          cur += static_cast<char>(std::tolower(u));
        } else {
          if (cur.size() >= min_len) w.push_back(cur);
          cur.clear();
        }
      }
      return w;
    };
    auto pause = [&] {
      if (o.aux_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(o.aux_ms));
      return j->cancel.load();
    };
    if (type == "embed") {
      json::Array embs;
      for (const auto& t : j->msg.at("texts").as_array()) {
        if (pause()) break;
        std::string text = t.as_string();
        if (const auto q = text.find("Query: "); q != std::string::npos) text = text.substr(q + 7);
        std::vector<double> v(1024, 0.0);
        for (const auto& w : words(text, 1)) {
          std::uint32_t h = 2166136261u;
          for (unsigned char ch : w) h = (h ^ ch) * 16777619u;
          v[h % 1024] += 1.0;
        }
        double n = 0;
        for (double x : v) n += x * x;
        if (n == 0) v[0] = n = 1;
        json::Array row;
        for (double x : v) row.emplace_back(x / std::sqrt(n));
        embs.emplace_back(std::move(row));
      }
      if (j->cancel.load()) {
        send_error(*j, "cancelled", "cancelled");
        return;
      }
      r.set("embeddings", std::move(embs));
    } else {
      const auto q = words(j->msg.at("query").as_string(), 3);
      json::Array scores;
      for (const auto& d : j->msg.at("documents").as_array()) {
        if (pause()) break;
        const auto dw = words(d.as_string(), 3);
        std::size_t hit = 0;
        for (const auto& w : q) hit += std::find(dw.begin(), dw.end(), w) != dw.end();
        scores.emplace_back(q.empty() ? 0.0 : static_cast<double>(hit) / static_cast<double>(q.size()));
      }
      if (j->cancel.load()) {
        send_error(*j, "cancelled", "cancelled");
        return;
      }
      r.set("scores", std::move(scores));
    }
    j->conn->send(r);
    return;
  }
  if (type == "set_mode") {
    const std::string m = j->msg.at("mode").as_string();
    if (m != "32k" && m != "64k" && m != "128k") {
      send_error(*j, "bad_request", "unknown mode " + m);
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(o.load_ms));
    {
      std::lock_guard lk(g_mu);
      g_mode = m;
      g_max_ctx = o.max_ctx > 0 ? o.max_ctx : mode_ctx(m);
      g_held.clear();
    }
    auto r = ipc::make("result", id);
    r.set("mode", m);
    r.set("drafter", false);
    r.set("global_kv", o.kv.empty() ? std::string("f16") : o.kv);
    r.set("load_s", static_cast<double>(o.load_ms) / 1000.0);
    j->conn->send(r);
    return;
  }
  try {
    run_generate(j, o);
  } catch (const std::exception& e) {
    send_error(*j, "bad_request", e.what());
  }
}

void worker(const Opts& o) {
  for (;;) {
    std::shared_ptr<Job> j;
    {
      std::unique_lock lk(g_mu);
      g_cv.wait(lk, [] { return g_stop.load() || !g_queue.empty(); });
      if (g_stop.load()) return;
      j = g_queue.front();
      g_queue.pop_front();
      g_active = j;
    }
    run_job(j, o);
    std::lock_guard lk(g_mu);
    g_active.reset();
  }
}

json::Value hello_fields(const Opts& o) {
  json::Value r = json::Object{};
  r.set("protocol", o.protocol);
  r.set("role", o.role);
  r.set("engine_build", "fake");
  r.set("models", json::Array{});
  r.set("load_s", static_cast<double>(o.load_ms) / 1000.0);
  if (o.role == "llm") {
    r.set("mode", g_mode);
    r.set("max_ctx", g_max_ctx);
    r.set("drafter", false);
    r.set("eos", static_cast<std::int64_t>(kEos));
    r.set("vision", true);
    r.set("tier_b_every", o.tier_b);
    // Revision 2026-12-18 (Q6) and Q7: the model, its modes, format and capabilities.
    json::Value model = json::Object{};
    model.set("id", o.profile);
    model.set("architecture", "inkling2_loop");
    model.set("file", "fake.gguf");
    model.set("quant", "Q4_K_M");
    r.set("model", model);
    json::Value modes = json::Array{};
    for (const auto& [n, c] : {std::pair<const char*, std::int64_t>{"32k", 32768}, {"64k", 65536}, {"128k", 131072}}) {
      json::Value md = json::Object{};
      md.set("name", n);
      md.set("max_ctx", c);
      md.set("kv", "f16");
      modes.push_back(md);
    }
    r.set("modes", modes);
    r.set("chat_format", "inkling2");
    json::Value tc = json::Array{};
    tc.push_back(static_cast<std::int64_t>(control_id("<|end_message|>")));
    tc.push_back(static_cast<std::int64_t>(kEos));
    r.set("turn_close", tc);
    json::Value reasoning = json::Object{};
    reasoning.set("option", "reasoning_effort");
    json::Value values = json::Array{};
    for (const char* e : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) values.push_back(e);
    reasoning.set("values", values);
    reasoning.set("numeric", true);
    reasoning.set("default", "high");
    json::Value caps = json::Object{};
    caps.set("vision", true);
    caps.set("drafter", false);
    caps.set("structured_output", true);
    caps.set("rewind", false);
    caps.set("parked_sessions", false);
    caps.set("tool_calls", true);
    caps.set("reasoning", reasoning);
    r.set("capabilities", caps);
    json::Value layout = json::Object{};
    layout.set("layers", 24);
    layout.set("visits", 48);
    layout.set("experts", 256);
    layout.set("experts_used", 8);
    json::Value loop = json::Object{};
    loop.set("start", 6);
    loop.set("end", 18);
    loop.set("passes", 3);
    layout.set("loop", loop);
    r.set("layout", layout);
    json::Value image = json::Object{};
    image.set("max_tokens", 4096);
    image.set("patch", 20);
    image.set("merge", 2);
    image.set("pixels_per_token", 40);
    image.set("oversize", "rejected");
    image.set("resize", "pad");
    r.set("image", image);
  } else {
    r.set("embedding_dim", 1024);
  }
  return r;
}

void on_message(const Opts& o, const std::shared_ptr<ipc::Connection>& c, const json::Value& m) {
  if (g_hung.load()) return;
  const json::Value id = m.find("id") != nullptr ? m.at("id") : json::Value(nullptr);
  const std::string type = m.at("type").as_string();
  auto reply = [&](const std::string& t, const json::Value& fields) {
    auto r = ipc::make(t, id);
    for (const auto& [k, v] : fields.as_object()) r.set(k, v);
    c->send(r);
  };
  if (type == "hello") {
    std::lock_guard lk(g_mu);
    reply("hello", hello_fields(o));
  } else if (type == "ping") {
    auto r = ipc::make("pong", id);
    std::lock_guard lk(g_mu);
    r.set("state", g_active ? "busy" : "idle");
    r.set("queued", static_cast<std::int64_t>(g_queue.size()));
    r.set("active", g_active ? g_active->msg.at("id") : json::Value(nullptr));
    r.set("uptime_s", 0.0);
    c->send(r);
  } else if (type == "status") {
    std::lock_guard lk(g_mu);
    json::Value r = hello_fields(o);
    if (o.role == "llm") {
      r.set("global_kv", o.kv.empty() ? std::string("f16") : o.kv);
      r.set("ubatch", 1024);
      r.set("resident_tokens", static_cast<std::int64_t>(g_held.size()));
      json::Value plan = json::Object{};
      plan.set("mode", g_mode);
      plan.set("feasible", true);
      plan.set("head", "edge");
      r.set("plan", plan);
      r.set("last_load_s", 0.0);
    }
    reply("result", r);
  } else if (type == "sleep") {
    std::this_thread::sleep_for(std::chrono::milliseconds(m.at("ms").as_int()));
    c->send(ipc::make("result", id));
  } else if (type == "tokenize") {
    const json::Value* sp = m.find("special");
    json::Array ts;
    for (auto t : tokenize(m.at("text").as_string(), sp && sp->as_bool())) ts.emplace_back(static_cast<std::int64_t>(t));
    json::Value r = json::Object{};
    r.set("tokens", json::Value(std::move(ts)));
    reply("result", r);
  } else if (type == "detokenize") {
    std::vector<std::int32_t> ts;
    for (const auto& t : m.at("tokens").as_array()) ts.push_back(static_cast<std::int32_t>(t.as_int()));
    json::Value r = json::Object{};
    r.set("text", detokenize(ts));
    reply("result", r);
  } else if (type == "render") {
    try {
      const json::Value* e = m.find("reasoning_effort");
      const std::string text = render(m.at("messages"), e ? *e : json::Value());
      json::Array ts;
      for (auto t : tokenize(text, true)) ts.emplace_back(static_cast<std::int64_t>(t));
      json::Value r = json::Object{};
      r.set("text", text);
      r.set("tokens", json::Value(std::move(ts)));
      reply("result", r);
    } catch (const std::exception& ex) {
      c->send(ipc::error(id, "bad_request", ex.what()));
    }
  } else if (type == "cancel") {
    const auto& target = m.at("target");
    json::Value which = nullptr;
    std::lock_guard lk(g_mu);
    if (g_active && g_active->conn == c && json::dump(g_active->msg.at("id")) == json::dump(target)) {
      g_active->cancel = true;
      which = "active";
    } else {
      for (auto it = g_queue.begin(); it != g_queue.end(); ++it) {
        if ((*it)->conn == c && json::dump((*it)->msg.at("id")) == json::dump(target)) {
          auto d = ipc::make("done", target);
          d.set("stop_reason", "cancelled");
          d.set("output", json::Array{});
          d.set("text_tail", "");
          d.set("prompt_tokens", 0);
          d.set("reused_tokens", 0);
          d.set("timings", json::Object{});
          (*it)->conn->send(d);
          g_queue.erase(it);
          which = "queued";
          break;
        }
      }
    }
    auto r = ipc::make("result", id);
    r.set("cancelled", which);
    c->send(r);
  } else if (type == "shutdown") {
    c->send(ipc::make("result", id));
    g_stop = true;
    g_cv.notify_all();
    if (g_server != nullptr) g_server->stop();
  } else if ((type == "generate" || type == "set_mode") && o.role == "llm") {
    auto j = std::make_shared<Job>();
    j->conn = c;
    j->msg = m;
    std::lock_guard lk(g_mu);
    g_queue.push_back(j);
    g_cv.notify_one();
  } else if ((type == "embed" || type == "rerank") && o.role == "aux") {
    auto j = std::make_shared<Job>();
    j->conn = c;
    j->msg = m;
    std::lock_guard lk(g_mu);
    g_queue.push_back(j);
    g_cv.notify_one();
  } else {
    c->send(ipc::error(id, "unknown_op", "unknown op " + type));
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  Opts o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&] {
      if (i + 1 >= argc) std::exit(2);
      return std::string(argv[++i]);
    };
    if (a == "--role") o.role = next();
    else if (a == "--socket") o.socket = next();
    else if (a == "--load-ms") o.load_ms = std::stoi(next());
    else if (a == "--protocol") o.protocol = std::stoi(next());
    else if (a == "--exit-after-ms") o.exit_after_ms = std::stoi(next());
    else if (a == "--exit-code") o.exit_code = std::stoi(next());
    else if (a == "--fail-times") o.fail_times = std::stoi(next());
    else if (a == "--fail-code") o.fail_code = std::stoi(next());
    else if (a == "--state-file") o.state_file = next();
    else if (a == "--hang-after-ms") o.hang_after_ms = std::stoi(next());
    else if (a == "--token-ms") o.token_ms = std::stoi(next());
    else if (a == "--aux-ms") o.aux_ms = std::stoi(next());
    else if (a == "--mode") o.mode = next();
    else if (a == "--kv") o.kv = next();
    else if (a == "--max-ctx") o.max_ctx = std::stoll(next());
    else if (a == "--runs") o.runs = next();
    else if (a == "--shm") o.shm = next();
    else if (a == "--tier-b") o.tier_b = std::stoi(next());
    else if (a == "--args-file") o.args_file = next();
    else if (a == "--profile") o.profile = next();
    else if (a == "--model" || a == "--drafter" || a == "--mmproj") (void)next();
    else if (a == "--drafter-on" || a == "--no-drafter" || a == "--no-vision") {
    } else {
      std::cerr << "doli-fake-engine: unknown argument " << a << "\n";
      return 2;
    }
  }
  if (o.socket.empty()) return 2;
  if (!o.args_file.empty()) {
    std::ofstream f(o.args_file, std::ios::app);
    for (int i = 1; i < argc; ++i) f << (i > 1 ? " " : "") << argv[i];
    f << "\n";
  }
  g_mode = o.mode;
  g_max_ctx = o.max_ctx > 0 ? o.max_ctx : mode_ctx(o.mode);

  if (o.fail_times > 0 && !o.state_file.empty()) {
    int runs = 0;
    {
      std::ifstream f(o.state_file);
      f >> runs;
    }
    std::ofstream(o.state_file) << runs + 1;
    if (runs < o.fail_times) return o.fail_code;
  }

  // Block the termination signals; a thread turns them into a stop.
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGTERM);
  sigaddset(&set, SIGINT);
  pthread_sigmask(SIG_BLOCK, &set, nullptr);

  std::unique_ptr<ipc::Server> server;
  try {
    server = std::make_unique<ipc::Server>(
        o.socket, [&o](const auto& c, const auto& m) { on_message(o, c, m); },
        [](const std::shared_ptr<ipc::Connection>& c) {
          std::lock_guard lk(g_mu);
          if (g_active && g_active->conn == c) g_active->cancel = true;
        });
  } catch (const std::exception& e) {
    std::cerr << "doli-fake-engine: " << e.what() << "\n";
    return 5;
  }
  g_server = server.get();
  // Like the real engine: bound first, then "loading" (connections wait).
  std::this_thread::sleep_for(std::chrono::milliseconds(o.load_ms));
  if (o.role == "llm" && (!o.runs.empty() || !o.shm.empty())) {
    tel::Recorder::Options ro;
    ro.shm_name = o.shm;
    g_rec = std::make_unique<tel::Recorder>(ro);
  }

  std::thread sig([&] {
    int s = 0;
    sigwait(&set, &s);
    g_stop = true;
    g_cv.notify_all();
    server->stop();
  });
  sig.detach();

  if (o.exit_after_ms >= 0) {
    std::thread([&o] {
      std::this_thread::sleep_for(std::chrono::milliseconds(o.exit_after_ms));
      std::_Exit(o.exit_code);
    }).detach();
  }
  if (o.hang_after_ms >= 0) {
    std::thread([&o] {
      std::this_thread::sleep_for(std::chrono::milliseconds(o.hang_after_ms));
      g_hung = true;
    }).detach();
  }

  std::thread w([&o] { worker(o); });
  std::cerr << "doli-fake-engine: listening on " << o.socket << "\n";
  server->run();
  g_stop = true;
  g_cv.notify_all();
  w.join();
  return 0;
}
