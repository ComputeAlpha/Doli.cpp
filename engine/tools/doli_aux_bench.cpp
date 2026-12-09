// doli-aux-bench: latency of the aux role (Qwen3 embedding and reranker on the CPU).
//
//   query     one query embedding (instruction prefix, ~30 tokens)
//   ingest    --chunks document chunks of --chunk-tokens tokens each
//   rerank    one query against --candidates chunks
//
// Chunks are cut from docs/doli_spec.md. Prints wall times; --json writes them.
//
// Usage:
//   doli-aux-bench [--embed FILE] [--rerank FILE] [--threads N] [--chunks 32]
//                  [--chunk-tokens 512] [--candidates 30] [--repeat 3] [--json FILE]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common/build_info.h"
#include "common/json_writer.h"
#include "graph/qwen3/qwen3.h"

namespace fs = std::filesystem;
namespace q3 = doli::graph::qwen3;

namespace {

struct Args {
  fs::path embed, rerank;
  int threads = 0;
  int chunks = 32;
  int chunk_tokens = 512;
  int candidates = 30;
  int repeat = 3;
  fs::path json;
};

fs::path model_dir() {
  if (const char* d = std::getenv("DOLI_MODEL_DIR")) return d;
  const char* home = std::getenv("HOME");
  return fs::path(home ? home : "/") / "models";
}

Args parse(int argc, char** argv) {
  Args a;
  a.embed = model_dir() / "qwen3" / "Qwen3-Embedding-0.6B-Q8_0.gguf";
  a.rerank = model_dir() / "qwen3" / "qwen3-reranker-0.6b-q8_0.gguf";
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "--embed") a.embed = val();
    else if (k == "--rerank") a.rerank = val();
    else if (k == "--threads") a.threads = std::stoi(val());
    else if (k == "--chunks") a.chunks = std::stoi(val());
    else if (k == "--chunk-tokens") a.chunk_tokens = std::stoi(val());
    else if (k == "--candidates") a.candidates = std::stoi(val());
    else if (k == "--repeat") a.repeat = std::stoi(val());
    else if (k == "--json") a.json = val();
    else throw std::runtime_error("unknown argument " + k);
  }
  return a;
}

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Best of `repeat` runs, in seconds.
template <typename F>
double best(int repeat, F&& f) {
  double b = 1e30;
  for (int i = 0; i < repeat; ++i) {
    const double t0 = now();
    f();
    b = std::min(b, now() - t0);
  }
  return b;
}

}  // namespace

int main(int argc, char** argv) try {
  const Args args = parse(argc, argv);
  std::cerr << "doli-aux-bench " << doli::build_info().version << " ("
            << doli::build_info().git_revision << ")\n";
  q3::Options opt;
  opt.n_threads = args.threads;

  double t0 = now();
  auto embed = q3::Model::load(args.embed, opt);
  const double embed_load = now() - t0;
  t0 = now();
  auto rerank = q3::Model::load(args.rerank, opt);
  const double rerank_load = now() - t0;
  std::printf("load      embed %.2f s, rerank %.2f s\n", embed_load, rerank_load);

  // Chunks of the spec, args.chunk_tokens tokens each (decoded back to text).
  std::ifstream in(fs::path(DOLI_SOURCE_DIR) / "docs/doli_spec.md");
  std::stringstream ss;
  ss << in.rdbuf();
  const auto all = embed->tokenizer().encode(ss.str(), false);
  std::vector<std::string> chunks;
  for (std::size_t i = 0; chunks.size() < static_cast<std::size_t>(std::max(args.chunks, args.candidates));
       i += static_cast<std::size_t>(args.chunk_tokens)) {
    if (i + static_cast<std::size_t>(args.chunk_tokens) > all.size()) i = 0;
    const std::span<const std::int32_t> part(all.data() + i, static_cast<std::size_t>(args.chunk_tokens));
    chunks.push_back(embed->tokenizer().decode(part));
  }
  const std::string query =
      "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
      "Query: How large is the KV cache at 64K context?";

  const double q_s = best(args.repeat, [&] { embed->embed(std::span(&query, 1)); });
  const std::vector<std::string> ingest(chunks.begin(), chunks.begin() + args.chunks);
  std::int64_t ingest_tokens = 0;
  for (const auto& c : ingest) ingest_tokens += static_cast<std::int64_t>(embed->embed_tokens(c).size());
  const double ingest_s = best(args.repeat, [&] { embed->embed(ingest); });
  const std::vector<std::string> cand(chunks.begin(), chunks.begin() + args.candidates);
  std::int64_t rerank_tokens = 0;
  for (const auto& c : cand) {
    rerank_tokens += static_cast<std::int64_t>(rerank->rerank_tokens("How large is the KV cache?", c).size());
  }
  const double rerank_s = best(args.repeat, [&] { rerank->rerank("How large is the KV cache?", cand); });

  std::printf("query     %.1f ms\n", q_s * 1e3);
  std::printf("ingest    %d chunks, %lld tokens: %.2f s (%.0f tok/s)\n", args.chunks,
              static_cast<long long>(ingest_tokens), ingest_s, static_cast<double>(ingest_tokens) / ingest_s);
  std::printf("rerank    %d candidates, %lld tokens: %.2f s (%.0f tok/s)\n", args.candidates,
              static_cast<long long>(rerank_tokens), rerank_s, static_cast<double>(rerank_tokens) / rerank_s);

  if (!args.json.empty()) {
    doli::JsonWriter w;
    w.begin_object();
    w.key("embed_load_s").value(embed_load);
    w.key("rerank_load_s").value(rerank_load);
    w.key("query_ms").value(q_s * 1e3);
    w.key("ingest_chunks").value(args.chunks);
    w.key("ingest_tokens").value(ingest_tokens);
    w.key("ingest_s").value(ingest_s);
    w.key("rerank_candidates").value(args.candidates);
    w.key("rerank_tokens").value(rerank_tokens);
    w.key("rerank_s").value(rerank_s);
    w.end_object();
    std::ofstream(args.json) << w.str() << "\n";
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "doli-aux-bench: " << e.what() << "\n";
  return 1;
}
