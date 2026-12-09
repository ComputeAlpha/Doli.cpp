#pragma once
// Chunking (spec 7.4, ingest step 3): by heading section, with a token cap
// and an overlap. A chunk never spans two sections. Blocks are kept whole
// when they fit; a block over the cap (long code, a big table, a long
// list) is split at line boundaries, and a continuation of a table or a
// code fence starts with the table's header rows or the fence's opening
// line, so it still reads as what it is. The overlap carries the last
// whole units (blocks or lines) of the previous chunk of the same section
// that fit in it. Sections with only a heading make no chunk.

#include <functional>
#include <string>
#include <vector>

#include "rag/markdown.h"

namespace doli::server::rag {

struct ChunkOptions {
  int max_tokens = 512;
  int overlap = 64;
};

struct Chunk {
  int ordinal = 0;
  int line_start = 0, line_end = 0;
  std::vector<std::string> heading_path;
  std::string text;
  int tokens = 0;
};

// Token count of a text (the embedding model's tokenizer).
using CountTokens = std::function<int(const std::string&)>;

std::vector<Chunk> chunk_document(const Document& d, const CountTokens& count, const ChunkOptions& o);

// What is embedded and reranked: "<title> > <heading path>" on the first
// line, a blank line, then the text.
std::string context_line(const std::string& title, const std::vector<std::string>& heading_path);
std::string embedding_text(const std::string& title, const Chunk& c);

}  // namespace doli::server::rag
