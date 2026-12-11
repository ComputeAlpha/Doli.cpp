#pragma once
// Markdown and MDX documents for retrieval (spec 7.4, ingest steps 1-2).
//
// Line numbers are always those of the uploaded file: what is stripped
// (front matter, MDX import/export lines and JSX tag lines) is blanked, not
// removed. Blocks come from cmark-gfm's core parser. GFM tables are found
// by this file (Ubuntu packages the GFM extensions separately), before
// cmark sees the text: a header row, a delimiter row with the same number
// of cells, then rows up to a blank line, outside fenced code.

#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server::rag {

enum class BlockKind { kHeading, kParagraph, kCode, kTable, kList, kQuote, kHtml, kBreak, kOther };
const char* to_string(BlockKind k);

struct Block {
  BlockKind kind = BlockKind::kOther;
  int line_start = 0, line_end = 0;  // 1-based, inclusive
  int level = 0;                     // headings
  std::string heading;               // heading text
  int table = -1;                    // index into Document::tables
};

struct Heading {
  int level = 0;
  std::string title;
  int line = 0, section_end = 0;  // the section runs to the line before the next heading of the same or a higher level
};

struct MdTable {
  int line_start = 0, line_end = 0;
  std::vector<std::string> heading_path;
  std::vector<std::string> header;
  std::vector<std::vector<std::string>> rows;  // as many cells as the header
};

struct Document {
  std::vector<std::string> lines;  // cleaned text, one entry per line of the file
  json::Value front_matter = json::Object{};
  std::string title;
  std::vector<Block> blocks;  // in order, top-level
  std::vector<Heading> outline;
  std::vector<MdTable> tables;
  int line_count() const { return static_cast<int>(lines.size()); }
  // Lines a..b (1-based, inclusive) joined with '\n'.
  std::string text(int a, int b) const;
};

// `path` gives the title fallback (file stem). MDX when `mdx`.
Document parse_document(const std::string& text, bool mdx, const std::string& path);

// The pieces, for tests.
// Front matter: `---` on the first line to the next `---` or `...`; simple
// YAML (key: value, quoted strings, numbers, booleans, [a, b] and "- item"
// lists). Returns the last line of the block (0 when there is none).
int parse_front_matter(const std::vector<std::string>& lines, json::Value& out);
// Blanks MDX import/export lines, JSX tag lines and {expression} lines
// outside fenced code; prose between tags stays.
void strip_mdx(std::vector<std::string>& lines);
// Splits a table row into cells (escaped \| and `code spans` respected).
std::vector<std::string> table_cells(const std::string& line);
// Lines (1-based) of the GFM tables outside fenced code.
std::vector<std::pair<int, int>> find_tables(const std::vector<std::string>& lines);

// Outline as JSON: [{level, title, line, section_end}]
json::Value outline_json(const std::vector<Heading>& o);

}  // namespace doli::server::rag
