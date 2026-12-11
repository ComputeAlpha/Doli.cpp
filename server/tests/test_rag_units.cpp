// Retrieval pieces without a database or engine (M2.3): Markdown and MDX
// parsing, front matter, tables, chunking, fusion, citation ids, paths.

#include <gtest/gtest.h>

#include <sstream>

#include <fstream>

#include <filesystem>

#include <map>

#include "rag/chunker.h"
#include "rag/ingest.h"
#include "rag/markdown.h"
#include "rag/retrieval.h"

namespace doli::server::rag {
namespace {

// One token per word (whitespace separated), like a crude tokenizer.
int words(const std::string& s) {
  int n = 0;
  bool in = false;
  for (char c : s) {
    const bool sp = c == ' ' || c == '\n' || c == '\t';
    if (!sp && !in) ++n;
    in = !sp;
  }
  return n;
}

TEST(Markdown, FrontMatterIsParsedAndBlankedKeepingLineNumbers) {
  const std::string text =
      "---\n"
      "title: \"Install guide\"\n"
      "tags: [setup, linux]\n"
      "order: 3\n"
      "draft: false\n"
      "authors:\n"
      "  - Ann\n"
      "  - 'Bo''s'\n"
      "---\n"
      "# Install\n"
      "Text.\n";
  const auto d = parse_document(text, false, "docs/install.md");
  EXPECT_EQ(d.title, "Install guide");
  EXPECT_EQ(d.front_matter.at("tags").at(1).as_string(), "linux");
  EXPECT_EQ(d.front_matter.at("order").as_int(), 3);
  EXPECT_FALSE(d.front_matter.at("draft").as_bool());
  ASSERT_EQ(d.front_matter.at("authors").size(), 2u);
  EXPECT_EQ(d.front_matter.at("authors").at(1).as_string(), "Bo's");
  ASSERT_EQ(d.line_count(), 11);
  EXPECT_EQ(d.lines[0], "");  // blanked
  ASSERT_EQ(d.outline.size(), 1u);
  EXPECT_EQ(d.outline[0].line, 10);  // the file's own line number
  EXPECT_EQ(d.outline[0].section_end, 11);
}

TEST(Markdown, TitleFallsBackToTheFirstH1ThenTheFileName) {
  EXPECT_EQ(parse_document("intro\n\n# Real title\n", false, "a/b.md").title, "Real title");
  EXPECT_EQ(parse_document("## only h2\n", false, "a/notes.v2.md").title, "notes.v2");
}

TEST(Markdown, BlocksHeadingsAndOutline) {
  const std::string text =
      "# A\n"           // 1
      "\n"              // 2
      "para one\n"      // 3
      "still one\n"     // 4
      "\n"              // 5
      "## B\n"          // 6
      "```cpp\n"        // 7
      "int x;\n"        // 8
      "\n"              // 9
      "# not a head\n"  // 10
      "```\n"           // 11
      "- item\n"        // 12
      "- item 2\n"      // 13
      "\n"              // 14
      "Setext\n"        // 15
      "======\n";       // 16
  const auto d = parse_document(text, false, "x.md");
  std::vector<std::string> kinds;
  for (const auto& b : d.blocks) kinds.push_back(std::string(to_string(b.kind)) + ":" + std::to_string(b.line_start) + "-" + std::to_string(b.line_end));
  EXPECT_EQ(kinds, (std::vector<std::string>{"heading:1-1", "paragraph:3-4", "heading:6-6", "code:7-11", "list:12-13",
                                             "heading:15-16"}));
  ASSERT_EQ(d.outline.size(), 3u);
  EXPECT_EQ(d.outline[1].title, "B");
  EXPECT_EQ(d.outline[1].section_end, 14);
  EXPECT_EQ(d.outline[0].section_end, 14);  // the setext H1 ends A's section
  EXPECT_EQ(d.outline[2].title, "Setext");
}

TEST(Markdown, TablesAreFoundOutsideFencesWithCells) {
  const std::string text =
      "# Prices\n"                     // 1
      "\n"                             // 2
      "| Item | Price \\| EUR | `a|b` |\n"  // 3
      "|:-----|------:|---|\n"         // 4
      "| **Tea** | 3.5 | x |\n"        // 5
      "| Cake | 4 |\n"                 // 6 (short row)
      "\n"                             // 7
      "```\n"                          // 8
      "| a | b |\n"                    // 9
      "|---|---|\n"                    // 10
      "```\n"                          // 11
      "not | a table\n";               // 12
  const auto d = parse_document(text, false, "p.md");
  ASSERT_EQ(d.tables.size(), 1u);
  const auto& t = d.tables[0];
  EXPECT_EQ(t.line_start, 3);
  EXPECT_EQ(t.line_end, 6);
  EXPECT_EQ(t.heading_path, std::vector<std::string>{"Prices"});
  EXPECT_EQ(t.header, (std::vector<std::string>{"Item", "Price | EUR", "a|b"}));
  ASSERT_EQ(t.rows.size(), 2u);
  EXPECT_EQ(t.rows[0][0], "Tea");
  EXPECT_EQ(t.rows[1], (std::vector<std::string>{"Cake", "4", ""}));
  bool table_block = false;
  for (const auto& b : d.blocks) table_block |= b.kind == BlockKind::kTable && b.line_start == 3 && b.line_end == 6;
  EXPECT_TRUE(table_block);
}

TEST(Markdown, MdxImportsAndJsxTagsAreBlankedProseStays) {
  const std::string text =
      "import Tabs from '@theme/Tabs';\n"  // 1
      "export const x = 1;\n"              // 2
      "\n"                                 // 3
      "# Title\n"                          // 4
      "<Tabs>\n"                           // 5
      "  <TabItem\n"                       // 6
      "     value=\"a\">\n"                // 7
      "Prose inside.\n"                    // 8
      "  </TabItem>\n"                     // 9
      "</Tabs>\n"                          // 10
      "<Note>Inline note</Note>\n"         // 11
      "{/* a comment */}\n"                // 12
      "<div>html stays</div>\n"            // 13
      "```jsx\n"                           // 14
      "import React from 'react';\n"       // 15
      "<Tabs/>\n"                          // 16
      "```\n";                             // 17
  const auto d = parse_document(text, true, "a.mdx");
  ASSERT_EQ(d.line_count(), 17);
  for (int i : {1, 2, 5, 6, 7, 9, 10, 12}) EXPECT_EQ(d.lines[static_cast<std::size_t>(i - 1)], "") << "line " << i;
  EXPECT_EQ(d.lines[7], "Prose inside.");
  EXPECT_EQ(d.lines[10], "Inline note");
  EXPECT_EQ(d.lines[12], "<div>html stays</div>");
  EXPECT_EQ(d.lines[14], "import React from 'react';");  // fenced code is kept
  EXPECT_EQ(d.lines[15], "<Tabs/>");
  EXPECT_EQ(d.title, "Title");
}

TEST(Chunker, SectionsHeadingPathsAndCap) {
  std::string text = "# Guide\n\nIntro words here.\n\n## Install\n\n";
  for (int i = 0; i < 30; ++i) text += "Paragraph " + std::to_string(i) + " has exactly six words.\n\n";
  text += "## Empty\n### Deep\n\nDeep text.\n";
  const auto d = parse_document(text, false, "g.md");
  ChunkOptions o;
  o.max_tokens = 40;
  o.overlap = 12;
  const auto chunks = chunk_document(d, words, o);
  ASSERT_GE(chunks.size(), 6u);
  EXPECT_EQ(chunks[0].heading_path, std::vector<std::string>{"Guide"});
  EXPECT_EQ(chunks[0].text, "# Guide\n\nIntro words here.");
  EXPECT_EQ(chunks[0].line_start, 1);
  EXPECT_EQ(chunks[0].line_end, 3);
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    EXPECT_EQ(chunks[i].ordinal, static_cast<int>(i));
    EXPECT_LE(chunks[i].tokens, o.max_tokens) << chunks[i].text;
    EXPECT_EQ(chunks[i].tokens, words(chunks[i].text)) << chunks[i].text;
    EXPECT_EQ(chunks[i].text, d.text(chunks[i].line_start, chunks[i].line_end));  // the file's own lines
  }
  // Install chunks overlap by whole paragraphs (6 words each fit in 12).
  const auto& c1 = chunks[1];
  const auto& c2 = chunks[2];
  EXPECT_EQ(c1.heading_path, (std::vector<std::string>{"Guide", "Install"}));
  EXPECT_LT(c2.line_start, c1.line_end);  // overlap
  EXPECT_NE(c2.text.find("Paragraph"), std::string::npos);
  // "## Empty" alone makes no chunk; "### Deep" is under it.
  const auto& last = chunks.back();
  EXPECT_EQ(last.heading_path, (std::vector<std::string>{"Guide", "Empty", "Deep"}));
  EXPECT_EQ(last.text, "### Deep\n\nDeep text.");
  for (const auto& c : chunks) EXPECT_NE(c.text, "## Empty");
}

TEST(Chunker, LongTableAndCodeContinueWithTheirHeader) {
  std::string text = "# T\n\n| name | value |\n|---|---|\n";
  for (int i = 0; i < 40; ++i) text += "| row" + std::to_string(i) + " | " + std::to_string(i) + " |\n";
  text += "\n```python\n";
  for (int i = 0; i < 40; ++i) text += "x" + std::to_string(i) + " = " + std::to_string(i) + "\n";
  text += "```\n";
  const auto d = parse_document(text, false, "t.md");
  ChunkOptions o;
  o.max_tokens = 50;
  o.overlap = 0;
  const auto chunks = chunk_document(d, words, o);
  int table_cont = 0, code_cont = 0;
  for (const auto& c : chunks) {
    EXPECT_LE(c.tokens, o.max_tokens) << c.text;
    if (c.text.rfind("| name | value |\n|---|---|\n| row", 0) == 0 && c.text.find("| row0 |") == std::string::npos)
      ++table_cont;
    if (c.text.rfind("```python\nx", 0) == 0 && c.text.find("x0 = 0") == std::string::npos) ++code_cont;
  }
  EXPECT_GE(table_cont, 2);
  EXPECT_GE(code_cont, 1);
  // Line ranges stay those of the file.
  for (const auto& c : chunks) {
    EXPECT_GE(c.line_start, 1);
    EXPECT_LE(c.line_end, d.line_count());
    EXPECT_LE(c.line_start, c.line_end);
  }
}

TEST(Chunker, AVeryLongLineIsSplitAndSmallBlocksStayWhole) {
  std::string longline;
  for (int i = 0; i < 300; ++i) longline += "w" + std::to_string(i) + " ";
  const auto d = parse_document("# H\n\n" + longline + "\n\nshort tail\n", false, "l.md");
  ChunkOptions o;
  o.max_tokens = 64;
  o.overlap = 0;
  const auto chunks = chunk_document(d, words, o);
  ASSERT_GE(chunks.size(), 5u);
  std::string joined;
  for (const auto& c : chunks) {
    EXPECT_LE(c.tokens, 64);
    joined += c.text;
  }
  EXPECT_NE(joined.find("w299"), std::string::npos);
  EXPECT_NE(chunks.back().text.find("short tail"), std::string::npos);
}

TEST(Chunker, EmbeddingTextHasTheContextLine) {
  Chunk c;
  c.heading_path = {"Install guide", "Linux"};
  c.text = "apt install doli";
  EXPECT_EQ(embedding_text("Install guide", c), "Install guide > Linux\n\napt install doli");
  EXPECT_EQ(context_line("", {}), "");
}

TEST(Retrieval, ReciprocalRankFusion) {
  const auto f = rrf({{1, 2, 3}, {3, 4}}, 60);
  ASSERT_EQ(f.size(), 4u);
  EXPECT_EQ(f[0].first, 3);  // in both lists
  EXPECT_NEAR(f[0].second, 1.0 / 63 + 1.0 / 61, 1e-12);
  EXPECT_EQ(f[1].first, 1);
  EXPECT_EQ(f[2].first, 2);  // ties with 4 (both 1/62): first appearance wins
  EXPECT_EQ(f[3].first, 4);
}

TEST(Retrieval, CitedIds) {
  EXPECT_EQ(cited_ids("See [3:12] and [4:2, 3:12; 5:0]. Not [a:b], [3], [1:2:3] or [x]."),
            (std::vector<std::string>{"3:12", "4:2", "5:0"}));
  EXPECT_TRUE(cited_ids("no brackets").empty());
}

TEST(Retrieval, FormatPassagesFitsTheBudget) {
  SearchResult r;
  r.query = "how to install";
  for (int i = 0; i < 4; ++i) {
    Passage p;
    p.document_id = 7;
    p.ordinal = i;
    p.path = "docs/install.md";
    p.heading_path = {"Install", "Linux"};
    p.line_start = 10 * i + 1;
    p.line_end = 10 * i + 9;
    p.text = std::string(400, 'a' + static_cast<char>(i));
    p.tokens = 100;
    p.score = 0.9 - 0.1 * i;
    r.passages.push_back(p);
  }
  std::vector<Passage> used;
  const auto s = format_passages(r, 260, &used, false);
  ASSERT_EQ(used.size(), 2u);  // 124 + 124 fit in 260; the third does not
  EXPECT_NE(s.find("[7:0] docs/install.md \xE2\x80\x94 Install > Linux (lines 1-9; relevance 0.90)"), std::string::npos) << s;
  EXPECT_NE(s.find("2 more passages did not fit"), std::string::npos);
  EXPECT_EQ(s.find("[7:2]"), std::string::npos);

  SearchResult none;
  none.query = "q";
  none.best_score = 0.02;
  none.candidates.resize(3);
  const auto n = format_passages(none, 1000, &used, true);
  EXPECT_TRUE(used.empty());
  EXPECT_NE(n.find("3 candidates; best relevance 0.02"), std::string::npos) << n;
  EXPECT_NE(n.find("web_search"), std::string::npos);
}

TEST(Ingest, PathsAndKinds) {
  EXPECT_EQ(clean_path("./docs\\guide//a.md"), "docs/guide/a.md");
  EXPECT_EQ(clean_path("/abs/a.md"), "abs/a.md");
  EXPECT_EQ(clean_path("../a.md"), "");
  EXPECT_EQ(clean_path("a/../b.md"), "");
  EXPECT_EQ(clean_path(""), "");
  EXPECT_EQ(document_kind("A.MD"), "md");
  EXPECT_EQ(document_kind("x.markdown"), "md");
  EXPECT_EQ(document_kind("x.mdx"), "mdx");
  EXPECT_EQ(document_kind("x.txt"), "");
}

TEST(RagUnits, FollowUpQueryCarriesThePreviousQuestion) {
  EXPECT_EQ(rag::follow_up_query("Which suppliers do we use?", "Which delivers slowest?", 12),
            "Which suppliers do we use?\nWhich delivers slowest?");
  // A message that stands on its own (more than max_words words) is searched alone.
  const std::string full = "How long does the warranty on refurbished bikes last and what does it exclude exactly?";
  EXPECT_EQ(rag::follow_up_query("Which suppliers do we use?", full, 12), full);
  EXPECT_EQ(rag::follow_up_query("", "and Sundays?", 12), "and Sundays?");
  EXPECT_EQ(rag::follow_up_query("previous", "and Sundays?", 0), "and Sundays?");
  // The previous message is clipped at a word boundary.
  const auto q = rag::follow_up_query(std::string(300, 'a') + " " + std::string(300, 'b'), "why?", 12);
  EXPECT_EQ(q, std::string(300, 'a') + "\nwhy?");
}

TEST(Markdown, TableInsideAListItemIsItsOwnBlock) {
  const std::string text =
      "# Wire\n\n1. First step.\n2. `done` with these fields:\n\n   | Field | Meaning |\n   |---|---|\n"
      "   | a | one |\n   | b | two |\n\nAfter the table.\n";
  const auto d = parse_document(text, false, "w.md");
  ASSERT_EQ(d.tables.size(), 1u);
  // No two blocks overlap, and they are in line order.
  for (std::size_t k = 1; k < d.blocks.size(); ++k)
    EXPECT_GT(d.blocks[k].line_start, d.blocks[k - 1].line_end) << k;
  ChunkOptions o;
  o.max_tokens = 512;
  const auto chunks = chunk_document(d, words, o);
  std::string all;
  for (const auto& c : chunks) all += c.text + "\n";
  EXPECT_EQ(all.find("| a | one |"), all.rfind("| a | one |"));  // the table once
  EXPECT_NE(all.find("2. `done` with these fields:"), std::string::npos);
}

// Every Markdown file of this repository chunks into valid line ranges
// (the chunks table checks line_end >= line_start), at several caps.
TEST(Chunker, RepositoryDocsGiveValidRanges) {
  namespace fs = std::filesystem;
  int files = 0;
  for (const char* dir : {"docs", "deploy", "eval"}) {
    for (const auto& e : fs::recursive_directory_iterator(fs::path(DOLI_SOURCE_DIR) / dir)) {
      const auto ext = e.path().extension();
      if (ext != ".md" && ext != ".mdx") continue;
      std::ifstream f(e.path());
      std::stringstream ss;
      ss << f.rdbuf();
      const auto d = parse_document(ss.str(), ext == ".mdx", e.path().filename().string());
      ++files;
      for (int cap : {512, 128, 48}) {
        ChunkOptions o;
        o.max_tokens = cap;
        o.overlap = cap / 8;
        for (const auto& c : chunk_document(d, words, o)) {
          ASSERT_GE(c.line_start, 1) << e.path() << " cap " << cap << ": " << c.text.substr(0, 200);
          ASSERT_GE(c.line_end, c.line_start) << e.path() << " cap " << cap << ": " << c.text.substr(0, 200);
          ASSERT_LE(c.line_end, static_cast<int>(d.lines.size())) << e.path();
        }
      }
    }
  }
  EXPECT_GE(files, 25);
}

}  // namespace
}  // namespace doli::server::rag
