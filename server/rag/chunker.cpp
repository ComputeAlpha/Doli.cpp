#include "rag/chunker.h"

#include <algorithm>
#include <cctype>

namespace doli::server::rag {

namespace {

struct Unit {
  int a = 0, b = 0;  // lines
  int tokens = 0;
  std::string text;      // the unit's text
  std::string prefix;    // added when the unit starts a chunk (table header, fence line)
  int prefix_tokens = 0;
  bool heading = false;
};

bool blank_text(const std::string& s) {
  return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
}

// Splits a long line into pieces of about `cap` tokens, at spaces where possible.
std::vector<std::string> split_line(const std::string& line, int tokens, int cap) {
  std::vector<std::string> out;
  const std::size_t per = std::max<std::size_t>(16, line.size() * static_cast<std::size_t>(cap) * 9 /
                                                       (static_cast<std::size_t>(std::max(tokens, 1)) * 10));
  std::size_t a = 0;
  while (a < line.size()) {
    std::size_t b = std::min(line.size(), a + per);
    if (b < line.size()) {
      const auto sp = line.rfind(' ', b);
      if (sp != std::string::npos && sp > a + per / 2) b = sp + 1;
      // Never inside a UTF-8 sequence.
      while (b < line.size() && b > a && (static_cast<unsigned char>(line[b]) & 0xC0) == 0x80) --b;
    }
    out.push_back(line.substr(a, b - a));
    a = b;
  }
  return out;
}

}  // namespace

std::string context_line(const std::string& title, const std::vector<std::string>& heading_path) {
  std::string s = title;
  for (const auto& h : heading_path) {
    if (h.empty() || h == title) continue;
    s += s.empty() ? "" : " > ";
    s += h;
  }
  return s;
}

std::string embedding_text(const std::string& title, const Chunk& c) {
  const std::string ctx = context_line(title, c.heading_path);
  return ctx.empty() ? c.text : ctx + "\n\n" + c.text;
}

std::vector<Chunk> chunk_document(const Document& d, const CountTokens& count, const ChunkOptions& o) {
  const int cap = std::max(o.max_tokens, 16);
  std::vector<Chunk> out;

  // Sections: [first block, end block) with their heading path.
  struct Section {
    std::size_t first = 0, end = 0;
    std::vector<std::string> path;
  };
  std::vector<Section> sections;
  {
    std::vector<std::pair<int, std::string>> stack;
    Section cur;
    for (std::size_t i = 0; i < d.blocks.size(); ++i) {
      const Block& b = d.blocks[i];
      if (b.kind == BlockKind::kHeading) {
        cur.end = i;
        if (cur.end > cur.first) sections.push_back(cur);
        while (!stack.empty() && stack.back().first >= b.level) stack.pop_back();
        stack.emplace_back(b.level, b.heading);
        cur = Section{};
        cur.first = i;
        for (const auto& s : stack) cur.path.push_back(s.second);
      }
    }
    cur.end = d.blocks.size();
    if (cur.end > cur.first) sections.push_back(cur);
  }

  for (const auto& sec : sections) {
    // Units of the section.
    std::vector<Unit> units;
    for (std::size_t i = sec.first; i < sec.end; ++i) {
      const Block& b = d.blocks[i];
      Unit whole;
      whole.a = b.line_start;
      whole.b = b.line_end;
      whole.text = d.text(b.line_start, b.line_end);
      if (blank_text(whole.text)) continue;
      whole.tokens = count(whole.text);
      whole.heading = b.kind == BlockKind::kHeading;
      if (whole.tokens <= cap) {
        units.push_back(std::move(whole));
        continue;
      }
      // Too long: lines. Tables repeat their header rows, code its fence.
      std::string prefix;
      const int body_from = b.line_start;  // a table's header rows are units too
      if (b.kind == BlockKind::kTable && b.line_end >= b.line_start + 1) {
        prefix = d.text(b.line_start, b.line_start + 1);
      } else if (b.kind == BlockKind::kCode) {
        const std::string first = d.lines[static_cast<std::size_t>(b.line_start - 1)];
        const std::string t = first.substr(first.find_first_not_of(' ') == std::string::npos ? 0 : first.find_first_not_of(' '));
        if (t.rfind("```", 0) == 0 || t.rfind("~~~", 0) == 0) prefix = first;
      }
      const int prefix_tokens = prefix.empty() ? 0 : count(prefix);
      for (int ln = body_from; ln <= b.line_end; ++ln) {
        const std::string& line = d.lines[static_cast<std::size_t>(ln - 1)];
        if (blank_text(line)) continue;
        Unit u;
        u.a = u.b = ln;
        u.text = line;
        u.tokens = count(line);
        const bool header_rows = b.kind == BlockKind::kTable && ln <= b.line_start + 1;
        const bool fence_line = b.kind == BlockKind::kCode && ln == b.line_start;
        if (!header_rows && !fence_line && !prefix.empty() && prefix_tokens + u.tokens <= cap) {
          u.prefix = prefix;
          u.prefix_tokens = prefix_tokens;
        }
        if (u.tokens <= cap) {
          units.push_back(std::move(u));
          continue;
        }
        for (auto& piece : split_line(line, u.tokens, cap)) {
          Unit p;
          p.a = p.b = ln;
          p.text = std::move(piece);
          p.tokens = std::min(count(p.text), cap);
          units.push_back(std::move(p));
        }
      }
    }

    // Packing.
    std::vector<Unit> cur;
    int cur_tokens = 0;
    std::vector<Unit> last;  // the previous chunk's units
    auto flush = [&] {
      if (cur.empty()) return;
      const bool only_heading = std::all_of(cur.begin(), cur.end(), [](const Unit& u) { return u.heading; });
      if (!only_heading) {
        Chunk c;
        c.ordinal = static_cast<int>(out.size());
        c.heading_path = sec.path;
        c.line_start = cur.front().a;
        c.line_end = cur.back().b;
        c.tokens = cur_tokens;
        if (!cur.front().prefix.empty()) c.text = cur.front().prefix + "\n";  // counted in cur_tokens
        for (std::size_t k = 0; k < cur.size(); ++k) {
          if (k > 0) c.text += cur[k].a > cur[k - 1].b + 1 ? "\n\n" : cur[k].a == cur[k - 1].b ? "" : "\n";
          c.text += cur[k].text;
        }
        out.push_back(std::move(c));
      }
      last = std::move(cur);
      cur.clear();
      cur_tokens = 0;
    };
    for (auto& u : units) {
      const int need = u.tokens;
      if (!cur.empty() && cur_tokens + need > cap) {
        flush();
        // Overlap: whole trailing units of the chunk just made. A table or
        // code continuation starts with its header instead.
        if (u.prefix.empty()) {
          const int room = std::min(o.overlap, cap - need);
          int took = 0;
          std::size_t from = last.size();
          while (from > 0 && took + last[from - 1].tokens <= room) {
            took += last[from - 1].tokens;
            --from;
          }
          for (std::size_t k = from; k < last.size(); ++k) {
            Unit ov = last[k];
            ov.prefix.clear();
            ov.prefix_tokens = 0;
            cur_tokens += ov.tokens;
            cur.push_back(std::move(ov));
          }
        }
      } else if (!cur.empty()) {
        u.prefix.clear();  // not at the start of a chunk
        u.prefix_tokens = 0;
      }
      if (cur.empty()) cur_tokens += u.prefix_tokens;  // a continuation's header
      cur_tokens += u.tokens;
      cur.push_back(u);
    }
    flush();
  }
  return out;
}

}  // namespace doli::server::rag
