#include "rag/markdown.h"

#include <cmark-gfm.h>

#include <algorithm>
#include <cctype>
#include <memory>

namespace doli::server::rag {

namespace {

std::string trim(const std::string& s) {
  std::size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

bool blank(const std::string& s) {
  return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
}

// Up to three spaces of indentation, then the rest.
bool indent_ok(const std::string& s, std::size_t& at) {
  at = 0;
  while (at < s.size() && s[at] == ' ') ++at;
  return at <= 3;
}

// Fence tracking: returns true when the line opens or closes a fence.
struct Fences {
  char ch = 0;
  std::size_t len = 0;
  bool inside() const { return ch != 0; }
  bool step(const std::string& line) {
    std::size_t at = 0;
    if (!indent_ok(line, at) || at >= line.size()) return false;
    const char c = line[at];
    if (c != '`' && c != '~') return false;
    std::size_t n = 0;
    while (at + n < line.size() && line[at + n] == c) ++n;
    if (n < 3) return false;
    if (!inside()) {
      if (c == '`' && line.find('`', at + n) != std::string::npos) return false;  // `` ```a`b `` is not a fence
      ch = c;
      len = n;
      return true;
    }
    if (c == ch && n >= len && blank(line.substr(at + n))) {
      ch = 0;
      len = 0;
      return true;
    }
    return false;
  }
};

json::Value yaml_scalar(std::string v) {
  v = trim(v);
  if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
    std::string s = v.substr(1, v.size() - 2);
    if (v.front() == '"') {
      std::string out;
      for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
          const char n = s[++i];
          out += n == 'n' ? '\n' : n == 't' ? '\t' : n;
        } else {
          out += s[i];
        }
      }
      return out;
    }
    std::string out;  // '' is a quote in single-quoted YAML
    for (std::size_t i = 0; i < s.size(); ++i) {
      out += s[i];
      if (s[i] == '\'' && i + 1 < s.size() && s[i + 1] == '\'') ++i;
    }
    return out;
  }
  if (v == "true" || v == "True") return true;
  if (v == "false" || v == "False") return false;
  if (v == "null" || v == "~" || v.empty()) return json::Value();
  if (v.front() == '[' && v.back() == ']') {
    json::Value arr = json::Array{};
    const std::string inner = v.substr(1, v.size() - 2);
    std::string cur;
    char quote = 0;
    for (char c : inner) {
      if (quote) {
        if (c == quote) quote = 0;
        cur += c;
      } else if (c == '"' || c == '\'') {
        quote = c;
        cur += c;
      } else if (c == ',') {
        if (!trim(cur).empty()) arr.push_back(yaml_scalar(cur));
        cur.clear();
      } else {
        cur += c;
      }
    }
    if (!trim(cur).empty()) arr.push_back(yaml_scalar(cur));
    return arr;
  }
  bool num = !v.empty();
  bool dot = false;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const char c = v[i];
    if (c == '-' && i == 0) continue;
    if (c == '.' && !dot) {
      dot = true;
      continue;
    }
    if (!std::isdigit(static_cast<unsigned char>(c))) num = false;
  }
  if (num && v != "-" && v != ".") {
    try {
      if (!dot && v.size() < 18) return static_cast<std::int64_t>(std::stoll(v));
      return std::stod(v);
    } catch (...) {
    }
  }
  // A trailing comment.
  if (const auto h = v.find(" #"); h != std::string::npos) return yaml_scalar(v.substr(0, h));
  return v;
}

std::string literal_text(cmark_node* n) {
  std::string out;
  cmark_iter* it = cmark_iter_new(n);
  cmark_event_type ev;
  while ((ev = cmark_iter_next(it)) != CMARK_EVENT_DONE) {
    if (ev != CMARK_EVENT_ENTER) continue;
    cmark_node* c = cmark_iter_get_node(it);
    const auto t = cmark_node_get_type(c);
    if (t == CMARK_NODE_TEXT || t == CMARK_NODE_CODE || t == CMARK_NODE_HTML_INLINE) {
      if (const char* l = cmark_node_get_literal(c)) out += l;
    } else if (t == CMARK_NODE_SOFTBREAK || t == CMARK_NODE_LINEBREAK) {
      out += ' ';
    }
  }
  cmark_iter_free(it);
  return trim(out);
}

// Cell text without the commonest inline markup.
std::string plain_cell(std::string s) {
  s = trim(s);
  for (const char* m : {"**", "__", "`"}) {
    std::string out;
    const std::string mark = m;
    for (std::size_t i = 0; i < s.size();) {
      if (s.compare(i, mark.size(), mark) == 0) {
        i += mark.size();
      } else {
        out += s[i++];
      }
    }
    s = out;
  }
  return trim(s);
}

bool delimiter_row(const std::string& line, std::size_t& cells) {
  const std::string t = trim(line);
  if (t.empty() || t.find('-') == std::string::npos) return false;
  for (char c : t)
    if (c != '|' && c != '-' && c != ':' && c != ' ' && c != '\t') return false;
  const auto parts = table_cells(t);
  for (const auto& p : parts) {
    const std::string x = trim(p);
    if (x.empty()) return false;
    std::size_t a = 0, b = x.size();
    if (x[a] == ':') ++a;
    if (b > a && x[b - 1] == ':') --b;
    if (b <= a) return false;
    for (std::size_t i = a; i < b; ++i)
      if (x[i] != '-') return false;
  }
  cells = parts.size();
  return true;
}

}  // namespace

const char* to_string(BlockKind k) {
  switch (k) {
    case BlockKind::kHeading: return "heading";
    case BlockKind::kParagraph: return "paragraph";
    case BlockKind::kCode: return "code";
    case BlockKind::kTable: return "table";
    case BlockKind::kList: return "list";
    case BlockKind::kQuote: return "quote";
    case BlockKind::kHtml: return "html";
    case BlockKind::kBreak: return "break";
    case BlockKind::kOther: return "other";
  }
  return "other";
}

std::string Document::text(int a, int b) const {
  std::string out;
  a = std::max(a, 1);
  b = std::min(b, line_count());
  for (int i = a; i <= b; ++i) {
    if (i > a) out += '\n';
    out += lines[static_cast<std::size_t>(i - 1)];
  }
  return out;
}

int parse_front_matter(const std::vector<std::string>& lines, json::Value& out) {
  out = json::Object{};
  if (lines.empty() || trim(lines[0]) != "---") return 0;
  std::size_t end = 0;
  for (std::size_t i = 1; i < lines.size(); ++i) {
    const std::string t = trim(lines[i]);
    if (t == "---" || t == "...") {
      end = i;
      break;
    }
  }
  if (end == 0) return 0;
  std::string list_key;
  for (std::size_t i = 1; i < end; ++i) {
    const std::string& raw = lines[i];
    const std::string t = trim(raw);
    if (t.empty() || t[0] == '#') continue;
    if (t.rfind("- ", 0) == 0 || t == "-") {
      if (!list_key.empty()) {
        json::Value* arr = const_cast<json::Value*>(out.find(list_key));
        if (arr && arr->is_array()) arr->push_back(yaml_scalar(t.size() > 1 ? t.substr(2) : std::string()));
      }
      continue;
    }
    if (!raw.empty() && (raw[0] == ' ' || raw[0] == '\t')) continue;  // nested maps are not kept
    const auto colon = t.find(':');
    if (colon == std::string::npos || colon == 0) continue;
    const std::string key = trim(t.substr(0, colon));
    const std::string val = trim(t.substr(colon + 1));
    if (val.empty()) {
      out.set(key, json::Array{});
      list_key = key;
    } else {
      out.set(key, val == "|" || val == ">" ? json::Value(std::string()) : yaml_scalar(val));
      list_key.clear();
    }
  }
  // An empty list that never got items is null.
  json::Value cleaned = json::Object{};
  for (const auto& [k, v] : out.as_object()) cleaned.set(k, v.is_array() && v.size() == 0 ? json::Value() : v);
  out = cleaned;
  return static_cast<int>(end) + 1;
}

void strip_mdx(std::vector<std::string>& lines) {
  Fences f;
  std::string open_tag;  // inside a multi-line opening tag
  int braces = 0;        // inside a multi-line {expression}
  for (auto& line : lines) {
    if (f.inside()) {
      f.step(line);
      continue;
    }
    if (!open_tag.empty()) {
      if (line.find('>') != std::string::npos) open_tag.clear();
      line.clear();
      continue;
    }
    if (braces > 0) {
      for (char c : line) braces += c == '{' ? 1 : c == '}' ? -1 : 0;
      line.clear();
      continue;
    }
    if (f.step(line)) continue;
    const std::string t = trim(line);
    if (t.rfind("import ", 0) == 0 || t.rfind("export ", 0) == 0) {
      line.clear();
      continue;
    }
    if (!t.empty() && t[0] == '{') {
      int depth = 0;
      for (char c : t) depth += c == '{' ? 1 : c == '}' ? -1 : 0;
      if (depth > 0 || t.back() == '}') {
        braces = std::max(depth, 0);
        line.clear();
      }
      continue;
    }
    // JSX: <Name ...>, </Name>, <Name/>, <>, </>. Lower-case tags are HTML
    // and stay for cmark.
    if (t.size() >= 2 && t[0] == '<') {
      std::size_t i = 1;
      if (t[i] == '/') ++i;
      const bool fragment = i < t.size() && t[i] == '>';
      const bool component = i < t.size() && std::isupper(static_cast<unsigned char>(t[i]));
      if (!fragment && !component) continue;
      // Only lines that are tags alone; a tag followed by prose keeps the prose.
      const auto close = t.rfind('>');
      if (close == std::string::npos) {
        open_tag = "<";
        line.clear();
        continue;
      }
      if (close + 1 == t.size()) {
        // "<Note>text</Note>" on one line: keep the inner text.
        const auto first = t.find('>');
        const auto last_open = t.rfind("</");
        if (first != std::string::npos && last_open != std::string::npos && last_open > first + 1) {
          line = t.substr(first + 1, last_open - first - 1);
        } else {
          line.clear();
        }
      }
    }
  }
}

std::vector<std::string> table_cells(const std::string& line) {
  std::string t = trim(line);
  if (!t.empty() && t.front() == '|') t.erase(0, 1);
  if (!t.empty() && t.back() == '|' && (t.size() < 2 || t[t.size() - 2] != '\\')) t.pop_back();
  std::vector<std::string> cells;
  std::string cur;
  bool code = false;
  for (std::size_t i = 0; i < t.size(); ++i) {
    const char c = t[i];
    if (c == '\\' && i + 1 < t.size() && t[i + 1] == '|') {
      cur += '|';
      ++i;
    } else if (c == '`') {
      code = !code;
      cur += c;
    } else if (c == '|' && !code) {
      cells.push_back(trim(cur));
      cur.clear();
    } else {
      cur += c;
    }
  }
  cells.push_back(trim(cur));
  return cells;
}

std::vector<std::pair<int, int>> find_tables(const std::vector<std::string>& lines) {
  std::vector<std::pair<int, int>> out;
  Fences f;
  const std::size_t n = lines.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (f.inside()) {
      f.step(lines[i]);
      continue;
    }
    if (f.step(lines[i])) continue;
    std::size_t at = 0;
    if (!indent_ok(lines[i], at) || lines[i].find('|') == std::string::npos || i + 1 >= n) continue;
    std::size_t cells = 0;
    if (!delimiter_row(lines[i + 1], cells) || table_cells(lines[i]).size() != cells) continue;
    std::size_t j = i + 2;
    while (j < n && !blank(lines[j]) && lines[j].find('|') != std::string::npos) ++j;
    out.emplace_back(static_cast<int>(i) + 1, static_cast<int>(j));
    i = j - 1;
  }
  return out;
}

json::Value outline_json(const std::vector<Heading>& o) {
  json::Value a = json::Array{};
  for (const auto& h : o) {
    json::Value v = json::Object{};
    v.set("level", h.level);
    v.set("title", h.title);
    v.set("line", h.line);
    v.set("section_end", h.section_end);
    a.push_back(v);
  }
  return a;
}

Document parse_document(const std::string& text, bool mdx, const std::string& path) {
  Document d;
  {
    std::size_t a = 0;
    for (;;) {
      const auto nl = text.find('\n', a);
      std::string line = text.substr(a, nl == std::string::npos ? std::string::npos : nl - a);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      d.lines.push_back(std::move(line));
      if (nl == std::string::npos) break;
      a = nl + 1;
    }
    if (d.lines.size() > 1 && d.lines.back().empty()) d.lines.pop_back();  // the final newline
    if (!d.lines.empty() && d.lines[0].rfind("\xEF\xBB\xBF", 0) == 0) d.lines[0].erase(0, 3);
  }
  const int fm_end = parse_front_matter(d.lines, d.front_matter);
  for (int i = 0; i < fm_end; ++i) d.lines[static_cast<std::size_t>(i)].clear();
  if (mdx) strip_mdx(d.lines);

  // Tables first; cmark gets the text without them.
  const auto table_ranges = find_tables(d.lines);
  std::vector<std::string> for_cmark = d.lines;
  for (const auto& [a, b] : table_ranges)
    for (int i = a; i <= b; ++i) for_cmark[static_cast<std::size_t>(i - 1)].clear();
  std::string joined;
  for (const auto& l : for_cmark) {
    joined += l;
    joined += '\n';
  }

  std::vector<Block> blocks;
  {
    std::unique_ptr<cmark_node, decltype(&cmark_node_free)> root(
        cmark_parse_document(joined.data(), joined.size(), CMARK_OPT_DEFAULT), &cmark_node_free);
    for (cmark_node* n = cmark_node_first_child(root.get()); n; n = cmark_node_next(n)) {
      Block b;
      b.line_start = cmark_node_get_start_line(n);
      b.line_end = std::max(b.line_start, cmark_node_get_end_line(n));
      switch (cmark_node_get_type(n)) {
        case CMARK_NODE_HEADING:
          b.kind = BlockKind::kHeading;
          b.level = cmark_node_get_heading_level(n);
          b.heading = literal_text(n);
          break;
        case CMARK_NODE_PARAGRAPH: b.kind = BlockKind::kParagraph; break;
        case CMARK_NODE_CODE_BLOCK: b.kind = BlockKind::kCode; break;
        case CMARK_NODE_LIST: b.kind = BlockKind::kList; break;
        case CMARK_NODE_BLOCK_QUOTE: b.kind = BlockKind::kQuote; break;
        case CMARK_NODE_HTML_BLOCK: b.kind = BlockKind::kHtml; break;
        case CMARK_NODE_THEMATIC_BREAK: b.kind = BlockKind::kBreak; break;
        default: b.kind = BlockKind::kOther; break;
      }
      // cmark can count a trailing blank line into a block.
      while (b.line_end > b.line_start && blank(d.lines[static_cast<std::size_t>(b.line_end - 1)])) --b.line_end;
      if (b.line_start < 1 || b.line_start > d.line_count()) continue;
      b.line_end = std::min(b.line_end, d.line_count());
      // A table inside a block (a list item holding a table: cmark saw blank
      // lines there and kept the item open) belongs to the table alone: the
      // block keeps the lines around it, possibly in two pieces. Blocks must
      // not overlap, or the chunker would repeat the table and mix up ranges.
      int from = b.line_start;
      auto emit = [&](int x, int y) {
        while (x <= y && blank(d.lines[static_cast<std::size_t>(x - 1)])) ++x;
        while (y >= x && blank(d.lines[static_cast<std::size_t>(y - 1)])) --y;
        if (x > y) return;
        Block piece = b;
        piece.line_start = x;
        piece.line_end = y;
        blocks.push_back(piece);
      };
      for (const auto& [ta, tb] : table_ranges) {
        if (tb < from || ta > b.line_end) continue;
        emit(from, ta - 1);
        from = tb + 1;
      }
      emit(from, b.line_end);
    }
  }
  for (const auto& [a, b] : table_ranges) {
    Block t;
    t.kind = BlockKind::kTable;
    t.line_start = a;
    t.line_end = b;
    blocks.push_back(t);
  }
  std::sort(blocks.begin(), blocks.end(), [](const Block& x, const Block& y) { return x.line_start < y.line_start; });

  // Headings, outline and tables with their heading path.
  std::vector<std::pair<int, std::string>> stack;  // level, title
  for (auto& b : blocks) {
    if (b.kind == BlockKind::kHeading) {
      while (!stack.empty() && stack.back().first >= b.level) stack.pop_back();
      stack.emplace_back(b.level, b.heading);
      d.outline.push_back({b.level, b.heading, b.line_start, 0});
    } else if (b.kind == BlockKind::kTable) {
      MdTable t;
      t.line_start = b.line_start;
      t.line_end = b.line_end;
      for (const auto& p : stack) t.heading_path.push_back(p.second);
      for (const auto& c : table_cells(d.lines[static_cast<std::size_t>(b.line_start - 1)])) t.header.push_back(plain_cell(c));
      for (int i = b.line_start + 2; i <= b.line_end; ++i) {
        auto cells = table_cells(d.lines[static_cast<std::size_t>(i - 1)]);
        std::vector<std::string> row;
        for (std::size_t k = 0; k < t.header.size(); ++k) row.push_back(k < cells.size() ? plain_cell(cells[k]) : "");
        t.rows.push_back(std::move(row));
      }
      b.table = static_cast<int>(d.tables.size());
      d.tables.push_back(std::move(t));
    }
  }
  for (std::size_t i = 0; i < d.outline.size(); ++i) {
    int end = d.line_count();
    for (std::size_t j = i + 1; j < d.outline.size(); ++j) {
      if (d.outline[j].level <= d.outline[i].level) {
        end = d.outline[j].line - 1;
        break;
      }
    }
    d.outline[i].section_end = std::max(end, d.outline[i].line);
  }
  d.blocks = std::move(blocks);

  if (const auto* t = d.front_matter.find("title"); t && t->is_string() && !trim(t->as_string()).empty()) {
    d.title = trim(t->as_string());
  } else {
    for (const auto& h : d.outline) {
      if (h.level == 1 && !h.title.empty()) {
        d.title = h.title;
        break;
      }
    }
  }
  if (d.title.empty()) {
    std::string stem = path;
    if (const auto slash = stem.rfind('/'); slash != std::string::npos) stem = stem.substr(slash + 1);
    if (const auto dot = stem.rfind('.'); dot != std::string::npos && dot > 0) stem = stem.substr(0, dot);
    d.title = stem;
  }
  return d;
}

}  // namespace doli::server::rag
