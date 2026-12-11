#include "rag/doc_tools.h"

#include <algorithm>
#include <cctype>

#include "common/log.h"
#include "db/pg.h"
#include "gen/worker_db.h"
#include "rag/retrieval.h"

namespace doli::server::rag {

namespace {

using Params = std::vector<std::optional<std::string>>;

constexpr int kMaxReadLines = 400;
constexpr int kMaxGrepMatches = 100;

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

struct DocRef {
  std::int64_t id = 0;
  std::string path, title, content;
  int lines = 0;
  json::Value outline;
};

// Resolves `ref` in the project's ready documents. On failure, `error` is
// set to a message for the model.
std::optional<DocRef> resolve(db::PgConnection& c, std::int64_t project, const std::string& ref_in, std::string& error,
                              bool with_content) {
  std::string ref = ref_in;
  while (!ref.empty() && (ref.front() == ' ' || ref.front() == '/')) ref.erase(0, 1);
  while (!ref.empty() && ref.back() == ' ') ref.pop_back();
  const auto r = c.exec("SELECT id, path, title, line_count FROM documents WHERE project_id = $1 AND status = 'ready' "
                        "ORDER BY path",
                        Params{std::to_string(project)});
  std::vector<int> hits;
  const std::string lref = lower(ref);
  // Passes from strict to loose; the first pass with hits wins.
  for (int pass = 0; pass < 4 && hits.empty(); ++pass) {
    for (int i = 0; i < r.rows(); ++i) {
      const std::string path = r.at(i, 1), lpath = lower(path);
      bool m = false;
      if (pass == 0) m = (!ref.empty() && ref.find_first_not_of("0123456789") == std::string::npos && r.at(i, 0) == ref) ||
                         path == ref;
      if (pass == 1) m = lpath == lref;
      if (pass == 2) m = lpath.size() > lref.size() && lpath.compare(lpath.size() - lref.size(), lref.size(), lref) == 0 &&
                         lpath[lpath.size() - lref.size() - 1] == '/';
      if (pass == 3) m = lower(r.at(i, 2)) == lref;
      if (m) hits.push_back(i);
    }
  }
  auto listing = [&](const std::vector<int>& rows) {
    std::string s;
    for (std::size_t k = 0; k < rows.size() && k < 30; ++k) s += "\n- " + r.at(rows[k], 1);
    if (rows.size() > 30) s += "\n- ... (" + std::to_string(rows.size() - 30) + " more)";
    return s;
  };
  if (hits.size() != 1) {
    std::vector<int> all;
    for (int i = 0; i < r.rows(); ++i) all.push_back(i);
    if (r.rows() == 0) error = "the project has no indexed documents";
    else if (hits.empty()) error = "no document matches \"" + ref + "\". The project's documents:" + listing(all);
    else error = "\"" + ref + "\" matches several documents; give the full path:" + listing(hits);
    return std::nullopt;
  }
  DocRef d;
  d.id = std::stoll(r.at(hits[0], 0));
  d.path = r.at(hits[0], 1);
  d.title = r.at(hits[0], 2);
  d.lines = std::stoi(r.at(hits[0], 3));
  const auto x = c.exec(std::string("SELECT outline::text") + (with_content ? ", content" : "") +
                            " FROM documents WHERE id = $1",
                        Params{std::to_string(d.id)});
  if (x.rows() == 0) {
    error = "the document was deleted";
    return std::nullopt;
  }
  d.outline = json::parse(x.at(0, 0));
  if (with_content) d.content = x.at(0, 1);
  return d;
}

std::string str_arg(const json::Value& a, const char* k) {
  const auto* v = a.find(k);
  return v && v->is_string() ? v->as_string() : std::string();
}

// --- rag_search ------------------------------------------------------------------------

class RagSearchTool : public Tool {
 public:
  RagSearchTool(std::int64_t project, AuxGetter aux, bool web) : project_(project), aux_(std::move(aux)), web_(web) {}
  std::string name() const override { return "rag_search"; }
  std::string description() const override {
    return "Search the project's documents. Returns the most relevant passages with citation ids like [3:12]; cite "
           "the passages you use. Search again with different words when the passages already given do not answer "
           "the question.";
  }
  json::Value parameters() const override {
    return json::parse(R"J({"type": "object", "properties": {
      "query": {"type": "string", "minLength": 1, "maxLength": 2000, "description": "What to look for, as a question or keywords"},
      "k": {"type": "integer", "minimum": 1, "maximum": 16, "description": "How many passages (default 8)"}},
      "required": ["query"], "additionalProperties": false})J");
  }
  ToolResult run(const json::Value& args, const ToolContext& ctx) override {
    auto& c = worker_db(ctx.conninfo);
    SearchOptions o = search_options(ctx.settings);
    if (const auto* k = args.find("k"); k && k->is_int()) o.keep = static_cast<int>(k->as_int());
    const auto res = search(c, aux_ ? aux_() : nullptr, project_, str_arg(args, "query"), o, ctx.cancelled);
    if (res.cancelled) return tool_error("cancelled", "cancelled");
    const int ctx_tokens = static_cast<int>(ctx.settings.at("retrieval").at("context_tokens").as_int());
    std::vector<Passage> used;
    ToolResult out;
    out.content = format_passages(res, std::min<int>(ctx_tokens, static_cast<int>(ctx.max_chars / 4)), &used, web_);
    json::Value data = res.to_json(false);
    json::Value ps = json::Array{};
    for (const auto& p : used) ps.push_back(p.to_json(false));
    data.set("passages", ps);
    out.data = data;
    return out;
  }

 private:
  std::int64_t project_;
  AuxGetter aux_;
  bool web_;
};

// --- doc_outline -----------------------------------------------------------------------

class DocOutlineTool : public Tool {
 public:
  explicit DocOutlineTool(std::int64_t project) : project_(project) {}
  std::string name() const override { return "doc_outline"; }
  std::string description() const override {
    return "The heading outline of a project document, with line ranges, to find where to read. Without a document, "
           "lists the project's documents.";
  }
  json::Value parameters() const override {
    return json::parse(R"J({"type": "object", "properties": {
      "document": {"type": "string", "maxLength": 500, "description": "Document path, file name, title or id"}},
      "additionalProperties": false})J");
  }
  ToolResult run(const json::Value& args, const ToolContext& ctx) override {
    auto& c = worker_db(ctx.conninfo);
    const std::string ref = str_arg(args, "document");
    ToolResult out;
    if (ref.empty()) {
      const auto r = c.exec("SELECT id, path, title, line_count, status FROM documents WHERE project_id = $1 ORDER BY path",
                            Params{std::to_string(project_)});
      out.content = std::to_string(r.rows()) + " documents in the project:";
      json::Value docs = json::Array{};
      for (int i = 0; i < r.rows(); ++i) {
        out.content += "\n- " + r.at(i, 1) + (r.at(i, 2).empty() ? "" : " \xE2\x80\x94 " + r.at(i, 2)) + " (" +
                       r.at(i, 3) + " lines" + (r.at(i, 4) == "ready" ? "" : ", " + r.at(i, 4)) + ")";
        json::Value d = json::Object{};
        d.set("id", static_cast<std::int64_t>(std::stoll(r.at(i, 0))));
        d.set("path", r.at(i, 1));
        docs.push_back(d);
      }
      clip_text(out.content, ctx.max_chars);
      out.data = json::Object{};
      out.data.set("documents", docs);
      return out;
    }
    std::string err;
    const auto d = resolve(c, project_, ref, err, false);
    if (!d) return tool_error("not_found", err);
    out.content = d->path + (d->title.empty() ? "" : " \xE2\x80\x94 " + d->title) + " (" + std::to_string(d->lines) +
                  " lines)";
    if (d->outline.size() == 0) out.content += "\n(no headings)";
    for (const auto& h : d->outline.as_array()) {
      const int level = static_cast<int>(h.at("level").as_int());
      out.content += "\n" + std::string(static_cast<std::size_t>(2 * std::max(level - 1, 0)), ' ') +
                     std::string(static_cast<std::size_t>(level), '#') + " " + h.at("title").as_string() + "  (lines " +
                     std::to_string(h.at("line").as_int()) + "-" + std::to_string(h.at("section_end").as_int()) + ")";
    }
    clip_text(out.content, ctx.max_chars);
    out.data = json::Object{};
    out.data.set("document_id", d->id);
    out.data.set("path", d->path);
    return out;
  }

 private:
  std::int64_t project_;
};

// --- doc_read --------------------------------------------------------------------------

class DocReadTool : public Tool {
 public:
  explicit DocReadTool(std::int64_t project) : project_(project) {}
  std::string name() const override { return "doc_read"; }
  std::string description() const override {
    return "Read lines of a project document exactly as written, with line numbers (at most 400 lines per call).";
  }
  json::Value parameters() const override {
    return json::parse(R"J({"type": "object", "properties": {
      "document": {"type": "string", "minLength": 1, "maxLength": 500, "description": "Document path, file name, title or id"},
      "start_line": {"type": "integer", "minimum": 1},
      "end_line": {"type": "integer", "minimum": 1}},
      "required": ["document", "start_line", "end_line"], "additionalProperties": false})J");
  }
  ToolResult run(const json::Value& args, const ToolContext& ctx) override {
    auto& c = worker_db(ctx.conninfo);
    std::string err;
    const auto d = resolve(c, project_, str_arg(args, "document"), err, true);
    if (!d) return tool_error("not_found", err);
    const int a = static_cast<int>(args.at("start_line").as_int());
    int b = static_cast<int>(args.at("end_line").as_int());
    if (b < a) return tool_error("bad_arguments", "end_line is before start_line");
    if (a > d->lines) {
      return tool_error("bad_arguments", d->path + " has " + std::to_string(d->lines) + " lines");
    }
    b = std::min({b, d->lines, a + kMaxReadLines - 1});
    std::vector<std::string> lines;
    std::size_t p = 0;
    for (int n = 1; n <= b; ++n) {
      const auto nl = d->content.find('\n', p);
      std::string l = d->content.substr(p, nl == std::string::npos ? std::string::npos : nl - p);
      if (!l.empty() && l.back() == '\r') l.pop_back();
      if (n >= a) lines.push_back(std::move(l));
      if (nl == std::string::npos) break;
      p = nl + 1;
    }
    ToolResult out;
    out.content = d->path + " lines " + std::to_string(a) + "-" + std::to_string(b) + " of " + std::to_string(d->lines) +
                  ":";
    for (std::size_t i = 0; i < lines.size(); ++i) out.content += "\n" + std::to_string(a + static_cast<int>(i)) + "| " + lines[i];
    if (b < static_cast<int>(args.at("end_line").as_int()) && b < d->lines)
      out.content += "\n(stopped at line " + std::to_string(b) + "; read on from line " + std::to_string(b + 1) + ")";
    clip_text(out.content, ctx.max_chars);
    out.data = json::Object{};
    out.data.set("document_id", d->id);
    out.data.set("path", d->path);
    out.data.set("start_line", a);
    out.data.set("end_line", b);
    return out;
  }

 private:
  std::int64_t project_;
};

// --- doc_grep --------------------------------------------------------------------------

class DocGrepTool : public Tool {
 public:
  explicit DocGrepTool(std::int64_t project) : project_(project) {}
  std::string name() const override { return "doc_grep"; }
  std::string description() const override {
    return "Find lines containing a text in the project's documents, or in one document. The pattern is literal "
           "unless regex is true (PostgreSQL regular expressions). Case is ignored unless case_sensitive is true.";
  }
  json::Value parameters() const override {
    return json::parse(R"J({"type": "object", "properties": {
      "pattern": {"type": "string", "minLength": 1, "maxLength": 500},
      "document": {"type": "string", "maxLength": 500, "description": "Only this document (path, file name, title or id)"},
      "regex": {"type": "boolean"},
      "case_sensitive": {"type": "boolean"}},
      "required": ["pattern"], "additionalProperties": false})J");
  }
  ToolResult run(const json::Value& args, const ToolContext& ctx) override {
    auto& c = worker_db(ctx.conninfo);
    const std::string pattern = str_arg(args, "pattern");
    const bool regex = args.find("regex") && args.at("regex").as_bool();
    const bool cs = args.find("case_sensitive") && args.at("case_sensitive").as_bool();
    std::optional<std::int64_t> doc;
    if (const std::string ref = str_arg(args, "document"); !ref.empty()) {
      std::string err;
      const auto d = resolve(c, project_, ref, err, false);
      if (!d) return tool_error("not_found", err);
      doc = d->id;
    }
    const int timeout = static_cast<int>(ctx.settings.at("table_query").at("statement_timeout_ms").as_int());
    auto search = [&](bool as_regex) {
      const std::string cond = as_regex ? (cs ? "l.line ~ $2" : "l.line ~* $2")
                                        : (cs ? "strpos(l.line, $2) > 0" : "strpos(lower(l.line), lower($2)) > 0");
      c.exec("BEGIN READ ONLY");
      try {
        c.exec("SET LOCAL statement_timeout = " + std::to_string(timeout));
        auto res = c.exec("SELECT d.path, l.n, l.line FROM documents d, LATERAL regexp_split_to_table(d.content, "
                          "E'\\n') WITH ORDINALITY AS l(line, n) WHERE d.project_id = $1 AND d.status = 'ready' AND "
                          "($3::bigint IS NULL OR d.id = $3::bigint) AND " + cond + " ORDER BY d.path, l.n LIMIT " +
                              std::to_string(kMaxGrepMatches + 1),
                          Params{std::to_string(project_), pattern,
                                 doc ? std::optional<std::string>(std::to_string(*doc)) : std::nullopt});
        c.exec("COMMIT");
        return res;
      } catch (...) {
        try {
          c.exec("ROLLBACK");
        } catch (...) {
        }
        throw;
      }
    };
    std::optional<db::PgResult> rr;
    std::string note;
    try {
      rr.emplace(search(regex));
      // Models often write "a|b" without regex: a literal search with no
      // match is retried as a regular expression (an invalid one is not).
      if (!regex && rr->rows() == 0 && pattern.find_first_of("|()[]*+?\\^$") != std::string::npos) {
        try {
          auto again = search(true);
          if (again.rows() > 0) {
            rr.reset();
            rr.emplace(std::move(again));
            note = " (no literal match; searched as a regular expression)";
          }
        } catch (const db::PgError& e) {
          if (e.sqlstate() == "57014" || e.sqlstate().rfind("2201", 0) != 0) throw;
        }
      }
    } catch (const db::PgError& e) {
      if (e.sqlstate() == "57014") return tool_error("timeout", "the search took too long; use a simpler pattern");
      if (e.sqlstate().rfind("2201", 0) == 0) return tool_error("bad_arguments", std::string("bad pattern: ") + e.what());
      throw;
    }
    const db::PgResult& r = *rr;
    ToolResult out;
    const int n = std::min(r.rows(), kMaxGrepMatches);
    if (n == 0) {
      out.content = "No line matches \"" + pattern + "\"" + (doc ? " in that document." : " in the project's documents.");
    } else {
      out.content = std::to_string(n) + (r.rows() > kMaxGrepMatches ? "+" : "") + " matching lines" + note + ":";
      for (int i = 0; i < n; ++i) {
        std::string line = r.at(i, 2);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() > 240) {
          std::size_t k = 240;
          while (k > 0 && (static_cast<unsigned char>(line[k]) & 0xC0) == 0x80) --k;
          line = line.substr(0, k) + " [...]";
        }
        out.content += "\n" + r.at(i, 0) + ":" + r.at(i, 1) + ": " + line;
      }
      if (r.rows() > kMaxGrepMatches) out.content += "\n(more matches not shown; narrow the pattern or the document)";
    }
    clip_text(out.content, ctx.max_chars);
    out.data = json::Object{};
    out.data.set("matches", static_cast<std::int64_t>(n));
    out.data.set("truncated", r.rows() > kMaxGrepMatches);
    return out;
  }

 private:
  std::int64_t project_;
};

}  // namespace

ToolPtr make_rag_search_tool(std::int64_t project, AuxGetter aux, bool web_offered) {
  return std::make_shared<RagSearchTool>(project, std::move(aux), web_offered);
}
ToolPtr make_doc_outline_tool(std::int64_t project) { return std::make_shared<DocOutlineTool>(project); }
ToolPtr make_doc_read_tool(std::int64_t project) { return std::make_shared<DocReadTool>(project); }
ToolPtr make_doc_grep_tool(std::int64_t project) { return std::make_shared<DocGrepTool>(project); }

}  // namespace doli::server::rag
