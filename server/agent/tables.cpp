#include "agent/tables.h"

#include <libpq-fe.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <regex>
#include <set>

#include "common/log.h"

namespace doli::server {

namespace {

using Params = std::vector<std::optional<std::string>>;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kMaxColumns = 200;
constexpr std::size_t kMaxRows = 2'000'000;

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::string trim(const std::string& s) {
  std::size_t b = 0, e = s.size();
  while (b < e && is_space(s[b])) ++b;
  while (e > b && is_space(s[e - 1])) --e;
  return s.substr(b, e - b);
}

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string hex8(std::uint32_t x) {
  char b[9];
  std::snprintf(b, sizeof b, "%08x", x);
  return b;
}

std::uint32_t fnv(const std::string& s) {
  std::uint32_t h = 2166136261u;
  for (unsigned char c : s) h = (h ^ c) * 16777619u;
  return h;
}

std::string random_password() {
  std::random_device rd;
  std::string out;
  for (int i = 0; i < 6; ++i) out += hex8(rd());
  return out;
}

// Role names are cluster-wide: they carry a hash of the database name.
std::string role_prefix(db::PgConnection& c) {
  return "doli_tq_" + hex8(fnv(c.exec("SELECT current_database()").at(0, 0))) + "_p";
}

std::string schema_name(std::int64_t project) { return "tq_p" + std::to_string(project); }

struct Sandbox {
  std::string schema, role, password;
};

std::optional<Sandbox> find_sandbox(db::PgConnection& c, std::int64_t project) {
  const auto r = c.exec("SELECT schema, role, password FROM table_query_roles WHERE project_id = $1",
                        Params{std::to_string(project)});
  if (r.rows() == 0) return std::nullopt;
  return Sandbox{r.at(0, 0), r.at(0, 1), r.at(0, 2)};
}

void drop_sandbox_objects(db::PgConnection& c, const std::string& schema, const std::string& role) {
  if (!schema.empty()) c.exec("DROP SCHEMA IF EXISTS " + c.quote_ident(schema) + " CASCADE");
  if (!role.empty()) {
    const auto exists = c.exec("SELECT 1 FROM pg_roles WHERE rolname = $1", Params{role});
    if (exists.rows() > 0) c.exec("DROP ROLE " + c.quote_ident(role));
  }
}

// Inside the caller's transaction.
Sandbox ensure_sandbox(db::PgConnection& c, std::int64_t project) {
  if (auto s = find_sandbox(c, project)) return *s;
  if (!sandbox_supported(c)) {
    throw TableError("unavailable",
                     "the database user cannot create roles; grant CREATEROLE (deploy/postgres.md) to use tables");
  }
  Sandbox s{schema_name(project), role_prefix(c) + std::to_string(project), random_password()};
  const auto qs = c.quote_ident(s.schema), qr = c.quote_ident(s.role);
  c.exec("DROP SCHEMA IF EXISTS " + qs + " CASCADE");  // left over by a deleted project
  drop_sandbox_objects(c, "", s.role);
  c.exec("CREATE SCHEMA " + qs);
  c.exec("CREATE ROLE " + qr + " LOGIN NOINHERIT NOCREATEDB NOCREATEROLE CONNECTION LIMIT 8 PASSWORD " +
         c.exec("SELECT quote_literal($1)", Params{s.password}).at(0, 0));
  c.exec("ALTER ROLE " + qr + " SET default_transaction_read_only = on");
  c.exec("GRANT USAGE ON SCHEMA " + qs + " TO " + qr);
  c.exec("ALTER DEFAULT PRIVILEGES IN SCHEMA " + qs + " GRANT SELECT ON TABLES TO " + qr);
  c.exec("INSERT INTO table_query_roles (project_id, schema, role, password) VALUES ($1, $2, $3, $4)",
         Params{std::to_string(project), s.schema, s.role, s.password});
  return s;
}


// A libpq connection string for the sandbox role: same database and port,
// over TCP to localhost (peer authentication on the socket would map the
// OS user to its own role).
std::string role_conninfo(const std::string& base, const Sandbox& s) {
  char* err = nullptr;
  PQconninfoOption* opts = PQconninfoParse(base.c_str(), &err);
  if (!opts) {
    std::string m = err ? err : "bad conninfo";
    PQfreemem(err);
    throw TableError("unavailable", "database connection string: " + m);
  }
  std::string dbname, port, host;
  for (auto* o = opts; o->keyword; ++o) {
    if (!o->val) continue;
    const std::string k = o->keyword;
    if (k == "dbname") dbname = o->val;
    else if (k == "port") port = o->val;
    else if (k == "host" || k == "hostaddr") host = o->val;
  }
  PQconninfoFree(opts);
  if (host.empty() || host.front() == '/') host = "127.0.0.1";
  auto q = [](const std::string& v) {
    std::string out = "'";
    for (char c : v) {
      if (c == '\'' || c == '\\') out += '\\';
      out += c;
    }
    return out + "'";
  };
  std::string ci = "host=" + q(host) + " user=" + q(s.role) + " password=" + q(s.password) +
                   " connect_timeout=5 application_name='doli-table-query'";
  if (!dbname.empty()) ci += " dbname=" + q(dbname);
  if (!port.empty()) ci += " port=" + q(port);
  return ci;
}

bool matches(const std::regex& re, const std::string& s) { return std::regex_match(s, re); }

TableInfo row_to_info(const db::PgResult& r, int i) {
  TableInfo t;
  t.id = std::stoll(r.at(i, 0));
  t.project_id = std::stoll(r.at(i, 1));
  t.name = r.at(i, 2);
  t.source = r.at(i, 3);
  t.source_name = r.at(i, 4);
  t.row_count = std::stoll(r.at(i, 6));
  const json::Value cols = json::parse(r.at(i, 5));  // outlives the loop
  for (const auto& c : cols.as_array()) {
    t.columns.push_back({c.at("name").as_string(), c.at("type").as_string(), c.at("source_name").as_string()});
  }
  return t;
}

constexpr const char* kInfoColumns = "id, project_id, name, source, source_name, columns::text, row_count";

}  // namespace

// --- CSV -------------------------------------------------------------------------------

CsvData parse_csv(const std::string& input) {
  std::string_view text(input);
  if (text.size() >= 3 && text.substr(0, 3) == "\xEF\xBB\xBF") text.remove_prefix(3);
  CsvData out;
  {
    // Delimiter: the most frequent of , ; \t on the first line, outside quotes.
    int n_comma = 0, n_semi = 0, n_tab = 0;
    bool q = false;
    for (char c : text) {
      if (c == '"') q = !q;
      if (q) continue;
      if (c == '\n') break;
      n_comma += c == ',';
      n_semi += c == ';';
      n_tab += c == '\t';
    }
    out.delimiter = n_tab > n_comma && n_tab >= n_semi ? '\t' : n_semi > n_comma ? ';' : ',';
  }
  std::vector<std::optional<std::string>> row;
  std::string field;
  bool quoted = false, in_quotes = false, any = false;
  std::size_t line = 1;
  auto end_field = [&] {
    if (!quoted && trim(field).empty()) row.emplace_back(std::nullopt);
    else row.emplace_back(quoted ? field : trim(field));
    field.clear();
    quoted = false;
  };
  auto end_row = [&] {
    end_field();
    const bool blank = row.size() == 1 && !row[0];
    if (!blank) {
      if (out.header.empty()) {
        for (auto& f : row) out.header.push_back(f.value_or(""));
        if (out.header.size() > kMaxColumns)
          throw TableError("bad_request", "more than " + std::to_string(kMaxColumns) + " columns");
      } else {
        if (row.size() > out.header.size()) {
          throw TableError("bad_request", "line " + std::to_string(line) + " has " + std::to_string(row.size()) +
                                              " fields; the header has " + std::to_string(out.header.size()));
        }
        row.resize(out.header.size());
        out.rows.push_back(std::move(row));
        if (out.rows.size() > kMaxRows) throw TableError("bad_request", "more than 2,000,000 rows");
      }
    }
    row.clear();
    any = false;
  };
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (in_quotes) {
      if (c == '"') {
        if (i + 1 < text.size() && text[i + 1] == '"') {
          field += '"';
          ++i;
        } else {
          in_quotes = false;
        }
      } else {
        if (c == '\n') ++line;
        field += c;
      }
      continue;
    }
    if (c == '"' && trim(field).empty()) {
      field.clear();
      in_quotes = quoted = true;
      any = true;
    } else if (c == out.delimiter) {
      end_field();
      any = true;
    } else if (c == '\n') {
      end_row();
      ++line;
    } else if (c == '\r') {
      // CRLF: the \n ends the row.
    } else {
      field += c;
      any = true;
    }
  }
  if (in_quotes) throw TableError("bad_request", "unterminated quoted field");
  if (any || !field.empty() || !row.empty()) end_row();
  if (out.header.empty()) throw TableError("bad_request", "the file is empty");
  return out;
}

std::string sanitize_identifier(const std::string& s, const std::string& fallback) {
  static const std::set<std::string> kReserved = {
      "all",    "and",      "any",   "array",  "as",      "asc",   "both",  "case",   "cast",   "check",
      "column", "constraint", "create", "current_date", "current_time", "default", "desc", "distinct", "do",
      "else",   "end",      "except", "false", "fetch",   "for",   "foreign", "from", "grant",  "group",
      "having", "in",       "into",  "is",     "join",    "leading", "limit", "not",  "null",   "offset",
      "on",     "only",     "or",    "order",  "primary", "references", "select", "table", "then", "to",
      "true",   "union",    "unique", "user",  "using",   "when",  "where", "window", "with"};
  std::string out;
  for (unsigned char c : lower(s)) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    if (ok) out += static_cast<char>(c);
    else if (!out.empty() && out.back() != '_') out += '_';
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  if (out.empty()) out = fallback;
  if (out[0] >= '0' && out[0] <= '9') out = "c_" + out;
  if (out.size() > 60) out.resize(60);
  if (kReserved.count(out)) out += '_';
  return out;
}

std::vector<TableColumn> infer_columns(const CsvData& csv) {
  static const std::regex kInt(R"([+-]?\d{1,18})");
  static const std::regex kNum(R"([+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?)");
  static const std::regex kDate(R"(\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01]))");
  static const std::regex kTs(
      R"(\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[T ]([01]\d|2[0-3]):[0-5]\d(:[0-5]\d(\.\d+)?)?(Z|[+-]\d{2}(:?\d{2})?)?)");
  static const std::regex kZone(R"(.*(Z|[+-]\d{2}(:?\d{2})?)$)");
  static const std::set<std::string> kBool = {"true", "false", "yes", "no", "t", "f", "y", "n"};
  std::vector<TableColumn> cols;
  std::set<std::string> used;
  for (std::size_t j = 0; j < csv.header.size(); ++j) {
    TableColumn c;
    c.source_name = csv.header[j];
    std::string base = sanitize_identifier(csv.header[j], "column_" + std::to_string(j + 1));
    std::string name = base;
    for (int k = 2; used.count(name); ++k) name = base + "_" + std::to_string(k);
    used.insert(name);
    c.name = name;
    bool all_int = true, all_num = true, all_bool = true, all_date = true, all_ts = true, any_zone = false;
    std::size_t seen = 0;
    for (const auto& row : csv.rows) {
      if (!row[j]) continue;
      ++seen;
      const std::string& v = *row[j];
      if (all_int && !matches(kInt, v)) all_int = false;
      if (all_num && !matches(kNum, v)) all_num = false;
      if (all_bool && !kBool.count(lower(v))) all_bool = false;
      if (all_date && !matches(kDate, v)) all_date = false;
      if (all_ts) {
        if (!matches(kTs, v)) all_ts = false;
        else any_zone = any_zone || matches(kZone, v.substr(10));
      }
      if (!all_int && !all_num && !all_bool && !all_date && !all_ts) break;
    }
    c.type = seen == 0  ? "text"
             : all_int  ? "bigint"
             : all_num  ? "double precision"
             : all_bool ? "boolean"
             : all_date ? "date"
             : all_ts   ? (any_zone ? "timestamptz" : "timestamp")
                        : "text";
    cols.push_back(std::move(c));
  }
  return cols;
}

json::Value TableInfo::to_json() const {
  json::Value v = json::Object{};
  v.set("id", id);
  v.set("project_id", project_id);
  v.set("name", name);
  v.set("source", source);
  v.set("source_name", source_name);
  v.set("row_count", row_count);
  json::Value cs = json::Array{};
  for (const auto& c : columns) {
    json::Value x = json::Object{};
    x.set("name", c.name);
    x.set("type", c.type);
    x.set("source_name", c.source_name);
    cs.push_back(x);
  }
  v.set("columns", cs);
  return v;
}

// --- Sandbox ---------------------------------------------------------------------------

bool sandbox_supported(db::PgConnection& c) {
  return c.exec("SELECT rolcreaterole OR rolsuper FROM pg_roles WHERE rolname = current_user").at(0, 0) == "t";
}

TableInfo create_table(db::PgConnection& c, std::int64_t project, const std::string& name, const std::string& source,
                       const std::string& source_name, std::optional<std::int64_t> document_id, const CsvData& csv,
                       bool replace) {
  const auto cols = infer_columns(csv);
  const Sandbox s = ensure_sandbox(c, project);
  const auto qs = c.quote_ident(s.schema), qt = c.quote_ident(name);
  const auto existing = c.exec("SELECT id FROM project_tables WHERE project_id = $1 AND name = $2",
                               Params{std::to_string(project), name});
  if (existing.rows() > 0) {
    if (!replace) throw TableError("conflict", "the project already has a table named " + name);
    c.exec("DROP TABLE IF EXISTS " + qs + "." + qt);
    c.exec("DELETE FROM project_tables WHERE id = $1", Params{existing.at(0, 0)});
  }
  std::string ddl = "CREATE TABLE " + qs + "." + qt + " (";
  for (std::size_t j = 0; j < cols.size(); ++j) ddl += (j ? ", " : "") + c.quote_ident(cols[j].name) + " " + cols[j].type;
  c.exec(ddl + ")");
  // Batches of multi-row INSERTs: at most ~30,000 parameters each.
  const std::size_t per = std::max<std::size_t>(1, 30000 / std::max<std::size_t>(1, cols.size()));
  for (std::size_t r0 = 0; r0 < csv.rows.size(); r0 += per) {
    const std::size_t r1 = std::min(csv.rows.size(), r0 + per);
    std::string sql = "INSERT INTO " + qs + "." + qt + " VALUES ";
    Params params;
    params.reserve((r1 - r0) * cols.size());
    for (std::size_t r = r0; r < r1; ++r) {
      sql += r == r0 ? "(" : ", (";
      for (std::size_t j = 0; j < cols.size(); ++j) {
        params.push_back(csv.rows[r][j]);
        sql += (j ? ", $" : "$") + std::to_string(params.size()) + "::" + cols[j].type;
      }
      sql += ")";
    }
    try {
      c.exec(sql, params);
    } catch (const db::PgError& e) {
      throw TableError("bad_request", "rows " + std::to_string(r0 + 2) + "-" + std::to_string(r1 + 1) + ": " + e.what());
    }
  }
  c.exec("GRANT SELECT ON " + qs + "." + qt + " TO " + c.quote_ident(s.role));
  json::Value cj = json::Array{};
  for (const auto& col : cols) {
    json::Value x = json::Object{};
    x.set("name", col.name);
    x.set("type", col.type);
    x.set("source_name", col.source_name);
    cj.push_back(x);
  }
  const auto r = c.exec(std::string("INSERT INTO project_tables (project_id, name, source, source_name, document_id, "
                                    "columns, row_count) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7) RETURNING ") +
                            kInfoColumns,
                        Params{std::to_string(project), name, source, source_name,
                               document_id ? std::optional<std::string>(std::to_string(*document_id)) : std::nullopt,
                               json::dump(cj), std::to_string(csv.rows.size())});
  return row_to_info(r, 0);
}

void drop_document_tables(db::PgConnection& c, std::int64_t project, std::int64_t document_id) {
  const auto r = c.exec("DELETE FROM project_tables WHERE project_id = $1 AND document_id = $2 RETURNING name",
                        Params{std::to_string(project), std::to_string(document_id)});
  if (r.rows() == 0) return;
  if (auto s = find_sandbox(c, project)) {
    for (int i = 0; i < r.rows(); ++i)
      c.exec("DROP TABLE IF EXISTS " + c.quote_ident(s->schema) + "." + c.quote_ident(r.at(i, 0)));
  }
}

TableInfo import_csv(db::PgConnection& c, std::int64_t project, const std::string& name_in,
                     const std::string& file_name, const std::string& csv_text, bool replace) {
  const CsvData csv = parse_csv(csv_text);
  std::string stem = file_name;
  if (const auto slash = stem.find_last_of('/'); slash != std::string::npos) stem = stem.substr(slash + 1);
  if (const auto dot = stem.rfind('.'); dot != std::string::npos && dot > 0) stem = stem.substr(0, dot);
  const std::string name = sanitize_identifier(name_in.empty() ? stem : name_in, "table");

  c.exec("BEGIN");
  try {
    if (c.exec("SELECT 1 FROM projects WHERE id = $1 FOR UPDATE", Params{std::to_string(project)}).rows() == 0)
      throw TableError("not_found", "no project " + std::to_string(project));
    TableInfo info = create_table(c, project, name, "csv", file_name, std::nullopt, csv, replace);
    c.exec("COMMIT");
    return info;
  } catch (...) {
    try {
      c.exec("ROLLBACK");
    } catch (...) {
    }
    throw;
  }
}

std::vector<TableInfo> list_tables(db::PgConnection& c, std::int64_t project) {
  const auto r = c.exec(std::string("SELECT ") + kInfoColumns + " FROM project_tables WHERE project_id = $1 ORDER BY name",
                        Params{std::to_string(project)});
  std::vector<TableInfo> out;
  for (int i = 0; i < r.rows(); ++i) out.push_back(row_to_info(r, i));
  return out;
}

void drop_table(db::PgConnection& c, std::int64_t project, const std::string& name) {
  c.exec("BEGIN");
  try {
    const auto r = c.exec("DELETE FROM project_tables WHERE project_id = $1 AND name = $2 RETURNING id",
                          Params{std::to_string(project), name});
    if (r.rows() == 0) throw TableError("not_found", "no table " + name);
    if (auto s = find_sandbox(c, project))
      c.exec("DROP TABLE IF EXISTS " + c.quote_ident(s->schema) + "." + c.quote_ident(name));
    c.exec("COMMIT");
  } catch (...) {
    try {
      c.exec("ROLLBACK");
    } catch (...) {
    }
    throw;
  }
}

void gc_sandboxes(db::PgConnection& c, bool everything) {
  const std::string prefix = role_prefix(c);
  // Rows whose project is gone are deleted by the cascade; their objects stay.
  std::set<std::string> live_roles, live_schemas;
  if (!everything) {
    const auto r = c.exec("SELECT schema, role FROM table_query_roles");
    for (int i = 0; i < r.rows(); ++i) {
      live_schemas.insert(r.at(i, 0));
      live_roles.insert(r.at(i, 1));
    }
  } else {
    c.exec("DELETE FROM table_query_roles");
    c.exec("DELETE FROM project_tables");
  }
  const auto schemas = c.exec("SELECT nspname FROM pg_namespace WHERE nspname ~ '^tq_p[0-9]+$'");
  for (int i = 0; i < schemas.rows(); ++i) {
    if (!live_schemas.count(schemas.at(i, 0))) drop_sandbox_objects(c, schemas.at(i, 0), "");
  }
  const auto roles = c.exec("SELECT rolname FROM pg_roles WHERE starts_with(rolname, $1)", Params{prefix});
  for (int i = 0; i < roles.rows(); ++i) {
    if (!live_roles.count(roles.at(i, 0))) {
      try {
        drop_sandbox_objects(c, "", roles.at(i, 0));
      } catch (const db::PgError& e) {
        log::warn("tables: could not drop role {}: {}", roles.at(i, 0), e.what());
      }
    }
  }
}

// --- The tool --------------------------------------------------------------------------

namespace {

std::string cell(const std::optional<std::string>& v) {
  if (!v) return "NULL";
  std::string s = *v;
  if (s.size() > 200) {
    std::size_t cut = 200;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
    s = s.substr(0, cut) + "…";
  }
  std::string out;
  for (char c : s) {
    if (c == '|') out += "\\|";
    else if (c == '\n') out += ' ';
    else out += c;
  }
  return out;
}

class TableQueryTool : public Tool {
 public:
  TableQueryTool(std::int64_t project, std::vector<TableInfo> tables) : project_(project), tables_(std::move(tables)) {}
  std::string name() const override { return "table_query"; }
  std::string description() const override {
    std::string d =
        "Run one read-only SQL query (PostgreSQL SELECT or WITH) over this project's tables and get the rows "
        "back. Aggregate in SQL rather than reading whole tables. Tables:";
    std::size_t budget = 2400;
    // Uploaded CSV first, then document tables, larger first: what does not
    // fit is only named by the hint.
    std::vector<const TableInfo*> order;
    for (const auto& t : tables_) order.push_back(&t);
    std::stable_sort(order.begin(), order.end(), [](const TableInfo* a, const TableInfo* b) {
      if ((a->source == "csv") != (b->source == "csv")) return a->source == "csv";
      return a->row_count > b->row_count;
    });
    for (const TableInfo* tp : order) {
      const auto& t = *tp;
      std::string line = "\n- " + t.name + "(";
      for (std::size_t j = 0; j < t.columns.size(); ++j)
        line += (j ? ", " : "") + t.columns[j].name + " " + t.columns[j].type;
      line += "), " + std::to_string(t.row_count) + " rows";
      if (line.size() > budget) {
        d += "\n- ... more tables (query information_schema.columns for their columns)";
        break;
      }
      budget -= line.size();
      d += line;
    }
    return d;
  }
  json::Value parameters() const override {
    return json::parse(R"J({"type": "object", "properties": {
        "sql": {"type": "string", "description": "One SELECT statement", "minLength": 1, "maxLength": 8000}},
      "required": ["sql"], "additionalProperties": false})J");
  }
  ToolResult run(const json::Value& args, const ToolContext& ctx) override {
    std::string sql = trim(args.at("sql").as_string());
    while (!sql.empty() && (sql.back() == ';' || is_space(sql.back()))) sql.pop_back();
    if (sql.empty()) return tool_error("bad_arguments", "the query is empty");
    const auto& ts = ctx.settings.at("table_query");
    const std::int64_t timeout_ms = ts.at("statement_timeout_ms").as_int();
    const std::int64_t max_rows = ts.at("max_rows").as_int();

    std::optional<Sandbox> s;
    try {
      db::PgConnection owner(ctx.conninfo);
      s = find_sandbox(owner, project_);
    } catch (const db::PgError& e) {
      return tool_error("unavailable", std::string("database: ") + e.what());
    }
    if (!s) return tool_error("unavailable", "this project has no tables");
    std::unique_ptr<db::PgConnection> c;
    try {
      c = std::make_unique<db::PgConnection>(role_conninfo(ctx.conninfo, *s));
    } catch (const std::exception& e) {
      log::warn("table_query: cannot connect as {}: {}", s->role, e.what());
      return tool_error("unavailable", "the table sandbox cannot be reached");
    }
    const auto t0 = Clock::now();
    try {
      c->exec("BEGIN READ ONLY");
      c->exec("SET LOCAL statement_timeout = " + std::to_string(timeout_ms));
      c->exec("SET LOCAL search_path = " + c->quote_ident(s->schema) + ", pg_catalog");
      // A subquery: one statement, and only one that returns rows.
      const auto r = c->exec("SELECT * FROM (" + sql + "\n) AS doli_query LIMIT " + std::to_string(max_rows + 1),
                             Params{});
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      c->exec("ROLLBACK");
      const int n = std::min<int>(r.rows(), static_cast<int>(max_rows));
      const bool more = r.rows() > max_rows;
      std::string text = "|";
      json::Value columns = json::Array{};
      for (int j = 0; j < r.columns(); ++j) {
        text += " " + cell(r.column_name(j)) + " |";
        columns.push_back(r.column_name(j));
      }
      text += "\n|";
      for (int j = 0; j < r.columns(); ++j) text += "---|";
      json::Value rows = json::Array{};
      for (int i = 0; i < n; ++i) {
        text += "\n|";
        json::Value row = json::Array{};
        for (int j = 0; j < r.columns(); ++j) {
          const auto v = r.get(i, j);
          text += " " + cell(v) + " |";
          row.push_back(v ? json::Value(*v) : json::Value());
        }
        rows.push_back(row);
      }
      text += "\n\n" + std::to_string(n) + (n == 1 ? " row" : " rows");
      if (more) text += " shown; more rows exist (aggregate or add a LIMIT)";
      ToolResult out;
      clip_text(text, ctx.max_chars);
      out.content = text;
      json::Value d = json::Object{};
      d.set("sql", sql);
      d.set("columns", columns);
      d.set("rows", rows);
      d.set("row_count", static_cast<std::int64_t>(n));
      d.set("more", more);
      d.set("ms", ms);
      out.data = d;
      return out;
    } catch (const db::PgError& e) {
      try {
        c->exec("ROLLBACK");
      } catch (...) {
      }
      std::string msg = e.what();
      if (const auto in = msg.rfind(" [in: "); in != std::string::npos) msg.resize(in);
      if (msg.rfind("ERROR:", 0) == 0) msg = trim(msg.substr(6));
      if (e.sqlstate() == "57014") msg = "the query ran longer than " + std::to_string(timeout_ms) + " ms";
      ToolResult out = tool_error(e.sqlstate() == "57014" ? "timeout" : "sql_error", msg);
      out.data.set("sql", sql);
      out.data.set("sqlstate", e.sqlstate());
      return out;
    }
  }

 private:
  std::int64_t project_;
  std::vector<TableInfo> tables_;
};

}  // namespace

ToolPtr make_table_query_tool(std::int64_t project_id, const std::vector<TableInfo>& tables) {
  return std::make_shared<TableQueryTool>(project_id, tables);
}

}  // namespace doli::server
