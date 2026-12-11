#pragma once
// table_query (spec 7.5; P2-a decided 2026-12-09): read-only SQL over a
// project's tables. M2.2 loads CSV files; M2.3 adds the Markdown tables of
// ingested documents (source 'markdown').
//
// Each project gets a schema (tq_p<project>) for its tables and a login
// role that can read only that schema. Queries run on a separate
// connection made as that role, in a read-only transaction with a
// statement timeout and a row cap. A separate login (rather than SET ROLE
// on the server's own connection) matters: SQL can call
// set_config('role', ...) back to the session user mid-statement, but it
// can never become a role its session user is not a member of.
//
// Setting up a sandbox needs the CREATEROLE attribute on the database user
// (deploy/postgres.md). Without it sandbox_supported() is false and the
// tool is not offered.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "agent/tools.h"
#include "db/pg.h"

namespace doli::server {

class TableError : public std::runtime_error {
 public:
  TableError(std::string code, const std::string& msg) : std::runtime_error(msg), code_(std::move(code)) {}
  // bad_request, not_found, conflict, unavailable
  const std::string& code() const noexcept { return code_; }

 private:
  std::string code_;
};

struct CsvData {
  std::vector<std::string> header;
  std::vector<std::vector<std::optional<std::string>>> rows;  // empty fields are nullopt
  char delimiter = ',';
};

// RFC 4180 with ',' ';' or tab (detected from the header line), a UTF-8
// BOM, CRLF and quoted newlines. Throws TableError(bad_request).
CsvData parse_csv(const std::string& text);

struct TableColumn {
  std::string name;         // SQL name
  std::string type;         // bigint, double precision, boolean, date, timestamp, timestamptz, text
  std::string source_name;  // the header as written
};

// Lower-case [a-z0-9_], not starting with a digit, at most 63 bytes, and not
// a common SQL keyword (those get a trailing '_').
std::string sanitize_identifier(const std::string& s, const std::string& fallback);
std::vector<TableColumn> infer_columns(const CsvData& csv);

struct TableInfo {
  std::int64_t id = 0, project_id = 0, row_count = 0;
  std::string name, source, source_name;
  std::vector<TableColumn> columns;
  json::Value to_json() const;
};

bool sandbox_supported(db::PgConnection& c);

// Creates (or replaces) a table from CSV text, in one transaction.
// `name` empty: from the file name. Throws TableError or db::PgError.
TableInfo import_csv(db::PgConnection& c, std::int64_t project_id, const std::string& name,
                     const std::string& file_name, const std::string& csv, bool replace);
// Within the caller's transaction: creates a table from parsed rows
// (CSV, or a Markdown table of a document: source "markdown").
TableInfo create_table(db::PgConnection& c, std::int64_t project_id, const std::string& name, const std::string& source,
                       const std::string& source_name, std::optional<std::int64_t> document_id, const CsvData& data,
                       bool replace);
// Within the caller's transaction: drops a document's Markdown tables.
void drop_document_tables(db::PgConnection& c, std::int64_t project_id, std::int64_t document_id);
std::vector<TableInfo> list_tables(db::PgConnection& c, std::int64_t project_id);
void drop_table(db::PgConnection& c, std::int64_t project_id, const std::string& name);

// Drops the schemas and roles of projects that no longer exist. With
// everything=true, drops all of this database's sandboxes (tests, before
// dropping the database: roles are cluster-wide).
void gc_sandboxes(db::PgConnection& c, bool everything = false);

// The tool for one project; its description lists the tables.
ToolPtr make_table_query_tool(std::int64_t project_id, const std::vector<TableInfo>& tables);

}  // namespace doli::server
