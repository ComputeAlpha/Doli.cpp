#pragma once

// A small synchronous libpq wrapper for startup work (migrations) and tests.
// Request handling uses Drogon's asynchronous client instead (db/db.h).

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

struct pg_conn;
struct pg_result;

namespace doli::server::db {

class PgError : public std::runtime_error {
 public:
  PgError(const std::string& msg, std::string sqlstate = {})
      : std::runtime_error(msg), sqlstate_(std::move(sqlstate)) {}
  const std::string& sqlstate() const noexcept { return sqlstate_; }

 private:
  std::string sqlstate_;
};

// A query result: text values, NULL as nullopt.
class PgResult {
 public:
  explicit PgResult(pg_result* r) noexcept : r_(r) {}
  ~PgResult();
  PgResult(PgResult&& o) noexcept : r_(o.r_) { o.r_ = nullptr; }
  PgResult& operator=(PgResult&&) = delete;
  PgResult(const PgResult&) = delete;
  PgResult& operator=(const PgResult&) = delete;

  int rows() const noexcept;
  int columns() const noexcept;
  std::optional<std::string> get(int row, int col) const;
  // The value, or throws when it is NULL.
  std::string at(int row, int col) const;

 private:
  pg_result* r_;
};

class PgConnection {
 public:
  // Connects (throws PgError). conninfo is a libpq connection string.
  explicit PgConnection(const std::string& conninfo);
  ~PgConnection();
  PgConnection(const PgConnection&) = delete;
  PgConnection& operator=(const PgConnection&) = delete;

  // Runs one or more statements without parameters (simple protocol).
  PgResult exec(const std::string& sql);
  // Runs one statement with text parameters ($1, $2, ...).
  PgResult exec(const std::string& sql, const std::vector<std::optional<std::string>>& params);

  // Quotes an identifier (for database names in CREATE/DROP DATABASE).
  std::string quote_ident(const std::string& name);

 private:
  PgResult check(pg_result* r, const std::string& sql);
  pg_conn* c_ = nullptr;
};

}  // namespace doli::server::db
