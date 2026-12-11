#pragma once

// A small synchronous libpq wrapper for startup work (migrations) and tests.
// Request handling uses Drogon's asynchronous client instead (db/db.h).

#include <memory>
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
  std::string column_name(int col) const;
  unsigned column_type(int col) const;  // the type OID

 private:
  pg_result* r_;
};

class PgConnection {
 public:
  // Connects (throws PgError). conninfo is a libpq connection string.
  // Outside a transaction, a statement first checks that the server has not
  // closed the connection (alive()) and connects again if it has, so a
  // connection held across a PostgreSQL restart heals on its next use. A
  // statement that fails is never retried.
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

  // False once the connection is broken (server restart, network).
  bool ok() const noexcept;
  // Like ok(), and also notices a socket the server closed while the
  // connection sat idle (PostgreSQL restarted): reads what is pending
  // without blocking. Outside a transaction only.
  bool alive() noexcept;

 private:
  PgResult check(pg_result* r, const std::string& sql);
  void connect();       // throws PgError; c_ is null on failure
  void ensure_alive();  // reconnects when idle and closed by the server
  std::string conninfo_;
  pg_conn* c_ = nullptr;
};

// A connection for one thread, created on first use; the connection itself
// reconnects in place (references to it stay valid). A failed statement is
// not retried: the caller sees the error, and the next statement reconnects.
class Db {
 public:
  explicit Db(std::string conninfo) : conninfo_(std::move(conninfo)) {}
  PgConnection& conn();  // throws PgError when the server is unreachable
  const std::string& conninfo() const noexcept { return conninfo_; }

 private:
  std::string conninfo_;
  std::unique_ptr<PgConnection> c_;
};

}  // namespace doli::server::db
