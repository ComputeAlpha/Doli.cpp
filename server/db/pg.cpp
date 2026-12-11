#include "db/pg.h"

#include <sys/socket.h>

#include <cerrno>

#include <libpq-fe.h>

namespace doli::server::db {

PgResult::~PgResult() {
  if (r_ != nullptr) PQclear(r_);
}

int PgResult::rows() const noexcept { return r_ != nullptr ? PQntuples(r_) : 0; }
int PgResult::columns() const noexcept { return r_ != nullptr ? PQnfields(r_) : 0; }

std::optional<std::string> PgResult::get(int row, int col) const {
  if (row < 0 || row >= rows() || col < 0 || col >= columns()) {
    throw PgError("result index out of range");
  }
  if (PQgetisnull(r_, row, col) != 0) return std::nullopt;
  return std::string(PQgetvalue(r_, row, col), static_cast<std::size_t>(PQgetlength(r_, row, col)));
}

std::string PgResult::at(int row, int col) const {
  auto v = get(row, col);
  if (!v) throw PgError("unexpected NULL in result");
  return *v;
}

std::string PgResult::column_name(int col) const { return PQfname(r_, col); }

unsigned PgResult::column_type(int col) const { return PQftype(r_, col); }

PgConnection::PgConnection(const std::string& conninfo) : conninfo_(conninfo) { connect(); }

void PgConnection::connect() {
  if (c_ != nullptr) PQfinish(c_);
  c_ = PQconnectdb(conninfo_.c_str());
  if (c_ == nullptr) throw PgError("libpq: out of memory");
  if (PQstatus(c_) != CONNECTION_OK) {
    std::string msg = PQerrorMessage(c_);
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == ' ')) msg.pop_back();
    PQfinish(c_);
    c_ = nullptr;
    throw PgError("cannot connect to PostgreSQL (" + conninfo_ + "): " + msg, "08006");
  }
  // Keep NOTICEs (e.g. "extension already exists") out of stderr.
  PQsetNoticeProcessor(c_, [](void*, const char*) {}, nullptr);
}

void PgConnection::ensure_alive() {
  if (c_ != nullptr && alive()) return;  // alive() is true mid-transaction: the statement reports any error
  connect();
}

PgConnection::~PgConnection() {
  if (c_ != nullptr) PQfinish(c_);
}

PgResult PgConnection::check(pg_result* r, const std::string& sql) {
  const auto status = PQresultStatus(r);
  if (status == PGRES_COMMAND_OK || status == PGRES_TUPLES_OK) return PgResult(r);
  std::string state;
  if (r != nullptr) {
    if (const char* s = PQresultErrorField(r, PG_DIAG_SQLSTATE)) state = s;
  }
  std::string msg = r != nullptr ? PQresultErrorMessage(r) : PQerrorMessage(c_);
  while (!msg.empty() && (msg.back() == '\n' || msg.back() == ' ')) msg.pop_back();
  if (r != nullptr) PQclear(r);
  std::string head = sql.substr(0, 80);
  for (auto& ch : head) {
    if (ch == '\n') ch = ' ';
  }
  throw PgError(msg + " [in: " + head + (sql.size() > 80 ? "…" : "") + "]", state);
}

PgResult PgConnection::exec(const std::string& sql) {
  ensure_alive();
  return check(PQexec(c_, sql.c_str()), sql);
}

PgResult PgConnection::exec(const std::string& sql,
                            const std::vector<std::optional<std::string>>& params) {
  ensure_alive();
  std::vector<const char*> values;
  values.reserve(params.size());
  for (const auto& p : params) values.push_back(p ? p->c_str() : nullptr);
  return check(PQexecParams(c_, sql.c_str(), static_cast<int>(values.size()), nullptr, values.data(),
                            nullptr, nullptr, 0),
               sql);
}

std::string PgConnection::quote_ident(const std::string& name) {
  ensure_alive();
  char* q = PQescapeIdentifier(c_, name.c_str(), name.size());
  if (q == nullptr) throw PgError(PQerrorMessage(c_));
  std::string out(q);
  PQfreemem(q);
  return out;
}

bool PgConnection::ok() const noexcept { return c_ && PQstatus(c_) == CONNECTION_OK; }

bool PgConnection::alive() noexcept {
  if (!ok()) return false;
  if (PQtransactionStatus(c_) != PQTRANS_IDLE) return true;  // mid-transaction: the caller sees any error
  // A closed socket reads as end of file. A server that shuts down first
  // sends an error message, which one read takes in without the end of
  // file behind it: peek at the socket after reading what is pending.
  if (PQconsumeInput(c_) == 0 || PQstatus(c_) != CONNECTION_OK) return false;
  char byte;
  const ssize_t n = ::recv(PQsocket(c_), &byte, 1, MSG_PEEK | MSG_DONTWAIT);
  if (n == 0) return false;                                       // end of file
  if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) return false;
  return true;
}

PgConnection& Db::conn() {
  if (!c_) c_ = std::make_unique<PgConnection>(conninfo_);
  return *c_;
}

}  // namespace doli::server::db
