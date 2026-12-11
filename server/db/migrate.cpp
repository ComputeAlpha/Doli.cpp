#include "db/migrate.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "common/log.h"

namespace doli::server::db {

namespace detail {
// Generated from server/migrations/*.sql (cmake/DoliEmbedSql.cmake).
struct EmbeddedSql {
  const char* name;
  const char* sql;
};
extern const EmbeddedSql kEmbeddedMigrations[];
extern const std::size_t kEmbeddedMigrationCount;
}  // namespace detail

namespace {
// Arbitrary constant: the advisory lock key held while migrating.
constexpr const char* kLockKey = "7244112931";
}  // namespace

int migration_version(std::string_view name) {
  // NNNN_<name>.sql with at least one digit and a non-empty name.
  std::size_t i = 0;
  int v = 0;
  while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
    if (v > 100'000'000) return -1;
    v = v * 10 + (name[i] - '0');
    ++i;
  }
  if (i == 0 || i >= name.size() || name[i] != '_') return -1;
  if (!name.ends_with(".sql") || name.size() <= i + 1 + 4) return -1;
  return v;
}

std::string migration_checksum(std::string_view sql) {
  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char ch : sql) {
    h ^= ch;
    h *= 1099511628211ull;
  }
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

const std::vector<Migration>& builtin_migrations() {
  static const std::vector<Migration> list = [] {
    std::vector<Migration> out;
    std::set<int> seen;
    for (std::size_t i = 0; i < detail::kEmbeddedMigrationCount; ++i) {
      const auto& e = detail::kEmbeddedMigrations[i];
      const int v = migration_version(e.name);
      if (v <= 0) throw std::logic_error(std::string("bad migration file name: ") + e.name);
      if (!seen.insert(v).second) {
        throw std::logic_error("duplicate migration version " + std::to_string(v));
      }
      out.push_back({v, e.name, e.sql});
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.version < b.version; });
    return out;
  }();
  return list;
}

int schema_version(PgConnection& c) {
  auto r = c.exec("SELECT to_regclass('public.schema_migrations') IS NOT NULL");
  if (r.at(0, 0) != "t") return 0;
  auto v = c.exec("SELECT coalesce(max(version), 0) FROM schema_migrations");
  return std::stoi(v.at(0, 0));
}

MigrateResult migrate(PgConnection& c, const std::vector<Migration>& migrations) {
  c.exec(std::string("SELECT pg_advisory_lock(") + kLockKey + ")");
  struct Unlock {
    PgConnection& c;
    ~Unlock() {
      try {
        c.exec(std::string("SELECT pg_advisory_unlock(") + kLockKey + ")");
      } catch (...) {
        // The lock goes with the session anyway.
      }
    }
  } unlock{c};

  c.exec(
      "CREATE TABLE IF NOT EXISTS schema_migrations ("
      "  version    integer PRIMARY KEY,"
      "  name       text NOT NULL,"
      "  checksum   text NOT NULL,"
      "  applied_at timestamptz NOT NULL DEFAULT now())");

  struct Applied {
    std::string name, checksum;
  };
  std::vector<std::pair<int, Applied>> applied;
  {
    auto r = c.exec("SELECT version, name, checksum FROM schema_migrations ORDER BY version");
    for (int i = 0; i < r.rows(); ++i) {
      applied.push_back({std::stoi(r.at(i, 0)), {r.at(i, 1), r.at(i, 2)}});
    }
  }

  const int known_max = migrations.empty() ? 0 : migrations.back().version;
  for (const auto& [v, a] : applied) {
    auto it = std::find_if(migrations.begin(), migrations.end(),
                           [&](const Migration& m) { return m.version == v; });
    if (it == migrations.end()) {
      throw PgError("database has migration " + a.name + " that this server does not know" +
                    (v > known_max ? " (the schema is newer than this build)" : ""));
    }
    if (migration_checksum(it->sql) != a.checksum) {
      throw PgError("migration " + a.name +
                    " was changed after it was applied; add a new migration instead");
    }
  }

  MigrateResult res;
  for (const auto& m : migrations) {
    const bool done = std::any_of(applied.begin(), applied.end(),
                                  [&](const auto& p) { return p.first == m.version; });
    if (done) continue;
    log::info("db: applying migration {}", m.name);
    c.exec("BEGIN");
    try {
      c.exec(std::string(m.sql));
      c.exec("INSERT INTO schema_migrations (version, name, checksum) VALUES ($1, $2, $3)",
             {std::to_string(m.version), m.name, migration_checksum(m.sql)});
      c.exec("COMMIT");
    } catch (const PgError& e) {
      try {
        c.exec("ROLLBACK");
      } catch (...) {
      }
      throw PgError("migration " + m.name + " failed: " + e.what(), e.sqlstate());
    }
    res.applied.push_back(m.version);
  }
  res.schema_version = schema_version(c);
  return res;
}

}  // namespace doli::server::db
