#pragma once

// Schema migrations (spec 7.7).
//
// Migrations are the files server/migrations/NNNN_name.sql, compiled into
// the binary at build time so the schema always matches the server that
// runs it. They are applied in order, each in its own transaction, under an
// advisory lock so two servers cannot migrate at once. schema_migrations
// records each applied version with a checksum; a changed checksum for an
// applied migration is an error (write a new migration instead).

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "db/pg.h"

namespace doli::server::db {

struct Migration {
  int version = 0;
  std::string name;  // file name, e.g. "0001_initial.sql"
  std::string_view sql;
};

// The migrations built into this binary, sorted by version.
const std::vector<Migration>& builtin_migrations();

// Parses "NNNN_name.sql" into a version; -1 when the name does not match.
int migration_version(std::string_view file_name);

// FNV-1a 64-bit of the SQL text, as 16 hex digits.
std::string migration_checksum(std::string_view sql);

struct MigrateResult {
  std::vector<int> applied;  // versions applied by this call
  int schema_version = 0;    // highest version present afterwards
};

// Applies every migration not yet in schema_migrations (throws PgError).
// Fails when the database holds a migration this binary does not know
// (a newer schema) or one whose checksum differs.
MigrateResult migrate(PgConnection& c, const std::vector<Migration>& migrations);

// Highest applied version, 0 for an empty database.
int schema_version(PgConnection& c);

}  // namespace doli::server::db
