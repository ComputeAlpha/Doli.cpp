#pragma once
// The database connection of the calling thread (the generation worker):
// one per thread and conninfo, reconnected when it breaks.

#include <map>
#include <memory>
#include <string>

#include "db/pg.h"

namespace doli::server {

inline db::PgConnection& worker_db(const std::string& conninfo) {
  thread_local std::map<std::string, std::unique_ptr<db::Db>> dbs;
  auto& d = dbs[conninfo];
  if (!d) d = std::make_unique<db::Db>(conninfo);
  return d->conn();
}

}  // namespace doli::server
