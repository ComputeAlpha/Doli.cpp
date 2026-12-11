#pragma once

// GET /api/health: server, database and engine state in one call.
//
//   {"status": "ok" | "degraded",
//    "server":   {"version", "git_revision", "pid", "uptime_s"},
//    "database": {"ok", "latency_ms", "schema_version", "error"},
//    "engines":  {"llm": EngineStatus, "aux": EngineStatus}}
//
// Always 200 while the server runs; "degraded" when the database does not
// answer or an enabled engine is not ready. GET /api/system (M2.1) carries
// the placement plan and devices.

#include "api/http.h"

namespace doli::server {

void register_health_routes(AppContext& ctx);

}  // namespace doli::server
