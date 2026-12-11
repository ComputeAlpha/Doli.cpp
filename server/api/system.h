#pragma once
// System, settings and prompts (spec 7.3):
//
//   GET  /api/system                   server, engines (+ the LLM's status: mode, plan), devices, queue
//   POST /api/system/engine/restart    {role?: "llm" | "aux", now?: bool}
//                                        llm waits its turn in the queue unless now = true
//   POST /api/system/context-mode      {mode: "32k" | "64k" | "128k", drafter?: bool}
//                                        queued; answers when the engine is rebuilt
//   GET  /api/settings                 secrets hidden (web_search.api_key_set)
//   PUT  /api/settings                 partial; applies at once what it can:
//                                        context_mode / drafter -> mode switch (queued)
//                                        telemetry.tier_b_every -> engine restart (queued)
//                                        telemetry.live_fps     -> the live feed
//   GET  /api/prompts                  ?name=
//   POST /api/prompts                  {name, body, note?, activate?: bool}
//   POST /api/prompts/{id}/activate

#include "api/http.h"

namespace doli::server {

void register_system_routes(AppContext& ctx);

}  // namespace doli::server
