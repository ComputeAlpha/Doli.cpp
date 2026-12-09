#pragma once
// Runs, telemetry and analytics (spec 6.2, 6.3, 7.3):
//
//   GET  /api/runs                     ?chat_id=&kind=&limit=&offset=
//   GET  /api/runs/{id}                the run, its message, aggregates (loop, throughput)
//   GET  /api/runs/{id}/frames         ?start=&count=  raw token frames (application/octet-stream,
//                                        2,000 bytes each, docs/contracts/telemetry.md); headers
//                                        X-Frame-Size, X-Frame-Start, X-Frame-Count, X-Frame-Total
//   POST /api/runs/{id}/replay         queued re-run with the recorded tokens and seed (gen/control_jobs.h)
//   GET  /api/analytics/experts        merged expert histograms
//   GET  /api/analytics/loop           loop deltas, pass-to-pass routing overlap, entropy
//   GET  /api/analytics/throughput     per-stage time per token, speculative, spill
//   GET  /api/analytics/coactivation   ?visit= (or layer=&pass=) &top=  from the traces
//     filters for all four: run_id, chat_id, project_id, from, to (ISO times), kind (default chat),
//     limit (runs; default 1000, coactivation 50)
//   GET  /api/live                     SSE: frame (decimated), stats (1 Hz) (telemetry/live.h)

#include "api/http.h"

namespace doli::server {

void register_run_routes(AppContext& ctx);

}  // namespace doli::server
