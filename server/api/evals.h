#pragma once
// Evaluation (spec 8.4, M2.4; not in the spec 7.3 table, which predates it):
//
//   GET  /api/evals                     the compiled-in set (version, cases), the runner's
//                                       status and the last 20 runs with their summaries
//   POST /api/evals/runs                {categories?, cases?, configs?: [{kv_precision}]}
//                                       -> 202 {id}; 409 eval_running when one runs
//   GET  /api/evals/runs/{id}           the run and every result (case, config, passed,
//                                       score, answer, checks, timings)
//   POST /api/evals/runs/{id}/cancel    202; 409 when that run is not running
//
// Runs go through the generation queue like chats, one case at a time
// (eval/runner.h).

#include "api/http.h"

namespace doli::server {

void register_eval_routes(AppContext& ctx);

}  // namespace doli::server
