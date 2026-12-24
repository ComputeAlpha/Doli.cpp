#pragma once
// The OpenAI-compatible endpoint for coding agents (qwen4_spec 9.3, V0;
// docs/contracts/openai.md):
//
//   GET  /v1/models              the served model
//   GET  /v1/models/{id}
//   POST /v1/chat/completions    Chat Completions, streaming (SSE) or not,
//                                with tool calls and image input
//
// Requests share the generation queue with chat turns and run in the
// model's API context mode (settings api.*). Runs are recorded with source
// "api" and no chat.

#include "api/http.h"

namespace doli::server {

void register_openai_routes(AppContext& ctx);

}  // namespace doli::server
