#pragma once
// One /v1/chat/completions request on the generation queue (qwen4_spec 9.3).
//
// Pass-through: the client owns the system prompt and the tools; Doli's
// persona, retrieval and agent loop do not apply. The request runs in the
// model's API context mode (settings api.context_mode; Qwen4 1m), switching
// the engine up when it holds a smaller mode, never down. The run is
// recorded with source "api" and no chat, with its telemetry.

#include <memory>

#include "chat/openai.h"
#include "gen/queue.h"
#include "gen/serving.h"

namespace doli::server {

// Where the answer goes: SSE chunks for a stream, one body otherwise.
class ApiOutput {
 public:
  virtual ~ApiOutput() = default;
  // Stream: one `data:` line. False when the client is gone.
  virtual bool chunk(const json::Value& c) = 0;
  // Non-streaming: the whole completion.
  virtual void complete(const json::Value& completion) = 0;
  // An error (OpenAI's error body): before anything was sent, the HTTP
  // status; in a stream, an error chunk.
  virtual void fail(int status, const json::Value& body) = 0;
  // Stream: `data: [DONE]` and close. Called once, last.
  virtual void end() = 0;
};

class ApiTurnJob : public Job {
 public:
  // `images`: the engine image objects for the request's image parts, in order.
  ApiTurnJob(Serving& s, openai::ChatRequest req, json::Value images, std::int64_t image_tokens,
             std::shared_ptr<ApiOutput> out);

  const char* kind() const override { return "api"; }
  json::Value describe() const override;
  void run() override;
  void dropped() override;

 private:
  void run_request();

  Serving& s_;
  openai::ChatRequest req_;
  json::Value images_;
  std::int64_t image_tokens_ = 0;
  std::shared_ptr<ApiOutput> out_;
};

}  // namespace doli::server
