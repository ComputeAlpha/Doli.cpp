#pragma once
// One assistant turn of a chat (spec 7.2, 7.3 Generation): the job behind
// POST /api/chats/{id}/messages. The user message is already stored; the
// job builds the prompt, runs `generate` on the LLM engine, streams the
// events, and stores the assistant message and the run.
//
// Events (SSE `event:` names; data is JSON):
//
//   queue       {job_id, position, waiting}    while waiting (position 1 = next)
//   status      {state, ...}                   waiting_for_engine, switching_mode,
//                                              prompt, prefill, generating, saving
//   reasoning   {text}                         reasoning delta
//   token       {text}                         answer delta
//   tool_call   {id, name, arguments, valid}   a complete tool call
//   tool_result, citation                      reserved for the agent loop (M2.2) and RAG (M2.3)
//   stats       {...}                          token counts and timings, before done
//   done        {message_id, run_id, stop_reason, ...}
//   error       {code, message, message_id?}   instead of done
//
// The stream ends with exactly one `done` or `error`. Cancellation (the
// cancel endpoint, or the client going away) stops the engine within a
// token; what was generated is stored with status `cancelled`.

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common/json.h"
#include "gen/queue.h"
#include "gen/serving.h"

namespace doli::server {

struct TurnRequest {
  std::int64_t chat_id = 0;
  std::int64_t user_message_id = 0;
  json::Value sampling;          // validated overrides, or null
  std::optional<int> max_tokens;
  json::Value reasoning_effort;  // override, or null
};

class ChatTurnJob : public Job {
 public:
  // The chat must already be claimed in s.busy; the job releases it.
  ChatTurnJob(Serving& s, TurnRequest req, std::shared_ptr<EventStream> out);
  ~ChatTurnJob() override;

  const char* kind() const override { return "chat"; }
  json::Value describe() const override;
  void run() override;
  void dropped() override;
  void queued(int position, int waiting) override;

 private:
  struct Prompt;
  bool emit(const std::string& event, const json::Value& data);
  void fail(const std::string& code, const std::string& message, std::int64_t message_id = 0);
  void release();
  void run_turn();

  Serving& s_;
  const TurnRequest req_;
  std::shared_ptr<EventStream> out_;
  std::mutex release_mu_;
  bool released_ = false;
  int last_position_ = -1;
};

}  // namespace doli::server
