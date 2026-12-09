#pragma once
// One assistant turn of a chat (spec 7.2, 7.3 Generation, 7.6 agent loop):
// the job behind POST /api/chats/{id}/messages. The user message is
// already stored. The job summarises old history when it outgrows its
// budget, then runs rounds: each round is one `generate` on the LLM
// engine; when the model calls tools, the loop validates the arguments,
// runs the tools, stores their results and starts the next round on the
// reused prefix. At most agent.max_tool_rounds rounds run tools; a model
// that still calls tools after that ends the turn with stop_reason
// `tool_limit`. Every round's assistant message, every tool result and
// every run is stored.
//
// Events (SSE `event:` names; data is JSON):
//
//   queue       {job_id, position, waiting}    while waiting (position 1 = next)
//   status      {state, ...}                   waiting_for_engine, switching_mode,
//                                              summarising, summarised, prompt,
//                                              prefill, generating, round {round},
//                                              tool {round, id, name}, saving
//   reasoning   {text}                         reasoning delta
//   token       {text}                         answer delta
//   tool_call   {id, name, arguments, valid, round}   a complete tool call
//   tool_result {id, name, round, ok, content, data, error, ms, tokens, message_id}
//   citation                                   reserved for RAG (M2.3)
//   stats       {...}                          the last round's counts, the
//                                              turn's totals, effort and budget
//   done        {message_id, run_id, run_ids, rounds, stop_reason, ...}
//   error       {code, message, message_id?}   instead of done
//
// The stream ends with exactly one `done` or `error`. Cancellation (the
// cancel endpoint, or the client going away) stops the engine within a
// token, or a tool at its next check; what was generated is stored with
// status `cancelled`.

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
  bool think_harder = false;     // spec 8.3 toggle (settings reasoning_effort.think_harder)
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
  struct Turn;
  bool emit(const std::string& event, const json::Value& data);
  void fail(const std::string& code, const std::string& message, std::int64_t message_id = 0);
  void release();
  void run_turn();
  bool summarise(Turn& t);
  void build_prompt(Turn& t, Prompt& p);

  Serving& s_;
  const TurnRequest req_;
  std::shared_ptr<EventStream> out_;
  std::mutex release_mu_;
  bool released_ = false;
  int last_position_ = -1;
};

}  // namespace doli::server
