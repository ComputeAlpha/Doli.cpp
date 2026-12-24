#pragma once
// Turn policy (spec 7.6, 8.2, 8.3): reasoning effort, the context budget,
// which history to summarise, and the prompt versions a turn uses.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "common/json.h"
#include "db/pg.h"

namespace doli::server {

// --- Reasoning effort (spec 8.3) ------------------------------------------------------
//
// First match wins: the message's explicit effort; its "think harder"
// toggle (settings reasoning_effort.think_harder, default high); the
// chat's own effort; the chat type's default (ad hoc low, project medium).
// Every round of a turn uses the turn's effort: the template puts the
// effort before the conversation, so changing it between rounds would
// throw away the reused prefix (decision for M2.2, see the report).

struct EffortChoice {
  json::Value effort;  // a name or a number
  std::string source;  // message, think_harder, chat, project, adhoc
};

EffortChoice choose_effort(const json::Value& message_effort, bool think_harder, const json::Value& chat_effort,
                           bool project_chat, const json::Value& settings);

// --- Context budget (spec 7.6) --------------------------------------------------------
//
// At 64K: system + tools <= 3K, retrieved context <= 12K, output reserve 8K
// (max_tokens), the rest for history. The retrieved share scales with the
// context (6K at 32K, 24K at 128K); the others are fixed. In M2.2 tool
// results are the retrieved context; RAG joins them in M2.3.

struct Budget {
  std::int64_t context = 0, system_tools = 0, retrieved = 0, output = 0, history = 0;
  json::Value to_json() const;
};

Budget make_budget(std::int64_t max_ctx, std::int64_t output, const json::Value& settings);

// --- History summarisation (spec 7.6) -------------------------------------------------
//
// When the history outgrows its share, the oldest turns are summarised into
// a pinned message. The kept part starts at a user message and fits in
// half the share, so a summary is not needed again on the very next turn.

struct SummaryMessage {
  std::int64_t id = 0;
  std::string role;     // user, assistant, tool
  std::int64_t tokens;  // as rendered
};

// The index of the first message to keep (messages before it are
// summarised), or nullopt when nothing can be summarised (the history
// fits, or only the current turn is left). The last message is the
// current user message and is always kept.
std::optional<std::size_t> summary_split(const std::vector<SummaryMessage>& msgs, std::int64_t history_budget);

// The text the summariser reads: the earlier summary, then the messages as
// "User:", "Doli:", "Tool <name>:" lines (long tool results clipped).
struct TranscriptMessage {
  std::string role, content, tool_name;
  int images = 0;
};
std::string transcript(const std::string& earlier_summary, const std::vector<TranscriptMessage>& msgs);

// --- Prompt versions (spec 8.2) -------------------------------------------------------
//
// The active row per name in prompt_versions, else the built-in default:
//   persona  the system prompt (spec 8.1)
//   tools    a JSON object {tool name: description} over the built-in descriptions
//   summary  the summariser's instructions

struct PromptSet {
  std::optional<std::int64_t> persona_id, tools_id, summary_id;
  std::string persona, summary;
  json::Value tool_descriptions;  // object or null
  json::Value ids_json() const;   // {"persona": id|null, ..., "text_hash"} for runs.prompt_versions
  std::string key() const;        // part of the prefix-cache key
};

const char* default_persona();
const char* default_summary_prompt();
// The active versions for a model profile: a version of that profile wins
// over one for every model (profile NULL); the built-in text otherwise.
PromptSet load_prompts(db::PgConnection& c, const std::string& profile = "inkling-2-mini");

}  // namespace doli::server
