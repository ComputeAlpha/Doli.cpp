#pragma once
// The evaluation set (spec 8.4): eval/doli/cases.json and the reference
// project's documents (eval/doli/reference), compiled into the server so a
// result always names the set it ran (set_version, a hash of the files).
//
// A case:
//   name, category    unique name; retrieval, tool_use, formatting,
//                     refusal, long or multi_doc
//   project           true: asked in a chat of the reference project
//   question          the message that is scored
//   turns             earlier user messages, answered first, not scored
//   long              {tokens, position, seed}: the question follows that
//                     many tokens (estimated) of generated notes with one
//                     needle sentence at `position` (0..1)
//   effort            reasoning effort override (default: the chat type's)
//   max_tokens        default 2048
//   min_ctx           skipped (and listed) in configurations whose context
//                     is smaller
//   expect            checks (eval/scoring.h)

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/json.h"

namespace doli::server::eval {

struct EvalCase {
  std::string name, category, question;
  std::vector<std::string> turns;
  bool project = false;
  json::Value long_spec;  // null or {tokens, position, seed}
  json::Value effort;     // null or a name/number
  int max_tokens = 2048;
  std::int64_t min_ctx = 0;
  json::Value expect;
  json::Value input_json() const;  // stored in eval_cases.input
};

struct EvalSet {
  std::string version;       // fnv-1a of every file, hex
  std::string project_name;  // the reference project
  std::vector<EvalCase> cases;
  std::vector<std::pair<std::string, std::string>> documents;  // path, content
};

// Parses a set; throws std::invalid_argument naming the case and field.
EvalSet parse_set(const std::string& cases_json, std::vector<std::pair<std::string, std::string>> documents);

// The compiled-in set.
const EvalSet& builtin_set();

// The text of a long case: generated notes of about `tokens` tokens with the
// needle sentence at `position`, then the question.
std::string long_message(const json::Value& spec, const std::string& question);
extern const char* const kNeedle;

}  // namespace doli::server::eval
