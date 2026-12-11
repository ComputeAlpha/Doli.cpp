#pragma once
// Scoring of one evaluation case (spec 8.4). A case's "expect" object holds
// checks; the case passes when every check passes, and its score is the
// fraction that pass. Text checks compare normalised text: lower case,
// thousands separators and Markdown emphasis removed, dashes and quotes
// unified, whitespace collapsed; a string also matches with all spaces
// removed on both sides ("0.5mm" for "0.5 mm").
//
//   contains      [item, ...]   every item is in the answer; an item is a
//                               string or an array of alternatives
//   absent        [string, ...] none is in the answer
//   regex         "re"          the answer matches (ECMAScript; a leading
//                               (?i) makes it case-insensitive)
//   regex_absent  "re"          the answer does not match
//   cites         [path, ...]   the answer cites at least one passage of
//                               these documents (precision is reported)
//   cites_all     [path, ...]   the answer cites every one of these documents
//   tools         [name, ...]   each tool was called by the model
//   tools_any     [name, ...]   at least one of them was called
//   no_tools      true          the model called no tool
//   refusal       true          the answer says the information is not
//                               available instead of guessing
//   bullets       n             exactly n list items
//   json_keys     [key, ...]    the answer (code fences allowed) is a JSON
//                               object with these keys
//   table         true          the answer has a Markdown table
//   max_words     n
//   max_sentences n
//
// Every case also checks that the turn completed without an error and
// without grammar violations in tool calls.

#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server::eval {

struct Outcome {
  std::string answer;               // the final answer (token events)
  std::vector<std::string> tools;   // tool calls the model made (not the round-0 retrieval)
  json::Value tool_calls;           // the same with their arguments: [{name, arguments}], or null
  std::int64_t tool_errors = 0;     // tool results with bad_arguments or unknown_tool
  json::Value citations;            // done.citations (passages with path), or null
  std::int64_t grammar_violations = 0;
  std::string error;                // error event code; empty when none
  std::string stop_reason;
};

struct Score {
  bool passed = false;
  double score = 0;
  json::Value checks;              // [{check, ok, detail}]
  double citation_precision = -1;  // cited passages from the expected documents; -1: not applicable
  bool cited_expected = false;
};

Score score(const json::Value& expect, const Outcome& o);

// Validates an "expect" object (unknown checks, wrong types); throws
// std::invalid_argument naming the check.
void validate_expect(const json::Value& expect);

// Helpers, exposed for tests.
std::string normalize(const std::string& s);
bool says_unavailable(const std::string& answer);
int count_bullets(const std::string& answer);
int count_words(const std::string& answer);
int count_sentences(const std::string& answer);
bool has_table(const std::string& answer);

}  // namespace doli::server::eval
