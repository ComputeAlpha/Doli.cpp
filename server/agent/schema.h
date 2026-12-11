#pragma once
// Tool argument validation against the declared JSON Schema (spec 7.6;
// decision 2026-12-08: the engine grammar checks JSON syntax and the tool
// name, the server checks the arguments).
//
// The subset tool declarations use: type (one or a list), properties,
// required, additionalProperties (bool), enum, minimum, maximum,
// minLength, maxLength, items, minItems, maxItems. "integer" accepts
// integral numbers (3.0). Other keywords (description, default, ...) are
// ignored.

#include <string>

#include "common/json.h"

namespace doli::server {

// Empty when `value` matches `schema`; else the first problem, with a path
// ("args.k: must be an integer").
std::string schema_error(const json::Value& value, const json::Value& schema, const std::string& path = "args");

}  // namespace doli::server
