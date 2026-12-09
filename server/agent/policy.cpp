#include "agent/policy.h"

#include <algorithm>

#include "agent/tools.h"
#include "common/log.h"

namespace doli::server {

EffortChoice choose_effort(const json::Value& message_effort, bool think_harder, const json::Value& chat_effort,
                           bool project_chat, const json::Value& settings) {
  const auto& re = settings.at("reasoning_effort");
  if (!message_effort.is_null()) return {message_effort, "message"};
  if (think_harder) return {re.at("think_harder"), "think_harder"};
  if (!chat_effort.is_null()) return {chat_effort, "chat"};
  return project_chat ? EffortChoice{re.at("project"), "project"} : EffortChoice{re.at("adhoc"), "adhoc"};
}

json::Value Budget::to_json() const {
  json::Value v = json::Object{};
  v.set("context", context);
  v.set("system_tools", system_tools);
  v.set("retrieved", retrieved);
  v.set("output", output);
  v.set("history", history);
  return v;
}

Budget make_budget(std::int64_t max_ctx, std::int64_t output, const json::Value& settings) {
  const auto& b = settings.at("budget");
  Budget out;
  out.context = max_ctx;
  out.system_tools = b.at("system_tools").as_int();
  out.retrieved = b.at("retrieved").as_int() * max_ctx / 65536;
  out.output = output;
  out.history = std::max<std::int64_t>(0, max_ctx - out.system_tools - out.retrieved - out.output);
  return out;
}

std::optional<std::size_t> summary_split(const std::vector<SummaryMessage>& msgs, std::int64_t history_budget) {
  if (msgs.size() < 2) return std::nullopt;
  std::int64_t total = 0;
  for (const auto& m : msgs) total += m.tokens;
  if (total <= history_budget) return std::nullopt;
  // Walk back from the end; the kept part may start only at a user message.
  const std::int64_t keep_budget = history_budget / 2;
  std::int64_t kept = 0;
  std::size_t split = msgs.size() - 1;  // the current user message, always kept
  kept += msgs.back().tokens;
  for (std::size_t i = msgs.size() - 1; i-- > 0;) {
    kept += msgs[i].tokens;
    if (kept > keep_budget) break;
    if (msgs[i].role == "user") split = i;
  }
  // Keep at least the current turn; summarise only when something is older.
  if (split == 0) return std::nullopt;
  return split;
}

std::string transcript(const std::string& earlier_summary, const std::vector<TranscriptMessage>& msgs) {
  std::string out;
  if (!earlier_summary.empty()) out += "Summary so far:\n" + earlier_summary + "\n\n";
  out += "Conversation:\n";
  for (const auto& m : msgs) {
    std::string content = m.content;
    if (m.role == "tool") {
      clip_text(content, 1500);
      out += "Tool " + m.tool_name + ": " + content + "\n";
    } else {
      clip_text(content, 6000);
      std::string imgs;
      for (int i = 0; i < m.images; ++i) imgs += "[image] ";
      if (m.role == "user") out += "User: " + imgs + content + "\n";
      else if (!content.empty()) out += "Doli: " + content + "\n";
    }
  }
  return out;
}

const char* default_persona() {
  return "You are Doli, a local assistant running entirely on the user's own computer. You are warm, direct, "
         "concise and practical. Help with day-to-day tasks, questions about the user's documents and data, and "
         "explanations of their own project material.\n"
         "Ground your answers: when you use a tool, rely on what it returned and say where facts came from. When "
         "results are empty or weak, say so instead of guessing. Never claim to have done something you did not "
         "do.";
}

const char* default_summary_prompt() {
  return "You write the running summary of a conversation between a user and Doli, an assistant. The summary "
         "replaces the older messages, so keep everything later turns may need: the user's goals, decisions, "
         "facts and numbers given or found (with their sources), open questions and what Doli promised to do. "
         "Drop greetings and repetition. Write plain prose or short bullet points, at most about 400 words, in the "
         "language of the conversation. Reply with the summary only.";
}

json::Value PromptSet::ids_json() const {
  auto id = [](const std::optional<std::int64_t>& v) { return v ? json::Value(*v) : json::Value(); };
  json::Value v = json::Object{};
  v.set("persona", id(persona_id));
  v.set("tools", id(tools_id));
  v.set("summary", id(summary_id));
  return v;
}

std::string PromptSet::key() const {
  return std::to_string(persona_id.value_or(0)) + "." + std::to_string(tools_id.value_or(0));
}

PromptSet load_prompts(db::PgConnection& c) {
  PromptSet p;
  p.persona = default_persona();
  p.summary = default_summary_prompt();
  const auto r = c.exec("SELECT name, id, body FROM prompt_versions WHERE active AND name IN ('persona', 'tools', 'summary')");
  for (int i = 0; i < r.rows(); ++i) {
    const std::string name = r.at(i, 0);
    const std::int64_t id = std::stoll(r.at(i, 1));
    if (name == "persona") {
      p.persona_id = id;
      p.persona = r.at(i, 2);
    } else if (name == "summary") {
      p.summary_id = id;
      p.summary = r.at(i, 2);
    } else {
      try {
        auto d = json::parse(r.at(i, 2));
        if (!d.is_object()) throw std::runtime_error("not an object");
        p.tools_id = id;
        p.tool_descriptions = d;
      } catch (const std::exception& e) {
        log::warn("prompts: tools version {} is not a JSON object of descriptions ({}); using the built-in ones", id,
                  e.what());
      }
    }
  }
  return p;
}

}  // namespace doli::server
