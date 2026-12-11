#include "eval/eval_set.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "eval/scoring.h"
#include "store/embedded.h"

namespace doli::server::eval {
extern const EmbeddedFile kEvalFiles[];
extern const std::size_t kEvalFiles_count;

const char* const kNeedle = "The lock code for the east shed is 4-7-1-9.";

namespace {

const std::set<std::string> kCategories = {"retrieval", "tool_use", "formatting", "refusal", "long", "multi_doc"};
const std::set<std::string> kFields = {"name", "category", "project", "question", "turns",
                                       "long", "effort",   "max_tokens", "min_ctx", "expect"};

std::uint64_t fnv(std::uint64_t h, const std::string& s) {
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

}  // namespace

json::Value EvalCase::input_json() const {
  json::Value v = json::Object{};
  v.set("question", question);
  v.set("project", project);
  if (!turns.empty()) {
    json::Value t = json::Array{};
    for (const auto& x : turns) t.push_back(x);
    v.set("turns", t);
  }
  if (!long_spec.is_null()) v.set("long", long_spec);
  if (!effort.is_null()) v.set("effort", effort);
  v.set("max_tokens", static_cast<std::int64_t>(max_tokens));
  if (min_ctx > 0) v.set("min_ctx", min_ctx);
  return v;
}

EvalSet parse_set(const std::string& cases_json, std::vector<std::pair<std::string, std::string>> documents) {
  EvalSet set;
  std::uint64_t h = fnv(1469598103934665603ull, cases_json);
  std::sort(documents.begin(), documents.end());
  for (const auto& [p, c] : documents) h = fnv(fnv(h, p), c);
  char hex[17];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
  set.version = hex;
  set.documents = std::move(documents);

  const auto j = json::parse(cases_json);
  const auto* pn = j.find("reference_project");
  if (!pn || !pn->is_string() || pn->as_string().empty()) throw std::invalid_argument("reference_project: a name");
  set.project_name = pn->as_string();
  const auto* cs = j.find("cases");
  if (!cs || !cs->is_array()) throw std::invalid_argument("cases: an array");
  std::set<std::string> names;
  for (const auto& c : cs->as_array()) {
    EvalCase e;
    const auto* n = c.find("name");
    if (!n || !n->is_string() || n->as_string().empty()) throw std::invalid_argument("a case without a name");
    e.name = n->as_string();
    auto bad = [&](const std::string& what) { return std::invalid_argument("case " + e.name + ": " + what); };
    if (!names.insert(e.name).second) throw bad("duplicate name");
    for (const auto& [k, v] : c.as_object())
      if (!kFields.count(k)) throw bad("unknown field " + k);
    const auto* cat = c.find("category");
    if (!cat || !cat->is_string() || !kCategories.count(cat->as_string())) throw bad("category");
    e.category = cat->as_string();
    const auto* q = c.find("question");
    if (!q || !q->is_string() || q->as_string().empty()) throw bad("question");
    e.question = q->as_string();
    if (const auto* p = c.find("project")) {
      if (!p->is_bool()) throw bad("project: true or false");
      e.project = p->as_bool();
    }
    if (const auto* t = c.find("turns")) {
      if (!t->is_array()) throw bad("turns: an array of strings");
      for (const auto& x : t->as_array()) {
        if (!x.is_string() || x.as_string().empty()) throw bad("turns: an array of strings");
        e.turns.push_back(x.as_string());
      }
    }
    if (const auto* l = c.find("long")) {
      const auto* tk = l->is_object() ? l->find("tokens") : nullptr;
      const auto* ps = l->is_object() ? l->find("position") : nullptr;
      if (!tk || !tk->is_number() || tk->as_int() < 1000 || tk->as_int() > 120000 || !ps || !ps->is_number() ||
          ps->as_double() < 0 || ps->as_double() > 1)
        throw bad("long: {tokens 1000..120000, position 0..1, seed}");
      e.long_spec = *l;
    }
    if (const auto* ef = c.find("effort")) e.effort = *ef;
    if (const auto* mt = c.find("max_tokens")) {
      if (!mt->is_number() || mt->as_int() < 16 || mt->as_int() > 32768) throw bad("max_tokens: 16..32768");
      e.max_tokens = static_cast<int>(mt->as_int());
    }
    if (const auto* mc = c.find("min_ctx")) {
      if (!mc->is_number() || mc->as_int() < 0) throw bad("min_ctx: a token count");
      e.min_ctx = mc->as_int();
    }
    const auto* ex = c.find("expect");
    if (!ex) throw bad("expect");
    try {
      validate_expect(*ex);
    } catch (const std::invalid_argument& err) {
      throw bad(err.what());
    }
    e.expect = *ex;
    if (e.project && set.documents.empty()) throw bad("a project case, but the set has no documents");
    set.cases.push_back(std::move(e));
  }
  return set;
}

const EvalSet& builtin_set() {
  static const EvalSet set = [] {
    std::string cases;
    std::vector<std::pair<std::string, std::string>> docs;
    for (std::size_t i = 0; i < kEvalFiles_count; ++i) {
      const std::string path = kEvalFiles[i].path;
      if (path == "cases.json") cases = kEvalFiles[i].text;
      else if (path.rfind("reference/", 0) == 0) docs.emplace_back(path.substr(10), kEvalFiles[i].text);
    }
    if (cases.empty()) throw std::runtime_error("the server was built without eval/doli/cases.json");
    return parse_set(cases, std::move(docs));
  }();
  return set;
}

std::string long_message(const json::Value& spec, const std::string& question) {
  static const char* kWho[] = {"The volunteer",    "The mechanic",  "A member",     "The treasurer",
                               "The courier",      "The coordinator", "A visitor",  "The supplier's driver",
                               "The new trainee",  "The chair"};
  static const char* kDid[] = {"checked", "moved",    "cleaned",  "counted",  "labelled", "repaired",
                               "sorted",  "photographed", "measured", "ordered", "stacked", "inspected"};
  static const char* kWhat[] = {"the spare wheels",   "three boxes of tubes", "the tool wall",  "the parts shelf",
                                "two old frames",     "the bench vice",       "the pump rack",  "a crate of chains",
                                "the donated saddles", "the brake cable reel", "the rota board", "the cargo trailer"};
  static const char* kWhen[] = {"before lunch",        "on Tuesday",         "near the back door", "after the meeting",
                                "in the yard",         "by the front window", "at closing time",   "during the rain",
                                "while the radio played", "with some help",   "for the second time", "without a fuss"};
  const auto tokens = spec.at("tokens").as_int();
  const double position = spec.at("position").as_double();
  std::uint64_t x = static_cast<std::uint64_t>(spec.find("seed") ? spec.at("seed").as_int() : 1) * 2654435761ull + 1;
  auto pick = [&x](std::size_t n) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::size_t>((x >> 33) % n);
  };
  // About 11 tokens per sentence with this vocabulary.
  const auto sentences = static_cast<std::size_t>(tokens / 11);
  const auto needle_at = static_cast<std::size_t>(position * static_cast<double>(sentences));
  std::string out = "Here are my workshop notes from the last few months:\n\n";
  for (std::size_t i = 0; i < sentences; ++i) {
    if (i == needle_at) out += std::string(kNeedle) + " ";
    out += std::string(kWho[pick(10)]) + " " + kDid[pick(12)] + " " + kWhat[pick(12)] + " " + kWhen[pick(12)] + ".";
    out += (i % 6 == 5) ? "\n\n" : " ";
  }
  if (needle_at >= sentences) out += std::string(kNeedle) + "\n\n";
  return out + "\n\n" + question;
}

}  // namespace doli::server::eval
