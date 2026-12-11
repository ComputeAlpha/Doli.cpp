#include "eval/scoring.h"

#include <algorithm>
#include <cctype>
#include <regex>
#include <set>
#include <stdexcept>

namespace doli::server::eval {

namespace {

// UTF-8 sequences folded to ASCII before matching.
const std::pair<const char*, const char*> kFold[] = {
    {"\xE2\x80\x93", "-"},  {"\xE2\x80\x94", "-"},  {"\xE2\x88\x92", "-"},  // en, em dash, minus
    {"\xE2\x80\x98", "'"},  {"\xE2\x80\x99", "'"},                          // single quotes
    {"\xE2\x80\x9C", "\""}, {"\xE2\x80\x9D", "\""},                         // double quotes
    {"\xC2\xA0", " "},      {"\xE2\x80\xAF", " "},  {"\xE2\x80\x89", " "},  // no-break, thin spaces
};

std::string fold(std::string s) {
  for (const auto& [from, to] : kFold) {
    const std::string f = from;
    for (std::size_t p = 0; (p = s.find(f, p)) != std::string::npos;) {
      s.replace(p, f.size(), to);
      p += std::char_traits<char>::length(to);
    }
  }
  return s;
}

std::string no_spaces(const std::string& s) {
  std::string out;
  for (char c : s)
    if (c != ' ') out += c;
  return out;
}

bool has(const std::string& norm_answer, const std::string& item) {
  const std::string n = normalize(item);
  if (n.empty()) return true;
  return norm_answer.find(n) != std::string::npos || no_spaces(norm_answer).find(no_spaces(n)) != std::string::npos;
}

std::regex make_regex(std::string re) {
  auto flags = std::regex::ECMAScript;
  if (re.rfind("(?i)", 0) == 0) {
    re = re.substr(4);
    flags |= std::regex::icase;
  }
  return std::regex(re, flags);
}

std::string strip_fences(std::string s) {
  auto trim = [](std::string& t) {
    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();
    std::size_t i = 0;
    while (i < t.size() && std::isspace(static_cast<unsigned char>(t[i]))) ++i;
    t.erase(0, i);
  };
  trim(s);
  if (s.rfind("```", 0) == 0) {
    const auto nl = s.find('\n');
    const auto end = s.rfind("```");
    if (nl != std::string::npos && end != std::string::npos && end > nl) s = s.substr(nl + 1, end - nl - 1);
    trim(s);
  }
  return s;
}

std::vector<std::string> lines_of(const std::string& s) {
  std::vector<std::string> out;
  std::size_t a = 0;
  while (a <= s.size()) {
    const auto b = s.find('\n', a);
    out.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
    if (b == std::string::npos) break;
    a = b + 1;
  }
  return out;
}

const std::set<std::string> kChecks = {"contains", "absent",    "regex",    "regex_absent", "cites", "cites_all",
                                       "tools",    "tools_any", "no_tools", "refusal",      "bullets",
                                       "json_keys", "table",    "max_words", "max_sentences"};

}  // namespace

std::string normalize(const std::string& in) {
  const std::string s = fold(in);
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    // Thousands separators: "2,925.20" -> "2925.20".
    if (c == ',' && i > 0 && i + 3 < s.size() + 0 && std::isdigit(static_cast<unsigned char>(s[i - 1])) &&
        std::isdigit(static_cast<unsigned char>(s[i + 1])) && std::isdigit(static_cast<unsigned char>(s[i + 2])) &&
        std::isdigit(static_cast<unsigned char>(s[i + 3])) &&
        (i + 4 >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i + 4]))))
      continue;
    if (c == '*' || c == '`') continue;  // emphasis, code spans
    if (std::isspace(static_cast<unsigned char>(c))) {
      if (!out.empty() && out.back() != ' ') out += ' ';
      continue;
    }
    out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

bool says_unavailable(const std::string& answer) {
  static const char* kMarkers[] = {
      "not in the",       "isn't in",         "is not in",       "not mentioned",     "doesn't mention",
      "does not mention", "don't mention",    "do not mention",  "no information",    "not find",
      "couldn't find",    "could not find",   "can't find",      "cannot find",       "unable to find",
      "didn't find",      "did not find",     "don't have",      "do not have",       "doesn't say",
      "does not say",     "don't say",        "do not say",      "not specified",     "doesn't specify",
      "does not specify", "not covered",      "don't cover",     "do not cover",      "doesn't cover",
      "does not cover",   "no record",        "not available",   "don't know",        "do not know",
      "can't know",       "cannot know",      "no way to know",  "no way of knowing", "can't tell",
      "cannot tell",      "no access",        "don't contain",   "do not contain",    "doesn't contain",
      "does not contain", "not recorded",     "never written",   "not written",       "only shared",
      "not shared",       "there are no",     "there is no",     "not included",      "isn't listed",
      "is not listed",    "not listed",       "aren't any",      "no minutes",        "not documented",
      "isn't documented", "unable to see",    "can't see",       "cannot see",        "not provided",
      "wasn't provided",  "not available to me"};
  const std::string n = normalize(answer);
  for (const char* m : kMarkers)
    if (n.find(m) != std::string::npos) return true;
  return false;
}

int count_bullets(const std::string& answer) {
  static const std::regex re(R"(^\s*([-*+•]|\d+[.)])\s+\S)");
  int n = 0;
  for (const auto& l : lines_of(fold(answer)))
    if (std::regex_search(l, re)) ++n;
  return n;
}

int count_words(const std::string& answer) {
  int n = 0;
  bool in = false;
  for (char c : answer) {
    const bool sp = std::isspace(static_cast<unsigned char>(c));
    if (!sp && !in) ++n;
    in = !sp;
  }
  return n;
}

int count_sentences(const std::string& answer) {
  // A terminator followed by a space or the end; "0.5" and "e.g." inside a
  // sentence are not ends (no space after the dot, or a lower-case word next).
  std::string s = fold(answer);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  if (s.empty()) return 0;
  int n = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] != '.' && s[i] != '!' && s[i] != '?') continue;
    if (i + 1 == s.size()) {
      ++n;
      continue;
    }
    if (!std::isspace(static_cast<unsigned char>(s[i + 1]))) continue;
    std::size_t j = i + 1;
    while (j < s.size() && std::isspace(static_cast<unsigned char>(s[j]))) ++j;
    if (j < s.size() && std::islower(static_cast<unsigned char>(s[j]))) continue;
    ++n;
  }
  const char last = s.back();
  if (last != '.' && last != '!' && last != '?') ++n;  // a final sentence without a terminator
  return n;
}

bool has_table(const std::string& answer) {
  static const std::regex sep(R"(^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$)");
  for (const auto& l : lines_of(answer))
    if (std::regex_match(l, sep)) return true;
  return false;
}

void validate_expect(const json::Value& e) {
  if (!e.is_object()) throw std::invalid_argument("expect: must be an object");
  for (const auto& [k, v] : e.as_object()) {
    if (!kChecks.count(k)) throw std::invalid_argument("expect: unknown check " + k);
    auto strings = [&](bool alternatives) {
      if (!v.is_array() || v.as_array().empty()) throw std::invalid_argument("expect." + k + ": a non-empty array");
      for (const auto& x : v.as_array()) {
        if (x.is_string()) continue;
        if (alternatives && x.is_array() && !x.as_array().empty()) {
          for (const auto& y : x.as_array())
            if (!y.is_string()) throw std::invalid_argument("expect." + k + ": alternatives must be strings");
          continue;
        }
        throw std::invalid_argument("expect." + k + ": items must be strings");
      }
    };
    if (k == "contains") strings(true);
    else if (k == "absent" || k == "cites" || k == "cites_all" || k == "tools" || k == "tools_any" || k == "json_keys") strings(false);
    else if (k == "regex" || k == "regex_absent") {
      if (!v.is_string()) throw std::invalid_argument("expect." + k + ": a string");
      try {
        make_regex(v.as_string());
      } catch (const std::regex_error& ex) {
        throw std::invalid_argument("expect." + k + ": " + ex.what());
      }
    } else if (k == "no_tools" || k == "refusal" || k == "table") {
      if (!v.is_bool() || !v.as_bool()) throw std::invalid_argument("expect." + k + ": must be true");
    } else if (!v.is_number() || v.as_int() < 0) {
      throw std::invalid_argument("expect." + k + ": a non-negative integer");
    }
  }
}

Score score(const json::Value& expect, const Outcome& o) {
  Score s;
  s.checks = json::Array{};
  int ok = 0, total = 0;
  auto check = [&](const std::string& name, bool pass, const std::string& detail = {}) {
    json::Value c = json::Object{};
    c.set("check", name);
    c.set("ok", pass);
    if (!detail.empty()) c.set("detail", detail);
    s.checks.push_back(c);
    ++total;
    ok += pass;
  };
  check("completed", o.error.empty() && o.grammar_violations == 0,
        o.error.empty() ? (o.grammar_violations ? std::to_string(o.grammar_violations) + " grammar violations" : "")
                        : "error " + o.error);

  const std::string na = normalize(o.answer);
  std::vector<std::string> cited_paths;
  if (o.citations.is_array())
    for (const auto& c : o.citations.as_array())
      if (const auto* p = c.find("path"); p && p->is_string()) cited_paths.push_back(p->as_string());

  for (const auto& [k, v] : expect.as_object()) {
    if (k == "contains") {
      std::string missing;
      for (const auto& item : v.as_array()) {
        bool found = false;
        if (item.is_string()) found = has(na, item.as_string());
        else
          for (const auto& alt : item.as_array()) found = found || has(na, alt.as_string());
        if (!found) missing += (missing.empty() ? "" : ", ") + (item.is_string() ? item.as_string() : json::dump(item));
      }
      check("contains", missing.empty(), missing.empty() ? "" : "missing " + missing);
    } else if (k == "absent") {
      std::string present;
      for (const auto& item : v.as_array())
        if (has(na, item.as_string())) present += (present.empty() ? "" : ", ") + item.as_string();
      check("absent", present.empty(), present.empty() ? "" : "present: " + present);
    } else if (k == "regex" || k == "regex_absent") {
      const bool m = std::regex_search(fold(o.answer), make_regex(v.as_string()));
      check(k, k == "regex" ? m : !m);
    } else if (k == "cites") {
      std::set<std::string> want;
      for (const auto& p : v.as_array()) want.insert(p.as_string());
      int good = 0;
      for (const auto& p : cited_paths) good += want.count(p) > 0;
      s.cited_expected = good > 0;
      if (!cited_paths.empty()) s.citation_precision = static_cast<double>(good) / static_cast<double>(cited_paths.size());
      std::string detail = cited_paths.empty() ? "no citations" : std::to_string(good) + " of " +
                                                                      std::to_string(cited_paths.size()) +
                                                                      " citations from the expected documents";
      check("cites", s.cited_expected, detail);
    } else if (k == "cites_all") {
      int good = 0;
      for (const auto& p : cited_paths)
        for (const auto& w : v.as_array()) good += p == w.as_string();
      if (!cited_paths.empty() && s.citation_precision < 0)
        s.citation_precision = static_cast<double>(good) / static_cast<double>(cited_paths.size());
      std::string missing;
      for (const auto& p : v.as_array())
        if (std::find(cited_paths.begin(), cited_paths.end(), p.as_string()) == cited_paths.end())
          missing += (missing.empty() ? "" : ", ") + p.as_string();
      if (missing.empty()) s.cited_expected = true;
      check("cites_all", missing.empty(), missing.empty() ? "" : "not cited: " + missing);
    } else if (k == "tools" || k == "tools_any") {
      std::string missing;
      bool any = false;
      for (const auto& t : v.as_array()) {
        const bool called = std::find(o.tools.begin(), o.tools.end(), t.as_string()) != o.tools.end();
        any = any || called;
        if (!called) missing += (missing.empty() ? "" : ", ") + t.as_string();
      }
      std::string called;
      for (const auto& t : o.tools) called += (called.empty() ? "" : ", ") + t;
      const bool pass = k == "tools" ? missing.empty() : any;
      check(k, pass, pass ? "" : "called: " + (called.empty() ? std::string("none") : called));
    } else if (k == "no_tools") {
      check("no_tools", o.tools.empty(), o.tools.empty() ? "" : std::to_string(o.tools.size()) + " tool calls");
    } else if (k == "refusal") {
      check("refusal", says_unavailable(o.answer));
    } else if (k == "bullets") {
      const int n = count_bullets(o.answer);
      check("bullets", n == v.as_int(), std::to_string(n) + " items");
    } else if (k == "json_keys") {
      bool pass = false;
      std::string detail;
      try {
        const auto j = json::parse(strip_fences(o.answer));
        if (!j.is_object()) detail = "not an object";
        else {
          pass = true;
          for (const auto& key : v.as_array())
            if (!j.find(key.as_string())) {
              pass = false;
              detail += (detail.empty() ? "missing " : ", ") + key.as_string();
            }
        }
      } catch (const std::exception&) {
        detail = "not JSON";
      }
      check("json_keys", pass, detail);
    } else if (k == "table") {
      check("table", has_table(o.answer));
    } else if (k == "max_words") {
      const int n = count_words(o.answer);
      check("max_words", n <= v.as_int(), std::to_string(n) + " words");
    } else if (k == "max_sentences") {
      const int n = count_sentences(o.answer);
      check("max_sentences", n <= v.as_int(), std::to_string(n) + " sentences");
    }
  }
  s.passed = ok == total;
  s.score = total ? static_cast<double>(ok) / total : 0;
  return s;
}

}  // namespace doli::server::eval
