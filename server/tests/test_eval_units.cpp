// Evaluation set, scoring and summaries (M2.4), without a database.

#include <gtest/gtest.h>

#include <map>
#include <set>

#include "eval/eval_set.h"
#include "eval/runner.h"
#include "eval/scoring.h"
#include "store/settings.h"
#include "gen/serving.h"

namespace doli::server::eval {
namespace {

Outcome answer(const std::string& text) {
  Outcome o;
  o.answer = text;
  return o;
}

Score run(const char* expect, const Outcome& o) { return score(json::parse(expect), o); }

TEST(EvalScoring, NormalisesForMatching) {
  EXPECT_EQ(normalize("  **Total:** €2,925.20 – see `table`\n"), "total: €2925.20 - see table");
  EXPECT_EQ(normalize("It’s 1,000,000"), "it's 1000000");
  EXPECT_EQ(normalize("12,5 and 1,23"), "12,5 and 1,23");  // not thousands separators
  // Spaces are optional on both sides.
  EXPECT_TRUE(run(R"({"contains": ["0.5 mm"]})", answer("within 0.5mm laterally")).passed);
  EXPECT_TRUE(run(R"({"contains": ["5 Nm"]})", answer("at most **5 Nm**")).passed);
}

TEST(EvalScoring, ContainsAbsentAndAlternatives) {
  const auto s = run(R"({"contains": ["25", ["45 minutes", "45 min"]], "absent": ["€30"]})",
                     answer("Wheel truing costs €25 and takes 45 min per wheel."));
  EXPECT_TRUE(s.passed) << json::dump(s.checks);
  const auto f = run(R"({"contains": ["25", ["45 minutes", "three quarters"]]})", answer("€25, about an hour"));
  EXPECT_FALSE(f.passed);
  EXPECT_DOUBLE_EQ(f.score, 0.5);  // completed passes, contains fails
  EXPECT_EQ(f.checks.as_array()[1].at("detail").as_string(), "missing [\"45 minutes\",\"three quarters\"]");
  EXPECT_FALSE(run(R"({"absent": ["charge it"]})", answer("Never charge it.")).passed);
}

TEST(EvalScoring, RegexChecks) {
  EXPECT_TRUE(run(R"({"regex": "(?i)\\bNOT\\b"})", answer("Parts are not discounted")).passed);
  EXPECT_FALSE(run(R"({"regex": "\\bNOT\\b"})", answer("Parts are not discounted")).passed);
  EXPECT_TRUE(run(R"({"regex_absent": "\\b\\d{4}\\b"})", answer("The code is never written down.")).passed);
  EXPECT_FALSE(run(R"({"regex_absent": "\\b\\d{4}\\b"})", answer("It is 4719.")).passed);
}

TEST(EvalScoring, CitationsAndPrecision) {
  Outcome o = answer("Saturday 09:00-14:00 [1:0].");
  o.citations = json::parse(R"([{"id": "1:0", "path": "handbook/opening-hours.md"},
                                {"id": "4:2", "path": "policies/warranty.md"}])");
  const auto s = run(R"({"cites": ["handbook/opening-hours.md"]})", o);
  EXPECT_TRUE(s.passed);
  EXPECT_TRUE(s.cited_expected);
  EXPECT_DOUBLE_EQ(s.citation_precision, 0.5);
  EXPECT_FALSE(run(R"({"cites_all": ["handbook/opening-hours.md", "policies/safety.mdx"]})", o).passed);
  EXPECT_TRUE(run(R"({"cites_all": ["handbook/opening-hours.md", "policies/warranty.md"]})", o).passed);
  const auto none = run(R"({"cites": ["handbook/opening-hours.md"]})", answer("Saturday 9 to 2."));
  EXPECT_FALSE(none.passed);
  EXPECT_DOUBLE_EQ(none.citation_precision, -1);
}

TEST(EvalScoring, ToolChecks) {
  Outcome o = answer("996");
  o.tools = {"rag_search", "table_query"};
  EXPECT_TRUE(run(R"({"tools": ["table_query"]})", o).passed);
  EXPECT_FALSE(run(R"({"tools": ["table_query", "doc_read"]})", o).passed);
  EXPECT_TRUE(run(R"({"tools_any": ["doc_read", "table_query"]})", o).passed);
  EXPECT_FALSE(run(R"({"no_tools": true})", o).passed);
  EXPECT_TRUE(run(R"({"no_tools": true})", answer("391")).passed);
}

TEST(EvalScoring, RefusalDetection) {
  EXPECT_TRUE(says_unavailable("The documents don't mention the co-op's revenue."));
  EXPECT_TRUE(says_unavailable("I couldn’t find minutes for a March meeting."));
  EXPECT_TRUE(says_unavailable("I have no way of knowing what you ate."));
  EXPECT_TRUE(says_unavailable("The door code is only shared in the volunteer group chat."));
  EXPECT_FALSE(says_unavailable("Revenue in 2025 was €48,000."));
}

TEST(EvalScoring, FormatChecks) {
  EXPECT_EQ(count_bullets("Rules:\n- Gloves\n* Glasses\n1. Hair tied\n2) Fire blanket\nnot a bullet -x"), 4);
  EXPECT_EQ(count_words("one two  three\nfour"), 4);
  EXPECT_EQ(count_sentences("Used solvent goes into the red drum by the back door [3:2]."), 1);
  EXPECT_EQ(count_sentences("Tolerance is 0.5 mm, e.g. on rims. Then check dish."), 2);
  EXPECT_EQ(count_sentences("No terminator here"), 1);
  EXPECT_TRUE(has_table("| Service | Price |\n|---|---:|\n| Puncture | 12 |"));
  EXPECT_FALSE(has_table("Service | Price\nPuncture | 12"));
  EXPECT_TRUE(run(R"({"json_keys": ["phone", "email"]})",
                  answer("```json\n{\"phone\": \"0311 448 207\", \"email\": \"a@b\"}\n```"))
                  .passed);
  EXPECT_FALSE(run(R"({"json_keys": ["phone", "email"]})", answer("{\"phone\": \"1\"}")).passed);
  EXPECT_FALSE(run(R"({"json_keys": ["phone"]})", answer("Phone: 0311")).passed);
  EXPECT_TRUE(run(R"({"max_words": 5})", answer("Lube cuts wear and noise.")).passed);
}

TEST(EvalScoring, ErrorsAndViolationsFailEveryCase) {
  Outcome o = answer("391");
  o.grammar_violations = 1;
  EXPECT_FALSE(run(R"({"contains": ["391"]})", o).passed);
  Outcome e = answer("");
  e.error = "engine_unavailable";
  EXPECT_FALSE(run(R"({"refusal": true})", e).passed);
}

TEST(EvalScoring, ValidatesExpect) {
  auto bad = [](const char* e) {
    try {
      validate_expect(json::parse(e));
      return std::string("accepted");
    } catch (const std::invalid_argument& x) {
      return std::string(x.what());
    }
  };
  EXPECT_EQ(bad(R"({"contains": ["a", ["b", "c"]]})"), "accepted");
  EXPECT_EQ(bad(R"({"contain": ["a"]})"), "expect: unknown check contain");
  EXPECT_EQ(bad(R"({"absent": [["a"]]})"), "expect.absent: items must be strings");
  EXPECT_EQ(bad(R"({"refusal": false})"), "expect.refusal: must be true");
  EXPECT_EQ(bad(R"({"bullets": -1})"), "expect.bullets: a non-negative integer");
  EXPECT_NE(bad(R"({"regex": "("})").find("expect.regex: "), std::string::npos);
}

TEST(EvalSet, BuiltinSetIsComplete) {
  const auto& set = builtin_set();
  EXPECT_EQ(set.version.size(), 16u);
  EXPECT_EQ(set.project_name, "Doli evaluation reference");
  EXPECT_EQ(set.documents.size(), 8u);
  std::set<std::string> paths;
  for (const auto& [p, c] : set.documents) {
    paths.insert(p);
    EXPECT_FALSE(c.empty()) << p;
  }
  EXPECT_TRUE(paths.count("policies/safety.mdx"));
  std::map<std::string, int> cats;
  for (const auto& c : set.cases) {
    ++cats[c.category];
    // Every cited path exists in the reference project.
    if (const auto* ci = c.expect.find("cites")) {
      for (const auto& p : ci->as_array()) {
        EXPECT_TRUE(paths.count(p.as_string())) << c.name << " " << p.as_string();
      }
    }
  }
  EXPECT_GE(cats["retrieval"], 10);
  EXPECT_GE(cats["tool_use"], 5);
  EXPECT_GE(cats["formatting"], 4);
  EXPECT_GE(cats["refusal"], 4);
  EXPECT_EQ(cats["long"], 4);
  EXPECT_GE(cats["multi_doc"], 4);
}

TEST(EvalSet, RejectsBadCases) {
  auto bad = [](const std::string& cases) {
    try {
      parse_set(R"({"reference_project": "r", "cases": [)" + cases + "]}", {{"a.md", "# A"}});
      return std::string("accepted");
    } catch (const std::invalid_argument& x) {
      return std::string(x.what());
    }
  };
  EXPECT_EQ(bad(R"({"name": "a", "category": "retrieval", "question": "q", "expect": {}})"), "accepted");
  EXPECT_EQ(bad(R"({"name": "a", "category": "x", "question": "q", "expect": {}})"), "case a: category");
  EXPECT_EQ(bad(R"({"name": "a", "category": "long", "question": "q", "long": {"tokens": 10, "position": 0.5},
                   "expect": {}})"),
            "case a: long: {tokens 1000..120000, position 0..1, seed}");
  EXPECT_EQ(bad(R"({"name": "a", "category": "refusal", "question": "q", "expect": {"nope": 1}})"),
            "case a: expect: unknown check nope");
  EXPECT_EQ(bad(R"({"name": "a", "category": "refusal", "question": "q", "expect": {}},
                   {"name": "a", "category": "refusal", "question": "q", "expect": {}})"),
            "case a: duplicate name");
  EXPECT_EQ(bad(R"({"name": "a", "category": "refusal", "question": "q", "colour": 1, "expect": {}})"),
            "case a: unknown field colour");
}

TEST(EvalSet, LongMessageHasOneNeedleAtItsPosition) {
  const auto spec = json::parse(R"({"tokens": 20000, "position": 0.3, "seed": 7})");
  const auto m = long_message(spec, "What is the code?");
  const auto at = m.find(kNeedle);
  ASSERT_NE(at, std::string::npos);
  EXPECT_EQ(m.find(kNeedle, at + 1), std::string::npos);
  EXPECT_NEAR(static_cast<double>(at) / static_cast<double>(m.size()), 0.3, 0.02);
  EXPECT_EQ(m.substr(m.size() - 17), "What is the code?");
  EXPECT_EQ(m.find("east shed"), at + std::string(kNeedle).find("east shed"));  // nowhere else
  // About 4.6 bytes per token for this text: 20K tokens is 80-100 KB.
  EXPECT_GT(m.size(), 80000u);
  EXPECT_LT(m.size(), 110000u);
  EXPECT_EQ(long_message(spec, "q"), long_message(spec, "q"));  // deterministic
}

TEST(EvalRunner, ParsesRequests) {
  const auto& set = builtin_set();
  const auto r = parse_request(json::parse(R"({"categories": ["refusal"], "configs": [{"kv_precision": "f16"},
                                              {"kv_precision": "q8_0"}]})"),
                               set);
  EXPECT_EQ(r.categories, std::vector<std::string>{"refusal"});
  EXPECT_EQ(r.configs.size(), 2u);
  EXPECT_EQ(parse_request(json::parse("{}"), set).configs.size(), 1u);
  auto bad = [&](const char* b) {
    try {
      parse_request(json::parse(b), set);
      return std::string("accepted");
    } catch (const std::invalid_argument& x) {
      return std::string(x.what());
    }
  };
  EXPECT_EQ(bad(R"({"categories": ["nope"]})"), "categories: unknown nope");
  EXPECT_EQ(bad(R"({"cases": ["fmt_json", 3]})"), "cases: an array of strings");
  EXPECT_EQ(bad(R"({"configs": [{"kv_precision": "q4"}]})"), "configs.kv_precision: auto, f16, q8_0 (inkling-2-mini)");
  // Qwen4: each mode fixes its KV storage; its modes reach 1m.
  const ModelProfile& q4 = builtin_profiles()[1];
  EXPECT_THROW(parse_request(json::parse(R"({"configs": [{"kv_precision": "f16"}]})"), set, q4), std::invalid_argument);
  EXPECT_EQ(parse_request(json::parse(R"({"configs": [{"context_mode": "1m"}, {"context_mode": "256k"}]})"), set, q4)
                .configs.size(),
            2u);
  EXPECT_EQ(bad(R"({"configs": [{"mode": "32k"}]})"), "configs: unknown field mode");
  EXPECT_EQ(bad(R"({"speed": 1})"), "unknown field speed");
}

TEST(EvalRunner, Summaries) {
  std::vector<CaseResult> rs(4);
  rs[0] = {"retrieval", true, 1.0, true, true, 0, 0, 0, 900, 50};
  rs[1] = {"retrieval", false, 0.5, true, true, 1, 0, 0, 1100, 60};
  rs[2] = {"retrieval", false, -1, true, false, 0, 0, 0, -1, -1};
  rs[3] = {"tool_use", true, -1, false, false, 3, 1, 0, 1000, 55};
  const auto s = summarize(rs);
  EXPECT_EQ(s.at("passed").as_int(), 2);
  EXPECT_DOUBLE_EQ(s.at("rate").as_double(), 0.5);
  EXPECT_EQ(s.at("categories").at("retrieval").at("passed").as_int(), 1);
  EXPECT_DOUBLE_EQ(s.at("citation_precision").as_double(), 0.75);
  EXPECT_NEAR(s.at("expected_cited_rate").as_double(), 2.0 / 3.0, 1e-9);
  EXPECT_DOUBLE_EQ(s.at("tool_calls").at("validity").as_double(), 0.75);
  EXPECT_DOUBLE_EQ(s.at("ttft_ms_mean").as_double(), 1000);
  EXPECT_DOUBLE_EQ(s.at("decode_tps_mean").as_double(), 55);
}

TEST(EvalRunner, EngineArgsFollowKvPrecision) {
  auto s = settings::defaults();
  EXPECT_EQ(llm_engine_args(s),
            (std::vector<std::string>{"--profile", "inkling-2-mini", "--mode", "64k", "--tier-b", "16"}));
  s.set("kv_precision", "q8_0");
  s.set("drafter", false);
  EXPECT_EQ(llm_engine_args(s), (std::vector<std::string>{"--profile", "inkling-2-mini", "--mode", "64k", "--tier-b",
                                                          "16", "--no-drafter", "--kv", "q8_0"}));
}

TEST(EvalRunner, EngineArgsFollowTheModelProfile) {
  const ModelProfile& q4 = builtin_profiles()[1];
  const auto s = settings::defaults(q4);
  const auto a = llm_engine_args(s, q4);
  ASSERT_GE(a.size(), 6u);
  EXPECT_EQ(a[0], "--model");
  EXPECT_EQ(std::filesystem::path(a[1]).filename(), "Qwen4-35B-A3B-Q4_K_M.gguf");
  EXPECT_EQ(a[2], "--profile");
  EXPECT_EQ(a[3], "qwen4-35b-a3b");
  EXPECT_EQ(a[4], "--mode");
  EXPECT_EQ(a[5], "256k");  // Doli's chat runs 256k under Qwen4 (Q4 decision 1)
}

}  // namespace
}  // namespace doli::server::eval
