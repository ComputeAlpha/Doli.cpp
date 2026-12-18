// Qwen4 image input end to end (Q6): the Qwen4 vision encoder's rows on
// M-RoPE positions in the fast CPU session, against llama.cpp b13415 with
// the same image (eval/oracle/llamacpp-b13415-qwen4-vision/
// vision_generations.json, bench/oracle/capture_vision.py --effort off, CPU
// only), teacher-forced on the oracle's tokens.
//
// Qwen4's agreement with llama.cpp is reported, not gated, per step (decision
// 2026-12-17: its logits are too sensitive for the main 5.9 bands). What is
// gated here is the image position scheme: the grid positions must agree with
// the oracle clearly better than sequential positions do.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/quant.h"
#include "backend/cpu/thread_pool.h"
#include "chat/format.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/fast_cpu_session.h"
#include "graph/qwen4/model.h"
#include "model_paths.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision.h"

namespace json = doli::json;
namespace fs = std::filesystem;
namespace q4 = doli::qwen4;
namespace vis = doli::vision;

namespace {

fs::path oracle_dir() { return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b13415-qwen4-vision"; }

double log_softmax_at(const std::vector<float>& l, std::size_t off, std::size_t n, int id) {
  const float* p = l.data() + off;
  const float mx = *std::max_element(p, p + n);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::exp(static_cast<double>(p[i]) - mx);
  return p[id] - mx - std::log(s);
}

void replace_all(std::string& s, const std::string& from, const std::string& to) {
  for (std::size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
}

struct Agreement {
  int steps = 0, flips = 0, decisive = 0;
  double worst_likely = 0, worst_plausible = 0, sum_top1 = 0;
};

class Qwen4Vision : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!fs::exists(doli::test::qwen4_q4_path()) || !fs::exists(doli::test::qwen4_mmproj_path())) return;
    file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(doli::test::qwen4_q4_path()));
    tok_ = new doli::tok::Tokenizer(doli::tok::Tokenizer::from_gguf(*file_));
    model_ = new q4::Model(q4::Model::load(*file_));
    pool_ = new doli::cpu::ThreadPool(0);
    vis::Encoder::Options vo;
    vo.n_threads = 16;
    enc_ = vis::Encoder::load(doli::test::qwen4_mmproj_path(), vo).release();
  }
  static void TearDownTestSuite() {
    delete enc_;
    delete pool_;
    delete model_;
    delete tok_;
    delete file_;
    enc_ = nullptr;
    file_ = nullptr;
  }
  void SetUp() override {
    if (!file_) GTEST_SKIP() << "Qwen4 model or mmproj not found";
  }

  // Teacher-forces every oracle case; grid: M-RoPE image positions (else
  // sequential, as text).
  // oracle_rows: llama.cpp's own image rows (the encoder oracle's .f16), to
  // tell the language model's part from the encoder's.
  static Agreement run(bool grid, bool oracle_rows = false) {
    const auto g = json::parse(doli::test::read_file(oracle_dir() / "vision_generations.json"));
    const auto fmt = doli::chat::make_format("qwen4exp", *tok_);
    const auto pad = fmt->image_token();
    const std::size_t V = static_cast<std::size_t>(model_->hp.n_vocab);
    Agreement a;
    for (const auto& c : g.at("cases").as_array()) {
      const std::string id = c.at("id").as_string();
      json::Value parts = json::Array{};
      json::Value img = json::Object{};
      img.set("type", "image");
      parts.push_back(img);
      json::Value txt = json::Object{};
      txt.set("type", "text");
      txt.set("text", c.at("text").as_string());
      parts.push_back(txt);
      json::Value m = json::Object{};
      m.set("role", "user");
      m.set("content", parts);
      json::Value msgs = json::Array{m};
      doli::chat::RenderOptions ro;
      ro.reasoning_effort = "off";
      std::string text = fmt->render_text(msgs, ro);
      // mtmd puts <|vision_start|> rows <|vision_end|> where its marker is.
      replace_all(text, "<|vision_start|><|image_pad|><|vision_end|>", "<__media__>");
      EXPECT_EQ(text, c.at("prompt_text").as_string()) << id;

      auto e = enc_->encode(vis::read_ppm(doli::test::source_dir() / "eval" / "vision" / "images" /
                                          (c.at("image").as_string() + ".ppm")));
      if (oracle_rows) {
        const std::string raw = doli::test::read_file(oracle_dir() / (c.at("image").as_string() + ".f16"));
        EXPECT_EQ(raw.size(), e.embd.size() * 2) << id;
        for (std::size_t i = 0; i < e.embd.size() && 2 * i + 1 < raw.size(); ++i) {
          std::uint16_t h;
          std::memcpy(&h, raw.data() + 2 * i, 2);
          e.embd[i] = doli::cpu::fp16_to_fp32(h);
        }
      }
      std::vector<std::int32_t> prompt;
      doli::graph::Session::InputRows ir;
      for (auto t : fmt->render(msgs, ro).tokens) {
        if (t != pad) {
          prompt.push_back(t);
          continue;
        }
        ir = {static_cast<std::int64_t>(prompt.size()), e.n_tokens(), e.embd.data(), grid ? e.grid_w : 0};
        prompt.insert(prompt.end(), static_cast<std::size_t>(e.n_tokens()), pad);
      }
      EXPECT_EQ(static_cast<std::int64_t>(prompt.size()), c.at("n_prompt_tokens").as_int()) << id;

      q4::FastCpuSession::Options fo;
      fo.max_ctx = 1024;
      q4::FastCpuSession s(*model_, *pool_, fo);
      // The prompt's last row, then one row per forced token.
      auto logits = s.decode_with_rows(prompt, std::span(&ir, 1));
      const auto& steps = c.at("steps").as_array();
      std::vector<std::int32_t> forced;
      for (const auto& st : steps) forced.push_back(static_cast<std::int32_t>(st.at("id").as_int()));
      forced.pop_back();
      const auto rest = s.decode(forced, true);
      logits.insert(logits.end(), rest.begin(), rest.end());
      const int flips_before = a.flips;
      const double sum_before = a.sum_top1;
      for (std::size_t k = 0; k < steps.size(); ++k) {
        const auto& top = steps[k].at("top").as_array();
        const int want = static_cast<int>(steps[k].at("id").as_int());
        const std::size_t off = k * V;
        const auto best = static_cast<int>(std::max_element(logits.begin() + static_cast<std::ptrdiff_t>(off),
                                                            logits.begin() + static_cast<std::ptrdiff_t>(off + V)) -
                                           (logits.begin() + static_cast<std::ptrdiff_t>(off)));
        const double margin = top.size() > 1 ? top[0].at(1).as_double() - top[1].at(1).as_double() : 99.0;
        ++a.steps;
        if (best != want) {
          ++a.flips;
          if (margin >= 1.0) ++a.decisive;
        }
        a.sum_top1 += std::fabs(log_softmax_at(logits, off, V, want) - top[0].at(1).as_double());
        for (const auto& t : top) {
          const double r = t.at(1).as_double();
          if (r < -5.0) continue;
          const double d = std::fabs(log_softmax_at(logits, off, V, static_cast<int>(t.at(0).as_int())) - r);
          if (r >= -2.0) a.worst_likely = std::max(a.worst_likely, d);
          a.worst_plausible = std::max(a.worst_plausible, d);
        }
        if (best != want)
          std::printf("  %s step %zu: picked %d, oracle %d (margin %.3f)\n", id.c_str(), k, best, want, margin);
      }
      std::printf("  %-20s flips %d, mean |dlogp| %.4f\n", id.c_str(), a.flips - flips_before,
                  (a.sum_top1 - sum_before) / static_cast<double>(steps.size()));
    }
    std::printf("%s positions: %d steps, flips %d (decisive %d), worst likely %.3f, worst plausible %.3f, "
                "mean |dlogp| of the oracle's pick %.4f\n",
                grid ? (oracle_rows ? "grid, llama.cpp rows" : "grid (M-RoPE)") : "sequential", a.steps, a.flips, a.decisive, a.worst_likely,
                a.worst_plausible, a.sum_top1 / std::max(a.steps, 1));
    return a;
  }

  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline doli::tok::Tokenizer* tok_ = nullptr;
  static inline q4::Model* model_ = nullptr;
  static inline doli::cpu::ThreadPool* pool_ = nullptr;
  static inline vis::Encoder* enc_ = nullptr;
};

}  // namespace

TEST_F(Qwen4Vision, ImagePromptsMatchOracle) {
  const auto with_grid = run(true);
  const auto sequential = run(false);
  // The scheme llama.cpp uses is the one that agrees (Q6: grid 0.044 mean
  // |dlogp|, 2 flips; sequential 0.063, 7 flips). The bands themselves are
  // reported, not gated: llama.cpp's own image rows through this session
  // agree no better (0.055, 5 flips; DISABLED_OracleRows), and the one
  // decisive flip (v_tall_ui step 20, margin 1.1) appears with either rows,
  // so it is Qwen4's sensitivity to rounding (Q1 decision), not the images.
  EXPECT_LT(with_grid.sum_top1 * 1.25, sequential.sum_top1);
  EXPECT_LT(with_grid.flips, sequential.flips);
  EXPECT_LE(with_grid.decisive, 1);
}

// Diagnostic: llama.cpp's own image rows through Doli's language model.
TEST_F(Qwen4Vision, DISABLED_OracleRows) { run(true, true); }
