#include "api/openai.h"

#include <drogon/HttpAppFramework.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <deque>
#include <mutex>

#include "chat/images.h"
#include "chat/openai.h"
#include "common/log.h"
#include "gen/api_turn.h"
#include "gen/model_info.h"
#include "store/settings.h"

namespace doli::server {

namespace {

json::Value obj(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}

drogon::HttpResponsePtr api_error(int status, const std::string& message, const std::string& type,
                                  const std::string& param = {}, const std::string& code = {}) {
  auto r = json_response(obj({{"error", obj({{"message", message},
                                             {"type", type},
                                             {"param", param.empty() ? json::Value() : json::Value(param)},
                                             {"code", code.empty() ? json::Value() : json::Value(code)}})}}),
                         static_cast<drogon::HttpStatusCode>(status));
  return r;
}

// A stream: chunks wait in a buffer until the SSE connection is open.
class StreamOutput : public ApiOutput {
 public:
  bool chunk(const json::Value& c) override { return write(json::dump(c)); }
  void complete(const json::Value& c) override { write(json::dump(c)); }
  void fail(int, const json::Value& body) override { write(json::dump(body)); }
  void end() override {
    std::lock_guard lock(mu_);
    if (ended_) return;
    ended_ = true;
    if (s_) {
      s_->data("[DONE]");
      s_->close();
    } else {
      buffer_.push_back("[DONE]");
    }
  }
  void attach(std::shared_ptr<SseStream> s) {
    std::lock_guard lock(mu_);
    s_ = std::move(s);
    for (const auto& b : buffer_) s_->data(b);
    buffer_.clear();
    if (ended_) s_->close();
  }

 private:
  bool write(const std::string& payload) {
    std::lock_guard lock(mu_);
    if (ended_) return false;
    if (!s_) {
      buffer_.push_back(payload);
      return true;
    }
    return s_->data(payload);
  }
  std::mutex mu_;
  std::shared_ptr<SseStream> s_;
  std::deque<std::string> buffer_;
  bool ended_ = false;
};

// One JSON body, sent once.
class BodyOutput : public ApiOutput {
 public:
  explicit BodyOutput(Callback cb) : cb_(std::move(cb)) {}
  bool chunk(const json::Value&) override { return true; }
  void complete(const json::Value& c) override { respond(json_response(c)); }
  void fail(int status, const json::Value& body) override {
    respond(json_response(body, static_cast<drogon::HttpStatusCode>(status)));
  }
  void end() override {}

 private:
  void respond(const drogon::HttpResponsePtr& r) {
    std::lock_guard lock(mu_);
    if (done_) return;
    done_ = true;
    cb_(r);
  }
  std::mutex mu_;
  Callback cb_;
  bool done_ = false;
};

json::Value model_entry(const ModelInfo& m) {
  return obj({{"id", m.id}, {"object", "model"}, {"created", static_cast<std::int64_t>(0)}, {"owned_by", "doli"}});
}

}  // namespace

void register_openai_routes(AppContext& ctx) {
  auto& app = drogon::app();
  using drogon::Get;
  using drogon::Post;

  // GET /v1/models: the one served model (qwen4_spec 9.3), so a client can
  // discover it from the base URL.
  app.registerHandler(
      "/v1/models",
      [&ctx](const drogon::HttpRequestPtr&, Callback&& cb) {
        const auto m = current_model(*ctx.serving);
        cb(json_response(obj({{"object", "list"}, {"data", json::Array{model_entry(m)}}})));
      },
      {Get});
  app.registerHandler(
      "/v1/models/{id}",
      [&ctx](const drogon::HttpRequestPtr&, Callback&& cb, const std::string& id) {
        const auto m = current_model(*ctx.serving);
        if (id != m.id) {
          cb(api_error(404, "the server serves " + m.id + ", not " + id, "invalid_request_error", "model",
                       "model_not_found"));
          return;
        }
        cb(json_response(model_entry(m)));
      },
      {Get});

  // POST /v1/chat/completions: Chat Completions, streaming and not.
  app.registerHandler(
      "/v1/chat/completions",
      [&ctx](const drogon::HttpRequestPtr& req, Callback&& cb) {
        if (!ctx.serving || !ctx.serving->queue) {
          cb(api_error(503, "the LLM engine is disabled on this server", "server_error", {}, "engine_unavailable"));
          return;
        }
        json::Value body;
        try {
          body = json::parse(req->body());
        } catch (const std::exception& e) {
          cb(api_error(400, std::string("the body is not valid JSON: ") + e.what(), "invalid_request_error"));
          return;
        }
        // Request shapes are logged at debug level (spec 9.3 [verify]: what
        // VS Code sends): the fields present, not their content.
        if (body.is_object()) {
          std::string keys;
          for (const auto& [k, v] : body.as_object()) keys += (keys.empty() ? "" : ",") + k;
          log::debug("api: request fields {}", keys);
        }
        // DOLI_OPENAI_TRACE_DIR (development only): each request body is
        // written there whole, to study a client's prompts and tools.
        if (const char* dir = std::getenv("DOLI_OPENAI_TRACE_DIR"); dir && *dir) {
          static std::atomic<int> seq{0};
          char name[32];
          std::snprintf(name, sizeof name, "/%05d.json", ++seq);
          std::ofstream(std::string(dir) + name, std::ios::binary) << req->body();
        }
        // Parsing, image decoding and resizing run off the event loop.
        run_blocking(ctx, [&ctx, body = std::move(body), cb = std::move(cb)] {
          auto& s = *ctx.serving;
          openai::ChatRequest r;
          json::Value images = json::Array{};
          std::int64_t image_tokens = 0;
          try {
            r = openai::parse_chat_request(body);
            if (!r.images.empty()) {
              const auto model = current_model(s);
              if (model.image.is_null()) throw openai::ApiError(400, "the served model takes no images", "messages");
              const int cap =
                  static_cast<int>(s.settings->get().at("vision").at("max_image_tokens").as_int());
              for (std::size_t i = 0; i < r.images.size(); ++i) {
                RgbImage img;
                try {
                  img = prepare_image(r.images[i], cap, model.geometry);
                } catch (const std::exception& e) {
                  throw openai::ApiError(400, "image " + std::to_string(i + 1) + ": " + e.what(), "messages");
                }
                image_tokens += model.geometry.tokens(img.width, img.height);
                images.push_back(engine_image_json(img));
              }
            }
          } catch (const openai::ApiError& e) {
            cb(json_response(e.body(), static_cast<drogon::HttpStatusCode>(e.status())));
            return;
          }
          if (r.stream) {
            auto out = std::make_shared<StreamOutput>();
            s.queue->submit(std::make_shared<ApiTurnJob>(s, std::move(r), std::move(images), image_tokens, out));
            cb(sse_response([out](std::shared_ptr<SseStream> sse) { out->attach(std::move(sse)); }));
          } else {
            auto out = std::make_shared<BodyOutput>(cb);
            s.queue->submit(std::make_shared<ApiTurnJob>(s, std::move(r), std::move(images), image_tokens, out));
          }
        });
      },
      {Post});
}

}  // namespace doli::server
