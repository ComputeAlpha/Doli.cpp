#pragma once
// The aux engine (Qwen3 embedding and reranker, docs/contracts/ipc.md "Aux
// role") as retrieval uses it. Embedding and reranking are jobs the engine
// runs one at a time, first in, first out; they can be cancelled.

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace doli::server {
class EngineClient;
class Supervisor;
}  // namespace doli::server

namespace doli::server::rag {

// A ready aux engine, waiting up to `timeout` while it starts. Null when
// the role is disabled, stopped or failed, or not ready in time.
std::shared_ptr<EngineClient> aux_client(Supervisor* s, std::chrono::milliseconds timeout,
                                         const std::function<bool()>& cancelled = nullptr);

class AuxModels {
 public:
  explicit AuxModels(std::shared_ptr<EngineClient> c) : c_(std::move(c)) {}
  // Embedding-model tokens of a text (as the engine counts them for embed).
  // Throws EngineError.
  int count_tokens(const std::string& text);
  // One L2-normalised vector per text; nullopt when cancelled. Throws EngineError.
  std::optional<std::vector<std::vector<float>>> embed(const std::vector<std::string>& texts,
                                                       const std::function<bool()>& cancelled);
  // p(yes) per document; nullopt when cancelled. Throws EngineError.
  std::optional<std::vector<double>> rerank(const std::string& query, const std::vector<std::string>& documents,
                                            const std::function<bool()>& cancelled);
  std::shared_ptr<EngineClient> client() const { return c_; }

 private:
  std::shared_ptr<EngineClient> c_;
};

// pgvector's text form: [x,y,...]
std::string vector_literal(const std::vector<float>& v);

}  // namespace doli::server::rag
