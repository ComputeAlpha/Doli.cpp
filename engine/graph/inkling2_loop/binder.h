#pragma once

// Binds GGUF tensors to weight views with shape and type checks. Shared by
// the Inkling 2 model and its drafter.

#include <initializer_list>
#include <string>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/model.h"

namespace doli::inkling {

class Binder {
 public:
  explicit Binder(const gguf::GgufFile& f) : f_(f) {}

  const gguf::TensorInfo& tensor(const std::string& name,
                                 std::initializer_list<std::int64_t> ne) const {
    const auto* t = f_.find_tensor(name);
    if (!t) throw ModelError("missing tensor " + name);
    std::size_t i = 0;
    for (const auto d : ne) {
      if (t->ne[i] != d) {
        throw ModelError("tensor " + name + " has dim " + std::to_string(i) + " = " +
                         std::to_string(t->ne[i]) + ", expected " + std::to_string(d));
      }
      ++i;
    }
    for (; i < 4; ++i) {
      if (t->ne[i] != 1) throw ModelError("tensor " + name + " has too many dimensions");
    }
    return *t;
  }

  bool has(const std::string& name) const { return f_.find_tensor(name) != nullptr; }

  const float* f32(const std::string& name, std::initializer_list<std::int64_t> ne) const {
    const auto& t = tensor(name, ne);
    if (t.type != gguf::GgmlType::F32) throw ModelError("tensor " + name + " is not F32");
    return reinterpret_cast<const float*>(t.data);
  }

  // 2D matrix [n_in, n_out], or 3D stacked experts [n_in, n_out, n_expert].
  cpu::Weight matrix(const std::string& name, std::int64_t n_in, std::int64_t n_out,
                     std::int64_t n_stack = 0) const {
    const auto& t = n_stack ? tensor(name, {n_in, n_out, n_stack}) : tensor(name, {n_in, n_out});
    if (!cpu::can_dequantize(t.type)) {
      throw ModelError("tensor " + name + " has unsupported type " +
                       std::string(gguf::type_traits(t.type).name));
    }
    cpu::Weight w;
    w.type = t.type;
    w.n_in = n_in;
    w.n_out = n_out;
    w.row_stride = cpu::row_bytes(t.type, n_in);
    w.data = t.data;
    return w;
  }

 private:
  const gguf::GgufFile& f_;
};

}  // namespace doli::inkling
