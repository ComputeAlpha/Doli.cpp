#pragma once

// Binds GGUF tensors to weight views with shape and type checks. Shared by
// the Inkling 2 model and its drafter (the binder itself is graph/binder.h).

#include "graph/binder.h"
#include "graph/inkling2_loop/model.h"

namespace doli::inkling {

using Binder = graph::BasicBinder<ModelError>;

}  // namespace doli::inkling
