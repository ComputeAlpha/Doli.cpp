#pragma once
// GET / : the minimal chat page (server/web/index.html, compiled in; M2.4,
// spec 10). Deleted when the Phase 3 frontend is served instead.

#include "api/http.h"

namespace doli::server {

void register_web_routes(AppContext& ctx);

}  // namespace doli::server
