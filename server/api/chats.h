#pragma once
// Chats, messages and generation (spec 7.3):
//
//   GET    /api/chats                  ?project_id=&limit=&offset=
//   POST   /api/chats                  {title?, project_id?, context_mode?, reasoning_effort?, web_search_enabled?}
//   GET    /api/chats/{id}
//   PATCH  /api/chats/{id}             same fields
//   DELETE /api/chats/{id}             409 while the chat has a turn queued or running
//   GET    /api/chats/{id}/messages    ?after_id=&limit=
//   POST   /api/chats/{id}/messages    -> SSE (gen/chat_turn.h); JSON {content, images?: [base64 | data URL],
//                                         reasoning_effort?, think_harder?, max_tokens?, sampling?} or
//                                         multipart (field
//                                         "content", optional "options" JSON, image files)
//   GET    /api/images/{id}            the uploaded image file
//   POST   /api/generation/cancel      {job_id?} | {chat_id?} | {} (the running job)
//   GET    /api/queue

#include "api/http.h"

namespace doli::server {

void register_chat_routes(AppContext& ctx);

}  // namespace doli::server
