#pragma once
// Projects and their tables (spec 7.3 Projects; 7.5 table_query):
//
//   GET    /api/projects                     {projects: [...]} with chat, document and table counts
//   POST   /api/projects                     {name, description?, settings?}
//   GET    /api/projects/{id}
//   PATCH  /api/projects/{id}                same fields
//   DELETE /api/projects/{id}                its chats, documents and tables too; 409 while one of
//                                            its chats has a turn queued or running
//   GET    /api/projects/{id}/tables         {tables: [...], sandbox: bool}
//   POST   /api/projects/{id}/tables         CSV upload: multipart (files; optional fields "name",
//                                            "replace") or JSON {csv, file_name?, name?, replace?}
//   GET    /api/projects/{id}/tables/{name}  the table and its first 20 rows
//   DELETE /api/projects/{id}/tables/{name}
//
// Documents (M2.3) live under the same projects.

#include "api/http.h"

namespace doli::server {

void register_project_routes(AppContext& ctx);

}  // namespace doli::server
