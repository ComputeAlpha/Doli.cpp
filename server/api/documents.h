#pragma once
// Project documents and the search debug view (spec 7.3 Documents, Search; 7.4):
//
//   POST   /api/projects/{id}/documents   202 {documents: [{id, path, status, change}]};
//                                         change: created, updated or unchanged (same content).
//                                         Multipart: .md/.mdx/.markdown files; a field "paths"
//                                         (JSON array, one per file) or "prefix" (a folder) gives
//                                         the paths, else the file names. JSON: {path, content}
//                                         or {documents: [{path, content}, ...]}.
//                                         At most 500 files and 4 MiB per file.
//   GET    /api/projects/{id}/documents   {documents: [...], counts: {pending, indexing, ready, error}}
//   GET    /api/documents/{id}            the document with its outline, front matter and chunks;
//                                         ?content=true adds the text
//   DELETE /api/documents/{id}            with its chunks and Markdown tables
//   POST   /api/documents/{id}/reindex    202; {"full": true} also re-embeds unchanged chunks
//   POST   /api/projects/{id}/search      {query, k?, rerank?} -> every stage with scores and
//                                         timings, and the text the model would read
//
// Indexing runs in the background (rag/ingest.h): a document is pending,
// indexing, then ready or error.

#include "api/http.h"

namespace doli::server {

void register_document_routes(AppContext& ctx);

}  // namespace doli::server
