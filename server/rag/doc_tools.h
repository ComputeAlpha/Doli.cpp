#pragma once
// Document tools of project chats (spec 7.4, hybrid follow-up):
//
//   rag_search(query, k?)                      the retrieval pipeline again, with a new query
//   doc_outline(document?)                     a document's heading tree with line ranges;
//                                              without a document, the project's documents
//   doc_read(document, start_line, end_line)   exact text, with line numbers (at most 400 lines)
//   doc_grep(pattern, document?, regex?, case_sensitive?)
//                                              lines matching a literal (default) or a
//                                              PostgreSQL regular expression; at most 100
//
// `document` is an id, a path, the end of a path ("install.md") or a title.

#include <functional>
#include <memory>

#include "agent/tools.h"

namespace doli::server {
class EngineClient;
}

namespace doli::server::rag {

// Gives the aux engine client when it is ready, else null.
using AuxGetter = std::function<std::shared_ptr<EngineClient>()>;

ToolPtr make_rag_search_tool(std::int64_t project, AuxGetter aux, bool web_offered);
ToolPtr make_doc_outline_tool(std::int64_t project);
ToolPtr make_doc_read_tool(std::int64_t project);
ToolPtr make_doc_grep_tool(std::int64_t project);

}  // namespace doli::server::rag
