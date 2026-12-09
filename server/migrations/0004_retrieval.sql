-- 0004: project documents and retrieval (M2.3, spec 7.4 and 7.7).
--
--   * documents keep their text (doc_read and doc_grep read it; line numbers
--     are those of the uploaded file), the title, the heading outline and
--     the parameters they were indexed with.
--   * chunks carry their project (the retrieval filter, and the predicate
--     of each project's partial HNSW index, which the server creates as
--     chunks_embedding_p<project> when a project gets its first document)
--     and a hash of the text that was embedded, so a re-index embeds only
--     chunks that changed.
--   * full-text search: one GIN index over all projects; the project
--     filter is exact on it.

ALTER TABLE documents
  ADD COLUMN content     text NOT NULL DEFAULT '',
  ADD COLUMN title       text NOT NULL DEFAULT '',
  ADD COLUMN kind        text NOT NULL DEFAULT 'md' CHECK (kind IN ('md', 'mdx')),
  ADD COLUMN bytes       integer NOT NULL DEFAULT 0,
  ADD COLUMN outline     jsonb NOT NULL DEFAULT '[]'::jsonb,
  ADD COLUMN chunk_count integer NOT NULL DEFAULT 0,
  ADD COLUMN index_params jsonb,
  ADD COLUMN indexed_at  timestamptz;
CREATE INDEX documents_pending ON documents (updated_at) WHERE status IN ('pending', 'indexing');

ALTER TABLE chunks
  ADD COLUMN project_id bigint REFERENCES projects(id) ON DELETE CASCADE,
  ADD COLUMN embed_hash text;
UPDATE chunks c SET project_id = d.project_id FROM documents d WHERE d.id = c.document_id;
ALTER TABLE chunks ALTER COLUMN project_id SET NOT NULL;
CREATE INDEX chunks_project ON chunks (project_id);
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
